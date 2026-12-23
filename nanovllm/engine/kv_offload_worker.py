import torch
import torch.distributed as dist


def runs(pairs):
    """
    将 (GPU 物理块索引, CPU 槽位索引) 的映射对列表合并为连续区间（run-length encoding）。
    只有当 GPU 块索引和 CPU 槽位索引同时严格连续递增（+1）时才合并，
    以减少 CUDA copy_ 调用次数、提高 PCIe 传输吞吐。
    每次 yield 一个三元组：(起始 GPU 块索引 g, 起始 CPU 槽位索引 c, 连续块数量 n)。
    """
    # Only merge if both GPU and CPU ranges are contiguous.
    g, c = pairs[0]
    n = 1
    for gg, cc in pairs[1:]:
        if (gg, cc) == (g + n, c + n):
            n += 1
        else:
            yield g, c, n
            g, c, n = gg, cc, 1
    yield g, c, n


class CPUOffloadingWorker:
    """
    运行在 Worker 端的 KV Cache CPU 卸载执行器。
    管理锁页内存（Pinned Memory）缓冲池、独立的 D2H/H2D CUDA 流，
    以及基于 CUDA Event 的异步传输同步与多卡（分布式）完成状态对齐。
    """

    def __init__(self, kv_cache, capacity, world_size):
        # 校验 GPU KV Cache 必须是连续的 CUDA 张量，且维度为 [2, L, G, B, Hkv, D]
        # 其中 2 表示 K 和 V，L 为层数，G 为 GPU 块总数，B 为 block_size，Hkv 为 KV 头数，D 为 head_dim
        assert kv_cache.is_cuda and kv_cache.is_contiguous()
        assert kv_cache.ndim == 6 and kv_cache.size(0) == 2
        self.world_size = world_size
        self.device = kv_cache.device
        # 仅做视图重塑（零拷贝）：[2, L, G, B, Hkv, D] -> [2*L, G, B*Hkv*D]
        # 将 K/V 与层数合并为 plane 维度，方便后续按连续块区间逐 plane 拷贝
        # [2, L, G, B, Hkv, D] -> [2*L, G, B*Hkv*D], view only
        self.gpu = kv_cache.view(2 * kv_cache.size(1), kv_cache.size(2), -1)
        # 在 CPU 上分配相同 plane 数和单块大小的锁页内存（pin_memory=True），以支持异步 DMA 传输
        self.cpu = torch.empty(
            self.gpu.size(0), capacity, self.gpu.size(2),
            device="cpu", dtype=kv_cache.dtype, pin_memory=True,
        )
        # 创建独立的 Device-to-Host（卸载/Store）与 Host-to-Device（加载/Load）CUDA 流
        self.d2h = torch.cuda.Stream(device=self.device)
        self.h2d = torch.cuda.Stream(device=self.device)
        # 记录已提交但尚未确认完成的异步传输任务：job_id -> CUDA Event
        self.events = {}
        # 延迟提交的 Store 任务元组：上一推理步的 Store 需等前向计算写完 KV 后再提交
        self.deferred = ()

    def submit(self, job, store):
        """
        向对应的 CUDA 异步拷贝流（D2H 或 H2D）提交单个 TransferJob（Store 或 Load）。

        参数:
            job: TransferJob 对象，包含 job_id 和 pairs（一系列 (gpu_block_id, cpu_slot_id) 映射对）
            store: 布尔值，标识传输方向
                   - True:  Store 任务，GPU -> CPU（D2H，Device-to-Host）
                   - False: Load 任务，CPU -> GPU（H2D，Host-to-Device）
        """
        # ==================== 1. 前置校验与选择拷贝流 ====================
        # 断言传输映射对非空，且该 job_id 尚未被提交过（防止重复提交覆盖事件记录）
        assert job.pairs and job.job_id not in self.events
        # 根据传输方向选择独立的 CUDA 流：D2H 流用于卸载到 CPU，H2D 流用于从 CPU 加载
        stream = self.d2h if store else self.h2d

        # ==================== 2. 建立跨流同步依赖 ====================
        # 让拷贝流等待当前计算流中此前所有已发射的 CUDA 操作完成
        # 作用：
        # - 对于 Store（GPU -> CPU）：确保前向计算已经把完整的 KV 写入 GPU 块后，再开始读出
        # - 对于 Load（CPU -> GPU）：确保之前使用该目标 GPU 块的计算已经结束，再开始覆盖写入
        stream.wait_stream(torch.cuda.current_stream(self.device))

        # ==================== 3. 在目标拷贝流中发射异步搬运 ====================
        with torch.cuda.stream(stream):
            # 调用 runs() 将地址连续的 (gpu_block_id, cpu_slot_id) 合并成大区间 (g, c, n)
            # （g: GPU 起始块索引，c: CPU 起始槽位索引，n: 连续块数量）
            # 目的：把多次零碎的小拷贝合并成一次批量 DMA 传输，显著降低 kernel/DMA 启动开销
            for g, c, n in runs(job.pairs):
                # 边界检查：确保 GPU 块区间和 CPU 槽位区间都在预分配的缓存池范围内
                assert 0 <= g and g + n <= self.gpu.size(1)
                assert 0 <= c and c + n <= self.cpu.size(1)

                # self.gpu / self.cpu 的第 0 维是 KV 平面（通常共有 2 * num_layers 个平面，即每层的 K 和 V）
                # 逐平面切片，发起连续 n 个块的异步拷贝
                for plane in range(self.gpu.size(0)):
                    gpu = self.gpu[plane, g:g+n]
                    cpu = self.cpu[plane, c:c+n]
                    # 根据 store 标志决定源（src）和目的（dst）
                    dst, src = (cpu, gpu) if store else (gpu, cpu)
                    # non_blocking=True：发起异步 DMA 拷贝（前提是 CPU 侧张量位于 pinned memory/锁页内存中），
                    # CPU 线程不会阻塞等待传输完成，可以立即继续发射后续指令或执行 GPU 计算
                    dst.copy_(src, non_blocking=True)

            # ==================== 4. 记录完成事件 ====================
            # 在该拷贝流末尾插入一个 CUDA Event
            # 当事件变为 completed 状态时，意味着当前 job 的所有平面、所有块区间都已拷贝完成
            event = torch.cuda.Event()
            event.record(stream)

        # 将事件登记到 self.events 字典中，供后续 before() 里的 flush 等待或 after() 里的完成轮询使用
        self.events[job.job_id] = event

    def before(self, meta):
        """
        在当前推理步（forward）开始前调用，负责同步与提交异步 KV Cache 传输任务：
        1. 提交上一步延迟（deferred）的 Store（GPU -> CPU）任务（此时上一步的 KV Cache 已写入 GPU）。
        2. 处理 flush 列表：让当前计算流和 H2D 加载流等待即将被覆写/复用的旧 Store 任务完成，防止数据竞争。
        3. 提交本步需要执行的 Load（CPU -> GPU）任务。
        """
        # 1. 提交上一步遗留的 Store（GPU -> Host）任务
        #    延迟到这一步再提交，是因为上一步的模型前向计算必须先完成并把 KV 写入 GPU，
        #    此时发起 D2H（Device-to-Host）拷贝才能确保读到的是完整有效的 KV 数据
        for job in self.deferred:
            self.submit(job, store=True)
        # 清空延迟队列，避免重复提交
        self.deferred = ()

        # 2. 处理需要刷新（flush）的旧 Store 任务（防止写后读/写覆盖冲突）
        #    当某些 GPU 物理块在本步即将被重新分配写入，而它们对应的旧 Store（D2H）拷贝可能还没完成时，
        #    通过 CUDA Event 在流之间建立同步依赖：
        for jid in meta.jobs_to_flush:
            event = self.events[jid]
            # 让当前计算流等待该 Store 任务完成，避免模型前向计算提前覆写还未拷完的 GPU 块
            torch.cuda.current_stream(self.device).wait_event(event)
            # 让 H2D（Host-to-Device）流也等待该 Store 任务完成，避免新的 Load 任务覆写同一批 GPU 块
            self.h2d.wait_event(event)

        # 3. 提交本步所有需要从 CPU 加载回 GPU 的 Load（Host -> GPU）任务
        #    （通常在单独的 H2D 流上异步执行）
        for job in meta.loads:
            self.submit(job, store=False)

    def after(self, meta, idle):
        """
        在当前推理步（forward）结束后调用，负责异步 KV 传输任务的延迟登记与完成状态回收：
        1. 将本步新规划的 Store 任务暂存到 self.deferred，留待下一步 before() 再提交执行。
        2. 查询之前已提交的所有异步传输任务（Load/Store）是否完成。
        3. 在多卡张量并行（world_size > 1）模式下，通过 all_reduce(MIN) 对齐所有卡的完成状态，
           确保各 rank 上汇报给 Scheduler 的 completed_jobs 列表严格一致。

        参数:
            meta: 当前步的 OffloadMeta 指令包（包含 loads、stores、jobs_to_flush）
            idle: 布尔值，表示当前步是否没有执行任何前向计算（total_num_scheduled_tokens == 0）

        返回:
            tuple[int, ...]: 全局已确认完成的传输任务 job_id 元组
        """
        # ==================== 1. 暂存本步新生成的 Store 任务 ====================
        # 本步的 Store（GPU -> Host）不在当前步立即发射，而是存入 self.deferred，
        # 延迟到下一步 before() 中提交（确保当前步前向计算产生的 KV 已稳定写入 GPU 显存）
        self.deferred = meta.stores

        # ==================== 2. 提取所有在途（已提交、未回收）的任务 ID ====================
        # 对 self.events 的键进行排序！
        # 这一步非常关键：在多卡模式下，必须保证所有 rank 构造的 flags 张量中，
        # 每个索引位置对应的都是同一个 job_id，否则 all_reduce 会发生错位对齐
        ids = sorted(self.events)

        # 如果当前没有任何在途的异步传输任务
        if not ids:
            if idle and self.world_size > 1:
                # 在纯空闲/等待步（没有执行 forward，也就没有 NCCL 集合通信来自然对齐多卡节奏）时，
                # 显式调用 barrier() 同步所有卡，防止主进程（rank 0）通过共享内存（SharedMemory）
                # 发起的 RPC 指令跑得太快而与子进程失步
                dist.barrier()  # no forward collective to pace the shared-memory RPC
            return ()

        # ==================== 3. 空闲步主动同步推进进度 ====================
        if idle:
            # 当本步没有前向计算（例如所有请求都在等待 Host KV 加载完成，属于纯传输步）时，
            # 主动调用 synchronize() 阻塞等待当前卡上的所有在途事件完成。
            # 这样可以避免调度器在死循环里空转轮询，确保系统必须向前推进
            # A transfer-only step must make progress, even with no forward.
            for jid in ids:
                self.events[jid].synchronize()

        # ==================== 4. 查询本地任务完成状态 ====================
        # 调用 event.query() 进行非阻塞状态查询，转为整数列表：1 表示该任务在当前 GPU 已完成，0 表示未完成
        ready = [int(self.events[jid].query()) for jid in ids]

        # ==================== 5. 多卡分布式完成状态对齐 ====================
        if self.world_size > 1:
            # 将本地完成状态封装为 int32 GPU 张量（NCCL all_reduce 要求输入在 CUDA 设备上）
            flags = torch.tensor(ready, device=self.device, dtype=torch.int32)
            # 对所有 rank 的 flags 执行逐元素取最小值（MIN）的全局归约：
            # 相当于逻辑“与（AND）”——只有当所有卡上的同一个 job 都返回 1 时，结果才为 1；
            # 只要有任意一张卡还没拷完（0），该 job 在全局就被判定为未完成（0）
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            # 将对齐后的结果拉回 CPU Python 列表
            ready = flags.tolist()

        # ==================== 6. 清理已完成的事件并返回 ====================
        # 筛选出全局已确认完成（ok == 1）的 job_id 组成元组
        # strict=True 确保 ids 和 ready 长度严格一致
        done = tuple(j for j, ok in zip(ids, ready, strict=True) if ok)

        # 从 self.events 字典中移除已完成的任务记录，释放事件对象并避免后续重复汇报
        for jid in done:
            del self.events[jid]

        return done

    def close(self):
        """
        关闭并清理 Worker：提交残留的 deferred Store 任务，同步等待所有传输流完成并清空事件表。
        """
        for job in self.deferred:
            self.submit(job, store=True)
        self.deferred = ()
        self.d2h.synchronize()
        self.h2d.synchronize()
        self.events.clear()