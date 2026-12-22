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
        向对应的 CUDA 流异步提交单个 TransferJob（Store 或 Load）。
        """
        assert job.pairs and job.job_id not in self.events
        stream = self.d2h if store else self.h2d
        # 确保拷贝流等待当前计算流中之前的 KV 写入/读取操作完成，避免数据竞争
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            # 合并连续的块区间以减少 kernel/DMA 启动开销
            for g, c, n in runs(job.pairs):
                assert 0 <= g and g + n <= self.gpu.size(1)
                assert 0 <= c and c + n <= self.cpu.size(1)
                # 逐层（包含 K 和 V 的所有 2*L 个平面）发起非阻塞拷贝
                for plane in range(self.gpu.size(0)):
                    gpu = self.gpu[plane, g:g+n]
                    cpu = self.cpu[plane, c:c+n]
                    dst, src = (cpu, gpu) if store else (gpu, cpu)
                    dst.copy_(src, non_blocking=True)
            # 在拷贝流中记录事件，用于后续查询该 job 是否传输完成
            event = torch.cuda.Event()
            event.record(stream)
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
        在当前推理步（forward）结束后调用：
        1. 暂存本步的 Store 任务到 self.deferred，留待下一步 before() 提交。
        2. 检查已提交的异步传输任务是否完成；在多卡模式下通过 all_reduce(MIN) 对齐所有卡的完成状态，
           确保各 rank 上汇报给 Scheduler 的 completed_jobs 完全一致。
        """
        self.deferred = meta.stores
        ids = sorted(self.events)
        if not ids:
            if idle and self.world_size > 1:
                # 在没有 forward 通信（如纯等待/空闲步）时，用 barrier 同步多卡节奏，避免共享内存 RPC 失步
                dist.barrier()  # no forward collective to pace the shared-memory RPC
            return ()
        if idle:
            # 若当前步没有前向计算（纯传输步），则主动同步等待事件完成以推进系统进度
            # A transfer-only step must make progress, even with no forward.
            for jid in ids:
                self.events[jid].synchronize()
        # 非阻塞查询每个任务事件是否已在当前 GPU 上完成（1 表示完成，0 表示未完成）
        ready = [int(self.events[jid].query()) for jid in ids]
        if self.world_size > 1:
            # 分布式对齐：只有当所有 rank 上的同一 job 都完成时，才认为该 job 全局完成
            flags = torch.tensor(ready, device=self.device, dtype=torch.int32)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            ready = flags.tolist()
        done = tuple(j for j, ok in zip(ids, ready, strict=True) if ok)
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