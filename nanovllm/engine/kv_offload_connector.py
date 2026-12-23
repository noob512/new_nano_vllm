from collections import deque
from itertools import count

from nanovllm.engine.kv_offload_manager import CPUOffloadingManager
from nanovllm.engine.scheduler_output import OffloadMeta, TransferJob, get_scheduled_starts
from nanovllm.engine.sequence import SequenceStatus


class OffloadingConnectorScheduler:
    """
    KV Cache 卸载连接器调度器。
    作为推理调度器（Scheduler）与 CPUOffloadingManager 之间的桥梁，
    负责协调 GPU 显存块分配、Host 内存页管理、异步 Load/Store 任务的创建、
    读写冲突检测（flush）以及任务完成后的状态推进。
    """

    def __init__(self, cfg, block_manager):
        # GPU 显存块管理器（负责分配/回收物理块、计算前缀哈希与本地前缀缓存）
        self.bm = block_manager
        # 单个 KV Cache 块包含的 token 数量（block size）
        self.b = cfg.kvcache_block_size
        # 是否启用 CPU 卸载功能（当配置的 CPU 块数量大于 0 时启用）
        self.enabled = cfg.cpu_kv_blocks > 0
        # 是否仅卸载 prompt 阶段的 KV Cache（忽略 decode 生成的 token）
        self.prompt_only = cfg.offload_prompt_only
        # Host（CPU）内存页管理器，负责槽位分配、状态追踪与 LRU 驱逐
        self.host = CPUOffloadingManager(cfg.cpu_kv_blocks)
        # 递增的任务 ID 生成器
        self.ids = count()
        # 当前正在执行中的异步传输任务：job_id -> (TransferJob, keys, is_store)
        self.pending = {}       # job_id -> (job, keys, is_store)
        # 当前调度步（schedule()）内新创建的 Load 任务列表，将在 build_connector_meta 中打包发出
        self.loads = []         # loads created during this schedule()
        # 正在等待远端（Host）KV 加载完成的请求：req_id -> sequence（这些请求已预留了 GPU 块）
        self.loading = {}       # req_id -> sequence, owns reserved GPU blocks
        # 已经完成 Load 恢复、等待重新交还给 running 队列的请求队列
        self.ready = deque()    # restored, not yet handed back to running
        # 统计指标：累计 store 的块数、load 的块数、触发的 flush 次数
        self.stored = self.loaded = self.flushes = 0

    def keys(self, seq, first, stop, table):
        """
        为序列 seq 从逻辑块索引 first 到 stop（左闭右开）逐个生成链式哈希 key。
        每个 key 为 (chain_hash, tuple(token_ids))。
        """
        if first >= stop:
            return
        # 若不是从第 0 块开始，则取前一个已存在块的哈希作为链式哈希的初始前缀
        h = self.bm.blocks[table[first - 1]].hash if first else -1
        assert first == 0 or h != -1
        for i in range(first, stop):
            ids = seq.block(i)
            # 仅对已填满（full）的完整块生成 key
            assert len(ids) == self.b
            h = self.bm.compute_hash(ids, h)
            yield h, tuple(ids)

    def lookup(self, seq, local):
        """
        在 Host 内存（CPU 卸载缓存）中查找序列 seq 在 GPU 本地前缀（local）之后连续命中的 KV 块。

        参数:
            seq: 目标序列对象
            local: 已在 GPU 本地前缀缓存（Prefix Caching）中命中的物理块 ID 列表

        返回:
            - tuple(hits): 从 len(local) 开始在 Host 内存中连续命中的块 key 元组
            - None: 遇到 PENDING 状态的块（说明该块正在异步写入 Host 或正从 Host 读回 GPU），
                    提示上层调度器稍后重试，以避免重复计算或读写冲突
            - (): 功能未启用或没有任何连续命中
        """
        # ==================== 1. 功能开关检查 ====================
        # 如果未启用 Host 内存卸载/二级缓存功能，直接返回空元组表示无 Host 命中
        if not self.enabled:
            return ()

        # ==================== 2. 保护本地已命中前缀在 Host 中的热度 ====================
        # 获取 GPU 显存块元数据列表（self.bm 为 BlockManager）
        blocks = self.bm.blocks
        # 为 GPU 本地已命中的块生成 (hash, token_ids) 键，并在 Host LRU 缓存中执行 touch 操作
        # 目的：刷新这些活跃前缀在 Host 缓存中的最近访问时间，防止它们被 LRU 策略提前驱逐，
        # 确保后续其他请求或抢占恢复时仍能在 Host 中找到完整前缀
        self.host.touch([(blocks[g].hash, tuple(blocks[g].token_ids)) for g in local])

        # ==================== 3. 确定查找范围 ====================
        # 用于收集在 Host 内存中连续命中的块 key 列表
        hits = []
        # 计算查找的终止块索引（不含 stop 本身）：
        # (len(seq) - 1) // self.b 是最后一个 token 所在的块索引（self.b 为块大小 block_size）
        # 因此 range 只遍历到倒数第二个 token 所在块的前一块，
        # 确保至少保留最后一个 token 进入模型前向计算，以产生下一个 token 的 logits
        stop = (len(seq) - 1) // self.b

        # ==================== 4. 逐块链式查找 Host 缓存 ====================
        # 调用 self.keys() 生成从第 len(local) 个逻辑块开始、到 stop 为止的块 key 序列
        # 传入 local 是为了利用最后一个本地命中块的哈希值作为链式哈希的起始种子
        for key in self.keys(seq, len(local), stop, local):
            # 查询当前 key 在 Host 缓存中的状态（通常为 "HIT" / "MISS" / "PENDING"）
            status = self.host.lookup(key)

            # 情况 A：该块正处于异步传输中（PENDING）
            # 直接返回 None，通知上层调度器本轮暂缓该请求或等待下一轮重试，
            # 从而避免对同一份 KV 数据重复发起 Prefill 计算或并发加载
            if status == "PENDING":
                return None

            # 情况 B：未命中（MISS）
            # 由于 KV Cache 依赖严格的因果前缀连续性，一旦某一块断开，后续块都无法复用，直接停止查找
            if status == "MISS":
                break

            # 情况 C：命中（HIT），加入连续命中列表，继续检查下一块
            hits.append(key)

        # 返回连续命中的 Host 块 key 元组
        return tuple(hits)

    def begin_load(self, seq, local, keys):
        """
        为命中 Host（CPU 内存）前缀缓存的序列发起异步 Load（Host -> GPU）传输任务。

        在预留 GPU 显存块时，除了为 keys 分配用于接收 Host KV 数据的目标块外，
        还会额外预留 1 个可写的尾块（供 Load 完成后后续前向计算使用）。

        参数:
            seq: 目标序列对象
            local: 已在 GPU 本地前缀缓存中命中的物理块 ID 元组
            keys: 在 Host 内存中连续命中的块 key 元组

        返回:
            bool: 如果 GPU 显存块足够并成功发起异步加载任务，返回 True；
                  如果 GPU 显存块不足，返回 False（上层调度器需稍后重试或触发抢占）。
        """
        # ==================== 1. 原子性地预留 GPU 显存块 ====================
        # 计算本次需要占用的 token 槽位数：len(keys) * self.b（self.b 为 block_size）再加 1
        # 注意：这里 "+ 1" 是为了在最后一个 Host 命中块之后，额外多预留 1 个可写的尾块（tail page），
        #       但此时并不会真的在 GPU 上计算这个 token。
        # 同时传入 local，allocate_slots 会一并挂载 GPU 本地已命中的块。
        table = self.bm.allocate_slots(seq, len(keys) * self.b + 1, local)
        # 如果 GPU 空闲块不足以同时容纳 local、keys 目标块和 1 个尾块，直接返回 False
        if table is None:
            return False

        # ==================== 2. 提取 Host -> GPU 的目标物理块 ====================
        # table 的组成结构为：[local 命中的块] + [用于接收 Host 数据的目标块] + [1 个预留尾块]
        # 通过切片 table[len(local):-1]，精确取出专门用来接收 Host 数据的 GPU 物理块列表
        dst = table[len(local):-1]
        # 断言校验：目标 GPU 块数量必须与待加载的 Host keys 数量严格一一对应
        assert len(dst) == len(keys)

        # ==================== 3. 在 Host 侧固定（Pin）源缓存槽位 ====================
        # 通知 Host 缓存管理器准备加载这些 keys，并返回它们对应的 Host 内存槽位索引（slots）
        # 这一步通常会增加引用计数或加锁（pin），防止在异步拷贝进行期间这些块被 LRU 策略驱逐或覆写
        slots = self.host.prepare_load(keys)

        # ==================== 4. 构建并登记异步传输任务 ====================
        # 创建 TransferJob 对象：
        # - next(self.ids): 分配全局唯一的传输任务 ID
        # - seq.seq_id: 关联的目标序列 ID
        # - tuple(zip(dst, slots, strict=True)): 打包传输映射对，约定顺序始终为 (GPU 物理块ID, Host 槽位ID)
        #   strict=True 确保 dst 和 slots 长度严格一致
        job = TransferJob(next(self.ids), seq.seq_id, tuple(zip(dst, slots, strict=True)))

        # 将任务登记到 pending 字典中，方便后续异步完成回调（poll/complete）时查询状态
        # 元组中的 False 通常用于标识任务方向（例如 is_store=False，表示这是一个 Load 任务）
        self.pending[job.job_id] = (job, keys, False)
        # 将任务加入待执行的 Load 队列，等待后台 KV 工作线程/流拉取并执行 CUDA 拷贝
        self.loads.append(job)

        # ==================== 5. 更新序列与控制器状态 ====================
        # 将序列状态标记为“正在等待远端（Host）KV 缓存加载完成”
        # 调度器看到该状态时，在异步加载完成前不会将该序列送入 GPU 前向计算
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        # 将序列登记到 loading 字典，便于后续加载完成时快速按 seq_id 唤醒并放回调度队列
        self.loading[seq.seq_id] = seq

        return True

    def build_connector_meta(self, plan, requests):
        """
        在当前调度步结束时，汇总生成传递给 Worker 执行的 OffloadMeta。
        包含三类异步 KV 传输指令：
        1. loads: 本步新发起的 Load（Host -> GPU）任务；
        2. stores: 本步新发起的 Store（GPU -> Host）卸载任务；
        3. flush: 因读写冲突或请求被抢占，必须在本步计算前强制同步等待完成的旧 Store 任务 ID。
        """
        # ==================== 1. 功能开关检查 ====================
        if not self.enabled:
            return OffloadMeta()

        # ==================== 2. 收集 Load 任务与记录 Load 写入的 GPU 块 ====================
        # 将本步此前通过 begin_load() 攒下来的 Load 任务转为不可变元组，并清空暂存队列
        loads = tuple(self.loads)
        self.loads.clear()

        # 构建 writes 集合：收集本步所有“即将被写入（覆盖）”的 GPU 物理块 ID
        # 首先放入所有 Load 任务的目标 GPU 块（Host -> GPU 拷贝会覆盖这些块）
        writes = {gpu for job in loads for gpu, _ in job.pairs}

        # ==================== 3. 扫描本步调度计划，收集写入块与卸载候选块 ====================
        # 获取本步每个被调度请求的起始 token 索引
        starts = get_scheduled_starts(plan)
        # 暂存每个请求中“本步刚填满、适合异步卸载到 Host”的候选块：(req_id, {key: gpu_block_id})
        planned = []

        for rid, q in plan.num_scheduled_tokens.items():
            seq = requests[rid]
            start = starts[rid]      # 本步计算的起始 token 位置
            end = start + q          # 本步计算的结束 token 位置（不含）
            table = seq.block_table  # 该请求的 GPU 物理块映射表

            # 计算本步写入涉及的起始逻辑块索引（向下取整）
            first = start // self.b
            # 计算本步写入涉及的结束逻辑块索引（向上取整），并将区间 [first, ceil(end/b)) 内的
            # 所有 GPU 物理块加入 writes 集合（模型前向计算会向这些块写入新 KV）
            writes.update(table[first:(end + self.b - 1) // self.b])

            # 根据 prompt_only 策略决定卸载上限：
            # - True: 只将 Prompt 部分的 KV 卸载到 Host（适合多轮/共享前缀场景）
            # - False: Prompt 和 Decode 生成的完整 KV 块都允许卸载
            limit = min(end, seq.num_prompt_tokens) if self.prompt_only else end

            # 注意这里使用 limit // self.b（向下取整），确保只挑选已经“完全填满”的整块作为卸载候选
            keys = self.keys(seq, first, limit // self.b, table)
            # 将候选块的缓存 key 与其对应的 GPU 物理块 ID 绑定
            candidates = {key: table[i] for i, key in enumerate(keys, first)}
            if candidates:
                planned.append((rid, candidates))

        # ==================== 4. 旧 Store 任务的读写冲突与抢占检测 ====================
        # Only OLD stores can conflict with this step's writes.
        # 核心原因：新发起的 Store 是在本步计算完成后才读取 GPU 块的，不存在冲突；
        # 只有此前已经挂起（self.pending）且尚未完成的旧 Store 任务可能发生冲突：
        # 1. job.req_id in plan.preempted_req_ids: 该请求被抢占，其 GPU 块即将被释放/复用；
        # 2. any(g in writes for g, _ in job.pairs): 该旧 Store 正在读的源 GPU 块，本步就要被 Load 或前向计算覆盖。
        # 以上两种情况都必须将旧 Store 的 job_id 加入 flush 列表，强制同步等待其拷贝完成后再继续执行。
        flush = tuple(
            jid for jid, (job, _, store) in self.pending.items()
            if store and (job.req_id in plan.preempted_req_ids
                          or any(g in writes for g, _ in job.pairs))
        )
        # 累计触发 flush 的次数（用于监控/性能统计）
        self.flushes += len(flush)

        # ==================== 5. 为本步候选块构建新的 Store 任务 ====================
        stores = []
        for rid, candidates in planned:
            # 尝试在 Host 内存中为候选块分配槽位（若 Host 空间不足，可能会触发 LRU 驱逐）
            # 返回值 chosen 通常为 {key: (gpu_block_id, host_slot_id)}，仅包含成功分配到槽位的块
            chosen = self.host.prepare_store(candidates)
            if not chosen:
                continue

            # 构建异步 Store（GPU -> Host）传输任务，pairs 顺序同样保持 (GPU 物理块, Host 槽位)
            job = TransferJob(next(self.ids), rid, tuple(chosen.values()))
            # 登记到 pending 字典，末尾的 True 标识这是一个 Store 任务（与 Load 的 False 区分）
            self.pending[job.job_id] = (job, tuple(chosen), True)
            stores.append(job)

        # 汇总返回本步的卸载元数据，交由 Worker 执行
        return OffloadMeta(loads, tuple(stores), flush)

    def update_connector_output(self, completed):
        """
        处理本步已完成的异步传输任务 job_id 列表。
        - 对于 Store 任务：通知 Host 管理器数据已就绪。
        - 对于 Load 任务：将新加载的 GPU 块注册进本地前缀缓存，推进已计算 token 数，
          解除 Host 页固定，并将序列放入 ready 队列等待重新调度。
        """
        for jid in completed:
            job, keys, store = self.pending.pop(jid)
            if store:
                self.host.complete_store(keys)
                self.stored += len(keys)
                continue
            seq = self.loading.pop(job.req_id)
            # 最后一个块是预留的可写尾块，因此已完成加载的 token 结束位置不包含尾块
            end = (len(seq.block_table) - 1) * self.b
            start = end - len(keys) * self.b
            assert 0 <= start < end < len(seq)
            # 将从 Host 恢复的块写入本地 GPU 块管理器的前缀缓存
            self.bm.cache_blocks(seq, start, end)
            seq.num_computed_tokens = end
            # 标记 Load 完成，解除 Host 槽位固定并放回 LRU idle 队列
            self.host.complete_load(keys)
            self.loaded += len(keys)
            seq.status = SequenceStatus.WAITING
            self.ready.append(seq)