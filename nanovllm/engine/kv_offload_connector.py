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
        在 Host 内存中查找序列 seq 在本地前缀（local）之后连续命中的 KV 块。
        参数：
            seq: 目标序列
            local: 已在 GPU 本地前缀缓存中命中的物理块列表
        返回：
            - tuple(hits): 连续命中的 Host 块 key 元组
            - None: 遇到 PENDING 状态的块（正在写入或正在被读取），提示上层稍后重试以合并请求
        """
        if not self.enabled:
            return ()
        blocks = self.bm.blocks
        # 先刷新本地已命中块在 Host LRU 中的访问顺序，防止相关前缀被误驱逐
        self.host.touch([(blocks[g].hash, tuple(blocks[g].token_ids)) for g in local])
        hits = []
        # 最多只查到倒数第二个 token 所在的块，保留最后一个 token 用于后续前向计算
        stop = (len(seq) - 1) // self.b
        for key in self.keys(seq, len(local), stop, local):
            status = self.host.lookup(key)
            if status == "PENDING":
                return None
            if status == "MISS":
                break
            hits.append(key)
        return tuple(hits)

    def begin_load(self, seq, local, keys):
        """
        为命中 Host 缓存的序列发起异步 Load（Host -> GPU）任务。
        在预留 GPU 显存块时，除了为 keys 分配目标块外，还会额外预留 1 个可写的尾块。
        """
        # Reserve one writable tail page as well. No token is computed here.
        table = self.bm.allocate_slots(seq, len(keys) * self.b + 1, local)
        if table is None:
            return False
        # 目标 GPU 物理块：跳过 local 块，且不包含末尾预留的 1 个可写尾块
        dst = table[len(local):-1]
        assert len(dst) == len(keys)
        # 在 Host 管理器中固定（pin）对应的槽位，防止加载期间被驱逐
        slots = self.host.prepare_load(keys)
        # 构建 Load 传输任务，pairs 顺序始终为 (GPU 物理块, Host 槽位)
        job = TransferJob(next(self.ids), seq.seq_id, tuple(zip(dst, slots, strict=True)))
        self.pending[job.job_id] = (job, keys, False)
        self.loads.append(job)
        # 将序列状态标记为等待远端 KV，并登记到 loading 字典
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        self.loading[seq.seq_id] = seq
        return True

    def build_connector_meta(self, plan, requests):
        """
        在当前调度步结束时，汇总生成传递给 Worker 执行的 OffloadMeta。
        包含：本步的 Load 任务、需要新发起的 Store 任务、以及因读写冲突需要 flush 的旧 Store 任务 ID。
        """
        if not self.enabled:
            return OffloadMeta()
        # 取出并清空本步创建的 Load 任务
        loads = tuple(self.loads)
        self.loads.clear()
        # 记录本步所有 Load 任务将要写入的 GPU 物理块集合
        writes = {gpu for job in loads for gpu, _ in job.pairs}
        starts = get_scheduled_starts(plan)
        planned = []
        for rid, q in plan.num_scheduled_tokens.items():
            seq = requests[rid]
            start = starts[rid]
            end = start + q
            table = seq.block_table
            first = start // self.b
            # 将本步前向计算将要覆盖写入的 GPU 物理块也加入 writes 集合
            writes.update(table[first:(end + self.b - 1) // self.b])
            # 根据 prompt_only 配置，决定卸载范围上限
            limit = min(end, seq.num_prompt_tokens) if self.prompt_only else end
            keys = self.keys(seq, first, limit // self.b, table)
            candidates = {key: table[i] for i, key in enumerate(keys, first)}
            if candidates:
                planned.append((rid, candidates))

        # Only OLD stores can conflict with this step's writes.
        # 冲突检测：只有之前未完成的旧 Store 任务可能与本步的写操作或抢占发生冲突
        # 若旧 Store 所属请求被抢占，或其源 GPU 块即将被本步写入覆盖，则必须将其加入 flush 列表强制同步完成
        flush = tuple(
            jid for jid, (job, _, store) in self.pending.items()
            if store and (job.req_id in plan.preempted_req_ids
                          or any(g in writes for g, _ in job.pairs))
        )
        self.flushes += len(flush)
        stores = []
        for rid, candidates in planned:
            # 尝试在 Host 内存中为候选块分配槽位（可能会触发 LRU 驱逐）
            chosen = self.host.prepare_store(candidates)
            if not chosen:
                continue
            job = TransferJob(next(self.ids), rid, tuple(chosen.values()))
            self.pending[job.job_id] = (job, tuple(chosen), True)
            stores.append(job)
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