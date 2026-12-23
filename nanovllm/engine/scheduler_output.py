from dataclasses import dataclass


@dataclass
class NewRequestData:
    """首次准入调度的新请求数据，用于初始化 Worker 侧的本地请求状态缓存[cite: 1]。"""

    # 请求唯一标识符，直接复用 nano-vLLM 原有的整数 Sequence.seq_id[cite: 1]
    req_id: int
    # 完整的初始 Prompt token 序列（不可变 tuple 快照）[cite: 1]。
    # 注意：即使命中了 Prefix Cache，仍需发送完整 Prompt 供 Worker 建档保存[cite: 1]
    prompt_token_ids: tuple[int, ...]
    # 采样温度参数[cite: 1]
    temperature: float
    # 当前为该请求分配的全部物理 KV Block ID 列表（含前缀复用页与本轮新分配页）[cite: 1]
    block_ids: tuple[int, ...]
    # 本轮执行前的已计算 KV 长度（即计算起点 start）[cite: 1]。
    # 若未命中前缀缓存则为 0；若命中前缀缓存，则为命中的完整块 token 长度[cite: 1]
    num_computed_tokens: int

@dataclass(frozen=True)
class TransferJob:
    """
    表示单个异步数据传输任务（通常用于 KV Cache 在 GPU 显存与 Host 内存之间的卸载/加载）。
    使用 frozen=True 使其成为不可变对象，保证线程安全且可哈希（Hashable），便于跨线程/队列传递。
    """
    # 传输任务的唯一标识符，用于追踪任务状态、完成回调或后续的 flush（刷盘/同步）操作
    job_id: int
    # 关联的推理请求（Request）ID，标识该数据块属于哪个请求
    req_id: int
    # 物理块映射对的元组；无论传输方向是加载（Host -> GPU）还是卸载（GPU -> Host），
    # 元素顺序始终保持一致，即：(GPU 物理块索引, Host 内存槽位索引)
    pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class OffloadMeta:
    """
    卸载调度元数据，汇总了当前调度步骤（Step）中需要执行的所有传输与同步操作。
    使用 frozen=True 使其不可变，且内部所有集合均使用 tuple，确保调度指令在传递过程中不会被意外修改。
    """
    # 需要从 Host 内存加载（Load）到 GPU 显存的任务列表（用于恢复被抢占或命中前缀缓存的请求）
    loads: tuple[TransferJob, ...] = ()
    # 需要从 GPU 显存卸载（Store/Offload）到 Host 内存的任务列表（用于释放显存或保存缓存）
    stores: tuple[TransferJob, ...] = ()
    # 需要强制等待完成/刷新的传输任务 job_id 列表（确保后续计算依赖的数据已就绪，或释放相关资源）
    jobs_to_flush: tuple[int, ...] = ()


@dataclass
class CachedRequestData:
    """已在 Worker 中建档的请求增量更新数据（包含正常续算与抢占后恢复两类请求）[cite: 1]。
    除 resumed_req_ids 和 all_token_ids 外，其余列表字段均与 req_ids 按下标一一对齐[cite: 1]。
    """

    # 本轮入选执行的已缓存请求 ID 列表，作为并行列表解包的基准顺序[cite: 1]
    req_ids: list[int]
    # 本轮从被抢占（PREEMPTED）状态重新恢复执行的请求 ID 集合[cite: 1]
    resumed_req_ids: set[int]
    # 各请求尚未同步给 Worker 的新增 token 历史后缀（即 seq.token_ids[worker_num_tokens[id]:]）[cite: 1]：
    # - 正常 Decode 续算时：通常为上轮 Rank 0 采样出的 1 个新 token[cite: 1]
    # - Chunked Prefill 续算时：通常为空 tuple ()（因为尚未开始生成新词）[cite: 1]
    # - 抢占恢复（在 resumed_req_ids 中）时：为空 tuple ()，完整历史改由 all_token_ids 传递[cite: 1]
    new_token_ids: list[tuple[int, ...]]
    # 仅针对抢占恢复请求（req_id in resumed_req_ids）的完整 token 历史映射表[cite: 1]。
    # Worker 收到后将用此全量历史覆盖本地缓存中的旧历史[cite: 1]
    all_token_ids: dict[int, tuple[int, ...]]
    # 本轮新分配的物理 KV Block ID 增量[cite: 1]：
    # - 正常续算且无需扩容新页时：为 None[cite: 1]
    # - 正常续算且触发扩页时：为本轮追加的新页 ID tuple[cite: 1]
    # - 抢占恢复（在 resumed_req_ids 中）时：为重新分配的完整新页表（非 None）[cite: 1]
    new_block_ids: list[tuple[int, ...] | None]
    # 各请求在本轮执行前（下发计划前）的已计算 KV 长度（即本轮计算起点 start）[cite: 1]
    num_computed_tokens: list[int]
    # 各请求当前已生成的输出 token 总数（用于 Worker 侧校验本地缓存状态长度是否一致）[cite: 1]
    num_output_tokens: list[int]


@dataclass
class SchedulerOutput:
    """Scheduler 每轮向 ModelRunner 下发的统一执行计划契约[cite: 1]。
    保持在模块顶层定义，以便多卡 TP 模式下通过共享内存 pickle 序列化传递[cite: 1]。
    """

    # 本轮首次准入执行的新请求列表[cite: 1]
    scheduled_new_reqs: list[NewRequestData]
    # 本轮继续执行或抢占恢复的已缓存请求增量打包对象[cite: 1]
    scheduled_cached_reqs: CachedRequestData
    # 本轮有计算任务的请求调度映射：{req_id: 本轮分配的 Query token 数 q_len}[cite: 1]。
    # 其键集合严格等于 scheduled_new_reqs 与 scheduled_cached_reqs 的请求 ID 并集，
    # 且插入顺序作为 Runner 组装当前 Batch 张量的默认行顺序[cite: 1]
    num_scheduled_tokens: dict[int, int]
    # 本轮所有入选请求的调度 token 总数，受限于 max_num_batched_tokens[cite: 1]
    total_num_scheduled_tokens: int
    # 已正常结束（达到 EOS、max_tokens 或 max_model_len）并释放资源的请求 ID 集合[cite: 1]。
    # 通知各 TP Rank 的 Worker 从本地缓存中删除对应请求状态（可随零计算计划下发）[cite: 1]
    finished_req_ids: set[int]
    # 本轮因显存 KV 页不足而被抢占的请求 ID 集合[cite: 1]。
    # 通知 Worker 清空对应请求的页表与计算起点，但保留其 CPU 侧 token 历史与温度元数据以便后续恢复[cite: 1]
    preempted_req_ids: set[int]
    offload: OffloadMeta = OffloadMeta()

def get_scheduled_starts(output: SchedulerOutput) -> dict[int, int]:
    """从调度器输出中提取本步所有被调度请求的起始计算偏移量（即已计算过的 token 数）。

    背景说明：
        在调度器输出中，被调度的请求被拆分为两类存放：
        1. output.scheduled_new_reqs：Worker 端尚未见过的新请求（传全量元数据）
        2. output.scheduled_cached_reqs：Worker 端已有记录的请求（含正常运行和抢占恢复，传增量元数据）
        本函数将两者的起始位置统一汇总到一个字典里，便于上层按 req_id 统一查表。

    Args:
        output: 当前调度步生成的 SchedulerOutput 对象。

    Returns:
        dict[int, int]: 映射关系为 {req_id: start_pos}，表示每个被调度请求在
        本步前向传播开始之前，已经完成计算（或从缓存命中加载）的 token 数量。
    """
    # ==================== 1. 提取「新准入请求」的起始偏移量 ====================
    # 使用字典推导式遍历 scheduled_new_reqs 列表中的每个 NewRequestData 对象
    # - 若未命中任何前缀缓存，num_computed_tokens 通常为 0（从 Prompt 第 0 个 token 开始算）
    # - 若命中了 GPU 本地 Prefix Caching 或 Host KV Offload，num_computed_tokens 会大于 0
    #   （跳过已命中的前缀块，直接从缓存末尾开始计算）
    starts = {
        data.req_id: data.num_computed_tokens for data in output.scheduled_new_reqs
    }

    # ==================== 2. 提取「Worker 已缓存请求」的起始偏移量 ====================
    # 取出已缓存请求对象 CachedRequestData（其中包含正常 Decode/Chunked Prefill 的 running 请求，
    # 以及之前被抢占、本步刚恢复执行的 resumed 请求）
    cached = output.scheduled_cached_reqs

    # 使用 zip 将两个等长列表按索引一一配对：(req_id, num_computed_tokens)，再批量更新到 starts 字典中
    # - strict=True（Python 3.10+）：强制校验两个列表长度完全一致，若不一致立即抛出 ValueError，
    #   防止因 bug 导致 req_id 和 start_pos 发生错位映射
    starts.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))

    # 返回涵盖本步全部被调度请求的起始偏移量字典
    return starts