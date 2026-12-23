from collections import deque

from nanovllm.config import Config
from nanovllm.engine.kv_offload_connector import OffloadingConnectorScheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler_output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
    get_scheduled_starts,
)
from nanovllm.engine.model_runner_output import ModelRunnerOutput


class Scheduler:

    def __init__(self, config: Config):
        # 单次调度批次允许同时运行的最大序列（请求）数量
        self.max_num_seqs = config.max_num_seqs
        # 单次前向计算批次（Prefill + Decode）允许处理的最大 token 总数
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # 模型支持的最大上下文长度（prompt + 生成内容）
        self.max_model_len = config.max_model_len
        # 结束符（End-of-Sequence）对应的 token ID
        self.eos = config.eos
        # 单个 KV Cache 块（Page）包含的 token 数量
        self.block_size = config.kvcache_block_size

        # GPU 端 KV Cache 块管理器，负责物理块的分配、释放与前缀复用映射
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, self.block_size
        )
        # KV Cache 卸载（Offloading）调度连接器，协同管理 CPU 端块的迁移、淘汰与恢复
        self.offload = OffloadingConnectorScheduler(config, self.block_manager)
        # 是否启用 GPU KV 块容量上限检查：
        # 当开启了 KV 卸载或人为限制了 GPU 块上限（通常用于测试/调试）时，需要触发相应的块容量检查逻辑
        self.limit_check = self.offload.enabled or config.kv_gpu_block_cap > 0

        # 等待队列（FIFO）：存放尚未开始推理或被抢占（preempted）等待重新调度的请求序列
        self.waiting: deque[Sequence] = deque()
        # 运行队列：存放当前正在 GPU 上参与 Decode/Prefill 的活跃请求序列
        self.running: list[Sequence] = []
        # 全局请求索引表：通过 req_id 快速查找对应的 Sequence 对象
        self.requests: dict[int, Sequence] = {}
        # 已完成的请求 ID 集合，用于记录并清理/通知已结束的请求
        self.finished_req_ids: set[int] = set()
        # 记录各 worker（或不同并行分支/阶段）处理的 token 数量统计，键通常为 worker_id/rank，值为 token 数
        self.worker_num_tokens: dict[int, int] = {}

    def is_finished(self):
        o = self.offload
        return not (self.waiting or self.running or o.loading or o.ready or o.pending)

    def add(self, seq: Sequence):
        if self.limit_check:
            peak = min(self.max_model_len, len(seq) + seq.max_tokens - 1)
            if not 0 < len(seq) <= self.max_model_len or peak > len(self.block_manager.blocks) * self.block_size:
                raise ValueError("One request must fit in the GPU KV pool")
        self.requests[seq.seq_id] = seq
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput:
        # 当前调度步剩余可用的 token 预算（Prefill + Decode 总和上限）
        token_budget = self.max_num_batched_tokens
        # 记录本步每个被调度请求要计算的 token 数量：{req_id: num_tokens}
        num_scheduled_tokens: dict[int, int] = {}
        # 记录本步每个被调度请求的起始计算偏移量（已计算过的 token 数）：{req_id: start_pos}
        start_by_req_id: dict[int, int] = {}
        # 记录本步每个被调度请求新分配到的物理 KV 块 ID：{req_id: (block_id, ...)}
        new_blocks_by_req_id: dict[int, tuple[int, ...]] = {}
        # 记录本步因显存不足而被抢占（Preempt）的请求 ID 集合
        preempted_req_ids: set[int] = set()
        # 记录本步从抢占/等待状态重新恢复执行的请求 ID 集合
        resumed_req_ids: set[int] = set()

        # =====================================================================
        # 阶段 1：优先调度正在运行中（RUNNING）的请求
        # =====================================================================
        running_idx = 0
        while running_idx < len(self.running) and token_budget > 0:
            seq = self.running[running_idx]
            start = seq.num_computed_tokens
            # 该序列尚未计算的剩余 token 数（可能是 chunked prefill 剩余部分，也可能是 decode 的新 token）
            remaining = len(seq) - start
            # 实际本步调度的 token 数受剩余预算限制
            q_len = min(remaining, token_budget)
            if q_len == 0:
                running_idx += 1
                continue

            # 尝试为本步新增的 q_len 个 token 分配 GPU KV Cache 物理块槽位
            # 返回的结果是新分配的block_ids
            new_block_ids = self.block_manager.allocate_slots(seq, q_len)
            # 若显存块不足，则从 running 队尾开始抢占（LIFO）其他请求以释放显存
            while new_block_ids is None:
                victim = self.running.pop()
                self.block_manager.deallocate(victim)
                victim.status = SequenceStatus.PREEMPTED
                # 将被抢占的请求放回 waiting 队头，以便后续优先恢复
                self.waiting.appendleft(victim)
                preempted_req_ids.add(victim.seq_id)

                # 如果连当前正在尝试调度的 seq 自己也被抢占了，则退出内层循环
                if victim is seq:
                    break
                # 释放一个请求后重试分配槽位
                new_block_ids = self.block_manager.allocate_slots(seq, q_len)

            # 如果最终仍无法为 seq 分配槽位（说明它自己也被抢占），终止 running 阶段调度
            if new_block_ids is None:
                break

            req_id = seq.seq_id
            assert req_id not in num_scheduled_tokens
            num_scheduled_tokens[req_id] = q_len
            start_by_req_id[req_id] = start
            new_blocks_by_req_id[req_id] = new_block_ids
            token_budget -= q_len
            running_idx += 1

        # =====================================================================
        # 阶段 2：如果没有发生抢占，尝试调度已从 CPU 加载完 KV 的请求（o.ready）
        #         以及 waiting 队列中的新请求 / 被抢占请求
        # =====================================================================
        o = self.offload
        # 暂存本步因 offloading 查找/状态原因暂时跳过（无法立即调度）的 waiting 请求
        skipped = deque()
        if not preempted_req_ids:
            while (
                (o.ready or self.waiting)
                and token_budget > 0
                # 同时受 max_num_seqs 限制：正在运行的请求 + 正在从 CPU 异步加载中的请求
                and len(self.running) + len(o.loading) < self.max_num_seqs
            ):
                if o.ready:
                    # 优先消费已经完成 CPU -> GPU KV Cache 加载的请求
                    seq = o.ready.popleft()
                    start = seq.num_computed_tokens
                    # begin_load 已经预先为其保留了一个空白的尾部 block，
                    # 因此这里单步最多调度 self.block_size 个 token
                    q_len = min(len(seq) - start, token_budget, self.block_size)
                    new_block_ids = tuple(seq.block_table)
                else:
                    seq = self.waiting[0]
                    # 查询 GPU 本地前缀缓存中已计算好的 KV 块
                    local = self.block_manager.get_computed_blocks(seq)
                    # 查询 CPU offload 池中是否存在可复用的后续前缀块
                    keys = o.lookup(seq, local)
                    if keys is None:
                        # 返回 None 表示当前无法决定/暂不可用，先跳过并移入 skipped 队列
                        skipped.append(self.waiting.popleft())
                        continue
                    if keys:
                        # 命中了 CPU 上的 KV 块，尝试发起异步加载（CPU -> GPU）
                        if not o.begin_load(seq, local, keys):
                            # 加载队列已满或资源不足，停止从 waiting 继续拉取新请求
                            break
                        # 成功发起加载后从 waiting 移除（后续会进入 o.loading -> o.ready）
                        self.waiting.popleft()
                        continue
                    # 未命中 CPU offload（或仅命中 GPU 本地前缀），直接走常规 GPU 分配逻辑
                    start = len(local) * self.block_size
                    q_len = min(len(seq) - start, token_budget)
                    new_block_ids = self.block_manager.allocate_slots(seq, q_len, local)
                    if new_block_ids is None:
                        # GPU 显存块不足，停止继续准入新请求
                        break
                    self.waiting.popleft()

                req_id = seq.seq_id
                assert req_id not in num_scheduled_tokens
                # 如果 worker 端之前曾记录过该请求的 token 数，说明它之前被抢占过，本次属于恢复执行
                if req_id in self.worker_num_tokens:
                    resumed_req_ids.add(req_id)
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)

                num_scheduled_tokens[req_id] = q_len
                start_by_req_id[req_id] = start
                new_blocks_by_req_id[req_id] = new_block_ids
                token_budget -= q_len

        # 将本步跳过的请求按原始相对顺序放回 waiting 队头，保证 FIFO 公平性
        self.waiting.extendleft(reversed(skipped))

        # =====================================================================
        # 阶段 3：区分「新请求」与「worker 已缓存请求」，组装发送给 worker 的数据
        # =====================================================================
        scheduled_new_reqs: list[NewRequestData] = []
        cached_req_ids: list[int] = []
        for req_id in num_scheduled_tokens:
            if req_id in self.worker_num_tokens:
                # worker 已有该请求的上下文元数据，归入 cached 请求（只需传增量信息）
                cached_req_ids.append(req_id)
                continue

            seq = self.requests[req_id]
            scheduled_new_reqs.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=tuple(seq.prompt_token_ids),
                    temperature=seq.temperature,
                    block_ids=new_blocks_by_req_id[req_id],
                    num_computed_tokens=start_by_req_id[req_id],
                )
            )

        # 构建已缓存请求的增量调度数据
        scheduled_cached_reqs = CachedRequestData(
            req_ids=cached_req_ids,
            resumed_req_ids=resumed_req_ids,
            # 如果是恢复执行（resumed），完整 token 列表会放在 all_token_ids 中，这里传空元组；
            # 否则只传递自上次同步以来新产生的 token 切片
            new_token_ids=[
                ()
                if req_id in resumed_req_ids
                else tuple(
                    self.requests[req_id].token_ids[self.worker_num_tokens[req_id]:]
                )
                for req_id in cached_req_ids
            ],
            # 仅对 resumed 请求下发完整的 token_ids，供 worker 重建状态
            all_token_ids={
                req_id: tuple(self.requests[req_id].token_ids)
                for req_id in resumed_req_ids
            },
            # 本步新分配的块 ID；若没有新分配块则传 None
            new_block_ids=[
                new_blocks_by_req_id[req_id] or None for req_id in cached_req_ids
            ],
            num_computed_tokens=[start_by_req_id[req_id] for req_id in cached_req_ids],
            num_output_tokens=[
                self.requests[req_id].num_completion_tokens
                for req_id in cached_req_ids
            ],
        )

        # =====================================================================
        # 阶段 4：一致性校验、构建 SchedulerOutput 并挂载 offload 元数据
        # =====================================================================
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert 0 <= total_num_scheduled_tokens <= self.max_num_batched_tokens
        assert len(num_scheduled_tokens) <= len(self.running) <= self.max_num_seqs
        # 被抢占的请求不能同时出现在本步被调度的请求列表中
        assert preempted_req_ids.isdisjoint(num_scheduled_tokens)

        output = SchedulerOutput(
            scheduled_new_reqs=scheduled_new_reqs,
            scheduled_cached_reqs=scheduled_cached_reqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            finished_req_ids=self.finished_req_ids.copy(),
            preempted_req_ids=preempted_req_ids,
        )
        # 生成本步需要同步给 worker 端 offloading 连接器的控制元数据（如异步 load/save 任务）
        output.offload = self.offload.build_connector_meta(output, self.requests)
        # 更新调度器内部状态（如清理已完成请求记录、更新 worker_num_tokens 等）
        self._update_after_schedule(output)
        return output

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        """
        在当前调度步完成调度决策（生成 SchedulerOutput）之后，更新调度器内部状态。
        主要负责乐观地推进各被调度请求的已计算 token 进度、同步 Worker 端记录的序列长度，
        并清空上一轮遗留的已完成请求集合。

        参数:
            output: 当前调度步刚刚生成的 SchedulerOutput 调度计划对象。
        """
        # ==================== 1. 统一获取本步所有被调度请求的起始偏移量 ====================
        # 将 scheduled_new_reqs 和 scheduled_cached_reqs 合并为 {req_id: start_pos} 字典，
        # 避免下方循环中区分新请求和已缓存请求
        starts = get_scheduled_starts(output)

        # ==================== 2. 逐请求更新调度进度与 Worker 状态镜像 ====================
        for req_id, q_len in output.num_scheduled_tokens.items():
            # 从调度器的全局请求表中取出对应的 Sequence 对象
            seq = self.requests[req_id]

            # 推进该请求的已计算 token 数量：起始偏移量 + 本步计划计算的 token 数
            # （采用乐观更新，假设本步交给 Worker 后这些 token 都会顺利完成计算）
            seq.num_computed_tokens = starts[req_id] + q_len

            # 记录 Worker（ModelRunner）端目前已知的该请求总长度
            # 作用：
            # 1. 标记该 req_id 已经在 Worker 端注册过（后续若被抢占再恢复，调度器会通过
            #    `req_id in self.worker_num_tokens` 识别出它是 resumed 请求而非全新请求）；
            # 2. 供后续计算需要向 Worker 增量同步哪些新 token 使用。
            self.worker_num_tokens[req_id] = len(seq)

        # ==================== 3. 清空上一轮的已完成请求 ID 集合 ====================
        # 在上一轮 update_from_output() 中收集的已完成请求 ID（finished_req_ids），
        # 通常已经在刚才生成的 output 中下发给 Worker 去清理状态了；
        # 因此这里重置为空集合，为本步执行完后的完成记录腾出空间。
        self.finished_req_ids = set()
        
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_output: ModelRunnerOutput,
    ) -> list[tuple[int, list[int]]]:
        scheduled = scheduler_output.num_scheduled_tokens
        starts = get_scheduled_starts(scheduler_output)
        if starts.keys() != scheduled.keys():
            raise ValueError("Scheduled request IDs do not match the start positions")

        req_ids = model_output.req_ids
        row_by_req_id = {req_id: row for row, req_id in enumerate(req_ids)}
        if (
            len(row_by_req_id) != len(req_ids)
            or row_by_req_id.keys() != scheduled.keys()
        ):
            raise ValueError("Runner request IDs are duplicated or differ from the schedule")
        if model_output.req_id_to_index != row_by_req_id:
            raise ValueError("Runner request indices do not match its output rows")
        if len(model_output.sampled_token_ids) != len(req_ids):
            raise ValueError("Runner sample row count does not match its request count")

        running_req_ids = {seq.seq_id for seq in self.running}
        validated: list[tuple[Sequence, int, int, int | None]] = []

        for req_id, q_len in scheduled.items():
            seq = self.requests[req_id]
            if req_id not in running_req_ids or req_id not in self.worker_num_tokens:
                raise ValueError(f"Request {req_id} is missing from the running state")

            start = starts[req_id]
            end = start + q_len
            if not 0 <= start < end <= len(seq) or seq.num_computed_tokens != end:
                raise ValueError(f"Invalid computed token range for request {req_id}")

            sampled = model_output.sampled_token_ids[row_by_req_id[req_id]]
            expected_samples = int(end == len(seq))
            if not isinstance(sampled, list) or len(sampled) != expected_samples:
                raise ValueError(
                    f"Expected {expected_samples} sampled tokens for request {req_id}"
                )

            token_id = sampled[0] if expected_samples else None
            if expected_samples and (type(token_id) is not int or token_id < 0):
                raise ValueError(f"Invalid sampled token ID for request {req_id}")

            validated.append((seq, start, end, token_id))

        finished: list[tuple[int, list[int]]] = []
        for seq, start, end, token_id in validated:
            self.block_manager.cache_blocks(seq, start, end)
            if token_id is None:
                continue

            seq.append_token(token_id)
            reached_eos = token_id == self.eos and not seq.ignore_eos
            if (
                reached_eos
                or seq.num_completion_tokens >= seq.max_tokens
                or len(seq) >= self.max_model_len
            ):
                req_id = seq.seq_id
                finished.append((req_id, seq.completion_token_ids))
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                del self.requests[req_id]
                del self.worker_num_tokens[req_id]
                self.finished_req_ids.add(req_id)

        self.offload.update_connector_output(model_output.completed_jobs)
        return finished