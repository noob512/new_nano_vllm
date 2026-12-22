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
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = config.max_model_len
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, self.block_size
        )
        self.offload = OffloadingConnectorScheduler(config, self.block_manager)
        self.limit_check = self.offload.enabled or config.kv_gpu_block_cap > 0
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.requests: dict[int, Sequence] = {}
        self.finished_req_ids: set[int] = set()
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
        token_budget = self.max_num_batched_tokens
        num_scheduled_tokens: dict[int, int] = {}
        start_by_req_id: dict[int, int] = {}
        new_blocks_by_req_id: dict[int, tuple[int, ...]] = {}
        preempted_req_ids: set[int] = set()
        resumed_req_ids: set[int] = set()

        running_idx = 0
        while running_idx < len(self.running) and token_budget > 0:
            seq = self.running[running_idx]
            start = seq.num_computed_tokens
            remaining = len(seq) - start
            q_len = min(remaining, token_budget)
            if q_len == 0:
                running_idx += 1
                continue

            new_block_ids = self.block_manager.allocate_slots(seq, q_len)
            while new_block_ids is None:
                victim = self.running.pop()
                self.block_manager.deallocate(victim)
                victim.status = SequenceStatus.PREEMPTED
                self.waiting.appendleft(victim)
                preempted_req_ids.add(victim.seq_id)

                if victim is seq:
                    break
                new_block_ids = self.block_manager.allocate_slots(seq, q_len)

            if new_block_ids is None:
                break

            req_id = seq.seq_id
            assert req_id not in num_scheduled_tokens
            num_scheduled_tokens[req_id] = q_len
            start_by_req_id[req_id] = start
            new_blocks_by_req_id[req_id] = new_block_ids
            token_budget -= q_len
            running_idx += 1

        o = self.offload
        skipped = deque()
        if not preempted_req_ids:
            while (
                (o.ready or self.waiting)
                and token_budget > 0
                and len(self.running) + len(o.loading) < self.max_num_seqs
            ):
                if o.ready:
                    seq = o.ready.popleft()
                    start = seq.num_computed_tokens
                    # begin_load reserved exactly one blank tail block.
                    q_len = min(len(seq) - start, token_budget, self.block_size)
                    new_block_ids = tuple(seq.block_table)
                else:
                    seq = self.waiting[0]
                    local = self.block_manager.get_computed_blocks(seq)
                    keys = o.lookup(seq, local)
                    if keys is None:
                        skipped.append(self.waiting.popleft())
                        continue
                    if keys:
                        if not o.begin_load(seq, local, keys):
                            break
                        self.waiting.popleft()
                        continue
                    start = len(local) * self.block_size
                    q_len = min(len(seq) - start, token_budget)
                    new_block_ids = self.block_manager.allocate_slots(seq, q_len, local)
                    if new_block_ids is None:
                        break
                    self.waiting.popleft()

                req_id = seq.seq_id
                assert req_id not in num_scheduled_tokens
                if req_id in self.worker_num_tokens:
                    resumed_req_ids.add(req_id)
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)

                num_scheduled_tokens[req_id] = q_len
                start_by_req_id[req_id] = start
                new_blocks_by_req_id[req_id] = new_block_ids
                token_budget -= q_len
        self.waiting.extendleft(reversed(skipped))

        scheduled_new_reqs: list[NewRequestData] = []
        cached_req_ids: list[int] = []
        for req_id in num_scheduled_tokens:
            if req_id in self.worker_num_tokens:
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

        scheduled_cached_reqs = CachedRequestData(
            req_ids=cached_req_ids,
            resumed_req_ids=resumed_req_ids,
            new_token_ids=[
                ()
                if req_id in resumed_req_ids
                else tuple(
                    self.requests[req_id].token_ids[self.worker_num_tokens[req_id]:]
                )
                for req_id in cached_req_ids
            ],
            all_token_ids={
                req_id: tuple(self.requests[req_id].token_ids)
                for req_id in resumed_req_ids
            },
            new_block_ids=[
                new_blocks_by_req_id[req_id] or None for req_id in cached_req_ids
            ],
            num_computed_tokens=[start_by_req_id[req_id] for req_id in cached_req_ids],
            num_output_tokens=[
                self.requests[req_id].num_completion_tokens
                for req_id in cached_req_ids
            ],
        )

        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert 0 <= total_num_scheduled_tokens <= self.max_num_batched_tokens
        assert len(num_scheduled_tokens) <= len(self.running) <= self.max_num_seqs
        assert preempted_req_ids.isdisjoint(num_scheduled_tokens)

        output = SchedulerOutput(
            scheduled_new_reqs=scheduled_new_reqs,
            scheduled_cached_reqs=scheduled_cached_reqs,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            finished_req_ids=self.finished_req_ids.copy(),
            preempted_req_ids=preempted_req_ids,
        )
        output.offload = self.offload.build_connector_meta(output, self.requests)
        self._update_after_schedule(output)
        return output

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        starts = get_scheduled_starts(output)
        for req_id, q_len in output.num_scheduled_tokens.items():
            seq = self.requests[req_id]
            seq.num_computed_tokens = starts[req_id] + q_len
            self.worker_num_tokens[req_id] = len(seq)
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