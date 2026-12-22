import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
from dataclasses import dataclass
from itertools import accumulate

from nanovllm.config import Config
from nanovllm.engine.kv_offload_worker import CPUOffloadingWorker
from nanovllm.engine.sequence import Sequence
from nanovllm.models import build_model
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.engine.scheduler_output import SchedulerOutput
from nanovllm.engine.model_runner_output import ModelRunnerOutput

@dataclass
class CachedRequestState:
    token_ids: list[int]
    num_prompt_tokens: int
    temperature: float
    block_ids: list[int]
    num_computed_tokens: int

@dataclass
class ScheduledRequest:
    token_ids: list[int]
    start: int
    block_ids: list[int]

class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        model_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None)
        if model_dtype is None:
            raise ValueError("Set dtype or torch_dtype in the model config")
        torch.set_default_dtype(model_dtype)
        torch.set_default_device("cuda")
        self.model = build_model(config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.requests: dict[int, CachedRequestState] = {}
        self.warmup_model()
        self.allocate_kv_cache()
        self.kv_worker = None
        if config.cpu_kv_blocks:
            self.kv_worker = CPUOffloadingWorker(
                self.kv_cache, config.cpu_kv_blocks, self.world_size
            )
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.kv_worker is not None:
            self.kv_worker.close()
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config

        # 1. 查询当前 GPU 的显存使用情况
        free, total = torch.cuda.mem_get_info()
        used = total - free
        # 获取 PyTorch 分配器记录的峰值显存与当前已分配显存（单位：字节）
        # (peak - current) 用于预留模型前向推理时可能产生的临时激活值显存开销
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]

        # 2. 计算当前 TP/EP rank 上单个 KV Cache 块（Block/Page）占用的字节数
        # 每个 rank 只负责存储一部分 KV 头（按 world_size 均分）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 单个 block 大小 = 2(K和V) * 层数 * 块内token数 * 本地KV头数 * 头维度 * 数据类型字节数
        block_bytes = (
            2
            * hf_config.num_hidden_layers
            * self.block_size
            * num_kv_heads
            * head_dim
            * torch.get_default_dtype().itemsize
        )

        # 3. 计算当前 GPU 可分配的 KV Cache 块数量
        # 可用预算 = 总显存 * 利用率上限 - 当前总已用显存 - 预留峰值激活开销(peak - current)
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes

        # 4. 多卡并行时，对所有 rank 的可用块数量取最小值（All-Reduce MIN）
        # 确保同一个物理块 ID（Page ID）在所有 TP/EP rank 上都是合法且存在的
        if self.world_size > 1:
            capacity = torch.tensor(config.num_kvcache_blocks, device="cuda", dtype=torch.int64)
            dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
            config.num_kvcache_blocks = capacity.item()

        # 5. 如果配置了 GPU KV 块上限（通常用于测试/调试），则取二者较小值
        if config.kv_gpu_block_cap:
            config.num_kvcache_blocks = min(config.num_kvcache_blocks, config.kv_gpu_block_cap)

        # 确保至少能分配出 1 个 KV Cache 块
        assert config.num_kvcache_blocks > 0

        # 6. 根据全局 CPU 卸载字节预算（kv_offload_bytes）计算可卸载的 CPU KV 块数
        # 因为 kv_offload_bytes 是所有 rank 的总和，而一个完整的逻辑 KV 块跨越了所有 rank，
        # 所以需要除以 (单个 rank 的 block_bytes * world_size)
        config.cpu_kv_blocks = config.kv_offload_bytes // (block_bytes * self.world_size)
        # 如果开启了卸载但预算连 1 个完整跨卡 KV 块都放不下，则直接报错
        if config.kv_offload_bytes and not config.cpu_kv_blocks:
            raise ValueError("Host budget cannot hold one full KV block across TP ranks")

        # 7. 在当前设备上一次性连续分配完整的 KV Cache 张量
        # 形状: [2 (K/V), 层数, GPU块总数, 块大小, 本地KV头数, 头维度]
        self.kv_cache = torch.empty(
            2,
            hf_config.num_hidden_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
        )

        # 8. 将连续的 KV Cache 按层切片视图（View）绑定到模型中对应的 Attention 模块上
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, batch: list[ScheduledRequest]):
        max_len = max(len(request.block_ids) for request in batch)
        block_tables = [
            request.block_ids + [-1] * (max_len - len(request.block_ids))
            for request in batch
        ]
        return torch.tensor(block_tables, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True)

    def prepare_inputs(self, batch: list[ScheduledRequest], use_varlen: bool):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        block_size = self.block_size
        for request in batch:
            start = request.start
            end = start + len(request.token_ids)
            input_ids.extend(request.token_ids)
            positions.extend(range(start, end))
            context_lens.append(end)
            if not request.block_ids:    # warmup
                continue
            for block_idx in range(start // block_size, (end - 1) // block_size + 1):
                block_start = block_idx * block_size
                slot_start = request.block_ids[block_idx] * block_size
                first_slot = slot_start + max(start - block_start, 0)
                last_slot = slot_start + min(end - block_start, block_size)
                slot_mapping.extend(range(first_slot, last_slot))

        block_tables = None
        if not use_varlen or sum(context_lens) > len(input_ids):
            block_tables = self.prepare_block_tables(batch)

        input_ids = torch.tensor(input_ids, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True)

        if use_varlen:
            query_lens = [len(request.token_ids) for request in batch]
            cu_seqlens_q = torch.tensor(
                list(accumulate(query_lens, initial=0)), dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)
            cu_seqlens_k = torch.tensor(
                list(accumulate(context_lens, initial=0)), dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)
            set_context(
                True,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max(query_lens, default=0),
                max_seqlen_k=max(context_lens, default=0),
                slot_mapping=slot_mapping,
                block_tables=block_tables,
            )
        else:
            context_lens = torch.tensor(
                context_lens, dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)
            set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, device="cpu", pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def _update_states(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids:
            self.requests.pop(req_id, None)
        for req_id in output.preempted_req_ids:
            state = self.requests[req_id]
            state.block_ids.clear()
            state.num_computed_tokens = 0

        for data in output.scheduled_new_reqs:
            assert data.req_id not in self.requests
            self.requests[data.req_id] = CachedRequestState(
                token_ids=list(data.prompt_token_ids),
                num_prompt_tokens=len(data.prompt_token_ids),
                temperature=data.temperature,
                block_ids=list(data.block_ids),
                num_computed_tokens=data.num_computed_tokens,
            )

        cached = output.scheduled_cached_reqs
        for req_id, tokens, blocks, start, num_outputs in zip(
            cached.req_ids,
            cached.new_token_ids,
            cached.new_block_ids,
            cached.num_computed_tokens,
            cached.num_output_tokens,
            strict=True,
        ):
            state = self.requests[req_id]
            if req_id in cached.resumed_req_ids:
                assert blocks is not None
                state.token_ids = list(cached.all_token_ids[req_id])
                state.block_ids = list(blocks)
            else:
                state.token_ids.extend(tokens)
                state.block_ids.extend(blocks or ())
            state.num_computed_tokens = start
            assert len(state.token_ids) == state.num_prompt_tokens + num_outputs

    @torch.inference_mode()
    def execute_model(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
        worker = self.kv_worker
        if worker is None:
            return self._execute_batch(output)
        worker.before(output.offload)
        result = self._execute_batch(output)
        done = worker.after(output.offload, idle=output.total_num_scheduled_tokens == 0)
        if result is not None:
            result.completed_jobs = done
        return result

    def _execute_batch(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
            # 1. 根据调度器输出同步更新 worker 本地缓存的请求状态
            #    （包括新增请求、恢复请求、追加新 token、更新 block_table、清理已完成/被抢占请求等）
            self._update_states(output)

            # 2. 若本步没有需要计算的 token（空批次），直接提前返回
            #    （仅 rank 0 需要返回空的 ModelRunnerOutput 给主调度循环，其余 rank 返回 None）
            if output.total_num_scheduled_tokens == 0:
                if self.rank == 0:
                    return ModelRunnerOutput([], {}, [])
                return None

            # 3. 遍历本步所有被调度的请求，组装模型前向计算所需的 batch 与采样元信息
            batch: list[ScheduledRequest] = []
            # 是否需要走变长（varlen / FlashAttention varlen）前向路径；
            # 只有当本步所有请求都处于纯单步 Decode 状态时，才能走定长快速路径（use_varlen=False）
            use_varlen = False
            # 记录本步需要执行采样的请求行号（batch 下标）及对应的采样温度
            sample_rows: list[int] = []
            sample_temperatures: list[float] = []

            for row, (req_id, q_len) in enumerate(output.num_scheduled_tokens.items()):
                state = self.requests[req_id]
                start = state.num_computed_tokens
                end = start + q_len
                # 判断本步计算结束时，是否正好到达该请求当前已知 token 序列的末尾
                # （如果是 chunked prefill 的中间块，reaches_end 为 False，此时不需要采样新 token）
                reaches_end = end == len(state.token_ids)
                batch.append(
                    ScheduledRequest(state.token_ids[start:end], start, state.block_ids)
                )

                # 只有推进到序列末尾的请求，才需要在本步计算完 logits 后采样下一个 token
                if reaches_end:
                    sample_rows.append(row)
                    sample_temperatures.append(state.temperature)

                # 满足以下任一条件即说明不是纯单步 Decode，必须启用变长路径：
                # - q_len != 1（包含 prefill 或多 token 步进）
                # - start < state.num_prompt_tokens（仍处于 prompt 处理阶段）
                # - not reaches_end（未到达序列末尾）
                if q_len != 1 or start < state.num_prompt_tokens or not reaches_end:
                    use_varlen = True

            # 4. 准备输入张量、执行模型前向计算并在 rank 0 上完成采样
            try:
                # 拼接 input_ids、计算 positions，并设置前向计算上下文（如 cu_seqlens、slot_mapping 等）
                input_ids, positions = self.prepare_inputs(batch, use_varlen)
                # 执行模型前向推理，得到各请求末尾位置的 logits
                logits = self.run_model(input_ids, positions, use_varlen)

                # 非 rank 0 的 worker 只参与并行前向计算，不负责采样和汇总输出
                if self.rank != 0:
                    return None

                # 预先为 batch 中每个请求准备空的输出 token 列表
                # （未到达末尾的 chunked prefill 请求会保持空列表 []）
                sampled_token_ids: list[list[int]] = [[] for _ in batch]
                if sample_rows:
                    assert logits is not None
                    row_indices = torch.tensor(
                        sample_rows, dtype=torch.long, device=logits.device
                    )
                    temperatures = torch.tensor(
                        sample_temperatures,
                        dtype=torch.float32,
                        device=logits.device,
                    )
                    # 只筛选出需要采样的行送入 sampler，按各自温度采样出下一个 token ID
                    samples = self.sampler(
                        logits.index_select(0, row_indices), temperatures
                    ).tolist()
                    # 将采样结果按原始行号回填到 sampled_token_ids 中
                    for row, token_id in zip(sample_rows, samples, strict=True):
                        sampled_token_ids[row] = [token_id]

                # 构建并返回本步的推理结果，附带 req_id 到输出列表下标的映射
                req_ids = list(output.num_scheduled_tokens)
                return ModelRunnerOutput(
                    req_ids=req_ids,
                    req_id_to_index={req_id: row for row, req_id in enumerate(req_ids)},
                    sampled_token_ids=sampled_token_ids,
                )
            finally:
                # 无论前向计算或采样是否发生异常，都确保重置全局前向计算上下文，避免污染下一步
                reset_context()

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        batch: list[ScheduledRequest] = []
        for seq in seqs:
            if is_prefill:
                start = getattr(seq, "num_cached_tokens", None)
                if start is None:
                    start = seq.num_computed_tokens
                token_ids = seq[start:start + seq.num_scheduled_tokens]
            else:
                start = len(seq) - 1
                token_ids = [seq.last_token]
            batch.append(ScheduledRequest(token_ids, start, seq.block_table))

        try:
            input_ids, positions = self.prepare_inputs(batch, is_prefill)
            temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
            logits = self.run_model(input_ids, positions, is_prefill)
            return self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        buckets = [1, 2, 4, 8, *range(16, max_bs, 16)]
        self.graph_bs = [bs for bs in buckets if bs < max_bs] + [max_bs]
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )