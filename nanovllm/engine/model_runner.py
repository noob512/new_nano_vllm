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
    """
    缓存在 ModelRunner（执行端）的请求状态对象。
    用于维护一个活跃请求在多步自回归生成过程中的完整上下文，
    避免每次调度时都通过进程间通信（IPC/共享内存）重复传输整个 token 序列和配置。
    """
    token_ids: list[int]      # 该请求迄今为止的完整 token ID 列表（包含原始 Prompt 和已生成的所有 Completion token）
    num_prompt_tokens: int    # 原始输入 Prompt 的 token 数量（用于区分哪些是输入提示词，哪些是新生成的输出，也常用于计算指标或判断前缀）
    temperature: float        # 采样温度参数（用于控制输出随机性；0.0 通常表示 Greedy 贪心解码，大于 0 表示按概率分布采样）
    block_ids: list[int]      # PagedAttention 中分配给该请求的物理 KV Cache 块索引列表（逻辑块到物理块的映射表/Block Table）
    num_computed_tokens: int  # 已经完成前向计算并存入 KV Cache 的 token 数量（用于支持 Chunked Prefill 分块预填充和 Prefix Caching 前缀缓存复用）


@dataclass
class ScheduledRequest:
    """
    单步调度指令对象（由 Scheduler 发送给 ModelRunner）。
    描述当前推理步（Step）中，某个请求需要计算的具体增量数据。
    """
    token_ids: list[int]      # 本次前向传播实际需要送入模型计算的 token ID 切片
                              # - Prefill（预填充）阶段：通常是未计算的 Prompt 片段
                              # - Decode（解码）阶段：通常只包含上一步刚生成的 1 个新 token
    start: int                # 本次输入的 token_ids 在完整请求序列中的起始位置索引（Positional Embedding / RoPE 的起始偏移量）
                              # 例如：对于 Chunked Prefill 或 Decode，它等于此前已计算的 token 数
    block_ids: list[int]      # 本次计算涉及的物理 KV Cache 块 ID 列表（增量更新或完整 Block Table，供 Attention 算子读写对应的 KV 缓存）


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # ==================== 1. 保存基础配置与状态 ====================
        self.config = config
        hf_config = config.hf_config                # HuggingFace 原生的模型配置（如层数、维度、dtype 等）
        self.block_size = config.kvcache_block_size # PagedAttention 的 KV Cache 块大小
        self.enforce_eager = config.enforce_eager   # 是否强制使用 Eager 模式（禁用 CUDA Graph）
        self.world_size = config.tensor_parallel_size # 张量并行总进程数（即使用的 GPU 总数）
        self.rank = rank                            # 当前进程的编号（0 表示主进程，1~N-1 表示子进程）
        self.event = event                          # 进程同步事件（rank 0 持有 list[Event]，其余持有单个 Event）

        # ==================== 2. 初始化分布式通信与 CUDA 设备 ====================
        # 使用 NCCL 后端初始化 PyTorch 分布式进程组，通过本地 2333 端口建立连接
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        # 将当前进程绑定到对应的 GPU 设备上（rank 0 -> cuda:0, rank 1 -> cuda:1 ...）
        torch.cuda.set_device(rank)

        # ==================== 3. 临时切换默认张量类型与设备 ====================
        # 备份当前默认的 dtype（通常是 float32），方便后续恢复
        default_dtype = torch.get_default_dtype()
        # 从 HuggingFace 配置中获取模型权重的数据类型（兼容新版 dtype 和旧版 torch_dtype 字段）
        model_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None)
        if model_dtype is None:
            raise ValueError("Set dtype or torch_dtype in the model config")
        # 全局设置默认精度和默认设备为 CUDA，这样后续 build_model 创建的所有参数都会直接分配在目标显存且使用目标精度
        torch.set_default_dtype(model_dtype)
        torch.set_default_device("cuda")

        # ==================== 4. 构建模型、加载权重与初始化采样器 ====================
        self.model = build_model(config)            # 根据配置构建模型网络结构（支持张量并行切分）
        load_model(self.model, config.model)        # 从磁盘加载模型权重文件到对应的 GPU 上
        self.sampler = Sampler()                    # 初始化采样器（用于 Greedy、Top-P、Top-K 等解码策略）
        # 用于缓存活跃请求的中间状态（以 req_id 为 key）
        self.requests: dict[int, CachedRequestState] = {}

        # ==================== 5. 预热、显存分配与优化 ====================
        # 模型预热（Warmup）：执行一次模拟前向传播，触发 CUDA 内核初始化、显存池预热，
        # 同时测量模型激活值峰值显存占用，为下一步计算可用 KV Cache 显存做准备
        self.warmup_model()
        # 根据剩余可用 GPU 显存，预分配 PagedAttention 所需的连续 KV Cache 显存池
        self.allocate_kv_cache()

        # 初始化 CPU 卸载工作器（如果配置了 CPU KV Cache 块，用于在显存不足时将冷数据换出到内存）
        self.kv_worker = None
        if config.cpu_kv_blocks:
            self.kv_worker = CPUOffloadingWorker(
                self.kv_cache, config.cpu_kv_blocks, self.world_size
            )

        # 如果未强制启用 Eager 模式，则针对常见的 batch size 捕获 CUDA Graph
        # 这能显著降低解码阶段（Decode）频繁发射小算子的 CPU 调度开销
        if not self.enforce_eager:
            self.capture_cudagraph()

        # ==================== 6. 恢复默认张量环境 ====================
        # 模型构建和显存预分配已完成，将默认设备和精度恢复回 CPU 和原 dtype，防止影响后续普通张量创建
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # ==================== 7. 多进程共享内存初始化与子进程事件循环 ====================
        # 仅在多卡张量并行（world_size > 1）时启用共享内存（SharedMemory）用于进程间高速传递指令/数据
        if self.world_size > 1:
            if rank == 0:
                # 主进程负责创建名为 "nanovllm"、大小为 1MB (2**20 字节) 的共享内存块
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                # 阻塞等待所有子进程到达此处（确保共享内存已创建完毕，子进程再去 attach）
                dist.barrier()
            else:
                # 子进程先在 barrier 处等待，确保 rank 0 已经成功创建了共享内存
                dist.barrier()
                # 连接到主进程创建的共享内存块
                self.shm = SharedMemory(name="nanovllm")
                # 子进程进入死循环（事件循环），持续等待 rank 0 通过 Event/SharedMemory 下发推理指令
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
        """构建当前 batch 的块表（block_tables）张量，并异步传输至 GPU。

        在 PagedAttention 中，每个请求的 KV Cache 被切分成多个逻辑块（logical block），
        并分散存储在显存池的不同物理块（physical block）中。block_tables 充当“页表”，
        记录了 batch 内每个请求的逻辑块索引到物理块 ID 的映射关系，供 Attention 算子读取历史 KV。

        Args:
            batch (list[ScheduledRequest]): 当前调度步需要执行的请求列表。

        Returns:
            torch.Tensor: 二维块表张量，形状为 [batch_size, max_num_blocks]，
                位于 GPU，dtype=int32。空缺位置使用 -1 填充。
        """
        # 找出当前 batch 中所有请求所占用的最大物理块数量，用于将不同长度的 block_ids 对齐成矩形矩阵
        max_len = max(len(request.block_ids) for request in batch)

        # 遍历每个请求，在其 block_ids 末尾补 -1（padding），使所有行的长度均等于 max_len
        # 注意：-1 作为无效块占位符，Attention 算子会根据 context_lens 判断实际有效块数，不会访问 -1 索引
        block_tables = [
            request.block_ids + [-1] * (max_len - len(request.block_ids))
            for request in batch
        ]

        # 先在 CPU 锁页内存（pin_memory=True）创建 int32 张量，再通过 non_blocking=True 异步拷贝到 GPU
        # 这样可以实现 CPU 准备数据与 GPU 计算的重叠，降低主机到设备（H2D）的传输延迟
        return torch.tensor(block_tables, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True)
    
    def prepare_inputs(self, batch: list[ScheduledRequest], use_varlen: bool):
        """为模型前向推理准备输入张量及注意力机制（Attention）所需的上下文信息。

        该方法主要服务于基于 PagedAttention 的 LLM 推理引擎，完成以下工作：
        1. 将 batch 中所有请求的 token 展平（flatten）并拼接成一维数组。
        2. 计算每个新 token 对应的位置编码索引（positions）。
        3. 计算每个新 token 在物理 KV Cache 中的写入位置（slot_mapping）。
        4. 按需构建块表（block_tables），并将数据异步传输至 GPU。
        5. 根据是否使用变长注意力（FlashAttention varlen）设置全局上下文（context）。

        Args:
            batch (list[ScheduledRequest]): 当前调度步（step）需要执行的请求列表。
            use_varlen (bool): 是否使用变长注意力模式。
                - True: 通常用于 Prefill（预填充）或 Chunked Prefill（分块预填充）阶段，
                允许 batch 内各请求的 query 长度不同。
                - False: 通常用于 Decode（解码）阶段，batch 内每个请求通常只生成 1 个新 token。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 
                - input_ids: 拼接后的一维 token ID 张量，位于 GPU，dtype=int64。
                - positions: 拼接后的一维位置索引张量，位于 GPU，dtype=int64。
        """
        input_ids = []     # 展平后的输入 token ID 列表
        positions = []     # 展平后的 token 位置索引列表（用于 RoPE 等位置编码）
        slot_mapping = []  # 每个输入 token 映射到物理 KV Cache 槽位（slot）的索引列表
        context_lens = []  # 每个请求截至当前步的总上下文长度（历史缓存长度 + 本次新 token 长度）
        block_size = self.block_size  # 每个 KV Cache 物理块（block）能容纳的 token 数量

        for request in batch:
            # 当前请求本次待处理 token 在完整序列中的起始位置（即已缓存的 token 数量）
            start = request.start
            # 当前请求处理完本次 token 后的结束位置（即总上下文长度）
            end = start + len(request.token_ids)

            # 将本次需要计算的 token ID 和它们在序列中的绝对位置追加到全局列表中
            input_ids.extend(request.token_ids)
            positions.extend(range(start, end))
            context_lens.append(end)

            # 若未分配物理块（例如模型 warmup 预热阶段），跳过 slot_mapping 的计算
            if not request.block_ids:    # warmup
                continue

            # 计算本次 [start, end) 范围内的 token 跨越了哪些逻辑块（block_idx）
            # 使用 (end - 1) // block_size 确保当 end 恰好是 block_size 整数倍时不会多算一个空块
            for block_idx in range(start // block_size, (end - 1) // block_size + 1):
                # 该逻辑块在完整序列中的起始 token 位置
                block_start = block_idx * block_size
                # 通过 block_ids 找到对应的物理块 ID，并计算该物理块在显存池中的起始槽位索引
                slot_start = request.block_ids[block_idx] * block_size
                # 计算当前块内第一个需要写入的槽位偏移（处理起始块可能只写入后半部分的情况）
                first_slot = slot_start + max(start - block_start, 0)
                # 计算当前块内最后一个需要写入的槽位偏移（开区间，处理末尾块可能只写入前半部分的情况）
                last_slot = slot_start + min(end - block_start, block_size)
                # 将该物理块内实际需要写入的连续槽位索引加入 slot_mapping
                slot_mapping.extend(range(first_slot, last_slot))

        # 决定是否需要构建 block_tables（用于 Attention 读取历史 KV Cache）
        block_tables = None
        # 条件 1: not use_varlen -> Decode 阶段，必须通过 block_tables 读取历史 KV Cache
        # 条件 2: sum(context_lens) > len(input_ids) -> 虽然是 varlen 模式，但存在已缓存的历史前缀
        #         （例如 Prefix Caching 或 Chunked Prefill），需要 block_tables 读取历史 KV Cache
        if not use_varlen or sum(context_lens) > len(input_ids):
            block_tables = self.prepare_block_tables(batch)

        # 先在 CPU 锁页内存（pin_memory=True）创建张量，再通过 non_blocking=True 异步拷贝到 GPU，
        # 从而实现 CPU 准备数据与 GPU 计算的重叠，降低数据传输开销
        input_ids = torch.tensor(input_ids, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True)

        if use_varlen:
            # 变长注意力模式（适配 FlashAttention varlen 接口）
            # 每个请求本次的 Query 长度（即待计算的 token 数）
            query_lens = [len(request.token_ids) for request in batch]
            # 计算 Query 的累积序列长度（cumulative sequence lengths），首元素补 0
            # 例如 query_lens=[3, 5] -> cu_seqlens_q=[0, 3, 8]
            cu_seqlens_q = torch.tensor(
                list(accumulate(query_lens, initial=0)), dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)
            # 计算 Key/Value 的累积序列长度（即各请求总上下文长度的累加），首元素补 0
            cu_seqlens_k = torch.tensor(
                list(accumulate(context_lens, initial=0)), dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)

            # 将变长注意力所需的元数据写入全局上下文，供后续 Attention 层前向传播时读取
            set_context(
                True,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max(query_lens, default=0),    # 当前 batch 内最大的 query 长度
                max_seqlen_k=max(context_lens, default=0),  # 当前 batch 内最大的 context 长度
                slot_mapping=slot_mapping,
                block_tables=block_tables,
            )
        else:
            # 定长/Decode 模式（直接使用 PagedAttention，无需累积长度）
            context_lens = torch.tensor(
                context_lens, dtype=torch.int32, device="cpu", pin_memory=True
            ).cuda(non_blocking=True)

            # 将 Decode 阶段所需的上下文信息写入全局上下文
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
        """
        根据调度器下发的 SchedulerOutput，同步更新 Worker（ModelRunner）本地缓存的请求状态字典 self.requests。
        依次处理四类状态变更：已完成、被抢占、全新准入、已缓存（含正常运行与抢占恢复）。
        """
        # ==================== 1. 清理已完成（Finished）的请求 ====================
        # 将上一轮已结束的请求彻底从 Worker 本地状态表中移除，释放内存
        # 使用 pop(req_id, None) 是为了容错（防止重复清理或从未登记过的 req_id 报错）
        for req_id in output.finished_req_ids:
            self.requests.pop(req_id, None)

        # ==================== 2. 重置被抢占（Preempted）的请求状态 ====================
        # 注意：这里不会删除 self.requests[req_id]！
        # 因为被抢占的请求后续还会恢复执行，保留其基础元数据（temperature、num_prompt_tokens 等）
        # 可以避免恢复时重新走全量初始化；只需清空其已失效的 GPU 物理块映射表，并将已计算 token 数归零
        for req_id in output.preempted_req_ids:
            state = self.requests[req_id]
            state.block_ids.clear()
            state.num_computed_tokens = 0

        # ==================== 3. 登记本步全新准入的请求 ====================
        # 对于 Worker 之前从未见过的新请求，根据全量数据 NewRequestData 构建 CachedRequestState
        for data in output.scheduled_new_reqs:
            # 断言校验：确保全新请求不会意外覆盖已有的请求记录
            assert data.req_id not in self.requests
            self.requests[data.req_id] = CachedRequestState(
                token_ids=list(data.prompt_token_ids),       # 拷贝初始 Prompt token ID 列表
                num_prompt_tokens=len(data.prompt_token_ids), # 记录原始 Prompt 长度
                temperature=data.temperature,                # 采样温度
                block_ids=list(data.block_ids),              # 初始分配的 GPU 物理块 ID 列表（含前缀缓存命中块）
                num_computed_tokens=data.num_computed_tokens, # 初始已计算 token 数（命中前缀缓存或 offload 时大于 0）
            )

        # ==================== 4. 更新 Worker 已缓存的请求（正常运行 + 抢占恢复） ====================
        cached = output.scheduled_cached_reqs
        # 使用 strict=True 严格校验五个并行列表长度完全一致，防止按索引配对时发生数据错位
        for req_id, tokens, blocks, start, num_outputs in zip(
            cached.req_ids,              # 已缓存请求 ID 列表
            cached.new_token_ids,        # 上一步新生成的 token（增量）
            cached.new_block_ids,        # 本步新分配的 GPU 物理块 ID（可能为 None）
            cached.num_computed_tokens,  # 本步计算开始前已完成的 token 数（start）
            cached.num_output_tokens,    # 该请求当前已生成的总输出 token 数（用于一致性校验）
            strict=True,
        ):
            state = self.requests[req_id]

            if req_id in cached.resumed_req_ids:
                # 分支 A：刚刚从抢占状态恢复执行的请求
                # 之前被抢占时 block_ids 已被清空，所以这里必须用全量列表进行覆盖重置
                assert blocks is not None
                state.token_ids = list(cached.all_token_ids[req_id])
                state.block_ids = list(blocks)
            else:
                # 分支 B：一直在 running 队列中正常运行的请求
                # 只需在原有记录末尾做增量追加（extend），节省进程间通信开销
                state.token_ids.extend(tokens)
                state.block_ids.extend(blocks or ())

            # 更新当前请求已完成的 token 计算进度
            state.num_computed_tokens = start

            # 一致性断言：校验 Worker 端本地维护的 token 总长度是否与 Scheduler 端严格对齐
            # （总长度 = 原始 Prompt 长度 + 已生成的输出 token 数）
            assert len(state.token_ids) == state.num_prompt_tokens + num_outputs
            
    @torch.inference_mode()
    def execute_model(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
        """
        模型执行入口（运行在 ModelRunner 中），负责在单步前向计算前后协同 KV 卸载工作器（CPUOffloadingWorker）。

        参数:
            output: 当前调度步生成的 SchedulerOutput 调度计划对象。

        返回:
            ModelRunnerOutput | None: rank 0 返回包含采样结果及已完成传输任务 ID 的输出对象；
                                      非 rank 0 子进程通常返回 None。
        """
        # ==================== 1. 未启用 CPU KV Offload 的快速路径 ====================
        worker = self.kv_worker
        if worker is None:
            # 未配置 CPU 卸载工作器时，直接执行标准的批次前向推理与采样
            return self._execute_batch(output)

        # ==================== 2. 前向计算前的 KV 传输同步（flush & loads） ====================
        # 处理本步前向计算前的异步传输依赖：
        # - flush: 同步等待与本步写入/抢占存在冲突的旧 Store（GPU -> Host）任务完成
        # - loads: 发起/等待本步所需的 Load（Host -> GPU）任务，确保目标 KV 数据已就位
        worker.before(output.offload)

        # ==================== 3. 执行模型前向传播与采样 ====================
        # 此时所需的 Host KV 已加载到 GPU，且冲突的旧 Store 已同步完成，可以安全地读写 GPU KV Cache
        result = self._execute_batch(output)

        # ==================== 4. 前向计算后的异步卸载与状态回收（stores & poll） ====================
        # - 异步发起本步新规划的 Store（GPU -> Host）任务
        # - 轮询（poll）并收集已完成的异步传输任务 job_id 列表 done
        # - idle=True（本步没有任何 token 需要计算，可能正在等待远端 KV 加载）时，
        #   worker 通常会适当阻塞/等待以尽快推进并回报已完成的 Load 任务
        done = worker.after(output.offload, idle=output.total_num_scheduled_tokens == 0)

        # ==================== 5. 回传已完成的传输任务 ID ====================
        # 仅在有返回值（通常是主进程 rank 0）时，将已完成的 job_id 列表挂载到结果上，
        # 供上层调度器在 update_from_output() 中释放 Host 锁/唤醒等待远端 KV 的序列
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

    @torch.inference_mode()  # 关闭梯度计算和 autograd 记录，减少显存和 CPU 开销
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config

        # 1. 计算本次需要支持的最大 Batch Size 和每个序列最多占用的 KV block 数
        # 通常 Decode 阶段并发不会无限大，这里将 CUDA Graph 覆盖的上限截断在 512
        max_bs = min(self.config.max_num_seqs, 512)
        # 向上取整：(max_model_len + block_size - 1) // block_size
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 2. 预分配固定地址的静态 Buffer（Static Tensors）
        # CUDA Graph 录制的是内核指针和内存地址，replay 时必须复用同一批显存地址，
        # 因此这里按 max_bs 一次性开好最大空间，不同 bs 直接通过切片 [:bs] 复用前缀。
        # (注：此处默认 default device 为 cuda，所以创建的张量位于 GPU 上)
        input_ids = torch.zeros(max_bs, dtype=torch.int64)        # 当前步输入的 token id
        positions = torch.zeros(max_bs, dtype=torch.int64)        # 每个 token 对应的位置编码索引
        # slot_mapping 记录当前 token 要写入 KV Cache 的物理槽位；填 -1 表示无效/跳过写入（安全占位）
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)     # 每条序列当前的上下文长度
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)  # PagedAttention 页表
        outputs = torch.zeros(max_bs, hf_config.hidden_size)      # 模型前向输出（hidden states）

        # 3. 构造分桶（Bucket）的 Batch Size 列表
        # 小 batch 加密（1, 2, 4, 8）减少 padding 浪费，大 batch 按 16 递增减少图的数量和显存占用
        buckets = [1, 2, 4, 8, *range(16, max_bs, 16)]
        # 过滤掉 >= max_bs 的档位，并强制把 max_bs 本身加到末尾
        self.graph_bs = [bs for bs in buckets if bs < max_bs] + [max_bs]
        self.graphs = {}       # 保存 {bs: CUDAGraph} 的映射
        self.graph_pool = None # 所有 graph 共享的显存池句柄，避免每个 graph 重复申请中间激活显存

        # 4. 从大到小（reversed）遍历每个 bs 进行录制
        # 关键原因：先录制最大的 max_bs，它申请的 graph_pool（中间激活空间）是最大的；
        # 后续更小的 bs 复用这个 pool 时，空间一定够用，不会触发二次扩容或浪费显存。
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()

            # 设置全局上下文：is_prefill=False 表示 Decode 阶段，绑定当前 bs 对应的静态 Buffer 切片
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
            )

            # Warmup（预热）：先正常跑一遍前向
            # 目的：触发 CUDA context 初始化、cuBLAS/Triton kernel 的 JIT 编译/算法选择以及显存分配，
            # 防止这些一次性动作被错误地录进 CUDA Graph 里导致报错。
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup

            # Capture（录制）：在上下文管理器内执行的所有 GPU kernel 发射都会被记录到 graph 中
            # 第二个参数传入 self.graph_pool，实现跨图共享临时显存
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture

            # 如果是第一个录制的图（即最大的 max_bs），提取它的内存池句柄供后续所有小图复用
            if self.graph_pool is None:
                self.graph_pool = graph.pool()

            self.graphs[bs] = graph
            # 等待当前录制相关流上的 GPU 操作全部完成，确保状态干净后再进入下一个 bs
            torch.cuda.synchronize()
            # 清理全局上下文，避免残留的切片引用影响后续执行
            reset_context()

        # 5. 保存所有静态 Buffer 的引用
        # 推理时只需把真实 batch 数据 copy_ 到这些 tensor 的 [:bs] 切片中，
        # 然后调用 self.graphs[target_bs].replay()，最后从 outputs[:bs] 取回结果即可。
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )