import os
from dataclasses import dataclass, field
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    """
    推理引擎全局配置类。
    使用 slots=True 可以减少实例内存占用并略微加快属性访问速度。
    """

    model: str  # 本地模型权重目录路径
    max_num_batched_tokens: int = 16384  # 单次前向批处理允许的最大 token 总数
    max_num_seqs: int = 512  # 单次批处理允许的最大并发序列数
    max_model_len: int = 4096  # 模型支持的最大上下文长度（后续会与模型自身上限取较小值）
    gpu_memory_utilization: float = 0.9  # 显存利用率上限（0~1），用于估算可分配的 KV Cache 大小
    tensor_parallel_size: int = 1  # 张量并行大小 (TP)，即切分注意力和词表等层的 GPU 数量
    enforce_eager: bool = False  # 是否强制使用 eager 模式（禁用 CUDA Graph）
    hf_config: AutoConfig | None = None  # 从 HuggingFace 加载的模型原始配置对象
    eos: int = -1  # 结束符 token ID，-1 表示使用模型/分词器默认配置
    kvcache_block_size: int = 256  # PagedAttention 中每个 KV Cache 块包含的 token 数
    num_kvcache_blocks: int = -1  # KV Cache 块数量，-1 表示由引擎根据剩余显存自动计算
    expert_parallel_size: int = 1  # 专家并行大小 (EP)，即切分 MoE 专家的 GPU 数量
    moe_backend: str = "cuda"  # MoE 计算后端："cuda"（融合 kernel）或 "torch"（纯 PyTorch 参考实现）
# 卸载到 CPU 内存的 KV Cache 总容量上限（单位：字节）。
    # 该数值为所有张量并行（TP, Tensor Parallel）rank 的总和，设置为 0 表示关闭 KV Cache 卸载功能。
    kv_offload_bytes: int = 0            # all TP ranks together, 0 = off

    # 是否仅卸载 Prompt（输入提示词 / Prefill 阶段）产生的 KV Cache。
    # 若为 True，则只卸载输入上下文的 KV Cache（通常适合长上下文/多轮对话前缀复用场景）；
    # 若为 False，则 Decode 阶段新生成的 KV Cache 也会一并参与卸载。
    offload_prompt_only: bool = True

    # 强制限制 GPU 上可保留的 KV Cache 块（Block）数量上限（仅用于测试或调试）。
    # 设置为 0 表示由引擎根据可用显存自动计算分配。
    kv_gpu_block_cap: int = 0            # test only, 0 = automatic

    # 根据 kv_offload_bytes 及单个 KV 块大小在初始化后（如 __post_init__ 中）自动计算出的 CPU KV Cache 块总数量。
    # 禁止通过构造函数直接传入（init=False），默认值为 0。
    cpu_kv_blocks: int = field(init=False, default=0)

    def __post_init__(self):
        """dataclass 初始化完成后自动执行的基础检查与衍生字段设置。"""
        # 确保指定的模型路径是一个真实存在的本地目录
        assert os.path.isdir(self.model)
        # KV Cache 块大小必须为 256 的整数倍（通常与底层 kernel 分块对齐要求有关）
        if self.kv_offload_bytes < 0 or self.kv_gpu_block_cap < 0:
            raise ValueError("KV budgets must be non-negative")
        assert self.kvcache_block_size % 256 == 0
        # 限制 TP 大小在 1~8 之间（通常对应单机最多 8 张 GPU）
        assert 1 <= self.tensor_parallel_size <= 8

        # 从本地目录加载 HuggingFace 的 config.json
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 实际使用的最大序列长度不能超过模型位置编码本身支持的上限
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

        # 如果是 Qwen3-MoE 模型，执行专门的 MoE 配置合法性校验
        if self.hf_config.model_type == "qwen3_moe":
            self.validate_moe()
        # 非 Qwen3-MoE 模型目前不支持开启专家并行 (EP > 1)
        elif self.expert_parallel_size != 1:
            raise ValueError("Expert parallelism requires a Qwen3-MoE checkpoint")

    def validate_moe(self):
        """针对 Qwen3-MoE 架构校验并行切分策略、模型结构与计算后端约束。"""
        hf = self.hf_config
        tp = self.tensor_parallel_size
        ep = self.expert_parallel_size

        # 1. 并行策略约束：目前 EP 只能为 1（专家不切分/复制）或等于 TP（与 TP 复用同一组进程组）
        if ep not in (1, tp):
            raise ValueError("expert_parallel_size must be 1 or tensor_parallel_size")

        # 2. 专家数量与 top-k 约束：总专家数必须能被 EP 整除，且 top_k 需在 [1, num_experts] 范围内
        if hf.num_experts % ep or not 1 <= hf.num_experts_per_tok <= hf.num_experts:
            raise ValueError("Invalid expert partition or top-k")

        # 3. 注意力头切分约束：Q 头数和 KV 头数都必须能被 TP 整除
        if any(size % tp for size in (hf.num_attention_heads, hf.num_key_value_heads)):
            raise ValueError("TP must divide the Q heads and KV heads")

        # 4. 词表切分约束：vocab_size 必须能被 TP 整除
        if hf.vocab_size % tp:
            raise ValueError("TP must divide vocab_size")

        # 5. MoE 结构约束：要求稀疏步长 >= 1 且激活函数必须是 SiLU（与 SwiGLU 实现对应）
        if hf.decoder_sparse_step < 1 or hf.hidden_act != "silu":
            raise ValueError("Qwen3-MoE requires a positive sparse step and SiLU")

        # 6. 注意力机制约束：当前实现的 Qwen3-MoE 路径仅支持无偏置 (bias-free) 且无滑动窗口的全局注意力
        if hf.attention_bias or getattr(hf, "sliding_window", None):
            raise ValueError("This Qwen3-MoE path requires bias-free full attention")

        # 7. 后端名称校验
        if self.moe_backend not in ("cuda", "torch"):
            raise ValueError("moe_backend must be 'cuda' or 'torch'")

        # 8. CUDA 融合后端的硬件/实现约束
        if self.moe_backend == "cuda":
            import torch

            # 兼容不同版本 transformers 对 dtype 字段的命名差异
            dtype = hf.dtype if hasattr(hf, "dtype") else getattr(hf, "torch_dtype", None)
            # 当前自定义 CUDA MoE kernel 仅支持 BF16 权重
            if dtype != torch.bfloat16:
                raise ValueError("CUDA MoE requires BF16 weights. Use moe_backend='torch' for other dtypes.")

            # hidden_size (H) 和 moe_intermediate_size (I) 必须能被 16 整除（满足 Tensor Core/向量化访存对齐），
            # 且每张卡上的本地专家数 (num_experts // ep) 不能超过 256
            if hf.hidden_size % 16 or hf.moe_intermediate_size % 16 or hf.num_experts // ep > 256:
                raise ValueError("CUDA MoE requires H and I divisible by 16 and at most 256 local experts")

        # 9. PyTorch 参考后端的特殊处理
        if self.moe_backend == "torch":
            # 纯 PyTorch 参考实现使用了 torch.where 等依赖数据的动态索引操作，
            # 无法被 CUDA Graph 静态捕获，因此强制开启 eager 模式
            self.enforce_eager = True