"""Qwen3-MoE 模型实现（包括 ALEA-R4）。保留与 HuggingFace 一致的参数路径，以便直接复用权重加载器。"""

from functools import partial

from transformers import Qwen3MoeConfig

from nanovllm.layers.fused_moe import FusedMoE
from nanovllm.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM


class Qwen3MoeDecoderLayer(Qwen3DecoderLayer):
    """
    Qwen3-MoE 解码器层，继承自标准的 Qwen3DecoderLayer。
    根据当前层索引和配置，动态决定这一层是使用 FusedMoE（稀疏层）还是普通的 Qwen3MLP（密集层）。
    """

    def __init__(
        self,
        config: Qwen3MoeConfig,
        layer_idx: int,
        *,  # 星号表示后面的参数必须以关键字参数形式传入
        expert_parallel_size: int,
        moe_backend: str,
    ):
        # 判断当前层是否为稀疏 MoE 层，需要同时满足两个条件：
        # 1. layer_idx 不在强制使用普通 MLP 的层列表 (mlp_only_layers) 中
        #    （如果 mlp_only_layers 为 None，则用空列表 [] 兜底）
        # 2. (layer_idx + 1) 能被稀疏步长 decoder_sparse_step 整除
        #    例如：step=1 时所有层（除 mlp_only_layers 外）都是 MoE；
        #          step=2 时第 1、3、5... 层（即第 2、4、6... 层）是 MoE。
        sparse = (
            layer_idx not in (config.mlp_only_layers or [])
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )

        # 如果是稀疏层，就实例化 FusedMoE；否则设为 None，
        # 交给父类 Qwen3DecoderLayer 自动回退创建默认的普通 Qwen3MLP
        mlp = FusedMoE(config, expert_parallel_size, moe_backend) if sparse else None

        # 调用父类初始化：保留注意力层、LayerNorm 等结构不变，仅替换 mlp 模块
        super().__init__(config, mlp=mlp)


class Qwen3MoeForCausalLM(Qwen3ForCausalLM):
    """
    Qwen3-MoE 因果语言模型（顶层模型类），继承自标准的 Qwen3ForCausalLM。
    通过向父类注入自定义的单层构造函数 (layer_factory)，复用整套模型骨架和权重路径命名。
    """

    def __init__(
        self,
        config: Qwen3MoeConfig,
        expert_parallel_size: int = 1,
        moe_backend: str = "cuda",
    ):
        # 使用 partial 偏函数提前绑定 config、expert_parallel_size 和 moe_backend
        # 这样得到的新函数 layer 只需要传入 layer_idx 就能创建一个 Qwen3MoeDecoderLayer，
        # 例如调用 layer(0) 就等价于：
        # Qwen3MoeDecoderLayer(config, 0, expert_parallel_size=..., moe_backend=...)
        layer = partial(
            Qwen3MoeDecoderLayer,
            config,
            expert_parallel_size=expert_parallel_size,
            moe_backend=moe_backend,
        )

        # 将这个层工厂函数传给父类 Qwen3ForCausalLM，
        # 父类在循环创建 num_hidden_layers 层时，会逐层调用 layer_factory(layer_idx)
        super().__init__(config, layer_factory=layer)