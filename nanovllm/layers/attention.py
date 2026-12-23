import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    """
    PagedAttention 注意力模块：
    负责将当前步计算出的 K、V 写入全局 KV Cache，并根据当前是 Prefill 还是 Decode 阶段
    调用对应的 FlashAttention 算子完成注意力计算。
    """

    def __init__(
        self,
        num_heads: int,      # Query 的注意力头数（Q heads）
        head_dim: int,       # 每个注意力头的维度
        scale: float,        # Softmax 缩放因子，通常为 1 / sqrt(head_dim)
        num_kv_heads: int,   # Key/Value 的注意力头数（支持 GQA/MQA，num_kv_heads <= num_heads）
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # 初始占位为空张量：
        # 在引擎完成显存 profiling 并执行 allocate_kv_cache() 之前，这里没有实际显存；
        # 正式分配后会将其绑定为该层在全局 KV Cache 大张量上的视图（view）。
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 获取当前前向步的全局执行上下文（包含 is_prefill、slot_mapping、block_tables、cu_seqlens 等元数据）
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # 1. 写入当前步的 KV Cache
        # numel() 判断用于保护 warmup / profiling 阶段：此时 KV Cache 尚未分配（为空张量），跳过写入。
        # 正常推理时，store_kvcache 会依据 slot_mapping，把当前扁平化的 k、v 原地写进物理槽位。
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        # 2. 根据执行阶段选择对应的 FlashAttention 计算路径
        if context.is_prefill:
            # --- Prefill 阶段（处理变长序列，支持扁平化输入） ---
            if context.block_tables is not None:    # prefix cache / chunked prefill 场景
                # 存在历史命中的 KV 块，需要读取完整的 KV Cache；
                # 直接将源张量切换为全局 k_cache、v_cache（配合下方 block_table 参数按页表索引读取）。
                k, v = k_cache, v_cache

            # 调用变长 FlashAttention：
            # - 无 prefix cache 时：block_tables 为 None，直接用刚算出来的局部 q, k, v 计算，省去读 cache 开销。
            # - 有 prefix cache 时：block_tables 不为 None，从 k_cache/v_cache 中按页表读取历史 + 当前的全部 KV。
            o = flash_attn_varlen_func(
                q, k, v,
                max_seqlen_q=context.max_seqlen_q,      # 当前 batch 中最长的 Query 序列长度
                cu_seqlens_q=context.cu_seqlens_q,      # Query 累积序列长度，用于在扁平化张量中切分各请求
                max_seqlen_k=context.max_seqlen_k,      # 当前 batch 中最长的 Key/Value 序列长度
                cu_seqlens_k=context.cu_seqlens_k,      # Key/Value 累积序列长度
                softmax_scale=self.scale,
                causal=True,                            # 开启因果掩码（每个 token 只能看到自己及之前的 token）
                block_table=context.block_tables,       # PagedAttention 物理块页表（无 cache 复用时为 None）
            )
        else:
            # --- Decode 阶段（每条序列当前步只生成 1 个新 token） ---
            # q 原本形状为 [batch_size, num_heads, head_dim]；
            # flash_attn_with_kvcache 期望的 Query 形状为 [batch_size, seqlen_q, num_heads, head_dim]，
            # 因此通过 unsqueeze(1) 补出 seqlen_q = 1 这一维。
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),                         # [bs, 1, num_heads, head_dim]
                k_cache,                                # 全局物理 Key Cache
                v_cache,                                # 全局物理 Value Cache
                cache_seqlens=context.context_lens,     # 每条序列当前在 KV Cache 中的有效总长度
                block_table=context.block_tables,       # 每条序列的逻辑块 -> 物理块映射表
                softmax_scale=self.scale,
                causal=True,
            )
        return o
