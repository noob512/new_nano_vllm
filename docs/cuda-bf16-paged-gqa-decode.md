# CUDA BF16 Paged GQA Decode 实现

目标是给单卡 Qwen3-0.6B 的纯 Decode 批接入 CUDA C++ 算子。首版每请求一个 Query token，`D=128`、`Hq=16`、`Hkv=8`、`Hq/Hkv=2`。Q、K、V 和输出为 BF16，点积、Softmax 和输出累加用 FP32。按 Direct、Split-K、GQA 组内复用的顺序实现。 [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)

## 1. 接入和张量契约

在 `nanovllm/ops/paged_gqa.py` 提供薄封装，在 `csrc/paged_gqa.cpp` 声明并绑定入口，在 `csrc/paged_gqa.cu` 放置 launcher 和 kernel。首版可通过 `torch.utils.cpp_extension.load` 在 Linux CUDA 开发环境构建验证。扩展在模型启动或微基准初始化时加载，首次 CUDA Graph capture 前完成编译和预热。

建议 Python 接口为 `paged_gqa_decode(q, k_cache, v_cache, context_lens, block_tables, softmax_scale)`。在 `Attention.forward` 保留先写 KV 的执行顺序，纯 Decode 分支选择自定义后端或 `flash_attn_with_kvcache`。Prefill 和混合批使用 `flash_attn_varlen_func`。首版设一个显式开关做 A/B，FP16、其他 head dim、不同 GQA 分组比或不支持的布局走 FlashAttention。 [Attention 入口与现有后端](../nanovllm/layers/attention.py)

| 张量 | 形状和类型 | 说明 |
| --- | --- | --- |
| `q` | `[B, Hq, 128]` BF16 | 已经过 Q norm 和 RoPE。CUDA 端用 tensor 的 batch/head stride，要求末维 stride=1。 |
| `k_cache, v_cache` | 各 `[num_pages, P, Hkv, 128]` BF16 | 模型每层的缓存，首版用连续布局。`P` 从张量读，主测默认值 256。 |
| `context_lens` | `[B]` int32 | 连续布局，含本轮刚写入 KV 的 token，从 0 到 length−1 均可见。0 用于 Graph 补齐行。 |
| `block_tables` | `[B, table_width]` int32 | 每行存逻辑页到物理页的映射。末维 stride=1，使用实际行 stride。已分配长度之外可能为 −1 或旧值。 |
| `out` | `[B, 1, Hq, 128]` BF16 | 与当前 `flash_attn_with_kvcache` 的 Decode 返回形状一致，后续模块执行 `flatten(1, -1)`。 |

令 `group=Hq/Hkv`。对请求 `b`、Query head `h`、逻辑 token `t`，按下式定位 cache。地址乘加用足够宽的整数类型，CUDA launcher 可用 int64_t。

```text
kv_head      = h // group
logical_page = t // P
physical_page = block_tables[b * table_row_stride + logical_page]
token_in_page = t % P

cache_offset = (((physical_page * P + token_in_page) * Hkv
                  + kv_head) * D) + d
```

先检查 `t < context_lens[b]`，再读取逻辑页映射和 K/V。有效页 ID 由 BlockManager 保证在池内。比如 P=256、页表行 `[7, 2, -1]`、长度 257 时，token 255 落在物理页 7 的偏移 255，token 256 落在物理页 2 的偏移 0。纯 Decode 的 Query 对应最后一个 token，按这个有效区间读取即可实现 causal 语义。聚合 QK 时只乘一次传入的 `softmax_scale`。 [KV 分配](../nanovllm/engine/model_runner.py) · [BlockManager](../nanovllm/engine/block_manager.py)

C++ 封装检查形状、dtype、同设备和支持的 stride，使用 `CUDAGuard` 和 PyTorch 的当前 CUDA stream 启动。输出由 PyTorch 在 Q 的设备上分配。launch 后检查 CUDA launch 状态。KV 写入与 Decode 读取放在同一 stream，Python 封装根据张量元数据选择后端。调试和单测负责校验设备中实际的 context length 和页表内容。

## 2. Direct kernel

首版用二维 grid `(Hq, B)`，每个 CTA 对应 `(request, q_head)`，每个 CTA 先用 4 个 warp。lane `l` 负责维度 `l, l+32, l+64, l+96`，便于相邻 lane 合并访问。每个 warp 把自己的 Q 分片保存在寄存器，按 `t=warp_id, warp_id+4, ...` 扫描有效 token。每个 token 的 QK 点积通过 warp shuffle 做归约，再把 score 广播给所有 lane。

每个 warp 独立维护 FP32 online softmax 状态 `(m, l, acc)`，其中 `m` 是已遍历 logits 的最大值，`l` 是按 m 平移后的指数和，`acc[d]` 是对应的 V 加权和。以下伪代码可直接映射到 CUDA 寄存器和 shared memory。

```text
length = context_lens[b]
if length == 0:
    write_zero_for_this_head()
    return

m = -inf
l = 0
acc[lane_dims] = 0
for t = warp_id; t < length; t += warps_per_cta:
    k, v = load_paged_kv(b, kv_head, t, lane_dims)
    score = softmax_scale * warp_sum_broadcast(dot(q_lane, k))
    new_m = max(m, score)
    keep = exp(m - new_m) if l > 0 else 0
    add = exp(score - new_m)
    acc = keep * acc + add * v
    l = keep * l + add
    m = new_m

write_warp_state_to_shared(warp_id, m, l, acc)
cta_barrier()
warp_0_merges_nonempty_states_and_stores_bf16()
```

warp state 写入 shared memory 时，用每 warp 的 lane 0 写 m 和 l，每个 lane 写自己的四个 acc 元素。CTA 同步后，warp 0 按下式合并全部非空 warp。所有线程依据相同 length 处理空请求，空请求直接写零。不同 warp 的循环次数可以不同，所有参与的线程都应到达 CTA barrier。

```text
m_global = max(m_part for parts with l_part > 0)
factor[p] = exp(m_part[p] - m_global) for nonempty parts
l_global = sum(factor[p] * l_part[p])
acc_global[d] = sum(factor[p] * acc_part[p, d])
out[d] = bf16(acc_global[d] / l_global)
```

## 3. Split-K 与 GQA 组内复用

### 3.1 增加 Split-K

将 Direct 的扫描区间改成页对齐的分片。CTA grid 为 `(Hq, B, S)`，S 为 launch 选择的 split 数。每请求独立计算 `num_pages=ceil_div(length, P)` 和 `pages_per_split=ceil_div(num_pages, S)`。第 s 片的 token 区间为 `[min(length, s*pages_per_split*P), min(length, (s+1)*pages_per_split*P))`，warp 从分片起点加自身 ID 开始，每次加 CTA warp 数。

第一个 kernel 在 CTA 内合并各 warp 的状态，取合并后的分子和分母直接写 FP32 workspace。每片对应 `m[B,Hq,S]`、`l[B,Hq,S]` 和 `acc[B,Hq,S,D]` 中的一组状态。空片输出 `(-inf, 0, 0)`。第二个 kernel 每 CTA 对应 `(b,h)`，复用 Direct 的合并公式遍历全部 split，最后除以分母并写 BF16。全空时直接写零。workspace 按 `4 × B × Hq × S × (D+2)` 字节预算，每次 launch 写满会被归并读取的槽位。测 S=2/4/8/16，把归并时延和 workspace 开销都纳入结果，再挑选小 batch、长上下文的切换区域。

### 3.2 增加 GQA 组内复用

对 group=2，下一版用每个 CTA 处理 `(request, kv_head[, split])`。同一个 warp 在读到 K/V 分片后，分别计算两个 Q head 的点积、m、l 和 acc。两个 head 各自归一化并写回 `kv_head*2` 和 `kv_head*2+1`。先评估多一组 Q 与 acc 带来的寄存器压力和 occupancy，再用 Nsight Compute 观察实际读流量。向量加载以地址对齐和合并访问检查为前提。只有 profile 显示数据搬运仍有收益空间时，再评估 shared-memory tile 和双缓冲。

### 3.3 选择后端与 Graph 复用

按 GPU、batch bucket 和上下文长度区间记录 Direct、Split-K、GQA 共享版本及 FlashAttention 的实测时延。eager 选择可用 Runner 在构造输入时从 CPU 请求状态算出的最大上下文长度。初版 Graph 在 capture 时为每个 batch bucket 固定后端和 S。需要按上下文长度选择 Graph 时，才扩展成按 batch 和长度区间捕获，用 CPU 元数据选取实例。每次 replay 的 kernel 从固定地址读取当轮 length 和页表。

当前 Runner 为 Graph 分配固定宽度的页表，只覆盖本轮需要的列。补齐行在 replay 前用 `context_lens=0` 和 `slot_mapping=-1` 屏蔽。capture 的预热也用这组值初始化空行，避免多个空行向 KV slot 0 写入。空行在查页表前返回，真实行先检查 length 再读对应列。Split-K workspace 在 capture 时确定形状及地址，可以由相应 Graph 的内存池分配。预热 Direct 与 Split-K 的目标配置，验证 replay 覆盖不同页表和上下文长度。 [Graph 回放与 capture](../nanovllm/engine/model_runner.py)

## 4. 正确性与性能验证

在 PyTorch 参考中按页表 gather 每个请求的有效 K/V 行。用 FP32 计算每个 Query head 对应 KV head 的 scaled dot-product、Softmax 和加权和。参考函数输出 FP32，另计算转成 BF16 后的距离以区分输出舍入。它只用于单测，可以在 CPU 辅助构造页表。

```python
def paged_gqa_reference(q, k_cache, v_cache, lengths, tables, scale):
    batch, query_heads, dim = q.shape
    page_size, kv_heads = k_cache.shape[1:3]
    group = query_heads // kv_heads
    head_to_kv = torch.arange(query_heads, device=q.device) // group
    out = torch.zeros((batch, 1, query_heads, dim),
                      dtype=torch.float32, device=q.device)
    for b, length in enumerate(lengths.tolist()):
        if length == 0:
            continue
        tokens = torch.arange(length, device=q.device)
        pages = tables[b, tokens // page_size].long()
        offsets = tokens % page_size
        keys = k_cache[pages, offsets].float()[:, head_to_kv, :]
        values = v_cache[pages, offsets].float()[:, head_to_kv, :]
        logits = (keys * q[b].float()[None, :, :]).sum(dim=-1) * scale
        weights = logits.softmax(dim=0)
        out[b, 0] = (weights[..., None] * values).sum(dim=0)
    return out
```

| 验证项 | 覆盖与判据 |
| --- | --- |
| 页表与边界 | 长度 0/1/255/256/257/511/512/513，混合长度，物理页打乱，共享已有前缀页，页表尾部填 −1 或旧页号。构造最后一个 token 的 V 明显改变参考输出，覆盖本轮写入。 |
| 数值 | Direct、Split-K 与 GQA 共享版本均对照 FP32 参考和 BF16 FlashAttention。报告最大绝对误差与误差分位数，用相同输入查看各版本差异。全空行应为零。覆盖大 logits、极不均匀分片、空 split 和非连续的 Q batch stride。 |
| 集成 | 固定 token 历史对比 A/B logits。验证纯 Decode 选中自定义算子，混合批使用 varlen。执行多轮 Graph replay，在同一批形状下改变真实行数、物理页 ID、页内长度及跨页位置。 |
| 微基准 | B=1/2/4/8/16/32/64/128，KV 长度 256/1K/4K/8K/16K/32K，长短上下文分组，并加入异构长度。按可用显存取运行子集。以 FlashAttention paged 路径为性能基线，计时区间包含 Split-K 两次 launch。 |
| 端到端 | 固定模型、请求和生成长度，记录是否启用 Graph、实际回放 bucket、纯 Decode TPOT 与输出 tok/s。算子微基准之外再测一次含 KV 写入的 Attention 路径，便于定位改进落点。 |

先使 Direct 在 eager 和 Graph 中通过验证，再把长上下文的小 batch 用于 Split-K 调参。固定 dispatch 规则后，在独立的 batch/长度组合上与 FlashAttention 比较。CUDA Event 在同一 stream 计时，预热后报告 P50/P95、工作区大小与 GPU 型号。当前引擎默认 `max_model_len=4096`，实测更长上下文时要增加引擎配置并核对页池容量。 [引擎配置](../nanovllm/config.py) · [调度和端到端基线前置项](triton-fused-rmsnorm-silu.md#4-验收与测量)
