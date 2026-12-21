# Triton Add + RMSNorm 与 SiLU × Mul 实现

以单卡 Qwen3-0.6B BF16 为首个接入目标。模型的 hidden size 为 1024，MLP intermediate size 为 3072。Decode 的矩阵行数等于批内请求数，Prefill 和混合批的行数等于当前步参与前向的 token 数。两项优化均以仓库当前的 `torch.compile` 路径为性能基线。 [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Qwen3 模型](../nanovllm/models/qwen3.py)

## 1. 接入位置

| 入口 | 首版改动 | 对照路径 |
| --- | --- | --- |
| `RMSNorm.forward` | 在 `residual` 存在且满足快路径条件时调用 `fused_add_rms_norm(x, residual, self.weight, self.eps)` | 现有 `add_rms_forward` 和无 residual 时的 `rms_forward` |
| `SiluAndMul.forward` | 对满足快路径条件的投影结果调用 `fused_silu_and_mul(x)` | 把现有编译实现保留为单独方法供回退和 A/B 对照 |
| `Qwen3DecoderLayer` 和 `Qwen3MLP` | 从现有模块调用点自动进入快路径 | 用相同权重、输入和历史 token 做端到端对照 |

首版把 kernel 和薄封装放在各自的 layer 文件。Python 分发放在 `@torch.compile` 方法外，按 shape、dtype、device 和 stride 判断。快路径用于推理，接收同一 CUDA 设备上的连续 BF16 张量。Add + RMSNorm 要求 x 与 residual 形状相同，norm 权重是一维连续向量。空批直接构造形状正确的空输出。需要 autograd 的调用及其他布局、dtype 或设备复用原方法，避免为调用快路径隐式复制张量。外层 `forward` 保持原签名。基准用后端开关做 A/B，在建模或 capture 前选定后端。 [RMSNorm](../nanovllm/layers/layernorm.py) · [SiluAndMul](../nanovllm/layers/activation.py)

## 2. Add + RMSNorm

### 数值和张量契约

- 输入为 `x[M, H]`、`residual[M, H]`、`weight[H]` 和 `eps`。返回 `(normalized[M, H], residual_out[M, H])`，两份输出均为 BF16。
- FP32 残差和用于求均方。`residual_out` 由同一残差和独立转为 BF16，供下一子层使用。
- 归一化结果先转 BF16，再与 `weight` 相乘，最后以 BF16 写出。输入 `x` 和 `residual` 仍由调用方持有，首版为两项输出分别分配张量。
- 首层无 residual 的调用和 Q/K 头归一化走已有 `rms_forward`。层间 residual 与最终 norm 调用覆盖融合分支。 [模型调用点](../nanovllm/models/qwen3.py) · [现有数值路径](../nanovllm/layers/layernorm.py)

```python
def add_rms_reference(x, residual, weight, eps):
    summed = x.float() + residual.float()
    inv_rms = torch.rsqrt(summed.square().mean(dim=-1, keepdim=True) + eps)
    normalized = (summed * inv_rms).to(x.dtype)
    return normalized * weight, summed.to(x.dtype)
```

### Kernel 草稿

每个 Triton program 负责一行。归约宽度取 `triton.next_power_of_2(H)`，mask 以 H 为界，均值除以实际 H。封装可以合并连续张量的前导维为 M，创建与输入 shape 一致的输出。

```python
import triton
import triton.language as tl


@triton.jit
def add_rms_kernel(
    X, Residual, Weight, Y, ResidualOut,
    H: tl.constexpr, BLOCK_H: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_H)
    valid = col < H
    offset = row * H + col

    x = tl.load(X + offset, mask=valid, other=0).to(tl.float32)
    residual = tl.load(Residual + offset, mask=valid, other=0).to(tl.float32)
    weight = tl.load(Weight + col, mask=valid, other=0).to(tl.float32)
    summed = x + residual
    inv_rms = tl.rsqrt(tl.sum(summed * summed, axis=0) / H + EPS)

    normalized_bf16 = (summed * inv_rms).to(tl.bfloat16)
    result = normalized_bf16.to(tl.float32) * weight
    tl.store(Y + offset, result, mask=valid)
    tl.store(ResidualOut + offset, summed, mask=valid)
```

启动 `grid=(M,)`，H=1024 时从 `num_warps=4` 起测。`Y` 和 `ResidualOut` 的指针元素类型都是 BF16，`tl.store` 完成输出转换。对比 `num_warps=1/2/4/8` 对小批延迟和大批带宽的影响。参考函数显式保留舍入点，同时记录当前编译路径的结果。

## 3. SiLU × Mul

`gate_up_proj` 输出 `x[M, 2I]`，每行前 I 个元素是 gate，后 I 个元素是 up。首版读取这两段并直接写 `y[M, I]`。显式保留 eager 路径中 SiLU 结果的 BF16 舍入，再以 FP32 做乘法并写回 BF16。编译路径的中间舍入由实际构图决定，测试时保留 PyTorch eager 和当前 `torch.compile` 两份对照。 [MLP 投影顺序](../nanovllm/models/qwen3.py) · [现有激活实现](../nanovllm/layers/activation.py)

```python
def silu_and_mul_reference(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


@triton.jit
def silu_and_mul_kernel(X, Y, M, I: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < M * I
    row = index // I
    col = index % I
    gate_offset = row * (2 * I) + col

    gate = tl.load(X + gate_offset, mask=valid, other=0).to(tl.float32)
    up = tl.load(X + gate_offset + I, mask=valid, other=0).to(tl.float32)
    silu_bf16 = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(Y + index, silu_bf16.to(tl.float32) * up, mask=valid)
```

封装验证末维是正偶数，用 `I=x.shape[-1] // 2` 和 `M=x.numel() // (2*I)` 计算 `grid=(triton.cdiv(M*I, BLOCK),)`。从 `BLOCK=256, num_warps=4` 开始，实测 128/256/512/1024。M 作为普通参数传入，I 和 BLOCK 作为编译期常量。连续输出形状为 `(*x.shape[:-1], I)`。

## 4. 验收与测量

| 验证项 | 覆盖与判据 |
| --- | --- |
| 算子正确性 | M=1/2/8/32/128/512/1024/4096，主测 H=1024、I=3072，补 H=1000、I=1031 验证尾部 mask。比较显式舍入参考和当前编译后端的最大绝对误差、误差分位数与 BF16 ULP 差。残差输出逐元素核对，覆盖 x 与 residual 接近抵消、全零行、SiLU 饱和区及跨 tile 的最后一行。 |
| 接口回归 | 校验输出 shape、dtype、device 和连续性，核对两个 norm 输出的次序及输入张量内容，覆盖空批、非连续输入或其他 dtype 的回退。用固定 token 历史对齐采样前 logits。 |
| CUDA Graph | 分别预热 Triton 和 `torch.compile` 的实际 shape，再 capture。用相同地址更新输入内容，比较多次 replay 与 eager 输出。 |
| 算子计时 | CUDA Event 计时，预热到编译完成，每个计时窗口重复启动多次并求单次耗时。Decode 小批和 Prefill 大批分开报告，分别给出 eager launch 和 Graph replay 的 P50/P95。 |
| 端到端 | 对比基线、仅 RMSNorm、仅 SiLU、两者同时启用。固定模型、输入、采样参数、token budget 与 Graph 设置，采集 TTFT、TPOT、实际生成 tok/s。用长短请求交错到达的负载覆盖混合批。 |

有效带宽用逻辑读写字节除以实测时间。Add + RMSNorm 计 x、residual 和每行 weight 的读取及两个输出的写入，即 `10 × M × H` 字节。SiLU × Mul 计两份输入和一份输出，即 `6 × M × I` 字节。实际 DRAM 带宽和硬件峰值利用率用 Nsight Compute 计数。当前 `bench.py` 报告总吞吐。TTFT 从请求提交计至首 token，TPOT 可按每请求 `(结束时间 − 首 token 时间) / (输出 token 数 − 1)` 计算，聚合时排除只生成一个 token 的请求。 [现有 benchmark](../bench.py)

端到端验证前，确认当前混合调度分支的 `Scheduler.add()` 已注册请求、`Scheduler` 已初始化 `max_model_len`、`LLMEngine.generate()` 已按三项接收 `step()` 返回值。算子微基准直接调用两个 layer 模块。 [Scheduler](../nanovllm/engine/scheduler.py) · [LLMEngine](../nanovllm/engine/llm_engine.py)
