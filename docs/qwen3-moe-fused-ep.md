# 从 Dense nano-vLLM 开始，给 ALEA-R4 添加 CUDA FusedMoE 与专家并行

**起点是当前工作区。** [ModelRunner](../nanovllm/engine/model_runner.py) 直接构造 `Qwen3ForCausalLM(hf_config)`，[Qwen3DecoderLayer](../nanovllm/models/qwen3.py) 固定使用 `Qwen3MLP`。仓库已具备 Chunked Prefill、混合调度、Paged KV、TP 和 Decode CUDA Graph。下文新增的 MoE 文件都需要自己创建。请保留工作区现有的调度改动，单独检出最早的 Git 提交会缺少它们。

**最终目标**　在 `nanovllm/models/` 下增加 `qwen3_moe.py`，通过 HF 的 `model_type` 选择模型。单卡运行完整专家，双卡时用 TP 切 Attention、EP 切专家。使用原始 BF16 权重，专家计算用 CUDA C++。引擎现有的 [KV 写入](../nanovllm/layers/attention.py) 和 `torch.compile` 仍使用各自的实现，无需改写 Attention。

| 里程碑 | 需要完成的步骤 | 在 GPU 上检查什么 |
| --- | --- | --- |
| 跑通模型结构 | 1–5 | Torch GPU 参考路径可以加载 32 层并生成 token |
| 接入 CUDA FusedMoE | 6–8 | 固定相同路由，分组 GEMM 和单行 GEMV 对照参考输出 |
| 启动双卡 EP | 9 | 每卡 24 个专家，分片归并与复制专家对齐 |
| 接回调度和 Graph | 10–11 | 混合批、纯 Decode、Graph 数值与端到端性能 |

**按文件查找代码**　建议每完成一行就核对下一节的接口，再继续输入。

| 顺序 | 写入位置 | 操作 |
| --- | --- | --- |
| [2](#stage-2) | `nanovllm/layers/fused_moe.py` | 新建。Router、Torch GPU 参考、专家分片与归并 |
| [3](#stage-3) | `nanovllm/config.py`、`nanovllm/models/qwen3.py` | 修改现有文件 |
| [3](#stage-3) | `nanovllm/models/qwen3_moe.py`、`nanovllm/models/__init__.py` | 新建。独立模型和选择入口 |
| [4](#stage-4) | `nanovllm/utils/loader.py`、`nanovllm/engine/model_runner.py` | 替换加载器，局部修改 Runner |
| [5](#stage-5) | `example_moe.py` | 新建。自然续写与固定历史两种模式 |
| [6](#stage-6) | `nanovllm/layers/csrc/moe_kernels.cuh` | 新建。按顺序合并四段代码 |
| [7](#stage-7) | `nanovllm/layers/csrc/moe.cu`、`nanovllm/layers/cuda_moe.py`、`pyproject.toml` | 新建前两个文件，修改打包配置 |
| [8](#stage-8) / [9](#stage-9) | `check_moe_gpu.py`、`example_moe.py` | 新建单层检查脚本，再用第 5 步入口跑双卡 |
| [10](#stage-10) / [11](#stage-11) | `compare_logits.py`、`bench_moe.py` | 新建。数值和性能分开测量 |

**阅读方式**　所有路径相对 `nano-vllm/`。标为“新建”或“替换全文”的代码块可以直接复制。“修改”的 `diff` 只改标出的行，保留上下文。也可将各段 diff 单独保存为临时补丁，在项目根目录先执行 `git apply --check 文件名.patch` 再执行 `git apply 文件名.patch`。每段只应用一次。教程没有提前把代码写入引擎，所有验收命令留给 GPU 环境执行。

<a id="stage-1"></a>

## 1. 确认模型接口与设备条件

目标为 [alea-institute/alea-r4-3B-A0.7B-Base](https://huggingface.co/alea-institute/alea-r4-3B-A0.7B-Base)。[配置](https://huggingface.co/alea-institute/alea-r4-3B-A0.7B-Base/blob/d45638f4b530fd15757c6864dfef0552c552977a/config.json) 和权重给出了 Router 与各专家的参数。FusedMoE 是引擎执行这些矩阵的方式。

| 参数 | 数值 | 直接影响 |
| --- | --- | --- |
| 模型类别 | `qwen3_moe`，`Qwen3MoeForCausalLM` | 以配置分派，路径名可自由选择 |
| 层数、H | 32、1280 | 每层输入输出都是 `[T,1280]` |
| E、K、I | 48、6、512 | 全局专家数、每行 Top-K、每个专家的中间宽度 |
| 稀疏规则 | `decoder_sparse_step=1`，`mlp_only_layers=[]` | 全部 32 层使用 MoE |
| Q 头、KV 头、head_dim | 16、8、128 | Q 宽 2048，K/V 各宽 1024。必须使用显式 head_dim，`1280//16` 会算成 80 |
| 词表、位置上限 | 32768、4096 | 共享 embedding 和 LM Head，先用 1024 的运行上限 |
| 计算规则 | SiLU、`norm_topk_prob=true` | 选中后归一化，down 投影之后乘路由权重 |

使用 Linux、Python 3.10–3.12、支持 BF16 的 SM80 或更新 NVIDIA GPU。先安装相互匹配的 CUDA PyTorch、FlashAttention、CUDA Toolkit（含 nvcc）、NCCL 和 C++17 编译器。以下命令用 Bash，单层参考使用 Transformers 4.57.3 的接口。

```bash
cd /path/to/nano-vllm
export MODEL=../models/ALEA-R4-3B-A0.7B-Base
python -m pip install "transformers==4.57.3" "huggingface_hub>=0.34,<1" safetensors xxhash numpy tqdm ninja
python -m pip install -e . --no-deps
nvcc --version
python -c "import torch, flash_attn, triton; print(torch.version.cuda, torch.cuda.get_device_capability(), torch.cuda.device_count(), torch.distributed.is_nccl_available())"
```

工作区的 `../models/ALEA-R4-3B-A0.7B-Base` 已有模型。迁移到 GPU 主机时复制完整目录，或在该主机下载固定版本。

```bash
hf download alea-institute/alea-r4-3B-A0.7B-Base \
  --revision d45638f4b530fd15757c6864dfef0552c552977a \
  --local-dir "$MODEL"
```

完整权重约 6.18 GiB。A0.7B 描述每个 token 激活的参数量，单卡仍要持有全部专家。BF16 KV 每个 token 占 `2 × 32 × 8 × 128 × 2 = 128 KiB`，每个 256-token 页占 32 MiB，TP=2 时每卡每页占 16 MiB。单卡 8 GiB 可能放不下整模和运行时开销，可先做第 8 步单层测试，再直接使用第 9 步的 TP=2、EP=2。

### 对照 vLLM 阅读

本地 vLLM 参考版本为 `238cb2b191`。保留下面的数据流，不需要安装或导入 vLLM。

| vLLM 中的实现 | 本文写到哪里 |
| --- | --- |
| [Qwen3MoeSparseMoeBlock](../../vllm/vllm/model_executor/models/qwen3_moe.py) | 第 3 步的独立模型类，复用原 Qwen3 注意力与残差 |
| [FusedTopKRouter](../../vllm/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py) | 第 2 步 `select_experts`，用 PyTorch GPU 算子完成 |
| [moe_align_block_size](../../vllm/vllm/model_executor/layers/fused_moe/moe_align_block_size.py) | 第 6 步 `align_routes`，只为本地专家分配行块 |
| [W13、激活、W2、moe_sum 的执行顺序](../../vllm/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) | 第 6–7 步手写 CUDA，激活融合进第一阶段 |

这里对齐的是普通 Top-K、无共享专家、输出侧加权的计算语义。省去多后端工厂、冗余专家和负载均衡。路由权重、归并精度、并行通信算法及算子分块可能与某个 vLLM 后端不同，不承诺逐位相同。

<a id="stage-2"></a>

## 2. 先定义 Router、专家权重和 GPU 参考实现

**新建 `nanovllm/layers/fused_moe.py`**。先读 `select_experts` 与 `torch_experts`，再读模块构造和 forward。CUDA 分支是延迟导入，第 7 步前用 `moe_backend="torch"` 即可运行。


```python
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def select_experts(logits: torch.Tensor, top_k: int, renormalize: bool):
    probabilities = logits.float().softmax(dim=-1)
    weights, ids = probabilities.topk(top_k, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids


def torch_experts(x, w13, w2, weights, ids, first_expert):
    """Slow local reference. Each row of ids contains global expert indices."""
    output = torch.zeros_like(x, dtype=torch.float32)
    for local_id in range(w13.size(0)):
        token, slot = torch.where(ids == first_expert + local_id)
        if not token.numel():
            continue
        gate, up = F.linear(x[token], w13[local_id]).chunk(2, dim=-1)
        value = F.linear(F.silu(gate) * up, w2[local_id])
        output.index_add_(0, token, value.float() * weights[token, slot, None])
    return output


class FusedMoE(nn.Module):
    """Replicated router with complete experts partitioned over the TP ranks."""

    def __init__(self, config, expert_parallel_size: int, backend: str):
        super().__init__()
        self.ep_size = expert_parallel_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.renormalize = config.norm_topk_prob
        self.local_experts = self.num_experts // self.ep_size
        rank = dist.get_rank() if self.ep_size > 1 else 0
        self.first_expert = rank * self.local_experts
        hidden = config.hidden_size
        width = config.moe_intermediate_size
        self.gate = nn.Linear(hidden, self.num_experts, bias=False)
        self.w13 = nn.Parameter(torch.empty(self.local_experts, 2 * width, hidden))
        self.w2 = nn.Parameter(torch.empty(self.local_experts, hidden, width))
        if backend == "cuda":
            from nanovllm.layers.cuda_moe import cuda_experts

            self.run_experts = cuda_experts
        elif backend == "torch":
            self.run_experts = torch_experts
        else:
            raise ValueError(f"Unknown MoE backend: {backend}")

    def expert_weight(self, expert_id: int, projection: str):
        if not 0 <= expert_id < self.num_experts:
            raise ValueError(f"Invalid expert ID {expert_id}")
        local = expert_id - self.first_expert
        if not 0 <= local < self.local_experts:
            return None
        if projection == "down_proj":
            return self.w2[local]
        gate, up = self.w13[local].chunk(2, dim=0)
        return {"gate_proj": gate, "up_proj": up}[projection]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights, ids = select_experts(self.gate(x), self.top_k, self.renormalize)
        output = self.run_experts(x, self.w13, self.w2, weights, ids, self.first_expert)
        if self.ep_size > 1:
            # Every rank has the same input rows, even ranks with no local hits.
            dist.all_reduce(output, op=dist.ReduceOp.SUM)
        return output.to(x.dtype)
```

### 用一个 token 检查路由

对于 `X[T,H]`，Router 计算 `X @ gate.weight.T` 得到 `[T,E]`，在全局 48 个专家上做 FP32 softmax，取 6 个并除以它们的概率和。权重和 ID 都为 `[T,6]`。T 表示本次前向的行数，混合批中包含本步的所有 Prefill 和 Decode 行。

```bash
python - <<'PY'
import torch
from nanovllm.layers.fused_moe import select_experts

s = torch.full((1, 48), -20., device="cuda")
s[0, [24, 0, 47, 23, 30, 5]] = torch.arange(6., 0., -1., device="cuda")
w, ids = select_experts(s, 6, True)
assert ids.tolist() == [[24, 0, 47, 23, 30, 5]]
torch.testing.assert_close(w.sum(-1), torch.ones(1, device="cuda"))
print(w, w[ids < 24].sum(), w[ids >= 24].sum())
PY
```

| 槽位 j | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全局专家 ID | 24 | 0 | 47 | 23 | 30 | 5 |
| 权重约值 | 0.6337 | 0.2331 | 0.0858 | 0.0315 | 0.0116 | 0.0043 |
| EP=2 所在 rank | 1 | 0 | 1 | 0 | 1 | 0 |
| 本地 ID | 0 | 0 | 23 | 23 | 6 | 5 |

两卡分别承担约 0.2689 和 0.7311。先算全局 Top-6，再按专家归属筛选。若每张卡对自己的三项再归一化，合并后的权重和就变成 2。

`torch_experts` 显式遍历本地专家。某条路由先计算 `a = SiLU(X @ W_gate.T) × (X @ W_up.T)`，再将 `a @ W_down.T` 乘该槽位的权重，按 token 行累加。这个 GPU 参考实现便于查错。逐专家的 `where` 会产生动态长度的索引，先限制在 eager 模式。

<a id="stage-3"></a>

## 3. 增加配置和模型类

### 3.1 修改 [nanovllm/config.py](../nanovllm/config.py)

[LLMEngine](../nanovllm/engine/llm_engine.py) 用 `fields(Config)` 筛选参数。先注册两个字段，避免传给 LLM 的选项被过滤。EP 只允许 1 或 TP，TP 必须整除注意力头数、KV 头数和当前引擎的词表大小。此实现仅面向 BF16、无偏置、全注意力的 ALEA 配置。

```diff
--- a/nanovllm/config.py
+++ b/nanovllm/config.py
@@ -16,6 +16,8 @@
     eos: int = -1
     kvcache_block_size: int = 256
     num_kvcache_blocks: int = -1
+    expert_parallel_size: int = 1
+    moe_backend: str = "cuda"

     def __post_init__(self):
         assert os.path.isdir(self.model)
@@ -23,3 +25,37 @@
         assert 1 <= self.tensor_parallel_size <= 8
         self.hf_config = AutoConfig.from_pretrained(self.model)
         self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
+        if self.hf_config.model_type == "qwen3_moe":
+            self.validate_moe()
+        elif self.expert_parallel_size != 1:
+            raise ValueError("Expert parallelism requires a Qwen3-MoE checkpoint")
+
+    def validate_moe(self):
+        hf = self.hf_config
+        tp = self.tensor_parallel_size
+        ep = self.expert_parallel_size
+        if ep not in (1, tp):
+            raise ValueError("expert_parallel_size must be 1 or tensor_parallel_size")
+        if hf.num_experts % ep or not 1 <= hf.num_experts_per_tok <= hf.num_experts:
+            raise ValueError("Invalid expert partition or top-k")
+        if any(size % tp for size in (hf.num_attention_heads, hf.num_key_value_heads)):
+            raise ValueError("TP must divide the Q heads and KV heads")
+        if hf.vocab_size % tp:
+            raise ValueError("TP must divide vocab_size")
+        if hf.decoder_sparse_step < 1 or hf.hidden_act != "silu":
+            raise ValueError("Qwen3-MoE requires a positive sparse step and SiLU")
+        if hf.attention_bias or getattr(hf, "sliding_window", None):
+            raise ValueError("This Qwen3-MoE path requires bias-free full attention")
+        if self.moe_backend not in ("cuda", "torch"):
+            raise ValueError("moe_backend must be 'cuda' or 'torch'")
+        if self.moe_backend == "cuda":
+            import torch
+
+            dtype = hf.dtype if hasattr(hf, "dtype") else getattr(hf, "torch_dtype", None)
+            if dtype != torch.bfloat16:
+                raise ValueError("CUDA MoE requires BF16 weights. Use moe_backend='torch' for other dtypes.")
+            if hf.hidden_size % 16 or hf.moe_intermediate_size % 16 or hf.num_experts // ep > 256:
+                raise ValueError("CUDA MoE requires H and I divisible by 16 and at most 256 local experts")
+        if self.moe_backend == "torch":
+            # The reference implementation uses data-dependent index lists.
+            self.enforce_eager = True
```

### 3.2 修改 [nanovllm/models/qwen3.py](../nanovllm/models/qwen3.py)

给 Decoder 增加可选的 `mlp`，给模型增加 `layer_factory`。这样直接构造所需的专家层，无需先分配一个普通 MLP 再替换。Dense 路径继续使用默认构造方式。

```diff
--- a/nanovllm/models/qwen3.py
+++ b/nanovllm/models/qwen3.py
@@ -1,7 +1,7 @@
 import torch
 from torch import nn
 import torch.distributed as dist
-from transformers import Qwen3Config
+from transformers import Qwen3Config, Qwen3MoeConfig

 from nanovllm.layers.activation import SiluAndMul
 from nanovllm.layers.attention import Attention
@@ -121,7 +121,8 @@

     def __init__(
         self,
-        config: Qwen3Config,
+        config: Qwen3Config | Qwen3MoeConfig,
+        mlp: nn.Module | None = None,
     ) -> None:
         super().__init__()
         self.self_attn = Qwen3Attention(
@@ -135,7 +136,7 @@
             rope_theta=getattr(config, "rope_theta", 1000000),
             rope_scaling=getattr(config, "rope_scaling", None),
         )
-        self.mlp = Qwen3MLP(
+        self.mlp = mlp if mlp is not None else Qwen3MLP(
             hidden_size=config.hidden_size,
             intermediate_size=config.intermediate_size,
             hidden_act=config.hidden_act,
@@ -163,11 +164,15 @@

     def __init__(
         self,
-        config: Qwen3Config,
+        config: Qwen3Config | Qwen3MoeConfig,
+        layer_factory=None,
     ) -> None:
         super().__init__()
         self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
-        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
+        self.layers = nn.ModuleList(
+            Qwen3DecoderLayer(config) if layer_factory is None else layer_factory(i)
+            for i in range(config.num_hidden_layers)
+        )
         self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

     def forward(
@@ -194,10 +199,14 @@

     def __init__(
         self,
-        config: Qwen3Config
+        config: Qwen3Config | Qwen3MoeConfig,
+        *,
+        layer_factory=None,
     ) -> None:
         super().__init__()
-        self.model = Qwen3Model(config)
+        if config.model_type == "qwen3_moe" and layer_factory is None:
+            raise ValueError("Use Qwen3MoeForCausalLM for qwen3_moe checkpoints")
+        self.model = Qwen3Model(config, layer_factory)
         self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
         if config.tie_word_embeddings:
             self.lm_head.weight.data = self.model.embed_tokens.weight.data
```

### 3.3 新建 `nanovllm/models/qwen3_moe.py`

根据层号决定 FFN 类型。层号从 0 开始，稀疏步长条件使用 `layer_idx + 1`。保留父类的残差、RMSNorm、Q/K Norm、RoPE 和 LM Head 绑定。

```python
"""Qwen3-MoE, including ALEA-R4. Keep HF parameter paths for the checkpoint loader."""

from functools import partial

from transformers import Qwen3MoeConfig

from nanovllm.layers.fused_moe import FusedMoE
from nanovllm.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM


class Qwen3MoeDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int, *,
                 expert_parallel_size: int, moe_backend: str):
        sparse = (
            layer_idx not in (config.mlp_only_layers or [])
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        mlp = FusedMoE(config, expert_parallel_size, moe_backend) if sparse else None
        super().__init__(config, mlp=mlp)


class Qwen3MoeForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config: Qwen3MoeConfig,
                 expert_parallel_size: int = 1, moe_backend: str = "cuda"):
        layer = partial(Qwen3MoeDecoderLayer, config,
                        expert_parallel_size=expert_parallel_size, moe_backend=moe_backend)
        super().__init__(config, layer_factory=layer)
```

### 3.4 新建 `nanovllm/models/__init__.py`

入口按配置选择模型，路径和目录名不参与判断。

```python
from nanovllm.config import Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_moe import Qwen3MoeForCausalLM


def build_model(config: Config):
    hf = config.hf_config
    if hf.model_type == "qwen3_moe":
        return Qwen3MoeForCausalLM(hf, config.expert_parallel_size, config.moe_backend)
    return Qwen3ForCausalLM(hf)
```

<a id="stage-4"></a>

## 4. 加载权重并接到 ModelRunner

### 4.1 替换 [nanovllm/utils/loader.py](../nanovllm/utils/loader.py) 全文

现有加载器把所有 `gate_proj` 和 `up_proj` 都交给 Dense 打包逻辑。先匹配专家键，再让普通 QKV、Dense 层和词嵌入走原分支。令 L 为本地专家数，`i = e - first_expert`。下表省略 `model.layers.{layer}.mlp.` 前缀。

| 键 | 文件形状 | 本地目标 |
| --- | --- | --- |
| `gate.weight` | [48,1280] | 每卡完整复制的路由器 |
| `experts.{e}.gate_proj.weight` | [512,1280] | `w13[i,:512,:]` |
| `experts.{e}.up_proj.weight` | [512,1280] | `w13[i,512:,:]` |
| `experts.{e}.down_proj.weight` | [1280,512] | `w2[i]` |

`gate.weight` 选专家，`gate_proj.weight` 参与专家内部的 SwiGLU。比如双卡 rank 1 的专家 24 是该卡第 0 个专家，其 up 矩阵写入 `w13[0,512:,:]`。远端键必须在 `get_tensor` 前跳过。

```python
import os
import re
from glob import glob

import torch
from torch import nn
from safetensors import safe_open
from nanovllm.layers.fused_moe import FusedMoE


EXPERT = re.compile(r"(.+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")


def default_weight_loader(param, weight):
    param.data.copy_(weight)


@torch.no_grad()
def load_model(model: nn.Module, path: str):
    packed = getattr(model, "packed_modules_mapping", {})
    layers = {name: m for name, m in model.named_modules() if isinstance(m, FusedMoE)}
    pending = set()
    for name, m in layers.items():
        pending.add(f"{name}.gate.weight")
        for e in range(m.first_expert, m.first_expert + m.local_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                pending.add(f"{name}.experts.{e}.{proj}.weight")

    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors in {path}")
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                match = EXPERT.fullmatch(key)
                if match:
                    name, eid, proj = match.groups()
                    dst = layers[name].expert_weight(int(eid), proj)
                    if dst is None:
                        continue
                elif key.endswith(".mlp.gate.weight") and layers:
                    dst = model.get_parameter(key)
                else:
                    for src, (dest, shard) in packed.items():
                        if src in key:
                            p = model.get_parameter(key.replace(src, dest))
                            p.weight_loader(p, f.get_tensor(key), shard)
                            break
                    else:
                        p = model.get_parameter(key)
                        loader = getattr(p, "weight_loader", default_weight_loader)
                        loader(p, f.get_tensor(key))
                    continue

                if key not in pending:
                    raise ValueError(f"Unexpected or duplicate tensor: {key}")
                weight = f.get_tensor(key)
                if weight.shape != dst.shape:
                    raise ValueError(f"{key}: {weight.shape} != {dst.shape}")
                dst.copy_(weight)
                pending.remove(key)
    if pending:
        raise ValueError(f"Missing {len(pending)} MoE tensors, including {min(pending)}")
```

在加载器中，`safe_open` 使用主机映射逐张读取，读出的本地矩阵复制到当前 GPU。第 5 步的 `.cpu()` 仅将回归用的 logits 移出显存。所有推理、算子对照和性能测量都在 GPU 上执行。

**检查点**　`pending` 初始化时应有 `32 + 32 × L × 3` 个键。EP=1 为 4640，EP=2 为 2336。检查的是 Router 和专家权重，普通注意力参数仍走原加载器。`w13`、`w2` 用 `empty` 分配，因此漏载任一投影都要立即报错。

### 4.2 修改 [nanovllm/engine/model_runner.py](../nanovllm/engine/model_runner.py)

保留 `dist.init_process_group`、`set_device`、dtype 和默认设备设置。只有进程组就绪后，构造函数才能用 rank 决定专家区间。给所有 rank 统一 KV 页数，防止调度器分派某卡没有的物理页。这个 MIN 只发生在初始化。

```diff
--- a/nanovllm/engine/model_runner.py
+++ b/nanovllm/engine/model_runner.py
@@ -8,7 +8,7 @@

 from nanovllm.config import Config
 from nanovllm.engine.sequence import Sequence
-from nanovllm.models.qwen3 import Qwen3ForCausalLM
+from nanovllm.models import build_model
 from nanovllm.layers.sampler import Sampler
 from nanovllm.utils.context import set_context, get_context, reset_context
 from nanovllm.utils.loader import load_model
@@ -48,7 +48,7 @@
             raise ValueError("Set dtype or torch_dtype in the model config")
         torch.set_default_dtype(model_dtype)
         torch.set_default_device("cuda")
-        self.model = Qwen3ForCausalLM(hf_config)
+        self.model = build_model(config)
         load_model(self.model, config.model)
         self.sampler = Sampler()
         self.requests: dict[int, CachedRequestState] = {}
@@ -132,6 +132,11 @@
         head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
         block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * torch.get_default_dtype().itemsize
         config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
+        if self.world_size > 1:
+            # A physical page ID must be valid on every TP/EP rank.
+            capacity = torch.tensor(config.num_kvcache_blocks, device="cuda", dtype=torch.int64)
+            dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
+            config.num_kvcache_blocks = capacity.item()
         assert config.num_kvcache_blocks > 0
         self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
         layer_id = 0
```

无需改 [Scheduler](../nanovllm/engine/scheduler.py) 或 [BlockManager](../nanovllm/engine/block_manager.py)。同一步的所有 token 行进入原有 Attention 路径，MoE 在归并时还原相同行序，采样器仍只处理到达序列末尾的请求。

<a id="stage-5"></a>

## 5. 先在 GPU 上跑通 Torch 参考路径

**新建 `example_moe.py`**。脚本有两种模式。省略 `--save` 时生成自然续写，提供 `--save` 时强制写回相同的后续 token，保存采样前的 logits。这样可以在不同后端之间比较同一前缀。第 7 步之前显式指定 `--backend torch`。

```python
import argparse
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.layers.fused_moe import FusedMoE


class ReplaySampler:
    def __init__(self):
        self.rows = []

    def __call__(self, logits, temperatures):
        self.rows.append(logits.detach().float().cpu())
        return torch.full((logits.size(0),), 2266, dtype=torch.long, device=logits.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--backend", choices=["torch", "cuda"], default="cuda")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--save", type=Path, help="Record fixed-history logits instead of sampling")
    parser.add_argument("--prompt", default="The parties agree that the obligations under this agreement")
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()
    if args.tp not in (1, 2) or args.ep not in (1, args.tp):
        parser.error("Use TP/EP = 1/1, 2/1 or 2/2 in this example")
    if args.graph and args.backend == "torch":
        parser.error("Graph requires --backend cuda")
    if torch.cuda.device_count() < args.tp:
        parser.error(f"Need {args.tp} visible CUDA device(s)")
    if args.backend == "cuda":
        from nanovllm.layers.cuda_moe import load_cuda_moe

        load_cuda_moe()  # Compile before worker spawn, warmup and graph capture.
    llm = LLM(
        args.model, tensor_parallel_size=args.tp, expert_parallel_size=args.ep,
        moe_backend=args.backend, enforce_eager=not args.graph,
        max_num_batched_tokens=256, max_num_seqs=8, max_model_len=1024,
    )
    layers = [m for m in llm.model_runner.model.modules() if isinstance(m, FusedMoE)]
    print("MoE layers:", len(layers))
    assert len(layers) == 32
    assert all(m.first_expert == 0 and m.local_experts == 48 // args.ep for m in layers)
    assert layers[0].w13.shape == (48 // args.ep, 1024, 1280)
    assert layers[0].w2.shape == (48 // args.ep, 1280, 512)
    print("rank 0 w13 and w2:", layers[0].w13.shape, layers[0].w2.shape)
    if args.save is None:
        result = llm.generate([args.prompt], SamplingParams(max_tokens=args.max_tokens, temperature=0.6))
        print(args.prompt + result[0]["text"])
        return

    recorder = ReplaySampler()
    llm.model_runner.sampler = recorder
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    assert llm.model_runner.config.num_kvcache_blocks >= 4, "Need four KV blocks"

    def prompt(text, length):
        ids = llm.tokenizer.encode(text, add_special_tokens=False)
        return [llm.tokenizer.bos_token_id] + (ids * length)[:length - 1]

    prompts = [prompt("The parties agree that ", 128),
               prompt("The board reviewed the annual financial statements. ", 641)]
    results = llm.generate(prompts, params, use_tqdm=False)
    assert len(results) == 2 and all(r["token_ids"] == [2266] * 8 for r in results)
    logits = torch.cat(recorder.rows, dim=0)
    assert [r.size(0) for r in recorder.rows] == [1] * 3 + [2] * 5 + [1] * 3
    assert logits.shape == (16, 32768) and torch.isfinite(logits).all()
    torch.save(logits, args.save)
    print("saved", args.save, tuple(logits.shape))


if __name__ == "__main__":
    main()
```

```bash
CUDA_VISIBLE_DEVICES=0 python example_moe.py "$MODEL" --backend torch --max-tokens 8
CUDA_VISIBLE_DEVICES=0 python example_moe.py "$MODEL" --backend torch --save torch1.pt
```

**预期**　输出 32 个 MoE 层，rank 0 的 `w13=[48,1024,1280]`，`w2=[48,1280,512]`。ALEA 是 Base 模型，使用英文前缀续写。两次随机采样可能产生不同文本，验收时使用固定输入历史。若只能容纳分片权重，这时也可先跑 `--backend torch --tp 2 --ep 2`。

<a id="stage-6"></a>

## 6. 从路由号开始手写 CUDA 内核

执行 `mkdir -p nanovllm/layers/csrc`。**新建 `nanovllm/layers/csrc/moe_kernels.cuh`，把 6.1–6.4 的四段代码按顺序放进同一个文件。** 第一段打开命名空间，最后一段关闭。

### 6.1 将同一专家的路由排到一起

令 `p=t*K+j`，它唯一标识 token t 的第 j 个选择。排序后依然保存 p，便可由 `p/K` 找回输入行，由 `weights.flatten()[p]` 找回正确的权重。只保存 token 号会丢失槽位信息。

以第 2 步的单行例子演示分组算法。单卡分组时六个专家各有一个有效行，其余行填 −1。第 7 步会为实际 T=1 请求提供另一条不填充的路径。

```text
原路由号 p               0   1   2   3   4   5
全局专家 ID             24   0  47  23  30   5
按块排列的 expert_ids    0   5  23  24  30  47
每块首行在 order 的位置  0  16  32  48  64  80
这些位置保存的 p         1   5   3   0   4   2
```

使用一个线程块完成计数、前缀和、回填。第一次原子加统计本地命中数，前缀和将计数变成每个专家的起始行号，第二次原子加分配唯一写入位置。同一专家内部无需稳定排序。

```cpp
#pragma once
#include <cuda_bf16.h>
#include <mma.h>

namespace nano_moe {

using bf16 = __nv_bfloat16;
namespace wmma = nvcuda::wmma;
constexpr int tile = 16;
constexpr int warps = 4;
constexpr int max_experts = 256;

// One CTA builds the local equivalent of moe_align_block_size.
// order and expert_ids start at -1. Only real local routes overwrite order.
__global__ void align_routes(const long long* ids, int routes, int first, int local,
                             int* order, int* expert_ids) {
    __shared__ int cursor[max_experts];
    const int tid = threadIdx.x;
    if (tid < local) cursor[tid] = 0;
    __syncthreads();
    for (int p = tid; p < routes; p += blockDim.x) {
        long long e = ids[p] - first;
        if (e >= 0 && e < local) atomicAdd(cursor + e, 1);
    }
    __syncthreads();
    if (tid == 0) {
        int blocks = 0;
        for (int e = 0; e < local; ++e) {
            int count = cursor[e];
            cursor[e] = blocks * tile;
            int end = blocks + (count + tile - 1) / tile;
            while (blocks < end) expert_ids[blocks++] = e;
        }
    }
    __syncthreads();
    for (int p = tid; p < routes; p += blockDim.x) {
        long long e = ids[p] - first;
        if (e >= 0 && e < local) order[atomicAdd(cursor + e, 1)] = p;
    }
}
```

### 6.2 两次 Grouped GEMM

一个 CTA 负责 16 行 × 64 列，4 个 warp 各算 16 列。每轮将 16×16 的输入 tile 放入共享内存。行主序 `W[N,Kdim]` 可以作为列主序 `Wᵀ[Kdim,N]` 读取，避免显式转置。下面小写 `k` 表示矩阵乘法的归约维度，`top_k` 表示专家选择数。

| 模板分支 | 输入行 | k / n | 融合操作 | 输出 |
| --- | --- | --- | --- | --- |
| `GateUp=true` | `X[p/top_k]` | 1280 / 512 | 共享 X 同时计算 gate/up，做 SiLU × up | BF16 `mid[p,:]` |
| `GateUp=false` | `mid[p]` | 512 / 1280 | down 投影后乘一次路由权重 | FP32 `slots[p,:]` |

BF16 Tensor Core 使用 FP32 累加。保留投影和激活的 BF16 舍入点，避免无意中改变参考路径。无效行读零并跳过写入。尾部不负责输出的 warp 也要参加 CTA 的全部同步。

```cpp
// One CTA shares a 16-row A tile among 4 warps. Each warp computes
// 16 output columns. Row-major W[N,K] is column-major W^T[K,N].
template<bool GateUp>
__global__ void grouped_gemm(const bf16* x, const bf16* w, const float* weights,
                             const int* order, const int* expert_ids, void* y,
                             int k, int n, int top_k) {
    int e = expert_ids[blockIdx.x];
    if (e < 0) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int col = (blockIdx.y * warps + warp) * tile;
    order += blockIdx.x * tile;
    const long long stride = (long long)n * k;
    const bf16* base = w + e * stride * (GateUp ? 2 : 1);
    __shared__ __align__(32) bf16 a[tile * tile];
    __shared__ __align__(32) float out[warps][tile * tile];
    __shared__ __align__(32) float up[GateUp ? warps : 1][tile * tile];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, other;
    wmma::fill_fragment(acc, 0.0f);
    if constexpr (GateUp) wmma::fill_fragment(other, 0.0f);
    for (int start = 0; start < k; start += tile) {
        for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
            int p = order[i / tile];
            int row = GateUp ? p / top_k : p;
            a[i] = p < 0 ? __float2bfloat16(0.f)
                         : x[(long long)row * k + start + i % tile];
        }
        __syncthreads();
        if (col < n) {
            wmma::load_matrix_sync(fa, a, tile);
            const bf16* b = base + (long long)col * k + start;
            wmma::load_matrix_sync(fb, b, k);
            wmma::mma_sync(acc, fa, fb, acc);
            if constexpr (GateUp) {
                wmma::load_matrix_sync(fb, b + stride, k);
                wmma::mma_sync(other, fa, fb, other);
            }
        }
        __syncthreads();
    }
    if (col >= n) return;
    wmma::store_matrix_sync(out[warp], acc, tile, wmma::mem_row_major);
    if constexpr (GateUp)
        wmma::store_matrix_sync(up[warp], other, tile, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < tile * tile; i += 32) {
        int p = order[i / tile];
        if (p < 0) continue;
        long long offset = (long long)p * n + col + i % tile;
        bf16 value = __float2bfloat16(out[warp][i]);
        if constexpr (GateUp) {
            float gate = __bfloat162float(value);
            bf16 silu = __float2bfloat16(gate / (1.f + expf(-gate)));
            bf16 u = __float2bfloat16(up[warp][i]);
            static_cast<bf16*>(y)[offset] =
                __float2bfloat16(__bfloat162float(silu) * __bfloat162float(u));
        } else {
            static_cast<float*>(y)[offset] = __bfloat162float(value) * weights[p];
        }
    }
}
```

### 6.3 给单行 Decode 加一条直接 GEMV 路径

只有一个 token 时每个命中的专家只占用对齐块的 1/16。下面直接按 p 选择专家，一个 warp 计算一个输出元素，lane 读取连续的归约维，warp shuffle 对部分积求和。跳过路由分组和行填充，保留相同的输出布局。两种路径的浮点累加顺序不同。

```cpp
// One warp computes one output of one active route, with no row padding.
template<bool GateUp>
__global__ void direct_gemv(const bf16* x, const bf16* w, const float* weights,
                            const long long* ids, void* y, int k, int n,
                            int top_k, int first, int local) {
    const int p = blockIdx.x;
    const int e = int(ids[p]) - first;
    const int col = blockIdx.y * warps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (e < 0 || e >= local || col >= n) return;
    const long long stride = (long long)n * k;
    const bf16* row = x + (long long)(GateUp ? p / top_k : p) * k;
    const bf16* b = w + e * stride * (GateUp ? 2 : 1) + (long long)col * k;
    float acc = 0.f, up = 0.f;
    for (int j = lane; j < k; j += 32) {
        float v = __bfloat162float(row[j]);
        acc = fmaf(v, __bfloat162float(b[j]), acc);
        if constexpr (GateUp) up = fmaf(v, __bfloat162float(b[stride + j]), up);
    }
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, d);
        if constexpr (GateUp) up += __shfl_down_sync(0xffffffff, up, d);
    }
    if (lane != 0) return;
    long long off = (long long)p * n + col;
    float v = __bfloat162float(__float2bfloat16(acc));
    if constexpr (GateUp) {
        bf16 act = __float2bfloat16(v / (1.f + expf(-v)));
        bf16 u = __float2bfloat16(up);
        static_cast<bf16*>(y)[off] = __float2bfloat16(__bfloat162float(act) * __bfloat162float(u));
    } else {
        static_cast<float*>(y)[off] = v * weights[p];
    }
}
```

### 6.4 还原 token 顺序并归并

每个 p 独占一行结果。将 `slots[R,H]` 看成 `[T,K,H]`，R=T×K。远端专家的槽位由调用方清零。下方每个线程负责一个 `(t,col)`，依次累加 K 个数，无需在最终输出上做原子加。

```cpp
__global__ void moe_sum(const float* slots, float* y, int hidden, int top_k) {
    long long t = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0.f;
    for (int j = 0; j < top_k; ++j)
        sum += slots[(t * top_k + j) * hidden + col];
    y[t * hidden + col] = sum;
}

}  // namespace nano_moe
```

<a id="stage-7"></a>

## 7. 注册 CUDA 算子，接入 PyTorch

### 7.1 新建 `nanovllm/layers/csrc/moe.cu`

由 C++ 分配当前调用的临时张量，使用 PyTorch 当前 CUDA stream。先检查类型、布局、对齐与维度，避免 WMMA 越界。分组时最多需要 `min(R, ceil(R/16)+L-1)` 个行块。因为单独向上取整时，每增加一个非空专家至多多出一个块。预先按上界分配，未用块写 −1，执行时就不需要把实际块数读回主机。

`direct_limit=1` 是初始实验值。改成 0 可强制走分组路径，用于评估单行优化。改动后要重启进程并重新编译。

```cpp
#include <algorithm>
#include <climits>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include "moe_kernels.cuh"

namespace nano_moe {

at::Tensor experts(const at::Tensor& x, const at::Tensor& w13, const at::Tensor& w2,
                   const at::Tensor& weights, const at::Tensor& ids, int64_t first) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && ids.dim() == 2 && weights.sizes() == ids.sizes()
                && ids.size(0) == x.size(0) && w13.dim() == 3 && w2.dim() == 3,
                "expected X[T,H], W13[L,2I,H], W2[L,H,I], weights and ids[T,K]");
    const c10::cuda::CUDAGuard guard(x.device());
    for (auto t : {&x, &w13, &w2, &weights, &ids}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(),
                    "MoE inputs must be contiguous on the same CUDA device");
    }
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w13.scalar_type() == at::kBFloat16
                && w2.scalar_type() == at::kBFloat16 && weights.scalar_type() == at::kFloat
                && ids.scalar_type() == at::kLong, "expected BF16 activations/experts, FP32 weights, int64 ids");
    const auto h = x.size(1), width = w2.size(2), local = w2.size(0);
    TORCH_CHECK(local > 0 && local <= max_experts && first >= 0 && first <= INT_MAX - local
                && ids.size(1) > 0 && ids.numel() < INT_MAX - max_experts * tile
                && ids.size(1) <= INT_MAX, "invalid expert or route count");
    TORCH_CHECK(w13.size(0) == local && w13.size(1) == 2 * width &&
                w13.size(2) == h && w2.size(1) == h, "inconsistent expert shapes");
    for (auto d : {h, width}) {
        TORCH_CHECK(d > 0 && d % tile == 0 && d <= 65535 * warps * tile,
                    "CUDA MoE requires H and I divisible by 16 and within grid limits");
    }
    for (auto t : {&w13, &w2}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0,
                    "WMMA requires 32-byte aligned expert weights");
    }
    auto fp32 = x.options().dtype(at::kFloat);
    auto result = at::empty(x.sizes(), fp32);
    if (!x.size(0)) return result;

    int routes = ids.numel(), top_k = ids.size(1);
    auto mid = at::empty({routes, width}, x.options());
    auto slots = at::zeros({routes, h}, fp32);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto ptr = [](const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); };
    const auto* route_ids = reinterpret_cast<const long long*>(ids.data_ptr<int64_t>());
    constexpr int direct_limit = 1;  // Set to 0 to benchmark grouped-only.
    if (x.size(0) <= direct_limit && std::max(h, width) <= 65535 * warps) {
        auto grid = [routes](int n) { return dim3(routes, (n + warps - 1) / warps); };
        direct_gemv<true><<<grid(width), warps * 32, 0, stream>>>(
            ptr(x), ptr(w13), nullptr, route_ids, ptr(mid), h, width, top_k, first, local);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        direct_gemv<false><<<grid(h), warps * 32, 0, stream>>>(
            ptr(mid), ptr(w2), weights.data_ptr<float>(), route_ids, slots.data_ptr<float>(),
            width, h, top_k, first, local);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        int blocks = std::min<int64_t>(routes, (routes + tile - 1) / tile + local - 1);
        auto i32 = x.options().dtype(at::kInt);
        auto order = at::full({blocks * tile}, -1, i32);
        auto expert_ids = at::full({blocks}, -1, i32);
        auto grid = [blocks](int n) { return dim3(blocks, (n + warps * tile - 1) / (warps * tile)); };

        align_routes<<<1, max_experts, 0, stream>>>(
            route_ids, routes, first, local,
            order.data_ptr<int>(), expert_ids.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grouped_gemm<true><<<grid(width), warps * 32, 0, stream>>>(
            ptr(x), ptr(w13), nullptr, order.data_ptr<int>(), expert_ids.data_ptr<int>(),
            ptr(mid), h, width, top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grouped_gemm<false><<<grid(h), warps * 32, 0, stream>>>(
            ptr(mid), ptr(w2), weights.data_ptr<float>(), order.data_ptr<int>(),
            expert_ids.data_ptr<int>(), slots.data_ptr<float>(), width, h, top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    moe_sum<<<dim3(x.size(0), (h + 255) / 256), 256, 0, stream>>>(
        slots.data_ptr<float>(), result.data_ptr<float>(), h, top_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

TORCH_LIBRARY(nano_moe, m) {
    m.def("experts(Tensor x, Tensor w13, Tensor w2, Tensor weights, Tensor ids, int first) -> Tensor");
    m.impl("experts", c10::kCUDA, &experts);
}

}  // namespace nano_moe
```

### 7.2 新建 `nanovllm/layers/cuda_moe.py`

使用 `TORCH_LIBRARY` 注册算子，因此 `is_python_module=False`。预热前编译，Graph 捕获过程中不要触发 JIT、打印设备张量或调用 `.item()`。Python 包装函数与第 2 步的 `torch_experts` 具有相同签名。

```python
"""BF16 inference with a lazy, per-process CUDA extension (no Triton)."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_cuda_moe():
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("CUDA FusedMoE requires a GPU with SM80 or newer")
    source = Path(__file__).with_name("csrc") / "moe.cu"
    load(
        name="nano_moe_cuda",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        is_python_module=False,
    )
    return torch.ops.nano_moe.experts


def cuda_experts(x, w13, w2, weights, ids, first_expert):
    if not x.is_cuda:
        raise ValueError("CUDA MoE requires CUDA tensors.")
    op = load_cuda_moe()
    return op(x.contiguous(), w13, w2, weights.contiguous(), ids.contiguous(), first_expert)
```

### 7.3 修改 [pyproject.toml](../pyproject.toml)

随 Python 包分发源码，避免打 wheel 后找不到 `.cu` 或 `.cuh`。

```diff
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -17,6 +17,7 @@
     "transformers>=4.51.0",
     "flash-attn",
     "xxhash",
+    "ninja",
 ]

 [project.urls]
@@ -25,3 +26,6 @@
 [tool.setuptools.packages.find]
 where = ["."]
 include = ["nanovllm*"]
+
+[tool.setuptools.package-data]
+nanovllm = ["layers/csrc/*.cu", "layers/csrc/*.cuh"]
```

在 GPU 主机编译并确认算子已经注册。

```bash
CUDA_VISIBLE_DEVICES=0 python -c "from nanovllm.layers.cuda_moe import load_cuda_moe; print(load_cuda_moe())"
```

期望打印 `nano_moe.experts`。如果找不到 nvcc，先检查 `CUDA_HOME` 与 `PATH`。如果目标架构不支持 BF16 WMMA，核对可见设备、Toolkit 和 `TORCH_CUDA_ARCH_LIST`。运行下面的数值检查后再打开 Graph。

<a id="stage-8"></a>

## 8. 用真实第一层在 GPU 上验收 CUDA 结果

**新建 `check_moe_gpu.py`**。该脚本只加载第 0 层的 145 个张量。输入为固定种子的模拟隐藏向量，Router 和专家使用真实预训练参数。单卡即可验证两份专家区间相加、无本地命中、行块尾部以及改变路由后重放 Graph。


```python
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from nanovllm.layers.fused_moe import FusedMoE, select_experts, torch_experts
from nanovllm.layers.cuda_moe import cuda_experts, load_cuda_moe


def bench_ms(fn, repeats=30):
    for _ in range(5):
        fn()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repeats


@torch.inference_mode()
def main():
    torch.manual_seed(7)
    load_cuda_moe()
    root = Path(sys.argv[1])
    cfg = AutoConfig.from_pretrained(root)
    prefix = "model.layers.0.mlp."
    with safe_open(root / "model.safetensors", framework="pt", device=0) as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    assert len(state) == 145
    with torch.device("meta"):
        ref = Qwen3MoeSparseMoeBlock(cfg)
        m = FusedMoE(cfg, 1, "cuda")
    ref.load_state_dict(state, strict=True, assign=True)
    ref.eval()
    m = m.to(dtype=torch.bfloat16).to_empty(device="cuda").eval()
    m.gate.weight.copy_(state["gate.weight"])
    for e in range(48):
        for name in ("gate_proj", "up_proj", "down_proj"):
            m.expert_weight(e, name).copy_(state[f"experts.{e}.{name}.weight"])

    for t in (1, 2, 8, 16, 17, 64, 256):
        x = torch.randn(t, 1280, device="cuda", dtype=torch.bfloat16) * 0.1
        scores = m.gate(x)
        w, ids = select_experts(scores, 6, True)
        torch.testing.assert_close(w.sum(1), torch.ones(t, device="cuda"))
        if t == 17:
            hf_out, hf_gate = ref(x.unsqueeze(0))
            torch.testing.assert_close(scores, hf_gate)
            print("HF layer max_abs", (m(x).float() - hf_out[0].float()).abs().max().item())

        def run(fn, first=0, count=48):
            end = first + count
            return fn(x, m.w13[first:end], m.w2[first:end], w, ids, first)

        expected = run(torch_experts)
        actual = run(cuda_experts)
        assert torch.isfinite(actual).all()
        delta = (actual - expected).abs()
        rel = delta.norm() / expected.norm().clamp_min(1e-8)
        print("T", t, "max_abs", delta.max().item(), "rel_L2", rel.item())
        assert rel.item() < 0.03
        left = run(cuda_experts, 0, 24)
        right = run(cuda_experts, 24, 24)
        torch.testing.assert_close(left + right, actual, rtol=1e-4, atol=1e-5)
        print("ms torch/cuda", bench_ms(lambda: run(torch_experts)),
              bench_ms(lambda: run(cuda_experts)))

    # Force 17 rows onto the same six experts, including a second tile.
    x = x[:17]
    ids = torch.arange(6, device="cuda").repeat(17, 1)
    w = torch.full((17, 6), 1.0 / 6, device="cuda", dtype=torch.float32)
    y = run(cuda_experts, 0, 24)
    torch.testing.assert_close(y, run(cuda_experts), atol=1e-5, rtol=1e-4)
    assert torch.count_nonzero(run(cuda_experts, 24, 24)).item() == 0

    # Replay with an unchanged shape but an entirely different expert set.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(cuda_experts, 0, 24)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run(cuda_experts, 0, 24)
        graph.replay()
        torch.testing.assert_close(result, y)
        ids.add_(24)
        graph.replay()
        assert torch.count_nonzero(result).item() == 0
    torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    main()
```

```bash
CUDA_VISIBLE_DEVICES=0 python check_moe_gpu.py "$MODEL"
CUDA_VISIBLE_DEVICES=0 python example_moe.py "$MODEL" --backend cuda --max-tokens 8
CUDA_VISIBLE_DEVICES=0 python example_moe.py "$MODEL" --backend cuda --save cuda1.pt
```

先比较 **固定路由的专家输出**。HF 层输出只用于辅助排查，Transformers 4.57.3 的路由权重和输出累加存在 BF16 舍入差异。相对 L2 的 3% 是示例报警线，需按实卡数据、输入尺度和误差分布校准。分片和全量使用相同的 CUDA 算法，应当更接近。计时只包括路由确定后的专家执行，未包含 Router、通信与调度。

若 T=1 对、T=17 错，优先检查 `order` 的填充与共享内存同步。若全量对、分片错，检查 `first_expert` 和本地 W13 步幅。若第一轮对、第二轮错，检查 Graph 重放是否重新清空 `slots` 和分组标记。需要定位越界时可在安装了 Compute Sanitizer 的 GPU 主机上执行 `compute-sanitizer --tool memcheck python check_moe_gpu.py "$MODEL"`。

<a id="stage-9"></a>

## 9. 使用双卡运行 EP

第 2 步的 `FusedMoE`、第 4 步的加载器和 ModelRunner 已分别接好专家归属、分片加载与进程组。现在用参数启用。进程由 [LLMEngine](../nanovllm/engine/llm_engine.py) 创建，直接运行 Python 入口并保留 `__main__` 保护。每次只启动一组实验，避免共享内存名称和端口冲突。

| TP / EP | 每卡 Q / KV 头 | 每卡专家 | W13 / W2 首维 | 每卡专家投影键数 |
| --- | --- | --- | ---: | ---: |
| 1 / 1 | 16 / 8 | 0–47 | 48 | 4608 |
| 2 / 1 | 8 / 4 | 两卡各自完整复制 | 48 | 4608 |
| 2 / 2 | 8 / 4 | rank 0 为 0–23，rank 1 为 24–47 | 24 | 2304 |

**为什么只要两张卡**　TP 和 EP 使用同一个两进程组。[RowParallelLinear](../nanovllm/layers/linear.py) 在 Attention 输出投影后已经做了 TP 求和，进入 FFN 时两卡拥有相同行序的完整 `X[T,1280]`。各卡复制 Router，先得到同一组全局 ID，自行计算所持专家的加权贡献。

```text
                     相同的 X 和 Router
               ┌────────────┴────────────┐
rank 0         专家 0–23                 专家 24–47       rank 1
               本地 FP32 Y0              本地 FP32 Y1
               └────────────┬────────────┘
                  AllReduce SUM → 转 BF16
                        两卡都持有 Y
```

只有 EP>1 时执行 MoE 的 SUM。某卡本轮命中数为 0 时仍要按同样顺序参加 collective。EP=1、TP=2 是复制专家基线，如果额外求和会把结果放大两倍。这里没有 token All-to-All，也不支持 TP 和 EP 两套独立分组。

```bash
export CUDA_VISIBLE_DEVICES=0,1
python example_moe.py "$MODEL" --tp 2 --ep 2 --backend cuda --max-tokens 32
python example_moe.py "$MODEL" --tp 2 --ep 1 --backend torch --save replicated.pt
python example_moe.py "$MODEL" --tp 2 --ep 2 --backend torch --save ep.pt
python example_moe.py "$MODEL" --tp 2 --ep 2 --backend cuda --save fused_ep.pt
python example_moe.py "$MODEL" --tp 2 --ep 2 --backend cuda --graph --save graph_ep.pt
```

显存放不下复制专家时跳过 `replicated.pt`。32 层专家矩阵的每卡占用由 5.625 GiB 降至 2.8125 GiB，其他参数和缓存另算。每个 MoE 层增加一次 `[T,1280]` 的 FP32 AllReduce，T=256 时输入张量为 1.25 MiB。小批 Decode 有 32 次额外的同步，EP 的容量收益不保证转化为 TPOT 收益。

<a id="stage-10"></a>

## 10. 接回混合调度并验证 CUDA Graph

第 5 步 `--save` 分支使用 128、641 token 两条请求，每条固定生成 8 个 token。采样器记录 logits 后重复返回 ID 2266，防止随机采样使后续输入不同。每步预算 256，在全新引擎、至少 4 个空闲 KV 块、无抢占时，应当观察到下面的序列。

| 调度步 | 短请求行数 | 长请求行数 | 采样行数 | 执行路径 |
| --- | ---: | ---: | ---: | --- |
| 1 | 128 | 128 | 1 | 两段 Prefill |
| 2–3 | 1 | 255 | 1 | Decode + Chunked Prefill |
| 4 | 1 | 3 | 2 | 长请求完成 Prefill |
| 5–8 | 1 | 1 | 2 | 纯 Decode |
| 9–11 | 0 | 1 | 1 | 纯 Decode |

[ModelRunner.execute_model](../nanovllm/engine/model_runner.py) 对混合批走 varlen，纯 Decode 才允许回放 Graph。第 2 个调度步前向有 256 行，每个 MoE 层产生 1536 条路由，只有短请求的 1 行参与采样。Graph 模式下 T 取捕获的 bucket 大小，补齐行只参与独立计算，回放后截取有效行。分配空间、选择 GEMV 或 GEMM 都基于静态形状，不依赖设备上的命中数。

**新建 `compare_logits.py`**，在保存上述文件的目录运行 `python compare_logits.py`。每对只改变一个条件，缺文件时明确跳过。

```python
from pathlib import Path

import torch

pairs = [
    ("torch1.pt", "cuda1.pt", "单卡专家后端"),
    ("replicated.pt", "ep.pt", "固定 TP=2，切换 EP"),
    ("ep.pt", "fused_ep.pt", "固定 EP=2，切换专家后端"),
    ("fused_ep.pt", "graph_ep.pt", "固定 EP=2，切换 Graph"),
]
for left, right, label in pairs:
    if not (Path(left).exists() and Path(right).exists()):
        print(label, "跳过，缺少对照文件", left, right)
        continue
    a = torch.load(left, map_location="cuda", weights_only=True)
    b = torch.load(right, map_location="cuda", weights_only=True)
    assert a.shape == b.shape == (16, 32768)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = (a - b).abs()
    agreement = (a.argmax(-1) == b.argmax(-1)).float().mean()
    print(label, "max_abs", diff.max().item(), "mean_abs", diff.mean().item(),
          "top1_agreement", agreement.item())
```

- 若单层通过、整模差异明显，逐层比较 Router 的输入、分数和第 6、7 名的间隔。BF16 舍入可能改变边界上的专家集合。相同集合中也要按专家号匹配权重。
- 若只有 EP=2 有偏差，检查两卡是否使用同一全局路由，确认专家 23、24 分界和输出是否重复归一化。若挂起，可加 `NCCL_DEBUG=INFO` 并核对各 rank 的 collective 顺序。
- 若仅混合批不一致，检查 `num_computed_tokens`、页表及 `sample_rows`。若仅 Graph 异常，检查预热、当前流、填充行以及 replay 时指针和输入缓冲区。
- 16 行 logits 仅用于实现回归。要判断生成质量，需要更多真实输入、多个长度和更长生成序列。

<a id="stage-11"></a>

## 11. 用同一批请求衡量优化效果

**新建 `bench_moe.py`**。恢复引擎原生采样器。每轮同时提交两条请求并变化前缀，固定随机种子和输入长度，预热后按请求统计。计时从提交算起，结束于 `llm.step()` 取回最后的 token，包含调度及采样，排除分词、下载和扩展编译。通过保留请求对象的引用，即使调度器已经移除完成的请求，也能读取其最终生成数。

```python
import argparse
from statistics import median
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", choices=["cuda", "torch"], default="cuda")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()
    if args.graph and args.backend == "torch":
        p.error("Torch reference requires eager")
    llm = LLM(args.model, tensor_parallel_size=args.tp, expert_parallel_size=args.ep,
              moe_backend=args.backend, enforce_eager=not args.graph,
              max_num_batched_tokens=256, max_model_len=1024, max_num_seqs=8)
    blocks = llm.model_runner.config.num_kvcache_blocks
    assert blocks >= 4, "Need at least four KV blocks"
    sp = SamplingParams(max_tokens=32, temperature=0.6, ignore_eos=True)
    gen = torch.Generator().manual_seed(7)

    def batch():
        # Different first blocks keep repeated trials from hitting prefix cache.
        prompts = [torch.randint(512, 32000, (n,), generator=gen).tolist() for n in (128, 641)]
        torch.cuda.synchronize()
        start = perf_counter()
        for prompt in prompts:
            llm.add_request(prompt, sp)
        seqs = list(llm.scheduler.requests.values())
        stamps = [[] for _ in seqs]
        while not llm.is_finished():
            llm.step()
            now = perf_counter()
            for seq, times in zip(seqs, stamps):
                if seq.num_completion_tokens > len(times):
                    times.append(now)
        assert [len(t) for t in stamps] == [32, 32]
        elapsed = now - start
        first = [(t[0] - start) * 1000 for t in stamps]
        per_token = [(t[-1] - t[0]) * 1000 / (len(t) - 1) for t in stamps]
        return first, per_token, elapsed

    torch.manual_seed(7)
    for _ in range(3):
        batch()
    torch.cuda.reset_peak_memory_stats()
    results = [batch() for _ in range(args.rounds)]
    for i, n in enumerate((128, 641)):
        print(n, "median TTFT ms", median(row[0][i] for row in results),
              "median TPOT ms", median(row[1][i] for row in results))
    print("generated tok/s", 64 * args.rounds / sum(row[2] for row in results))
    print("KV blocks", blocks, "rank0 peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
```

```bash
CUDA_VISIBLE_DEVICES=0 python bench_moe.py "$MODEL" --backend torch
CUDA_VISIBLE_DEVICES=0 python bench_moe.py "$MODEL" --backend cuda
CUDA_VISIBLE_DEVICES=0 python bench_moe.py "$MODEL" --backend cuda --graph
CUDA_VISIBLE_DEVICES=0,1 python bench_moe.py "$MODEL" --tp 2 --ep 1
CUDA_VISIBLE_DEVICES=0,1 python bench_moe.py "$MODEL" --tp 2 --ep 2
CUDA_VISIBLE_DEVICES=0,1 python bench_moe.py "$MODEL" --tp 2 --ep 2 --graph
```

TTFT 是提交至首个输出的时间。TPOT 是 `(最后输出时间 − 首次输出时间) / (生成数 − 1)`。吞吐是所有实际生成 token 数除以总耗时。脚本输出的是 rank 0 的 PyTorch 峰值分配量，统计总显存还需分别观察两张卡的进程占用。比较 EP 时同时记录自动 KV 页数，释放出的专家空间可能已被引擎分配给 KV。

| 先观察什么 | 如何继续优化 | 如何判断是否保留 |
| --- | --- | --- |
| T=1、2、8 的专家耗时和每个专家命中行数 | 分别将 `direct_limit` 设为 0、1、2、4、8，重启后用相同输入复测 | 看单层延迟和纯 Decode TPOT，保留实测更好的阈值 |
| 大批 Prefill 的分组开销 | 用 Nsight Systems 定位 `align_routes`，若占比高，改为分块统计、前缀和、并行 scatter | 统计分组与两次 GEMM 合计时间，检查 TTFT |
| Tensor Core 利用率低 | 用 Nsight Compute 查看访存吞吐、寄存器和等待原因，再逐项尝试向量化加载、共享内存双缓冲 | 每次只改一个变量，重新检查数值、寄存器 spill 和吞吐 |
| FP32 槽位读写较重 | T=256 时 `slots` 占 7.5 MiB、`mid` 占 1.5 MiB。可先尝试复用固定工作区，保留每次的清零语义 | 对照空闲 rank、Graph 重放和峰值显存 |
| 双卡 Decode 变慢 | 检查 32 次 MoE AllReduce 与原 TP 通信的占比，分开看容量和单请求延迟 | 在同一 TP 下比较 EP=1/2 的并发上限、TPOT 和吞吐 |

### 完成标准

- 普通 Qwen3 仍进入原模型类。ALEA 构造 32 个 `FusedMoE`，所有本地键都已加载，权重没有重复。
- 固定相同的路由和输入时，参考、直接 GEMV、分组 GEMM、分片归并通过 GPU 对照。全空的本地专家集合输出为零。
- 两卡可完成生成。切换 EP、CUDA 和 Graph 后，固定历史的采样行数与 logits 对照无未解释偏差。
- 报告中列明 GPU 型号、驱动、Toolkit、PyTorch、输入输出长度、预算、并发、后端、Graph 和 EP。只有在这些条件可比时才报告加速比。

本文提供待实现代码和 GPU 验收方法。文中的矩阵形状、显存估算和调度表是按配置推导的预期值，未包含实卡性能结论。
