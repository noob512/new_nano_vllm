# 从零接入 KV Cache 卸载与回载：nano-vLLM 版 vLLM V1 OffloadingConnector

**目标**　在现有 GPU 前缀缓存后面加一层有容量上限的锁页主存缓存。完成的 KV 块异步从 GPU 复制到主存（D2H）。GPU 物理页被复用之后，新请求或被抢占的请求再次命中相同前缀时，把主存中的块复制到新分配的 GPU 页（H2D），只计算剩余 token。

**起点**　本文针对当前 nano-vLLM 工作区（基线 `5f0f615`）的 [混合调度契约](mixed-scheduling-contract.md)，参考同目录 vLLM `238cb2b191`。教程中的代码尚未写入引擎。所有文件路径相对 `nano-vllm/`，新建文件给出全文，已有文件使用统一 diff。可手工按行修改，也可逐段保存为 UTF-8、LF 的补丁，先执行 `git apply --check step.patch`，再执行 `git apply step.patch`。同一段选一种方式即可。

| 步骤 | 文件 | 交付结果 |
| --- | --- | --- |
| [1](#step-1) | 对照 vLLM 与当前引擎 | 确定搬哪些数据，何时允许重用 |
| [2](#step-2) | `config.py`、`engine/llm_engine.py`、`engine/sequence.py` | 主存总预算、测试页数上限、等待态 |
| [3](#step-3) | `engine/scheduler_output.py`、`engine/model_runner_output.py` | 传输任务、完成回执 |
| [4](#step-4) | 新建 `engine/kv_offload_manager.py` | 主存槽位、引用、LRU |
| [5](#step-5) | 新建 `engine/kv_offload_connector.py` | 连续命中、预留页、生成任务、发布结果 |
| [6](#step-6) | `engine/scheduler.py` | 调度、抢占恢复、空计算步 |
| [7](#step-7) | 新建 `engine/kv_offload_worker.py` | 双向 DMA、事件、多卡完成确认 |
| [8](#step-8) | `engine/model_runner.py` | 分配锁页池、前后向调用边界、退出清理 |
| [9](#step-9) | 新建 `check_kv_copy.py` | GPU 物理页往返和覆盖冲突测试 |
| [10](#step-10) | 新建 `check_kv_offload.py` | 强制 GPU 淘汰、主存命中、抢占、TP 和 Graph |
| [11](#step-11) | 运行方式和性能分析 | 区分命中、重算、传输与实际收益 |

<a id="step-1"></a>

## 1. 先画清楚 vLLM 的边界

### 1.1 选择哪条实现

本地有两套相关实现。这里选 [OffloadingConnector 使用说明](../../vllm/docs/features/kv_offloading_usage.md) 中的 `OffloadingConnector + CPUOffloadingSpec`。另一套 [simple_kv_offload](../../vllm/vllm/v1/simple_kv_offload/manager.py) 的事件协议不同，教程不混用两套接口。

| 本地 vLLM 入口 | 要读的逻辑 | 本文对应位置 |
| --- | --- | --- |
| [offloading_connector.py](../../vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py) | 将 Scheduler 与 Worker 两种角色分开 | 调度进程只见元数据，各 rank 各自持有真实 KV |
| [V1 核心调度器](../../vllm/vllm/v1/core/sched/scheduler.py) | GPU 查前缀后再查外部块，分配页，异步加载时进入 `WAITING_FOR_REMOTE_KVS` | 第 6 步的 waiting、loading、ready |
| [offloading/scheduler.py](../../vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py) | `get_num_new_matched_tokens`、`update_state_after_alloc`、`build_connector_meta`、`update_connector_output` | 第 5 步 `lookup`、`begin_load`、任务生成和回执 |
| [CPUOffloadingManager](../../vllm/vllm/v1/kv_offload/cpu/manager.py) 与 [LRUCachePolicy](../../vllm/vllm/v1/kv_offload/cpu/policies/lru.py) | prepare/complete 两阶段，未完成不能读，使用中不能淘汰 | 第 4 步 |
| [offloading/common.py](../../vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/common.py) | job ID、传输方向、需要强制等待的任务、完成确认 | 第 3 步 |
| [offloading/worker.py](../../vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py) | 延迟提交 store、提前启动 load、复用前等待旧任务 | 第 7–8 步 |
| [cpu/gpu_worker.py](../../vllm/vllm/v1/kv_offload/cpu/gpu_worker.py) | 固定页内存、独立流、异步复制、事件查询 | 第 7 步 |

**保留的行为**　采用全注意力、单 KV 组、一个 chunk 对应一个 GPU 页。默认存完整的 prompt 页，`offload_prompt_only=False` 时也保存 Decode 期间新填满的页。GPU 命中优先，主存只补连续后缀。GPU 前缀索引和主存索引互相独立。

**简化的部分**　不做磁盘、网络、跨实例共享、混合状态、部分尾页存储和多种淘汰策略。同一主存页已有读取者时，后来的请求先等待再查 GPU。多卡用同序完成位的 MIN 代替逐 rank 累计回执。示例按连续区间提交 PyTorch 异步复制，省去 vLLM 的批量描述符与底层扩展。业务侧没有中途取消接口，传输错误按整个引擎失败处理，不发布失败的页。

**容量边界**　卸载采用预先复制的方式。页写满后准备主存副本，GPU 页在原有引用计数归零后仍可保留，直到分配器需要覆盖它。它不会改变现有 Attention 一次需要完整 GPU 上下文的要求。单个请求大到自身放不进 GPU 池时，还需要另一类分段注意力方案。抢占恢复只能复用已保存且仍命中的完整页，缺口与未满尾页重算。

### 1.2 先跟踪一个 513 token 的请求

令 B=256，GPU 池只给 4 页。A 长度 513，两个满页分别叫 A0、A1，最后一页只有一个 token。为了能采样，即使长度刚好对齐也至少保留一个 token 的计算。因此最多命中 `(len(seq)-1)//B` 页。

| 时刻 | GPU | 主存 | 调度动作 |
| --- | --- | --- | --- |
| 首次提交 A | 分配 3 页 | 预留 2 槽，状态未就绪 | 计算 513 行，生成 A0、A1 的 store |
| 下一步 | GPU 页可有其他用途 | D2H 完成后 A0、A1 才能命中 | 重新使用同一物理页前等待旧 DMA |
| 再次提交 A | 仍可命中 2 页 | 无需回载 | 只计算末尾 1 行 |
| 用 769 token 的 B 请求冲掉 GPU 页 | 4 页全部易主 | A0、A1 仍留在主存，前提是主存足够 | 覆盖测试排除“其实只是 GPU 命中” |
| 再提交 A | 预留两个目标页和一个尾页 | H2D 读取两个槽，锁定至所有 rank 完成 | A 等待，其他请求仍可算 |
| 收齐回执 | 目标页发布到 GPU 哈希表 | 槽位恢复可淘汰 | A 从位置 512 开始，计算 1 行并采样 |

```text
Scheduler.schedule
  ├─ GPU get_computed_blocks → 主存 lookup
  ├─ 命中主存：allocate_slots → WAITING_FOR_REMOTE_KVS → load job
  └─ 本步计算将填满的页 → 预留主存槽 → store job
         ↓ SchedulerOutput.offload
Worker.before：提交上一步 store → 冲突等待 → 提交当步 load
ModelRunner：只算本轮已就绪请求，可为零行
Worker.after：暂存当步 store → 轮询 Event → 跨 rank 确认
         ↓ ModelRunnerOutput.completed_jobs
Scheduler.update_from_output
  ├─ store 完成 → 主存页可读
  └─ load 完成 → 发布 GPU 页 → 放入 ready → 下一轮参与计算
```

<a id="step-2"></a>

## 2. 接入预算与请求等待态

修改 [Config](../nanovllm/config.py)、[LLMEngine](../nanovllm/engine/llm_engine.py) 和 [SequenceStatus](../nanovllm/engine/sequence.py)。`kv_offload_bytes` 是所有 TP 进程合计的主存字节预算。`cpu_kv_blocks` 是初始化时推导的槽数，不能从用户参数覆盖。`kv_gpu_block_cap` 只用于测试时把 GPU 池缩小，正常使用保留 0。


```diff
--- a/nanovllm/config.py
+++ b/nanovllm/config.py
@@ -1,5 +1,5 @@
 import os
-from dataclasses import dataclass
+from dataclasses import dataclass, field
 from transformers import AutoConfig


@@ -24,10 +24,17 @@
     expert_parallel_size: int = 1  # 专家并行大小 (EP)，即切分 MoE 专家的 GPU 数量
     moe_backend: str = "cuda"  # MoE 计算后端："cuda"（融合 kernel）或 "torch"（纯 PyTorch 参考实现）

+    kv_offload_bytes: int = 0            # all TP ranks together, 0 = off
+    offload_prompt_only: bool = True
+    kv_gpu_block_cap: int = 0            # test only, 0 = automatic
+    cpu_kv_blocks: int = field(init=False, default=0)
+
     def __post_init__(self):
         """dataclass 初始化完成后自动执行的基础检查与衍生字段设置。"""
         # 确保指定的模型路径是一个真实存在的本地目录
         assert os.path.isdir(self.model)
+        if self.kv_offload_bytes < 0 or self.kv_gpu_block_cap < 0:
+            raise ValueError("KV budgets must be non-negative")
         # KV Cache 块大小必须为 256 的整数倍（通常与底层 kernel 分块对齐要求有关）
         assert self.kvcache_block_size % 256 == 0
         # 限制 TP 大小在 1~8 之间（通常对应单机最多 8 张 GPU）
--- a/nanovllm/engine/llm_engine.py
+++ b/nanovllm/engine/llm_engine.py
@@ -17,7 +17,7 @@
     def __init__(self, model, **kwargs):
         from nanovllm.engine.model_runner import ModelRunner

-        config_fields = {field.name for field in fields(Config)}
+        config_fields = {field.name for field in fields(Config) if field.init}
         config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
         config = Config(model, **config_kwargs)
         Sequence.block_size = config.kvcache_block_size
--- a/nanovllm/engine/sequence.py
+++ b/nanovllm/engine/sequence.py
@@ -10,6 +10,7 @@
     RUNNING = auto()
     FINISHED = auto()
     PREEMPTED = auto()
+    WAITING_FOR_REMOTE_KVS = auto()


 class Sequence:
```

**预算计算**　当前 GPU 张量形状为 `[2,L,G,B,Hkv_local,D]`，前两维分别是 K/V 与 Transformer 层。G 是物理页数。一个物理页包含每层的 K 和 V。

```text
每卡页字节数 = 2 × L × B × Hkv_local × D × dtype_bytes
每卡主存槽数 = floor(kv_offload_bytes / (每卡页字节数 × TP))
```

以 ALEA-R4 BF16 为例，L=32，Hkv=8，D=128，B=256。单卡每页 32 MiB，TP=2 时每卡每页 16 MiB。总预算 256 MiB，两种配置都是 8 个逻辑槽。双卡每个 rank 各锁定 128 MiB。这里的预算只计 KV 数据，进程和哈希表还有额外开销。注意系统可用锁页内存，先从小预算开始。

<a id="step-3"></a>

## 3. 在现有调度契约中增加传输元数据

修改 [SchedulerOutput](../nanovllm/engine/scheduler_output.py) 和 [ModelRunnerOutput](../nanovllm/engine/model_runner_output.py)。`pairs` 的每一项始终为 `(GPU物理页号, 主存槽号)`。方向由所在列表决定，避免两端把索引写反。对象在模块顶层定义，方便现有多进程 pickle 通信。

```diff
--- a/nanovllm/engine/scheduler_output.py
+++ b/nanovllm/engine/scheduler_output.py
@@ -48,6 +48,21 @@
     num_output_tokens: list[int]


+@dataclass(frozen=True)
+class TransferJob:
+    job_id: int
+    req_id: int
+    # Same order in both directions: (GPU physical block, host slot).
+    pairs: tuple[tuple[int, int], ...]
+
+
+@dataclass(frozen=True)
+class OffloadMeta:
+    loads: tuple[TransferJob, ...] = ()
+    stores: tuple[TransferJob, ...] = ()
+    jobs_to_flush: tuple[int, ...] = ()
+
+
 @dataclass
 class SchedulerOutput:
     """Scheduler 每轮向 ModelRunner 下发的统一执行计划契约[cite: 1]。
@@ -70,7 +85,9 @@
     # 本轮因显存 KV 页不足而被抢占的请求 ID 集合[cite: 1]。
     # 通知 Worker 清空对应请求的页表与计算起点，但保留其 CPU 侧 token 历史与温度元数据以便后续恢复[cite: 1]
     preempted_req_ids: set[int]
+    offload: OffloadMeta = OffloadMeta()

+
 def get_scheduled_starts(output: SchedulerOutput) -> dict[int, int]:
     starts = {
         data.req_id: data.num_computed_tokens for data in output.scheduled_new_reqs
--- a/nanovllm/engine/model_runner_output.py
+++ b/nanovllm/engine/model_runner_output.py
@@ -15,3 +15,4 @@
     # - 未追平序列末尾的 Chunked Prefill 请求：为空列表 []
     # - 完成输入追平或常规 Decode 的请求：为包含 1 个合法 token ID 的列表 [token_id]（注意 0 也是合法 token ID）
-    sampled_token_ids: list[list[int]]
\ No newline at end of file
+    sampled_token_ids: list[list[int]]
+    completed_jobs: tuple[int, ...] = ()
```

每个任务拥有独立 job ID。请求结束后，store 仍可能在途，不能只按请求 ID 追踪完成。共享内存只传整数及短元组，绝不传 KV 张量或进程私有的设备指针。当前 Runner 的共享内存只有 1 MiB，长批次扩容前应检查序列化后的大小。

<a id="step-4"></a>

## 4. 新建 `nanovllm/engine/kv_offload_manager.py`

主存管理器只负责 **内容键到槽号的映射**。保持三个状态，便于检查。

| 状态 | ready | readers | 能否命中 | 能否被 LRU 淘汰 |
| --- | --- | ---: | --- | --- |
| 写入中 | False | 0 | 等待 | 否 |
| 空闲 | True | 0 | 是 | 是 |
| 回载中 | True | 1 | 此版本合并重复请求，稍后重查 | 否 |

`pages` 保存所有条目，`idle` 只包含已完成且未被占用的条目。主存紧张时，优先淘汰最久未用的空闲页。当前任务的候选页受到保护，满池且无可淘汰项时允许放弃本次部分写入，将来走普通重算。先创建元数据，下一步再关联真实搬运。

```python
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass
class HostPage:
    slot: int
    ready: bool = False
    readers: int = 0


class CPUOffloadingManager:
    def __init__(self, capacity):
        self.free = deque(range(capacity))
        self.pages = {}               # (chain_hash, token_tuple) -> HostPage
        self.idle = OrderedDict()     # oldest first, only ready and unpinned
        self.evicted = 0

    def lookup(self, key):
        page = self.pages.get(key)
        if page is None:
            return "MISS"
        if not page.ready or page.readers:
            return "PENDING"         # coalesce duplicate loads by retrying
        return "HIT"

    def touch(self, keys):
        for key in reversed(keys):
            if key in self.idle:
                self.idle.move_to_end(key)

    def prepare_store(self, candidates):
        # candidates: {key: gpu_id}, in logical prefix order.
        chosen = {}
        self.touch(list(candidates))
        for key, gpu in candidates.items():
            if key in self.pages:
                continue
            if not self.free:
                victim = next((k for k in self.idle if k not in candidates), None)
                if victim is None:
                    break            # best effort, never evict a busy page
                self.idle.pop(victim)
                page = self.pages.pop(victim)
                assert page.ready and page.readers == 0
                self.free.append(page.slot)
                self.evicted += 1
            page = HostPage(self.free.popleft())
            self.pages[key] = page
            chosen[key] = (gpu, page.slot)
        return chosen

    def complete_store(self, keys):
        for key in keys:
            page = self.pages[key]
            assert not page.ready and not page.readers
            page.ready = True
            self.idle[key] = None
        self.touch(keys)

    def prepare_load(self, keys):
        slots = []
        for key in keys:
            page = self.pages[key]
            assert page.ready and not page.readers
            self.idle.pop(key)
            page.readers += 1
            slots.append(page.slot)
        return slots

    def complete_load(self, keys):
        for key in keys:
            page = self.pages[key]
            assert page.ready and page.readers == 1
            page.readers -= 1
            self.idle[key] = None
        self.touch(keys)
```

**检查点**　任意时刻，`len(free) + len(pages) == capacity`。只有 `complete_store` 可以把 ready 置为真。`prepare_load` 到 `complete_load` 之间，同一槽位不会被淘汰。用逆序 touch 让靠近前缀起点的页更晚被淘汰，减少首块缺失导致的后续不可用。

<a id="step-5"></a>

## 5. 新建 `nanovllm/engine/kv_offload_connector.py`

先读 [BlockManager](../nanovllm/engine/block_manager.py) 的四个现有方法。这里可以直接复用它们，无需再建一套 GPU 页分配器。

| 现有接口 | 在卸载路径中的用法 |
| --- | --- |
| `get_computed_blocks(seq)` | 已在 GPU 的最长连续前缀。它只查找，尚未增加页引用 |
| `allocate_slots(seq, n, local)` | 原子检查容量，引用 local 命中页，再分配目标页和尾页。传入新请求时，返回完整新页表 |
| `cache_blocks(seq, start, end)` | 对区间内已经写完的整页计算链式哈希，发布到 GPU 前缀索引 |
| `deallocate(seq)` | 释放请求引用并清空表。旧物理数据在实际覆盖之前仍可能被 D2H 读取 |

### 5.1 四个必须守住的边界

1. **连续前缀。** 从 GPU 最后命中页的哈希接着算，主存键由原有链式哈希和本页 token 元组组成。同样的本页内容在不同前文后面通常具有不同键。遇到第一个 MISS 停止，不能跳过缺页。键只在同一引擎、同一套权重和 KV 格式中使用。
2. **先分配再加载。** 假设 GPU 命中 g 页，主存命中 h 页，调用 `allocate_slots(seq, h*B+1, local)`。该接口会自行计入 g 页，所以不要再把 g×B 加到第二个参数。多预留的一页容纳首个未缓存 token，保证加载完成后有空间继续执行。
3. **等待期间不冒充已完成。** 直到 H2D 回执到齐，目标页都不出现在 GPU 前缀索引，序列也不进入运行队列。完成时仅发布 `[g*B,(g+h)*B)`，最后一页仍待计算。
4. **保护上一轮的源页。** 只要在途 store 的源页将被本轮 H2D 或本轮计算覆盖，或者原请求被抢占，就把该任务列入 `jobs_to_flush`。先找旧冲突，后创建本步 store。不能让本轮前向等待本轮尚未产生的数据。

### 5.2 写入完整文件


```python
from collections import deque
from itertools import count

from nanovllm.engine.kv_offload_manager import CPUOffloadingManager
from nanovllm.engine.scheduler_output import OffloadMeta, TransferJob, get_scheduled_starts
from nanovllm.engine.sequence import SequenceStatus


class OffloadingConnectorScheduler:
    def __init__(self, cfg, block_manager):
        self.bm = block_manager
        self.b = cfg.kvcache_block_size
        self.enabled = cfg.cpu_kv_blocks > 0
        self.prompt_only = cfg.offload_prompt_only
        self.host = CPUOffloadingManager(cfg.cpu_kv_blocks)
        self.ids = count()
        self.pending = {}       # job_id -> (job, keys, is_store)
        self.loads = []         # loads created during this schedule()
        self.loading = {}       # req_id -> sequence, owns reserved GPU blocks
        self.ready = deque()    # restored, not yet handed back to running
        self.stored = self.loaded = self.flushes = 0

    def keys(self, seq, first, stop, table):
        if first >= stop:
            return
        h = self.bm.blocks[table[first - 1]].hash if first else -1
        assert first == 0 or h != -1
        for i in range(first, stop):
            ids = seq.block(i)
            assert len(ids) == self.b
            h = self.bm.compute_hash(ids, h)
            yield h, tuple(ids)

    def lookup(self, seq, local):
        if not self.enabled:
            return ()
        blocks = self.bm.blocks
        self.host.touch([(blocks[g].hash, tuple(blocks[g].token_ids)) for g in local])
        hits = []
        stop = (len(seq) - 1) // self.b
        for key in self.keys(seq, len(local), stop, local):
            status = self.host.lookup(key)
            if status == "PENDING":
                return None
            if status == "MISS":
                break
            hits.append(key)
        return tuple(hits)

    def begin_load(self, seq, local, keys):
        # Reserve one writable tail page as well. No token is computed here.
        table = self.bm.allocate_slots(seq, len(keys) * self.b + 1, local)
        if table is None:
            return False
        dst = table[len(local):-1]
        assert len(dst) == len(keys)
        slots = self.host.prepare_load(keys)
        job = TransferJob(next(self.ids), seq.seq_id, tuple(zip(dst, slots, strict=True)))
        self.pending[job.job_id] = (job, keys, False)
        self.loads.append(job)
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        self.loading[seq.seq_id] = seq
        return True

    def build_connector_meta(self, plan, requests):
        if not self.enabled:
            return OffloadMeta()
        loads = tuple(self.loads)
        self.loads.clear()
        writes = {gpu for job in loads for gpu, _ in job.pairs}
        starts = get_scheduled_starts(plan)
        planned = []
        for rid, q in plan.num_scheduled_tokens.items():
            seq = requests[rid]
            start = starts[rid]
            end = start + q
            table = seq.block_table
            first = start // self.b
            writes.update(table[first:(end + self.b - 1) // self.b])
            limit = min(end, seq.num_prompt_tokens) if self.prompt_only else end
            keys = self.keys(seq, first, limit // self.b, table)
            candidates = {key: table[i] for i, key in enumerate(keys, first)}
            if candidates:
                planned.append((rid, candidates))

        # Only OLD stores can conflict with this step's writes.
        flush = tuple(
            jid for jid, (job, _, store) in self.pending.items()
            if store and (job.req_id in plan.preempted_req_ids
                          or any(g in writes for g, _ in job.pairs))
        )
        self.flushes += len(flush)
        stores = []
        for rid, candidates in planned:
            chosen = self.host.prepare_store(candidates)
            if not chosen:
                continue
            job = TransferJob(next(self.ids), rid, tuple(chosen.values()))
            self.pending[job.job_id] = (job, tuple(chosen), True)
            stores.append(job)
        return OffloadMeta(loads, tuple(stores), flush)

    def update_connector_output(self, completed):
        for jid in completed:
            job, keys, store = self.pending.pop(jid)
            if store:
                self.host.complete_store(keys)
                self.stored += len(keys)
                continue
            seq = self.loading.pop(job.req_id)
            end = (len(seq.block_table) - 1) * self.b
            start = end - len(keys) * self.b
            assert 0 <= start < end < len(seq)
            self.bm.cache_blocks(seq, start, end)
            seq.num_computed_tokens = end
            self.host.complete_load(keys)
            self.loaded += len(keys)
            seq.status = SequenceStatus.WAITING
            self.ready.append(seq)
```

**理解 store 的时机**　假设调度起点为 200，本步安排 100 行，B=256。区间跨过了第一个页边界，`first=0`、`stop=1`，只为第 0 页准备写入。此时 token ID 已知，可先生成键和任务。真实复制在本轮前向完成后的下一步提交。若只计算至 255，`first==stop`，没有可保存的满页。已知的 token 历史长度不等于已写入 KV 的长度。

`pending` 保留任务和键，即使请求已经从 `requests` 删除也可收回 store 回执。`loading` 持有尚未被交给 worker 计算的请求，`ready` 保留回载完成后的页表。三个结构职责不同，不能在请求结束时一并清空。

<a id="step-6"></a>

## 6. 修改 [nanovllm/engine/scheduler.py](../nanovllm/engine/scheduler.py)

当前生效链路是 `schedule → execute_model → update_from_output`。不要把变更写到旧的 `preempt()` 或 `postprocess()` 中。保留当前 running 循环、受害者选择、token budget 和混合批组装，只改 waiting 准入、计划元数据和结果回填。

- `lookup` 返回 `()` 表示缺失，走原分配逻辑。返回 `None` 表示等待在途传输，先跳过该请求，允许其他请求前进。返回非空元组才执行 `begin_load`。
- 纯搬运请求不消耗模型 token budget，不加入 `num_scheduled_tokens`，也不在 worker 提前建档。在途请求仍占并发名额。
- `ready` 请求直接使用保留的完整页表，首次最多算 B 行。之前已建档的请求通过 `worker_num_tokens` 判断，必须走 `resumed_req_ids`，因为它经过等待态后原来的 PREEMPTED 标记已经变化。
- `is_finished` 必须包含在途任务。否则最后一条请求结束就停机，延迟的 D2H 永远得不到提交，并且下一次调用可能读取错误状态。

```diff
--- a/nanovllm/engine/scheduler.py
+++ b/nanovllm/engine/scheduler.py
@@ -1,6 +1,7 @@
 from collections import deque

 from nanovllm.config import Config
+from nanovllm.engine.kv_offload_connector import OffloadingConnectorScheduler
 from nanovllm.engine.sequence import Sequence, SequenceStatus
 from nanovllm.engine.block_manager import BlockManager
 from nanovllm.engine.scheduler_output import (
@@ -22,6 +23,8 @@
         self.block_manager = BlockManager(
             config.num_kvcache_blocks, self.block_size
         )
+        self.offload = OffloadingConnectorScheduler(config, self.block_manager)
+        self.limit_check = self.offload.enabled or config.kv_gpu_block_cap > 0
         self.waiting: deque[Sequence] = deque()
         self.running: list[Sequence] = []
         self.requests: dict[int, Sequence] = {}
@@ -29,9 +32,14 @@
         self.worker_num_tokens: dict[int, int] = {}

     def is_finished(self):
-        return not self.waiting and not self.running
+        o = self.offload
+        return not (self.waiting or self.running or o.loading or o.ready or o.pending)

     def add(self, seq: Sequence):
+        if self.limit_check:
+            peak = min(self.max_model_len, len(seq) + seq.max_tokens - 1)
+            if not 0 < len(seq) <= self.max_model_len or peak > len(self.block_manager.blocks) * self.block_size:
+                raise ValueError("One request must fit in the GPU KV pool")
         self.requests[seq.seq_id] = seq
         self.waiting.append(seq)

@@ -76,29 +84,43 @@
             token_budget -= q_len
             running_idx += 1

+        o = self.offload
+        skipped = deque()
         if not preempted_req_ids:
             while (
-                self.waiting
+                (o.ready or self.waiting)
                 and token_budget > 0
-                and len(self.running) < self.max_num_seqs
+                and len(self.running) + len(o.loading) < self.max_num_seqs
             ):
-                seq = self.waiting[0]
-                prefix_block_ids = self.block_manager.get_computed_blocks(seq)
-                start = len(prefix_block_ids) * self.block_size
-                q_len = min(len(seq) - start, token_budget)
-
-                new_block_ids = self.block_manager.allocate_slots(
-                    seq, q_len, prefix_block_ids
-                )
-                if new_block_ids is None:
-                    break
+                if o.ready:
+                    seq = o.ready.popleft()
+                    start = seq.num_computed_tokens
+                    # begin_load reserved exactly one blank tail block.
+                    q_len = min(len(seq) - start, token_budget, self.block_size)
+                    new_block_ids = tuple(seq.block_table)
+                else:
+                    seq = self.waiting[0]
+                    local = self.block_manager.get_computed_blocks(seq)
+                    keys = o.lookup(seq, local)
+                    if keys is None:
+                        skipped.append(self.waiting.popleft())
+                        continue
+                    if keys:
+                        if not o.begin_load(seq, local, keys):
+                            break
+                        self.waiting.popleft()
+                        continue
+                    start = len(local) * self.block_size
+                    q_len = min(len(seq) - start, token_budget)
+                    new_block_ids = self.block_manager.allocate_slots(seq, q_len, local)
+                    if new_block_ids is None:
+                        break
+                    self.waiting.popleft()

                 req_id = seq.seq_id
                 assert req_id not in num_scheduled_tokens
-                if seq.status == SequenceStatus.PREEMPTED:
+                if req_id in self.worker_num_tokens:
                     resumed_req_ids.add(req_id)
-
-                self.waiting.popleft()
                 seq.status = SequenceStatus.RUNNING
                 self.running.append(seq)

@@ -106,6 +128,7 @@
                 start_by_req_id[req_id] = start
                 new_blocks_by_req_id[req_id] = new_block_ids
                 token_budget -= q_len
+        self.waiting.extendleft(reversed(skipped))

         scheduled_new_reqs: list[NewRequestData] = []
         cached_req_ids: list[int] = []
@@ -163,6 +186,7 @@
             finished_req_ids=self.finished_req_ids.copy(),
             preempted_req_ids=preempted_req_ids,
         )
+        output.offload = self.offload.build_connector_meta(output, self.requests)
         self._update_after_schedule(output)
         return output

@@ -263,4 +287,5 @@
                 del self.worker_num_tokens[req_id]
                 self.finished_req_ids.add(req_id)

+        self.offload.update_connector_output(model_output.completed_jobs)
         return finished
```

**检查点**　`build_connector_meta` 在 `_update_after_schedule` 之前运行，读到的是本轮起点。`update_connector_output` 在本轮普通 KV 的 `cache_blocks` 与请求释放之后执行，且零计算步也会调用。当前 `LLMEngine.step` 已经把完整计划交给 ModelRunner，空计划不会被过滤，保持这个行为。

为避免单请求超出 GPU 池后反复抢占，示例开启卸载或测试页上限时采用保守准入检查。最坏需要写 KV 的长度取 `min(max_model_len, 输入长度 + max_tokens - 1)`。如果线上希望允许“可能提前 EOS”的超额请求，需要另加明确的容量不足退出策略。

<a id="step-7"></a>

## 7. 新建 `nanovllm/engine/kv_offload_worker.py`

这是唯一直接搬运 KV 的组件。注意物理页维在第 2 维（从 0 计数）。直接把 GPU 张量改看成 `[G,-1]` 会把不同页混在一起。安全的 view 是 `[2*L,G,B*Hkv_local*D]`。每个 plane 表示某一层的 K 或 V。按 plane 复制连续区间，覆盖所有层、K/V 和本 rank 的 KV 头。

```text
compute stream     写入旧页 ─────────── 等旧页的 D2H 完成 ── 允许覆盖
                        ↓                          ↑
D2H stream          wait_stream → copy_ → record(event)
H2D stream          若目标有冲突也等该 event → copy_ → record(event)
scheduler           未收齐所有 rank 的完成位 ─────────────→ 继续保持不可见
```

`non_blocking=True` 只说明提交不必阻塞主机。正确性还依赖 pinned memory、跨流依赖、页所有权和完成确认。每个方向一条持续存在的流，避免每轮重新分配或锁定主存。只有 GPU 页与主存槽同时连续时才合并复制。

```python
import torch
import torch.distributed as dist


def runs(pairs):
    # Only merge if both GPU and CPU ranges are contiguous.
    g, c = pairs[0]
    n = 1
    for gg, cc in pairs[1:]:
        if (gg, cc) == (g + n, c + n):
            n += 1
        else:
            yield g, c, n
            g, c, n = gg, cc, 1
    yield g, c, n


class CPUOffloadingWorker:
    def __init__(self, kv_cache, capacity, world_size):
        assert kv_cache.is_cuda and kv_cache.is_contiguous()
        assert kv_cache.ndim == 6 and kv_cache.size(0) == 2
        self.world_size = world_size
        self.device = kv_cache.device
        # [2, L, G, B, Hkv, D] -> [2*L, G, B*Hkv*D], view only
        self.gpu = kv_cache.view(2 * kv_cache.size(1), kv_cache.size(2), -1)
        self.cpu = torch.empty(
            self.gpu.size(0), capacity, self.gpu.size(2),
            device="cpu", dtype=kv_cache.dtype, pin_memory=True,
        )
        self.d2h = torch.cuda.Stream(device=self.device)
        self.h2d = torch.cuda.Stream(device=self.device)
        self.events = {}
        self.deferred = ()

    def submit(self, job, store):
        assert job.pairs and job.job_id not in self.events
        stream = self.d2h if store else self.h2d
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for g, c, n in runs(job.pairs):
                assert 0 <= g and g + n <= self.gpu.size(1)
                assert 0 <= c and c + n <= self.cpu.size(1)
                for plane in range(self.gpu.size(0)):
                    gpu = self.gpu[plane, g:g+n]
                    cpu = self.cpu[plane, c:c+n]
                    dst, src = (cpu, gpu) if store else (gpu, cpu)
                    dst.copy_(src, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        self.events[job.job_id] = event

    def before(self, meta):
        # Submit last step's stores only after its KV writes.
        for job in self.deferred:
            self.submit(job, store=True)
        self.deferred = ()
        for jid in meta.jobs_to_flush:
            event = self.events[jid]
            torch.cuda.current_stream(self.device).wait_event(event)
            self.h2d.wait_event(event)
        for job in meta.loads:
            self.submit(job, store=False)

    def after(self, meta, idle):
        self.deferred = meta.stores
        ids = sorted(self.events)
        if not ids:
            if idle and self.world_size > 1:
                dist.barrier()  # no forward collective to pace the shared-memory RPC
            return ()
        if idle:
            # A transfer-only step must make progress, even with no forward.
            for jid in ids:
                self.events[jid].synchronize()
        ready = [int(self.events[jid].query()) for jid in ids]
        if self.world_size > 1:
            flags = torch.tensor(ready, device=self.device, dtype=torch.int32)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            ready = flags.tolist()
        done = tuple(j for j, ok in zip(ids, ready, strict=True) if ok)
        for jid in done:
            del self.events[jid]
        return done

    def close(self):
        for job in self.deferred:
            self.submit(job, store=True)
        self.deferred = ()
        self.d2h.synchronize()
        self.h2d.synchronize()
        self.events.clear()
```

### 7.1 两个不同的等待点

- **写前等待**发生在 worker。`wait_event` 只约束有覆盖风险的流，旧 store 可以和无冲突的计算重叠。H2D 也可能写入同一旧 GPU 页，所以它与计算流都必须受保护。
- **发布前等待**发生在 scheduler。每个 rank 在同一顺序的 job ID 上投票，只有 MIN 为 1 的任务才从所有 rank 的事件表一起删除。若某个 rank 先自行删除，下轮向量长度或排列会不同，可能造成 NCCL 卡住或错认回执。只有 rank 0 向调度器报告全局完成。

普通计算步用 `query()` 非阻塞检查事件。零计算步没有可重叠的模型工作，此时等待在途事件来避免空转。这里的 TP 完成位归约和 `tolist()` 会增加同步成本。该设计为了复用 nano-vLLM 的单进程调度协议，将 vLLM 的异步回执聚合简化为每个有在途事件的 step 一次短归约。

<a id="step-8"></a>

## 8. 修改 [nanovllm/engine/model_runner.py](../nanovllm/engine/model_runner.py)

不要替换模型、Attention 或原有 KV 张量。沿用 `allocate_kv_cache` 中计算出的 `block_bytes` 和已有的 TP 最小容量。锁页池在每个 rank 初始化一次，按本 rank 的真实形状和 dtype 分配。把原 `execute_model` 函数体下移到 `_execute_batch`，由外层统一调用 before/after，覆盖早返回、非 rank 0 和纯搬运计划。

```diff
--- a/nanovllm/engine/model_runner.py
+++ b/nanovllm/engine/model_runner.py
@@ -7,6 +7,7 @@
 from itertools import accumulate

 from nanovllm.config import Config
+from nanovllm.engine.kv_offload_worker import CPUOffloadingWorker
 from nanovllm.engine.sequence import Sequence
 from nanovllm.models import build_model
 from nanovllm.layers.sampler import Sampler
@@ -54,6 +55,11 @@
         self.requests: dict[int, CachedRequestState] = {}
         self.warmup_model()
         self.allocate_kv_cache()
+        self.kv_worker = None
+        if config.cpu_kv_blocks:
+            self.kv_worker = CPUOffloadingWorker(
+                self.kv_cache, config.cpu_kv_blocks, self.world_size
+            )
         if not self.enforce_eager:
             self.capture_cudagraph()
         torch.set_default_device("cpu")
@@ -69,6 +75,8 @@
                 self.loop()

     def exit(self):
+        if self.kv_worker is not None:
+            self.kv_worker.close()
         if self.world_size > 1:
             self.shm.close()
             dist.barrier()
@@ -137,7 +145,12 @@
             capacity = torch.tensor(config.num_kvcache_blocks, device="cuda", dtype=torch.int64)
             dist.all_reduce(capacity, op=dist.ReduceOp.MIN)
             config.num_kvcache_blocks = capacity.item()
+        if config.kv_gpu_block_cap:
+            config.num_kvcache_blocks = min(config.num_kvcache_blocks, config.kv_gpu_block_cap)
         assert config.num_kvcache_blocks > 0
+        config.cpu_kv_blocks = config.kv_offload_bytes // (block_bytes * self.world_size)
+        if config.kv_offload_bytes and not config.cpu_kv_blocks:
+            raise ValueError("Host budget cannot hold one full KV block across TP ranks")
         self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
         layer_id = 0
         for module in self.model.modules():
@@ -271,6 +284,17 @@

     @torch.inference_mode()
     def execute_model(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
+        worker = self.kv_worker
+        if worker is None:
+            return self._execute_batch(output)
+        worker.before(output.offload)
+        result = self._execute_batch(output)
+        done = worker.after(output.offload, idle=output.total_num_scheduled_tokens == 0)
+        if result is not None:
+            result.completed_jobs = done
+        return result
+
+    def _execute_batch(self, output: SchedulerOutput) -> ModelRunnerOutput | None:
         self._update_states(output)
         if output.total_num_scheduled_tokens == 0:
             if self.rank == 0:
```

**为什么不改 Attention**　回载目的地就是 `self.kv_cache` 的物理页。每层 `k_cache`、`v_cache` 已经引用该池的视图。[prepare_inputs](../nanovllm/engine/model_runner.py) 继续按恢复后的 start 生成 positions 和写入槽位，并通过块表访问前缀。含 Prefill 的批次继续使用 varlen。纯 Decode 仍可回放 CUDA Graph。搬运、Event 查询和完成位归约全部放在 Graph 外部，不更换捕获时的 KV 基址。

**退出规则**　正常结束依赖调度器把 pending 排空。`close()` 是退出时保证锁页缓冲区生命期的最后一道保护。若后续增加取消接口，回载中的请求也要保留其目的页到 DMA 完成，届时跳过发布并归还 GPU 页及主存引用。不能直接从 `loading` 删除并立刻 `deallocate`。

<a id="step-9"></a>

## 9. GPU 验收一：物理页往返必须逐位一致

**新建 `check_kv_copy.py`**。从 GPU 的 4、1 号页保存到主存 0、2 号槽，随即覆盖原 GPU 页，再回载到不同的 0、3 号页。比较全部层的 K/V 位模式，并核对无关页没有变化。这个测试只需 PyTorch CUDA 和当前包，不加载模型权重。


```python
import torch
from nanovllm.engine.scheduler_output import OffloadMeta, TransferJob
from nanovllm.engine.kv_offload_worker import CPUOffloadingWorker


@torch.inference_mode()
def main():
    gpu = torch.randn(2, 3, 5, 256, 2, 128, device="cuda", dtype=torch.bfloat16)
    worker = CPUOffloadingWorker(gpu, capacity=3, world_size=1)
    assert worker.cpu.is_pinned()
    saved = gpu[:, :, [4, 1]].clone()
    other = gpu[:, :, 2].clone()
    store = TransferJob(10, 7, ((4, 0), (1, 2)))
    worker.before(OffloadMeta())
    assert worker.after(OffloadMeta(stores=(store,)), idle=False) == ()

    # Reuse the source pages while the deferred store is being submitted.
    worker.before(OffloadMeta(jobs_to_flush=(10,)))
    gpu[:, :, 4].zero_()
    gpu[:, :, 1].zero_()
    assert worker.after(OffloadMeta(), idle=True) == (10,)

    load = TransferJob(11, 8, ((0, 0), (3, 2)))
    worker.before(OffloadMeta(loads=(load,)))
    assert worker.after(OffloadMeta(), idle=True) == (11,)
    actual = gpu[:, :, [0, 3]].contiguous()
    assert torch.equal(actual.view(torch.int16), saved.contiguous().view(torch.int16))
    assert torch.equal(gpu[:, :, 2], other)
    worker.close()
    print("KV round trip: OK")


if __name__ == "__main__":
    main()
```

在 Linux GPU 主机的 `nano-vllm` 根目录执行。沿用项目的 CUDA PyTorch、FlashAttention、NCCL 和模型依赖。

```bash
python -m pip install -e . --no-deps
CUDA_VISIBLE_DEVICES=0 python check_kv_copy.py
```

预期打印 `KV round trip: OK`。如果失败，检查 GPU 物理页维、两个方向的页号顺序、覆盖前的等待和事件记录位置。数据复制没有改变 dtype，不能用宽松的浮点容差替代逐位比较。

<a id="step-10"></a>

## 10. GPU 验收二：强制淘汰，证明发生了回载

**新建 `check_kv_offload.py`**。使用 [ALEA-R4-3B-A0.7B-Base](https://huggingface.co/alea-institute/alea-r4-3B-A0.7B-Base) 的 BF16 配置。代码将 GPU 缓存上限设成 4 页，只为可重复地构造压力场景。固定输出 token 令不同实验的后续历史相同。`--backend torch` 仍在 GPU 上运行，便于把 KV 实验和自定义 MoE 编译分开。


```python
import argparse
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams


class Recorder:
    def __init__(self):
        self.rows = []

    def __call__(self, logits, temperatures):
        self.rows.append(logits.detach().float().clone())
        return torch.full((logits.size(0),), 2266, device=logits.device, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--backend", choices=["cuda", "torch"], default="torch")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--store-decode", action="store_true")
    p.add_argument("--save", type=Path, required=True)
    args = p.parse_args()
    if args.graph and args.backend != "cuda":
        p.error("Graph requires --backend cuda")
    llm = LLM(
        args.model, tensor_parallel_size=args.tp, expert_parallel_size=1,
        moe_backend=args.backend,
        enforce_eager=not args.graph, kv_offload_bytes=args.mib * 2**20,
        offload_prompt_only=not args.store_decode,
        kv_gpu_block_cap=4, kvcache_block_size=256, max_model_len=1024,
        max_num_batched_tokens=args.budget, max_num_seqs=4,
    )
    sch = llm.scheduler
    o = sch.offload
    assert len(sch.block_manager.blocks) == 4
    assert llm.model_runner.config.cpu_kv_blocks == args.mib // 32  # ALEA BF16
    rec = Recorder()
    llm.model_runner.sampler = rec

    def run(label, prompts, outputs=1):
        assert llm.is_finished()
        before = (o.stored, o.loaded, o.flushes)
        rec.rows.clear()
        for prompt in prompts:
            llm.add_request(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))
        prefill = decode = idle = 0
        for _ in range(100):
            if llm.is_finished():
                break
            _, p, d = llm.step()
            prefill += p
            decode += d
            idle += int(p + d == 0)
        assert llm.is_finished() and not o.pending and not o.loading and not o.ready
        assert len(sch.block_manager.free_block_ids) == 4
        assert all(b.ref_count == 0 for b in sch.block_manager.blocks)
        assert all(page.ready and page.readers == 0 for page in o.host.pages.values())
        assert len(o.host.idle) == len(o.host.pages)
        assert len(o.host.free) + len(o.host.pages) == llm.model_runner.config.cpu_kv_blocks
        result = torch.cat(rec.rows)
        assert result.size(0) == len(prompts) * outputs and torch.isfinite(result).all()
        delta = (o.stored - before[0], o.loaded - before[1], o.flushes - before[2])
        print(label, "prefill/decode/idle", prefill, decode, idle,
              "store/load/flush", delta, "evictions", o.host.evicted)
        return result, prefill, delta[1]

    a, b = [700] * 513, [701] * 769
    cold, p, h = run("cold A", [a])
    assert (p, h) == (513, 0)
    _, p, h = run("GPU hit A", [a])
    assert (p, h) == (1, 0)
    run("replace all GPU pages", [b])
    restored, p, h = run("A again", [a])
    if args.mib >= 160:
        assert (p, h) == (1, 2)
    if args.mib in (0, 32):
        assert (p, h) == (513, 0)
    print("A max_abs", (restored - cold).abs().max().item())

    # A short unrelated request can execute while A is loading.
    if args.mib >= 160:
        run("overwrite A once more", [[705] * 769])
        _, p, h = run("load + short", [a, [706] * 16])
        assert (p, h) == (17, 2)

    if args.budget == 1024:
        # Exactly four GPU pages are occupied before the first decode.
        flushes = o.flushes
        pair, _, reloaded = run("preempt", [[702] * 512, [703] * 512], 2)
        if args.mib >= 160:
            assert reloaded == 1 and o.flushes > flushes
        # The last token must still run even for an exact multiple of B.
        _, p, _ = run("boundary", [[704] * 512])
        assert p == 512
        _, p, _ = run("boundary hot", [[704] * 512])
        assert p == 256
    else:
        pair = torch.empty(0, device="cuda")
    # The first generated token acquires its own KV only on the decode step.
    prefix = [707] * 255
    old_stored = o.stored
    run("fill during decode", [prefix], outputs=2)
    expect = int(args.store_decode and args.mib >= 32)
    assert o.stored - old_stored == expect
    run("evict decode page", [[708] * 769])
    tail, p, h = run("reuse decode page", [prefix + [2266, 709]])
    if args.mib >= 160:
        assert (p, h) == (257 - 256 * expect, expect)
    torch.save({"cold": cold, "again": restored, "pair": pair, "tail": tail}, args.save)


if __name__ == "__main__":
    main()
```

### 10.1 先做单卡，再开分块和主存淘汰

每行命令是独立运行，顺序执行，避免同时占用同一通信端口和共享内存。模型已在当前工作区的 `../models/` 下。若显存不够单卡运行，使用第 10.3 节的多卡配置。

```bash
export MODEL=../models/ALEA-R4-3B-A0.7B-Base
export CUDA_VISIBLE_DEVICES=0
python check_kv_offload.py "$MODEL" --mib 0   --save off.pt
python check_kv_offload.py "$MODEL" --mib 256 --save on.pt
python check_kv_offload.py "$MODEL" --mib 32  --save lru.pt
python check_kv_offload.py "$MODEL" --mib 256 --budget 256 --save chunk.pt
python check_kv_offload.py "$MODEL" --mib 256 --store-decode --save decode.pt
```

| 场景 | 必须观察到的现象 |
| --- | --- |
| 首次 A，513 token | Prefill 513 行，开启且空间充足时写回 2 页 |
| GPU 仍保留 A | Prefill 1 行，H2D 0 页。这只能证明 GPU 前缀命中 |
| 769 token 的 B 后再运行 A | 关闭卸载时 Prefill 513 行。256 MiB 时加载 2 页、只算 1 行 |
| 32 MiB 主存 | 仅有 1 个逻辑槽，B 替换 A 的首块，再次访问 A 必须回退重算 |
| 回载 A 与短请求并存 | A 的拷贝期间允许其他请求执行，总 Prefill 为 1+16 行 |
| 两个 512 token 请求，各生成 2 个 token | 第一个 Decode 要第 5 页，触发抢占。恢复时一个前缀页在 GPU，另一个从主存回载。旧 store 必须有 flush |
| 512 token 整页对齐 | GPU 热命中只跳过 256 行，最后一页参与计算并产生 logits |
| 预算 256 | 513 token 分成 256、256、1。前两段分别产生 1 个新满页，最后 1 行不产生 store |
| Decode 写满第 256 行 | 主存 256 MiB，默认策略下再次提交需算 257 行。加 `--store-decode` 时应回载 1 页，只算最后 1 行 |

**为什么 Decode 测试要生成两个 token**　255 行 Prefill 后，采样器返回固定 token 2266，此刻还没有它的 KV。下一轮 Decode 处理 2266，写满第 256 行，再采样第二个 token。此时只有第一枚生成 token 已经写入 KV。用另一条长请求覆盖 GPU 池，再提交相同的 256 行历史和一个新尾 token 709，就能单独验证这张由 Decode 填满的页是否保存成功。

**为什么能验证抢占**　预算 1024 时，两条 512 token 的 prompt 在同一步占满四个物理页。上一轮的 store 还处于延迟提交状态。第一条请求下一步扩页，原调度器从 running 尾部选第二条请求，按逆序释放其页。第一条请求复用被抢占请求的末页，必须等该页旧数据安全写回。第二条请求恢复时的完整历史长度是 513，原来的第一页仍在 GPU，第二页从主存补齐，然后从位置 512 解码。若换了释放顺序或分配策略，先检查物理页轨迹，再调整此处精确命中数的断言。

### 10.2 对照固定历史的 logits

```bash
python - <<'PY'
import torch
a = torch.load("off.pt", map_location="cuda", weights_only=True)
b = torch.load("on.pt", map_location="cuda", weights_only=True)
for name in ("cold", "again", "pair", "tail"):
    x, y = a[name], b[name]
    assert x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
    err = (x - y).abs()
    print(name, "max_abs", err.max().item(), "mean_abs", err.mean().item(),
          "top1", (x.argmax(-1) == y.argmax(-1)).float().mean().item())
PY
```

物理页往返要求位级一致。整模重算和命中后的查询长度不同，FlashAttention 可能选择不同计算路径，且 MoE 的 Top-K 对分数接近的专家较敏感。先比较冷启动的重复运行噪声，再评估回载后的误差。若有异常，按首个分歧层检查对应的 K/V 页和 position，避免只看生成文本。`pair` 仅对比同预算、同请求顺序的 1024 预算实验。

要单独对照 Decode 写满的页，将上面两份文件换成 `on.pt` 和 `decode.pt`，重点检查 `tail` 的误差及对应运行的回载页数。

### 10.3 验证 TP 和 CUDA Graph

```bash
export CUDA_VISIBLE_DEVICES=0,1
python check_kv_offload.py "$MODEL" --tp 2 --mib 0   --save tp_off.pt
python check_kv_offload.py "$MODEL" --tp 2 --mib 256 --save tp_on.pt
python check_kv_offload.py "$MODEL" --tp 2 --mib 256 --backend cuda --save eager.pt
python check_kv_offload.py "$MODEL" --tp 2 --mib 256 --backend cuda --graph --save graph.pt
```

将第 10.2 节的文件名依次替换为 `tp_off.pt/tp_on.pt` 和 `eager.pt/graph.pt`。最后两条需要现有的 CUDA MoE 后端已经可用。TP 比较只切换主存预算，Graph 比较只切换回放模式。多卡由引擎自己启动，不需要额外套 `torchrun`。若模型专家在每卡完整复制放不下，可在脚本中把 `expert_parallel_size=1` 改成 `expert_parallel_size=args.tp`，整组对照都使用相同设置。

<a id="step-11"></a>

## 11. 在实际负载里使用与优化

完成上面的实现后，常规调用只需传入预算。移除 `kv_gpu_block_cap=4`，恢复自动 GPU 页池。下例保留默认的只卸载 prompt 满页策略。

```python
from nanovllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        "../models/ALEA-R4-3B-A0.7B-Base",
        kv_offload_bytes=512 * 2**20,
        offload_prompt_only=True,
        max_num_batched_tokens=1024,
        max_num_seqs=8,
        max_model_len=2048,
        moe_backend="cuda",
    )
    results = llm.generate(["The parties agree that " * 128], SamplingParams(max_tokens=32))
    print(results[0]["text"])
    o = llm.scheduler.offload
    print("D2H pages", o.stored, "H2D pages", o.loaded, "LRU evictions", o.host.evicted)
```

单次短请求可能只有 D2H，没有回载收益。长文问答、多轮对话、相同系统前缀跨请求复用，且工作集大于 GPU 空闲前缀容量时，更容易观察到 H2D 命中。对重复生成内容或长 Decode 抢占频繁的负载，可以额外对照 `offload_prompt_only=False`。

### 性能测量顺序

1. 用同一模型、TP、预算、并发与输入顺序做关闭和开启两组实验。保留原生采样器，不要带 `Recorder` 计时。先预热，正式测量用另一组前缀，区分 GPU 热命中、主存命中和完全冷启动。
2. 对每个实验记录 D2H/H2D 页数、`flushes`、主存淘汰数、实际 Prefill 行数和空计算步数。`loaded × B` 是本轮从主存恢复的 token 数。传输字节按页数乘以所有 rank 合计的每页字节计算。
3. 用 `llm.step()` 循环记录提交到首个 token 的 TTFT、相邻输出间隔及总生成吞吐。额外记录最后一个输出到 pending 排空的时间。本实现会等最后的 store 完成才从 `generate` 返回，短批次可能受排空时间影响。
4. 在 Nsight Systems 中观察两条复制流和计算流。固定前缀长度，比较 `回载及等待耗时 + 后缀计算耗时` 与 `完整重算耗时`。若复制和同步更贵，优先减少低复用页的 D2H，而非盲目增加主存。

| 现象 | 优先检查或优化 |
| --- | --- |
| 有 store 没有 load | GPU 仍命中、主存过小、首个前缀块缺失，或页没有填满。先复现四页压力测试 |
| 回载后 logits 明显错误 | 页号方向、全部 2×L 个 plane、旧页覆盖前的 Event、发布时点、恢复页表是否完整 |
| 多卡挂起 | 各 rank 的 job ID 列表和顺序、零 token 路径、非 rank 0 是否也执行了 after、集合通信顺序 |
| 锁页内存不足 | 减小总预算，检查操作系统内存限制和其他进程的锁页开销 |
| 复制调用过多 | 先看连续区间合并率，再考虑移植 vLLM 的批量 DMA 描述符，保持相同的 job 与 Event 契约 |
| 大量冷前缀只写不读 | 加入命中次数门槛或最小可恢复长度，分别测 D2H 流量、命中率和 TTFT |
| TP 完成位同步占比高 | 改为异步回执和按 job 计数，在最后一个 rank 完成前仍禁止发布或回收 |

**验收底线**　关闭时保持原有计算路径。开启时能证明 GPU 页被覆盖、主存页真正回载、数据逐位一致、抢占恢复后无需错误重算、空闲时无遗留任务或引用。本文只提供实现步骤、预期断言与 GPU 测试命令，不包含实卡结果。
