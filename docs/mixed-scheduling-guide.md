# 第一题：把 nano-vLLM 的分阶段调度改成混合调度

本文以工作区的 nano-vLLM `bb823b3` 和 vLLM V1 `238cb2b191` 为参照。在同一轮先为已有 Decode 请求分配 token，再用剩余预算给队首 Prefill 推进一段，最后把这些请求交给 Runner 做一次模型前向。初版沿用整序列预分配和现有抢占机制，KV 按需分配留到下一题。本题的验收以输入、KV 已计算位置和采样结果为准。

## 1. 先读懂两个实现

| 看什么 | nano-vLLM 当前行为 | vLLM V1 对照 |
| --- | --- | --- |
| Scheduler 输出 | 返回 `(seqs, is_prefill)`。只要选到一个 Prefill，就在 Decode 循环前返回。 [nano Scheduler](/D:/github/new_vllm/nano-vllm/nanovllm/engine/scheduler.py:25) | `SchedulerOutput.num_scheduled_tokens` 按请求 ID 记每个请求本轮的 token 数，并提供总数。先处理运行中的请求，再考虑等待队列。 [vLLM Scheduler](/D:/github/new_vllm/vllm/vllm/v1/core/sched/scheduler.py:562) · [vLLM SchedulerOutput](/D:/github/new_vllm/vllm/vllm/v1/core/sched/output.py:225) |
| 哪些 token 还要算 | `num_tokens - num_cached_tokens`。前者包含已知输入和生成历史，后者是已有有效 KV 的前缀长度。 [nano Sequence](/D:/github/new_vllm/nano-vllm/nanovllm/engine/sequence.py:18) | 核心也是目标 token 数减去 `num_computed_tokens`，再受预算限制。源码还计入 speculative token 和 output placeholder。 [vLLM token 预算](/D:/github/new_vllm/vllm/vllm/v1/core/sched/scheduler.py:657) |
| GPU 输入从哪里来 | `prepare_prefill()` 已经按请求计算区间，构造扁平输入和 varlen 元数据。`prepare_decode()` 为现有 Decode kernel 和 CUDA Graph 准备输入。 [nano Runner](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:129) | 按请求重复索引，逻辑位置由已计算量加本轮局部位置得到。`query_start_loc` 划分各请求 Query 区间。 [vLLM 输入准备](/D:/github/new_vllm/vllm/vllm/v1/worker/gpu_model_runner.py:1993) |
| 哪些请求产出 token | 当前先为每条请求采样，`postprocess()` 再跳过未追平的 Prefill。 [nano postprocess](/D:/github/new_vllm/nano-vllm/nanovllm/engine/scheduler.py:81) | V1 根据本轮结束位置构造 `discard_request_mask`。当前检出的普通生成路径会为部分请求计算尾行 logits，再丢弃对应采样结果。 [vLLM mask](/D:/github/new_vllm/vllm/vllm/v1/worker/gpu_model_runner.py:2104) · [vLLM logits 索引](/D:/github/new_vllm/vllm/vllm/v1/worker/gpu_model_runner.py:2244) |

把 vLLM 的思路落到当前仓库时，沿用 nano 已有的 `Sequence` 和同步执行。vLLM 在调度后更新 `num_computed_tokens`，并单独跟踪在途 token。nano 的 `num_cached_tokens` 继续在 Runner 返回后提交，前缀命中由 `allocate()` 先登记。 [vLLM 进度更新](/D:/github/new_vllm/vllm/vllm/v1/core/sched/scheduler.py:1521) · [nano allocate](/D:/github/new_vllm/nano-vllm/nanovllm/engine/block_manager.py:75)

## 2. 先定义调度与执行之间的契约

需要尽量对齐 vLLM V1 时，直接从 [调度与执行契约重构文档](./mixed-scheduling-contract.md) 开始。重构路径涵盖请求级消息、worker 缓存、统一调度、按需 KV 和按 ID 回填。本文其余步骤使用下述轻量接口。

每个请求本轮计算半开区间 `[start, end)`。一次同步 `step()` 内，可直接用 `Sequence` 上已有字段表达计划，并用一个小的 `SchedulerOutput` 封装有序列表。这样可以沿用 `hash_blocks(seq)`、现有 block table 和序列化方式。把 dataclass 放在 `scheduler.py` 模块顶层即可，方便 Runner 导入及 pickle。

```python
@dataclass
class SchedulerOutput:
    scheduled_seqs: list[Sequence]
```

| 计划信息 | 来源及约束 |
| --- | --- |
| `start` | `seq.num_cached_tokens`。若本轮有前缀命中，在 `allocate()` 返回后取值。 |
| `num_scheduled_tokens` | `seq.num_scheduled_tokens`，即 Query 长度。每项都大于 0。 |
| `end` | `start + num_scheduled_tokens`，即当前请求可见的 KV 长度。要求 `end <= len(seq)`。 |
| `seq.is_prefill` | 请求级阶段标记。等待队列中的初始输入或抢占重算都属于 Prefill，即使这一轮只剩 1 token。 |
| 采样条件 | 本轮的 `end == len(seq)`，用追加新 token 之前的长度判断。Decode 通常是 `start == len(seq) - 1`，也满足此条件。 |
| 顺序 | `scheduled_seqs` 里的请求各出现一次。输入切片、block table 行、logits 行与回填结果共享同一顺序。 |

维护两个总量约束：`sum(seq.num_scheduled_tokens for seq in scheduled_seqs) <= max_num_batched_tokens`，以及 `len(scheduled_seqs) <= max_num_seqs`。其中 `max_num_seqs` 沿用 nano 当前每轮执行名额的含义。若后续引入异步 step，再把这些可变字段升级成独立快照。

建议分两次改。第一遍改接口，保持原调度次序，用纯 Prefill、纯 Decode 和两个连续 chunk 核对契约。第二遍开启同轮选人。第一遍结束时，Runner 已经能接收请求级计划，后续开启混合只需要改选人和检查元数据。

## 3. 修改 Scheduler：Decode 先拿预算，Prefill 使用余额

需要逐段替换代码时，可以打开 [Scheduler 实施细则](./mixed-scheduling-scheduler.md)。其中包含完整的 `schedule()` 草稿、与上游 vLLM 的逐项对照，以及纯 CPU 验收步骤。

### 3.1 先从 running 选择 Decode

将现有 Decode 循环移到前面。每轮先设 `token_budget = self.max_num_batched_tokens`，保留一个临时的 `scheduled_decode` 列表。只在还剩 token 和 batch 名额时从 `running.popleft()` 取请求。沿用 `can_append()`、`may_append()` 和尾部抢占，给成功选中的请求设置 `num_scheduled_tokens = 1`、`is_prefill = False`，预算减 1。

这一轮已选中的请求先放在临时列表。后续的 `running.pop()` 只能抢占尚未选中的请求，避免释放本轮输入需要的 KV。Decode 扫描结束，执行现有的 `self.running.extendleft(reversed(scheduled_decode))`，保持已有运行顺序。 [nano Decode 与抢占](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L57-L79)

初版可采用以下规则。发生抢占且本轮已有 Decode 时，暂缓这一轮的 Prefill，避免马上抢回刚释放的页。若发生抢占但 Decode 列表为空，允许用剩余预算尝试等待队列的重算。还有待处理请求且两个阶段都排不出 token 时，显式报出无进展并检查页池容量。vLLM 的等待队列扫描也会检查本轮是否抢占，其运行时还有独立的排队与恢复机制。 [vLLM 等待队列](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L855-L872)

### 3.2 用同一份预算选择 Prefill

继续使用 `waiting[0]`。无 block table 时先调用现有 `can_allocate(seq)`，用命中块数计算预计起点。有 block table 时用 `seq.num_cached_tokens`。首个 Prefill 可按剩余预算截成 chunk，之后仍按当前策略只接纳本轮能算完的请求。把原来的 `and scheduled_seqs` 改成检查 `scheduled_prefills`，否则只要已有一个 Decode，队首长请求就会被拒绝切块。

```python
# The original cache check supplies start before allocation.
num_tokens = len(seq) - start
if token_budget < num_tokens and scheduled_prefills:
    break

# Allocate as before if the sequence does not have a block table.
seq.is_prefill = True
seq.num_scheduled_tokens = min(num_tokens, token_budget)
token_budget -= seq.num_scheduled_tokens
```

检查名额时使用两个列表的长度之和。完整 Prefill 沿用现有队列迁移，提前从 `waiting` 移到 `running`，保留它当前的 `is_prefill = True`。部分 Prefill 保留在 `waiting` 队首，原有页表跟着请求继续使用。Decode 扫描已结束，所以完成 Prefill 的请求下一轮才会进入 Decode。最后只返回一次 `SchedulerOutput(scheduled_decode + scheduled_prefills)`。 [nano Prefill 循环](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L55)

这个版本把 Decode 优先作为明确策略。当 Decode 占满 token 预算或执行名额时，等待队列会继续等待。初版验证使用确实有余额的负载。

## 4. 修改 Runner：用一份 varlen 输入跨阶段执行

从 `run(scheduler_output: SchedulerOutput)` 拿到请求列表。用 `use_varlen = any(seq.is_prefill for seq in seqs)` 选择执行路径。纯 Decode 继续走 `prepare_decode()` 和已有 Graph 条件。纯 Prefill 或混合批走现有 `prepare_prefill()`，可以将该方法改名为 `prepare_varlen()`。保留 `Context.is_prefill` 作为现有底层参数，由 `use_varlen` 传入。在 Attention 和 LM head 中，这个参数选择的是输入布局。 [nano run 与 Graph](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:195) · [nano Context](/D:/github/new_vllm/nano-vllm/nanovllm/utils/context.py:5)

### 4.1 输入、逻辑位置和物理槽位

1. Prefill 用 `seq[start:end]`。Decode 直接取 `seq.last_token`，因为 TP 反序列化后的 Decode `token_ids` 是空列表。两个阶段都用 `range(start, end)` 建逻辑位置。可以沿用当前的按块生成槽位逻辑。 [nano varlen 构造](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:129) · [nano Sequence 序列化](/D:/github/new_vllm/nano-vllm/nanovllm/engine/sequence.py:72)
2. 对每个请求向两个前缀和数组分别累加 `end - start` 与 `end`。在包含历史的混合批里，`cu_seqlens_k[-1] > cu_seqlens_q[-1]`，所以为每个请求构造一行 block table，连同从位置 0 开始的 Prefill 一并传给 Attention。KV 读取长度由各请求自己的 `end` 限制。
3. 对任一逻辑位置 `p`，物理槽位是 `seq.block_table[p // block_size] * block_size + p % block_size`。`slot_mapping` 只为新算的 token 填槽，长度与 `input_ids` 和 `positions` 一致。Attention 先把当轮 K/V 写入槽位，再用 paged varlen 读取历史和当轮写入的 KV。因果掩码右对齐时，序列内第 `i` 个 Query 的可见 key 上界为 `i + k_len - q_len`，因此单 token Decode 能读到逻辑位置 `end - 1`。 [nano Attention](/D:/github/new_vllm/nano-vllm/nanovllm/layers/attention.py:59) · [FlashAttention 接口说明](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/flash_attn/flash_attn_interface.py)

### 4.2 TP 和 warmup 一起修改

`use_varlen` 在所有 rank 上必须一致。`Sequence.__getstate__()` 目前按 `is_prefill` 选择传完整 token 列表或一个 `last_token`，而 payload 本身并未保存 `is_prefill`。把这个字段加入 pickle tuple，并在 `__setstate__()` 解包，保留两种 token 表示。LM head 和 TP gather 仍在所有 rank 上执行，采样由 rank 0 完成。 [nano Sequence pickle](/D:/github/new_vllm/nano-vllm/nanovllm/engine/sequence.py:72) · [nano TP 调用](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:68) · [nano LM head](/D:/github/new_vllm/nano-vllm/nanovllm/layers/embed_head.py:56)

`warmup_model()` 也直接调用 `run`。修改为传入新的 `SchedulerOutput(seqs)`，保持每个 warmup 请求从 0 开始且走 varlen。warmup 发生在 KV 池分配之前，保留无 block table 时绕过槽位构造的分支。Graph 仍用原始 Decode 布局捕获。`run()` 在 `finally` 中执行 `reset_context()`，让正常和异常退出都清理本轮上下文。 [nano warmup](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:91) · [nano Graph capture](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:222)

## 5. 修改输出：先对齐采样，再提交 KV

现有 varlen LM head 用 `cu_seqlens_q[1:] - 1` 选出每条请求这一段的最后一行，得到每请求一行的 logits。纯 Decode 天然也是每请求一行。初版复用这部分，只在 rank 0 调用 sampler 前筛选。

1. 按计划顺序找出 `seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq)` 的请求下标，称为 `sample_indices`。
2. 用同一下标取 logits 行和请求的 temperature。整批都是部分 Prefill 时，跳过 sampler。
3. 把采样值按下标回填到一个长度等于请求数的 `list[int | None]`。部分 Prefill 的位置放 `None`，非 0 rank 返回 `None`。引擎只消费 rank 0 的返回值。
4. `postprocess()` 按 `zip(seqs, token_ids, strict=True)` 遍历。每项先运行 `hash_blocks(seq)`，再推进 `num_cached_tokens`，最后清零 `num_scheduled_tokens`。满块登记需要提交进度前的旧边界和本轮 token 数。
5. 校验 `token_id is not None` 与进度追平条件一致。仅有采样值时执行 `append_token()`、EOS 检查、输出长度检查和完成后的页释放。用 `is None` 判断占位，因为 token ID 0 同样有效。追加的 token 进入逻辑序列，它的 KV 由下一轮 Decode 写入。

[nano LM head](/D:/github/new_vllm/nano-vllm/nanovllm/layers/embed_head.py:56) · [nano 采样](/D:/github/new_vllm/nano-vllm/nanovllm/engine/model_runner.py:190) · [nano KV hash](/D:/github/new_vllm/nano-vllm/nanovllm/engine/block_manager.py:110) · [nano 回填](/D:/github/new_vllm/nano-vllm/nanovllm/engine/scheduler.py:81)

## 6. 修改 Engine：每步一次 Runner 调用，两项统计

`step()` 按顺序调用 `schedule()`、`model_runner.call("run", scheduler_output)` 和 `postprocess()`。调用回填前统计 Prefill 与 Decode 各自的新算 token 数，因为回填会清零 `num_scheduled_tokens`。当前用正负号表示两种批次的单个数字无法表示混合轮。可以直接返回 `(outputs, num_prefill_tokens, num_decode_tokens)`，并同步更新仓库里的 `generate()`。同一个 step 的两个吞吐值用同一段耗时作分母。直接调用 `step()` 的外部脚本需要同步解包新返回值，`generate()` 的生成结果格式沿用现有契约。 [nano step](/D:/github/new_vllm/nano-vllm/nanovllm/engine/llm_engine.py:49) · [nano generate](/D:/github/new_vllm/nano-vllm/nanovllm/engine/llm_engine.py:60)

## 7. 手算第一题并逐层验收

设置 block size 为 256、token budget 为 257、batch 名额至少为 2。A 的 prompt 长 128，已生成第一个 token，当前 `len(A) = 129`、`A.num_cached_tokens = 128`。随后提交 300 token 的 B。例子假设 B 无前缀命中、A 未结束、页池空间充足。

| 观察点 | A | B |
| --- | --- | --- |
| Scheduler 的请求顺序 | 第 1 个 | 第 2 个 |
| 执行区间 | `[128, 129)` | `[0, 256)` |
| Query 长度 / KV 长度 | `1 / 129` | `256 / 256` |
| 逻辑位置 | `[128]` | `[0, …, 255]` |
| LM head 在扁平 hidden states 上的尾行索引 | `0` | `256` |
| 是否采样 | 是 | 否 |
| 本轮回填后有效 KV 长度 | `129` | `256` |
| 本轮回填后已知 token 数 | `130` | `300` |

- `cu_seqlens_q = [0, 1, 257]`，`cu_seqlens_k = [0, 129, 385]`，`max_seqlen_q = 256`，`max_seqlen_k = 256`。
- 假设 A 的物理页为 `[7]`，B 的为 `[11, 12]`，则传给 kernel 的 block table 是 `[[7, -1], [11, 12]]`，本轮 `slot_mapping = [1920, 2816, …, 3071]`，共 257 个槽位。
- Runner 做一次模型前向，返回 `[a_token_id, None]`。Engine 本轮统计 Prefill 256、Decode 1。B 首轮已经持有两个预留页，写满并登记的是第一个页。下一轮 B 计算 `[256, 300)`，用第二页的前 44 个槽位并开始采样。后续改为按需分配时，B 的物理页数验收才会从首轮 1 页变成下一轮 2 页。

### 验证顺序

| 层级 | 怎么触发 | 核对什么 |
| --- | --- | --- |
| Scheduler，不用 GPU | 用小页池和实际 `Sequence` 建状态。提交 A 的 128 token，模拟一次 `postprocess` 使它追加首 token，再提交 B。 | A、B 同轮入选。B 在 waiting 中留存并持有页表。对 `max_num_batched_tokens = 1` 再测一次，Decode 恰好用完预算时只选 A。 |
| pickle，不用 GPU | 对混合计划做 `pickle.loads(pickle.dumps(plan))`。 | Decode 恢复 `last_token` 与阶段标记。Prefill 恢复列表及区间。两种视图都能提供 Runner 所需的数据。 |
| 采样回填，不用 GPU | 直接给 `postprocess()` 传 `[0, None]`，再构造一个只有未完成 Prefill 的轮次。 | A 追加 ID 0，B 只推进 KV。整批部分 Prefill 能提交进度。推完 B 下一段后，B 按自己的下标拿到首 token。 |
| KV 边界，不用 GPU | 构造 Decode 起点恰好是 256 的请求，并限制可用页，触发一次现有抢占。 | Decode 跨块时多领一页。已选中的请求持有原来的页，重算的请求以 Prefill 路径恢复。共享满块在另一个请求释放后仍可读。 |
| Qwen3-0.6B 单卡 | 用 `tensor_parallel_size=1`、`enforce_eager=True`，从 `add_request()` 与 `step()` 复现 A/B。固定输入和历史 token，对比 A 混合批及纯 Decode 的采样前 logits，再对比 B 最后一段独跑和混跑的 logits。 | 数值在所用精度的合理容差内。检查输入一致、各请求行索引一致。再关闭 `enforce_eager` 检查混合轮仍走 varlen，纯 Decode 能 replay 既有 Graph。 |

若 A 的 logits 先出现偏差，优先看 Decode 的 `last_token`、position 128、`end=129` 和页表行。若 B 在最后一段才出错，检查该轮起点是否为 256，第一块是否仍绑定同一个物理页，以及 sampler 是否使用了 B 对应的行。若单卡通过而 TP 报错，先比较各 rank 的 `seq.is_prefill`、扁平输入长度和 logits 行数。
