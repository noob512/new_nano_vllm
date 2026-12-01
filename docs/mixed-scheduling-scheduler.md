# nano-vLLM 混合调度的 Scheduler 实施细则

本文使用轻量的 `SchedulerOutput(scheduled_seqs=...)` 接口。若采用 vLLM V1 的请求消息、worker 缓存与统一运行队列，请按 [调度与执行契约重构文档](./mixed-scheduling-contract.md) 的 Scheduler 章节实施。

修改入口是 `D:/github/new_vllm/nano-vllm/nanovllm/engine/scheduler.py` 的 `Scheduler.schedule()`。目标是让 A 的 Decode 和 B 的 Prefill chunk 共用一轮的 token 预算，并按 `[A, B]` 返回同一个计划。一次混合前向由 Runner 接完计划后执行。建议先接通总指南第 2、4、5、6 节的计划、执行和回填接口，再启用本文的调度顺序。 [混合调度总指南](./mixed-scheduling-guide.md) · [nano-vLLM Scheduler 基线](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L92)

## 1. 两份源码分别怎么调度

### nano-vLLM `bb823b3`

1. **先扫描 `waiting`。** 从队首尝试获得页表。请求已有页表时，用 `num_cached_tokens` 续算。第一个 Prefill 可以吃掉剩余预算做部分 chunk。首个 Prefill 已选入时，后续请求需要能在余额内算完。完整 Prefill 移入 `running`，部分 Prefill 仍留在 `waiting`。 [Prefill 与队列迁移](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L29-L52)
2. **选中 Prefill 就返回。** 第 54–55 行的 `return scheduled_seqs, True` 将整个 step 交给 Prefill。只有 Prefill 没选到请求时，才执行 Decode 循环。A 已在 `running`、B 新到 `waiting` 时，原版会先返回 B 的 Prefill 计划。 [阶段返回和 Decode 入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L54-L73)
3. **Decode 一次调度一个输入 token。** 从 `running` 左端取请求。跨页且空间不足时，从右端抢占其他请求。已选中的请求临时放在队列外，扫描结束时放回左端。原 Decode 循环只检查请求名额，这次要补上 token 预算。 [Decode 和抢占](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L57-L79)

### vLLM V1 `238cb2b191`

1. **先扫 RUNNING，逐请求计算工作量。** `schedule()` 的开头说明调度单位是请求的 token 差额。简化到普通生成，差额是已知 token 数减去 `num_computed_tokens`。普通 Decode 通常差 1，未完成的 Prefill 可以差很多。运行中的请求先消耗同一份 `token_budget`，每个结果写入 `num_scheduled_tokens[request_id]`。 [调度注释与预算](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L562-L585) · [运行队列](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L611-L673) · [记录和扣减](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L802-L810)
2. **再扫 WAITING。** 当前检出的实现先检查本轮没有抢占、调度允许继续以及还有可用名额。准入时结合前缀命中、预算和 chunked prefill 配置确定本轮 token 数，调用 `allocate_slots()`，成功后进入 `running`，再扣除本轮工作量。已经准入的部分 Prefill 下一轮由 RUNNING 扫描处理。 [等待队列准入](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L855-L872) · [Chunk 截断](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1067-L1082) · [分配和迁移](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1157-L1172) · [加入 running 与扣减](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1242-L1266)
3. **一个 step 返回一份结果。** `SchedulerOutput` 含每个请求的工作量和总数。优先级策略下，若抢占了已经选入的请求，vLLM 还会从计划撤销它、清理分配记录并归还预算。本文继续利用 nano 的临时列表保护已选请求，因此每次抢占只处理尚未选入的请求。 [vLLM 输出](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/output.py#L224-L240) · [vLLM 抢占回滚](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L746-L796)

本次沿用 vLLM 的**先照顾已在执行的请求、共享预算、按请求记录工作量**。nano 的初版继续让未完成的 Prefill 留在 `waiting`，因此本地的 RUNNING 扫描可以专门处理 Decode。nano 的 `max_num_seqs` 继续限制本轮被选中的请求数。对应的 vLLM 变量 `max_num_running_reqs` 用于限制驻留运行队列大小。 [nano 队列和名额](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L10-L17) · [vLLM 名额检查](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L859-L866)

## 2. 按原文件的位置修改

| 位置（原行号） | 写什么 | 为什么 |
| --- | --- | --- |
| 导入区，第 1 行，及 `class Scheduler` 上方 | 导入 `dataclass`，增加模块级 `SchedulerOutput`，字段为 `scheduled_seqs: list[Sequence]`。已完成总指南接口改造时，复用已有类型。 | 固定有序的计划契约，方便 Runner 和 TP worker 使用同一类型。 |
| `schedule()` 开头，第 25–27 行 | 返回类型改为 `SchedulerOutput`，初始化 `token_budget`、`scheduled_decode`、`scheduled_prefills`、`preempted`。 | 一个预算贯穿两轮扫描。两个列表分别用于保护 Decode、判断是否允许 Prefill 切块，最后合并。 |
| 原 Decode 段，第 57–72 行 | 把逻辑移到初始化之后。增加 `token_budget > 0` 条件。任一次抢占设置 `preempted = True`，每次成功选中才扣 1。结束时将选中的 Decode 放回 `running`。 | 保证跨页失败的请求不占预算，保护已经拿到本轮页表的请求，并保持原运行顺序。 |
| 原 Prefill 段，第 29–52 行 | 移到 Decode 段之后。用 `token_budget` 作为剩余量，使用两个列表的总长度检查名额。用 `scheduled_prefills` 单独判断第一个 Prefill。 | A 的 Decode 已经选入后，B 仍能作为首个 Prefill 切块。两类请求共享 batch 名额。 |
| 原第 54–55、71、73 行的返回和断言 | 将合并计划、无进展诊断和唯一的返回放在函数末尾。 | Engine 一次拿到两个阶段的计划。两个队列都尝试之后才能判断该轮是否能前进。 |
| `preempt()` 与 `postprocess()`，原第 75–92 行 | 沿用 `preempt()`。回填沿用总指南的请求级接口，并由回填提交本轮计算进度。 | `preempt()` 已能归还页、清除 KV 进度并保留 token 历史。调度时只有已经命中的前缀会由 `allocate()` 登记到进度。 |

## 3. 按执行顺序读替换代码

**Decode 的一步从 `len(seq) - 1` 开始。** 同步 step 的入口上，`running` 中的普通 Decode 请求具有 `num_cached_tokens == len(seq) - 1`。上轮已经追加的那个 token 本轮才写入 KV。取出请求后先调用 `can_append()`。K/V 页是 256 token 时，`len(seq) == 257` 代表逻辑位置 256 需要第二页。尾部抢占后重新检查容量，因为被抢占的页可能仍由其他请求引用。 `while … else` 的 `else` 只在循环正常退出时运行，包括一开始就有空间的情况。自抢占的 `break` 跳过整个入选分支。 [nano KV 页增补](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L94-L108)

**已选请求的临时列表也保护它们的页。** 若初始 `running = [A, C, D]`，选中 A 后队列只剩 `[C, D]`。C 扩页失败时先尝试抢占 D，必要时再抢占 C 自己。A 的页始终留给这轮执行。假设 A、C 都选中且 D 仍在队列里，`extendleft(reversed([A, C]))` 得到 `[A, C, D]`。直接 `extendleft([A, C])` 会得到 `[C, A, D]`。

**抢占时通过一个条件决定本轮是否继续准入。** 有抢占且已有 Decode 时先执行手里的计划，避免本轮把释放的页又给回等待请求。有抢占但没有 Decode 选中时，允许尝试从 `waiting` 队首重算，避免同步 Engine 拿到空计划。若队首仍然拿不到页，抛出带队列长度、空闲页和剩余预算的错误。这个兜底是为 nano 同步 step 设计的。使用上游的等待队列条件时，任何抢占都会跳过它这一轮的普通等待准入。

**Prefill 先知道范围，再实际领页。** `can_allocate()` 返回 `-1` 或命中的完整前缀块数。返回 0 代表可分配且无前缀命中。对刚到的请求，先用 `num_cached_blocks * block_size` 估算起点，确认它符合预算及首个 Prefill 的切块规则之后再调用 `allocate()`。续算请求已有页表，直接从已提交的 `num_cached_tokens` 开始。尾部不足以跑完整条请求时，只有 `scheduled_prefills` 为空才允许切 chunk。 [nano 查页与领取页](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L92)

**队列迁移以本轮终点为准。** 设 `end = start + seq.num_scheduled_tokens`。到达当前已知 token 总数时，将请求从等待队首移到 `running` 尾部，并保留本轮 `is_prefill = True`。若请求未结束，LM head 产出的新 token 将在下一轮进入 Decode。剩余 Prefill 留在队首，执行成功后提交这段进度。对于抢占后的重算，终点仍然是 `len(seq)`，它包含已生成 token 的历史。

## 4. 完整代码草稿

先在文件顶部补充导入，再在 `class Scheduler` 前定义以下输出类型。

```python
from dataclasses import dataclass


@dataclass
class SchedulerOutput:
    scheduled_seqs: list[Sequence]
```

下面的方法替换原第 25–73 行的整个 `schedule()`。代码块可直接放进 `class Scheduler`。

```python
    def schedule(self) -> SchedulerOutput:
        token_budget = self.max_num_batched_tokens
        scheduled_decode: list[Sequence] = []
        scheduled_prefills: list[Sequence] = []
        preempted = False

        # Schedule running decode requests first.
        while (
            self.running
            and token_budget > 0
            and len(scheduled_decode) < self.max_num_seqs
        ):
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                preempted = True
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                self.block_manager.may_append(seq)
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                scheduled_decode.append(seq)
                token_budget -= 1

        self.running.extendleft(reversed(scheduled_decode))

        # Allow recomputation if preemption left no decode work to execute.
        if not preempted or not scheduled_decode:
            while (
                self.waiting
                and token_budget > 0
                and len(scheduled_decode) + len(scheduled_prefills)
                < self.max_num_seqs
            ):
                seq = self.waiting[0]
                if seq.block_table:
                    start = seq.num_cached_tokens
                else:
                    num_cached_blocks = self.block_manager.can_allocate(seq)
                    if num_cached_blocks == -1:
                        break
                    start = num_cached_blocks * self.block_size

                num_tokens = len(seq) - start
                if num_tokens > token_budget and scheduled_prefills:
                    break

                if not seq.block_table:
                    self.block_manager.allocate(seq, num_cached_blocks)
                seq.num_scheduled_tokens = min(num_tokens, token_budget)
                seq.is_prefill = True
                token_budget -= seq.num_scheduled_tokens
                scheduled_prefills.append(seq)

                if start + seq.num_scheduled_tokens == len(seq):
                    seq.status = SequenceStatus.RUNNING
                    self.waiting.popleft()
                    self.running.append(seq)

        scheduled_seqs = scheduled_decode + scheduled_prefills
        if not scheduled_seqs:
            raise RuntimeError(
                "Scheduler could not produce a batch "
                f"(running={len(self.running)}, waiting={len(self.waiting)}, "
                f"free_blocks={len(self.block_manager.free_block_ids)}, "
                f"token_budget={token_budget}, max_num_seqs={self.max_num_seqs})."
            )
        return SchedulerOutput(scheduled_seqs=scheduled_seqs)
```

调用约定沿用同步 Engine 的循环：还有待处理请求才调用 `step()`，上一轮回填结束后才安排下一轮。`preempted` 和 `token_budget` 都只活一轮。满页且无进展时，先看队首请求预留的页数、已驻留的其他请求以及前缀共享。缩短 chunk 只会减少当轮计算量。当前 `allocate()` 仍按 `seq.num_blocks` 预留，所以一个 300 token 的新请求即使只算 1 token，也需要通过整条序列的容量检查。持续到达的 Decode 占满预算或名额时，等待请求可能跨多轮都拿不到服务。 [nano 容量检查与预留](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L92)

## 5. 逐轮核对

### 基准算例：A 先 Decode，B 后切块

先只提交 128 token 的 A，完成一次 Prefill 和采样。此时令 `running = [A]`、A 的 `num_cached_tokens = 128`、`len(A) = 129`。再提交 300 token 的 B。页大小为 256，预算 257，执行名额至少 2，B 无前缀命中，KV 空间充足。用原版 Scheduler 跑到这里，会只得到 B 的 `[0, 257)`。同一状态换成下面的混合方案，A 与 B 各拿一部分预算。

| 执行到哪里 | 预算余额 | 队列与请求状态 |
| --- | ---: | --- |
| A 入选 Decode | 256 | A 进 `scheduled_decode`，计划是 `[128, 129)`。Decode 扫描结束后 A 放回 `running`。 |
| B 尝试 Prefill | 256 | B 还差 300 token，但 `scheduled_prefills` 为空，可以截成 256。B 领两个预留页。 |
| B 入选后 | 0 | B 的计划是 `[0, 256)`，留在 `waiting[0]`。返回顺序为 `[A, B]`，工作量为 `[1, 256]`。 |
| 执行并回填后 | — | A 的有效 KV 到 129，并追加一个生成 token。B 的有效 KV 到 256，等待剩下的 44 token。 |
| 下一轮 | 余额取决于仍在 Decode 的请求 | 名额至少为 2 且预算充足时，B 的计划是 `[256, 300)`。B 用已预留的第二页，进入 `running`，本轮仍为 Prefill。 |

断点打在 `return SchedulerOutput(...)` 前。记录 `seq_id`、`seq.is_prefill`、`seq.num_cached_tokens`、`seq.num_scheduled_tokens` 和页表。先确认本轮新增计算已经进入计划，再在回填断点观察 `num_cached_tokens` 提交。仅测 Scheduler 时，可以用实际的 `Sequence` 和 `BlockManager`，给回填传固定 token，完全在 CPU 上完成。

### 测试切块、准入和抢占

| 构造条件 | 应观察到的现象 |
| --- | --- |
| A 在 running，B 在 waiting。将 token budget 调成 1，或将名额调成 1。 | 只有 A 入选。B 仍在等待且没有分配页。两项限制分别跑一次。 |
| A Decode 耗 1，首个 Prefill B 可算完。余量为 56 token，下一请求 C 还差 100。 | A、B 入选，C 留在队首，C 的页表仍为空。这个步骤验证保留了“每轮只有首个 Prefill 可切块”的策略。 |
| 页池已有一个可命中的完整前缀页，新请求有 300 token，其中前 256 与该页相同。 | 新请求的 `start = 256`，只扣剩余的 44 token。若预算不足 44，扣本轮实际安排的 chunk。 |
| `running = [A, C, D]`，A 本轮仍在原页，C 的下一 token 跨页，D 占用能释放的页，空闲页为 0。 | A 先入选，C 抢占 D 获得页。A 的页表和引用继续有效，C 追加一页，D 回到等待队首。这轮只执行 A、C，即使预算还有余量。 |
| `running = [A, C]`，只有两张独占页，A 在原页，C 跨页。 | C 自抢占后回到等待队首。计划中只有 A，预算只扣 1。 |
| 本轮第一个 Decode 就需要跨页，剩余页全被别的 waiting chunk 预留，当前请求自抢占。 | 尝试从新的等待队首恢复。若还是无法预留，就抛出无进展错误。诊断记录此时的等待数与空闲页数。 |

当以上用例通过后，用真实 `LLMEngine.step()` 复跑主算例。Scheduler 断点应看到 `[A, B]`。Runner 断点应看到同一计划只进入一次 varlen 模型前向，且 A 与 B 分别有 `q_len=1` 和 `q_len=256`。 [完整执行和回填步骤](./mixed-scheduling-guide.md)
