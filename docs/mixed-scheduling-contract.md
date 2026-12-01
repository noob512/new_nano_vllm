# 按 vLLM V1 重构 nano-vLLM 的调度与执行契约

目标是在 Qwen3-0.6B 上实现一条 V1 风格的同步链路：`Scheduler.schedule() → ModelRunner.execute_model() → Scheduler.update_from_output()`。Scheduler 按请求 ID 描述本轮工作，worker 维护请求缓存，已经准入的部分 Prefill 和 Decode 共用 `running` 队列。A/B 混合批由 Runner 做一次 varlen 前向。

本文以本地 nano-vLLM `bb823b3` 和 vLLM V1 `238cb2b191` 为基准。实现范围是文本生成、分页 KV、前缀复用和现有 TP。参考 vLLM 的消息与状态边界，用 nano 的同步调用和 FlashAttention 执行。完成本文所有步骤后，第一题中的混合批、按本轮终点分配 KV 和抢占重算都能通过同一个契约验证。 [nano 引擎入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py#L43-L58) · [vLLM EngineCore.step](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/engine/core.py#L589-L615)

## 1. 原版 nano-vLLM 与目标实现

| 边界 | 原版 nano-vLLM | vLLM V1 与本次实现 |
| --- | --- | --- |
| 调度单位 | 返回 `(seqs, is_prefill)`。`waiting` 有工作就提前返回。部分 Prefill 保留在 `waiting`。 | V1 先处理 `running`，再从 `waiting` 准入，每请求计算已知 token 与已计算 token 的差额。部分 Prefill 一经准入就进入 `running`。本次移植该队列语义。 [nano 调度](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L73) · [V1 调度解释](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L562-L585) · [V1 准入迁移](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1242-L1266) |
| 下发计划 | 单卡传可变的 `Sequence` 引用，TP 每轮 pickle 这些对象。Decode worker 只拿到末 token。 | V1 用 `NewRequestData` 初始化 worker 缓存，用 `CachedRequestData` 更新状态，用 `num_scheduled_tokens` 描述本轮工作。本次采用同名消息，worker 按 ID 保有 CPU 侧 token 历史和页表。 [nano pickle](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py#L72-L83) · [V1 调度输出](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/output.py#L130-L145) · [V1 新请求与步输出](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/output.py#L224-L240) |
| 计数与 KV | `num_cached_tokens` 既有前缀命中含义，也表示已计算进度。`hash_blocks(seq)` 在回填时依赖旧游标和本轮数量。 | V1 在计划中保留下发前的进度，然后在 `_update_after_schedule()` 增加核心侧的 `num_computed_tokens`。本次采用相同的计数时点，用计划中的旧起点在执行后登记实际写满的块。 [nano 回填](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L81-L92) · [V1 进度更新](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1521-L1541) |
| KV 页分配 | Prefill 首次为整条已知序列预留页。Decode 通过 `may_append()` 补一页。 | V1 用 `allocate_slots()` 处理新增 KV，容量预留是单独的判定。本次统一成一次按终点扩页，保留 nano 的页号、引用计数和哈希规则。 [nano 页分配](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L108) · [V1 allocate_slots](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/kv_cache_manager.py#L494-L581) |
| 输出关联 | 按列表位置 zip，部分 Prefill 的样本在回填时丢弃。 | V1 用 `ModelRunnerOutput.req_id_to_index` 查各请求的输出行，输出可以是空列表。本次也用请求 ID 回填，每个请求本轮生成 0 或 1 个 token。 [V1 输出](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/outputs.py#L323-L334) · [V1 回填索引](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1969-L1976) |

本地做两个明确的适配。每个 TP rank 都缓存同一份请求历史，rank 0 采样后的 token 在该请求下次入选时用 `new_token_ids` 下发。上游普通 TP 路径由 runner 管理采样后的状态，`new_token_ids` 的使用还受 PP 和异步调度分支影响。本地 worker 先实现持久请求缓存，每步重新组织 GPU 输入。vLLM V1 的持久 GPU input batch 和缓冲区优化可沿此边界继续演进。 [V1 构造请求增量](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1614-L1671) · [V1 worker 更新状态](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/worker/gpu_model_runner.py#L1215-L1256)

## 2. 新增两个消息模块，拆分请求与执行状态

下面的数据类型可直接作为新文件的起点。保持在模块顶层，便于现有 TP 共享内存调用用 pickle 传递。请求 ID 复用 nano 的整数 `Sequence.seq_id`。vLLM 的字符串 ID 可以在接入外部请求标识时再引入。

### 2.1 新建 `nanovllm/engine/scheduler_output.py`

```python
from dataclasses import dataclass


@dataclass
class NewRequestData:
    req_id: int
    prompt_token_ids: tuple[int, ...]
    temperature: float
    block_ids: tuple[int, ...]
    num_computed_tokens: int


@dataclass
class CachedRequestData:
    req_ids: list[int]
    resumed_req_ids: set[int]
    new_token_ids: list[tuple[int, ...]]
    all_token_ids: dict[int, tuple[int, ...]]
    new_block_ids: list[tuple[int, ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]


@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    num_scheduled_tokens: dict[int, int]
    total_num_scheduled_tokens: int
    finished_req_ids: set[int]
    preempted_req_ids: set[int]
```

计划打包时，对 token 和页表取 tuple 快照。字典、列表和集合均为当轮新建对象。对每个有计算的 ID，`num_computed_tokens` 是本轮开始时的 `start`，`num_scheduled_tokens[id]` 是 `q_len`，`end = start + q_len`。要求 `0 <= start < end <= num_tokens`。本轮请求数和新算 token 数分别受 `max_num_seqs` 和 `max_num_batched_tokens` 限制。

| 请求情形 | 发送什么 |
| --- | --- |
| 第一次调度 | `NewRequestData` 中发送完整 prompt、当前页表和起点。即使命中前缀，worker 仍保存完整 prompt。 |
| 继续运行 | 在 `CachedRequestData` 中追加一行。`new_token_ids[i]` 是 worker 尚未收到的历史后缀，通常为空或上轮采到的一个 token。`new_block_ids[i]` 是本轮追加页，无新增则为 `None`。 |
| 抢占通知 | 放入 `preempted_req_ids`。worker 清掉该请求的页表，保留 CPU 侧请求元数据。Scheduler 保留完整 token 历史。 |
| 抢占恢复 | ID 进入 `resumed_req_ids`。`all_token_ids[id]` 发送完整历史，`new_block_ids[i]` 发送完整的新页表，`new_token_ids[i]` 为空。worker 替换历史及页表。 |
| 正常结束 | ID 进入 `finished_req_ids`。worker 删除请求缓存。可以用零计算计划送达。 |

以 `CachedRequestData.req_ids` 为基准，用 `zip(..., strict=True)` 解包并行列表。`num_scheduled_tokens` 的键集合等于本轮新请求和已缓存请求的并集。其插入顺序可作为 nano 初版组 batch 的默认顺序，回填时仍通过 ID 查行。

### 2.2 新建 `nanovllm/engine/model_runner_output.py`

```python
from dataclasses import dataclass


@dataclass
class ModelRunnerOutput:
    req_ids: list[int]
    req_id_to_index: dict[int, int]
    sampled_token_ids: list[list[int]]
```

每个执行请求占一个逻辑输出行。部分 chunk 的行是 `[]`，完成输入或普通 Decode 的行是 `[token_id]`，其中 `0` 是合法样本。零计算下发返回 `ModelRunnerOutput([], {}, [])`。只有 rank 0 向 Engine 返回这个对象。

### 2.3 修改 `sequence.py`，明确两个所有者

在原第 25–28 行，把核心侧 `num_cached_tokens` 改名为 `num_computed_tokens`。本轮数量移入 `SchedulerOutput.num_scheduled_tokens`。保留 `num_tokens`、`num_prompt_tokens`、完整的 `token_ids`、页表及 EOS 参数。给 `SequenceStatus` 增加 `PREEMPTED`。等 `model_runner.py` 和 warmup 都迁移到消息与本地视图后，再移除专用于向 worker 发送 `Sequence` 的 `__getstate__()`、`__setstate__()` 和 `is_prefill`。先全仓检索旧字段，`block_manager.py`、`scheduler.py`、`model_runner.py` 都有调用点。 [nano Sequence 字段与状态](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py#L8-L31) · [nano 原序列化](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py#L67-L83)

Scheduler 负责队列、逻辑 token 历史和物理页的所有权。Runner 在模块顶层增设本地 `CachedRequestState`，由 `req_id` 索引，字段包括 `token_ids: list[int]`、`num_prompt_tokens`、`temperature`、`block_ids: list[int]` 和计划传来的 `num_computed_tokens`。worker 只更新请求的视图和 GPU KV 内容。释放某页及更新引用计数由 Scheduler 的 `BlockManager` 处理。

## 3. 改 KV 接口，再统一两个队列的调度

### 3.1 修改 `block_manager.py` 原第 58–120 行

把当前的 `can_allocate()/allocate()` 和 `can_append()/may_append()` 合成以下两个步骤。保留现有的 `_allocate_block()`、`_deallocate_block()`、`compute_hash()` 和引用计数机制。 [nano BlockManager](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L43-L120) · [V1 前缀查找](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/kv_cache_manager.py#L265-L304)

1. `get_computed_blocks(seq) -> tuple[int, ...]` 只扫描连续的完整前缀页，不加引用。延续原代码的区间 `range(seq.num_blocks - 1)`。即使命中完整输入，也至少留一个已知 token 走模型，给下一 token 产生 logits。
2. `allocate_slots(seq, num_new_tokens, computed_block_ids=()) -> tuple[int, ...] | None` 先算容量再修改状态。续算时 `start = seq.num_computed_tokens`，已有页数从当前页表取。首次或抢占后恢复时 `start = len(computed_block_ids) * block_size`，已有页数用命中页数。统一用以下公式计算所需页。

```python
end = start + num_new_tokens
required_blocks = (end + block_size - 1) // block_size
new_blocks = max(0, required_blocks - existing_blocks)
```

检查 `free_blocks >= new_blocks + free_prefix_hits`。其中 `free_prefix_hits` 是当前引用为 0、重新占用时也会从 free list 消失的命中页。容量不足返回 `None`，页表和引用计数保持原状。容量够时先领取所有命中页，再分配新页，以免页分配器先回收了本次刚命中的缓存。第一次或恢复时返回受该请求持有的**整张页表**，续算时只返回**追加页**。空 tuple 表示成功且无需新增。

把下面的方法放在 `BlockManager` 中，替换原来分阶段的查页和增页函数。命中扫描可复用原 `can_allocate()` 的哈希循环，命中时收集 `block_id`，把剩余容量检查移到这里。

```python
    def allocate_slots(
        self,
        seq: Sequence,
        num_new_tokens: int,
        computed_block_ids: tuple[int, ...] = (),
    ) -> tuple[int, ...] | None:
        existing_blocks = len(seq.block_table)
        if existing_blocks:
            assert not computed_block_ids
            start = seq.num_computed_tokens
        else:
            start = len(computed_block_ids) * self.block_size
            existing_blocks = len(computed_block_ids)

        end = start + num_new_tokens
        assert 0 <= start < end <= len(seq)
        required_blocks = (end + self.block_size - 1) // self.block_size
        num_new_blocks = max(0, required_blocks - existing_blocks)
        num_free_hits = sum(
            self.blocks[block_id].ref_count == 0 for block_id in computed_block_ids
        )
        if len(self.free_block_ids) < num_new_blocks + num_free_hits:
            return None

        old_table_len = len(seq.block_table)
        for block_id in computed_block_ids:
            block = self.blocks[block_id]
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            block.ref_count += 1
            seq.block_table.append(block_id)
        for _ in range(num_new_blocks):
            seq.block_table.append(self._allocate_block())
        return tuple(seq.block_table[old_table_len:])
```

`deallocate()` 清空页表并把核心侧 `num_computed_tokens` 重置为 0。将 `hash_blocks(seq)` 改为 `cache_blocks(seq, start, end)`，满页索引范围为 `range(start // block_size, end // block_size)`。链式哈希继续使用上一页的哈希。这一步只在成功收到模型结果后调用。如此可在 `schedule()` 中先推进逻辑计数，同时保证前缀缓存只暴露真正写完的页。

### 3.2 修改 `scheduler.py` 原第 10–79 行

在 `__init__()` 增加 `requests: dict[int, Sequence]`、`finished_req_ids: set[int]` 和 `worker_num_tokens: dict[int, int]`。运行队列用 `list[Sequence]`，便于按下标扫描、用尾部抢占。等待队列沿用 `deque`。`add()` 把请求同时放入 ID 索引与等待队列。`worker_num_tokens[id]` 记录已下发给所有 worker 的逻辑长度。它随计划一起推进，最新采样 token 由下一轮下发。

按以下顺序替换原 `schedule()`。以 `num_scheduled_tokens`、`start_by_req_id` 和 `new_blocks_by_req_id` 记录本轮结果。后两个映射是组包时的临时变量。

1. **处理 `running`。** 按队列顺序计算 `remaining = len(seq) - seq.num_computed_tokens`，设 `q_len = min(remaining, token_budget)`。若有 per-request chunk 上限，再截断 `q_len`。`q_len == 0` 则跳到下一项。每次先调用 `allocate_slots()`，成功才记录起点、数量、新页并扣减预算。这里没有 Prefill 和 Decode 的单独选人循环。
2. **处理抢占。** 页不够时从 `running` 尾部抢占。当扫描是单调的 FCFS，尾部在当前位置或其后，所以不会释放已入选请求的页。先从 `running` 移除受害者，再释放它的页、设为 `PREEMPTED`、保留 token 历史并放回 `waiting` 左端，记录本轮抢占集合。若受害者是当前请求，停止本次运行队列扫描。否则重试当前请求。以后引入可选择已入选受害者的优先级策略时，要撤销它的计划项、增量记录并归还 token 预算。 [V1 KV 分配与抢占](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L727-L810)
3. **在余额内准入 `waiting`。** 本轮出现抢占就暂停普通准入。否则在 `token_budget > 0` 且 `len(running) < max_num_seqs` 时检查队首。查前缀，再以 `len(seq) - prefix_tokens` 计算 `q_len` 并截断到余额。领页成功后从 `waiting` 出队，设为 `RUNNING`，追加到 `running`。没有算完的 Prefill 也在这里入队，下轮按同一个进度公式续算。页不足时停止本轮 FIFO 准入。 [V1 等待队列与名额](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L855-L872) · [V1 等待请求入队](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1242-L1266)
4. **组包。** 对第一次调度的请求构造 `NewRequestData`。其余请求放进 `CachedRequestData`。正常续算的 token 后缀取 `seq.token_ids[worker_num_tokens[id]:]`，恢复请求用完整历史。使用分配前记录的 `start` 填写两种消息的 `num_computed_tokens`。首次或恢复命中前缀时，该值是命中长度。`total_num_scheduled_tokens = sum(num_scheduled_tokens.values())`。先断言总预算、驻留名额和本轮请求 ID 唯一性，再调用下一节的进度更新。

这一版的 `max_num_seqs` 限制驻留请求。部分 Prefill 也占一个名额。已有的整序列容量检查可演进为独立的准入策略，例如要求单个请求的已知长度能放下，再只实际分配当前 chunk 的页。过小的页池可能在多请求之间反复抢占。做首轮功能验收时先保证单请求最大长度能放进页池，随后用受限页池测抢占与进展。 [V1 驻留名额检查](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1300-L1312) · [V1 可选容量检查](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/kv_cache_manager.py#L508-L528)

普通文本生成也要遵守长度上限。Scheduler 保存 `config.max_model_len`，在请求入口检查 `0 < len(prompt) < max_model_len`，为至少一个采样 token 留位置。回填时按 EOS、`max_tokens` 或追加后的 `len(seq) >= max_model_len` 结束请求。边界用例分别试 `max_model_len - 1` 和 `max_model_len`，前者最多生成 1 个 token，后者在入队前报错。 [V1 运行请求位置限制](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L668-L675) · [V1 停止条件](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/utils.py#L94-L115)

组包处可增加一个与上游同名的方法。参数里的 `seqs` 仅包含续算和恢复请求，`resumed_req_ids` 只含这一轮确实恢复的 ID。第一次见到的请求单独构造 `NewRequestData`。

```python
    def _make_cached_request_data(
        self,
        seqs: list[Sequence],
        resumed_req_ids: set[int],
        starts: dict[int, int],
        new_blocks: dict[int, tuple[int, ...]],
    ) -> CachedRequestData:
        req_ids = [seq.seq_id for seq in seqs]
        return CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=set(resumed_req_ids),
            new_token_ids=[
                ()
                if seq.seq_id in resumed_req_ids
                else tuple(seq.token_ids[self.worker_num_tokens[seq.seq_id] :])
                for seq in seqs
            ],
            all_token_ids={
                seq.seq_id: tuple(seq.token_ids)
                for seq in seqs
                if seq.seq_id in resumed_req_ids
            },
            new_block_ids=[new_blocks[req_id] or None for req_id in req_ids],
            num_computed_tokens=[starts[req_id] for req_id in req_ids],
            num_output_tokens=[seq.num_completion_tokens for seq in seqs],
        )
```

### 3.3 增加 `_update_after_schedule()`，从计划恢复步开始位置

计划组装完才执行下面的核心代码。`get_scheduled_starts()` 放在 `scheduler_output.py`，也可以供回填和 CPU 验收读取。它根据计划中的旧起点重建 `id → start`，每次返回新字典。

```python
def get_scheduled_starts(output: SchedulerOutput) -> dict[int, int]:
    starts = {
        data.req_id: data.num_computed_tokens for data in output.scheduled_new_reqs
    }
    cached = output.scheduled_cached_reqs
    starts.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    return starts
```

```python
    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        starts = get_scheduled_starts(output)
        for req_id, q_len in output.num_scheduled_tokens.items():
            seq = self.requests[req_id]
            seq.num_computed_tokens = starts[req_id] + q_len
            self.worker_num_tokens[req_id] = len(seq)
        self.finished_req_ids = set()
```

在调用前，`output.finished_req_ids` 已复制待通知集合。抢占集合来自本轮局部变量。模块补充导入 `get_scheduled_starts`。完成采样前，当前代码只允许一轮在途。Scheduler 的 `num_computed_tokens` 已推进到计划终点，worker 仍从计划中的旧起点读输入。模型异常时终止当前引擎的生成循环，后续请求需要重新初始化执行状态。支持原地重试时需另做页与进度的事务处理。 [V1 组包之后推进](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1450-L1457) · [V1 替换通知集合](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1565-L1569)

## 4. Runner 从请求缓存构造一次前向

### 4.1 在 `model_runner.py` 增加 `_update_states()`

在 `ModelRunner.__init__()` 调用 `warmup_model()` 前初始化 `self.requests`。保留 `call()/read_shm()/write_shm()` 的消息传输方式。把实际调用改成 `call("execute_model", scheduler_output)`。消息里只含步骤数据和请求增量。 [nano TP 基线](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L61-L101)

`_update_states()` 按以下顺序更新每个 rank 的本地缓存。

1. 删除 `finished_req_ids` 的缓存。对 `preempted_req_ids` 清空页表和计算起点。正常抢占留下 token 历史和温度，用于后续恢复。
2. 用 `scheduled_new_reqs` 初始化请求。用 `list(data.prompt_token_ids)` 和 `list(data.block_ids)` 建 worker 自己的可修改列表。
3. 解包 `scheduled_cached_reqs` 的各行。续算时追加 `new_token_ids` 和 `new_block_ids or ()`。恢复时用 `all_token_ids[id]` 和完整新页表覆盖两者。两种情况都写入消息中的 `num_computed_tokens`，并检查 `len(token_ids) == num_prompt_tokens + num_output_tokens`。
4. 以 `output.num_scheduled_tokens` 的键顺序构造当前 batch 的请求视图。未入选的缓存保留，但不进入本轮输入。所有 rank 算出相同的输入行顺序。

vLLM 在恢复时替换旧页表，并在请求重新进入持久 batch 时写回正确状态。这里每轮重建执行视图，后续引入持久 GPU batch 时只需扩展这一层。 [V1 worker 更新、追加与替换](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/worker/gpu_model_runner.py#L1424-L1493)

可把下面的状态类型放在 `ModelRunner` 定义前，方法放进 `ModelRunner`。引入 `dataclass` 和 `SchedulerOutput` 的导入，并在构造函数里初始化 `self.requests: dict[int, CachedRequestState] = {}`。

```python
@dataclass
class CachedRequestState:
    token_ids: list[int]
    num_prompt_tokens: int
    temperature: float
    block_ids: list[int]
    num_computed_tokens: int
```

```python
    def _update_states(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids:
            self.requests.pop(req_id, None)
        for req_id in output.preempted_req_ids:
            state = self.requests[req_id]
            state.block_ids.clear()
            state.num_computed_tokens = 0

        for data in output.scheduled_new_reqs:
            assert data.req_id not in self.requests
            self.requests[data.req_id] = CachedRequestState(
                token_ids=list(data.prompt_token_ids),
                num_prompt_tokens=len(data.prompt_token_ids),
                temperature=data.temperature,
                block_ids=list(data.block_ids),
                num_computed_tokens=data.num_computed_tokens,
            )

        cached = output.scheduled_cached_reqs
        for req_id, tokens, blocks, start, num_outputs in zip(
            cached.req_ids,
            cached.new_token_ids,
            cached.new_block_ids,
            cached.num_computed_tokens,
            cached.num_output_tokens,
            strict=True,
        ):
            state = self.requests[req_id]
            if req_id in cached.resumed_req_ids:
                assert blocks is not None
                state.token_ids = list(cached.all_token_ids[req_id])
                state.block_ids = list(blocks)
            else:
                state.token_ids.extend(tokens)
                state.block_ids.extend(blocks or ())
            state.num_computed_tokens = start
            assert len(state.token_ids) == state.num_prompt_tokens + num_outputs
```

### 4.2 替换 `run()` 的入口，复用现有 Attention

把原 `prepare_prefill()` 改名为 `prepare_varlen()`，接受按 batch 顺序排好的请求视图。可用一个小的临时 dataclass 保存 `state` 和 `q_len`，用以下公式直接准备元数据。所有 token 历史现在都在 worker，Decode 也可以从逻辑区间切片。

| 输入 | 取值 |
| --- | --- |
| `input_ids`、`positions` | 每个请求用 `state.token_ids[start:end]` 与 `range(start, end)`，按 batch 顺序扁平拼接。 |
| `cu_seqlens_q`、`cu_seqlens_k` | 分别是各请求 `q_len` 与 `end` 的前缀和，都以 0 起始。 |
| `slot_mapping` | 对每个新 token 的逻辑位置 `p`，取 `block_ids[p // block_size] * block_size + p % block_size`。 |
| `block_tables` | 只要 batch 有请求的 `start > 0`，就为每条请求准备一行表，覆盖到各自的 `end`。从 0 开始的请求也要有对应行。 |
| 输出 logits | 复用 `ParallelLMHead` 的 `cu_seqlens_q[1:] - 1`，每请求一行。每条请求到达已知 token 末尾时才参与采样。 |

`execute_model()` 的顺序是 `_update_states()`、判断零计算、准备输入、执行一次模型、采样并返回。为纯 Decode 保留现有布局和 CUDA Graph。初版可用条件 `q_len == 1 and start >= num_prompt_tokens and end == len(token_ids)` 判断每条请求是否满足现有 Decode 路径，所有行都满足才走该路径。其余请求走 eager varlen。一个 token 的初始 prompt 从 `start=0` 起，因此用 varlen。这个判断发生在 Runner，根据本轮执行形状选择后端。把 `Context.is_prefill` 重命名为 `use_varlen` 时，同步修改 `utils/context.py`、`layers/attention.py`、`layers/embed_head.py` 及 `capture_cudagraph()` 的上下文设置。 [nano 输入准备](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L123-L188) · [nano Attention](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py#L59-L75) · [V1 输入位置](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/worker/gpu_model_runner.py#L1993-L2007)

所有 rank 都参与模型和 LM head。rank 0 用 `end == len(state.token_ids)` 筛出采样行，以相同下标选 logits 和 temperature，再将样本填回输出行。其余行是 `[]`。Runner 这一轮不自行把样本追加到持久 CPU token 历史，下一计划以统一增量把最新采样结果发给所有 rank。执行 `finally: reset_context()`。原 `warmup_model()` 改为直接创建临时请求视图并调用 varlen 前向，warmup 发生在 KV 池创建前，沿用该路径的空页表分支，也避免把虚拟请求缓存到 `self.requests`。 [V1 采样条件](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/worker/gpu_model_runner.py#L2089-L2112) · [nano 初始化与 warmup](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L26-L38)

## 5. 按 ID 回填，并让 Engine 交付结束通知

### 5.1 将 `postprocess()` 替换为 `update_from_output()`

在 `scheduler.py` 原第 81–92 行替换回填方法。第一遍循环先校验整个输出，第二遍才提交操作，便于尽早发现请求错位或漏报。

1. 用 `get_scheduled_starts()` 恢复起点。要求 `ModelRunnerOutput.req_ids` 无重复、与已调度 ID 的集合一致，`req_id_to_index` 与返回行一致，采样行数也一致。对每条请求取 `end = start + q_len` 并检查核心侧 `num_computed_tokens == end`。`end < len(seq)` 的行应是 `[]`。`end == len(seq)` 的行应恰有一个 token。
2. 用 `cache_blocks(seq, start, end)` 登记实际写满的页。若有样本就 `append_token(sampled[0])`，此时序列长度会比已计算量多 1。遇到 EOS 或输出长度上限时，先组装 `(seq_id, completion_token_ids)`，再释放页，从 `running`、`requests` 和 `worker_num_tokens` 移除，向 `finished_req_ids` 登记 ID。
3. 返回本轮完成的输出。对零计算计划，校验并返回空输出即可。当前页释放发生在模型结果返回后，请求状态删除通知随下一计划发给所有 worker。 [nano 原回填](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L81-L92) · [V1 按 ID 回填](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/core/sched/scheduler.py#L1969-L1976)

### 5.2 修改 `llm_engine.py` 原第 49–78 行

`step()` 变成 `schedule() → call("execute_model", output) → update_from_output(output, result)`。为进度条统计，按请求使用 `start`、`q_len`、`num_prompt_tokens` 和追加样本前的 `len(seq)` 来计数，与 Runner 的布局判断口径一致。把 `step()` 改为返回 `(outputs, num_prefill_tokens, num_decode_tokens)`，同一轮只计时一次。同步更新 `generate()` 的解包。外部若直接调用 `step()`，也需要更新解包。

```python
    def step(self):
        plan = self.scheduler.schedule()
        starts = get_scheduled_starts(plan)
        num_decode_tokens = 0
        for req_id, q_len in plan.num_scheduled_tokens.items():
            seq = self.scheduler.requests[req_id]
            start = starts[req_id]
            if (
                q_len == 1
                and start >= seq.num_prompt_tokens
                and start + q_len == len(seq)
            ):
                num_decode_tokens += q_len
        num_prefill_tokens = plan.total_num_scheduled_tokens - num_decode_tokens

        model_output = self.model_runner.call("execute_model", plan)
        assert model_output is not None  # Engine consumes rank 0 output.
        outputs = self.scheduler.update_from_output(plan, model_output)
        return outputs, num_prefill_tokens, num_decode_tokens
```

`Scheduler.is_finished()` 同时检查活动队列和待发送的 `finished_req_ids`。最后一批跑完后，再跑一个计划只发送结束通知，Runner 执行 `_update_states()` 后直接返回空结果，Engine 统计 0 token。抢占导致零工作量时也可以只发送抢占事件，下一轮尝试重新准入。若请求仍未结束且本轮既无 token 又无通知，应报告无进展，附上队首所需页数、空闲页数和驻留数。vLLM 的引擎入口也会继续驱动尚未从 batch 清除的已完成请求。 [vLLM EngineCore.step](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/engine/core.py#L589-L615) · [vLLM 先应用状态再判断零 token](https://github.com/vllm-project/vllm/blob/238cb2b191630e8b02965adc772e3236d26936fe/vllm/v1/worker/gpu_model_runner.py#L4220-L4238)

## 6. 推荐的提交顺序与验收

| 提交 | 做到什么 | 验收 |
| --- | --- | --- |
| 1. 请求计划与 worker 请求缓存 | 加两个消息模块以及 Runner 缓存和按 ID 回填。可先用 `Sequence` 的现有页分配、原选人顺序和手工计划作为迁移桥接。接口共有的三处调用者在同一次提交修改。 | 纯 Prefill 和纯 Decode 都能生成。序列化往返后计划不引用 `Sequence`。模拟 worker 重排行，按 ID 仍能正确回填。 |
| 2. KV 槽位与统一调度 | 接 `get_computed_blocks()/allocate_slots()`。让部分 Prefill 准入后进入 `running`，启用本章的余额与抢占规则。去掉桥接层。 | A/B 同轮分配 1+256 token。B 两轮各使用 1、2 页。满页且前缀命中时容量检查准确，失败后引用计数不变。 |
| 3. 混合执行、状态清理与回归 | 接 varlen、结束和抢占事件。先单卡 eager，再开 Graph 和 TP。 | 检查同一计划一次前向。重算 logits 与同历史的独立请求对齐。结束通知不触发模型，TP 各 rank 无残留请求。 |

### A/B 的逐轮计划

页大小 256，预算 257，`max_num_seqs >= 2`。A 逻辑长度 129，已有 128 个 KV。B 新到，prompt 300，前缀无命中。假设两个请求都继续生成。

| 观察点 | A | B |
| --- | --- | --- |
| 第一轮消息 | 已缓存请求，旧起点 128，`q_len=1`，下发上一轮的样本作为 token 增量 | 新请求，旧起点 0，`q_len=256`，分配第 1 页并进入 `running` |
| `_update_after_schedule()` 后核心侧计数 | 129 | 256 |
| Runner 实际区间 | `[128, 129)` | `[0, 256)` |
| 第一轮输出 | `[a_token_id]` | `[]` |
| 第二轮消息 | 若继续 Decode，下发 `a_token_id` | 已缓存请求，旧起点 256，`q_len=44`，追加第 2 页 |
| 第二轮结果 | 按本轮计划正常回填 | `[b_token_id]`，然后可进入普通 Decode |

按 `[A, B]` 组第一轮 batch 时，`cu_seqlens_q = [0, 1, 257]`、`cu_seqlens_k = [0, 129, 385]`、`slot_mapping` 共 257 个有效位置。手工将输出换成 `req_ids=[B, A]`、`sampled_token_ids=[[], [0]]`，同时更新 `req_id_to_index`，验证 A 正确追加 token ID 0。另测一次 1-token prompt、一个 300-token 请求命中 256 前缀并只调度 44，以及一次抢占后按完整历史恢复并替换旧页表。

先比较固定历史下采样前的 logits，再比较真实生成和吞吐。对照用相同的 token 历史、RoPE 位置和 KV 长度。第二轮 B 也可独跑，排查跨页续算以及扩页增量。性能计时前分别确认纯 Decode 复用 Graph，混合轮只走一次 varlen 前向。

