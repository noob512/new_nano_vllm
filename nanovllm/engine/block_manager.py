from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        """
        将单个物理显存块从“已使用集合”移回“空闲块队列”。
        仅在确认没有任何序列引用该块时由外部方法（如 deallocate）调用。
        """
        # 断言该块的引用计数必须为 0，防止误回收仍在被其他请求共享的物理块
        assert self.blocks[block_id].ref_count == 0
        # 从已使用块集合中移除该 block_id
        self.used_block_ids.remove(block_id)
        # 追加到空闲块队列末尾（供后续新请求分配，且不立即清除哈希元数据以支持 Prefix Caching 复用）
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        """
        释放序列 seq 所占用的所有 KV Cache 物理显存块，并重置其计算状态。
        通常在请求完成（Finished）或因显存不足被抢占（Preempted）时调用。
        """
        # ==================== 1. 逆序释放物理块引用 ====================
        # 使用 reversed() 从后往前遍历 seq.block_table
        # （在配合 LRU 或栈式空闲池时，逆序释放有助于维持较好的缓存淘汰顺序，
        #  且通常让序列尾部独享的新块先进入空闲池、靠前的共享前缀块后释放）
        for block_id in reversed(seq.block_table):
            # 获取对应的物理块元数据对象
            block = self.blocks[block_id]
            # 将该块的引用计数减 1（因为当前序列不再使用它）
            block.ref_count -= 1
            # 只有当引用计数归零（没有任何其他序列共享该前缀块）时，
            # 才真正将其回收至空闲块池（free_block_ids）
            if block.ref_count == 0:
                self._deallocate_block(block_id)

        # ==================== 2. 重置序列状态 ====================
        # 将该序列已完成的 token 计算数归零
        # （若该请求只是被抢占，后续重新调度时会从头走 Prefix Caching 匹配或重新计算）
        seq.num_computed_tokens = 0
        # 清空该序列的逻辑-物理块映射表，避免后续误引用已释放的 block_id
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_computed_tokens // self.block_size
        end = (seq.num_computed_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id

    def allocate_slots(
        self,
        seq: Sequence,
        num_new_tokens: int,
        computed_block_ids: tuple[int, ...] = (),
    ) -> tuple[int, ...] | None:
        """
        为序列 seq 分配本次前向计算所需的 KV Cache 物理显存块（slots）。

        参数:
            seq: 当前需要分配显存块的序列对象
            num_new_tokens: 本次前向传播计划新计算的 token 数量
            computed_block_ids: 命中 Prefix Caching（前缀缓存）的已计算物理块 ID 元组
                               （仅在请求首次分配 block_table 时传入）

        返回:
            本次新挂载到 seq.block_table 的物理块 ID 元组（包含复活的缓存块和新分配的空白块）；
            如果当前空闲显存块不足，则返回 None（触发调度器抢占/等待）。
        """
        # ==================== 1. 计算起始位置与已有块数 ====================
        existing_blocks = len(seq.block_table)
        if existing_blocks:
            # 情况 A：该序列已经在运行中（之前已分配过 block_table）
            # 此时处于 Decode 或后续 Chunked Prefill 阶段，不应该再传入前缀缓存命中块
            assert not computed_block_ids
            # 计算起点紧接上次已完成计算的 token 位置
            start = seq.num_computed_tokens
        else:
            # 情况 B：该序列首次分配显存块（新请求）
            # 如果命中了前缀缓存（computed_block_ids 非空），跳过这些已缓存块对应的 token，
            # 直接从缓存末尾开始计算
            start = len(computed_block_ids) * self.block_size
            # 将命中的缓存块计入“已有块数”，避免后续重复分配
            existing_blocks = len(computed_block_ids)

        # ==================== 2. 计算需要新分配的物理块数量 ====================
        # 计算本次前向传播结束时的总 token 位置
        end = start + num_new_tokens
        # 边界校验：确保区间合法且未超过序列总长度
        assert 0 <= start < end <= len(seq)

        # 向上取整计算容纳 [0, end) 全部 token 所需的物理块总数
        required_blocks = (end + self.block_size - 1) // self.block_size
        # 减去已有的块数，得到真正需要新申请的空白块数量（若当前块仍有剩余空间，则为 0）
        num_new_blocks = max(0, required_blocks - existing_blocks)

        # ==================== 3. 检查空闲显存块是否充足 ====================
        # 统计命中的前缀缓存块中，有多少个当前处于“空闲池”（ref_count == 0，即曾被释放但内容尚未被覆盖）
        # 这些“死而复生”的缓存块也需要从 free_block_ids 中移除并重新占用
        num_free_hits = sum(
            self.blocks[block_id].ref_count == 0 for block_id in computed_block_ids
        )
        # 只有空闲块总数足够同时覆盖“新申请的空白块”和“从空闲池捞回的缓存块”时，才允许分配
        if len(self.free_block_ids) < num_new_blocks + num_free_hits:
            return None

        # ==================== 4. 执行块挂载与新块分配 ====================
        # 记录挂载前的块表长度，用于最后切片返回“本次新增的块 ID”
        old_table_len = len(seq.block_table)

        # 第一步：挂载命中的 Prefix Caching 块
        for block_id in computed_block_ids:
            block = self.blocks[block_id]
            # 如果该块当前在空闲池中，将其“复活”：从空闲集合移入已使用集合
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            # 增加引用计数（多个共享同一前缀的请求会共同持有该块）
            block.ref_count += 1
            # 追加到当前序列的逻辑-物理块映射表中
            seq.block_table.append(block_id)

        # 第二步：分配剩余所需的全新空白物理块
        for _ in range(num_new_blocks):
            seq.block_table.append(self._allocate_block())

        # 返回本次新添加到 seq.block_table 末尾的所有物理块 ID（方便通知执行端做增量更新）
        return tuple(seq.block_table[old_table_len:])

    def get_computed_blocks(self, seq: Sequence) -> tuple[int, ...]:
        """
        在 Prefix Caching（前缀缓存）哈希表中查找序列 seq 已计算并缓存的前缀物理块。
        从第 0 个块开始按顺序链式匹配，遇到第一个未命中或哈希冲突的块时立即停止。
        """
        # 初始化链式哈希值为 -1（作为第 0 个块的前驱哈希种子）
        h = -1
        # 用于收集连续命中的物理块 ID 列表
        block_ids = []

        # 遍历序列除最后一个块外的所有完整块（range 到 seq.num_blocks - 1）
        # 故意跳过最后一个块，通常是因为：
        # 1. 最后一个块可能是未填满的尾部块，不适合作为共享前缀；
        # 2. 即使刚好填满，也至少保留最后一个块进入模型前向计算，以产生下一个 token 的 logits
        for i in range(seq.num_blocks - 1):
            # 取出序列第 i 个逻辑块对应的 token_ids 列表
            token_ids = seq.block(i)
            # 结合当前块的 token_ids 和前一个块的哈希值 h，计算链式前缀哈希
            # 这样可以确保不仅当前块内容相同，其前面的所有历史前缀也完全一致
            h = self.compute_hash(token_ids, h)
            # 在哈希表（hash_to_block_id）中查找该哈希值对应的物理块 ID
            block_id = self.hash_to_block_id.get(h)

            # 判定缓存是否未命中：
            # 1. block_id is None：哈希表中不存在该前缀块
            # 2. self.blocks[block_id].token_ids != token_ids：防止哈希碰撞（或该物理块已被覆写）
            # 由于 KV Cache 依赖严格的因果前缀关系，一旦某一块断开，后续块都无法复用，直接 break
            if block_id is None or self.blocks[block_id].token_ids != token_ids:
                break

            # 命中成功，将该物理块 ID 加入复用列表
            block_ids.append(block_id)

        # 返回连续命中的物理块 ID 元组（后续会作为 computed_block_ids 传给 allocate_slots）
        return tuple(block_ids)

    def cache_blocks(self, seq: Sequence, start: int, end: int):
        first_block = start // self.block_size
        stop_block = end // self.block_size
        if first_block == stop_block:
            return

        h = self.blocks[seq.block_table[first_block - 1]].hash if first_block else -1
        for i in range(first_block, stop_block):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id