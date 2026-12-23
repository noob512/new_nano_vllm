from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass
class HostPage:
    """
    表示 Host（CPU）内存中的一个 KV Cache 物理页（Slot）的元数据。
    """
    # 该页在 Host 内存池中的槽位索引
    slot: int
    # 数据是否已经从 GPU 完整写入 Host 内存（Store 完成后置为 True）
    ready: bool = False
    # 当前正在从该页读取数据到 GPU 的并发读者（Load 任务）数量
    # 当 readers > 0 时，该页被“固定”（pinned），不可被驱逐或重复发起 Load
    readers: int = 0


class CPUOffloadingManager:
    """
    CPU（Host 内存）卸载管理器。
    负责管理 Host 内存槽位的分配、释放、LRU 驱逐，以及跟踪 KV Cache 块在
    Store（GPU -> Host）和 Load（Host -> GPU）生命周期中的状态。
    """

    def __init__(self, capacity):
        # 空闲槽位池（FIFO 队列），初始包含 0 到 capacity-1 的所有可用槽位索引
        self.free = deque(range(capacity))
        # 全局页表映射：(chain_hash, token_tuple) -> HostPage
        # 记录当前已分配槽位的所有逻辑块（包括正在写入中、空闲就绪、正在读取中的页）
        self.pages = {}               # (chain_hash, token_tuple) -> HostPage
        # 空闲可驱逐页队列（LRU 结构），头部为最久未使用（oldest first）
        # 仅包含同时满足 ready=True 且 readers=0（未固定）的页
        self.idle = OrderedDict()     # oldest first, only ready and unpinned
        # 统计累计发生的 LRU 驱逐次数
        self.evicted = 0

    def lookup(self, key):
        """
        查询指定 key 对应的块在 Host 内存中的状态。
        返回值：
        - "MISS"：不在 Host 内存中
        - "PENDING"：正在写入中（not ready）或正在被其他 Load 任务读取中（readers > 0）
        - "HIT"：数据已就绪且空闲，可以直接发起 Load
        """
        page = self.pages.get(key)
        if page is None:
            return "MISS"
        if not page.ready or page.readers:
            # 通过返回 PENDING，让上层通过重试来合并（coalesce）重复的 Load 请求
            return "PENDING"         # coalesce duplicate loads by retrying
        return "HIT"

    def touch(self, keys):
        """
        更新给定 keys 在 LRU 队列中的访问顺序。
        使用 reversed(keys) 依次移动到末尾，目的是让逻辑前缀中靠前的块最终位于
        LRU 队列的更末尾（最新位置），从而在驱逐时优先淘汰后缀块、保留公共前缀块。
        """
        for key in reversed(keys):
            if key in self.idle:
                self.idle.move_to_end(key)

    def prepare_store(self, candidates):
        """
        准备阶段：为待卸载（GPU -> Host）的候选块分配 Host 内存槽位。
        参数：
            candidates: 字典 {key: gpu_id}，按逻辑前缀顺序排列。
        返回：
            chosen: 字典 {key: (gpu_id, host_slot)}，表示实际分配成功、需要执行传输的块。
        """
        # candidates: {key: gpu_id}, in logical prefix order.
        chosen = {}
        # 先刷新候选集中已存在的空闲块的 LRU 顺序，避免它们在后续循环中被自己误驱逐
        self.touch(list(candidates))
        for key, gpu in candidates.items():
            # 如果该块已经在 Host 页表中（无论是写入中、就绪还是读取中），则跳过
            if key in self.pages:
                continue
            # 如果没有空闲槽位，则尝试从 idle 队列头部按 LRU 策略驱逐一个页
            if not self.free:
                # 寻找不在当前候选集中的最老空闲页作为驱逐目标（victim）
                victim = next((k for k in self.idle if k not in candidates), None)
                if victim is None:
                    # 尽最大努力（best effort）分配；若无安全可驱逐页，则绝不驱逐正在使用的繁忙页，直接停止
                    break            # best effort, never evict a busy page
                self.idle.pop(victim)
                page = self.pages.pop(victim)
                # 断言检查：被驱逐的页必须已经就绪且没有正在进行的读取任务
                assert page.ready and page.readers == 0
                # 回收槽位到空闲池并递增驱逐计数
                self.free.append(page.slot)
                self.evicted += 1
            # 从空闲池弹出一个槽位，创建新 HostPage（初始 ready=False, readers=0）
            page = HostPage(self.free.popleft())
            self.pages[key] = page
            chosen[key] = (gpu, page.slot)
        return chosen

    def complete_store(self, keys):
        """
        完成阶段：标记指定 keys 的 Store（GPU -> Host）传输已完成。
        将页状态置为 ready=True，并放入 idle 队列使其可被查询命中或 LRU 驱逐。
        """
        for key in keys:
            page = self.pages[key]
            # 断言检查：Store 完成前该页应处于未就绪且无读者的状态
            assert not page.ready and not page.readers
            page.ready = True
            self.idle[key] = None
        # 按逻辑前缀顺序更新 LRU 位置
        self.touch(keys)

    def prepare_load(self, keys):
        """
        准备阶段：为指定 keys 发起 Load（Host -> GPU）异步传输做资源锁定。

        主要做两件事：
        1. 将目标页从空闲（idle）LRU 队列中移除，使其在传输期间不可被驱逐或覆写；
        2. 将页面的读者计数（readers）加 1 进行固定（pin）。

        参数:
            keys: 需要在 Host 内存中锁定的块 key 列表/元组

        返回:
            slots: 与 keys 一一对应的 Host 内存槽位索引（slot）列表
        """
        # 用于收集每个 key 对应的 Host 物理槽位索引
        slots = []

        for key in keys:
            # 从页面元数据字典中获取对应的 Host 缓存页对象
            page = self.pages[key]

            # 断言检查：
            # 1. page.ready：该页数据必须已经完整写入 Host 内存并处于就绪状态
            # 2. not page.readers：当前没有其他并发的 Load 任务正在读取该页
            #    （确保同一时刻该页处于独占读取状态，防止并发状态冲突）
            assert page.ready and not page.readers

            # 将该页从 idle（可驱逐的空闲/LRU 队列）中弹出
            # 一旦移出 idle，LRU 驱逐策略就不会在异步 H2D 拷贝期间误删或覆盖它
            self.idle.pop(key)

            # 增加读者引用计数（pin 住该页），后续传输完成后需对应减 1 并重新放回 idle
            page.readers += 1

            # 记录该页在 Host 内存池中的槽位编号，供底层 CUDA 拷贝使用
            slots.append(page.slot)

        return slots

    def complete_load(self, keys):
        """
        完成阶段：标记指定 keys 的 Load（Host -> GPU）传输已完成。
        将 readers 计数减 1 解除固定（unpin），重新放回 idle 队列并更新 LRU 顺序。
        """
        for key in keys:
            page = self.pages[key]
            # 断言检查：Load 完成前该页必须已就绪且读者数为 1
            assert page.ready and page.readers == 1
            page.readers -= 1
            self.idle[key] = None
        # 按逻辑前缀顺序更新 LRU 位置
        self.touch(keys)