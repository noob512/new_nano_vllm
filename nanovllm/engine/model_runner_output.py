from dataclasses import dataclass


@dataclass
class ModelRunnerOutput:
    """ModelRunner（仅 Rank 0）向 Engine / Scheduler 返回的模型单步执行结果。
    每个执行请求占据一个逻辑输出行；若本轮为零计算下发（如仅发送结束通知），则返回空对象 ModelRunnerOutput([], {}, [])。
    """

    # 本轮参与前向计算的请求 ID 列表（无重复，集合与本轮已调度请求 ID 一致）
    req_ids: list[int]
    # 请求 ID 到输出行下标的映射表，供 Scheduler 回填时按 ID 精准定位对应行
    req_id_to_index: dict[int, int]
    # 各请求本轮采样出的 token ID 列表，与 req_ids 按下标一一对齐：
    # - 未追平序列末尾的 Chunked Prefill 请求：为空列表 []
    # - 完成输入追平或常规 Decode 的请求：为包含 1 个合法 token ID 的列表 [token_id]（注意 0 也是合法 token ID）
    sampled_token_ids: list[list[int]]
    completed_jobs: tuple[int, ...] = ()