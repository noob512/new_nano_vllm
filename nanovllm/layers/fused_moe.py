import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def select_experts(logits: torch.Tensor, top_k: int, renormalize: bool):
    """
    路由选择函数：根据门控网络输出的 logits，为每个 token 挑选概率最高的 top_k 个专家。

    参数:
        logits: [num_tokens, num_experts] 门控层输出的原始分数
        top_k: 每个 token 激活的专家数量
        renormalize: 是否对选中的 top_k 个专家权重进行归一化（使其和为 1）

    返回:
        weights: [num_tokens, top_k] 选中的专家对应的路由权重 (float32)
        ids: [num_tokens, top_k] 选中的专家的全局索引 (long)
    """
    # 转为 float32 计算 softmax 以保证数值稳定性，避免 bf16/fp16 下溢或精度损失
    probabilities = logits.float().softmax(dim=-1)
    # 沿专家维度选出概率最大的 top_k 个值及其对应的全局专家索引
    weights, ids = probabilities.topk(top_k, dim=-1)
    # 如果需要，将选中的 top_k 权重重新归一化，使其相加等于 1
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids


def torch_experts(x, w13, w2, weights, ids, first_expert):
    """
    纯 PyTorch 实现的本地专家计算参考版本（速度较慢，主要用于验证或无 CUDA kernel 时的回退）。
    注意：ids 中的每一行存放的是全局专家索引 (global expert indices)。

    参数:
        x: [num_tokens, hidden_size] 输入 token 的隐藏状态
        w13: [local_experts, 2 * moe_intermediate_size, hidden_size] 合并后的 gate 和 up 投影权重
        w2: [local_experts, hidden_size, moe_intermediate_size] down 投影权重
        weights: [num_tokens, top_k] 每个 token 对应选中专家的权重
        ids: [num_tokens, top_k] 每个 token 选中的全局专家 ID
        first_expert: 当前 GPU rank 负责的第一个专家的全局索引
    """
    # 使用 float32 初始化输出张量，防止多个专家累加时出现精度损失
    output = torch.zeros_like(x, dtype=torch.float32)

    # 遍历当前 rank 上的每一个本地专家
    for local_id in range(w13.size(0)):
        # 找出所有选中了当前专家（全局 ID = first_expert + local_id）的位置
        # token: 对应样本/token 的行索引；slot: 该专家在 top_k 中的位置索引 (0 ~ top_k-1)
        token, slot = torch.where(ids == first_expert + local_id)
        # 如果没有任何 token 路由到当前专家，则直接跳过
        if not token.numel():
            continue

        # 融合计算 SwiGLU 的 gate_proj 和 up_proj，然后在最后一维对半切分
        # x[token]: [num_hit_tokens, hidden_size]
        # w13[local_id]: [2 * intermediate_size, hidden_size]
        gate, up = F.linear(x[token], w13[local_id]).chunk(2, dim=-1)

        # SwiGLU 激活：SiLU(gate) * up，再经过 down_proj (w2) 映射回 hidden_size
        value = F.linear(F.silu(gate) * up, w2[local_id])

        # 将当前专家的计算结果乘以对应的路由权重，按 token 索引累加到 output 中
        # weights[token, slot, None] 形状为 [num_hit_tokens, 1]，用于广播相乘
        output.index_add_(0, token, value.float() * weights[token, slot, None])

    return output


class FusedMoE(nn.Module):
    """
    融合混合专家层（Fused MoE）。
    设计模式：路由层 (gate) 在各个进程/卡间复制，完整的专家权重按专家并行维度切分到各个 rank 上。
    """

    def __init__(self, config, expert_parallel_size: int, backend: str):
        super().__init__()
        self.ep_size = expert_parallel_size  # 专家并行大小（即切分专家的 GPU 数量）
        self.num_experts = config.num_experts  # 全局总专家数
        self.top_k = config.num_experts_per_tok  # 每个 token 激活的专家数
        self.renormalize = config.norm_topk_prob  # 是否归一化 top_k 概率

        # 每个 rank 负责的本地专家数量（默认可被整除）
        self.local_experts = self.num_experts // self.ep_size
        # 获取当前进程的 rank（单卡模式下为 0）
        rank = dist.get_rank() if self.ep_size > 1 else 0
        # 计算当前 rank 负责的专家在全局中的起始 ID
        self.first_expert = rank * self.local_experts

        hidden = config.hidden_size  # 隐藏层维度
        width = config.moe_intermediate_size  # 专家 FFN 的中间层维度

        # 门控/路由线性层（无偏置），输入 hidden，输出全局所有专家的 logits
        # 该层在所有 TP/EP rank 上都是完整复制的
        self.gate = nn.Linear(hidden, self.num_experts, bias=False)

        # 将每个专家的 gate_proj 和 up_proj 合并为 w13，减少 kernel 启动和矩阵乘开销
        # 形状: [local_experts, 2 * moe_intermediate_size, hidden_size]
        self.w13 = nn.Parameter(torch.empty(self.local_experts, 2 * width, hidden))

        # down_proj 权重 w2
        # 形状: [local_experts, hidden_size, moe_intermediate_size]
        self.w2 = nn.Parameter(torch.empty(self.local_experts, hidden, width))

        # 根据指定的后端选择专家计算实现
        if backend == "cuda":
            from nanovllm.layers.cuda_moe import cuda_experts

            self.run_experts = cuda_experts
        elif backend == "torch":
            self.run_experts = torch_experts
        else:
            raise ValueError(f"Unknown MoE backend: {backend}")

    def expert_weight(self, expert_id: int, projection: str):
        """
        根据全局专家 ID 和投影层名称，返回对应的本地权重张量切片（常用于加载权重）。

        参数:
            expert_id: 全局专家索引 [0, num_experts)
            projection: 投影名称，支持 "gate_proj", "up_proj", "down_proj"

        返回:
            若该专家位于当前 rank，返回对应的权重视图；否则返回 None。
        """
        if not 0 <= expert_id < self.num_experts:
            raise ValueError(f"Invalid expert ID {expert_id}")

        # 将全局专家 ID 转换为当前 rank 的本地 ID
        local = expert_id - self.first_expert
        # 如果该专家不属于当前 rank 负责的范围，返回 None
        if not 0 <= local < self.local_experts:
            return None

        if projection == "down_proj":
            return self.w2[local]

        # 从合并后的 w13 中沿第 0 维对半切分出 gate_proj 和 up_proj
        gate, up = self.w13[local].chunk(2, dim=0)
        return {"gate_proj": gate, "up_proj": up}[projection]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
            x: [num_tokens, hidden_size] 输入隐藏状态（所有 EP rank 上的输入行是一致的）

        返回:
            output: [num_tokens, hidden_size] 经专家计算并加权聚合后的输出，dtype 与 x 一致
        """
        # 1. 计算路由权重和选中的全局专家 ID
        weights, ids = select_experts(self.gate(x), self.top_k, self.renormalize)

        # 2. 仅计算落在当前 rank 负责范围内的专家（未命中的 token 在 output 中保持为 0）
        output = self.run_experts(x, self.w13, self.w2, weights, ids, self.first_expert)

        # 3. 如果开启了专家并行，通过 all_reduce 将各卡上计算的部分专家输出求和
        # 因为所有 rank 拥有相同的输入 token 行，即使某张卡没有任何本地专家被命中，
        # 也必须参与 all_reduce 以避免通信死锁并保证结果完整
        if self.ep_size > 1:
            dist.all_reduce(output, op=dist.ReduceOp.SUM)

        # 4. 将输出转回输入 x 的原始数据类型（例如 bf16/fp16）
        return output.to(x.dtype)