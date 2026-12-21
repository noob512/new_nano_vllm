import os
import re
from glob import glob

import torch
from torch import nn
from safetensors import safe_open
from nanovllm.layers.fused_moe import FusedMoE


# 预编译正则表达式，用于匹配 HuggingFace 格式的 MoE 专家权重键名
# 例如: "model.layers.0.mlp.experts.3.gate_proj.weight"
# 捕获组:
#   1: (.+\.mlp)                          -> MoE 模块路径，如 "model.layers.0.mlp"
#   2: (\d+)                              -> 全局专家编号，如 "3"
#   3: (gate_proj|up_proj|down_proj)      -> 投影层名称
EXPERT = re.compile(r"(.+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")


def default_weight_loader(param, weight):
    """默认的权重加载函数：当参数没有自定义 weight_loader 时，直接将数据拷贝进 param.data。"""
    param.data.copy_(weight)


@torch.no_grad()
def load_model(model: nn.Module, path: str):
    """
    从本地目录的 safetensors 文件加载模型权重，同时支持普通层、打包层 (如 qkv) 和 FusedMoE 层。

    参数:
        model: 已初始化好结构的 PyTorch 模型（可能处于 TP/EP 分布式环境中）
        path: 存放 *.safetensors 权重文件的本地目录路径
    """
    # 获取模型的打包模块映射表（例如把 q_proj/k_proj/v_proj 映射到合并后的 qkv_proj）
    packed = getattr(model, "packed_modules_mapping", {})

    # 收集模型中所有的 FusedMoE 层：{模块名: FusedMoE 实例}
    layers = {name: m for name, m in model.named_modules() if isinstance(m, FusedMoE)}

    # 用集合记录当前 rank 预期必须加载的所有 MoE 权重键名，用于防重复和防缺失校验
    pending = set()
    for name, m in layers.items():
        # 每个 MoE 层的路由权重 gate.weight 在所有 rank 上都需要完整加载
        pending.add(f"{name}.gate.weight")
        # 仅将属于当前 rank 负责范围内的本地专家权重加入待加载集合
        for e in range(m.first_expert, m.first_expert + m.local_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                pending.add(f"{name}.experts.{e}.{proj}.weight")

    # 按字典序查找目录下所有的 .safetensors 文件
    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors in {path}")

    # 逐个打开 safetensors 分片文件（先映射到 CPU，按需读取张量以节省显存）
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                # 情况 1：匹配到 MoE 专家权重
                match = EXPERT.fullmatch(key)
                if match:
                    name, eid, proj = match.groups()
                    # 调用 FusedMoE.expert_weight 获取该专家在本地 w13 或 w2 中对应的切片视图
                    dst = layers[name].expert_weight(int(eid), proj)
                    # 如果返回 None，说明该专家属于其他 GPU rank，当前卡直接跳过
                    if dst is None:
                        continue
                # 情况 2：匹配到 MoE 的路由层 gate.weight（仅在模型确实包含 FusedMoE 时走此分支）
                elif key.endswith(".mlp.gate.weight") and layers:
                    dst = model.get_parameter(key)
                # 情况 3：普通层权重或打包层权重（Attention、Norm、Embedding、Dense MLP 等）
                else:
                    # 检查是否属于 packed_modules_mapping（如 q/k/v 或 dense 的 gate/up 合并）
                    for src, (dest, shard) in packed.items():
                        if src in key:
                            p = model.get_parameter(key.replace(src, dest))
                            # 调用参数自带的 weight_loader，将当前分片写入合并参数的指定 shard 位置
                            p.weight_loader(p, f.get_tensor(key), shard)
                            break
                    # 如果 for 循环没有 break，说明是未打包的普通参数
                    else:
                        p = model.get_parameter(key)
                        # 优先使用参数自带的 weight_loader（处理 TP 切分等），否则回退到默认拷贝
                        loader = getattr(p, "weight_loader", default_weight_loader)
                        loader(p, f.get_tensor(key))
                    # 普通/打包权重加载完直接进入下一个 key，跳过下面的 MoE 校验逻辑
                    continue

                # ---- 以下仅对情况 1（本地 MoE 专家权重）和情况 2（MoE gate.weight）执行 ----
                # 校验该权重是否在预期集合中，防止出现未预期的键名或重复加载同一张量
                if key not in pending:
                    raise ValueError(f"Unexpected or duplicate tensor: {key}")

                # 读取权重并检查形状是否与目标切片/参数完全一致
                weight = f.get_tensor(key)
                if weight.shape != dst.shape:
                    raise ValueError(f"{key}: {weight.shape} != {dst.shape}")

                # 原地拷贝权重到模型参数（或 w13/w2 的切片视图）中
                dst.copy_(weight)
                # 标记为已加载，从待办集合中移除
                pending.remove(key)

    # 所有文件遍历完成后，如果 pending 仍非空，说明有 MoE 权重缺失，直接报错
    if pending:
        raise ValueError(f"Missing {len(pending)} MoE tensors, including {min(pending)}")