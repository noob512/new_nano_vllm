import argparse
from pathlib import Path

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.layers.fused_moe import FusedMoE


class ReplaySampler:
    """
    用于确定性验证/回归测试的“回放采样器”。
    它不执行真正的随机采样，而是：
    1. 记录下每一步模型输出的原始 logits（转到 CPU 并转为 float32，便于跨配置/跨精度对比）
    2. 永远固定返回 token ID 2266，确保后续每一步解码的输入历史完全一致（fixed-history）
    """

    def __init__(self):
        self.rows = []  # 存放每一步前向传播收集到的 logits 张量

    def __call__(self, logits, temperatures):
        # 分离计算图、转为 float32 并拷贝到 CPU 保存，避免占用显存
        self.rows.append(logits.detach().float().cpu())
        # 无论 logits 是什么，强制返回全为 2266 的 token ID 张量，保证生成路径绝对确定
        return torch.full((logits.size(0),), 2266, dtype=torch.long, device=logits.device)


def main():
    # -------------------- 1. 命令行参数解析 --------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="本地 Qwen3-MoE 模型权重目录路径")
    parser.add_argument("--tp", type=int, default=1, help="张量并行大小 (TP)")
    parser.add_argument("--ep", type=int, default=1, help="专家并行大小 (EP)")
    parser.add_argument("--backend", choices=["torch", "cuda"], default="cuda", help="MoE 计算后端")
    parser.add_argument("--graph", action="store_true", help="是否启用 CUDA Graph（默认禁用）")
    parser.add_argument(
        "--save",
        type=Path,
        help="若指定路径，则不进行正常采样，而是录制固定历史下的 logits 并保存到该文件",
    )
    parser.add_argument("--prompt", default="The parties agree that the obligations under this agreement")
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()

    # -------------------- 2. 参数与环境合法性检查 --------------------
    # 本示例脚本仅支持 TP/EP 为 (1, 1)、(2, 1) 或 (2, 2) 这三种组合
    if args.tp not in (1, 2) or args.ep not in (1, args.tp):
        parser.error("Use TP/EP = 1/1, 2/1 or 2/2 in this example")
    # torch 参考实现包含动态索引操作，不支持 CUDA Graph
    if args.graph and args.backend == "torch":
        parser.error("Graph requires --backend cuda")
    # 确保可见的 GPU 数量足够满足 TP 需求
    if torch.cuda.device_count() < args.tp:
        parser.error(f"Need {args.tp} visible CUDA device(s)")

    # -------------------- 3. 预编译自定义 CUDA MoE 算子 --------------------
    if args.backend == "cuda":
        from nanovllm.layers.cuda_moe import load_cuda_moe

        # 在启动多进程 worker、warmup 以及 CUDA Graph 捕获之前先完成编译，
        # 防止多个子进程同时触发 JIT 编译造成竞态或超时
        load_cuda_moe()

    # -------------------- 4. 初始化推理引擎 --------------------
    llm = LLM(
        args.model,
        tensor_parallel_size=args.tp,
        expert_parallel_size=args.ep,
        moe_backend=args.backend,
        enforce_eager=not args.graph,  # 未传 --graph 时强制使用 eager 模式
        max_num_batched_tokens=256,
        max_num_seqs=8,
        max_model_len=1024,
    )

    # -------------------- 5. 校验 rank 0 上的 MoE 层结构与权重切分形状 --------------------
    # 找出模型中所有的 FusedMoE 层
    layers = [m for m in llm.model_runner.model.modules() if isinstance(m, FusedMoE)]
    print("MoE layers:", len(layers))
    # 以下断言针对该示例默认测试的模型（如 ALEA-R4：32 层 MoE、48 个专家、hidden=1280、inter=512）
    assert len(layers) == 32
    # 主进程 (rank 0) 负责的起始专家 ID 应为 0，本地专家数应为 48 // ep
    assert all(m.first_expert == 0 and m.local_experts == 48 // args.ep for m in layers)
    # 校验合并后的 w13: [local_experts, 2 * 512, 1280] 和 w2: [local_experts, 1280, 512]
    assert layers[0].w13.shape == (48 // args.ep, 1024, 1280)
    assert layers[0].w2.shape == (48 // args.ep, 1280, 512)
    print("rank 0 w13 and w2:", layers[0].w13.shape, layers[0].w2.shape)

    # -------------------- 6. 分支 A：普通文本生成模式 --------------------
    if args.save is None:
        result = llm.generate([args.prompt], SamplingParams(max_tokens=args.max_tokens, temperature=0.6))
        print(args.prompt + result[0]["text"])
        return

    # -------------------- 7. 分支 B：固定历史 logits 录制模式（用于精度对比） --------------------
    # 替换掉默认的采样器，使用 ReplaySampler 强制每一步输出 token 2266 并记录 logits
    recorder = ReplaySampler()
    llm.model_runner.sampler = recorder
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    # 下面构造了总长 128 + 641 = 769 的两个 prompt，每块 256 token，至少需要 4 个 KV block
    assert llm.model_runner.config.num_kvcache_blocks >= 4, "Need four KV blocks"

    def prompt(text, length):
        """将文本编码并重复截断，构造指定精确长度且以 BOS 开头的 token ID 序列。"""
        ids = llm.tokenizer.encode(text, add_special_tokens=False)
        return [llm.tokenizer.bos_token_id] + (ids * length)[: length - 1]

    # 构造两个不同长度的 prompt：128（短）和 641（跨多个 KV block）
    # 这样同时覆盖 prefill 分块、批处理调度和 decode 阶段
    prompts = [
        prompt("The parties agree that ", 128),
        prompt("The board reviewed the annual financial statements. ", 641),
    ]
    results = llm.generate(prompts, params, use_tqdm=False)

    # 确认两个序列都严格按照 ReplaySampler 的设定生成了 8 个 2266
    assert len(results) == 2 and all(r["token_ids"] == [2266] * 8 for r in results)

    # 将每一步记录的 logits 拼接成一个总张量
    logits = torch.cat(recorder.rows, dim=0)
    # 校验调度步长分布：1 个序列跑 3 步 + 2 个序列并行 decode 跑 5 步 + 1 个序列收尾跑 3 步
    assert [r.size(0) for r in recorder.rows] == [1] * 3 + [2] * 5 + [1] * 3
    # 总共 2 个序列 * 每个生成 8 token = 16 行，词表大小为 32768，且数值不能包含 NaN/Inf
    assert logits.shape == (16, 32768) and torch.isfinite(logits).all()

    # 保存录制的 logits 到指定文件，后续可与 TP/EP/torch/cuda 不同配置的输出做数值误差对比
    torch.save(logits, args.save)
    print("saved", args.save, tuple(logits.shape))


if __name__ == "__main__":
    main()