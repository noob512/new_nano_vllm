"""BF16 inference with a lazy, per-process CUDA extension (no Triton)."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_cuda_moe():
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("CUDA FusedMoE requires a GPU with SM80 or newer")
    source = Path(__file__).with_name("csrc") / "moe.cu"
    load(
        name="nano_moe_cuda",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        is_python_module=False,
    )
    return torch.ops.nano_moe.experts


def cuda_experts(x, w13, w2, weights, ids, first_expert):
    if not x.is_cuda:
        raise ValueError("CUDA MoE requires CUDA tensors.")
    op = load_cuda_moe()
    return op(x.contiguous(), w13, w2, weights.contiguous(), ids.contiguous(), first_expert)