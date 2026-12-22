#include <algorithm>
#include <climits>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include "moe_kernels.cuh"

namespace nano_moe {

// -----------------------------------------------------------------------------
// MoE 专家前向计算入口函数 (PyTorch C++ Extension)
//
// 计算流程：
//   1. Gate+Up 投影与激活：mid = SiLU(x @ W1) * (x @ W3)
//   2. Down 投影与路由加权：slots = (mid @ W2) * router_weight
//   3. 跨 top_k 归约求和：  result[t] = sum_{k=0}^{K-1} slots[t*K + k]
//
// 参数说明:
//   x:       [T, H]     输入隐藏状态 (BF16)，T 为 token 数，H 为 hidden_size
//   w13:     [L, 2I, H] 本地专家的 gate(w1) 和 up(w3) 合并权重 (BF16)，L 为本地专家数，I 为 intermediate_size
//   w2:      [L, H, I]  本地专家的 down(w2) 权重 (BF16)
//   weights: [T, K]     路由权重/门控分数 (FP32)，K 为 top_k
//   ids:     [T, K]     路由选中的全局专家 ID (int64)
//   first:   int64      当前 GPU rank 负责的第一个专家的全局 ID（用于专家并行 EP）
//
// 返回值:
//   result:  [T, H]     当前 GPU 负责的专家对输入 token 的局部输出贡献 (FP32)
// -----------------------------------------------------------------------------
at::Tensor experts(const at::Tensor& x, const at::Tensor& w13, const at::Tensor& w2,
                   const at::Tensor& weights, const at::Tensor& ids, int64_t first) {

    // 2. 切换并保护当前线程的 CUDA 设备上下文（多卡环境下防止跨设备误操作）
    const c10::cuda::CUDAGuard guard(x.device());

    // 8. WMMA 指令加载权重通常要求显存首地址按 32 字节对齐
    for (auto t : {&w13, &w2}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32 == 0,
                    "WMMA requires 32-byte aligned expert weights");
    }

    // 9. 分配最终输出张量 result[T, H]（FP32 精度用于累加保证数值稳定性）
    auto fp32 = x.options().dtype(at::kFloat);
    auto result = at::empty(x.sizes(), fp32);
    // 空输入快速返回（T == 0）
    if (!x.size(0)) return result;

    // 10. 准备中间缓冲区与 CUDA 流
    int routes = ids.numel(), top_k = ids.size(1); // routes = T * K
    auto mid = at::empty({routes, width}, x.options()); // 存放 w13 激活后的中间结果 [T*K, I] (BF16)
    // slots 初始化为 0：因为非本地专家的路由会被跳过，保持 0 即可在最后求和时不产生干扰
    auto slots = at::zeros({routes, h}, fp32);          // 存放 w2 输出并乘以权重后的结果 [T*K, H] (FP32)
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto ptr = [](const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); };
    const auto* route_ids = reinterpret_cast<const long long*>(ids.data_ptr<int64_t>());

    // =========================================================================
    // 核心调度分支：根据 token 数量 T 选择 GEMV 还是 Grouped GEMM
    // =========================================================================
    constexpr int direct_limit = 1;  // 设为 0 可强制只走 Grouped GEMM 路径进行性能基准测试
    if (x.size(0) <= direct_limit && std::max(h, width) <= 65535 * warps) {
        // ---------------------------------------------------------------------
        // 路径 A：Decode 阶段 / 极小 Batch (T <= 1) -> Direct GEMV
        // 省去 align_routes 的重排开销，直接按路由启动 GEMV kernel。
        // Grid 划分:
        //   grid.x = routes (每个 block 负责一条路由)
        //   grid.y = ceil(n / warps) (每个 warp 负责输出向量的 1 列)
        // ---------------------------------------------------------------------
        auto grid = [routes](int n) { return dim3(routes, (n + warps - 1) / warps); };

        // 计算 w13 (GateUp=true) 并做 SiLU(gate) * up 融合激活 -> 写入 mid
        direct_gemv<true><<<grid(width), warps * 32, 0, stream>>>(
            ptr(x), ptr(w13), nullptr, route_ids, ptr(mid), h, width, top_k, first, local);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 计算 w2 (GateUp=false) 并乘以路由权重 weights -> 写入 slots
        direct_gemv<false><<<grid(h), warps * 32, 0, stream>>>(
            ptr(mid), ptr(w2), weights.data_ptr<float>(), route_ids, slots.data_ptr<float>(),
            width, h, top_k, first, local);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        // ---------------------------------------------------------------------
        // 路径 B：Prefill 阶段 / 大 Batch (T > 1) -> Grouped GEMM
        // 先按专家聚拢路由并按 tile(16) 对齐，再调用 Tensor Core (WMMA) 分组矩阵乘。
        // ---------------------------------------------------------------------

        // 计算最多可能需要的对齐块 (tile) 数量：
        // 每个专家最多因为未对齐而多出 1 个不满的 tile，因此最多 ceil(routes/tile) + local - 1 块，
        // 且总块数不可能超过 routes 本身（极端情况每条路由独占一个块）
        int blocks = std::min<int64_t>(routes, ((routes + tile - 1) / tile) + local - 1);
        auto i32 = x.options().dtype(at::kInt);
        // 预填充为 -1：align_routes 只会覆写命中本地专家的有效位置，未填满的 padding 位保持 -1
        auto order = at::full({blocks * tile}, -1, i32);
        auto expert_ids = at::full({blocks}, -1, i32);

        // Grid 划分:
        //   grid.x = blocks (每个 block 负责一个对齐后的 tile 块，即同一专家的最多 16 条路由)
        //   grid.y = ceil(n / (warps * tile)) (block 内每个 warp 负责输出矩阵的 tile=16 列)
        auto grid = [blocks](int n) { return dim3(blocks, (n + warps * tile - 1) / (warps * tile)); };

        // Step 1: 使用单个 Block (max_experts 个线程) 统计并重排路由索引
        align_routes<<<1, max_experts, 0, stream>>>(
            route_ids, routes, first, local,
            order.data_ptr<int>(), expert_ids.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // Step 2: 分组矩阵乘 w13 (GateUp=true)，结果写入 mid[routes, width]
        // 相同blockidx.x的block会读取相同的x进入smem，然后读取对应专家的不同中间层维度
        grouped_gemm<true><<<grid(width), warps * 32, 0, stream>>>(
            ptr(x), ptr(w13), nullptr, order.data_ptr<int>(), expert_ids.data_ptr<int>(),
            ptr(mid), h, width, top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // Step 3: 分组矩阵乘 w2 (GateUp=false)，乘以权重后写入 slots[routes, h]
        grouped_gemm<false><<<grid(h), warps * 32, 0, stream>>>(
            ptr(mid), ptr(w2), weights.data_ptr<float>(), order.data_ptr<int>(),
            expert_ids.data_ptr<int>(), slots.data_ptr<float>(), width, h, top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 11. Step 4: 将每个 token 的 top_k 个槽位结果累加到最终输出 result[T, H]
    // Grid 划分：grid.x = T (token 数), grid.y = ceil(H / 256) (hidden 维度每 256 列一个 block)
    moe_sum<<<dim3(x.size(0), (h + 255) / 256), 256, 0, stream>>>(
        slots.data_ptr<float>(), result.data_ptr<float>(), h, top_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

// -----------------------------------------------------------------------------
// 将算子注册到 PyTorch Dispatcher 中，Python 侧可通过 torch.ops.nano_moe.experts 调用
// -----------------------------------------------------------------------------
TORCH_LIBRARY(nano_moe, m) {
    m.def("experts(Tensor x, Tensor w13, Tensor w2, Tensor weights, Tensor ids, int first) -> Tensor");
    m.impl("experts", c10::kCUDA, &experts);
}

}  // namespace nano_moe