#pragma once
#include <cuda_bf16.h>
#include <mma.h>

namespace nano_moe {

using bf16 = __nv_bfloat16;          // 使用 NVIDIA BF16 类型别名
namespace wmma = nvcuda::wmma;       // 引入 Tensor Core WMMA 命名空间
constexpr int tile = 16;             // 矩阵分块/对齐粒度（M 维按 16 行对齐，适配 WMMA 16x16x16）
constexpr int warps = 4;             // 每个线程块 (CTA) 中的 warp 数量
constexpr int max_experts = 256;     // 单张卡支持的本地最大专家数上限（用于静态分配共享内存）

// 使用单个线程块 (CTA) 实现本地版的 moe_align_block_size。
// 调用前 order 和 expert_ids 必须已初始化为 -1；只有真实命中本地专家的路由才会覆写 order。
//
// 参数说明:
//   ids:        [routes] 扁平化后的路由专家全局 ID 数组（即 num_tokens * top_k 个元素）
//   routes:     总路由数（num_tokens * top_k）
//   first:      当前 GPU rank 负责的第一个专家的全局 ID
//   local:      当前 GPU rank 负责的本地专家数量
//   order:      [输出] 按专家分组且按 tile(16) 对齐后的路由下标表（存放原 ids 中的下标 p，填充位保持 -1）
//   expert_ids: [输出] 每个对齐后的 tile 块（每 16 行）所对应的本地专家 ID（e）
__global__ void align_routes(const long long* ids, int routes, int first, int local,
                             int* order, int* expert_ids) {
    // 共享内存数组，复用为两个阶段：
    //   阶段 1: 统计每个本地专家的命中路由数量 (count)
    //   阶段 2/3: 记录每个本地专家在 order 数组中的起始写入游标 (offset)
    __shared__ int cursor[max_experts];
    const int tid = threadIdx.x;

    // ---------------------------------------------------------
    // 第 1 步：初始化计数器
    // ---------------------------------------------------------
    if (tid < local) cursor[tid] = 0;
    __syncthreads();

    // ---------------------------------------------------------
    // 第 2 步：并行统计每个本地专家被多少个路由命中 (Histogram)
    // ---------------------------------------------------------
    for (int p = tid; p < routes; p += blockDim.x) {
        // 将全局专家 ID 转换为本地专家 ID
        long long e = ids[p] - first;
        // 只统计属于当前 rank 负责范围内的专家 [0, local)
        if (e >= 0 && e < local) atomicAdd(cursor + e, 1);
    }
    __syncthreads();

    // ---------------------------------------------------------
    // 第 3 步：由 0 号线程计算按 tile(16) 对齐后的前缀和与块映射
    // ---------------------------------------------------------
    if (tid == 0) {
        int blocks = 0;  // 已分配的 tile 块总数（每个 block 对应 tile=16 行）
        for (int e = 0; e < local; ++e) {
            int count = cursor[e];               // 专家 e 实际命中的路由数量
            cursor[e] = blocks * tile;           // 复用 cursor[e]，改为该专家在 order 中的起始写入下标
            // 向上取整：计算专家 e 需要占用多少个大小为 tile(16) 的块
            // 例如 count=0 -> 0 块；count=1~16 -> 1 块；count=17~32 -> 2 块
            int end = blocks + (count + tile - 1) / tile;
            // 在 expert_ids 中记录这些 tile 块都属于本地专家 e
            while (blocks < end) expert_ids[blocks++] = e;
        }
    }
    __syncthreads();

    // ---------------------------------------------------------
    // 第 4 步：并行回填路由索引，将同一专家的路由聚合到一起 (Scatter)
    // ---------------------------------------------------------
    for (int p = tid; p < routes; p += blockDim.x) {
        long long e = ids[p] - first;
        if (e >= 0 && e < local) {
            // 原子递增游标，拿到唯一槽位，写入原始路由下标 p
            // 每个专家最后一个 tile 中未填满的部分保持初始化的 -1（用于后续 kernel 跳过 padding）
            order[atomicAdd(cursor + e, 1)] = p;
        }
    }
}

}  // namespace nano_moe

// 每个线程块 (CTA) 内的 4 个 warp 共享同一块 16 行的 A 矩阵分块 (tile)。
// 每个 warp 负责计算输出矩阵中 16 列的结果（所以整个 CTA 负责 16 行 × 64 列）。
// 内存布局技巧：行主序 (Row-major) 存储的权重 W[N, K] 在内存中直接等价于列主序 (Col-major) 的 W^T[K, N]，
// 因此 WMMA 读取 B 矩阵时可以直接指定 col_major，无需显式转置。
//
// 模板参数:
//   GateUp == true : 第一阶段 (w13)，同时计算 gate 和 up，并在写回前就地融合 SiLU(gate) * up，输出 bf16。
//   GateUp == false: 第二阶段 (w2)，计算 down_proj，并在写回前乘以路由权重 weights[p]，输出 float32。
template<bool GateUp>
__global__ void grouped_gemm(const bf16* x, const bf16* w, const float* weights,
                             const int* order, const int* expert_ids, void* y,
                             int k, int n, int top_k) {
    // 1. 根据 blockIdx.x 查表获取当前 16 行分块对应的本地专家 ID
    int e = expert_ids[blockIdx.x];
    // 如果是未使用的空块/填充块，直接退出
    if (e < 0) return;

    // 2. 计算 warp 编号 (0~3)、warp 内线程号 lane (0~31)，以及当前 warp 负责的输出起始列 col
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int col = (blockIdx.y * warps + warp) * tile;

    // 将 order 指针偏移到当前 block 对应的 16 行路由索引起点
    order += blockIdx.x * tile;

    // 3. 定位当前专家的权重起始地址
    // 单个投影矩阵 (gate/up/down) 的元素数量为 n * k
    const long long stride = (long long)n * k;
    // w13 每个专家包含 gate 和 up 两个矩阵，因此步长乘以 2；w2 只有一个矩阵
    const bf16* base = w + e * stride * (GateUp ? 2 : 1);

    // 4. 分配共享内存（32 字节对齐，满足 WMMA 访存要求）
    __shared__ __align__(32) bf16 a[tile * tile];                   // 共享的 16×16 输入 A 分块 (所有 warp 共用)
    __shared__ __align__(32) float out[warps][tile * tile];         // 每个 warp 存放自己的 16×16 累加结果 (gate 或 down)
    __shared__ __align__(32) float up[GateUp ? warps : 1][tile * tile]; // 仅 GateUp 模式用于暂存 up 的 16×16 结果

    // 5. 声明 WMMA 寄存器片段 (16×16×16 BF16 输入 -> FP32 累加)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, other;

    // 将累加器清零
    wmma::fill_fragment(acc, 0.0f);
    if constexpr (GateUp) wmma::fill_fragment(other, 0.0f);

    // 6. 沿归约维度 K 分块循环累加
    for (int start = 0; start < k; start += tile) {
        // 6.1 由 CTA 内所有线程协同将 16×16 的输入 A 分块从全局显存加载到共享内存 a
        for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
            int p = order[i / tile];  // 当前行对应的原始路由下标
            // GateUp 阶段：输入 x 的形状是 [num_tokens, hidden]，所以需要用 p / top_k 还原 token 行号
            // Down 阶段：输入是第一阶段按路由 p 顺序存好的中间激活值 [routes, inter]，直接用 p 作行号
            int row = GateUp ? p / top_k : p;
            // 若 p < 0 表示该行是 alignment 填充的无效行，直接填 0
            a[i] = p < 0 ? __float2bfloat16(0.f)
                         : x[(long long)row * k + start + i % tile];
        }
        __syncthreads();  // 等待 16×16 的 A 分块全部加载完毕

        // 6.2 每个 warp 执行各自 16 列的 Tensor Core 矩阵乘累加
        if (col < n) {
            // 从共享内存加载 A 分块（所有 warp 读同一份 a）
            wmma::load_matrix_sync(fa, a, tile);
            // 定位权重 B (gate 或 down) 的当前 16×16 子块地址，leading dimension 为 k
            const bf16* b = base + (long long)col * k + start;
            wmma::load_matrix_sync(fb, b, k);
            wmma::mma_sync(acc, fa, fb, acc);

            // 如果是 GateUp 阶段，复用同一份 fa，再加载偏移 stride 处的 up 权重并累加到 other
            if constexpr (GateUp) {
                wmma::load_matrix_sync(fb, b + stride, k);
                wmma::mma_sync(other, fa, fb, other);
            }
        }
        __syncthreads();  // 防止下一轮迭代覆盖共享内存 a 时仍有 warp 在读取
    }

    // 超出输出列数边界的 warp 直接返回
    if (col >= n) return;

    // 7. 将寄存器中的累加结果写回共享内存，以便按线程进行逐元素融合后处理
    wmma::store_matrix_sync(out[warp], acc, tile, wmma::mem_row_major);
    if constexpr (GateUp)
        wmma::store_matrix_sync(up[warp], other, tile, wmma::mem_row_major);
    __syncwarp();  // warp 内同步，确保共享内存写入可见

    // 8. 融合后处理并按路由下标 p 写回全局显存 y
    for (int i = lane; i < tile * tile; i += 32) {
        int p = order[i / tile];
        if (p < 0) continue;  // 跳过 alignment 填充行，不写入显存

        // 计算在输出矩阵 y [routes, n] 中的一维偏移量
        long long offset = (long long)p * n + col + i % tile;
        // 先将 fp32 累加结果转回 bf16（对齐参考实现的精度行为）
        bf16 value = __float2bfloat16(out[warp][i]);

        if constexpr (GateUp) {
            // 第一阶段融合激活：SwiGLU = SiLU(gate) * up
            float gate = __bfloat162float(value);
            bf16 silu = __float2bfloat16(gate / (1.f + expf(-gate)));
            bf16 u = __float2bfloat16(up[warp][i]);
            static_cast<bf16*>(y)[offset] =
                __float2bfloat16(__bfloat162float(silu) * __bfloat162float(u));
        } else {
            // 第二阶段融合加权：输出乘以路由权重 weights[p]，以 fp32 写出供后续归约累加
            static_cast<float*>(y)[offset] = __bfloat162float(value) * weights[p];
        }
    }
}

// 面向小批量 / 解码阶段 (decode) 的直接 GEMV kernel：
// 每个 warp 负责计算【一条活跃路由 p】的【一个输出列 col】，完全不需要按 16 行做 padding 对齐。
//
// 模板参数:
//   GateUp == true : 第一阶段 (w13)，同时计算 gate 和 up 的点积，并融合 SiLU(gate) * up 输出 bf16。
//   GateUp == false: 第二阶段 (w2)，计算 down_proj 的点积，并乘以路由权重 weights[p] 输出 float32。
template<bool GateUp>
__global__ void direct_gemv(const bf16* x, const bf16* w, const float* weights,
                            const long long* ids, void* y, int k, int n,
                            int top_k, int first, int local) {
    // 1. 直接用 blockIdx.x 对应扁平化后的路由下标 p (0 ~ num_tokens * top_k - 1)
    const int p = blockIdx.x;
    // 将路由 p 选中的全局专家 ID 转换为当前 GPU rank 的本地专家 ID
    const int e = int(ids[p]) - first;
    // 每个 block 包含 warps 个 warp，每个 warp 负责一个输出列 col
    const int col = blockIdx.y * warps + threadIdx.x / 32;
    // lane 为 warp 内的线程索引 (0 ~ 31)
    const int lane = threadIdx.x % 32;

    // 如果该路由选中的专家不在当前卡上，或列索引越界，直接退出（零额外计算开销）
    if (e < 0 || e >= local || col >= n) return;

    // 2. 定位输入向量 row 和当前专家权重列 b 的起始地址
    const long long stride = (long long)n * k;  // 单个投影矩阵 (gate/up/down) 的元素总数
    // GateUp 阶段：输入 x 是 [num_tokens, hidden]，用 p / top_k 还原 token 行号
    // Down 阶段：输入是第一阶段按路由顺序存好的中间激活值 [routes, inter]，直接用 p 作行号
    const bf16* row = x + (long long)(GateUp ? p / top_k : p) * k;
    // 权重 W 为行主序 [N, K]，第 col 行的 k 个元素正好就是点积所需的权重向量
    const bf16* b = w + e * stride * (GateUp ? 2 : 1) + (long long)col * k;

    // 3. warp 内 32 个线程协同完成长度为 k 的向量点积 (Dot Product)
    float acc = 0.f, up = 0.f;
    for (int j = lane; j < k; j += 32) {
        // 将输入元素从 bf16 转为 fp32（在 GateUp 模式下同时复用于 gate 和 up 两次乘加）
        float v = __bfloat162float(row[j]);
        // 使用硬件融合乘加指令 fmaf: acc = v * b[j] + acc
        acc = fmaf(v, __bfloat162float(b[j]), acc);
        if constexpr (GateUp) up = fmaf(v, __bfloat162float(b[stride + j]), up);
    }

    // 4. Warp Shuffle 树状归约：将 32 个 lane 的部分和累加到 lane 0（无需共享内存和 __syncthreads）
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, d);
        if constexpr (GateUp) up += __shfl_down_sync(0xffffffff, up, d);
    }

    // 仅由归约结果的持有者 lane 0 负责执行后处理并写回显存
    if (lane != 0) return;

    // 5. 计算输出张量 y [routes, n] 中的一维偏移量，执行融合后处理
    long long off = (long long)p * n + col;
    // 先将 fp32 累加结果转回 bf16 再转回 fp32，以对齐参考实现的舍入精度
    float v = __bfloat162float(__float2bfloat16(acc));
    if constexpr (GateUp) {
        // 第一阶段：SwiGLU 激活 = SiLU(gate) * up，输出为 bf16
        bf16 act = __float2bfloat16(v / (1.f + expf(-v)));
        bf16 u = __float2bfloat16(up);
        static_cast<bf16*>(y)[off] = __float2bfloat16(__bfloat162float(act) * __bfloat162float(u));
    } else {
        // 第二阶段：乘以路由权重 weights[p]，输出为 fp32 供后续归约累加
        static_cast<float*>(y)[off] = v * weights[p];
    }
}

// MoE 归约累加 kernel：
// 将每个 token 选中的 top_k 个专家槽位 (slot) 的加权输出结果相加，
// 还原为最终的 [num_tokens, hidden] 输出张量。
//
// 参数说明:
//   slots:  [num_tokens, top_k, hidden] 第二阶段 (w2) 输出的中间结果（已乘以路由权重，未命中的本地槽位为 0）
//   y:      [num_tokens, hidden] 归约后的最终输出张量 (float32)
//   hidden: 隐藏层维度 (hidden_size)
//   top_k:  每个 token 激活的专家数量
__global__ void moe_sum(const float* slots, float* y, int hidden, int top_k) {
    // 当前线程块负责的 token 行索引 t (0 ~ num_tokens - 1)
    long long t = blockIdx.x;
    // 当前线程负责的隐藏维度列索引 col (0 ~ hidden - 1)
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    // 越界保护：当 hidden 不是 blockDim.x 的整数倍时，多余线程直接退出
    if (col >= hidden) return;

    // 沿 top_k 维度累加该 token 在所有选中专家上的输出
    // 注意：slots 内部是连续按 [t, j, col] 排布的，因此这里用 (t * top_k + j) * hidden + col 寻址
    float sum = 0.f;
    for (int j = 0; j < top_k; ++j)
        sum += slots[(t * top_k + j) * hidden + col];

    // 将归约后的标量写入最终输出矩阵的对应位置 [t, col]
    y[t * hidden + col] = sum;
}

}  // namespace nano_moe