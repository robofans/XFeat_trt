#include "cuda_utils.h"

// ============================================================
// Kernel 1: 对 A 的每一行，在 B 的所有行中找最大点积
//   Grid:  (N,)       — 每个 block 负责 A 的一行
//   Block: (BLOCK_T,) — 线程协作扫描 B 的所有行
//   Shared Memory: D floats 缓存当前 query 当前D=64维特征
// ============================================================

template<int BLOCK_T, int D>
__global__ void find_nn_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const int N,
    const int M,
    int*   __restrict__ best_idx,
    float* __restrict__ best_sim
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;

    // --- 1) 把 A[row, :] 加载到 shared memory ---
    __shared__ float query[D];
    for (int i = tid; i < D; i += blockDim.x) {
        query[i] = A[row * D + i];
    }
    __syncthreads();

    // --- 2) 每个线程扫描自己负责的 B 行，求局部最大 ---
    float local_best_sim = -1e20f;
    int   local_best_idx = -1;
    const float4* query4 = reinterpret_cast<const float4*>(query);
    for (int b_row = tid; b_row < M; b_row += BLOCK_T) {
        const float4* B_row4 = reinterpret_cast<const float4*>(B + b_row * D);
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < D / 4; ++d) {
            float4 q = query4[d];
            float4 b = B_row4[d];
            dot += q.x * b.x + q.y * b.y + q.z * b.z + q.w * b.w;
        }
        if (dot > local_best_sim) {
            local_best_sim = dot;
            local_best_idx = b_row;
        }
    }

    // --- 3) Warp 内 shuffle 归约 ---
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        float other_sim = __shfl_down_sync(0xffffffff, local_best_sim, offset);
        int   other_idx = __shfl_down_sync(0xffffffff, local_best_idx, offset);
        if (other_sim > local_best_sim) {
            local_best_sim = other_sim;
            local_best_idx = other_idx;
        }
    }

    // --- 4) 跨 warp 归约 ---
    __shared__ float warp_best_sim[BLOCK_T / 32];
    __shared__ int   warp_best_idx[BLOCK_T / 32];
    if (tid % warpSize == 0) {
        warp_best_sim[tid / warpSize] = local_best_sim;
        warp_best_idx[tid / warpSize] = local_best_idx;
    }
    __syncthreads();
    if (tid < BLOCK_T / 32) {
        local_best_sim = warp_best_sim[tid];
        local_best_idx = warp_best_idx[tid];
        #pragma unroll
        for (int offset = (BLOCK_T / 32) / 2; offset > 0; offset /= 2) {
            float other_sim = __shfl_down_sync(0xf, local_best_sim, offset);
            int   other_idx = __shfl_down_sync(0xf, local_best_idx, offset);
            if (other_sim > local_best_sim) {
                local_best_sim = other_sim;
                local_best_idx = other_idx;
            }
        }
        if (tid == 0) {
            best_idx[row] = local_best_idx;
            if (best_sim != nullptr) best_sim[row] = local_best_sim;
        }
    }
}

// 包装函数: 在GPU上执行最近邻搜索
void LaunchFindNNKernel(
    const float* d_A, const float* d_B,
    int N, int M,
    int* d_best_idx, float* d_best_sim,
    cudaStream_t stream
) {
    const int BLOCK_T = 128;
    const int D = 64;
    dim3 grid(N);
    dim3 block(BLOCK_T);
    
    find_nn_kernel<BLOCK_T, D><<<grid, block, 0, stream>>>(
        d_A, d_B, N, M, d_best_idx, d_best_sim
    );
}
