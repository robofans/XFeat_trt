#include "post_processing.h"
#include "cuda_utils.h"
#include <algorithm>
#include <vector>

// =============================================================================
// XFeatOutput 析构函数
// =============================================================================

XFeatOutput::~XFeatOutput() {
    if (keypoints) delete[] keypoints;
    if (scores) delete[] scores;
    if (descriptors) delete[] descriptors;
    if (d_keypoints_int) cudaFree(d_keypoints_int);
    if (d_keypoints_float) cudaFree(d_keypoints_float);
    if (d_scores) cudaFree(d_scores);
    if (d_descriptors) cudaFree(d_descriptors);
}

// =============================================================================
// PostProcessor 构造函数和析构函数
// =============================================================================

PostProcessor::PostProcessor(const PostProcessConfig& config)
    : config_(config), d_temp_softmax_(nullptr), d_keypoint_count_(nullptr),
      d_heatmap_(nullptr), d_k1h_scores_(nullptr), d_m1_normalized_(nullptr),
      max_keypoints_(config.top_k * 2) {

    // 创建 cuDNN handle
    CUDNN_CHECK(cudnnCreate(&cudnn_handle_));

    // 创建 CUDA 流
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUDNN_CHECK(cudnnSetStream(cudnn_handle_, stream_));

    // 创建 tensor 描述符
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc_));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc_));

    // 设置输入描述符 (B, 65, H/8, W/8) - K1 有 65 个通道
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        input_desc_,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        config_.batch_size,
        65,  // K1 有 65 个通道（64 有效 + 1 背景）
        config_.feature_h,
        config_.feature_w
    ));

    // 设置输出描述符：softmax 后的 65 通道
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        output_desc_,
        CUDNN_TENSOR_NCHW,
        CUDNN_DATA_FLOAT,
        config_.batch_size,
        65,
        config_.feature_h,
        config_.feature_w
    ));

    // 分配临时 softmax 输出缓冲区（65 通道）
    size_t temp_size = config_.batch_size * 65 * config_.feature_h * config_.feature_w * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_temp_softmax_, temp_size));

    // 分配关键点计数器
    CUDA_CHECK(cudaMalloc(&d_keypoint_count_, sizeof(int)));

    // 预分配可复用的热力图缓冲区
    int out_h = config_.feature_h * 8;
    int out_w = config_.feature_w * 8;
    size_t heatmap_size = out_h * out_w * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_heatmap_, heatmap_size));

    // 预分配 K1h 分数临时缓冲区
    CUDA_CHECK(cudaMalloc(&d_k1h_scores_, max_keypoints_ * sizeof(float)));

    // 预分配 M1 归一化缓冲区
    size_t m1_size = 64 * config_.feature_h * config_.feature_w * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_m1_normalized_, m1_size));
}

PostProcessor::~PostProcessor() {
    if (d_temp_softmax_) cudaFree(d_temp_softmax_);
    if (d_keypoint_count_) cudaFree(d_keypoint_count_);
    if (d_heatmap_) cudaFree(d_heatmap_);
    if (d_k1h_scores_) cudaFree(d_k1h_scores_);
    if (d_m1_normalized_) cudaFree(d_m1_normalized_);

    cudnnDestroyTensorDescriptor(input_desc_);
    cudnnDestroyTensorDescriptor(output_desc_);
    cudaStreamDestroy(stream_);
    cudnnDestroy(cudnn_handle_);
}

// =============================================================================
// Kernel: Depth-to-Space
// 将 (B, 64, H/8, W/8) 转换为 (B, 1, H, W)
// =============================================================================

__global__ void DepthToSpaceKernel(
    const float* __restrict__ src,  // (B, 64, H/8, W/8)
    float* __restrict__ dst,        // (B, 1, H, W)
    int feat_h,                     // H/8
    int feat_w                      // W/8
) {
    // 每个线程处理输出图像的一个像素
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;  // 输出 x (0 to W-1)
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;  // 输出 y (0 to H-1)
    
    int out_h = feat_h * 8;
    int out_w = feat_w * 8;
    
    if (out_x >= out_w || out_y >= out_h) return;
    
    // 计算对应的特征图位置
    int feat_y = out_y / 8;  // 特征图的 y 坐标
    int feat_x = out_x / 8;  // 特征图的 x 坐标
    
    // 计算在 8x8 块内的位置
    int sub_y = out_y % 8;
    int sub_x = out_x % 8;
    
    // 计算对应的通道索引 (8x8=64 通道)
    int channel = sub_y * 8 + sub_x;
    
    // 源数据索引: NCHW (B=0, C=channel, H=feat_y, W=feat_x)
    int src_idx = channel * (feat_h * feat_w) + feat_y * feat_w + feat_x;
    
    // 目标数据索引: (B=0, C=0, H=out_y, W=out_x)
    int dst_idx = out_y * out_w + out_x;

    dst[dst_idx] = src[src_idx];
}

// =============================================================================
// GetKeypointHeatmap
// =============================================================================

void PostProcessor::GetKeypointHeatmap(const float* k1_input, float* heatmap) {
    float alpha = 1.0f;
    float beta = 0.0f;
    
    // 步骤 1: 对 K1 的 65 通道执行 softmax
    CUDNN_CHECK(cudnnSoftmaxForward(
        cudnn_handle_,
        CUDNN_SOFTMAX_ACCURATE,
        CUDNN_SOFTMAX_MODE_CHANNEL,
        &alpha,
        input_desc_,
        k1_input,
        &beta,
        output_desc_,
        d_temp_softmax_
    ));

    // 步骤 2: Depth-to-space: (B, 64, H/8, W/8) -> (B, 1, H, W)
    int out_h = config_.feature_h * 8;
    int out_w = config_.feature_w * 8;
    
    dim3 block_dim(16, 16);      // 每个 block 处理 16x16 像素
    dim3 grid_dim(
        (out_w + block_dim.x - 1) / block_dim.x,
        (out_h + block_dim.y - 1) / block_dim.y
    );
    
    DepthToSpaceKernel<<<grid_dim, block_dim, 0, stream_>>>(
        d_temp_softmax_,
        heatmap,
        config_.feature_h,
        config_.feature_w
    );
}

// =============================================================================
// Kernel: NMS 提取关键点
// =============================================================================

__global__ void NMSKernel(
    const float* __restrict__ heatmap,  // (H, W) 热力图
    int feat_h,                         // H
    int feat_w,                         // W
    float threshold,
    int search_h,
    int search_w,
    int max_keypoints,
    int* d_keypoint_count,              // 输出：关键点数量
    int* d_keypoints,                   // 输出：(max_kpts, 2) [row, col]
    float* d_scores                     // 输出：(max_kpts,) 分数
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;  // row 坐标（高度方向）
    int col = blockIdx.y * blockDim.y + threadIdx.y;  // col 坐标（宽度方向）

    if (row >= feat_h || col >= feat_w) return;

    int idx = row * feat_w + col;
    float cur_val = heatmap[idx];
    
    // 快速过滤：值太小直接跳过
    if (cur_val <= threshold) return;
    
    // 在窗口内查找最大值
    bool is_max = true;
    int pad_h = search_h / 2;
    int pad_w = search_w / 2;
    
    for (int dy = -pad_h; dy <= pad_h && is_max; ++dy) {
        for (int dx = -pad_w; dx <= pad_w; ++dx) {
            int nr = row + dy;
            int nc = col + dx;
            
            // 边界检查
            if (nr >= 0 && nr < feat_h && nc >= 0 && nc < feat_w) {
                int search_idx = nr * feat_w + nc;
                // 如果有更大的值，或者值相等但索引更小（保证唯一性）
                if (heatmap[search_idx] > cur_val ||
                    (heatmap[search_idx] == cur_val && search_idx < idx)) {
                    is_max = false;
                    break;
                }
            }
        }
    }
    
    // 如果是局部最大值，保存坐标和分数
    if (is_max) {
        int count = atomicAdd(d_keypoint_count, 1);
        
        if (count < max_keypoints) {
            d_keypoints[count * 2 + 0] = row;
            d_keypoints[count * 2 + 1] = col;
            d_scores[count] = cur_val;
        }
    }
}

// =============================================================================
// Kernel: 计算最终分数（K1h * H1）
// =============================================================================

__global__ void ComputeScoreKernel(
    const float* h1_input,          // 可靠度图 (feat_h, feat_w)，按行优先存储
    int feat_h,                     // H/8
    int feat_w,                     // W/8
    int full_h,                     // 完整分辨率高度 H
    int full_w,                     // 完整分辨率宽度 W
    int num_keypoints,              // 关键点数量
    const int* d_keypoints,         // 输入: (N, 2) [row, col]
    const float* d_k1h_scores,      // 输入: K1h heatmap 的分数 (N,)
    float* d_scores_out             // 输出: 最终得分 (N,)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keypoints) return;
    
    // 获取关键点坐标（全分辨率 H×W）
    int kpt_row = d_keypoints[idx * 2 + 0];  // 行（高度）
    int kpt_col = d_keypoints[idx * 2 + 1];  // 列（宽度）
    float k1h_score = d_k1h_scores[idx];
    
    // 模拟 Python grid_sample 的坐标映射
    // 1. 归一化到 [-1, 1]，使用完整分辨率作为参考
    float norm_row = 2.0f * (static_cast<float>(kpt_row) / (full_h - 1)) - 1.0f;
    float norm_col = 2.0f * (static_cast<float>(kpt_col) / (full_w - 1)) - 1.0f;
    
    // 2. 从归一化坐标映射到 H1 的像素坐标
    // grid_sample (align_corners=False) 使用: pixel = ((norm + 1) * size - 1) / 2
    float h1_row = ((norm_row + 1.0f) * feat_h - 1.0f) / 2.0f;
    float h1_col = ((norm_col + 1.0f) * feat_w - 1.0f) / 2.0f;
    
    // 双线性插值：计算四个角的坐标
    int row0 = static_cast<int>(floorf(h1_row));
    int col0 = static_cast<int>(floorf(h1_col));
    int row1 = row0 + 1;
    int col1 = col0 + 1;
    
    // PyTorch grid_sample 默认 padding_mode='zeros'
    // 边界外的点使用 0 填充
    auto GetValue = [&](int r, int c) -> float {
        if (r >= 0 && r < feat_h && c >= 0 && c < feat_w) {
            return h1_input[r * feat_w + c];
        }
        return 0.0f;
    };
    
    // 获取四个角的 H1 值
    float v00 = GetValue(row0, col0);
    float v10 = GetValue(row1, col0);
    float v01 = GetValue(row0, col1);
    float v11 = GetValue(row1, col1);
    
    // 插值权重
    float drow = h1_row - static_cast<float>(row0);
    float dcol = h1_col - static_cast<float>(col0);
    
    // 双线性插值公式
    float h1_interp = (1.0f - drow) * (1.0f - dcol) * v00 +
                      drow * (1.0f - dcol) * v10 +
                      (1.0f - drow) * dcol * v01 +
                      drow * dcol * v11;
    
    // 最终分数 = K1h 分数 * H1 插值分数
    d_scores_out[idx] = k1h_score * h1_interp;
}

// =============================================================================
// NMS
// =============================================================================

void PostProcessor::NMS(const float* heatmap,
                        const float* h1_input,
                        int* d_keypoints,
                        float* d_scores,
                        int* num_keypoints,
                        int max_keypoints,
                        int kernel_size) {
    int out_h = config_.feature_h * 8;
    int out_w = config_.feature_w * 8;

    // 使用预分配的临时缓冲区
    float* d_k1h_scores = d_k1h_scores_;
    
    // 重置关键点计数器
    CUDA_CHECK(cudaMemsetAsync(d_keypoint_count_, 0, sizeof(int), stream_));
    
    // 启动 NMS kernel
    dim3 block_dim(16, 16);
    dim3 grid_dim(
        (out_h + block_dim.x - 1) / block_dim.x,  // row 方向
        (out_w + block_dim.y - 1) / block_dim.y   // col 方向
    );
    
    NMSKernel<<<grid_dim, block_dim, 0, stream_>>>(
        heatmap,
        out_h,
        out_w,
        config_.detection_threshold,
        kernel_size,
        kernel_size,
        max_keypoints,
        d_keypoint_count_,
        d_keypoints,
        d_k1h_scores
    );
    
    // 同步并获取关键点数量
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaMemcpy(num_keypoints, d_keypoint_count_, sizeof(int), cudaMemcpyDeviceToHost));
    
    // 计算最终分数（K1h * H1）
    int detected_keypoints = *num_keypoints;
    if (detected_keypoints > max_keypoints) {
        detected_keypoints = max_keypoints;
    }
    
    if (detected_keypoints > 0) {
        dim3 score_block_dim(128);
        dim3 score_grid_dim((detected_keypoints + 127) / 128);
        
        // H1 形状是 (1, feat_h, feat_w)
        const float* h1_data = h1_input;
        
        ComputeScoreKernel<<<score_grid_dim, score_block_dim, 0, stream_>>>(
            h1_data,
            config_.feature_h,
            config_.feature_w,
            out_h,
            out_w,
            detected_keypoints,
            d_keypoints,
            d_k1h_scores,
            d_scores
        );
    }
}

// =============================================================================
// SelectTopK
// =============================================================================

void PostProcessor::SelectTopK(int* d_keypoints,
                               float* d_scores,
                               int* num_keypoints,
                               int top_k) {
    int total_keypoints = *num_keypoints;

    if (total_keypoints <= top_k) {
        return;
    }

    // 拷贝 scores 和 keypoints 到 host，在 CPU 上做 argsort
    // 避免 Thrust device_vector::operator[] 逐元素 D2H 的巨大开销
    std::vector<float> host_scores(total_keypoints);
    std::vector<int> host_kpts(total_keypoints * 2);

    cudaMemcpy(host_scores.data(), d_scores, total_keypoints * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_kpts.data(), d_keypoints, total_keypoints * 2 * sizeof(int), cudaMemcpyDeviceToHost);

    // CPU 上构建索引并按分数降序排序
    std::vector<int> indices(total_keypoints);
    for (int i = 0; i < total_keypoints; i++) indices[i] = i;

    std::sort(indices.begin(), indices.end(),
              [&host_scores](int a, int b) { return host_scores[a] > host_scores[b]; });

    // 重排前 top_k 个 keypoints 和 scores 到临时 buffer
    std::vector<int> sorted_kpts(top_k * 2);
    std::vector<float> sorted_scores(top_k);
    for (int i = 0; i < top_k; i++) {
        int src = indices[i];
        sorted_kpts[i * 2 + 0] = host_kpts[src * 2 + 0];
        sorted_kpts[i * 2 + 1] = host_kpts[src * 2 + 1];
        sorted_scores[i] = host_scores[src];
    }

    // 写回 GPU
    cudaMemcpy(d_keypoints, sorted_kpts.data(), top_k * 2 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scores, sorted_scores.data(), top_k * sizeof(float), cudaMemcpyHostToDevice);

    *num_keypoints = top_k;
}

// =============================================================================
// 描述子插值相关 Kernel
// =============================================================================

/**
 * @brief 双三次插值的权重函数（Keys cubic convolution, a=-0.75）
 * 与 PyTorch grid_sample 的 bicubic 模式一致
 * 参考：https://en.wikipedia.org/wiki/Bicubic_interpolation
 */
__device__ inline float CubicWeight(float x) {
    x = fabsf(x);
    const float a = -0.75f;
    
    if (x <= 1.0f) {
        return (a + 2.0f) * x * x * x - (a + 3.0f) * x * x + 1.0f;
    } else if (x < 2.0f) {
        return a * x * x * x - 5.0f * a * x * x + 8.0f * a * x - 4.0f * a;
    }
    return 0.0f;
}

/**
 * @brief 双三次插值提取描述子
 */
__global__ void BicubicInterpolateKernel(
    const float* m1_input,
    const int* keypoints,
    float* descriptors,
    int num_keypoints,
    int feat_h,
    int feat_w,
    int orig_h,
    int orig_w,
    int channels
) {
    int kpt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kpt_idx >= num_keypoints) return;
    
    // 获取关键点坐标 (row, col)
    int row = keypoints[kpt_idx * 2];
    int col = keypoints[kpt_idx * 2 + 1];
    
    // PyTorch grid_sample 期望坐标格式为 (x, y)，其中 x=col, y=row
    // 坐标归一化到 [-1, 1]
    float norm_x = 2.0f * (col / (float)(orig_w - 1)) - 1.0f;
    float norm_y = 2.0f * (row / (float)(orig_h - 1)) - 1.0f;
    
    // 转换到特征图坐标
    // 使用与 PyTorch grid_sample 相同的坐标映射公式 (align_corners=False)
    float feat_x = ((norm_x + 1.0f) * feat_w - 1.0f) / 2.0f;
    float feat_y = ((norm_y + 1.0f) * feat_h - 1.0f) / 2.0f;
    
    // 获取整数坐标
    int x0 = floorf(feat_x);
    int y0 = floorf(feat_y);
    
    // 计算插值权重的偏移
    float tx = feat_x - x0;
    float ty = feat_y - y0;
    
    // 对每个通道进行双三次插值
    for (int c = 0; c < channels; c++) {
        float sum = 0.0f;
        
        // 4x4 双三次插值
        for (int dy = -1; dy <= 2; dy++) {
            for (int dx = -1; dx <= 2; dx++) {
                int x = x0 + dx;
                int y = y0 + dy;
                
                // 边界处理：使用零填充
                float value = 0.0f;
                if (x >= 0 && x < feat_w && y >= 0 && y < feat_h) {
                    // M1 布局: (B, C, H, W)，假设 batch_size=1
                    int idx = c * feat_h * feat_w + y * feat_w + x;
                    value = m1_input[idx];
                }
                
                // 计算权重
                float wx = CubicWeight(tx - dx);
                float wy = CubicWeight(ty - dy);
                sum += value * wx * wy;
            }
        }
        
        // 存储结果
        descriptors[kpt_idx * channels + c] = sum;
    }
}

/**
 * @brief L2 归一化 kernel - 用于描述子
 */
__global__ void L2NormalizeKernel(
    float* descriptors,
    int num_keypoints,
    int channels
) {
    int kpt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kpt_idx >= num_keypoints) return;
    
    // 计算 L2 范数
    float norm = 0.0f;
    for (int c = 0; c < channels; c++) {
        float val = descriptors[kpt_idx * channels + c];
        norm += val * val;
    }
    norm = sqrtf(norm + 1e-8f);  // 添加小常数避免除零
    
    // 归一化
    for (int c = 0; c < channels; c++) {
        descriptors[kpt_idx * channels + c] /= norm;
    }
}

/**
 * @brief M1 特征图 L2 归一化 kernel - 沿通道维度 (dim=1)
 * M1 布局: (B, C, H, W)，假设 batch_size=1
 */
__global__ void M1NormalizeKernel(
    float* m1_data,
    int feat_h,
    int feat_w,
    int channels
) {
    // 每个线程处理特征图的一个空间位置 (h, w)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = feat_h * feat_w;
    
    if (idx >= total_pixels) return;
    
    int h = idx / feat_w;
    int w = idx % feat_w;
    
    // 计算该空间位置的 L2 范数 (沿通道维度)
    float norm = 0.0f;
    for (int c = 0; c < channels; c++) {
        int m1_idx = c * feat_h * feat_w + h * feat_w + w;
        float val = m1_data[m1_idx];
        norm += val * val;
    }
    norm = sqrtf(norm + 1e-8f);  // 添加小常数避免除零
    
    // 归一化该空间位置的所有通道
    for (int c = 0; c < channels; c++) {
        int m1_idx = c * feat_h * feat_w + h * feat_w + w;
        m1_data[m1_idx] /= norm;
    }
}

// =============================================================================
// InterpolateDescriptors
// =============================================================================

void PostProcessor::InterpolateDescriptors(const float* m1_input,
                                           const int* d_keypoints,
                                           int num_keypoints,
                                           float* d_descriptors,
                                           int orig_h,
                                           int orig_w) {
    if (num_keypoints == 0) return;

    const int channels = 64;

    // 使用预分配的 M1 归一化缓冲区
    float* d_m1_normalized = d_m1_normalized_;
    size_t m1_size = channels * config_.feature_h * config_.feature_w * sizeof(float);
    
    // 复制 M1 到临时缓冲区
    CUDA_CHECK(cudaMemcpyAsync(d_m1_normalized, m1_input, m1_size,
                               cudaMemcpyDeviceToDevice, stream_));
    
    // 1. 对 M1 进行通道维度的 L2 归一化 (与 Python F.normalize(M1, dim=1) 等价)
    int total_pixels = config_.feature_h * config_.feature_w;
    int norm_threads = 256;
    int norm_blocks = (total_pixels + norm_threads - 1) / norm_threads;
    
    M1NormalizeKernel<<<norm_blocks, norm_threads, 0, stream_>>>(
        d_m1_normalized,
        config_.feature_h,
        config_.feature_w,
        channels
    );
    CUDA_CHECK(cudaGetLastError());
    
    // 2. 执行双三次插值
    int threads = 256;
    int blocks = (num_keypoints + threads - 1) / threads;
    
    BicubicInterpolateKernel<<<blocks, threads, 0, stream_>>>(
        d_m1_normalized,  // 使用归一化后的 M1
        d_keypoints,
        d_descriptors,
        num_keypoints,
        config_.feature_h,
        config_.feature_w,
        orig_h,
        orig_w,
        channels
    );
    CUDA_CHECK(cudaGetLastError());
    
    // 3. 对提取的描述子执行 L2 归一化 (与 Python F.normalize(feats, dim=-1) 等价)
    L2NormalizeKernel<<<blocks, threads, 0, stream_>>>(
        d_descriptors,
        num_keypoints,
        channels
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// =============================================================================
// CorrectKeypointScale
// =============================================================================

__global__ void CorrectKeypointScaleKernel(
    const int* d_keypoints_int,
    int num_keypoints,
    float rw1,
    float rh1,
    float* d_keypoints_float
) {
    int kpt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kpt_idx >= num_keypoints) return;
    int row = d_keypoints_int[kpt_idx * 2];
    int col = d_keypoints_int[kpt_idx * 2 + 1];
    d_keypoints_float[kpt_idx * 2 + 0] = row * rh1;
    d_keypoints_float[kpt_idx * 2 + 1] = col * rw1;
}

void PostProcessor::CorrectKeypointScale(const int* d_keypoints_int,
                                         int num_keypoints,
                                         float* d_keypoints_float) {
    if (num_keypoints == 0) return;
    
    int threads = 256;
    int blocks = (num_keypoints + threads - 1) / threads;
    
    CorrectKeypointScaleKernel<<<blocks, threads, 0, stream_>>>(
        d_keypoints_int,
        num_keypoints,
        config_.rw1,
        config_.rh1,
        d_keypoints_float
    );
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// =============================================================================
// PrepareOutputBuffers - 预分配 output 的 GPU 缓冲区
// =============================================================================

void PostProcessor::PrepareOutputBuffers(XFeatOutput& output) {
    int max_kpts = config_.top_k * 2;

    // 释放旧的（如果有）
    if (output.d_keypoints_int) { cudaFree(output.d_keypoints_int); }
    if (output.d_scores) { cudaFree(output.d_scores); }
    if (output.d_descriptors) { cudaFree(output.d_descriptors); }
    if (output.d_keypoints_float) { cudaFree(output.d_keypoints_float); }
    if (output.keypoints) { delete[] output.keypoints; }
    if (output.scores) { delete[] output.scores; }
    if (output.descriptors) { delete[] output.descriptors; }

    CUDA_CHECK(cudaMalloc((void**)&output.d_keypoints_int, max_kpts * 2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&output.d_scores, max_kpts * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&output.d_descriptors, max_kpts * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&output.d_keypoints_float, max_kpts * 2 * sizeof(float)));

    output.keypoints = new float[max_kpts * 2];
    output.scores = new float[max_kpts];
    output.descriptors = new float[max_kpts * 64];
}

// =============================================================================
// PostProcessorTrt - 完整的端到端后处理流程
// =============================================================================

void PostProcessor::PostProcessorTrt(const float* m1_input,
                                     const float* k1_input,
                                     const float* h1_input,
                                     XFeatOutput& output) {
    // 1. 获取 K1 heatmap (softmax + depth-to-space) — 使用预分配的 heatmap
    GetKeypointHeatmap(k1_input, d_heatmap_);

    // 2. 如果 output 缓冲区未分配，首次分配；否则复用
    int need_kpts = config_.top_k * 2;
    bool need_alloc = (!output.d_keypoints_int || !output.d_scores ||
                       !output.d_descriptors || !output.d_keypoints_float);

    if (need_alloc) {
        CUDA_CHECK(cudaMalloc((void**)&output.d_keypoints_int, need_kpts * 2 * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&output.d_scores, need_kpts * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&output.d_descriptors, need_kpts * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&output.d_keypoints_float, need_kpts * 2 * sizeof(float)));
    }

    // 3. NMS 提取关键点
    int num_keypoints = 0;
    NMS(d_heatmap_, h1_input, output.d_keypoints_int, output.d_scores,
        &num_keypoints, need_kpts, 5);

    // 4. Top-K 选择
    if (num_keypoints > config_.top_k) {
        SelectTopK(output.d_keypoints_int, output.d_scores, &num_keypoints, config_.top_k);
    }

    output.num_keypoints = num_keypoints;

    // 5. 插值提取描述子
    InterpolateDescriptors(m1_input, output.d_keypoints_int, num_keypoints,
                          output.d_descriptors, config_.orig_h, config_.orig_w);

    // 6. 修正关键点尺度
    CorrectKeypointScale(output.d_keypoints_int, num_keypoints, output.d_keypoints_float);

    // 7. 复制结果到 CPU
    if (!output.keypoints) output.keypoints = new float[num_keypoints * 2];
    if (!output.scores) output.scores = new float[num_keypoints];
    if (!output.descriptors) output.descriptors = new float[num_keypoints * 64];

    CUDA_CHECK(cudaMemcpy(output.keypoints, output.d_keypoints_float,
                         num_keypoints * 2 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(output.scores, output.d_scores,
                         num_keypoints * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(output.descriptors, output.d_descriptors,
                         num_keypoints * 64 * sizeof(float), cudaMemcpyDeviceToHost));
}

