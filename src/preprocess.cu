#include "preprocess.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>

namespace xfeat {

// ================== PreprocessConfig 实现 ==================
PreprocessConfig::PreprocessConfig(int h, int w, int d)
    : input_h(h), input_w(w), dim(d) {
    // 计算目标尺寸 & 起始位置
    target_h = (h / 32) * 32;
    target_w = (w / 32) * 32;
    begin_h = (h - target_h) / 2;
    begin_w = (w - target_w) / 2;
}

/**
 * @brief CUDA 搬运核函数
 * 灰度转换公式:
 */
__global__ void preprocessKernel(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int input_h, int input_w,
    int dim,
    int target_h, int target_w,
    int begin_h, int begin_w
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // 行索引 (高度方向)
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // 列索引 (宽度方向)
    
    if (x >= target_h || y >= target_w) return;

    int target_idx = x * target_w + y;  // 行索引 × 宽度 + 列索引

    // 从源图像拷贝对应像素
    int input_idx = ((x + begin_h) * input_w + (y + begin_w)) * dim;
    int sum_pix = 0;
    for (int c = 0; c < dim; ++c) {
        sum_pix += src[input_idx + c];
    }
    // 平均值转换为灰度
    dst[target_idx] = sum_pix / static_cast<float>(dim) / 255.0f;
}

// ================== CUDA 函数接口 ==================
void PreprocessCUDA(
    const uint8_t* src,
    float* dst,
    int input_h,  int input_w,
    int dim, 
    int target_h, int target_w,
    int begin_h,  int begin_w,
    cudaStream_t stream
) {
    // 配置线程块和网格
    dim3 block(32, 32);
    dim3 grid(
        (target_h + block.x - 1) / block.x,
        (target_w + block.y - 1) / block.y
    );
    
    // 启动核函数
    preprocessKernel<<<grid, block, 0, stream>>>(
        src, dst, input_h, input_w, dim, target_h, target_w, begin_h, begin_w
    );
    
    // 检查错误
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(err));
    }
}

// ================== ImagePreprocessor 实现 ==================

ImagePreprocessor::ImagePreprocessor(int input_h, int input_w, int dim)
    : config_(input_h, input_w, dim), d_input_(nullptr) {
    // 创建 CUDA 流 & 分配输入输出缓冲区
    cudaStreamCreate(&stream_);
    size_t input_size = config_.input_h * config_.input_w * dim * sizeof(uint8_t);
    cudaMalloc(&d_input_, input_size);
    size_t output_size = config_.target_h * config_.target_w * sizeof(float);
    cudaMalloc(&d_output_, output_size);
}

ImagePreprocessor::~ImagePreprocessor() {
    if (d_input_) {
        cudaFree(d_input_);
    }
    if (d_output_) {
        cudaFree(d_output_);
    }
    cudaStreamDestroy(stream_);
}

bool ImagePreprocessor::preprocess(const std::string& image_path) {
    // 使用 OpenCV 加载图像
    cv::Mat image = cv::imread(image_path, cv::IMREAD_UNCHANGED);
    
    if (image.empty()) {
        fprintf(stderr, "Failed to load image: %s\n", image_path.c_str());
        return false;
    }
    
    return preprocess(image);
}

bool ImagePreprocessor::preprocess(const cv::Mat& image) {
    // 检查图像尺寸
    if (image.rows != config_.input_h || image.cols != config_.input_w) {
        fprintf(stderr, "Image size mismatch: expected %dx%d, got %dx%d\n",
                config_.input_w, config_.input_h, image.cols, image.rows);
        return false;
    }
    
    // 确保图像是连续的
    cv::Mat continuous_image = image.isContinuous() ? image : image.clone();
    
    // 上传图像到 GPU
    size_t image_size;
    if (continuous_image.channels() == 1) {         // 灰度图
        image_size = config_.input_h * config_.input_w * sizeof(uint8_t);
    } else if (continuous_image.channels() == 3) {  // RGB 图
        image_size = config_.input_h * config_.input_w * 3 * sizeof(uint8_t);
    } else {
        fprintf(stderr, "Unsupported image channels: %d\n", continuous_image.channels());
        return false;
    }
    
    cudaMemcpyAsync(d_input_, continuous_image.data, image_size, cudaMemcpyHostToDevice, stream_);
    
    // 调用 CUDA 核函数进行预处理
    PreprocessCUDA(
        d_input_, d_output_,
        config_.input_h, config_.input_w,
        config_.dim, 
        config_.target_h, config_.target_w,
        config_.begin_h, config_.begin_w,
        stream_
    );
    // 等待完成
    cudaStreamSynchronize(stream_);
    
    return true;
}

} // namespace xfeat