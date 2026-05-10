#pragma once

#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

namespace xfeat {

/**
 * @brief 图像预处理配置
 */
struct PreprocessConfig {
    int input_h;          // 输入图像高度
    int input_w;          // 输入图像宽度
    int dim;              // 图像通道数  
    int target_h;         // 目标图像高度
    int target_w;         // 目标图像宽度
    int begin_h;          // 图像起始位置（垂直方向）
    int begin_w;          // 图像起始位置（水平方向）

    PreprocessConfig(int h, int w, int d = 1);
};

/**
 * @brief 图像预处理类（封装 OpenCV 加载 + CUDA 处理）
 */
class ImagePreprocessor {
public:
    ImagePreprocessor(int input_h, int input_w, int dim = 1);
    ~ImagePreprocessor();
    bool preprocess(const std::string& image_path);
    bool preprocess(const cv::Mat& image);
    const PreprocessConfig& getConfig() const { return config_; }
    float* getOutput() const { return d_output_; }
    
private:
    PreprocessConfig config_;
    uint8_t* d_input_;              // GPU 输入缓冲区
    float*   d_output_;             // CPU 输出缓冲区
    cudaStream_t stream_;
};

} // namespace xfeat

