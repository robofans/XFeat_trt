#ifndef XFEAT_TRT_H
#define XFEAT_TRT_H

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <string>
#include <memory>
#include <vector>

/**
 * @brief TensorRT 推理配置
 */
struct TrtInferenceConfig {
    int max_batch_size;         // 最大批次大小
    int input_height;           // 输入图像高度
    int input_width;            // 输入图像宽度
    int min_input_height;       // 最小输入高度（用于动态形状）
    int min_input_width;        // 最小输入宽度（用于动态形状）
    int max_input_height;       // 最大输入高度（用于动态形状）
    int max_input_width;        // 最大输入宽度（用于动态形状）
    size_t max_workspace_size;  // 最大工作空间大小（字节）
    bool fp16_mode;             // 是否使用 FP16 精度
    bool int8_mode;             // 是否使用 INT8 精度
    std::string calibration_cache;  // INT8 校准缓存文件路径
    
    TrtInferenceConfig(int max_batch = 1,
                       int height = 480, int width = 736,
                       int min_h = 256, int min_w = 256,
                       int max_h = 1024, int max_w = 1024,
                       size_t workspace = 1ULL << 30,  // 1GB
                       bool fp16 = true,
                       bool int8 = false,
                       const std::string& cache = "")
        : max_batch_size(max_batch),
          input_height(height), input_width(width),
          min_input_height(min_h), min_input_width(min_w),
          max_input_height(max_h), max_input_width(max_w),
          max_workspace_size(workspace),
          fp16_mode(fp16), int8_mode(int8),
          calibration_cache(cache) {}
};

/**
 * @brief XFeat TensorRT 推理类
 * 
 * 负责：
 * 1. 从 ONNX 模型构建 TensorRT 引擎
 * 2. 序列化/反序列化引擎到文件
 * 3. 执行推理（前向传播）
 */
class XFeatTrt {
public:
    /**
     * @brief 构造函数
     * @param config TensorRT 推理配置
     */
    explicit XFeatTrt(const TrtInferenceConfig& config);
    
    /**
     * @brief 析构函数
     */
    ~XFeatTrt();
    
    /**
     * @brief 从 ONNX 模型构建 TensorRT 引擎
     * 
     * 解析 ONNX 文件，构建优化后的 TensorRT 引擎
     * 
     * @param onnx_path ONNX 模型文件路径
     * @return true 构建成功
     * @return false 构建失败
     */
    bool BuildEngineFromOnnx(const std::string& onnx_path);
    
    /**
     * @brief 从序列化文件加载 TensorRT 引擎
     * 
     * 直接加载预编译的引擎文件，跳过构建过程
     * 
     * @param engine_path 引擎文件路径（.trt 或 .plan）
     * @return true 加载成功
     * @return false 加载失败
     */
    bool LoadEngineFromFile(const std::string& engine_path);
    
    /**
     * @brief 保存 TensorRT 引擎到文件
     * 
     * 将构建好的引擎序列化保存，供后续直接加载
     * 
     * @param engine_path 输出引擎文件路径
     * @return true 保存成功
     * @return false 保存失败
     */
    bool SaveEngineToFile(const std::string& engine_path) const;
    
    /**
     * @brief 执行推理
     * 
     * 对输入图像执行 XFeat 前向传播，输出 M1, K1, H1
     * 
     * @param[in]  input_data  输入图像数据 (batch, 3, H, W)，已归一化到 [0, 1]
     * @param[out] m1_output   输出 M1 特征图 (batch, 64, H/8, W/8)
     * @param[out] k1_output   输出 K1 关键点 logits (batch, 65, H/8, W/8)
     * @param[out] h1_output   输出 H1 可靠度图 (batch, 1, H/8, W/8)
     * @param[in]  batch_size  实际批次大小（必须 <= max_batch_size）
     * @return true 推理成功
     * @return false 推理失败
     */
    bool Inference(const float* input_data,
                   float* m1_output,
                   float* k1_output,
                   float* h1_output,
                   int batch_size = 1);
    
    /**
     * @brief 获取输入尺寸
     * @return (高度, 宽度) 对
     */
    std::pair<int, int> GetInputSize() const {
        return {config_.input_height, config_.input_width};
    }
    
    /**
     * @brief 获取输出特征图尺寸
     * @return (高度/8, 宽度/8) 对
     */
    std::pair<int, int> GetFeatureSize() const {
        return {config_.input_height / 8, config_.input_width / 8};
    }
    
    /**
     * @brief 检查引擎是否已构建/加载
     * @return true 引擎就绪
     * @return false 引擎未就绪
     */
    bool IsEngineReady() const { return engine_ != nullptr && context_ != nullptr; }
    
    /**
     * @brief 获取最后错误信息
     * @return 错误描述字符串
     */
    const std::string& GetLastError() const { return last_error_; }
    
    /**
     * @brief 获取 TensorRT 版本信息
     * @return 版本字符串
     */
    static std::string GetTrtVersion();

private:
    TrtInferenceConfig config_;
    
    // TensorRT 核心对象
    nvinfer1::ICudaEngine* engine_;
    nvinfer1::IExecutionContext* context_;
    
    // CUDA 流
    cudaStream_t stream_;
    
    // 错误信息 (mutable允许在const函数中修改)
    mutable std::string last_error_;
    
    // 设备内存缓冲区（由 AllocateBuffers 分配）
    struct DeviceBuffers {
        float* input;       // 输入缓冲区
        float* m1_output;   // M1 输出缓冲区
        float* k1_output;   // K1 输出缓冲区
        float* h1_output;   // H1 输出缓冲区
    } buffers_;
    
    // 绑定索引缓存
    int input_binding_idx_;
    int m1_binding_idx_;
    int k1_binding_idx_;
    int h1_binding_idx_;
    
    /**
     * @brief 分配设备内存缓冲区
     * @return true 成功
     * @return false 失败
     */
    bool AllocateBuffers();
    
    /**
     * @brief 释放设备内存缓冲区
     */
    void FreeBuffers();
    
    /**
     * @brief 设置错误信息
     * @param error 错误描述
     */
    void SetError(const std::string& error) const { last_error_ = error; }
    
    // 禁止拷贝
    XFeatTrt(const XFeatTrt&) = delete;
    XFeatTrt& operator=(const XFeatTrt&) = delete;
};

#endif // XFEAT_TRT_H