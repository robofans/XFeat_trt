#ifndef XFEAT_POST_PROCESSING_H
#define XFEAT_POST_PROCESSING_H

#include <cuda_runtime.h>
#include <cudnn.h>

/**
 * @brief XFeat 后处理配置参数
 */
struct PostProcessConfig {
    int batch_size;         // 批次大小
    int feature_h;          // 特征图高度 (H/8)
    int feature_w;          // 特征图宽度 (W/8)
    int orig_h;             // 原始图像高度（预处理后）
    int orig_w;             // 原始图像宽度（预处理后）
    int top_k;              // 保留的关键点数量
    float detection_threshold;  // 检测阈值
    float softmax_temp;     // Softmax 温度参数
    float rw1;              // 宽度缩放因子
    float rh1;              // 高度缩放因子
    
    /**
     * @brief 构造函数
     * @param batch 批次大小
     * @param feat_h 特征图高度
     * @param feat_w 特征图宽度
     * @param orig_h 原始图像高度
     * @param orig_w 原始图像宽度
     * @param k 保留的关键点数量
     * @param thresh 检测阈值
     * @param temp Softmax 温度
     * @param rw 宽度缩放因子
     * @param rh 高度缩放因子
     */
    PostProcessConfig(int batch = 1, int feat_h = 60, int feat_w = 80,
                      int orig_h = 480, int orig_w = 736,
                      int k = 4096, float thresh = 0.05f, float temp = 1.0f,
                      float rw = 1.0f, float rh = 1.0f)
        : batch_size(batch), feature_h(feat_h), feature_w(feat_w),
          orig_h(orig_h), orig_w(orig_w),
          top_k(k), detection_threshold(thresh), softmax_temp(temp),
          rw1(rw), rh1(rh) {}
};

/**
 * @brief XFeat 后处理输出结果
 * 
 * 管理 GPU 和 CPU 内存，自动释放资源
 */
struct XFeatOutput {
    // CPU 内存（由 PostProcessorTrt 分配）
    float* keypoints;       // (N, 2) - 缩放后的关键点坐标 (row, col)
    float* scores;          // (N,) - 关键点分数
    float* descriptors;     // (N, 64) - 描述子
    int num_keypoints;      // 有效关键点数量
    
    // GPU 内存（由 PostProcessorTrt 分配，需手动释放）
    int* d_keypoints_int;       // GPU 上的整数坐标 (row, col)
    float* d_keypoints_float;   // GPU 上的浮点坐标 (row, col)
    float* d_scores;            // GPU 上的分数
    float* d_descriptors;       // GPU 上的描述子
    
    XFeatOutput() 
        : keypoints(nullptr), scores(nullptr), descriptors(nullptr),
          num_keypoints(0), d_keypoints_int(nullptr),
          d_keypoints_float(nullptr), d_scores(nullptr),
          d_descriptors(nullptr) {}
    
    ~XFeatOutput();
    
    // 禁止拷贝
    XFeatOutput(const XFeatOutput&) = delete;
    XFeatOutput& operator=(const XFeatOutput&) = delete;
};

/**
 * @brief XFeat 后处理类
 * 
 * 提供完整的后处理流程：heatmap生成 -> NMS -> Top-K -> 描述子插值 -> 坐标缩放
 */
class PostProcessor {
public:
    /**
     * @brief 构造函数
     * @param config 后处理配置参数
     */
    explicit PostProcessor(const PostProcessConfig& config);
    
    /**
     * @brief 析构函数
     */
    ~PostProcessor();
    
    /**
     * @brief 获取配置参数
     * @return 配置参数的常量引用
     */
    const PostProcessConfig& GetConfig() const { return config_; }
    
    /**
     * @brief 生成关键点热力图
     * 
     * 对 K1 执行 softmax 后，将 64 通道通过 depth-to-space 转换为高分辨率热力图
     * 
     * @param[in]  k1_input  输入 K1 (batch, 65, H/8, W/8)
     * @param[out] heatmap   输出热力图 (batch, 1, H, W)
     */
    void GetKeypointHeatmap(const float* k1_input, float* heatmap);
    
    /**
     * @brief 非极大值抑制 (NMS) 提取关键点
     * 
     * 在热力图上执行 NMS，并结合 H1 可靠度图计算最终分数
     * 
     * @param[in]  heatmap        输入热力图
     * @param[in]  h1_input       输入 H1 可靠度图 (batch, 1, H/8, W/8)
     * @param[out] d_keypoints    输出关键点坐标 (max_keypoints, 2)，格式为 (row, col)
     * @param[out] d_scores       输出关键点分数 (max_keypoints,)
     * @param[out] num_keypoints  输出检测到的关键点数量（CPU 内存）
     * @param[in]  max_keypoints  最大关键点数量（缓冲区大小）
     * @param[in]  kernel_size    NMS 窗口大小，默认 5
     */
    void NMS(const float* heatmap,
             const float* h1_input,
             int* d_keypoints,
             float* d_scores,
             int* num_keypoints,
             int max_keypoints,
             int kernel_size = 5);
    
    /**
     * @brief 选择分数最高的 Top-K 个关键点
     * 
     * 使用 Thrust 在 GPU 上按分数降序排序，保留前 top_k 个
     * 
     * @param[in,out] d_keypoints  输入/输出关键点坐标 (N, 2)
     * @param[in,out] d_scores     输入/输出关键点分数 (N,)
     * @param[in,out] num_keypoints 输入关键点数量，输出为 top_k 数量
     * @param[in]     top_k        要保留的关键点数量
     */
    void SelectTopK(int* d_keypoints,
                    float* d_scores,
                    int* num_keypoints,
                    int top_k);
    
    /**
     * @brief 双三次插值提取描述子并 L2 归一化
     * 
     * 在 M1 特征图上使用双三次插值提取描述子，然后进行 L2 归一化
     * 
     * @param[in]  m1_input       输入特征图 (batch, 64, H/8, W/8)
     * @param[in]  d_keypoints    关键点坐标 (num_keypoints, 2)，格式为 (row, col)
     * @param[in]  num_keypoints  关键点数量
     * @param[out] d_descriptors  输出描述子 (num_keypoints, 64)
     * @param[in]  orig_h         原始图像高度（用于坐标归一化）
     * @param[in]  orig_w         原始图像宽度（用于坐标归一化）
     */
    void InterpolateDescriptors(const float* m1_input,
                                const int* d_keypoints,
                                int num_keypoints,
                                float* d_descriptors,
                                int orig_h,
                                int orig_w);
    
    /**
     * @brief 修正关键点尺度
     * 
     * 将关键点坐标从预处理后的图像尺度缩放到原始图像尺度
     * 公式: scaled = (coord + 0.5) * scale - 0.5
     * 
     * @param[in]  d_keypoints_int   输入整数坐标 (num_keypoints, 2)
     * @param[in]  num_keypoints     关键点数量
     * @param[out] d_keypoints_float 输出浮点坐标 (num_keypoints, 2)
     */
    void CorrectKeypointScale(const int* d_keypoints_int, 
                              int num_keypoints, 
                              float* d_keypoints_float);
    
    /**
     * @brief 完整的端到端后处理流程
     *
     * 执行完整的后处理：heatmap -> NMS -> Top-K -> 描述子 -> 坐标缩放
     * 结果保存在 output 中。如果 output 的 GPU 缓冲区已分配，将复用而非重新分配。
     *
     * @param[in]  m1_input  描述子特征图 (batch, 64, H/8, W/8)
     * @param[in]  k1_input  关键点 logits (batch, 65, H/8, W/8)
     * @param[in]  h1_input  可靠度图 (batch, 1, H/8, W/8)
     * @param[out] output    输出结果（包含分配的 CPU/GPU 内存）
     */
    void PostProcessorTrt(const float* m1_input,
                          const float* k1_input,
                          const float* h1_input,
                          XFeatOutput& output);

    /**
     * @brief 预分配 output 的 GPU 缓冲区（复用优化）
     *
     * 调用此方法后，PostProcessorTrt 将直接写入这些缓冲区而非重新分配。
     *
     * @param[out] output  将分配 d_keypoints_int, d_scores, d_descriptors, d_keypoints_float
     */
    void PrepareOutputBuffers(XFeatOutput& output);

private:
    PostProcessConfig config_;
    cudnnHandle_t cudnn_handle_;
    cudnnTensorDescriptor_t input_desc_;
    cudnnTensorDescriptor_t output_desc_;

    float* d_temp_softmax_;     // 临时 softmax 输出缓冲区
    int* d_keypoint_count_;     // GPU 上的关键点计数器
    cudaStream_t stream_;

    // 可复用的临时缓冲区（避免每帧 cudaMalloc/cudaFree）
    float* d_heatmap_;          // 热力图缓冲区
    float* d_k1h_scores_;       // K1h 原始分数缓冲区
    float* d_m1_normalized_;    // 归一化后的 M1 缓冲区
    int max_keypoints_;         // 缓冲区支持的最大关键点数
};

#endif // XFEAT_POST_PROCESSING_H

