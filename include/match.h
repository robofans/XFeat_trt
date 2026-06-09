#ifndef XFEAT_MATCH_H
#define XFEAT_MATCH_H

#include <cuda_runtime.h>
#include <vector>
#include <utility>
#include <opencv2/opencv.hpp>

/**
 * @brief 匹配结果结构体
 */
struct MatchResult {
    // 匹配对索引
    std::vector<std::pair<int, int>> matches;  // (idx0, idx1)
    // 匹配分数
    std::vector<float> scores;
    
    void clear() {
        matches.clear();
        scores.clear();
    }
    
    size_t size() const { return matches.size(); }
};

/**
 * @brief 暴力匹配器
 * 
 * 实现相互最近邻（mutual nearest neighbors）匹配
 * 可选使用余弦相似度阈值过滤
 */
class BruteForceMatcher {
public:
    /**
     * @brief 构造函数
     * @param min_cossim 最小余弦相似度阈值（默认 0.82）
     */
    explicit BruteForceMatcher(float min_cossim = 0.82f);
    ~BruteForceMatcher();

    /**
     * @brief 执行暴力匹配（CPU 版本）
     */
    void Match(const float* desc0, int num0,
               const float* desc1, int num1,
               MatchResult& result);

    void MatchGPU(const float* desc0, int num0,
                  const float* desc1, int num1,
                  MatchResult& result);

    /**
     * @brief 预分配 GPU 匹配缓冲区（复用优化）
     */
    void PrepareGPU(int max_num0, int max_num1);

    void SetMinCosSim(float min_cossim) { min_cossim_ = min_cossim; }
    float GetMinCosSim() const { return min_cossim_; }

private:
    float min_cossim_;

    float ComputeCosSim(const float* desc0, const float* desc1);

    // GPU 缓冲区（预分配复用）
    float* d_desc0_ = nullptr;
    float* d_desc1_ = nullptr;
    int* d_best_idx_0to1_ = nullptr;
    int* d_best_idx_1to0_ = nullptr;
    float* d_best_sim_0to1_ = nullptr;
    float* d_best_sim_1to0_ = nullptr;
    int alloc_num0_ = 0;
    int alloc_num1_ = 0;
    cudaStream_t stream_ = nullptr;
};

/**
 * @brief CUDA核函数包装: 在GPU上执行最近邻搜索
 */
void LaunchFindNNKernel(
    const float* d_A, const float* d_B,
    int N, int M,
    int* d_best_idx, float* d_best_sim,
    cudaStream_t stream = 0
);

/**
 * @brief 可视化匹配结果
 * 
 * @param[in] img0 第一张图像
 * @param[in] img1 第二张图像
 * @param[in] kpts0 第一张图的关键点 (N0, 2) [x, y]
 * @param[in] kpts1 第二张图的关键点 (N1, 2) [x, y]
 * @param[in] matches 匹配结果
 * @param[out] output 输出图像（并排的图像和匹配线）
 * @param[in] max_draw_matches 最多绘制的匹配线数量（默认 100）
 */
void VisualizeMatches(const cv::Mat& img0, const cv::Mat& img1,
                      const float* kpts0, const float* kpts1,
                      const MatchResult& matches,
                      cv::Mat& output,
                      int max_draw_matches = 100);

#endif // XFEAT_MATCH_H