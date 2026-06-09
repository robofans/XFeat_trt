#include "match.h"
#include <cmath>
#include <algorithm>
#include <iostream>

// =============================================================================
// BruteForceMatcher 实现
// =============================================================================

BruteForceMatcher::BruteForceMatcher(float min_cossim)
    : min_cossim_(min_cossim) {
}

BruteForceMatcher::~BruteForceMatcher() {
    if (d_desc0_) cudaFree(d_desc0_);
    if (d_desc1_) cudaFree(d_desc1_);
    if (d_best_idx_0to1_) cudaFree(d_best_idx_0to1_);
    if (d_best_idx_1to0_) cudaFree(d_best_idx_1to0_);
    if (d_best_sim_0to1_) cudaFree(d_best_sim_0to1_);
    if (d_best_sim_1to0_) cudaFree(d_best_sim_1to0_);
    if (stream_) cudaStreamDestroy(stream_);
}

void BruteForceMatcher::PrepareGPU(int max_num0, int max_num1) {
    const int D = 64;

    // 释放旧的
    if (d_desc0_) { cudaFree(d_desc0_); d_desc0_ = nullptr; }
    if (d_desc1_) { cudaFree(d_desc1_); d_desc1_ = nullptr; }
    if (d_best_idx_0to1_) { cudaFree(d_best_idx_0to1_); d_best_idx_0to1_ = nullptr; }
    if (d_best_idx_1to0_) { cudaFree(d_best_idx_1to0_); d_best_idx_1to0_ = nullptr; }
    if (d_best_sim_0to1_) { cudaFree(d_best_sim_0to1_); d_best_sim_0to1_ = nullptr; }
    if (d_best_sim_1to0_) { cudaFree(d_best_sim_1to0_); d_best_sim_1to0_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }

    alloc_num0_ = max_num0;
    alloc_num1_ = max_num1;

    cudaMalloc(&d_desc0_, max_num0 * D * sizeof(float));
    cudaMalloc(&d_desc1_, max_num1 * D * sizeof(float));
    cudaMalloc(&d_best_idx_0to1_, max_num0 * sizeof(int));
    cudaMalloc(&d_best_idx_1to0_, max_num1 * sizeof(int));
    cudaMalloc(&d_best_sim_0to1_, max_num0 * sizeof(float));
    cudaMalloc(&d_best_sim_1to0_, max_num1 * sizeof(float));
    cudaStreamCreate(&stream_);
}

float BruteForceMatcher::ComputeCosSim(const float* desc0, const float* desc1) {
    float dot = 0.0f;
    float norm0 = 0.0f;
    float norm1 = 0.0f;
    
    for (int i = 0; i < 64; ++i) {
        dot += desc0[i] * desc1[i];
        norm0 += desc0[i] * desc0[i];
        norm1 += desc1[i] * desc1[i];
    }
    
    if (norm0 < 1e-8f || norm1 < 1e-8f) {
        return 0.0f;
    }
    
    return dot / (std::sqrt(norm0) * std::sqrt(norm1));
}

void BruteForceMatcher::Match(const float* desc0, int num0,
                               const float* desc1, int num1,
                               MatchResult& result) {
    result.clear();
    
    if (num0 == 0 || num1 == 0) {
        return;
    }
    
    // 计算余弦相似度矩阵并找到相互最近邻
    std::vector<int> match12(num0, -1);
    std::vector<float> sim12(num0, -1.0f);
    std::vector<int> match21(num1, -1);
    std::vector<float> sim21(num1, -1.0f);
    
    // 计算 desc0 -> desc1 的匹配
    for (int i = 0; i < num0; ++i) {
        float max_sim = -1.0f;
        int best_j = -1;
        
        for (int j = 0; j < num1; ++j) {
            float sim = ComputeCosSim(&desc0[i * 64], &desc1[j * 64]);
            if (sim > max_sim) {
                max_sim = sim;
                best_j = j;
            }
        }
        
        match12[i] = best_j;
        sim12[i] = max_sim;
    }
    
    // 计算 desc1 -> desc0 的匹配
    for (int j = 0; j < num1; ++j) {
        float max_sim = -1.0f;
        int best_i = -1;
        
        for (int i = 0; i < num0; ++i) {
            float sim = ComputeCosSim(&desc0[i * 64], &desc1[j * 64]);
            if (sim > max_sim) {
                max_sim = sim;
                best_i = i;
            }
        }
        
        match21[j] = best_i;
        sim21[j] = max_sim;
    }
    
    // 筛选相互最近邻
    for (int i = 0; i < num0; ++i) {
        int j = match12[i];
        if (j >= 0 && match21[j] == i) {
            // 相互最近邻
            float sim = sim12[i];
            
            // 应用余弦相似度阈值
            if (min_cossim_ <= 0 || sim > min_cossim_) {
                result.matches.push_back({i, j});
                result.scores.push_back(sim);
            }
        }
    }
    
    std::cout << "暴力匹配完成: " << num0 << " vs " << num1 
              << " -> 找到 " << result.size() << " 对匹配" << std::endl;
}

void BruteForceMatcher::MatchGPU(const float* desc0, int num0,
                                  const float* desc1, int num1,
                                  MatchResult& result) {
    result.clear();

    if (num0 == 0 || num1 == 0) {
        return;
    }

    const int D = 64;

    // 如果需要更大的缓冲区，重新分配
    if (!d_desc0_ || num0 > alloc_num0_ || num1 > alloc_num1_) {
        PrepareGPU(std::max(num0, alloc_num0_), std::max(num1, alloc_num1_));
    }

    // 拷贝数据到GPU
    cudaMemcpyAsync(d_desc0_, desc0, num0 * D * sizeof(float), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_desc1_, desc1, num1 * D * sizeof(float), cudaMemcpyHostToDevice, stream_);

    // 找desc0->desc1的最近邻
    LaunchFindNNKernel(
        d_desc0_, d_desc1_, num0, num1,
        d_best_idx_0to1_, d_best_sim_0to1_,
        stream_
    );

    // 找desc1->desc0的最近邻
    LaunchFindNNKernel(
        d_desc1_, d_desc0_, num1, num0,
        d_best_idx_1to0_, d_best_sim_1to0_,
        stream_
    );

    // 拷贝结果回CPU
    std::vector<int> best_idx_0to1(num0);
    std::vector<int> best_idx_1to0(num1);
    std::vector<float> best_sim_0to1(num0);

    cudaMemcpyAsync(best_idx_0to1.data(), d_best_idx_0to1_, num0 * sizeof(int), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(best_idx_1to0.data(), d_best_idx_1to0_, num1 * sizeof(int), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(best_sim_0to1.data(), d_best_sim_0to1_, num0 * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // 互近邻过滤
    for (int i = 0; i < num0; ++i) {
        int j = best_idx_0to1[i];
        if (j >= 0 && j < num1 && best_idx_1to0[j] == i) {
            if (best_sim_0to1[i] >= min_cossim_) {
                result.matches.emplace_back(i, j);
                result.scores.push_back(best_sim_0to1[i]);
            }
        }
    }
}

// =============================================================================
// 可视化匹配结果
// =============================================================================

void VisualizeMatches(const cv::Mat& img0, const cv::Mat& img1,
                      const float* kpts0, const float* kpts1,
                      const MatchResult& matches,
                      cv::Mat& output,
                      int max_draw_matches) {
    // 创建并排图像
    int h0 = img0.rows;
    int w0 = img0.cols;
    int h1 = img1.rows;
    int w1 = img1.cols;
    
    int max_h = std::max(h0, h1);
    int total_w = w0 + w1;
    
    output = cv::Mat::zeros(max_h, total_w, img0.type());
    
    // 复制两张图
    cv::Mat roi0 = output(cv::Rect(0, 0, w0, h0));
    img0.copyTo(roi0);
    cv::Mat roi1 = output(cv::Rect(w0, 0, w1, h1));
    img1.copyTo(roi1);
    
    // 随机颜色生成
    auto RandomColor = [](int seed) -> cv::Scalar {
        int r = (seed * 123) % 255;
        int g = (seed * 456) % 255;
        int b = (seed * 789) % 255;
        return cv::Scalar(b, g, r);
    };
    
    // 绘制匹配线
    int draw_count = max_draw_matches;
    int inc = matches.size() / draw_count;
    for (int m = 0; m < matches.size(); m += inc) {
        int idx0 = matches.matches[m].first;
        int idx1 = matches.matches[m].second;
        
        // 获取关键点坐标 (注意: keypoints 存储的是 [row, col] 即 [y, x])
        float y0 = kpts0[idx0 * 2 + 0];
        float x0 = kpts0[idx0 * 2 + 1];
        float y1 = kpts1[idx1 * 2 + 0];
        float x1 = kpts1[idx1 * 2 + 1];
        
        // 第二张图的坐标需要加上偏移
        x1 += w0;
        
        cv::Point pt0(static_cast<int>(x0), static_cast<int>(y0));
        cv::Point pt1(static_cast<int>(x1), static_cast<int>(y1));
        
        cv::Scalar color = RandomColor(m);
        
        // 绘制关键点
        cv::circle(output, pt0, 3, color, -1);
        cv::circle(output, pt1, 3, color, -1);
        
        // 绘制匹配线
        cv::line(output, pt0, pt1, color, 1);
    }
    
    // 绘制匹配数量信息
    std::string info = "Matches: " + std::to_string(matches.size()) 
                     + " (showing " + std::to_string(draw_count) + ")";
    cv::putText(output, info, cv::Point(10, 30), 
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
}