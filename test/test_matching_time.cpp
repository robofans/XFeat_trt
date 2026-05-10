#include "match.h"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>

// 生成随机描述子
void GenerateRandomDescriptors(float* desc, int num, int dim, unsigned int seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (int i = 0; i < num * dim; ++i) {
        desc[i] = dist(gen);
    }
    
    // L2归一化
    for (int i = 0; i < num; ++i) {
        float norm = 0.0f;
        for (int d = 0; d < dim; ++d) {
            norm += desc[i * dim + d] * desc[i * dim + d];
        }
        norm = std::sqrt(norm);
        if (norm > 0) {
            for (int d = 0; d < dim; ++d) {
                desc[i * dim + d] /= norm;
            }
        }
    }
}

int main() {
    for(int i = 512; i <= 4096; i *= 2) {
        std::cout << "测试特征点数量: " << i << std::endl;
        const int num_kpts = i;
        const int dim = 64;
        const float threshold = 0.2f;
        
        std::cout << "=== XFeat 暴力匹配时间测试 ===" << std::endl;
        std::cout << "特征点数量: " << num_kpts << " x " << num_kpts << std::endl;
        std::cout << "描述子维度: " << dim << std::endl;
        std::cout << "相似度阈值: " << threshold << std::endl;
        
        // 分配描述子内存
        std::vector<float> desc0(num_kpts * dim);
        std::vector<float> desc1(num_kpts * dim);
        
        // 生成随机描述子
        std::cout << "\n生成随机描述子..." << std::endl;
        GenerateRandomDescriptors(desc0.data(), num_kpts, dim, 42);
        GenerateRandomDescriptors(desc1.data(), num_kpts, dim, 43);
        
        // ========== CPU版本 ==========
        std::cout << "\n--- CPU版本 ---" << std::endl;
        BruteForceMatcher matcher_cpu(threshold);
        MatchResult result_cpu;
        
        auto start_cpu = std::chrono::high_resolution_clock::now();
        matcher_cpu.Match(desc0.data(), num_kpts,
                        desc1.data(), num_kpts,
                        result_cpu);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        
        auto duration_cpu = std::chrono::duration_cast<std::chrono::microseconds>(end_cpu - start_cpu);
        std::cout << "CPU匹配时间: " << duration_cpu.count() / 1000.0 << " ms" << std::endl;
        std::cout << "CPU匹配对数: " << result_cpu.size() << std::endl;
        
        // ========== GPU版本 ==========
        std::cout << "\n--- GPU版本 ---" << std::endl;
        BruteForceMatcher matcher_gpu(threshold);
        MatchResult result_gpu;
        
        // 预热GPU
        matcher_gpu.MatchGPU(desc0.data(), num_kpts,
                            desc1.data(), num_kpts,
                            result_gpu);
        result_gpu.clear();
        
        auto start_gpu = std::chrono::high_resolution_clock::now();
        matcher_gpu.MatchGPU(desc0.data(), num_kpts,
                            desc1.data(), num_kpts,
                            result_gpu);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        
        auto duration_gpu = std::chrono::duration_cast<std::chrono::microseconds>(end_gpu - start_gpu);
        std::cout << "GPU匹配时间: " << duration_gpu.count() / 1000.0 << " ms" << std::endl;
        std::cout << "GPU匹配对数: " << result_gpu.size() << std::endl;
        
        // ========== 结果对比 ==========
        std::cout << "\n=== 结果对比 ===" << std::endl;
        std::cout << "加速比: " << duration_cpu.count() / (double)duration_gpu.count() << "x" << std::endl;
        
        // 验证结果一致性
        bool consistent = (result_cpu.size() == result_gpu.size());
        std::cout << "结果一致性: " << (consistent ? "是" : "否") << std::endl;
        
        std::cout << "\n✓ 测试完成" << std::endl;
    }
    
    return 0;
}