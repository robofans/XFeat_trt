#include "post_processing.h"
#include "cuda_utils.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include "npy.hpp"

// 辅助函数：从文件加载 .npy 数据（float 类型）
std::vector<float> loadNpy(const std::string& path, std::vector<size_t>& shape) {
    std::cout << "加载 npy 文件: " << path << std::endl;
    std::vector<float> data = npy::read_npy<float>(path, shape);
    
    std::cout << "  形状: (";
    for (size_t i = 0; i < shape.size(); i++) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << ")" << std::endl;
    
    return data;
}

// 辅助函数：从文件加载 .npy 数据（int64 类型）
std::vector<int64_t> loadNpyInt64(const std::string& path, std::vector<size_t>& shape) {
    std::cout << "加载 npy 文件 (int64): " << path << std::endl;
    std::vector<int64_t> data = npy::read_npy<int64_t>(path, shape);
    
    std::cout << "  形状: (";
    for (size_t i = 0; i < shape.size(); i++) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << ")" << std::endl;
    
    return data;
}

int main(int argc, char** argv) {
    std::cout << "=== XFeat PostProcessorTrt 端到端测试 ===" << std::endl;
    
    // 默认参数
    std::string data_dir = "../../tool/outputs";
    int batch_size = 1;
    
    // 解析命令行参数
    if (argc >= 2) {
        data_dir = argv[1];
    }
    
    try {
        // 1. 加载数据
        std::cout << "\n=== 步骤 1: 加载测试数据 ===" << std::endl;
        std::string m1_path = data_dir + "/m1.npy";
        std::string k1_path = data_dir + "/k1.npy";
        std::string h1_path = data_dir + "/h1.npy";
        std::string preprocess_info_path = data_dir + "/preprocess_info.npy";
        
        std::vector<size_t> m1_shape, k1_shape, h1_shape, preprocess_shape;
        std::vector<float> m1_data = loadNpy(m1_path, m1_shape);
        std::vector<float> k1_data = loadNpy(k1_path, k1_shape);
        std::vector<float> h1_data = loadNpy(h1_path, h1_shape);
        std::vector<int64_t> preprocess_info = loadNpyInt64(preprocess_info_path, preprocess_shape);
        
        int feat_c = m1_shape[0];
        int feat_h = m1_shape[1];
        int feat_w = m1_shape[2];
        
        int orig_h = static_cast<int>(preprocess_info[0]);
        int orig_w = static_cast<int>(preprocess_info[1]);

        int crop_h = static_cast<int>(preprocess_info[2]);
        int crop_w = static_cast<int>(preprocess_info[3]);
        
        int begin_h = static_cast<int>(preprocess_info[4]);
        int begin_w = static_cast<int>(preprocess_info[5]);
        
        std::cout << "特征图尺寸: (" << feat_c << ", " << feat_h << ", " << feat_w << ")" << std::endl;
        std::cout << "原始图像尺寸: (" << orig_h << ", " << orig_w << ")" << std::endl;
        std::cout << "裁剪后尺寸: (" << crop_h << ", " << crop_w << ")" << std::endl;
        std::cout << "裁剪偏移: begin_h=" << begin_h << ", begin_w=" << begin_w << std::endl;
        
        // 2. 上传到 GPU
        std::cout << "\n=== 步骤 2: 上传数据到 GPU ===" << std::endl;
        float* d_M1;
        float* d_K1;
        float* d_H1;
        
        CUDA_CHECK(cudaMalloc(&d_M1, m1_data.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K1, k1_data.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_H1, h1_data.size() * sizeof(float)));
        
        CUDA_CHECK(cudaMemcpy(d_M1, m1_data.data(),
                             m1_data.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K1, k1_data.data(),
                             k1_data.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_H1, h1_data.data(),
                             h1_data.size() * sizeof(float), cudaMemcpyHostToDevice));
        
        std::cout << "✓ 数据已上传到 GPU" << std::endl;
        
        // 3. 创建 PostProcessor 配置
        std::cout << "\n=== 步骤 3: 创建 PostProcessor ===" << std::endl;
        PostProcessConfig config(
            batch_size,  // batch_size
            feat_h,      // feature_h
            feat_w,      // feature_w
            crop_h,      // crop_h (裁剪后的尺寸)
            crop_w,      // crop_w (裁剪后的尺寸)
            4096,        // top_k
            0.05f,       // detection_threshold
            1.0f,        // softmax_temp
            1.0f,        // rw1
            1.0f         // rh1
        );
        
        std::cout << "配置参数:" << std::endl;
        std::cout << "  batch_size: " << config.batch_size << std::endl;
        std::cout << "  feature: " << config.feature_h << " x " << config.feature_w << std::endl;
        std::cout << "  original: " << config.orig_h << " x " << config.orig_w << std::endl;
        std::cout << "  top_k: " << config.top_k << std::endl;
        std::cout << "  threshold: " << config.detection_threshold << std::endl;
        
        PostProcessor postprocessor(config);
        
        // 4. 执行端到端后处理
        std::cout << "\n=== 步骤 4: 执行 PostProcessorTrt ===" << std::endl;
        XFeatOutput output;
        
        postprocessor.PostProcessorTrt(d_M1, d_K1, d_H1, output);
        
        std::cout << "✓ 端到端后处理完成" << std::endl;
        std::cout << "检测到 " << output.num_keypoints << " 个关键点" << std::endl;
        
        // 5. 加载 Python 参考结果
        std::cout << "\n=== 步骤 5: 加载 Python 参考结果 ===" << std::endl;
        std::string mkpts_topk_path = data_dir + "/mkpts_topk.npy";
        std::string scores_topk_path = data_dir + "/scores_topk.npy";
        std::string feats_topk_path = data_dir + "/feats_topk.npy";
        
        std::vector<size_t> mkpts_shape, scores_shape, feats_shape;
        std::vector<int64_t> py_mkpts = loadNpyInt64(mkpts_topk_path, mkpts_shape);
        std::vector<float> py_scores = loadNpy(scores_topk_path, scores_shape);
        std::vector<float> py_feats = loadNpy(feats_topk_path, feats_shape);
        
        int py_num_kpts = mkpts_shape[0];
        std::cout << "Python 关键点数量: " << py_num_kpts << std::endl;
        
        // 6. 构建关键点-分数-描述子的映射关系
        std::cout << "\n=== 步骤 6: 构建关键点索引映射 ===" << std::endl;
        
        // 将CUDA关键点转换为整数并存储
        struct KeypointData {
            float row;
            float col;
            float score;
            int idx;
        };
        
        std::vector<KeypointData> cuda_kpts(output.num_keypoints);
        std::vector<KeypointData> py_kpts(py_num_kpts);
        
        for (int i = 0; i < output.num_keypoints; i++) {
            // CUDA输出的坐标是在裁剪后图像中的，需要加上偏移映射到原始图像坐标
            cuda_kpts[i].row = static_cast<int>(output.keypoints[i * 2 + 0]) + begin_h;
            cuda_kpts[i].col = static_cast<int>(output.keypoints[i * 2 + 1]) + begin_w;
            cuda_kpts[i].score = output.scores[i];
            cuda_kpts[i].idx = i;
        }
        
        for (int i = 0; i < py_num_kpts; i++) {
            py_kpts[i].row = py_mkpts[i * 2 + 0];
            py_kpts[i].col = py_mkpts[i * 2 + 1];
            py_kpts[i].score = py_scores[i];
            py_kpts[i].idx = i;
        }
        
        std::cout << "CUDA 关键点数: " << cuda_kpts.size() << std::endl;
        std::cout << "Python 关键点数: " << py_kpts.size() << std::endl;
        
        // 7. 匹配关键点（基于坐标）
        std::cout << "\n=== 步骤 7: 匹配关键点并对比 ===" << std::endl;
        
        std::vector<std::pair<int, int>> matched_pairs;  // (cuda_idx, py_idx)
        std::vector<KeypointData> unmatched_cuda_list;
        std::vector<KeypointData> unmatched_py_list;
        
        // 为每个CUDA关键点找对应的Python关键点
        for (const auto& cuda_kpt : cuda_kpts) {
            bool found = false;
            for (const auto& py_kpt : py_kpts) {
                // 坐标完全匹配（整数坐标相等）
                double diff_row = std::abs(cuda_kpt.row - py_kpt.row);
                double diff_col = std::abs(cuda_kpt.col - py_kpt.col);
                
                if (diff_row <= 0.5 && diff_col <= 0.5) {  // 容差0.5像素
                    matched_pairs.push_back({cuda_kpt.idx, py_kpt.idx});
                    found = true;
                    break;
                }
            }
            if (!found) {
                unmatched_cuda_list.push_back(cuda_kpt);
            }
        }
        
        // 找出Python中未匹配的关键点
        for (const auto& py_kpt : py_kpts) {
            bool found = false;
            for (const auto& pair : matched_pairs) {
                if (pair.second == py_kpt.idx) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                unmatched_py_list.push_back(py_kpt);
            }
        }
        
        // 显示前5个未匹配的CUDA点
        if (!unmatched_cuda_list.empty()) {
            std::cout << "\n未匹配CUDA点（前15个）:" << std::endl;
            for (size_t i = 0; i < std::min(size_t(15), unmatched_cuda_list.size()); i++) {
                std::cout << "  CUDA[" << unmatched_cuda_list[i].idx << "]: ("
                          << unmatched_cuda_list[i].row << ", " << unmatched_cuda_list[i].col
                          << "), score=" << unmatched_cuda_list[i].score << std::endl;
            }
        }
        
        // 显示前5个未匹配的Python点
        if (!unmatched_py_list.empty()) {
            std::cout << "\n未匹配Python点（前15个）:" << std::endl;
            for (size_t i = 0; i < std::min(size_t(15), unmatched_py_list.size()); i++) {
                std::cout << "  Python[" << unmatched_py_list[i].idx << "]: ("
                          << unmatched_py_list[i].row << ", " << unmatched_py_list[i].col
                          << "), score=" << unmatched_py_list[i].score << std::endl;
            }
        }
        
        std::cout << "\n匹配结果:" << std::endl;
        std::cout << "  成功匹配: " << matched_pairs.size() << " 对" << std::endl;
        std::cout << "  未匹配CUDA点: " << unmatched_cuda_list.size() << std::endl;
        std::cout << "  未匹配Python点: " << unmatched_py_list.size() << std::endl;
        
        // 8. 对比匹配点的分数和描述子
        std::cout << "\n=== 步骤 8: 对比匹配点的分数和描述子 ===" << std::endl;
        
        int score_mismatch = 0;
        int desc_mismatch = 0;
        float max_score_diff = 0.0f;
        float max_desc_diff = 0.0f;
        const int desc_dim = 64;
        
        for (const auto& pair : matched_pairs) {
            int cuda_idx = pair.first;
            int py_idx = pair.second;
            
            // 对比分数
            float cuda_score = output.scores[cuda_idx];
            float py_score = py_scores[py_idx];
            float score_diff = std::abs(cuda_score - py_score);
            max_score_diff = std::max(max_score_diff, score_diff);
            
            if (score_diff > 1e-4f) {
                score_mismatch++;
                if (score_mismatch <= 3) {
                    std::cout << "  分数差异: CUDA[" << cuda_idx << "]=" << cuda_score
                              << ", Python[" << py_idx << "]=" << py_score
                              << ", diff=" << score_diff << std::endl;
                }
            }
            
            // 对比描述子
            for (int d = 0; d < desc_dim; d++) {
                float cuda_val = output.descriptors[cuda_idx * desc_dim + d];
                float py_val = py_feats[py_idx * desc_dim + d];
                float diff = std::abs(cuda_val - py_val);
                max_desc_diff = std::max(max_desc_diff, diff);
                
                if (diff > 1e-4f) {
                    desc_mismatch++;
                    if (desc_mismatch <= 3) {
                        std::cout << "  描述子差异 [" << cuda_idx << "][" << d << "]: "
                                  << "CUDA=" << cuda_val << ", Python=" << py_val
                                  << ", diff=" << diff << std::endl;
                    }
                }
            }
        }
        
        std::cout << "\n分数对比结果:" << std::endl;
        std::cout << "  对比数量: " << matched_pairs.size() << std::endl;
        std::cout << "  最大差异: " << max_score_diff << std::endl;
        std::cout << "  不匹配数: " << score_mismatch << std::endl;
        
        std::cout << "\n描述子对比结果:" << std::endl;
        std::cout << "  对比数量: " << matched_pairs.size() << " x " << desc_dim << std::endl;
        std::cout << "  最大差异: " << max_desc_diff << std::endl;
        std::cout << "  不匹配数: " << desc_mismatch << std::endl;
        
        // 评估测试结果
        float match_ratio = static_cast<float>(matched_pairs.size()) / std::max(cuda_kpts.size(), py_kpts.size());
        bool kpt_pass = (match_ratio > 0.99f);  // 至少99%的点能匹配上（边界处的grid_sample差异导致少量不匹配是正常的）
        bool score_pass = (score_mismatch == 0 || max_score_diff < 0.01f);
        float desc_mismatch_ratio = static_cast<float>(desc_mismatch) / (matched_pairs.size() * desc_dim);
        bool desc_pass = (desc_mismatch == 0 || desc_mismatch_ratio < 0.01f);
        
        std::cout << (kpt_pass ? "✓ 关键点匹配测试通过" : "✗ 关键点匹配测试失败")
                  << " (匹配率: " << (match_ratio * 100) << "%)" << std::endl;
        std::cout << (score_pass ? "✓ 分数测试通过" : "✗ 分数测试失败") << std::endl;
        std::cout << (desc_pass ? "✓ 描述子测试通过" : "✗ 描述子测试失败") << std::endl;
        
        // 9. 综合结果
        std::cout << "\n=== 综合测试结果 ===" << std::endl;
        std::cout << "关键点: " << (kpt_pass ? "✓" : "✗") << std::endl;
        std::cout << "分数:   " << (score_pass ? "✓" : "✗") << std::endl;
        std::cout << "描述子: " << (desc_pass ? "✓" : "✗") << std::endl;
        
        if (kpt_pass && score_pass && desc_pass) {
            std::cout << "\n🎉 所有测试通过！PostProcessorTrt 端到端流程正确！" << std::endl;
        } else {
            std::cout << "\n⚠️  部分测试失败，请检查实现" << std::endl;
        }
        
        // 10. 清理资源
        std::cout << "\n=== 清理资源 ===" << std::endl;
        CUDA_CHECK(cudaFree(d_M1));
        CUDA_CHECK(cudaFree(d_K1));
        CUDA_CHECK(cudaFree(d_H1));
        
        std::cout << "✓ 测试完成！" << std::endl;
        
        return (kpt_pass && score_pass && desc_pass) ? 0 : 1;
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        std::cerr << "提示: 请先运行 Python 脚本生成测试数据" << std::endl;
        std::cerr << "      python tool/save_xfeat_outputs.py <image_path> --output tool/outputs" << std::endl;
        return 1;
    }
}