#include "xfeat_trt.h"
#include "preprocess.h"
#include "post_processing.h"
#include "npy.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sys/stat.h>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace xfeat;

// ============================================================================
// 辅助函数
// ============================================================================

bool fileExists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0);
}

std::vector<float> loadNpy(const std::string& path, std::vector<size_t>& shape) {
    return npy::read_npy<float>(path, shape);
}

std::vector<int64_t> loadNpyInt64(const std::string& path, std::vector<size_t>& shape) {
    return npy::read_npy<int64_t>(path, shape);
}

// ============================================================================
// TensorRT 推理函数
// ============================================================================

struct InferenceResult {
    XFeatOutput* output;  // 使用指针而不是对象
    int target_h;
    int target_w;
    int begin_h;
    int begin_w;
    int feat_h;
    int feat_w;
    // 保存中间特征图用于对比
    float* d_m1_output;
    float* d_k1_output;
    float* d_h1_output;
    bool success;
    
    InferenceResult() : output(nullptr), target_h(0), target_w(0),
                        begin_h(0), begin_w(0), feat_h(0), feat_w(0),
                        d_m1_output(nullptr), d_k1_output(nullptr), d_h1_output(nullptr),
                        success(false) {}
    
    ~InferenceResult() {
        if (output) delete output;
        if (d_m1_output) cudaFree(d_m1_output);
        if (d_k1_output) cudaFree(d_k1_output);
        if (d_h1_output) cudaFree(d_h1_output);
    }
    
    // 禁止拷贝
    InferenceResult(const InferenceResult&) = delete;
    InferenceResult& operator=(const InferenceResult&) = delete;
    
    // 允许移动
    InferenceResult(InferenceResult&& other) noexcept
        : output(other.output), target_h(other.target_h), target_w(other.target_w),
          begin_h(other.begin_h), begin_w(other.begin_w), success(other.success) {
        other.output = nullptr;
        other.d_m1_output = nullptr;
        other.d_k1_output = nullptr;
        other.d_h1_output = nullptr;
    }
};

std::unique_ptr<InferenceResult> runTrtInference(
    const std::string& image_path,
    const std::string& onnx_path,
    const std::string& engine_path
) {
    auto result = std::make_unique<InferenceResult>();
    
    std::cout << "\n=== TensorRT 推理流程 ===" << std::endl;
    
    // 1. 加载图像
    std::cout << "\n[1/4] 加载图像..." << std::endl;
    cv::Mat orig_image = cv::imread(image_path);
    if (orig_image.empty()) {
        std::cerr << "✗ 无法读取图像: " << image_path << std::endl;
        return nullptr;
    }
    
    int orig_h = orig_image.rows;
    int orig_w = orig_image.cols;
    std::cout << "✓ 原始图像尺寸: " << orig_w << "x" << orig_h << std::endl;
    
    // 2. 图像预处理
    std::cout << "\n[2/4] 图像预处理..." << std::endl;
    ImagePreprocessor preprocessor(orig_h, orig_w, orig_image.channels());
    if (!preprocessor.preprocess(orig_image)) {
        std::cerr << "✗ 预处理失败" << std::endl;
        return nullptr;
    }
    
    const auto& preprocess_config = preprocessor.getConfig();
    result->target_h = preprocess_config.target_h;
    result->target_w = preprocess_config.target_w;
    result->begin_h = preprocess_config.begin_h;
    result->begin_w = preprocess_config.begin_w;
    
    std::cout << "✓ 预处理完成" << std::endl;
    std::cout << "  裁剪尺寸: " << result->target_w << "x" << result->target_h << std::endl;
    std::cout << "  偏移: begin_h=" << result->begin_h << ", begin_w=" << result->begin_w << std::endl;
    
    // 3. 创建/加载 TensorRT 引擎
    std::cout << "\n[3/4] 准备 TensorRT 引擎..." << std::endl;
    TrtInferenceConfig trt_config(
        1, result->target_h, result->target_w,
        256, 256, 1024, 1024,
        1ULL << 30, false, false
    );
    
    XFeatTrt xfeat_trt(trt_config);
    
    if (fileExists(engine_path)) {
        std::cout << "从文件加载引擎: " << engine_path << std::endl;
        if (!xfeat_trt.LoadEngineFromFile(engine_path)) {
            std::cerr << "✗ 加载引擎失败: " << xfeat_trt.GetLastError() << std::endl;
            return nullptr;
        }
        std::cout << "✓ 引擎加载成功" << std::endl;
    } else {
        std::cout << "从ONNX构建引擎: " << onnx_path << std::endl;
        if (!xfeat_trt.BuildEngineFromOnnx(onnx_path)) {
            std::cerr << "✗ 构建引擎失败: " << xfeat_trt.GetLastError() << std::endl;
            return nullptr;
        }
        std::cout << "✓ 引擎构建成功" << std::endl;
        
        if (!xfeat_trt.SaveEngineToFile(engine_path)) {
            std::cerr << "⚠ 保存引擎失败" << std::endl;
        } else {
            std::cout << "✓ 引擎已保存到: " << engine_path << std::endl;
        }
    }
    
    // 4. TensorRT 推理 + 后处理
    std::cout << "\n[4/4] 执行推理和后处理..." << std::endl;
    
    auto [feat_h, feat_w] = xfeat_trt.GetFeatureSize();
    result->feat_h = feat_h;
    result->feat_w = feat_w;
    std::cout << "特征图尺寸: " << feat_w << "x" << feat_h << std::endl;
    
    // 分配输出缓冲区
    cudaMalloc(&result->d_m1_output, 1 * 64 * feat_h * feat_w * sizeof(float));
    cudaMalloc(&result->d_k1_output, 1 * 65 * feat_h * feat_w * sizeof(float));
    cudaMalloc(&result->d_h1_output, 1 * 1 * feat_h * feat_w * sizeof(float));
    
    // 执行推理
    float* d_input = preprocessor.getOutput();
    if (!xfeat_trt.Inference(d_input, result->d_m1_output, result->d_k1_output, result->d_h1_output, 1)) {
        std::cerr << "✗ 推理失败: " << xfeat_trt.GetLastError() << std::endl;
        return nullptr;
    }
    
    std::cout << "✓ TensorRT推理完成" << std::endl;
    
    // 后处理
    PostProcessConfig post_config(
        1, feat_h, feat_w,
        result->target_h, result->target_w,
        4096, 0.05f, 1.0f, 1.0f, 1.0f
    );
    
    PostProcessor postprocessor(post_config);
    result->output = new XFeatOutput();
    postprocessor.PostProcessorTrt(result->d_m1_output, result->d_k1_output, result->d_h1_output, *(result->output));
    
    std::cout << "✓ 推理和后处理完成" << std::endl;
    std::cout << "  检测到 " << result->output->num_keypoints << " 个关键点" << std::endl;
    
    // 注意：不清理d_m1/k1/h1_output，保留用于后续对比
    
    result->success = true;
    return result;
}

// ============================================================================
// 对比TensorRT输出的特征图与Python的特征图
// ============================================================================

void compareTrtOutputWithPython(
    float* d_m1_output,
    float* d_k1_output,
    float* d_h1_output,
    int feat_h,
    int feat_w,
    const std::string& python_output_dir
) {
    std::cout << "\n=== 对比 TensorRT 特征图输出 ===" << std::endl;
    
    try {
        std::string m1_path = python_output_dir + "/m1.npy";
        std::string k1_path = python_output_dir + "/k1.npy";
        std::string h1_path = python_output_dir + "/h1.npy";
        
        if (!fileExists(m1_path) || !fileExists(k1_path) || !fileExists(h1_path)) {
            std::cout << "⚠ Python 特征图文件不存在，跳过对比" << std::endl;
            return;
        }
        
        // 加载 Python 特征图
        std::vector<size_t> m1_shape, k1_shape, h1_shape;
        std::vector<float> py_m1 = loadNpy(m1_path, m1_shape);
        std::vector<float> py_k1 = loadNpy(k1_path, k1_shape);
        std::vector<float> py_h1 = loadNpy(h1_path, h1_shape);
        
        // 下载 CUDA 特征图
        size_t m1_size = 64 * feat_h * feat_w;
        size_t k1_size = 65 * feat_h * feat_w;
        size_t h1_size = 1 * feat_h * feat_w;
        
        std::vector<float> cuda_m1(m1_size);
        std::vector<float> cuda_k1(k1_size);
        std::vector<float> cuda_h1(h1_size);
        
        cudaMemcpy(cuda_m1.data(), d_m1_output, m1_size * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(cuda_k1.data(), d_k1_output, k1_size * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(cuda_h1.data(), d_h1_output, h1_size * sizeof(float), cudaMemcpyDeviceToHost);
        
        // 对比 M1
        float m1_max_diff = 0.0f;
        int m1_mismatch = 0;
        for (size_t i = 0; i < m1_size; i++) {
            float diff = std::abs(cuda_m1[i] - py_m1[i]);
            m1_max_diff = std::max(m1_max_diff, diff);
            if (diff > 1e-4f) m1_mismatch++;
        }
        
        // 对比 K1
        float k1_max_diff = 0.0f;
        int k1_mismatch = 0;
        for (size_t i = 0; i < k1_size; i++) {
            float diff = std::abs(cuda_k1[i] - py_k1[i]);
            k1_max_diff = std::max(k1_max_diff, diff);
            if (diff > 1e-4f) k1_mismatch++;
        }
        
        // 对比 H1
        float h1_max_diff = 0.0f;
        int h1_mismatch = 0;
        for (size_t i = 0; i < h1_size; i++) {
            float diff = std::abs(cuda_h1[i] - py_h1[i]);
            h1_max_diff = std::max(h1_max_diff, diff);
            if (diff > 1e-4f) h1_mismatch++;
        }
        
        std::cout << "\nM1 特征图对比:" << std::endl;
        std::cout << "  尺寸: 64 x " << feat_h << " x " << feat_w << " = " << m1_size << std::endl;
        std::cout << "  最大差异: " << m1_max_diff << std::endl;
        std::cout << "  不匹配数: " << m1_mismatch << " / " << m1_size
                  << " (" << (100.0f * m1_mismatch / m1_size) << "%)" << std::endl;
        
        std::cout << "\nK1 特征图对比:" << std::endl;
        std::cout << "  尺寸: 65 x " << feat_h << " x " << feat_w << " = " << k1_size << std::endl;
        std::cout << "  最大差异: " << k1_max_diff << std::endl;
        std::cout << "  不匹配数: " << k1_mismatch << " / " << k1_size
                  << " (" << (100.0f * k1_mismatch / k1_size) << "%)" << std::endl;
        
        std::cout << "\nH1 特征图对比:" << std::endl;
        std::cout << "  尺寸: 1 x " << feat_h << " x " << feat_w << " = " << h1_size << std::endl;
        std::cout << "  最大差异: " << h1_max_diff << std::endl;
        std::cout << "  不匹配数: " << h1_mismatch << " / " << h1_size
                  << " (" << (100.0f * h1_mismatch / h1_size) << "%)" << std::endl;
        
        bool m1_pass = (m1_max_diff < 0.01f);
        bool k1_pass = (k1_max_diff < 0.01f);
        bool h1_pass = (h1_max_diff < 0.01f);
        
        std::cout << "\n特征图对比结果:" << std::endl;
        std::cout << "  M1: " << (m1_pass ? "✓ 通过" : "✗ 失败") << std::endl;
        std::cout << "  K1: " << (k1_pass ? "✓ 通过" : "✗ 失败") << std::endl;
        std::cout << "  H1: " << (h1_pass ? "✓ 通过" : "✗ 失败") << std::endl;
        
        if (!m1_pass) {
            std::cout << "\n⚠️  M1特征图不匹配可能导致描述子差异！" << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cout << "⚠ 特征图对比出错: " << e.what() << std::endl;
    }
}

// ============================================================================
// 与 Python 输出对比函数
// ============================================================================

void compareWithPythonOutput(
    const XFeatOutput* output,
    int begin_h,
    int begin_w,
    const std::string& python_output_dir
) {
    std::cout << "\n=== 与 Python 输出对比 ===" << std::endl;
    
    try {
        std::string mkpts_topk_path = python_output_dir + "/mkpts_topk.npy";
        std::string scores_topk_path = python_output_dir + "/scores_topk.npy";
        std::string feats_topk_path = python_output_dir + "/feats_topk.npy";
        
        if (!fileExists(mkpts_topk_path) || !fileExists(scores_topk_path) || !fileExists(feats_topk_path)) {
            std::cout << "⚠ Python 输出文件不存在，跳过对比" << std::endl;
            std::cout << "  提示: 先运行 Python 脚本生成输出文件" << std::endl;
            return;
        }
        
        // 加载 Python 输出
        std::vector<size_t> mkpts_shape, scores_shape, feats_shape;
        std::vector<int64_t> py_mkpts = loadNpyInt64(mkpts_topk_path, mkpts_shape);
        std::vector<float> py_scores = loadNpy(scores_topk_path, scores_shape);
        std::vector<float> py_feats = loadNpy(feats_topk_path, feats_shape);
        
        int py_num_kpts = mkpts_shape[0];
        std::cout << "\nPython 关键点数量: " << py_num_kpts << std::endl;
        std::cout << "CUDA 关键点数量: " << output->num_keypoints << std::endl;
        
        // 构建关键点数据结构
        struct KeypointData {
            int row, col;
            float score;
            int idx;
        };
        
        std::vector<KeypointData> cuda_kpts(output->num_keypoints);
        std::vector<KeypointData> py_kpts(py_num_kpts);
        
        for (int i = 0; i < output->num_keypoints; i++) {
            cuda_kpts[i].row = static_cast<int>(output->keypoints[i * 2 + 0]) + begin_h;
            cuda_kpts[i].col = static_cast<int>(output->keypoints[i * 2 + 1]) + begin_w;
            cuda_kpts[i].score = output->scores[i];
            cuda_kpts[i].idx = i;
        }
        
        for (int i = 0; i < py_num_kpts; i++) {
            py_kpts[i].row = py_mkpts[i * 2 + 0];
            py_kpts[i].col = py_mkpts[i * 2 + 1];
            py_kpts[i].score = py_scores[i];
            py_kpts[i].idx = i;
        }
        
        // 匹配关键点
        std::vector<std::pair<int, int>> matched_pairs;
        for (const auto& cuda_kpt : cuda_kpts) {
            for (const auto& py_kpt : py_kpts) {
                if (std::abs(cuda_kpt.row - py_kpt.row) <= 0.5 && 
                    std::abs(cuda_kpt.col - py_kpt.col) <= 0.5) {
                    matched_pairs.push_back({cuda_kpt.idx, py_kpt.idx});
                    break;
                }
            }
        }
        
        float match_ratio = static_cast<float>(matched_pairs.size()) / 
                           std::max(cuda_kpts.size(), py_kpts.size());
        
        std::cout << "\n关键点匹配:" << std::endl;
        std::cout << "  成功匹配: " << matched_pairs.size() << " 对" << std::endl;
        std::cout << "  匹配率: " << (match_ratio * 100) << "%" << std::endl;
        
        // 对比分数和描述子
        if (!matched_pairs.empty()) {
            int score_mismatch = 0;
            int desc_kpt_mismatch = 0;  // 按关键点统计
            int desc_dim_mismatch = 0;   // 按维度统计
            float max_score_diff = 0.0f;
            float max_desc_diff = 0.0f;
            const int desc_dim = 64;
            
            for (const auto& pair : matched_pairs) {
                int cuda_idx = pair.first;
                int py_idx = pair.second;
                
                // 对比分数
                float score_diff = std::abs(output->scores[cuda_idx] - py_scores[py_idx]);
                max_score_diff = std::max(max_score_diff, score_diff);
                if (score_diff > 1e-4f) score_mismatch++;
                
                // 对比描述子
                bool kpt_has_mismatch = false;
                for (int d = 0; d < desc_dim; d++) {
                    float diff = std::abs(
                        output->descriptors[cuda_idx * desc_dim + d] -
                        py_feats[py_idx * desc_dim + d]
                    );
                    max_desc_diff = std::max(max_desc_diff, diff);
                    if (diff > 1e-4f) {
                        desc_dim_mismatch++;
                        kpt_has_mismatch = true;
                    }
                }
                if (kpt_has_mismatch) desc_kpt_mismatch++;
            }
            
            std::cout << "\n分数对比:" << std::endl;
            std::cout << "  对比关键点数: " << matched_pairs.size() << std::endl;
            std::cout << "  最大差异: " << max_score_diff << std::endl;
            std::cout << "  不匹配关键点数: " << score_mismatch << " / " << matched_pairs.size() << std::endl;
            
            std::cout << "\n描述子对比:" << std::endl;
            std::cout << "  对比关键点数: " << matched_pairs.size() << " (每个64维)" << std::endl;
            std::cout << "  最大差异: " << max_desc_diff << std::endl;
            std::cout << "  不匹配关键点数: " << desc_kpt_mismatch << " / " << matched_pairs.size()
                      << " (" << (100.0f * desc_kpt_mismatch / matched_pairs.size()) << "%)" << std::endl;
            std::cout << "  不匹配维度数: " << desc_dim_mismatch << " / " << (matched_pairs.size() * desc_dim)
                      << " (" << (100.0f * desc_dim_mismatch / (matched_pairs.size() * desc_dim)) << "%)" << std::endl;
            
            bool kpt_pass = (match_ratio > 0.99f);
            bool score_pass = (max_score_diff < 0.01f);
            bool desc_pass = (desc_kpt_mismatch == 0 || max_desc_diff < 0.01f);
            
            std::cout << "\n对比结果:" << std::endl;
            std::cout << "  关键点: " << (kpt_pass ? "✓ 通过" : "✗ 失败") << std::endl;
            std::cout << "  分数:   " << (score_pass ? "✓ 通过" : "✗ 失败") << std::endl;
            std::cout << "  描述子: " << (desc_pass ? "✓ 通过" : "✗ 失败") << std::endl;
            
            if (kpt_pass && score_pass && desc_pass) {
                std::cout << "\n🎉 所有对比测试通过！CUDA 实现与 Python 一致！" << std::endl;
            } else if (kpt_pass && score_pass) {
                std::cout << "\n⚠️  关键点和分数匹配，但 " << desc_kpt_mismatch << " 个关键点的描述子有差异" << std::endl;
                std::cout << "   可能原因：TensorRT推理输出的M1特征图与Python存在数值差异" << std::endl;
                std::cout << "   最大描述子差异: " << max_desc_diff << " (通常<0.01可接受)" << std::endl;
            }
        }
    } catch (const std::exception& e) {
        std::cout << "⚠ 对比过程出错: " << e.what() << std::endl;
    }
}

// ============================================================================
// 可视化函数
// ============================================================================

void visualizeKeypoints(
    const std::string& image_path,
    const XFeatOutput* output,
    int begin_h,
    int begin_w,
    int orig_h,
    int orig_w
) {
    std::cout << "\n=== 可视化结果 ===" << std::endl;
    
    cv::Mat orig_image = cv::imread(image_path);
    if (orig_image.empty()) {
        std::cerr << "✗ 无法读取图像用于可视化" << std::endl;
        return;
    }
    
    cv::Mat image_with_kpts = orig_image.clone();
    
    // 绘制关键点
    for (int i = 0; i < output->num_keypoints; i++) {
        float y = output->keypoints[i * 2 + 0] + begin_h;
        float x = output->keypoints[i * 2 + 1] + begin_w;
        float score = output->scores[i];
        
        if (x < 0 || x >= orig_w || y < 0 || y >= orig_h) continue;
        
        cv::Point2f pt(x, y);
        
        // ORB风格：根据分数调整颜色
        int green = static_cast<int>(std::min(score * 800, 255.0f));
        int red = static_cast<int>(std::min(score * 400, 255.0f));
        cv::Scalar color(0, green, red);
        
        int radius = 3;
        cv::circle(image_with_kpts, pt, radius, color, -1);
        cv::circle(image_with_kpts, pt, radius + 1, cv::Scalar(255, 255, 255), 1);
        
        // 十字线
        int cross_len = radius + 3;
        cv::line(image_with_kpts, 
                cv::Point2f(x - cross_len, y), 
                cv::Point2f(x + cross_len, y), 
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        cv::line(image_with_kpts, 
                cv::Point2f(x, y - cross_len), 
                cv::Point2f(x, y + cross_len), 
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    
    // 保存结果
    std::string output_path = "xfeat_result.png";
    if (cv::imwrite(output_path, image_with_kpts)) {
        std::cout << "✓ 结果已保存到: " << output_path << std::endl;
    }
    
    // 显示结果
    try {
        cv::imshow("原始图像", orig_image);
        cv::imshow("XFeat 关键点检测", image_with_kpts);
        std::cout << "\n按任意键退出..." << std::endl;
        cv::waitKey(0);
    } catch (const cv::Exception& e) {
        std::cout << "⚠ 无GUI支持，结果已保存到文件" << std::endl;
    }
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <图像路径> [ONNX模型] [引擎文件] [Python输出目录]" << std::endl;
        std::cerr << "示例: " << argv[0] << " image.png xfeat.onnx xfeat_fp32.trt ../../tool/outputs" << std::endl;
        return 1;
    }
    
    std::string image_path = argv[1];
    std::string onnx_path = argc > 2 ? argv[2] : "../../weights/xfeat.onnx";
    std::string engine_path = argc > 3 ? argv[3] : "../../weights/xfeat_fp32.trt";
    std::string python_output_dir = argc > 4 ? argv[4] : "../../tool/outputs";
    
    std::cout << "=== XFeat TensorRT 完整推理流程 ===" << std::endl;
    std::cout << "图像路径: " << image_path << std::endl;
    std::cout << "ONNX模型: " << onnx_path << std::endl;
    std::cout << "引擎文件: " << engine_path << std::endl;
    std::cout << "Python输出: " << python_output_dir << std::endl;
    
    // 1. TensorRT 推理
    auto result = runTrtInference(image_path, onnx_path, engine_path);
    if (!result || !result->success) {
        std::cerr << "\n✗ 推理失败!" << std::endl;
        return 1;
    }
    
    // 2. 对比 TensorRT 特征图输出
    compareTrtOutputWithPython(
        result->d_m1_output, result->d_k1_output, result->d_h1_output,
        result->feat_h, result->feat_w, python_output_dir
    );
    
    // 3. 与 Python 输出对比
    compareWithPythonOutput(result->output, result->begin_h, result->begin_w, python_output_dir);
    
    // 4. 可视化
    cv::Mat orig_image = cv::imread(image_path);
    int orig_h = orig_image.rows;
    int orig_w = orig_image.cols;
    visualizeKeypoints(image_path, result->output, result->begin_h, result->begin_w, orig_h, orig_w);
    
    std::cout << "\n✓ 完整流程测试成功!" << std::endl;
    return 0;
}