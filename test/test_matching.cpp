#include "xfeat_trt.h"
#include "preprocess.h"
#include "post_processing.h"
#include "match.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sys/stat.h>

using namespace xfeat;
// ./test_matching ../../data/mav0/cam0/data/1403715273262142976.png ../../data/mav0/cam0/data/1403715273312143104.png
// 辅助函数: 检查文件是否存在
bool fileExists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0);
}

// 处理单张图像并返回结果
bool ProcessImage(const std::string& image_path,
                  const std::string& engine_path,
                  const std::string& onnx_path,
                  XFeatOutput& output,
                  cv::Mat& orig_image,
                  PreprocessConfig& preprocess_config) {
    
    // 加载图像
    orig_image = cv::imread(image_path);
    if (orig_image.empty()) {
        std::cerr << "✗ 无法读取图像: " << image_path << std::endl;
        return false;
    }
    
    int orig_h = orig_image.rows;
    int orig_w = orig_image.cols;
    std::cout << "  原始图像尺寸: " << orig_w << "x" << orig_h << std::endl;
    
    // 图像预处理
    ImagePreprocessor preprocessor(orig_h, orig_w, orig_image.channels());
    if (!preprocessor.preprocess(orig_image)) {
        std::cerr << "✗ 预处理失败" << std::endl;
        return false;
    }
    
    preprocess_config = preprocessor.getConfig();
    int target_h = preprocess_config.target_h;
    int target_w = preprocess_config.target_w;
    
    std::cout << "  目标尺寸: " << target_w << "x" << target_h << std::endl;
    
    // 创建/加载 TensorRT 引擎
    TrtInferenceConfig trt_config(
        1,           // max_batch_size
        target_h,    // height
        target_w,    // width
        256, 256,    // min h, w
        1024, 1024,  // max h, w
        1ULL << 30,  // 1GB workspace
        false,       // fp16_mode (使用FP32)
        false        // int8_mode
    );
    
    XFeatTrt xfeat_trt(trt_config);
    
    // 尝试加载已有引擎
    if (fileExists(engine_path)) {
        std::cout << "  从文件加载引擎: " << engine_path << std::endl;
        if (!xfeat_trt.LoadEngineFromFile(engine_path)) {
            std::cerr << "✗ 加载引擎失败: " << xfeat_trt.GetLastError() << std::endl;
            return false;
        }
    } else {
        std::cout << "  从ONNX构建引擎: " << onnx_path << std::endl;
        if (!xfeat_trt.BuildEngineFromOnnx(onnx_path)) {
            std::cerr << "✗ 构建引擎失败: " << xfeat_trt.GetLastError() << std::endl;
            return false;
        }
        // 保存引擎
        xfeat_trt.SaveEngineToFile(engine_path);
    }
    
    // 获取特征图尺寸
    auto [feat_h, feat_w] = xfeat_trt.GetFeatureSize();
    
    // 分配输出缓冲区
    float* d_m1_output;
    float* d_k1_output;
    float* d_h1_output;
    
    size_t m1_size = 1 * 64 * feat_h * feat_w * sizeof(float);
    size_t k1_size = 1 * 65 * feat_h * feat_w * sizeof(float);
    size_t h1_size = 1 * 1 * feat_h * feat_w * sizeof(float);
    
    cudaMalloc(&d_m1_output, m1_size);
    cudaMalloc(&d_k1_output, k1_size);
    cudaMalloc(&d_h1_output, h1_size);
    
    // 执行推理
    float* d_input = preprocessor.getOutput();
    if (!xfeat_trt.Inference(d_input, d_m1_output, d_k1_output, d_h1_output, 1)) {
        std::cerr << "✗ 推理失败: " << xfeat_trt.GetLastError() << std::endl;
        cudaFree(d_m1_output);
        cudaFree(d_k1_output);
        cudaFree(d_h1_output);
        return false;
    }
    
    // 后处理
    float rw1 = 1.;
    float rh1 = 1.;
    
    PostProcessConfig post_config(
        1,          // batch_size
        feat_h,     // feature_h
        feat_w,     // feature_w
        target_h,     // orig_h
        target_w,     // orig_w
        4096,       // top_k
        0.25f,      // detection_threshold
        1.0f,       // softmax_temp
        rw1,        // rw1
        rh1         // rh1
    );
    
    PostProcessor postprocessor(post_config);
    postprocessor.PostProcessorTrt(d_m1_output, d_k1_output, d_h1_output, output);
    
    std::cout << "  检测到 " << output.num_keypoints << " 个关键点" << std::endl;
    
    // 清理
    cudaFree(d_m1_output);
    cudaFree(d_k1_output);
    cudaFree(d_h1_output);
    
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "用法: " << argv[0] << " <图像1路径> <图像2路径> [ONNX模型路径] [引擎文件路径]" << std::endl;
        std::cerr << "示例: " << argv[0] << " img1.png img2.png xfeat.onnx xfeat_fp32.trt" << std::endl;
        return 1;
    }
    
    std::string image1_path = argv[1];
    std::string image2_path = argv[2];
    std::string onnx_path = argc > 3 ? argv[3] : "../../weights/xfeat.onnx";
    std::string engine_path = argc > 4 ? argv[4] : "../../weights/xfeat_fp32.trt";
    
    std::cout << "=== XFeat TensorRT 双图暴力匹配 ===" << std::endl;
    std::cout << "图像1: " << image1_path << std::endl;
    std::cout << "图像2: " << image2_path << std::endl;
    std::cout << "ONNX模型: " << onnx_path << std::endl;
    std::cout << "引擎文件: " << engine_path << std::endl;
    
    // ========== 处理第一张图像 ==========
    std::cout << "\n[1/3] 处理第一张图像..." << std::endl;
    XFeatOutput output1;
    cv::Mat img1;
    PreprocessConfig preprocess_config1(0, 0, 3);
    
    if (!ProcessImage(image1_path, engine_path, onnx_path,
                      output1, img1, preprocess_config1)) {
        std::cerr << "✗ 处理第一张图像失败" << std::endl;
        return 1;
    }
    
    // ========== 处理第二张图像 ==========
    std::cout << "\n[2/3] 处理第二张图像..." << std::endl;
    XFeatOutput output2;
    cv::Mat img2;
    PreprocessConfig preprocess_config2(0, 0, 3);
    
    if (!ProcessImage(image2_path, engine_path, onnx_path,
                      output2, img2, preprocess_config2)) {
        std::cerr << "✗ 处理第二张图像失败" << std::endl;
        return 1;
    }
    
    // ========== 暴力匹配 ==========
    std::cout << "\n[3/3] 执行暴力匹配..." << std::endl;
    
    // 调整关键点坐标（加上预处理偏移）
    for (int i = 0; i < output1.num_keypoints; i++) {
        output1.keypoints[i * 2 + 0] += preprocess_config1.begin_h;
        output1.keypoints[i * 2 + 1] += preprocess_config1.begin_w;
    }
    for (int i = 0; i < output2.num_keypoints; i++) {
        output2.keypoints[i * 2 + 0] += preprocess_config2.begin_h;
        output2.keypoints[i * 2 + 1] += preprocess_config2.begin_w;
    }
    
    // 执行暴力匹配
    BruteForceMatcher matcher(0.92f);  // 余弦相似度阈值 0.82
    MatchResult match_result;
    
    matcher.Match(output1.descriptors, output1.num_keypoints,
                  output2.descriptors, output2.num_keypoints,
                  match_result);
    
    std::cout << "\n匹配结果:" << std::endl;
    std::cout << "  图1关键点: " << output1.num_keypoints << std::endl;
    std::cout << "  图2关键点: " << output2.num_keypoints << std::endl;
    std::cout << "  匹配对数: " << match_result.size() << std::endl;
    
    // ========== 可视化结果 ==========
    std::cout << "\n[4/4] 可视化匹配结果..." << std::endl;
    
    cv::Mat match_vis;
    VisualizeMatches(img1, img2, 
                     output1.keypoints, output2.keypoints,
                     match_result, match_vis, 200);
    
    // 保存结果
    std::string output_path = "matching_result.png";
    if (cv::imwrite(output_path, match_vis)) {
        std::cout << "✓ 匹配结果已保存到: " << output_path << std::endl;
    }
    
    // 显示结果
    try {
        cv::imshow("XFeat 暴力匹配结果", match_vis);
        std::cout << "\n按任意键退出..." << std::endl;
        cv::waitKey(0);
    } catch (const cv::Exception& e) {
        std::cout << "⚠ 无GUI支持,结果已保存到文件" << std::endl;
    }
    
    std::cout << "\n✓ 双图暴力匹配测试成功!" << std::endl;
    return 0;
}