#include "xfeat_trt.h"
#include "preprocess.h"
#include "post_processing.h"
#include "match.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <dirent.h>
#include <vector>
#include <algorithm>
#include <string>
#include <chrono>
#include <numeric>
#include <sstream>

using namespace xfeat;

// ============================================================================
// 辅助函数
// ============================================================================

bool fileExists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0);
}

bool dirExists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0 && S_ISDIR(buffer.st_mode));
}

void makeDir(const std::string& path) {
    mkdir(path.c_str(), 0755);
}

std::vector<std::string> listImages(const std::string& dir_path) {
    std::vector<std::string> images;
    DIR* dir = opendir(dir_path.c_str());
    if (!dir) {
        std::cerr << "Cannot open directory: " << dir_path << std::endl;
        return images;
    }
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name.size() >= 4 && (name.substr(name.size() - 4) == ".png" || name.substr(name.size() - 4) == ".jpg")) {
            images.push_back(name);
        }
    }
    closedir(dir);
    std::sort(images.begin(), images.end());
    return images;
}

std::string getTimestamp(const std::string& filename) {
    size_t dot = filename.find_last_of('.');
    return filename.substr(0, dot);
}

// ============================================================================
// 单张图像处理
// ============================================================================

bool ProcessImage(const std::string& image_path,
                  XFeatTrt& xfeat_trt,
                  XFeatOutput& output,
                  cv::Mat& orig_image,
                  PreprocessConfig& preprocess_config_out) {
    orig_image = cv::imread(image_path);
    if (orig_image.empty()) {
        std::cerr << "Cannot load: " << image_path << std::endl;
        return false;
    }

    int orig_h = orig_image.rows;
    int orig_w = orig_image.cols;

    ImagePreprocessor preprocessor(orig_h, orig_w, orig_image.channels());
    if (!preprocessor.preprocess(orig_image)) {
        std::cerr << "Preprocess failed: " << image_path << std::endl;
        return false;
    }
    preprocess_config_out = preprocessor.getConfig();

    int feat_h = xfeat_trt.GetFeatureSize().first;
    int feat_w = xfeat_trt.GetFeatureSize().second;

    float* d_m1, *d_k1, *d_h1;
    size_t m1_size = 64 * feat_h * feat_w * sizeof(float);
    size_t k1_size = 65 * feat_h * feat_w * sizeof(float);
    size_t h1_size = 1 * feat_h * feat_w * sizeof(float);

    cudaMalloc(&d_m1, m1_size);
    cudaMalloc(&d_k1, k1_size);
    cudaMalloc(&d_h1, h1_size);

    float* d_input = preprocessor.getOutput();
    if (!xfeat_trt.Inference(d_input, d_m1, d_k1, d_h1, 1)) {
        std::cerr << "Inference failed: " << image_path << std::endl;
        cudaFree(d_m1); cudaFree(d_k1); cudaFree(d_h1);
        return false;
    }

    int target_h = preprocess_config_out.target_h;
    int target_w = preprocess_config_out.target_w;

    PostProcessConfig post_config(
        1, feat_h, feat_w, target_h, target_w,
        4096, 0.1f, 1.0f, 1.0f, 1.0f
    );
    PostProcessor postprocessor(post_config);
    postprocessor.PostProcessorTrt(d_m1, d_k1, d_h1, output);

    cudaFree(d_m1); cudaFree(d_k1); cudaFree(d_h1);
    return true;
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_dir> [ONNX] [engine] [output_dir]" << std::endl;
        std::cerr << "  image_dir:  EuRoC cam0/data directory\n";
        std::cerr << "  ONNX:       XFeat ONNX model path\n";
        std::cerr << "  engine:     TensorRT engine file path\n";
        std::cerr << "  output_dir: visualization output directory\n";
        return 1;
    }

    std::string image_dir = argv[1];
    std::string onnx_path = argc > 2 ? argv[2] : "../weights/xfeat.onnx";
    std::string engine_path = argc > 3 ? argv[3] : "../weights/xfeat_fp32.trt";
    std::string output_dir = argc > 4 ? argv[4] : "../pipeline_output";

    if (!dirExists(image_dir)) {
        std::cerr << "Image directory does not exist: " << image_dir << std::endl;
        return 1;
    }

    std::cout << "=== XFeat TensorRT Pipeline ===" << std::endl;
    std::cout << "Image dir: " << image_dir << std::endl;
    std::cout << "ONNX:      " << onnx_path << std::endl;
    std::cout << "Engine:    " << engine_path << std::endl;
    std::cout << "Output:    " << output_dir << std::endl;

    // 获取图像列表
    std::vector<std::string> image_files = listImages(image_dir);
    if (image_files.empty()) {
        std::cerr << "No images found in directory" << std::endl;
        return 1;
    }
    std::cout << "\nFound " << image_files.size() << " images" << std::endl;

    // 创建输出目录
    makeDir(output_dir);

    // 初始化 TensorRT 引擎（仅一次）
    std::cout << "\nInitializing TensorRT engine..." << std::endl;

    // 先读取第一张图以确定尺寸
    std::string first_path = image_dir + "/" + image_files[0];
    cv::Mat first_img = cv::imread(first_path);
    if (first_img.empty()) {
        std::cerr << "Cannot load first image: " << first_path << std::endl;
        return 1;
    }
    int orig_h = first_img.rows, orig_w = first_img.cols;
    std::cout << "Image size: " << orig_w << "x" << orig_h << std::endl;

    // 计算目标尺寸
    int target_h = (orig_h / 32) * 32;
    int target_w = (orig_w / 32) * 32;

    TrtInferenceConfig trt_config(
        1, target_h, target_w,
        256, 256, 1024, 1024,
        1ULL << 30, false, false
    );
    XFeatTrt xfeat_trt(trt_config);

    if (fileExists(engine_path)) {
        std::cout << "Loading engine from file: " << engine_path << std::endl;
        if (!xfeat_trt.LoadEngineFromFile(engine_path)) {
            std::cerr << "Failed to load engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
    } else {
        std::cout << "Building engine from ONNX: " << onnx_path << std::endl;
        if (!xfeat_trt.BuildEngineFromOnnx(onnx_path)) {
            std::cerr << "Failed to build engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
        // 保存 engine 到文件，下次直接加载
        if (!xfeat_trt.SaveEngineToFile(engine_path)) {
            std::cerr << "Failed to save engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
        std::cout << "Engine saved to: " << engine_path << std::endl;
    }

    int feat_h = xfeat_trt.GetFeatureSize().first;
    int feat_w = xfeat_trt.GetFeatureSize().second;
    std::cout << "Engine ready. Feature map: " << feat_w << "x" << feat_h << std::endl;

    // 累计计时
    double total_preprocess = 0, total_inference = 0;
    double total_postprocess = 0, total_matching = 0;
    double total_frame = 0;
    int frame_count = 0;

    BruteForceMatcher matcher(0.82f);

    // 保存上一帧结果
    XFeatOutput prev_output;
    cv::Mat prev_image;
    PreprocessConfig prev_preprocess_config(0, 0, 3);
    bool has_prev = false;
    double prev_detect_time = 0.0;

    std::cout << "\n=== Processing " << image_files.size() << " frames ===" << std::endl;
    std::cout << "Processing consecutive pairs..." << std::endl;

    for (size_t i = 0; i < image_files.size(); i++) {
        std::string image_path = image_dir + "/" + image_files[i];

        // --- 处理当前帧 ---
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat cur_image;
        PreprocessConfig cur_preprocess_config(0, 0, 3);
        XFeatOutput cur_output;

        // Preprocess (包含 image load)
        auto t_pre0 = std::chrono::high_resolution_clock::now();
        if (!ProcessImage(image_path, xfeat_trt, cur_output, cur_image, cur_preprocess_config)) {
            std::cerr << "Skip frame " << i << ": " << image_path << std::endl;
            continue;
        }
        auto t_pre1 = std::chrono::high_resolution_clock::now();

        // 后处理已在 ProcessImage 中完成
        // 这里只统计时序
        auto t_post1 = std::chrono::high_resolution_clock::now();

        // 调整关键点坐标
        for (int k = 0; k < cur_output.num_keypoints; k++) {
            cur_output.keypoints[k * 2 + 0] += cur_preprocess_config.begin_h;
            cur_output.keypoints[k * 2 + 1] += cur_preprocess_config.begin_w;
        }

        frame_count++;

        double detect_time = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

        // --- 如果有上一帧，执行匹配 ---
        if (has_prev) {
            auto t_match0 = std::chrono::high_resolution_clock::now();

            MatchResult match_result;
            matcher.MatchGPU(prev_output.descriptors, prev_output.num_keypoints,
                          cur_output.descriptors, cur_output.num_keypoints,
                          match_result);

            auto t_match1 = std::chrono::high_resolution_clock::now();

            double match_time = std::chrono::duration<double, std::milli>(t_match1 - t_match0).count();

            double frame_total = std::chrono::duration<double, std::milli>(t_match1 - t0).count();

            total_matching += match_time;
            total_frame += frame_total;

            // 可视化
            cv::Mat match_vis;
            VisualizeMatches(prev_image, cur_image,
                           prev_output.keypoints, cur_output.keypoints,
                           match_result, match_vis, 100);

            // 在图像上叠加耗时信息
            char time_buf[128];
            snprintf(time_buf, sizeof(time_buf),
                     "Detect: %.1f / %.1f ms  |  Match: %.1f ms",
                     prev_detect_time, detect_time, match_time);
            cv::putText(match_vis, time_buf, cv::Point(10, 55),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);

            // 限制绘制匹配数量
            std::string ts_prev = getTimestamp(image_files[i - 1]);
            std::string ts_cur = getTimestamp(image_files[i]);
            std::string out_name = output_dir + "/match_" + std::to_string(i - 1) + "_" +
                                   ts_prev.substr(0, 12) + "_" + ts_cur.substr(0, 12) + ".png";
            cv::imwrite(out_name, match_vis);

            if ((frame_count) % 50 == 0 || frame_count == 1) {
                std::cout << "  Frame " << (i - 1) << "->" << i
                          << " | kpts: " << prev_output.num_keypoints << "/" << cur_output.num_keypoints
                          << " | matches: " << match_result.size()
                          << " | time: " << frame_total << " ms" << std::endl;
            }
        }

        // 交换: 当前帧 -> 上一帧 (XFeatOutput 禁止拷贝，手动逐字段转移所有权)
        if (has_prev) {
            delete[] prev_output.keypoints;
            delete[] prev_output.scores;
            delete[] prev_output.descriptors;
            cudaFree(prev_output.d_keypoints_int);
            cudaFree(prev_output.d_keypoints_float);
            cudaFree(prev_output.d_scores);
            cudaFree(prev_output.d_descriptors);
        }

        prev_output.keypoints       = cur_output.keypoints;
        prev_output.scores          = cur_output.scores;
        prev_output.descriptors     = cur_output.descriptors;
        prev_output.num_keypoints   = cur_output.num_keypoints;
        prev_output.d_keypoints_int   = cur_output.d_keypoints_int;
        prev_output.d_keypoints_float = cur_output.d_keypoints_float;
        prev_output.d_scores          = cur_output.d_scores;
        prev_output.d_descriptors     = cur_output.d_descriptors;

        // 清空 cur_output，防止其析构时释放已转移的指针
        cur_output.keypoints       = nullptr;
        cur_output.scores          = nullptr;
        cur_output.descriptors     = nullptr;
        cur_output.num_keypoints   = 0;
        cur_output.d_keypoints_int   = nullptr;
        cur_output.d_keypoints_float = nullptr;
        cur_output.d_scores          = nullptr;
        cur_output.d_descriptors     = nullptr;

        prev_image = cur_image;
        prev_preprocess_config = cur_preprocess_config;
        prev_detect_time = detect_time;
        has_prev = true;
    }

    // 清理最后一帧
    if (has_prev) {
        delete[] prev_output.keypoints;
        delete[] prev_output.scores;
        delete[] prev_output.descriptors;
        cudaFree(prev_output.d_keypoints_int);
        cudaFree(prev_output.d_keypoints_float);
        cudaFree(prev_output.d_scores);
        cudaFree(prev_output.d_descriptors);
    }

    // ======== 统计输出 ========
    int num_pairs = frame_count - 1;
    std::cout << "\n=== Timing Summary ===" << std::endl;
    std::cout << "Total frames processed: " << frame_count << std::endl;
    std::cout << "Total pairs matched:    " << num_pairs << std::endl;
    std::cout << "Visualizations saved to: " << output_dir << "/" << std::endl;

    if (num_pairs > 0) {
        double avg_matching = total_matching / num_pairs;
        double avg_frame = total_frame / num_pairs;
        std::cout << "\nAverage matching time: " << avg_matching << " ms" << std::endl;
        std::cout << "Average frame-pair time: " << avg_frame << " ms" << std::endl;
        std::cout << "Throughput: " << (1000.0 / avg_frame) << " pairs/s" << std::endl;
    }

    std::cout << "\nPipeline completed" << std::endl;
    return 0;
}
