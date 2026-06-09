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
// 主函数
// ============================================================================

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_dir> [engine] [ONNX] [output_dir]" << std::endl;
        std::cerr << "  image_dir:  EuRoC cam0/data directory\n";
        std::cerr << "  engine:     TensorRT engine file path (default: ../weights/xfeat_fp32.trt)\n";
        std::cerr << "  ONNX:       XFeat ONNX model path (only needed to build engine)\n";
        std::cerr << "  output_dir: visualization output directory\n";
        return 1;
    }

    std::string image_dir = argv[1];
    std::string engine_path = argc > 2 ? argv[2] : "../weights/xfeat_fp32.trt";
    std::string onnx_path = argc > 3 ? argv[3] : "../weights/xfeat.onnx";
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

    // 读取第一张图以确定尺寸
    std::string first_path = image_dir + "/" + image_files[0];
    cv::Mat first_img = cv::imread(first_path);
    if (first_img.empty()) {
        std::cerr << "Cannot load first image: " << first_path << std::endl;
        return 1;
    }
    int orig_h = first_img.rows, orig_w = first_img.cols;
    std::cout << "Image size: " << orig_w << "x" << orig_h << std::endl;

    // ========================================================================
    // 一次性初始化所有对象和缓冲区
    // ========================================================================

    // 1. 图像预处理器（所有帧尺寸相同，复用一个实例）
    ImagePreprocessor preprocessor(orig_h, orig_w, first_img.channels());

    // 2. TensorRT 引擎
    int target_h = (orig_h / 32) * 32;
    int target_w = (orig_w / 32) * 32;

    TrtInferenceConfig trt_config(
        1, target_h, target_w,
        256, 256, 1024, 1024,
        1ULL << 30, false, false
    );
    XFeatTrt xfeat_trt(trt_config);

    if (fileExists(engine_path)) {
        std::cout << "\nLoading engine from file: " << engine_path << std::endl;
        if (!xfeat_trt.LoadEngineFromFile(engine_path)) {
            std::cerr << "Failed to load engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
    } else {
        std::cout << "\nBuilding engine from ONNX: " << onnx_path << std::endl;
        if (!xfeat_trt.BuildEngineFromOnnx(onnx_path)) {
            std::cerr << "Failed to build engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
        if (!xfeat_trt.SaveEngineToFile(engine_path)) {
            std::cerr << "Failed to save engine: " << xfeat_trt.GetLastError() << std::endl;
            return 1;
        }
        std::cout << "Engine saved to: " << engine_path << std::endl;
    }

    int feat_h = xfeat_trt.GetFeatureSize().first;
    int feat_w = xfeat_trt.GetFeatureSize().second;
    std::cout << "Engine ready. Feature map: " << feat_w << "x" << feat_h << std::endl;

    // 3. 预分配 TRT 推理的输出缓冲区
    float *d_m1, *d_k1, *d_h1;
    cudaMalloc(&d_m1, 64 * feat_h * feat_w * sizeof(float));
    cudaMalloc(&d_k1, 65 * feat_h * feat_w * sizeof(float));
    cudaMalloc(&d_h1, 1 * feat_h * feat_w * sizeof(float));

    // 4. 后处理器
    PostProcessConfig post_config(
        1, feat_h, feat_w, target_h, target_w,
        4096, 0.1f, 1.0f, 1.0f, 1.0f
    );
    PostProcessor postprocessor(post_config);

    // 5. 双缓冲输出 — 交替作为 prev/cur，避免每帧重新分配
    XFeatOutput output_a, output_b;
    postprocessor.PrepareOutputBuffers(output_a);
    postprocessor.PrepareOutputBuffers(output_b);

    // 6. 匹配器 — 预分配 GPU 缓冲区（最大关键点数）
    int max_kpts = post_config.top_k * 2;
    BruteForceMatcher matcher(0.82f);
    matcher.PrepareGPU(max_kpts, max_kpts);

    // ========================================================================
    // 帧循环
    // ========================================================================

    double total_preprocess = 0, total_inference = 0;
    double total_postprocess = 0, total_matching = 0;
    double total_frame = 0;
    int frame_count = 0;

    cv::Mat prev_image;
    PreprocessConfig prev_preprocess_config(0, 0, 3);
    bool has_prev = false;
    double prev_detect_time = 0.0;
    bool use_output_a = true;  // 双缓冲交替标志

    std::cout << "\n=== Processing " << image_files.size() << " frames ===" << std::endl;

    for (size_t i = 0; i < image_files.size(); i++) {
        std::string image_path = image_dir + "/" + image_files[i];

        auto t0 = std::chrono::high_resolution_clock::now();

        // --- 读图 ---
        auto t_imread0 = std::chrono::high_resolution_clock::now();
        cv::Mat cur_image = cv::imread(image_path);
        auto t_imread1 = std::chrono::high_resolution_clock::now();
        double imread_time = std::chrono::duration<double, std::milli>(t_imread1 - t_imread0).count();

        if (cur_image.empty()) {
            std::cerr << "Skip frame " << i << ": " << image_path << std::endl;
            continue;
        }

        // --- 预处理 ---
        auto t_pre0 = std::chrono::high_resolution_clock::now();
        if (!preprocessor.preprocess(cur_image)) {
            std::cerr << "Preprocess failed: " << image_path << std::endl;
            continue;
        }
        auto t_pre1 = std::chrono::high_resolution_clock::now();

        // --- TRT 推理 ---
        auto t_inf0 = std::chrono::high_resolution_clock::now();
        if (!xfeat_trt.Inference(preprocessor.getOutput(), d_m1, d_k1, d_h1, 1)) {
            std::cerr << "Inference failed: " << image_path << std::endl;
            continue;
        }
        auto t_inf1 = std::chrono::high_resolution_clock::now();

        // --- 后处理（写入双缓冲中的当前输出） ---
        auto t_post0 = std::chrono::high_resolution_clock::now();
        XFeatOutput& cur_output = use_output_a ? output_a : output_b;
        postprocessor.PostProcessorTrt(d_m1, d_k1, d_h1, cur_output);
        auto t_post1 = std::chrono::high_resolution_clock::now();

        // 调整关键点坐标
        const PreprocessConfig& cur_config = preprocessor.getConfig();
        for (int k = 0; k < cur_output.num_keypoints; k++) {
            cur_output.keypoints[k * 2 + 0] += cur_config.begin_h;
            cur_output.keypoints[k * 2 + 1] += cur_config.begin_w;
        }

        frame_count++;

        double detect_time = std::chrono::duration<double, std::milli>(t_post1 - t_pre0).count();
        total_preprocess += std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
        total_inference += std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count();
        total_postprocess += std::chrono::duration<double, std::milli>(t_post1 - t_post0).count();

        // --- 匹配（需要上一帧） ---
        if (has_prev) {
            XFeatOutput& prev_output = use_output_a ? output_b : output_a;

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

            char time_buf[256];
            snprintf(time_buf, sizeof(time_buf),
                     "Imread: %.1f | Pre: %.1f | Inf: %.1f | Post: %.1f | Match: %.1f ms",
                     imread_time,
                     std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count(),
                     std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count(),
                     std::chrono::duration<double, std::milli>(t_post1 - t_post0).count(),
                     match_time);
            cv::putText(match_vis, time_buf, cv::Point(10, 55),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 100, 255), 2);

            std::string ts_prev = getTimestamp(image_files[i - 1]);
            std::string ts_cur = getTimestamp(image_files[i]);
            std::string out_name = output_dir + "/match_" + std::to_string(i - 1) + "_" +
                                   ts_prev.substr(0, 12) + "_" + ts_cur.substr(0, 12) + ".png";
            cv::imwrite(out_name, match_vis);

            if (frame_count % 50 == 0 || frame_count == 1) {
                std::cout << "  Frame " << (i - 1) << "->" << i
                          << " | kpts: " << prev_output.num_keypoints << "/" << cur_output.num_keypoints
                          << " | matches: " << match_result.size()
                          << " | total: " << frame_total << " ms"
                          << " | imread: " << imread_time << " ms"
                          << " | pre: " << std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count()
                          << " | inf: " << std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count()
                          << " | post: " << std::chrono::duration<double, std::milli>(t_post1 - t_post0).count()
                          << " | match: " << match_time << " ms" << std::endl;
            }
        }

        prev_image = cur_image;
        prev_preprocess_config = cur_config;
        prev_detect_time = detect_time;
        has_prev = true;
        use_output_a = !use_output_a;  // 切换双缓冲
    }

    // ========================================================================
    // 清理
    // ========================================================================

    // output_a 和 output_b 由 PrepareOutputBuffers 分配，会在析构时自动释放
    cudaFree(d_m1);
    cudaFree(d_k1);
    cudaFree(d_h1);

    // ========================================================================
    // 统计输出
    // ========================================================================

    int num_pairs = frame_count - 1;
    std::cout << "\n=== Timing Summary ===" << std::endl;
    std::cout << "Total frames processed: " << frame_count << std::endl;
    std::cout << "Total pairs matched:    " << num_pairs << std::endl;
    std::cout << "Visualizations saved to: " << output_dir << "/" << std::endl;

    if (num_pairs > 0) {
        double avg_matching = total_matching / num_pairs;
        double avg_frame = total_frame / num_pairs;
        double avg_preprocess = total_preprocess / frame_count;
        double avg_inference = total_inference / frame_count;
        double avg_postprocess = total_postprocess / frame_count;
        std::cout << "\nAverage per-frame timing:" << std::endl;
        std::cout << "  Preprocess:  " << avg_preprocess << " ms" << std::endl;
        std::cout << "  Inference:   " << avg_inference << " ms" << std::endl;
        std::cout << "  Postprocess:  " << avg_postprocess << " ms" << std::endl;
        std::cout << "  Matching:    " << avg_matching << " ms" << std::endl;
        std::cout << "  Frame-pair:  " << avg_frame << " ms" << std::endl;
        std::cout << "\nThroughput: " << (1000.0 / avg_frame) << " pairs/s" << std::endl;
    }

    std::cout << "\nPipeline completed" << std::endl;
    return 0;
}
