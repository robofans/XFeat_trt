#include "preprocess.h"
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <algorithm>
using namespace xfeat;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <图像路径>" << std::endl;
        return 1;
    }
    
    std::string image_path = argv[1];
    
    // 创建预处理器（EuRoC 分辨率：752x480）
    int input_h = 480;
    int input_w = 752;
    int dim = 1;
    std::cout << "初始化预处理器: " << input_w << " x " << input_h << " dim=" << dim << std::endl;
    ImagePreprocessor preprocessor(input_h, input_w, dim);

    const auto& config = preprocessor.getConfig();
    std::cout << "目标尺寸: " << config.target_w << " x " << config.target_h << std::endl;
    std::cout << "起始位置: begin_h=" << config.begin_h << ", begin_w=" << config.begin_w << std::endl;
    
    // 预处理图像
    std::cout << "\n正在加载并预处理图像: " << image_path << std::endl;
    if (!preprocessor.preprocess(image_path)) {
        std::cerr << "预处理失败" << std::endl;
        return 1;
    }
    
    // 获取输出数据指针
    float* d_output = preprocessor.getOutput();
    
    // 下载结果到 CPU 验证
    size_t output_size = config.target_h * config.target_w;
    std::vector<float> h_output(output_size);
    cudaMemcpy(h_output.data(), d_output, output_size * sizeof(float), cudaMemcpyDeviceToHost);
    
    // 统计信息
    float min_val = *std::min_element(h_output.begin(), h_output.end());
    float max_val = *std::max_element(h_output.begin(), h_output.end());
    float sum = std::accumulate(h_output.begin(), h_output.end(), 0.0f);
    float mean = sum / h_output.size();
    
    std::cout << "\n预处理结果统计:" << std::endl;
    std::cout << "  输出尺寸: " << config.target_w << "x" << config.target_h << std::endl;
    std::cout << "  最小值: " << min_val << std::endl;
    std::cout << "  最大值: " << max_val << std::endl;
    std::cout << "  平均值: " << mean << std::endl;
    
    // 保存可视化结果（Docker环境无GUI支持）
    cv::Mat output_img(config.target_h, config.target_w, CV_32F, h_output.data());
    cv::Mat vis_img;
    output_img.convertTo(vis_img, CV_8U);
    
    // 绘制边界框显示裁剪区域
    cv::rectangle(vis_img,
                  cv::Point(0, 0),
                  cv::Point(config.target_w-1, config.target_h-1),
                  cv::Scalar(255), 2);
    
    std::string output_path = "preprocessed_output.png";
    if (cv::imwrite(output_path, vis_img)) {
        std::cout << "\n✓ 可视化结果已保存到: " << output_path << std::endl;
    } else {
        std::cerr << "✗ 保存可视化结果失败" << std::endl;
    }
    
    std::cout << "\n✓ 预处理测试完成!" << std::endl;
    return 0;
}