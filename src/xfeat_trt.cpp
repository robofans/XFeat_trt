#include "xfeat_trt.h"
#include <fstream>
#include <iostream>
#include <sstream>

// TensorRT 插件支持
#include <NvInferPlugin.h>

// =============================================================================
// 日志回调类
// =============================================================================

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // 只记录警告及以上级别的日志
        if (severity <= Severity::kWARNING) {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};

// 全局日志器
static TrtLogger g_logger;

// =============================================================================
// 构造函数和析构函数
// =============================================================================

XFeatTrt::XFeatTrt(const TrtInferenceConfig& config)
    : config_(config),
      engine_(nullptr),
      context_(nullptr),
      stream_(nullptr),
      input_binding_idx_(-1),
      m1_binding_idx_(-1),
      k1_binding_idx_(-1),
      h1_binding_idx_(-1) {
    
    // 初始化缓冲区指针为 nullptr
    buffers_.input = nullptr;
    buffers_.m1_output = nullptr;
    buffers_.k1_output = nullptr;
    buffers_.h1_output = nullptr;
    
    // 创建 CUDA 流
    cudaStreamCreate(&stream_);
    
    // 初始化 TensorRT 插件（用于反序列化包含自定义插件的引擎）
    initLibNvInferPlugins(&g_logger, "");
}

XFeatTrt::~XFeatTrt() {
    // 释放缓冲区
    FreeBuffers();
    
    // 释放 CUDA 流
    if (stream_) {
        cudaStreamDestroy(stream_);
    }
    
    // 释放 TensorRT 对象
    if (context_) {
        delete context_;
    }
    if (engine_) {
        delete engine_;
    }
}

// =============================================================================
// 从 ONNX 构建引擎
// =============================================================================

bool XFeatTrt::BuildEngineFromOnnx(const std::string& onnx_path) {
    // 创建构建器
    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(g_logger);
    if (!builder) {
        SetError("Failed to create TensorRT builder");
        return false;
    }
    
    // 创建网络定义
    const auto explicit_batch = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    nvinfer1::INetworkDefinition* network = builder->createNetworkV2(explicit_batch);
    if (!network) {
        SetError("Failed to create network definition");
        delete builder;
        return false;
    }
    
    // 创建 ONNX 解析器
    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, g_logger);
    if (!parser) {
        SetError("Failed to create ONNX parser");
        delete network;
        delete builder;
        return false;
    }
    
    // 解析 ONNX 文件
    std::cout << "Parsing ONNX file: " << onnx_path << std::endl;
    if (!parser->parseFromFile(onnx_path.c_str(), 
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::stringstream ss;
        ss << "Failed to parse ONNX file: " << onnx_path;
        SetError(ss.str());
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    // 检查输入输出
    std::cout << "Network inputs: " << network->getNbInputs() << std::endl;
    std::cout << "Network outputs: " << network->getNbOutputs() << std::endl;
    
    for (int i = 0; i < network->getNbInputs(); i++) {
        auto* input = network->getInput(i);
        auto dims = input->getDimensions();
        std::cout << "  Input[" << i << "]: " << input->getName() << " shape=(";
        for (int j = 0; j < dims.nbDims; j++) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << ")" << std::endl;
    }
    
    for (int i = 0; i < network->getNbOutputs(); i++) {
        auto* output = network->getOutput(i);
        auto dims = output->getDimensions();
        std::cout << "  Output[" << i << "]: " << output->getName() << " shape=(";
        for (int j = 0; j < dims.nbDims; j++) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << ")" << std::endl;
    }
    
    // 创建构建配置
    nvinfer1::IBuilderConfig* build_config = builder->createBuilderConfig();
    if (!build_config) {
        SetError("Failed to create builder config");
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    // 设置最大工作空间大小
    build_config->setMaxWorkspaceSize(config_.max_workspace_size);
    
    // 设置 FP16 模式
    if (config_.fp16_mode) {
        std::cout << "Enabling FP16 mode" << std::endl;
        if (!builder->platformHasFastFp16()) {
            std::cout << "Warning: Platform does not support fast FP16" << std::endl;
        }
        build_config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }
    
    // 设置 INT8 模式
    if (config_.int8_mode) {
        std::cout << "Enabling INT8 mode" << std::endl;
        if (!builder->platformHasFastInt8()) {
            std::cout << "Warning: Platform does not support fast INT8" << std::endl;
        }
        build_config->setFlag(nvinfer1::BuilderFlag::kINT8);
        
        // TODO: 设置 INT8 校准器（如果需要）
        // build_config->setInt8Calibrator(calibrator);
    }
    
    // 设置动态形状优化配置文件
    auto* profile = builder->createOptimizationProfile();
    if (!profile) {
        SetError("Failed to create optimization profile");
        delete build_config;
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    // 假设输入名称为 "input"（根据实际 ONNX 模型调整）
    const char* input_name = "input";
    if (network->getNbInputs() > 0) {
        input_name = network->getInput(0)->getName();
    }
    
    // 设置形状 (NCHW格式，通道数为1，固定尺寸)
    // 使用固定的input_height和input_width，确保与ONNX模型匹配
    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMIN,
        nvinfer1::Dims4{1, 1, config_.input_height, config_.input_width});
    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kOPT,
        nvinfer1::Dims4{1, 1, config_.input_height, config_.input_width});
    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMAX,
        nvinfer1::Dims4{config_.max_batch_size, 1, config_.input_height, config_.input_width});
    
    build_config->addOptimizationProfile(profile);
    
    // 构建引擎
    std::cout << "Building TensorRT engine..." << std::endl;
    engine_ = builder->buildEngineWithConfig(*network, *build_config);
    if (!engine_) {
        SetError("Failed to build TensorRT engine");
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    std::cout << "Engine built successfully!" << std::endl;
    
    // 创建执行上下文
    context_ = engine_->createExecutionContext();
    if (!context_) {
        SetError("Failed to create execution context");
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    // 获取绑定索引
    for (int i = 0; i < engine_->getNbBindings(); i++) {
        const char* name = engine_->getBindingName(i);
        std::string binding_name(name ? name : "");
        
        if (binding_name.find("input") != std::string::npos || 
            engine_->bindingIsInput(i)) {
            input_binding_idx_ = i;
            std::cout << "Input binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("feats") != std::string::npos) {
            m1_binding_idx_ = i;
            std::cout << "M1(feats) output binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("keypoints") != std::string::npos) {
            k1_binding_idx_ = i;
            std::cout << "K1(keypoints) output binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("heatmap") != std::string::npos) {
            h1_binding_idx_ = i;
            std::cout << "H1(heatmap) output binding[" << i << "]: " << binding_name << std::endl;
        } else {
            std::cout << "Unknown binding[" << i << "]: " << binding_name << std::endl;
        }
    }
    
    // 分配缓冲区
    if (!AllocateBuffers()) {
        delete parser;
        delete network;
        delete builder;
        return false;
    }
    
    // 清理构建时使用的临时对象（引擎和上下文已经创建，不再需要这些）
    // 注意：删除顺序必须是 parser -> network -> builder
    delete parser;
    parser = nullptr;
    delete network;
    network = nullptr;
    delete builder;
    builder = nullptr;
    
    std::cout << "TensorRT engine initialization completed successfully!" << std::endl;
    return true;
}

// =============================================================================
// 从文件加载引擎
// =============================================================================

bool XFeatTrt::LoadEngineFromFile(const std::string& engine_path) {
    // 打开引擎文件
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::stringstream ss;
        ss << "Failed to open engine file: " << engine_path;
        SetError(ss.str());
        return false;
    }
    
    // 读取文件内容
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();
    
    std::cout << "Loading engine from: " << engine_path 
              << " (" << size / 1024 / 1024 << " MB)" << std::endl;
    
    // 反序列化引擎
    engine_ = nvinfer1::createInferRuntime(g_logger)->deserializeCudaEngine(
        engine_data.data(), size);
    if (!engine_) {
        SetError("Failed to deserialize engine");
        return false;
    }
    
    // 创建执行上下文
    context_ = engine_->createExecutionContext();
    if (!context_) {
        SetError("Failed to create execution context");
        return false;
    }
    
    // 获取绑定索引
    for (int i = 0; i < engine_->getNbBindings(); i++) {
        const char* name = engine_->getBindingName(i);
        std::string binding_name(name ? name : "");
        
        if (engine_->bindingIsInput(i)) {
            input_binding_idx_ = i;
            std::cout << "Input binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("feats") != std::string::npos) {
            m1_binding_idx_ = i;
            std::cout << "M1(feats) output binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("keypoints") != std::string::npos) {
            k1_binding_idx_ = i;
            std::cout << "K1(keypoints) output binding[" << i << "]: " << binding_name << std::endl;
        } else if (binding_name.find("heatmap") != std::string::npos) {
            h1_binding_idx_ = i;
            std::cout << "H1(heatmap) output binding[" << i << "]: " << binding_name << std::endl;
        } else {
            std::cout << "Unknown binding[" << i << "]: " << binding_name << std::endl;
        }
    }
    
    // 分配缓冲区
    if (!AllocateBuffers()) {
        return false;
    }
    
    std::cout << "Engine loaded successfully!" << std::endl;
    return true;
}

// =============================================================================
// 保存引擎到文件
// =============================================================================

bool XFeatTrt::SaveEngineToFile(const std::string& engine_path) const {
    if (!engine_) {
        SetError("Engine is not built");
        return false;
    }
    
    // 序列化引擎
    nvinfer1::IHostMemory* serialized_engine = engine_->serialize();
    if (!serialized_engine) {
        SetError("Failed to serialize engine");
        return false;
    }
    
    // 保存到文件
    std::ofstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::stringstream ss;
        ss << "Failed to create engine file: " << engine_path;
        SetError(ss.str());
        delete serialized_engine;
        return false;
    }
    
    file.write(static_cast<const char*>(serialized_engine->data()), 
               serialized_engine->size());
    file.close();
    
    std::cout << "Engine saved to: " << engine_path 
              << " (" << serialized_engine->size() / 1024 / 1024 << " MB)" << std::endl;
    
    delete serialized_engine;
    return true;
}

// =============================================================================
// 执行推理
// =============================================================================

bool XFeatTrt::Inference(const float* input_data,
                         float* m1_output,
                         float* k1_output,
                         float* h1_output,
                         int batch_size) {
    if (!IsEngineReady()) {
        SetError("Engine is not ready");
        return false;
    }
    
    if (batch_size > config_.max_batch_size) {
        std::stringstream ss;
        ss << "Batch size " << batch_size << " exceeds maximum " << config_.max_batch_size;
        SetError(ss.str());
        return false;
    }
    
    // 设置动态批次大小（如果支持）
    if (engine_->isShapeBinding(input_binding_idx_)) {
        context_->setBindingDimensions(input_binding_idx_,
            nvinfer1::Dims4{batch_size, 1, config_.input_height, config_.input_width});
    }
    
    // 计算数据大小 (通道数为1)
    size_t input_size = batch_size * 1 * config_.input_height * config_.input_width * sizeof(float);
    size_t m1_size = batch_size * 64 * (config_.input_height / 8) * (config_.input_width / 8) * sizeof(float);
    size_t k1_size = batch_size * 65 * (config_.input_height / 8) * (config_.input_width / 8) * sizeof(float);
    size_t h1_size = batch_size * 1 * (config_.input_height / 8) * (config_.input_width / 8) * sizeof(float);
    
    // 拷贝输入数据到设备
    cudaMemcpyAsync(buffers_.input, input_data, input_size, cudaMemcpyHostToDevice, stream_);
    
    // 执行推理 - 根据绑定索引设置正确的指针数组
    // 引擎有4个绑定: input, feats, heatmap, keypoints
    void* bindings[4] = {nullptr, nullptr, nullptr, nullptr};
    bindings[input_binding_idx_] = buffers_.input;
    bindings[m1_binding_idx_] = buffers_.m1_output;
    bindings[k1_binding_idx_] = buffers_.k1_output;
    bindings[h1_binding_idx_] = buffers_.h1_output;
    
    if (!context_->enqueueV2(bindings, stream_, nullptr)) {
        SetError("Inference failed");
        return false;
    }
    
    // 拷贝输出数据到主机
    cudaMemcpyAsync(m1_output, buffers_.m1_output, m1_size, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(k1_output, buffers_.k1_output, k1_size, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h1_output, buffers_.h1_output, h1_size, cudaMemcpyDeviceToHost, stream_);
    
    // 同步等待完成
    cudaStreamSynchronize(stream_);
    
    return true;
}

// =============================================================================
// 分配和释放缓冲区
// =============================================================================

bool XFeatTrt::AllocateBuffers() {
    if (!engine_) {
        SetError("Engine is not initialized");
        return false;
    }
    
    // 获取绑定维度并分配内存
    for (int i = 0; i < engine_->getNbBindings(); i++) {
        auto dims = engine_->getBindingDimensions(i);
        size_t size = 1;
        for (int j = 0; j < dims.nbDims; j++) {
            // 对于动态维度，使用最大批次大小
            if (dims.d[j] < 0) {
                if (j == 0) size *= config_.max_batch_size;
                else if (j == 2) size *= config_.max_input_height;
                else if (j == 3) size *= config_.max_input_width;
            } else {
                size *= dims.d[j];
            }
        }
        size *= sizeof(float);  // 假设数据类型为 float32
        
        void* buffer;
        cudaError_t err = cudaMalloc(&buffer, size);
        if (err != cudaSuccess) {
            std::stringstream ss;
            ss << "Failed to allocate device memory for binding " << i 
               << ": " << cudaGetErrorString(err);
            SetError(ss.str());
            FreeBuffers();
            return false;
        }
        
        // 根据绑定索引设置对应的缓冲区指针
        if (i == input_binding_idx_) {
            buffers_.input = static_cast<float*>(buffer);
            std::cout << "Allocated input buffer: " << size / 1024 / 1024 << " MB" << std::endl;
        } else if (i == m1_binding_idx_) {
            buffers_.m1_output = static_cast<float*>(buffer);
            std::cout << "Allocated M1 output buffer: " << size / 1024 / 1024 << " MB" << std::endl;
        } else if (i == k1_binding_idx_) {
            buffers_.k1_output = static_cast<float*>(buffer);
            std::cout << "Allocated K1 output buffer: " << size / 1024 / 1024 << " MB" << std::endl;
        } else if (i == h1_binding_idx_) {
            buffers_.h1_output = static_cast<float*>(buffer);
            std::cout << "Allocated H1 output buffer: " << size / 1024 / 1024 << " MB" << std::endl;
        } else {
            // 未知绑定，释放内存
            cudaFree(buffer);
        }
    }
    
    return true;
}

void XFeatTrt::FreeBuffers() {
    if (buffers_.input) {
        cudaFree(buffers_.input);
        buffers_.input = nullptr;
    }
    if (buffers_.m1_output) {
        cudaFree(buffers_.m1_output);
        buffers_.m1_output = nullptr;
    }
    if (buffers_.k1_output) {
        cudaFree(buffers_.k1_output);
        buffers_.k1_output = nullptr;
    }
    if (buffers_.h1_output) {
        cudaFree(buffers_.h1_output);
        buffers_.h1_output = nullptr;
    }
}

// =============================================================================
// 获取 TensorRT 版本
// =============================================================================

std::string XFeatTrt::GetTrtVersion() {
    std::stringstream ss;
    ss << NV_TENSORRT_MAJOR << "." 
       << NV_TENSORRT_MINOR << "." 
       << NV_TENSORRT_PATCH;
    return ss.str();
}