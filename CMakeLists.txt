cmake_minimum_required(VERSION 3.18)
project(XFeatTRT LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_BUILD_TYPE Release)

# 查找依赖
find_package(CUDA REQUIRED)
find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

# cuDNN 库
set(CUDNN_LIBRARY "/usr/lib/x86_64-linux-gnu/libcudnn.so")

# TensorRT 路径（通过apt安装的系统路径）
set(TensorRT_INCLUDE_DIRS "/usr/include/x86_64-linux-gnu")
set(TensorRT_LIBRARIES
    /usr/lib/x86_64-linux-gnu/libnvinfer.so
    /usr/lib/x86_64-linux-gnu/libnvonnxparser.so
    /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so
)

# 包含目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${TensorRT_INCLUDE_DIRS}
)

# CUDA 编译选项
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS};
    -O3
    -gencode arch=compute_61,code=sm_61  # Pascal (Quadro P620)
    -gencode arch=compute_75,code=sm_75  # Turing
    -gencode arch=compute_86,code=sm_86  # Ampere
)

# 源文件
set(CUDA_SOURCES
    src/preprocess.cu
    src/post_processing.cu
    src/match.cu
)

set(CPP_SOURCES
    src/xfeat_trt.cpp
    src/match.cpp
)

# 编译 CUDA 库
cuda_add_library(xfeat SHARED ${CUDA_SOURCES})
target_link_libraries(xfeat
    CUDA::cudart
    ${CUDNN_LIBRARY}
    ${OpenCV_LIBS}
)



# 编译 XFeat TRT 库
add_library(xfeat_trt SHARED ${CPP_SOURCES})
target_link_libraries(xfeat_trt
    xfeat
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
)

# 编译主程序
# add_executable(xfeat_infer src/main.cpp ${CPP_SOURCES})
# target_link_libraries(xfeat_infer
#     xfeat_preprocess
#     ${OpenCV_LIBS}
#     ${TensorRT_LIBRARIES}
#     ${CUDA_LIBRARIES}
# )

# # 编译 ONNX 转 TRT 工具
# add_executable(onnx2trt src/onnx2trt_main.cpp src/onnx2trt.cpp)
# target_link_libraries(onnx2trt
#     ${TensorRT_LIBRARIES}
#     ${CUDA_LIBRARIES}
# )

# 编译预处理测试程序
add_executable(test_preprocess test/test_preprocess.cpp)
target_link_libraries(test_preprocess
    xfeat
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 编译后处理测试程序
add_executable(test_postprocessing test/test_postprocessing.cpp)
target_link_libraries(test_postprocessing
    xfeat
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 编译 XFeat TRT 完整测试程序
add_executable(test_xfeat_trt test/test_xfeat_trt.cpp)
target_link_libraries(test_xfeat_trt
    xfeat
    xfeat_trt
    ${OpenCV_LIBS}
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 编译暴力匹配测试程序
add_executable(test_matching test/test_matching.cpp)
target_link_libraries(test_matching
    xfeat
    xfeat_trt
    ${OpenCV_LIBS}
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 编译匹配时间对比测试程序
add_executable(test_matching_time test/test_matching_time.cpp)
target_link_libraries(test_matching_time
    xfeat
    xfeat_trt
    ${OpenCV_LIBS}
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 编译流水线测试程序
add_executable(test_pipeline test/test_pipeline.cpp)
target_link_libraries(test_pipeline
    xfeat
    xfeat_trt
    ${OpenCV_LIBS}
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
    ${CUDNN_LIBRARY}
)

# 安装
# install(TARGETS xfeat_infer onnx2trt xfeat_preprocess test_preprocess
#     RUNTIME DESTINATION bin
#     LIBRARY DESTINATION lib
# )