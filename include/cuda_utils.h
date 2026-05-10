#ifndef XFEAT_CUDA_UTILS_H
#define XFEAT_CUDA_UTILS_H

#include <cuda_runtime.h>
#include <cudnn.h>
#include <stdio.h>
#include <stdexcept>

namespace xfeat {

// CUDA 错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            throw std::runtime_error(cudaGetErrorString(err)); \
        } \
    } while(0)

// cuDNN 错误检查宏
#define CUDNN_CHECK(call) \
    do { \
        cudnnStatus_t status = call; \
        if (status != CUDNN_STATUS_SUCCESS) { \
            fprintf(stderr, "cuDNN Error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudnnGetErrorString(status)); \
            throw std::runtime_error(cudnnGetErrorString(status)); \
        } \
    } while(0)

} // namespace xfeat

#endif // XFEAT_CUDA_UTILS_H