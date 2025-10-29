#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_bf16.h>
#include <device_launch_parameters.h>

// CUDA错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Tensor Core配置常量
constexpr int TENSOR_CORE_WARP_TILES_M = 16;
constexpr int TENSOR_CORE_WARP_TILES_N = 16;
constexpr int TENSOR_CORE_WARP_TILES_K = 16;
constexpr int TENSOR_CORE_BLOCK_TILES_M = 64;
constexpr int TENSOR_CORE_BLOCK_TILES_N = 64;
constexpr int TENSOR_CORE_BLOCK_TILES_K = 16;

// Tensor Core支持的精度类型
enum class TensorCorePrecision {
    FP16,
    BF16,
    FP32,
    INT8,
    INT4
};

// 架构检测结构
struct GPUArchitecture {
    int major, minor;
    int multiProcessorCount;
    size_t totalGlobalMem;
    bool supportsTensorCore;
    bool supportsAsyncCopy;
    bool supportsWarpMatrix;
    
    static GPUArchitecture detect(int device_id = 0) {
        GPUArchitecture arch;
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device_id);
        
        arch.major = prop.major;
        arch.minor = prop.minor;
        arch.multiProcessorCount = prop.multiProcessorCount;
        arch.totalGlobalMem = prop.totalGlobalMem;
        arch.supportsTensorCore = (arch.major >= 7);  // Volta及以后支持Tensor Core
        arch.supportsAsyncCopy = (arch.major >= 8);   // Ampere及以后支持异步拷贝
        arch.supportsWarpMatrix = (arch.major >= 9);  // Hopper及以后支持Warp Matrix
        
        return arch;
    }
    
    bool isAmpereOrNewer() const { return major >= 8; }
    bool isVoltaOrNewer() const { return major >= 7; }
};

// 模板化的elementwise add kernel声明
template<typename T>
__global__ void elementwise_add_kernel(const T* a, const T* b, T* c, size_t n);

// Tensor Core优化版本声明
template<typename T>
__global__ void elementwise_add_tensor_core(const T* a, const T* b, T* c, size_t n);

template<typename T, TensorCorePrecision precision>
__global__ void elementwise_add_tensor_core_precise(const T* a, const T* b, T* c, size_t n);

// Warp级Tensor Core版本
template<typename T>
__global__ void elementwise_add_warp_tensor_core(const T* a, const T* b, T* c, size_t n);

// CPU接口函数声明
void elementwise_add_gpu(const float* a, const float* b, float* c, size_t n);
void elementwise_add_gpu(const half* a, const half* b, half* c, size_t n);
void elementwise_add_gpu(const int32_t* a, const int32_t* b, int32_t* c, size_t n);
void elementwise_add_gpu(const int8_t* a, const int8_t* b, int8_t* c, size_t n);
void elementwise_add_gpu(const nv_bfloat16* a, const nv_bfloat16* b, nv_bfloat16* c, size_t n);

// Tensor Core优化接口
void elementwise_add_tensor_core_gpu(const float* a, const float* b, float* c, size_t n);
void elementwise_add_tensor_core_gpu(const half* a, const half* b, half* c, size_t n);
void elementwise_add_tensor_core_gpu(const nv_bfloat16* a, const nv_bfloat16* b, nv_bfloat16* c, size_t n);

// 向量化版本
void elementwise_add_gpu_vec4(const float* a, const float* b, float* c, size_t n);
void elementwise_add_gpu_vec4(const int32_t* a, const int32_t* b, int32_t* c, size_t n);

// 智能版本选择接口
template<typename T>
void elementwise_add_smart(const T* a, const T* b, T* c, size_t n);

// 性能测试函数
void test_performance(size_t n, int num_iterations = 100);
void test_tensor_core_performance(size_t n, int num_iterations = 100);

// 辅助函数
size_t get_optimal_block_size();
size_t get_optimal_grid_size(size_t n, size_t block_size);
bool is_tensor_core_optimal(size_t n, GPUArchitecture arch);
TensorCorePrecision get_optimal_precision(GPUArchitecture arch);