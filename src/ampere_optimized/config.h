#pragma once

#include <cuda_runtime.h>

// 项目版本信息
#define PROJECT_NAME "Ampere Elementwise Add Optimized"
#define PROJECT_VERSION "1.0.0"
#define PROJECT_AUTHOR "AI Assistant"
#define PROJECT_LICENSE "MIT"

// Ampere架构常量
#define AMPERE_WARP_SIZE 32
#define AMPERE_SMEM_BANKS 32
#define AMPERE_L2_CACHE_SIZE (40 * 1024 * 1024)  // 40MB
#define AMPERE_ASYNC_COPY_ALIGNMENT 16

// 优化配置
namespace AmpereOptimized {
namespace Config {
    
    // 默认配置
    constexpr int DEFAULT_BLOCK_SIZE = 1024;
    constexpr int DEFAULT_GRID_SIZE = 0;  // 自动计算
    constexpr int MAX_OPTIMIZATION_LEVEL = 4;
    
    // 内存配置
    constexpr size_t DEFAULT_CHUNK_SIZE = 1024 * 1024;  // 1MB
    constexpr size_t MAX_PREFETCH_SIZE = 4 * 1024;      // 4K elements
    
    // 性能调优
    constexpr int PIPELINE_DEPTH = 4;
    constexpr int WARP_SHUFFLE_MASK = 0xFFFFFFFF;
    
    // 调试配置
    #ifdef DEBUG
    constexpr bool ENABLE_DEBUG_OUTPUT = true;
    constexpr bool ENABLE_PROFILING = true;
    #else
    constexpr bool ENABLE_DEBUG_OUTPUT = false;
    constexpr bool ENABLE_PROFILING = false;
    #endif
    
    // 错误检查
    #ifdef ENABLE_ERROR_CHECKING
    constexpr bool CHECK_CUDA_ERRORS = true;
    #else
    constexpr bool CHECK_CUDA_ERRORS = false;
    #endif
    
} // namespace Config
} // namespace AmpereOptimized

// 宏定义
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA错误 at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUDA_CHECK_KERNEL() \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA kernel错误: %s\n", cudaGetErrorString(err)); \
        } \
    } while(0)

// 性能计数器宏
#ifdef ENABLE_PROFILING
#define START_PROFILING() auto start_time = std::chrono::high_resolution_clock::now();
#define END_PROFILING(msg) \
    auto end_time = std::chrono::high_resolution_clock::now(); \
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time); \
    if (Config::ENABLE_DEBUG_OUTPUT) { \
        printf("[PROFILE] %s: %.3f ms\n", msg, duration.count() / 1000.0); \
    }
#else
#define START_PROFILING()
#define END_PROFILING(msg)
#endif

// 调试输出宏
#ifdef ENABLE_DEBUG_OUTPUT
#define DEBUG_PRINT(fmt, ...) \
    printf("[DEBUG] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__)
#else
#define DEBUG_PRINT(fmt, ...)
#endif
