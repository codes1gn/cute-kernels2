#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <vector>
#include <string>
#include <memory>

namespace tensor_core {

// 精度类型枚举
enum class PrecisionType {
    FP32,
    FP16, 
    BF16,
    FP8,
    INT8,
    AUTO
};

// 架构类型枚举
enum class ArchitectureType {
    VOLTA,
    TURING,
    AMPERE,
    HOPPER,
    AUTO
};

// 矩阵维度结构体
struct MatrixDims {
    int m;  // A矩阵行数，C矩阵行数
    int n;  // B矩阵列数，C矩阵列数  
    int k;  // A矩阵列数，B矩阵行数
    
    MatrixDims(int m_, int n_, int k_) : m(m_), n(n_), k(k_) {}
};

// 版本选择标准
struct SelectionCriteria {
    ArchitectureType arch = ArchitectureType::AUTO;
    PrecisionType precision = PrecisionType::AUTO;
    MatrixDims dims;
    bool enable_tma = false;
    bool enable_clusters = false;
    float performance_target = 0.0f; // 0.0表示无特殊要求
    size_t memory_limit = 0; // 0表示无限制
    
    SelectionCriteria(int m, int n, int k) : dims(m, n, k) {}
};

// 性能指标结构体
struct PerformanceMetrics {
    double tflops;
    double bandwidth_gb_s;
    double latency_ms;
    float occupancy;
    double power_watts;
    size_t memory_usage;
    
    PerformanceMetrics() : tflops(0), bandwidth_gb_s(0), latency_ms(0), 
                          occupancy(0), power_watts(0), memory_usage(0) {}
};

// 版本信息结构体
struct VersionInfo {
    std::string id;
    std::string name;
    std::string description;
    ArchitectureType arch;
    PrecisionType precision;
    bool supports_tma;
    bool supports_clusters;
    std::vector<MatrixDims> optimal_sizes;
    
    VersionInfo() : arch(ArchitectureType::AUTO), precision(PrecisionType::AUTO),
                   supports_tma(false), supports_clusters(false) {}
};

// Tensor Core API类
class TensorCoreAPI {
public:
    // 初始化和清理
    static cudaError_t initialize();
    static cudaError_t shutdown();
    
    // 版本管理
    static std::vector<VersionInfo> get_available_versions();
    static VersionInfo get_version_info(const std::string& version_id);
    static std::string select_optimal_version(const SelectionCriteria& criteria);
    static std::vector<std::string> recommend_versions(const SelectionCriteria& criteria, int count = 5);
    
    // 矩阵乘法接口
    static cudaError_t matrix_multiply(
        const std::string& version_id,
        const void* A, const void* B, void* C,
        int m, int n, int k,
        PrecisionType precision = PrecisionType::AUTO,
        cudaStream_t stream = nullptr
    );
    
    static cudaError_t matrix_multiply_async(
        const std::string& version_id,
        const void* A, const void* B, void* C,
        int m, int n, int k,
        PrecisionType precision = PrecisionType::AUTO,
        cudaStream_t stream = nullptr
    );
    
    // 性能测试接口
    static PerformanceMetrics benchmark_version(
        const std::string& version_id,
        const MatrixDims& dims,
        PrecisionType precision = PrecisionType::AUTO,
        int iterations = 100
    );
    
    static std::vector<PerformanceMetrics> benchmark_all_versions(
        const MatrixDims& dims,
        PrecisionType precision = PrecisionType::AUTO,
        int iterations = 100
    );
    
    // 配置管理
    static void set_memory_limit(size_t bytes);
    static void set_performance_target(float target_tflops);
    static void enable_detailed_logging(bool enable);
    
    // 错误处理
    static const char* get_last_error();
    static void clear_error();
    
private:
    static std::string current_version_;
    static size_t memory_limit_;
    static float performance_target_;
    static bool detailed_logging_;
    static std::string last_error_;
    
    static void set_error(const std::string& error);
};

// 便利函数
namespace convenience {
    
    // 快速矩阵乘法接口
    inline cudaError_t gemm(
        const void* A, const void* B, void* C,
        int m, int n, int k,
        PrecisionType precision = PrecisionType::AUTO,
        ArchitectureType arch = ArchitectureType::AUTO
    ) {
        SelectionCriteria criteria(m, n, k);
        criteria.precision = precision;
        criteria.arch = arch;
        
        std::string version = TensorCoreAPI::select_optimal_version(criteria);
        return TensorCoreAPI::matrix_multiply(version, A, B, C, m, n, k, precision);
    }
    
    // 自动精度选择
    inline PrecisionType select_optimal_precision(int m, int n, int k, float accuracy_threshold = 0.99f) {
        long long total_elements = static_cast<long long>(m) * n * k;
        
        if (total_elements > 1e12) return PrecisionType::FP8;      // 超大矩阵使用FP8
        if (total_elements > 1e11) return PrecisionType::FP16;     // 大矩阵使用FP16
        if (total_elements > 1e10) return PrecisionType::BF16;     // 中等矩阵使用BF16
        if (accuracy_threshold > 0.999f) return PrecisionType::FP32; // 高精度要求使用FP32
        
        return PrecisionType::FP16; // 默认使用FP16
    }
    
    // 自动架构检测
    inline ArchitectureType detect_optimal_architecture() {
        int device;
        cudaError_t error = cudaGetDevice(&device);
        if (error != cudaSuccess) return ArchitectureType::AUTO;
        
        cudaDeviceProp prop;
        error = cudaGetDeviceProperties(&prop, device);
        if (error != cudaSuccess) return ArchitectureType::AUTO;
        
        int major = prop.major;
        int minor = prop.minor;
        
        if (major == 9) return ArchitectureType::HOPPER;
        if (major == 8) return ArchitectureType::AMPERE;
        if (major == 7 && minor == 5) return ArchitectureType::TURING;
        if (major == 7) return ArchitectureType::VOLTA;
        
        return ArchitectureType::AUTO;
    }
    
} // namespace convenience

} // namespace tensor_core

// C接口（用于其他语言绑定）
extern "C" {
    
    // 初始化
    int tensor_core_initialize();
    int tensor_core_shutdown();
    
    // 矩阵乘法
    int tensor_core_gemm(
        const void* A, const void* B, void* C,
        int m, int n, int k,
        int precision_type, // 0=FP32, 1=FP16, 2=BF16, 3=FP8, 4=INT8
        int arch_type       // 0=VOLTA, 1=TURING, 2=AMPERE, 3=HOPPER, 4=AUTO
    );
    
    // 异步版本
    int tensor_core_gemm_async(
        const void* A, const void* B, void* C,
        int m, int n, int k,
        int precision_type,
        int arch_type,
        cudaStream_t stream
    );
    
    // 性能测试
    double tensor_core_benchmark(
        int m, int n, int k,
        int precision_type,
        int iterations
    );
    
    // 版本信息
    int tensor_core_get_version_count();
    int tensor_core_get_version_info(int index, char* name, int name_len);
    int tensor_core_select_version(const char* criteria);
    
    // 错误处理
    const char* tensor_core_get_last_error();
    void tensor_core_clear_error();
}/*
 * Tensor Core矩阵乘法API接口头文件
 * 提供简洁易用的API接口
 */

#ifndef TENSOR_CORE_API_H
#define TENSOR_CORE_API_H

#include "tensor_core_version_manager.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// =============================================================================
// 宏定义和常量
// =============================================================================

// 版本信息
#define TENSOR_CORE_MATRIX_VERSION_MAJOR 1
#define TENSOR_CORE_MATRIX_VERSION_MINOR 0
#define TENSOR_CORE_MATRIX_VERSION_PATCH 0

// 默认配置
#define DEFAULT_TILE_SIZE 16
#define DEFAULT_BLOCK_SIZE 256
#define DEFAULT_SHARED_MEMORY (48 * 1024)

// 性能基准测试参数
#define BENCHMARK_WARMUP_ITERATIONS 3
#define BENCHMARK_TEST_ITERATIONS 10

// =============================================================================
// 数据类型定义
// =============================================================================

/**
 * 矩阵乘法结果结构
 */
typedef struct {
    float execution_time_ms;     // 执行时间(毫秒)
    float bandwidth_gb_s;        // 内存带宽(GB/s)
    float throughput_tflops;     // 计算吞吐量(TFLOPS)
    cudaError_t error_code;      // 错误码
} TensorCoreResult;

/**
 * 性能基准测试结果
 */
typedef struct {
    int matrix_size;             // 矩阵大小
    TensorCorePrecision precision; // 数据精度
    TensorCoreArchitecture architecture; // 架构类型
    float avg_time_ms;           // 平均执行时间
    float min_time_ms;           // 最小执行时间
    float max_time_ms;           // 最大执行时间
    float bandwidth_gb_s;        // 平均内存带宽
    float throughput_tflops;     // 平均计算吞吐量
    cudaError_t error_code;      // 错误码
} TensorCoreBenchmarkResult;

/**
 * 性能统计信息
 */
typedef struct {
    int total_tests;             // 总测试次数
    int successful_tests;        // 成功测试次数
    float total_time_ms;         // 总执行时间
    float avg_time_ms;           // 平均执行时间
    float min_time_ms;           // 最小执行时间
    float max_time_ms;           // 最大执行时间
    float avg_bandwidth_gb_s;    // 平均内存带宽
    float avg_throughput_tflops; // 平均计算吞吐量
} TensorCorePerformanceStats;

// =============================================================================
// 核心API函数声明
// =============================================================================

/**
 * 主要的矩阵乘法函数
 * @param A 矩阵A指针
 * @param B 矩阵B指针
 * @param C 结果矩阵C指针
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param precision 数据精度
 * @param architecture 目标架构 (TENSOR_CORE_AUTO为自动检测)
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_matrix_multiply(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    TensorCorePrecision precision,
    TensorCoreArchitecture architecture);

/**
 * 带性能统计的矩阵乘法函数
 * @param A 矩阵A指针
 * @param B 矩阵B指针
 * @param C 结果矩阵C指针
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param precision 数据精度
 * @param architecture 目标架构
 * @param result 输出性能结果
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_matrix_multiply_with_stats(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    TensorCorePrecision precision,
    TensorCoreArchitecture architecture,
    TensorCoreResult* result);

/**
 * FP16精度的矩阵乘法
 * @param A FP16矩阵A指针
 * @param B FP16矩阵B指针
 * @param C FP16结果矩阵C指针
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param architecture 目标架构
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_fp16_multiply(
    const half* A,
    const half* B,
    half* C,
    int M,
    int N,
    int K,
    TensorCoreArchitecture architecture);

/**
 * FP8精度的矩阵乘法 (仅Hopper架构)
 * @param A FP8矩阵A指针
 * @param B FP8矩阵B指针
 * @param C FP8结果矩阵C指针
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param architecture 目标架构
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_fp8_multiply(
    const __nv_fp8_e4m3* A,
    const __nv_fp8_e4m3* B,
    __nv_fp8_e4m3* C,
    int M,
    int N,
    int K,
    TensorCoreArchitecture architecture);

/**
 * INT8精度的矩阵乘法
 * @param A INT8矩阵A指针
 * @param B INT8矩阵B指针
 * @param C INT8结果矩阵C指针
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param architecture 目标架构
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_int8_multiply(
    const int8_t* A,
    const int8_t* B,
    int8_t* C,
    int M,
    int N,
    int K,
    TensorCoreArchitecture architecture);

// =============================================================================
// 内存管理API
// =============================================================================

/**
 * 分配GPU内存
 * @param size 内存大小(字节)
 * @return void* GPU内存指针，失败返回NULL
 */
void* tensor_core_malloc(size_t size);

/**
 * 释放GPU内存
 * @param ptr GPU内存指针
 */
void tensor_core_free(void* ptr);

/**
 * 从主机内存复制到GPU内存
 * @param dst 目标GPU指针
 * @param src 源主机指针
 * @param size 复制大小(字节)
 * @param kind 复制方向
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_memcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind);

/**
 * 异步复制主机内存到GPU内存
 * @param dst 目标GPU指针
 * @param src 源主机指针
 * @param size 复制大小(字节)
 * @param stream CUDA流
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_memcpy_async(void* dst, const void* src, size_t size, cudaStream_t stream);

// =============================================================================
// 性能测试API
// =============================================================================

/**
 * 运行性能基准测试
 * @param matrix_sizes 矩阵大小数组
 * @param num_sizes 矩阵大小数组长度
 * @param precision 数据精度
 * @param architecture 目标架构
 * @param results 输出测试结果数组
 * @param num_results 输出结果数量
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_benchmark(
    const int* matrix_sizes,
    int num_sizes,
    TensorCorePrecision precision,
    TensorCoreArchitecture architecture,
    TensorCoreBenchmarkResult* results,
    int* num_results);

/**
 * 运行完整的性能测试套件
 * @param results 输出测试结果数组
 * @param num_results 输出结果数量
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_full_benchmark(
    TensorCoreBenchmarkResult* results,
    int* num_results);

/**
 * 打印性能测试结果
 * @param results 测试结果数组
 * @param num_results 结果数量
 */
void tensor_core_print_benchmark_results(
    const TensorCoreBenchmarkResult* results,
    int num_results);

/**
 * 生成性能测试报告
 * @param results 测试结果数组
 * @param num_results 结果数量
 * @param filename 输出文件名
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_generate_report(
    const TensorCoreBenchmarkResult* results,
    int num_results,
    const char* filename);

// =============================================================================
// 验证和调试API
// =============================================================================

/**
 * 验证矩阵乘法结果
 * @param A 矩阵A
 * @param B 矩阵B
 * @param C 计算结果矩阵C
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param precision 数据精度
 * @param tolerance 容差
 * @return bool 验证是否通过
 */
bool tensor_core_verify_result(
    const void* A,
    const void* B,
    const void* C,
    int M,
    int N,
    int K,
    TensorCorePrecision precision,
    float tolerance);

/**
 * 生成随机测试数据
 * @param data 输出数据指针
 * @param size 数据大小
 * @param precision 数据精度
 * @param seed 随机种子
 */
void tensor_core_generate_random_data(
    void* data,
    size_t size,
    TensorCorePrecision precision,
    unsigned int seed);

/**
 * 初始化CUDA环境
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_init();

/**
 * 清理CUDA环境
 * @return cudaError_t 错误码
 */
cudaError_t tensor_core_cleanup();

/**
 * 获取版本信息
 * @param major 输出主版本号
 * @param minor 输出次版本号
 * @param patch 输出补丁版本号
 */
void tensor_core_get_version(int* major, int* minor, int* patch);

/**
 * 获取支持的架构列表
 * @param architectures 输出架构数组
 * @param max_count 最大架构数量
 * @return int 实际支持的架构数量
 */
int tensor_core_get_supported_architectures(
    TensorCoreArchitecture* architectures,
    int max_count);

/**
 * 获取支持的精度列表
 * @param precisions 输出精度数组
 * @param max_count 最大精度数量
 * @param architecture 指定架构
 * @return int 实际支持的精度数量
 */
int tensor_core_get_supported_precisions(
    TensorCorePrecision* precisions,
    int max_count,
    TensorCoreArchitecture architecture);

// =============================================================================
// 错误处理宏和工具函数
// =============================================================================

/**
 * 检查CUDA错误并打印信息
 * @param error 错误码
 * @param message 错误信息
 * @return bool 是否成功
 */
#define TENSOR_CORE_CHECK_ERROR(error, message) \
    do { \
        cudaError_t err = (error); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "Tensor Core Error: %s - %s (line %d)\n", \
                    (message), cudaGetErrorString(err), __LINE__); \
            return false; \
        } \
    } while(0)

/**
 * 检查CUDA错误并返回错误码
 * @param error 错误码
 * @return cudaError_t 错误码
 */
#define TENSOR_CORE_CHECK_RETURN(error) \
    do { \
        cudaError_t err = (error); \
        if (err != cudaSuccess) { \
            return err; \
        } \
    } while(0)

/**
 * 计算理论性能峰值 (TFLOPS)
 * @param architecture 架构类型
 * @param clock_freq 时钟频率(MHz)
 * @param tensor_cores Tensor Core数量
 * @return float 理论峰值性能(TFLOPS)
 */
static inline float calculate_theoretical_peak_tflops(
    TensorCoreArchitecture architecture,
    float clock_freq,
    int tensor_cores) {
    
    float ops_per_cycle = 0.0f;
    
    switch (architecture) {
        case TENSOR_CORE_VOLTA:
            ops_per_cycle = 128.0f; // 每个Tensor Core每周期128个FP16操作
            break;
        case TENSOR_CORE_TURING:
            ops_per_cycle = 128.0f;
            break;
        case TENSOR_CORE_AMPERE:
            ops_per_cycle = 256.0f; // 增强的Tensor Core
            break;
        case TENSOR_CORE_HOPPER:
        case TENSOR_CORE_CLUSTER:
            ops_per_cycle = 512.0f; // 第四代Tensor Core
            break;
        default:
            return 0.0f;
    }
    
    return (tensor_cores * ops_per_cycle * clock_freq * 1e6f) / 1e12f; // 转换为TFLOPS
}

#endif // TENSOR_CORE_API_H