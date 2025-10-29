#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// 包含所有版本的实现
#include "../basic_cuda/src/elementwise_add.h"
#include "../ampere_optimized/elementwise_add_ampere.cu"
#include "../hopper_extreme/elementwise_add_hopper.cu"
#include "../cute_framework/cute_elementwise_add.h"

// CUDA错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// 性能测试结构
struct PerformanceResult {
    std::string version_name;
    double execution_time_ms;
    double bandwidth_gbps;
    bool tensor_core_used;
    std::string precision_type;
};

// GPU架构信息
struct GPUInfo {
    std::string name;
    int major, minor;
    int multiProcessorCount;
    size_t totalGlobalMem;
    bool supportsTensorCore;
    bool supportsAsyncCopy;
    bool supportsWarpMatrix;
    bool supportsTma;
};

GPUInfo getGPUInfo() {
    GPUInfo info;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.multiProcessorCount = prop.multiProcessorCount;
    info.totalGlobalMem = prop.totalGlobalMem;
    info.supportsTensorCore = (prop.major >= 7);
    info.supportsAsyncCopy = (prop.major >= 8);
    info.supportsWarpMatrix = (prop.major >= 9);
    info.supportsTma = (prop.major >= 9);
    
    return info;
}

// 基础CUDA版本测试
PerformanceResult test_basic_cuda(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Basic CUDA";
    result.tensor_core_used = false;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        elementwise_add_gpu(A, B, C, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// 基础CUDA向量化版本测试
PerformanceResult test_basic_cuda_vec4(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Basic CUDA Vec4";
    result.tensor_core_used = false;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        elementwise_add_gpu_vec4(A, B, C, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// 基础CUDA Tensor Core版本测试
PerformanceResult test_basic_cuda_tensor_core(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Basic CUDA Tensor Core";
    result.tensor_core_used = true;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        elementwise_add_tensor_core_gpu(A, B, C, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// Ampere优化版本测试
PerformanceResult test_ampere_optimized(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Ampere Optimized";
    result.tensor_core_used = true;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        launchElementwiseAddAmpere(A, B, C, n, 0, 0); // Tensor Core优化版本
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// Ampere异步拷贝版本测试
PerformanceResult test_ampere_async_copy(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Ampere Async Copy";
    result.tensor_core_used = true;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        launchElementwiseAddAmpere(A, B, C, n, 0, 1); // 异步拷贝版本
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// Hopper极致优化版本测试
PerformanceResult test_hopper_extreme(const float* A, const float* B, float* C, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Hopper Extreme";
    result.tensor_core_used = true;
    result.precision_type = "FP32";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        launch_elementwise_add_hopper(A, B, C, n, 0);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// Cute框架版本测试
PerformanceResult test_cute_framework(const float* A, const float* B, float* C, size_t m, size_t n, int iterations = 100) {
    PerformanceResult result;
    result.version_name = "Cute Framework";
    result.tensor_core_used = true;
    result.precision_type = "FP32";
    
    // 创建Cute对象
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        cute_add.execute_tensor_core(A, B, C);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * m * n * sizeof(float)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// FP16精度测试
PerformanceResult test_fp16_precision(const half* A, const half* B, half* C, size_t n, const std::string& version_name, int iterations = 100) {
    PerformanceResult result;
    result.version_name = version_name + " FP16";
    result.tensor_core_used = true;
    result.precision_type = "FP16";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        if (version_name == "Basic CUDA") {
            elementwise_add_tensor_core_gpu(A, B, C, n);
        } else if (version_name == "Ampere") {
            launchElementwiseAddAmpere(A, B, C, n, 0, 0);
        } else if (version_name == "Hopper") {
            launch_elementwise_add_hopper(A, B, C, n, 0);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(half)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// BF16精度测试
PerformanceResult test_bf16_precision(const nv_bfloat16* A, const nv_bfloat16* B, nv_bfloat16* C, size_t n, const std::string& version_name, int iterations = 100) {
    PerformanceResult result;
    result.version_name = version_name + " BF16";
    result.tensor_core_used = true;
    result.precision_type = "BF16";
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) {
        if (version_name == "Basic CUDA") {
            elementwise_add_tensor_core_gpu(A, B, C, n);
        } else if (version_name == "Ampere") {
            launchElementwiseAddAmpere(A, B, C, n, 0, 0);
        } else if (version_name == "Hopper") {
            launch_elementwise_add_hopper(A, B, C, n, 0);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    
    result.execution_time_ms = milliseconds / iterations;
    result.bandwidth_gbps = (3.0 * n * sizeof(nv_bfloat16)) / (result.execution_time_ms * 1e6);
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return result;
}

// 打印性能结果
void printPerformanceResults(const std::vector<PerformanceResult>& results) {
    std::cout << "\n=== 性能测试结果 ===" << std::endl;
    std::cout << std::setw(25) << "版本名称" 
              << std::setw(15) << "执行时间(ms)" 
              << std::setw(15) << "带宽(GB/s)" 
              << std::setw(12) << "Tensor Core" 
              << std::setw(10) << "精度" << std::endl;
    std::cout << std::string(85, '-') << std::endl;
    
    for (const auto& result : results) {
        std::cout << std::setw(25) << result.version_name
                  << std::setw(15) << std::fixed << std::setprecision(3) << result.execution_time_ms
                  << std::setw(15) << std::fixed << std::setprecision(2) << result.bandwidth_gbps
                  << std::setw(12) << (result.tensor_core_used ? "是" : "否")
                  << std::setw(10) << result.precision_type << std::endl;
    }
}

// 性能对比分析
void analyzePerformance(const std::vector<PerformanceResult>& results) {
    std::cout << "\n=== 性能分析 ===" << std::endl;
    
    // 找到最快和最慢的版本
    auto fastest = std::min_element(results.begin(), results.end(),
        [](const PerformanceResult& a, const PerformanceResult& b) {
            return a.execution_time_ms < b.execution_time_ms;
        });
    
    auto slowest = std::max_element(results.begin(), results.end(),
        [](const PerformanceResult& a, const PerformanceResult& b) {
            return a.execution_time_ms < b.execution_time_ms;
        });
    
    std::cout << "最快版本: " << fastest->version_name 
              << " (" << fastest->execution_time_ms << " ms)" << std::endl;
    std::cout << "最慢版本: " << slowest->version_name 
              << " (" << slowest->execution_time_ms << " ms)" << std::endl;
    std::cout << "性能提升: " << std::fixed << std::setprecision(2) 
              << (slowest->execution_time_ms / fastest->execution_time_ms) << "x" << std::endl;
    
    // Tensor Core效果分析
    std::cout << "\nTensor Core效果分析:" << std::endl;
    double tensor_core_avg = 0.0;
    double non_tensor_core_avg = 0.0;
    int tensor_core_count = 0;
    int non_tensor_core_count = 0;
    
    for (const auto& result : results) {
        if (result.tensor_core_used) {
            tensor_core_avg += result.execution_time_ms;
            tensor_core_count++;
        } else {
            non_tensor_core_avg += result.execution_time_ms;
            non_tensor_core_count++;
        }
    }
    
    if (tensor_core_count > 0) tensor_core_avg /= tensor_core_count;
    if (non_tensor_core_count > 0) non_tensor_core_avg /= non_tensor_core_count;
    
    std::cout << "Tensor Core平均时间: " << tensor_core_avg << " ms" << std::endl;
    std::cout << "非Tensor Core平均时间: " << non_tensor_core_avg << " ms" << std::endl;
    if (non_tensor_core_count > 0) {
        std::cout << "Tensor Core加速比: " << std::fixed << std::setprecision(2) 
                  << (non_tensor_core_avg / tensor_core_avg) << "x" << std::endl;
    }
}

// 精度对比分析
void analyzePrecision(const std::vector<PerformanceResult>& results) {
    std::cout << "\n=== 精度性能对比 ===" << std::endl;
    
    std::map<std::string, std::vector<PerformanceResult>> precision_groups;
    for (const auto& result : results) {
        precision_groups[result.precision_type].push_back(result);
    }
    
    for (const auto& [precision, group] : precision_groups) {
        if (group.size() > 1) {
            double avg_time = 0.0;
            for (const auto& result : group) {
                avg_time += result.execution_time_ms;
            }
            avg_time /= group.size();
            
            std::cout << precision << " 平均执行时间: " << std::fixed << std::setprecision(3) 
                      << avg_time << " ms" << std::endl;
        }
    }
}

// 内存带宽分析
void analyzeBandwidth(const std::vector<PerformanceResult>& results) {
    std::cout << "\n=== 内存带宽分析 ===" << std::endl;
    
    double max_bandwidth = 0.0;
    std::string max_version;
    
    for (const auto& result : results) {
        if (result.bandwidth_gbps > max_bandwidth) {
            max_bandwidth = result.bandwidth_gbps;
            max_version = result.version_name;
        }
    }
    
    std::cout << "最高带宽: " << std::fixed << std::setprecision(2) 
              << max_bandwidth << " GB/s (" << max_version << ")" << std::endl;
    
    // 计算带宽利用率（假设理论峰值带宽为1.5TB/s for H100）
    std::cout << "\n带宽利用率估算:" << std::endl;
    for (const auto& result : results) {
        double utilization = (result.bandwidth_gbps * 1000) / 1500000.0 * 100; // 转换为GB/s并计算百分比
        std::cout << result.version_name << ": " << std::fixed << std::setprecision(1) 
                  << utilization << "%" << std::endl;
    }
}

// 主测试函数
void comprehensive_performance_test() {
    std::cout << "=== Elementwise Add算子全面性能测试 ===" << std::endl;
    
    // 获取GPU信息
    GPUInfo gpu_info = getGPUInfo();
    std::cout << "GPU: " << gpu_info.name << std::endl;
    std::cout << "架构: " << gpu_info.major << "." << gpu_info.minor << std::endl;
    std::cout << "支持Tensor Core: " << (gpu_info.supportsTensorCore ? "是" : "否") << std::endl;
    std::cout << "支持异步拷贝: " << (gpu_info.supportsAsyncCopy ? "是" : "否") << std::endl;
    std::cout << "支持Warp Matrix: " << (gpu_info.supportsWarpMatrix ? "是" : "否") << std::endl;
    std::cout << "支持TMA: " << (gpu_info.supportsTma ? "是" : "否") << std::endl;
    
    // 测试配置
    const size_t n = 1024 * 1024; // 1M元素
    const int iterations = 100;
    
    std::cout << "\n测试配置:" << std::endl;
    std::cout << "数组大小: " << n << " 元素" << std::endl;
    std::cout << "测试迭代: " << iterations << std::endl;
    
    // 分配内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, n * sizeof(float)));
    
    // 初始化数据
    CUDA_CHECK(cudaMemset(d_A, 1, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, n * sizeof(float)));
    
    std::vector<PerformanceResult> results;
    
    // 运行测试
    std::cout << "\n开始性能测试..." << std::endl;
    
    // 基础版本测试
    std::cout << "测试基础CUDA版本..." << std::endl;
    results.push_back(test_basic_cuda(d_A, d_B, d_C, n, iterations));
    
    std::cout << "测试基础CUDA向量化版本..." << std::endl;
    results.push_back(test_basic_cuda_vec4(d_A, d_B, d_C, n, iterations));
    
    if (gpu_info.supportsTensorCore) {
        std::cout << "测试基础CUDA Tensor Core版本..." << std::endl;
        results.push_back(test_basic_cuda_tensor_core(d_A, d_B, d_C, n, iterations));
        
        if (gpu_info.supportsAsyncCopy) {
            std::cout << "测试Ampere优化版本..." << std::endl;
            results.push_back(test_ampere_optimized(d_A, d_B, d_C, n, iterations));
            
            std::cout << "测试Ampere异步拷贝版本..." << std::endl;
            results.push_back(test_ampere_async_copy(d_A, d_B, d_C, n, iterations));
        }
        
        if (gpu_info.supportsTma) {
            std::cout << "测试Hopper极致优化版本..." << std::endl;
            results.push_back(test_hopper_extreme(d_A, d_B, d_C, n, iterations));
        }
        
        std::cout << "测试Cute框架版本..." << std::endl;
        results.push_back(test_cute_framework(d_A, d_B, d_C, 1024, 1024, iterations));
    }
    
    // 精度测试（仅在支持的GPU上）
    if (gpu_info.supportsTensorCore) {
        // FP16测试
        half *d_A_fp16, *d_B_fp16, *d_C_fp16;
        CUDA_CHECK(cudaMalloc(&d_A_fp16, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_B_fp16, n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_C_fp16, n * sizeof(half)));
        
        CUDA_CHECK(cudaMemset(d_A_fp16, 1, n * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_B_fp16, 2, n * sizeof(half)));
        
        std::cout << "测试FP16精度..." << std::endl;
        results.push_back(test_fp16_precision(d_A_fp16, d_B_fp16, d_C_fp16, n, "Basic CUDA", iterations));
        results.push_back(test_fp16_precision(d_A_fp16, d_B_fp16, d_C_fp16, n, "Ampere", iterations));
        
        CUDA_CHECK(cudaFree(d_A_fp16));
        CUDA_CHECK(cudaFree(d_B_fp16));
        CUDA_CHECK(cudaFree(d_C_fp16));
        
        // BF16测试（如果支持）
        if (gpu_info.major >= 8) {
            nv_bfloat16 *d_A_bf16, *d_B_bf16, *d_C_bf16;
            CUDA_CHECK(cudaMalloc(&d_A_bf16, n * sizeof(nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_B_bf16, n * sizeof(nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_C_bf16, n * sizeof(nv_bfloat16)));
            
            CUDA_CHECK(cudaMemset(d_A_bf16, 1, n * sizeof(nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_B_bf16, 2, n * sizeof(nv_bfloat16)));
            
            std::cout << "测试BF16精度..." << std::endl;
            results.push_back(test_bf16_precision(d_A_bf16, d_B_bf16, d_C_bf16, n, "Basic CUDA", iterations));
            results.push_back(test_bf16_precision(d_A_bf16, d_B_bf16, d_C_bf16, n, "Ampere", iterations));
            
            CUDA_CHECK(cudaFree(d_A_bf16));
            CUDA_CHECK(cudaFree(d_B_bf16));
            CUDA_CHECK(cudaFree(d_C_bf16));
        }
    }
    
    // 清理内存
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    // 打印结果
    printPerformanceResults(results);
    analyzePerformance(results);
    analyzePrecision(results);
    analyzeBandwidth(results);
    
    std::cout << "\n=== 测试完成 ===" << std::endl;
}

int main() {
    try {
        comprehensive_performance_test();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "测试过程中发生错误: " << e.what() << std::endl;
        return 1;
    }
}