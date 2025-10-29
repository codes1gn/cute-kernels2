#include "tensor_core_version_manager.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <sstream>

using namespace tensor_core;
using namespace tensor_core::version_manager;

// 性能基准测试类
class TensorCoreBenchmark {
public:
    struct BenchmarkConfig {
        std::vector<MatrixDims> test_sizes;
        std::vector<PrecisionType> test_precisions;
        int warmup_iterations;
        int benchmark_iterations;
        bool enable_power_measurement;
        bool enable_memory_bandwidth_test;
        bool compare_with_cublas;
        
        BenchmarkConfig() : warmup_iterations(10), benchmark_iterations(100),
                           enable_power_measurement(false), 
                           enable_memory_bandwidth_test(false),
                           compare_with_cublas(false) {}
    };
    
    struct BenchmarkResult {
        std::string version_id;
        std::string version_name;
        MatrixDims dims;
        PrecisionType precision;
        double tflops;
        double bandwidth_gb_s;
        double latency_ms;
        float occupancy;
        double power_watts;
        size_t memory_usage;
        double cublas_tflops;
        double speedup_vs_cublas;
        std::chrono::system_clock::time_point timestamp;
        std::vector<double> iteration_times;
        
        BenchmarkResult() : tflops(0), bandwidth_gb_s(0), latency_ms(0),
                           occupancy(0), power_watts(0), memory_usage(0),
                           cublas_tflops(0), speedup_vs_cublas(0) {}
    };
    
    // 构造函数
    TensorCoreBenchmark(const BenchmarkConfig& config = BenchmarkConfig{}) 
        : config_(config) {
        initialize_cublas();
    }
    
    // 析构函数
    ~TensorCoreBenchmark() {
        cleanup_cublas();
    }
    
    // 运行完整基准测试
    std::vector<BenchmarkResult> run_full_benchmark() {
        std::vector<BenchmarkResult> results;
        
        std::cout << "=== Tensor Core Matrix Multiplication Benchmark ===" << std::endl;
        std::cout << "测试配置:" << std::endl;
        std::cout << "  预热迭代: " << config_.warmup_iterations << std::endl;
        std::cout << "  基准迭代: " << config_.benchmark_iterations << std::endl;
        std::cout << "  测试矩阵尺寸: " << config_.test_sizes.size() << std::endl;
        std::cout << "  测试精度: " << config_.test_precisions.size() << std::endl;
        std::cout << std::endl;
        
        // 获取可用版本
        auto available_versions = TensorCoreAPI::get_available_versions();
        std::cout << "可用版本数量: " << available_versions.size() << std::endl;
        
        for (const auto& version : available_versions) {
            std::cout << "  - " << version.id << ": " << version.name << std::endl;
        }
        std::cout << std::endl;
        
        // 对每个版本进行测试
        for (const auto& version : available_versions) {
            for (const auto& dims : config_.test_sizes) {
                for (const auto& precision : config_.test_precisions) {
                    // 检查版本是否支持当前精度
                    if (!is_precision_supported(version, precision)) {
                        continue;
                    }
                    
                    std::cout << "测试: " << version.name 
                             << " [" << dims.m << "x" << dims.n << "x" << dims.k << "] "
                             << precision_to_string(precision) << std::endl;
                    
                    auto result = benchmark_version(version.id, dims, precision);
                    results.push_back(result);
                    
                    // 打印结果
                    print_benchmark_result(result);
                    std::cout << std::endl;
                }
            }
        }
        
        return results;
    }
    
    // 基准测试单个版本
    BenchmarkResult benchmark_version(const std::string& version_id, 
                                     const MatrixDims& dims,
                                     PrecisionType precision) {
        BenchmarkResult result;
        result.version_id = version_id;
        result.dims = dims;
        result.precision = precision;
        result.timestamp = std::chrono::system_clock::now();
        
        // 获取版本信息
        auto version_info = TensorCoreAPI::get_version_info(version_id);
        result.version_name = version_info.name;
        
        // 分配测试内存
        void* A = nullptr;
        void* B = nullptr;
        void* C = nullptr;
        void* C_ref = nullptr;
        
        allocate_test_memory(dims, precision, &A, &B, &C, &C_ref);
        
        try {
            // 初始化测试数据
            initialize_test_data(A, B, dims, precision);
            
            // 预热
            for (int i = 0; i < config_.warmup_iterations; i++) {
                TensorCoreAPI::matrix_multiply(version_id, A, B, C, 
                                             dims.m, dims.n, dims.k, precision);
                cudaDeviceSynchronize();
            }
            
            // 正式测试
            std::vector<double> times;
            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            
            for (int i = 0; i < config_.benchmark_iterations; i++) {
                cudaEventRecord(start);
                
                TensorCoreAPI::matrix_multiply(version_id, A, B, C,
                                             dims.m, dims.n, dims.k, precision);
                
                cudaEventRecord(stop);
                cudaEventSynchronize(stop);
                
                float milliseconds = 0;
                cudaEventElapsedTime(&milliseconds, start, stop);
                times.push_back(milliseconds);
            }
            
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            
            // 计算统计指标
            result.iteration_times = times;
            result.latency_ms = calculate_mean(times);
            result.tflops = calculate_tflops(dims, precision, result.latency_ms);
            
            // 内存带宽测试
            if (config_.enable_memory_bandwidth_test) {
                result.bandwidth_gb_s = measure_memory_bandwidth(version_id, dims, precision);
            }
            
            // cuBLAS对比
            if (config_.compare_with_cublas) {
                result.cublas_tflops = benchmark_cublas_gemm(dims, precision);
                result.speedup_vs_cublas = result.tflops / result.cublas_tflops;
            }
            
            // 内存使用量
            result.memory_usage = calculate_memory_usage(dims, precision);
            
        } catch (const std::exception& e) {
            std::cerr << "基准测试错误: " << e.what() << std::endl;
        }
        
        // 清理内存
        deallocate_test_memory(A, B, C, C_ref, precision);
        
        return result;
    }
    
    // 生成性能报告
    void generate_performance_report(const std::vector<BenchmarkResult>& results,
                                   const std::string& output_file = "") {
        std::ostream* output = &std::cout;
        std::ofstream file;
        
        if (!output_file.empty()) {
            file.open(output_file);
            if (file.is_open()) {
                output = &file;
            }
        }
        
        *output << std::fixed << std::setprecision(2);
        *output << "# Tensor Core Matrix Multiplication Performance Report" << std::endl;
        *output << "# Generated: " << std::chrono::system_clock::to_time_t(
            std::chrono::system_clock::now()) << std::endl;
        *output << "#" << std::endl;
        
        // 按版本分组显示结果
        std::map<std::string, std::vector<BenchmarkResult>> results_by_version;
        for (const auto& result : results) {
            results_by_version[result.version_id].push_back(result);
        }
        
        for (const auto& [version_id, version_results] : results_by_version) {
            *output << "## " << version_id << std::endl;
            *output << std::endl;
            *output << "| 矩阵尺寸 | 精度 | TFLOPS | 延迟(ms) | 带宽(GB/s) | ";
            if (config_.compare_with_cublas) {
                *output << "cuBLAS TFLOPS | 加速比 | ";
            }
            *output << "内存使用(MB) |" << std::endl;
            *output << "|---------|------|--------|----------|------------|";
            if (config_.compare_with_cublas) {
                *output << "-------------|--------|";
            }
            *output << "-------------|" << std::endl;
            
            for (const auto& result : version_results) {
                *output << "| " << result.dims.m << "x" << result.dims.n << "x" << result.dims.k
                       << " | " << precision_to_string(result.precision)
                       << " | " << result.tflops
                       << " | " << result.latency_ms
                       << " | " << result.bandwidth_gb_s;
                
                if (config_.compare_with_cublas) {
                    *output << " | " << result.cublas_tflops
                           << " | " << result.speedup_vs_cublas;
                }
                
                *output << " | " << (result.memory_usage / (1024 * 1024)) << " |" << std::endl;
            }
            *output << std::endl;
        }
        
        // 性能排名
        *output << "## Performance Ranking" << std::endl;
        *output << std::endl;
        
        auto sorted_results = results;
        std::sort(sorted_results.begin(), sorted_results.end(),
                 [](const BenchmarkResult& a, const BenchmarkResult& b) {
                     return a.tflops > b.tflops;
                 });
        
        *output << "| 排名 | 版本 | 矩阵尺寸 | 精度 | TFLOPS |" << std::endl;
        *output << "|------|------|----------|------|--------|" << std::endl;
        
        for (size_t i = 0; i < std::min(size_t(10), sorted_results.size()); i++) {
            const auto& result = sorted_results[i];
            *output << "| " << (i + 1)
                   << " | " << result.version_id
                   << " | " << result.dims.m << "x" << result.dims.n << "x" << result.dims.k
                   << " | " << precision_to_string(result.precision)
                   << " | " << result.tflops << " |" << std::endl;
        }
        
        if (file.is_open()) {
            file.close();
            std::cout << "性能报告已保存到: " << output_file << std::endl;
        }
    }
    
    // 内存带宽测试
    double measure_memory_bandwidth(const std::string& version_id,
                                  const MatrixDims& dims,
                                  PrecisionType precision) {
        // 简化的带宽测试
        size_t total_bytes = (static_cast<size_t>(dims.m) * dims.k + 
                             static_cast<size_t>(dims.k) * dims.n +
                             static_cast<size_t>(dims.m) * dims.n) *
                            get_element_size(precision);
        
        auto start = std::chrono::high_resolution_clock::now();
        
        // 执行多次操作以获得稳定的带宽测量
        for (int i = 0; i < 10; i++) {
            TensorCoreAPI::matrix_multiply(version_id, nullptr, nullptr, nullptr,
                                         dims.m, dims.n, dims.k, precision);
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        
        double total_time_s = duration.count() / 1e6 / 10.0;
        return (total_bytes / total_time_s) / (1024.0 * 1024.0 * 1024.0); // GB/s
    }
    
    // cuBLAS基准测试
    double benchmark_cublas_gemm(const MatrixDims& dims, PrecisionType precision) {
        // 这里应该集成cuBLAS调用
        // 为了简化，返回一个模拟值
        return 100.0; // 模拟cuBLAS性能
    }
    
private:
    BenchmarkConfig config_;
    void* cublas_handle_ = nullptr;
    
    // cuBLAS初始化和清理
    void initialize_cublas() {
        // cublasCreate(&cublas_handle_);
    }
    
    void cleanup_cublas() {
        // if (cublas_handle_) cublasDestroy(cublas_handle_);
    }
    
    // 内存分配和释放
    void allocate_test_memory(const MatrixDims& dims, PrecisionType precision,
                            void** A, void** B, void** C, void** C_ref) {
        size_t size_a = static_cast<size_t>(dims.m) * dims.k * get_element_size(precision);
        size_t size_b = static_cast<size_t>(dims.k) * dims.n * get_element_size(precision);
        size_t size_c = static_cast<size_t>(dims.m) * dims.n * sizeof(float);
        
        cudaMalloc(A, size_a);
        cudaMalloc(B, size_b);
        cudaMalloc(C, size_c);
        cudaMalloc(C_ref, size_c);
    }
    
    void deallocate_test_memory(void* A, void* B, void* C, void* C_ref,
                              PrecisionType precision) {
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
        cudaFree(C_ref);
    }
    
    // 数据初始化
    void initialize_test_data(void* A, void* B, const MatrixDims& dims,
                            PrecisionType precision) {
        // 根据精度类型初始化数据
        switch (precision) {
            case PrecisionType::FP16:
                initialize_half_data(static_cast<half*>(A), static_cast<half*>(B), dims);
                break;
            case PrecisionType::BF16:
                initialize_bf16_data(static_cast<nv_bfloat16*>(A), 
                                   static_cast<nv_bfloat16*>(B), dims);
                break;
            case PrecisionType::FP32:
                initialize_float_data(static_cast<float*>(A), static_cast<float*>(B), dims);
                break;
            default:
                break;
        }
    }
    
    void initialize_half_data(half* A, half* B, const MatrixDims& dims) {
        // 初始化为随机数据
        std::vector<float> temp_a(dims.m * dims.k);
        std::vector<float> temp_b(dims.k * dims.n);
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        
        for (auto& val : temp_a) val = dis(gen);
        for (auto& val : temp_b) val = dis(gen);
        
        // 转换为half
        for (size_t i = 0; i < temp_a.size(); i++) {
            A[i] = __float2half(temp_a[i]);
        }
        for (size_t i = 0; i < temp_b.size(); i++) {
            B[i] = __float2half(temp_b[i]);
        }
    }
    
    void initialize_bf16_data(nv_bfloat16* A, nv_bfloat16* B, const MatrixDims& dims) {
        std::vector<float> temp_a(dims.m * dims.k);
        std::vector<float> temp_b(dims.k * dims.n);
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        
        for (auto& val : temp_a) val = dis(gen);
        for (auto& val : temp_b) val = dis(gen);
        
        for (size_t i = 0; i < temp_a.size(); i++) {
            A[i] = __float2bfloat16(temp_a[i]);
        }
        for (size_t i = 0; i < temp_b.size(); i++) {
            B[i] = __float2bfloat16(temp_b[i]);
        }
    }
    
    void initialize_float_data(float* A, float* B, const MatrixDims& dims) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        
        for (int i = 0; i < dims.m * dims.k; i++) {
            A[i] = dis(gen);
        }
        for (int i = 0; i < dims.k * dims.n; i++) {
            B[i] = dis(gen);
        }
    }
    
    // 工具函数
    size_t get_element_size(PrecisionType precision) {
        switch (precision) {
            case PrecisionType::FP32: return sizeof(float);
            case PrecisionType::FP16: return sizeof(half);
            case PrecisionType::BF16: return sizeof(nv_bfloat16);
            case PrecisionType::FP8: return 1;
            case PrecisionType::INT8: return sizeof(int8_t);
            default: return sizeof(float);
        }
    }
    
    double calculate_tflops(const MatrixDims& dims, PrecisionType precision, double latency_ms) {
        // TFLOPS = (2 * M * N * K) / (latency_ms * 1e9)
        long long operations = 2LL * dims.m * dims.n * dims.k;
        double time_s = latency_ms / 1000.0;
        return operations / (time_s * 1e9);
    }
    
    double calculate_mean(const std::vector<double>& values) {
        if (values.empty()) return 0.0;
        double sum = std::accumulate(values.begin(), values.end(), 0.0);
        return sum / values.size();
    }
    
    size_t calculate_memory_usage(const MatrixDims& dims, PrecisionType precision) {
        size_t element_size = get_element_size(precision);
        return (static_cast<size_t>(dims.m) * dims.k + 
                static_cast<size_t>(dims.k) * dims.n +
                static_cast<size_t>(dims.m) * dims.n) * element_size;
    }
    
    bool is_precision_supported(const VersionInfo& version, PrecisionType precision) {
        // 简化的精度支持检查
        switch (precision) {
            case PrecisionType::FP16:
                return version.precision == PrecisionType::FP16 || 
                       version.precision == PrecisionType::AUTO;
            case PrecisionType::BF16:
                return version.arch == ArchitectureType::AMPERE || 
                       version.arch == ArchitectureType::HOPPER;
            case PrecisionType::FP8:
                return version.arch == ArchitectureType::HOPPER;
            case PrecisionType::INT8:
                return true; // 大多数架构都支持INT8
            default:
                return true;
        }
    }
    
    std::string precision_to_string(PrecisionType precision) {
        switch (precision) {
            case PrecisionType::FP32: return "FP32";
            case PrecisionType::FP16: return "FP16";
            case PrecisionType::BF16: return "BF16";
            case PrecisionType::FP8: return "FP8";
            case PrecisionType::INT8: return "INT8";
            default: return "AUTO";
        }
    }
    
    void print_benchmark_result(const BenchmarkResult& result) {
        std::cout << "  结果: " << std::fixed << std::setprecision(2)
                 << result.tflops << " TFLOPS, "
                 << result.latency_ms << " ms";
        
        if (config_.compare_with_cublas && result.cublas_tflops > 0) {
            std::cout << ", cuBLAS: " << result.cublas_tflops 
                     << " TFLOPS (加速比: " << result.speedup_vs_cublas << "x)";
        }
        
        std::cout << std::endl;
    }
};

// 便捷函数
namespace benchmark_utils {

// 快速基准测试
std::vector<TensorCoreBenchmark::BenchmarkResult> quick_benchmark(
    const std::vector<MatrixDims>& sizes = {
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096)
    }) {
    
    TensorCoreBenchmark::BenchmarkConfig config;
    config.test_sizes = sizes;
    config.test_precisions = {PrecisionType::FP16, PrecisionType::BF16};
    config.benchmark_iterations = 50;
    
    TensorCoreBenchmark benchmark(config);
    return benchmark.run_full_benchmark();
}

// 完整基准测试
std::vector<TensorCoreBenchmark::BenchmarkResult> comprehensive_benchmark() {
    TensorCoreBenchmark::BenchmarkConfig config;
    
    // 测试矩阵尺寸
    config.test_sizes = {
        MatrixDims(512, 512, 512),
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096),
        MatrixDims(8192, 8192, 8192)
    };
    
    // 测试精度
    config.test_precisions = {
        PrecisionType::FP32,
        PrecisionType::FP16,
        PrecisionType::BF16,
        PrecisionType::INT8
    };
    
    config.warmup_iterations = 20;
    config.benchmark_iterations = 100;
    config.compare_with_cublas = true;
    config.enable_memory_bandwidth_test = true;
    
    TensorCoreBenchmark benchmark(config);
    return benchmark.run_full_benchmark();
}

// 生成HTML报告
void generate_html_report(const std::vector<TensorCoreBenchmark::BenchmarkResult>& results,
                         const std::string& output_file = "benchmark_report.html") {
    std::ofstream file(output_file);
    if (!file.is_open()) {
        std::cerr << "无法创建报告文件: " << output_file << std::endl;
        return;
    }
    
    file << "<!DOCTYPE html>" << std::endl;
    file << "<html><head><title>Tensor Core Benchmark Report</title>" << std::endl;
    file << "<style>table { border-collapse: collapse; } th, td { border: 1px solid #ddd; padding: 8px; } th { background-color: #f2f2f2; }</style>" << std::endl;
    file << "</head><body>" << std::endl;
    file << "<h1>Tensor Core Matrix Multiplication Performance Report</h1>" << std::endl;
    file << "<table><tr><th>Version</th><th>Matrix Size</th><th>Precision</th><th>TFLOPS</th><th>Latency (ms)</th></tr>" << std::endl;
    
    for (const auto& result : results) {
        file << "<tr><td>" << result.version_id << "</td><td>"
             << result.dims.m << "x" << result.dims.n << "x" << result.dims.k << "</td><td>"
             << precision_to_string(result.precision) << "</td><td>"
             << std::fixed << std::setprecision(2) << result.tflops << "</td><td>"
             << result.latency_ms << "</td></tr>" << std::endl;
    }
    
    file << "</table></body></html>" << std::endl;
    file.close();
    
    std::cout << "HTML报告已生成: " << output_file << std::endl;
}

} // namespace benchmark_utils

// 主函数示例
int main() {
    std::cout << "Tensor Core Matrix Multiplication Benchmark" << std::endl;
    std::cout << "===========================================" << std::endl;
    
    // 初始化Tensor Core API
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    try {
        // 运行快速基准测试
        std::cout << "运行快速基准测试..." << std::endl;
        auto quick_results = benchmark_utils::quick_benchmark();
        
        // 生成报告
        TensorCoreBenchmark benchmark;
        benchmark.generate_performance_report(quick_results, "quick_benchmark.txt");
        
        // 可选：运行完整基准测试
        std::cout << "是否运行完整基准测试？(y/n): ";
        char choice;
        std::cin >> choice;
        
        if (choice == 'y' || choice == 'Y') {
            std::cout << "运行完整基准测试..." << std::endl;
            auto full_results = benchmark_utils::comprehensive_benchmark();
            benchmark.generate_performance_report(full_results, "full_benchmark.txt");
            
            // 生成HTML报告
            benchmark_utils::generate_html_report(full_results, "full_benchmark.html");
        }
        
    } catch (const std::exception& e) {
        std::cerr << "基准测试异常: " << e.what() << std::endl;
    }
    
    // 清理
    TensorCoreAPI::shutdown();
    
    return 0;
}/*
 * Tensor Core矩阵乘法性能测试文件
 * 包含完整的基准测试和性能分析功能
 */

#include "tensor_core_api.h"
#include "tensor_core_version_manager.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

// =============================================================================
// 测试配置和常量
// =============================================================================

// 标准测试矩阵尺寸
static const int STANDARD_MATRIX_SIZES[] = {
    64, 128, 256, 512, 1024, 2048, 4096
};
static const int NUM_STANDARD_SIZES = sizeof(STANDARD_MATRIX_SIZES) / sizeof(STANDARD_MATRIX_SIZES[0]);

// 测试精度列表
static const TensorCorePrecision TEST_PRECISIONS[] = {
    PRECISION_FP16,
    PRECISION_FP8,
    PRECISION_INT8
};
static const int NUM_TEST_PRECISIONS = sizeof(TEST_PRECISIONS) / sizeof(TEST_PRECISIONS[0]);

// 测试架构列表
static const TensorCoreArchitecture TEST_ARCHITECTURES[] = {
    TENSOR_CORE_AMPERE,
    TENSOR_CORE_HOPPER,
    TENSOR_CORE_CLUSTER
};
static const int NUM_TEST_ARCHITECTURES = sizeof(TEST_ARCHITECTURES) / sizeof(TEST_ARCHITECTURES[0]);

// =============================================================================
// 内存分配和初始化函数
// =============================================================================

/**
 * 分配并初始化测试矩阵
 */
void* allocate_test_matrix(int size, TensorCorePrecision precision) {
    size_t element_size = 0;
    
    switch (precision) {
        case PRECISION_FP32: element_size = sizeof(float); break;
        case PRECISION_FP16: element_size = sizeof(half); break;
        case PRECISION_FP8: element_size = sizeof(__nv_fp8_e4m3); break;
        case PRECISION_INT8: element_size = sizeof(int8_t); break;
        default: element_size = sizeof(float); break;
    }
    
    size_t total_size = (size_t)size * size * element_size;
    void* matrix = tensor_core_malloc(total_size);
    
    if (matrix) {
        // 初始化为随机数据
        tensor_core_generate_random_data(matrix, total_size, precision, (unsigned int)time(NULL));
    }
    
    return matrix;
}

/**
 * 释放测试矩阵
 */
void free_test_matrix(void* matrix) {
    if (matrix) {
        tensor_core_free(matrix);
    }
}

// =============================================================================
// 性能测试核心函数
// =============================================================================

/**
 * 执行单次性能测试
 */
TensorCoreBenchmarkResult run_single_benchmark(
    int matrix_size,
    TensorCorePrecision precision,
    TensorCoreArchitecture architecture) {
    
    TensorCoreBenchmarkResult result = {0};
    result.matrix_size = matrix_size;
    result.precision = precision;
    result.architecture = architecture;
    
    // 分配测试矩阵
    void* A = allocate_test_matrix(matrix_size, precision);
    void* B = allocate_test_matrix(matrix_size, precision);
    void* C = allocate_test_matrix(matrix_size, precision);
    
    if (!A || !B || !C) {
        result.error_code = cudaErrorMemoryAllocation;
        goto cleanup;
    }
    
    // 预热运行
    for (int i = 0; i < BENCHMARK_WARMUP_ITERATIONS; i++) {
        result.error_code = tensor_core_matrix_multiply(A, B, C, matrix_size, matrix_size, matrix_size, precision, architecture);
        if (result.error_code != cudaSuccess) {
            goto cleanup;
        }
        cudaDeviceSynchronize();
    }
    
    // 正式测试
    float total_time = 0.0f;
    float min_time = 1e9f;
    float max_time = 0.0f;
    int successful_runs = 0;
    
    for (int i = 0; i < BENCHMARK_TEST_ITERATIONS; i++) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        result.error_code = tensor_core_matrix_multiply(A, B, C, matrix_size, matrix_size, matrix_size, precision, architecture);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        if (result.error_code == cudaSuccess) {
            float elapsed_time;
            cudaEventElapsedTime(&elapsed_time, start, stop);
            
            total_time += elapsed_time;
            min_time = fminf(min_time, elapsed_time);
            max_time = fmaxf(max_time, elapsed_time);
            successful_runs++;
        }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        if (result.error_code != cudaSuccess) {
            break;
        }
    }
    
    if (successful_runs > 0) {
        result.avg_time_ms = total_time / successful_runs;
        result.min_time_ms = min_time;
        result.max_time_ms = max_time;
        
        // 计算内存带宽和吞吐量
        size_t element_size = (precision == PRECISION_FP16) ? sizeof(half) :
                             (precision == PRECISION_FP8) ? sizeof(__nv_fp8_e4m3) :
                             (precision == PRECISION_INT8) ? sizeof(int8_t) : sizeof(float);
        
        size_t memory_ops = (size_t)matrix_size * matrix_size * matrix_size * 2 * element_size; // 读取A和B
        size_t memory_bandwidth = memory_ops / (result.avg_time_ms / 1000.0f) / (1024.0f * 1024.0f * 1024.0f); // GB/s
        
        result.bandwidth_gb_s = (float)memory_bandwidth;
        
        // 计算TFLOPS (假设每个矩阵元素计算需要2个操作：乘法和加法)
        double total_ops = 2.0 * matrix_size * matrix_size * matrix_size;
        result.throughput_tflops = (float)(total_ops / (result.avg_time_ms / 1000.0f) / 1e12f);
    }
    
cleanup:
    free_test_matrix(A);
    free_test_matrix(B);
    free_test_matrix(C);
    
    return result;
}

/**
 * 运行完整的性能测试套件
 */
cudaError_t tensor_core_full_benchmark(TensorCoreBenchmarkResult* results, int* num_results) {
    if (!results || !num_results) {
        return cudaErrorInvalidValue;
    }
    
    // 初始化CUDA
    cudaError_t error = tensor_core_init();
    if (error != cudaSuccess) {
        return error;
    }
    
    // 检测可用架构
    TensorCoreArchitecture supported_archs[10];
    int num_supported = tensor_core_get_supported_architectures(supported_archs, 10);
    
    int result_index = 0;
    
    // 对每个标准矩阵尺寸进行测试
    for (int size_idx = 0; size_idx < NUM_STANDARD_SIZES && result_index < *num_results; size_idx++) {
        int matrix_size = STANDARD_MATRIX_SIZES[size_idx];
        
        // 对每个支持的精度进行测试
        for (int prec_idx = 0; prec_idx < NUM_TEST_PRECISIONS && result_index < *num_results; prec_idx++) {
            TensorCorePrecision precision = TEST_PRECISIONS[prec_idx];
            
            // 对每个支持的架构进行测试
            for (int arch_idx = 0; arch_idx < num_supported && result_index < *num_results; arch_idx++) {
                TensorCoreArchitecture architecture = supported_archs[arch_idx];
                
                // 检查精度是否被架构支持
                if (!is_precision_supported(architecture, precision)) {
                    continue;
                }
                
                printf("测试中: 矩阵大小=%d, 精度=%s, 架构=%s\n",
                       matrix_size,
                       get_precision_name(precision),
                       get_architecture_name(architecture));
                
                results[result_index] = run_single_benchmark(matrix_size, precision, architecture);
                result_index++;
            }
        }
    }
    
    *num_results = result_index;
    return cudaSuccess;
}

/**
 * 运行自定义性能测试
 */
cudaError_t tensor_core_benchmark(
    const int* matrix_sizes,
    int num_sizes,
    TensorCorePrecision precision,
    TensorCoreArchitecture architecture,
    TensorCoreBenchmarkResult* results,
    int* num_results) {
    
    if (!matrix_sizes || !results || !num_results) {
        return cudaErrorInvalidValue;
    }
    
    // 初始化CUDA
    cudaError_t error = tensor_core_init();
    if (error != cudaSuccess) {
        return error;
    }
    
    int result_index = 0;
    
    // 对每个矩阵尺寸进行测试
    for (int size_idx = 0; size_idx < num_sizes && result_index < *num_results; size_idx++) {
        int matrix_size = matrix_sizes[size_idx];
        
        printf("测试中: 矩阵大小=%d, 精度=%s, 架构=%s\n",
               matrix_size,
               get_precision_name(precision),
               get_architecture_name(architecture));
        
        results[result_index] = run_single_benchmark(matrix_size, precision, architecture);
        result_index++;
    }
    
    *num_results = result_index;
    return cudaSuccess;
}

// =============================================================================
// 结果分析和报告生成
// =============================================================================

/**
 * 打印性能测试结果表格
 */
void tensor_core_print_benchmark_results(const TensorCoreBenchmarkResult* results, int num_results) {
    if (!results || num_results <= 0) {
        printf("没有可显示的测试结果\n");
        return;
    }
    
    printf("\n=== Tensor Core矩阵乘法性能测试结果 ===\n\n");
    
    // 表头
    printf("%-8s %-8s %-10s %-12s %-12s %-12s %-15s %-15s %-10s\n",
           "矩阵大小", "精度", "架构", "平均时间(ms)", "最小时间(ms)", "最大时间(ms)", "内存带宽(GB/s)", "计算吞吐量(TFLOPS)", "状态");
    printf("-------- -------- ---------- ------------ ------------ ------------ --------------- --------------- --------\n");
    
    // 数据行
    for (int i = 0; i < num_results; i++) {
        const TensorCoreBenchmarkResult& result = results[i];
        
        const char* status = (result.error_code == cudaSuccess) ? "成功" : "失败";
        
        printf("%-8d %-8s %-10s %-12.3f %-12.3f %-12.3f %-15.2f %-15.3f %-10s\n",
               result.matrix_size,
               get_precision_name(result.precision),
               get_architecture_name(result.architecture),
               result.avg_time_ms,
               result.min_time_ms,
               result.max_time_ms,
               result.bandwidth_gb_s,
               result.throughput_tflops,
               status);
    }
    
    printf("\n");
}

/**
 * 生成详细的性能分析报告
 */
void generate_detailed_report(const TensorCoreBenchmarkResult* results, int num_results) {
    if (!results || num_results <= 0) return;
    
    printf("\n=== 详细性能分析报告 ===\n\n");
    
    // 按精度分组分析
    for (int prec_idx = 0; prec_idx < NUM_TEST_PRECISIONS; prec_idx++) {
        TensorCorePrecision precision = TEST_PRECISIONS[prec_idx];
        
        printf("精度: %s\n", get_precision_name(precision));
        printf("--------------------------------\n");
        
        // 找到该精度的所有结果
        for (int i = 0; i < num_results; i++) {
            if (results[i].precision == precision && results[i].error_code == cudaSuccess) {
                printf("  矩阵大小: %d, 架构: %s\n", results[i].matrix_size, get_architecture_name(results[i].architecture));
                printf("    执行时间: %.3f ms (最小: %.3f, 最大: %.3f)\n", 
                       results[i].avg_time_ms, results[i].min_time_ms, results[i].max_time_ms);
                printf("    内存带宽: %.2f GB/s\n", results[i].bandwidth_gb_s);
                printf("    计算吞吐量: %.3f TFLOPS\n", results[i].throughput_tflops);
                printf("\n");
            }
        }
        printf("\n");
    }
    
    // 性能趋势分析
    printf("性能趋势分析:\n");
    printf("--------------------------------\n");
    
    // 找到FP16在Ampere和Hopper架构上的性能对比
    for (int i = 0; i < num_results; i++) {
        if (results[i].precision == PRECISION_FP16 && results[i].error_code == cudaSuccess) {
            printf("FP16 @ %s (矩阵大小 %d): %.3f TFLOPS\n",
                   get_architecture_name(results[i].architecture),
                   results[i].matrix_size,
                   results[i].throughput_tflops);
        }
    }
}

/**
 * 生成CSV格式报告
 */
cudaError_t tensor_core_generate_report(const TensorCoreBenchmarkResult* results, int num_results, const char* filename) {
    if (!results || !filename) {
        return cudaErrorInvalidValue;
    }
    
    FILE* file = fopen(filename, "w");
    if (!file) {
        return cudaErrorFileNotFound;
    }
    
    // 写入CSV表头
    fprintf(file, "Matrix Size,Precision,Architecture,Avg Time (ms),Min Time (ms),Max Time (ms),Memory Bandwidth (GB/s),Throughput (TFLOPS),Status\n");
    
    // 写入数据
    for (int i = 0; i < num_results; i++) {
        const TensorCoreBenchmarkResult& result = results[i];
        const char* status = (result.error_code == cudaSuccess) ? "Success" : "Failed";
        
        fprintf(file, "%d,%s,%s,%.3f,%.3f,%.3f,%.2f,%.3f,%s\n",
                result.matrix_size,
                get_precision_name(result.precision),
                get_architecture_name(result.architecture),
                result.avg_time_ms,
                result.min_time_ms,
                result.max_time_ms,
                result.bandwidth_gb_s,
                result.throughput_tflops,
                status);
    }
    
    fclose(file);
    return cudaSuccess;
}

// =============================================================================
// 验证测试函数
// =============================================================================

/**
 * 验证矩阵乘法结果的正确性
 */
bool tensor_core_verify_result(
    const void* A,
    const void* B,
    const void* C,
    int M,
    int N,
    int K,
    TensorCorePrecision precision,
    float tolerance) {
    
    // 分配CPU内存进行参考计算
    size_t element_size = (precision == PRECISION_FP16) ? sizeof(half) :
                         (precision == PRECISION_FP8) ? sizeof(__nv_fp8_e4m3) :
                         (precision == PRECISION_INT8) ? sizeof(int8_t) : sizeof(float);
    
    size_t A_size = (size_t)M * K * element_size;
    size_t B_size = (size_t)K * N * element_size;
    size_t C_size = (size_t)M * N * element_size;
    
    void* A_host = malloc(A_size);
    void* B_host = malloc(B_size);
    void* C_host = malloc(C_size);
    void* C_ref = malloc(C_size);
    
    if (!A_host || !B_host || !C_host || !C_ref) {
        free(A_host); free(B_host); free(C_host); free(C_ref);
        return false;
    }
    
    // 复制数据到主机
    cudaMemcpy(A_host, A, A_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(B_host, B, B_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(C_host, C, C_size, cudaMemcpyDeviceToHost);
    
    // CPU参考计算
    if (precision == PRECISION_FP32 || precision == PRECISION_FP16) {
        float* A_f = (float*)A_host;
        float* B_f = (float*)B_host;
        float* C_f = (float*)C_ref;
        float* C_calc = (float*)C_host;
        
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A_f[i * K + k] * B_f[k * N + j];
                }
                C_f[i * N + j] = sum;
            }
        }
        
        // 比较结果
        for (int i = 0; i < M * N; i++) {
            if (fabsf(C_f[i] - C_calc[i]) > tolerance) {
                printf("验证失败: 元素 %d, 计算值: %f, 参考值: %f, 误差: %f\n",
                       i, C_calc[i], C_f[i], fabsf(C_f[i] - C_calc[i]));
                free(A_host); free(B_host); free(C_host); free(C_ref);
                return false;
            }
        }
    }
    
    free(A_host); free(B_host); free(C_host); free(C_ref);
    return true;
}

/**
 * 生成随机测试数据
 */
void tensor_core_generate_random_data(void* data, size_t size, TensorCorePrecision precision, unsigned int seed) {
    srand(seed);
    
    switch (precision) {
        case PRECISION_FP32: {
            float* fdata = (float*)data;
            for (size_t i = 0; i < size / sizeof(float); i++) {
                fdata[i] = (float)(rand() % 1000) / 100.0f;
            }
            break;
        }
        case PRECISION_FP16: {
            half* hdata = (half*)data;
            for (size_t i = 0; i < size / sizeof(half); i++) {
                hdata[i] = __float2half((float)(rand() % 1000) / 100.0f);
            }
            break;
        }
        case PRECISION_FP8: {
            __nv_fp8_e4m3* f8data = (__nv_fp8_e4m3*)data;
            for (size_t i = 0; i < size / sizeof(__nv_fp8_e4m3); i++) {
                f8data[i] = __nv_fp8_e4m3((float)(rand() % 1000) / 100.0f);
            }
            break;
        }
        case PRECISION_INT8: {
            int8_t* idata = (int8_t*)data;
            for (size_t i = 0; i < size / sizeof(int8_t); i++) {
                idata[i] = (int8_t)(rand() % 100 - 50);
            }
            break;
        }
    }
}

// =============================================================================
// 主测试程序
// =============================================================================

int main() {
    printf("Tensor Core矩阵乘法性能测试\n");
    printf("============================\n\n");
    
    // 初始化CUDA
    cudaError_t error = tensor_core_init();
    if (error != cudaSuccess) {
        printf("CUDA初始化失败: %s\n", cudaGetErrorString(error));
        return 1;
    }
    
    // 检测架构信息
    TensorCoreArchitecture detected_arch = detect_tensor_core_architecture();
    printf("检测到的架构: %s\n\n", get_architecture_name(detected_arch));
    
    // 运行完整基准测试
    const int MAX_RESULTS = 100;
    TensorCoreBenchmarkResult results[MAX_RESULTS];
    int num_results = MAX_RESULTS;
    
    error = tensor_core_full_benchmark(results, &num_results);
    if (error != cudaSuccess) {
        printf("基准测试失败: %s\n", cudaGetErrorString(error));
        tensor_core_cleanup();
        return 1;
    }
    
    // 显示结果
    tensor_core_print_benchmark_results(results, num_results);
    
    // 生成详细报告
    generate_detailed_report(results, num_results);
    
    // 生成CSV报告
    error = tensor_core_generate_report(results, num_results, "tensor_core_benchmark_results.csv");
    if (error == cudaSuccess) {
        printf("CSV报告已保存到: tensor_core_benchmark_results.csv\n");
    }
    
    // 清理资源
    tensor_core_cleanup();
    
    printf("\n测试完成!\n");
    return 0;
}