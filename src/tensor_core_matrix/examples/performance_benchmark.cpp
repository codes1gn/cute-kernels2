#include "../tensor_core_api.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <numeric>

using namespace tensor_core;
using namespace tensor_core::convenience;

// 性能测试结果
struct PerformanceResult {
    std::string version_id;
    std::string version_name;
    double tflops;
    double bandwidth_gb_s;
    double latency_ms;
    float occupancy;
    double power_watts;
    size_t memory_usage;
    std::vector<double> iteration_times;
    bool success;
    std::string error_message;
};

// 性能基准测试类
class PerformanceBenchmark {
public:
    struct BenchmarkConfig {
        std::vector<MatrixDims> test_sizes;
        std::vector<PrecisionType> test_precisions;
        int warmup_iterations;
        int benchmark_iterations;
        bool enable_power_measurement;
        bool compare_with_cublas;
        
        BenchmarkConfig() : warmup_iterations(10), benchmark_iterations(50),
                           enable_power_measurement(false), compare_with_cublas(false) {}
    };
    
    PerformanceBenchmark(const BenchmarkConfig& config = BenchmarkConfig{}) 
        : config_(config) {}
    
    // 运行完整基准测试
    std::vector<PerformanceResult> run_full_benchmark() {
        std::vector<PerformanceResult> results;
        
        std::cout << "=== Tensor Core 性能基准测试 ===" << std::endl;
        std::cout << "配置:" << std::endl;
        std::cout << "  预热迭代: " << config_.warmup_iterations << std::endl;
        std::cout << "  基准迭代: " << config_.benchmark_iterations << std::endl;
        std::cout << "  测试尺寸: " << config_.test_sizes.size() << std::endl;
        std::cout << "  测试精度: " << config_.test_precisions.size() << std::endl;
        std::cout << std::endl;
        
        // 获取可用版本
        auto available_versions = TensorCoreAPI::get_available_versions();
        std::cout << "可用版本: " << available_versions.size() << std::endl;
        
        for (const auto& version : available_versions) {
            std::cout << "  - " << version.id << ": " << version.name << std::endl;
        }
        std::cout << std::endl;
        
        // 对每个版本进行测试
        for (const auto& version : available_versions) {
            std::cout << "测试版本: " << version.name << std::endl;
            
            for (const auto& dims : config_.test_sizes) {
                for (const auto& precision : config_.test_precisions) {
                    // 检查版本是否支持当前精度
                    if (!is_precision_supported(version, precision)) {
                        std::cout << "  跳过 " << dims.m << "x" << dims.n << "x" << dims.k 
                                 << " " << precision_to_string(precision) 
                                 << " (不支持)" << std::endl;
                        continue;
                    }
                    
                    std::cout << "  测试 " << dims.m << "x" << dims.n << "x" << dims.k 
                             << " " << precision_to_string(precision) << "... ";
                    
                    auto result = benchmark_version(version, dims, precision);
                    results.push_back(result);
                    
                    if (result.success) {
                        std::cout << std::fixed << std::setprecision(1) 
                                 << result.tflops << " TFLOPS" << std::endl;
                    } else {
                        std::cout << "失败: " << result.error_message << std::endl;
                    }
                }
            }
            std::cout << std::endl;
        }
        
        return results;
    }
    
    // 基准测试单个版本
    PerformanceResult benchmark_version(const VersionInfo& version, 
                                       const MatrixDims& dims,
                                       PrecisionType precision) {
        PerformanceResult result;
        result.version_id = version.id;
        result.version_name = version.name;
        result.success = false;
        
        // 分配测试内存
        void* A = nullptr;
        void* B = nullptr;
        void* C = nullptr;
        
        size_t size_a = static_cast<size_t>(dims.m) * dims.k * get_element_size(precision);
        size_t size_b = static_cast<size_t>(dims.k) * dims.n * get_element_size(precision);
        size_t size_c = static_cast<size_t>(dims.m) * dims.n * sizeof(float);
        
        cudaError_t error = cudaMalloc(&A, size_a);
        if (error != cudaSuccess) {
            result.error_message = "A矩阵内存分配失败";
            return result;
        }
        
        error = cudaMalloc(&B, size_b);
        if (error != cudaSuccess) {
            cudaFree(A);
            result.error_message = "B矩阵内存分配失败";
            return result;
        }
        
        error = cudaMalloc(&C, size_c);
        if (error != cudaSuccess) {
            cudaFree(A);
            cudaFree(B);
            result.error_message = "C矩阵内存分配失败";
            return result;
        }
        
        try {
            // 初始化测试数据
            initialize_test_data(A, B, dims, precision);
            
            // 预热
            for (int i = 0; i < config_.warmup_iterations; i++) {
                TensorCoreAPI::matrix_multiply(version.id, A, B, C, 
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
                
                TensorCoreAPI::matrix_multiply(version.id, A, B, C,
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
            result.memory_usage = size_a + size_b + size_c;
            
            // 估算带宽 (简化计算)
            result.bandwidth_gb_s = estimate_bandwidth_gb_s(dims, precision, result.latency_ms);
            
            result.success = true;
            
        } catch (const std::exception& e) {
            result.error_message = std::string("异常: ") + e.what();
        }
        
        // 清理内存
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
        
        return result;
    }
    
    // 生成性能报告
    void generate_performance_report(const std::vector<PerformanceResult>& results,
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
        *output << "# Tensor Core Performance Benchmark Report" << std::endl;
        *output << "# Generated: " << std::chrono::system_clock::to_time_t(
            std::chrono::system_clock::now()) << std::endl;
        *output << "#" << std::endl;
        
        // 按版本分组显示结果
        std::map<std::string, std::vector<PerformanceResult>> results_by_version;
        for (const auto& result : results) {
            if (result.success) {
                results_by_version[result.version_id].push_back(result);
            }
        }
        
        for (const auto& [version_id, version_results] : results_by_version) {
            *output << "## " << version_id << std::endl;
            *output << std::endl;
            *output << "| 矩阵尺寸 | 精度 | TFLOPS | 延迟(ms) | 带宽(GB/s) | 内存(MB) |" << std::endl;
            *output << "|---------|------|--------|----------|------------|----------|" << std::endl;
            
            for (const auto& result : version_results) {
                *output << "| " << result.version_name 
                       << " | " << precision_to_string(result.precision)
                       << " | " << result.tflops
                       << " | " << result.latency_ms
                       << " | " << result.bandwidth_gb_s
                       << " | " << (result.memory_usage / (1024.0 * 1024.0)) << " |" << std::endl;
            }
            *output << std::endl;
        }
        
        // 性能排名
        *output << "## Performance Ranking" << std::endl;
        *output << std::endl;
        
        auto sorted_results = results;
        std::sort(sorted_results.begin(), sorted_results.end(),
                 [](const PerformanceResult& a, const PerformanceResult& b) {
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
    
private:
    BenchmarkConfig config_;
    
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
        long long operations = 2LL * dims.m * dims.n * dims.k;
        double time_s = latency_ms / 1000.0;
        return operations / (time_s * 1e9);
    }
    
    double calculate_mean(const std::vector<double>& values) {
        if (values.empty()) return 0.0;
        double sum = std::accumulate(values.begin(), values.end(), 0.0);
        return sum / values.size();
    }
    
    double estimate_bandwidth_gb_s(const MatrixDims& dims, PrecisionType precision, double latency_ms) {
        size_t element_size = get_element_size(precision);
        size_t total_bytes = (static_cast<size_t>(dims.m) * dims.k + 
                             static_cast<size_t>(dims.k) * dims.n +
                             static_cast<size_t>(dims.m) * dims.n) * element_size;
        double time_s = latency_ms / 1000.0;
        return (total_bytes / time_s) / (1024.0 * 1024.0 * 1024.0);
    }
    
    bool is_precision_supported(const VersionInfo& version, PrecisionType precision) {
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
                return true;
            case PrecisionType::FP32:
                return true;
            default:
                return true;
        }
    }
    
    void initialize_test_data(void* A, void* B, const MatrixDims& dims, PrecisionType precision) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
        
        switch (precision) {
            case PrecisionType::FP16: {
                half* hA = static_cast<half*>(A);
                half* hB = static_cast<half*>(B);
                for (int i = 0; i < dims.m * dims.k; i++) {
                    hA[i] = __float2half(dis(gen));
                }
                for (int i = 0; i < dims.k * dims.n; i++) {
                    hB[i] = __float2half(dis(gen));
                }
                break;
            }
            case PrecisionType::BF16: {
                nv_bfloat16* bA = static_cast<nv_bfloat16*>(A);
                nv_bfloat16* bB = static_cast<nv_bfloat16*>(B);
                for (int i = 0; i < dims.m * dims.k; i++) {
                    bA[i] = __float2bfloat16(dis(gen));
                }
                for (int i = 0; i < dims.k * dims.n; i++) {
                    bB[i] = __float2bfloat16(dis(gen));
                }
                break;
            }
            case PrecisionType::FP32: {
                float* fA = static_cast<float*>(A);
                float* fB = static_cast<float*>(B);
                for (int i = 0; i < dims.m * dims.k; i++) {
                    fA[i] = dis(gen);
                }
                for (int i = 0; i < dims.k * dims.n; i++) {
                    fB[i] = dis(gen);
                }
                break;
            }
            default:
                break;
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
};

int main() {
    std::cout << "=== Tensor Core 性能基准测试 ===" << std::endl;
    
    // 初始化
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    // 配置测试参数
    PerformanceBenchmark::BenchmarkConfig config;
    
    // 测试矩阵尺寸
    config.test_sizes = {
        MatrixDims(512, 512, 512),
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048)
    };
    
    // 测试精度
    auto gpu_arch = detect_optimal_architecture();
    if (gpu_arch == ArchitectureType::HOPPER) {
        config.test_precisions = {
            PrecisionType::FP32,
            PrecisionType::FP16,
            PrecisionType::BF16,
            PrecisionType::FP8,
            PrecisionType::INT8
        };
    } else if (gpu_arch == ArchitectureType::AMPERE) {
        config.test_precisions = {
            PrecisionType::FP32,
            PrecisionType::FP16,
            PrecisionType::BF16,
            PrecisionType::INT8
        };
    } else {
        config.test_precisions = {
            PrecisionType::FP32,
            PrecisionType::FP16,
            PrecisionType::INT8
        };
    }
    
    config.warmup_iterations = 10;
    config.benchmark_iterations = 50;
    
    // 运行基准测试
    PerformanceBenchmark benchmark(config);
    auto results = benchmark.run_full_benchmark();
    
    // 生成报告
    std::cout << "\n=== 生成性能报告 ===" << std::endl;
    benchmark.generate_performance_report(results, "performance_report.txt");
    
    // 显示快速总结
    std::cout << "\n=== 性能总结 ===" << std::endl;
    
    double best_tflops = 0.0;
    std::string best_version;
    MatrixDims best_dims;
    PrecisionType best_precision;
    
    for (const auto& result : results) {
        if (result.success && result.tflops > best_tflops) {
            best_tflops = result.tflops;
            best_version = result.version_id;
            best_dims = result.dims;
            best_precision = result.precision;
        }
    }
    
    if (best_tflops > 0) {
        std::cout << "最佳性能: " << std::fixed << std::setprecision(1) << best_tflops << " TFLOPS" << std::endl;
        std::cout << "版本: " << best_version << std::endl;
        std::cout << "矩阵: " << best_dims.m << "x" << best_dims.n << "x" << best_dims.k << std::endl;
        std::cout << "精度: " << precision_to_string(best_precision) << std::endl;
    }
    
    TensorCoreAPI::shutdown();
    
    std::cout << "\n性能基准测试完成！" << std::endl;
    
    return 0;
}