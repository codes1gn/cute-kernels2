#include "../tensor_core_version_manager.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>

using namespace tensor_core;
using namespace tensor_core::version_manager;

class PerformanceTest {
public:
    struct TestResult {
        std::string test_name;
        double tflops;
        double latency_ms;
        double bandwidth_gb_s;
        float occupancy;
        std::vector<double> iteration_times;
        bool success;
        std::string error_message;
    };
    
    // 测试矩阵乘法性能
    TestResult test_matrix_multiply_performance(const std::string& version_id, 
                                               const MatrixDims& dims,
                                               PrecisionType precision,
                                               int iterations = 50) {
        TestResult result;
        result.test_name = version_id + " (" + std::to_string(dims.m) + "x" + 
                          std::to_string(dims.n) + "x" + std::to_string(dims.k) + ")";
        result.success = false;
        
        // 分配内存
        size_t elem_size = get_element_size(precision);
        size_t size_a = static_cast<size_t>(dims.m) * dims.k * elem_size;
        size_t size_b = static_cast<size_t>(dims.k) * dims.n * elem_size;
        size_t size_c = static_cast<size_t>(dims.m) * dims.n * sizeof(float);
        
        void* d_A = nullptr;
        void* d_B = nullptr;
        void* d_C = nullptr;
        
        cudaError_t error = cudaMalloc(&d_A, size_a);
        if (error != cudaSuccess) {
            result.error_message = "A矩阵内存分配失败";
            return result;
        }
        
        error = cudaMalloc(&d_B, size_b);
        if (error != cudaSuccess) {
            cudaFree(d_A);
            result.error_message = "B矩阵内存分配失败";
            return result;
        }
        
        error = cudaMalloc(&d_C, size_c);
        if (error != cudaSuccess) {
            cudaFree(d_A);
            cudaFree(d_B);
            result.error_message = "C矩阵内存分配失败";
            return result;
        }
        
        try {
            // 初始化数据
            initialize_test_data(d_A, d_B, dims, precision);
            
            // 预热
            for (int i = 0; i < 10; i++) {
                TensorCoreAPI::matrix_multiply(version_id, d_A, d_B, d_C, 
                                             dims.m, dims.n, dims.k, precision);
                cudaDeviceSynchronize();
            }
            
            // 性能测试
            std::vector<double> times;
            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            
            for (int i = 0; i < iterations; i++) {
                cudaEventRecord(start);
                
                TensorCoreAPI::matrix_multiply(version_id, d_A, d_B, d_C,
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
            result.bandwidth_gb_s = estimate_bandwidth_gb_s(dims, precision, result.latency_ms);
            
            // 估算占用率 (简化计算)
            result.occupancy = estimate_occupancy(result.tflops, precision);
            
            result.success = true;
            
        } catch (const std::exception& e) {
            result.error_message = std::string("异常: ") + e.what();
        }
        
        // 清理
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        
        return result;
    }
    
    // 批量测试不同版本
    std::vector<TestResult> test_all_versions(const std::vector<MatrixDims>& test_sizes,
                                             PrecisionType precision,
                                             int iterations = 50) {
        std::vector<TestResult> results;
        
        auto available_versions = TensorCoreAPI::get_available_versions();
        
        for (const auto& version : available_versions) {
            for (const auto& dims : test_sizes) {
                // 检查版本是否支持当前精度
                if (!is_precision_supported(version, precision)) {
                    continue;
                }
                
                std::cout << "测试 " << version.name << " " 
                         << dims.m << "x" << dims.n << "x" << dims.k << "..." << std::endl;
                
                auto result = test_matrix_multiply_performance(version.id, dims, precision, iterations);
                results.push_back(result);
                
                if (result.success) {
                    std::cout << "  结果: " << std::fixed << std::setprecision(1) 
                             << result.tflops << " TFLOPS" << std::endl;
                } else {
                    std::cout << "  失败: " << result.error_message << std::endl;
                }
            }
        }
        
        return results;
    }
    
    // 内存带宽测试
    TestResult test_memory_bandwidth(const std::string& version_id,
                                   const MatrixDims& dims,
                                   PrecisionType precision) {
        TestResult result;
        result.test_name = version_id + " 内存带宽测试";
        result.success = false;
        
        // 简化的带宽测试
        size_t elem_size = get_element_size(precision);
        size_t total_bytes = (static_cast<size_t>(dims.m) * dims.k + 
                             static_cast<size_t>(dims.k) * dims.n +
                             static_cast<size_t>(dims.m) * dims.n) * elem_size;
        
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // 执行多次操作
        for (int i = 0; i < 10; i++) {
            TensorCoreAPI::matrix_multiply(version_id, nullptr, nullptr, nullptr,
                                         dims.m, dims.n, dims.k, precision);
        }
        
        cudaDeviceSynchronize();
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        double total_time_s = duration.count() / 1e6 / 10.0;
        result.bandwidth_gb_s = (total_bytes / total_time_s) / (1024.0 * 1024.0 * 1024.0);
        result.success = true;
        
        return result;
    }
    
    // 延迟测试
    TestResult test_latency(const std::string& version_id,
                          const MatrixDims& dims,
                          PrecisionType precision) {
        TestResult result;
        result.test_name = version_id + " 延迟测试";
        result.success = false;
        
        std::vector<double> latencies;
        
        for (int i = 0; i < 100; i++) {
            auto start_time = std::chrono::high_resolution_clock::now();
            
            TensorCoreAPI::matrix_multiply(version_id, nullptr, nullptr, nullptr,
                                         dims.m, dims.n, dims.k, precision);
            
            cudaDeviceSynchronize();
            
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
            latencies.push_back(duration.count() / 1000.0); // 转换为毫秒
        }
        
        result.latency_ms = calculate_mean(latencies);
        result.iteration_times = latencies;
        result.success = true;
        
        return result;
    }
    
    // 可扩展性测试
    std::vector<TestResult> test_scalability(const std::string& version_id,
                                            PrecisionType precision) {
        std::vector<TestResult> results;
        
        std::vector<int> sizes = {512, 1024, 2048, 4096};
        
        for (int size : sizes) {
            MatrixDims dims(size, size, size);
            auto result = test_matrix_multiply_performance(version_id, dims, precision, 20);
            results.push_back(result);
        }
        
        return results;
    }
    
    // 生成性能报告
    void generate_performance_report(const std::vector<TestResult>& results,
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
        *output << "# Tensor Core Performance Test Report" << std::endl;
        *output << "# Generated: " << std::chrono::system_clock::to_time_t(
            std::chrono::system_clock::now()) << std::endl;
        *output << "#" << std::endl;
        
        *output << "## Test Results Summary" << std::endl;
        *output << std::endl;
        *output << "| Test Name | TFLOPS | Latency(ms) | Bandwidth(GB/s) | Occupancy | Status |" << std::endl;
        *output << "|-----------|--------|-------------|-----------------|-----------|--------|" << std::endl;
        
        for (const auto& result : results) {
            *output << "| " << result.test_name
                   << " | " << result.tflops
                   << " | " << result.latency_ms
                   << " | " << result.bandwidth_gb_s
                   << " | " << result.occupancy
                   << " | " << (result.success ? "✓" : "✗") << " |" << std::endl;
        }
        
        // 性能分析
        *output << std::endl << "## Performance Analysis" << std::endl;
        
        double max_tflops = 0.0;
        double min_latency = 1e9;
        double max_bandwidth = 0.0;
        
        for (const auto& result : results) {
            if (result.success) {
                max_tflops = std::max(max_tflops, result.tflops);
                min_latency = std::min(min_latency, result.latency_ms);
                max_bandwidth = std::max(max_bandwidth, result.bandwidth_gb_s);
            }
        }
        
        *output << "- 最高性能: " << max_tflops << " TFLOPS" << std::endl;
        *output << "- 最低延迟: " << min_latency << " ms" << std::endl;
        *output << "- 最高带宽: " << max_bandwidth << " GB/s" << std::endl;
        
        // 统计信息
        *output << std::endl << "## Statistics" << std::endl;
        
        std::vector<double> tflops_values;
        std::vector<double> latency_values;
        
        for (const auto& result : results) {
            if (result.success) {
                tflops_values.push_back(result.tflops);
                latency_values.push_back(result.latency_ms);
            }
        }
        
        if (!tflops_values.empty()) {
            double mean_tflops = std::accumulate(tflops_values.begin(), tflops_values.end(), 0.0) / tflops_values.size();
            double std_tflops = calculate_stddev(tflops_values, mean_tflops);
            
            double mean_latency = std::accumulate(latency_values.begin(), latency_values.end(), 0.0) / latency_values.size();
            double std_latency = calculate_stddev(latency_values, mean_latency);
            
            *output << "- 平均性能: " << mean_tflops << " ± " << std_tflops << " TFLOPS" << std::endl;
            *output << "- 平均延迟: " << mean_latency << " ± " << std_latency << " ms" << std::endl;
        }
        
        if (file.is_open()) {
            file.close();
            std::cout << "性能报告已保存到: " << output_file << std::endl;
        }
    }
    
private:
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
    
    double calculate_stddev(const std::vector<double>& values, double mean) {
        if (values.size() <= 1) return 0.0;
        
        double variance = 0.0;
        for (double value : values) {
            variance += (value - mean) * (value - mean);
        }
        variance /= (values.size() - 1);
        
        return std::sqrt(variance);
    }
    
    double estimate_bandwidth_gb_s(const MatrixDims& dims, PrecisionType precision, double latency_ms) {
        size_t elem_size = get_element_size(precision);
        size_t total_bytes = (static_cast<size_t>(dims.m) * dims.k + 
                             static_cast<size_t>(dims.k) * dims.n +
                             static_cast<size_t>(dims.m) * dims.n) * elem_size;
        double time_s = latency_ms / 1000.0;
        return (total_bytes / time_s) / (1024.0 * 1024.0 * 1024.0);
    }
    
    float estimate_occupancy(double tflops, PrecisionType precision) {
        // 简化的占用率估算
        float theoretical_max = 1.0f;
        
        switch (precision) {
            case PrecisionType::FP32: theoretical_max = 100.0f; break;
            case PrecisionType::FP16: theoretical_max = 200.0f; break;
            case PrecisionType::BF16: theoretical_max = 200.0f; break;
            case PrecisionType::FP8: theoretical_max = 400.0f; break;
            case PrecisionType::INT8: theoretical_max = 400.0f; break;
            default: theoretical_max = 100.0f; break;
        }
        
        return std::min(1.0f, static_cast<float>(tflops / theoretical_max));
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
};

int main() {
    std::cout << "=== Tensor Core 性能测试 ===" << std::endl;
    
    // 初始化
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    PerformanceTest perf_test;
    std::vector<PerformanceTest::TestResult> all_results;
    
    // 测试配置
    std::vector<MatrixDims> test_sizes = {
        MatrixDims(512, 512, 512),
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048)
    };
    
    std::vector<PrecisionType> test_precisions = {
        PrecisionType::FP16,
        PrecisionType::BF16,
        PrecisionType::FP32
    };
    
    // 运行性能测试
    std::cout << "运行性能测试..." << std::endl;
    
    for (auto precision : test_precisions) {
        std::cout << "\n测试精度: " << static_cast<int>(precision) << std::endl;
        
        auto results = perf_test.test_all_versions(test_sizes, precision, 30);
        all_results.insert(all_results.end(), results.begin(), results.end());
    }
    
    // 生成报告
    std::cout << "\n生成性能报告..." << std::endl;
    perf_test.generate_performance_report(all_results, "performance_test_report.txt");
    
    // 显示总结
    std::cout << "\n=== 性能总结 ===" << std::endl;
    
    double best_tflops = 0.0;
    std::string best_test;
    
    for (const auto& result : all_results) {
        if (result.success && result.tflops > best_tflops) {
            best_tflops = result.tflops;
            best_test = result.test_name;
        }
    }
    
    if (best_tflops > 0) {
        std::cout << "最佳性能: " << std::fixed << std::setprecision(1) 
                 << best_tflops << " TFLOPS" << std::endl;
        std::cout << "测试: " << best_test << std::endl;
    }
    
    TensorCoreAPI::shutdown();
    
    std::cout << "\n性能测试完成！" << std::endl;
    
    return 0;
}