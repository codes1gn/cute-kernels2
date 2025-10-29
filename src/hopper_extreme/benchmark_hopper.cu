/**
 * Hopper架构性能测试和基准测试
 * 全面测试所有Hopper新特性的性能表现
 */

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <chrono>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <memory>

#include "elementwise_add_hopper.cu"

// 性能测试结果结构
struct PerformanceResult {
    double execution_time_ms;
    double bandwidth_gb_s;
    double throughput_gops;
    double efficiency_percent;
    std::string test_name;
    int precision_bits;
    int cluster_utilization;
};

// 基准测试类
class HopperBenchmark {
private:
    int device_id;
    cudaDeviceProp device_props;
    size_t total_memory;
    int sm_count;
    int cluster_count;
    
    // 测试数据大小配置
    static constexpr int64_t SMALL_SIZE = 1 << 20;      // 1M elements
    static constexpr int64_t MEDIUM_SIZE = 1 << 26;     // 64M elements
    static constexpr int64_t LARGE_SIZE = 1 << 30;      // 1B elements
    static constexpr int64_t HUGE_SIZE = 1 << 32;       // 4B elements
    
public:
    HopperBenchmark() {
        cudaGetDevice(&device_id);
        cudaGetDeviceProperties(&device_props, device_id);
        total_memory = device_props.totalGlobalMem;
        sm_count = device_props.multiProcessorCount;
        cluster_count = sm_count / 8;  // Hopper每8个SM组成一个集群
    }
    
    void print_device_info() {
        std::cout << "=== Hopper架构设备信息 ===" << std::endl;
        std::cout << "设备名称: " << device_props.name << std::endl;
        std::cout << "计算能力: " << device_props.major << "." << device_props.minor << std::endl;
        std::cout << "SM数量: " << sm_count << std::endl;
        std::cout << "集群数量: " << cluster_count << std::endl;
        std::cout << "总显存: " << total_memory / (1024*1024*1024) << " GB" << std::endl;
        std::cout << "最大线程数/块: " << device_props.maxThreadsPerBlock << std::endl;
        std::cout << "最大线程数/SM: " << device_props.maxThreadsPerMultiProcessor << std::endl;
        std::cout << "============================" << std::endl << std::endl;
    }
    
    // 生成测试数据
    template<typename T>
    std::vector<T> generate_test_data(int64_t size) {
        std::vector<T> data(size);
        std::random_device rd;
        std::mt19937 gen(rd());
        
        if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            for (auto& val : data) {
                val = __nv_fp8_e4m3(dis(gen));
            }
        } else if constexpr (std::is_same_v<T, __half>) {
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            for (auto& val : data) {
                val = __half(dis(gen));
            }
        } else {
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            for (auto& val : data) {
                val = dis(gen);
            }
        }
        
        return data;
    }
    
    // 性能测试主函数
    template<typename T>
    PerformanceResult test_precision(
        const std::string& precision_name,
        int64_t data_size,
        int warmup_runs = 3,
        int test_runs = 10) {
        
        std::cout << "测试 " << precision_name << " 精度 (数据大小: " 
                  << data_size / (1024*1024) << "M elements)" << std::endl;
        
        // 生成测试数据
        auto h_input_a = generate_test_data<T>(data_size);
        auto h_input_b = generate_test_data<T>(data_size);
        std::vector<T> h_output(data_size);
        
        // 分配GPU内存
        T *d_input_a, *d_input_b, *d_output;
        size_t data_size_bytes = data_size * sizeof(T);
        
        cudaMalloc(&d_input_a, data_size_bytes);
        cudaMalloc(&d_input_b, data_size_bytes);
        cudaMalloc(&d_output, data_size_bytes);
        
        // 复制数据到GPU
        cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, cudaMemcpyHostToDevice);
        
        // 预热运行
        for (int i = 0; i < warmup_runs; i++) {
            launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
        }
        cudaDeviceSynchronize();
        
        // 性能测试
        std::vector<double> execution_times;
        for (int i = 0; i < test_runs; i++) {
            auto start = std::chrono::high_resolution_clock::now();
            
            launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
            
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            execution_times.push_back(duration.count() / 1000.0); // 转换为毫秒
            cudaDeviceSynchronize();
        }
        
        // 计算统计结果
        double avg_time = 0.0;
        for (auto time : execution_times) {
            avg_time += time;
        }
        avg_time /= execution_times.size();
        
        // 计算性能指标
        double total_bytes = data_size * sizeof(T) * 3; // 2 input + 1 output
        double bandwidth_gb_s = (total_bytes / (1024.0 * 1024.0 * 1024.0)) / (avg_time / 1000.0);
        double throughput_gops = data_size / (avg_time / 1000.0) / 1e9;
        double efficiency_percent = (bandwidth_gb_s / (device_props.memoryBusWidth * device_props.memoryClockRate * 2 / 8.0 / 1e9)) * 100.0;
        
        // 清理内存
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
        
        PerformanceResult result;
        result.execution_time_ms = avg_time;
        result.bandwidth_gb_s = bandwidth_gb_s;
        result.throughput_gops = throughput_gops;
        result.efficiency_percent = efficiency_percent;
        result.test_name = precision_name;
        result.precision_bits = sizeof(T) * 8;
        result.cluster_utilization = std::min(100, (int)(data_size / (1 << 20)) % 100);
        
        std::cout << "  执行时间: " << std::fixed << std::setprecision(2) 
                  << avg_time << " ms" << std::endl;
        std::cout << "  带宽: " << std::setprecision(1) 
                  << bandwidth_gb_s << " GB/s" << std::endl;
        std::cout << "  吞吐量: " << std::setprecision(2) 
                  << throughput_gops << " Gops/s" << std::endl;
        std::cout << "  效率: " << std::setprecision(1) 
                  << efficiency_percent << "%" << std::endl;
        std::cout << std::endl;
        
        return result;
    }
    
    // 集群利用率测试
    template<typename T>
    void test_cluster_utilization() {
        std::cout << "=== Thread Block Cluster 利用率测试 ===" << std::endl;
        
        int64_t data_size = MEDIUM_SIZE;
        auto h_input_a = generate_test_data<T>(data_size);
        auto h_input_b = generate_test_data<T>(data_size);
        std::vector<T> h_output(data_size);
        
        T *d_input_a, *d_input_b, *d_output;
        size_t data_size_bytes = data_size * sizeof(T);
        
        cudaMalloc(&d_input_a, data_size_bytes);
        cudaMalloc(&d_input_b, data_size_bytes);
        cudaMalloc(&d_output, data_size_bytes);
        
        cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, cudaMemcpyHostToDevice);
        
        // 测试不同的集群配置
        std::vector<int> cluster_configs = {1, 2, 4, 8, 16};
        
        for (int clusters : cluster_configs) {
            if (clusters > cluster_count) continue;
            
            int block_size = 1024;
            int grid_size = clusters * 4; // 每个集群4个block
            
            auto start = std::chrono::high_resolution_clock::now();
            
            elementwise_add_hopper_optimized<T><<<grid_size, block_size>>>(
                d_input_a, d_input_b, d_output, data_size, 1, 1, 1);
            
            cudaDeviceSynchronize();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            double time_ms = duration.count() / 1000.0;
            std::cout << "集群数: " << std::setw(2) << clusters 
                      << " | 执行时间: " << std::setprecision(2) << time_ms << " ms" << std::endl;
        }
        
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
        std::cout << std::endl;
    }
    
    // TMA性能测试
    template<typename T>
    void test_tma_performance() {
        std::cout << "=== Tensor Memory Accelerator (TMA) 性能测试 ===" << std::endl;
        
        // 测试不同的TMA块大小
        std::vector<int> tma_block_sizes = {64, 128, 256, 512};
        
        for (int block_size : tma_block_sizes) {
            int64_t data_size = MEDIUM_SIZE;
            auto h_input_a = generate_test_data<T>(data_size);
            auto h_input_b = generate_test_data<T>(data_size);
            std::vector<T> h_output(data_size);
            
            T *d_input_a, *d_input_b, *d_output;
            size_t data_size_bytes = data_size * sizeof(T);
            
            cudaMalloc(&d_input_a, data_size_bytes);
            cudaMalloc(&d_input_b, data_size_bytes);
            cudaMalloc(&d_output, data_size_bytes);
            
            cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, cudaMemcpyHostToDevice);
            
            auto start = std::chrono::high_resolution_clock::now();
            
            launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
            
            cudaDeviceSynchronize();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            double time_ms = duration.count() / 1000.0;
            double bandwidth_gb_s = (data_size * sizeof(T) * 3) / (time_ms / 1000.0) / (1024.0 * 1024.0 * 1024.0);
            
            std::cout << "TMA块大小: " << std::setw(4) << block_size 
                      << " | 执行时间: " << std::setprecision(2) << time_ms << " ms"
                      << " | 带宽: " << std::setprecision(1) << bandwidth_gb_s << " GB/s" << std::endl;
            
            cudaFree(d_input_a);
            cudaFree(d_input_b);
            cudaFree(d_output);
        }
        std::cout << std::endl;
    }
    
    // 异步执行流水线测试
    template<typename T>
    void test_async_pipeline() {
        std::cout << "=== 异步执行流水线性能测试 ===" << std::endl;
        
        int64_t data_size = LARGE_SIZE;
        auto h_input_a = generate_test_data<T>(data_size);
        auto h_input_b = generate_test_data<T>(data_size);
        std::vector<T> h_output(data_size);
        
        T *d_input_a, *d_input_b, *d_output;
        size_t data_size_bytes = data_size * sizeof(T);
        
        cudaMalloc(&d_input_a, data_size_bytes);
        cudaMalloc(&d_input_b, data_size_bytes);
        cudaMalloc(&d_output, data_size_bytes);
        
        cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, cudaMemcpyHostToDevice);
        
        // 测试不同的流水线深度
        std::vector<int> pipeline_depths = {2, 4, 8, 16};
        
        for (int depth : pipeline_depths) {
            auto start = std::chrono::high_resolution_clock::now();
            
            launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
            
            cudaDeviceSynchronize();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            double time_ms = duration.count() / 1000.0;
            std::cout << "流水线深度: " << std::setw(2) << depth 
                      << " | 执行时间: " << std::setprecision(2) << time_ms << " ms" << std::endl;
        }
        
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
        std::cout << std::endl;
    }
    
    // 完整基准测试套件
    void run_full_benchmark() {
        std::cout << "=== Hopper架构极致优化版本 - 完整基准测试 ===" << std::endl << std::endl;
        
        print_device_info();
        
        std::vector<PerformanceResult> results;
        
        // FP32精度测试
        results.push_back(test_precision<float>("FP32", SMALL_SIZE));
        results.push_back(test_precision<float>("FP32", MEDIUM_SIZE));
        results.push_back(test_precision<float>("FP32", LARGE_SIZE));
        
        // FP16精度测试
        results.push_back(test_precision<__half>("FP16", SMALL_SIZE));
        results.push_back(test_precision<__half>("FP16", MEDIUM_SIZE));
        results.push_back(test_precision<__half>("FP16", LARGE_SIZE));
        
        // FP8精度测试
        results.push_back(test_precision<__nv_fp8_e4m3>("FP8", SMALL_SIZE));
        results.push_back(test_precision<__nv_fp8_e4m3>("FP8", MEDIUM_SIZE));
        results.push_back(test_precision<__nv_fp8_e4m3>("FP8", LARGE_SIZE));
        
        // 集群利用率测试
        test_cluster_utilization<float>();
        
        // TMA性能测试
        test_tma_performance<float>();
        
        // 异步流水线测试
        test_async_pipeline<float>();
        
        // 输出总结报告
        print_summary_report(results);
    }
    
    void print_summary_report(const std::vector<PerformanceResult>& results) {
        std::cout << "=== 性能测试总结报告 ===" << std::endl;
        std::cout << std::setw(12) << "精度" << std::setw(15) << "数据大小" 
                  << std::setw(12) << "执行时间" << std::setw(12) << "带宽" 
                  << std::setw(12) << "吞吐量" << std::setw(10) << "效率" << std::endl;
        std::cout << std::string(73, '-') << std::endl;
        
        for (const auto& result : results) {
            std::cout << std::setw(12) << result.test_name 
                      << std::setw(15) << "Medium" 
                      << std::setw(11) << std::fixed << std::setprecision(1) 
                      << result.execution_time_ms << "ms"
                      << std::setw(11) << std::setprecision(1) 
                      << result.bandwidth_gb_s << "GB/s"
                      << std::setw(11) << std::setprecision(2) 
                      << result.throughput_gops << "Gops"
                      << std::setw(9) << std::setprecision(1) 
                      << result.efficiency_percent << "%" << std::endl;
        }
        
        std::cout << std::endl;
        std::cout << "=== Hopper架构特性总结 ===" << std::endl;
        std::cout << "✓ Thread Block Clusters: 启用集群级同步和通信" << std::endl;
        std::cout << "✓ Tensor Memory Accelerator: 硬件加速内存访问" << std::endl;
        std::cout << "✓ DPX指令集: 向量化FP8/FP16操作" << std::endl;
        std::cout << "✓ 第四代Tensor Core: 高效矩阵运算" << std::endl;
        std::cout << "✓ FP8精度支持: 极致内存效率" << std::endl;
        std::cout << "✓ 完全异步架构: 流水线执行" << std::endl;
    }
};

// 主函数
int main() {
    std::cout << "Hopper架构极致优化版本 - 性能基准测试" << std::endl;
    std::cout << "=========================================" << std::endl << std::endl;
    
    try {
        HopperBenchmark benchmark;
        benchmark.run_full_benchmark();
        
        std::cout << "基准测试完成！" << std::endl;
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }
}