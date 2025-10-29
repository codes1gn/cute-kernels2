/**
 * Hopper架构极致优化版本 - 简单示例
 * 演示如何使用Hopper新特性进行元素级加法运算
 */

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>

#include "elementwise_add_hopper.cu"

// 辅助函数：检查CUDA错误
inline void checkCudaError(cudaError_t error, const char* message) {
    if (error != cudaSuccess) {
        std::cerr << "CUDA错误: " << message << " - " 
                  << cudaGetErrorString(error) << std::endl;
        exit(1);
    }
}

// 辅助函数：检查GPU架构
bool checkHopperArchitecture() {
    int device;
    cudaGetDevice(&device);
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    std::cout << "检测到GPU: " << prop.name << std::endl;
    std::cout << "计算能力: " << prop.major << "." << prop.minor << std::endl;
    
    if (prop.major == 9 && prop.minor == 0) {
        std::cout << "✓ 检测到Hopper架构 (sm_90)" << std::endl;
        return true;
    } else {
        std::cout << "✗ 需要Hopper架构GPU (sm_90)，当前为sm_" 
                  << prop.major << prop.minor << std::endl;
        return false;
    }
}

// 初始化测试数据
template<typename T>
void initializeTestData(std::vector<T>& data, size_t size) {
    data.resize(size);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (auto& val : data) {
        if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
            val = __nv_fp8_e4m3(dis(gen));
        } else if constexpr (std::is_same_v<T, __half>) {
            val = __half(dis(gen));
        } else {
            val = dis(gen);
        }
    }
}

// 验证结果正确性
template<typename T>
bool verifyResults(const std::vector<T>& a, const std::vector<T>& b, 
                   const std::vector<T>& result, size_t max_check = 1000) {
    size_t check_size = std::min(max_check, a.size());
    bool correct = true;
    
    for (size_t i = 0; i < check_size; i++) {
        T expected = a[i] + b[i];
        
        if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
            // FP8精度检查
            float diff = fabsf(float(result[i]) - float(expected));
            if (diff > 0.1f) {  // FP8容忍度
                std::cout << "FP8精度错误 at index " << i << ": " 
                          << "expected " << float(expected) 
                          << ", got " << float(result[i]) 
                          << ", diff " << diff << std::endl;
                correct = false;
                break;
            }
        } else if constexpr (std::is_same_v<T, __half>) {
            // FP16精度检查
            float diff = fabsf(float(result[i]) - float(expected));
            if (diff > 0.01f) {  // FP16容忍度
                std::cout << "FP16精度错误 at index " << i << ": " 
                          << "expected " << float(expected) 
                          << ", got " << float(result[i]) 
                          << ", diff " << diff << std::endl;
                correct = false;
                break;
            }
        } else {
            // FP32精确检查
            if (result[i] != expected) {
                std::cout << "精度错误 at index " << i << ": " 
                          << "expected " << expected 
                          << ", got " << result[i] << std::endl;
                correct = false;
                break;
            }
        }
    }
    
    return correct;
}

// 执行测试
template<typename T>
void runTest(const std::string& test_name, size_t data_size) {
    std::cout << "\n=== " << test_name << " 测试 ===" << std::endl;
    std::cout << "数据大小: " << data_size / (1024*1024) << "M elements" << std::endl;
    
    // 初始化测试数据
    std::vector<T> h_input_a, h_input_b, h_output;
    initializeTestData(h_input_a, data_size);
    initializeTestData(h_input_b, data_size);
    h_output.resize(data_size);
    
    // 分配GPU内存
    T *d_input_a, *d_input_b, *d_output;
    size_t data_size_bytes = data_size * sizeof(T);
    
    checkCudaError(cudaMalloc(&d_input_a, data_size_bytes), "分配输入A内存");
    checkCudaError(cudaMalloc(&d_input_b, data_size_bytes), "分配输入B内存");
    checkCudaError(cudaMalloc(&d_output, data_size_bytes), "分配输出内存");
    
    // 复制数据到GPU
    checkCudaError(cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, 
                             cudaMemcpyHostToDevice), "复制输入A");
    checkCudaError(cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, 
                             cudaMemcpyHostToDevice), "复制输入B");
    
    // 执行Hopper优化版本
    auto start = std::chrono::high_resolution_clock::now();
    
    cudaError_t err = launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
    checkCudaError(err, "启动kernel");
    
    checkCudaError(cudaDeviceSynchronize(), "同步设备");
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    double execution_time_ms = duration.count() / 1000.0;
    
    // 复制结果回主机
    checkCudaError(cudaMemcpy(h_output.data(), d_output, data_size_bytes, 
                             cudaMemcpyDeviceToHost), "复制输出");
    
    // 验证结果
    bool correct = verifyResults(h_input_a, h_input_b, h_output);
    
    // 计算性能指标
    double total_bytes = data_size * sizeof(T) * 3; // 2 input + 1 output
    double bandwidth_gb_s = (total_bytes / (1024.0 * 1024.0 * 1024.0)) / (execution_time_ms / 1000.0);
    double throughput_gops = data_size / (execution_time_ms / 1000.0) / 1e9;
    
    // 输出结果
    std::cout << "执行时间: " << std::fixed << std::setprecision(2) 
              << execution_time_ms << " ms" << std::endl;
    std::cout << "内存带宽: " << std::setprecision(1) 
              << bandwidth_gb_s << " GB/s" << std::endl;
    std::cout << "吞吐量: " << std::setprecision(2) 
              << throughput_gops << " Gops/s" << std::endl;
    std::cout << "结果验证: " << (correct ? "✓ 通过" : "✗ 失败") << std::endl;
    
    // 清理内存
    cudaFree(d_input_a);
    cudaFree(d_input_b);
    cudaFree(d_output);
}

// 演示异步执行
void demonstrateAsyncExecution() {
    std::cout << "\n=== 异步执行演示 ===" << std::endl;
    
    const size_t data_size = 1 << 26; // 64M elements
    std::vector<float> h_input_a, h_input_b, h_output;
    
    initializeTestData(h_input_a, data_size);
    initializeTestData(h_input_b, data_size);
    h_output.resize(data_size);
    
    float *d_input_a, *d_input_b, *d_output;
    size_t data_size_bytes = data_size * sizeof(float);
    
    cudaMalloc(&d_input_a, data_size_bytes);
    cudaMalloc(&d_input_b, data_size_bytes);
    cudaMalloc(&d_output, data_size_bytes);
    
    cudaMemcpy(d_input_a, h_input_a.data(), data_size_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_input_b, h_input_b.data(), data_size_bytes, cudaMemcpyHostToDevice);
    
    // 创建CUDA流
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    
    // 异步执行多个操作
    auto start = std::chrono::high_resolution_clock::now();
    
    launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size, stream1);
    
    // 在另一个流中执行其他操作
    // 这里可以添加其他CUDA操作
    
    cudaStreamSynchronize(stream1);
    cudaStreamSynchronize(stream2);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    std::cout << "异步执行时间: " << duration.count() / 1000.0 << " ms" << std::endl;
    
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);
    cudaFree(d_input_a);
    cudaFree(d_input_b);
    cudaFree(d_output);
}

// 演示不同精度的性能对比
void demonstratePrecisionComparison() {
    std::cout << "\n=== 精度性能对比 ===" << std::endl;
    
    const size_t data_size = 1 << 26; // 64M elements
    std::vector<std::string> precision_names = {"FP32", "FP16", "FP8"};
    std::vector<double> execution_times;
    
    // FP32测试
    {
        std::vector<float> h_input_a, h_input_b, h_output;
        initializeTestData(h_input_a, data_size);
        initializeTestData(h_input_b, data_size);
        h_output.resize(data_size);
        
        float *d_input_a, *d_input_b, *d_output;
        cudaMalloc(&d_input_a, data_size * sizeof(float));
        cudaMalloc(&d_input_b, data_size * sizeof(float));
        cudaMalloc(&d_output, data_size * sizeof(float));
        
        cudaMemcpy(d_input_a, h_input_a.data(), data_size * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size * sizeof(float), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        execution_times.push_back(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0);
        
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
    }
    
    // FP16测试
    {
        std::vector<__half> h_input_a, h_input_b, h_output;
        initializeTestData(h_input_a, data_size);
        initializeTestData(h_input_b, data_size);
        h_output.resize(data_size);
        
        __half *d_input_a, *d_input_b, *d_output;
        cudaMalloc(&d_input_a, data_size * sizeof(__half));
        cudaMalloc(&d_input_b, data_size * sizeof(__half));
        cudaMalloc(&d_output, data_size * sizeof(__half));
        
        cudaMemcpy(d_input_a, h_input_a.data(), data_size * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size * sizeof(__half), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        execution_times.push_back(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0);
        
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
    }
    
    // FP8测试
    {
        std::vector<__nv_fp8_e4m3> h_input_a, h_input_b, h_output;
        initializeTestData(h_input_a, data_size);
        initializeTestData(h_input_b, data_size);
        h_output.resize(data_size);
        
        __nv_fp8_e4m3 *d_input_a, *d_input_b, *d_output;
        cudaMalloc(&d_input_a, data_size * sizeof(__nv_fp8_e4m3));
        cudaMalloc(&d_input_b, data_size * sizeof(__nv_fp8_e4m3));
        cudaMalloc(&d_output, data_size * sizeof(__nv_fp8_e4m3));
        
        cudaMemcpy(d_input_a, h_input_a.data(), data_size * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice);
        cudaMemcpy(d_input_b, h_input_b.data(), data_size * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice);
        
        auto start = std::chrono::high_resolution_clock::now();
        launch_elementwise_add_hopper(d_input_a, d_input_b, d_output, data_size);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        execution_times.push_back(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0);
        
        cudaFree(d_input_a);
        cudaFree(d_input_b);
        cudaFree(d_output);
    }
    
    // 输出对比结果
    std::cout << std::setw(10) << "精度" << std::setw(15) << "执行时间(ms)" 
              << std::setw(15) << "相对性能" << std::endl;
    std::cout << std::string(40, '-') << std::endl;
    
    double base_time = execution_times[0]; // FP32作为基准
    for (size_t i = 0; i < precision_names.size(); i++) {
        double speedup = base_time / execution_times[i];
        std::cout << std::setw(10) << precision_names[i] 
                  << std::setw(14) << std::fixed << std::setprecision(2) 
                  << execution_times[i]
                  << std::setw(14) << std::setprecision(2) 
                  << speedup << "x" << std::endl;
    }
}

int main() {
    std::cout << "=== Hopper架构极致优化版本 - 演示程序 ===" << std::endl;
    
    // 检查Hopper架构
    if (!checkHopperArchitecture()) {
        std::cout << "请使用Hopper架构GPU运行此程序" << std::endl;
        return 1;
    }
    
    // 基本功能测试
    runTest<float>("FP32", 1 << 20);  // 1M elements
    runTest<__half>("FP16", 1 << 20);  // 1M elements
    runTest<__nv_fp8_e4m3>("FP8", 1 << 20);  // 1M elements
    
    // 性能测试
    std::cout << "\n=== 性能测试 ===" << std::endl;
    runTest<float>("FP32大尺寸", 1 << 26);  // 64M elements
    
    // 异步执行演示
    demonstrateAsyncExecution();
    
    // 精度对比演示
    demonstratePrecisionComparison();
    
    std::cout << "\n=== 演示完成 ===" << std::endl;
    std::cout << "所有Hopper架构特性已成功演示！" << std::endl;
    
    return 0;
}