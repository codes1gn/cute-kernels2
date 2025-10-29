#include "elementwise_add.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>

// CPU版本的elementwise add用于验证结果
template<typename T>
void elementwise_add_cpu(const T* a, const T* b, T* c, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

// 验证结果正确性
template<typename T>
bool verify_results(const T* gpu_result, const T* cpu_result, size_t n) {
    const T epsilon = sizeof(T) == 1 ? 0 : 1e-5;
    for (size_t i = 0; i < n; ++i) {
        if (std::abs(gpu_result[i] - cpu_result[i]) > epsilon) {
            std::cout << "验证失败！索引 " << i << ": GPU=" << gpu_result[i] 
                      << ", CPU=" << cpu_result[i] << std::endl;
            return false;
        }
    }
    return true;
}

// 性能测试函数
template<typename T>
void test_performance_type(const char* type_name, size_t n, int num_iterations = 100) {
    std::cout << "\n=== 测试 " << type_name << " 类型，数组大小: " << n << " ===" << std::endl;
    
    // 分配内存
    T *h_a, *h_b, *h_c, *h_c_gpu;
    T *d_a, *d_b, *d_c;
    
    size_t size = n * sizeof(T);
    h_a = (T*)malloc(size);
    h_b = (T*)malloc(size);
    h_c = (T*)malloc(size);
    h_c_gpu = (T*)malloc(size);
    
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));
    
    // 初始化数据
    std::random_device rd;
    std::mt19937 gen(42); // 固定种子确保可重复性
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (size_t i = 0; i < n; ++i) {
        h_a[i] = (T)dis(gen);
        h_b[i] = (T)dis(gen);
    }
    
    // 复制数据到GPU
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));
    
    // CPU计算（用于验证）
    auto cpu_start = std::chrono::high_resolution_clock::now();
    elementwise_add_cpu(h_a, h_b, h_c, n);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double>(cpu_end - cpu_start).count();
    
    // GPU计算
    auto gpu_start = std::chrono::high_resolution_clock::now();
    
    if constexpr (std::is_same_v<T, float>) {
        elementwise_add_gpu(d_a, d_b, d_c, n);
    } else if constexpr (std::is_same_v<T, half>) {
        elementwise_add_gpu(d_a, d_b, d_c, n);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        elementwise_add_gpu(d_a, d_b, d_c, n);
    } else if constexpr (std::is_same_v<T, int8_t>) {
        elementwise_add_gpu(d_a, d_b, d_c, n);
    }
    
    auto gpu_end = std::chrono::high_resolution_clock::now();
    double gpu_time = std::chrono::duration<double>(gpu_end - gpu_start).count();
    
    // 复制结果回CPU
    CUDA_CHECK(cudaMemcpy(h_c_gpu, d_c, size, cudaMemcpyDeviceToHost));
    
    // 验证结果
    bool correct = verify_results(h_c_gpu, h_c, n);
    std::cout << "结果验证: " << (correct ? "通过" : "失败") << std::endl;
    
    // 计算带宽
    double total_bytes = 3.0 * size; // 读取2个数组，写入1个数组
    double bandwidth_gb_s = total_bytes / (1024.0 * 1024.0 * 1024.0) / gpu_time;
    
    // 输出性能数据
    std::cout << "CPU时间: " << cpu_time * 1000.0 << " ms" << std::endl;
    std::cout << "GPU时间: " << gpu_time * 1000.0 << " ms" << std::endl;
    std::cout << "GPU带宽: " << bandwidth_gb_s << " GB/s" << std::endl;
    std::cout << "加速比: " << cpu_time / gpu_time << "x" << std::endl;
    
    // 清理内存
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_c_gpu);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// 测试向量化版本
template<typename T>
void test_vectorized_performance(const char* type_name, size_t n) {
    std::cout << "\n=== 向量化测试 " << type_name << " 类型，数组大小: " << n << " ===" << std::endl;
    
    if constexpr (!std::is_same_v<T, float> && !std::is_same_v<T, int32_t>) {
        std::cout << "向量化版本仅支持float和int32_t类型" << std::endl;
        return;
    }
    
    T *h_a, *h_b, *h_c, *h_c_vec;
    T *d_a, *d_b, *d_c, *d_c_vec;
    
    size_t size = n * sizeof(T);
    h_a = (T*)malloc(size);
    h_b = (T*)malloc(size);
    h_c = (T*)malloc(size);
    h_c_vec = (T*)malloc(size);
    
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));
    CUDA_CHECK(cudaMalloc(&d_c_vec, size));
    
    // 初始化数据
    std::random_device rd;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    for (size_t i = 0; i < n; ++i) {
        h_a[i] = (T)dis(gen);
        h_b[i] = (T)dis(gen);
    }
    
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));
    
    // CPU计算
    elementwise_add_cpu(h_a, h_b, h_c, n);
    
    // 基准版本
    auto start = std::chrono::high_resolution_clock::now();
    elementwise_add_gpu(d_a, d_b, d_c, n);
    auto end = std::chrono::high_resolution_clock::now();
    double basic_time = std::chrono::duration<double>(end - start).count();
    
    // 向量化版本
    start = std::chrono::high_resolution_clock::now();
    if constexpr (std::is_same_v<T, float>) {
        elementwise_add_gpu_vec4(d_a, d_b, d_c_vec, n);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        elementwise_add_gpu_vec4(d_a, d_b, d_c_vec, n);
    }
    end = std::chrono::high_resolution_clock::now();
    double vec_time = std::chrono::duration<double>(end - start).count();
    
    // 复制结果
    CUDA_CHECK(cudaMemcpy(h_c_vec, d_c_vec, size, cudaMemcpyDeviceToHost));
    
    // 验证结果
    bool correct = verify_results(h_c_vec, h_c, n);
    std::cout << "向量化结果验证: " << (correct ? "通过" : "失败") << std::endl;
    
    // 性能比较
    std::cout << "基准版本时间: " << basic_time * 1000.0 << " ms" << std::endl;
    std::cout << "向量化版本时间: " << vec_time * 1000.0 << " ms" << std::endl;
    std::cout << "向量化加速比: " << basic_time / vec_time << "x" << std::endl;
    
    // 清理内存
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_c_vec);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_c_vec));
}

// 主测试函数
void test_performance(size_t n, int num_iterations) {
    std::cout << "CUDA Elementwise Add 性能测试" << std::endl;
    std::cout << "================================" << std::endl;
    
    // 检查GPU可用性
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cout << "错误: 未找到CUDA设备" << std::endl;
        return;
    }
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU设备: " << prop.name << std::endl;
    std::cout << "计算能力: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "全局内存: " << prop.totalGlobalMem / (1024*1024) << " MB" << std::endl;
    std::cout << "线程块大小: " << BLOCK_SIZE << std::endl;
    
    // 测试不同数据类型
    test_performance_type<float>("float32", n, num_iterations);
    test_performance_type<half>("float16", n, num_iterations);
    test_performance_type<int32_t>("int32", n, num_iterations);
    test_performance_type<int8_t>("int8", n, num_iterations);
    
    // 测试向量化版本（仅对float和int32）
    test_vectorized_performance<float>(n);
    test_vectorized_performance<int32_t>(n);
    
    std::cout << "\n测试完成!" << std::endl;
}

int main() {
    // 测试不同大小的数组
    std::vector<size_t> test_sizes = {
        1024,           // 1K
        1024 * 1024,    // 1M
        16 * 1024 * 1024, // 16M
        64 * 1024 * 1024  // 64M
    };
    
    for (size_t size : test_sizes) {
        test_performance(size, 100);
        std::cout << "\n" << std::string(50, '=') << std::endl;
    }
    
    return 0;
}