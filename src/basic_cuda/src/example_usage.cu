#include "elementwise_add.h"
#include <iostream>
#include <vector>

// 简单的使用示例
void simple_example() {
    const size_t n = 1024; // 1024个元素
    
    // 主机内存分配
    std::vector<float> h_a(n, 1.0f);
    std::vector<float> h_b(n, 2.0f);
    std::vector<float> h_c(n, 0.0f);
    
    // 设备内存分配
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, n * sizeof(float));
    cudaMalloc(&d_b, n * sizeof(float));
    cudaMalloc(&d_c, n * sizeof(float));
    
    // 复制数据到GPU
    cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    
    // 执行GPU计算
    std::cout << "执行CUDA kernel..." << std::endl;
    elementwise_add_gpu(d_a, d_b, d_c, n);
    
    // 复制结果回主机
    cudaMemcpy(h_c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost);
    
    // 验证结果
    std::cout << "前5个结果: ";
    for (int i = 0; i < 5; ++i) {
        std::cout << h_c[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理内存
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}

// 不同数据类型的示例
void data_type_examples() {
    std::cout << "\n=== 不同数据类型示例 ===" << std::endl;
    
    const size_t n = 100;
    
    // float32示例
    {
        std::vector<float> a(n, 1.5f);
        std::vector<float> b(n, 2.5f);
        std::vector<float> c(n, 0.0f);
        
        float *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, n * sizeof(float));
        cudaMalloc(&d_b, n * sizeof(float));
        cudaMalloc(&d_c, n * sizeof(float));
        
        cudaMemcpy(d_a, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        
        elementwise_add_gpu(d_a, d_b, d_c, n);
        
        cudaMemcpy(c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::cout << "float32结果[0]: " << c[0] << " (期望: 4.0)" << std::endl;
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
    
    // int32示例
    {
        std::vector<int32_t> a(n, 10);
        std::vector<int32_t> b(n, 20);
        std::vector<int32_t> c(n, 0);
        
        int32_t *d_a, *d_b, *d_c;
        cudaMalloc(&d_a, n * sizeof(int32_t));
        cudaMalloc(&d_b, n * sizeof(int32_t));
        cudaMalloc(&d_c, n * sizeof(int32_t));
        
        cudaMemcpy(d_a, a.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice);
        
        elementwise_add_gpu(d_a, d_b, d_c, n);
        
        cudaMemcpy(c.data(), d_c, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        std::cout << "int32结果[0]: " << c[0] << " (期望: 30)" << std::endl;
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
}

// 向量化示例
void vectorized_example() {
    std::cout << "\n=== 向量化示例 ===" << std::endl;
    
    const size_t n = 1024; // 确保是4的倍数
    
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c_basic(n);
    std::vector<float> c_vec(n);
    
    // 初始化数据
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 2);
    }
    
    float *d_a, *d_b, *d_c_basic, *d_c_vec;
    cudaMalloc(&d_a, n * sizeof(float));
    cudaMalloc(&d_b, n * sizeof(float));
    cudaMalloc(&d_c_basic, n * sizeof(float));
    cudaMalloc(&d_c_vec, n * sizeof(float));
    
    cudaMemcpy(d_a, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    
    // 基准版本
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    elementwise_add_gpu(d_a, d_b, d_c_basic, n);
    cudaEventRecord(stop);
    
    float basic_time;
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&basic_time, start, stop);
    
    // 向量化版本
    cudaEventRecord(start);
    elementwise_add_gpu_vec4(d_a, d_b, d_c_vec, n);
    cudaEventRecord(stop);
    
    float vec_time;
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&vec_time, start, stop);
    
    cudaMemcpy(c_basic.data(), d_c_basic, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(c_vec.data(), d_c_vec, n * sizeof(float), cudaMemcpyDeviceToHost);
    
    // 验证结果
    bool correct = true;
    for (size_t i = 0; i < n; ++i) {
        if (std::abs(c_basic[i] - c_vec[i]) > 1e-5) {
            correct = false;
            break;
        }
    }
    
    std::cout << "结果验证: " << (correct ? "通过" : "失败") << std::endl;
    std::cout << "基准版本时间: " << basic_time << " ms" << std::endl;
    std::cout << "向量化版本时间: " << vec_time << " ms" << std::endl;
    std::cout << "加速比: " << basic_time / vec_time << "x" << std::endl;
    std::cout << "示例结果[0]: " << c_vec[0] << " (期望: " << a[0] + b[0] << ")" << std::endl;
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c_basic);
    cudaFree(d_c_vec);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    std::cout << "CUDA Elementwise Add 使用示例" << std::endl;
    std::cout << "=============================" << std::endl;
    
    // 检查GPU可用性
    int device_count;
    cudaError_t error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess || device_count == 0) {
        std::cout << "错误: 未找到CUDA设备或CUDA未正确安装" << std::endl;
        std::cout << "CUDA错误: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "使用GPU: " << prop.name << std::endl;
    
    // 运行示例
    simple_example();
    data_type_examples();
    vectorized_example();
    
    std::cout << "\n所有示例运行完成！" << std::endl;
    
    return 0;
}