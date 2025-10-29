#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <cassert>
#include "elementwise_add_ampere.cu"
#include "arch_detector.h"

using namespace AmpereOptimized;
using namespace std;

// 验证函数
template<typename T>
bool verifyResult(const T* A, const T* B, const T* C, size_t N) {
    const T tolerance = static_cast<T>(1e-3);
    for (size_t i = 0; i < N; ++i) {
        T expected = A[i] + B[i];
        if (fabs(C[i] - expected) > tolerance) {
            cout << "验证失败 at index " << i 
                 << ": " << C[i] << " vs " << expected << endl;
            return false;
        }
    }
    return true;
}

// 简单测试函数
template<typename T>
bool testElementwiseAdd(const string& test_name, int optimization_level) {
    cout << "运行测试: " << test_name << endl;
    
    const size_t N = 1024 * 1024; // 1M元素
    vector<T> h_A(N), h_B(N), h_C(N);
    T *d_A, *d_B, *d_C;
    
    // 初始化数据
    for (size_t i = 0; i < N; ++i) {
        h_A[i] = static_cast<T>(i % 100) * 0.1f;
        h_B[i] = static_cast<T>(i % 50) * 0.2f;
    }
    
    // 分配GPU内存
    cudaMalloc(&d_A, N * sizeof(T));
    cudaMalloc(&d_B, N * sizeof(T));
    cudaMalloc(&d_C, N * sizeof(T));
    
    // 拷贝数据到GPU
    cudaMemcpy(d_A, h_A.data(), N * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * sizeof(T), cudaMemcpyHostToDevice);
    
    // 运行kernel
    auto err = launchElementwiseAddAmpere<T>(d_A, d_B, d_C, static_cast<int>(N), nullptr, optimization_level);
    if (err != cudaSuccess) {
        cout << "  错误: " << cudaGetErrorString(err) << endl;
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        return false;
    }
    
    // 同步
    cudaDeviceSynchronize();
    
    // 拷贝结果回主机
    cudaMemcpy(h_C.data(), d_C, N * sizeof(T), cudaMemcpyDeviceToHost);
    
    // 验证结果
    bool success = verifyResult(h_A.data(), h_B.data(), h_C.data(), N);
    
    // 清理
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    if (success) {
        cout << "  ✓ 通过" << endl;
    } else {
        cout << "  ✗ 失败" << endl;
    }
    
    return success;
}

// 架构检测测试
bool testArchitectureDetection() {
    cout << "运行架构检测测试..." << endl;
    
    ArchitectureDetector detector;
    auto arch = detector.getArchitecture();
    auto features = detector.getFeatures();
    auto config = detector.getConfig();
    
    cout << "  GPU架构: " << detector.getArchitectureName() << endl;
    cout << "  版本: " << detector.getArchitectureVersion() << endl;
    cout << "  多处理器数量: " << features.multiprocessor_count << endl;
    cout << "  L2缓存大小: " << features.l2_cache_size / 1024 / 1024 << " MB" << endl;
    cout << "  支持Tensor Core: " << (features.supports_tensor_cores ? "是" : "否") << endl;
    cout << "  支持异步拷贝: " << (features.supports_async_copy ? "是" : "否") << endl;
    cout << "  支持Cooperative Groups: " << (features.supports_cooperative_groups ? "是" : "否") << endl;
    
    // 验证配置合理性
    bool config_valid = (config.optimal_block_size > 0) && 
                       (config.optimal_grid_size > 0);
    
    if (config_valid) {
        cout << "  ✓ 架构检测正常" << endl;
        return true;
    } else {
        cout << "  ✗ 架构检测异常" << endl;
        return false;
    }
}

// 性能测试
template<typename T>
bool testPerformance() {
    cout << "运行性能测试..." << endl;
    
    const size_t N = 10 * 1024 * 1024; // 10M元素
    vector<T> h_A(N), h_B(N);
    T *d_A, *d_B, *d_C;
    
    // 初始化数据
    for (size_t i = 0; i < N; ++i) {
        h_A[i] = static_cast<T>(i % 100) * 0.1f;
        h_B[i] = static_cast<T>(i % 50) * 0.2f;
    }
    
    // 分配GPU内存
    cudaMalloc(&d_A, N * sizeof(T));
    cudaMalloc(&d_B, N * sizeof(T));
    cudaMalloc(&d_C, N * sizeof(T));
    
    // 拷贝数据到GPU
    cudaMemcpy(d_A, h_A.data(), N * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * sizeof(T), cudaMemcpyHostToDevice);
    
    // 测试所有优化级别
    vector<string> test_names = {
        "Warp优化", "异步拷贝", "L2感知", "流水线", "Cooperative Groups"
    };
    
    bool all_passed = true;
    for (int level = 0; level < 5; ++level) {
        auto start = chrono::high_resolution_clock::now();
        
        auto err = launchElementwiseAddAmpere<T>(d_A, d_B, d_C, static_cast<int>(N), nullptr, level);
        cudaDeviceSynchronize();
        
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::microseconds>(end - start);
        
        if (err == cudaSuccess) {
            cout << "  " << test_names[level] << ": " 
                 << duration.count() / 1000.0 << " ms" << endl;
        } else {
            cout << "  " << test_names[level] << ": 失败 - " 
                 << cudaGetErrorString(err) << endl;
            all_passed = false;
        }
    }
    
    // 清理
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    return all_passed;
}

// 内存测试
template<typename T>
bool testMemoryUsage() {
    cout << "运行内存使用测试..." << endl;
    
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    
    cout << "  GPU内存: " << free_mem / 1024 / 1024 << " MB 可用 / " 
         << total_mem / 1024 / 1024 << " MB 总计" << endl;
    
    // 测试不同大小的数据
    vector<size_t> test_sizes = {
        1024 * 1024,      // 1M
        10 * 1024 * 1024, // 10M
        50 * 1024 * 1024, // 50M
        100 * 1024 * 1024 // 100M
    };
    
    bool all_passed = true;
    for (size_t N : test_sizes) {
        T *d_A, *d_B, *d_C;
        
        cudaError_t err = cudaMalloc(&d_A, N * sizeof(T));
        if (err != cudaSuccess) {
            cout << "  " << N / 1024 / 1024 << " MB: 内存分配失败" << endl;
            continue;
        }
        
        err = cudaMalloc(&d_B, N * sizeof(T));
        if (err != cudaSuccess) {
            cudaFree(d_A);
            cout << "  " << N / 1024 / 1024 << " MB: 内存分配失败" << endl;
            continue;
        }
        
        err = cudaMalloc(&d_C, N * sizeof(T));
        if (err != cudaSuccess) {
            cudaFree(d_A);
            cudaFree(d_B);
            cout << "  " << N / 1024 / 1024 << " MB: 内存分配失败" << endl;
            continue;
        }
        
        // 简单测试
        vector<T> h_A(N, 1.0f), h_B(N, 2.0f);
        cudaMemcpy(d_A, h_A.data(), N * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B.data(), N * sizeof(T), cudaMemcpyHostToDevice);
        
        err = launchElementwiseAddAmpere<T>(d_A, d_B, d_C, static_cast<int>(N));
        if (err == cudaSuccess) {
            cout << "  " << N / 1024 / 1024 << " MB: ✓" << endl;
        } else {
            cout << "  " << N / 1024 / 1024 << " MB: ✗" << endl;
            all_passed = false;
        }
        
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    return all_passed;
}

int main() {
    cout << "=== Ampere架构Elementwise Add单元测试 ===" << endl;
    
    // 检查CUDA设备
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        cout << "错误: 未找到CUDA设备" << endl;
        return 1;
    }
    
    int device_id = 0;
    cudaSetDevice(device_id);
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    cout << "使用GPU: " << prop.name << endl;
    cout << "计算能力: " << prop.major << "." << prop.minor << endl;
    cout << endl;
    
    bool all_tests_passed = true;
    
    // 1. 架构检测测试
    all_tests_passed &= testArchitectureDetection();
    cout << endl;
    
    // 2. 功能测试
    cout << "=== 功能测试 ===" << endl;
    all_tests_passed &= testElementwiseAdd<float>("Float测试 - Warp优化", 0);
    all_tests_passed &= testElementwiseAdd<double>("Double测试 - Warp优化", 0);
    all_tests_passed &= testElementwiseAdd<half>("Half测试 - Warp优化", 0);
    cout << endl;
    
    // 3. 优化级别测试
    cout << "=== 优化级别测试 ===" << endl;
    all_tests_passed &= testElementwiseAdd<float>("异步拷贝优化", 1);
    all_tests_passed &= testElementwiseAdd<float>("L2感知优化", 2);
    all_tests_passed &= testElementwiseAdd<float>("流水线优化", 3);
    all_tests_passed &= testElementwiseAdd<float>("Cooperative Groups优化", 4);
    cout << endl;
    
    // 4. 性能测试
    cout << "=== 性能测试 ===" << endl;
    all_tests_passed &= testPerformance<float>();
    cout << endl;
    
    // 5. 内存测试
    cout << "=== 内存测试 ===" << endl;
    all_tests_passed &= testMemoryUsage<float>();
    cout << endl;
    
    // 打印总结
    cout << "=== 测试总结 ===" << endl;
    if (all_tests_passed) {
        cout << "✓ 所有测试通过!" << endl;
        return 0;
    } else {
        cout << "✗ 部分测试失败!" << endl;
        return 1;
    }
}
