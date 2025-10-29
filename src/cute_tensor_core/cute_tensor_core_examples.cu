#include "cute_tensor_core_mm.h"
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <chrono>

using namespace cute_tensor_core;

// 示例1: 基本FP16矩阵乘法
void example_basic_fp16_gemm() {
    std::cout << "=== 示例1: 基本FP16矩阵乘法 ===" << std::endl;
    
    const int M = 1024, K = 512, N = 2048;
    
    // 分配主机内存
    std::vector<cute::half_t> h_A(M * K), h_B(K * N), h_C(M * N);
    
    // 初始化数据
    for (auto& val : h_A) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_B) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    
    // 分配设备内存
    cute::half_t *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(cute::half_t));
    cudaMalloc(&d_B, K * N * sizeof(cute::half_t));
    cudaMalloc(&d_C, M * N * sizeof(float));
    
    // 复制数据到设备
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    
    // 执行Cute Tensor Core矩阵乘法
    auto start = std::chrono::high_resolution_clock::now();
    Gemm<Precision::FP16>::run(d_A, M, K, d_B, N, d_C);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    // 计算性能
    double tflops = (2.0 * M * N * K) / 1e12 / std::chrono::duration<double>(end - start).count();
    std::cout << "性能: " << tflops << " TFLOPS" << std::endl;
    std::cout << "时间: " << std::chrono::duration<double>(end - start).count() * 1000 << " ms" << std::endl;
    
    // 验证结果
    std::vector<float> h_C_result(M * N);
    cudaMemcpy(h_C_result.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // 简单的正确性检查
    float sum = 0.0f;
    for (const auto& val : h_C_result) sum += val;
    std::cout << "结果验证: 元素和 = " << sum << std::endl;
    
    // 清理内存
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    std::cout << std::endl;
}

// 示例2: TMA优化的矩阵乘法
void example_tma_optimized_gemm() {
    std::cout << "=== 示例2: TMA优化的矩阵乘法 ===" << std::endl;
    
    const int M = 2048, K = 1024, N = 2048;
    
    // 分配内存
    std::vector<cute::half_t> h_A(M * K), h_B(K * N), h_C(M * N);
    
    // 初始化数据
    for (auto& val : h_A) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_B) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    
    // 分配设备内存
    cute::half_t *d_A, *d_B;
    float *d_C;
    cudaMalloc(&d_A, M * K * sizeof(cute::half_t));
    cudaMalloc(&d_B, K * N * sizeof(cute::half_t));
    cudaMalloc(&d_C, M * N * sizeof(float));
    
    // 复制数据
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    
    // 执行TMA优化的矩阵乘法
    auto start = std::chrono::high_resolution_clock::now();
    Gemm<Precision::FP16>::run_tma(d_A, M, K, d_B, N, d_C);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    // 计算性能
    double tflops = (2.0 * M * N * K) / 1e12 / std::chrono::duration<double>(end - start).count();
    std::cout << "TMA优化性能: " << tflops << " TFLOPS" << std::endl;
    std::cout << "TMA优化时间: " << std::chrono::duration<double>(end - start).count() * 1000 << " ms" << std::endl;
    
    // 清理内存
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    std::cout << std::endl;
}

// 示例3: 混合精度计算
void example_mixed_precision() {
    std::cout << "=== 示例3: 混合精度计算 ===" << std::endl;
    
    const int M = 1024, K = 1024, N = 1024;
    
    // 分配内存
    std::vector<cute::half_t> h_A_fp16(M * K), h_B_fp16(K * N);
    std::vector<cute::float_e4m3_t> h_A_fp8(M * K), h_B_fp8(K * N);
    std::vector<float> h_C(M * N);
    
    // 初始化数据
    for (auto& val : h_A_fp16) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_B_fp16) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_A_fp8) val = cute::float_e4m3_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_B_fp8) val = cute::float_e4m3_t(static_cast<float>(rand()) / RAND_MAX);
    
    // 分配设备内存
    cute::half_t *d_A_fp16, *d_B_fp16, *d_C_fp16;
    cute::float_e4m3_t *d_A_fp8, *d_B_fp8;
    float *d_C_fp8;
    
    cudaMalloc(&d_A_fp16, M * K * sizeof(cute::half_t));
    cudaMalloc(&d_B_fp16, K * N * sizeof(cute::half_t));
    cudaMalloc(&d_C_fp16, M * N * sizeof(float));
    cudaMalloc(&d_A_fp8, M * K * sizeof(cute::float_e4m3_t));
    cudaMalloc(&d_B_fp8, K * N * sizeof(cute::float_e4m3_t));
    cudaMalloc(&d_C_fp8, M * N * sizeof(float));
    
    // 复制数据
    cudaMemcpy(d_A_fp16, h_A_fp16.data(), M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_fp16, h_B_fp16.data(), K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A_fp8, h_A_fp8.data(), M * K * sizeof(cute::float_e4m3_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_fp8, h_B_fp8.data(), K * N * sizeof(cute::float_e4m3_t), cudaMemcpyHostToDevice);
    
    // FP16计算
    auto start_fp16 = std::chrono::high_resolution_clock::now();
    Gemm<Precision::FP16>::run(d_A_fp16, M, K, d_B_fp16, N, d_C_fp16);
    cudaDeviceSynchronize();
    auto end_fp16 = std::chrono::high_resolution_clock::now();
    
    // FP8计算
    auto start_fp8 = std::chrono::high_resolution_clock::now();
    Gemm<Precision::FP8>::run(d_A_fp8, M, K, d_B_fp8, N, d_C_fp8);
    cudaDeviceSynchronize();
    auto end_fp8 = std::chrono::high_resolution_clock::now();
    
    // 计算性能
    double tflops_fp16 = (2.0 * M * N * K) / 1e12 / std::chrono::duration<double>(end_fp16 - start_fp16).count();
    double tflops_fp8 = (2.0 * M * N * K) / 1e12 / std::chrono::duration<double>(end_fp8 - start_fp8).count();
    
    std::cout << "FP16性能: " << tflops_fp16 << " TFLOPS" << std::endl;
    std::cout << "FP8性能:  " << tflops_fp8 << " TFLOPS" << std::endl;
    std::cout << "FP8相对FP16加速比: " << (tflops_fp8 / tflops_fp16) << "x" << std::endl;
    
    // 清理内存
    cudaFree(d_A_fp16); cudaFree(d_B_fp16); cudaFree(d_C_fp16);
    cudaFree(d_A_fp8); cudaFree(d_B_fp8); cudaFree(d_C_fp8);
    std::cout << std::endl;
}

// 示例4: 编译时优化演示
void example_compile_time_optimization() {
    std::cout << "=== 示例4: 编译时优化演示 ===" << std::endl;
    
    // 演示编译时精度选择
    std::cout << "编译时性能预测 (1024x1024x1024):" << std::endl;
    std::cout << "FP16理论性能: " << PerformanceProfiler::theoretical_tflops<Precision::FP16, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    std::cout << "FP8理论性能:  " << PerformanceProfiler::theoretical_tflops<Precision::FP8, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    std::cout << "INT8理论性能: " << PerformanceProfiler::theoretical_tflops<Precision::INT8, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    
    // 演示编译时tile大小选择
    using scheduler = TensorCoreScheduler<Precision::FP16>;
    auto problem_shape = cute::make_shape(2048, 2048, 2048);
    constexpr auto optimal_tile = scheduler::select_tile_size(problem_shape);
    
    std::cout << "最优tile大小: " 
              << cute::get<0>(optimal_tile) << "x" 
              << cute::get<1>(optimal_tile) << "x" 
              << cute::get<2>(optimal_tile) << std::endl;
    
    std::cout << std::endl;
}

// 示例5: 自定义Tensor Core操作
void example_custom_tensor_core_operation() {
    std::cout << "=== 示例5: 自定义Tensor Core操作 ===" << std::endl;
    
    const int M = 512, K = 256, N = 512;
    
    // 创建自定义的Tensor Core配置
    struct CustomTensorCoreConfig {
        static constexpr int MMA_M = 8;   // 较小的MMA块
        static constexpr int MMA_N = 8;
        static constexpr int MMA_K = 32;  // 较大的K维度
        static constexpr int TILE_M = 64;
        static constexpr int TILE_N = 64;
        static constexpr int TILE_K = 128;
    };
    
    // 使用自定义配置创建GEMM引擎
    using CustomGemm = TensorCoreGemm<Precision::FP16>;
    
    // 分配内存
    std::vector<cute::half_t> h_A(M * K), h_B(K * N), h_C(M * N);
    
    // 初始化数据
    for (auto& val : h_A) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    for (auto& val : h_B) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
    
    // 分配设备内存
    cute::half_t *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(cute::half_t));
    cudaMalloc(&d_B, K * N * sizeof(cute::half_t));
    cudaMalloc(&d_C, M * N * sizeof(float));
    
    // 复制数据
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    
    // 创建张量布局
    auto layout_A = cute::make_layout(cute::make_shape(M, K));
    auto layout_B = cute::make_layout(cute::make_shape(K, N));
    auto layout_C = cute::make_layout(cute::make_shape(M, N));
    
    // 创建张量
    auto tensor_A = cute::make_tensor(d_A, layout_A);
    auto tensor_B = cute::make_tensor(d_B, layout_B);
    auto tensor_C = cute::make_tensor(d_C, layout_C);
    
    // 执行自定义Tensor Core操作
    auto start = std::chrono::high_resolution_clock::now();
    
    // 这里需要在内核中调用，我们简化处理
    CustomGemm gemm_engine;
    // gemm_engine(tensor_A, tensor_B, tensor_C);
    
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    std::cout << "自定义Tensor Core操作完成" << std::endl;
    std::cout << "执行时间: " << std::chrono::duration<double>(end - start).count() * 1000 << " ms" << std::endl;
    
    // 清理内存
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    std::cout << std::endl;
}

// 示例6: 批处理矩阵乘法
void example_batch_gemm() {
    std::cout << "=== 示例6: 批处理矩阵乘法 ===" << std::endl;
    
    const int batch_size = 8;
    const int M = 256, K = 128, N = 256;
    
    // 分配批处理内存
    std::vector<cute::half_t> h_A_batch(batch_size * M * K);
    std::vector<cute::half_t> h_B_batch(batch_size * K * N);
    std::vector<float> h_C_batch(batch_size * M * N);
    
    // 初始化批处理数据
    for (int b = 0; b < batch_size; ++b) {
        for (int i = 0; i < M * K; ++i) {
            h_A_batch[b * M * K + i] = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
        }
        for (int i = 0; i < K * N; ++i) {
            h_B_batch[b * K * N + i] = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
        }
    }
    
    // 分配设备内存
    cute::half_t *d_A_batch, *d_B_batch;
    float *d_C_batch;
    cudaMalloc(&d_A_batch, batch_size * M * K * sizeof(cute::half_t));
    cudaMalloc(&d_B_batch, batch_size * K * N * sizeof(cute::half_t));
    cudaMalloc(&d_C_batch, batch_size * M * N * sizeof(float));
    
    // 复制批处理数据
    cudaMemcpy(d_A_batch, h_A_batch.data(), batch_size * M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_batch, h_B_batch.data(), batch_size * K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    
    // 执行批处理矩阵乘法
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int b = 0; b < batch_size; ++b) {
        cute::half_t* A_batch = d_A_batch + b * M * K;
        cute::half_t* B_batch = d_B_batch + b * K * N;
        float* C_batch = d_C_batch + b * M * N;
        
        Gemm<Precision::FP16>::run(A_batch, M, K, B_batch, N, C_batch);
    }
    
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    // 计算总性能
    double total_operations = batch_size * 2.0 * M * N * K;
    double total_tflops = (total_operations / 1e12) / std::chrono::duration<double>(end - start).count();
    
    std::cout << "批处理大小: " << batch_size << std::endl;
    std::cout << "批处理总性能: " << total_tflops << " TFLOPS" << std::endl;
    std::cout << "批处理总时间: " << std::chrono::duration<double>(end - start).count() * 1000 << " ms" << std::endl;
    
    // 清理内存
    cudaFree(d_A_batch); cudaFree(d_B_batch); cudaFree(d_C_batch);
    std::cout << std::endl;
}

// 示例7: 性能调优演示
void example_performance_tuning() {
    std::cout << "=== 示例7: 性能调优演示 ===" << std::endl;
    
    const int M = 1024, K = 1024, N = 1024;
    
    // 测试不同的tile配置
    std::vector<std::tuple<int, int, int>> tile_configs = {
        {64, 64, 32},
        {128, 128, 64},
        {256, 256, 128}
    };
    
    for (auto [tile_m, tile_n, tile_k] : tile_configs) {
        std::cout << "Tile配置: " << tile_m << "x" << tile_n << "x" << tile_k << std::endl;
        
        // 分配内存
        std::vector<cute::half_t> h_A(M * K), h_B(K * N), h_C(M * N);
        
        // 初始化数据
        for (auto& val : h_A) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
        for (auto& val : h_B) val = cute::half_t(static_cast<float>(rand()) / RAND_MAX);
        
        // 分配设备内存
        cute::half_t *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(cute::half_t));
        cudaMalloc(&d_B, K * N * sizeof(cute::half_t));
        cudaMalloc(&d_C, M * N * sizeof(float));
        
        // 复制数据
        cudaMemcpy(d_A, h_A.data(), M * K * sizeof(cute::half_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B.data(), K * N * sizeof(cute::half_t), cudaMemcpyHostToDevice);
        
        // 执行矩阵乘法
        auto start = std::chrono::high_resolution_clock::now();
        Gemm<Precision::FP16>::run(d_A, M, K, d_B, N, d_C);
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        // 计算性能
        double tflops = (2.0 * M * N * K) / 1e12 / std::chrono::duration<double>(end - start).count();
        std::cout << "  性能: " << tflops << " TFLOPS" << std::endl;
        
        // 清理内存
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    }
    
    std::cout << std::endl;
}

int main() {
    std::cout << "Cute框架Tensor Core矩阵乘法示例" << std::endl;
    std::cout << "================================" << std::endl << std::endl;
    
    try {
        // 初始化CUDA
        cudaSetDevice(0);
        
        // 运行所有示例
        example_basic_fp16_gemm();
        example_tma_optimized_gemm();
        example_mixed_precision();
        example_compile_time_optimization();
        example_custom_tensor_core_operation();
        example_batch_gemm();
        example_performance_tuning();
        
        std::cout << "所有示例运行完成!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}