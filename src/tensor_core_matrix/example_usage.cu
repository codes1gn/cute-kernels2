/*
 * Tensor Core矩阵乘法使用示例
 * 演示基本用法和最佳实践
 */

#include "tensor_core_api.h"
#include <stdio.h>
#include <stdlib.h>

// 示例1: 基本矩阵乘法
void example_basic_matrix_multiply() {
    printf("=== 示例1: 基本矩阵乘法 ===\n");
    
    // 初始化CUDA
    tensor_core_init();
    
    // 定义矩阵大小
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;
    
    // 分配GPU内存
    half* A = (half*)tensor_core_malloc(M * K * sizeof(half));
    half* B = (half*)tensor_core_malloc(K * N * sizeof(half));
    half* C = (half*)tensor_core_malloc(M * N * sizeof(half));
    
    if (!A || !B || !C) {
        printf("内存分配失败\n");
        return;
    }
    
    // 初始化测试数据
    tensor_core_generate_random_data(A, M * K * sizeof(half), PRECISION_FP16, 42);
    tensor_core_generate_random_data(B, K * N * sizeof(half), PRECISION_FP16, 43);
    
    printf("矩阵大小: %d x %d x %d\n", M, K, N);
    printf("数据精度: FP16\n");
    
    // 执行矩阵乘法
    cudaError_t error = tensor_core_matrix_multiply(
        A, B, C, M, N, K, PRECISION_FP16, TENSOR_CORE_AUTO
    );
    
    if (error == cudaSuccess) {
        printf("矩阵乘法成功完成!\n");
        
        // 验证结果
        bool correct = tensor_core_verify_result(A, B, C, M, N, K, PRECISION_FP16, 1e-3f);
        printf("结果验证: %s\n", correct ? "通过" : "失败");
    } else {
        printf("矩阵乘法失败: %s\n", cudaGetErrorString(error));
    }
    
    // 清理资源
    tensor_core_free(A);
    tensor_core_free(B);
    tensor_core_free(C);
    tensor_core_cleanup();
    
    printf("\n");
}

// 示例2: 性能测试和优化
void example_performance_test() {
    printf("=== 示例2: 性能测试 ===\n");
    
    tensor_core_init();
    
    // 测试不同矩阵大小
    int test_sizes[] = {256, 512, 1024, 2048};
    int num_sizes = sizeof(test_sizes) / sizeof(test_sizes[0]);
    
    for (int i = 0; i < num_sizes; i++) {
        int size = test_sizes[i];
        printf("测试矩阵大小: %d x %d\n", size, size);
        
        half* A = (half*)tensor_core_malloc(size * size * sizeof(half));
        half* B = (half*)tensor_core_malloc(size * size * sizeof(half));
        half* C = (half*)tensor_core_malloc(size * size * sizeof(half));
        
        if (A && B && C) {
            tensor_core_generate_random_data(A, size * size * sizeof(half), PRECISION_FP16, 42);
            tensor_core_generate_random_data(B, size * size * sizeof(half), PRECISION_FP16, 43);
            
            // 执行带性能统计的矩阵乘法
            TensorCoreResult result;
            cudaError_t error = tensor_core_matrix_multiply_with_stats(
                A, B, C, size, size, size, PRECISION_FP16, TENSOR_CORE_AUTO, &result
            );
            
            if (error == cudaSuccess) {
                printf("  执行时间: %.3f ms\n", result.execution_time_ms);
                printf("  内存带宽: %.2f GB/s\n", result.bandwidth_gb_s);
                printf("  计算吞吐量: %.3f TFLOPS\n", result.throughput_tflops);
            } else {
                printf("  错误: %s\n", cudaGetErrorString(error));
            }
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
        }
        
        printf("\n");
    }
    
    tensor_core_cleanup();
}

// 示例3: 不同精度对比
void example_precision_comparison() {
    printf("=== 示例3: 不同精度性能对比 ===\n");
    
    tensor_core_init();
    
    // 检测支持的架构
    TensorCoreArchitecture arch = detect_tensor_core_architecture();
    printf("检测到的架构: %s\n", get_architecture_name(arch));
    
    const int size = 1024;
    
    // 测试FP16
    if (is_precision_supported(arch, PRECISION_FP16)) {
        printf("测试FP16精度...\n");
        half* A = (half*)tensor_core_malloc(size * size * sizeof(half));
        half* B = (half*)tensor_core_malloc(size * size * sizeof(half));
        half* C = (half*)tensor_core_malloc(size * size * sizeof(half));
        
        if (A && B && C) {
            tensor_core_generate_random_data(A, size * size * sizeof(half), PRECISION_FP16, 42);
            tensor_core_generate_random_data(B, size * size * sizeof(half), PRECISION_FP16, 43);
            
            TensorCoreResult result;
            tensor_core_matrix_multiply_with_stats(A, B, C, size, size, size, 
                                                 PRECISION_FP16, arch, &result);
            printf("FP16 - 吞吐量: %.3f TFLOPS\n", result.throughput_tflops);
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
        }
    }
    
    // 测试INT8
    if (is_precision_supported(arch, PRECISION_INT8)) {
        printf("测试INT8精度...\n");
        int8_t* A = (int8_t*)tensor_core_malloc(size * size * sizeof(int8_t));
        int8_t* B = (int8_t*)tensor_core_malloc(size * size * sizeof(int8_t));
        int8_t* C = (int8_t*)tensor_core_malloc(size * size * sizeof(int8_t));
        
        if (A && B && C) {
            tensor_core_generate_random_data(A, size * size * sizeof(int8_t), PRECISION_INT8, 42);
            tensor_core_generate_random_data(B, size * size * sizeof(int8_t), PRECISION_INT8, 43);
            
            TensorCoreResult result;
            tensor_core_matrix_multiply_with_stats(A, B, C, size, size, size, 
                                                 PRECISION_INT8, arch, &result);
            printf("INT8 - 吞吐量: %.3f TFLOPS\n", result.throughput_tflops);
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
        }
    }
    
    // 测试FP8 (仅Hopper架构)
    if (is_precision_supported(arch, PRECISION_FP8)) {
        printf("测试FP8精度...\n");
        __nv_fp8_e4m3* A = (__nv_fp8_e4m3*)tensor_core_malloc(size * size * sizeof(__nv_fp8_e4m3));
        __nv_fp8_e4m3* B = (__nv_fp8_e4m3*)tensor_core_malloc(size * size * sizeof(__nv_fp8_e4m3));
        __nv_fp8_e4m3* C = (__nv_fp8_e4m3*)tensor_core_malloc(size * size * sizeof(__nv_fp8_e4m3));
        
        if (A && B && C) {
            tensor_core_generate_random_data(A, size * size * sizeof(__nv_fp8_e4m3), PRECISION_FP8, 42);
            tensor_core_generate_random_data(B, size * size * sizeof(__nv_fp8_e4m3), PRECISION_FP8, 43);
            
            TensorCoreResult result;
            tensor_core_matrix_multiply_with_stats(A, B, C, size, size, size, 
                                                 PRECISION_FP8, arch, &result);
            printf("FP8 - 吞吐量: %.3f TFLOPS\n", result.throughput_tflops);
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
        }
    }
    
    tensor_core_cleanup();
    printf("\n");
}

// 示例4: 批量矩阵乘法
void example_batch_matrix_multiply() {
    printf("=== 示例4: 批量矩阵乘法 ===\n");
    
    tensor_core_init();
    
    const int batch_size = 4;
    const int matrix_size = 512;
    
    printf("批量大小: %d, 矩阵大小: %d x %d\n", batch_size, matrix_size, matrix_size);
    
    for (int batch = 0; batch < batch_size; batch++) {
        printf("处理批次 %d/%d...\n", batch + 1, batch_size);
        
        half* A = (half*)tensor_core_malloc(matrix_size * matrix_size * sizeof(half));
        half* B = (half*)tensor_core_malloc(matrix_size * matrix_size * sizeof(half));
        half* C = (half*)tensor_core_malloc(matrix_size * matrix_size * sizeof(half));
        
        if (A && B && C) {
            // 使用批次索引作为随机种子
            unsigned int seed = 42 + batch;
            tensor_core_generate_random_data(A, matrix_size * matrix_size * sizeof(half), 
                                           PRECISION_FP16, seed);
            tensor_core_generate_random_data(B, matrix_size * matrix_size * sizeof(half), 
                                           PRECISION_FP16, seed + 1000);
            
            TensorCoreResult result;
            cudaError_t error = tensor_core_matrix_multiply_with_stats(
                A, B, C, matrix_size, matrix_size, matrix_size,
                PRECISION_FP16, TENSOR_CORE_AUTO, &result
            );
            
            if (error == cudaSuccess) {
                printf("  批次 %d 完成: %.3f ms\n", batch + 1, result.execution_time_ms);
            } else {
                printf("  批次 %d 失败: %s\n", batch + 1, cudaGetErrorString(error));
            }
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
        }
    }
    
    tensor_core_cleanup();
    printf("\n");
}

// 示例5: 错误处理和资源管理
void example_error_handling() {
    printf("=== 示例5: 错误处理和资源管理 ===\n");
    
    tensor_core_init();
    
    // 尝试分配过大的内存 (可能失败)
    printf("测试内存分配限制...\n");
    size_t large_size = 1000000000; // 1GB
    void* large_ptr = tensor_core_malloc(large_size);
    
    if (large_ptr) {
        printf("大内存分配成功\n");
        tensor_core_free(large_ptr);
    } else {
        printf("大内存分配失败 (这是正常的)\n");
    }
    
    // 测试无效参数
    printf("测试无效参数处理...\n");
    half* A = (half*)tensor_core_malloc(1024 * 1024 * sizeof(half));
    half* B = (half*)tensor_core_malloc(1024 * 1024 * sizeof(half));
    half* C = (half*)tensor_core_malloc(1024 * 1024 * sizeof(half));
    
    if (A && B && C) {
        // 尝试负数维度
        cudaError_t error = tensor_core_matrix_multiply(A, B, C, -1, 1024, 1024, 
                                                       PRECISION_FP16, TENSOR_CORE_AUTO);
        printf("负数维度测试: %s\n", cudaGetErrorString(error));
        
        // 尝试零维度
        error = tensor_core_matrix_multiply(A, B, C, 0, 0, 0, PRECISION_FP16, TENSOR_CORE_AUTO);
        printf("零维度测试: %s\n", cudaGetErrorString(error));
        
        tensor_core_free(A);
        tensor_core_free(B);
        tensor_core_free(C);
    }
    
    tensor_core_cleanup();
    printf("\n");
}

// 主函数
int main() {
    printf("Tensor Core矩阵乘法使用示例\n");
    printf("============================\n\n");
    
    // 显示版本信息
    int major, minor, patch;
    tensor_core_get_version(&major, &minor, &patch);
    printf("库版本: %d.%d.%d\n\n", major, minor, patch);
    
    // 显示支持的架构
    TensorCoreArchitecture archs[10];
    int num_archs = tensor_core_get_supported_architectures(archs, 10);
    printf("支持的架构 (%d个):\n", num_archs);
    for (int i = 0; i < num_archs; i++) {
        printf("  - %s\n", get_architecture_name(archs[i]));
    }
    printf("\n");
    
    // 运行示例
    example_basic_matrix_multiply();
    example_performance_test();
    example_precision_comparison();
    example_batch_matrix_multiply();
    example_error_handling();
    
    printf("所有示例运行完成!\n");
    return 0;
}