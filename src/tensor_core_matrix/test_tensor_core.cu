/*
 * Tensor Core矩阵乘法测试文件
 * 验证基本功能和正确性
 */

#include "tensor_core_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 测试配置
#define TEST_MATRIX_SIZE 256
#define TOLERANCE 1e-3f

// 测试函数声明
bool test_basic_functionality();
bool test_precision_support();
bool test_architecture_detection();
bool test_memory_management();
bool test_performance_basic();

// 主测试函数
int main() {
    printf("=== Tensor Core矩阵乘法测试 ===\n\n");
    
    // 初始化CUDA
    cudaError_t error = tensor_core_init();
    if (error != cudaSuccess) {
        printf("CUDA初始化失败: %s\n", cudaGetErrorString(error));
        return 1;
    }
    
    printf("CUDA初始化成功\n");
    
    // 运行所有测试
    int passed_tests = 0;
    int total_tests = 5;
    
    printf("运行基本功能测试...\n");
    if (test_basic_functionality()) {
        printf("✓ 基本功能测试通过\n");
        passed_tests++;
    } else {
        printf("✗ 基本功能测试失败\n");
    }
    
    printf("运行精度支持测试...\n");
    if (test_precision_support()) {
        printf("✓ 精度支持测试通过\n");
        passed_tests++;
    } else {
        printf("✗ 精度支持测试失败\n");
    }
    
    printf("运行架构检测测试...\n");
    if (test_architecture_detection()) {
        printf("✓ 架构检测测试通过\n");
        passed_tests++;
    } else {
        printf("✗ 架构检测测试失败\n");
    }
    
    printf("运行内存管理测试...\n");
    if (test_memory_management()) {
        printf("✓ 内存管理测试通过\n");
        passed_tests++;
    } else {
        printf("✗ 内存管理测试失败\n");
    }
    
    printf("运行基本性能测试...\n");
    if (test_performance_basic()) {
        printf("✓ 基本性能测试通过\n");
        passed_tests++;
    } else {
        printf("✗ 基本性能测试失败\n");
    }
    
    // 清理资源
    tensor_core_cleanup();
    
    // 输出测试结果
    printf("\n=== 测试结果 ===\n");
    printf("通过: %d/%d\n", passed_tests, total_tests);
    
    if (passed_tests == total_tests) {
        printf("所有测试通过! 🎉\n");
        return 0;
    } else {
        printf("有测试失败 😞\n");
        return 1;
    }
}

// 测试基本功能
bool test_basic_functionality() {
    // 分配测试矩阵
    half* A = (half*)tensor_core_malloc(TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half));
    half* B = (half*)tensor_core_malloc(TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half));
    half* C = (half*)tensor_core_malloc(TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half));
    
    if (!A || !B || !C) {
        printf("内存分配失败\n");
        return false;
    }
    
    // 初始化测试数据
    tensor_core_generate_random_data(A, TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half), 
                                   PRECISION_FP16, 42);
    tensor_core_generate_random_data(B, TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half), 
                                   PRECISION_FP16, 43);
    
    // 清零结果矩阵
    cudaMemset(C, 0, TEST_MATRIX_SIZE * TEST_MATRIX_SIZE * sizeof(half));
    
    // 执行矩阵乘法
    cudaError_t error = tensor_core_matrix_multiply(
        A, B, C, TEST_MATRIX_SIZE, TEST_MATRIX_SIZE, TEST_MATRIX_SIZE,
        PRECISION_FP16, TENSOR_CORE_AUTO
    );
    
    if (error != cudaSuccess) {
        printf("矩阵乘法失败: %s\n", cudaGetErrorString(error));
        tensor_core_free(A);
        tensor_core_free(B);
        tensor_core_free(C);
        return false;
    }
    
    // 验证结果
    bool result = tensor_core_verify_result(A, B, C, TEST_MATRIX_SIZE, TEST_MATRIX_SIZE, 
                                          TEST_MATRIX_SIZE, PRECISION_FP16, TOLERANCE);
    
    tensor_core_free(A);
    tensor_core_free(B);
    tensor_core_free(C);
    
    return result;
}

// 测试精度支持
bool test_precision_support() {
    TensorCoreArchitecture arch = detect_tensor_core_architecture();
    
    // 测试FP16支持
    bool fp16_supported = is_precision_supported(arch, PRECISION_FP16);
    printf("  FP16支持: %s\n", fp16_supported ? "是" : "否");
    
    // 测试INT8支持
    bool int8_supported = is_precision_supported(arch, PRECISION_INT8);
    printf("  INT8支持: %s\n", int8_supported ? "是" : "否");
    
    // 测试FP8支持 (仅Hopper)
    bool fp8_supported = is_precision_supported(arch, PRECISION_FP8);
    printf("  FP8支持: %s\n", fp8_supported ? "是" : "否");
    
    // 基本精度测试
    if (fp16_supported) {
        half* A = (half*)tensor_core_malloc(64 * 64 * sizeof(half));
        half* B = (half*)tensor_core_malloc(64 * 64 * sizeof(half));
        half* C = (half*)tensor_core_malloc(64 * 64 * sizeof(half));
        
        if (A && B && C) {
            tensor_core_generate_random_data(A, 64 * 64 * sizeof(half), PRECISION_FP16, 42);
            tensor_core_generate_random_data(B, 64 * 64 * sizeof(half), PRECISION_FP16, 43);
            
            cudaError_t error = tensor_core_matrix_multiply(
                A, B, C, 64, 64, 64, PRECISION_FP16, arch
            );
            
            tensor_core_free(A);
            tensor_core_free(B);
            tensor_core_free(C);
            
            return (error == cudaSuccess);
        }
    }
    
    return false;
}

// 测试架构检测
bool test_architecture_detection() {
    TensorCoreArchitecture arch = detect_tensor_core_architecture();
    const char* arch_name = get_architecture_name(arch);
    
    printf("  检测到的架构: %s\n", arch_name);
    
    // 验证架构名称不为空
    if (arch_name && strlen(arch_name) > 0) {
        // 获取架构规格
        float max_flops, memory_bandwidth;
        int tensor_core_count;
        get_architecture_specs(arch, &max_flops, &memory_bandwidth, &tensor_core_count);
        
        printf("  最大性能: %.1f TFLOPS\n", max_flops);
        printf("  内存带宽: %.1f GB/s\n", memory_bandwidth);
        printf("  Tensor Core数量: %d\n", tensor_core_count);
        
        return true;
    }
    
    return false;
}

// 测试内存管理
bool test_memory_management() {
    // 测试基本内存分配
    size_t test_size = 1024 * 1024; // 1MB
    void* ptr = tensor_core_malloc(test_size);
    
    if (!ptr) {
        printf("内存分配失败\n");
        return false;
    }
    
    // 测试内存访问
    cudaError_t error = cudaMemset(ptr, 0, test_size);
    if (error != cudaSuccess) {
        printf("内存访问失败: %s\n", cudaGetErrorString(error));
        tensor_core_free(ptr);
        return false;
    }
    
    // 测试内存释放
    tensor_core_free(ptr);
    
    // 测试多次分配
    void* ptr1 = tensor_core_malloc(1024);
    void* ptr2 = tensor_core_malloc(2048);
    void* ptr3 = tensor_core_malloc(4096);
    
    bool success = (ptr1 && ptr2 && ptr3);
    
    tensor_core_free(ptr1);
    tensor_core_free(ptr2);
    tensor_core_free(ptr3);
    
    return success;
}

// 测试基本性能
bool test_performance_basic() {
    const int small_size = 128;
    
    half* A = (half*)tensor_core_malloc(small_size * small_size * sizeof(half));
    half* B = (half*)tensor_core_malloc(small_size * small_size * sizeof(half));
    half* C = (half*)tensor_core_malloc(small_size * small_size * sizeof(half));
    
    if (!A || !B || !C) {
        printf("性能测试内存分配失败\n");
        return false;
    }
    
    // 初始化数据
    tensor_core_generate_random_data(A, small_size * small_size * sizeof(half), 
                                   PRECISION_FP16, 42);
    tensor_core_generate_random_data(B, small_size * small_size * sizeof(half), 
                                   PRECISION_FP16, 43);
    
    // 执行性能测试
    TensorCoreResult result;
    cudaError_t error = tensor_core_matrix_multiply_with_stats(
        A, B, C, small_size, small_size, small_size,
        PRECISION_FP16, TENSOR_CORE_AUTO, &result
    );
    
    if (error == cudaSuccess) {
        printf("  执行时间: %.3f ms\n", result.execution_time_ms);
        printf("  内存带宽: %.2f GB/s\n", result.bandwidth_gb_s);
        printf("  计算吞吐量: %.3f TFLOPS\n", result.throughput_tflops);
        
        // 基本性能检查
        bool performance_ok = (result.execution_time_ms > 0.0f && 
                              result.bandwidth_gb_s > 0.0f && 
                              result.throughput_tflops > 0.0f);
        
        tensor_core_free(A);
        tensor_core_free(B);
        tensor_core_free(C);
        
        return performance_ok;
    }
    
    printf("性能测试执行失败: %s\n", cudaGetErrorString(error));
    tensor_core_free(A);
    tensor_core_free(B);
    tensor_core_free(C);
    
    return false;
}