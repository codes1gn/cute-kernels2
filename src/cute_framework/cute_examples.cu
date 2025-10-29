#include "cute_elementwise_add.h"
#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// CUDA错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// 展示Cute框架的各种使用方式
namespace cute_examples {

// 示例1: 基础使用
void basic_usage_example() {
    std::cout << "\n=== 示例1: 基础使用 ===" << std::endl;
    
    const int m = 512, n = 512;
    
    // 创建Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    // 分配和初始化数据
    std::vector<float> h_A(m * n), h_B(m * n), h_C(m * n);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (auto& val : h_A) val = dis(gen);
    for (auto& val : h_B) val = dis(gen);
    
    // 分配设备内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 复制数据到设备
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), m * n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), m * n * sizeof(float), cudaMemcpyHostToDevice));
    
    // 执行elementwise add
    cute_add.execute(d_A, d_B, d_C);
    
    // 复制结果回主机
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, m * n * sizeof(float), cudaMemcpyDeviceToHost));
    
    // 验证结果
    bool correct = true;
    for (int i = 0; i < m * n; ++i) {
        if (std::abs(h_C[i] - (h_A[i] + h_B[i])) > 1e-6) {
            correct = false;
            break;
        }
    }
    
    std::cout << "结果正确性: " << (correct ? "✓ 通过" : "✗ 失败") << std::endl;
    
    // 清理
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例2: Tensor Core优化使用
void tensor_core_optimization_example() {
    std::cout << "\n=== 示例2: Tensor Core优化使用 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    
    // 创建Tensor Core优化的Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    std::cout << "矩阵大小: " << m << " x " << n << std::endl;
    std::cout << "使用Tensor Core优化" << std::endl;
    
    // 分配设备内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化设备内存
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 使用Tensor Core优化版本执行
    cute_add.execute_tensor_core(d_A, d_B, d_C);
    
    // 性能测试
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 100; i++) {
        cute_add.execute_tensor_core(d_A, d_B, d_C);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    double bandwidth = (3.0 * m * n * sizeof(float)) / (milliseconds * 1e6);
    
    std::cout << "平均执行时间: " << milliseconds / 100 << " ms" << std::endl;
    std::cout << "内存带宽: " << bandwidth << " GB/s" << std::endl;
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例3: 精度感知的Tensor Core优化
void precision_aware_tensor_core_example() {
    std::cout << "\n=== 示例3: 精度感知的Tensor Core优化 ===" << std::endl;
    
    const int m = 512, n = 512;
    
    // 检测GPU架构
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU架构: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "设备名称: " << prop.name << std::endl;
    
    // 根据架构选择最优精度
    cute::TensorCorePrecision optimal_precision;
    if (prop.major >= 8) {
        optimal_precision = cute::TensorCorePrecision::BF16;
        std::cout << "检测到Ampere+架构，使用BF16精度" << std::endl;
    } else if (prop.major >= 7) {
        optimal_precision = cute::TensorCorePrecision::FP16;
        std::cout << "检测到Volta+架构，使用FP16精度" << std::endl;
    } else {
        optimal_precision = cute::TensorCorePrecision::FP32;
        std::cout << "检测到早期架构，使用FP32精度" << std::endl;
    }
    
    // 创建Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    // 分配内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化数据
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 使用精度感知的Tensor Core优化
    cute_add.execute_precision_aware(d_A, d_B, d_C, optimal_precision);
    
    std::cout << "精度感知Tensor Core优化完成" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例4: FP16 Tensor Core专用优化
void fp16_tensor_core_example() {
    std::cout << "\n=== 示例4: FP16 Tensor Core专用优化 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    
    // 创建FP16专用的Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    // 分配FP16内存
    half *d_A_fp16, *d_B_fp16, *d_C_fp16;
    CUDA_CHECK(cudaMalloc(&d_A_fp16, m * n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B_fp16, m * n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_fp16, m * n * sizeof(half)));
    
    // 初始化FP16数据
    std::vector<half> h_A_fp16(m * n), h_B_fp16(m * n);
    for (int i = 0; i < m * n; i++) {
        h_A_fp16[i] = __float2half(1.0f);
        h_B_fp16[i] = __float2half(2.0f);
    }
    
    CUDA_CHECK(cudaMemcpy(d_A_fp16, h_A_fp16.data(), m * n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_fp16, h_B_fp16.data(), m * n * sizeof(half), cudaMemcpyHostToDevice));
    
    // 使用FP16 Tensor Core优化
    cute_add.execute_tensor_core_fp16(d_A_fp16, d_B_fp16, d_C_fp16);
    
    std::cout << "FP16 Tensor Core优化完成" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A_fp16));
    CUDA_CHECK(cudaFree(d_B_fp16));
    CUDA_CHECK(cudaFree(d_C_fp16));
}

// 示例5: BF16 Tensor Core专用优化
void bf16_tensor_core_example() {
    std::cout << "\n=== 示例5: BF16 Tensor Core专用优化 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    
    // 创建BF16专用的Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n);
    
    // 分配BF16内存
    nv_bfloat16 *d_A_bf16, *d_B_bf16, *d_C_bf16;
    CUDA_CHECK(cudaMalloc(&d_A_bf16, m * n * sizeof(nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_B_bf16, m * n * sizeof(nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_C_bf16, m * n * sizeof(nv_bfloat16)));
    
    // 初始化BF16数据
    std::vector<nv_bfloat16> h_A_bf16(m * n), h_B_bf16(m * n);
    for (int i = 0; i < m * n; i++) {
        h_A_bf16[i] = __float2bfloat16(1.0f);
        h_B_bf16[i] = __float2bfloat16(2.0f);
    }
    
    CUDA_CHECK(cudaMemcpy(d_A_bf16, h_A_bf16.data(), m * n * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_bf16, h_B_bf16.data(), m * n * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    
    // 使用BF16 Tensor Core优化
    cute_add.execute_tensor_core_bf16(d_A_bf16, d_B_bf16, d_C_bf16);
    
    std::cout << "BF16 Tensor Core优化完成" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A_bf16));
    CUDA_CHECK(cudaFree(d_B_bf16));
    CUDA_CHECK(cudaFree(d_C_bf16));
}

// 示例6: Tile优化使用
void tiled_usage_example() {
    std::cout << "\n=== 示例6: Tile优化使用 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    const int tile_m = 128, tile_n = 128;
    
    // 创建带tile优化的Cute实例
    cute::CuteElementwiseAddTensorCore cute_add(m, n, tile_m, tile_n);
    
    std::cout << "矩阵大小: " << m << " x " << n << std::endl;
    std::cout << "Tile大小: " << tile_m << " x " << tile_n << std::endl;
    
    // 分配设备内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化设备内存
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 使用tile优化版本执行
    cute_add.execute_tiled(d_A, d_B, d_C);
    
    std::cout << "Tile优化版本执行完成" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例7: 性能分析使用
void profiling_usage_example() {
    std::cout << "\n=== 示例7: 性能分析使用 ===" << std::endl;
    
    const int m = 2048, n = 2048;
    
    cute::CuteElementwiseAddTensorCore cute_add(m, n, 128, 128);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化数据
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 执行性能分析
    auto [time, bandwidth] = cute_add.execute_with_profiling(d_A, d_B, d_C);
    
    std::cout << "矩阵大小: " << m << " x " << n << std::endl;
    std::cout << "执行时间: " << time << " 秒" << std::endl;
    std::cout << "内存带宽: " << bandwidth << " GB/s" << std::endl;
    std::cout << "数据吞吐量: " << (m * n / 1e6) << "M 元素/秒" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例8: 编译时优化使用
void compile_time_optimization_example() {
    std::cout << "\n=== 示例8: 编译时优化使用 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    
    // 使用编译时优化的版本
    cute::OptimizedCuteElementwiseAddTensorCore<256, 32> opt_add(m, n);
    
    std::cout << "使用编译时优化的实现" << std::endl;
    std::cout << "块大小: 256 线程" << std::endl;
    std::cout << "Warp大小: 32 线程" << std::endl;
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化数据
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 执行
    opt_add.execute_tensor_core(d_A, d_B, d_C);
    
    std::cout << "编译时优化版本执行完成" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例9: 内存优化使用
void memory_optimization_example() {
    std::cout << "\n=== 示例9: 内存优化使用 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    
    cute::OptimizedCuteElementwiseAddTensorCore<256, 32> opt_add(m, n);
    
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
    
    // 初始化数据
    CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
    
    // 使用内存优化版本
    opt_add.execute_memory_optimized(d_A, d_B, d_C);
    
    std::cout << "内存优化版本执行完成" << std::endl;
    std::cout << "使用了Shared Memory缓存和Tensor Core向量化" << std::endl;
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 示例10: 多种数据类型
void multiple_data_types_example() {
    std::cout << "\n=== 示例10: 多种数据类型 ===" << std::endl;
    
    const int m = 512, n = 512;
    
    // Float类型
    {
        std::cout << "测试Float类型..." << std::endl;
        cute::CuteElementwiseAddTensorCore<float> float_add(m, n);
        
        float *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(float)));
        
        CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(float)));
        
        float_add.execute_tensor_core(d_A, d_B, d_C);
        
        std::cout << "Float类型测试完成" << std::endl;
        
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }
    
    // Half类型
    {
        std::cout << "测试Half类型..." << std::endl;
        cute::CuteElementwiseAddTensorCore<half> half_add(m, n);
        
        half *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(half)));
        
        CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(half)));
        
        half_add.execute_tensor_core(d_A, d_B, d_C);
        
        std::cout << "Half类型测试完成" << std::endl;
        
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }
    
    // BFloat16类型
    {
        std::cout << "测试BFloat16类型..." << std::endl;
        cute::CuteElementwiseAddTensorCore<nv_bfloat16> bf16_add(m, n);
        
        nv_bfloat16 *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, m * n * sizeof(nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_B, m * n * sizeof(nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_C, m * n * sizeof(nv_bfloat16)));
        
        CUDA_CHECK(cudaMemset(d_A, 1, m * n * sizeof(nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_B, 2, m * n * sizeof(nv_bfloat16)));
        
        bf16_add.execute_tensor_core(d_A, d_B, d_C);
        
        std::cout << "BFloat16类型测试完成" << std::endl;
        
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }
}

// 示例11: 布局信息展示
void layout_info_example() {
    std::cout << "\n=== 示例11: 布局信息展示 ===" << std::endl;
    
    const int m = 1024, n = 1024;
    const int tile_m = 128, tile_n = 128;
    
    cute::CuteElementwiseAddTensorCore cute_add(m, n, tile_m, tile_n);
    
    std::cout << "矩阵信息:" << std::endl;
    std::cout << "  行数 (m): " << cute_add.get_m() << std::endl;
    std::cout << "  列数 (n): " << cute_add.get_n() << std::endl;
    std::cout << "  Tile行数: " << cute_add.get_tile_m() << std::endl;
    std::cout << "  Tile列数: " << cute_add.get_tile_n() << std::endl;
    std::cout << "  Tensor Core Tile行数: " << cute_add.get_tensor_core_tile_m() << std::endl;
    std::cout << "  Tensor Core Tile列数: " << cute_add.get_tensor_core_tile_n() << std::endl;
    std::cout << "  总元素数: " << (cute_add.get_m() * cute_add.get_n()) << std::endl;
    std::cout << "  Tile数量: " << (cute_add.get_m() / cute_add.get_tile_m() * 
                                  cute_add.get_n() / cute_add.get_tile_n()) << std::endl;
    
    std::cout << "\nCute Layout + Tensor Core特性:" << std::endl;
    std::cout << "  ✓ 自动布局优化" << std::endl;
    std::cout << "  ✓ Tensor Core向量化" << std::endl;
    std::cout << "  ✓ 编译时维度检查" << std::endl;
    std::cout << "  ✓ 内存访问模式优化" << std::endl;
    std::cout << "  ✓ 数据对齐优化" << std::endl;
    std::cout << "  ✓ 精度自适应选择" << std::endl;
}

// 主函数：运行所有示例
void run_all_examples() {
    std::cout << "================================================" << std::endl;
    std::cout << "Cute框架Tensor Core优化Elementwise Add示例集合" << std::endl;
    std::cout << "================================================" << std::endl;
    
    // 检查CUDA设备
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cout << "错误: 未找到CUDA设备" << std::endl;
        return;
    }
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "使用设备: " << prop.name << std::endl;
    std::cout << "计算能力: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "支持Tensor Core: " << (prop.major >= 7 ? "是" : "否") << std::endl;
    
    // 运行各种示例
    basic_usage_example();
    tensor_core_optimization_example();
    precision_aware_tensor_core_example();
    fp16_tensor_core_example();
    bf16_tensor_core_example();
    tiled_usage_example();
    profiling_usage_example();
    compile_time_optimization_example();
    memory_optimization_example();
    multiple_data_types_example();
    layout_info_example();
    
    std::cout << "\n================================================" << std::endl;
    std::cout << "所有示例运行完成！" << std::endl;
    std::cout << "================================================" << std::endl;
    
    std::cout << "\n关键特性总结:" << std::endl;
    std::cout << "✓ Tensor Core优化 - 硬件加速计算" << std::endl;
    std::cout << "✓ 精度自适应 - FP32/FP16/BF16智能选择" << std::endl;
    std::cout << "✓ 向量化操作 - 2路/4路/8路并行" << std::endl;
    std::cout << "✓ 高级抽象 - 简化GPU编程" << std::endl;
    std::cout << "✓ 编译时优化 - 提高性能" << std::endl;
    std::cout << "✓ 内存优化 - 智能内存管理" << std::endl;
    std::cout << "✓ 类型安全 - 编译时类型检查" << std::endl;
    std::cout << "✓ 性能分析 - 内置性能监控" << std::endl;
}

} // namespace cute_examples

int main() {
    cute_examples::run_all_examples();
    return 0;
}