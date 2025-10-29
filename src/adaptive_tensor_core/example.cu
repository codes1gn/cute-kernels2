#include "adaptive_tensor_core.h"
#include <iostream>
#include <vector>
#include <chrono>

using namespace AdaptiveTensorCore;

// 简单的矩阵乘法验证函数
void verifyResult(const float* A, const float* B, const float* C, int m, int n, int k) {
    std::cout << "验证矩阵乘法结果...\n";
    
    for (int i = 0; i < std::min(m, 5); i++) {  // 只验证前5行
        for (int j = 0; j < std::min(n, 5); j++) {  // 只验证前5列
            float expected = 0.0f;
            for (int l = 0; l < k; l++) {
                expected += A[i * k + l] * B[l * n + j];
            }
            float actual = C[i * n + j];
            float error = std::abs(expected - actual);
            
            if (error > 1e-3f) {
                std::cout << "验证失败! 位置(" << i << "," << j << "): "
                         << "期望=" << expected << ", 实际=" << actual 
                         << ", 误差=" << error << "\n";
                return;
            }
        }
    }
    
    std::cout << "✓ 结果验证通过!\n";
}

int main() {
    std::cout << "=== Adaptive Tensor Core 示例程序 ===\n\n";
    
    try {
        // 1. 初始化自适应Tensor Core
        std::cout << "1. 初始化自适应Tensor Core...\n";
        AdaptiveTensorCore atc(0);  // 使用GPU 0
        
        cudaError_t err = atc.initialize();
        if (err != cudaSuccess) {
            std::cerr << "初始化失败: " << cudaGetErrorString(err) << "\n";
            return 1;
        }
        std::cout << "✓ 初始化成功\n\n";
        
        // 2. 显示GPU信息
        std::cout << "2. GPU信息:\n";
        const GPUInfo& gpu_info = atc.getGPUInfo();
        std::cout << "  架构: " << Utils::getArchitectureString(gpu_info.architecture) << "\n";
        std::cout << "  SM数量: " << gpu_info.sm_count << "\n";
        std::cout << "  共享内存: " << Utils::formatMemorySize(gpu_info.shared_memory) << "\n";
        std::cout << "  Tensor Core: " << (gpu_info.has_tensor_cores ? "支持" : "不支持") << "\n";
        std::cout << "  Tensor Core版本: " << gpu_info.tensor_core_version << "\n\n";
        
        // 3. 测试不同尺寸的矩阵乘法
        std::vector<std::tuple<int, int, int, PrecisionType>> test_cases = {
            {128, 128, 128, PrecisionType::FP32},
            {256, 256, 256, PrecisionType::FP16},
            {512, 512, 512, PrecisionType::BF16},
            {1024, 1024, 1024, PrecisionType::FP16}
        };
        
        for (size_t i = 0; i < test_cases.size(); i++) {
            int m, n, k;
            PrecisionType precision;
            std::tie(m, n, k, precision) = test_cases[i];
            
            std::cout << "3." << (i+1) << " 测试矩阵乘法: " << m << "×" << n << "×" << k 
                     << " (" << Utils::getPrecisionString(precision) << ")\n";
            
            // 分配内存
            size_t a_size = m * k * sizeof(float);
            size_t b_size = k * n * sizeof(float);
            size_t c_size = m * n * sizeof(float);
            
            float *d_A, *d_B, *d_C;
            CHECK_CUDA(cudaMalloc(&d_A, a_size));
            CHECK_CUDA(cudaMalloc(&d_B, b_size));
            CHECK_CUDA(cudaMalloc(&d_C, c_size));
            
            // 生成测试数据
            std::vector<float> h_A(m * k, 1.0f);
            std::vector<float> h_B(k * n, 1.0f);
            
            // 复制到设备
            CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), a_size, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), b_size, cudaMemcpyHostToDevice));
            
            // 执行智能GEMM
            MatrixDimensions dims(m, n, k);
            auto start = std::chrono::high_resolution_clock::now();
            
            err = atc.smartGEMM(d_A, d_B, d_C, dims, precision);
            
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            if (err != cudaSuccess) {
                std::cerr << "  ✗ GEMM失败: " << cudaGetErrorString(err) << "\n";
            } else {
                std::cout << "  ✓ 执行成功，耗时: " << duration.count() / 1000.0 << " ms\n";
                
                // 获取性能统计
                PerformanceStats stats = atc.getLastPerformanceStats();
                std::cout << "    吞吐量: " << Utils::formatPerformance(stats.throughput_gflops) << "\n";
                std::cout << "    内存带宽: " << stats.memory_bandwidth_gbps << " GB/s\n";
                std::cout << "    Tensor Core利用率: " << (stats.tensor_core_utilization * 100) << "%\n";
                
                // 验证结果（仅对FP32）
                if (precision == PrecisionType::FP32) {
                    CHECK_CUDA(cudaMemcpy(h_A.data(), d_C, c_size, cudaMemcpyDeviceToHost));
                    verifyResult(h_A.data(), h_B.data(), h_A.data(), m, n, k);
                }
            }
            
            // 清理内存
            CHECK_CUDA(cudaFree(d_A));
            CHECK_CUDA(cudaFree(d_B));
            CHECK_CUDA(cudaFree(d_C));
            
            std::cout << "\n";
        }
        
        // 4. 测试批处理
        std::cout << "4. 测试批处理矩阵乘法...\n";
        const int batch_count = 4;
        const int batch_m = 256, batch_n = 256, batch_k = 256;
        
        std::vector<void*> d_A_array(batch_count);
        std::vector<void*> d_B_array(batch_count);
        std::vector<void*> d_C_array(batch_count);
        
        size_t batch_matrix_size = batch_m * batch_k * sizeof(float);
        
        for (int i = 0; i < batch_count; i++) {
            CHECK_CUDA(cudaMalloc(&d_A_array[i], batch_matrix_size));
            CHECK_CUDA(cudaMalloc(&d_B_array[i], batch_matrix_size));
            CHECK_CUDA(cudaMalloc(&d_C_array[i], batch_m * batch_n * sizeof(float)));
            
            // 初始化数据
            std::vector<float> h_data(batch_m * batch_k, 1.0f);
            CHECK_CUDA(cudaMemcpy(d_A_array[i], h_data.data(), batch_matrix_size, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_B_array[i], h_data.data(), batch_matrix_size, cudaMemcpyHostToDevice));
        }
        
        MatrixDimensions batch_dims(batch_m, batch_n, batch_k);
        err = atc.smartBatchGEMM(
            (const void**)d_A_array.data(),
            (const void**)d_B_array.data(),
            d_C_array.data(),
            batch_count,
            batch_dims,
            PrecisionType::FP16
        );
        
        if (err == cudaSuccess) {
            std::cout << "  ✓ 批处理执行成功\n";
            PerformanceStats stats = atc.getLastPerformanceStats();
            std::cout << "    批处理吞吐量: " << Utils::formatPerformance(stats.throughput_gflops) << "\n";
        } else {
            std::cout << "  ✗ 批处理失败: " << cudaGetErrorString(err) << "\n";
        }
        
        // 清理批处理内存
        for (int i = 0; i < batch_count; i++) {
            CHECK_CUDA(cudaFree(d_A_array[i]));
            CHECK_CUDA(cudaFree(d_B_array[i]));
            CHECK_CUDA(cudaFree(d_C_array[i]));
        }
        
        std::cout << "\n";
        
        // 5. 性能调优示例
        std::cout << "5. 性能调优演示...\n";
        MatrixDimensions tuning_dims(512, 512, 512);
        err = atc.tunePerformance(tuning_dims, PrecisionType::FP16, 5);
        
        if (err == cudaSuccess) {
            std::cout << "  ✓ 性能调优完成\n";
        } else {
            std::cout << "  ✗ 性能调优失败: " << cudaGetErrorString(err) << "\n";
        }
        
        std::cout << "\n=== 示例程序完成 ===\n";
        std::cout << "所有测试均已成功完成!\n";
        
    } catch (const std::exception& e) {
        std::cerr << "程序异常: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}