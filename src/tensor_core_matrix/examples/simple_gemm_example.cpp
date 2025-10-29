#include "../tensor_core_api.h"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>

using namespace tensor_core;
using namespace tensor_core::convenience;

// 初始化矩阵数据
void initialize_matrix_data(half* A, half* B, int M, int K, int N) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    // 初始化A矩阵
    for (int i = 0; i < M * K; i++) {
        A[i] = __float2half(dis(gen));
    }
    
    // 初始化B矩阵
    for (int i = 0; i < K * N; i++) {
        B[i] = __float2half(dis(gen));
    }
}

// 验证结果（简单的正确性检查）
bool verify_result(const float* C, int M, int N) {
    // 检查是否有NaN或无穷大值
    for (int i = 0; i < M * N; i++) {
        if (std::isnan(C[i]) || std::isinf(C[i])) {
            return false;
        }
    }
    return true;
}

int main() {
    std::cout << "=== Tensor Core 矩阵乘法简单示例 ===" << std::endl;
    
    // 初始化Tensor Core API
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    // 矩阵尺寸
    const int M = 2048;
    const int K = 2048;
    const int N = 2048;
    
    std::cout << "矩阵尺寸: " << M << " × " << K << " × " << N << std::endl;
    
    // 分配内存
    half *d_A, *d_B;
    float *d_C;
    
    cudaMalloc(&d_A, M * K * sizeof(half));
    cudaMalloc(&d_B, K * N * sizeof(half));
    cudaMalloc(&d_C, M * N * sizeof(float));
    
    // 初始化主机数据
    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    
    std::cout << "初始化测试数据..." << std::endl;
    initialize_matrix_data(h_A.data(), h_B.data(), M, K, N);
    
    // 复制到设备
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(half), cudaMemcpyHostToDevice);
    
    // 自动选择最优版本和精度
    auto optimal_precision = select_optimal_precision(M, N, K, 0.99f);
    auto optimal_arch = detect_optimal_architecture();
    
    std::cout << "选择精度: " << precision_to_string(optimal_precision) << std::endl;
    std::cout << "检测架构: " << arch_to_string(optimal_arch) << std::endl;
    
    // 配置选择标准
    SelectionCriteria criteria(M, N, K);
    criteria.precision = optimal_precision;
    criteria.arch = optimal_arch;
    
    // 选择最优版本
    std::string optimal_version = TensorCoreAPI::select_optimal_version(criteria);
    std::cout << "选择版本: " << optimal_version << std::endl;
    
    // 运行基准测试
    std::cout << "\n运行性能测试..." << std::endl;
    auto metrics = TensorCoreAPI::benchmark_version(optimal_version, MatrixDims(M, N, K), optimal_precision, 10);
    
    std::cout << "性能结果:" << std::endl;
    std::cout << "  TFLOPS: " << metrics.tflops << std::endl;
    std::cout << "  延迟: " << metrics.latency_ms << " ms" << std::endl;
    std::cout << "  内存带宽: " << metrics.bandwidth_gb_s << " GB/s" << std::endl;
    
    // 执行矩阵乘法
    std::cout << "\n执行矩阵乘法..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    error = TensorCoreAPI::matrix_multiply(optimal_version, d_A, d_B, d_C, M, N, K, optimal_precision);
    
    cudaDeviceSynchronize();
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    if (error != cudaSuccess) {
        std::cerr << "矩阵乘法失败: " << cudaGetErrorString(error) << std::endl;
        std::cerr << "错误信息: " << TensorCoreAPI::get_last_error() << std::endl;
        return 1;
    }
    
    std::cout << "计算完成，耗时: " << duration.count() / 1000.0 << " ms" << std::endl;
    
    // 验证结果
    std::vector<float> h_C(M * N);
    cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    if (verify_result(h_C.data(), M, N)) {
        std::cout << "✓ 结果验证通过" << std::endl;
    } else {
        std::cout << "✗ 结果验证失败" << std::endl;
    }
    
    // 清理
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    TensorCoreAPI::shutdown();
    
    std::cout << "\n示例完成！" << std::endl;
    
    return 0;
}

// 辅助函数
std::string precision_to_string(PrecisionType precision) {
    switch (precision) {
        case PrecisionType::FP32: return "FP32";
        case PrecisionType::FP16: return "FP16";
        case PrecisionType::BF16: return "BF16";
        case PrecisionType::FP8: return "FP8";
        case PrecisionType::INT8: return "INT8";
        default: return "AUTO";
    }
}

std::string arch_to_string(ArchitectureType arch) {
    switch (arch) {
        case ArchitectureType::VOLTA: return "Volta";
        case ArchitectureType::TURING: return "Turing";
        case ArchitectureType::AMPERE: return "Ampere";
        case ArchitectureType::HOPPER: return "Hopper";
        default: return "AUTO";
    }
}