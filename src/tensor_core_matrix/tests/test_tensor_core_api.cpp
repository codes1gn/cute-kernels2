#include "../tensor_core_api.h"
#include <iostream>
#include <cassert>
#include <vector>

using namespace tensor_core;

bool test_initialization() {
    std::cout << "测试初始化..." << std::endl;
    
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return false;
    }
    
    std::cout << "✓ 初始化成功" << std::endl;
    return true;
}

bool test_version_management() {
    std::cout << "测试版本管理..." << std::endl;
    
    // 获取可用版本
    auto versions = TensorCoreAPI::get_available_versions();
    if (versions.empty()) {
        std::cerr << "没有可用版本" << std::endl;
        return false;
    }
    
    std::cout << "可用版本数量: " << versions.size() << std::endl;
    
    // 测试版本信息获取
    for (const auto& version : versions) {
        auto info = TensorCoreAPI::get_version_info(version.id);
        if (info.id != version.id) {
            std::cerr << "版本信息不匹配: " << version.id << std::endl;
            return false;
        }
    }
    
    std::cout << "✓ 版本管理测试通过" << std::endl;
    return true;
}

bool test_version_selection() {
    std::cout << "测试版本选择..." << std::endl;
    
    // 测试基本版本选择
    SelectionCriteria criteria(1024, 1024, 1024);
    criteria.precision = PrecisionType::FP16;
    
    auto version = TensorCoreAPI::select_optimal_version(criteria);
    if (version.empty()) {
        std::cerr << "版本选择失败" << std::endl;
        return false;
    }
    
    std::cout << "选择版本: " << version << std::endl;
    
    // 测试版本推荐
    auto recommendations = TensorCoreAPI::recommend_versions(criteria, 3);
    if (recommendations.empty()) {
        std::cerr << "版本推荐失败" << std::endl;
        return false;
    }
    
    std::cout << "推荐版本数量: " << recommendations.size() << std::endl;
    
    std::cout << "✓ 版本选择测试通过" << std::endl;
    return true;
}

bool test_matrix_multiply() {
    std::cout << "测试矩阵乘法..." << std::endl;
    
    const int M = 512;
    const int K = 512;
    const int N = 512;
    
    // 分配内存
    half *d_A, *d_B;
    float *d_C;
    
    auto error = cudaMalloc(&d_A, M * K * sizeof(half));
    if (error != cudaSuccess) {
        std::cerr << "A矩阵内存分配失败" << std::endl;
        return false;
    }
    
    error = cudaMalloc(&d_B, K * N * sizeof(half));
    if (error != cudaSuccess) {
        cudaFree(d_A);
        std::cerr << "B矩阵内存分配失败" << std::endl;
        return false;
    }
    
    error = cudaMalloc(&d_C, M * N * sizeof(float));
    if (error != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        std::cerr << "C矩阵内存分配失败" << std::endl;
        return false;
    }
    
    // 初始化数据
    std::vector<half> h_A(M * K, __float2half(1.0f));
    std::vector<half> h_B(K * N, __float2half(2.0f));
    
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(half), cudaMemcpyHostToDevice);
    
    // 选择版本
    SelectionCriteria criteria(M, N, K);
    criteria.precision = PrecisionType::FP16;
    
    auto version = TensorCoreAPI::select_optimal_version(criteria);
    if (version.empty()) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        std::cerr << "无法选择版本" << std::endl;
        return false;
    }
    
    // 执行矩阵乘法
    error = TensorCoreAPI::matrix_multiply(version, d_A, d_B, d_C, M, N, K, PrecisionType::FP16);
    if (error != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        std::cerr << "矩阵乘法失败: " << cudaGetErrorString(error) << std::endl;
        return false;
    }
    
    // 验证结果
    std::vector<float> h_C(M * N);
    cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // 简单验证：检查是否有NaN或无穷大值
    for (int i = 0; i < M * N; i++) {
        if (std::isnan(h_C[i]) || std::isinf(h_C[i])) {
            cudaFree(d_A);
            cudaFree(d_B);
            cudaFree(d_C);
            std::cerr << "结果包含无效值" << std::endl;
            return false;
        }
    }
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    std::cout << "✓ 矩阵乘法测试通过" << std::endl;
    return true;
}

bool test_performance_benchmark() {
    std::cout << "测试性能基准..." << std::endl;
    
    // 选择一个版本进行基准测试
    SelectionCriteria criteria(1024, 1024, 1024);
    criteria.precision = PrecisionType::FP16;
    
    auto version = TensorCoreAPI::select_optimal_version(criteria);
    if (version.empty()) {
        std::cerr << "无法选择版本进行基准测试" << std::endl;
        return false;
    }
    
    // 运行基准测试
    auto metrics = TensorCoreAPI::benchmark_version(
        version, MatrixDims(1024, 1024, 1024), PrecisionType::FP16, 5);
    
    if (metrics.tflops <= 0) {
        std::cerr << "基准测试失败" << std::endl;
        return false;
    }
    
    std::cout << "基准测试结果: " << metrics.tflops << " TFLOPS" << std::endl;
    
    std::cout << "✓ 性能基准测试通过" << std::endl;
    return true;
}

bool test_error_handling() {
    std::cout << "测试错误处理..." << std::endl;
    
    // 测试空指针错误
    auto error = TensorCoreAPI::matrix_multiply("nonexistent_version", nullptr, nullptr, nullptr, 1, 1, 1);
    if (error == cudaSuccess) {
        std::cerr << "应该返回错误但返回了成功" << std::endl;
        return false;
    }
    
    // 检查错误信息
    const char* error_msg = TensorCoreAPI::get_last_error();
    if (!error_msg || strlen(error_msg) == 0) {
        std::cerr << "没有错误信息" << std::endl;
        return false;
    }
    
    std::cout << "错误信息: " << error_msg << std::endl;
    
    // 清除错误
    TensorCoreAPI::clear_error();
    error_msg = TensorCoreAPI::get_last_error();
    if (error_msg && strlen(error_msg) > 0) {
        std::cerr << "错误清除失败" << std::endl;
        return false;
    }
    
    std::cout << "✓ 错误处理测试通过" << std::endl;
    return true;
}

bool test_convenience_functions() {
    std::cout << "测试便利函数..." << std::endl;
    
    // 测试精度选择
    auto precision = convenience::select_optimal_precision(1024, 1024, 1024, 0.99f);
    std::cout << "选择的精度: " << static_cast<int>(precision) << std::endl;
    
    // 测试架构检测
    auto arch = convenience::detect_optimal_architecture();
    std::cout << "检测的架构: " << static_cast<int>(arch) << std::endl;
    
    std::cout << "✓ 便利函数测试通过" << std::endl;
    return true;
}

int main() {
    std::cout << "=== Tensor Core API 单元测试 ===" << std::endl;
    std::cout << std::endl;
    
    bool all_tests_passed = true;
    
    // 运行所有测试
    all_tests_passed &= test_initialization();
    std::cout << std::endl;
    
    all_tests_passed &= test_version_management();
    std::cout << std::endl;
    
    all_tests_passed &= test_version_selection();
    std::cout << std::endl;
    
    all_tests_passed &= test_matrix_multiply();
    std::cout << std::endl;
    
    all_tests_passed &= test_performance_benchmark();
    std::cout << std::endl;
    
    all_tests_passed &= test_error_handling();
    std::cout << std::endl;
    
    all_tests_passed &= test_convenience_functions();
    std::cout << std::endl;
    
    // 清理
    TensorCoreAPI::shutdown();
    
    // 输出结果
    if (all_tests_passed) {
        std::cout << "🎉 所有测试通过！" << std::endl;
        return 0;
    } else {
        std::cout << "❌ 部分测试失败" << std::endl;
        return 1;
    }
}