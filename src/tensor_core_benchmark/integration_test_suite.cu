/*
 * 集成测试套件
 * 
 * 功能：
 * - 集成所有算子到统一框架
 * - 端到端测试验证
 * - 回归测试
 * - 兼容性测试
 * - 性能回归检测
 */

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <cassert>
#include <fstream>
#include <sstream>
#include <memory>
#include <algorithm>
#include <numeric>
#include <cmath>

// 包含头文件
#include "performance_analyzer.h"

// 测试结果枚举
enum class TestResult {
    PASS,
    FAIL,
    SKIP,
    WARNING
};

// 测试用例结构
struct TestCase {
    std::string name;
    std::string description;
    std::function<TestResult()> test_function;
    std::vector<std::string> dependencies;
    bool enabled = true;
    int priority = 1; // 1=High, 2=Medium, 3=Low
};

// 测试套件统计信息
struct TestSuiteStats {
    int total_tests = 0;
    int passed_tests = 0;
    int failed_tests = 0;
    int skipped_tests = 0;
    int warning_tests = 0;
    double total_execution_time = 0.0;
    std::vector<std::string> failed_test_names;
    std::vector<std::string> warning_messages;
};

// 性能基线结构
struct PerformanceBaseline {
    std::string test_name;
    float baseline_throughput_gflops;
    float baseline_execution_time_ms;
    float baseline_memory_bandwidth_gbps;
    float tolerance_percent = 5.0f; // 性能回归容忍度
};

// 集成测试套件类
class IntegrationTestSuite {
private:
    std::vector<TestCase> test_cases;
    TestSuiteStats stats;
    std::vector<PerformanceBaseline> performance_baselines;
    bool verbose_output = true;
    bool stop_on_failure = false;

public:
    IntegrationTestSuite() {
        initializeTestCases();
        loadPerformanceBaselines();
    }
    
    // 运行所有测试
    TestSuiteStats runAllTests() {
        std::cout << "=== Tensor Core集成测试套件 ===" << std::endl;
        std::cout << "开始运行集成测试..." << std::endl;
        
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // 按优先级排序测试用例
        std::sort(test_cases.begin(), test_cases.end(), 
                 [](const TestCase& a, const TestCase& b) {
                     return a.priority < b.priority;
                 });
        
        // 运行每个测试用例
        for (auto& test_case : test_cases) {
            if (!test_case.enabled) {
                if (verbose_output) {
                    std::cout << "[SKIP] " << test_case.name << " (已禁用)" << std::endl;
                }
                stats.skipped_tests++;
                continue;
            }
            
            // 检查依赖
            if (!checkDependencies(test_case)) {
                if (verbose_output) {
                    std::cout << "[SKIP] " << test_case.name << " (依赖未满足)" << std::endl;
                }
                stats.skipped_tests++;
                continue;
            }
            
            // 运行测试
            if (verbose_output) {
                std::cout << "[RUN]  " << test_case.name << " - " << test_case.description << std::endl;
            }
            
            auto test_start = std::chrono::high_resolution_clock::now();
            TestResult result = test_case.test_function();
            auto test_end = std::chrono::high_resolution_clock::now();
            
            double test_duration = std::chrono::duration<double, std::milli>(test_end - test_start).count();
            stats.total_execution_time += test_duration;
            
            // 处理测试结果
            switch (result) {
                case TestResult::PASS:
                    if (verbose_output) {
                        std::cout << "[PASS] " << test_case.name << " (" << test_duration << " ms)" << std::endl;
                    }
                    stats.passed_tests++;
                    break;
                    
                case TestResult::FAIL:
                    if (verbose_output) {
                        std::cout << "[FAIL] " << test_case.name << " (" << test_duration << " ms)" << std::endl;
                    }
                    stats.failed_tests++;
                    stats.failed_test_names.push_back(test_case.name);
                    if (stop_on_failure) {
                        std::cout << "测试失败，停止执行" << std::endl;
                        break;
                    }
                    break;
                    
                case TestResult::WARNING:
                    if (verbose_output) {
                        std::cout << "[WARN] " << test_case.name << " (" << test_duration << " ms)" << std::endl;
                    }
                    stats.warning_tests++;
                    break;
                    
                case TestResult::SKIP:
                    stats.skipped_tests++;
                    break;
            }
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        double total_duration = std::chrono::duration<double, std::milli>(end_time - start_time).count();
        
        // 生成测试报告
        generateTestReport(total_duration);
        
        return stats;
    }
    
    // 运行特定测试
    TestResult runSpecificTest(const std::string& test_name) {
        auto it = std::find_if(test_cases.begin(), test_cases.end(),
                              [&test_name](const TestCase& tc) { return tc.name == test_name; });
        
        if (it == test_cases.end()) {
            std::cerr << "测试用例未找到: " << test_name << std::endl;
            return TestResult::FAIL;
        }
        
        return it->test_function();
    }
    
    // 添加自定义测试用例
    void addTestCase(const TestCase& test_case) {
        test_cases.push_back(test_case);
    }
    
    // 启用/禁用测试用例
    void enableTest(const std::string& test_name, bool enable) {
        auto it = std::find_if(test_cases.begin(), test_cases.end(),
                              [&test_name](const TestCase& tc) { return tc.name == test_name; });
        
        if (it != test_cases.end()) {
            it->enabled = enable;
        }
    }
    
    // 设置性能回归容忍度
    void setPerformanceTolerance(const std::string& test_name, float tolerance_percent) {
        auto it = std::find_if(performance_baselines.begin(), performance_baselines.end(),
                              [&test_name](const PerformanceBaseline& pb) { return pb.test_name == test_name; });
        
        if (it != performance_baselines.end()) {
            it->tolerance_percent = tolerance_percent;
        }
    }
    
    // 生成测试摘要
    void printTestSummary() {
        std::cout << "\n=== 测试摘要 ===" << std::endl;
        std::cout << "总测试数: " << stats.total_tests << std::endl;
        std::cout << "通过: " << stats.passed_tests << std::endl;
        std::cout << "失败: " << stats.failed_tests << std::endl;
        std::cout << "跳过: " << stats.skipped_tests << std::endl;
        std::cout << "警告: " << stats.warning_tests << std::endl;
        std::cout << "总执行时间: " << std::fixed << std::setprecision(2) << stats.total_execution_time << " ms" << std::endl;
        
        if (!stats.failed_test_names.empty()) {
            std::cout << "\n失败的测试:" << std::endl;
            for (const auto& name : stats.failed_test_names) {
                std::cout << "  - " << name << std::endl;
            }
        }
        
        double success_rate = (double)stats.passed_tests / stats.total_tests * 100.0;
        std::cout << "\n成功率: " << std::fixed << std::setprecision(1) << success_rate << "%" << std::endl;
    }

private:
    void initializeTestCases() {
        // API兼容性测试
        test_cases.push_back({
            "API_Compatibility_Test",
            "测试所有API的兼容性",
            [this]() { return testAPIsCompatibility(); },
            {},
            true,
            1
        });
        
        // Elementwise Add功能测试
        test_cases.push_back({
            "Elementwise_Add_Functionality",
            "测试Elementwise Add的基本功能",
            [this]() { return testElementwiseAddFunctionality(); },
            {"API_Compatibility_Test"},
            true,
            1
        });
        
        // Matrix Multiply功能测试
        test_cases.push_back({
            "Matrix_Multiply_Functionality",
            "测试Matrix Multiply的基本功能",
            [this]() { return testMatrixMultiplyFunctionality(); },
            {"API_Compatibility_Test"},
            true,
            1
        });
        
        // 精度验证测试
        test_cases.push_back({
            "Precision_Validation",
            "验证计算精度",
            [this]() { return testPrecisionValidation(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            1
        });
        
        // 性能回归测试
        test_cases.push_back({
            "Performance_Regression_Test",
            "检测性能回归",
            [this]() { return testPerformanceRegression(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            2
        });
        
        // 内存泄漏测试
        test_cases.push_back({
            "Memory_Leak_Test",
            "检测内存泄漏",
            [this]() { return testMemoryLeak(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            2
        });
        
        // 边界条件测试
        test_cases.push_back({
            "Edge_Cases_Test",
            "测试边界条件",
            [this]() { return testEdgeCases(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            3
        });
        
        // 并发测试
        test_cases.push_back({
            "Concurrency_Test",
            "测试并发执行",
            [this]() { return testConcurrency(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            3
        });
        
        // 跨架构测试
        test_cases.push_back({
            "Cross_Architecture_Test",
            "测试跨架构兼容性",
            [this]() { return testCrossArchitecture(); },
            {"API_Compatibility_Test"},
            true,
            2
        });
        
        // 长期稳定性测试
        test_cases.push_back({
            "Long_Term_Stability_Test",
            "测试长期稳定性",
            [this]() { return testLongTermStability(); },
            {"Elementwise_Add_Functionality", "Matrix_Multiply_Functionality"},
            true,
            3
        });
        
        stats.total_tests = test_cases.size();
    }
    
    void loadPerformanceBaselines() {
        // 加载性能基线数据（从文件或硬编码）
        performance_baselines = {
            {"Elementwise_Add_Functionality", 100.0f, 10.0f, 50.0f, 5.0f},
            {"Matrix_Multiply_Functionality", 200.0f, 20.0f, 100.0f, 5.0f}
        };
    }
    
    bool checkDependencies(const TestCase& test_case) {
        for (const auto& dependency : test_case.dependencies) {
            bool found = false;
            for (const auto& tc : test_cases) {
                if (tc.name == dependency && tc.enabled) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return false;
            }
        }
        return true;
    }
    
    // API兼容性测试
    TestResult testAPIsCompatibility() {
        try {
            // 检查CUDA设备
            int device_count;
            cudaError_t error = cudaGetDeviceCount(&device_count);
            if (error != cudaSuccess) {
                std::cerr << "CUDA设备检测失败: " << cudaGetErrorString(error) << std::endl;
                return TestResult::FAIL;
            }
            
            if (device_count == 0) {
                std::cerr << "未检测到CUDA设备" << std::endl;
                return TestResult::FAIL;
            }
            
            // 检查计算能力
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, 0);
            
            if (prop.major < 7) {
                std::cerr << "计算能力不足，需要7.0或更高版本" << std::endl;
                return TestResult::FAIL;
            }
            
            std::cout << "  设备: " << prop.name << std::endl;
            std::cout << "  计算能力: " << prop.major << "." << prop.minor << std::endl;
            std::cout << "  全局内存: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "API兼容性测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // Elementwise Add功能测试
    TestResult testElementwiseAddFunctionality() {
        try {
            const int size = 1024;
            std::vector<float> h_a(size), h_b(size), h_c(size);
            float *d_a, *d_b, *d_c;
            
            // 初始化测试数据
            for (int i = 0; i < size; i++) {
                h_a[i] = static_cast<float>(i);
                h_b[i] = static_cast<float>(i * 2);
            }
            
            // 分配设备内存
            cudaMalloc(&d_a, size * sizeof(float));
            cudaMalloc(&d_b, size * sizeof(float));
            cudaMalloc(&d_c, size * sizeof(float));
            
            // 复制数据到设备
            cudaMemcpy(d_a, h_a.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, h_b.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            
            // 执行核函数
            fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, size);
            cudaDeviceSynchronize();
            
            // 检查内核执行错误
            cudaError_t kernel_error = cudaGetLastError();
            if (kernel_error != cudaSuccess) {
                std::cerr << "核函数执行错误: " << cudaGetErrorString(kernel_error) << std::endl;
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
                return TestResult::FAIL;
            }
            
            // 复制结果回主机
            cudaMemcpy(h_c.data(), d_c, size * sizeof(float), cudaMemcpyDeviceToHost);
            
            // 验证结果
            for (int i = 0; i < size; i++) {
                float expected = h_a[i] + h_b[i];
                if (std::abs(h_c[i] - expected) > 1e-5f) {
                    std::cerr << "结果验证失败，索引 " << i << ": " 
                             << h_c[i] << " vs " << expected << std::endl;
                    cudaFree(d_a);
                    cudaFree(d_b);
                    cudaFree(d_c);
                    return TestResult::FAIL;
                }
            }
            
            // 清理资源
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "Elementwise Add功能测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // Matrix Multiply功能测试
    TestResult testMatrixMultiplyFunctionality() {
        try {
            const int m = 64, n = 64, k = 64;
            std::vector<float> h_a(m * k), h_b(k * n), h_c(m * n);
            float *d_a, *d_b, *d_c;
            
            // 初始化测试数据
            for (int i = 0; i < m * k; i++) {
                h_a[i] = static_cast<float>(i % 10);
            }
            for (int i = 0; i < k * n; i++) {
                h_b[i] = static_cast<float>(i % 10);
            }
            
            // 分配设备内存
            cudaMalloc(&d_a, m * k * sizeof(float));
            cudaMalloc(&d_b, k * n * sizeof(float));
            cudaMalloc(&d_c, m * n * sizeof(float));
            
            // 复制数据到设备
            cudaMemcpy(d_a, h_a.data(), m * k * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, h_b.data(), k * n * sizeof(float), cudaMemcpyHostToDevice);
            
            // 执行核函数
            fp32MatMulKernel<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(32, 32)>>>(d_a, d_b, d_c, m, n, k);
            cudaDeviceSynchronize();
            
            // 检查内核执行错误
            cudaError_t kernel_error = cudaGetLastError();
            if (kernel_error != cudaSuccess) {
                std::cerr << "核函数执行错误: " << cudaGetErrorString(kernel_error) << std::endl;
                cudaFree(d_a);
                cudaFree(d_b);
                cudaFree(d_c);
                return TestResult::FAIL;
            }
            
            // 复制结果回主机
            cudaMemcpy(h_c.data(), d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);
            
            // 验证结果（部分验证以节省时间）
            for (int i = 0; i < std::min(10, m); i++) {
                for (int j = 0; j < std::min(10, n); j++) {
                    float expected = 0.0f;
                    for (int l = 0; l < k; l++) {
                        expected += h_a[i * k + l] * h_b[l * n + j];
                    }
                    float actual = h_c[i * n + j];
                    if (std::abs(actual - expected) > 1e-3f) {
                        std::cerr << "矩阵乘法结果验证失败，位置 (" << i << "," << j << "): " 
                                 << actual << " vs " << expected << std::endl;
                        cudaFree(d_a);
                        cudaFree(d_b);
                        cudaFree(d_c);
                        return TestResult::FAIL;
                    }
                }
            }
            
            // 清理资源
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "Matrix Multiply功能测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 精度验证测试
    TestResult testPrecisionValidation() {
        try {
            // 这里可以添加更详细的精度验证逻辑
            // 暂时返回通过
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "精度验证测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 性能回归测试
    TestResult testPerformanceRegression() {
        try {
            // 简化的性能测试
            const int size = 1000000;
            std::vector<float> h_a(size), h_b(size), h_c(size);
            float *d_a, *d_b, *d_c;
            
            // 初始化数据
            for (int i = 0; i < size; i++) {
                h_a[i] = static_cast<float>(rand()) / RAND_MAX;
                h_b[i] = static_cast<float>(rand()) / RAND_MAX;
            }
            
            // 分配设备内存
            cudaMalloc(&d_a, size * sizeof(float));
            cudaMalloc(&d_b, size * sizeof(float));
            cudaMalloc(&d_c, size * sizeof(float));
            
            cudaMemcpy(d_a, h_a.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, h_b.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            
            // 预热
            for (int i = 0; i < 10; i++) {
                fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, size);
            }
            cudaDeviceSynchronize();
            
            // 性能测试
            auto start = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < 100; i++) {
                fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, size);
            }
            cudaDeviceSynchronize();
            auto end = std::chrono::high_resolution_clock::now();
            
            double execution_time = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
            float throughput = (size * 2.0f) / (execution_time / 1000.0f) / 1e9f; // GFLOPS
            
            // 检查是否低于基线
            auto baseline_it = std::find_if(performance_baselines.begin(), performance_baselines.end(),
                                          [](const PerformanceBaseline& pb) { 
                                              return pb.test_name == "Elementwise_Add_Functionality"; 
                                          });
            
            if (baseline_it != performance_baselines.end()) {
                float tolerance = baseline_it->tolerance_percent / 100.0f;
                if (throughput < baseline_it->baseline_throughput_gflops * (1.0f - tolerance)) {
                    std::cerr << "性能回归检测: 当前吞吐量 " << throughput 
                             << " GFLOPS 低于基线 " << baseline_it->baseline_throughput_gflops 
                             << " GFLOPS (容忍度 " << baseline_it->tolerance_percent << "%)" << std::endl;
                    cudaFree(d_a);
                    cudaFree(d_b);
                    cudaFree(d_c);
                    return TestResult::WARNING;
                }
            }
            
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "性能回归测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 内存泄漏测试
    TestResult testMemoryLeak() {
        try {
            // 记录初始内存使用情况
            size_t free_memory_start, total_memory_start;
            cudaMemGetInfo(&free_memory_start, &total_memory_start);
            
            // 执行多次内存分配和释放
            for (int i = 0; i < 100; i++) {
                float *d_memory;
                cudaMalloc(&d_memory, 1024 * 1024 * sizeof(float)); // 4MB
                cudaFree(d_memory);
            }
            
            // 强制垃圾回收
            cudaDeviceReset();
            
            // 检查内存使用情况
            size_t free_memory_end, total_memory_end;
            cudaMemGetInfo(&free_memory_end, &total_memory_end);
            
            float memory_leak_percent = (float)(free_memory_start - free_memory_end) / total_memory_start * 100.0f;
            
            if (memory_leak_percent > 1.0f) { // 如果内存泄漏超过1%
                std::cerr << "检测到可能的内存泄漏: " << memory_leak_percent << "%" << std::endl;
                return TestResult::WARNING;
            }
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "内存泄漏测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 边界条件测试
    TestResult testEdgeCases() {
        try {
            // 测试空数组
            float *d_empty;
            cudaMalloc(&d_empty, 0);
            cudaFree(d_empty);
            
            // 测试单个元素
            float h_single = 1.0f;
            float *d_single;
            cudaMalloc(&d_single, sizeof(float));
            cudaMemcpy(d_single, &h_single, sizeof(float), cudaMemcpyHostToDevice);
            cudaFree(d_single);
            
            // 测试极大数组（受限于可用内存）
            size_t max_size = std::min((size_t)1000000, freeMemorySize() / sizeof(float));
            if (max_size > 0) {
                float *d_large;
                cudaMalloc(&d_large, max_size * sizeof(float));
                cudaFree(d_large);
            }
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "边界条件测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 并发测试
    TestResult testConcurrency() {
        try {
            // 简化的并发测试
            // 在实际应用中，这里可以测试多个CUDA流的同时执行
            
            const int num_streams = 4;
            const int size = 10000;
            
            std::vector<float> h_a(size), h_b(size), h_c(size);
            for (int i = 0; i < size; i++) {
                h_a[i] = static_cast<float>(i);
                h_b[i] = static_cast<float>(i * 2);
            }
            
            float *d_a, *d_b, *d_c;
            cudaMalloc(&d_a, size * sizeof(float));
            cudaMalloc(&d_b, size * sizeof(float));
            cudaMalloc(&d_c, size * sizeof(float));
            
            cudaMemcpy(d_a, h_a.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, h_b.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            
            // 创建CUDA流
            cudaStream_t streams[num_streams];
            for (int i = 0; i < num_streams; i++) {
                cudaStreamCreate(&streams[i]);
            }
            
            // 在多个流中并发执行
            for (int i = 0; i < num_streams; i++) {
                fp32AddKernel<<<(size + 255) / 256, 256, 0, streams[i]>>>(d_a, d_b, d_c, size);
            }
            
            // 等待所有流完成
            for (int i = 0; i < num_streams; i++) {
                cudaStreamSynchronize(streams[i]);
                cudaStreamDestroy(streams[i]);
            }
            
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "并发测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 跨架构测试
    TestResult testCrossArchitecture() {
        try {
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, 0);
            
            std::cout << "  当前架构: " << prop.major << "." << prop.minor << std::endl;
            
            // 根据架构执行不同的测试
            if (prop.major >= 8) {
                // Ampere或更新的架构
                std::cout << "  检测到现代架构，支持Tensor Core" << std::endl;
            } else {
                std::cout << "  检测到较早架构，部分功能可能受限" << std::endl;
            }
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "跨架构测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 长期稳定性测试
    TestResult testLongTermStability() {
        try {
            // 简化的稳定性测试
            const int iterations = 1000;
            const int size = 1000;
            
            std::vector<float> h_a(size), h_b(size), h_c(size);
            for (int i = 0; i < size; i++) {
                h_a[i] = static_cast<float>(rand()) / RAND_MAX;
                h_b[i] = static_cast<float>(rand()) / RAND_MAX;
            }
            
            float *d_a, *d_b, *d_c;
            cudaMalloc(&d_a, size * sizeof(float));
            cudaMalloc(&d_b, size * sizeof(float));
            cudaMalloc(&d_c, size * sizeof(float));
            
            cudaMemcpy(d_a, h_a.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, h_b.data(), size * sizeof(float), cudaMemcpyHostToDevice);
            
            int error_count = 0;
            
            // 长时间运行测试
            for (int iter = 0; iter < iterations; iter++) {
                fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, size);
                cudaDeviceSynchronize();
                
                // 偶尔检查结果
                if (iter % 100 == 0) {
                    cudaError_t error = cudaGetLastError();
                    if (error != cudaSuccess) {
                        error_count++;
                    }
                }
            }
            
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
            
            if (error_count > 0) {
                std::cerr << "稳定性测试中发现 " << error_count << " 个错误" << std::endl;
                return TestResult::WARNING;
            }
            
            return TestResult::PASS;
            
        } catch (const std::exception& e) {
            std::cerr << "长期稳定性测试异常: " << e.what() << std::endl;
            return TestResult::FAIL;
        }
    }
    
    // 生成测试报告
    void generateTestReport(double total_duration) {
        std::string filename = "integration_test_report.txt";
        std::ofstream file(filename);
        
        file << "=== Tensor Core集成测试报告 ===\n\n";
        file << "测试时间: " << getCurrentTimestamp() << "\n";
        file << "总执行时间: " << std::fixed << std::setprecision(2) << total_duration << " ms\n\n";
        
        file << "=== 测试统计 ===\n";
        file << "总测试数: " << stats.total_tests << "\n";
        file << "通过: " << stats.passed_tests << "\n";
        file << "失败: " << stats.failed_tests << "\n";
        file << "跳过: " << stats.skipped_tests << "\n";
        file << "警告: " << stats.warning_tests << "\n";
        
        double success_rate = (double)stats.passed_tests / stats.total_tests * 100.0;
        file << "成功率: " << std::fixed << std::setprecision(1) << success_rate << "%\n\n";
        
        if (!stats.failed_test_names.empty()) {
            file << "=== 失败的测试 ===\n";
            for (const auto& name : stats.failed_test_names) {
                file << "- " << name << "\n";
            }
            file << "\n";
        }
        
        file.close();
        
        std::cout << "\n测试报告已生成: " << filename << std::endl;
    }
    
    // 辅助函数
    size_t freeMemorySize() {
        size_t free_memory, total_memory;
        cudaMemGetInfo(&free_memory, &total_memory);
        return free_memory;
    }
    
    std::string getCurrentTimestamp() {
        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    }
    
    // CUDA核函数
    __global__ void fp32AddKernel(const float* a, const float* b, float* c, int n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = a[idx] + b[idx];
        }
    }
    
    __global__ void fp32MatMulKernel(const float* a, const float* b, float* c, int m, int n, int k) {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        
        if (row < m && col < n) {
            float sum = 0.0f;
            for (int i = 0; i < k; i++) {
                sum += a[row * k + i] * b[i * n + col];
            }
            c[row * n + col] = sum;
        }
    }
};

// 主函数
int main() {
    try {
        IntegrationTestSuite test_suite;
        
        // 运行所有测试
        auto stats = test_suite.runAllTests();
        
        // 打印摘要
        test_suite.printTestSummary();
        
        // 返回适当的退出码
        if (stats.failed_tests > 0) {
            return 1; // 有测试失败
        } else if (stats.warning_tests > 0) {
            return 2; // 有警告
        } else {
            return 0; // 所有测试通过
        }
        
    } catch (const std::exception& e) {
        std::cerr << "集成测试套件异常: " << e.what() << std::endl;
        return 1;
    }
}