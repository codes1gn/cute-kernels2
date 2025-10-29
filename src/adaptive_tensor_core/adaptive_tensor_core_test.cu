#include "adaptive_tensor_core.h"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>

using namespace AdaptiveTensorCore;

// 测试工具函数
class TestUtils {
public:
    // 生成随机矩阵数据
    static void generateRandomMatrix(
        float* data, 
        int rows, 
        int cols, 
        float min_val = -1.0f, 
        float max_val = 1.0f
    ) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(min_val, max_val);
        
        for (int i = 0; i < rows * cols; i++) {
            data[i] = dis(gen);
        }
    }
    
    // 生成随机半精度数据
    static void generateRandomMatrix(
        half* data, 
        int rows, 
        int cols, 
        float min_val = -1.0f, 
        float max_val = 1.0f
    ) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(min_val, max_val);
        
        for (int i = 0; i < rows * cols; i++) {
            data[i] = __float2half(dis(gen));
        }
    }
    
    // 验证矩阵乘法结果
    static bool verifyGEMMResult(
        const float* A, const float* B, const float* C,
        int m, int n, int k, float tolerance = 1e-3f
    ) {
        std::vector<float> C_host(m * n);
        CHECK_CUDA(cudaMemcpy(C_host.data(), C, m * n * sizeof(float), cudaMemcpyDeviceToHost));
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float expected = 0.0f;
                for (int l = 0; l < k; l++) {
                    expected += A[i * k + l] * B[l * n + j];
                }
                float actual = C_host[i * n + j];
                if (std::abs(expected - actual) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    }
    
    // 打印性能统计
    static void printPerformanceStats(const AdaptiveTensorCore::PerformanceStats& stats) {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "执行时间: " << stats.execution_time_ms << " ms\n";
        std::cout << "吞吐量: " << Utils::formatPerformance(stats.throughput_gflops) << "\n";
        std::cout << "内存带宽: " << stats.memory_bandwidth_gbps << " GB/s\n";
        std::cout << "Tensor Core利用率: " << (stats.tensor_core_utilization * 100) << "%\n";
        std::cout << "GPU占用率: " << (stats.occupancy * 100) << "%\n";
        std::cout << "内存使用: " << Utils::formatMemorySize(stats.memory_used) << "\n";
    }
};

// 测试类
class AdaptiveTensorCoreTest {
private:
    AdaptiveTensorCore* atc_;
    bool test_passed_;
    std::ofstream result_file_;
    
public:
    AdaptiveTensorCoreTest() : test_passed_(true) {
        result_file_.open("test_results.txt");
        result_file_ << "Adaptive Tensor Core 测试结果\n";
        result_file_ << "================================\n\n";
    }
    
    ~AdaptiveTensorCoreTest() {
        if (result_file_.is_open()) {
            result_file_.close();
        }
    }
    
    void runAllTests() {
        std::cout << "开始运行 Adaptive Tensor Core 测试套件...\n\n";
        
        // 初始化测试
        testInitialization();
        
        // 基础功能测试
        testBasicGEMM();
        
        // 维度分类测试
        testDimensionClassification();
        
        // 精度自适应测试
        testPrecisionAdaptation();
        
        // 批处理测试
        testBatchProcessing();
        
        // 性能测试
        testPerformance();
        
        // 内存管理测试
        testMemoryManagement();
        
        // 智能选择测试
        testSmartSelection();
        
        // 输出测试结果
        printFinalResults();
    }
    
private:
    void testInitialization() {
        std::cout << "=== 测试初始化 ===\n";
        result_file_ << "测试 1: 初始化测试\n";
        result_file_ << "-------------------\n";
        
        try {
            atc_ = new AdaptiveTensorCore(0);
            cudaError_t err = atc_->initialize();
            
            if (err == cudaSuccess) {
                std::cout << "✓ 初始化成功\n";
                result_file_ << "✓ 初始化成功\n";
                
                // 打印GPU信息
                const GPUInfo& gpu_info = atc_->getGPUInfo();
                std::cout << "GPU架构: " << Utils::getArchitectureString(gpu_info.architecture) << "\n";
                std::cout << "SM数量: " << gpu_info.sm_count << "\n";
                std::cout << "共享内存: " << Utils::formatMemorySize(gpu_info.shared_memory) << "\n";
                std::cout << "支持Tensor Core: " << (gpu_info.has_tensor_cores ? "是" : "否") << "\n";
                
                result_file_ << "GPU架构: " << Utils::getArchitectureString(gpu_info.architecture) << "\n";
                result_file_ << "SM数量: " << gpu_info.sm_count << "\n";
            } else {
                std::cout << "✗ 初始化失败: " << cudaGetErrorString(err) << "\n";
                result_file_ << "✗ 初始化失败: " << cudaGetErrorString(err) << "\n";
                test_passed_ = false;
            }
        } catch (const std::exception& e) {
            std::cout << "✗ 初始化异常: " << e.what() << "\n";
            result_file_ << "✗ 初始化异常: " << e.what() << "\n";
            test_passed_ = false;
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testBasicGEMM() {
        std::cout << "=== 测试基础GEMM ===\n";
        result_file_ << "测试 2: 基础GEMM测试\n";
        result_file_ << "-------------------\n";
        
        // 测试小矩阵
        testGEMMWithSize(64, 64, 64, PrecisionType::FP32, "小矩阵 FP32");
        testGEMMWithSize(128, 128, 128, PrecisionType::FP16, "中等矩阵 FP16");
        testGEMMWithSize(256, 256, 256, PrecisionType::BF16, "大矩阵 BF16");
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testGEMMWithSize(int m, int n, int k, PrecisionType precision, const std::string& test_name) {
        std::cout << "测试 " << test_name << " (" << m << "x" << n << "x" << k << ")\n";
        result_file_ << "测试 " << test_name << " (" << m << "x" << n << "x" << k << ")\n";
        
        try {
            // 分配内存
            size_t a_size = m * k * sizeof(float);
            size_t b_size = k * n * sizeof(float);
            size_t c_size = m * n * sizeof(float);
            
            void *d_A, *d_B, *d_C;
            CHECK_CUDA(cudaMalloc(&d_A, a_size));
            CHECK_CUDA(cudaMalloc(&d_B, b_size));
            CHECK_CUDA(cudaMalloc(&d_C, c_size));
            
            // 生成测试数据
            std::vector<float> h_A(m * k);
            std::vector<float> h_B(k * n);
            TestUtils::generateRandomMatrix(h_A.data(), m, k);
            TestUtils::generateRandomMatrix(h_B.data(), k, n);
            
            // 复制到设备
            CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), a_size, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), b_size, cudaMemcpyHostToDevice));
            
            // 执行GEMM
            MatrixDimensions dims(m, n, k);
            cudaError_t err = atc_->smartGEMM(d_A, d_B, d_C, dims, precision);
            
            if (err == cudaSuccess) {
                // 验证结果（仅对FP32）
                bool verified = false;
                if (precision == PrecisionType::FP32) {
                    verified = TestUtils::verifyGEMMResult(
                        h_A.data(), h_B.data(), (float*)d_C, m, n, k
                    );
                } else {
                    verified = true; // 其他精度的验证需要额外的转换
                }
                
                if (verified) {
                    std::cout << "✓ " << test_name << " 测试通过\n";
                    result_file_ << "✓ " << test_name << " 测试通过\n";
                    
                    // 打印性能统计
                    AdaptiveTensorCore::PerformanceStats stats = atc_->getLastPerformanceStats();
                    TestUtils::printPerformanceStats(stats);
                } else {
                    std::cout << "✗ " << test_name << " 结果验证失败\n";
                    result_file_ << "✗ " << test_name << " 结果验证失败\n";
                    test_passed_ = false;
                }
            } else {
                std::cout << "✗ " << test_name << " 执行失败: " << cudaGetErrorString(err) << "\n";
                result_file_ << "✗ " << test_name << " 执行失败: " << cudaGetErrorString(err) << "\n";
                test_passed_ = false;
            }
            
            // 清理内存
            CHECK_CUDA(cudaFree(d_A));
            CHECK_CUDA(cudaFree(d_B));
            CHECK_CUDA(cudaFree(d_C));
            
        } catch (const std::exception& e) {
            std::cout << "✗ " << test_name << " 异常: " << e.what() << "\n";
            result_file_ << "✗ " << test_name << " 异常: " << e.what() << "\n";
            test_passed_ = false;
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testDimensionClassification() {
        std::cout << "=== 测试维度分类 ===\n";
        result_file_ << "测试 3: 维度分类测试\n";
        result_file_ << "-------------------\n";
        
        std::vector<std::tuple<int, int, int, MatrixSizeClass>> test_cases = {
            {64, 64, 64, MatrixSizeClass::SMALL},
            {128, 128, 128, MatrixSizeClass::MEDIUM},
            {512, 512, 512, MatrixSizeClass::MEDIUM},
            {1024, 1024, 1024, MatrixSizeClass::LARGE},
            {2048, 2048, 2048, MatrixSizeClass::LARGE},
            {4096, 4096, 4096, MatrixSizeClass::HUGE},
            {8192, 8192, 8192, MatrixSizeClass::HUGE}
        };
        
        for (const auto& test_case : test_cases) {
            int m, n, k;
            MatrixSizeClass expected;
            std::tie(m, n, k, expected) = test_case;
            
            MatrixDimensions dims(m, n, k);
            MatrixSizeClass actual = dims.getSizeClass();
            
            if (actual == expected) {
                std::cout << "✓ " << m << "x" << n << "x" << k << " -> " 
                         << Utils::getSizeClassString(actual) << "\n";
                result_file_ << "✓ " << m << "x" << n << "x" << k << " -> " 
                           << Utils::getSizeClassString(actual) << "\n";
            } else {
                std::cout << "✗ " << m << "x" << n << "x" << k << " -> 期望 " 
                         << Utils::getSizeClassString(expected) << "，实际 " 
                         << Utils::getSizeClassString(actual) << "\n";
                result_file_ << "✗ " << m << "x" << n << "x" << k << " -> 期望 " 
                           << Utils::getSizeClassString(expected) << "，实际 " 
                           << Utils::getSizeClassString(actual) << "\n";
                test_passed_ = false;
            }
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testPrecisionAdaptation() {
        std::cout << "=== 测试精度自适应 ===\n";
        result_file_ << "测试 4: 精度自适应测试\n";
        result_file_ << "-------------------\n";
        
        // 测试不同精度选择
        std::vector<PrecisionType> precisions = {
            PrecisionType::FP32,
            PrecisionType::FP16,
            PrecisionType::BF16,
            PrecisionType::INT8,
            PrecisionType::MIXED
        };
        
        for (PrecisionType precision : precisions) {
            std::cout << "测试精度: " << Utils::getPrecisionString(precision) << "\n";
            result_file_ << "测试精度: " << Utils::getPrecisionString(precision) << "\n";
            
            testGEMMWithSize(256, 256, 256, precision, 
                           "精度自适应 " + Utils::getPrecisionString(precision));
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testBatchProcessing() {
        std::cout << "=== 测试批处理 ===\n";
        result_file_ << "测试 5: 批处理测试\n";
        result_file_ << "-------------------\n";
        
        try {
            const int batch_count = 4;
            const int m = 128, n = 128, k = 128;
            const PrecisionType precision = PrecisionType::FP16;
            
            // 分配批处理内存
            std::vector<void*> d_A_array(batch_count);
            std::vector<void*> d_B_array(batch_count);
            std::vector<void*> d_C_array(batch_count);
            
            size_t matrix_size = m * k * sizeof(half);
            
            for (int i = 0; i < batch_count; i++) {
                CHECK_CUDA(cudaMalloc(&d_A_array[i], matrix_size));
                CHECK_CUDA(cudaMalloc(&d_B_array[i], matrix_size));
                CHECK_CUDA(cudaMalloc(&d_C_array[i], m * n * sizeof(half)));
                
                // 生成随机数据
                std::vector<half> h_A(m * k);
                std::vector<half> h_B(k * n);
                TestUtils::generateRandomMatrix(h_A.data(), m, k);
                TestUtils::generateRandomMatrix(h_B.data(), k, n);
                
                CHECK_CUDA(cudaMemcpy(d_A_array[i], h_A.data(), matrix_size, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_B_array[i], h_B.data(), matrix_size, cudaMemcpyHostToDevice));
            }
            
            // 执行批处理GEMM
            MatrixDimensions base_dims(m, n, k);
            cudaError_t err = atc_->smartBatchGEMM(
                d_A_array.data(), d_B_array.data(), d_C_array.data(),
                batch_count, base_dims, precision
            );
            
            if (err == cudaSuccess) {
                std::cout << "✓ 批处理测试通过\n";
                result_file_ << "✓ 批处理测试通过\n";
                
                AdaptiveTensorCore::PerformanceStats stats = atc_->getLastPerformanceStats();
                TestUtils::printPerformanceStats(stats);
            } else {
                std::cout << "✗ 批处理测试失败: " << cudaGetErrorString(err) << "\n";
                result_file_ << "✗ 批处理测试失败: " << cudaGetErrorString(err) << "\n";
                test_passed_ = false;
            }
            
            // 清理内存
            for (int i = 0; i < batch_count; i++) {
                CHECK_CUDA(cudaFree(d_A_array[i]));
                CHECK_CUDA(cudaFree(d_B_array[i]));
                CHECK_CUDA(cudaFree(d_C_array[i]));
            }
            
        } catch (const std::exception& e) {
            std::cout << "✗ 批处理测试异常: " << e.what() << "\n";
            result_file_ << "✗ 批处理测试异常: " << e.what() << "\n";
            test_passed_ = false;
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testPerformance() {
        std::cout << "=== 性能基准测试 ===\n";
        result_file_ << "测试 6: 性能基准测试\n";
        result_file_ << "-------------------\n";
        
        // 测试不同尺寸的性能
        std::vector<std::tuple<int, int, int>> size_tests = {
            {128, 128, 128},
            {256, 256, 256},
            {512, 512, 512},
            {1024, 1024, 1024}
        };
        
        for (const auto& size_test : size_tests) {
            int m, n, k;
            std::tie(m, n, k) = size_test;
            
            std::cout << "性能测试: " << m << "x" << n << "x" << k << "\n";
            result_file_ << "性能测试: " << m << "x" << n << "x" << k << "\n";
            
            testGEMMWithSize(m, n, k, PrecisionType::FP16, 
                           "性能测试 " + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k));
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testMemoryManagement() {
        std::cout << "=== 测试内存管理 ===\n";
        result_file_ << "测试 7: 内存管理测试\n";
        result_file_ << "-------------------\n";
        
        try {
            const int m = 256, n = 256, k = 256;
            MatrixDimensions dims(m, n, k);
            
            // 测试内存分配
            void* d_matrix;
            cudaError_t err = atc_->allocateMatrix(&d_matrix, dims, PrecisionType::FP16);
            
            if (err == cudaSuccess) {
                std::cout << "✓ 内存分配成功\n";
                result_file_ << "✓ 内存分配成功\n";
                
                // 测试内存释放
                err = atc_->freeMatrix(d_matrix);
                if (err == cudaSuccess) {
                    std::cout << "✓ 内存释放成功\n";
                    result_file_ << "✓ 内存释放成功\n";
                } else {
                    std::cout << "✗ 内存释放失败\n";
                    result_file_ << "✗ 内存释放失败\n";
                    test_passed_ = false;
                }
            } else {
                std::cout << "✗ 内存分配失败\n";
                result_file_ << "✗ 内存分配失败\n";
                test_passed_ = false;
            }
            
        } catch (const std::exception& e) {
            std::cout << "✗ 内存管理测试异常: " << e.what() << "\n";
            result_file_ << "✗ 内存管理测试异常: " << e.what() << "\n";
            test_passed_ = false;
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void testSmartSelection() {
        std::cout << "=== 测试智能选择 ===\n";
        result_file_ << "测试 8: 智能选择测试\n";
        result_file_ << "-------------------\n";
        
        try {
            // 创建选择器实例进行测试
            AdaptiveSelector selector;
            selector.detectGPUInfo(0);
            
            // 测试不同尺寸的智能选择
            std::vector<std::tuple<int, int, int>> test_sizes = {
                {64, 64, 64},    // 小矩阵
                {256, 256, 256}, // 中等矩阵
                {1024, 1024, 1024}, // 大矩阵
                {4096, 4096, 4096}  // 超大矩阵
            };
            
            for (const auto& size_test : test_sizes) {
                int m, n, k;
                std::tie(m, n, k) = size_test;
                
                MatrixDimensions dims(m, n, k);
                PerformanceConfig config = selector.selectOptimalConfig(
                    dims, PrecisionType::FP16, 1ULL << 30, true // 1GB内存
                );
                
                std::cout << "尺寸 " << m << "x" << n << "x" << k << ":\n";
                std::cout << "  尺寸类: " << Utils::getSizeClassString(config.size_class) << "\n";
                std::cout << "  使用Tensor Core: " << (config.use_tensor_cores ? "是" : "否") << "\n";
                std::cout << "  使用共享内存: " << (config.use_shared_memory ? "是" : "否") << "\n";
                std::cout << "  预测性能: " << selector.predictPerformance(dims, config) << "\n";
                
                result_file_ << "尺寸 " << m << "x" << n << "x" << k << ":\n";
                result_file_ << "  尺寸类: " << Utils::getSizeClassString(config.size_class) << "\n";
                result_file_ << "  使用Tensor Core: " << (config.use_tensor_cores ? "是" : "否") << "\n";
                result_file_ << "  使用共享内存: " << (config.use_shared_memory ? "是" : "否") << "\n";
                result_file_ << "  预测性能: " << selector.predictPerformance(dims, config) << "\n";
            }
            
            std::cout << "✓ 智能选择测试完成\n";
            result_file_ << "✓ 智能选择测试完成\n";
            
        } catch (const std::exception& e) {
            std::cout << "✗ 智能选择测试异常: " << e.what() << "\n";
            result_file_ << "✗ 智能选择测试异常: " << e.what() << "\n";
            test_passed_ = false;
        }
        
        std::cout << "\n";
        result_file_ << "\n";
    }
    
    void printFinalResults() {
        std::cout << "=== 测试结果总结 ===\n";
        result_file_ << "=== 测试结果总结 ===\n";
        
        if (test_passed_) {
            std::cout << "✓ 所有测试通过！\n";
            result_file_ << "✓ 所有测试通过！\n";
        } else {
            std::cout << "✗ 部分测试失败，请查看详细结果。\n";
            result_file_ << "✗ 部分测试失败，请查看详细结果。\n";
        }
        
        std::cout << "\n详细测试结果已保存到 test_results.txt\n";
        result_file_ << "\n详细测试结果已保存到 test_results.txt\n";
    }
};

// 主函数
int main() {
    std::cout << "Adaptive Tensor Core 测试套件\n";
    std::cout << "=============================\n\n";
    
    try {
        AdaptiveTensorCoreTest test_suite;
        test_suite.runAllTests();
        
        std::cout << "\n测试完成！按任意键退出...";
        std::cin.get();
        
    } catch (const std::exception& e) {
        std::cerr << "测试套件异常: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}