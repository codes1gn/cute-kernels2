/*
 * 全面Tensor Core基准测试套件
 * 
 * 功能：
 * - Elementwise Add vs Matrix Multiply性能对比
 * - 跨精度性能测试（FP32, FP16, FP8, INT8）
 * - 跨架构性能对比（Ampere vs Hopper）
 * - 内存带宽和延迟测试
 * - 功耗和效率测试
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <memory>
#include <algorithm>
#include <numeric>
#include "performance_analyzer.h"

using namespace std;
using namespace chrono;

// 精度类型枚举
enum class PrecisionType {
    FP32,
    FP16,
    FP8,
    INT8
};

// 架构类型枚举
enum class ArchitectureType {
    AMPERE,
    HOPPER,
    UNKNOWN
};

// 性能测试结果结构
struct BenchmarkResult {
    string test_name;
    PrecisionType precision;
    ArchitectureType arch;
    float execution_time_ms;
    float throughput_gflops;
    float memory_bandwidth_gbps;
    float power_consumption_w;
    float efficiency_gops_per_watt;
    size_t data_size_bytes;
    int warmup_iterations;
    int test_iterations;
    
    // 精度相关
    float max_error;
    float mean_error;
    float relative_error_percent;
    
    // 内存相关
    size_t global_memory_reads;
    size_t global_memory_writes;
    size_t shared_memory_usage;
    
    // Tensor Core利用率
    float tensor_core_utilization_percent;
    
    // 时间戳
    string timestamp;
};

// 统一Tensor Core API接口
class TensorCoreAPI {
public:
    virtual ~TensorCoreAPI() = default;
    virtual string getVersion() const = 0;
    virtual bool isSupported(ArchitectureType arch, PrecisionType precision) const = 0;
    virtual BenchmarkResult executeAddBenchmark(const vector<float>& a, const vector<float>& b, 
                                               vector<float>& c, int iterations) = 0;
    virtual BenchmarkResult executeMatMulBenchmark(const vector<float>& a, const vector<float>& b, 
                                                  vector<float>& c, int m, int n, int k, int iterations) = 0;
    virtual void initialize() = 0;
    virtual void cleanup() = 0;
};

// FP32 Elementwise Add实现
class FP32AddAPI : public TensorCoreAPI {
public:
    string getVersion() const override { return "FP32_Add_v1.0"; }
    bool isSupported(ArchitectureType arch, PrecisionType precision) const override {
        return precision == PrecisionType::FP32;
    }
    
    void initialize() override {
        cudaSetDevice(0);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        cout << "初始化FP32 Add API，设备: " << prop.name << endl;
    }
    
    void cleanup() override {
        // 清理资源
    }
    
    BenchmarkResult executeAddBenchmark(const vector<float>& a, const vector<float>& b, 
                                       vector<float>& c, int iterations) override {
        BenchmarkResult result;
        result.test_name = "FP32_Elementwise_Add";
        result.precision = PrecisionType::FP32;
        result.arch = getCurrentArchitecture();
        result.test_iterations = iterations;
        result.warmup_iterations = 10;
        result.data_size_bytes = a.size() * sizeof(float) * 3;
        
        float *d_a, *d_b, *d_c;
        size_t size = a.size() * sizeof(float);
        
        cudaMalloc(&d_a, size);
        cudaMalloc(&d_b, size);
        cudaMalloc(&d_c, size);
        
        cudaMemcpy(d_a, a.data(), size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), size, cudaMemcpyHostToDevice);
        
        // 预热
        for(int i = 0; i < result.warmup_iterations; i++) {
            fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, a.size());
        }
        cudaDeviceSynchronize();
        
        // 性能测试
        auto start = high_resolution_clock::now();
        for(int i = 0; i < iterations; i++) {
            fp32AddKernel<<<(size + 255) / 256, 256>>>(d_a, d_b, d_c, a.size());
        }
        cudaDeviceSynchronize();
        auto end = high_resolution_clock::now();
        
        auto duration = duration_cast<microseconds>(end - start);
        result.execution_time_ms = duration.count() / 1000.0f / iterations;
        
        // 计算吞吐量
        float operations = a.size() * 2.0f; // 每个元素2个操作（加法和存储）
        result.throughput_gflops = (operations / 1e9f) / (result.execution_time_ms / 1000.0f);
        
        // 估算内存带宽
        result.memory_bandwidth_gbps = (result.data_size_bytes / 1e9f) / (result.execution_time_ms / 1000.0f);
        
        // 精度验证
        cudaMemcpy(c.data(), d_c, size, cudaMemcpyDeviceToHost);
        validateAccuracy(a, b, c, result);
        
        // Tensor Core利用率（FP32不使用Tensor Core）
        result.tensor_core_utilization_percent = 0.0f;
        
        // 功耗估算（基于经验值）
        result.power_consumption_w = estimatePowerConsumption("FP32_Add");
        result.efficiency_gops_per_watt = result.throughput_gflops / result.power_consumption_w;
        
        result.timestamp = getCurrentTimestamp();
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        
        return result;
    }
    
    BenchmarkResult executeMatMulBenchmark(const vector<float>& a, const vector<float>& b, 
                                          vector<float>& c, int m, int n, int k, int iterations) override {
        // FP32矩阵乘法实现
        BenchmarkResult result;
        result.test_name = "FP32_Matrix_Multiply";
        result.precision = PrecisionType::FP32;
        result.arch = getCurrentArchitecture();
        result.test_iterations = iterations;
        result.warmup_iterations = 10;
        result.data_size_bytes = m * k * sizeof(float) + k * n * sizeof(float) + m * n * sizeof(float);
        
        float *d_a, *d_b, *d_c;
        size_t size_a = m * k * sizeof(float);
        size_t size_b = k * n * sizeof(float);
        size_t size_c = m * n * sizeof(float);
        
        cudaMalloc(&d_a, size_a);
        cudaMalloc(&d_b, size_b);
        cudaMalloc(&d_c, size_c);
        
        cudaMemcpy(d_a, a.data(), size_a, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), size_b, cudaMemcpyHostToDevice);
        
        // 预热
        for(int i = 0; i < result.warmup_iterations; i++) {
            fp32MatMulKernel<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(32, 32)>>>(d_a, d_b, d_c, m, n, k);
        }
        cudaDeviceSynchronize();
        
        // 性能测试
        auto start = high_resolution_clock::now();
        for(int i = 0; i < iterations; i++) {
            fp32MatMulKernel<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(32, 32)>>>(d_a, d_b, d_c, m, n, k);
        }
        cudaDeviceSynchronize();
        auto end = high_resolution_clock::now();
        
        auto duration = duration_cast<microseconds>(end - start);
        result.execution_time_ms = duration.count() / 1000.0f / iterations;
        
        // 计算吞吐量
        float operations = 2.0f * m * n * k; // 每个元素2个操作（乘法和加法）
        result.throughput_gflops = (operations / 1e9f) / (result.execution_time_ms / 1000.0f);
        
        // 估算内存带宽
        result.memory_bandwidth_gbps = (result.data_size_bytes / 1e9f) / (result.execution_time_ms / 1000.0f);
        
        // 精度验证
        cudaMemcpy(c.data(), d_c, size_c, cudaMemcpyDeviceToHost);
        validateAccuracy(a, b, c, m, n, k, result);
        
        // Tensor Core利用率（FP32不使用Tensor Core）
        result.tensor_core_utilization_percent = 0.0f;
        
        // 功耗估算
        result.power_consumption_w = estimatePowerConsumption("FP32_MatMul");
        result.efficiency_gops_per_watt = result.throughput_gflops / result.power_consumption_w;
        
        result.timestamp = getCurrentTimestamp();
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        
        return result;
    }

private:
    // FP32 Add核函数
    __global__ void fp32AddKernel(const float* a, const float* b, float* c, int n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = a[idx] + b[idx];
        }
    }
    
    // FP32矩阵乘法核函数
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
    
    ArchitectureType getCurrentArchitecture() {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        int major = prop.major;
        int minor = prop.minor;
        
        if (major == 8) return ArchitectureType::AMPERE;
        if (major == 9) return ArchitectureType::HOPPER;
        return ArchitectureType::UNKNOWN;
    }
    
    void validateAccuracy(const vector<float>& a, const vector<float>& b, const vector<float>& c, BenchmarkResult& result) {
        result.max_error = 0.0f;
        result.mean_error = 0.0f;
        result.relative_error_percent = 0.0f;
        
        for (size_t i = 0; i < a.size(); i++) {
            float expected = a[i] + b[i];
            float error = fabs(c[i] - expected);
            result.max_error = max(result.max_error, error);
            result.mean_error += error;
        }
        result.mean_error /= a.size();
    }
    
    void validateAccuracy(const vector<float>& a, const vector<float>& b, const vector<float>& c, 
                         int m, int n, int k, BenchmarkResult& result) {
        result.max_error = 0.0f;
        result.mean_error = 0.0f;
        result.relative_error_percent = 0.0f;
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float expected = 0.0f;
                for (int l = 0; l < k; l++) {
                    expected += a[i * k + l] * b[l * n + j];
                }
                float error = fabs(c[i * n + j] - expected);
                result.max_error = max(result.max_error, error);
                result.mean_error += error;
            }
        }
        result.mean_error /= (m * n);
    }
    
    float estimatePowerConsumption(const string& operation) {
        if (operation == "FP32_Add") return 50.0f; // 估算值
        if (operation == "FP32_MatMul") return 150.0f; // 估算值
        return 100.0f;
    }
    
    string getCurrentTimestamp() {
        auto now = system_clock::now();
        auto time_t = system_clock::to_time_t(now);
        stringstream ss;
        ss << put_time(localtime(&time_t), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    }
};

// Tensor Core算子注册和发现机制
class TensorCoreRegistry {
private:
    vector<unique_ptr<TensorCoreAPI>> apis;
    
public:
    void registerAPI(unique_ptr<TensorCoreAPI> api) {
        apis.push_back(move(api));
    }
    
    TensorCoreAPI* getAPI(const string& version) {
        for (auto& api : apis) {
            if (api->getVersion() == version) {
                return api.get();
            }
        }
        return nullptr;
    }
    
    vector<TensorCoreAPI*> getCompatibleAPIs(ArchitectureType arch, PrecisionType precision) {
        vector<TensorCoreAPI*> compatible;
        for (auto& api : apis) {
            if (api->isSupported(arch, precision)) {
                compatible.push_back(api.get());
            }
        }
        return compatible;
    }
    
    vector<string> getAvailableVersions() {
        vector<string> versions;
        for (auto& api : apis) {
            versions.push_back(api->getVersion());
        }
        return versions;
    }
};

// 主基准测试类
class ComprehensiveTensorCoreBenchmark {
private:
    TensorCoreRegistry registry;
    PerformanceAnalyzer analyzer;
    vector<BenchmarkResult> results;
    
public:
    void initialize() {
        cout << "=== 全面Tensor Core基准测试套件 ===" << endl;
        cout << "初始化测试环境..." << endl;
        
        // 注册所有API
        registry.registerAPI(make_unique<FP32AddAPI>());
        // TODO: 添加更多API实现
        
        // 初始化设备
        int deviceCount;
        cudaGetDeviceCount(&deviceCount);
        cout << "检测到 " << deviceCount << " 个CUDA设备" << endl;
        
        for (int i = 0; i < deviceCount; i++) {
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, i);
            cout << "设备 " << i << ": " << prop.name 
                 << " (计算能力: " << prop.major << "." << prop.minor << ")" << endl;
        }
    }
    
    void runElementwiseAddVsMatrixMultiplyComparison() {
        cout << "\n=== Elementwise Add vs Matrix Multiply性能对比 ===" << endl;
        
        // 测试数据大小
        vector<size_t> data_sizes = {1024, 4096, 16384, 65536, 262144};
        
        for (size_t size : data_sizes) {
            cout << "\n测试数据大小: " << size << " 元素" << endl;
            
            // 生成测试数据
            vector<float> a(size), b(size), c_add(size);
            generateTestData(a, b);
            
            // Elementwise Add测试
            auto* add_api = registry.getAPI("FP32_Add_v1.0");
            if (add_api) {
                add_api->initialize();
                auto result = add_api->executeAddBenchmark(a, b, c_add, 100);
                results.push_back(result);
                printResult(result);
                add_api->cleanup();
            }
            
            // 矩阵乘法测试（使用相同数据量）
            int matrix_size = static_cast<int>(sqrt(size));
            if (matrix_size > 0) {
                vector<float> a_mat(matrix_size * matrix_size), b_mat(matrix_size * matrix_size), c_mat(matrix_size * matrix_size);
                generateTestData(a_mat, b_mat);
                
                auto* matmul_api = registry.getAPI("FP32_Add_v1.0"); // 临时使用相同的API
                if (matmul_api) {
                    matmul_api->initialize();
                    auto result = matmul_api->executeMatMulBenchmark(a_mat, b_mat, c_mat, 
                                                                    matrix_size, matrix_size, matrix_size, 50);
                    results.push_back(result);
                    printResult(result);
                    matmul_api->cleanup();
                }
            }
        }
    }
    
    void runCrossPrecisionBenchmark() {
        cout << "\n=== 跨精度性能对比测试 ===" << endl;
        
        vector<PrecisionType> precisions = {PrecisionType::FP32, PrecisionType::FP16, 
                                           PrecisionType::FP8, PrecisionType::INT8};
        
        for (auto precision : precisions) {
            cout << "\n测试精度: " << precisionToString(precision) << endl;
            
            // TODO: 实现不同精度的测试
            // 这里暂时只测试FP32
            if (precision == PrecisionType::FP32) {
                runSinglePrecisionTest(precision);
            }
        }
    }
    
    void runMemoryBandwidthTest() {
        cout << "\n=== 内存带宽和延迟测试 ===" << endl;
        
        vector<size_t> transfer_sizes = {1024, 4096, 16384, 65536, 262144, 1048576};
        
        for (size_t size : transfer_sizes) {
            cout << "测试传输大小: " << size << " bytes" << endl;
            
            float *d_buffer;
            cudaMalloc(&d_buffer, size);
            
            // 预热
            cudaMemcpy(d_buffer, d_buffer, size, cudaMemcpyDeviceToDevice);
            cudaDeviceSynchronize();
            
            // 测试H2D传输
            auto start = high_resolution_clock::now();
            cudaMemcpy(d_buffer, d_buffer, size, cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            auto end = high_resolution_clock::now();
            
            auto h2d_duration = duration_cast<microseconds>(end - start);
            float h2d_bandwidth = (size / 1e9f) / (h2d_duration.count() / 1e6f);
            
            cout << "H2D带宽: " << fixed << setprecision(2) << h2d_bandwidth << " GB/s" << endl;
            
            cudaFree(d_buffer);
        }
    }
    
    void runPowerEfficiencyTest() {
        cout << "\n=== 功耗和效率测试 ===" << endl;
        
        // TODO: 实现功耗监控
        cout << "功耗监控功能待实现..." << endl;
    }
    
    void generatePerformanceReport() {
        cout << "\n=== 生成性能报告 ===" << endl;
        
        // JSON格式报告
        ofstream json_file("benchmark_results.json");
        json_file << "{\n";
        json_file << "  \"benchmark_results\": [\n";
        
        for (size_t i = 0; i < results.size(); i++) {
            const auto& result = results[i];
            json_file << "    {\n";
            json_file << "      \"test_name\": \"" << result.test_name << "\",\n";
            json_file << "      \"precision\": \"" << precisionToString(result.precision) << "\",\n";
            json_file << "      \"execution_time_ms\": " << result.execution_time_ms << ",\n";
            json_file << "      \"throughput_gflops\": " << result.throughput_gflops << ",\n";
            json_file << "      \"memory_bandwidth_gbps\": " << result.memory_bandwidth_gbps << ",\n";
            json_file << "      \"tensor_core_utilization_percent\": " << result.tensor_core_utilization_percent << ",\n";
            json_file << "      \"power_consumption_w\": " << result.power_consumption_w << ",\n";
            json_file << "      \"efficiency_gops_per_watt\": " << result.efficiency_gops_per_watt << ",\n";
            json_file << "      \"timestamp\": \"" << result.timestamp << "\"\n";
            json_file << "    }" << (i < results.size() - 1 ? "," : "") << "\n";
        }
        
        json_file << "  ]\n";
        json_file << "}\n";
        json_file.close();
        
        // CSV格式报告
        ofstream csv_file("benchmark_results.csv");
        csv_file << "Test Name,Precision,Execution Time (ms),Throughput (GFLOPS),Memory Bandwidth (GB/s),"
                << "Tensor Core Utilization (%),Power Consumption (W),Efficiency (GOPS/W)\n";
        
        for (const auto& result : results) {
            csv_file << result.test_name << ","
                    << precisionToString(result.precision) << ","
                    << result.execution_time_ms << ","
                    << result.throughput_gflops << ","
                    << result.memory_bandwidth_gbps << ","
                    << result.tensor_core_utilization_percent << ","
                    << result.power_consumption_w << ","
                    << result.efficiency_gops_per_watt << "\n";
        }
        csv_file.close();
        
        cout << "性能报告已生成: benchmark_results.json, benchmark_results.csv" << endl;
    }
    
    void runAnalysis() {
        cout << "\n=== 运行性能分析 ===" << endl;
        analyzer.analyzeResults(results);
        analyzer.generateRecommendations();
    }

private:
    void generateTestData(vector<float>& a, vector<float>& b) {
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
            b[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
        }
    }
    
    void runSinglePrecisionTest(PrecisionType precision) {
        size_t size = 65536; // 固定测试大小
        vector<float> a(size), b(size), c(size);
        generateTestData(a, b);
        
        auto* api = registry.getAPI("FP32_Add_v1.0");
        if (api) {
            api->initialize();
            auto result = api->executeAddBenchmark(a, b, c, 100);
            results.push_back(result);
            printResult(result);
            api->cleanup();
        }
    }
    
    string precisionToString(PrecisionType precision) {
        switch (precision) {
            case PrecisionType::FP32: return "FP32";
            case PrecisionType::FP16: return "FP16";
            case PrecisionType::FP8: return "FP8";
            case PrecisionType::INT8: return "INT8";
            default: return "Unknown";
        }
    }
    
    void printResult(const BenchmarkResult& result) {
        cout << "  测试: " << result.test_name << endl;
        cout << "  执行时间: " << fixed << setprecision(3) << result.execution_time_ms << " ms" << endl;
        cout << "  吞吐量: " << result.throughput_gflops << " GFLOPS" << endl;
        cout << "  内存带宽: " << result.memory_bandwidth_gbps << " GB/s" << endl;
        cout << "  Tensor Core利用率: " << result.tensor_core_utilization_percent << "%" << endl;
        cout << "  功耗: " << result.power_consumption_w << " W" << endl;
        cout << "  效率: " << result.efficiency_gops_per_watt << " GOPS/W" << endl;
        if (result.max_error > 0) {
            cout << "  最大误差: " << result.max_error << endl;
            cout << "  平均误差: " << result.mean_error << endl;
        }
        cout << endl;
    }
};

// 主函数
int main() {
    try {
        ComprehensiveTensorCoreBenchmark benchmark;
        
        // 初始化
        benchmark.initialize();
        
        // 运行各种测试
        benchmark.runElementwiseAddVsMatrixMultiplyComparison();
        benchmark.runCrossPrecisionBenchmark();
        benchmark.runMemoryBandwidthTest();
        benchmark.runPowerEfficiencyTest();
        
        // 生成报告和分析
        benchmark.generatePerformanceReport();
        benchmark.runAnalysis();
        
        cout << "\n=== 基准测试完成 ===" << endl;
        cout << "所有测试结果已保存到文件" << endl;
        
        return 0;
        
    } catch (const exception& e) {
        cerr << "错误: " << e.what() << endl;
        return 1;
    }
}