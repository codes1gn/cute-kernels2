#include "../tensor_core_api.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>

using namespace tensor_core;
using namespace tensor_core::convenience;

// 初始化矩阵数据
void initialize_matrix_data(void* A, void* B, int M, int K, int N, PrecisionType precision) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    
    switch (precision) {
        case PrecisionType::FP32: {
            float* fA = static_cast<float*>(A);
            float* fB = static_cast<float*>(B);
            for (int i = 0; i < M * K; i++) fA[i] = dis(gen);
            for (int i = 0; i < K * N; i++) fB[i] = dis(gen);
            break;
        }
        case PrecisionType::FP16: {
            half* hA = static_cast<half*>(A);
            half* hB = static_cast<half*>(B);
            for (int i = 0; i < M * K; i++) hA[i] = __float2half(dis(gen));
            for (int i = 0; i < K * N; i++) hB[i] = __float2half(dis(gen));
            break;
        }
        case PrecisionType::BF16: {
            nv_bfloat16* bA = static_cast<nv_bfloat16*>(A);
            nv_bfloat16* bB = static_cast<nv_bfloat16*>(B);
            for (int i = 0; i < M * K; i++) bA[i] = __float2bfloat16(dis(gen));
            for (int i = 0; i < K * N; i++) bB[i] = __float2bfloat16(dis(gen));
            break;
        }
        case PrecisionType::INT8: {
            int8_t* iA = static_cast<int8_t*>(A);
            int8_t* iB = static_cast<int8_t*>(B);
            std::uniform_int_distribution<int> dis_int(-127, 127);
            for (int i = 0; i < M * K; i++) iA[i] = static_cast<int8_t>(dis_int(gen));
            for (int i = 0; i < K * N; i++) iB[i] = static_cast<int8_t>(dis_int(gen));
            break;
        }
        default:
            break;
    }
}

// 计算参考结果 (FP32)
void compute_reference_fp32(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// 计算精度误差
float compute_accuracy_error(const float* result, const float* reference, int size) {
    float max_error = 0.0f;
    float mse = 0.0f;
    
    for (int i = 0; i < size; i++) {
        float error = std::abs(result[i] - reference[i]);
        max_error = std::max(max_error, error);
        mse += error * error;
    }
    
    mse = std::sqrt(mse / size);
    return mse;
}

// 获取元素大小
size_t get_element_size(PrecisionType precision) {
    switch (precision) {
        case PrecisionType::FP32: return sizeof(float);
        case PrecisionType::FP16: return sizeof(half);
        case PrecisionType::BF16: return sizeof(nv_bfloat16);
        case PrecisionType::FP8: return 1;
        case PrecisionType::INT8: return sizeof(int8_t);
        default: return sizeof(float);
    }
}

// 测试单个精度
struct PrecisionTestResult {
    PrecisionType precision;
    double tflops;
    double latency_ms;
    float accuracy_error;
    size_t memory_usage;
    std::string version_id;
    bool success;
};

PrecisionTestResult test_precision(PrecisionType precision, int M, int N, int K) {
    PrecisionTestResult result;
    result.precision = precision;
    result.success = false;
    
    std::cout << "测试精度: " << precision_to_string(precision) << std::endl;
    
    size_t elem_size = get_element_size(precision);
    size_t size_a = static_cast<size_t>(M) * K * elem_size;
    size_t size_b = static_cast<size_t>(K) * N * elem_size;
    size_t size_c = static_cast<size_t>(M) * N * sizeof(float);
    
    // 分配内存
    void* d_A = nullptr;
    void* d_B = nullptr;
    void* d_C = nullptr;
    void* h_A = nullptr;
    void* h_B = nullptr;
    float* h_C = nullptr;
    
    cudaMalloc(&d_A, size_a);
    cudaMalloc(&d_B, size_b);
    cudaMalloc(&d_C, size_c);
    
    h_A = malloc(size_a);
    h_B = malloc(size_b);
    h_C = (float*)malloc(size_c);
    
    if (!d_A || !d_B || !d_C || !h_A || !h_B || !h_C) {
        std::cerr << "内存分配失败" << std::endl;
        goto cleanup;
    }
    
    // 初始化数据
    initialize_matrix_data(h_A, h_B, M, K, N, precision);
    
    // 复制到设备
    cudaMemcpy(d_A, h_A, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_b, cudaMemcpyHostToDevice);
    
    // 选择版本
    SelectionCriteria criteria(M, N, K);
    criteria.precision = precision;
    
    std::string version = TensorCoreAPI::select_optimal_version(criteria);
    if (version.empty()) {
        std::cerr << "未找到兼容版本" << std::endl;
        goto cleanup;
    }
    
    result.version_id = version;
    
    // 预热
    for (int i = 0; i < 5; i++) {
        TensorCoreAPI::matrix_multiply(version, d_A, d_B, d_C, M, N, K, precision);
    }
    cudaDeviceSynchronize();
    
    // 性能测试
    const int iterations = 10;
    std::vector<double> times;
    
    for (int i = 0; i < iterations; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        
        auto error = TensorCoreAPI::matrix_multiply(version, d_A, d_B, d_C, M, N, K, precision);
        if (error != cudaSuccess) {
            std::cerr << "计算失败: " << cudaGetErrorString(error) << std::endl;
            goto cleanup;
        }
        
        cudaDeviceSynchronize();
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        times.push_back(duration.count() / 1000.0);
    }
    
    // 计算性能指标
    double avg_time = 0.0;
    for (double time : times) {
        avg_time += time;
    }
    avg_time /= times.size();
    
    result.latency_ms = avg_time;
    result.tflops = (2.0 * M * N * K) / (avg_time * 1e9);
    result.memory_usage = size_a + size_b + size_c;
    
    // 精度测试（与FP32参考结果对比）
    if (precision != PrecisionType::FP32) {
        // 计算FP32参考结果
        float* ref_A = (float*)malloc(M * K * sizeof(float));
        float* ref_B = (float*)malloc(K * N * sizeof(float));
        float* ref_C = (float*)malloc(M * N * sizeof(float));
        
        // 转换输入数据到FP32
        convert_to_fp32(h_A, ref_A, M * K, precision);
        convert_to_fp32(h_B, ref_B, K * N, precision);
        
        // 计算参考结果
        compute_reference_fp32(ref_A, ref_B, ref_C, M, N, K);
        
        // 获取当前结果
        cudaMemcpy(h_C, d_C, size_c, cudaMemcpyDeviceToHost);
        
        // 计算误差
        result.accuracy_error = compute_accuracy_error(h_C, ref_C, M * N);
        
        free(ref_A);
        free(ref_B);
        free(ref_C);
    } else {
        result.accuracy_error = 0.0f; // FP32作为参考
    }
    
    result.success = true;
    
cleanup:
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    
    return result;
}

// 转换数据到FP32
void convert_to_fp32(const void* src, float* dst, int size, PrecisionType precision) {
    switch (precision) {
        case PrecisionType::FP32: {
            const float* fsrc = static_cast<const float*>(src);
            for (int i = 0; i < size; i++) dst[i] = fsrc[i];
            break;
        }
        case PrecisionType::FP16: {
            const half* hsrc = static_cast<const half*>(src);
            for (int i = 0; i < size; i++) dst[i] = __half2float(hsrc[i]);
            break;
        }
        case PrecisionType::BF16: {
            const nv_bfloat16* bsrc = static_cast<const nv_bfloat16*>(src);
            for (int i = 0; i < size; i++) dst[i] = __bfloat162float(bsrc[i]);
            break;
        }
        case PrecisionType::INT8: {
            const int8_t* isrc = static_cast<const int8_t*>(src);
            for (int i = 0; i < size; i++) dst[i] = static_cast<float>(isrc[i]);
            break;
        }
        default:
            break;
    }
}

int main() {
    std::cout << "=== Tensor Core 精度对比测试 ===" << std::endl;
    
    // 初始化
    auto error = TensorCoreAPI::initialize();
    if (error != cudaSuccess) {
        std::cerr << "初始化失败: " << cudaGetErrorString(error) << std::endl;
        return 1;
    }
    
    // 测试矩阵尺寸
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;
    
    std::cout << "矩阵尺寸: " << M << " × " << K << " × " << N << std::endl;
    std::cout << std::endl;
    
    // 要测试的精度类型
    std::vector<PrecisionType> test_precisions = {
        PrecisionType::FP32,
        PrecisionType::FP16,
        PrecisionType::BF16,
        PrecisionType::INT8
    };
    
    // 检测GPU架构
    auto gpu_arch = detect_optimal_architecture();
    std::cout << "检测到GPU架构: " << arch_to_string(gpu_arch) << std::endl;
    std::cout << std::endl;
    
    // 运行测试
    std::vector<PrecisionTestResult> results;
    
    for (auto precision : test_precisions) {
        // 检查是否支持该精度
        if (precision == PrecisionType::FP8 && gpu_arch != ArchitectureType::HOPPER) {
            std::cout << "跳过FP8测试 (需要Hopper架构)" << std::endl;
            continue;
        }
        
        auto result = test_precision(precision, M, N, K);
        results.push_back(result);
        
        std::cout << std::endl;
    }
    
    // 显示结果
    std::cout << "=== 测试结果汇总 ===" << std::endl;
    std::cout << std::setw(12) << "精度"
              << std::setw(15) << "版本"
              << std::setw(12) << "TFLOPS"
              << std::setw(12) << "延迟(ms)"
              << std::setw(15) << "精度误差"
              << std::setw(12) << "内存(MB)"
              << std::setw(10) << "状态" << std::endl;
    std::cout << std::string(88, '-') << std::endl;
    
    for (const auto& result : results) {
        std::cout << std::setw(12) << precision_to_string(result.precision)
                  << std::setw(15) << result.version_id
                  << std::setw(12) << std::fixed << std::setprecision(2) << result.tflops
                  << std::setw(12) << std::fixed << std::setprecision(2) << result.latency_ms
                  << std::setw(15) << std::scientific << std::setprecision(2) << result.accuracy_error
                  << std::setw(12) << std::fixed << (result.memory_usage / (1024.0 * 1024.0))
                  << std::setw(10) << (result.success ? "✓" : "✗") << std::endl;
    }
    
    // 性能分析
    std::cout << "\n=== 性能分析 ===" << std::endl;
    
    float fp32_tflops = 0.0f;
    for (const auto& result : results) {
        if (result.precision == PrecisionType::FP32 && result.success) {
            fp32_tflops = result.tflops;
            break;
        }
    }
    
    for (const auto& result : results) {
        if (result.success && fp32_tflops > 0) {
            float speedup = result.tflops / fp32_tflops;
            std::cout << precision_to_string(result.precision) << " 相对于 FP32: "
                     << std::fixed << std::setprecision(2) << speedup << "x 加速" << std::endl;
        }
    }
    
    // 精度分析
    std::cout << "\n=== 精度分析 ===" << std::endl;
    for (const auto& result : results) {
        if (result.success && result.precision != PrecisionType::FP32) {
            std::cout << precision_to_string(result.precision) << " 精度误差: "
                     << std::scientific << std::setprecision(2) << result.accuracy_error << std::endl;
        }
    }
    
    TensorCoreAPI::shutdown();
    
    std::cout << "\n精度对比测试完成！" << std::endl;
    
    return 0;
}