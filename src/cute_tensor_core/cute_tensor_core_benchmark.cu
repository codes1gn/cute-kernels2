#include "cute_tensor_core_mm.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

using namespace cute_tensor_core;

// 传统CUDA Tensor Core实现（用于对比）
template<typename T>
__global__ void traditional_tensor_core_gemm(
    const T* A, const T* B, float* C,
    int m, int n, int k, float alpha, float beta) 
{
    // 传统的Tensor Core实现
    using MMA = cute::SM80_16x8x16_F16F16F16F16_TN;
    
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int warpN = blockIdx.y;
    
    if (warpM * MMA_M >= m || warpN * MMA_N >= n) return;
    
    // 分配共享内存
    __shared__ cute::half_t smemA[TensorCoreConfig::TILE_M][TensorCoreConfig::TILE_K];
    __shared__ cute::half_t smemB[TensorCoreConfig::TILE_K][TensorCoreConfig::TILE_N];
    
    // 初始化累加器
    cute::Array<float, MMA_M * MMA_N> acc{};
    acc.fill(float(0));
    
    // 循环计算
    for (int tile_k = 0; tile_k < k; tile_k += TensorCoreConfig::TILE_K) {
        // 加载数据到共享内存
        int tile_m_start = warpM * MMA_M;
        int tile_n_start = warpN * MMA_N;
        
        // 使用TMA或普通拷贝加载数据
        for (int i = threadIdx.x; i < TensorCoreConfig::TILE_M * TensorCoreConfig::TILE_K; i += blockDim.x * 32) {
            int row = i / TensorCoreConfig::TILE_K;
            int col = i % TensorCoreConfig::TILE_K;
            
            if (tile_m_start + row < m && tile_k + col < k) {
                smemA[row][col] = cute::half_t(A[(tile_m_start + row) * k + (tile_k + col)]);
            }
        }
        
        for (int i = threadIdx.x; i < TensorCoreConfig::TILE_K * TensorCoreConfig::TILE_N; i += blockDim.x * 32) {
            int row = i / TensorCoreConfig::TILE_N;
            int col = i % TensorCoreConfig::TILE_N;
            
            if (tile_k + row < k && tile_n_start + col < n) {
                smemB[row][col] = cute::half_t(B[(tile_k + row) * n + (tile_n_start + col)]);
            }
        }
        
        __syncthreads();
        
        // 执行Tensor Core MMA
        auto thrA = cute::local_tile(smemA, cute::make_shape(cute::Int<MMA_M>{}, cute::Int<MMA_K>{}), 
                                    cute::make_coord(warpM * MMA_M, 0));
        auto thrB = cute::local_tile(smemB, cute::make_shape(cute::Int<MMA_K>{}, cute::Int<MMA_N>{}), 
                                    cute::make_coord(0, warpN * MMA_N));
        auto thrC = cute::local_tile(C + tile_m_start * n + tile_n_start, 
                                    cute::make_shape(cute::Int<MMA_M>{}, cute::Int<MMA_N>{}),
                                    cute::make_coord(0, 0));
        
        cute::gemm(thrA, thrB, thrC, alpha, beta);
        
        __syncthreads();
    }
    
    // 写回结果
    if (warpM * MMA_M < m && warpN * MMA_N < n) {
        for (int i = 0; i < MMA_M; i++) {
            for (int j = 0; j < MMA_N; j++) {
                int row = warpM * MMA_M + i;
                int col = warpN * MMA_N + j;
                if (row < m && col < n) {
                    C[row * n + col] = acc[i * MMA_N + j];
                }
            }
        }
    }
}

// 性能测试类
class PerformanceBenchmark {
public:
    PerformanceBenchmark() : rng(42) {
        // 初始化cuBLAS
        cublasCreate(&cublas_handle_);
    }
    
    ~PerformanceBenchmark() {
        cublasDestroy(cublas_handle_);
    }
    
    // 生成随机测试数据
    void generate_test_data(int m, int k, int n) {
        A_.resize(m * k);
        B_.resize(k * n);
        C_cute_.resize(m * n);
        C_traditional_.resize(m * n);
        C_cublas_.resize(m * n);
        
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (auto& val : A_) val = dist(rng);
        for (auto& val : B_) val = dist(rng);
        for (auto& val : C_cute_) val = 0.0f;
        for (auto& val : C_traditional_) val = 0.0f;
        for (auto& val : C_cublas_) val = 0.0f;
        
        // 分配GPU内存
        cudaMalloc(&d_A_, m * k * sizeof(cute::half_t));
        cudaMalloc(&d_B_, k * n * sizeof(cute::half_t));
        cudaMalloc(&d_C_cute_, m * n * sizeof(float));
        cudaMalloc(&d_C_traditional_, m * n * sizeof(float));
        cudaMalloc(&d_C_cublas_, m * n * sizeof(float));
        
        // 复制数据到GPU
        cudaMemcpy(d_A_, A_.data(), m * k * sizeof(cute::half_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_, B_.data(), k * n * sizeof(cute::half_t), cudaMemcpyHostToDevice);
    }
    
    // 测试Cute Tensor Core实现
    template<Precision P>
    double test_cute_implementation(int m, int k, int n, int num_iterations = 10) {
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < num_iterations; ++i) {
            if constexpr (P == Precision::FP16) {
                // 转换为half_t格式
                std::vector<cute::half_t> A_half(m * k);
                std::vector<cute::half_t> B_half(k * n);
                
                for (int j = 0; j < m * k; ++j) A_half[j] = cute::half_t(A_[j]);
                for (int j = 0; j < k * n; ++j) B_half[j] = cute::half_t(B_[j]);
                
                cudaMemcpy(d_A_, A_half.data(), m * k * sizeof(cute::half_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_B_, B_half.data(), k * n * sizeof(cute::half_t), cudaMemcpyHostToDevice);
                
                // 执行Cute实现
                Gemm<P>::run(d_A_, m, k, d_B_, n, d_C_cute_);
            }
        }
        
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double, std::milli> elapsed = end - start;
        return elapsed.count() / num_iterations;
    }
    
    // 测试传统CUDA实现
    double test_traditional_implementation(int m, int k, int n, int num_iterations = 10) {
        dim3 block(128, 1);
        dim3 grid((m + 128 - 1) / 128, (n + 16 - 1) / 16);
        
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < num_iterations; ++i) {
            traditional_tensor_core_gemm<<<grid, block>>>(
                d_A_, d_B_, d_C_traditional_, m, n, k, 1.0f, 0.0f);
        }
        
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double, std::milli> elapsed = end - start;
        return elapsed.count() / num_iterations;
    }
    
    // 测试cuBLAS实现
    double test_cublas_implementation(int m, int k, int n, int num_iterations = 10) {
        auto start = std::chrono::high_resolution_clock::now();
        
        // cuBLAS使用half_t格式
        cute::half_t alpha = cute::half_t(1.0f);
        cute::half_t beta = cute::half_t(0.0f);
        
        for (int i = 0; i < num_iterations; ++i) {
            cublasGemmEx(cublas_handle_,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        n, m, k,
                        &alpha,
                        d_B_, CUDA_R_16F, n,
                        d_A_, CUDA_R_16F, k,
                        &beta,
                        d_C_cublas_, CUDA_R_32F, n,
                        CUDA_R_32F,
                        CUBLAS_GEMM_DEFAULT);
        }
        
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double, std::milli> elapsed = end - start;
        return elapsed.count() / num_iterations;
    }
    
    // 运行完整性能测试
    void run_comprehensive_benchmark() {
        std::cout << "=== Cute框架Tensor Core性能测试 ===" << std::endl;
        std::cout << "GPU: " << get_gpu_name() << std::endl;
        std::cout << std::endl;
        
        // 测试不同的矩阵尺寸
        std::vector<std::tuple<int, int, int>> test_sizes = {
            {512, 512, 512},
            {1024, 1024, 1024},
            {2048, 1024, 2048},
            {4096, 2048, 4096}
        };
        
        for (auto [m, k, n] : test_sizes) {
            std::cout << "矩阵尺寸: " << m << " x " << k << " x " << n << std::endl;
            
            generate_test_data(m, k, n);
            
            // 测试不同精度
            auto cute_fp16_time = test_cute_implementation<Precision::FP16>(m, k, n);
            auto cute_fp8_time = test_cute_implementation<Precision::FP8>(m, k, n);
            auto traditional_time = test_traditional_implementation(m, k, n);
            auto cublas_time = test_cublas_implementation(m, k, n);
            
            // 计算性能指标
            double cute_fp16_tflops = calculate_tflops(m, k, n, cute_fp16_time);
            double cute_fp8_tflops = calculate_tflops(m, k, n, cute_fp8_time);
            double traditional_tflops = calculate_tflops(m, k, n, traditional_time);
            double cublas_tflops = calculate_tflops(m, k, n, cublas_time);
            
            // 输出结果
            std::cout << "  Cute FP16:    " << cute_fp16_time << " ms (" 
                     << cute_fp16_tflops << " TFLOPS)" << std::endl;
            std::cout << "  Cute FP8:     " << cute_fp8_time << " ms (" 
                     << cute_fp8_tflops << " TFLOPS)" << std::endl;
            std::cout << "  Traditional:  " << traditional_time << " ms (" 
                     << traditional_tflops << " TFLOPS)" << std::endl;
            std::cout << "  cuBLAS:       " << cublas_time << " ms (" 
                     << cublas_tflops << " TFLOPS)" << std::endl;
            
            // 性能对比
            std::cout << "  性能对比 (相对于cuBLAS):" << std::endl;
            std::cout << "    Cute FP16:  " << (cute_fp16_tflops / cublas_tflops * 100) << "%" << std::endl;
            std::cout << "    Cute FP8:   " << (cute_fp8_tflops / cublas_tflops * 100) << "%" << std::endl;
            std::cout << "    Traditional: " << (traditional_tflops / cublas_tflops * 100) << "%" << std::endl;
            std::cout << std::endl;
        }
    }
    
    // 验证计算正确性
    void verify_correctness(int m, int k, int n) {
        std::cout << "=== 计算正确性验证 ===" << std::endl;
        
        generate_test_data(m, k, n);
        
        // 执行所有实现
        auto cute_time = test_cute_implementation<Precision::FP16>(m, k, n, 1);
        auto traditional_time = test_traditional_implementation(m, k, n, 1);
        auto cublas_time = test_cublas_implementation(m, k, n, 1);
        
        // 复制结果到主机
        std::vector<float> C_cute_host(m * n);
        std::vector<float> C_traditional_host(m * n);
        std::vector<float> C_cublas_host(m * n);
        
        cudaMemcpy(C_cute_host.data(), d_C_cute_, m * n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(C_traditional_host.data(), d_C_traditional_, m * n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(C_cublas_host.data(), d_C_cublas_, m * n * sizeof(float), cudaMemcpyDeviceToHost);
        
        // 检查误差
        double max_error_cute = 0.0;
        double max_error_traditional = 0.0;
        
        for (int i = 0; i < m * n; ++i) {
            max_error_cute = std::max(max_error_cute, 
                                    std::abs(C_cute_host[i] - C_cublas_host[i]));
            max_error_traditional = std::max(max_error_traditional,
                                           std::abs(C_traditional_host[i] - C_cublas_host[i]));
        }
        
        std::cout << "Cute实现最大误差: " << max_error_cute << std::endl;
        std::cout << "传统实现最大误差: " << max_error_traditional << std::endl;
        
        bool cute_correct = max_error_cute < 1e-3;
        bool traditional_correct = max_error_traditional < 1e-3;
        
        std::cout << "Cute实现正确性: " << (cute_correct ? "通过" : "失败") << std::endl;
        std::cout << "传统实现正确性: " << (traditional_correct ? "通过" : "失败") << std::endl;
        std::cout << std::endl;
    }
    
private:
    std::mt19937 rng;
    std::vector<cute::half_t> A_, B_;
    std::vector<float> C_cute_, C_traditional_, C_cublas_;
    cute::half_t *d_A_, *d_B_;
    float *d_C_cute_, *d_C_traditional_, *d_C_cublas_;
    cublasHandle_t cublas_handle_;
    
    std::string get_gpu_name() {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        return std::string(prop.name);
    }
    
    double calculate_tflops(int m, int k, int n, double time_ms) {
        double operations = 2.0 * m * n * k;
        double time_s = time_ms / 1000.0;
        return (operations / 1e12) / time_s;
    }
};

// 编译时性能分析
void compile_time_analysis() {
    std::cout << "=== 编译时性能分析 ===" << std::endl;
    
    // 分析不同精度的理论性能
    std::cout << "理论性能分析 (1024x1024x1024):" << std::endl;
    std::cout << "FP16: " << PerformanceProfiler::theoretical_tflops<Precision::FP16, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    std::cout << "FP8:  " << PerformanceProfiler::theoretical_tflops<Precision::FP8, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    std::cout << "INT8: " << PerformanceProfiler::theoretical_tflops<Precision::INT8, 1024, 1024, 1024>() << " TFLOPS" << std::endl;
    
    std::cout << std::endl;
    std::cout << "理论内存带宽分析 (1024x1024x1024):" << std::endl;
    std::cout << "FP16: " << PerformanceProfiler::theoretical_bandwidth_gbps<Precision::FP16, 1024, 1024, 1024>() << " GB/s" << std::endl;
    std::cout << "FP8:  " << PerformanceProfiler::theoretical_bandwidth_gbps<Precision::FP8, 1024, 1024, 1024>() << " GB/s" << std::endl;
    std::cout << "INT8: " << PerformanceProfiler::theoretical_bandwidth_gbps<Precision::INT8, 1024, 1024, 1024>() << " GB/s" << std::endl;
    std::cout << std::endl;
}

int main() {
    std::cout << "Cute框架Tensor Core矩阵乘法性能测试" << std::endl;
    std::cout << "=====================================" << std::endl << std::endl;
    
    // 编译时分析
    compile_time_analysis();
    
    // 创建性能测试实例
    PerformanceBenchmark benchmark;
    
    // 验证正确性
    benchmark.verify_correctness(256, 256, 256);
    
    // 运行性能测试
    benchmark.run_comprehensive_benchmark();
    
    std::cout << "测试完成!" << std::endl;
    
    return 0;
}