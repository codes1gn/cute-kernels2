#include "cute_elementwise_add.h"
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>

// 辅助函数：初始化随机数据
template<typename T>
void initialize_random_data(std::vector<T>& data, int size) {
    std::random_device rd;
    std::mt19937 gen(rd());
    
    if constexpr (std::is_same_v<T, float>) {
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        for (auto& val : data) {
            val = dis(gen);
        }
    } else if constexpr (std::is_same_v<T, double>) {
        std::uniform_real_distribution<double> dis(0.0, 1.0);
        for (auto& val : data) {
            val = dis(gen);
        }
    } else if constexpr (std::is_same_v<T, int>) {
        std::uniform_int_distribution<int> dis(0, 100);
        for (auto& val : data) {
            val = dis(gen);
        }
    }
}

// 验证结果正确性
template<typename T>
bool verify_results(const std::vector<T>& A, const std::vector<T>& B, 
                   const std::vector<T>& C, int m, int n) {
    const T tolerance = std::is_floating_point_v<T> ? 1e-6 : 0;
    
    for (int i = 0; i < m * n; ++i) {
        T expected = A[i] + B[i];
        T actual = C[i];
        
        if constexpr (std::is_floating_point_v<T>) {
            if (std::abs(expected - actual) > tolerance) {
                std::cout << "Verification failed at index " << i << ": "
                         << "expected " << expected << ", got " << actual << std::endl;
                return false;
            }
        } else {
            if (expected != actual) {
                std::cout << "Verification failed at index " << i << ": "
                         << "expected " << expected << ", got " << actual << std::endl;
                return false;
            }
        }
    }
    return true;
}

// CPU基准测试
template<typename T>
double cpu_benchmark(const std::vector<T>& A, const std::vector<T>& B, 
                    std::vector<T>& C, int m, int n, int iterations = 10) {
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int iter = 0; iter < iterations; ++iter) {
        for (int i = 0; i < m * n; ++i) {
            C[i] = A[i] + B[i];
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    
    return elapsed.count() / iterations;
}

// GPU基准测试函数
template<typename T>
struct GPUBenchmark {
    T* d_A;
    T* d_B;
    T* d_C;
    int m, n;
    
    GPUBenchmark(int m_, int n_) : m(m_), n(n_) {
        cudaMalloc(&d_A, m * n * sizeof(T));
        cudaMalloc(&d_B, m * n * sizeof(T));
        cudaMalloc(&d_C, m * n * sizeof(T));
    }
    
    ~GPUBenchmark() {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
    
    void upload_data(const std::vector<T>& A, const std::vector<T>& B) {
        cudaMemcpy(d_A, A.data(), m * n * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B.data(), m * n * sizeof(T), cudaMemcpyHostToDevice);
    }
    
    void download_result(std::vector<T>& C) {
        cudaMemcpy(C.data(), d_C, m * n * sizeof(T), cudaMemcpyDeviceToHost);
    }
};

// Cute框架基准测试
template<typename T>
struct CuteBenchmark {
    cute::CuteElementwiseAdd cute_add;
    GPUBenchmark<T> gpu_bench;
    
    CuteBenchmark(int m, int n, int tile_m = 128, int tile_n = 128) 
        : cute_add(m, n, tile_m, tile_n), gpu_bench(m, n) {}
    
    std::pair<double, double> run_benchmark(const std::vector<T>& A, 
                                           const std::vector<T>& B, 
                                           std::vector<T>& C,
                                           int iterations = 10) {
        gpu_bench.upload_data(A, B);
        
        // 预热
        for (int i = 0; i < 3; ++i) {
            cute_add.execute(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        // 正式测试
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int iter = 0; iter < iterations; ++iter) {
            cute_add.execute(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        
        gpu_bench.download_result(C);
        
        double avg_time = elapsed.count() / iterations;
        double bandwidth = (3.0 * gpu_bench.m * gpu_bench.n * sizeof(T)) / (avg_time * 1e9);
        
        return {avg_time, bandwidth};
    }
    
    std::pair<double, double> run_tiled_benchmark(const std::vector<T>& A, 
                                                 const std::vector<T>& B, 
                                                 std::vector<T>& C,
                                                 int iterations = 10) {
        gpu_bench.upload_data(A, B);
        
        // 预热
        for (int i = 0; i < 3; ++i) {
            cute_add.execute_tiled(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        // 正式测试
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int iter = 0; iter < iterations; ++iter) {
            cute_add.execute_tiled(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        
        gpu_bench.download_result(C);
        
        double avg_time = elapsed.count() / iterations;
        double bandwidth = (3.0 * gpu_bench.m * gpu_bench.n * sizeof(T)) / (avg_time * 1e9);
        
        return {avg_time, bandwidth};
    }
};

// 优化版本基准测试
template<typename T>
struct OptimizedBenchmark {
    cute::OptimizedCuteElementwiseAdd<256, 32> optimized_add;
    GPUBenchmark<T> gpu_bench;
    
    OptimizedBenchmark(int m, int n) 
        : optimized_add(m, n), gpu_bench(m, n) {}
    
    std::pair<double, double> run_benchmark(const std::vector<T>& A, 
                                           const std::vector<T>& B, 
                                           std::vector<T>& C,
                                           int iterations = 10) {
        gpu_bench.upload_data(A, B);
        
        // 预热
        for (int i = 0; i < 3; ++i) {
            optimized_add.execute(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        // 正式测试
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int iter = 0; iter < iterations; ++iter) {
            optimized_add.execute(gpu_bench.d_A, gpu_bench.d_B, gpu_bench.d_C);
        }
        cudaDeviceSynchronize();
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        
        gpu_bench.download_result(C);
        
        double avg_time = elapsed.count() / iterations;
        double bandwidth = (3.0 * gpu_bench.m * gpu_bench.n * sizeof(T)) / (avg_time * 1e9);
        
        return {avg_time, bandwidth};
    }
};

// 主测试函数
template<typename T>
void run_comprehensive_benchmark(int m, int n) {
    std::cout << "\n=== Cute框架Elementwise Add性能测试 ===" << std::endl;
    std::cout << "矩阵大小: " << m << " x " << n << std::endl;
    std::cout << "数据类型: " << typeid(T).name() << std::endl;
    std::cout << "总元素数: " << (m * n) / 1000000.0 << "M" << std::endl;
    std::cout << std::string(60, '=') << std::endl;
    
    // 初始化数据
    std::vector<T> A(m * n), B(m * n), C(m * n);
    initialize_random_data(A, m * n);
    initialize_random_data(B, m * n);
    
    // CPU基准测试
    std::cout << "运行CPU基准测试..." << std::endl;
    double cpu_time = cpu_benchmark(A, B, C, m, n);
    std::cout << "CPU平均时间: " << std::fixed << std::setprecision(6) 
              << cpu_time << " 秒" << std::endl;
    
    // Cute框架基准测试
    std::cout << "\n运行Cute框架基准测试..." << std::endl;
    CuteBenchmark<T> cute_bench(m, n, 128, 128);
    auto [cute_time, cute_bandwidth] = cute_bench.run_benchmark(A, B, C);
    std::cout << "Cute框架平均时间: " << cute_time << " 秒" << std::endl;
    std::cout << "Cute框架带宽: " << cute_bandwidth << " GB/s" << std::endl;
    
    // 验证结果
    if (verify_results(A, B, C, m, n)) {
        std::cout << "✓ Cute框架结果验证通过" << std::endl;
    } else {
        std::cout << "✗ Cute框架结果验证失败" << std::endl;
        return;
    }
    
    // Tiled版本基准测试
    std::cout << "\n运行Cute Tiled版本基准测试..." << std::endl;
    auto [tiled_time, tiled_bandwidth] = cute_bench.run_tiled_benchmark(A, B, C);
    std::cout << "Cute Tiled平均时间: " << tiled_time << " 秒" << std::endl;
    std::cout << "Cute Tiled带宽: " << tiled_bandwidth << " GB/s" << std::endl;
    
    // 验证Tiled结果
    if (verify_results(A, B, C, m, n)) {
        std::cout << "✓ Cute Tiled结果验证通过" << std::endl;
    } else {
        std::cout << "✗ Cute Tiled结果验证失败" << std::endl;
        return;
    }
    
    // 优化版本基准测试
    std::cout << "\n运行Cute优化版本基准测试..." << std::endl;
    OptimizedBenchmark<T> optimized_bench(m, n);
    auto [opt_time, opt_bandwidth] = optimized_bench.run_benchmark(A, B, C);
    std::cout << "Cute优化版本平均时间: " << opt_time << " 秒" << std::endl;
    std::cout << "Cute优化版本带宽: " << opt_bandwidth << " GB/s" << std::endl;
    
    // 验证优化版本结果
    if (verify_results(A, B, C, m, n)) {
        std::cout << "✓ Cute优化版本结果验证通过" << std::endl;
    } else {
        std::cout << "✗ Cute优化版本结果验证失败" << std::endl;
        return;
    }
    
    // 性能对比总结
    std::cout << "\n=== 性能对比总结 ===" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "CPU vs Cute加速比: " << (cpu_time / cute_time) << "x" << std::endl;
    std::cout << "CPU vs Cute Tiled加速比: " << (cpu_time / tiled_time) << "x" << std::endl;
    std::cout << "CPU vs Cute优化加速比: " << (cpu_time / opt_time) << "x" << std::endl;
    std::cout << "Cute vs Tiled性能提升: " << ((cute_time - tiled_time) / cute_time * 100) << "%" << std::endl;
    std::cout << "Cute vs 优化版本性能提升: " << ((cute_time - opt_time) / cute_time * 100) << "%" << std::endl;
}

// 展示Cute框架特性
void demonstrate_cute_features() {
    std::cout << "\n=== Cute框架特性展示 ===" << std::endl;
    
    // 创建Cute实例
    cute::CuteElementwiseAdd cute_add(1024, 1024, 128, 128);
    
    std::cout << "✓ Layout抽象:" << std::endl;
    std::cout << "  - 主布局: " << cute_add.get_m() << " x " << cute_add.get_n() << std::endl;
    std::cout << "  - Tile大小: " << cute_add.get_tile_m() << " x " << cute_add.get_tile_n() << std::endl;
    
    std::cout << "\n✓ 编译时优化特性:" << std::endl;
    std::cout << "  - 模板化设计支持编译时优化" << std::endl;
    std::cout << "  - 自动向量化支持" << std::endl;
    std::cout << "  - 内存层次结构抽象" << std::endl;
    
    std::cout << "\n✓ 高级抽象特性:" << std::endl;
    std::cout << "  - Tensor抽象" << std::endl;
    std::cout << "  - Layout和Tile抽象" << std::endl;
    std::cout << "  - 并行模式抽象" << std::endl;
    std::cout << "  - 自动内存管理" << std::endl;
    
    // 展示优化版本特性
    cute::OptimizedCuteElementwiseAdd<256, 32> opt_add(1024, 1024);
    std::cout << "\n✓ 编译时优化版本:" << std::endl;
    std::cout << "  - 块大小: 256 线程" << std::endl;
    std::cout << "  - Warp大小: 32 线程" << std::endl;
    std::cout << "  - Shared Memory优化" << std::endl;
    std::cout << "  - 内存访问模式优化" << std::endl;
}

int main() {
    std::cout << "Cute框架Elementwise Add实现" << std::endl;
    std::cout << "展示现代GPU编程的高级抽象特性" << std::endl;
    
    // 检查CUDA设备
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cout << "错误: 未找到CUDA设备" << std::endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "使用设备: " << prop.name << std::endl;
    std::cout << "计算能力: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "内存: " << (prop.totalGlobalMem / (1024*1024*1024)) << " GB" << std::endl;
    
    // 展示Cute框架特性
    demonstrate_cute_features();
    
    // 运行不同规模的测试
    std::vector<std::pair<int, int>> test_sizes = {
        {512, 512},      // 小规模
        {1024, 1024},    // 中等规模
        {2048, 2048},    // 大规模
        {4096, 4096}     // 超大规模
    };
    
    for (const auto& [m, n] : test_sizes) {
        std::cout << "\n" << std::string(80, '=') << std::endl;
        run_comprehensive_benchmark<float>(m, n);
    }
    
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "测试完成！" << std::endl;
    
    return 0;
}