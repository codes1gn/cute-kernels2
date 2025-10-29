#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>
#include "elementwise_add_ampere.cu"
#include "arch_detector.h"

using namespace AmpereOptimized;
using namespace std;

// 基准测试结果
struct BenchmarkResult {
    string kernel_name;
    double execution_time_ms;
    double bandwidth_gb_s;
    double throughput_gfops;
    bool success;
    string error_message;
};

// 标准CUDA kernel作为对比
template<typename T>
__global__ void elementwise_add_standard(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// 共享内存优化版本
template<typename T>
__global__ void elementwise_add_shared_memory(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    __shared__ T smem_A[256];
    __shared__ T smem_B[256];
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    
    if (idx < N) {
        smem_A[tid] = A[idx];
        smem_B[tid] = B[idx];
        __syncthreads();
        
        C[idx] = smem_A[tid] + smem_B[tid];
    }
}

// 内存预取优化版本
template<typename T>
__global__ void elementwise_add_prefetch(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    
    // 预取下一批数据
    if (idx + stride < N) {
        __builtin_prefetch(A + idx + stride, 0, 3);
        __builtin_prefetch(B + idx + stride, 0, 3);
    }
    
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// 基准测试类
template<typename T>
class ElementwiseAddBenchmark {
private:
    size_t data_size_;
    vector<T> h_A_, h_B_, h_C_, h_C_host_;
    T *d_A_, *d_B_, *d_C_;
    cudaStream_t stream_;
    ArchitectureDetector detector_;
    
    void allocateMemory() {
        h_A_.resize(data_size_);
        h_B_.resize(data_size_);
        h_C_.resize(data_size_);
        h_C_host_.resize(data_size_);
        
        cudaMalloc(&d_A_, data_size_ * sizeof(T));
        cudaMalloc(&d_B_, data_size_ * sizeof(T));
        cudaMalloc(&d_C_, data_size_ * sizeof(T));
        
        // 初始化随机数据
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<> dis(0.0, 1.0);
        
        for (size_t i = 0; i < data_size_; ++i) {
            h_A_[i] = static_cast<T>(dis(gen));
            h_B_[i] = static_cast<T>(dis(gen));
        }
        
        cudaMemcpy(d_A_, h_A_.data(), data_size_ * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B_, h_B_.data(), data_size_ * sizeof(T), cudaMemcpyHostToDevice);
        
        cudaStreamCreate(&stream_);
    }
    
    void freeMemory() {
        cudaFree(d_A_);
        cudaFree(d_B_);
        cudaFree(d_C_);
        cudaStreamDestroy(stream_);
    }
    
    void copyResultToHost() {
        cudaMemcpy(h_C_host_.data(), d_C_, data_size_ * sizeof(T), cudaMemcpyDeviceToHost);
    }
    
    bool verifyResult() {
        bool correct = true;
        const T tolerance = static_cast<T>(1e-3);
        
        for (size_t i = 0; i < data_size_; ++i) {
            T expected = h_A_[i] + h_B_[i];
            if (fabs(h_C_host_[i] - expected) > tolerance) {
                cout << "Verification failed at index " << i 
                     << ": " << h_C_host_[i] << " vs " << expected << endl;
                correct = false;
                break;
            }
        }
        return correct;
    }
    
    template<typename KernelFunc>
    BenchmarkResult runKernel(const string& name, KernelFunc kernel, int grid_size, int block_size) {
        BenchmarkResult result;
        result.kernel_name = name;
        result.success = false;
        
        auto start = chrono::high_resolution_clock::now();
        
        kernel<<<grid_size, block_size, 0, stream_>>>(d_A_, d_B_, d_C_, static_cast<int>(data_size_));
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            result.error_message = cudaGetErrorString(err);
            return result;
        }
        
        cudaStreamSynchronize(stream_);
        
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::microseconds>(end - start);
        
        result.execution_time_ms = duration.count() / 1000.0;
        result.success = true;
        
        // 计算带宽和吞吐量
        size_t total_bytes = data_size_ * sizeof(T) * 3; // 读取A, B，写入C
        result.bandwidth_gb_s = (total_bytes / 1e9) / (result.execution_time_ms / 1000.0);
        result.throughput_gfops = (data_size_ / 1e9) / (result.execution_time_ms / 1000.0);
        
        return result;
    }
    
public:
    explicit ElementwiseAddBenchmark(size_t data_size) 
        : data_size_(data_size), detector_(0) {
        allocateMemory();
    }
    
    ~ElementwiseAddBenchmark() {
        freeMemory();
    }
    
    vector<BenchmarkResult> runAllBenchmarks() {
        vector<BenchmarkResult> results;
        
        // 获取优化配置
        auto config = detector_.getConfig();
        int block_size = config.optimal_block_size;
        int grid_size = (static_cast<int>(data_size_) + block_size - 1) / block_size;
        
        cout << "\n=== 开始基准测试 ===" << endl;
        cout << "数据大小: " << data_size_ / 1024 / 1024 << " MB" << endl;
        cout << "块大小: " << block_size << endl;
        cout << "网格大小: " << grid_size << endl;
        cout << "GPU架构: " << detector_.getArchitectureName() << endl;
        cout << "=======================" << endl;
        
        // 1. 标准CUDA kernel
        cout << "运行标准kernel..." << endl;
        auto result = runKernel("标准CUDA", elementwise_add_standard<T>, grid_size, block_size);
        if (result.success) {
            copyResultToHost();
            result.success = verifyResult();
        }
        results.push_back(result);
        
        // 2. 共享内存优化
        cout << "运行共享内存优化kernel..." << endl;
        result = runKernel("共享内存优化", elementwise_add_shared_memory<T>, grid_size, block_size);
        if (result.success) {
            copyResultToHost();
            result.success = verifyResult();
        }
        results.push_back(result);
        
        // 3. 内存预取优化
        cout << "运行内存预取优化kernel..." << endl;
        result = runKernel("内存预取优化", elementwise_add_prefetch<T>, grid_size, block_size);
        if (result.success) {
            copyResultToHost();
            result.success = verifyResult();
        }
        results.push_back(result);
        
        // 4. Ampere优化版本
        if (detector_.isAmpereOrNewer()) {
            cout << "运行Ampere warp优化kernel..." << endl;
            auto err = launchElementwiseAddAmpere<T>(d_A_, d_B_, d_C_, static_cast<int>(data_size_), stream_, 0);
            result = runKernel("Ampere Warp优化", [](auto... args) {}, grid_size, block_size);
            if (err == cudaSuccess) {
                copyResultToHost();
                result.success = verifyResult();
            } else {
                result.success = false;
                result.error_message = cudaGetErrorString(err);
            }
            results.push_back(result);
            
            // 异步拷贝优化
            cout << "运行Ampere异步拷贝优化kernel..." << endl;
            err = launchElementwiseAddAmpere<T>(d_A_, d_B_, d_C_, static_cast<int>(data_size_), stream_, 1);
            result = runKernel("Ampere异步拷贝", [](auto... args) {}, grid_size, block_size);
            if (err == cudaSuccess) {
                copyResultToHost();
                result.success = verifyResult();
            } else {
                result.success = false;
                result.error_message = cudaGetErrorString(err);
            }
            results.push_back(result);
            
            // L2感知优化
            cout << "运行Ampere L2感知优化kernel..." << endl;
            err = launchElementwiseAddAmpere<T>(d_A_, d_B_, d_C_, static_cast<int>(data_size_), stream_, 2);
            result = runKernel("Ampere L2感知", [](auto... args) {}, grid_size, block_size);
            if (err == cudaSuccess) {
                copyResultToHost();
                result.success = verifyResult();
            } else {
                result.success = false;
                result.error_message = cudaGetErrorString(err);
            }
            results.push_back(result);
            
            // 流水线优化
            cout << "运行Ampere流水线优化kernel..." << endl;
            err = launchElementwiseAddAmpere<T>(d_A_, d_B_, d_C_, static_cast<int>(data_size_), stream_, 3);
            result = runKernel("Ampere流水线", [](auto... args) {}, grid_size, block_size);
            if (err == cudaSuccess) {
                copyResultToHost();
                result.success = verifyResult();
            } else {
                result.success = false;
                result.error_message = cudaGetErrorString(err);
            }
            results.push_back(result);
            
            // Cooperative Groups优化
            cout << "运行Ampere Cooperative Groups优化kernel..." << endl;
            err = launchElementwiseAddAmpere<T>(d_A_, d_B_, d_C_, static_cast<int>(data_size_), stream_, 4);
            result = runKernel("Ampere Cooperative Groups", [](auto... args) {}, grid_size, block_size);
            if (err == cudaSuccess) {
                copyResultToHost();
                result.success = verifyResult();
            } else {
                result.success = false;
                result.error_message = cudaGetErrorString(err);
            }
            results.push_back(result);
        }
        
        return results;
    }
    
    static void printResults(const vector<BenchmarkResult>& results) {
        cout << "\n=== 基准测试结果 ===" << endl;
        cout << fixed << setprecision(3);
        cout << left << setw(30) << "Kernel名称" 
             << setw(15) << "执行时间(ms)" 
             << setw(15) << "带宽(GB/s)" 
             << setw(15) << "吞吐量(GFLOPS)" 
             << setw(10) << "状态" << endl;
        cout << string(85, '-') << endl;
        
        for (const auto& result : results) {
            cout << left << setw(30) << result.kernel_name;
            if (result.success) {
                cout << setw(15) << result.execution_time_ms
                     << setw(15) << result.bandwidth_gb_s
                     << setw(15) << result.throughput_gfops
                     << setw(10) << "✓" << endl;
            } else {
                cout << setw(15) << "N/A"
                     << setw(15) << "N/A"
                     << setw(15) << "N/A"
                     << setw(10) << "✗" << endl;
                cout << "  错误: " << result.error_message << endl;
            }
        }
        
        // 找出最佳性能
        if (!results.empty()) {
            const auto* best = &results[0];
            for (const auto& result : results) {
                if (result.success && result.throughput_gfops > best->throughput_gfops) {
                    best = &result;
                }
            }
            
            cout << "\n=== 最佳性能 ===" << endl;
            cout << "最佳kernel: " << best->kernel_name << endl;
            cout << "执行时间: " << best->execution_time_ms << " ms" << endl;
            cout << "带宽: " << best->bandwidth_gb_s << " GB/s" << endl;
            cout << "吞吐量: " << best->throughput_gfops << " GFLOPS" << endl;
        }
    }
    
    static void printArchitectureReport() {
        ArchitectureDetector detector;
        cout << "\n" << detector.getDetailedReport() << endl;
    }
};

// 主函数
int main(int argc, char* argv[]) {
    // 解析命令行参数
    size_t data_size = 1024 * 1024 * 100; // 默认100M元素
    if (argc > 1) {
        data_size = stoull(argv[1]) * 1024 * 1024; // 输入为MB
    }
    
    cout << "=== Ampere架构Elementwise Add优化基准测试 ===" << endl;
    
    // 打印架构信息
    ElementwiseAddBenchmark<float>::printArchitectureReport();
    
    // 运行基准测试
    {
        ElementwiseAddBenchmark<float> benchmark(data_size);
        auto results = benchmark.runAllBenchmarks();
        ElementwiseAddBenchmark<float>::printResults(results);
    }
    
    // 测试不同数据大小
    if (argc < 2) {
        cout << "\n=== 不同数据大小的性能测试 ===" << endl;
        vector<size_t> sizes = {1024 * 1024, 10 * 1024 * 1024, 100 * 1024 * 1024};
        
        for (size_t size : sizes) {
            cout << "\n--- 测试数据大小: " << size / 1024 / 1024 << " MB ---" << endl;
            ElementwiseAddBenchmark<float> benchmark(size);
            auto results = benchmark.runAllBenchmarks();
            
            // 只打印最佳性能
            const auto* best = &results[0];
            for (const auto& result : results) {
                if (result.success && result.throughput_gfops > best->throughput_gfops) {
                    best = &result;
                }
            }
            
            if (best->success) {
                cout << "最佳性能: " << best->kernel_name 
                     << " - " << best->throughput_gfops << " GFLOPS" << endl;
            }
        }
    }
    
    cout << "\n=== 基准测试完成 ===" << endl;
    return 0;
}
