#ifndef ADAPTIVE_TENSOR_CORE_H
#define ADAPTIVE_TENSOR_CORE_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <vector>
#include <memory>
#include <functional>

// 命名空间
namespace AdaptiveTensorCore {

// ==================== 维度分类系统 ====================

// 矩阵尺寸分类
enum class MatrixSizeClass {
    SMALL,      // < 128x128
    MEDIUM,     // 128x128 - 1024x1024
    LARGE,      // 1024x1024 - 4096x4096
    HUGE        // > 4096x4096
};

// 精度类型
enum class PrecisionType {
    FP32,       // 32位浮点
    FP16,       // 16位浮点
    BF16,       // Brain Float 16
    INT8,       // 8位整数
    MIXED       // 混合精度
};

// GPU架构类型
enum class GPUArchitecture {
    VOLTA,      // Tesla V100
    TURING,     // RTX 20系列
    AMPERE,     // A100, RTX 30系列
    HOPPER      // H100
};

// 矩阵尺寸信息结构体
struct MatrixDimensions {
    int m;          // 行数
    int n;          // 列数
    int k;          // 内部维度
    int batch_size; // 批大小
    
    MatrixDimensions(int m_, int n_, int k_, int batch_ = 1) 
        : m(m_), n(n_), k(k_), batch_size(batch_) {}
    
    MatrixSizeClass getSizeClass() const {
        int max_dim = std::max({m, n, k});
        if (max_dim < 128) return MatrixSizeClass::SMALL;
        if (max_dim < 1024) return MatrixSizeClass::MEDIUM;
        if (max_dim < 4096) return MatrixSizeClass::LARGE;
        return MatrixSizeClass::HUGE;
    }
    
    long long getTotalElements() const {
        return static_cast<long long>(m) * n * k * batch_size;
    }
};

// GPU设备信息结构体
struct GPUInfo {
    GPUArchitecture architecture;
    int sm_count;           // SM数量
    int max_threads_per_sm; // 每SM最大线程数
    int max_warps_per_sm;   // 每SM最大warp数
    size_t shared_memory;   // 共享内存大小
    size_t l2_cache;        // L2缓存大小
    bool has_tensor_cores;  // 是否支持Tensor Core
    int tensor_core_version;// Tensor Core版本
    
    GPUInfo() : architecture(GPUArchitecture::VOLTA), sm_count(0),
                max_threads_per_sm(0), max_warps_per_sm(0),
                shared_memory(0), l2_cache(0), has_tensor_cores(false),
                tensor_core_version(0) {}
};

// 性能配置结构体
struct PerformanceConfig {
    MatrixSizeClass size_class;
    PrecisionType precision;
    bool use_tensor_cores;
    bool use_shared_memory;
    bool use_warp_operations;
    bool use_tma;
    bool use_thread_block_clusters;
    int block_size_x;
    int block_size_y;
    int warp_tile_m;
    int warp_tile_n;
    int warp_tile_k;
    
    PerformanceConfig() : size_class(MatrixSizeClass::SMALL),
                          precision(PrecisionType::FP32),
                          use_tensor_cores(false),
                          use_shared_memory(false),
                          use_warp_operations(false),
                          use_tma(false),
                          use_thread_block_clusters(false),
                          block_size_x(256),
                          block_size_y(1),
                          warp_tile_m(16),
                          warp_tile_n(16),
                          warp_tile_k(16) {}
};

// ==================== 智能选择算法 ====================

// 智能选择器类
class AdaptiveSelector {
public:
    AdaptiveSelector();
    ~AdaptiveSelector();
    
    // 检测GPU架构和能力
    bool detectGPUInfo(int device_id = 0);
    
    // 根据矩阵尺寸智能选择最优配置
    PerformanceConfig selectOptimalConfig(
        const MatrixDimensions& dims,
        PrecisionType requested_precision,
        size_t available_memory,
        bool enable_tensor_cores = true
    );
    
    // 动态性能预测
    float predictPerformance(
        const MatrixDimensions& dims,
        const PerformanceConfig& config
    );
    
    // 内存限制检查
    bool checkMemoryConstraints(
        const MatrixDimensions& dims,
        PrecisionType precision,
        size_t available_memory
    );
    
    // 精度自适应选择
    PrecisionType selectOptimalPrecision(
        const MatrixDimensions& dims,
        PrecisionType requested_precision,
        float accuracy_requirement
    );
    
    // 批处理大小优化
    int optimizeBatchSize(
        const MatrixDimensions& dims,
        size_t available_memory,
        int max_batch_size
    );
    
private:
    GPUInfo gpu_info_;
    std::vector<PerformanceConfig> cached_configs_;
    
    void initializeCachedConfigs();
    float calculateMemoryFootprint(
        const MatrixDimensions& dims,
        PrecisionType precision
    );
    MatrixSizeClass classifyMatrixSize(const MatrixDimensions& dims);
};

// ==================== 精度自适应系统 ====================

// 精度转换器类
class PrecisionAdapter {
public:
    PrecisionAdapter();
    ~PrecisionAdapter();
    
    // 自动选择最优精度
    PrecisionType selectBestPrecision(
        const MatrixDimensions& dims,
        PrecisionType requested,
        float accuracy_threshold = 0.99f
    );
    
    // 精度转换
    template<typename T>
    void convertPrecision(
        const T* input,
        T* output,
        int size,
        PrecisionType from,
        PrecisionType to
    );
    
    // 混合精度矩阵乘法
    cudaError_t mixedPrecisionGEMM(
        const void* A,
        const void* B,
        void* C,
        const MatrixDimensions& dims,
        PrecisionType a_precision,
        PrecisionType b_precision,
        PrecisionType c_precision,
        float alpha = 1.0f,
        float beta = 0.0f,
        cublasOperation_t trans_a = CUBLAS_OP_N,
        cublasOperation_t trans_b = CUBLAS_OP_N
    );
    
    // 动态精度调整
    bool adjustPrecisionDynamically(
        const MatrixDimensions& dims,
        float current_accuracy,
        float target_accuracy,
        PrecisionType& current_precision,
        PrecisionType& target_precision
    );
    
private:
    struct PrecisionStats {
        float accuracy;
        float speedup;
        size_t memory_reduction;
        
        PrecisionStats() : accuracy(1.0f), speedup(1.0f), memory_reduction(0) {}
    };
    
    std::vector<PrecisionStats> precision_stats_[5]; // 5种精度类型
    void initializePrecisionStats();
};

// ==================== 批处理优化 ====================

// 批处理器类
class BatchProcessor {
public:
    BatchProcessor();
    ~BatchProcessor();
    
    // 批处理矩阵乘法优化
    cudaError_t optimizedBatchGEMM(
        const void** A_array,
        const void** B_array,
        void** C_array,
        int batch_count,
        const MatrixDimensions& base_dims,
        PrecisionType precision,
        float alpha = 1.0f,
        float beta = 0.0f
    );
    
    // 自适应批大小调整
    int adaptBatchSize(
        const MatrixDimensions& dims,
        size_t available_memory,
        int current_batch_size,
        float memory_utilization_target = 0.8f
    );
    
    // 内存复用优化
    cudaError_t optimizeMemoryReuse(
        void** matrix_buffers,
        int buffer_count,
        size_t buffer_size,
        int& optimal_buffer_count
    );
    
    // 并行批处理调度
    cudaError_t scheduleParallelBatches(
        const std::vector<MatrixDimensions>& batch_dims,
        const std::vector<void*>& A_buffers,
        const std::vector<void*>& B_buffers,
        const std::vector<void*>& C_buffers,
        PrecisionType precision,
        int stream_count = 4
    );
    
private:
    struct BatchConfig {
        int batch_size;
        int stream_count;
        size_t memory_per_batch;
        float efficiency;
        
        BatchConfig() : batch_size(1), stream_count(1), memory_per_batch(0), efficiency(1.0f) {}
    };
    
    std::vector<BatchConfig> batch_configs_;
    void initializeBatchConfigs();
    
    cudaError_t executeSingleBatch(
        const void* A,
        const void* B,
        void* C,
        const MatrixDimensions& dims,
        PrecisionType precision,
        cudaStream_t stream
    );
};

// ==================== 主API接口 ====================

// 主要的矩阵乘法接口
class AdaptiveTensorCore {
public:
    AdaptiveTensorCore(int device_id = 0);
    ~AdaptiveTensorCore();
    
    // 初始化
    cudaError_t initialize();
    
    // 智能矩阵乘法
    cudaError_t smartGEMM(
        const void* A,
        const void* B,
        void* C,
        const MatrixDimensions& dims,
        PrecisionType precision = PrecisionType::FP16,
        float alpha = 1.0f,
        float beta = 0.0f,
        cublasOperation_t trans_a = CUBLAS_OP_N,
        cublasOperation_t trans_b = CUBLAS_OP_N
    );
    
    // 批处理智能矩阵乘法
    cudaError_t smartBatchGEMM(
        const void** A_array,
        const void** B_array,
        void** C_array,
        int batch_count,
        const MatrixDimensions& base_dims,
        PrecisionType precision = PrecisionType::FP16,
        float alpha = 1.0f,
        float beta = 0.0f
    );
    
    // 获取性能统计
    struct PerformanceStats {
        float execution_time_ms;
        float throughput_gflops;
        float memory_bandwidth_gbps;
        float tensor_core_utilization;
        float occupancy;
        size_t memory_used;
        
        PerformanceStats() : execution_time_ms(0), throughput_gflops(0),
                           memory_bandwidth_gbps(0), tensor_core_utilization(0),
                           occupancy(0), memory_used(0) {}
    };
    
    PerformanceStats getLastPerformanceStats() const {
        return last_performance_stats_;
    }
    
    // 性能调优
    cudaError_t tunePerformance(
        const MatrixDimensions& test_dims,
        PrecisionType test_precision,
        int tuning_iterations = 10
    );
    
    // 获取GPU信息
    const GPUInfo& getGPUInfo() const {
        return selector_.gpu_info_;
    }
    
    // 内存管理
    cudaError_t allocateMatrix(
        void** dev_ptr,
        const MatrixDimensions& dims,
        PrecisionType precision
    );
    
    cudaError_t freeMatrix(void* dev_ptr);
    
private:
    AdaptiveSelector selector_;
    PrecisionAdapter precision_adapter_;
    BatchProcessor batch_processor_;
    PerformanceStats last_performance_stats_;
    
    cudaStream_t compute_stream_;
    cublasHandle_t cublas_handle_;
    int device_id_;
    bool initialized_;
    
    // 内部辅助函数
    cudaError_t selectAndExecuteKernel(
        const void* A,
        const void* B,
        void* C,
        const MatrixDimensions& dims,
        const PerformanceConfig& config,
        cudaStream_t stream
    );
    
    void updatePerformanceStats(
        const MatrixDimensions& dims,
        cudaEvent_t start,
        cudaEvent_t end
    );
};

// ==================== 工具函数 ====================

// 工具函数命名空间
namespace Utils {
    // 获取GPU架构字符串
    std::string getArchitectureString(GPUArchitecture arch);
    
    // 获取精度类型字符串
    std::string getPrecisionString(PrecisionType precision);
    
    // 获取矩阵尺寸类字符串
    std::string getSizeClassString(MatrixSizeClass size_class);
    
    // 计算理论性能峰值
    float calculatePeakPerformance(
        const GPUInfo& gpu_info,
        PrecisionType precision
    );
    
    // 格式化内存大小
    std::string formatMemorySize(size_t bytes);
    
    // 格式化性能数字
    std::string formatPerformance(float gflops);
    
    // 检查CUDA错误
    #define CHECK_CUDA(call) \
        do { \
            cudaError_t err = call; \
            if (err != cudaSuccess) { \
                fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                        cudaGetErrorString(err)); \
                return err; \
            } \
        } while(0)
    
    // 检查cuBLAS错误
    #define CHECK_CUBLAS(call) \
        do { \
            cublasStatus_t status = call; \
            if (status != CUBLAS_STATUS_SUCCESS) { \
                fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, \
                        status); \
                return cudaErrorUnknown; \
            } \
        } while(0)
}

} // namespace AdaptiveTensorCore

#endif // ADAPTIVE_TENSOR_CORE_H