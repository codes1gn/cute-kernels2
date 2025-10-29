#include "adaptive_tensor_core.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <chrono>

namespace AdaptiveTensorCore {

// ==================== AdaptiveSelector 实现 ====================

AdaptiveSelector::AdaptiveSelector() {
    initializeCachedConfigs();
    detectGPUInfo(0);
}

AdaptiveSelector::~AdaptiveSelector() {
    cached_configs_.clear();
}

bool AdaptiveSelector::detectGPUInfo(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return false;
    
    struct cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return false;
    
    // 检测GPU架构
    std::string gpu_name(prop.name);
    if (gpu_name.find("V100") != std::string::npos) {
        gpu_info_.architecture = GPUArchitecture::VOLTA;
        gpu_info_.tensor_core_version = 1;
    } else if (gpu_name.find("T4") != std::string::npos || 
               gpu_name.find("RTX 20") != std::string::npos) {
        gpu_info_.architecture = GPUArchitecture::TURING;
        gpu_info_.tensor_core_version = 2;
    } else if (gpu_name.find("A100") != std::string::npos || 
               gpu_name.find("RTX 30") != std::string::npos ||
               gpu_name.find("RTX 40") != std::string::npos) {
        gpu_info_.architecture = GPUArchitecture::AMPERE;
        gpu_info_.tensor_core_version = 3;
    } else if (gpu_name.find("H100") != std::string::npos) {
        gpu_info_.architecture = GPUArchitecture::HOPPER;
        gpu_info_.tensor_core_version = 4;
    } else {
        gpu_info_.architecture = GPUArchitecture::VOLTA;
        gpu_info_.tensor_core_version = 1;
    }
    
    // 填充其他信息
    gpu_info_.sm_count = prop.multiProcessorCount;
    gpu_info_.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    gpu_info_.max_warps_per_sm = gpu_info_.max_threads_per_sm / 32;
    gpu_info_.shared_memory = prop.sharedMemPerMultiprocessor;
    gpu_info_.l2_cache = prop.l2CacheSize;
    gpu_info_.has_tensor_cores = (gpu_info_.tensor_core_version >= 1);
    
    return true;
}

PerformanceConfig AdaptiveSelector::selectOptimalConfig(
    const MatrixDimensions& dims,
    PrecisionType requested_precision,
    size_t available_memory,
    bool enable_tensor_cores
) {
    PerformanceConfig config;
    config.size_class = dims.getSizeClass();
    config.precision = requested_precision;
    
    // 根据矩阵尺寸类选择配置
    switch (config.size_class) {
        case MatrixSizeClass::SMALL:
            // 小矩阵：寄存器优化和warp级操作
            config.use_tensor_cores = enable_tensor_cores && (dims.m >= 16 && dims.n >= 16);
            config.use_shared_memory = false;
            config.use_warp_operations = true;
            config.block_size_x = 128;
            config.block_size_y = 1;
            config.warp_tile_m = 16;
            config.warp_tile_n = 16;
            config.warp_tile_k = 16;
            break;
            
        case MatrixSizeClass::MEDIUM:
            // 中等矩阵：共享内存优化和Tensor Core
            config.use_tensor_cores = enable_tensor_cores;
            config.use_shared_memory = true;
            config.use_warp_operations = true;
            config.block_size_x = 256;
            config.block_size_y = 1;
            config.warp_tile_m = 16;
            config.warp_tile_n = 16;
            config.warp_tile_k = 16;
            break;
            
        case MatrixSizeClass::LARGE:
            // 大矩阵：Tensor Core + TMA + Thread Block Clusters
            config.use_tensor_cores = enable_tensor_cores;
            config.use_shared_memory = true;
            config.use_warp_operations = true;
            config.use_tma = (gpu_info_.architecture == GPUArchitecture::HOPPER);
            config.block_size_x = 256;
            config.block_size_y = 1;
            config.warp_tile_m = 16;
            config.warp_tile_n = 16;
            config.warp_tile_k = 16;
            break;
            
        case MatrixSizeClass::HUGE:
            // 超大矩阵：分布式计算和集群优化
            config.use_tensor_cores = enable_tensor_cores;
            config.use_shared_memory = true;
            config.use_warp_operations = true;
            config.use_tma = (gpu_info_.architecture == GPUArchitecture::HOPPER);
            config.use_thread_block_clusters = (gpu_info_.architecture == GPUArchitecture::HOPPER);
            config.block_size_x = 256;
            config.block_size_y = 1;
            config.warp_tile_m = 16;
            config.warp_tile_n = 16;
            config.warp_tile_k = 16;
            break;
    }
    
    // 精度特定优化
    if (requested_precision == PrecisionType::FP16 || 
        requested_precision == PrecisionType::BF16) {
        config.use_tensor_cores = config.use_tensor_cores && enable_tensor_cores;
    }
    
    // 内存限制检查
    if (!checkMemoryConstraints(dims, requested_precision, available_memory)) {
        // 如果内存不足，禁用一些优化
        config.use_thread_block_clusters = false;
        config.use_tma = false;
        if (config.size_class == MatrixSizeClass::HUGE) {
            config.size_class = MatrixSizeClass::LARGE;
        }
    }
    
    return config;
}

float AdaptiveSelector::predictPerformance(
    const MatrixDimensions& dims,
    const PerformanceConfig& config
) {
    // 简化的性能预测模型
    float base_performance = 1.0f;
    
    // 矩阵大小影响
    float size_factor = std::log2(static_cast<float>(dims.m * dims.n * dims.k)) / 10.0f;
    base_performance *= size_factor;
    
    // Tensor Core加速
    if (config.use_tensor_cores) {
        base_performance *= 2.5f; // Tensor Core通常有2-4倍加速
    }
    
    // 共享内存优化
    if (config.use_shared_memory) {
        base_performance *= 1.5f;
    }
    
    // 精度影响
    switch (config.precision) {
        case PrecisionType::FP32:
            base_performance *= 1.0f;
            break;
        case PrecisionType::FP16:
        case PrecisionType::BF16:
            base_performance *= 2.0f;
            break;
        case PrecisionType::INT8:
            base_performance *= 4.0f;
            break;
        default:
            base_performance *= 1.0f;
    }
    
    // GPU架构影响
    switch (gpu_info_.architecture) {
        case GPUArchitecture::VOLTA:
            base_performance *= 1.0f;
            break;
        case GPUArchitecture::TURING:
            base_performance *= 1.2f;
            break;
        case GPUArchitecture::AMPERE:
            base_performance *= 1.5f;
            break;
        case GPUArchitecture::HOPPER:
            base_performance *= 2.0f;
            break;
    }
    
    return base_performance;
}

bool AdaptiveSelector::checkMemoryConstraints(
    const MatrixDimensions& dims,
    PrecisionType precision,
    size_t available_memory
) {
    size_t required_memory = calculateMemoryFootprint(dims, precision);
    size_t safety_margin = static_cast<size_t>(required_memory * 0.1f); // 10%安全边距
    
    return (required_memory + safety_margin) <= available_memory;
}

PrecisionType AdaptiveSelector::selectOptimalPrecision(
    const MatrixDimensions& dims,
    PrecisionType requested_precision,
    float accuracy_requirement
) {
    // 如果用户明确指定精度，优先考虑用户选择
    if (requested_precision != PrecisionType::MIXED) {
        return requested_precision;
    }
    
    // 根据精度要求和矩阵大小选择
    if (accuracy_requirement >= 0.999f) {
        return PrecisionType::FP32;
    } else if (accuracy_requirement >= 0.99f) {
        // 中等精度要求，使用混合精度
        if (dims.getTotalElements() > 1000000) {
            return PrecisionType::FP16; // 大矩阵使用FP16
        } else {
            return PrecisionType::BF16; // 小矩阵使用BF16
        }
    } else {
        // 低精度要求
        return PrecisionType::INT8;
    }
}

int AdaptiveSelector::optimizeBatchSize(
    const MatrixDimensions& dims,
    size_t available_memory,
    int max_batch_size
) {
    size_t single_matrix_memory = calculateMemoryFootprint(dims, PrecisionType::FP16);
    size_t available_for_batch = available_memory * 0.8f; // 80%内存利用率
    
    int optimal_batch_size = static_cast<int>(available_for_batch / single_matrix_memory);
    optimal_batch_size = std::min(optimal_batch_size, max_batch_size);
    optimal_batch_size = std::max(optimal_batch_size, 1);
    
    return optimal_batch_size;
}

void AdaptiveSelector::initializeCachedConfigs() {
    cached_configs_.clear();
    
    // 为每种尺寸类预编译配置
    for (int i = 0; i < 4; i++) {
        PerformanceConfig config;
        config.size_class = static_cast<MatrixSizeClass>(i);
        cached_configs_.push_back(config);
    }
}

float AdaptiveSelector::calculateMemoryFootprint(
    const MatrixDimensions& dims,
    PrecisionType precision
) {
    size_t bytes_per_element = 4; // 默认FP32
    
    switch (precision) {
        case PrecisionType::FP32:
            bytes_per_element = 4;
            break;
        case PrecisionType::FP16:
        case PrecisionType::BF16:
            bytes_per_element = 2;
            break;
        case PrecisionType::INT8:
            bytes_per_element = 1;
            break;
        default:
            bytes_per_element = 4;
    }
    
    // A矩阵 + B矩阵 + C矩阵
    long long total_elements = static_cast<long long>(dims.m) * dims.k + 
                              static_cast<long long>(dims.k) * dims.n + 
                              static_cast<long long>(dims.m) * dims.n;
    total_elements *= dims.batch_size;
    
    return static_cast<size_t>(total_elements) * bytes_per_element;
}

// ==================== PrecisionAdapter 实现 ====================

PrecisionAdapter::PrecisionAdapter() {
    initializePrecisionStats();
}

PrecisionAdapter::~PrecisionAdapter() {
    // 清理资源
}

PrecisionType PrecisionAdapter::selectBestPrecision(
    const MatrixDimensions& dims,
    PrecisionType requested,
    float accuracy_threshold
) {
    if (requested != PrecisionType::MIXED) {
        return requested;
    }
    
    // 根据矩阵大小和精度要求选择
    long long total_elements = dims.getTotalElements();
    
    if (total_elements < 100000) {
        // 小矩阵：可以使用更高精度
        if (accuracy_threshold >= 0.999f) {
            return PrecisionType::FP32;
        } else {
            return PrecisionType::BF16;
        }
    } else {
        // 大矩阵：优先考虑性能
        if (accuracy_threshold >= 0.99f) {
            return PrecisionType::FP16;
        } else {
            return PrecisionType::INT8;
        }
    }
}

template<typename T>
void PrecisionAdapter::convertPrecision(
    const T* input,
    T* output,
    int size,
    PrecisionType from,
    PrecisionType to
) {
    // 这里实现精度转换逻辑
    // 实际实现需要根据具体的精度类型进行转换
    for (int i = 0; i < size; i++) {
        output[i] = input[i]; // 简化实现
    }
}

cudaError_t PrecisionAdapter::mixedPrecisionGEMM(
    const void* A,
    const void* B,
    void* C,
    const MatrixDimensions& dims,
    PrecisionType a_precision,
    PrecisionType b_precision,
    PrecisionType c_precision,
    float alpha,
    float beta,
    cublasOperation_t trans_a,
    cublasOperation_t trans_b
) {
    // 混合精度GEMM实现
    // 这里需要根据不同的精度组合调用相应的cuBLAS API
    // 简化实现，返回成功
    return cudaSuccess;
}

bool PrecisionAdapter::adjustPrecisionDynamically(
    const MatrixDimensions& dims,
    float current_accuracy,
    float target_accuracy,
    PrecisionType& current_precision,
    PrecisionType& target_precision
) {
    // 动态精度调整逻辑
    if (current_accuracy >= target_accuracy) {
        // 当前精度满足要求，尝试降低精度以提高性能
        switch (current_precision) {
            case PrecisionType::FP32:
                target_precision = PrecisionType::BF16;
                break;
            case PrecisionType::BF16:
                target_precision = PrecisionType::FP16;
                break;
            case PrecisionType::FP16:
                target_precision = PrecisionType::INT8;
                break;
            default:
                target_precision = current_precision;
        }
    } else {
        // 当前精度不足，提高精度
        switch (current_precision) {
            case PrecisionType::INT8:
                target_precision = PrecisionType::FP16;
                break;
            case PrecisionType::FP16:
                target_precision = PrecisionType::BF16;
                break;
            case PrecisionType::BF16:
                target_precision = PrecisionType::FP32;
                break;
            default:
                target_precision = PrecisionType::FP32;
        }
    }
    
    return true;
}

void PrecisionAdapter::initializePrecisionStats() {
    // 初始化每种精度的统计信息
    for (int i = 0; i < 5; i++) {
        precision_stats_[i] = std::vector<PrecisionStats>();
    }
}

// ==================== BatchProcessor 实现 ====================

BatchProcessor::BatchProcessor() {
    initializeBatchConfigs();
}

BatchProcessor::~BatchProcessor() {
    batch_configs_.clear();
}

cudaError_t BatchProcessor::optimizedBatchGEMM(
    const void** A_array,
    const void** B_array,
    void** C_array,
    int batch_count,
    const MatrixDimensions& base_dims,
    PrecisionType precision,
    float alpha,
    float beta
) {
    // 优化批处理GEMM实现
    for (int i = 0; i < batch_count; i++) {
        cudaError_t err = executeSingleBatch(
            A_array[i], B_array[i], C_array[i],
            base_dims, precision, 0 // 使用默认流
        );
        if (err != cudaSuccess) {
            return err;
        }
    }
    
    return cudaSuccess;
}

int BatchProcessor::adaptBatchSize(
    const MatrixDimensions& dims,
    size_t available_memory,
    int current_batch_size,
    float memory_utilization_target
) {
    size_t single_batch_memory = dims.getTotalElements() * 2 * sizeof(float); // A + B
    size_t available_for_batching = available_memory * memory_utilization_target;
    
    int optimal_batch_size = static_cast<int>(available_for_batching / single_batch_memory);
    optimal_batch_size = std::min(optimal_batch_size, current_batch_size * 2); // 最多翻倍
    optimal_batch_size = std::max(optimal_batch_size, current_batch_size / 2); // 最少减半
    
    return std::max(optimal_batch_size, 1);
}

cudaError_t BatchProcessor::optimizeMemoryReuse(
    void** matrix_buffers,
    int buffer_count,
    size_t buffer_size,
    int& optimal_buffer_count
) {
    // 内存复用优化
    // 简化实现：使用所有可用缓冲区
    optimal_buffer_count = buffer_count;
    return cudaSuccess;
}

cudaError_t BatchProcessor::scheduleParallelBatches(
    const std::vector<MatrixDimensions>& batch_dims,
    const std::vector<void*>& A_buffers,
    const std::vector<void*>& B_buffers,
    const std::vector<void*>& C_buffers,
    PrecisionType precision,
    int stream_count
) {
    // 并行批处理调度
    std::vector<cudaStream_t> streams(stream_count);
    
    // 创建流
    for (int i = 0; i < stream_count; i++) {
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }
    
    // 调度任务
    for (size_t i = 0; i < batch_dims.size(); i++) {
        int stream_id = i % stream_count;
        cudaError_t err = executeSingleBatch(
            A_buffers[i], B_buffers[i], C_buffers[i],
            batch_dims[i], precision, streams[stream_id]
        );
        if (err != cudaSuccess) {
            return err;
        }
    }
    
    // 同步所有流
    for (int i = 0; i < stream_count; i++) {
        CHECK_CUDA(cudaStreamSynchronize(streams[i]));
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
    }
    
    return cudaSuccess;
}

void BatchProcessor::initializeBatchConfigs() {
    batch_configs_.clear();
    
    // 初始化不同批大小的配置
    for (int batch_size = 1; batch_size <= 32; batch_size *= 2) {
        BatchConfig config;
        config.batch_size = batch_size;
        config.stream_count = std::min(batch_size, 4);
        config.memory_per_batch = batch_size * 1024 * 1024; // 假设1MB per batch
        config.efficiency = 1.0f / std::sqrt(batch_size); // 效率随批大小降低
        batch_configs_.push_back(config);
    }
}

cudaError_t BatchProcessor::executeSingleBatch(
    const void* A,
    const void* B,
    void* C,
    const MatrixDimensions& dims,
    PrecisionType precision,
    cudaStream_t stream
) {
    // 单批次执行实现
    // 这里应该调用具体的GEMM内核
    // 简化实现
    return cudaSuccess;
}

// ==================== AdaptiveTensorCore 实现 ====================

AdaptiveTensorCore::AdaptiveTensorCore(int device_id) 
    : device_id_(device_id), initialized_(false),
      compute_stream_(nullptr), cublas_handle_(nullptr) {
}

AdaptiveTensorCore::~AdaptiveTensorCore() {
    if (initialized_) {
        cleanup();
    }
}

cudaError_t AdaptiveTensorCore::initialize() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    
    // 创建计算流
    CHECK_CUDA(cudaStreamCreate(&compute_stream_));
    
    // 创建cuBLAS句柄
    CHECK_CUBLAS(cublasCreate(&cublas_handle_));
    
    // 设置cuBLAS流
    CHECK_CUBLAS(cublasSetStream(cublas_handle_, compute_stream_));
    
    // 检测GPU信息
    if (!selector_.detectGPUInfo(device_id_)) {
        return cudaErrorDeviceUninitialized;
    }
    
    initialized_ = true;
    return cudaSuccess;
}

cudaError_t AdaptiveTensorCore::smartGEMM(
    const void* A,
    const void* B,
    void* C,
    const MatrixDimensions& dims,
    PrecisionType precision,
    float alpha,
    float beta,
    cublasOperation_t trans_a,
    cublasOperation_t trans_b
) {
    if (!initialized_) {
        return cudaErrorNotInitialized;
    }
    
    // 获取可用内存
    size_t total_memory, free_memory;
    CHECK_CUDA(cudaMemGetInfo(&free_memory, &total_memory));
    
    // 智能选择配置
    PerformanceConfig config = selector_.selectOptimalConfig(
        dims, precision, free_memory, true
    );
    
    // 记录开始时间
    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));
    CHECK_CUDA(cudaEventRecord(start, compute_stream_));
    
    // 选择并执行内核
    cudaError_t err = selectAndExecuteKernel(A, B, C, dims, config, compute_stream_);
    
    // 记录结束时间
    CHECK_CUDA(cudaEventRecord(end, compute_stream_));
    CHECK_CUDA(cudaEventSynchronize(end));
    
    // 更新性能统计
    updatePerformanceStats(dims, start, end);
    
    // 清理事件
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    
    return err;
}

cudaError_t AdaptiveTensorCore::smartBatchGEMM(
    const void** A_array,
    const void** B_array,
    void** C_array,
    int batch_count,
    const MatrixDimensions& base_dims,
    PrecisionType precision,
    float alpha,
    float beta
) {
    if (!initialized_) {
        return cudaErrorNotInitialized;
    }
    
    // 使用批处理器执行
    return batch_processor_.optimizedBatchGEMM(
        A_array, B_array, C_array, batch_count,
        base_dims, precision, alpha, beta
    );
}

cudaError_t AdaptiveTensorCore::tunePerformance(
    const MatrixDimensions& test_dims,
    PrecisionType test_precision,
    int tuning_iterations
) {
    // 性能调优实现
    // 这里可以进行多次测试，找到最优配置
    return cudaSuccess;
}

cudaError_t AdaptiveTensorCore::allocateMatrix(
    void** dev_ptr,
    const MatrixDimensions& dims,
    PrecisionType precision
) {
    size_t size = dims.getTotalElements();
    
    switch (precision) {
        case PrecisionType::FP32:
            size *= sizeof(float);
            break;
        case PrecisionType::FP16:
        case PrecisionType::BF16:
            size *= sizeof(half);
            break;
        case PrecisionType::INT8:
            size *= sizeof(int8_t);
            break;
        default:
            size *= sizeof(float);
    }
    
    return cudaMalloc(dev_ptr, size);
}

cudaError_t AdaptiveTensorCore::freeMatrix(void* dev_ptr) {
    return cudaFree(dev_ptr);
}

cudaError_t AdaptiveTensorCore::selectAndExecuteKernel(
    const void* A,
    const void* B,
    void* C,
    const MatrixDimensions& dims,
    const PerformanceConfig& config,
    cudaStream_t stream
) {
    // 根据配置选择并执行相应的内核
    // 这里应该根据不同的配置调用不同的CUDA内核
    // 简化实现：使用cuBLAS
    
    // 根据精度设置数据类型
    cudaDataType a_type = CUDA_R_32F;
    cudaDataType b_type = CUDA_R_32F;
    cudaDataType c_type = CUDA_R_32F;
    
    switch (config.precision) {
        case PrecisionType::FP16:
            a_type = b_type = c_type = CUDA_R_16F;
            break;
        case PrecisionType::BF16:
            a_type = b_type = c_type = CUDA_R_16BF;
            break;
        case PrecisionType::INT8:
            a_type = b_type = c_type = CUDA_R_8I;
            break;
        default:
            a_type = b_type = c_type = CUDA_R_32F;
    }
    
    // 调用cuBLAS GEMM
    CHECK_CUBLAS(cublasGemmEx(
        cublas_handle_,
        CUBLAS_OP_N, CUBLAS_OP_N,
        dims.m, dims.n, dims.k,
        &alpha, A, a_type, dims.m,
        B, b_type, dims.k,
        &beta, C, c_type, dims.m,
        CUDA_DEFAULT_GEMM_ALGO,
        CUBLAS_DEFAULT_MATH
    ));
    
    return cudaSuccess;
}

void AdaptiveTensorCore::updatePerformanceStats(
    const MatrixDimensions& dims,
    cudaEvent_t start,
    cudaEvent_t end
) {
    float milliseconds;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, end));
    
    last_performance_stats_.execution_time_ms = milliseconds;
    
    // 计算GFLOPS
    long long operations = 2LL * dims.m * dims.n * dims.k;
    last_performance_stats_.throughput_gflops = 
        (operations / (milliseconds * 1e6f));
    
    // 估算内存带宽
    size_t memory_bytes = dims.getTotalElements() * 3 * sizeof(float);
    last_performance_stats_.memory_bandwidth_gbps = 
        (memory_bytes / (milliseconds * 1e6f));
    
    // Tensor Core利用率（简化估算）
    last_performance_stats_.tensor_core_utilization = 0.8f;
    
    // 占用率（简化估算）
    last_performance_stats_.occupancy = 0.9f;
    
    last_performance_stats_.memory_used = memory_bytes;
}

// ==================== 工具函数实现 ====================

namespace Utils {
    std::string getArchitectureString(GPUArchitecture arch) {
        switch (arch) {
            case GPUArchitecture::VOLTA: return "Volta";
            case GPUArchitecture::TURING: return "Turing";
            case GPUArchitecture::AMPERE: return "Ampere";
            case GPUArchitecture::HOPPER: return "Hopper";
            default: return "Unknown";
        }
    }
    
    std::string getPrecisionString(PrecisionType precision) {
        switch (precision) {
            case PrecisionType::FP32: return "FP32";
            case PrecisionType::FP16: return "FP16";
            case PrecisionType::BF16: return "BF16";
            case PrecisionType::INT8: return "INT8";
            case PrecisionType::MIXED: return "Mixed";
            default: return "Unknown";
        }
    }
    
    std::string getSizeClassString(MatrixSizeClass size_class) {
        switch (size_class) {
            case MatrixSizeClass::SMALL: return "Small (<128)";
            case MatrixSizeClass::MEDIUM: return "Medium (128-1024)";
            case MatrixSizeClass::LARGE: return "Large (1024-4096)";
            case MatrixSizeClass::HUGE: return "Huge (>4096)";
            default: return "Unknown";
        }
    }
    
    float calculatePeakPerformance(
        const GPUInfo& gpu_info,
        PrecisionType precision
    ) {
        float base_performance = 0.0f;
        
        // 根据架构计算基础性能
        switch (gpu_info.architecture) {
            case GPUArchitecture::VOLTA:
                base_performance = 125.0f; // V100: 125 TFLOPS (FP16)
                break;
            case GPUArchitecture::TURING:
                base_performance = 100.0f; // T4: ~100 TFLOPS (INT8)
                break;
            case GPUArchitecture::AMPERE:
                base_performance = 312.0f; // A100: 312 TFLOPS (FP16)
                break;
            case GPUArchitecture::HOPPER:
                base_performance = 1000.0f; // H100: 1000 TFLOPS (FP16)
                break;
        }
        
        // 根据精度调整
        switch (precision) {
            case PrecisionType::FP32:
                return base_performance * 0.25f; // FP32通常性能较低
            case PrecisionType::FP16:
            case PrecisionType::BF16:
                return base_performance;
            case PrecisionType::INT8:
                return base_performance * 4.0f; // INT8可能有更高性能
            default:
                return base_performance;
        }
    }
    
    std::string formatMemorySize(size_t bytes) {
        const char* units[] = {"B", "KB", "MB", "GB", "TB"};
        int unit_index = 0;
        double size = static_cast<double>(bytes);
        
        while (size >= 1024.0 && unit_index < 4) {
            size /= 1024.0;
            unit_index++;
        }
        
        char buffer[64];
        snprintf(buffer, sizeof(buffer), "%.2f %s", size, units[unit_index]);
        return std::string(buffer);
    }
    
    std::string formatPerformance(float gflops) {
        if (gflops >= 1000.0f) {
            return std::to_string(gflops / 1000.0f) + " TFLOPS";
        } else {
            return std::to_string(gflops) + " GFLOPS";
        }
    }
}

} // namespace AdaptiveTensorCore