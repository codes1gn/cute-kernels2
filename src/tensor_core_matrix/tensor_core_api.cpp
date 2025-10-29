#include "tensor_core_api.h"
#include "tensor_core_version_manager.h"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <map>

namespace tensor_core {

// 全局变量定义
std::string TensorCoreAPI::current_version_ = "";
size_t TensorCoreAPI::memory_limit_ = 0;
float TensorCoreAPI::performance_target_ = 0.0f;
bool TensorCoreAPI::detailed_logging_ = false;
std::string TensorCoreAPI::last_error_ = "";

// ==================== 初始化和清理 ====================

cudaError_t TensorCoreAPI::initialize() {
    try {
        // 初始化CUDA
        cudaError_t error = cudaSetDevice(0);
        if (error != cudaSuccess) {
            set_error("CUDA设备初始化失败: " + std::string(cudaGetErrorString(error)));
            return error;
        }
        
        // 初始化版本管理器
        auto& version_manager = version_manager::TensorCoreVersionManager::get_instance();
        error = version_manager.initialize();
        if (error != cudaSuccess) {
            set_error("版本管理器初始化失败: " + std::string(cudaGetErrorString(error)));
            return error;
        }
        
        // 注册内置版本
        register_builtin_versions();
        
        // 自动检测并选择最优版本
        auto gpu_info = version_manager::ArchitectureDetector::detect_current_gpu();
        if (gpu_info.major_sm >= 7) {
            SelectionCriteria criteria(1024, 1024, 1024); // 默认尺寸
            criteria.arch = detect_optimal_architecture_from_gpu(gpu_info);
            current_version_ = select_optimal_version(criteria);
        }
        
        Logger::info("TensorCoreAPI", "初始化完成，当前版本: " + current_version_);
        return cudaSuccess;
        
    } catch (const std::exception& e) {
        set_error("初始化异常: " + std::string(e.what()));
        return cudaErrorUnknown;
    }
}

cudaError_t TensorCoreAPI::shutdown() {
    try {
        auto& version_manager = version_manager::TensorCoreVersionManager::get_instance();
        cudaError_t error = version_manager.shutdown();
        
        if (error != cudaSuccess) {
            set_error("关闭失败: " + std::string(cudaGetErrorString(error)));
        }
        
        clear_error();
        return error;
        
    } catch (const std::exception& e) {
        set_error("关闭异常: " + std::string(e.what()));
        return cudaErrorUnknown;
    }
}

// ==================== 版本管理 ====================

std::vector<VersionInfo> TensorCoreAPI::get_available_versions() {
    auto& registry = version_manager::VersionRegistry::get_instance();
    return registry.get_all_versions();
}

VersionInfo TensorCoreAPI::get_version_info(const std::string& version_id) {
    auto& registry = version_manager::VersionRegistry::get_instance();
    return registry.get_version_info(version_id);
}

std::string TensorCoreAPI::select_optimal_version(const SelectionCriteria& criteria) {
    try {
        auto& selector = version_manager::IntelligentSelector::get_instance();
        std::string version = selector.select_optimal_version(criteria);
        
        if (version.empty()) {
            set_error("未找到兼容的版本");
            return "";
        }
        
        Logger::info("TensorCoreAPI", "选择版本: " + version);
        return version;
        
    } catch (const std::exception& e) {
        set_error("版本选择异常: " + std::string(e.what()));
        return "";
    }
}

std::vector<std::string> TensorCoreAPI::recommend_versions(const SelectionCriteria& criteria, int count) {
    try {
        auto& selector = version_manager::IntelligentSelector::get_instance();
        return selector.rank_versions(criteria, count);
        
    } catch (const std::exception& e) {
        set_error("版本推荐异常: " + std::string(e.what()));
        return {};
    }
}

// ==================== 矩阵乘法接口 ====================

cudaError_t TensorCoreAPI::matrix_multiply(
    const std::string& version_id,
    const void* A, const void* B, void* C,
    int m, int n, int k,
    PrecisionType precision,
    cudaStream_t stream) {
    
    try {
        // 参数验证
        if (!A || !B || !C) {
            set_error("输入指针不能为空");
            return cudaErrorInvalidValue;
        }
        
        if (m <= 0 || n <= 0 || k <= 0) {
            set_error("矩阵维度必须为正数");
            return cudaErrorInvalidValue;
        }
        
        // 检查内存要求
        size_t required_memory = estimate_memory_requirement(m, n, k, precision);
        if (memory_limit_ > 0 && required_memory > memory_limit_) {
            set_error("内存需求超过限制: " + std::to_string(required_memory) + " > " + std::to_string(memory_limit_));
            return cudaErrorMemoryAllocation;
        }
        
        // 执行矩阵乘法
        auto& version_manager = version_manager::TensorCoreVersionManager::get_instance();
        cudaError_t error = version_manager.execute_matrix_multiply(
            version_id, A, B, C, m, n, k, precision, stream);
        
        if (error != cudaSuccess) {
            set_error("矩阵乘法执行失败: " + std::string(cudaGetErrorString(error)));
        }
        
        return error;
        
    } catch (const std::exception& e) {
        set_error("矩阵乘法异常: " + std::string(e.what()));
        return cudaErrorUnknown;
    }
}

cudaError_t TensorCoreAPI::matrix_multiply_async(
    const std::string& version_id,
    const void* A, const void* B, void* C,
    int m, int n, int k,
    PrecisionType precision,
    cudaStream_t stream) {
    
    // 异步版本实际上和同步版本相同，因为CUDA内核启动就是异步的
    return matrix_multiply(version_id, A, B, C, m, n, k, precision, stream);
}

// ==================== 性能测试接口 ====================

PerformanceMetrics TensorCoreAPI::benchmark_version(
    const std::string& version_id,
    const MatrixDims& dims,
    PrecisionType precision,
    int iterations) {
    
    try {
        auto& evaluator = version_manager::PerformanceEvaluator::get_instance();
        auto result = evaluator.benchmark_version(version_id, dims, precision, iterations);
        
        PerformanceMetrics metrics;
        metrics.tflops = result.metrics.tflops;
        metrics.bandwidth_gb_s = result.metrics.bandwidth_gb_s;
        metrics.latency_ms = result.metrics.latency_ms;
        metrics.occupancy = result.metrics.occupancy;
        metrics.power_watts = result.metrics.power_watts;
        metrics.memory_usage = result.metrics.memory_usage;
        
        return metrics;
        
    } catch (const std::exception& e) {
        set_error("基准测试异常: " + std::string(e.what()));
        return PerformanceMetrics{};
    }
}

std::vector<PerformanceMetrics> TensorCoreAPI::benchmark_all_versions(
    const MatrixDims& dims,
    PrecisionType precision,
    int iterations) {
    
    try {
        auto& evaluator = version_manager::PerformanceEvaluator::get_instance();
        auto results = evaluator.benchmark_all_versions(dims, precision, iterations);
        
        std::vector<PerformanceMetrics> metrics_list;
        for (const auto& result : results) {
            PerformanceMetrics metrics;
            metrics.tflops = result.metrics.tflops;
            metrics.bandwidth_gb_s = result.metrics.bandwidth_gb_s;
            metrics.latency_ms = result.metrics.latency_ms;
            metrics.occupancy = result.metrics.occupancy;
            metrics.power_watts = result.metrics.power_watts;
            metrics.memory_usage = result.metrics.memory_usage;
            metrics_list.push_back(metrics);
        }
        
        return metrics_list;
        
    } catch (const std::exception& e) {
        set_error("批量基准测试异常: " + std::string(e.what()));
        return {};
    }
}

// ==================== 配置管理 ====================

void TensorCoreAPI::set_memory_limit(size_t bytes) {
    memory_limit_ = bytes;
    Logger::info("TensorCoreAPI", "设置内存限制: " + std::to_string(bytes) + " bytes");
}

void TensorCoreAPI::set_performance_target(float target_tflops) {
    performance_target_ = target_tflops;
    Logger::info("TensorCoreAPI", "设置性能目标: " + std::to_string(target_tflops) + " TFLOPS");
}

void TensorCoreAPI::enable_detailed_logging(bool enable) {
    detailed_logging_ = enable;
    version_manager::Logger::set_log_level(enable ? 
        version_manager::Logger::LogLevel::DEBUG : 
        version_manager::Logger::LogLevel::INFO);
}

// ==================== 错误处理 ====================

const char* TensorCoreAPI::get_last_error() {
    return last_error_.c_str();
}

void TensorCoreAPI::clear_error() {
    last_error_.clear();
}

// ==================== 私有辅助函数 ====================

void TensorCoreAPI::set_error(const std::string& error) {
    last_error_ = error;
    version_manager::Logger::error("TensorCoreAPI", error);
}

void TensorCoreAPI::register_builtin_versions() {
    auto& registry = version_manager::VersionRegistry::get_instance();
    
    // Ampere FP16版本
    VersionInfo ampere_fp16;
    ampere_fp16.id = "ampere_fp16";
    ampere_fp16.name = "Ampere FP16 Optimized";
    ampere_fp16.description = "针对Ampere架构优化的FP16矩阵乘法实现";
    ampere_fp16.arch = ArchitectureType::AMPERE;
    ampere_fp16.precision = PrecisionType::FP16;
    ampere_fp16.supports_tma = false;
    ampere_fp16.supports_clusters = false;
    ampere_fp16.optimal_sizes = {
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096)
    };
    registry.register_version(ampere_fp16);
    
    // Ampere BF16版本
    VersionInfo ampere_bf16;
    ampere_bf16.id = "ampere_bf16";
    ampere_bf16.name = "Ampere BF16 Optimized";
    ampere_bf16.description = "针对Ampere架构优化的BF16矩阵乘法实现";
    ampere_bf16.arch = ArchitectureType::AMPERE;
    ampere_bf16.precision = PrecisionType::BF16;
    ampere_bf16.supports_tma = false;
    ampere_bf16.supports_clusters = false;
    ampere_bf16.optimal_sizes = {
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096)
    };
    registry.register_version(ampere_bf16);
    
#if __CUDA_ARCH__ >= 900
    // Hopper FP8 + TMA版本
    VersionInfo hopper_fp8_tma;
    hopper_fp8_tma.id = "hopper_fp8_tma";
    hopper_fp8_tma.name = "Hopper FP8 with TMA";
    hopper_fp8_tma.description = "Hopper架构的FP8矩阵乘法，使用TMA加速";
    hopper_fp8_tma.arch = ArchitectureType::HOPPER;
    hopper_fp8_tma.precision = PrecisionType::FP8;
    hopper_fp8_tma.supports_tma = true;
    hopper_fp8_tma.supports_clusters = true;
    hopper_fp8_tma.optimal_sizes = {
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096),
        MatrixDims(8192, 8192, 8192)
    };
    registry.register_version(hopper_fp8_tma);
    
    // Hopper Clusters版本
    VersionInfo hopper_clusters;
    hopper_clusters.id = "hopper_clusters";
    hopper_clusters.name = "Hopper Thread Block Clusters";
    hopper_clusters.description = "使用Thread Block Clusters的大规模矩阵乘法";
    hopper_clusters.arch = ArchitectureType::HOPPER;
    hopper_clusters.precision = PrecisionType::FP16;
    hopper_clusters.supports_tma = true;
    hopper_clusters.supports_clusters = true;
    hopper_clusters.optimal_sizes = {
        MatrixDims(4096, 4096, 4096),
        MatrixDims(8192, 8192, 8192),
        MatrixDims(16384, 16384, 16384)
    };
    registry.register_version(hopper_clusters);
#endif
    
    // INT8量化版本
    VersionInfo int8_quantized;
    int8_quantized.id = "int8_quantized";
    int8_quantized.name = "INT8 Quantized";
    int8_quantized.description = "INT8量化矩阵乘法，适用于推理场景";
    int8_quantized.arch = ArchitectureType::AUTO;
    int8_quantized.precision = PrecisionType::INT8;
    int8_quantized.supports_tma = false;
    int8_quantized.supports_clusters = false;
    int8_quantized.optimal_sizes = {
        MatrixDims(512, 512, 512),
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048)
    };
    registry.register_version(int8_quantized);
    
    // 流水线优化版本
    VersionInfo pipelined;
    pipelined.id = "pipelined";
    pipelined.name = "Pipelined Optimized";
    pipelined.description = "使用流水线技术优化的通用矩阵乘法";
    pipelined.arch = ArchitectureType::AUTO;
    pipelined.precision = PrecisionType::AUTO;
    pipelined.supports_tma = false;
    pipelined.supports_clusters = false;
    pipelined.optimal_sizes = {
        MatrixDims(1024, 1024, 1024),
        MatrixDims(2048, 2048, 2048),
        MatrixDims(4096, 4096, 4096)
    };
    registry.register_version(pipelined);
    
    Logger::info("TensorCoreAPI", "已注册 " + std::to_string(registry.get_all_versions().size()) + " 个内置版本");
}

ArchitectureType TensorCoreAPI::detect_optimal_architecture_from_gpu(const version_manager::ArchitectureDetector::GPUInfo& gpu_info) {
    if (gpu_info.major_sm == 9) {
        return ArchitectureType::HOPPER;
    } else if (gpu_info.major_sm == 8) {
        return ArchitectureType::AMPERE;
    } else if (gpu_info.major_sm == 7 && gpu_info.minor_sm == 5) {
        return ArchitectureType::TURING;
    } else if (gpu_info.major_sm == 7) {
        return ArchitectureType::VOLTA;
    }
    return ArchitectureType::AUTO;
}

size_t TensorCoreAPI::estimate_memory_requirement(int m, int n, int k, PrecisionType precision) {
    size_t element_size = 4; // 默认4字节
    
    switch (precision) {
        case PrecisionType::FP32:
            element_size = 4;
            break;
        case PrecisionType::FP16:
        case PrecisionType::BF16:
            element_size = 2;
            break;
        case PrecisionType::FP8:
        case PrecisionType::INT8:
            element_size = 1;
            break;
        default:
            element_size = 4;
            break;
    }
    
    // 估算内存使用：A + B + C + 临时缓冲区
    size_t size_a = static_cast<size_t>(m) * k * element_size;
    size_t size_b = static_cast<size_t>(k) * n * element_size;
    size_t size_c = static_cast<size_t>(m) * n * 4; // 结果总是float
    size_t temp_buffer = size_a + size_b; // 临时缓冲区
    
    return size_a + size_b + size_c + temp_buffer;
}

// ==================== C接口实现 ====================

extern "C" {
    
    int tensor_core_initialize() {
        auto error = TensorCoreAPI::initialize();
        return (error == cudaSuccess) ? 0 : 1;
    }
    
    int tensor_core_shutdown() {
        auto error = TensorCoreAPI::shutdown();
        return (error == cudaSuccess) ? 0 : 1;
    }
    
    int tensor_core_gemm(
        const void* A, const void* B, void* C,
        int m, int n, int k,
        int precision_type,
        int arch_type) {
        
        PrecisionType precision = static_cast<PrecisionType>(precision_type);
        ArchitectureType arch = static_cast<ArchitectureType>(arch_type);
        
        SelectionCriteria criteria(m, n, k);
        criteria.precision = precision;
        criteria.arch = arch;
        
        std::string version = TensorCoreAPI::select_optimal_version(criteria);
        if (version.empty()) {
            return 1; // 错误
        }
        
        auto error = TensorCoreAPI::matrix_multiply(version, A, B, C, m, n, k, precision);
        return (error == cudaSuccess) ? 0 : 1;
    }
    
    int tensor_core_gemm_async(
        const void* A, const void* B, void* C,
        int m, int n, int k,
        int precision_type,
        int arch_type,
        cudaStream_t stream) {
        
        PrecisionType precision = static_cast<PrecisionType>(precision_type);
        ArchitectureType arch = static_cast<ArchitectureType>(arch_type);
        
        SelectionCriteria criteria(m, n, k);
        criteria.precision = precision;
        criteria.arch = arch;
        
        std::string version = TensorCoreAPI::select_optimal_version(criteria);
        if (version.empty()) {
            return 1; // 错误
        }
        
        auto error = TensorCoreAPI::matrix_multiply_async(version, A, B, C, m, n, k, precision, stream);
        return (error == cudaSuccess) ? 0 : 1;
    }
    
    double tensor_core_benchmark(
        int m, int n, int k,
        int precision_type,
        int iterations) {
        
        PrecisionType precision = static_cast<PrecisionType>(precision_type);
        MatrixDims dims(m, n, k);
        
        auto& registry = version_manager::VersionRegistry::get_instance();
        auto versions = registry.get_all_versions();
        
        if (versions.empty()) {
            return 0.0;
        }
        
        // 使用第一个可用版本进行基准测试
        auto metrics = TensorCoreAPI::benchmark_version(versions[0].id, dims, precision, iterations);
        return metrics.tflops;
    }
    
    int tensor_core_get_version_count() {
        auto versions = TensorCoreAPI::get_available_versions();
        return static_cast<int>(versions.size());
    }
    
    int tensor_core_get_version_info(int index, char* name, int name_len) {
        auto versions = TensorCoreAPI::get_available_versions();
        
        if (index < 0 || index >= static_cast<int>(versions.size())) {
            return 0; // 索引无效
        }
        
        std::string version_name = versions[index].name;
        if (static_cast<int>(version_name.size()) >= name_len) {
            return 0; // 缓冲区太小
        }
        
        strcpy(name, version_name.c_str());
        return 1; // 成功
    }
    
    int tensor_core_select_version(const char* criteria) {
        // 简化的版本选择实现
        auto versions = TensorCoreAPI::get_available_versions();
        if (versions.empty()) {
            return 0;
        }
        
        // 返回第一个版本的ID
        // 实际实现应该解析criteria字符串
        return 1;
    }
    
    const char* tensor_core_get_last_error() {
        return TensorCoreAPI::get_last_error();
    }
    
    void tensor_core_clear_error() {
        TensorCoreAPI::clear_error();
    }
    
} // extern "C"

} // namespace tensor_core