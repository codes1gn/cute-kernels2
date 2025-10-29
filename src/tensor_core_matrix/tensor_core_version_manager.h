#pragma once

#include "tensor_core_api.h"
#include <map>
#include <vector>
#include <memory>
#include <functional>
#include <chrono>

namespace tensor_core {
namespace version_manager {

// 版本注册表
class VersionRegistry {
public:
    static VersionRegistry& get_instance();
    
    // 版本注册
    bool register_version(const VersionInfo& version_info);
    bool unregister_version(const std::string& version_id);
    void clear_all_versions();
    
    // 版本查询
    std::vector<VersionInfo> get_all_versions() const;
    VersionInfo get_version_info(const std::string& version_id) const;
    std::vector<VersionInfo> get_versions_by_arch(ArchitectureType arch) const;
    std::vector<VersionInfo> get_versions_by_precision(PrecisionType precision) const;
    
    // 版本验证
    bool is_version_registered(const std::string& version_id) const;
    bool validate_version_compatibility(const std::string& version_id, const SelectionCriteria& criteria) const;
    
private:
    VersionRegistry() = default;
    std::map<std::string, VersionInfo> versions_;
};

// GPU架构检测器
class ArchitectureDetector {
public:
    struct GPUInfo {
        int device_id;
        std::string name;
        std::string architecture;
        int major_sm;
        int minor_sm;
        size_t total_memory;
        int multiprocessor_count;
        int max_threads_per_block;
        int max_threads_per_sm;
        bool has_tensor_cores;
        bool has_sparse_tensor_cores;
        bool supports_tma;
        bool supports_clusters;
    };
    
    static GPUInfo detect_current_gpu();
    static std::vector<GPUInfo> detect_all_gpus();
    static bool is_ampere_architecture(const GPUInfo& gpu);
    static bool is_hopper_architecture(const GPUInfo& gpu);
    static bool is_supported_architecture(const GPUInfo& gpu);
    
private:
    static GPUInfo parse_cuda_device_properties(cudaDeviceProp& prop);
};

// 智能版本选择器
class IntelligentSelector {
public:
    struct SelectionContext {
        ArchitectureDetector::GPUInfo gpu_info;
        SelectionCriteria criteria;
        std::map<std::string, float> version_scores;
        std::chrono::system_clock::time_point timestamp;
    };
    
    static std::string select_optimal_version(const SelectionCriteria& criteria);
    static std::vector<std::string> rank_versions(const SelectionCriteria& criteria, int count = 5);
    
    // 评分函数
    static float calculate_compatibility_score(const VersionInfo& version, const SelectionCriteria& criteria);
    static float calculate_performance_score(const VersionInfo& version, const SelectionCriteria& criteria);
    static float calculate_memory_score(const VersionInfo& version, const SelectionCriteria& criteria);
    
private:
    static float score_architecture_match(const VersionInfo& version, const SelectionCriteria& criteria);
    static float score_precision_match(const VersionInfo& version, const SelectionCriteria& criteria);
    static float score_dimension_match(const VersionInfo& version, const SelectionCriteria& criteria);
    static float score_feature_match(const VersionInfo& version, const SelectionCriteria& criteria);
};

// 性能评估器
class PerformanceEvaluator {
public:
    struct BenchmarkResult {
        std::string version_id;
        PerformanceMetrics metrics;
        std::chrono::system_clock::time_point timestamp;
        bool is_valid;
        std::string error_message;
    };
    
    static BenchmarkResult benchmark_version(
        const std::string& version_id,
        const MatrixDims& dims,
        PrecisionType precision,
        int iterations
    );
    
    static std::vector<BenchmarkResult> benchmark_all_versions(
        const MatrixDims& dims,
        PrecisionType precision,
        int iterations
    );
    
    // 性能预测
    static PerformanceMetrics predict_performance(
        const std::string& version_id,
        const MatrixDims& dims,
        PrecisionType precision
    );
    
private:
    static void warmup_cuda();
    static float measure_gflops(const std::string& version_id, const MatrixDims& dims, PrecisionType precision);
    static float measure_memory_bandwidth(const std::string& version_id, const MatrixDims& dims);
    static float measure_latency(const std::string& version_id, const MatrixDims& dims, PrecisionType precision);
};

// 版本切换管理器
class VersionSwitchManager {
public:
    struct SwitchContext {
        std::string from_version;
        std::string to_version;
        std::chrono::system_clock::time_point switch_time;
        SwitchReason reason;
        bool is_rollback;
        bool success;
        std::string error_message;
    };
    
    enum class SwitchReason {
        PERFORMANCE_DEGRADATION,
        MEMORY_PRESSURE,
        ERROR_OCCURRED,
        USER_REQUEST,
        ADAPTIVE_OPTIMIZATION,
        ARCHITECTURE_CHANGE
    };
    
    static bool switch_version(const std::string& target_version, SwitchReason reason = SwitchReason::USER_REQUEST);
    static bool rollback_version(const std::string& fallback_version);
    static std::vector<std::string> get_fallback_chain(const std::string& current_version);
    
    // 回调管理
    static void register_switch_callback(std::function<void(const SwitchContext&)> callback);
    static void register_rollback_callback(std::function<void(const std::string&)> callback);
    
    // 状态查询
    static std::string get_current_version();
    static std::vector<SwitchContext> get_switch_history();
    static bool is_switch_in_progress();
    
private:
    static std::string current_version_;
    static bool switch_in_progress_;
    static std::vector<SwitchContext> switch_history_;
    static std::vector<std::function<void(const SwitchContext&)>> switch_callbacks_;
    static std::vector<std::function<void(const std::string&)>> rollback_callbacks_;
    
    static bool validate_switch_safety(const std::string& from_version, const std::string& to_version);
    static void notify_switch_callbacks(const SwitchContext& context);
};

// 内存管理器
class MemoryManager {
public:
    struct MemoryConfig {
        size_t total_memory;
        size_t free_memory;
        size_t reserved_memory;
        size_t peak_usage;
        size_t shared_memory_per_block;
        size_t optimal_alignment;
    };
    
    static MemoryConfig get_memory_configuration();
    static bool check_memory_requirements(size_t required_bytes);
    static void reserve_memory(size_t bytes);
    static void release_reserved_memory();
    static size_t get_available_memory();
    
    // 内存优化
    static void optimize_memory_layout(size_t size, void** ptr);
    static void deoptimize_memory_layout(void* ptr);
    
private:
    static size_t reserved_memory_;
    static std::map<void*, size_t> allocated_blocks_;
};

// 错误处理器
class ErrorHandler {
public:
    struct ErrorContext {
        std::string error_type;
        std::string error_message;
        std::string version_id;
        std::chrono::system_clock::time_point timestamp;
        std::map<std::string, std::string> context_info;
    };
    
    enum class ErrorType {
        VERSION_NOT_FOUND,
        INCOMPATIBLE_ARCHITECTURE,
        INSUFFICIENT_MEMORY,
        KERNEL_LAUNCH_FAILED,
        PERFORMANCE_DEGRADATION,
        UNKNOWN_ERROR
    };
    
    static void handle_error(ErrorType type, const std::string& message, const std::string& version_id = "");
    static void handle_cuda_error(cudaError_t error, const std::string& operation);
    static void handle_performance_issue(const std::string& version_id, float actual_performance, float expected_performance);
    
    // 恢复策略
    static bool attempt_recovery(const ErrorContext& context);
    static std::vector<std::string> get_recovery_strategies(ErrorType type);
    
    // 错误统计
    static std::map<ErrorType, int> get_error_statistics();
    static void clear_error_statistics();
    
    // 回调管理
    static void register_error_callback(std::function<void(const ErrorContext&)> callback);
    
private:
    static std::map<ErrorType, int> error_statistics_;
    static std::vector<std::function<void(const ErrorContext&)>> error_callbacks_;
    
    static std::string error_type_to_string(ErrorType type);
    static ErrorType cuda_error_to_error_type(cudaError_t error);
};

// 性能监控器
class PerformanceMonitor {
public:
    struct RealTimeMetrics {
        std::chrono::system_clock::time_point timestamp;
        float current_gflops;
        float current_memory_bandwidth;
        float gpu_utilization;
        float memory_utilization;
        float temperature;
        float power_consumption;
        std::map<int, float> sm_utilization;
    };
    
    struct MonitoringConfig {
        bool enable_real_time_monitoring;
        std::chrono::seconds monitoring_interval;
        float performance_threshold;
        float temperature_threshold;
        bool enable_alerts;
    };
    
    static void start_monitoring(const MonitoringConfig& config = MonitoringConfig{});
    static void stop_monitoring();
    static RealTimeMetrics get_current_metrics();
    static std::vector<RealTimeMetrics> get_metrics_history(std::chrono::seconds duration);
    
    // 告警设置
    static void set_performance_alert(float threshold, std::function<void(float)> callback);
    static void set_temperature_alert(float threshold, std::function<void(float)> callback);
    
private:
    static bool monitoring_active_;
    static MonitoringConfig config_;
    static std::vector<RealTimeMetrics> metrics_history_;
    static std::function<void(float)> performance_alert_callback_;
    static std::function<void(float)> temperature_alert_callback_;
    
    static void collect_metrics();
    static float read_gpu_utilization();
    static float read_temperature();
    static float read_power_consumption();
};

// 配置管理器
class ConfigManager {
public:
    struct SystemConfig {
        bool enable_auto_version_selection;
        bool enable_performance_monitoring;
        bool enable_auto_fallback;
        bool enable_detailed_logging;
        float performance_threshold;
        size_t memory_limit_mb;
        std::chrono::seconds monitoring_interval;
        std::string log_file_path;
        LogLevel log_level;
    };
    
    static SystemConfig load_config(const std::string& config_file_path);
    static bool save_config(const SystemConfig& config, const std::string& config_file_path);
    static SystemConfig get_default_config();
    static bool validate_config(const SystemConfig& config);
    
    // 动态配置
    static void set_config_value(const std::string& key, const std::string& value);
    static std::string get_config_value(const std::string& key);
    static void reload_config();
    
private:
    static SystemConfig current_config_;
    static std::string config_file_path_;
    
    static SystemConfig parse_config_file(const std::string& file_path);
    static void write_config_file(const SystemConfig& config, const std::string& file_path);
};

// 日志系统
class Logger {
public:
    enum class LogLevel {
        TRACE,
        DEBUG,
        INFO,
        WARNING,
        ERROR,
        CRITICAL
    };
    
    static void initialize(const std::string& log_file_path, LogLevel min_level = LogLevel::INFO);
    static void log(LogLevel level, const std::string& component, const std::string& message);
    static void trace(const std::string& component, const std::string& message);
    static void debug(const std::string& component, const std::string& message);
    static void info(const std::string& component, const std::string& message);
    static void warning(const std::string& component, const std::string& message);
    static void error(const std::string& component, const std::string& message);
    static void critical(const std::string& component, const std::string& message);
    
    static void set_log_level(LogLevel level);
    static void enable_file_logging(bool enable);
    static void enable_console_logging(bool enable);
    
private:
    static LogLevel current_log_level_;
    static bool file_logging_enabled_;
    static bool console_logging_enabled_;
    static std::string log_file_path_;
    
    static std::string format_log_message(LogLevel level, const std::string& component, const std::string& message);
    static void write_to_file(const std::string& formatted_message);
    static void write_to_console(const std::string& formatted_message);
};

// 主管理器类
class TensorCoreVersionManager {
public:
    static TensorCoreVersionManager& get_instance();
    
    // 初始化和清理
    cudaError_t initialize();
    cudaError_t shutdown();
    
    // 主要接口
    std::string select_optimal_version(const SelectionCriteria& criteria);
    cudaError_t execute_matrix_multiply(
        const std::string& version_id,
        const void* A, const void* B, void* C,
        int m, int n, int k,
        PrecisionType precision,
        cudaStream_t stream
    );
    PerformanceMetrics benchmark_version(
        const std::string& version_id,
        const MatrixDims& dims,
        PrecisionType precision,
        int iterations
    );
    
    // 配置管理
    void set_config(const SystemConfig& config);
    SystemConfig get_config() const;
    
    // 状态查询
    std::string get_current_version() const;
    std::vector<VersionInfo> get_available_versions() const;
    bool is_version_loaded(const std::string& version_id) const;
    
private:
    TensorCoreVersionManager() = default;
    SystemConfig config_;
    bool initialized_;
    std::string current_version_;
    
    // 内部组件
    VersionRegistry& registry_;
    ArchitectureDetector& detector_;
    IntelligentSelector& selector_;
    PerformanceEvaluator& evaluator_;
    VersionSwitchManager& switcher_;
    MemoryManager& memory_;
    ErrorHandler& error_handler_;
    PerformanceMonitor& monitor_;
    ConfigManager& config_manager_;
    Logger& logger_;
};

} // namespace version_manager
} // namespace tensor_core/*
 * Tensor Core版本管理头文件
 * 负责架构检测、版本选择和配置管理
 */

#ifndef TENSOR_CORE_VERSION_MANAGER_H
#define TENSOR_CORE_VERSION_MANAGER_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// =============================================================================
// 架构定义和枚举
// =============================================================================

/**
 * Tensor Core架构类型
 */
typedef enum {
    TENSOR_CORE_AUTO = 0,      // 自动检测架构
    TENSOR_CORE_VOLTA,         // 第一代 (Volta)
    TENSOR_CORE_TURING,        // 第二代 (Turing)
    TENSOR_CORE_AMPERE,        // 第三代 (Ampere)
    TENSOR_CORE_HOPPER,        // 第四代 (Hopper)
    TENSOR_CORE_CLUSTER        // Thread Block Clusters
} TensorCoreArchitecture;

/**
 * 数据精度类型
 */
typedef enum {
    PRECISION_FP32 = 0,        // 32位浮点
    PRECISION_FP16,            // 16位浮点
    PRECISION_FP8,             // 8位浮点 (仅Hopper支持)
    PRECISION_INT8,            // 8位整数
    PRECISION_INT4             // 4位整数
} TensorCorePrecision;

/**
 * Tensor Core配置结构
 */
typedef struct {
    int tile_m;                // M维度tile大小
    int tile_n;                // N维度tile大小
    int tile_k;                // K维度tile大小
    int block_size;            // 线程块大小
    int shared_memory_size;    // 共享内存大小
    int warp_size;             // Warp大小
    bool use_tma;              // 是否使用TMA (Hopper特性)
    bool use_clusters;         // 是否使用Clusters
} TensorCoreConfig;

// =============================================================================
// 架构检测和版本管理函数
// =============================================================================

/**
 * 检测当前GPU的Tensor Core架构
 * @return TensorCoreArchitecture 检测到的架构类型
 */
static inline TensorCoreArchitecture detect_tensor_core_architecture() {
    int device;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return TENSOR_CORE_AUTO;
    }
    
    cudaDeviceProp prop;
    error = cudaGetDeviceProperties(&prop, device);
    if (error != cudaSuccess) {
        return TENSOR_CORE_AUTO;
    }
    
    // 根据Compute Capability判断架构
    if (prop.major == 7 && prop.minor == 0) {
        return TENSOR_CORE_VOLTA;
    } else if (prop.major == 7 && prop.minor == 5) {
        return TENSOR_CORE_TURING;
    } else if (prop.major == 8) {
        return TENSOR_CORE_AMPERE;
    } else if (prop.major == 9) {
        return TENSOR_CORE_HOPPER;
    }
    
    return TENSOR_CORE_AUTO;
}

/**
 * 获取架构名称字符串
 * @param architecture 架构类型
 * @return const char* 架构名称
 */
static inline const char* get_architecture_name(TensorCoreArchitecture architecture) {
    switch (architecture) {
        case TENSOR_CORE_AUTO:      return "Auto";
        case TENSOR_CORE_VOLTA:     return "Volta";
        case TENSOR_CORE_TURING:    return "Turing";
        case TENSOR_CORE_AMPERE:    return "Ampere";
        case TENSOR_CORE_HOPPER:    return "Hopper";
        case TENSOR_CORE_CLUSTER:   return "Clusters";
        default:                    return "Unknown";
    }
}

/**
 * 获取精度名称字符串
 * @param precision 精度类型
 * @return const char* 精度名称
 */
static inline const char* get_precision_name(TensorCorePrecision precision) {
    switch (precision) {
        case PRECISION_FP32:    return "FP32";
        case PRECISION_FP16:    return "FP16";
        case PRECISION_FP8:     return "FP8";
        case PRECISION_INT8:    return "INT8";
        case PRECISION_INT4:    return "INT4";
        default:                return "Unknown";
    }
}

/**
 * 检查架构是否支持指定精度
 * @param architecture 架构类型
 * @param precision 精度类型
 * @return bool 是否支持
 */
static inline bool is_precision_supported(TensorCoreArchitecture architecture, TensorCorePrecision precision) {
    switch (precision) {
        case PRECISION_FP32:
            return true; // 所有架构都支持
        case PRECISION_FP16:
            return architecture >= TENSOR_CORE_VOLTA;
        case PRECISION_FP8:
            return architecture >= TENSOR_CORE_HOPPER;
        case PRECISION_INT8:
            return architecture >= TENSOR_CORE_TURING;
        case PRECISION_INT4:
            return architecture >= TENSOR_CORE_AMPERE;
        default:
            return false;
    }
}

/**
 * 获取架构的默认配置
 * @param architecture 架构类型
 * @param config 输出配置结构
 * @return cudaError_t 错误码
 */
static inline cudaError_t get_default_config(TensorCoreArchitecture architecture, TensorCoreConfig* config) {
    if (!config) return cudaErrorInvalidValue;
    
    // 设置默认值
    config->tile_m = 16;
    config->tile_n = 16;
    config->tile_k = 16;
    config->block_size = 256;
    config->shared_memory_size = 48 * 1024; // 48KB
    config->warp_size = 32;
    config->use_tma = false;
    config->use_clusters = false;
    
    // 根据架构调整配置
    switch (architecture) {
        case TENSOR_CORE_VOLTA:
        case TENSOR_CORE_TURING:
            config->tile_m = 16;
            config->tile_n = 16;
            config->tile_k = 16;
            config->block_size = 128;
            config->shared_memory_size = 24 * 1024;
            break;
            
        case TENSOR_CORE_AMPERE:
            config->tile_m = 16;
            config->tile_n = 16;
            config->tile_k = 16;
            config->block_size = 256;
            config->shared_memory_size = 32 * 1024;
            break;
            
        case TENSOR_CORE_HOPPER:
            config->tile_m = 16;
            config->tile_n = 16;
            config->tile_k = 16;
            config->block_size = 512;
            config->shared_memory_size = 48 * 1024;
            config->use_tma = true;
            break;
            
        case TENSOR_CORE_CLUSTER:
            config->tile_m = 16;
            config->tile_n = 16;
            config->tile_k = 16;
            config->block_size = 512;
            config->shared_memory_size = 48 * 1024;
            config->use_tma = true;
            config->use_clusters = true;
            break;
            
        default:
            break;
    }
    
    return cudaSuccess;
}

/**
 * 根据矩阵维度优化配置
 * @param M 矩阵A的行数
 * @param N 矩阵B的列数
 * @param K 矩阵A的列数/矩阵B的行数
 * @param precision 数据精度
 * @param config 输入输出配置结构
 */
static inline void optimize_config_for_size(int M, int N, int K, TensorCorePrecision precision, TensorCoreConfig* config) {
    if (!config) return;
    
    // 根据矩阵大小调整tile大小
    long long total_elements = (long long)M * N * K;
    
    if (total_elements < 1000000) { // 小矩阵
        config->tile_m = 8;
        config->tile_n = 8;
        config->tile_k = 8;
        config->block_size = 128;
    } else if (total_elements < 100000000) { // 中等矩阵
        config->tile_m = 16;
        config->tile_n = 16;
        config->tile_k = 16;
        config->block_size = 256;
    } else { // 大矩阵
        config->tile_m = 16;
        config->tile_n = 16;
        config->tile_k = 16;
        config->block_size = 512;
    }
    
    // 根据精度调整共享内存
    switch (precision) {
        case PRECISION_FP32:
            config->shared_memory_size = 64 * 1024;
            break;
        case PRECISION_FP16:
            config->shared_memory_size = 32 * 1024;
            break;
        case PRECISION_FP8:
            config->shared_memory_size = 24 * 1024;
            break;
        case PRECISION_INT8:
            config->shared_memory_size = 16 * 1024;
            break;
        case PRECISION_INT4:
            config->shared_memory_size = 12 * 1024;
            break;
    }
}

/**
 * 获取架构性能特性
 * @param architecture 架构类型
 * @param max_flops 输出最大FLOPS
 * @param memory_bandwidth 输出内存带宽
 * @param tensor_core_count 输出Tensor Core数量
 */
static inline void get_architecture_specs(TensorCoreArchitecture architecture, 
                                         float* max_flops, 
                                         float* memory_bandwidth, 
                                         int* tensor_core_count) {
    if (max_flops) *max_flops = 0.0f;
    if (memory_bandwidth) *memory_bandwidth = 0.0f;
    if (tensor_core_count) *tensor_core_count = 0;
    
    switch (architecture) {
        case TENSOR_CORE_VOLTA:
            if (max_flops) *max_flops = 125.0f; // TFLOPS
            if (memory_bandwidth) *memory_bandwidth = 900.0f; // GB/s
            if (tensor_core_count) *tensor_core_count = 640;
            break;
            
        case TENSOR_CORE_TURING:
            if (max_flops) *max_flops = 130.0f;
            if (memory_bandwidth) *memory_bandwidth = 672.0f;
            if (tensor_core_count) *tensor_core_count = 544;
            break;
            
        case TENSOR_CORE_AMPERE:
            if (max_flops) *max_flops = 312.0f;
            if (memory_bandwidth) *memory_bandwidth = 1555.0f;
            if (tensor_core_count) *tensor_core_count = 10752;
            break;
            
        case TENSOR_CORE_HOPPER:
            if (max_flops) *max_flops = 989.0f;
            if (memory_bandwidth) *memory_bandwidth = 3000.0f;
            if (tensor_core_count) *tensor_core_count = 16896;
            break;
            
        case TENSOR_CORE_CLUSTER:
            if (max_flops) *max_flops = 989.0f;
            if (memory_bandwidth) *memory_bandwidth = 3000.0f;
            if (tensor_core_count) *tensor_core_count = 16896;
            break;
            
        default:
            break;
    }
}

/**
 * 打印架构信息
 * @param architecture 架构类型
 */
static inline void print_architecture_info(TensorCoreArchitecture architecture) {
    printf("Tensor Core架构信息:\n");
    printf("  架构: %s\n", get_architecture_name(architecture));
    
    float max_flops, memory_bandwidth;
    int tensor_core_count;
    get_architecture_specs(architecture, &max_flops, &memory_bandwidth, &tensor_core_count);
    
    printf("  最大性能: %.1f TFLOPS\n", max_flops);
    printf("  内存带宽: %.1f GB/s\n", memory_bandwidth);
    printf("  Tensor Core数量: %d\n", tensor_core_count);
    
    printf("  支持的精度: ");
    bool first = true;
    for (int p = PRECISION_FP32; p <= PRECISION_INT4; p++) {
        if (is_precision_supported(architecture, (TensorCorePrecision)p)) {
            if (!first) printf(", ");
            printf("%s", get_precision_name((TensorCorePrecision)p));
            first = false;
        }
    }
    printf("\n");
}

#endif // TENSOR_CORE_VERSION_MANAGER_H