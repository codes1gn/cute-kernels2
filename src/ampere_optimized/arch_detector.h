#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace AmpereOptimized {

// GPU架构枚举
enum class GPUArchitecture {
    UNKNOWN,
    PASCAL,    // GP100, GP102, GP104, GP106, GP107, GP108
    VOLTA,     // GV100, TU102, TU104, TU106, TU107, TU108
    TURING,    // TU102, TU104, TU106, TU117
    AMPERE,    // GA100, GA102, GA103, GA104, GA106, GA107, GA108
    ADA,       // AD102, AD103, AD104, AD106, AD107, AD108
    HOPPER     // GH100
};

// 架构特性检测
struct GPUFeatures {
    bool supports_tensor_cores;
    bool supports_async_copy;
    bool supports_warp_shuffle;
    bool supports_cooperative_groups;
    bool supports_unified_memory;
    bool supports_multi_process;
    int tensor_core_version;  // 0=none, 1=first_gen, 2=second_gen, 3=third_gen
    size_t l2_cache_size;
    int max_smem_per_block;
    int max_registers_per_block;
    int max_threads_per_multiprocessor;
    int multiprocessor_count;
    int memory_clock_rate;
    int core_clock_rate;
};

// 性能配置
struct PerformanceConfig {
    int optimal_block_size;
    int optimal_grid_size;
    int shared_memory_config;
    int preferred_cache_config;
    int memory_coalescing_factor;
    bool use_l2_cache_promotion;
    bool use_async_copy;
    bool use_tensor_cores;
};

// 架构检测器
class ArchitectureDetector {
private:
    int device_id_;
    cudaDeviceProp device_prop_;
    GPUArchitecture architecture_;
    GPUFeatures features_;
    PerformanceConfig config_;

public:
    explicit ArchitectureDetector(int device_id = 0);
    ~ArchitectureDetector() = default;

    // 禁用拷贝和赋值
    ArchitectureDetector(const ArchitectureDetector&) = delete;
    ArchitectureDetector& operator=(const ArchitectureDetector&) = delete;

    // 检测方法
    void detect();
    GPUArchitecture detectArchitecture();
    GPUFeatures detectFeatures();
    PerformanceConfig optimizeConfiguration();
    
    // 获取器
    GPUArchitecture getArchitecture() const { return architecture_; }
    const GPUFeatures& getFeatures() const { return features_; }
    const PerformanceConfig& getConfig() const { return config_; }
    const cudaDeviceProp& getDeviceProp() const { return device_prop_; }
    
    // 工具方法
    std::string getArchitectureName() const;
    std::string getArchitectureVersion() const;
    bool isAmpereOrNewer() const;
    bool isVoltaOrNewer() const;
    bool supportsOptimizations(int min_major, int min_minor = 0) const;
    
    // 性能分析
    double estimateMemoryBandwidth() const;
    double estimateComputeThroughput() const;
    size_t getOptimalChunkSize() const;
    
    // 建议
    std::vector<std::string> getOptimizationRecommendations() const;
    std::string getDetailedReport() const;
};

// 便利函数
namespace detector {
    // 获取默认检测器实例
    ArchitectureDetector& getDefault();
    
    // 快速检测GPU架构
    GPUArchitecture getCurrentArchitecture(int device_id = 0);
    
    // 检查是否支持特定优化
    bool supportsAsyncCopy(int device_id = 0);
    bool supportsTensorCores(int device_id = 0);
    bool supportsCooperativeGroups(int device_id = 0);
    
    // 获取优化配置
    PerformanceConfig getOptimalConfig(int device_id = 0);
}

// 内联实现

inline ArchitectureDetector::ArchitectureDetector(int device_id) 
    : device_id_(device_id), architecture_(GPUArchitecture::UNKNOWN) {
    detect();
}

inline void ArchitectureDetector::detect() {
    cudaGetDeviceProperties(&device_prop_, device_id_);
    architecture_ = detectArchitecture();
    features_ = detectFeatures();
    config_ = optimizeConfiguration();
}

inline GPUArchitecture ArchitectureDetector::detectArchitecture() {
    int major = device_prop_.major;
    int minor = device_prop_.minor;
    
    switch (major) {
        case 6: return GPUArchitecture::PASCAL;
        case 7:
            if (minor == 0) return GPUArchitecture::VOLTA;
            else if (minor >= 5) return GPUArchitecture::TURING;
            else return GPUArchitecture::VOLTA;
        case 8:
            if (minor == 0) return GPUArchitecture::AMPERE;
            else if (minor >= 6) return GPUArchitecture::ADA;
            else return GPUArchitecture::AMPERE;
        case 9:
            return GPUArchitecture::HOPPER;
        default:
            return GPUArchitecture::UNKNOWN;
    }
}

inline GPUFeatures ArchitectureDetector::detectFeatures() {
    GPUFeatures features;
    int major = device_prop_.major;
    int minor = device_prop_.minor;
    
    // Tensor Core支持
    features.supports_tensor_cores = (major >= 7);
    if (major == 7 && minor == 0) features.tensor_core_version = 1; // Volta
    else if (major == 7 && minor >= 5) features.tensor_core_version = 2; // Turing
    else if (major == 8) features.tensor_core_version = 3; // Ampere
    else if (major >= 9) features.tensor_core_version = 3; // Hopper
    else features.tensor_core_version = 0;
    
    // 异步拷贝支持 (Ampere+)
    features.supports_async_copy = (major >= 8);
    
    // Warp shuffle支持 (Volta+)
    features.supports_warp_shuffle = (major >= 7);
    
    // Cooperative Groups支持
    features.supports_cooperative_groups = (major >= 7);
    
    // 统一内存支持
    features.supports_unified_memory = (major >= 6);
    
    // 多进程支持
    features.supports_multi_process = (major >= 6);
    
    // L2缓存大小
    if (major == 8) features.l2_cache_size = 40 * 1024 * 1024; // 40MB Ampere
    else if (major == 7 && minor == 0) features.l2_cache_size = 6 * 1024 * 1024; // 6MB Volta
    else if (major == 7 && minor >= 5) features.l2_cache_size = 4 * 1024 * 1024; // 4MB Turing
    else features.l2_cache_size = 2 * 1024 * 1024; // 2MB default
    
    // 其他硬件参数
    features.max_smem_per_block = device_prop_.sharedMemPerBlock;
    features.max_registers_per_block = device_prop_.regsPerBlock;
    features.max_threads_per_multiprocessor = device_prop_.maxThreadsPerMultiProcessor;
    features.multiprocessor_count = device_prop_.multiProcessorCount;
    features.memory_clock_rate = device_prop_.memoryClockRate;
    features.core_clock_rate = device_prop_.clockRate;
    
    return features;
}

inline PerformanceConfig ArchitectureDetector::optimizeConfiguration() {
    PerformanceConfig config;
    
    // 根据架构优化配置
    if (architecture_ == GPUArchitecture::AMPERE) {
        config.optimal_block_size = 1024;
        config.optimal_grid_size = device_prop_.multiProcessorCount * 4;
        config.shared_memory_config = cudaSharedMemBankSizeEightByte;
        config.preferred_cache_config = cudaCacheModePreferL1;
        config.memory_coalescing_factor = 1;
        config.use_l2_cache_promotion = true;
        config.use_async_copy = true;
        config.use_tensor_cores = true;
    } else if (architecture_ == GPUArchitecture::VOLTA) {
        config.optimal_block_size = 1024;
        config.optimal_grid_size = device_prop_.multiProcessorCount * 4;
        config.shared_memory_config = cudaSharedMemBankSizeFourByte;
        config.preferred_cache_config = cudaCacheModePreferEqual;
        config.memory_coalescing_factor = 1;
        config.use_l2_cache_promotion = false;
        config.use_async_copy = false;
        config.use_tensor_cores = true;
    } else {
        // 通用配置
        config.optimal_block_size = 256;
        config.optimal_grid_size = device_prop_.multiProcessorCount * 2;
        config.shared_memory_config = cudaSharedMemBankSizeFourByte;
        config.preferred_cache_config = cudaCacheModePreferNone;
        config.memory_coalescing_factor = 1;
        config.use_l2_cache_promotion = false;
        config.use_async_copy = false;
        config.use_tensor_cores = false;
    }
    
    return config;
}

inline std::string ArchitectureDetector::getArchitectureName() const {
    switch (architecture_) {
        case GPUArchitecture::PASCAL: return "Pascal";
        case GPUArchitecture::VOLTA: return "Volta";
        case GPUArchitecture::TURING: return "Turing";
        case GPUArchitecture::AMPERE: return "Ampere";
        case GPUArchitecture::ADA: return "Ada Lovelace";
        case GPUArchitecture::HOPPER: return "Hopper";
        default: return "Unknown";
    }
}

inline std::string ArchitectureDetector::getArchitectureVersion() const {
    return std::to_string(device_prop_.major) + "." + std::to_string(device_prop_.minor);
}

inline bool ArchitectureDetector::isAmpereOrNewer() const {
    return (device_prop_.major > 8) || 
           (device_prop_.major == 8 && device_prop_.minor >= 0);
}

inline bool ArchitectureDetector::isVoltaOrNewer() const {
    return device_prop_.major >= 7;
}

inline bool ArchitectureDetector::supportsOptimizations(int min_major, int min_minor) const {
    return (device_prop_.major > min_major) ||
           (device_prop_.major == min_major && device_prop_.minor >= min_minor);
}

inline double ArchitectureDetector::estimateMemoryBandwidth() const {
    return (device_prop_.memoryClockRate * 1000.0 * 2.0 * device_prop_.memoryBusWidth) / 8.0;
}

inline double ArchitectureDetector::estimateComputeThroughput() const {
    return device_prop_.multiProcessorCount * device_prop_.maxThreadsPerMultiProcessor * 
           (device_prop_.clockRate * 1000.0) / 1e9;
}

inline size_t ArchitectureDetector::getOptimalChunkSize() const {
    // 基于L2缓存大小计算最优chunk大小
    return features_.l2_cache_size / 4; // 使用1/4的L2缓存
}

inline std::vector<std::string> ArchitectureDetector::getOptimizationRecommendations() const {
    std::vector<std::string> recommendations;
    
    if (isAmpereOrNewer()) {
        recommendations.push_back("使用异步拷贝 (async copy) 优化内存访问");
        recommendations.push_back("利用第三代Tensor Core进行向量化操作");
        recommendations.push_back("启用L2缓存感知优化");
        recommendations.push_back("使用warp shuffle指令加速数据交换");
    }
    
    if (isVoltaOrNewer()) {
        recommendations.push_back("使用Cooperative Groups进行细粒度并行");
        recommendations.push_back("利用warp级原语优化同步");
    }
    
    if (features_.supports_tensor_cores) {
        recommendations.push_back("使用Tensor Core进行矩阵运算优化");
    }
    
    recommendations.push_back("启用共享内存bank conflict优化");
    recommendations.push_back("使用内存预取技术");
    recommendations.push_back("实施流水线执行策略");
    
    return recommendations;
}

inline std::string ArchitectureDetector::getDetailedReport() const {
    std::string report = "=== Ampere架构优化报告 ===\n";
    report += "GPU架构: " + getArchitectureName() + " (" + getArchitectureVersion() + ")\n";
    report += "设备名称: " + std::string(device_prop_.name) + "\n";
    report += "多处理器数量: " + std::to_string(features_.multiprocessor_count) + "\n";
    report += "L2缓存大小: " + std::to_string(features_.l2_cache_size / 1024 / 1024) + " MB\n";
    report += "内存带宽: " + std::to_string(estimateMemoryBandwidth() / 1e9) + " GB/s\n";
    report += "计算吞吐量: " + std::to_string(estimateComputeThroughput()) + " GFLOPS\n";
    
    report += "\n=== 支持的特性 ===\n";
    report += "Tensor Core: " + std::string(features_.supports_tensor_cores ? "是" : "否") + 
              " (版本 " + std::to_string(features_.tensor_core_version) + ")\n";
    report += "异步拷贝: " + std::string(features_.supports_async_copy ? "是" : "否") + "\n";
    report += "Warp Shuffle: " + std::string(features_.supports_warp_shuffle ? "是" : "否") + "\n";
    report += "Cooperative Groups: " + std::string(features_.supports_cooperative_groups ? "是" : "否") + "\n";
    
    report += "\n=== 优化配置 ===\n";
    report += "最优块大小: " + std::to_string(config_.optimal_block_size) + "\n";
    report += "最优网格大小: " + std::to_string(config_.optimal_grid_size) + "\n";
    report += "最优Chunk大小: " + std::to_string(getOptimalChunkSize() / 1024 / 1024) + " MB\n";
    
    return report;
}

// 便利函数实现
inline ArchitectureDetector& detector::getDefault() {
    static ArchitectureDetector default_detector;
    return default_detector;
}

inline GPUArchitecture detector::getCurrentArchitecture(int device_id) {
    ArchitectureDetector detector(device_id);
    return detector.getArchitecture();
}

inline bool detector::supportsAsyncCopy(int device_id) {
    ArchitectureDetector detector(device_id);
    return detector.getFeatures().supports_async_copy;
}

inline bool detector::supportsTensorCores(int device_id) {
    ArchitectureDetector detector(device_id);
    return detector.getFeatures().supports_tensor_cores;
}

inline bool detector::supportsCooperativeGroups(int device_id) {
    ArchitectureDetector detector(device_id);
    return detector.getFeatures().supports_cooperative_groups;
}

inline PerformanceConfig detector::getOptimalConfig(int device_id) {
    ArchitectureDetector detector(device_id);
    return detector.getConfig();
}

} // namespace AmpereOptimized
