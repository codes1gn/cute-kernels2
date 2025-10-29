#include "tensor_core_version_manager.h"
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>

namespace tensor_core {
namespace version_manager {

// ==================== VersionRegistry 实现 ====================

VersionRegistry& VersionRegistry::get_instance() {
    static VersionRegistry instance;
    return instance;
}

bool VersionRegistry::register_version(const VersionInfo& version_info) {
    if (versions_.find(version_info.id) != versions_.end()) {
        return false; // 版本已存在
    }
    
    versions_[version_info.id] = version_info;
    return true;
}

bool VersionRegistry::unregister_version(const std::string& version_id) {
    auto it = versions_.find(version_id);
    if (it != versions_.end()) {
        versions_.erase(it);
        return true;
    }
    return false;
}

void VersionRegistry::clear_all_versions() {
    versions_.clear();
}

std::vector<VersionInfo> VersionRegistry::get_all_versions() const {
    std::vector<VersionInfo> result;
    for (const auto& pair : versions_) {
        result.push_back(pair.second);
    }
    return result;
}

VersionInfo VersionRegistry::get_version_info(const std::string& version_id) const {
    auto it = versions_.find(version_id);
    if (it != versions_.end()) {
        return it->second;
    }
    return VersionInfo{}; // 返回空版本信息
}

std::vector<VersionInfo> VersionRegistry::get_versions_by_arch(ArchitectureType arch) const {
    std::vector<VersionInfo> result;
    for (const auto& pair : versions_) {
        if (pair.second.arch == arch || pair.second.arch == ArchitectureType::AUTO) {
            result.push_back(pair.second);
        }
    }
    return result;
}

std::vector<VersionInfo> VersionRegistry::get_versions_by_precision(PrecisionType precision) const {
    std::vector<VersionInfo> result;
    for (const auto& pair : versions_) {
        if (pair.second.precision == precision || pair.second.precision == PrecisionType::AUTO) {
            result.push_back(pair.second);
        }
    }
    return result;
}

bool VersionRegistry::is_version_registered(const std::string& version_id) const {
    return versions_.find(version_id) != versions_.end();
}

bool VersionRegistry::validate_version_compatibility(const std::string& version_id, const SelectionCriteria& criteria) const {
    auto version_info = get_version_info(version_id);
    
    // 检查架构兼容性
    if (criteria.arch != ArchitectureType::AUTO && 
        version_info.arch != ArchitectureType::AUTO &&
        version_info.arch != criteria.arch) {
        return false;
    }
    
    // 检查精度兼容性
    if (criteria.precision != PrecisionType::AUTO &&
        version_info.precision != PrecisionType::AUTO &&
        version_info.precision != criteria.precision) {
        return false;
    }
    
    // 检查TMA支持
    if (criteria.enable_tma && !version_info.supports_tma) {
        return false;
    }
    
    // 检查集群支持
    if (criteria.enable_clusters && !version_info.supports_clusters) {
        return false;
    }
    
    return true;
}

// ==================== ArchitectureDetector 实现 ====================

ArchitectureDetector::GPUInfo ArchitectureDetector::detect_current_gpu() {
    int device;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return GPUInfo{};
    }
    
    cudaDeviceProp prop;
    error = cudaGetDeviceProperties(&prop, device);
    if (error != cudaSuccess) {
        return GPUInfo{};
    }
    
    return parse_cuda_device_properties(prop);
}

std::vector<ArchitectureDetector::GPUInfo> ArchitectureDetector::detect_all_gpus() {
    int num_devices;
    cudaError_t error = cudaGetDeviceCount(&num_devices);
    if (error != cudaSuccess) {
        return {};
    }
    
    std::vector<GPUInfo> gpus;
    for (int i = 0; i < num_devices; i++) {
        cudaDeviceProp prop;
        error = cudaGetDeviceProperties(&prop, i);
        if (error == cudaSuccess) {
            auto gpu_info = parse_cuda_device_properties(prop);
            gpu_info.device_id = i;
            gpus.push_back(gpu_info);
        }
    }
    
    return gpus;
}

bool ArchitectureDetector::is_ampere_architecture(const GPUInfo& gpu) {
    return gpu.major_sm == 8;
}

bool ArchitectureDetector::is_hopper_architecture(const GPUInfo& gpu) {
    return gpu.major_sm == 9;
}

bool ArchitectureDetector::is_supported_architecture(const GPUInfo& gpu) {
    return gpu.major_sm >= 7; // 支持Volta及以后架构
}

ArchitectureDetector::GPUInfo ArchitectureDetector::parse_cuda_device_properties(cudaDeviceProp& prop) {
    GPUInfo gpu_info;
    gpu_info.name = prop.name;
    gpu_info.major_sm = prop.major;
    gpu_info.minor_sm = prop.minor;
    gpu_info.total_memory = prop.totalGlobalMem;
    gpu_info.multiprocessor_count = prop.multiProcessorCount;
    gpu_info.max_threads_per_block = prop.maxThreadsPerBlock;
    gpu_info.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    
    // 根据架构设置特性
    gpu_info.has_tensor_cores = (prop.major >= 7);
    gpu_info.has_sparse_tensor_cores = (prop.major >= 8);
    gpu_info.supports_tma = (prop.major >= 9);
    gpu_info.supports_clusters = (prop.major >= 9);
    
    // 设置架构名称
    if (prop.major == 9) {
        gpu_info.architecture = "Hopper";
    } else if (prop.major == 8) {
        gpu_info.architecture = "Ampere";
    } else if (prop.major == 7 && prop.minor == 5) {
        gpu_info.architecture = "Turing";
    } else if (prop.major == 7) {
        gpu_info.architecture = "Volta";
    } else {
        gpu_info.architecture = "Unknown";
    }
    
    return gpu_info;
}

// ==================== IntelligentSelector 实现 ====================

std::string IntelligentSelector::select_optimal_version(const SelectionCriteria& criteria) {
    auto available_versions = VersionRegistry::get_instance().get_all_versions();
    
    if (available_versions.empty()) {
        return "";
    }
    
    std::vector<std::pair<std::string, float>> scored_versions;
    
    for (const auto& version : available_versions) {
        if (!VersionRegistry::get_instance().validate_version_compatibility(version.id, criteria)) {
            continue;
        }
        
        float score = 0.0f;
        score += calculate_compatibility_score(version, criteria);
        score += calculate_performance_score(version, criteria);
        score += calculate_memory_score(version, criteria);
        
        scored_versions.push_back({version.id, score});
    }
    
    if (scored_versions.empty()) {
        // 如果没有兼容版本，返回第一个可用版本
        return available_versions[0].id;
    }
    
    // 按分数排序
    std::sort(scored_versions.begin(), scored_versions.end(),
             [](const auto& a, const auto& b) {
                 return a.second > b.second;
             });
    
    return scored_versions[0].first;
}

std::vector<std::string> IntelligentSelector::rank_versions(const SelectionCriteria& criteria, int count) {
    auto available_versions = VersionRegistry::get_instance().get_all_versions();
    std::vector<std::pair<std::string, float>> scored_versions;
    
    for (const auto& version : available_versions) {
        if (!VersionRegistry::get_instance().validate_version_compatibility(version.id, criteria)) {
            continue;
        }
        
        float score = 0.0f;
        score += calculate_compatibility_score(version, criteria);
        score += calculate_performance_score(version, criteria);
        score += calculate_memory_score(version, criteria);
        
        scored_versions.push_back({version.id, score});
    }
    
    std::sort(scored_versions.begin(), scored_versions.end(),
             [](const auto& a, const auto& b) {
                 return a.second > b.second;
             });
    
    std::vector<std::string> result;
    for (int i = 0; i < std::min(count, (int)scored_versions.size()); i++) {
        result.push_back(scored_versions[i].first);
    }
    
    return result;
}

float IntelligentSelector::calculate_compatibility_score(const VersionInfo& version, const SelectionCriteria& criteria) {
    float score = 0.0f;
    
    // 架构匹配分数
    score += score_architecture_match(version, criteria) * 0.3f;
    
    // 精度匹配分数
    score += score_precision_match(version, criteria) * 0.3f;
    
    // 特性匹配分数
    score += score_feature_match(version, criteria) * 0.2f;
    
    // 维度匹配分数
    score += score_dimension_match(version, criteria) * 0.2f;
    
    return score;
}

float IntelligentSelector::calculate_performance_score(const VersionInfo& version, const SelectionCriteria& criteria) {
    // 基于架构的理论性能分数
    float base_score = 0.0f;
    
    switch (version.arch) {
        case ArchitectureType::HOPPER:
            base_score = 1.0f;
            break;
        case ArchitectureType::AMPERE:
            base_score = 0.8f;
            break;
        case ArchitectureType::TURING:
            base_score = 0.6f;
            break;
        case ArchitectureType::VOLTA:
            base_score = 0.5f;
            break;
        default:
            base_score = 0.5f;
            break;
    }
    
    // 精度性能调整
    switch (version.precision) {
        case PrecisionType::FP8:
            base_score *= 1.5f; // FP8在Hopper上性能最佳
            break;
        case PrecisionType::FP16:
            base_score *= 1.2f;
            break;
        case PrecisionType::BF16:
            base_score *= 1.1f;
            break;
        default:
            break;
    }
    
    return base_score;
}

float IntelligentSelector::calculate_memory_score(const VersionInfo& version, const SelectionCriteria& criteria) {
    float score = 1.0f; // 基础分数
    
    // 根据精度调整内存效率
    switch (version.precision) {
        case PrecisionType::FP8:
        case PrecisionType::INT8:
            score = 2.0f; // 内存效率最高
            break;
        case PrecisionType::FP16:
        case PrecisionType::BF16:
            score = 1.5f;
            break;
        case PrecisionType::FP32:
            score = 1.0f;
            break;
        default:
            score = 1.0f;
            break;
    }
    
    // 检查内存限制
    if (criteria.memory_limit > 0) {
        size_t estimated_usage = estimate_memory_usage(version, criteria.dims);
        if (estimated_usage > criteria.memory_limit) {
            score *= 0.1f; // 大幅降低分数
        }
    }
    
    return score;
}

float IntelligentSelector::score_architecture_match(const VersionInfo& version, const SelectionCriteria& criteria) {
    if (criteria.arch == ArchitectureType::AUTO) {
        return 1.0f;
    }
    
    if (version.arch == criteria.arch) {
        return 1.0f;
    }
    
    // 允许向后兼容
    if (criteria.arch == ArchitectureType::HOPPER && version.arch == ArchitectureType::AMPERE) {
        return 0.8f;
    }
    
    if (criteria.arch == ArchitectureType::AMPERE && version.arch == ArchitectureType::TURING) {
        return 0.8f;
    }
    
    return 0.0f;
}

float IntelligentSelector::score_precision_match(const VersionInfo& version, const SelectionCriteria& criteria) {
    if (criteria.precision == PrecisionType::AUTO) {
        return 1.0f;
    }
    
    if (version.precision == criteria.precision) {
        return 1.0f;
    }
    
    if (version.precision == PrecisionType::AUTO) {
        return 0.9f; // 自动版本可以处理任何精度
    }
    
    return 0.0f;
}

float IntelligentSelector::score_feature_match(const VersionInfo& version, const SelectionCriteria& criteria) {
    float score = 1.0f;
    
    if (criteria.enable_tma && !version.supports_tma) {
        score *= 0.5f;
    }
    
    if (criteria.enable_clusters && !version.supports_clusters) {
        score *= 0.5f;
    }
    
    return score;
}

float IntelligentSelector::score_dimension_match(const VersionInfo& version, const SelectionCriteria& criteria) {
    // 检查版本是否对当前矩阵维度有优化
    for (const auto& optimal_size : version.optimal_sizes) {
        if (optimal_size.m == criteria.dims.m && 
            optimal_size.n == criteria.dims.n && 
            optimal_size.k == criteria.dims.k) {
            return 1.0f;
        }
    }
    
    // 检查维度是否在推荐范围内
    long long total_elements = static_cast<long long>(criteria.dims.m) * criteria.dims.n * criteria.dims.k;
    
    if (total_elements < 1e6) {
        // 小矩阵，任何版本都可以
        return 0.8f;
    } else if (total_elements < 1e9) {
        // 中等矩阵，偏好优化版本
        return version.optimal_sizes.empty() ? 0.6f : 0.9f;
    } else {
        // 大矩阵，必须使用优化版本
        return version.optimal_sizes.empty() ? 0.3f : 1.0f;
    }
}

size_t IntelligentSelector::estimate_memory_usage(const VersionInfo& version, const MatrixDims& dims) {
    size_t element_size = 4; // 默认4字节
    
    switch (version.precision) {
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
    size_t size_a = static_cast<size_t>(dims.m) * dims.k * element_size;
    size_t size_b = static_cast<size_t>(dims.k) * dims.n * element_size;
    size_t size_c = static_cast<size_t>(dims.m) * dims.n * 4; // 结果总是float
    size_t temp_buffer = size_a + size_b; // 临时缓冲区
    
    return size_a + size_b + size_c + temp_buffer;
}

// ==================== VersionSwitchManager 实现 ====================

std::string VersionSwitchManager::current_version_ = "";
bool VersionSwitchManager::switch_in_progress_ = false;
std::vector<VersionSwitchManager::SwitchContext> VersionSwitchManager::switch_history_;
std::vector<std::function<void(const VersionSwitchManager::SwitchContext&)>> VersionSwitchManager::switch_callbacks_;
std::vector<std::function<void(const std::string&)>> VersionSwitchManager::rollback_callbacks_;

bool VersionSwitchManager::switch_version(const std::string& target_version, SwitchReason reason) {
    if (switch_in_progress_) {
        return false;
    }
    
    if (target_version == current_version_) {
        return true; // 已经是目标版本
    }
    
    switch_in_progress_ = true;
    
    SwitchContext context;
    context.from_version = current_version_;
    context.to_version = target_version;
    context.switch_time = std::chrono::system_clock::now();
    context.reason = reason;
    context.is_rollback = false;
    
    // 验证切换安全性
    if (!validate_switch_safety(current_version_, target_version)) {
        context.success = false;
        context.error_message = "版本切换不安全";
        switch_history_.push_back(context);
        switch_in_progress_ = false;
        return false;
    }
    
    // 执行切换
    context.success = true;
    current_version_ = target_version;
    
    // 通知回调
    notify_switch_callbacks(context);
    
    switch_history_.push_back(context);
    switch_in_progress_ = false;
    
    return true;
}

bool VersionSwitchManager::rollback_version(const std::string& fallback_version) {
    if (switch_in_progress_) {
        return false;
    }
    
    SwitchContext context;
    context.from_version = current_version_;
    context.to_version = fallback_version;
    context.switch_time = std::chrono::system_clock::now();
    context.reason = SwitchReason::USER_REQUEST;
    context.is_rollback = true;
    
    if (validate_switch_safety(current_version_, fallback_version)) {
        current_version_ = fallback_version;
        context.success = true;
        
        // 通知回滚回调
        for (const auto& callback : rollback_callbacks_) {
            callback(fallback_version);
        }
    } else {
        context.success = false;
        context.error_message = "回滚不安全";
    }
    
    switch_history_.push_back(context);
    return context.success;
}

std::vector<std::string> VersionSwitchManager::get_fallback_chain(const std::string& current_version) {
    std::vector<std::string> chain;
    
    // 获取所有可用版本
    auto available_versions = VersionRegistry::get_instance().get_all_versions();
    
    // 按优先级排序
    std::sort(available_versions.begin(), available_versions.end(),
             [](const VersionInfo& a, const VersionInfo& b) {
                 // Hopper > Ampere > Turing > Volta
                 auto get_priority = [](ArchitectureType arch) {
                     switch (arch) {
                         case ArchitectureType::HOPPER: return 4;
                         case ArchitectureType::AMPERE: return 3;
                         case ArchitectureType::TURING: return 2;
                         case ArchitectureType::VOLTA: return 1;
                         default: return 0;
                     }
                 };
                 return get_priority(a.arch) > get_priority(b.arch);
             });
    
    for (const auto& version : available_versions) {
        if (version.id != current_version) {
            chain.push_back(version.id);
        }
    }
    
    return chain;
}

void VersionSwitchManager::register_switch_callback(std::function<void(const SwitchContext&)> callback) {
    switch_callbacks_.push_back(callback);
}

void VersionSwitchManager::register_rollback_callback(std::function<void(const std::string&)> callback) {
    rollback_callbacks_.push_back(callback);
}

std::string VersionSwitchManager::get_current_version() {
    return current_version_;
}

std::vector<VersionSwitchManager::SwitchContext> VersionSwitchManager::get_switch_history() {
    return switch_history_;
}

bool VersionSwitchManager::is_switch_in_progress() {
    return switch_in_progress_;
}

bool VersionSwitchManager::validate_switch_safety(const std::string& from_version, const std::string& to_version) {
    // 简化的安全验证
    // 实际实现中应该检查内存兼容性、精度兼容性等
    
    if (from_version.empty() || to_version.empty()) {
        return false;
    }
    
    // 检查目标版本是否存在
    if (!VersionRegistry::get_instance().is_version_registered(to_version)) {
        return false;
    }
    
    return true;
}

void VersionSwitchManager::notify_switch_callbacks(const SwitchContext& context) {
    for (const auto& callback : switch_callbacks_) {
        try {
            callback(context);
        } catch (const std::exception& e) {
            // 忽略回调异常
        }
    }
}

// ==================== MemoryManager 实现 ====================

size_t MemoryManager::reserved_memory_ = 0;
std::map<void*, size_t> MemoryManager::allocated_blocks_;

MemoryManager::MemoryConfig MemoryManager::get_memory_configuration() {
    MemoryConfig config;
    
    size_t free_memory, total_memory;
    cudaError_t error = cudaMemGetInfo(&free_memory, &total_memory);
    
    if (error == cudaSuccess) {
        config.total_memory = total_memory;
        config.free_memory = free_memory;
        config.reserved_memory = reserved_memory_;
        config.peak_usage = 0; // 需要实际监控
    }
    
    // 获取共享内存配置
    cudaDeviceProp prop;
    error = cudaGetDeviceProperties(&prop, 0);
    if (error == cudaSuccess) {
        config.shared_memory_per_block = prop.sharedMemPerBlock;
        config.optimal_alignment = 256; // 推荐对齐
    }
    
    return config;
}

bool MemoryManager::check_memory_requirements(size_t required_bytes) {
    auto config = get_memory_configuration();
    return (config.free_memory - reserved_memory_) >= required_bytes;
}

void MemoryManager::reserve_memory(size_t bytes) {
    reserved_memory_ += bytes;
}

void MemoryManager::release_reserved_memory() {
    reserved_memory_ = 0;
}

size_t MemoryManager::get_available_memory() {
    auto config = get_memory_configuration();
    return config.free_memory - reserved_memory_;
}

void MemoryManager::optimize_memory_layout(size_t size, void** ptr) {
    // 分配对齐内存
    cudaError_t error = cudaMalloc(ptr, size);
    if (error != cudaSuccess) {
        *ptr = nullptr;
    }
}

void MemoryManager::deoptimize_memory_layout(void* ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

// ==================== ErrorHandler 实现 ====================

std::map<ErrorHandler::ErrorType, int> ErrorHandler::error_statistics_;
std::vector<std::function<void(const ErrorHandler::ErrorContext&)>> ErrorHandler::error_callbacks_;

void ErrorHandler::handle_error(ErrorType type, const std::string& message, const std::string& version_id) {
    ErrorContext context;
    context.error_type = error_type_to_string(type);
    context.error_message = message;
    context.version_id = version_id;
    context.timestamp = std::chrono::system_clock::now();
    
    // 更新统计
    error_statistics_[type]++;
    
    // 通知回调
    for (const auto& callback : error_callbacks_) {
        try {
            callback(context);
        } catch (const std::exception& e) {
            // 忽略回调异常
        }
    }
    
    // 记录到日志
    Logger::error("ErrorHandler", context.error_type + ": " + context.error_message);
}

void ErrorHandler::handle_cuda_error(cudaError_t error, const std::string& operation) {
    ErrorType type = cuda_error_to_error_type(error);
    std::string message = operation + " 失败: " + std::string(cudaGetErrorString(error));
    handle_error(type, message);
}

void ErrorHandler::handle_performance_issue(const std::string& version_id, float actual_performance, float expected_performance) {
    float degradation = (expected_performance - actual_performance) / expected_performance;
    
    if (degradation > 0.2f) { // 性能下降超过20%
        std::string message = "性能下降 " + std::to_string(degradation * 100) + "%";
        handle_error(ErrorType::PERFORMANCE_DEGRADATION, message, version_id);
    }
}

bool ErrorHandler::attempt_recovery(const ErrorContext& context) {
    // 简化的恢复策略
    switch (cuda_error_to_error_type(cudaErrorMemoryAllocation)) {
        case ErrorType::INSUFFICIENT_MEMORY:
            // 尝试释放缓存
            release_reserved_memory();
            return true;
        default:
            return false;
    }
}

std::vector<std::string> ErrorHandler::get_recovery_strategies(ErrorType type) {
    std::vector<std::string> strategies;
    
    switch (type) {
        case ErrorType::INSUFFICIENT_MEMORY:
            strategies = {"释放缓存内存", "使用更低精度", "减小矩阵尺寸"};
            break;
        case ErrorType::PERFORMANCE_DEGRADATION:
            strategies = {"切换到更高性能版本", "调整块大小", "启用TMA"};
            break;
        case ErrorType::INCOMPATIBLE_ARCHITECTURE:
            strategies = {"回退到兼容版本", "使用通用实现"};
            break;
        default:
            strategies = {"重启系统", "检查硬件状态"};
            break;
    }
    
    return strategies;
}

std::map<ErrorHandler::ErrorType, int> ErrorHandler::get_error_statistics() {
    return error_statistics_;
}

void ErrorHandler::clear_error_statistics() {
    error_statistics_.clear();
}

void ErrorHandler::register_error_callback(std::function<void(const ErrorContext&)> callback) {
    error_callbacks_.push_back(callback);
}

std::string ErrorHandler::error_type_to_string(ErrorType type) {
    switch (type) {
        case ErrorType::VERSION_NOT_FOUND: return "版本未找到";
        case ErrorType::INCOMPATIBLE_ARCHITECTURE: return "架构不兼容";
        case ErrorType::INSUFFICIENT_MEMORY: return "内存不足";
        case ErrorType::KERNEL_LAUNCH_FAILED: return "内核启动失败";
        case ErrorType::PERFORMANCE_DEGRADATION: return "性能下降";
        case ErrorType::UNKNOWN_ERROR: return "未知错误";
        default: return "未知错误类型";
    }
}

ErrorHandler::ErrorType ErrorHandler::cuda_error_to_error_type(cudaError_t error) {
    switch (error) {
        case cudaErrorMemoryAllocation:
            return ErrorType::INSUFFICIENT_MEMORY;
        case cudaErrorInvalidDevice:
            return ErrorType::INCOMPATIBLE_ARCHITECTURE;
        case cudaErrorLaunchFailed:
            return ErrorType::KERNEL_LAUNCH_FAILED;
        default:
            return ErrorType::UNKNOWN_ERROR;
    }
}

// ==================== Logger 实现 ====================

Logger::LogLevel Logger::current_log_level_ = LogLevel::INFO;
bool Logger::file_logging_enabled_ = false;
bool Logger::console_logging_enabled_ = true;
std::string Logger::log_file_path_;

void Logger::initialize(const std::string& log_file_path, LogLevel min_level) {
    log_file_path_ = log_file_path;
    current_log_level_ = min_level;
    file_logging_enabled_ = !log_file_path.empty();
    
    if (file_logging_enabled_) {
        std::ofstream file(log_file_path, std::ios::app);
        if (file.is_open()) {
            file << "=== Tensor Core Version Manager Log Started ===" << std::endl;
            file.close();
        }
    }
}

void Logger::log(LogLevel level, const std::string& component, const std::string& message) {
    if (level < current_log_level_) {
        return;
    }
    
    std::string formatted_message = format_log_message(level, component, message);
    
    if (console_logging_enabled_) {
        write_to_console(formatted_message);
    }
    
    if (file_logging_enabled_) {
        write_to_file(formatted_message);
    }
}

void Logger::trace(const std::string& component, const std::string& message) {
    log(LogLevel::TRACE, component, message);
}

void Logger::debug(const std::string& component, const std::string& message) {
    log(LogLevel::DEBUG, component, message);
}

void Logger::info(const std::string& component, const std::string& message) {
    log(LogLevel::INFO, component, message);
}

void Logger::warning(const std::string& component, const std::string& message) {
    log(LogLevel::WARNING, component, message);
}

void Logger::error(const std::string& component, const std::string& message) {
    log(LogLevel::ERROR, component, message);
}

void Logger::critical(const std::string& component, const std::string& message) {
    log(LogLevel::CRITICAL, component, message);
}

void Logger::set_log_level(LogLevel level) {
    current_log_level_ = level;
}

void Logger::enable_file_logging(bool enable) {
    file_logging_enabled_ = enable;
}

void Logger::enable_console_logging(bool enable) {
    console_logging_enabled_ = enable;
}

std::string Logger::format_log_message(LogLevel level, const std::string& component, const std::string& message) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
    ss << "." << std::setfill('0') << std::setw(3) << ms.count();
    
    std::string level_str;
    switch (level) {
        case LogLevel::TRACE: level_str = "TRACE"; break;
        case LogLevel::DEBUG: level_str = "DEBUG"; break;
        case LogLevel::INFO: level_str = "INFO"; break;
        case LogLevel::WARNING: level_str = "WARN"; break;
        case LogLevel::ERROR: level_str = "ERROR"; break;
        case LogLevel::CRITICAL: level_str = "CRIT"; break;
        default: level_str = "UNKN"; break;
    }
    
    ss << " [" << level_str << "] " << component << ": " << message;
    return ss.str();
}

void Logger::write_to_file(const std::string& formatted_message) {
    if (file_logging_enabled_ && !log_file_path_.empty()) {
        std::ofstream file(log_file_path_, std::ios::app);
        if (file.is_open()) {
            file << formatted_message << std::endl;
            file.close();
        }
    }
}

void Logger::write_to_console(const std::string& formatted_message) {
    std::cout << formatted_message << std::endl;
}

} // namespace version_manager
} // namespace tensor_core