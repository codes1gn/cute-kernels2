#include "../tensor_core_version_manager.h"
#include <iostream>
#include <cassert>
#include <vector>

using namespace tensor_core::version_manager;

bool test_version_registry() {
    std::cout << "测试版本注册表..." << std::endl;
    
    auto& registry = VersionRegistry::get_instance();
    
    // 清空现有版本
    registry.clear_all_versions();
    
    // 创建测试版本
    VersionInfo test_version;
    test_version.id = "test_version";
    test_version.name = "Test Version";
    test_version.description = "A test version";
    test_version.arch = ArchitectureType::AMPERE;
    test_version.precision = PrecisionType::FP16;
    test_version.supports_tma = false;
    test_version.supports_clusters = false;
    
    // 注册版本
    bool success = registry.register_version(test_version);
    if (!success) {
        std::cerr << "版本注册失败" << std::endl;
        return false;
    }
    
    // 验证注册
    auto retrieved_version = registry.get_version_info("test_version");
    if (retrieved_version.id != "test_version") {
        std::cerr << "版本信息不匹配" << std::endl;
        return false;
    }
    
    // 测试重复注册
    success = registry.register_version(test_version);
    if (success) {
        std::cerr << "重复注册应该失败" << std::endl;
        return false;
    }
    
    // 测试获取所有版本
    auto all_versions = registry.get_all_versions();
    if (all_versions.empty()) {
        std::cerr << "没有获取到版本" << std::endl;
        return false;
    }
    
    // 测试按架构筛选
    auto ampere_versions = registry.get_versions_by_arch(ArchitectureType::AMPERE);
    if (ampere_versions.empty()) {
        std::cerr << "没有找到Ampere版本" << std::endl;
        return false;
    }
    
    // 测试按精度筛选
    auto fp16_versions = registry.get_versions_by_precision(PrecisionType::FP16);
    if (fp16_versions.empty()) {
        std::cerr << "没有找到FP16版本" << std::endl;
        return false;
    }
    
    // 测试版本验证
    SelectionCriteria criteria(1024, 1024, 1024);
    criteria.arch = ArchitectureType::AMPERE;
    criteria.precision = PrecisionType::FP16;
    
    bool is_compatible = registry.validate_version_compatibility("test_version", criteria);
    if (!is_compatible) {
        std::cerr << "版本兼容性验证失败" << std::endl;
        return false;
    }
    
    // 取消注册
    success = registry.unregister_version("test_version");
    if (!success) {
        std::cerr << "版本取消注册失败" << std::endl;
        return false;
    }
    
    std::cout << "✓ 版本注册表测试通过" << std::endl;
    return true;
}

bool test_architecture_detection() {
    std::cout << "测试架构检测..." << std::endl;
    
    // 检测当前GPU
    auto gpu_info = ArchitectureDetector::detect_current_gpu();
    std::cout << "GPU名称: " << gpu_info.name << std::endl;
    std::cout << "架构: " << gpu_info.architecture << std::endl;
    std::cout << "SM版本: " << gpu_info.major_sm << "." << gpu_info.minor_sm << std::endl;
    std::cout << "显存: " << (gpu_info.total_memory / (1024 * 1024 * 1024)) << " GB" << std::endl;
    std::cout << "SM数量: " << gpu_info.multiprocessor_count << std::endl;
    std::cout << "支持Tensor Core: " << (gpu_info.has_tensor_cores ? "是" : "否") << std::endl;
    std::cout << "支持TMA: " << (gpu_info.supports_tma ? "是" : "否") << std::endl;
    
    // 验证基本属性
    if (gpu_info.name.empty()) {
        std::cerr << "GPU名称为空" << std::endl;
        return false;
    }
    
    if (gpu_info.major_sm < 1 || gpu_info.major_sm > 10) {
        std::cerr << "SM版本号无效" << std::endl;
        return false;
    }
    
    // 测试架构判断
    bool is_ampere = ArchitectureDetector::is_ampere_architecture(gpu_info);
    bool is_hopper = ArchitectureDetector::is_hopper_architecture(gpu_info);
    bool is_supported = ArchitectureDetector::is_supported_architecture(gpu_info);
    
    std::cout << "是Ampere: " << (is_ampere ? "是" : "否") << std::endl;
    std::cout << "是Hopper: " << (is_hopper ? "是" : "否") << std::endl;
    std::cout << "支持: " << (is_supported ? "是" : "否") << std::endl;
    
    std::cout << "✓ 架构检测测试通过" << std::endl;
    return true;
}

bool test_intelligent_selector() {
    std::cout << "测试智能选择器..." << std::endl;
    
    auto& registry = VersionRegistry::get_instance();
    registry.clear_all_versions();
    
    // 注册测试版本
    VersionInfo version1;
    version1.id = "ampere_fp16";
    version1.name = "Ampere FP16";
    version1.arch = ArchitectureType::AMPERE;
    version1.precision = PrecisionType::FP16;
    version1.supports_tma = false;
    version1.supports_clusters = false;
    registry.register_version(version1);
    
    VersionInfo version2;
    version2.id = "hopper_fp8";
    version2.name = "Hopper FP8";
    version2.arch = ArchitectureType::HOPPER;
    version2.precision = PrecisionType::FP8;
    version2.supports_tma = true;
    version2.supports_clusters = true;
    registry.register_version(version2);
    
    // 测试版本选择
    SelectionCriteria criteria(2048, 2048, 2048);
    criteria.precision = PrecisionType::FP16;
    criteria.arch = ArchitectureType::AUTO;
    
    auto selected_version = IntelligentSelector::select_optimal_version(criteria);
    if (selected_version.empty()) {
        std::cerr << "版本选择失败" << std::endl;
        return false;
    }
    
    std::cout << "选择的版本: " << selected_version << std::endl;
    
    // 测试版本排名
    auto ranked_versions = IntelligentSelector::rank_versions(criteria, 5);
    if (ranked_versions.empty()) {
        std::cerr << "版本排名失败" << std::endl;
        return false;
    }
    
    std::cout << "排名版本数量: " << ranked_versions.size() << std::endl;
    
    // 测试评分函数
    float compatibility_score = IntelligentSelector::calculate_compatibility_score(version1, criteria);
    float performance_score = IntelligentSelector::calculate_performance_score(version1, criteria);
    float memory_score = IntelligentSelector::calculate_memory_score(version1, criteria);
    
    std::cout << "兼容性分数: " << compatibility_score << std::endl;
    std::cout << "性能分数: " << performance_score << std::endl;
    std::cout << "内存分数: " << memory_score << std::endl;
    
    std::cout << "✓ 智能选择器测试通过" << std::endl;
    return true;
}

bool test_version_switch_manager() {
    std::cout << "测试版本切换管理器..." << std::endl;
    
    auto& registry = VersionRegistry::get_instance();
    registry.clear_all_versions();
    
    // 注册测试版本
    VersionInfo version1, version2;
    version1.id = "version1";
    version2.id = "version2";
    
    registry.register_version(version1);
    registry.register_version(version2);
    
    // 测试版本切换
    bool success = VersionSwitchManager::switch_version("version1");
    if (!success) {
        std::cerr << "版本切换失败" << std::endl;
        return false;
    }
    
    auto current_version = VersionSwitchManager::get_current_version();
    if (current_version != "version1") {
        std::cerr << "当前版本不正确" << std::endl;
        return false;
    }
    
    // 测试再次切换
    success = VersionSwitchManager::switch_version("version2");
    if (!success) {
        std::cerr << "第二次版本切换失败" << std::endl;
        return false;
    }
    
    current_version = VersionSwitchManager::get_current_version();
    if (current_version != "version2") {
        std::cerr << "第二次切换后版本不正确" << std::endl;
        return false;
    }
    
    // 测试回滚
    success = VersionSwitchManager::rollback_version("version1");
    if (!success) {
        std::cerr << "版本回滚失败" << std::endl;
        return false;
    }
    
    current_version = VersionSwitchManager::get_current_version();
    if (current_version != "version1") {
        std::cerr << "回滚后版本不正确" << std::endl;
        return false;
    }
    
    // 测试切换历史
    auto switch_history = VersionSwitchManager::get_switch_history();
    if (switch_history.size() < 3) {
        std::cerr << "切换历史记录不足" << std::endl;
        return false;
    }
    
    std::cout << "切换历史记录数: " << switch_history.size() << std::endl;
    
    // 测试回退链
    auto fallback_chain = VersionSwitchManager::get_fallback_chain("version1");
    if (fallback_chain.empty()) {
        std::cerr << "回退链为空" << std::endl;
        return false;
    }
    
    std::cout << "回退链长度: " << fallback_chain.size() << std::endl;
    
    std::cout << "✓ 版本切换管理器测试通过" << std::endl;
    return true;
}

bool test_memory_manager() {
    std::cout << "测试内存管理器..." << std::endl;
    
    // 获取内存配置
    auto memory_config = MemoryManager::get_memory_configuration();
    std::cout << "总显存: " << (memory_config.total_memory / (1024 * 1024 * 1024)) << " GB" << std::endl;
    std::cout << "可用显存: " << (memory_config.free_memory / (1024 * 1024 * 1024)) << " GB" << std::endl;
    std::cout << "共享内存: " << (memory_config.shared_memory_per_block / 1024) << " KB" << std::endl;
    
    // 测试内存检查
    size_t test_size = 1024 * 1024 * 1024; // 1GB
    bool has_enough_memory = MemoryManager::check_memory_requirements(test_size);
    std::cout << "有足够内存(1GB): " << (has_enough_memory ? "是" : "否") << std::endl;
    
    // 测试内存预留
    MemoryManager::reserve_memory(test_size / 2);
    size_t available_memory = MemoryManager::get_available_memory();
    std::cout << "预留后可用内存: " << (available_memory / (1024 * 1024 * 1024)) << " GB" << std::endl;
    
    // 释放预留内存
    MemoryManager::release_reserved_memory();
    
    // 测试内存优化
    void* ptr = nullptr;
    MemoryManager::optimize_memory_layout(1024 * 1024, &ptr); // 1MB
    if (ptr) {
        MemoryManager::deoptimize_memory_layout(ptr);
    }
    
    std::cout << "✓ 内存管理器测试通过" << std::endl;
    return true;
}

bool test_error_handler() {
    std::cout << "测试错误处理器..." << std::endl;
    
    // 测试错误处理
    ErrorHandler::handle_error(ErrorHandler::ErrorType::VERSION_NOT_FOUND, "测试版本未找到错误", "test_version");
    
    // 测试CUDA错误处理
    ErrorHandler::handle_cuda_error(cudaErrorMemoryAllocation, "测试内存分配");
    
    // 测试性能问题处理
    ErrorHandler::handle_performance_issue("test_version", 50.0f, 100.0f); // 50%性能下降
    
    // 获取错误统计
    auto error_stats = ErrorHandler::get_error_statistics();
    std::cout << "错误统计数量: " << error_stats.size() << std::endl;
    
    // 测试恢复策略
    ErrorHandler::ErrorContext context;
    context.error_type = "TEST_ERROR";
    context.error_message = "测试错误";
    context.timestamp = std::chrono::system_clock::now();
    
    bool recovery_success = ErrorHandler::attempt_recovery(context);
    std::cout << "恢复尝试结果: " << (recovery_success ? "成功" : "失败") << std::endl;
    
    // 获取恢复策略
    auto recovery_strategies = ErrorHandler::get_recovery_strategies(ErrorHandler::ErrorType::INSUFFICIENT_MEMORY);
    std::cout << "恢复策略数量: " << recovery_strategies.size() << std::endl;
    
    // 清除错误统计
    ErrorHandler::clear_error_statistics();
    error_stats = ErrorHandler::get_error_statistics();
    if (!error_stats.empty()) {
        std::cerr << "错误统计清除失败" << std::endl;
        return false;
    }
    
    std::cout << "✓ 错误处理器测试通过" << std::endl;
    return true;
}

bool test_logger() {
    std::cout << "测试日志系统..." << std::endl;
    
    // 初始化日志
    Logger::initialize("test.log", Logger::LogLevel::DEBUG);
    
    // 测试日志记录
    Logger::trace("TestComponent", "这是一条trace日志");
    Logger::debug("TestComponent", "这是一条debug日志");
    Logger::info("TestComponent", "这是一条info日志");
    Logger::warning("TestComponent", "这是一条warning日志");
    Logger::error("TestComponent", "这是一条error日志");
    Logger::critical("TestComponent", "这是一条critical日志");
    
    // 测试日志级别设置
    Logger::set_log_level(Logger::LogLevel::WARNING);
    Logger::info("TestComponent", "这条info日志应该被过滤");
    Logger::warning("TestComponent", "这条warning日志应该显示");
    
    // 测试控制台和文件日志开关
    Logger::enable_console_logging(true);
    Logger::enable_file_logging(true);
    
    std::cout << "✓ 日志系统测试通过" << std::endl;
    return true;
}

int main() {
    std::cout << "=== Tensor Core 版本管理器单元测试 ===" << std::endl;
    std::cout << std::endl;
    
    bool all_tests_passed = true;
    
    // 运行所有测试
    all_tests_passed &= test_version_registry();
    std::cout << std::endl;
    
    all_tests_passed &= test_architecture_detection();
    std::cout << std::endl;
    
    all_tests_passed &= test_intelligent_selector();
    std::cout << std::endl;
    
    all_tests_passed &= test_version_switch_manager();
    std::cout << std::endl;
    
    all_tests_passed &= test_memory_manager();
    std::cout << std::endl;
    
    all_tests_passed &= test_error_handler();
    std::cout << std::endl;
    
    all_tests_passed &= test_logger();
    std::cout << std::endl;
    
    // 输出结果
    if (all_tests_passed) {
        std::cout << "🎉 所有测试通过！" << std::endl;
        return 0;
    } else {
        std::cout << "❌ 部分测试失败" << std::endl;
        return 1;
    }
}