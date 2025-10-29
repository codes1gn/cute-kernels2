/*
 * 性能分析器头文件
 * 
 * 功能：
 * - 性能数据分析和统计
 * - 性能趋势分析
 * - 优化建议生成
 * - 可视化数据准备
 */

#ifndef PERFORMANCE_ANALYZER_H
#define PERFORMANCE_ANALYZER_H

#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <fstream>
#include <sstream>
#include <iomanip>

// 性能测试结果结构（与主文件保持一致）
struct BenchmarkResult {
    std::string test_name;
    enum class PrecisionType { FP32, FP16, FP8, INT8 };
    enum class ArchitectureType { AMPERE, HOPPER, UNKNOWN };
    
    PrecisionType precision;
    ArchitectureType arch;
    float execution_time_ms;
    float throughput_gflops;
    float memory_bandwidth_gbps;
    float power_consumption_w;
    float efficiency_gops_per_watt;
    size_t data_size_bytes;
    int warmup_iterations;
    int test_iterations;
    
    // 精度相关
    float max_error;
    float mean_error;
    float relative_error_percent;
    
    // 内存相关
    size_t global_memory_reads;
    size_t global_memory_writes;
    size_t shared_memory_usage;
    
    // Tensor Core利用率
    float tensor_core_utilization_percent;
    
    // 时间戳
    std::string timestamp;
};

// 统计信息结构
struct StatisticsInfo {
    float mean;
    float median;
    float std_dev;
    float min_value;
    float max_value;
    float percentile_95;
    float percentile_99;
};

// 性能对比结果
struct PerformanceComparison {
    std::string baseline_test;
    std::string comparison_test;
    float speedup_factor;
    float efficiency_improvement;
    float memory_bandwidth_improvement;
    float power_efficiency_improvement;
    std::string recommendation;
};

// 优化建议结构
struct OptimizationRecommendation {
    std::string category;
    std::string priority; // High, Medium, Low
    std::string description;
    std::string expected_improvement;
    std::string implementation_effort;
    std::vector<std::string> actionable_steps;
};

// 性能分析器类
class PerformanceAnalyzer {
private:
    std::vector<BenchmarkResult> results;
    std::map<std::string, std::vector<float>> performance_metrics;
    std::map<std::string, StatisticsInfo> statistics_cache;

public:
    PerformanceAnalyzer() = default;
    ~PerformanceAnalyzer() = default;
    
    // 分析性能结果
    void analyzeResults(const std::vector<BenchmarkResult>& results) {
        this->results = results;
        
        std::cout << "=== 性能分析报告 ===" << std::endl;
        
        // 基本统计分析
        performBasicStatistics();
        
        // 性能趋势分析
        analyzePerformanceTrends();
        
        // 精度vs性能权衡分析
        analyzePrecisionPerformanceTradeoff();
        
        // 内存带宽分析
        analyzeMemoryBandwidth();
        
        // 功耗效率分析
        analyzePowerEfficiency();
        
        // 架构对比分析
        analyzeArchitectureComparison();
    }
    
    // 生成优化建议
    void generateRecommendations() {
        std::cout << "\n=== 优化建议 ===" << std::endl;
        
        std::vector<OptimizationRecommendation> recommendations = generateOptimizationRecommendations();
        
        for (const auto& rec : recommendations) {
            std::cout << "\n[" << rec.priority << "] " << rec.category << std::endl;
            std::cout << "描述: " << rec.description << std::endl;
            std::cout << "预期改进: " << rec.expected_improvement << std::endl;
            std::cout << "实现难度: " << rec.implementation_effort << std::endl;
            
            if (!rec.actionable_steps.empty()) {
                std::cout << "行动步骤:" << std::endl;
                for (const auto& step : rec.actionable_steps) {
                    std::cout << "  - " << step << std::endl;
                }
            }
        }
        
        // 保存建议到文件
        saveRecommendationsToFile(recommendations);
    }
    
    // 生成性能对比报告
    std::vector<PerformanceComparison> generateComparisons() {
        std::vector<PerformanceComparison> comparisons;
        
        // Elementwise Add vs Matrix Multiply对比
        auto add_results = filterResultsByTest("Add");
        auto matmul_results = filterResultsByTest("MatMul");
        
        if (!add_results.empty() && !matmul_results.empty()) {
            PerformanceComparison comp;
            comp.baseline_test = "Elementwise_Add";
            comp.comparison_test = "Matrix_Multiply";
            comp.speedup_factor = calculateSpeedup(add_results[0], matmul_results[0]);
            comp.efficiency_improvement = calculateEfficiencyImprovement(add_results[0], matmul_results[0]);
            comp.memory_bandwidth_improvement = calculateBandwidthImprovement(add_results[0], matmul_results[0]);
            comp.power_efficiency_improvement = calculatePowerEfficiencyImprovement(add_results[0], matmul_results[0]);
            comp.recommendation = generateComparisonRecommendation(comp);
            comparisons.push_back(comp);
        }
        
        return comparisons;
    }
    
    // 导出分析数据为CSV
    void exportAnalysisData(const std::string& filename) {
        std::ofstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "无法打开文件: " << filename << std::endl;
            return;
        }
        
        // 写入标题行
        file << "Test Name,Precision,Architecture,Execution Time (ms),Throughput (GFLOPS),"
             << "Memory Bandwidth (GB/s),Power (W),Efficiency (GOPS/W),Tensor Core Util (%)\n";
        
        // 写入数据行
        for (const auto& result : results) {
            file << result.test_name << ","
                 << precisionToString(result.precision) << ","
                 << archToString(result.arch) << ","
                 << result.execution_time_ms << ","
                 << result.throughput_gflops << ","
                 << result.memory_bandwidth_gbps << ","
                 << result.power_consumption_w << ","
                 << result.efficiency_gops_per_watt << ","
                 << result.tensor_core_utilization_percent << "\n";
        }
        
        file.close();
        std::cout << "分析数据已导出到: " << filename << std::endl;
    }
    
    // 生成可视化数据
    void generateVisualizationData(const std::string& directory) {
        // 生成吞吐量对比数据
        generateThroughputComparisonData(directory + "/throughput_comparison.csv");
        
        // 生成内存带宽对比数据
        generateMemoryBandwidthData(directory + "/memory_bandwidth.csv");
        
        // 生成功耗效率数据
        generatePowerEfficiencyData(directory + "/power_efficiency.csv");
        
        // 生成精度vs性能数据
        generatePrecisionPerformanceData(directory + "/precision_performance.csv");
    }

private:
    void performBasicStatistics() {
        std::cout << "\n=== 基本统计信息 ===" << std::endl;
        
        // 吞吐量统计
        auto throughput_stats = calculateStatistics("throughput");
        std::cout << "吞吐量统计 (GFLOPS):" << std::endl;
        printStatistics(throughput_stats);
        
        // 执行时间统计
        auto time_stats = calculateStatistics("execution_time");
        std::cout << "\n执行时间统计 (ms):" << std::endl;
        printStatistics(time_stats);
        
        // 内存带宽统计
        auto bandwidth_stats = calculateStatistics("memory_bandwidth");
        std::cout << "\n内存带宽统计 (GB/s):" << std::endl;
        printStatistics(bandwidth_stats);
    }
    
    void analyzePerformanceTrends() {
        std::cout << "\n=== 性能趋势分析 ===" << std::endl;
        
        // 按数据大小分析性能趋势
        std::map<size_t, std::vector<BenchmarkResult>> results_by_size;
        for (const auto& result : results) {
            results_by_size[result.data_size_bytes].push_back(result);
        }
        
        for (const auto& [size, size_results] : results_by_size) {
            if (size_results.size() > 1) {
                std::cout << "\n数据大小 " << size << " bytes 的性能变化:" << std::endl;
                
                float max_throughput = 0, min_throughput = FLT_MAX;
                for (const auto& result : size_results) {
                    max_throughput = std::max(max_throughput, result.throughput_gflops);
                    min_throughput = std::min(min_throughput, result.throughput_gflops);
                }
                
                float variation = (max_throughput - min_throughput) / min_throughput * 100.0f;
                std::cout << "  吞吐量变化幅度: " << std::fixed << std::setprecision(2) 
                         << variation << "%" << std::endl;
                
                if (variation > 20.0f) {
                    std::cout << "  警告: 性能变化较大，可能存在优化空间" << std::endl;
                }
            }
        }
    }
    
    void analyzePrecisionPerformanceTradeoff() {
        std::cout << "\n=== 精度vs性能权衡分析 ===" << std::endl;
        
        std::map<BenchmarkResult::PrecisionType, std::vector<BenchmarkResult>> results_by_precision;
        for (const auto& result : results) {
            results_by_precision[result.precision].push_back(result);
        }
        
        for (const auto& [precision, precision_results] : results_by_precision) {
            if (precision_results.empty()) continue;
            
            float avg_throughput = 0, avg_error = 0;
            for (const auto& result : precision_results) {
                avg_throughput += result.throughput_gflops;
                avg_error += result.max_error;
            }
            avg_throughput /= precision_results.size();
            avg_error /= precision_results.size();
            
            std::cout << "\n" << precisionToString(precision) << " 精度:" << std::endl;
            std::cout << "  平均吞吐量: " << avg_throughput << " GFLOPS" << std::endl;
            std::cout << "  平均误差: " << avg_error << std::endl;
            
            // 计算精度效率比
            float precision_efficiency = avg_throughput / (avg_error + 1e-6f);
            std::cout << "  精度效率比: " << precision_efficiency << std::endl;
        }
    }
    
    void analyzeMemoryBandwidth() {
        std::cout << "\n=== 内存带宽分析 ===" << std::endl;
        
        float total_bandwidth = 0;
        int count = 0;
        
        for (const auto& result : results) {
            total_bandwidth += result.memory_bandwidth_gbps;
            count++;
        }
        
        if (count > 0) {
            float avg_bandwidth = total_bandwidth / count;
            std::cout << "平均内存带宽: " << avg_bandwidth << " GB/s" << std::endl;
            
            // 估算理论峰值带宽（基于GPU型号）
            float theoretical_peak = estimatePeakBandwidth();
            float utilization = avg_bandwidth / theoretical_peak * 100.0f;
            
            std::cout << "理论峰值带宽: " << theoretical_peak << " GB/s" << std::endl;
            std::cout << "带宽利用率: " << std::fixed << std::setprecision(1) 
                     << utilization << "%" << std::endl;
            
            if (utilization < 50.0f) {
                std::cout << "警告: 内存带宽利用率较低，建议优化内存访问模式" << std::endl;
            }
        }
    }
    
    void analyzePowerEfficiency() {
        std::cout << "\n=== 功耗效率分析 ===" << std::endl;
        
        float total_efficiency = 0;
        int count = 0;
        
        for (const auto& result : results) {
            total_efficiency += result.efficiency_gops_per_watt;
            count++;
        }
        
        if (count > 0) {
            float avg_efficiency = total_efficiency / count;
            std::cout << "平均功耗效率: " << avg_efficiency << " GOPS/W" << std::endl;
            
            // 找出最高效的测试
            auto max_efficiency_result = std::max_element(results.begin(), results.end(),
                [](const BenchmarkResult& a, const BenchmarkResult& b) {
                    return a.efficiency_gops_per_watt < b.efficiency_gops_per_watt;
                });
            
            if (max_efficiency_result != results.end()) {
                std::cout << "最高效测试: " << max_efficiency_result->test_name 
                         << " (" << max_efficiency_result->efficiency_gops_per_watt 
                         << " GOPS/W)" << std::endl;
            }
        }
    }
    
    void analyzeArchitectureComparison() {
        std::cout << "\n=== 架构对比分析 ===" << std::endl;
        
        std::map<BenchmarkResult::ArchitectureType, std::vector<BenchmarkResult>> results_by_arch;
        for (const auto& result : results) {
            results_by_arch[result.arch].push_back(result);
        }
        
        for (const auto& [arch, arch_results] : results_by_arch) {
            if (arch_results.empty()) continue;
            
            float avg_throughput = 0, avg_tensor_core_util = 0;
            for (const auto& result : arch_results) {
                avg_throughput += result.throughput_gflops;
                avg_tensor_core_util += result.tensor_core_utilization_percent;
            }
            avg_throughput /= arch_results.size();
            avg_tensor_core_util /= arch_results.size();
            
            std::cout << "\n" << archToString(arch) << " 架构:" << std::endl;
            std::cout << "  平均吞吐量: " << avg_throughput << " GFLOPS" << std::endl;
            std::cout << "  平均Tensor Core利用率: " << avg_tensor_core_util << "%" << std::endl;
            
            if (avg_tensor_core_util < 30.0f) {
                std::cout << "  建议: Tensor Core利用率较低，考虑使用Tensor Core优化" << std::endl;
            }
        }
    }
    
    StatisticsInfo calculateStatistics(const std::string& metric) {
        StatisticsInfo stats = {0};
        std::vector<float> values;
        
        // 提取指标值
        for (const auto& result : results) {
            float value = 0;
            if (metric == "throughput") value = result.throughput_gflops;
            else if (metric == "execution_time") value = result.execution_time_ms;
            else if (metric == "memory_bandwidth") value = result.memory_bandwidth_gbps;
            else if (metric == "efficiency") value = result.efficiency_gops_per_watt;
            
            values.push_back(value);
        }
        
        if (values.empty()) return stats;
        
        // 计算统计信息
        std::sort(values.begin(), values.end());
        stats.min_value = values.front();
        stats.max_value = values.back();
        stats.mean = std::accumulate(values.begin(), values.end(), 0.0f) / values.size();
        stats.median = values[values.size() / 2];
        stats.percentile_95 = values[values.size() * 95 / 100];
        stats.percentile_99 = values[values.size() * 99 / 100];
        
        // 计算标准差
        float variance = 0;
        for (float value : values) {
            variance += (value - stats.mean) * (value - stats.mean);
        }
        stats.std_dev = std::sqrt(variance / values.size());
        
        return stats;
    }
    
    void printStatistics(const StatisticsInfo& stats) {
        std::cout << "  平均值: " << stats.mean << std::endl;
        std::cout << "  中位数: " << stats.median << std::endl;
        std::cout << "  标准差: " << stats.std_dev << std::endl;
        std::cout << "  最小值: " << stats.min_value << std::endl;
        std::cout << "  最大值: " << stats.max_value << std::endl;
        std::cout << "  95%分位数: " << stats.percentile_95 << std::endl;
        std::cout << "  99%分位数: " << stats.percentile_99 << std::endl;
    }
    
    std::vector<OptimizationRecommendation> generateOptimizationRecommendations() {
        std::vector<OptimizationRecommendation> recommendations;
        
        // 基于Tensor Core利用率生成建议
        float avg_tensor_core_util = 0;
        for (const auto& result : results) {
            avg_tensor_core_util += result.tensor_core_utilization_percent;
        }
        avg_tensor_core_util /= results.size();
        
        if (avg_tensor_core_util < 50.0f) {
            OptimizationRecommendation rec;
            rec.category = "Tensor Core优化";
            rec.priority = "High";
            rec.description = "Tensor Core利用率较低，存在优化空间";
            rec.expected_improvement = "20-50%性能提升";
            rec.implementation_effort = "Medium";
            rec.actionable_steps = {
                "使用Tensor Core API进行矩阵运算",
                "启用混合精度计算（FP16/FP8）",
                "优化数据布局以提高Tensor Core效率",
                "使用cuBLAS库中的Tensor Core优化函数"
            };
            recommendations.push_back(rec);
        }
        
        // 基于内存带宽生成建议
        float avg_bandwidth_utilization = calculateAverageBandwidthUtilization();
        if (avg_bandwidth_utilization < 60.0f) {
            OptimizationRecommendation rec;
            rec.category = "内存访问优化";
            rec.priority = "High";
            rec.description = "内存带宽利用率较低";
            rec.expected_improvement = "15-30%性能提升";
            rec.implementation_effort = "Medium";
            rec.actionable_steps = {
                "使用共享内存缓存频繁访问的数据",
                "优化全局内存访问模式（合并访问）",
                "使用内存预取技术",
                "减少内存碎片和缓存未命中"
            };
            recommendations.push_back(rec);
        }
        
        // 基于功耗效率生成建议
        float avg_efficiency = 0;
        for (const auto& result : results) {
            avg_efficiency += result.efficiency_gops_per_watt;
        }
        avg_efficiency /= results.size();
        
        if (avg_efficiency < 10.0f) {
            OptimizationRecommendation rec;
            rec.category = "功耗效率优化";
            rec.priority = "Medium";
            rec.description = "功耗效率有待提升";
            rec.expected_improvement = "10-25%功耗降低";
            rec.implementation_effort = "Low";
            rec.actionable_steps = {
                "使用低精度数据类型（FP16/INT8）",
                "优化算法减少不必要的计算",
                "使用GPU功耗管理功能",
                "考虑使用更高效的架构"
            };
            recommendations.push_back(rec);
        }
        
        return recommendations;
    }
    
    std::vector<BenchmarkResult> filterResultsByTest(const std::string& test_pattern) {
        std::vector<BenchmarkResult> filtered;
        for (const auto& result : results) {
            if (result.test_name.find(test_pattern) != std::string::npos) {
                filtered.push_back(result);
            }
        }
        return filtered;
    }
    
    float calculateSpeedup(const BenchmarkResult& baseline, const BenchmarkResult& comparison) {
        return baseline.execution_time_ms / comparison.execution_time_ms;
    }
    
    float calculateEfficiencyImprovement(const BenchmarkResult& baseline, const BenchmarkResult& comparison) {
        return (comparison.efficiency_gops_per_watt - baseline.efficiency_gops_per_watt) / 
               baseline.efficiency_gops_per_watt * 100.0f;
    }
    
    float calculateBandwidthImprovement(const BenchmarkResult& baseline, const BenchmarkResult& comparison) {
        return (comparison.memory_bandwidth_gbps - baseline.memory_bandwidth_gbps) / 
               baseline.memory_bandwidth_gbps * 100.0f;
    }
    
    float calculatePowerEfficiencyImprovement(const BenchmarkResult& baseline, const BenchmarkResult& comparison) {
        return (baseline.power_consumption_w - comparison.power_consumption_w) / 
               baseline.power_consumption_w * 100.0f;
    }
    
    std::string generateComparisonRecommendation(const PerformanceComparison& comp) {
        if (comp.speedup_factor > 2.0f) {
            return "Matrix Multiply在性能上有显著优势，建议优先使用";
        } else if (comp.speedup_factor > 1.2f) {
            return "Matrix Multiply性能较好，但需要权衡内存使用";
        } else {
            return "两种方法性能相近，根据具体应用场景选择";
        }
    }
    
    void saveRecommendationsToFile(const std::vector<OptimizationRecommendation>& recommendations) {
        std::ofstream file("optimization_recommendations.txt");
        
        file << "=== Tensor Core优化建议报告 ===\n\n";
        
        for (const auto& rec : recommendations) {
            file << "[" << rec.priority << "] " << rec.category << "\n";
            file << "描述: " << rec.description << "\n";
            file << "预期改进: " << rec.expected_improvement << "\n";
            file << "实现难度: " << rec.implementation_effort << "\n";
            
            if (!rec.actionable_steps.empty()) {
                file << "行动步骤:\n";
                for (const auto& step : rec.actionable_steps) {
                    file << "  - " << step << "\n";
                }
            }
            file << "\n";
        }
        
        file.close();
        std::cout << "优化建议已保存到: optimization_recommendations.txt" << std::endl;
    }
    
    void generateThroughputComparisonData(const std::string& filename) {
        std::ofstream file(filename);
        file << "Test Name,Precision,Throughput (GFLOPS)\n";
        
        for (const auto& result : results) {
            file << result.test_name << ","
                 << precisionToString(result.precision) << ","
                 << result.throughput_gflops << "\n";
        }
        
        file.close();
    }
    
    void generateMemoryBandwidthData(const std::string& filename) {
        std::ofstream file(filename);
        file << "Test Name,Precision,Memory Bandwidth (GB/s),Data Size (bytes)\n";
        
        for (const auto& result : results) {
            file << result.test_name << ","
                 << precisionToString(result.precision) << ","
                 << result.memory_bandwidth_gbps << ","
                 << result.data_size_bytes << "\n";
        }
        
        file.close();
    }
    
    void generatePowerEfficiencyData(const std::string& filename) {
        std::ofstream file(filename);
        file << "Test Name,Precision,Power (W),Efficiency (GOPS/W)\n";
        
        for (const auto& result : results) {
            file << result.test_name << ","
                 << precisionToString(result.precision) << ","
                 << result.power_consumption_w << ","
                 << result.efficiency_gops_per_watt << "\n";
        }
        
        file.close();
    }
    
    void generatePrecisionPerformanceData(const std::string& filename) {
        std::ofstream file(filename);
        file << "Precision,Throughput (GFLOPS),Max Error,Mean Error\n";
        
        std::map<BenchmarkResult::PrecisionType, std::vector<BenchmarkResult>> results_by_precision;
        for (const auto& result : results) {
            results_by_precision[result.precision].push_back(result);
        }
        
        for (const auto& [precision, precision_results] : results_by_precision) {
            float avg_throughput = 0, avg_max_error = 0, avg_mean_error = 0;
            for (const auto& result : precision_results) {
                avg_throughput += result.throughput_gflops;
                avg_max_error += result.max_error;
                avg_mean_error += result.mean_error;
            }
            avg_throughput /= precision_results.size();
            avg_max_error /= precision_results.size();
            avg_mean_error /= precision_results.size();
            
            file << precisionToString(precision) << ","
                 << avg_throughput << ","
                 << avg_max_error << ","
                 << avg_mean_error << "\n";
        }
        
        file.close();
    }
    
    float estimatePeakBandwidth() {
        // 估算理论峰值带宽（基于常见GPU）
        int device;
        cudaGetDevice(&device);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device);
        
        // 简化的带宽估算
        if (prop.major >= 8) {
            return 1550.0f; // Ampere/Hopper架构的典型带宽
        } else {
            return 900.0f; // 早期架构的典型带宽
        }
    }
    
    float calculateAverageBandwidthUtilization() {
        float total_utilization = 0;
        int count = 0;
        
        for (const auto& result : results) {
            float theoretical_peak = estimatePeakBandwidth();
            float utilization = result.memory_bandwidth_gbps / theoretical_peak * 100.0f;
            total_utilization += utilization;
            count++;
        }
        
        return count > 0 ? total_utilization / count : 0;
    }
    
    std::string precisionToString(BenchmarkResult::PrecisionType precision) {
        switch (precision) {
            case BenchmarkResult::PrecisionType::FP32: return "FP32";
            case BenchmarkResult::PrecisionType::FP16: return "FP16";
            case BenchmarkResult::PrecisionType::FP8: return "FP8";
            case BenchmarkResult::PrecisionType::INT8: return "INT8";
            default: return "Unknown";
        }
    }
    
    std::string archToString(BenchmarkResult::ArchitectureType arch) {
        switch (arch) {
            case BenchmarkResult::ArchitectureType::AMPERE: return "Ampere";
            case BenchmarkResult::ArchitectureType::HOPPER: return "Hopper";
            default: return "Unknown";
        }
    }
};

#endif // PERFORMANCE_ANALYZER_H