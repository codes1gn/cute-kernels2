/*
 * 基准测试报告生成器
 * 
 * 功能：
 * - 生成详细的性能报告（JSON/CSV格式）
 * - 创建可视化图表数据
 * - 生成HTML报告
 * - 创建性能对比分析
 */

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <map>
#include <memory>
#include "performance_analyzer.h"

// 报告配置结构
struct ReportConfig {
    bool generate_json = true;
    bool generate_csv = true;
    bool generate_html = true;
    bool generate_charts = true;
    bool include_raw_data = true;
    bool include_statistics = true;
    bool include_recommendations = true;
    std::string output_directory = "./reports";
    std::string report_title = "Tensor Core性能基准测试报告";
};

// 图表数据点结构
struct ChartDataPoint {
    std::string label;
    float x_value;
    float y_value;
    std::string category;
};

// 图表数据集合
struct ChartData {
    std::string title;
    std::string x_axis_label;
    std::string y_axis_label;
    std::vector<ChartDataPoint> data_points;
    std::string chart_type; // "line", "bar", "scatter"
};

// 报告生成器类
class BenchmarkReportGenerator {
private:
    ReportConfig config;
    std::vector<BenchmarkResult> results;
    std::vector<ChartData> chart_data;

public:
    BenchmarkReportGenerator(const ReportConfig& cfg = ReportConfig{}) : config(cfg) {}
    
    // 生成完整报告
    void generateCompleteReport(const std::vector<BenchmarkResult>& benchmark_results) {
        results = benchmark_results;
        
        std::cout << "=== 生成基准测试报告 ===" << std::endl;
        std::cout << "输出目录: " << config.output_directory << std::endl;
        
        // 创建输出目录
        createOutputDirectory();
        
        // 生成各种格式的报告
        if (config.generate_json) {
            generateJSONReport();
        }
        
        if (config.generate_csv) {
            generateCSVReport();
        }
        
        if (config.generate_html) {
            generateHTMLReport();
        }
        
        if (config.generate_charts) {
            generateChartData();
            generateChartDataFiles();
        }
        
        // 生成总结报告
        generateSummaryReport();
        
        std::cout << "报告生成完成!" << std::endl;
    }
    
    // 生成JSON格式报告
    void generateJSONReport() {
        std::string filename = config.output_directory + "/comprehensive_benchmark_report.json";
        std::ofstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "无法创建JSON报告文件: " << filename << std::endl;
            return;
        }
        
        file << "{\n";
        file << "  \"report_info\": {\n";
        file << "    \"title\": \"" << config.report_title << "\",\n";
        file << "    \"generation_time\": \"" << getCurrentTimestamp() << "\",\n";
        file << "    \"total_tests\": " << results.size() << ",\n";
        file << "    \"cuda_version\": \"" << getCUDASVersion() << "\",\n";
        file << "    \"device_info\": " << getDeviceInfoJSON() << "\n";
        file << "  },\n";
        
        // 性能统计摘要
        file << "  \"performance_summary\": {\n";
        auto summary = calculatePerformanceSummary();
        file << "    \"average_throughput_gflops\": " << summary.avg_throughput << ",\n";
        file << "    \"max_throughput_gflops\": " << summary.max_throughput << ",\n";
        file << "    \"average_memory_bandwidth_gbps\": " << summary.avg_bandwidth << ",\n";
        file << "    \"average_power_efficiency\": " << summary.avg_efficiency << ",\n";
        file << "    \"average_tensor_core_utilization\": " << summary.avg_tensor_core_util << "\n";
        file << "  },\n";
        
        // 详细测试结果
        file << "  \"detailed_results\": [\n";
        for (size_t i = 0; i < results.size(); i++) {
            const auto& result = results[i];
            file << "    {\n";
            file << "      \"test_name\": \"" << result.test_name << "\",\n";
            file << "      \"precision\": \"" << precisionToString(result.precision) << "\",\n";
            file << "      \"architecture\": \"" << archToString(result.arch) << "\",\n";
            file << "      \"execution_time_ms\": " << std::fixed << std::setprecision(6) << result.execution_time_ms << ",\n";
            file << "      \"throughput_gflops\": " << result.throughput_gflops << ",\n";
            file << "      \"memory_bandwidth_gbps\": " << result.memory_bandwidth_gbps << ",\n";
            file << "      \"power_consumption_w\": " << result.power_consumption_w << ",\n";
            file << "      \"efficiency_gops_per_watt\": " << result.efficiency_gops_per_watt << ",\n";
            file << "      \"tensor_core_utilization_percent\": " << result.tensor_core_utilization_percent << ",\n";
            file << "      \"data_size_bytes\": " << result.data_size_bytes << ",\n";
            file << "      \"test_iterations\": " << result.test_iterations << ",\n";
            file << "      \"max_error\": " << result.max_error << ",\n";
            file << "      \"mean_error\": " << result.mean_error << ",\n";
            file << "      \"relative_error_percent\": " << result.relative_error_percent << ",\n";
            file << "      \"timestamp\": \"" << result.timestamp << "\"\n";
            file << "    }" << (i < results.size() - 1 ? "," : "") << "\n";
        }
        file << "  ],\n";
        
        // 性能对比分析
        file << "  \"comparative_analysis\": " << generateComparativeAnalysisJSON() << ",\n";
        
        // 优化建议
        file << "  \"optimization_recommendations\": " << generateRecommendationsJSON() << "\n";
        
        file << "}\n";
        file.close();
        
        std::cout << "JSON报告已生成: " << filename << std::endl;
    }
    
    // 生成CSV格式报告
    void generateCSVReport() {
        std::string filename = config.output_directory + "/detailed_benchmark_results.csv";
        std::ofstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "无法创建CSV报告文件: " << filename << std::endl;
            return;
        }
        
        // 写入标题行
        file << "Test Name,Precision,Architecture,Execution Time (ms),Throughput (GFLOPS),"
             << "Memory Bandwidth (GB/s),Power (W),Efficiency (GOPS/W),"
             << "Tensor Core Util (%),Data Size (bytes),Max Error,Mean Error,"
             << "Relative Error (%),Test Iterations,Timestamp\n";
        
        // 写入数据行
        for (const auto& result : results) {
            file << result.test_name << ","
                 << precisionToString(result.precision) << ","
                 << archToString(result.arch) << ","
                 << std::fixed << std::setprecision(6) << result.execution_time_ms << ","
                 << result.throughput_gflops << ","
                 << result.memory_bandwidth_gbps << ","
                 << result.power_consumption_w << ","
                 << result.efficiency_gops_per_watt << ","
                 << result.tensor_core_utilization_percent << ","
                 << result.data_size_bytes << ","
                 << result.max_error << ","
                 << result.mean_error << ","
                 << result.relative_error_percent << ","
                 << result.test_iterations << ","
                 << result.timestamp << "\n";
        }
        
        file.close();
        
        // 生成汇总CSV
        generateSummaryCSV();
        
        std::cout << "CSV报告已生成: " << filename << std::endl;
    }
    
    // 生成HTML报告
    void generateHTMLReport() {
        std::string filename = config.output_directory + "/benchmark_report.html";
        std::ofstream file(filename);
        
        if (!file.is_open()) {
            std::cerr << "无法创建HTML报告文件: " << filename << std::endl;
            return;
        }
        
        file << "<!DOCTYPE html>\n";
        file << "<html lang=\"zh-CN\">\n";
        file << "<head>\n";
        file << "    <meta charset=\"UTF-8\">\n";
        file << "    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n";
        file << "    <title>" << config.report_title << "</title>\n";
        file << "    <script src=\"https://cdn.jsdelivr.net/npm/chart.js\"></script>\n";
        file << "    <style>\n";
        file << "        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }\n";
        file << "        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }\n";
        file << "        h1, h2 { color: #333; border-bottom: 2px solid #007acc; padding-bottom: 10px; }\n";
        file << "        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0; }\n";
        file << "        .summary-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px; text-align: center; }\n";
        file << "        .summary-card h3 { margin: 0 0 10px 0; font-size: 1.2em; }\n";
        file << "        .summary-card .value { font-size: 2em; font-weight: bold; }\n";
        file << "        .chart-container { margin: 30px 0; padding: 20px; background-color: #fafafa; border-radius: 8px; }\n";
        file << "        table { width: 100%; border-collapse: collapse; margin: 20px 0; }\n";
        file << "        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }\n";
        file << "        th { background-color: #007acc; color: white; }\n";
        file << "        tr:nth-child(even) { background-color: #f2f2f2; }\n";
        file << "        .recommendation { background-color: #e8f5e8; border-left: 4px solid #4caf50; padding: 15px; margin: 10px 0; }\n";
        file << "        .warning { background-color: #fff3cd; border-left: 4px solid #ffc107; padding: 15px; margin: 10px 0; }\n";
        file << "    </style>\n";
        file << "</head>\n";
        file << "<body>\n";
        file << "    <div class=\"container\">\n";
        file << "        <h1>" << config.report_title << "</h1>\n";
        file << "        <p><strong>生成时间:</strong> " << getCurrentTimestamp() << "</p>\n";
        file << "        <p><strong>总测试数量:</strong> " << results.size() << "</p>\n";
        
        // 生成摘要卡片
        generateSummaryCards(file);
        
        // 生成性能图表
        generatePerformanceCharts(file);
        
        // 生成详细结果表格
        generateResultsTable(file);
        
        // 生成性能对比分析
        generateComparativeAnalysisHTML(file);
        
        // 生成优化建议
        generateRecommendationsHTML(file);
        
        file << "    </div>\n";
        file << "</body>\n";
        file << "</html>\n";
        
        file.close();
        
        std::cout << "HTML报告已生成: " << filename << std::endl;
    }

private:
    void createOutputDirectory() {
        // 简化的目录创建逻辑
        system(("mkdir -p " + config.output_directory).c_str());
    }
    
    struct PerformanceSummary {
        float avg_throughput = 0;
        float max_throughput = 0;
        float avg_bandwidth = 0;
        float avg_efficiency = 0;
        float avg_tensor_core_util = 0;
    };
    
    PerformanceSummary calculatePerformanceSummary() {
        PerformanceSummary summary;
        
        if (results.empty()) return summary;
        
        float total_throughput = 0, total_bandwidth = 0, total_efficiency = 0, total_tensor_core = 0;
        float max_throughput = 0;
        
        for (const auto& result : results) {
            total_throughput += result.throughput_gflops;
            total_bandwidth += result.memory_bandwidth_gbps;
            total_efficiency += result.efficiency_gops_per_watt;
            total_tensor_core += result.tensor_core_utilization_percent;
            max_throughput = std::max(max_throughput, result.throughput_gflops);
        }
        
        summary.avg_throughput = total_throughput / results.size();
        summary.max_throughput = max_throughput;
        summary.avg_bandwidth = total_bandwidth / results.size();
        summary.avg_efficiency = total_efficiency / results.size();
        summary.avg_tensor_core_util = total_tensor_core / results.size();
        
        return summary;
    }
    
    std::string getCurrentTimestamp() {
        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    }
    
    std::string getCUDASVersion() {
        int version;
        cudaRuntimeGetVersion(&version);
        int major = version / 1000;
        int minor = (version % 1000) / 10;
        return std::to_string(major) + "." + std::to_string(minor);
    }
    
    std::string getDeviceInfoJSON() {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        
        std::stringstream ss;
        ss << "{\n";
        ss << "      \"name\": \"" << prop.name << "\",\n";
        ss << "      \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        ss << "      \"total_global_memory\": " << prop.totalGlobalMem << ",\n";
        ss << "      \"max_threads_per_block\": " << prop.maxThreadsPerBlock << ",\n";
        ss << "      \"multi_processor_count\": " << prop.multiProcessorCount << "\n";
        ss << "    }";
        
        return ss.str();
    }
    
    std::string generateComparativeAnalysisJSON() {
        std::stringstream ss;
        ss << "{\n";
        ss << "    \"elementwise_vs_matrix_multiply\": {\n";
        
        auto add_results = filterResults("Add");
        auto matmul_results = filterResults("MatMul");
        
        if (!add_results.empty() && !matmul_results.empty()) {
            float add_avg_throughput = calculateAverageThroughput(add_results);
            float matmul_avg_throughput = calculateAverageThroughput(matmul_results);
            float speedup = matmul_avg_throughput / add_avg_throughput;
            
            ss << "      \"add_average_throughput\": " << add_avg_throughput << ",\n";
            ss << "      \"matmul_average_throughput\": " << matmul_avg_throughput << ",\n";
            ss << "      \"speedup_factor\": " << speedup << ",\n";
            ss << "      \"recommendation\": \"" << (speedup > 1.5 ? "Matrix Multiply性能更优" : "性能相近，根据场景选择") << "\"\n";
        } else {
            ss << "      \"message\": \"数据不足，无法进行比较\"\n";
        }
        
        ss << "    },\n";
        ss << "    \"precision_comparison\": " << generatePrecisionComparisonJSON() << "\n";
        ss << "  }";
        
        return ss.str();
    }
    
    std::string generatePrecisionComparisonJSON() {
        std::stringstream ss;
        ss << "{\n";
        
        std::map<BenchmarkResult::PrecisionType, std::vector<BenchmarkResult>> results_by_precision;
        for (const auto& result : results) {
            results_by_precision[result.precision].push_back(result);
        }
        
        bool first = true;
        for (const auto& [precision, precision_results] : results_by_precision) {
            if (!first) ss << ",\n";
            first = false;
            
            float avg_throughput = calculateAverageThroughput(precision_results);
            float avg_error = calculateAverageError(precision_results);
            
            ss << "    \"" << precisionToString(precision) << "\": {\n";
            ss << "      \"average_throughput\": " << avg_throughput << ",\n";
            ss << "      \"average_error\": " << avg_error << ",\n";
            ss << "      \"test_count\": " << precision_results.size() << "\n";
            ss << "    }";
        }
        
        ss << "\n  }";
        return ss.str();
    }
    
    std::string generateRecommendationsJSON() {
        std::stringstream ss;
        ss << "[\n";
        
        auto recommendations = generateRecommendations();
        for (size_t i = 0; i < recommendations.size(); i++) {
            const auto& rec = recommendations[i];
            ss << "    {\n";
            ss << "      \"category\": \"" << rec.category << "\",\n";
            ss << "      \"priority\": \"" << rec.priority << "\",\n";
            ss << "      \"description\": \"" << rec.description << "\",\n";
            ss << "      \"expected_improvement\": \"" << rec.expected_improvement << "\",\n";
            ss << "      \"implementation_effort\": \"" << rec.implementation_effort << "\"\n";
            ss << "    }" << (i < recommendations.size() - 1 ? "," : "") << "\n";
        }
        
        ss << "  ]";
        return ss.str();
    }
    
    void generateSummaryCSV() {
        std::string filename = config.output_directory + "/summary_statistics.csv";
        std::ofstream file(filename);
        
        file << "Metric,Average,Maximum,Minimum,Standard Deviation\n";
        
        auto summary = calculatePerformanceSummary();
        
        // 计算统计数据
        std::vector<float> throughputs, bandwidths, efficiencies;
        for (const auto& result : results) {
            throughputs.push_back(result.throughput_gflops);
            bandwidths.push_back(result.memory_bandwidth_gbps);
            efficiencies.push_back(result.efficiency_gops_per_watt);
        }
        
        file << "Throughput (GFLOPS)," << calculateAverage(throughputs) << "," 
             << calculateMaximum(throughputs) << "," << calculateMinimum(throughputs) << ","
             << calculateStandardDeviation(throughputs) << "\n";
        
        file << "Memory Bandwidth (GB/s)," << calculateAverage(bandwidths) << ","
             << calculateMaximum(bandwidths) << "," << calculateMinimum(bandwidths) << ","
             << calculateStandardDeviation(bandwidths) << "\n";
        
        file << "Power Efficiency (GOPS/W)," << calculateAverage(efficiencies) << ","
             << calculateMaximum(efficiencies) << "," << calculateMinimum(efficiencies) << ","
             << calculateStandardDeviation(efficiencies) << "\n";
        
        file.close();
    }
    
    void generateChartData() {
        chart_data.clear();
        
        // 吞吐量对比图表
        ChartData throughput_chart;
        throughput_chart.title = "不同测试的吞吐量对比";
        throughput_chart.x_axis_label = "测试名称";
        throughput_chart.y_axis_label = "吞吐量 (GFLOPS)";
        throughput_chart.chart_type = "bar";
        
        for (const auto& result : results) {
            ChartDataPoint point;
            point.label = result.test_name;
            point.x_value = static_cast<float>(chart_data.size());
            point.y_value = result.throughput_gflops;
            point.category = precisionToString(result.precision);
            throughput_chart.data_points.push_back(point);
        }
        
        chart_data.push_back(throughput_chart);
        
        // 精度vs性能图表
        ChartData precision_chart;
        precision_chart.title = "不同精度的性能对比";
        precision_chart.x_axis_label = "精度类型";
        precision_chart.y_axis_label = "吞吐量 (GFLOPS)";
        precision_chart.chart_type = "bar";
        
        std::map<BenchmarkResult::PrecisionType, float> precision_avg_throughput;
        for (const auto& result : results) {
            precision_avg_throughput[result.precision] += result.throughput_gflops;
        }
        
        int idx = 0;
        for (const auto& [precision, throughput] : precision_avg_throughput) {
            ChartDataPoint point;
            point.label = precisionToString(precision);
            point.x_value = static_cast<float>(idx++);
            point.y_value = throughput; // 这里需要除以测试数量
            point.category = "Precision";
            precision_chart.data_points.push_back(point);
        }
        
        chart_data.push_back(precision_chart);
    }
    
    void generateChartDataFiles() {
        for (const auto& chart : chart_data) {
            std::string filename = config.output_directory + "/chart_" + 
                                 std::string(chart.title.begin(), chart.title.end()) + ".csv";
            std::ofstream file(filename);
            
            file << "Label,X_Value,Y_Value,Category\n";
            for (const auto& point : chart.data_points) {
                file << point.label << "," << point.x_value << "," 
                     << point.y_value << "," << point.category << "\n";
            }
            
            file.close();
        }
    }
    
    void generateSummaryCards(std::ofstream& file) {
        auto summary = calculatePerformanceSummary();
        
        file << "        <div class=\"summary-grid\">\n";
        file << "            <div class=\"summary-card\">\n";
        file << "                <h3>平均吞吐量</h3>\n";
        file << "                <div class=\"value\">" << std::fixed << std::setprecision(1) 
             << summary.avg_throughput << "</div>\n";
        file << "                <div>GFLOPS</div>\n";
        file << "            </div>\n";
        file << "            <div class=\"summary-card\">\n";
        file << "                <h3>最大吞吐量</h3>\n";
        file << "                <div class=\"value\">" << summary.max_throughput << "</div>\n";
        file << "                <div>GFLOPS</div>\n";
        file << "            </div>\n";
        file << "            <div class=\"summary-card\">\n";
        file << "                <h3>平均内存带宽</h3>\n";
        file << "                <div class=\"value\">" << summary.avg_bandwidth << "</div>\n";
        file << "                <div>GB/s</div>\n";
        file << "            </div>\n";
        file << "            <div class=\"summary-card\">\n";
        file << "                <h3>平均功耗效率</h3>\n";
        file << "                <div class=\"value\">" << summary.avg_efficiency << "</div>\n";
        file << "                <div>GOPS/W</div>\n";
        file << "            </div>\n";
        file << "        </div>\n";
    }
    
    void generatePerformanceCharts(std::ofstream& file) {
        file << "        <div class=\"chart-container\">\n";
        file << "            <h2>性能图表</h2>\n";
        file << "            <canvas id=\"throughputChart\" width=\"400\" height=\"200\"></canvas>\n";
        file << "            <script>\n";
        file << "                var ctx = document.getElementById('throughputChart').getContext('2d');\n";
        file << "                var chart = new Chart(ctx, {\n";
        file << "                    type: 'bar',\n";
        file << "                    data: {\n";
        file << "                        labels: [";
        
        // 生成标签
        for (size_t i = 0; i < results.size(); i++) {
            file << "'" << results[i].test_name << "'";
            if (i < results.size() - 1) file << ",";
        }
        
        file << "],\n";
        file << "                        datasets: [{\n";
        file << "                            label: '吞吐量 (GFLOPS)',\n";
        file << "                            data: [";
        
        // 生成数据
        for (size_t i = 0; i < results.size(); i++) {
            file << results[i].throughput_gflops;
            if (i < results.size() - 1) file << ",";
        }
        
        file << "],\n";
        file << "                            backgroundColor: 'rgba(54, 162, 235, 0.6)',\n";
        file << "                            borderColor: 'rgba(54, 162, 235, 1)',\n";
        file << "                            borderWidth: 1\n";
        file << "                        }]\n";
        file << "                    },\n";
        file << "                    options: {\n";
        file << "                        responsive: true,\n";
        file << "                        scales: {\n";
        file << "                            y: {\n";
        file << "                                beginAtZero: true\n";
        file << "                            }\n";
        file << "                        }\n";
        file << "                    }\n";
        file << "                });\n";
        file << "            </script>\n";
        file << "        </div>\n";
    }
    
    void generateResultsTable(std::ofstream& file) {
        file << "        <h2>详细测试结果</h2>\n";
        file << "        <table>\n";
        file << "            <thead>\n";
        file << "                <tr>\n";
        file << "                    <th>测试名称</th>\n";
        file << "                    <th>精度</th>\n";
        file << "                    <th>架构</th>\n";
        file << "                    <th>执行时间 (ms)</th>\n";
        file << "                    <th>吞吐量 (GFLOPS)</th>\n";
        file << "                    <th>内存带宽 (GB/s)</th>\n";
        file << "                    <th>功耗效率 (GOPS/W)</th>\n";
        file << "                </tr>\n";
        file << "            </thead>\n";
        file << "            <tbody>\n";
        
        for (const auto& result : results) {
            file << "                <tr>\n";
            file << "                    <td>" << result.test_name << "</td>\n";
            file << "                    <td>" << precisionToString(result.precision) << "</td>\n";
            file << "                    <td>" << archToString(result.arch) << "</td>\n";
            file << "                    <td>" << std::fixed << std::setprecision(3) << result.execution_time_ms << "</td>\n";
            file << "                    <td>" << result.throughput_gflops << "</td>\n";
            file << "                    <td>" << result.memory_bandwidth_gbps << "</td>\n";
            file << "                    <td>" << result.efficiency_gops_per_watt << "</td>\n";
            file << "                </tr>\n";
        }
        
        file << "            </tbody>\n";
        file << "        </table>\n";
    }
    
    void generateComparativeAnalysisHTML(std::ofstream& file) {
        file << "        <h2>性能对比分析</h2>\n";
        
        auto add_results = filterResults("Add");
        auto matmul_results = filterResults("MatMul");
        
        if (!add_results.empty() && !matmul_results.empty()) {
            float add_avg = calculateAverageThroughput(add_results);
            float matmul_avg = calculateAverageThroughput(matmul_results);
            float speedup = matmul_avg / add_avg;
            
            file << "        <div class=\"recommendation\">\n";
            file << "            <h3>Elementwise Add vs Matrix Multiply</h3>\n";
            file << "            <p><strong>Elementwise Add平均吞吐量:</strong> " << add_avg << " GFLOPS</p>\n";
            file << "            <p><strong>Matrix Multiply平均吞吐量:</strong> " << matmul_avg << " GFLOPS</p>\n";
            file << "            <p><strong>性能倍数:</strong> " << std::fixed << std::setprecision(2) << speedup << "x</p>\n";
            file << "            <p><strong>结论:</strong> " 
                 << (speedup > 1.5 ? "Matrix Multiply在性能上有显著优势" : "两种方法性能相近") << "</p>\n";
            file << "        </div>\n";
        }
    }
    
    void generateRecommendationsHTML(std::ofstream& file) {
        file << "        <h2>优化建议</h2>\n";
        
        auto recommendations = generateRecommendations();
        
        for (const auto& rec : recommendations) {
            std::string class_name = (rec.priority == "High") ? "warning" : "recommendation";
            
            file << "        <div class=\"" << class_name << "\">\n";
            file << "            <h3>[" << rec.priority << "] " << rec.category << "</h3>\n";
            file << "            <p><strong>描述:</strong> " << rec.description << "</p>\n";
            file << "            <p><strong>预期改进:</strong> " << rec.expected_improvement << "</p>\n";
            file << "            <p><strong>实现难度:</strong> " << rec.implementation_effort << "</p>\n";
            file << "        </div>\n";
        }
    }
    
    void generateSummaryReport() {
        std::string filename = config.output_directory + "/summary_report.txt";
        std::ofstream file(filename);
        
        file << "=== " << config.report_title << " ===\n\n";
        file << "生成时间: " << getCurrentTimestamp() << "\n";
        file << "总测试数量: " << results.size() << "\n\n";
        
        auto summary = calculatePerformanceSummary();
        
        file << "=== 性能摘要 ===\n";
        file << "平均吞吐量: " << summary.avg_throughput << " GFLOPS\n";
        file << "最大吞吐量: " << summary.max_throughput << " GFLOPS\n";
        file << "平均内存带宽: " << summary.avg_bandwidth << " GB/s\n";
        file << "平均功耗效率: " << summary.avg_efficiency << " GOPS/W\n";
        file << "平均Tensor Core利用率: " << summary.avg_tensor_core_util << "%\n\n";
        
        file << "=== 关键发现 ===\n";
        file << generateKeyFindings() << "\n";
        
        file.close();
        
        std::cout << "总结报告已生成: " << filename << std::endl;
    }
    
    std::string generateKeyFindings() {
        std::stringstream findings;
        
        // Tensor Core利用率分析
        float avg_tensor_core_util = 0;
        for (const auto& result : results) {
            avg_tensor_core_util += result.tensor_core_utilization_percent;
        }
        avg_tensor_core_util /= results.size();
        
        if (avg_tensor_core_util < 30.0f) {
            findings << "• Tensor Core利用率较低 (" << avg_tensor_core_util << "%)，建议使用Tensor Core优化\n";
        }
        
        // 内存带宽分析
        float avg_bandwidth = 0;
        for (const auto& result : results) {
            avg_bandwidth += result.memory_bandwidth_gbps;
        }
        avg_bandwidth /= results.size();
        
        if (avg_bandwidth < 500.0f) {
            findings << "• 内存带宽利用率有提升空间 (" << avg_bandwidth << " GB/s)\n";
        }
        
        // 功耗效率分析
        float avg_efficiency = 0;
        for (const auto& result : results) {
            avg_efficiency += result.efficiency_gops_per_watt;
        }
        avg_efficiency /= results.size();
        
        if (avg_efficiency < 10.0f) {
            findings << "• 功耗效率有待提升 (" << avg_efficiency << " GOPS/W)\n";
        }
        
        return findings.str();
    }
    
    // 辅助函数
    std::vector<BenchmarkResult> filterResults(const std::string& pattern) {
        std::vector<BenchmarkResult> filtered;
        for (const auto& result : results) {
            if (result.test_name.find(pattern) != std::string::npos) {
                filtered.push_back(result);
            }
        }
        return filtered;
    }
    
    float calculateAverageThroughput(const std::vector<BenchmarkResult>& results) {
        if (results.empty()) return 0;
        float total = 0;
        for (const auto& result : results) {
            total += result.throughput_gflops;
        }
        return total / results.size();
    }
    
    float calculateAverageError(const std::vector<BenchmarkResult>& results) {
        if (results.empty()) return 0;
        float total = 0;
        for (const auto& result : results) {
            total += result.mean_error;
        }
        return total / results.size();
    }
    
    float calculateAverage(const std::vector<float>& values) {
        if (values.empty()) return 0;
        return std::accumulate(values.begin(), values.end(), 0.0f) / values.size();
    }
    
    float calculateMaximum(const std::vector<float>& values) {
        if (values.empty()) return 0;
        return *std::max_element(values.begin(), values.end());
    }
    
    float calculateMinimum(const std::vector<float>& values) {
        if (values.empty()) return 0;
        return *std::min_element(values.begin(), values.end());
    }
    
    float calculateStandardDeviation(const std::vector<float>& values) {
        if (values.size() < 2) return 0;
        float mean = calculateAverage(values);
        float variance = 0;
        for (float value : values) {
            variance += (value - mean) * (value - mean);
        }
        return std::sqrt(variance / values.size());
    }
    
    std::vector<OptimizationRecommendation> generateRecommendations() {
        std::vector<OptimizationRecommendation> recommendations;
        
        // Tensor Core优化建议
        float avg_tensor_core_util = 0;
        for (const auto& result : results) {
            avg_tensor_core_util += result.tensor_core_utilization_percent;
        }
        avg_tensor_core_util /= results.size();
        
        if (avg_tensor_core_util < 50.0f) {
            OptimizationRecommendation rec;
            rec.category = "Tensor Core优化";
            rec.priority = "High";
            rec.description = "Tensor Core利用率较低，存在显著优化空间";
            rec.expected_improvement = "20-50%性能提升";
            rec.implementation_effort = "Medium";
            recommendations.push_back(rec);
        }
        
        // 内存优化建议
        float avg_bandwidth = 0;
        for (const auto& result : results) {
            avg_bandwidth += result.memory_bandwidth_gbps;
        }
        avg_bandwidth /= results.size();
        
        if (avg_bandwidth < 600.0f) {
            OptimizationRecommendation rec;
            rec.category = "内存访问优化";
            rec.priority = "High";
            rec.description = "内存带宽利用率较低";
            rec.expected_improvement = "15-30%性能提升";
            rec.implementation_effort = "Medium";
            recommendations.push_back(rec);
        }
        
        return recommendations;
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

// 主函数示例
int main() {
    // 示例用法
    ReportConfig config;
    config.output_directory = "./benchmark_reports";
    config.generate_json = true;
    config.generate_csv = true;
    config.generate_html = true;
    config.generate_charts = true;
    
    BenchmarkReportGenerator generator(config);
    
    // 这里应该传入实际的基准测试结果
    std::vector<BenchmarkResult> dummy_results; // 空的测试结果
    
    // generator.generateCompleteReport(dummy_results);
    
    std::cout << "基准测试报告生成器已准备就绪" << std::endl;
    std::cout << "请从主测试程序调用 generateCompleteReport() 方法" << std::endl;
    
    return 0;
}