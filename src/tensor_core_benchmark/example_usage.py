#!/usr/bin/env python3
"""
Tensor Core基准测试套件使用示例
演示如何使用Python脚本自动化测试流程
"""

import os
import sys
import json
import subprocess
import time
import argparse
from pathlib import Path
from datetime import datetime

class TensorCoreBenchmarkRunner:
    """Tensor Core基准测试运行器"""
    
    def __init__(self, config_file="config.json"):
        self.config_file = config_file
        self.config = self.load_config()
        self.project_root = Path(__file__).parent
        self.build_dir = self.project_root / "build"
        self.reports_dir = self.project_root / "reports"
        
    def load_config(self):
        """加载配置文件"""
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"配置文件 {self.config_file} 不存在，使用默认配置")
            return self.get_default_config()
        except json.JSONDecodeError as e:
            print(f"配置文件格式错误: {e}")
            sys.exit(1)
    
    def get_default_config(self):
        """获取默认配置"""
        return {
            "test_configuration": {
                "default_iterations": 100,
                "warmup_iterations": 10
            },
            "benchmark_settings": {
                "elementwise_add": {"enabled": True, "iterations": 100},
                "matrix_multiply": {"enabled": True, "iterations": 50}
            },
            "report_generation": {
                "generate_json": True,
                "generate_csv": True,
                "generate_html": True
            }
        }
    
    def check_environment(self):
        """检查运行环境"""
        print("=== 环境检查 ===")
        
        # 检查CUDA
        try:
            result = subprocess.run(['nvcc', '--version'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✓ CUDA编译器可用")
                version_line = [line for line in result.stdout.split('\n') 
                              if 'release' in line][0]
                print(f"  版本: {version_line.strip()}")
            else:
                print("✗ CUDA编译器不可用")
                return False
        except FileNotFoundError:
            print("✗ 未找到nvcc，请安装CUDA Toolkit")
            return False
        
        # 检查CMake
        try:
            result = subprocess.run(['cmake', '--version'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✓ CMake可用")
                version_line = result.stdout.split('\n')[0]
                print(f"  版本: {version_line}")
            else:
                print("✗ CMake不可用")
                return False
        except FileNotFoundError:
            print("✗ 未找到CMake，请安装CMake 3.18+")
            return False
        
        # 检查GPU
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap', 
                                  '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                gpu_info = result.stdout.strip().split(', ')
                print(f"✓ GPU可用: {gpu_info[0]} (计算能力: {gpu_info[1]})")
            else:
                print("⚠ 未检测到NVIDIA GPU")
        except FileNotFoundError:
            print("⚠ 未找到nvidia-smi")
        
        return True
    
    def build_project(self):
        """构建项目"""
        print("\n=== 构建项目 ===")
        
        # 创建构建目录
        if self.build_dir.exists():
            import shutil
            shutil.rmtree(self.build_dir)
        self.build_dir.mkdir()
        
        # 配置CMake
        print("配置CMake...")
        cmake_cmd = [
            'cmake', '..',
            '-DCMAKE_BUILD_TYPE=Release',
            '-DCUDA_ARCH=auto'
        ]
        
        result = subprocess.run(cmake_cmd, cwd=self.build_dir, 
                              capture_output=True, text=True)
        if result.returncode != 0:
            print("✗ CMake配置失败")
            print(result.stderr)
            return False
        
        print("✓ CMake配置成功")
        
        # 编译
        print("编译项目...")
        make_cmd = ['make', '-j4']
        result = subprocess.run(make_cmd, cwd=self.build_dir, 
                              capture_output=True, text=True)
        if result.returncode != 0:
            print("✗ 编译失败")
            print(result.stderr)
            return False
        
        print("✓ 编译成功")
        return True
    
    def run_benchmark(self, test_type="all"):
        """运行基准测试"""
        print(f"\n=== 运行基准测试 ({test_type}) ===")
        
        benchmark_exe = self.build_dir / "tensor_core_benchmark"
        if not benchmark_exe.exists():
            print("✗ 基准测试可执行文件不存在")
            return False
        
        # 创建报告目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = self.reports_dir / f"benchmark_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # 运行测试
        cmd = [str(benchmark_exe)]
        if test_type == "elementwise":
            cmd.extend(['--test-type', 'elementwise'])
        elif test_type == "matrix_multiply":
            cmd.extend(['--test-type', 'matmul'])
        
        cmd.extend(['--output-dir', str(report_dir)])
        
        print(f"执行命令: {' '.join(cmd)}")
        
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        end_time = time.time()
        
        print(f"执行时间: {end_time - start_time:.2f} 秒")
        
        if result.returncode == 0:
            print("✓ 基准测试完成")
            if result.stdout:
                print("输出:")
                print(result.stdout)
        else:
            print("✗ 基准测试失败")
            if result.stderr:
                print("错误:")
                print(result.stderr)
            if result.stdout:
                print("输出:")
                print(result.stdout)
            return False
        
        return report_dir
    
    def run_integration_tests(self):
        """运行集成测试"""
        print("\n=== 运行集成测试 ===")
        
        test_exe = self.build_dir / "integration_test_suite"
        if not test_exe.exists():
            print("✗ 集成测试可执行文件不存在")
            return False
        
        cmd = [str(test_exe)]
        
        print(f"执行命令: {' '.join(cmd)}")
        
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        end_time = time.time()
        
        print(f"执行时间: {end_time - start_time:.2f} 秒")
        
        if result.returncode == 0:
            print("✓ 集成测试完成")
        else:
            print("✗ 集成测试失败")
            if result.stderr:
                print("错误:")
                print(result.stderr)
            if result.stdout:
                print("输出:")
                print(result.stdout)
            return False
        
        return True
    
    def analyze_results(self, report_dir):
        """分析结果"""
        print("\n=== 分析结果 ===")
        
        # 查找结果文件
        json_files = list(report_dir.glob("*.json"))
        csv_files = list(report_dir.glob("*.csv"))
        html_files = list(report_dir.glob("*.html"))
        
        print(f"找到 {len(json_files)} 个JSON文件")
        print(f"找到 {len(csv_files)} 个CSV文件")
        print(f"找到 {len(html_files)} 个HTML文件")
        
        # 分析JSON结果
        if json_files:
            for json_file in json_files:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    if 'performance_summary' in data:
                        summary = data['performance_summary']
                        print("\n性能摘要:")
                        print(f"  平均吞吐量: {summary.get('average_throughput_gflops', 'N/A')} GFLOPS")
                        print(f"  最大吞吐量: {summary.get('max_throughput_gflops', 'N/A')} GFLOPS")
                        print(f"  平均内存带宽: {summary.get('average_memory_bandwidth_gbps', 'N/A')} GB/s")
                        print(f"  平均功耗效率: {summary.get('average_power_efficiency', 'N/A')} GOPS/W")
                    
                    if 'detailed_results' in data:
                        results = data['detailed_results']
                        print(f"\n详细结果 ({len(results)} 个测试):")
                        for result in results[:5]:  # 只显示前5个
                            print(f"  {result.get('test_name', 'Unknown')}: "
                                  f"{result.get('throughput_gflops', 0):.2f} GFLOPS")
                        if len(results) > 5:
                            print(f"  ... 还有 {len(results) - 5} 个结果")
                
                except Exception as e:
                    print(f"分析 {json_file} 时出错: {e}")
        
        # 生成分析摘要
        self.generate_analysis_summary(report_dir)
    
    def generate_analysis_summary(self, report_dir):
        """生成分析摘要"""
        summary_file = report_dir / "analysis_summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=== Tensor Core基准测试分析摘要 ===\n\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 这里可以添加更详细的分析逻辑
            f.write("主要发现:\n")
            f.write("1. 性能测试已完成\n")
            f.write("2. 详细数据请查看JSON和CSV文件\n")
            f.write("3. HTML报告提供了可视化分析\n\n")
            
            f.write("建议:\n")
            f.write("- 查看HTML报告获取详细分析\n")
            f.write("- 对比不同精度的性能表现\n")
            f.write("- 关注内存带宽利用率\n")
            f.write("- 考虑Tensor Core优化\n")
        
        print(f"分析摘要已保存到: {summary_file}")
    
    def run_complete_workflow(self):
        """运行完整工作流程"""
        print("=== Tensor Core基准测试完整流程 ===\n")
        
        # 1. 环境检查
        if not self.check_environment():
            print("环境检查失败，退出")
            return False
        
        # 2. 构建项目
        if not self.build_project():
            print("构建失败，退出")
            return False
        
        # 3. 运行基准测试
        report_dir = self.run_benchmark()
        if not report_dir:
            print("基准测试失败")
            return False
        
        # 4. 运行集成测试
        if not self.run_integration_tests():
            print("集成测试失败")
            return False
        
        # 5. 分析结果
        self.analyze_results(report_dir)
        
        print(f"\n=== 测试完成 ===")
        print(f"报告目录: {report_dir}")
        print("主要文件:")
        for file_path in report_dir.glob("*"):
            if file_path.is_file():
                print(f"  - {file_path.name}")
        
        return True
    
    def quick_test(self):
        """快速测试"""
        print("=== 快速测试 ===")
        
        # 检查可执行文件是否存在
        benchmark_exe = self.build_dir / "tensor_core_benchmark"
        if not benchmark_exe.exists():
            print("构建项目...")
            if not self.build_project():
                return False
        
        # 运行简单测试
        print("运行快速测试...")
        cmd = [str(benchmark_exe), "--quick-test"]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ 快速测试通过")
            return True
        else:
            print("✗ 快速测试失败")
            return False

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Tensor Core基准测试运行器")
    parser.add_argument("--config", default="config.json", 
                       help="配置文件路径")
    parser.add_argument("--mode", choices=["full", "quick", "benchmark", "integration"], 
                       default="full", help="运行模式")
    parser.add_argument("--build-only", action="store_true", 
                       help="仅构建，不运行测试")
    parser.add_argument("--test-only", action="store_true", 
                       help="仅运行测试，使用现有构建")
    
    args = parser.parse_args()
    
    # 创建运行器
    runner = TensorCoreBenchmarkRunner(args.config)
    
    try:
        if args.build_only:
            print("=== 仅构建模式 ===")
            success = runner.check_environment() and runner.build_project()
        elif args.test_only:
            print("=== 仅测试模式 ===")
            if args.mode == "benchmark":
                success = runner.run_benchmark() is not None
            elif args.mode == "integration":
                success = runner.run_integration_tests()
            else:
                success = runner.run_complete_workflow()
        elif args.mode == "quick":
            print("=== 快速测试模式 ===")
            success = runner.quick_test()
        elif args.mode == "benchmark":
            print("=== 基准测试模式 ===")
            success = runner.check_environment() and runner.build_project()
            if success:
                runner.run_benchmark()
        elif args.mode == "integration":
            print("=== 集成测试模式 ===")
            success = runner.check_environment() and runner.build_project()
            if success:
                runner.run_integration_tests()
        else:  # full mode
            success = runner.run_complete_workflow()
        
        if success:
            print("\n🎉 所有任务完成成功！")
            sys.exit(0)
        else:
            print("\n❌ 任务执行失败")
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\n\n用户中断执行")
        sys.exit(1)
    except Exception as e:
        print(f"\n执行过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()