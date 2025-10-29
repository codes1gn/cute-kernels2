#!/usr/bin/env python3
"""
CUDA编译命令生成器
为Hopper架构极致优化版本生成compile_commands.json
"""

import json
import os
import sys
import subprocess
from pathlib import Path

def get_cuda_version():
    """获取CUDA版本"""
    try:
        result = subprocess.run(['nvcc', '--version'], 
                              capture_output=True, text=True)
        for line in result.stdout.split('\n'):
            if 'release' in line:
                # 提取版本号，例如 "release 12.0, V12.0.76"
                version = line.split('release')[1].split(',')[0].strip()
                return version
    except Exception as e:
        print(f"警告: 无法获取CUDA版本: {e}")
    return "12.0"

def get_gpu_info():
    """获取GPU信息"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_capability', 
                              '--format=csv,noheader'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines:
                gpu_info = lines[0].split(', ')
                return {
                    'name': gpu_info[0],
                    'compute_capability': gpu_info[1]
                }
    except Exception as e:
        print(f"警告: 无法获取GPU信息: {e}")
    return {'name': 'Unknown', 'compute_capability': '9.0'}

def generate_compile_commands():
    """生成compile_commands.json"""
    
    # 获取CUDA和GPU信息
    cuda_version = get_cuda_version()
    gpu_info = get_gpu_info()
    
    print(f"CUDA版本: {cuda_version}")
    print(f"GPU: {gpu_info['name']} (计算能力: {gpu_info['compute_capability']})")
    
    # 定义源文件
    source_files = [
        'elementwise_add_hopper.cu',
        'benchmark_hopper.cu',
        'example_hopper.cu'
    ]
    
    # 定义编译命令
    compile_commands = []
    
    for source_file in source_files:
        if os.path.exists(source_file):
            # 基础编译选项
            base_flags = [
                '-arch=sm_90',  # Hopper架构
                '-O3',          # 最高优化级别
                '-std=c++17',   # C++17标准
                '--extended-lambda',
                '--expt-relaxed-constexpr',
                '-lineinfo',
                '-rdc=true',
                '-ftz=true',
                '-prec-div=true',
                '-prec-sqrt=true',
                '-fmad=true',
                '-DUSE_HOPPER_FEATURES=1',
                '-DUSE_THREAD_BLOCK_CLUSTERS=1',
                '-DUSE_TMA=1',
                '-DUSE_DPX=1',
                '-DUSE_TENSOR_CORE=1',
                '-DUSE_FP8=1',
                '-DUSE_ASYNC=1',
                '--maxrregcount=32',
                '-Wno-deprecated-gpu-targets'
            ]
            
            # 根据文件类型添加特定选项
            if 'benchmark' in source_file:
                base_flags.extend([
                    '-DDEBUG_BENCHMARK=1',
                    '-DENABLE_PROFILING=1'
                ])
            elif 'example' in source_file:
                base_flags.extend([
                    '-DDEBUG_EXAMPLE=1'
                ])
            
            # 构建完整命令
            command = ['nvcc', source_file, '-c'] + base_flags
            
            compile_commands.append({
                'directory': os.getcwd(),
                'file': source_file,
                'command': ' '.join(command),
                'output': source_file.replace('.cu', '.o')
            })
    
    # 写入compile_commands.json
    output_file = 'compile_commands.json'
    with open(output_file, 'w') as f:
        json.dump(compile_commands, f, indent=2)
    
    print(f"已生成 {output_file}，包含 {len(compile_commands)} 个编译命令")
    return compile_commands

def verify_hopper_support():
    """验证Hopper架构支持"""
    print("=== 验证Hopper架构支持 ===")
    
    # 检查CUDA版本
    cuda_version = get_cuda_version()
    major_version = int(cuda_version.split('.')[0])
    
    if major_version >= 12:
        print(f"✓ CUDA版本 {cuda_version} 支持Hopper架构")
    else:
        print(f"✗ CUDA版本 {cuda_version} 不支持Hopper架构，需要12.0+")
        return False
    
    # 检查GPU架构
    gpu_info = get_gpu_info()
    if gpu_info['compute_capability'] == '9.0':
        print(f"✓ GPU {gpu_info['name']} 支持Hopper架构")
        return True
    else:
        print(f"✗ GPU {gpu_info['name']} (计算能力: {gpu_info['compute_capability']}) 不支持Hopper架构")
        return False

def print_build_instructions():
    """打印构建说明"""
    print("\n=== 构建说明 ===")
    print("1. 确保安装了CUDA 12.0+")
    print("2. 确保使用Hopper架构GPU (RTX 50系列)")
    print("3. 编译命令:")
    print("   nvcc -arch=sm_90 -O3 -std=c++17 elementwise_add_hopper.cu -o elementwise_add_hopper")
    print("4. 运行示例:")
    print("   ./elementwise_add_hopper")
    print("5. 运行基准测试:")
    print("   nvcc -arch=sm_90 -O3 benchmark_hopper.cu -o benchmark")
    print("   ./benchmark")

if __name__ == '__main__':
    print("=== Hopper架构编译命令生成器 ===")
    
    # 验证Hopper支持
    if not verify_hopper_support():
        print("环境检查失败，请确保使用正确的CUDA版本和GPU架构")
        sys.exit(1)
    
    # 生成编译命令
    try:
        compile_commands = generate_compile_commands()
        print_build_instructions()
        
        print("\n=== 生成完成 ===")
        print(f"共生成 {len(compile_commands)} 个编译命令")
        print("可以使用这些命令进行编译:")
        for cmd in compile_commands:
            print(f"  {cmd['command']}")
            
    except Exception as e:
        print(f"生成编译命令时出错: {e}")
        sys.exit(1)