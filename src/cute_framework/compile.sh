#!/bin/bash

# Cute框架Elementwise Add编译脚本
# 用于编译Cute框架实现和性能测试

set -e  # 遇到错误时退出

echo "================================================"
echo "Cute框架Elementwise Add实现编译脚本"
echo "================================================"

# 检查环境
echo "检查编译环境..."

# 检查CUDA
if ! command -v nvcc &> /dev/null; then
    echo "错误: 未找到NVCC编译器"
    echo "请确保CUDA Toolkit已正确安装"
    exit 1
fi

# 检查CMake
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到CMake"
    echo "请确保CMake已正确安装"
    exit 1
fi

# 显示版本信息
echo "CUDA版本:"
nvcc --version

echo ""
echo "CMake版本:"
cmake --version

# 检查GPU
echo ""
echo "检查GPU设备..."
nvidia-smi || echo "警告: 无法获取GPU信息"

# 清理之前的构建
echo ""
echo "清理之前的构建文件..."
if [ -d "build" ]; then
    rm -rf build
    echo "已清理build目录"
fi

# 创建构建目录
echo "创建构建目录..."
mkdir -p build
cd build

# 配置CMake
echo ""
echo "配置CMake项目..."
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
echo ""
echo "开始编译..."
echo "使用 $(nproc) 个并行任务"

# 检查编译是否成功
if make -j$(nproc); then
    echo ""
    echo "================================================"
    echo "编译成功完成！"
    echo "================================================"
    
    echo ""
    echo "生成的可执行文件:"
    if [ -f "cute_elementwise_add" ]; then
        echo "  ✓ cute_elementwise_add"
        ls -lh cute_elementwise_add
    fi
    
    if [ -f "performance_benchmark" ]; then
        echo "  ✓ performance_benchmark"
        ls -lh performance_benchmark
    fi
    
    echo ""
    echo "运行测试:"
    echo "  ./cute_elementwise_add"
    echo "  ./performance_benchmark"
    
    echo ""
    echo "或使用运行脚本:"
    echo "  ../run_benchmark.sh"
    
else
    echo ""
    echo "================================================"
    echo "编译失败！"
    echo "================================================"
    echo ""
    echo "可能的解决方案:"
    echo "1. 检查CUDA Toolkit版本 (需要11.0+)"
    echo "2. 检查GPU驱动版本"
    echo "3. 检查CMake版本 (需要3.18+)"
    echo "4. 查看上方错误信息进行调试"
    
    exit 1
fi

# 返回根目录
cd ..

echo ""
echo "编译脚本执行完成！"