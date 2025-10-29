#!/bin/bash

# Cute Tensor Core 快速构建脚本
# 用于快速设置和构建Cute框架Tensor Core矩阵乘法项目

set -e

echo "=== Cute Tensor Core 快速构建脚本 ==="
echo

# 检查CUDA是否安装
if ! command -v nvcc &> /dev/null; then
    echo "错误: 未找到nvcc。请确保CUDA Toolkit已正确安装。"
    exit 1
fi

# 检查CMake是否安装
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到cmake。请安装CMake 3.18+。"
    exit 1
fi

echo "✓ CUDA版本: $(nvcc --version | grep release | cut -d' ' -f6)"
echo "✓ CMake版本: $(cmake --version | head -n1 | cut -d' ' -f3)"
echo

# 获取GPU信息
echo "检测GPU信息..."
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -n1)
    GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
    echo "✓ GPU: $GPU_NAME"
    echo "✓ GPU内存: ${GPU_MEMORY}MB"
else
    echo "⚠ 无法检测GPU信息 (nvidia-smi未找到)"
fi
echo

# 创建构建目录
BUILD_DIR="build"
if [ -d "$BUILD_DIR" ]; then
    echo "清理现有构建目录..."
    rm -rf "$BUILD_DIR"
fi

mkdir "$BUILD_DIR"
cd "$BUILD_DIR"

echo "配置CMake..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_TENSOR_CORE=ON \
    -DENABLE_TMA=ON \
    -DENABLE_FP16=ON \
    -DENABLE_FP8=ON \
    -DENABLE_INT8=ON

echo
echo "编译项目..."
make -j$(nproc)

echo
echo "=== 构建完成! ==="
echo
echo "可执行文件位置:"
echo "  - 性能测试: $(pwd)/bin/cute_tensor_core_benchmark"
echo "  - 使用示例: $(pwd)/bin/cute_tensor_core_examples"
echo
echo "运行测试:"
echo "  cd $(pwd)"
echo "  ./bin/cute_tensor_core_benchmark"
echo "  ./bin/cute_tensor_core_examples"
echo

# 运行快速测试
read -p "是否立即运行快速测试? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "运行快速测试..."
    echo
    
    echo "1. 运行性能测试..."
    ./bin/cute_tensor_core_benchmark
    
    echo
    echo "2. 运行示例代码..."
    ./bin/cute_tensor_core_examples
fi

echo
echo "构建脚本执行完成!"