#!/bin/bash

# CUDA Elementwise Add 编译脚本

echo "=== CUDA Elementwise Add 编译脚本 ==="

# 检查CUDA是否安装
if ! command -v nvcc &> /dev/null; then
    echo "错误: 未找到nvcc编译器，请确保CUDA已正确安装"
    exit 1
fi

# 显示CUDA版本
echo "CUDA版本:"
nvcc --version

# 创建构建目录
echo "创建构建目录..."
mkdir -p build
cd build

# 配置CMake
echo "配置CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译项目
echo "编译项目..."
make -j$(nproc)

# 检查编译结果
if [ $? -eq 0 ]; then
    echo "编译成功！"
    echo "可执行文件位置: ./bin/test_performance"
    echo ""
    echo "运行测试:"
    echo "  ./bin/test_performance"
else
    echo "编译失败！"
    exit 1
fi

cd ..