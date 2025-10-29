#!/bin/bash

# Ampere架构Elementwise Add优化 - 快速测试脚本
# 用于快速验证安装和基本功能

echo "=========================================="
echo "  Ampere架构Elementwise Add快速测试"
echo "=========================================="
echo ""

# 检查是否在正确的目录
if [ ! -f "CMakeLists.txt" ]; then
    echo "错误: 请在项目根目录运行此脚本"
    exit 1
fi

# 检查是否已编译
if [ ! -d "build" ]; then
    echo "项目尚未编译，开始编译..."
    ./build.sh -t
    if [ $? -ne 0 ]; then
        echo "编译失败，请检查错误信息"
        exit 1
    fi
fi

cd build

echo "=== 运行架构检测测试 ==="
./test_elementwise_add | head -20
echo ""

echo "=== 运行小规模基准测试 (10MB) ==="
./elementwise_add_benchmark 10 | tail -15
echo ""

echo "=== 测试完成 ==="
echo ""
echo "如果看到以上输出，说明安装成功！"
echo ""
echo "下一步可以运行:"
echo "  ./build.sh -a          # 运行所有测试"
echo "  ./elementwise_add_benchmark 100  # 运行100MB基准测试"
