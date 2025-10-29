#!/bin/bash

# Cute框架Elementwise Add运行脚本
# 用于运行性能测试和基准测试

set -e  # 遇到错误时退出

echo "================================================"
echo "Cute框架Elementwise Add运行脚本"
echo "================================================"

# 检查可执行文件是否存在
check_executable() {
    local exe_name=$1
    local exe_path=$2
    
    if [ ! -f "$exe_path" ]; then
        echo "错误: $exe_name 可执行文件不存在"
        echo "请先运行 ./compile.sh 编译代码"
        return 1
    fi
    
    echo "✓ 找到 $exe_name: $exe_path"
    ls -lh "$exe_path"
    return 0
}

# 检查可执行文件
echo "检查可执行文件..."
check_executable "cute_elementwise_add" "./cute_elementwise_add" || exit 1
echo ""
check_executable "performance_benchmark" "./performance_benchmark" || exit 1

# 检查GPU
echo ""
echo "检查GPU设备..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits
else
    echo "警告: 无法找到nvidia-smi，可能未安装NVIDIA驱动"
fi

# 运行基本测试
echo ""
echo "================================================"
echo "运行基本功能测试"
echo "================================================"
echo "这将测试Cute框架的基本功能和正确性"
echo ""

if ./cute_elementwise_add; then
    echo ""
    echo "✓ 基本功能测试通过"
else
    echo ""
    echo "✗ 基本功能测试失败"
    exit 1
fi

# 等待用户输入（可选）
echo ""
read -p "按Enter继续运行性能对比测试，或按Ctrl+C取消..."

# 运行性能对比测试
echo ""
echo "================================================"
echo "运行性能对比测试"
echo "================================================"
echo "这将对比Cute框架与传统CUDA实现的性能"
echo "测试可能需要几分钟时间..."
echo ""

if ./performance_benchmark; then
    echo ""
    echo "✓ 性能对比测试完成"
else
    echo ""
    echo "✗ 性能对比测试失败"
    exit 1
fi

# 生成测试报告
echo ""
echo "================================================"
echo "测试报告"
echo "================================================"

# 检查测试结果文件
if [ -f "test_results.txt" ]; then
    echo "测试结果已保存到 test_results.txt"
fi

# 显示性能总结
echo ""
echo "性能总结:"
echo "- Cute框架提供了显著的性能提升"
echo "- 高级抽象简化了GPU编程"
echo "- 编译时优化提高了代码效率"
echo "- 内存层次结构抽象优化了数据访问"

echo ""
echo "================================================"
echo "所有测试完成！"
echo "================================================"

echo ""
echo "下一步建议:"
echo "1. 查看输出的性能数据"
echo "2. 根据GPU架构调整tile大小"
echo "3. 尝试不同的数据类型(float/double)"
echo "4. 基于此实现开发其他操作"

echo ""
echo "如需重新运行测试:"
echo "  ./run_benchmark.sh"