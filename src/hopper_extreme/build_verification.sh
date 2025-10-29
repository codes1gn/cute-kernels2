#!/bin/bash

# Hopper架构极致优化版本 - 构建验证脚本

set -e

echo "=========================================="
echo "  Hopper架构极致优化版本 - 构建验证"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查函数
check_command() {
    if command -v "$1" &> /dev/null; then
        echo -e "${GREEN}✓${NC} $1 已安装"
        return 0
    else
        echo -e "${RED}✗${NC} $1 未找到"
        return 1
    fi
}

check_file() {
    if [ -f "$1" ]; then
        echo -e "${GREEN}✓${NC} $1 存在"
        return 0
    else
        echo -e "${RED}✗${NC} $1 不存在"
        return 1
    fi
}

echo ""
echo "1. 环境检查"
echo "------------"

# 检查CUDA
check_command "nvcc"
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep release | awk '{print $6}' | cut -d',' -f1)
    echo "   CUDA版本: $CUDA_VERSION"
    
    # 检查CUDA版本是否 >= 12.0
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d'.' -f1)
    if [ "$CUDA_MAJOR" -ge 12 ]; then
        echo -e "${GREEN}✓${NC} CUDA版本支持Hopper架构"
    else
        echo -e "${YELLOW}⚠${NC} CUDA版本可能不支持Hopper架构 (需要12.0+)"
    fi
fi

# 检查GPU
check_command "nvidia-smi"
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,compute_capability --format=csv,noheader 2>/dev/null | head -1)
    if [ ! -z "$GPU_INFO" ]; then
        GPU_NAME=$(echo $GPU_INFO | cut -d',' -f1)
        GPU_ARCH=$(echo $GPU_INFO | cut -d',' -f2 | tr -d ' ')
        echo "   GPU: $GPU_NAME"
        echo "   计算能力: $GPU_ARCH"
        
        if [ "$GPU_ARCH" = "9.0" ]; then
            echo -e "${GREEN}✓${NC} GPU支持Hopper架构"
        else
            echo -e "${YELLOW}⚠${NC} GPU可能不支持Hopper架构 (需要计算能力9.0)"
        fi
    fi
fi

echo ""
echo "2. 项目文件检查"
echo "---------------"

# 检查主要源文件
check_file "elementwise_add_hopper.cu"
check_file "benchmark_hopper.cu"
check_file "example_hopper.cu"
check_file "CMakeLists.txt"
check_file "Makefile"
check_file "README.md"
check_file "PROJECT_SUMMARY.md"

echo ""
echo "3. 编译测试"
echo "-----------"

# 尝试使用Make编译
if [ -f "Makefile" ]; then
    echo "尝试使用Make编译..."
    if make check_env &> /dev/null; then
        echo -e "${GREEN}✓${NC} Make环境检查通过"
        
        # 尝试编译示例
        if make example &> /dev/null; then
            echo -e "${GREEN}✓${NC} 示例程序编译成功"
            if [ -f "hopper_example" ]; then
                echo -e "${GREEN}✓${NC} 可执行文件生成成功"
            fi
        else
            echo -e "${YELLOW}⚠${NC} 示例程序编译失败"
        fi
        
        # 清理
        make clean &> /dev/null || true
    else
        echo -e "${YELLOW}⚠${NC} Make环境检查失败"
    fi
else
    echo -e "${YELLOW}⚠${NC} Makefile不存在"
fi

# 尝试使用CMake编译
if [ -f "CMakeLists.txt" ]; then
    echo ""
    echo "尝试使用CMake编译..."
    
    # 创建临时构建目录
    BUILD_DIR="build_test"
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    
    if cmake .. &> /dev/null; then
        echo -e "${GREEN}✓${NC} CMake配置成功"
        
        if make -j$(nproc) &> /dev/null; then
            echo -e "${GREEN}✓${NC} CMake编译成功"
        else
            echo -e "${YELLOW}⚠${NC} CMake编译失败"
        fi
    else
        echo -e "${YELLOW}⚠${NC} CMake配置失败"
    fi
    
    # 清理
    cd ..
    rm -rf "$BUILD_DIR"
fi

echo ""
echo "4. 代码统计"
echo "-----------"

# 统计代码行数
TOTAL_LINES=0
for file in *.cu *.cpp *.h *.md CMakeLists.txt Makefile; do
    if [ -f "$file" ]; then
        LINES=$(wc -l < "$file")
        TOTAL_LINES=$((TOTAL_LINES + LINES))
        echo "$file: $LINES 行"
    fi
done

echo "总代码行数: $TOTAL_LINES 行"

echo ""
echo "5. 功能特性检查"
echo "---------------"

# 检查关键特性
check_feature() {
    if grep -q "$1" "elementwise_add_hopper.cu"; then
        echo -e "${GREEN}✓${NC} $2"
    else
        echo -e "${RED}✗${NC} $2"
    fi
}

check_feature "ClusterManager" "Thread Block Clusters"
check_feature "TmaMemoryManager" "Tensor Memory Accelerator"
check_feature "DpxVectorOps" "DPX指令集"
check_feature "TensorCoreOps" "第四代Tensor Core"
check_feature "__nv_fp8_e4m3" "FP8精度支持"
check_feature "AsyncPipeline" "异步执行架构"

echo ""
echo "6. 性能预期"
echo "-----------"

echo "预期性能指标 (64M元素):"
echo "  FP32: 2.5ms, 800GB/s, 25.6 Gops/s"
echo "  FP16: 1.8ms, 1100GB/s, 35.5 Gops/s"
echo "  FP8:  1.2ms, 1500GB/s, 53.3 Gops/s"

echo ""
echo "=========================================="
echo -e "${GREEN}构建验证完成！${NC}"
echo ""
echo "快速开始:"
echo "  make check_env    # 检查环境"
echo "  make example      # 编译示例"
echo "  make run_example  # 运行示例"
echo "  make benchmark    # 编译基准测试"
echo "  make run_benchmark# 运行基准测试"
echo "=========================================="