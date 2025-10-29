#!/bin/bash

# Ampere架构Elementwise Add优化 - 编译脚本
# 作者: AI Assistant
# 描述: 自动检测环境并编译项目

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查依赖
check_dependencies() {
    print_info "检查依赖..."
    
    # 检查CMake
    if ! command -v cmake &> /dev/null; then
        print_error "CMake未安装，请先安装CMake 3.18+"
        exit 1
    fi
    
    CMAKE_VERSION=$(cmake --version | head -n1 | cut -d' ' -f3)
    print_info "CMake版本: $CMAKE_VERSION"
    
    # 检查CUDA
    if ! command -v nvcc &> /dev/null; then
        print_error "CUDA未安装或未在PATH中，请安装CUDA 11.0+"
        exit 1
    fi
    
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
    print_info "CUDA版本: $CMAKE_VERSION"
    
    # 检查GPU
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader,nounits | head -n1)
        print_info "检测到GPU: $GPU_INFO"
    else
        print_warning "未检测到nvidia-smi，无法获取GPU信息"
    fi
}

# 检测CUDA架构
detect_cuda_arch() {
    print_info "检测CUDA架构支持..."
    
    # 检查nvcc支持的架构
    NVCC_ARCHS=$(nvcc --help | grep -A 50 "gpu-architecture" | grep -E "sm_[0-9]+" | sort -u)
    
    if echo "$NVCC_ARCHS" | grep -q "sm_80"; then
        print_success "检测到Ampere架构支持 (sm_80)"
        CUDA_ARCH_FLAGS="-arch=sm_80 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86"
    elif echo "$NVCC_ARCHS" | grep -q "sm_70"; then
        print_warning "检测到Volta架构支持 (sm_70)，将回退到Volta优化"
        CUDA_ARCH_FLAGS="-arch=sm_70 -gencode arch=compute_70,code=sm_70"
    else
        print_warning "未检测到现代GPU架构支持，使用通用配置"
        CUDA_ARCH_FLAGS=""
    fi
    
    echo $CUDA_ARCH_FLAGS
}

# 创建构建目录
setup_build_dir() {
    print_info "设置构建目录..."
    
    if [ -d "build" ]; then
        print_info "清理现有构建目录..."
        rm -rf build
    fi
    
    mkdir -p build
    cd build
}

# 配置CMake
configure_cmake() {
    print_info "配置CMake..."
    
    CMAKE_FLAGS=""
    
    # 设置构建类型
    if [ "$1" = "debug" ]; then
        CMAKE_FLAGS="$CMAKE_FLAGS -DCMAKE_BUILD_TYPE=Debug"
        print_info "构建类型: Debug"
    else
        CMAKE_FLAGS="$CMAKE_FLAGS -DCMAKE_BUILD_TYPE=Release"
        print_info "构建类型: Release"
    fi
    
    # 添加CUDA架构标志
    if [ -n "$CUDA_ARCH_FLAGS" ]; then
        CMAKE_FLAGS="$CMAKE_FLAGS -DCUDA_ARCH_FLAGS='$CUDA_ARCH_FLAGS'"
    fi
    
    # 运行CMake
    cmake .. $CMAKE_FLAGS
    
    if [ $? -eq 0 ]; then
        print_success "CMake配置成功"
    else
        print_error "CMake配置失败"
        exit 1
    fi
}

# 编译项目
build_project() {
    print_info "编译项目..."
    
    # 获取CPU核心数
    if command -v nproc &> /dev/null; then
        JOBS=$(nproc)
    elif command -v sysctl &> /dev/null; then
        JOBS=$(sysctl -n hw.ncpu)
    else
        JOBS=4
    fi
    
    print_info "使用 $JOBS 个并行任务编译..."
    
    make -j$JOBS
    
    if [ $? -eq 0 ]; then
        print_success "编译成功"
    else
        print_error "编译失败"
        exit 1
    fi
}

# 运行测试
run_tests() {
    print_info "运行单元测试..."
    
    if [ -f "./test_elementwise_add" ]; then
        ./test_elementwise_add
        if [ $? -eq 0 ]; then
            print_success "单元测试通过"
        else
            print_warning "单元测试失败"
        fi
    else
        print_warning "未找到测试可执行文件"
    fi
}

# 运行基准测试
run_benchmark() {
    print_info "运行基准测试..."
    
    if [ -f "./elementwise_add_benchmark" ]; then
        print_info "运行完整基准测试..."
        ./elementwise_add_benchmark
        
        if [ $? -eq 0 ]; then
            print_success "基准测试完成"
        else
            print_warning "基准测试遇到问题"
        fi
    else
        print_warning "未找到基准测试可执行文件"
    fi
}

# 显示使用说明
show_usage() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help          显示此帮助信息"
    echo "  -d, --debug         以Debug模式编译"
    echo "  -r, --release       以Release模式编译 (默认)"
    echo "  -t, --test          编译后运行单元测试"
    echo "  -b, --benchmark     编译后运行基准测试"
    echo "  -a, --all           编译后运行所有测试"
    echo "  -c, --clean         清理构建目录"
    echo ""
    echo "示例:"
    echo "  $0                  # Release模式编译"
    echo "  $0 -d               # Debug模式编译"
    echo "  $0 -t               # 编译并运行测试"
    echo "  $0 -a               # 编译并运行所有测试"
    echo "  $0 -c               # 清理构建目录"
}

# 清理函数
clean_build() {
    print_info "清理构建目录..."
    if [ -d "build" ]; then
        rm -rf build
        print_success "构建目录已清理"
    else
        print_info "构建目录不存在"
    fi
}

# 主函数
main() {
    echo "=========================================="
    echo "  Ampere架构Elementwise Add优化编译脚本"
    echo "=========================================="
    echo ""
    
    # 解析命令行参数
    BUILD_TYPE="release"
    RUN_TESTS=false
    RUN_BENCHMARK=false
    CLEAN_ONLY=false
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_usage
                exit 0
                ;;
            -d|--debug)
                BUILD_TYPE="debug"
                shift
                ;;
            -r|--release)
                BUILD_TYPE="release"
                shift
                ;;
            -t|--test)
                RUN_TESTS=true
                shift
                ;;
            -b|--benchmark)
                RUN_BENCHMARK=true
                shift
                ;;
            -a|--all)
                RUN_TESTS=true
                RUN_BENCHMARK=true
                shift
                ;;
            -c|--clean)
                CLEAN_ONLY=true
                shift
                ;;
            *)
                print_error "未知选项: $1"
                show_usage
                exit 1
                ;;
        esac
    done
    
    # 切换到脚本目录
    cd "$(dirname "$0")"
    
    # 如果只是清理，则直接执行
    if [ "$CLEAN_ONLY" = true ]; then
        clean_build
        exit 0
    fi
    
    # 检查依赖
    check_dependencies
    
    # 检测CUDA架构
    CUDA_ARCH_FLAGS=$(detect_cuda_arch)
    
    # 设置构建目录
    setup_build_dir
    
    # 配置CMake
    configure_cmake $BUILD_TYPE
    
    # 编译项目
    build_project
    
    # 运行测试
    if [ "$RUN_TESTS" = true ]; then
        run_tests
    fi
    
    # 运行基准测试
    if [ "$RUN_BENCHMARK" = true ]; then
        run_benchmark
    fi
    
    echo ""
    echo "=========================================="
    print_success "编译完成！"
    echo "=========================================="
    echo ""
    
    if [ -f "./elementwise_add_benchmark" ]; then
        echo "可执行文件:"
        echo "  - elementwise_add_benchmark: 基准测试"
        echo "  - test_elementwise_add:      单元测试"
        echo ""
    fi
    
    echo "运行示例:"
    echo "  ./elementwise_add_benchmark      # 运行基准测试"
    echo "  ./test_elementwise_add          # 运行单元测试"
    echo ""
}

# 执行主函数
main "$@"
