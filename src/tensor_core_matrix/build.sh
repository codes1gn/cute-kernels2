#!/bin/bash

# Tensor Core Matrix Multiply 构建脚本
# 使用方法: ./build.sh [选项]
# 选项:
#   --release    : 发布模式构建 (默认)
#   --debug      : 调试模式构建
#   --clean      : 清理构建目录
#   --test       : 运行测试
#   --benchmark  : 运行基准测试
#   --help       : 显示帮助信息

set -e  # 遇到错误立即退出

# 默认配置
BUILD_TYPE="Release"
RUN_TESTS=false
RUN_BENCHMARK=false
CLEAN_BUILD=false
ENABLE_PROFILING=false
ENABLE_DEBUG=false
ENABLE_VERBOSE_LOGGING=false
CUDA_ARCH=""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印彩色信息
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

# 显示帮助信息
show_help() {
    cat << EOF
Tensor Core Matrix Multiply 构建脚本

使用方法: $0 [选项]

选项:
  --release              发布模式构建 (默认)
  --debug                调试模式构建
  --clean                清理构建目录
  --test                 运行测试
  --benchmark            运行基准测试
  --profile              启用性能分析支持
  --verbose              启用详细日志
  --cuda-arch ARCH       指定CUDA架构 (如 sm_80)
  --help                 显示此帮助信息

示例:
  $0                      # 发布模式构建
  $0 --debug             # 调试模式构建
  $0 --test              # 构建并运行测试
  $0 --benchmark         # 构建并运行基准测试
  $0 --clean             # 清理构建目录

EOF
}

# 检查依赖
check_dependencies() {
    print_info "检查依赖..."
    
    # 检查CUDA
    if ! command -v nvcc &> /dev/null; then
        print_error "未找到nvcc，请安装CUDA Toolkit"
        exit 1
    fi
    
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/')
    print_info "CUDA版本: $CUDA_VERSION"
    
    # 检查CMake
    if ! command -v cmake &> /dev/null; then
        print_error "未找到cmake，请安装CMake 3.18+"
        exit 1
    fi
    
    CMAKE_VERSION=$(cmake --version | head -n1 | awk '{print $3}')
    print_info "CMake版本: $CMAKE_VERSION"
    
    # 检查GPU
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n1)
        print_info "GPU: $GPU_INFO"
    else
        print_warning "未检测到NVIDIA GPU，某些功能可能无法使用"
    fi
}

# 清理构建目录
clean_build() {
    print_info "清理构建目录..."
    
    if [ -d "build" ]; then
        rm -rf build
        print_success "构建目录已清理"
    else
        print_info "构建目录不存在，无需清理"
    fi
}

# 配置CMake
configure_cmake() {
    print_info "配置CMake..."
    
    mkdir -p build
    cd build
    
    # 构建CMake命令
    CMAKE_ARGS="-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    
    if [ "$ENABLE_PROFILING" = true ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DENABLE_PROFILING=ON"
        print_info "启用性能分析支持"
    fi
    
    if [ "$ENABLE_DEBUG" = true ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DENABLE_DEBUG=ON"
        print_info "启用调试模式"
    fi
    
    if [ "$ENABLE_VERBOSE_LOGGING" = true ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DENABLE_VERBOSE_LOGGING=ON"
        print_info "启用详细日志"
    fi
    
    if [ -n "$CUDA_ARCH" ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DCUDA_ARCH=${CUDA_ARCH}"
        print_info "指定CUDA架构: $CUDA_ARCH"
    fi
    
    # 运行CMake
    cmake .. $CMAKE_ARGS
    
    if [ $? -eq 0 ]; then
        print_success "CMake配置成功"
    else
        print_error "CMake配置失败"
        exit 1
    fi
    
    cd ..
}

# 构建项目
build_project() {
    print_info "构建项目..."
    
    cd build
    
    # 获取CPU核心数
    if command -v nproc &> /dev/null; then
        CORES=$(nproc)
    elif command -v sysctl &> /dev/null; then
        CORES=$(sysctl -n hw.ncpu)
    else
        CORES=4
    fi
    
    print_info "使用 $CORES 个核心并行构建"
    
    make -j$CORES
    
    if [ $? -eq 0 ]; then
        print_success "项目构建成功"
    else
        print_error "项目构建失败"
        exit 1
    fi
    
    cd ..
}

# 运行测试
run_tests() {
    print_info "运行测试..."
    
    if [ ! -f "build/test_tensor_core_api" ]; then
        print_error "测试可执行文件不存在，请先构建项目"
        exit 1
    fi
    
    cd build
    
    # 运行所有测试
    echo "=== API测试 ==="
    ./test_tensor_core_api
    
    echo -e "\n=== 版本管理器测试 ==="
    ./test_version_manager
    
    echo -e "\n=== 性能测试 ==="
    ./test_performance
    
    cd ..
    
    print_success "所有测试完成"
}

# 运行基准测试
run_benchmark() {
    print_info "运行基准测试..."
    
    if [ ! -f "build/tensor_core_benchmark" ]; then
        print_error "基准测试可执行文件不存在，请先构建项目"
        exit 1
    fi
    
    cd build
    
    echo "=== Tensor Core 基准测试 ==="
    ./tensor_core_benchmark
    
    cd ..
    
    print_success "基准测试完成"
}

# 安装项目
install_project() {
    print_info "安装项目..."
    
    cd build
    
    # 默认安装路径
    INSTALL_PREFIX="/usr/local"
    
    if [ "$BUILD_TYPE" = "Debug" ]; then
        INSTALL_PREFIX="$HOME/.local"
        print_warning "调试模式安装到本地目录: $INSTALL_PREFIX"
    fi
    
    sudo make install INSTALL_PREFIX=$INSTALL_PREFIX || make install INSTALL_PREFIX=$INSTALL_PREFIX
    
    if [ $? -eq 0 ]; then
        print_success "项目安装成功"
        
        # 显示安装信息
        echo
        echo "安装信息:"
        echo "  库文件: $INSTALL_PREFIX/lib/"
        echo "  头文件: $INSTALL_PREFIX/include/"
        echo "  可执行文件: $INSTALL_PREFIX/bin/"
    else
        print_error "项目安装失败"
        exit 1
    fi
    
    cd ..
}

# 生成文档
generate_docs() {
    print_info "生成文档..."
    
    cd build
    
    if make docs; then
        print_success "文档生成成功"
        print_info "文档位置: build/docs/html/index.html"
    else
        print_warning "文档生成失败（可能缺少Doxygen）"
    fi
    
    cd ..
}

# 打包项目
package_project() {
    print_info "打包项目..."
    
    VERSION=$(git describe --tags --always 2>/dev/null || echo "1.0.0")
    PACKAGE_NAME="tensor-core-matrix-multiply-${VERSION}"
    
    # 创建临时目录
    TEMP_DIR=$(mktemp -d)
    cp -r . "$TEMP_DIR/$PACKAGE_NAME"
    
    # 清理构建文件
    rm -rf "$TEMP_DIR/$PACKAGE_NAME/build"
    rm -f "$TEMP_DIR/$PACKAGE_NAME/CMakeCache.txt"
    rm -f "$TEMP_DIR/$PACKAGE_NAME/*.log"
    
    # 创建源码包
    cd "$TEMP_DIR"
    tar -czf "${PACKAGE_NAME}.tar.gz" "$PACKAGE_NAME"
    
    # 移动到当前目录
    mv "${PACKAGE_NAME}.tar.gz" "$(pwd)/"
    
    # 清理临时目录
    rm -rf "$TEMP_DIR"
    
    print_success "源码包已创建: ${PACKAGE_NAME}.tar.gz"
}

# 主函数
main() {
    echo "=========================================="
    echo "  Tensor Core Matrix Multiply 构建脚本"
    echo "=========================================="
    echo
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --release)
                BUILD_TYPE="Release"
                shift
                ;;
            --debug)
                BUILD_TYPE="Debug"
                ENABLE_DEBUG=true
                shift
                ;;
            --clean)
                CLEAN_BUILD=true
                shift
                ;;
            --test)
                RUN_TESTS=true
                shift
                ;;
            --benchmark)
                RUN_BENCHMARK=true
                shift
                ;;
            --profile)
                ENABLE_PROFILING=true
                shift
                ;;
            --verbose)
                ENABLE_VERBOSE_LOGGING=true
                shift
                ;;
            --cuda-arch)
                CUDA_ARCH="$2"
                shift 2
                ;;
            --help)
                show_help
                exit 0
                ;;
            *)
                print_error "未知选项: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # 执行构建流程
    check_dependencies
    
    if [ "$CLEAN_BUILD" = true ]; then
        clean_build
        exit 0
    fi
    
    configure_cmake
    build_project
    
    if [ "$RUN_TESTS" = true ]; then
        run_tests
    fi
    
    if [ "$RUN_BENCHMARK" = true ]; then
        run_benchmark
    fi
    
    # 生成文档和打包
    generate_docs
    
    echo
    print_success "构建完成！"
    echo
    echo "可用目标:"
    echo "  make install    - 安装项目"
    echo "  make docs       - 生成文档"
    echo "  make package    - 创建源码包"
    echo "  make test       - 运行测试"
    echo "  make benchmark  - 运行基准测试"
    echo
    echo "示例用法:"
    echo "  cd build && ./tensor_core_benchmark"
    echo "  cd build && ./test_tensor_core_api"
    echo
}

# 脚本入口点
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi#!/bin/bash

# Tensor Core矩阵乘法项目构建脚本
# 自动检测环境并构建项目

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_message() {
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

# 检查命令是否存在
check_command() {
    if ! command -v $1 &> /dev/null; then
        return 1
    fi
    return 0
}

# 主函数
main() {
    print_message "Tensor Core矩阵乘法项目构建脚本"
    print_message "=================================="
    
    # 检查系统要求
    print_message "检查系统要求..."
    
    # 检查CMake
    if ! check_command cmake; then
        print_error "CMake未安装，请先安装CMake 3.18+"
        exit 1
    fi
    CMAKE_VERSION=$(cmake --version | head -n1 | cut -d' ' -f3)
    print_success "CMake版本: $CMAKE_VERSION"
    
    # 检查CUDA
    if ! check_command nvcc; then
        print_error "CUDA未安装或未在PATH中，请先安装CUDA 10.0+"
        exit 1
    fi
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
    print_success "CUDA版本: $CUDA_VERSION"
    
    # 检查GPU架构
    print_message "检查GPU架构..."
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader,nounits 2>/dev/null || echo "Unknown GPU")
        print_success "GPU信息: $GPU_INFO"
    else
        print_warning "nvidia-smi未找到，无法检测GPU信息"
    fi
    
    # 创建构建目录
    BUILD_DIR="build"
    if [ -d "$BUILD_DIR" ]; then
        print_message "清理现有构建目录..."
        rm -rf "$BUILD_DIR"
    fi
    
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    
    # 配置CMake
    print_message "配置CMake..."
    CMAKE_ARGS=""
    
    # 设置构建类型
    if [ "$1" = "release" ] || [ "$1" = "Release" ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release"
        print_message "构建类型: Release (优化性能)"
    elif [ "$1" = "debug" ] || [ "$1" = "Debug" ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=Debug"
        print_message "构建类型: Debug (包含调试信息)"
    else
        CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release"
        print_message "构建类型: Release (默认)"
    fi
    
    # 启用测试
    CMAKE_ARGS="$CMAKE_ARGS -DBUILD_TESTING=ON"
    
    # 运行CMake
    cmake $CMAKE_ARGS ..
    
    if [ $? -ne 0 ]; then
        print_error "CMake配置失败"
        exit 1
    fi
    
    print_success "CMake配置完成"
    
    # 编译项目
    print_message "编译项目..."
    NUM_CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo "4")
    make -j$NUM_CORES
    
    if [ $? -ne 0 ]; then
        print_error "编译失败"
        exit 1
    fi
    
    print_success "编译完成"
    
    # 运行测试
    print_message "运行基本测试..."
    if [ -f "./tensor_core_test" ]; then
        ./tensor_core_test
        if [ $? -eq 0 ]; then
            print_success "基本测试通过"
        else
            print_warning "基本测试失败，但构建成功"
        fi
    else
        print_warning "测试可执行文件未找到"
    fi
    
    # 运行性能测试
    print_message "运行性能测试..."
    if [ -f "./tensor_core_benchmark" ]; then
        ./tensor_core_benchmark
        if [ $? -eq 0 ]; then
            print_success "性能测试完成"
        else
            print_warning "性能测试失败，但构建成功"
        fi
    else
        print_warning "性能测试可执行文件未找到"
    fi
    
    # 回到项目根目录
    cd ..
    
    # 总结
    print_message "构建总结"
    print_message "========="
    print_success "构建目录: $BUILD_DIR"
    print_success "可执行文件:"
    
    if [ -f "$BUILD_DIR/tensor_core_benchmark" ]; then
        echo "  - $BUILD_DIR/tensor_core_benchmark (性能测试)"
    fi
    
    if [ -f "$BUILD_DIR/tensor_core_test" ]; then
        echo "  - $BUILD_DIR/tensor_core_test (基本测试)"
    fi
    
    if [ -f "$BUILD_DIR/libtensor_core_matrix.so" ]; then
        echo "  - $BUILD_DIR/libtensor_core_matrix.so (共享库)"
    fi
    
    print_message ""
    print_message "使用说明:"
    print_message "  运行性能测试: cd $BUILD_DIR && ./tensor_core_benchmark"
    print_message "  运行基本测试: cd $BUILD_DIR && ./tensor_core_test"
    print_message "  安装库: cd $BUILD_DIR && sudo make install"
    print_message ""
    print_success "构建完成! 🎉"
}

# 显示帮助信息
show_help() {
    echo "Tensor Core矩阵乘法项目构建脚本"
    echo ""
    echo "用法: $0 [构建类型]"
    echo ""
    echo "构建类型:"
    echo "  release  - Release构建 (默认，优化性能)"
    echo "  debug    - Debug构建 (包含调试信息)"
    echo "  help     - 显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  $0              # Release构建"
    echo "  $0 release      # Release构建"
    echo "  $0 debug        # Debug构建"
}

# 处理命令行参数
case "$1" in
    help|--help|-h)
        show_help
        exit 0
        ;;
    *)
        main "$1"
        ;;
esac