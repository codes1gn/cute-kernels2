#!/bin/bash

# Adaptive Tensor Core 构建脚本
# 用于编译和测试 Adaptive Tensor Core 系统

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印彩色消息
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
    echo "Adaptive Tensor Core 构建脚本"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help          显示此帮助信息"
    echo "  -c, --clean         清理构建文件"
    echo "  -b, --build         编译项目"
    echo "  -t, --test          运行测试"
    echo "  -a, --all           执行完整构建和测试"
    echo "  -r, --release       以发布模式编译（默认）"
    echo "  -d, --debug         以调试模式编译"
    echo "  -g, --gpu-arch      指定GPU架构（如 sm_80, sm_90）"
    echo "  -j, --jobs          并行编译作业数"
    echo ""
    echo "示例:"
    echo "  $0 --all                    # 完整构建和测试"
    echo "  $0 --build --release        # 发布模式编译"
    echo "  $0 --build --debug -j 4     # 调试模式，4个并行作业"
    echo "  $0 --build --gpu-arch sm_80 # 指定GPU架构"
}

# 检查依赖
check_dependencies() {
    print_info "检查依赖项..."
    
    # 检查CUDA
    if ! command -v nvcc &> /dev/null; then
        print_error "未找到 nvcc。请安装 CUDA Toolkit。"
        exit 1
    fi
    
    # 检查CMake
    if ! command -v cmake &> /dev/null; then
        print_error "未找到 cmake。请安装 CMake 3.18+。"
        exit 1
    fi
    
    # 检查cuBLAS
    print_info "检查CUDA库..."
    nvcc --version | head -1
    
    print_success "依赖检查完成"
}

# 清理构建文件
clean_build() {
    print_info "清理构建文件..."
    
    if [ -d "build" ]; then
        rm -rf build
        print_success "已清理 build 目录"
    fi
    
    if [ -d "bin" ]; then
        rm -rf bin
        print_success "已清理 bin 目录"
    fi
    
    # 清理测试结果文件
    if [ -f "test_results.txt" ]; then
        rm -f test_results.txt
        print_success "已清理测试结果文件"
    fi
}

# 检测GPU架构
detect_gpu_arch() {
    if command -v nvidia-smi &> /dev/null; then
        local gpu_arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits | head -1 | tr '.' '_')
        echo "sm_${gpu_arch}"
    else
        print_warning "未检测到NVIDIA GPU，使用默认架构 sm_70"
        echo "sm_70"
    fi
}

# 构建项目
build_project() {
    local build_type=${1:-Release}
    local gpu_arch=${2:-$(detect_gpu_arch)}
    local jobs=${3:-$(nproc)}
    
    print_info "开始构建项目..."
    print_info "构建类型: $build_type"
    print_info "GPU架构: $gpu_arch"
    print_info "并行作业数: $jobs"
    
    # 创建构建目录
    mkdir -p build
    
    # 进入构建目录
    cd build
    
    # 配置CMake
    print_info "配置CMake..."
    cmake .. -DCMAKE_BUILD_TYPE=$build_type \
             -DCMAKE_CUDA_ARCHITECTURES=$gpu_arch \
             -DCMAKE_CUDA_FLAGS="-arch=$gpu_arch"
    
    # 编译
    print_info "编译项目..."
    cmake --build . -- -j$jobs
    
    # 返回项目根目录
    cd ..
    
    print_success "构建完成"
}

# 运行测试
run_tests() {
    print_info "运行测试套件..."
    
    if [ ! -f "build/adaptive_tensor_core_test" ]; then
        print_error "测试可执行文件不存在，请先运行构建"
        exit 1
    fi
    
    # 运行测试
    cd build
    ./adaptive_tensor_core_test
    cd ..
    
    print_success "测试完成"
}

# 运行性能基准测试
run_benchmark() {
    print_info "运行性能基准测试..."
    
    if [ ! -f "build/adaptive_tensor_core_test" ]; then
        print_error "测试可执行文件不存在，请先运行构建"
        exit 1
    fi
    
    print_info "注意：性能基准测试可能需要几分钟时间"
    read -p "是否继续？(y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cd build
        ./adaptive_tensor_core_test --benchmark
        cd ..
        print_success "基准测试完成"
    else
        print_info "跳过基准测试"
    fi
}

# 验证安装
verify_installation() {
    print_info "验证安装..."
    
    # 检查库文件
    if [ -f "build/libadaptive_tensor_core.a" ]; then
        print_success "库文件存在: build/libadaptive_tensor_core.a"
    else
        print_warning "库文件不存在"
    fi
    
    # 检查头文件
    if [ -f "adaptive_tensor_core.h" ]; then
        print_success "头文件存在: adaptive_tensor_core.h"
    else
        print_warning "头文件不存在"
    fi
    
    # 检查测试可执行文件
    if [ -f "build/adaptive_tensor_core_test" ]; then
        print_success "测试可执行文件存在: build/adaptive_tensor_core_test"
    else
        print_warning "测试可执行文件不存在"
    fi
}

# 显示系统信息
show_system_info() {
    print_info "系统信息:"
    echo "  操作系统: $(uname -s)"
    echo "  架构: $(uname -m)"
    echo "  CPU核心数: $(nproc)"
    
    if command -v nvidia-smi &> /dev/null; then
        echo "  GPU信息:"
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | while read line; do
            echo "    $line"
        done
    else
        print_warning "未检测到NVIDIA GPU"
    fi
    
    if command -v nvcc &> /dev/null; then
        echo "  CUDA版本: $(nvcc --version | grep release | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/')"
    fi
    
    echo ""
}

# 主函数
main() {
    local action=""
    local build_type="Release"
    local gpu_arch=""
    local jobs=$(nproc)
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_help
                exit 0
                ;;
            -c|--clean)
                action="clean"
                shift
                ;;
            -b|--build)
                action="build"
                shift
                ;;
            -t|--test)
                action="test"
                shift
                ;;
            -a|--all)
                action="all"
                shift
                ;;
            -r|--release)
                build_type="Release"
                shift
                ;;
            -d|--debug)
                build_type="Debug"
                shift
                ;;
            -g|--gpu-arch)
                gpu_arch="$2"
                shift 2
                ;;
            -j|--jobs)
                jobs="$2"
                shift 2
                ;;
            *)
                print_error "未知选项: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # 如果没有指定操作，显示帮助
    if [ -z "$action" ]; then
        show_help
        exit 0
    fi
    
    # 显示横幅
    echo "=============================================="
    echo "    Adaptive Tensor Core 构建脚本"
    echo "=============================================="
    echo ""
    
    # 显示系统信息
    show_system_info
    
    # 检查依赖
    check_dependencies
    
    # 执行操作
    case $action in
        clean)
            clean_build
            ;;
        build)
            build_project "$build_type" "$gpu_arch" "$jobs"
            verify_installation
            ;;
        test)
            run_tests
            ;;
        all)
            clean_build
            build_project "$build_type" "$gpu_arch" "$jobs"
            verify_installation
            run_tests
            print_success "完整构建和测试完成！"
            ;;
    esac
    
    echo ""
    print_success "操作完成！"
}

# 运行主函数
main "$@"