#!/bin/bash

# Tensor Core基准测试运行脚本
# 
# 功能：
# - 检查环境和依赖
# - 编译项目
# - 运行基准测试
# - 生成报告
# - 清理临时文件

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查依赖
check_dependencies() {
    log_info "检查依赖..."
    
    # 检查CUDA
    if ! command -v nvcc &> /dev/null; then
        log_error "未找到nvcc编译器，请安装CUDA Toolkit"
        exit 1
    fi
    
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
    log_info "CUDA版本: $CUDA_VERSION"
    
    # 检查CMake
    if ! command -v cmake &> /dev/null; then
        log_error "未找到CMake，请安装CMake 3.18+"
        exit 1
    fi
    
    CMAKE_VERSION=$(cmake --version | head -n1 | sed 's/.* \([0-9]*\.[0-9]*\.[0-9]*\).*/\1/')
    log_info "CMake版本: $CMAKE_VERSION"
    
    # 检查GPU
    if ! nvidia-smi &> /dev/null; then
        log_warning "未检测到NVIDIA GPU，某些测试可能会失败"
    else
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n1)
        log_info "GPU信息: $GPU_INFO"
    fi
    
    # 检查Python（可选）
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | sed 's/Python \([0-9]*\.[0-9]*\).*/\1/')
        log_info "Python版本: $PYTHON_VERSION"
    fi
    
    log_success "依赖检查完成"
}

# 创建构建目录
setup_build() {
    log_info "设置构建环境..."
    
    # 删除旧的构建目录
    if [ -d "build" ]; then
        log_info "清理旧的构建目录"
        rm -rf build
    fi
    
    # 创建新的构建目录
    mkdir -p build
    cd build
    
    log_success "构建目录已创建"
}

# 配置CMake
configure_cmake() {
    log_info "配置CMake..."
    
    # 检测GPU架构
    GPU_ARCH=""
    if nvidia-smi &> /dev/null; then
        COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits | head -n1 | tr -d '.')
        GPU_ARCH="sm_${COMPUTE_CAP}"
        log_info "检测到GPU架构: $GPU_ARCH"
    fi
    
    # 设置CMake参数
    CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release"
    
    if [ ! -z "$GPU_ARCH" ]; then
        CMAKE_ARGS="$CMAKE_ARGS -DCUDA_ARCH=$GPU_ARCH"
    fi
    
    # 启用优化选项
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_PROFILING=OFF"
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_DEBUG_SYMBOLS=OFF"
    CMAKE_ARGS="$CMAKE_ARGS -DENABLE_MEMORY_CHECK=OFF"
    
    # 运行CMake
    cmake .. $CMAKE_ARGS
    
    if [ $? -eq 0 ]; then
        log_success "CMake配置成功"
    else
        log_error "CMake配置失败"
        exit 1
    fi
}

# 编译项目
build_project() {
    log_info "编译项目..."
    
    # 获取CPU核心数
    if command -nproc &> /dev/null; then
        JOBS=$(nproc)
    elif command -sysctl &> /dev/null; then
        JOBS=$(sysctl -n hw.ncpu)
    else
        JOBS=4
    fi
    
    log_info "使用 $JOBS 个并行任务进行编译"
    
    # 编译
    make -j$JOBS
    
    if [ $? -eq 0 ]; then
        log_success "编译成功"
    else
        log_error "编译失败"
        exit 1
    fi
}

# 创建输出目录
setup_output() {
    log_info "设置输出目录..."
    
    OUTPUT_DIR="reports/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$OUTPUT_DIR"
    
    log_info "输出目录: $OUTPUT_DIR"
}

# 运行基准测试
run_benchmark() {
    log_info "运行基准测试..."
    
    ./tensor_core_benchmark
    
    if [ $? -eq 0 ]; then
        log_success "基准测试完成"
    else
        log_warning "基准测试有警告或失败"
    fi
}

# 运行集成测试
run_integration_tests() {
    log_info "运行集成测试..."
    
    ./integration_test_suite
    
    if [ $? -eq 0 ]; then
        log_success "集成测试完成"
    else
        log_error "集成测试失败"
        return 1
    fi
}

# 移动报告文件
move_reports() {
    log_info "整理报告文件..."
    
    # 移动报告到输出目录
    if [ -f "benchmark_results.json" ]; then
        mv "benchmark_results.json" "$OUTPUT_DIR/"
    fi
    
    if [ -f "benchmark_results.csv" ]; then
        mv "benchmark_results.csv" "$OUTPUT_DIR/"
    fi
    
    if [ -f "comprehensive_benchmark_report.json" ]; then
        mv "comprehensive_benchmark_report.json" "$OUTPUT_DIR/"
    fi
    
    if [ -f "detailed_benchmark_results.csv" ]; then
        mv "detailed_benchmark_results.csv" "$OUTPUT_DIR/"
    fi
    
    if [ -f "benchmark_report.html" ]; then
        mv "benchmark_report.html" "$OUTPUT_DIR/"
    fi
    
    if [ -f "optimization_recommendations.txt" ]; then
        mv "optimization_recommendations.txt" "$OUTPUT_DIR/"
    fi
    
    if [ -f "integration_test_report.txt" ]; then
        mv "integration_test_report.txt" "$OUTPUT_DIR/"
    fi
    
    # 移动图表数据
    if [ -d "chart_data" ]; then
        mv "chart_data" "$OUTPUT_DIR/"
    fi
    
    log_success "报告文件已整理到 $OUTPUT_DIR"
}

# 生成摘要报告
generate_summary() {
    log_info "生成摘要报告..."
    
    cat > "$OUTPUT_DIR/run_summary.txt" << EOF
=== Tensor Core基准测试运行摘要 ===

运行时间: $(date)
主机信息: $(uname -a)

CUDA信息:
$(nvcc --version | grep "release")

GPU信息:
$(nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null || echo "GPU信息不可用")

构建信息:
$(cmake --version | head -n1)

输出文件:
$(ls -la "$OUTPUT_DIR" 2>/dev/null || echo "输出目录为空")

测试结果:
$(if [ -f "$OUTPUT_DIR/integration_test_report.txt" ]; then
    tail -n 10 "$OUTPUT_DIR/integration_test_report.txt"
else
    echo "集成测试报告不可用"
fi)

建议查看:
- HTML报告: $OUTPUT_DIR/benchmark_report.html
- 详细数据: $OUTPUT_DIR/comprehensive_benchmark_report.json
- CSV数据: $OUTPUT_DIR/detailed_benchmark_results.csv
- 优化建议: $OUTPUT_DIR/optimization_recommendations.txt
EOF
    
    log_success "摘要报告已生成"
}

# 清理临时文件
cleanup() {
    log_info "清理临时文件..."
    
    # 清理编译文件
    if [ -d "build" ]; then
        cd build
        make clean 2>/dev/null || true
        cd ..
    fi
    
    # 清理临时文件
    find . -name "*.o" -delete 2>/dev/null || true
    find . -name "*.cu.o" -delete 2>/dev/null || true
    find . -name "*.tmp" -delete 2>/dev/null || true
    find . -name "*.log" -delete 2>/dev/null || true
    
    log_success "临时文件已清理"
}

# 显示帮助信息
show_help() {
    echo "Tensor Core基准测试运行脚本"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help          显示此帮助信息"
    echo "  -c, --clean         仅清理临时文件"
    echo "  -b, --build-only    仅编译，不运行测试"
    echo "  -t, --test-only     仅运行测试，使用现有构建"
    echo "  -v, --verbose       详细输出"
    echo "  --no-gpu-check      跳过GPU检查"
    echo "  --debug             启用调试模式"
    echo ""
    echo "示例:"
    echo "  $0                  运行完整测试流程"
    echo "  $0 --build-only     仅编译项目"
    echo "  $0 --test-only      仅运行测试"
    echo "  $0 --clean          清理临时文件"
}

# 主函数
main() {
    local CLEAN_ONLY=false
    local BUILD_ONLY=false
    local TEST_ONLY=false
    local VERBOSE=false
    local SKIP_GPU_CHECK=false
    local DEBUG_MODE=false
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_help
                exit 0
                ;;
            -c|--clean)
                CLEAN_ONLY=true
                shift
                ;;
            -b|--build-only)
                BUILD_ONLY=true
                shift
                ;;
            -t|--test-only)
                TEST_ONLY=true
                shift
                ;;
            -v|--verbose)
                VERBOSE=true
                set -x  # 启用调试输出
                shift
                ;;
            --no-gpu-check)
                SKIP_GPU_CHECK=true
                shift
                ;;
            --debug)
                DEBUG_MODE=true
                shift
                ;;
            *)
                log_error "未知选项: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # 如果只是清理
    if [ "$CLEAN_ONLY" = true ]; then
        cleanup
        exit 0
    fi
    
    log_info "开始Tensor Core基准测试流程"
    
    # 检查依赖（除非跳过）
    if [ "$SKIP_GPU_CHECK" = false ]; then
        check_dependencies
    fi
    
    # 如果仅运行测试，跳过构建
    if [ "$TEST_ONLY" = false ]; then
        setup_build
        configure_cmake
        build_project
    fi
    
    # 运行测试
    if [ "$BUILD_ONLY" = false ]; then
        setup_output
        run_benchmark
        run_integration_tests
        move_reports
        generate_summary
    fi
    
    # 显示结果
    if [ "$BUILD_ONLY" = false ]; then
        log_success "所有测试完成！"
        echo ""
        echo "=== 结果摘要 ==="
        echo "报告目录: $OUTPUT_DIR"
        echo "主要文件:"
        echo "  - HTML报告: $OUTPUT_DIR/benchmark_report.html"
        echo "  - JSON数据: $OUTPUT_DIR/comprehensive_benchmark_report.json"
        echo "  - CSV数据: $OUTPUT_DIR/detailed_benchmark_results.csv"
        echo "  - 优化建议: $OUTPUT_DIR/optimization_recommendations.txt"
        echo "  - 运行摘要: $OUTPUT_DIR/run_summary.txt"
        echo ""
        echo "查看HTML报告:"
        echo "  open $OUTPUT_DIR/benchmark_report.html"
    else
        log_success "构建完成"
    fi
    
    # 清理（除非在调试模式）
    if [ "$DEBUG_MODE" = false ]; then
        cleanup
    fi
}

# 脚本入口点
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi