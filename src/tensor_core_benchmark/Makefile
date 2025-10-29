# Tensor Core基准测试套件 Makefile
# 提供简化的构建和运行选项

# 变量定义
PROJECT_NAME := tensor_core_benchmark
BUILD_DIR := build
SRC_DIR := .
CUDA_ARCH ?= auto
BUILD_TYPE ?= Release
JOBS ?= $(shell nproc 2>/dev/null || echo 4)

# CUDA检查
NVCC := $(shell which nvcc 2>/dev/null || echo "")
ifeq ($(NVCC),)
$(error "nvcc not found. Please install CUDA Toolkit.")
endif

# CUDA版本检查
CUDA_VERSION := $(shell nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
$(info CUDA Version: $(CUDA_VERSION))

# 默认目标
.DEFAULT_GOAL := help

# 帮助信息
help:
	@echo "Tensor Core基准测试套件 - Makefile"
	@echo ""
	@echo "可用目标:"
	@echo "  help           显示此帮助信息"
	@echo "  check-env      检查环境依赖"
	@echo "  configure      配置CMake"
	@echo "  build          编译项目"
	@echo "  clean          清理构建文件"
	@echo "  benchmark      运行基准测试"
	@echo "  test           运行集成测试"
	@echo "  all            运行完整测试流程"
	@echo "  install        安装到系统"
	@echo "  package        创建发布包"
	@echo "  doc            生成文档"
	@echo "  format         格式化代码"
	@echo ""
	@echo "环境变量:"
	@echo "  CUDA_ARCH      CUDA架构 (默认: auto)"
	@echo "  BUILD_TYPE     构建类型 (默认: Release)"
	@echo "  JOBS           并行任务数 (默认: $(JOBS))"

# 环境检查
check-env:
	@echo "=== 环境检查 ==="
	@echo "CUDA版本: $(CUDA_VERSION)"
	@if ! command -v cmake >/dev/null 2>&1; then \
		echo "错误: 未找到CMake"; \
		exit 1; \
	else \
		echo "✓ CMake可用"; \
	fi
	@if ! nvidia-smi >/dev/null 2>&1; then \
		echo "警告: 未检测到NVIDIA GPU"; \
	else \
		echo "✓ GPU可用"; \
		nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader,nounits | head -n1; \
	fi

# 配置CMake
configure:
	@echo "=== 配置CMake ==="
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && cmake .. \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCUDA_ARCH=$(CUDA_ARCH) \
		-DCMAKE_CUDA_STANDARD=17 \
		-DCMAKE_CXX_STANDARD=17

# 编译项目
build: configure
	@echo "=== 编译项目 ==="
	@cd $(BUILD_DIR) && make -j$(JOBS)
	@echo "✓ 编译完成"

# 清理
clean:
	@echo "=== 清理构建文件 ==="
	@rm -rf $(BUILD_DIR)
	@find . -name "*.o" -delete 2>/dev/null || true
	@find . -name "*.cu.o" -delete 2>/dev/null || true
	@find . -name "*.tmp" -delete 2>/dev/null || true
	@find . -name "*.log" -delete 2>/dev/null || true
	@echo "✓ 清理完成"

# 运行基准测试
benchmark: build
	@echo "=== 运行基准测试 ==="
	@mkdir -p reports
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME)

# 运行集成测试
test: build
	@echo "=== 运行集成测试 ==="
	@cd $(BUILD_DIR) && ./integration_test_suite

# 运行完整测试流程
all: build
	@echo "=== 运行完整测试流程 ==="
	@mkdir -p reports
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME)
	@cd $(BUILD_DIR) && ./integration_test_suite

# 快速测试（使用现有构建）
quick-test:
	@if [ ! -f $(BUILD_DIR)/$(PROJECT_NAME) ]; then \
		echo "构建文件不存在，请先运行 'make build'"; \
		exit 1; \
	fi
	@echo "=== 快速测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --quick-test

# 安装
install: build
	@echo "=== 安装到系统 ==="
	@sudo make install
	@echo "✓ 安装完成"

# 创建发布包
package: build
	@echo "=== 创建发布包 ==="
	@cd $(BUILD_DIR) && cpack
	@echo "✓ 包创建完成"

# 生成文档
doc:
	@echo "=== 生成文档 ==="
	@if [ -f Doxyfile ]; then \
		doxygen Doxyfile; \
		echo "✓ 文档生成完成"; \
	else \
		echo "警告: 未找到Doxyfile"; \
	fi

# 格式化代码
format:
	@echo "=== 格式化代码 ==="
	@if command -v clang-format >/dev/null 2>&1; then \
		clang-format -style=file -i *.cu *.h; \
		echo "✓ 代码格式化完成"; \
	else \
		echo "警告: 未找到clang-format"; \
	fi

# 性能分析
profile: build
	@echo "=== 性能分析 ==="
	@if command -v nsys >/dev/null 2>&1; then \
		nsys profile -o profile_report ./$(BUILD_DIR)/$(PROJECT_NAME); \
		echo "✓ 性能分析完成，查看: profile_report.nsys-rep"; \
	else \
		echo "警告: 未找到nsys，使用nvprof"; \
		nvprof --print-gpu-trace ./$(BUILD_DIR)/$(PROJECT_NAME); \
	fi

# 调试模式构建
debug: BUILD_TYPE = Debug
debug: clean configure
	@echo "=== 调试模式构建 ==="
	@cd $(BUILD_DIR) && make -j$(JOBS)

# 发布模式构建
release: BUILD_TYPE = Release
release: clean configure
	@echo "=== 发布模式构建 ==="
	@cd $(BUILD_DIR) && make -j$(JOBS)

# 检查代码质量
check:
	@echo "=== 代码质量检查 ==="
	@if command -v cppcheck >/dev/null 2>&1; then \
		cppcheck --enable=all --std=c++17 *.cu *.h; \
	else \
		echo "警告: 未找到cppcheck"; \
	fi

# 运行特定精度的测试
test-fp32: build
	@echo "=== FP32精度测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --precision FP32

test-fp16: build
	@echo "=== FP16精度测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --precision FP16

test-fp8: build
	@echo "=== FP8精度测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --precision FP8

test-int8: build
	@echo "=== INT8精度测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --precision INT8

# 运行特定架构的测试
test-ampere: build
	@echo "=== Ampere架构测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --arch AMPERE

test-hopper: build
	@echo "=== Hopper架构测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --arch HOPPER

# 内存检查
memcheck: build
	@echo "=== 内存检查 ==="
	@if command -v cuda-memcheck >/dev/null 2>&1; then \
		cuda-memcheck ./$(BUILD_DIR)/$(PROJECT_NAME); \
	else \
		echo "警告: 未找到cuda-memcheck"; \
	fi

# 单元测试
unit-test: build
	@echo "=== 单元测试 ==="
	@cd $(BUILD_DIR) && ctest --output-on-failure

# 性能基准测试
perf-benchmark: build
	@echo "=== 性能基准测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --performance-mode

# 生成覆盖率报告
coverage: build
	@echo "=== 生成覆盖率报告 ==="
	@cd $(BUILD_DIR) && ctest --coverage
	@echo "✓ 覆盖率报告生成完成"

# 清理所有文件
distclean: clean
	@echo "=== 清理所有文件 ==="
	@rm -rf reports/
	@rm -rf logs/
	@rm -f *.csv *.json *.html *.txt
	@rm -f *.nsys-rep *.nvprof
	@echo "✓ 完全清理完成"

# 显示项目信息
info:
	@echo "=== 项目信息 ==="
	@echo "项目名称: $(PROJECT_NAME)"
	@echo "构建目录: $(BUILD_DIR)"
	@echo "CUDA版本: $(CUDA_VERSION)"
	@echo "CUDA架构: $(CUDA_ARCH)"
	@echo "构建类型: $(BUILD_TYPE)"
	@echo "并行任务: $(JOBS)"
	@echo "源代码目录: $(SRC_DIR)"

# 验证安装
verify-install:
	@echo "=== 验证安装 ==="
	@if [ -f /usr/local/bin/$(PROJECT_NAME) ]; then \
		echo "✓ 可执行文件已安装"; \
	else \
		echo "✗ 可执行文件未找到"; \
	fi
	@if [ -f /usr/local/lib/libtensor_core_analyzer.a ]; then \
		echo "✓ 库文件已安装"; \
	else \
		echo "✗ 库文件未找到"; \
	fi

# 开发者目标
dev-setup:
	@echo "=== 开发者环境设置 ==="
	@echo "安装开发依赖..."
	@if command -v apt-get >/dev/null 2>&1; then \
		sudo apt-get update; \
		sudo apt-get install -y build-essential cmake cuda-toolkit; \
	elif command -v yum >/dev/null 2>&1; then \
		sudo yum install -y gcc-c++ cmake cuda-toolkit; \
	fi
	@echo "✓ 开发者环境设置完成"

# CI/CD目标
ci-build:
	@echo "=== CI构建 ==="
	@make configure
	@make build
	@make test
	@echo "✓ CI构建完成"

# 性能回归测试
regression-test: build
	@echo "=== 性能回归测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --regression-test
	@echo "✓ 回归测试完成"

# 长期稳定性测试
stability-test: build
	@echo "=== 长期稳定性测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --stability-test
	@echo "✓ 稳定性测试完成"

# 并发测试
concurrency-test: build
	@echo "=== 并发测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --concurrency-test
	@echo "✓ 并发测试完成"

# 兼容性测试
compatibility-test: build
	@echo "=== 兼容性测试 ==="
	@cd $(BUILD_DIR) && ./$(PROJECT_NAME) --compatibility-test
	@echo "✓ 兼容性测试完成"

# 错误处理
.PHONY: help check-env configure build clean benchmark test all quick-test install package doc format profile debug release check test-fp32 test-fp16 test-fp8 test-int8 test-ampere test-hopper memcheck unit-test perf-benchmark coverage distclean info verify-install dev-setup ci-build regression-test stability-test concurrency-test compatibility-test