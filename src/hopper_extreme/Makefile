# Hopper架构极致优化版本 - Makefile

# CUDA配置
CUDA_PATH ?= /usr/local/cuda
NVCC = $(CUDA_PATH)/bin/nvcc
CUDA_VERSION = $(shell $(NVCC) --version | grep release | awk '{print $$6}' | cut -d',' -f1)

# 架构配置
ARCH = sm_90
TARGET_ARCH = hopper

# 编译选项
CUDA_FLAGS = -arch=$(ARCH) -O3 -std=c++17 --extended-lambda --expt-relaxed-constexpr -lineinfo -rdc=true
CUDA_FLAGS += -ftz=true -prec-div=true -prec-sqrt=true -fmad=true
CUDA_FLAGS += -DUSE_HOPPER_FEATURES=1 -DUSE_THREAD_BLOCK_CLUSTERS=1 -DUSE_TMA=1
CUDA_FLAGS += -DUSE_DPX=1 -DUSE_TENSOR_CORE=1 -DUSE_FP8=1 -DUSE_ASYNC=1
CUDA_FLAGS += --maxrregcount=32 -Wno-deprecated-gpu-targets

# 链接选项
LINK_FLAGS = -lcudart -lcublas -lcurand -lcusparse

# 源文件
CUDA_SOURCES = elementwise_add_hopper.cu
BENCHMARK_SOURCES = benchmark_hopper.cu elementwise_add_hopper.cu
EXAMPLE_SOURCES = example_hopper.cu elementwise_add_hopper.cu

# 目标文件
BENCHMARK_TARGET = hopper_benchmark
EXAMPLE_TARGET = hopper_example
LIBRARY_TARGET = libhopper_extreme.so

# 默认目标
.PHONY: all
all: $(BENCHMARK_TARGET) $(EXAMPLE_TARGET)

# 基准测试目标
$(BENCHMARK_TARGET): $(BENCHMARK_SOURCES)
	@echo "编译Hopper基准测试..."
	$(NVCC) $(CUDA_FLAGS) $^ -o $@ $(LINK_FLAGS)
	@echo "基准测试编译完成: $@"

# 示例程序目标
$(EXAMPLE_TARGET): $(EXAMPLE_SOURCES)
	@echo "编译Hopper示例程序..."
	$(NVCC) $(CUDA_FLAGS) $^ -o $@ $(LINK_FLAGS)
	@echo "示例程序编译完成: $@"

# 库文件目标
$(LIBRARY_TARGET): elementwise_add_hopper.cu
	@echo "编译Hopper库文件..."
	$(NVCC) $(CUDA_FLAGS) -shared -fPIC $^ -o $@ $(LINK_FLAGS)
	@echo "库文件编译完成: $@"

# 运行目标
.PHONY: run_benchmark
run_benchmark: $(BENCHMARK_TARGET)
	@echo "运行Hopper基准测试..."
	./$(BENCHMARK_TARGET)

.PHONY: run_example
run_example: $(EXAMPLE_TARGET)
	@echo "运行Hopper示例程序..."
	./$(EXAMPLE_TARGET)

# 清理目标
.PHONY: clean
clean:
	@echo "清理编译文件..."
	rm -f *.o $(BENCHMARK_TARGET) $(EXAMPLE_TARGET) $(LIBRARY_TARGET)
	rm -f *.cubin *.fatbin
	rm -f compile_commands.json
	@echo "清理完成"

# 深度清理
.PHONY: distclean
distclean: clean
	@echo "深度清理..."
	rm -rf build/ bin/ lib/
	@echo "深度清理完成"

# 检查目标
.PHONY: check_env
check_env:
	@echo "=== 环境检查 ==="
	@echo "CUDA路径: $(CUDA_PATH)"
	@echo "CUDA版本: $(CUDA_VERSION)"
	@echo "目标架构: $(TARGET_ARCH) ($(ARCH))"
	@echo "NVCC路径: $(shell which nvcc)"
	@if [ -x "$(NVCC)" ]; then \
		echo "✓ NVCC可执行"; \
	else \
		echo "✗ NVCC不可执行"; \
	fi
	@echo "=================="

.PHONY: check_gpu
check_gpu:
	@echo "=== GPU检查 ==="
	@nvidia-smi --query-gpu=name,compute_capability,memory.total --format=csv,noheader
	@echo "================"

# 性能分析目标
.PHONY: profile
profile: $(BENCHMARK_TARGET)
	@echo "使用NVIDIA Nsight Compute进行性能分析..."
	ncu --set full --target-processes all ./$(BENCHMARK_TARGET)

.PHONY: profile_memory
profile_memory: $(BENCHMARK_TARGET)
	@echo "内存性能分析..."
	ncu --set memory --print-summary per-kernel ./$(BENCHMARK_TARGET)

# 调试目标
.PHONY: debug
debug: CUDA_FLAGS += -g -G --device-debug
debug: $(BENCHMARK_TARGET)
	@echo "调试版本编译完成"

# 发布目标
.PHONY: release
release: CUDA_FLAGS += -O3 -DNDEBUG
release: $(BENCHMARK_TARGET) $(EXAMPLE_TARGET)
	@echo "发布版本编译完成"

# 帮助目标
.PHONY: help
help:
	@echo "Hopper架构极致优化版本 - Makefile"
	@echo ""
	@echo "可用目标:"
	@echo "  all           - 编译所有目标 (默认)"
	@echo "  benchmark     - 编译基准测试"
	@echo "  example       - 编译示例程序"
	@echo "  library       - 编译库文件"
	@echo "  run_benchmark - 运行基准测试"
	@echo "  run_example   - 运行示例程序"
	@echo "  clean         - 清理编译文件"
	@echo "  distclean     - 深度清理"
	@echo "  check_env     - 检查编译环境"
	@echo "  check_gpu     - 检查GPU信息"
	@echo "  profile       - 性能分析"
	@echo "  profile_memory- 内存性能分析"
	@echo "  debug         - 编译调试版本"
	@echo "  release       - 编译发布版本"
	@echo "  help          - 显示此帮助信息"
	@echo ""
	@echo "环境变量:"
	@echo "  CUDA_PATH     - CUDA安装路径 (默认: /usr/local/cuda)"
	@echo ""
	@echo "示例:"
	@echo "  make check_env"
	@echo "  make benchmark"
	@echo "  make run_benchmark"
	@echo "  make clean"

# 防止文件名冲突
.SUFFIXES: .cu .cubin .fatbin

# 编译信息
info:
	@echo "=== Hopper架构编译信息 ==="
	@echo "CUDA版本: $(CUDA_VERSION)"
	@echo "目标架构: $(TARGET_ARCH)"
	@echo "编译选项: $(CUDA_FLAGS)"
	@echo "链接选项: $(LINK_FLAGS)"
	@echo "=============================="

# 自动依赖生成
%.o: %.cu
	$(NVCC) $(CUDA_FLAGS) -M $< -o $*.d
	$(NVCC) $(CUDA_FLAGS) -c $< -o $@

# 包含自动生成的依赖文件
-include *.d

# Phony目标声明
.PHONY: all clean distclean help info check_env check_gpu profile profile_memory debug release run_benchmark run_example