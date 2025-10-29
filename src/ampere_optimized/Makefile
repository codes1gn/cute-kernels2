# Ampere架构Elementwise Add优化 - Makefile
# 简化构建过程

# 编译器设置
NVCC = nvcc
CXX = g++
CFLAGS = -O3 -std=c++17
NVCCFLAGS = -O3 -std=c++17 --extended-lambda --expt-relaxed-constexpr
NVCCFLAGS += -arch=sm_80 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86
NVCCFLAGS += -rdc=true -lcudadevrt

# 目录设置
SRC_DIR = .
BUILD_DIR = build
OBJ_DIR = $(BUILD_DIR)/obj
BIN_DIR = $(BUILD_DIR)/bin

# 源文件
SOURCES = benchmark.cu elementwise_add_ampere.cu
TEST_SOURCES = test_elementwise_add.cu elementwise_add_ampere.cu

# 目标文件
TARGETS = $(BIN_DIR)/elementwise_add_benchmark
TEST_TARGETS = $(BIN_DIR)/test_elementwise_add

# 对象文件
OBJECTS = $(SOURCES:%.cu=$(OBJ_DIR)/%.o)
TEST_OBJECTS = $(TEST_SOURCES:%.cu=$(OBJ_DIR)/test_%.o)

# 库文件
LIBS = -lcudart -lcublas -lcufft -lcurand

# 默认目标
.PHONY: all
all: $(TARGETS) $(TEST_TARGETS)

# 创建目录
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# 编译对象文件
$(OBJ_DIR)/%.o: %.cu | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ_DIR)/test_%.o: test_elementwise_add.cu | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# 链接可执行文件
$(BIN_DIR)/elementwise_add_benchmark: $(OBJECTS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LIBS)

$(BIN_DIR)/test_elementwise_add: $(TEST_OBJECTS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LIBS)

# 测试目标
.PHONY: test
test: $(TEST_TARGETS)
	@echo "运行单元测试..."
	$(BIN_DIR)/test_elementwise_add

.PHONY: benchmark
benchmark: $(TARGETS)
	@echo "运行基准测试..."
	$(BIN_DIR)/elementwise_add_benchmark

.PHONY: benchmark-small
benchmark-small: $(TARGETS)
	@echo "运行小规模基准测试 (10MB)..."
	$(BIN_DIR)/elementwise_add_benchmark 10

.PHONY: benchmark-large
benchmark-large: $(TARGETS)
	@echo "运行大规模基准测试 (100MB)..."
	$(BIN_DIR)/elementwise_add_benchmark 100

# 清理目标
.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)

.PHONY: clean-obj
clean-obj:
	rm -f $(OBJECTS)

.PHONY: clean-bin
clean-bin:
	rm -f $(TARGETS) $(TEST_TARGETS)

# 重新构建
.PHONY: rebuild
rebuild: clean all

# 调试模式
.PHONY: debug
debug:
	$(MAKE) NVCCFLAGS="$(NVCCFLAGS: -O3= -O0) -g -DDEBUG" all

# 发布模式
.PHONY: release
release:
	$(MAKE) NVCCFLAGS="$(NVCCFLAGS) -DNDEBUG" all

# 性能分析
.PHONY: profile
profile: $(TARGETS)
	@echo "运行性能分析..."
	nvprof $(BIN_DIR)/elementwise_add_benchmark 50

# 检查代码风格
.PHONY: check-style
check-style:
	@echo "检查代码风格..."
	@if command -v clang-format >/dev/null 2>&1; then \
		clang-format --dry-run --Werror *.cu *.h; \
	else \
		echo "clang-format未安装，跳过代码风格检查"; \
	fi

# 生成文档
.PHONY: docs
docs:
	@echo "生成文档..."
	@mkdir -p docs
	@echo "# Ampere架构Elementwise Add优化" > docs/README.md
	@echo "" >> docs/README.md
	@echo "## 构建信息" >> docs/README.md
	@echo "- 编译时间: $$(date)" >> docs/README.md
	@echo "- CUDA版本: $$(nvcc --version | grep release)" >> docs/README.md
	@echo "- 编译器: $$(g++ --version | head -1)" >> docs/README.md
	@echo "构建完成!" > docs/build.log

# 帮助信息
.PHONY: help
help:
	@echo "Ampere架构Elementwise Add优化 - Makefile"
	@echo ""
	@echo "可用目标:"
	@echo "  all              - 构建所有目标 (默认)"
	@echo "  test             - 运行单元测试"
	@echo "  benchmark        - 运行基准测试"
	@echo "  benchmark-small  - 运行小规模基准测试 (10MB)"
	@echo "  benchmark-large  - 运行大规模基准测试 (100MB)"
	@echo "  debug            - 构建调试版本"
	@echo "  release          - 构建发布版本"
	@echo "  clean            - 清理构建文件"
	@echo "  rebuild          - 重新构建所有目标"
	@echo "  profile          - 运行性能分析"
	@echo "  check-style      - 检查代码风格"
	@echo "  docs             - 生成文档"
	@echo "  help             - 显示此帮助信息"
	@echo ""
	@echo "示例:"
	@echo "  make                    # 构建所有"
	@echo "  make test               # 运行测试"
	@echo "  make benchmark-small    # 运行小规模基准测试"
	@echo "  make clean && make      # 清理后重新构建"

# 防止同名文件被删除
$(OBJECTS): | $(OBJ_DIR)
$(TARGETS): | $(BIN_DIR)
$(TEST_TARGETS): | $(BIN_DIR)

# Phony targets
.PHONY: all test benchmark benchmark-small benchmark-large clean clean-obj clean-bin rebuild debug release profile check-style docs help
