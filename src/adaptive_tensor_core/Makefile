# Adaptive Tensor Core Makefile
# 简化的构建系统

# 编译器
NVCC = nvcc
CXX = g++

# 编译选项
CUDA_FLAGS = -O3 -std=c++17 -arch=sm_70
CXX_FLAGS = -O3 -std=c++17 -I.

# 库链接
LDFLAGS = -lcublas -lcudart

# 源文件
SOURCES = adaptive_tensor_core.cu adaptive_tensor_core_test.cu
OBJECTS = $(SOURCES:.cu=.o)
TARGET = adaptive_tensor_core_test

# 默认目标
all: $(TARGET)

# 构建测试程序
$(TARGET): $(OBJECTS)
	$(NVCC) $(OBJECTS) -o $@ $(LDFLAGS)
	@echo "构建完成: $@"

# 编译CUDA源文件
%.o: %.cu adaptive_tensor_core.h
	$(NVCC) $(CUDA_FLAGS) -c $< -o $@

# 清理
clean:
	rm -f $(OBJECTS) $(TARGET) test_results.txt
	rm -rf build
	@echo "清理完成"

# 测试
test: $(TARGET)
	./$(TARGET)

# 调试构建
debug: CXX_FLAGS += -g -DDEBUG
debug: CUDA_FLAGS += -g -DDEBUG -O0
debug: clean $(TARGET)

# 发布构建
release: CUDA_FLAGS += -O3 -DNDEBUG
release: clean $(TARGET)

# 检查依赖
check:
	@echo "检查依赖..."
	@which nvcc > /dev/null || (echo "错误: 未找到 nvcc" && exit 1)
	@which cmake > /dev/null || echo "警告: 未找到 cmake"
	@echo "依赖检查完成"

# 显示帮助
help:
	@echo "Adaptive Tensor Core Makefile"
	@echo ""
	@echo "可用目标:"
	@echo "  all      - 构建测试程序 (默认)"
	@echo "  clean    - 清理构建文件"
	@echo "  test     - 运行测试"
	@echo "  debug    - 调试构建"
	@echo "  release  - 发布构建"
	@echo "  check    - 检查依赖"
	@echo "  help     - 显示此帮助"
	@echo ""
	@echo "示例:"
	@echo "  make           # 默认构建"
	@echo "  make clean     # 清理"
	@echo "  make test      # 运行测试"
	@echo "  make debug     # 调试构建"

# 伪目标
.PHONY: all clean test debug release check help

# 防止make文件被意外删除
.SUFFIXES: .cu .o