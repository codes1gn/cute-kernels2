# Cute框架Elementwise Add Makefile
# 备选编译方式

# 编译器设置
NVCC = nvcc
CXX = g++
CFLAGS = -std=c++17 -O3 -Wall
NVCCFLAGS = -std=c++17 --extended-lambda --expt-relaxed-constexpr -O3 -DNDEBUG

# 目标设置
TARGETS = cute_elementwise_add performance_benchmark cute_examples
OBJS = cute_elementwise_add.o performance_benchmark.o cute_examples.o

# 默认目标
all: $(TARGETS)

# 编译规则
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

cute_elementwise_add: cute_elementwise_add.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lcudart

performance_benchmark: performance_benchmark.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lcudart

cute_examples: cute_examples.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ -lcudart

# 清理
clean:
	rm -f $(OBJS) $(TARGETS)

# 清理所有文件
distclean: clean
	rm -rf build

# 测试
test: all
	@echo "运行基本测试..."
	./cute_elementwise_add
	@echo "运行示例..."
	./cute_examples

# 性能测试
benchmark: all
	@echo "运行性能测试..."
	./performance_benchmark

# 帮助
help:
	@echo "Cute框架Elementwise Add Makefile"
	@echo ""
	@echo "可用目标:"
	@echo "  all          - 编译所有目标 (默认)"
	@echo "  cute_elementwise_add - 编译基本测试"
	@echo "  performance_benchmark - 编译性能测试"
	@echo "  cute_examples - 编译示例程序"
	@echo "  test         - 运行基本测试"
	@echo "  benchmark    - 运行性能测试"
	@echo "  clean        - 清理目标文件"
	@echo "  distclean    - 清理所有文件"
	@echo "  help         - 显示此帮助信息"
	@echo ""
	@echo "使用示例:"
	@echo "  make                    # 编译所有"
	@echo "  make clean && make      # 重新编译"
	@echo "  make test               # 运行测试"
	@echo "  make benchmark          # 运行性能测试"

.PHONY: all clean distclean test benchmark help