# Makefile for CUDA Elementwise Add

# CUDA配置
CUDA_PATH ?= /usr/local/cuda
NVCC = $(CUDA_PATH)/bin/nvcc
TARGET = test_performance

# 编译选项
CUDA_FLAGS = -O3 -arch=sm_70 -use_fast_math -std=c++17
CXX_FLAGS = -O3 -std=c++17

# 源文件
SOURCES = elementwise_add.cu test_performance.cu
OBJECTS = $(SOURCES:.cu=.o)

# 库文件
LIBS = -lcudart -lcudadevrt

.PHONY: all clean run test

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(NVCC) $(OBJECTS) -o $@ $(LIBS)

%.o: %.cu
	$(NVCC) $(CUDA_FLAGS) -c $< -o $@

clean:
	rm -f $(OBJECTS) $(TARGET)

run: $(TARGET)
	./$(TARGET)

test: run

help:
	@echo "CUDA Elementwise Add Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all     - 编译项目 (默认)"
	@echo "  clean   - 清理编译文件"
	@echo "  run     - 编译并运行测试"
	@echo "  test    - 运行测试"
	@echo "  help    - 显示帮助信息"
	@echo ""
	@echo "环境变量:"
	@echo "  CUDA_PATH - CUDA安装路径 (默认: /usr/local/cuda)"