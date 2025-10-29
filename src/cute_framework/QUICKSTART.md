# Cute框架快速入门指南

## 🚀 快速开始

### 1. 环境检查
```bash
# 检查CUDA版本
nvcc --version

# 检查GPU
nvidia-smi

# 检查CMake版本
cmake --version
```

### 2. 编译项目

#### 方式一：使用CMake（推荐）
```bash
# 创建构建目录
mkdir build && cd build

# 配置和编译
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 运行测试
./cute_elementwise_add
./performance_benchmark
```

#### 方式二：使用脚本
```bash
# 运行编译脚本
bash compile.sh

# 运行测试脚本
bash run_benchmark.sh
```

#### 方式三：使用Makefile
```bash
# 编译所有目标
make

# 运行测试
make test

# 运行性能测试
make benchmark
```

### 3. 验证安装
```bash
# 运行基本示例
./cute_examples

# 检查输出是否包含"所有示例运行完成"
```

## 📋 项目文件说明

| 文件 | 描述 |
|------|------|
| `cute_elementwise_add.h` | 头文件，包含Cute框架实现 |
| `cute_elementwise_add.cu` | 主实现和基本测试 |
| `performance_benchmark.cu` | 性能对比测试 |
| `cute_examples.cu` | 使用示例集合 |
| `CMakeLists.txt` | CMake构建配置 |
| `Makefile` | 备选编译配置 |
| `compile.sh` | 自动编译脚本 |
| `run_benchmark.sh` | 自动运行脚本 |
| `README.md` | 详细文档 |

## 🎯 核心特性

### 高级抽象
- **Tensor抽象**: 自动内存管理
- **Layout抽象**: 编译时优化
- **Tile抽象**: 内存访问优化
- **并行抽象**: 简化编程模型

### 性能优化
- **编译时优化**: 模板参数优化
- **自动向量化**: SIMD指令优化
- **内存层次结构**: Shared Memory优化
- **负载均衡**: 自动负载分配

## 🔧 使用示例

### 基础使用
```cpp
#include "cute_elementwise_add.h"

int main() {
    const int m = 1024, n = 1024;
    
    // 创建Cute实例
    cute::CuteElementwiseAdd cute_add(m, n);
    
    // 分配设备内存
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, m * n * sizeof(float));
    cudaMalloc(&d_B, m * n * sizeof(float));
    cudaMalloc(&d_C, m * n * sizeof(float));
    
    // 初始化数据
    cudaMemset(d_A, 1, m * n * sizeof(float));
    cudaMemset(d_B, 2, m * n * sizeof(float));
    
    // 执行elementwise add
    cute_add.execute(d_A, d_B, d_C);
    
    // 清理
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    return 0;
}
```

### 性能分析
```cpp
// 获取性能统计
auto [time, bandwidth] = cute_add.execute_with_profiling(d_A, d_B, d_C);
std::cout << "时间: " << time << "秒" << std::endl;
std::cout << "带宽: " << bandwidth << "GB/s" << std::endl;
```

## 📊 性能预期

| 规模 | 元素数 | 预期时间 | 预期带宽 |
|------|--------|----------|----------|
| 512×512 | 262K | <1ms | 100+ GB/s |
| 1024×1024 | 1M | <2ms | 200+ GB/s |
| 2048×2048 | 4M | <5ms | 300+ GB/s |
| 4096×4096 | 16M | <20ms | 400+ GB/s |

*实际性能取决于GPU架构和配置*

## 🛠️ 故障排除

### 编译错误
```bash
# 检查CUDA版本
nvcc --version  # 需要11.0+

# 检查CMake版本
cmake --version  # 需要3.18+
```

### 运行时错误
```bash
# 检查GPU可用性
nvidia-smi

# 运行内存检查
cuda-memcheck ./cute_elementwise_add
```

### 性能问题
1. 检查GPU架构兼容性
2. 调整tile大小（128×128或256×256）
3. 确保使用Release模式编译
4. 检查GPU温度和功耗

## 🎓 学习路径

1. **基础理解**: 运行基本示例，理解Cute抽象
2. **性能测试**: 对比不同实现方式
3. **代码分析**: 研究源码实现细节
4. **自定义扩展**: 基于框架开发新操作
5. **深度优化**: 针对特定GPU架构调优

## 📚 扩展资源

- [Cute框架官方文档](https://github.com/NVIDIA/cute)
- [CUDA编程指南](https://docs.nvidia.com/cuda/)
- [GPU编程最佳实践](https://developer.nvidia.com/gpugems)

## 💡 提示

1. **选择合适的tile大小**: 根据GPU架构调整
2. **使用适当的数据类型**: float通常比double快
3. **启用编译器优化**: 使用Release模式
4. **监控GPU利用率**: 使用nvidia-smi
5. **参考性能基准**: 对比不同实现方式

---

🎉 **恭喜！您已成功设置Cute框架开发环境！**

如有问题，请查看详细文档或创建Issue。