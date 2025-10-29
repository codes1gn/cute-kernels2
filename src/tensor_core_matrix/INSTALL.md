# Tensor Core Matrix Multiply 安装指南

## 目录
1. [系统要求](#系统要求)
2. [依赖安装](#依赖安装)
3. [快速安装](#快速安装)
4. [详细安装](#详细安装)
5. [验证安装](#验证安装)
6. [故障排除](#故障排除)
7. [卸载](#卸载)

## 系统要求

### 硬件要求
- **GPU**: NVIDIA GPU with Compute Capability 7.0+
- **推荐GPU**: 
  - RTX 3080/3090 (Ampere架构)
  - H100 (Hopper架构)
  - V100 (Volta架构)
- **显存**: 最小8GB，推荐16GB+
- **内存**: 16GB+系统内存

### 软件要求
- **操作系统**: 
  - Linux: Ubuntu 18.04+, CentOS 7+, RHEL 7+
  - Windows: 10/11 (推荐WSL2)
  - macOS: 10.15+ (通过Docker)
- **CUDA**: 11.0或更高版本
- **CMake**: 3.18或更高版本
- **编译器**: 
  - GCC 7.0+
  - Clang 5.0+
  - MSVC 2019+ (Windows)

## 依赖安装

### Ubuntu/Debian

```bash
# 更新包列表
sudo apt update

# 安装基础工具
sudo apt install -y build-essential cmake git

# 安装CUDA (选择一种方法)

# 方法1: 使用NVIDIA官方仓库
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.0.0/local_installers/cuda-repo-ubuntu2004-12-0-local_12.0.0-525.60.02-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2004-12-0-local_12.0.0-525.60.02-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2004-12-0-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt -y install cuda-toolkit-12-0

# 方法2: 使用apt仓库
sudo apt install -y nvidia-cuda-toolkit

# 验证CUDA安装
nvcc --version
nvidia-smi
```

### CentOS/RHEL

```bash
# 安装EPEL仓库
sudo yum install -y epel-release

# 安装开发工具
sudo yum groupinstall -y "Development Tools"
sudo yum install -y cmake git

# 安装CUDA
# 参考: https://developer.nvidia.com/cuda-downloads
# 下载并安装CUDA RPM包

# 验证安装
nvcc --version
nvidia-smi
```

### Windows (WSL2)

```bash
# 在Windows上安装WSL2和Ubuntu
# 然后在Ubuntu中按照上述Ubuntu步骤操作

# 验证CUDA在WSL2中工作
nvidia-smi
```

### macOS (通过Docker)

```bash
# 安装Docker Desktop
# 然后使用提供的Dockerfile构建镜像
docker build -t tensor-core-matrix .
docker run -it --rm --gpus all tensor-core-matrix
```

## 快速安装

### 方法1: 使用构建脚本 (推荐)

```bash
# 克隆仓库
git clone https://github.com/your-org/tensor-core-matrix-multiply.git
cd tensor-core-matrix-multiply

# 运行构建脚本
chmod +x build.sh
./build.sh --release

# 运行测试
./build.sh --test

# 运行基准测试
./build.sh --benchmark
```

### 方法2: 手动构建

```bash
# 克隆仓库
git clone https://github.com/your-org/tensor-core-matrix-multiply.git
cd tensor-core-matrix-multiply

# 创建构建目录
mkdir build && cd build

# 配置CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
make -j$(nproc)

# 安装 (可选)
sudo make install
```

## 详细安装

### 1. 验证系统兼容性

```bash
# 检查CUDA版本
nvcc --version

# 检查GPU
nvidia-smi

# 检查GPU计算能力
nvidia-smi --query-gpu=compute_cap --format=csv

# 检查CMake版本
cmake --version
```

### 2. 克隆源码

```bash
# 克隆仓库
git clone https://github.com/your-org/tensor-core-matrix-multiply.git
cd tensor-core-matrix-multiply

# 查看目录结构
ls -la
```

### 3. 配置构建选项

```bash
cd build

# 基本配置
cmake .. -DCMAKE_BUILD_TYPE=Release

# 高级配置选项
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_ARCH=sm_80 \
    -DENABLE_PROFILING=ON \
    -DENABLE_DEBUG=OFF \
    -DENABLE_VERBOSE_LOGGING=OFF

# 查看所有可用选项
cmake .. -LH
```

### 4. 编译项目

```bash
# 并行编译 (推荐)
make -j$(nproc)

# 或者分步编译
make -j1  # 单线程编译，便于调试

# 只编译特定目标
make tensor_core_matrix
make tensor_core_benchmark
make test_tensor_core_api
```

### 5. 安装

```bash
# 安装到系统目录 (需要sudo)
sudo make install

# 安装到自定义目录
make install DESTDIR=/opt/tensor-core-matrix

# 查看安装内容
make install --dry-run
```

### 6. 环境配置

```bash
# 添加库路径到LD_LIBRARY_PATH (如果未安装到系统目录)
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# 添加可执行文件路径到PATH (如果未安装到系统目录)
export PATH=/usr/local/bin:$PATH

# 永久配置 (添加到~/.bashrc或~/.zshrc)
echo 'export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export PATH=/usr/local/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

## 验证安装

### 1. 验证库文件

```bash
# 检查库文件
ls -la /usr/local/lib/libtensor_core_matrix*

# 检查头文件
ls -la /usr/local/include/tensor_core_*

# 检查pkg-config文件
ls -la /usr/local/lib/pkgconfig/tensor-core-matrix-multiply.pc
```

### 2. 验证可执行文件

```bash
# 检查基准测试
which tensor_core_benchmark
tensor_core_benchmark --help

# 检查测试程序
which test_tensor_core_api
./test_tensor_core_api
```

### 3. 运行示例程序

```bash
# 简单示例
cd examples
make simple_gemm_example
./simple_gemm_example

# 精度对比
make precision_comparison
./precision_comparison

# 性能基准
make performance_benchmark
./performance_benchmark
```

### 4. 运行完整测试套件

```bash
cd build

# 运行所有测试
make test

# 或者直接运行测试程序
./test_tensor_core_api
./test_version_manager
./test_performance
```

### 5. 性能验证

```bash
# 运行基准测试
./tensor_core_benchmark

# 查看性能报告
cat performance_report.txt

# 验证性能是否合理
# 期望结果 (RTX 3080, 4096x4096x4096, FP16):
# - FP16: >150 TFLOPS
# - BF16: >140 TFLOPS
```

## 故障排除

### 常见问题

#### 1. CUDA版本不兼容

**症状**: 
```
nvcc: error: unsupported gpu architecture 'compute_86'
```

**解决方案**:
```bash
# 检查支持的架构
nvcc --help | grep compute

# 重新配置CMake
cmake .. -DCUDA_ARCH=sm_80
```

#### 2. GPU架构不匹配

**症状**:
```
CUDA driver version is insufficient for CUDA runtime version
```

**解决方案**:
```bash
# 检查CUDA驱动版本
nvidia-smi

# 更新CUDA驱动或降级CUDA Toolkit
# 参考: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/
```

#### 3. 内存不足

**症状**:
```
cudaMalloc failed: out of memory
```

**解决方案**:
```bash
# 检查GPU内存使用
nvidia-smi

# 使用更小的测试矩阵
# 修改examples中的矩阵尺寸

# 或者使用更低精度
# INT8 < FP16 < BF16 < FP32 (内存使用)
```

#### 4. 编译错误

**症状**:
```
fatal error: cuda_runtime.h: No such file or directory
```

**解决方案**:
```bash
# 检查CUDA安装
which nvcc
echo $CUDA_HOME

# 设置CUDA环境变量
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

#### 5. 权限问题

**症状**:
```
Permission denied: '/usr/local/lib/libtensor_core_matrix.so'
```

**解决方案**:
```bash
# 使用sudo安装
sudo make install

# 或者安装到用户目录
make install DESTDIR=$HOME/.local
```

### 调试技巧

#### 1. 启用详细日志

```bash
# 重新编译时启用详细日志
cmake .. -DENABLE_VERBOSE_LOGGING=ON
make clean && make

# 运行程序时会显示详细日志
./tensor_core_benchmark
```

#### 2. 启用调试模式

```bash
# 编译调试版本
cmake .. -DCMAKE_BUILD_TYPE=Debug
make clean && make

# 使用调试器
gdb ./tensor_core_benchmark
```

#### 3. 性能分析

```bash
# 启用性能分析编译
cmake .. -DENABLE_PROFILING=ON
make clean && make

# 使用nvprof分析
nvprof --print-gpu-trace ./tensor_core_benchmark

# 使用Nsight Systems
nsys profile ./tensor_core_benchmark
```

#### 4. 检查系统信息

```bash
# 创建系统信息脚本
cat > check_system.sh << 'EOF'
#!/bin/bash
echo "=== 系统信息 ==="
uname -a
echo

echo "=== GPU信息 ==="
nvidia-smi
echo

echo "=== CUDA信息 ==="
nvcc --version
echo

echo "=== CMake信息 ==="
cmake --version
echo

echo "=== 编译器信息 ==="
gcc --version
g++ --version
echo

echo "=== 环境变量 ==="
env | grep -E "(CUDA|CMAKE|CC|CXX)"
EOF

chmod +x check_system.sh
./check_system.sh
```

## 卸载

### 完全卸载

```bash
# 卸载库文件
sudo rm -f /usr/local/lib/libtensor_core_matrix*
sudo rm -f /usr/local/lib/pkgconfig/tensor-core-matrix-multiply.pc

# 卸载头文件
sudo rm -f /usr/local/include/tensor_core_*

# 卸载可执行文件
sudo rm -f /usr/local/bin/tensor_core_benchmark
sudo rm -f /usr/local/bin/test_tensor_core_*

# 卸载文档
sudo rm -rf /usr/local/share/doc/tensor-core-matrix-multiply

# 清理环境变量 (如果之前设置过)
sed -i '/tensor-core-matrix/d' ~/.bashrc
sed -i '/tensor-core-matrix/d' ~/.zshrc

# 重新加载shell配置
source ~/.bashrc  # 或 source ~/.zshrc
```

### 清理构建文件

```bash
# 清理构建目录
rm -rf build/

# 清理生成的文档
rm -rf docs/html/

# 清理日志文件
rm -f *.log

# 清理临时文件
find . -name "*.o" -delete
find . -name "*.a" -delete
find . -name "*.so*" -delete
```

### Docker卸载

```bash
# 停止并删除容器
docker stop tensor-core-matrix
docker rm tensor-core-matrix

# 删除镜像
docker rmi tensor-core-matrix

# 删除构建缓存
docker system prune -a
```

## 升级

### 从源码升级

```bash
# 拉取最新代码
git pull origin main

# 重新构建
./build.sh --clean
./build.sh --release

# 运行测试验证
./build.sh --test
```

### 版本管理

```bash
# 查看当前版本
git describe --tags

# 查看发布版本
git tag -l

# 切换到特定版本
git checkout v1.0.0

# 创建新分支进行开发
git checkout -b feature/new-feature
```

## 支持

如果遇到安装问题，请：

1. 查看 [故障排除](#故障排除) 部分
2. 检查 [GitHub Issues](https://github.com/your-org/tensor-core-matrix-multiply/issues)
3. 查看 [README.md](../README.md) 中的示例
4. 运行系统检查脚本获取诊断信息

## 性能优化建议

安装完成后，可以通过以下方式优化性能：

1. **GPU驱动更新**: 确保使用最新的NVIDIA驱动
2. **CUDA优化**: 使用与GPU匹配的CUDA版本
3. **系统调优**: 
   ```bash
   # 设置GPU性能模式
   sudo nvidia-smi -pm 1
   
   # 设置GPU时钟
   sudo nvidia-smi -ac 877,1380
   ```
4. **内存优化**: 确保有足够的系统内存用于数据预处理

---

*最后更新: 2025年10月29日*