# CUDA Elementwise操作优化策略深度分析

## 目录
1. [内存合并访问（Coalesced Memory Access）](#1-内存合并访问)
2. [向量化加载（Vectorized Loading）技术](#2-向量化加载技术)
3. [Warp级操作和Warp Shuffle指令](#3-warp级操作和warp-shuffle指令)
4. [共享内存（Shared Memory）利用策略](#4-共享内存利用策略)
5. [异步执行和流水线技术](#5-异步执行和流水线技术)
6. [线程块配置优化](#6-线程块配置优化)
7. [内存预取和缓存利用](#7-内存预取和缓存利用)
8. [不同数据类型的优化策略](#8-不同数据类型的优化策略)
9. [现代CUDA编程模式](#9-现代cuda编程模式)
10. [性能分析和调试技巧](#10-性能分析和调试技巧)

---

## 1. 内存合并访问（Coalesced Memory Access）

### 1.1 原理
内存合并访问是CUDA性能优化的核心概念，指的是同一个warp中的线程访问连续的内存地址。当访问模式合并时，硬件可以将多个内存请求合并为更少的内存事务，显著提高带宽利用率。

### 1.2 基本实现

```cpp
// 基础版本 - 可能存在非合并访问
__global__ void elementwise_basic(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

// 优化版本 - 确保合并访问
__global__ void elementwise_coalesced(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 确保每个warp访问连续的内存地址
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}
```

### 1.3 高级合并优化

```cpp
// 处理非对齐数据的合并访问
__global__ void elementwise_unaligned(float* input, float* output, int n, int offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 通过偏移量处理非对齐数据
        int aligned_idx = idx + offset;
        output[idx] = input[aligned_idx] * 2.0f;
    }
}

// 2D数据的合并访问优化
__global__ void elementwise_2d_coalesced(float* input, float* output, 
                                        int width, int height, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * stride + x;
        // 确保行内访问是连续的
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}
```

### 1.4 合并访问性能测试

```cpp
// 合并访问性能测试
void test_coalesced_access() {
    const int N = 1024 * 1024;
    float *d_input, *d_output;
    
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    
    // 测试不同块大小的性能
    for (int blockSize = 32; blockSize <= 1024; blockSize += 32) {
        int gridSize = (N + blockSize - 1) / blockSize;
        
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        elementwise_coalesced<<<gridSize, blockSize>>>(d_input, d_output, N);
        cudaEventRecord(stop);
        
        cudaEventSynchronize(stop);
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        printf("Block Size: %d, Time: %.3f ms\n", blockSize, milliseconds);
    }
}
```

---

## 2. 向量化加载（Vectorized Loading）技术

### 2.1 向量化原理
向量化加载允许一次从全局内存读取多个数据元素，减少内存事务数量，提高带宽利用率。现代GPU支持128位（float4）、256位（float8）等宽度的内存访问。

### 2.2 基础向量化实现

```cpp
// 使用float4进行向量化加载
__global__ void elementwise_vectorized(float* input, float* output, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        // 一次性加载4个float
        float4 input_vec = reinterpret_cast<float4*>(input)[blockIdx.x * blockDim.x + threadIdx.x];
        float4 output_vec;
        
        // 对4个元素同时进行运算
        output_vec.x = input_vec.x * 2.0f + 1.0f;
        output_vec.y = input_vec.y * 2.0f + 1.0f;
        output_vec.z = input_vec.z * 2.0f + 1.0f;
        output_vec.w = input_vec.w * 2.0f + 1.0f;
        
        // 一次性存储4个结果
        reinterpret_cast<float4*>(output)[blockIdx.x * blockDim.x + threadIdx.x] = output_vec;
    } else {
        // 处理尾部元素
        for (int i = 0; i < 4 && idx + i < n; i++) {
            output[idx + i] = input[idx + i] * 2.0f + 1.0f;
        }
    }
}
```

### 2.3 高级向量化策略

```cpp
// 使用union进行类型安全向量化
union Vec4 {
    float4 vec;
    float val[4];
};

__global__ void elementwise_safe_vectorized(float* input, float* output, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        Vec4 input_vec, output_vec;
        input_vec.vec = reinterpret_cast<float4*>(input)[blockIdx.x * blockDim.x + threadIdx.x];
        
        // 向量化运算
        for (int i = 0; i < 4; i++) {
            output_vec.val[i] = input_vec.val[i] * 2.0f + 1.0f;
        }
        
        reinterpret_cast<float4*>(output)[blockIdx.x * blockDim.x + threadIdx.x] = output_vec.vec;
    } else {
        // 边界处理
        for (int i = 0; i < 4 && idx + i < n; i++) {
            output[idx + i] = input[idx + i] * 2.0f + 1.0f;
        }
    }
}

// 自适应向量化（根据数据大小选择最优策略）
template<int VEC_SIZE>
__global__ void elementwise_adaptive_vectorized(float* input, float* output, int n) {
    const int ELEMENTS_PER_THREAD = VEC_SIZE;
    int base_idx = (blockIdx.x * blockDim.x + threadIdx.x) * ELEMENTS_PER_THREAD;
    
    if (base_idx + ELEMENTS_PER_THREAD <= n) {
        // 向量化处理
        #pragma unroll
        for (int i = 0; i < ELEMENTS_PER_THREAD; i++) {
            output[base_idx + i] = input[base_idx + i] * 2.0f + 1.0f;
        }
    } else {
        // 边界处理
        for (int i = 0; base_idx + i < n; i++) {
            output[base_idx + i] = input[base_idx + i] * 2.0f + 1.0f;
        }
    }
}
```

### 2.4 性能对比测试

```cpp
void benchmark_vectorized_access() {
    const int N = 1024 * 1024;
    float *d_input, *d_output;
    
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    
    // 测试不同向量化策略
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 标量版本
    cudaEventRecord(start);
    elementwise_basic<<<(N + 255) / 256, 256>>>(d_input, d_output, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float scalar_time = 0;
    cudaEventElapsedTime(&scalar_time, start, stop);
    
    // 向量化版本
    cudaEventRecord(start);
    elementwise_vectorized<<<(N + 255) / 256, 256>>>(d_input, d_output, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float vectorized_time = 0;
    cudaEventElapsedTime(&vectorized_time, start, stop);
    
    printf("Scalar Time: %.3f ms\n", scalar_time);
    printf("Vectorized Time: %.3f ms\n", vectorized_time);
    printf("Speedup: %.2fx\n", scalar_time / vectorized_time);
}
```

---

## 3. Warp级操作和Warp Shuffle指令

### 3.1 Warp Shuffle原理
Warp shuffle指令允许同一warp内的线程直接交换数据，无需通过共享内存。这提供了更快的数据交换机制，特别适用于reduction操作和跨线程数据共享。

### 3.2 基础Warp Shuffle操作

```cpp
// 使用warp shuffle进行元素交换
__global__ void elementwise_shuffle(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    
    if (idx < n) {
        float value = input[idx];
        
        // 从相邻线程获取数据
        float left_neighbor = __shfl_up_sync(0xFFFFFFFF, value, 1);
        float right_neighbor = __shfl_down_sync(0xFFFFFFFF, value, 1);
        
        // 计算结果（使用邻居数据）
        float result = value;
        if (lane_id > 0) result += left_neighbor;
        if (lane_id < 31) result += right_neighbor;
        
        output[idx] = result;
    }
}

// Warp级别的reduction
__device__ float warp_reduction(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__global__ void elementwise_warp_reduction(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float value = input[idx];
        
        // 在warp内进行reduction
        float warp_sum = warp_reduction(value);
        
        // 只有warp中的第一个线程保存结果
        if (threadIdx.x % 32 == 0) {
            output[blockIdx.x] = warp_sum;
        }
    }
}
```

### 3.3 高级Warp Shuffle应用

```cpp
// 使用warp shuffle实现更复杂的elementwise操作
__global__ void elementwise_complex_shuffle(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane_id = threadIdx.x % 32;
    
    if (idx < n) {
        float value = input[idx];
        
        // 获取warp中的最大值及其位置
        float max_val = __shfl_max_sync(0xFFFFFFFF, value);
        int max_lane = __shfl_sync(0xFFFFFFFF, lane_id, __ffs(__shfl_mask_sync(0xFFFFFFFF, value == max_val)));
        
        // 使用最大值进行归一化
        float normalized = value / max_val;
        
        // 获取warp中的平均值
        float sum = warp_reduction(value);
        float avg = sum / 32.0f;
        
        output[idx] = normalized - avg;
    }
}

// Warp shuffle版本的前缀和
__device__ float warp_prefix_sum(float val) {
    float sum = val;
    
    // 使用shuffle实现前缀和
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        float other = __shfl_up_sync(0xFFFFFFFF, sum, offset);
        if (threadIdx.x % 32 >= offset) {
            sum += other;
        }
    }
    
    return sum;
}

__global__ void elementwise_prefix_sum(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float prefix = warp_prefix_sum(input[idx]);
        output[idx] = prefix;
    }
}
```

### 3.4 Warp Shuffle性能优化

```cpp
// 优化的warp shuffle实现
template<int WARP_SIZE = 32>
__device__ float warp_reduction_optimized(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// 动态warp reduction
__device__ float dynamic_warp_reduction(float val, int active_mask) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(active_mask, val, offset);
    }
    return val;
}

__global__ void elementwise_dynamic_warp(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 动态确定活跃线程掩码
        int active_mask = __ballot_sync(0xFFFFFFFF, idx < n);
        
        float value = input[idx];
        float reduced = dynamic_warp_reduction(value, active_mask);
        
        if (threadIdx.x % 32 == 0) {
            output[blockIdx.x] = reduced;
        }
    }
}
```

---

## 4. 共享内存（Shared Memory）利用策略

### 4.1 共享内存基础
共享内存是每个线程块内部的快速存储，访问延迟比全局内存低得多。合理使用共享内存可以显著提高性能。

### 4.2 基础共享内存应用

```cpp
// 使用共享内存缓存数据
__global__ void elementwise_shared_memory(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 将数据加载到共享内存
    if (idx < n) {
        shared_data[tid] = input[idx];
    }
    __syncthreads();
    
    // 在共享内存中进行计算
    if (idx < n) {
        float value = shared_data[tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}

// 优化的共享内存访问模式
__global__ void elementwise_optimized_shared(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x;
    
    // 合并加载到共享内存
    if (idx < n) {
        shared_data[tid] = input[idx];
    }
    __syncthreads();
    
    // 计算
    if (idx < n) {
        float value = shared_data[tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}
```

### 4.3 高级共享内存策略

```cpp
// 银行冲突避免的共享内存访问
__global__ void elementwise_bank_conflict_free(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 通过填充避免银行冲突
    int padded_tid = tid * 2;  // 假设我们使用双字宽访问
    int padded_idx = padded_tid % 256;
    
    if (idx < n) {
        shared_data[padded_tid] = input[idx];
    }
    __syncthreads();
    
    if (idx < n) {
        float value = shared_data[padded_tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}

// 使用共享内存进行块级reduction
__global__ void elementwise_block_reduction(float* input, float* output, int n) {
    __shared__ float sdata[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 加载数据到共享内存
    if (idx < n) {
        sdata[tid] = input[idx];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();
    
    // 块级reduction
    #pragma unroll
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // 保存块结果
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
```

### 4.4 动态共享内存

```cpp
// 使用动态共享内存
template<int TILE_SIZE>
__global__ void elementwise_dynamic_shared(float* input, float* output, int n) {
    extern __shared__ float shared_data[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 使用动态分配的共享内存
    if (idx < n) {
        shared_data[tid] = input[idx];
    }
    __syncthreads();
    
    if (idx < n) {
        float value = shared_data[tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}

// 调用时指定共享内存大小
void launch_dynamic_shared_kernel() {
    int shared_mem_size = 256 * sizeof(float);
    elementwise_dynamic_shared<256><<<grid, block, shared_mem_size>>>(d_input, d_output, n);
}
```

---

## 5. 异步执行和流水线技术

### 5.1 异步执行基础
现代CUDA支持异步内存拷贝和计算重叠，通过流（Stream）和事件（Event）实现流水线执行。

### 5.2 异步内存操作

```cpp
// 异步内存拷贝和计算重叠
__global__ void elementwise_kernel(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

void asynchronous_pipeline() {
    const int N = 1024 * 1024;
    float *h_input, *h_output, *d_input, *d_output;
    
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    
    h_input = (float*)malloc(N * sizeof(float));
    h_output = (float*)malloc(N * sizeof(float));
    
    // 初始化主机数据
    for (int i = 0; i < N; i++) {
        h_input[i] = i * 0.1f;
    }
    
    // 创建流
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    
    // 分块异步处理
    const int chunk_size = N / 2;
    
    // 流1: 处理前半部分
    cudaMemcpyAsync(d_input, h_input, chunk_size * sizeof(float), 
                    cudaMemcpyHostToDevice, stream1);
    elementwise_kernel<<<(chunk_size + 255) / 256, 256, 0, stream1>>>(d_input, d_output, chunk_size);
    cudaMemcpyAsync(h_output, d_output, chunk_size * sizeof(float), 
                    cudaMemcpyDeviceToHost, stream1);
    
    // 流2: 处理后半部分
    cudaMemcpyAsync(d_input + chunk_size, h_input + chunk_size, 
                    (N - chunk_size) * sizeof(float), 
                    cudaMemcpyHostToDevice, stream2);
    elementwise_kernel<<<((N - chunk_size) + 255) / 256, 256, 0, stream2>>>(
        d_input + chunk_size, d_output + chunk_size, N - chunk_size);
    cudaMemcpyAsync(h_output + chunk_size, d_output + chunk_size, 
                    (N - chunk_size) * sizeof(float), 
                    cudaMemcpyDeviceToHost, stream2);
    
    // 等待所有流完成
    cudaStreamSynchronize(stream1);
    cudaStreamSynchronize(stream2);
    
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);
}
```

### 5.3 高级流水线技术

```cpp
// 使用事件实现精确的流水线控制
void advanced_pipelining() {
    cudaEvent_t compute_start, compute_end, copy_start, copy_end;
    cudaEventCreate(&compute_start);
    cudaEventCreate(&compute_end);
    cudaEventCreate(&copy_start);
    cudaEventCreate(&copy_end);
    
    const int CHUNK_SIZE = 1024 * 1024;
    const int NUM_CHUNKS = 4;
    
    for (int chunk = 0; chunk < NUM_CHUNKS; chunk++) {
        int offset = chunk * CHUNK_SIZE;
        
        // 异步拷贝数据到设备
        cudaEventRecord(copy_start);
        cudaMemcpyAsync(d_input + offset, h_input + offset, 
                       CHUNK_SIZE * sizeof(float), 
                       cudaMemcpyHostToDevice, stream1);
        
        // 启动计算
        cudaEventRecord(compute_start, stream1);
        elementwise_kernel<<<(CHUNK_SIZE + 255) / 256, 256, 0, stream1>>>(
            d_input + offset, d_output + offset, CHUNK_SIZE);
        cudaEventRecord(compute_end, stream1);
        
        // 异步拷贝结果回主机
        cudaMemcpyAsync(h_output + offset, d_output + offset, 
                       CHUNK_SIZE * sizeof(float), 
                       cudaMemcpyDeviceToHost, stream1);
        
        // 记录拷贝完成事件
        cudaEventRecord(copy_end, stream1);
        
        // 等待当前chunk完成后再开始下一个
        cudaStreamSynchronize(stream1);
    }
}

// 使用多GPU的异步流水线
void multi_gpu_pipeline() {
    int num_gpus;
    cudaGetDeviceCount(&num_gpus);
    
    if (num_gpus >= 2) {
        cudaStream_t stream1, stream2;
        cudaStreamCreate(&stream1);
        cudaStreamCreate(&stream2);
        
        // GPU0 处理前半部分
        cudaSetDevice(0);
        cudaMemcpyAsync(d_input_gpu0, h_input, chunk_size * sizeof(float),
                       cudaMemcpyHostToDevice, stream1);
        elementwise_kernel<<<grid, block, 0, stream1>>>(d_input_gpu0, d_output_gpu0, chunk_size);
        cudaMemcpyAsync(h_output, d_output_gpu0, chunk_size * sizeof(float),
                       cudaMemcpyDeviceToHost, stream1);
        
        // GPU1 处理后半部分
        cudaSetDevice(1);
        cudaMemcpyAsync(d_input_gpu1, h_input + chunk_size, chunk_size * sizeof(float),
                       cudaMemcpyHostToDevice, stream2);
        elementwise_kernel<<<grid, block, 0, stream2>>>(d_input_gpu1, d_output_gpu1, chunk_size);
        cudaMemcpyAsync(h_output + chunk_size, d_output_gpu1, chunk_size * sizeof(float),
                       cudaMemcpyDeviceToHost, stream2);
        
        // 等待所有GPU完成
        cudaSetDevice(0);
        cudaStreamSynchronize(stream1);
        cudaSetDevice(1);
        cudaStreamSynchronize(stream2);
    }
}
```

### 5.4 零拷贝内存优化

```cpp
// 使用零拷贝内存（Unified Memory）
void unified_memory_pipeline() {
    // 分配统一内存
    float *unified_input, *unified_output;
    cudaMallocManaged(&unified_input, N * sizeof(float));
    cudaMallocManaged(&unified_output, N * sizeof(float));
    
    // 初始化数据（在主机上）
    for (int i = 0; i < N; i++) {
        unified_input[i] = i * 0.1f;
    }
    
    // 直接在统一内存上执行kernel
    elementwise_kernel<<<grid, block>>>(unified_input, unified_output, N);
    
    // 等待计算完成
    cudaDeviceSynchronize();
    
    // 结果已经在主机内存中可用
    cudaFree(unified_input);
    cudaFree(unified_output);
}
```

---

## 6. 线程块配置优化

### 6.1 线程块大小优化

```cpp
// 测试不同线程块大小的性能
template<int BLOCK_SIZE>
__global__ void elementwise_templated(float* input, float* output, int n) {
    int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

void benchmark_block_sizes() {
    const int N = 1024 * 1024;
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    int num_block_sizes = sizeof(block_sizes) / sizeof(block_sizes[0]);
    
    float times[num_block_sizes];
    
    for (int i = 0; i < num_block_sizes; i++) {
        int block_size = block_sizes[i];
        int grid_size = (N + block_size - 1) / block_size;
        
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        
        switch (block_size) {
            case 32:
                elementwise_templated<32><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
            case 64:
                elementwise_templated<64><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
            case 128:
                elementwise_templated<128><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
            case 256:
                elementwise_templated<256><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
            case 512:
                elementwise_templated<512><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
            case 1024:
                elementwise_templated<1024><<<grid_size, block_size>>>(d_input, d_output, N);
                break;
        }
        
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        cudaEventElapsedTime(&times[i], start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        printf("Block Size: %d, Grid Size: %d, Time: %.3f ms\n", 
               block_size, grid_size, times[i]);
    }
    
    // 找到最优块大小
    int min_idx = 0;
    for (int i = 1; i < num_block_sizes; i++) {
        if (times[i] < times[min_idx]) {
            min_idx = i;
        }
    }
    
    printf("Optimal Block Size: %d\n", block_sizes[min_idx]);
}
```

### 6.2 动态线程块配置

```cpp
// 根据GPU架构动态选择最优配置
struct GPUConfig {
    int max_threads_per_block;
    int max_threads_per_multiprocessor;
    int num_multiprocessors;
    int warp_size;
};

GPUConfig get_optimal_config() {
    GPUConfig config;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    config.max_threads_per_block = prop.maxThreadsPerBlock;
    config.max_threads_per_multiprocessor = prop.maxThreadsPerMultiProcessor;
    config.num_multiprocessors = prop.multiProcessorCount;
    config.warp_size = prop.warpSize;
    
    return config;
}

int calculate_optimal_block_size() {
    GPUConfig config = get_optimal_config();
    
    // 考虑共享内存使用和占用率
    int optimal_block_size = config.warp_size;
    
    // 尝试不同的warp数量
    for (int num_warps = 2; num_warps <= 8; num_warps++) {
        int candidate_size = num_warps * config.warp_size;
        
        if (candidate_size <= config.max_threads_per_block) {
            // 计算理论占用率
            float occupancy = (float)(candidate_size * 1.0f / config.max_threads_per_multiprocessor);
            
            if (occupancy >= 0.5f) {  // 至少50%占用率
                optimal_block_size = candidate_size;
                break;
            }
        }
    }
    
    return optimal_block_size;
}

// 自适应线程块配置
void adaptive_block_configuration() {
    int optimal_block_size = calculate_optimal_block_size();
    int grid_size = (N + optimal_block_size - 1) / optimal_block_size;
    
    printf("Using Block Size: %d, Grid Size: %d\n", optimal_block_size, grid_size);
    
    elementwise_templated<256><<<grid_size, optimal_block_size>>>(d_input, d_output, N);
}
```

### 6.3 多维度线程块配置

```cpp
// 2D线程块配置
__global__ void elementwise_2d(float* input, float* output, 
                              int width, int height, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * stride + x;
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

void configure_2d_blocks(int width, int height) {
    dim3 block_dim(16, 16);
    dim3 grid_dim((width + block_dim.x - 1) / block_dim.x,
                  (height + block_dim.y - 1) / block_dim.y);
    
    elementwise_2d<<<grid_dim, block_dim>>>(d_input, d_output, 
                                           width, height, width);
}

// 3D线程块配置
__global__ void elementwise_3d(float* input, float* output,
                              int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x < width && y < height && z < depth) {
        int idx = (z * height + y) * width + x;
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

void configure_3d_blocks(int width, int height, int depth) {
    dim3 block_dim(8, 8, 8);
    dim3 grid_dim((width + block_dim.x - 1) / block_dim.x,
                  (height + block_dim.y - 1) / block_dim.y,
                  (depth + block_dim.z - 1) / block_dim.z);
    
    elementwise_3d<<<grid_dim, block_dim>>>(d_input, d_output,
                                           width, height, depth);
}
```

---

## 7. 内存预取和缓存利用

### 7.1 基础预取技术

```cpp
// 软件预取实现
__global__ void elementwise_prefetch(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x;
    
    // 预取当前数据块
    if (idx < n) {
        shared_data[tid] = input[idx];
    }
    
    // 预取下一个数据块（如果存在）
    int next_idx = idx + stride;
    if (next_idx < n) {
        float next_value = input[next_idx];
        // 可以存储到另一个共享内存区域或寄存器中
    }
    
    __syncthreads();
    
    // 计算
    if (idx < n) {
        output[idx] = shared_data[tid] * 2.0f + 1.0f;
    }
}

// 使用常量内存进行查找表优化
__constant__ float operation_table[256];

void initialize_operation_table() {
    for (int i = 0; i < 256; i++) {
        operation_table[i] = i * 2.0f + 1.0f;
    }
}

__global__ void elementwise_lookup_table(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 使用常量内存查找表
        unsigned char key = static_cast<unsigned char>(input[idx] * 100);
        output[idx] = operation_table[key];
    }
}
```

### 7.2 L1/L2缓存优化

```cpp
// 优化数据布局以提高缓存利用率
struct DataBlock {
    float data[256];
    float metadata[16];  // 缓存行对齐
};

__global__ void elementwise_cache_optimized(DataBlock* input, DataBlock* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 确保每个线程访问连续的内存位置
        #pragma unroll
        for (int i = 0; i < 256; i++) {
            output[idx].data[i] = input[idx].data[i] * 2.0f + 1.0f;
        }
    }
}

// 缓存感知的分块策略
__global__ void elementwise_cache_aware(float* input, float* output, int n) {
    __shared__ float tile[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 加载数据块到共享内存（利用L1缓存）
    if (idx < n) {
        tile[tid] = input[idx];
    }
    __syncthreads();
    
    // 处理数据
    if (idx < n) {
        float value = tile[tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}
```

### 7.3 高级缓存优化技术

```cpp
// 缓存行填充避免伪共享
struct alignas(128) PaddedData {
    float data;
    char padding[124];  // 填充到128字节（典型缓存行大小）
};

__global__ void elementwise_false_sharing_prevention(PaddedData* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        data[idx].data = data[idx].data * 2.0f + 1.0f;
    }
}

// 多级缓存优化策略
__global__ void elementwise_multilevel_cache(float* input, float* output, int n) {
    __shared__ float l1_cache[256];    // L1缓存模拟
    __shared__ float l2_cache[1024];   // L2缓存模拟
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // L1缓存命中检查
    if (idx < n) {
        l1_cache[tid] = input[idx];
        
        // L1缓存未命中，使用L2缓存
        if (tid >= 256) {
            l2_cache[tid] = input[idx];
        }
    }
    
    __syncthreads();
    
    // 计算
    if (idx < n) {
        float value = (tid < 256) ? l1_cache[tid] : l2_cache[tid];
        output[idx] = value * 2.0f + 1.0f;
    }
}
```

### 7.4 预取性能分析

```cpp
// 预取效果测试
void test_prefetch_performance() {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 测试无预取版本
    cudaEventRecord(start);
    elementwise_basic<<<grid, block>>>(d_input, d_output, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float basic_time = 0;
    cudaEventElapsedTime(&basic_time, start, stop);
    
    // 测试预取版本
    cudaEventRecord(start);
    elementwise_prefetch<<<grid, block>>>(d_input, d_output, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float prefetch_time = 0;
    cudaEventElapsedTime(&prefetch_time, start, stop);
    
    printf("Basic Time: %.3f ms\n", basic_time);
    printf("Prefetch Time: %.3f ms\n", prefetch_time);
    printf("Prefetch Speedup: %.2fx\n", basic_time / prefetch_time);
}
```

---

## 8. 不同数据类型的优化策略

### 8.1 Float16优化

```cpp
// Float16优化实现
__global__ void elementwise_float16(half* input, half* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 使用half2进行向量化
        half2* input_vec = reinterpret_cast<half2*>(input);
        half2* output_vec = reinterpret_cast<half2*>(output);
        
        if (idx * 2 + 1 < n) {
            half2 val = input_vec[idx];
            half2 result;
            
            // 分别处理两个half值
            result.x = __hmul(val.x, __float2half(2.0f));
            result.y = __hmul(val.y, __float2half(2.0f));
            
            // 加1.0f
            result.x = __hadd(result.x, __float2half(1.0f));
            result.y = __hadd(result.y, __float2half(1.0f));
            
            output_vec[idx] = result;
        } else if (idx * 2 < n) {
            // 处理奇数个元素
            output[idx * 2] = __hmul(input[idx * 2], __float2half(2.0f));
            output[idx * 2] = __hadd(output[idx * 2], __float2half(1.0f));
        }
    }
}

// Float16混合精度优化
__global__ void elementwise_mixed_precision(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 在FP16中计算
        half input_fp16 = __float2half(input[idx]);
        half result_fp16 = __hmul(input_fp16, __float2half(2.0f));
        result_fp16 = __hadd(result_fp16, __float2half(1.0f));
        
        // 转换回FP32
        output[idx] = __half2float(result_fp16);
    }
}
```

### 8.2 BFloat16优化

```cpp
// BFloat16优化（如果硬件支持）
#if __CUDA_ARCH__ >= 800
__global__ void elementwise_bfloat16(nv_bfloat16* input, nv_bfloat16* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 使用bfloat162进行向量化
        bfloat162* input_vec = reinterpret_cast<bfloat162*>(input);
        bfloat162* output_vec = reinterpret_cast<bfloat162*>(output);
        
        if (idx * 2 + 1 < n) {
            bfloat162 val = input_vec[idx];
            bfloat162 result;
            
            result.x = __hmul(val.x, __float2bfloat16(2.0f));
            result.y = __hmul(val.y, __float2bfloat16(2.0f));
            
            result.x = __hadd(result.x, __float2bfloat16(1.0f));
            result.y = __hadd(result.y, __float2bfloat16(1.0f));
            
            output_vec[idx] = result;
        }
    }
}
#endif

// 软件BF16实现（当硬件不支持时）
__global__ void elementwise_software_bfloat16(uint16_t* input, uint16_t* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 手动解析bfloat16
        uint16_t input_bf16 = input[idx];
        
        // 转换为float
        float val = __bfloat162float(input_bf16);
        
        // 计算
        val = val * 2.0f + 1.0f;
        
        // 转换回bfloat16
        output[idx] = __float2bfloat16(val);
    }
}
```

### 8.3 整数类型优化

```cpp
// Int8优化（使用向量化指令）
__global__ void elementwise_int8(char* input, char* output, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        // 使用int4进行向量化
        int4* input_vec = reinterpret_cast<int4*>(input);
        int4* output_vec = reinterpret_cast<int4*>(output);
        
        int4 val = input_vec[blockIdx.x * blockDim.x + threadIdx.x];
        int4 result;
        
        result.x = val.x * 2 + 1;
        result.y = val.y * 2 + 1;
        result.z = val.z * 2 + 1;
        result.w = val.w * 2 + 1;
        
        output_vec[blockIdx.x * blockDim.x + threadIdx.x] = result;
    }
}

// Int4优化
__global__ void elementwise_int4(int4* input, int4* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        int4 val = input[idx];
        int4 result;
        
        result.x = val.x * 2 + 1;
        result.y = val.y * 2 + 1;
        result.z = val.z * 2 + 1;
        result.w = val.w * 2 + 1;
        
        output[idx] = result;
    }
}
```

### 8.4 动态类型选择

```cpp
// 模板基类
template<typename T>
struct ElementwiseOp {
    static __device__ T compute(T val) {
        return val * 2.0f + 1.0f;
    }
};

// 特化实现
template<>
struct ElementwiseOp<half> {
    static __device__ half compute(half val) {
        return __hadd(__hmul(val, __float2half(2.0f)), __float2half(1.0f));
    }
};

template<>
struct ElementwiseOp<char> {
    static __device__ char compute(char val) {
        return val * 2 + 1;
    }
};

// 通用kernel
template<typename T>
__global__ void elementwise_generic(T* input, T* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        output[idx] = ElementwiseOp<T>::compute(input[idx]);
    }
}

// 动态类型选择
void launch_typed_kernel(void* input, void* output, int n, DataType type) {
    switch (type) {
        case FLOAT32:
            elementwise_generic<float><<<grid, block>>>((float*)input, (float*)output, n);
            break;
        case FLOAT16:
            elementwise_generic<half><<<grid, block>>>((half*)input, (half*)output, n);
            break;
        case INT8:
            elementwise_generic<char><<<grid, block>>>((char*)input, (char*)output, n);
            break;
    }
}
```

---

## 9. 现代CUDA编程模式

### 9.1 Cooperative Groups

```cpp
#include <cooperative_groups.h>

using namespace cooperative_groups;

// 使用Cooperative Groups进行warp级操作
__global__ void elementwise_cooperative_groups(float* input, float* output, int n) {
    // 获取当前线程块组
    thread_block block = this_thread_block();
    
    // 获取当前warp组
    thread_block_tile<32> warp = tiled_partition<32>(block);
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float value = input[idx];
        
        // 使用warp级同步和通信
        if (warp.thread_rank() < 32) {
            // Warp级reduction
            float sum = value;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                sum += warp.shfl_down(sum, offset);
            }
            
            // 只有第一个线程保存结果
            if (warp.thread_rank() == 0) {
                output[blockIdx.x] = sum;
            }
        }
        
        // 块级同步
        block.sync();
        
        // 继续处理elementwise操作
        output[idx] = value * 2.0f + 1.0f;
    }
}

// 更复杂的Cooperative Groups应用
__global__ void elementwise_advanced_cooperative_groups(float* input, float* output, int n) {
    thread_block block = this_thread_block();
    thread_block_tile<32> warp = tiled_partition<32>(block);
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float value = input[idx];
        
        // 创建动态组
        auto active_threads = warp.sync();
        
        // 使用mask进行选择性同步
        if (warp.any(idx < n)) {
            float max_val = warp.shfl(value, warp.thread_rank());
            
            // 计算最大值
            for (int offset = 16; offset > 0; offset /= 2) {
                float other = warp.shfl_down(max_val, offset);
                max_val = max(max_val, other);
            }
            
            // 使用最大值进行归一化
            value = value / max_val;
        }
        
        output[idx] = value;
    }
}
```

### 9.2 Cooperative Kernels

```cpp
// 多GPU协作kernel
__global__ void elementwise_multi_gpu_coop(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float value = input[idx];
        
        // 使用所有GPU上的线程协作
        int global_rank = cooperative_groups::multi_grid::this_multi_grid().thread_rank();
        int global_size = cooperative_groups::multi_grid::this_multi_grid().size();
        
        // 跨GPU reduction
        float sum = value;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xFFFFFFFF, sum, offset);
            sum += other;
        }
        
        if (threadIdx.x % 32 == 0) {
            output[blockIdx.x] = sum;
        }
        
        output[idx] = value * 2.0f + 1.0f;
    }
}

// 启动多GPU协作kernel
void launch_multi_gpu_cooperative_kernel() {
    void* kernel_args[] = {(void*)&d_input, (void*)&d_output, (void*)&N};
    
    cudaLaunchCooperativeKernel(
        (void*)elementwise_multi_gpu_coop,
        grid_dim, block_dim,
        kernel_args,
        shared_mem_size
    );
}
```

### 9.3 现代内存管理

```cpp
// 使用CUDA Graph进行优化
void elementwise_cuda_graph() {
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    
    cudaGraphCreate(&graph, 0);
    
    // 创建kernel节点
    cudaGraphNode_t kernel_node;
    cudaKernelNodeParams kernel_params = {0};
    kernel_params.func = (void*)elementwise_kernel;
    kernel_params.gridDim = grid_dim;
    kernel_params.blockDim = block_dim;
    kernel_params.sharedMemBytes = 0;
    kernel_params.kernelParams = kernel_args;
    
    cudaGraphAddKernelNode(&kernel_node, graph, NULL, 0, &kernel_params);
    
    // 实例化graph
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);
    
    // 执行graph
    cudaGraphLaunch(graph_exec, stream);
    
    // 清理
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
}

// 使用Graph优化内存拷贝
void optimized_memory_copy() {
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    
    cudaGraphCreate(&graph, 0);
    
    // 创建内存拷贝节点
    cudaGraphNode_t copy_node;
    cudaMemcpyNodeParams copy_params = {
        .src = h_input,
        .dst = d_input,
        .bytes = N * sizeof(float),
        .kind = cudaMemcpyHostToDevice
    };
    
    cudaGraphAddMemcpyNode(&copy_node, graph, NULL, 0, &copy_params);
    
    // 创建kernel节点
    cudaGraphNode_t kernel_node;
    cudaKernelNodeParams kernel_params = {
        .func = (void*)elementwise_kernel,
        .gridDim = grid_dim,
        .blockDim = block_dim,
        .sharedMemBytes = 0,
        .kernelParams = kernel_args
    };
    
    cudaGraphAddKernelNode(&kernel_node, graph, &copy_node, 1, &kernel_params);
    
    // 创建回拷贝节点
    cudaGraphNode_t copy_back_node;
    cudaMemcpyNodeParams copy_back_params = {
        .src = d_output,
        .dst = h_output,
        .bytes = N * sizeof(float),
        .kind = cudaMemcpyDeviceToHost
    };
    
    cudaGraphAddMemcpyNode(&copy_back_node, graph, &kernel_node, 1, &copy_back_params);
    
    // 实例化和执行
    cudaGraphInstantiate(&graph_exec, graph, NULL, NULL, 0);
    cudaGraphLaunch(graph_exec, stream);
}
```

### 9.4 异步内存分配

```cpp
// 使用异步内存池
class AsyncMemoryPool {
private:
    void* pool;
    size_t pool_size;
    cudaStream_t stream;
    
public:
    AsyncMemoryPool(size_t size) : pool_size(size) {
        cudaMallocAsync(&pool, pool_size, stream);
    }
    
    ~AsyncMemoryPool() {
        cudaFreeAsync(pool, stream);
    }
    
    void* allocate(size_t size) {
        // 简化的分配逻辑，实际实现需要更复杂的内存管理
        return pool;
    }
    
    void deallocate(void* ptr) {
        // 异步释放
    }
};

// 使用内存池的elementwise操作
void elementwise_with_memory_pool() {
    AsyncMemoryPool pool(N * sizeof(float));
    
    float* d_input = (float*)pool.allocate(N * sizeof(float));
    float* d_output = (float*)pool.allocate(N * sizeof(float));
    
    // 执行kernel
    elementwise_kernel<<<grid, block, 0, stream>>>(d_input, d_output, N);
    
    // 清理
    pool.deallocate(d_input);
    pool.deallocate(d_output);
}
```

---

## 10. 性能分析和调试技巧

### 10.1 性能计数器

```cpp
// 使用性能计数器分析kernel性能
__global__ void elementwise_performance_counters(float* input, float* output, int n) {
    // 获取性能计数器
    unsigned long long start_cycle = clock64();
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
    
    unsigned long long end_cycle = clock64();
    
    // 只让第一个线程记录性能数据
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("Kernel cycles: %llu\n", end_cycle - start_cycle);
    }
}

// 详细的性能分析
struct PerformanceMetrics {
    float avg_time;
    float min_time;
    float max_time;
    unsigned long long total_cycles;
    int warp_occupancy;
};

PerformanceMetrics benchmark_kernel(int num_runs = 100) {
    PerformanceMetrics metrics = {0};
    vector<float> times;
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    for (int run = 0; run < num_runs; run++) {
        cudaEventRecord(start);
        elementwise_kernel<<<grid, block>>>(d_input, d_output, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        times.push_back(milliseconds);
    }
    
    // 计算统计数据
    metrics.avg_time = accumulate(times.begin(), times.end(), 0.0f) / num_runs;
    metrics.min_time = *min_element(times.begin(), times.end());
    metrics.max_time = *max_element(times.begin(), times.end());
    
    return metrics;
}
```

### 10.2 内存访问模式分析

```cpp
// 内存访问模式分析
__global__ void elementwise_memory_analysis(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 记录内存访问模式
        unsigned int load_addr = reinterpret_cast<unsigned int>(&input[idx]);
        unsigned int store_addr = reinterpret_cast<unsigned int>(&output[idx]);
        
        // 检查合并访问
        if (threadIdx.x % 32 == 0) {
            printf("Warp %d: Load addresses: 0x%08x - 0x%08x\n", 
                   blockIdx.x, load_addr, load_addr + 32 * sizeof(float));
        }
        
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

// 使用nvprof进行详细分析
void profile_with_nvprof() {
    // 通过环境变量或编程方式启用分析
    cudaProfilerStart();
    
    // 运行多次以获得稳定结果
    for (int i = 0; i < 100; i++) {
        elementwise_kernel<<<grid, block>>>(d_input, d_output, N);
    }
    
    cudaProfilerStop();
}

// 内存带宽分析
void analyze_memory_bandwidth() {
    const int N = 1024 * 1024;
    const int num_runs = 100;
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    for (int i = 0; i < num_runs; i++) {
        elementwise_kernel<<<grid, block>>>(d_input, d_output, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float total_time = 0;
    cudaEventElapsedTime(&total_time, start, stop);
    
    // 计算理论带宽
    float bytes_per_run = N * sizeof(float) * 2;  // 读 + 写
    float total_bytes = bytes_per_run * num_runs;
    float bandwidth_gb_s = (total_bytes / (total_time * 1e-3)) / 1e9;
    
    printf("Measured bandwidth: %.2f GB/s\n", bandwidth_gb_s);
}
```

### 10.3 调试技巧

```cpp
// 调试版本的elementwise操作
__global__ void elementwise_debug(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 检查边界条件
    if (idx >= n) {
        if (threadIdx.x == 0) {
            printf("Warning: Thread %d out of bounds (n=%d)\n", idx, n);
        }
        return;
    }
    
    // 检查输入数据
    float input_val = input[idx];
    if (isnan(input_val) || isinf(input_val)) {
        if (threadIdx.x == 0) {
            printf("Warning: Invalid input at idx %d: %f\n", idx, input_val);
        }
        return;
    }
    
    // 执行计算
    float result = input_val * 2.0f + 1.0f;
    
    // 检查输出
    if (isnan(result) || isinf(result)) {
        if (threadIdx.x == 0) {
            printf("Warning: Invalid output at idx %d: %f\n", idx, result);
        }
        return;
    }
    
    output[idx] = result;
}

// 渐进式调试
__global__ void elementwise_progressive_debug(float* input, float* output, int n, int debug_level) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;
    
    if (debug_level >= 1) {
        // Level 1: 基本检查
        if (threadIdx.x == 0) {
            printf("Block %d: Processing %d elements\n", blockIdx.x, blockDim.x);
        }
    }
    
    if (debug_level >= 2) {
        // Level 2: 内存检查
        printf("Thread %d: Input = %f\n", threadIdx.x, input[idx]);
    }
    
    if (debug_level >= 3) {
        // Level 3: 详细计算步骤
        float temp1 = input[idx] * 2.0f;
        float temp2 = temp1 + 1.0f;
        printf("Thread %d: %f * 2 = %f, + 1 = %f\n", 
               threadIdx.x, input[idx], temp1, temp2);
    }
    
    output[idx] = input[idx] * 2.0f + 1.0f;
}
```

### 10.4 自动化性能测试

```cpp
// 自动化性能测试套件
class PerformanceTestSuite {
private:
    vector<KernelConfig> test_configs;
    PerformanceResults results;
    
public:
    struct KernelConfig {
        string name;
        dim3 grid_dim;
        dim3 block_dim;
        size_t shared_mem;
        int num_runs;
    };
    
    struct PerformanceResults {
        vector<float> execution_times;
        vector<float> bandwidths;
        vector<float> gflops;
        vector<float> occupancy;
    };
    
    void add_test_config(const KernelConfig& config) {
        test_configs.push_back(config);
    }
    
    void run_all_tests() {
        for (const auto& config : test_configs) {
            run_single_test(config);
        }
    }
    
private:
    void run_single_test(const KernelConfig& config) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        vector<float> times;
        
        for (int run = 0; run < config.num_runs; run++) {
            cudaEventRecord(start);
            elementwise_kernel<<<config.grid_dim, config.block_dim, 
                                config.shared_mem>>>(d_input, d_output, N);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            times.push_back(milliseconds);
        }
        
        // 计算统计数据
        float avg_time = accumulate(times.begin(), times.end(), 0.0f) / times.size();
        float bandwidth = (N * sizeof(float) * 2) / (avg_time * 1e-3) / 1e9;
        
        results.execution_times.push_back(avg_time);
        results.bandwidths.push_back(bandwidth);
        
        printf("Test: %s\n", config.name.c_str());
        printf("  Grid: (%d, %d, %d), Block: (%d, %d, %d)\n",
               config.grid_dim.x, config.grid_dim.y, config.grid_dim.z,
               config.block_dim.x, config.block_dim.y, config.block_dim.z);
        printf("  Avg Time: %.3f ms\n", avg_time);
        printf("  Bandwidth: %.2f GB/s\n", bandwidth);
        printf("\n");
    }
};

// 使用测试套件
void run_performance_suite() {
    PerformanceTestSuite suite;
    
    // 添加不同的测试配置
    suite.add_test_config({"256x1x1", dim3(4096), dim3(256), 0, 100});
    suite.add_test_config({"128x2x1", dim3(2048, 2), dim3(128), 0, 100});
    suite.add_test_config({"64x4x1", dim3(1024, 4), dim3(64), 0, 100});
    suite.add_test_config({"32x8x1", dim3(512, 8), dim3(32), 0, 100});
    
    suite.run_all_tests();
}
```

---

## 总结

本技术文档深入分析了CUDA elementwise操作的优化策略，涵盖了从基础的内存合并访问到现代CUDA编程模式的完整技术栈。关键优化要点包括：

1. **内存合并访问**：确保同一warp内的线程访问连续内存地址
2. **向量化加载**：使用float4、float8等宽类型减少内存事务
3. **Warp Shuffle**：利用硬件支持的快速线程间数据交换
4. **共享内存**：作为快速缓存减少全局内存访问
5. **异步执行**：通过流和事件实现计算与数据传输重叠
6. **线程块配置**：根据GPU架构选择最优的块大小
7. **缓存优化**：通过预取和数据布局优化提高缓存命中率
8. **数据类型优化**：针对不同精度选择最优实现
9. **现代编程模式**：使用Cooperative Groups和CUDA Graph
10. **性能分析**：系统性的性能测试和调试方法

这些优化策略的组合使用可以显著提升CUDA elementwise操作的性能，通常可以获得2-10倍的性能提升。实际应用中需要根据具体的GPU架构、数据规模和计算模式选择合适的优化策略组合。

## 性能优化检查清单

- [ ] 确保内存合并访问
- [ ] 使用向量化加载（float4/int4等）
- [ ] 优化warp级操作
- [ ] 合理使用共享内存
- [ ] 实现异步执行流水线
- [ ] 选择最优线程块配置
- [ ] 优化内存预取和缓存
- [ ] 针对数据类型选择最优实现
- [ ] 采用现代CUDA编程模式
- [ ] 进行系统性的性能分析

通过遵循这些优化策略和检查清单，可以最大化CUDA elementwise操作的性能表现。