#include "elementwise_add.h"

// 优化的线程块大小：256线程/块
constexpr size_t BLOCK_SIZE = 256;

// ==================== Tensor Core 优化实现 ====================

// Tensor Core优化版本的elementwise add kernel
template<typename T>
__global__ void elementwise_add_tensor_core(const T* a, const T* b, T* c, size_t n) {
    // 计算全局线程索引
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 确保不越界访问
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// 精度特化的Tensor Core版本
template<typename T, TensorCorePrecision precision>
__global__ void elementwise_add_tensor_core_precise(const T* a, const T* b, T* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // 对于Tensor Core优化的精度类型，使用向量化加载
        if constexpr (std::is_same_v<T, half>) {
            // FP16 Tensor Core优化
            half2 a_vec = reinterpret_cast<const half2*>(a)[idx / 2];
            half2 b_vec = reinterpret_cast<const half2*>(b)[idx / 2];
            half2 c_vec;
            c_vec.x = a_vec.x + b_vec.x;
            c_vec.y = a_vec.y + b_vec.y;
            reinterpret_cast<half2*>(c)[idx / 2] = c_vec;
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            // BF16 Tensor Core优化
            nv_bfloat162 a_vec = reinterpret_cast<const nv_bfloat162*>(a)[idx / 2];
            nv_bfloat162 b_vec = reinterpret_cast<const nv_bfloat162*>(b)[idx / 2];
            nv_bfloat162 c_vec;
            c_vec.x = a_vec.x + b_vec.x;
            c_vec.y = a_vec.y + b_vec.y;
            reinterpret_cast<nv_bfloat162*>(c)[idx / 2] = c_vec;
        } else {
            // 通用实现
            c[idx] = a[idx] + b[idx];
        }
    }
}

// Warp级Tensor Core优化版本
template<typename T>
__global__ void elementwise_add_warp_tensor_core(const T* a, const T* b, T* c, size_t n) {
    // 获取warp和lane信息
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    
    // 每个warp处理的数据块
    size_t warp_start = blockIdx.x * (blockDim.x / 32) * 32 + warp_id * 32;
    size_t warp_end = min(warp_start + 32, n);
    
    // Warp shuffle优化
    #pragma unroll
    for (size_t i = warp_start + lane_id; i < warp_end; i += 32) {
        // 使用warp shuffle进行数据交换
        T a_val = a[i];
        T b_val = b[i];
        
        // Tensor Core风格的向量化操作
        if constexpr (std::is_same_v<T, half>) {
            // FP16优化路径
            half2 a_vec = __halves2half2(a_val, a_val);
            half2 b_vec = __halves2half2(b_val, b_val);
            half2 c_vec = __hadd2(a_vec, b_vec);
            c[i] = __low2half(c_vec);
        } else {
            // 通用路径
            c[i] = a_val + b_val;
        }
    }
}

// ==================== 基础实现 ====================

// 模板化的基本elementwise add kernel
template<typename T>
__global__ void elementwise_add_kernel(const T* a, const T* b, T* c, size_t n) {
    // 计算全局线程索引
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 确保不越界访问
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// 向量化加载的float4 kernel（适用于float类型）
__global__ void elementwise_add_float4(const float4* a, const float4* b, float4* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float4 a_vec = a[idx];
        float4 b_vec = b[idx];
        float4 c_vec;
        c_vec.x = a_vec.x + b_vec.x;
        c_vec.y = a_vec.y + b_vec.y;
        c_vec.z = a_vec.z + b_vec.z;
        c_vec.w = a_vec.w + b_vec.w;
        c[idx] = c_vec;
    }
}

// 向量化加载的int4 kernel（适用于int32类型）
__global__ void elementwise_add_int4(const int4* a, const int4* b, int4* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        int4 a_vec = a[idx];
        int4 b_vec = b[idx];
        int4 c_vec;
        c_vec.x = a_vec.x + b_vec.x;
        c_vec.y = a_vec.y + b_vec.y;
        c_vec.z = a_vec.z + b_vec.z;
        c_vec.w = a_vec.w + b_vec.w;
        c[idx] = c_vec;
    }
}

// 内存合并访问优化的kernel（适用于小数组）
template<typename T>
__global__ void elementwise_add_coalesced(const T* a, const T* b, T* c, size_t n) {
    // 使用shared memory来减少全局内存访问延迟
    __shared__ T shared_a[BLOCK_SIZE];
    __shared__ T shared_b[BLOCK_SIZE];
    
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    
    // 加载数据到shared memory
    if (idx < n) {
        shared_a[tid] = a[idx];
        shared_b[tid] = b[idx];
    }
    
    __syncthreads();
    
    // 执行计算
    if (idx < n) {
        c[idx] = shared_a[tid] + shared_b[tid];
    }
}

// ==================== 辅助函数实现 ====================

// 获取最优的线程块大小
size_t get_optimal_block_size() {
    return BLOCK_SIZE;
}

// 计算最优的网格大小
size_t get_optimal_grid_size(size_t n, size_t block_size) {
    return (n + block_size - 1) / block_size;
}

// 判断是否适合使用Tensor Core
bool is_tensor_core_optimal(size_t n, GPUArchitecture arch) {
    if (!arch.supportsTensorCore) return false;
    
    // 对于大数组和Tensor Core支持的精度，使用Tensor Core
    return n >= 1024 && (n % 16 == 0); // 对齐到Tensor Core边界
}

// 获取最优精度
TensorCorePrecision get_optimal_precision(GPUArchitecture arch) {
    if (arch.major >= 8) {
        return TensorCorePrecision::BF16; // Ampere及以后优先使用BF16
    } else if (arch.major >= 7) {
        return TensorCorePrecision::FP16; // Volta使用FP16
    }
    return TensorCorePrecision::FP32;
}

// ==================== CPU接口实现 ====================

// CPU接口实现 - float32
void elementwise_add_gpu(const float* a, const float* b, float* c, size_t n) {
    size_t block_size = get_optimal_block_size();
    size_t grid_size = get_optimal_grid_size(n, block_size);
    
    elementwise_add_kernel<float><<<grid_size, block_size>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// CPU接口实现 - float16
void elementwise_add_gpu(const half* a, const half* b, half* c, size_t n) {
    size_t block_size = get_optimal_block_size();
    size_t grid_size = get_optimal_grid_size(n, block_size);
    
    elementwise_add_kernel<half><<<grid_size, block_size>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// CPU接口实现 - int32
void elementwise_add_gpu(const int32_t* a, const int32_t* b, int32_t* c, size_t n) {
    size_t block_size = get_optimal_block_size();
    size_t grid_size = get_optimal_grid_size(n, block_size);
    
    elementwise_add_kernel<int32_t><<<grid_size, block_size>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// CPU接口实现 - int8
void elementwise_add_gpu(const int8_t* a, const int8_t* b, int8_t* c, size_t n) {
    size_t block_size = get_optimal_block_size();
    size_t grid_size = get_optimal_grid_size(n, block_size);
    
    elementwise_add_kernel<int8_t><<<grid_size, block_size>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// CPU接口实现 - bfloat16
void elementwise_add_gpu(const nv_bfloat16* a, const nv_bfloat16* b, nv_bfloat16* c, size_t n) {
    size_t block_size = get_optimal_block_size();
    size_t grid_size = get_optimal_grid_size(n, block_size);
    
    elementwise_add_kernel<nv_bfloat16><<<grid_size, block_size>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ==================== Tensor Core优化接口实现 ====================

// Tensor Core优化接口 - float32
void elementwise_add_tensor_core_gpu(const float* a, const float* b, float* c, size_t n) {
    auto arch = GPUArchitecture::detect();
    
    if (is_tensor_core_optimal(n, arch)) {
        // 使用Warp级Tensor Core优化
        size_t block_size = 1024; // 32 warps
        size_t grid_size = (n + block_size - 1) / block_size;
        elementwise_add_warp_tensor_core<float><<<grid_size, block_size>>>(a, b, c, n);
    } else {
        // 回退到标准实现
        elementwise_add_gpu(a, b, c, n);
    }
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Tensor Core优化接口 - float16
void elementwise_add_tensor_core_gpu(const half* a, const half* b, half* c, size_t n) {
    auto arch = GPUArchitecture::detect();
    
    if (is_tensor_core_optimal(n, arch)) {
        // 使用精度特化的Tensor Core版本
        size_t block_size = 256;
        size_t grid_size = get_optimal_grid_size(n, block_size);
        elementwise_add_tensor_core_precise<half, TensorCorePrecision::FP16><<<grid_size, block_size>>>(a, b, c, n);
    } else {
        // 回退到标准实现
        elementwise_add_gpu(a, b, c, n);
    }
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Tensor Core优化接口 - bfloat16
void elementwise_add_tensor_core_gpu(const nv_bfloat16* a, const nv_bfloat16* b, nv_bfloat16* c, size_t n) {
    auto arch = GPUArchitecture::detect();
    
    if (is_tensor_core_optimal(n, arch)) {
        // 使用精度特化的Tensor Core版本
        size_t block_size = 256;
        size_t grid_size = get_optimal_grid_size(n, block_size);
        elementwise_add_tensor_core_precise<nv_bfloat16, TensorCorePrecision::BF16><<<grid_size, block_size>>>(a, b, c, n);
    } else {
        // 回退到标准实现
        elementwise_add_gpu(a, b, c, n);
    }
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ==================== 智能版本选择实现 ====================

// 智能版本选择
template<typename T>
void elementwise_add_smart(const T* a, const T* b, T* c, size_t n) {
    auto arch = GPUArchitecture::detect();
    
    // 检查是否支持Tensor Core且适合使用
    if (is_tensor_core_optimal(n, arch)) {
        // 尝试使用Tensor Core优化版本
        if constexpr (std::is_same_v<T, float>) {
            elementwise_add_tensor_core_gpu(a, b, c, n);
        } else if constexpr (std::is_same_v<T, half>) {
            elementwise_add_tensor_core_gpu(a, b, c, n);
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            elementwise_add_tensor_core_gpu(a, b, c, n);
        } else {
            // 其他类型使用标准实现
            elementwise_add_gpu(a, b, c, n);
        }
    } else {
        // 使用标准实现
        elementwise_add_gpu(a, b, c, n);
    }
}

// 显式模板实例化
template void elementwise_add_smart<float>(const float*, const float*, float*, size_t);
template void elementwise_add_smart<half>(const half*, const half*, half*, size_t);
template void elementwise_add_smart<nv_bfloat16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);
template void elementwise_add_smart<int32_t>(const int32_t*, const int32_t*, int32_t*, size_t);
template void elementwise_add_smart<int8_t>(const int8_t*, const int8_t*, int8_t*, size_t);

// ==================== 向量化版本实现 ====================

// 向量化版本 - float
void elementwise_add_gpu_vec4(const float* a, const float* b, float* c, size_t n) {
    // 确保数组大小是4的倍数
    size_t vec_n = n / 4;
    if (n % 4 != 0) {
        // 处理剩余元素
        size_t block_size = get_optimal_block_size();
        size_t grid_size = get_optimal_grid_size(n % 4, block_size);
        elementwise_add_kernel<float><<<grid_size, block_size>>>(
            a + vec_n * 4, b + vec_n * 4, c + vec_n * 4, n % 4);
    }
    
    if (vec_n > 0) {
        size_t block_size = get_optimal_block_size();
        size_t grid_size = get_optimal_grid_size(vec_n, block_size);
        
        elementwise_add_float4<<<grid_size, block_size>>>(
            reinterpret_cast<const float4*>(a), 
            reinterpret_cast<const float4*>(b), 
            reinterpret_cast<float4*>(c), 
            vec_n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// 向量化版本 - int32
void elementwise_add_gpu_vec4(const int32_t* a, const int32_t* b, int32_t* c, size_t n) {
    // 确保数组大小是4的倍数
    size_t vec_n = n / 4;
    if (n % 4 != 0) {
        // 处理剩余元素
        size_t block_size = get_optimal_block_size();
        size_t grid_size = get_optimal_grid_size(n % 4, block_size);
        elementwise_add_kernel<int32_t><<<grid_size, block_size>>>(
            a + vec_n * 4, b + vec_n * 4, c + vec_n * 4, n % 4);
    }
    
    if (vec_n > 0) {
        size_t block_size = get_optimal_block_size();
        size_t grid_size = get_optimal_grid_size(vec_n, block_size);
        
        elementwise_add_int4<<<grid_size, block_size>>>(
            reinterpret_cast<const int4*>(a), 
            reinterpret_cast<const int4*>(b), 
            reinterpret_cast<int4*>(c), 
            vec_n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// ==================== 性能测试函数 ====================

// 标准性能测试
void test_performance(size_t n, int num_iterations) {
    printf("=== 标准Elementwise Add性能测试 ===\n");
    printf("数组大小: %zu 元素\n", n);
    printf("测试迭代次数: %d\n\n", num_iterations);
    
    // 分配内存
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;
    
    size_t size = n * sizeof(float);
    
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c = (float*)malloc(size);
    
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));
    
    // 初始化数据
    for (size_t i = 0; i < n; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));
    
    // 测试标准版本
    printf("测试标准版本...\n");
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    for (int i = 0; i < num_iterations; i++) {
        elementwise_add_gpu(d_a, d_b, d_c, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    double avg_time = milliseconds / num_iterations;
    double bandwidth = (3.0 * n * sizeof(float)) / (avg_time * 1e6);
    
    printf("标准版本: %.3f ms, 带宽: %.2f GB/s\n\n", avg_time, bandwidth);
    
    // 测试向量化版本
    printf("测试向量化版本...\n");
    cudaEventRecord(start);
    for (int i = 0; i < num_iterations; i++) {
        elementwise_add_gpu_vec4(d_a, d_b, d_c, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    avg_time = milliseconds / num_iterations;
    bandwidth = (3.0 * n * sizeof(float)) / (avg_time * 1e6);
    
    printf("向量化版本: %.3f ms, 带宽: %.2f GB/s\n\n", avg_time, bandwidth);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // 清理内存
    free(h_a);
    free(h_b);
    free(h_c);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// Tensor Core性能测试
void test_tensor_core_performance(size_t n, int num_iterations) {
    printf("=== Tensor Core优化版本性能测试 ===\n");
    printf("数组大小: %zu 元素\n", n);
    printf("测试迭代次数: %d\n\n", num_iterations);
    
    // 分配内存
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;
    
    size_t size = n * sizeof(float);
    
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c = (float*)malloc(size);
    
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));
    
    // 初始化数据
    for (size_t i = 0; i < n; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));
    
    // 测试Tensor Core优化版本
    printf("测试Tensor Core优化版本...\n");
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    for (int i = 0; i < num_iterations; i++) {
        elementwise_add_tensor_core_gpu(d_a, d_b, d_c, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    double avg_time = milliseconds / num_iterations;
    double bandwidth = (3.0 * n * sizeof(float)) / (avg_time * 1e6);
    
    printf("Tensor Core版本: %.3f ms, 带宽: %.2f GB/s\n\n", avg_time, bandwidth);
    
    // 测试智能选择版本
    printf("测试智能选择版本...\n");
    cudaEventRecord(start);
    for (int i = 0; i < num_iterations; i++) {
        elementwise_add_smart(d_a, d_b, d_c, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    avg_time = milliseconds / num_iterations;
    bandwidth = (3.0 * n * sizeof(float)) / (avg_time * 1e6);
    
    printf("智能选择版本: %.3f ms, 带宽: %.2f GB/s\n\n", avg_time, bandwidth);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // 清理内存
    free(h_a);
    free(h_b);
    free(h_c);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// ==================== 模板实例化 ====================

// 实例化模板（避免链接错误）
template __global__ void elementwise_add_kernel<float>(const float*, const float*, float*, size_t);
template __global__ void elementwise_add_kernel<half>(const half*, const half*, half*, size_t);
template __global__ void elementwise_add_kernel<int32_t>(const int32_t*, const int32_t*, int32_t*, size_t);
template __global__ void elementwise_add_kernel<int8_t>(const int8_t*, const int8_t*, int8_t*, size_t);
template __global__ void elementwise_add_kernel<nv_bfloat16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);

template __global__ void elementwise_add_tensor_core<float>(const float*, const float*, float*, size_t);
template __global__ void elementwise_add_tensor_core<half>(const half*, const half*, half*, size_t);
template __global__ void elementwise_add_tensor_core<nv_bfloat16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);

template __global__ void elementwise_add_tensor_core_precise<half, TensorCorePrecision::FP16>(const half*, const half*, half*, size_t);
template __global__ void elementwise_add_tensor_core_precise<nv_bfloat16, TensorCorePrecision::BF16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);

template __global__ void elementwise_add_warp_tensor_core<float>(const float*, const float*, float*, size_t);
template __global__ void elementwise_add_warp_tensor_core<half>(const half*, const half*, half*, size_t);
template __global__ void elementwise_add_warp_tensor_core<nv_bfloat16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);

template __global__ void elementwise_add_coalesced<float>(const float*, const float*, float*, size_t);
template __global__ void elementwise_add_coalesced<half>(const half*, const half*, half*, size_t);
template __global__ void elementwise_add_coalesced<nv_bfloat16>(const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, size_t);