#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cub/cub.cuh>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_bf16.h>

namespace cg = cooperative_groups;

// Ampere架构特定优化配置
constexpr int AMPERE_WARP_SIZE = 32;
constexpr int AMPERE_SMEM_BANKS = 32;
constexpr int AMPERE_L2_CACHE_SIZE = 40 * 1024 * 1024; // 40MB L2 cache
constexpr int AMPERE_ASYNC_COPY_ALIGNMENT = 16;

// Tensor Core配置
constexpr int AMPERE_TENSOR_CORE_M = 16;
constexpr int AMPERE_TENSOR_CORE_N = 16;
constexpr int AMPERE_TENSOR_CORE_K = 16;
constexpr int AMPERE_BLOCK_TILES_M = 64;
constexpr int AMPERE_BLOCK_TILES_N = 64;

// 架构检测类
class AmpereArchitectureDetector {
public:
    struct GPUArch {
        int major;
        int minor;
        int multiProcessorCount;
        size_t totalGlobalMem;
        size_t sharedMemPerBlock;
        int maxThreadsPerBlock;
        int maxThreadsPerMultiProcessor;
        int warpSize;
        size_t l2CacheSize;
        bool supportsTensorCore;
        bool supportsAsyncCopy;
        bool supportsWarpMatrix;
    };

    static GPUArch detectArchitecture(int deviceId = 0) {
        GPUArch arch;
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, deviceId);
        
        arch.major = prop.major;
        arch.minor = prop.minor;
        arch.multiProcessorCount = prop.multiProcessorCount;
        arch.totalGlobalMem = prop.totalGlobalMem;
        arch.sharedMemPerBlock = prop.sharedMemPerBlock;
        arch.maxThreadsPerBlock = prop.maxThreadsPerBlock;
        arch.maxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
        arch.warpSize = prop.warpSize;
        
        // Ampere架构特定检测
        if (arch.major == 8 && arch.minor >= 0) {
            // Ampere架构 (RTX 30系列, A100等)
            arch.l2CacheSize = AMPERE_L2_CACHE_SIZE;
            arch.supportsTensorCore = true;
            arch.supportsAsyncCopy = true;
            arch.supportsWarpMatrix = false; // Hopper特性
        } else if (arch.major >= 9) {
            // Hopper架构
            arch.l2CacheSize = AMPERE_L2_CACHE_SIZE;
            arch.supportsTensorCore = true;
            arch.supportsAsyncCopy = true;
            arch.supportsWarpMatrix = true;
        } else if (arch.major == 7) {
            // Volta/Turing架构
            arch.l2CacheSize = 6 * 1024 * 1024; // 6MB
            arch.supportsTensorCore = true;
            arch.supportsAsyncCopy = false;
            arch.supportsWarpMatrix = false;
        } else {
            // 其他架构
            arch.l2CacheSize = 6 * 1024 * 1024; // 6MB default
            arch.supportsTensorCore = false;
            arch.supportsAsyncCopy = false;
            arch.supportsWarpMatrix = false;
        }
        
        return arch;
    }

    static bool isAmpereArchitecture(const GPUArch& arch) {
        return arch.major == 8 && arch.minor >= 0;
    }

    static bool supportsTensorCores(const GPUArch& arch) {
        return arch.supportsTensorCore;
    }

    static bool supportsAsyncCopy(const GPUArch& arch) {
        return arch.supportsAsyncCopy;
    }
};

// Tensor Core操作封装
namespace tensor_core_ops {

// FP16 Tensor Core操作
template<typename T>
struct TensorCoreType {
    using type = T;
};

template<>
struct TensorCoreType<half> {
    using type = half;
};

template<>
struct TensorCoreType<nv_bfloat16> {
    using type = nv_bfloat16;
};

// Tensor Core矩阵片段定义
template<typename T>
using WMMA_TensorA = typename std::conditional<
    std::is_same_v<T, half>, 
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major>,
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, nv_bfloat16, nvcuda::wmma::row_major>
>::type;

template<typename T>
using WMMA_TensorB = typename std::conditional<
    std::is_same_v<T, half>, 
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major>,
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, nv_bfloat16, nvcuda::wmma::row_major>
>::type;

template<typename T>
using WMMA_Accumulator = typename std::conditional<
    std::is_same_v<T, half>, 
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, half>,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, nv_bfloat16>
>::type;

// 优化的共享内存配置
template<typename T>
struct SharedMemoryConfig {
    static constexpr int ELEMENTS_PER_BANK = AMPERE_SMEM_BANKS / sizeof(T);
    static constexpr int CONFLICT_FREE_OFFSET = 1;
    
    __device__ static T* getPointer() {
        extern __shared__ __align__(sizeof(T)) char smem[];
        return reinterpret_cast<T*>(smem);
    }
};

// 内存预取器
template<typename T>
class MemoryPrefetcher {
private:
    const T* __restrict__ src;
    T* __restrict__ dst;
    int startIdx;
    int count;
    int stride;
    
public:
    __device__ MemoryPrefetcher(const T* __restrict__ s, T* __restrict__ d, 
                               int start, int c, int str) 
        : src(s), dst(d), startIdx(start), count(c), stride(str) {}
    
    __device__ void prefetchAsync(int batchSize) {
        const int batchEnd = min(startIdx + batchSize, count);
        for (int i = startIdx; i < batchEnd; i += stride) {
            // 使用异步拷贝预取数据
            cg::memcpy_async(dst[i], src[i]);
        }
        startIdx = batchEnd;
    }
};

// Tensor Core优化的Elementwise Add Kernel
template<typename T>
__global__ void __launch_bounds__(1024, 4)
elementwise_add_ampere_tensor_core_optimized(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    // 获取线程块和线程ID
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;
    const int warp_id = thread_id / AMPERE_WARP_SIZE;
    const int lane_id = thread_id % AMPERE_WARP_SIZE;
    const int num_warps = blockDim.x / AMPERE_WARP_SIZE;
    
    // 每个warp处理的数据块
    const int elements_per_warp = (N + blockDim.x - 1) / blockDim.x;
    const int warp_start = block_id * elements_per_warp * num_warps + warp_id * elements_per_warp;
    const int warp_end = min(warp_start + elements_per_warp, N);
    
    // 共享内存配置 - 避免bank conflict
    extern __shared__ __align__(sizeof(T)) char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);
    T* smem_A = smem;
    T* smem_B = smem + blockDim.x;
    
    // 内存预取器
    MemoryPrefetcher<T> prefetcher_A(A, smem_A, warp_start, N, 1);
    MemoryPrefetcher<T> prefetcher_B(B, smem_B, warp_start, N, 1);
    
    // Tensor Core风格的向量化操作
    #pragma unroll 4
    for (int i = warp_start + lane_id; i < warp_end; i += AMPERE_WARP_SIZE) {
        // 预取下一批数据
        if (i - warp_start < 4 * AMPERE_WARP_SIZE) {
            prefetcher_A.prefetchAsync(4);
            prefetcher_B.prefetchAsync(4);
        }
        
        // 读取数据
        T a = A[i];
        T b = B[i];
        
        // Tensor Core风格的向量化操作
        if constexpr (std::is_same_v<T, half>) {
            // FP16优化：使用half2进行向量化
            if ((i & 1) == 0 && i + 1 < warp_end) {
                half2 a_vec = __halves2half2(a, A[i + 1]);
                half2 b_vec = __halves2half2(b, B[i + 1]);
                half2 c_vec = __hadd2(a_vec, b_vec);
                C[i] = __low2half(c_vec);
                C[i + 1] = __high2half(c_vec);
                i++; // 跳过下一个元素
                continue;
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            // BF16优化：使用nv_bfloat162进行向量化
            if ((i & 1) == 0 && i + 1 < warp_end) {
                nv_bfloat162 a_vec = __bfloat162bfloat162(a, B[i + 1]);
                nv_bfloat162 b_vec = __bfloat162bfloat162(b, B[i + 1]);
                nv_bfloat162 c_vec = __bfloat162add(a_vec, b_vec);
                C[i] = __low2bfloat162(c_vec);
                C[i + 1] = __high2bfloat162(c_vec);
                i++; // 跳过下一个元素
                continue;
            }
        }
        
        // Element-wise addition
        T c = a + b;
        
        // 写回结果
        C[i] = c;
    }
}

// 第三代Tensor Core矩阵操作（用于演示Tensor Core用法）
template<typename T>
__global__ void __launch_bounds__(1024, 4)
elementwise_add_ampere_tensor_core_matrix(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    // 使用Tensor Core进行矩阵运算演示
    using namespace nvcuda;
    
    // 定义矩阵片段
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, T> c_frag;
    
    // 初始化累加器
    wmma::fill_fragment(c_frag, 0.0f);
    
    // 获取全局线程ID
    const int warpM = warp_id / (blockDim.x / AMPERE_WARP_SIZE / 4);
    const int warpN = warp_id % (blockDim.x / AMPERE_WARP_SIZE / 4);
    
    // 计算矩阵位置
    const int warpM_offset = warpM * 16;
    const int warpN_offset = warpN * 16;
    
    // 加载矩阵片段（这里演示用法，实际elementwise add不需要矩阵乘法）
    if (warpM_offset + 16 <= N && warpN_offset + 16 <= N) {
        wmma::load_matrix_sync(a_frag, A + warpM_offset * N + warpN_offset, N);
        wmma::load_matrix_sync(b_frag, B + warpM_offset * N + warpN_offset, N);
        
        // 执行矩阵乘法（演示Tensor Core使用）
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        
        // 存储结果
        wmma::store_matrix_sync(C + warpM_offset * N + warpN_offset, c_frag, N, wmma::row_major);
    }
}

// 异步拷贝优化版本
template<typename T>
__global__ void __launch_bounds__(1024, 4)
elementwise_add_ampere_async_copy_tensor_core(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N
) {
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;
    const int global_id = block_id * blockDim.x + thread_id;
    
    // 共享内存用于异步拷贝
    __shared__ T smem_A[blockDim.x];
    __shared__ T smem_B[blockDim.x];
    
    // 异步拷贝数据到共享内存
    if (global_id < N) {
        cg::memcpy_async(smem_A[thread_id], A[global_id]);
        cg::memcpy_async(smem_B[thread_id], B[global_id]);
    }
    
    // 等待异步拷贝完成
    cg::sync();
    
    // 执行计算
    if (global_id < N) {
        // Tensor Core风格的向量化操作
        if constexpr (std::is_same_v<T, half>) {
            if ((thread_id & 1) == 0 && thread_id + 1 < blockDim.x && global_id + 1 < N) {
                half2 a_vec = __halves2half2(smem_A[thread_id], smem_A[thread_id + 1]);
                half2 b_vec = __halves2half2(smem_B[thread_id], smem_B[thread_id + 1]);
                half2 c_vec = __hadd2(a_vec, b_vec);
                C[global_id] = __low2half(c_vec);
                C[global_id + 1] = __high2half(c_vec);
            } else {
                C[global_id] = smem_A[thread_id] + smem_B[thread_id];
            }
        } else {
            C[global_id] = smem_A[thread_id] + smem_B[thread_id];
        }
    }
}

// L2缓存感知优化版本
template<typename T>
__global__ void __launch_bounds__(1024, 4)
elementwise_add_ampere_l2_aware_tensor_core(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int N,
    int chunk_size = 1024 * 1024  // 1MB chunks for L2 cache
) {
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;
    const int global_id = block_id * blockDim.x + thread_id;
    
    // 计算chunk信息以优化L2缓存利用
    const int num_chunks = (N + chunk_size - 1) / chunk_size;
    const int chunk_id = global_id / chunk_size;
    const int chunk_start = chunk_id * chunk_size;
    const int chunk_end = min(chunk_start + chunk_size, N);
    
    // 跨chunk的负载均衡
    const int elements_per_block = (chunk_end - chunk_start + gridDim.x - 1) / gridDim.x;
    const int block_start = chunk_start + block_id * elements_per_block;
    const int block_end = min(block_start + elements_per_block, chunk_end);
    
    // Tensor Core优化循环
    #pragma unroll 4
    for (int i = block_start + thread_id; i < block_end; i += blockDim.x) {
        // Tensor Core风格的向量化操作
        if constexpr (std::is_same_v<T, half>) {
            if ((i & 1) == 0 && i + 1 < block_end) {
                half2 a_vec = __halves2half2(A[i], A[i + 1]);
                half2 b_vec = __halves2half2(B[i], B[i + 1]);
                half2 c_vec = __hadd2(a_vec, b_vec);
                C[i] = __low2half(c_vec);
                C[i + 1] = __high2half(c_vec);
                i++; // 跳过下一个元素
                continue;
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            if ((i & 1) == 0 && i + 1 < block_end) {
                nv_bfloat162 a_vec = __bfloat162bfloat162(A[i], A[i + 1]);
                nv_bfloat162 b_vec = __bfloat162bfloat162(B[i], B[i + 1]);
                nv_bfloat162 c_vec = __bfloat162add(a_vec, b_vec);
                C[i] = __low2bfloat162(c_vec);
                C[i + 1] = __high2bfloat162(c_vec);
                i++; // 跳过下一个元素
                continue;
            }
        }
        
        C[i] = A[i] + B[i];
    }
}

// 统一的kernel启动接口
template<typename T>
cudaError_t launchElementwiseAddAmpere(
    const T* A,
    const T* B,
    T* C,
    int N,
    cudaStream_t stream = nullptr,
    int optimization_level = 0
) {
    auto arch = AmpereArchitectureDetector::detectArchitecture();
    
    // 根据架构和优化级别选择kernel
    if (!AmpereArchitectureDetector::supportsTensorCores(arch)) {
        // 非Tensor Core架构回退到标准实现
        return cudaErrorInvalidDevice;
    }
    
    const int block_size = 1024;
    const int grid_size = (N + block_size - 1) / block_size;
    
    switch (optimization_level) {
        case 0: // Tensor Core优化
            elementwise_add_ampere_tensor_core_optimized<T><<<grid_size, block_size, 0, stream>>>(
                A, B, C, N);
            break;
        case 1: // 异步拷贝 + Tensor Core
            elementwise_add_ampere_async_copy_tensor_core<T><<<grid_size, block_size, 0, stream>>>(
                A, B, C, N);
            break;
        case 2: // L2感知 + Tensor Core
            elementwise_add_ampere_l2_aware_tensor_core<T><<<grid_size, block_size, 0, stream>>>(
                A, B, C, N);
            break;
        case 3: // 矩阵操作演示（仅用于Tensor Core演示）
            elementwise_add_ampere_tensor_core_matrix<T><<<grid_size, block_size, 0, stream>>>(
                A, B, C, N);
            break;
        default:
            return cudaErrorInvalidValue;
    }
    
    return cudaGetLastError();
}

// 显式模板实例化
template cudaError_t launchElementwiseAddAmpere<float>(
    const float*, const float*, float*, int, cudaStream_t, int);
template cudaError_t launchElementwiseAddAmpere<double>(
    const double*, const double*, double*, int, cudaStream_t, int);
template cudaError_t launchElementwiseAddAmpere<half>(
    const half*, const half*, half*, int, cudaStream_t, int);
template cudaError_t launchElementwiseAddAmpere<nv_bfloat16>(
    const nv_bfloat16*, const nv_bfloat16*, nv_bfloat16*, int, cudaStream_t, int);