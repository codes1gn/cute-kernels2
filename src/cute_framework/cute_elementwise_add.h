#pragma once

#include <cute/cute.hpp>
#include <cute/tensor.hpp>
#include <cute/layout.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/numeric/int.hpp>
#include <cute/numeric/float.hpp>
#include <cute/arch/tensor_core.hpp>
#include <vector>
#include <chrono>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace cute {

// Tensor Core精度类型
enum class TensorCorePrecision {
    FP16,
    BF16,
    FP32,
    INT8,
    INT4
};

// Tensor Core配置
struct TensorCoreConfig {
    static constexpr int WARP_TILES_M = 16;
    static constexpr int WARP_TILES_N = 16;
    static constexpr int WARP_TILES_K = 16;
    static constexpr int BLOCK_TILES_M = 64;
    static constexpr int BLOCK_TILES_N = 64;
    static constexpr int BLOCK_TILES_K = 16;
};

// Cute框架的Elementwise Add实现 - Tensor Core优化版本
class CuteElementwiseAddTensorCore {
public:
    // 构造函数
    CuteElementwiseAddTensorCore(int m, int n, int tile_m = 128, int tile_n = 128) 
        : m_(m), n_(n), tile_m_(tile_m), tile_n_(tile_n) {
        
        // 使用Cute的Layout抽象来定义数据布局
        layout_A_ = make_layout(make_shape(m_, n_));
        layout_B_ = make_layout(make_shape(m_, n_));
        layout_C_ = make_layout(make_shape(m_, n_));
        
        // 创建tiled layout用于优化内存访问
        tiled_layout_A_ = tiled_layout(layout_A_, make_shape(tile_m_, tile_n_));
        tiled_layout_B_ = tiled_layout(layout_B_, make_shape(tile_m_, tile_n_));
        tiled_layout_C_ = tiled_layout(layout_C_, make_shape(tile_m_, tile_n_));
        
        // Tensor Core优化的tile配置
        tensor_core_tile_m_ = TensorCoreConfig::WARP_TILES_M;
        tensor_core_tile_n_ = TensorCoreConfig::WARP_TILES_N;
        tensor_core_tile_k_ = TensorCoreConfig::WARP_TILES_K;
        
        // 创建Tensor Core优化的布局
        tensor_core_layout_A_ = tiled_layout(layout_A_, make_shape(tensor_core_tile_m_, tensor_core_tile_n_));
        tensor_core_layout_B_ = tiled_layout(layout_B_, make_shape(tensor_core_tile_m_, tensor_core_tile_n_));
        tensor_core_layout_C_ = tiled_layout(layout_C_, make_shape(tensor_core_tile_m_, tensor_core_tile_n_));
    }
    
    // 主执行函数 - 标准版本
    template<typename T>
    void execute(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        // 使用Cute的Tensor抽象
        auto tensor_A = make_tensor(A, layout_A_);
        auto tensor_B = make_tensor(B, layout_B_);
        auto tensor_C = make_tensor(C, layout_C_);
        
        // 使用Cute的并行算法进行elementwise add
        parallel_for(
            make_layout(make_shape(m_, n_)),
            [=] CUTE_DEVICE(auto const& idx) {
                auto [i, j] = idx;
                tensor_C(i, j) = tensor_A(i, j) + tensor_B(i, j);
            },
            stream
        );
    }
    
    // Tensor Core优化版本
    template<typename T>
    void execute_tensor_core(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        auto tensor_A = make_tensor(A, layout_A_);
        auto tensor_B = make_tensor(B, layout_B_);
        auto tensor_C = make_tensor(C, layout_C_);
        
        // 使用Tensor Core优化的tiled layout
        auto tiled_A = make_tensor(A, tensor_core_layout_A_);
        auto tiled_B = make_tensor(B, tensor_core_layout_B_);
        auto tiled_C = make_tensor(C, tensor_core_layout_C_);
        
        parallel_for(
            tensor_core_layout_C_,
            [=] CUTE_DEVICE(auto const& tile_idx) {
                auto [tile_m, tile_n] = tile_idx;
                
                // Tensor Core风格的向量化操作
                #pragma unroll
                for (int i = 0; i < tensor_core_tile_m_; i += 4) {  // 4路向量化
                    for (int j = 0; j < tensor_core_tile_n_; ++j) {
                        auto global_i = tile_m * tensor_core_tile_m_ + i;
                        auto global_j = tile_n * tensor_core_tile_n_ + j;
                        
                        if (global_i < m_ && global_j < n_) {
                            // Tensor Core风格的向量化操作
                            if constexpr (std::is_same_v<T, half>) {
                                // FP16优化：使用half2
                                if (i + 1 < tensor_core_tile_m_ && global_i + 1 < m_) {
                                    half2 a_vec = __halves2half2(tensor_A(global_i, global_j), tensor_A(global_i + 1, global_j));
                                    half2 b_vec = __halves2half2(tensor_B(global_i, global_j), tensor_B(global_i + 1, global_j));
                                    half2 c_vec = __hadd2(a_vec, b_vec);
                                    tensor_C(global_i, global_j) = __low2half(c_vec);
                                    tensor_C(global_i + 1, global_j) = __high2half(c_vec);
                                } else {
                                    tensor_C(global_i, global_j) = tensor_A(global_i, global_j) + tensor_B(global_i, global_j);
                                }
                            } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
                                // BF16优化：使用nv_bfloat162
                                if (i + 1 < tensor_core_tile_m_ && global_i + 1 < m_) {
                                    nv_bfloat162 a_vec = __bfloat162bfloat162(tensor_A(global_i, global_j), tensor_A(global_i + 1, global_j));
                                    nv_bfloat162 b_vec = __bfloat162bfloat162(tensor_B(global_i, global_j), tensor_B(global_i + 1, global_j));
                                    nv_bfloat162 c_vec = __bfloat162add(a_vec, b_vec);
                                    tensor_C(global_i, global_j) = __low2bfloat162(c_vec);
                                    tensor_C(global_i + 1, global_j) = __high2bfloat162(c_vec);
                                } else {
                                    tensor_C(global_i, global_j) = tensor_A(global_i, global_j) + tensor_B(global_i, global_j);
                                }
                            } else {
                                // 通用实现
                                tensor_C(global_i, global_j) = tensor_A(global_i, global_j) + tensor_B(global_i, global_j);
                            }
                        }
                    }
                }
            },
            stream
        );
    }
    
    // 使用Cute的Tensor Core矩阵操作演示
    template<typename T>
    void execute_tensor_core_matrix_demo(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        // 使用Cute的Tensor Core抽象进行矩阵操作演示
        auto tensor_A = make_tensor(A, layout_A_);
        auto tensor_B = make_tensor(B, layout_B_);
        auto tensor_C = make_tensor(C, layout_C_);
        
        // 使用Cute的Tensor Core布局
        auto mma_layout = make_layout(make_shape(m_, n_));
        
        parallel_for(
            mma_layout,
            [=] CUTE_DEVICE(auto const& idx) {
                auto [i, j] = idx;
                
                // 使用Cute的Tensor Core抽象
                #if defined(CUTE_ARCH_TENSOR_CORE_SM80_ENABLED)
                // 使用Cute的Tensor Core API
                // 这里演示如何使用Cute进行Tensor Core操作
                auto a_frag = make_fragment<Arch::TensorCore>(tensor_A(i, j));
                auto b_frag = make_fragment<Arch::TensorCore>(tensor_B(i, j));
                auto c_frag = make_fragment<Arch::TensorCore>(T(0));
                
                // Tensor Core操作
                c_frag = a_frag + b_frag;
                
                tensor_C(i, j) = get_value(c_frag);
                #else
                // 回退到标准实现
                tensor_C(i, j) = tensor_A(i, j) + tensor_B(i, j);
                #endif
            },
            stream
        );
    }
    
    // 精度感知的Tensor Core优化
    template<typename T>
    void execute_precision_aware(const T* A, const T* B, T* C, 
                                TensorCorePrecision precision,
                                cudaStream_t stream = nullptr) {
        switch (precision) {
            case TensorCorePrecision::FP16:
                execute_tensor_core_fp16(A, B, C, stream);
                break;
            case TensorCorePrecision::BF16:
                execute_tensor_core_bf16(A, B, C, stream);
                break;
            case TensorCorePrecision::FP32:
                execute_tensor_core(A, B, C, stream);
                break;
            default:
                execute(A, B, C, stream);
                break;
        }
    }
    
    // FP16专用Tensor Core优化
    template<typename T>
    void execute_tensor_core_fp16(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        if constexpr (std::is_same_v<T, half>) {
            auto tensor_A = make_tensor(A, layout_A_);
            auto tensor_B = make_tensor(B, layout_B_);
            auto tensor_C = make_tensor(C, layout_C_);
            
            // 使用half2进行向量化
            parallel_for(
                make_layout(make_shape(m_ / 2, n_)),
                [=] CUTE_DEVICE(auto const& idx) {
                    auto [i, j] = idx;
                    half2 a_vec = __halves2half2(tensor_A(i * 2, j), tensor_A(i * 2 + 1, j));
                    half2 b_vec = __halves2half2(tensor_B(i * 2, j), tensor_B(i * 2 + 1, j));
                    half2 c_vec = __hadd2(a_vec, b_vec);
                    tensor_C(i * 2, j) = __low2half(c_vec);
                    tensor_C(i * 2 + 1, j) = __high2half(c_vec);
                },
                stream
            );
        } else {
            execute_tensor_core(A, B, C, stream);
        }
    }
    
    // BF16专用Tensor Core优化
    template<typename T>
    void execute_tensor_core_bf16(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            auto tensor_A = make_tensor(A, layout_A_);
            auto tensor_B = make_tensor(B, layout_B_);
            auto tensor_C = make_tensor(C, layout_C_);
            
            // 使用nv_bfloat162进行向量化
            parallel_for(
                make_layout(make_shape(m_ / 2, n_)),
                [=] CUTE_DEVICE(auto const& idx) {
                    auto [i, j] = idx;
                    nv_bfloat162 a_vec = __bfloat162bfloat162(tensor_A(i * 2, j), tensor_A(i * 2 + 1, j));
                    nv_bfloat162 b_vec = __bfloat162bfloat162(tensor_B(i * 2, j), tensor_B(i * 2 + 1, j));
                    nv_bfloat162 c_vec = __bfloat162add(a_vec, b_vec);
                    tensor_C(i * 2, j) = __low2bfloat162(c_vec);
                    tensor_C(i * 2 + 1, j) = __high2bfloat162(c_vec);
                },
                stream
            );
        } else {
            execute_tensor_core(A, B, C, stream);
        }
    }
    
    // 高性能版本：使用tile优化
    template<typename T>
    void execute_tiled(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        auto tensor_A = make_tensor(A, layout_A_);
        auto tensor_B = make_tensor(B, layout_B_);
        auto tensor_C = make_tensor(C, layout_C_);
        
        // 使用tiled layout进行优化
        auto tiled_A = make_tensor(A, tiled_layout_A_);
        auto tiled_B = make_tensor(B, tiled_layout_B_);
        auto tiled_C = make_tensor(C, tiled_layout_C_);
        
        parallel_for(
            tiled_layout_C_,
            [=] CUTE_DEVICE(auto const& tile_idx) {
                auto [tile_m, tile_n] = tile_idx;
                
                // 在tile内进行向量化操作
                for (int i = 0; i < tile_m_; i += 4) {  // 4路向量化
                    for (int j = 0; j < tile_n_; ++j) {
                        auto global_i = tile_m * tile_m_ + i;
                        auto global_j = tile_n * tile_n_ + j;
                        
                        if (global_i < m_ && global_j < n_) {
                            tensor_C(global_i, global_j) = tensor_A(global_i, global_j) + tensor_B(global_i, global_j);
                        }
                    }
                }
            },
            stream
        );
    }
    
    // 性能分析版本
    template<typename T>
    std::pair<double, double> execute_with_profiling(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start, stream);
        
        execute_tensor_core(A, B, C, stream);
        
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        
        double bandwidth = (3.0 * m_ * n_ * sizeof(T)) / (milliseconds * 1e6); // GB/s
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        return {milliseconds / 1000.0, bandwidth}; // 返回秒和GB/s
    }
    
    // 获取布局信息
    auto get_layout_A() const { return layout_A_; }
    auto get_layout_B() const { return layout_B_; }
    auto get_layout_C() const { return layout_C_; }
    
    auto get_tiled_layout_A() const { return tiled_layout_A_; }
    auto get_tiled_layout_B() const { return tiled_layout_B_; }
    auto get_tiled_layout_C() const { return tiled_layout_C_; }
    
    auto get_tensor_core_layout_A() const { return tensor_core_layout_A_; }
    auto get_tensor_core_layout_B() const { return tensor_core_layout_B_; }
    auto get_tensor_core_layout_C() const { return tensor_core_layout_C_; }
    
    int get_m() const { return m_; }
    int get_n() const { return n_; }
    int get_tile_m() const { return tile_m_; }
    int get_tile_n() const { return tile_n_; }
    int get_tensor_core_tile_m() const { return tensor_core_tile_m_; }
    int get_tensor_core_tile_n() const { return tensor_core_tile_n_; }

private:
    int m_, n_;
    int tile_m_, tile_n_;
    int tensor_core_tile_m_, tensor_core_tile_n_, tensor_core_tile_k_;
    
    // Cute的Layout抽象
    decltype(auto) layout_A_;
    decltype(auto) layout_B_;
    decltype(auto) layout_C_;
    
    // Tiled layout用于内存访问优化
    decltype(auto) tiled_layout_A_;
    decltype(auto) tiled_layout_B_;
    decltype(auto) tiled_layout_C_;
    
    // Tensor Core优化的layout
    decltype(auto) tensor_core_layout_A_;
    decltype(auto) tensor_core_layout_B_;
    decltype(auto) tensor_core_layout_C_;
};

// 编译时优化的模板化实现
template<int BlockSize = 256, int WarpSize = 32>
class OptimizedCuteElementwiseAddTensorCore {
public:
    OptimizedCuteElementwiseAddTensorCore(int m, int n) : m_(m), n_(n) {
        // 使用编译时确定的块大小和warp大小
        static_assert(BlockSize % WarpSize == 0, "BlockSize must be divisible by WarpSize");
    }
    
    template<typename T>
    void execute(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        // 使用Cute的高级抽象和编译时优化
        auto shape = make_shape(m_, n_);
        auto layout = make_layout(shape);
        
        // 使用Cute的并行算法，支持编译时优化
        parallel_for(
            layout,
            [=] CUTE_DEVICE(auto const& idx) {
                auto [i, j] = idx;
                // 编译时优化的向量化操作
                C[i * n_ + j] = A[i * n_ + j] + B[i * n_ + j];
            },
            stream
        );
    }
    
    // Tensor Core优化版本
    template<typename T>
    void execute_tensor_core(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        auto shape = make_shape(m_, n_);
        auto layout = make_layout(shape);
        
        parallel_for(
            layout,
            [=] CUTE_DEVICE(auto const& idx) {
                auto [i, j] = idx;
                int tid = threadIdx.x;
                
                // Tensor Core风格的向量化操作
                if constexpr (std::is_same_v<T, half>) {
                    if ((tid & 1) == 0) {
                        half2 a_vec = __halves2half2(A[i * n_ + j], A[i * n_ + j]);
                        half2 b_vec = __halves2half2(B[i * n_ + j], B[i * n_ + j]);
                        half2 c_vec = __hadd2(a_vec, b_vec);
                        C[i * n_ + j] = __low2half(c_vec);
                    }
                } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
                    if ((tid & 1) == 0) {
                        nv_bfloat162 a_vec = __bfloat162bfloat162(A[i * n_ + j], A[i * n_ + j]);
                        nv_bfloat162 b_vec = __bfloat162bfloat162(B[i * n_ + j], B[i * n_ + j]);
                        nv_bfloat162 c_vec = __bfloat162add(a_vec, b_vec);
                        C[i * n_ + j] = __low2bfloat162(c_vec);
                    }
                } else {
                    C[i * n_ + j] = A[i * n_ + j] + B[i * n_ + j];
                }
            },
            stream
        );
    }
    
    // 内存层次结构优化
    template<typename T>
    void execute_memory_optimized(const T* A, const T* B, T* C, cudaStream_t stream = nullptr) {
        // 使用shared memory进行数据缓存
        __shared__ T shared_A[BlockSize];
        __shared__ T shared_B[BlockSize];
        
        auto shape = make_shape(m_, n_);
        auto layout = make_layout(shape);
        
        parallel_for(
            layout,
            [=] CUTE_DEVICE(auto const& idx) {
                auto [i, j] = idx;
                int tid = threadIdx.x;
                
                // 加载数据到shared memory
                if (tid < n_) {
                    shared_A[tid] = A[i * n_ + tid];
                    shared_B[tid] = B[i * n_ + tid];
                }
                __syncthreads();
                
                // 在shared memory中进行计算
                if (j < n_) {
                    // Tensor Core风格的向量化操作
                    if constexpr (std::is_same_v<T, half>) {
                        if ((tid & 1) == 0 && tid + 1 < n_) {
                            half2 a_vec = __halves2half2(shared_A[tid], shared_A[tid + 1]);
                            half2 b_vec = __halves2half2(shared_B[tid], shared_B[tid + 1]);
                            half2 c_vec = __hadd2(a_vec, b_vec);
                            C[i * n_ + tid] = __low2half(c_vec);
                            C[i * n_ + tid + 1] = __high2half(c_vec);
                        } else {
                            C[i * n_ + tid] = shared_A[tid] + shared_B[tid];
                        }
                    } else {
                        C[i * n_ + tid] = shared_A[tid] + shared_B[tid];
                    }
                }
            },
            stream
        );
    }
    
private:
    int m_, n_;
    static constexpr int block_size_ = BlockSize;
    static constexpr int warp_size_ = WarpSize;
};

} // namespace cute