#pragma once

#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/numeric/int.hpp>
#include <cute/numeric/float.hpp>
#include <cute/arch/tensor.hpp>
#include <cute/arch/copy.hpp>
#include <cute/arch/gemm.hpp>
#include <cute/layout.hpp>
#include <cute/pointer.hpp>
#include <cute/config.hpp>

namespace cute_tensor_core {

// 精度类型枚举
enum class Precision {
    FP16,
    FP8,
    INT8,
    FP32  // 用于累积
};

// 编译时精度选择模板
template<Precision P>
struct precision_traits {
    using accum_type = float;
    static constexpr int bytes_per_element = 2;
};

template<>
struct precision_traits<Precision::FP16> {
    using accum_type = float;
    static constexpr int bytes_per_element = 2;
};

template<>
struct precision_traits<Precision::FP8> {
    using accum_type = float;
    static constexpr int bytes_per_element = 1;
};

template<>
struct precision_traits<Precision::INT8> {
    using accum_type = float;
    static constexpr int bytes_per_element = 1;
};

// Tensor Core块大小配置
struct TensorCoreConfig {
    static constexpr int MMA_M = 16;  // MMA操作的M维度
    static constexpr int MMA_N = 16;  // MMA操作的N维度
    static constexpr int MMA_K = 16;  // MMA操作的K维度
    static constexpr int TILE_M = 128; // 全局tile的M维度
    static constexpr int TILE_N = 128; // 全局tile的N维度
    static constexpr int TILE_K = 64;  // 全局tile的K维度
};

// 编译时检查Tensor Core可用性
template<typename T>
struct has_tensor_core_support {
    static constexpr bool value = 
        std::is_same_v<T, cute::half_t> || 
        std::is_same_v<T, cute::float_e4m3_t> ||
        std::is_same_v<T, cute::int8_t>;
};

// TMA优化的内存访问器
template<typename T, cute::Layout SrcLayout, cute::Layout DstLayout>
struct TMAAcceleratedAccessor {
    using value_type = T;
    using src_layout_type = SrcLayout;
    using dst_layout_type = DstLayout;
    
    TMAAcceleratedAccessor(T* src, T* dst, SrcLayout src_layout, DstLayout dst_layout)
        : src_ptr_(src), dst_ptr_(dst), src_layout_(src_layout), dst_layout_(dst_layout) {}
    
    // TMA优化的异步拷贝
    template<typename Coord>
    CUTE_HOST_DEVICE void tma_copy_async(const Coord& src_coord, const Coord& dst_coord) {
        if constexpr (cute::has_tma_copy_v) {
            auto src_tensor = cute::make_tensor(src_ptr_, src_layout_);
            auto dst_tensor = cute::make_tensor(dst_ptr_, dst_layout_);
            cute::copy_async(cute::slice(src_tensor, src_coord), cute::slice(dst_tensor, dst_coord));
        }
    }
    
    // 编译时优化的精度转换
    template<typename SrcT, typename DstT>
    CUTE_HOST_DEVICE void convert_and_copy(const SrcT* src, DstT* dst, int size) {
        if constexpr (std::is_same_v<SrcT, DstT>) {
            cute::copy(src, src + size, dst);
        } else if constexpr (std::is_same_v<SrcT, cute::half_t> && std::is_same_v<DstT, float>) {
            // FP16到FP32转换
            for (int i = 0; i < size; ++i) {
                dst[i] = static_cast<float>(src[i]);
            }
        } else if constexpr (std::is_same_v<SrcT, float> && std::is_same_v<DstT, cute::half_t>) {
            // FP32到FP16转换
            for (int i = 0; i < size; ++i) {
                dst[i] = static_cast<cute::half_t>(src[i]);
            }
        }
    }
    
private:
    T* src_ptr_;
    T* dst_ptr_;
    SrcLayout src_layout_;
    DstLayout dst_layout_;
};

// 主要的Tensor Core矩阵乘法类
template<Precision P = Precision::FP16>
class TensorCoreGemm {
public:
    using accum_type = typename precision_traits<P>::accum_type;
    static constexpr int MMA_M = TensorCoreConfig::MMA_M;
    static constexpr int MMA_N = TensorCoreConfig::MMA_N;
    static constexpr int MMA_K = TensorCoreConfig::MMA_K;
    
    TensorCoreGemm() = default;
    
    // 编译时优化的矩阵乘法实现
    template<typename LayoutA, typename LayoutB, typename LayoutC>
    CUTE_DEVICE void operator()(
        const cute::Tensor<LayoutA>& A,
        const cute::Tensor<LayoutB>& B,
        cute::Tensor<LayoutC>& C,
        accum_type alpha = accum_type(1),
        accum_type beta = accum_type(0)) const
    {
        static_assert(cute::is_tile_layout_v<LayoutA>, "A must be tile layout");
        static_assert(cute::is_tile_layout_v<LayoutB>, "B must be tile layout");
        static_assert(cute::is_tile_layout_v<LayoutC>, "C must be tile layout");
        
        // 检查Tensor Core支持
        static_assert(has_tensor_core_support<typename LayoutA::value_type>::value,
                     "LayoutA value type not supported by Tensor Core");
        static_assert(has_tensor_core_support<typename LayoutB::value_type>::value,
                     "LayoutB value type not supported by Tensor Core");
        
        // 使用Cute的Tensor Core GEMM实现
        if constexpr (std::is_same_v<accum_type, float>) {
            cute::gemm(A, B, C, alpha, beta);
        }
    }
    
    // TMA优化的矩阵乘法实现
    template<typename LayoutA, typename LayoutB, typename LayoutC>
    CUTE_DEVICE void operator()(
        const TMAAcceleratedAccessor<typename LayoutA::value_type, LayoutA, LayoutA>& A,
        const TMAAcceleratedAccessor<typename LayoutB::value_type, LayoutB, LayoutB>& B,
        cute::Tensor<LayoutC>& C,
        accum_type alpha = accum_type(1),
        accum_type beta = accum_type(0)) const
    {
        // 使用TMA加速的内存访问
        static_assert(cute::has_tma_copy_v, "TMA not supported on this architecture");
        
        // 分块处理以利用TMA
        auto blocks = cute::block_divide(
            cute::make_shape(cute::size<0>(A.src_layout_), cute::size<1>(A.src_layout_)),
            cute::make_shape(TensorCoreConfig::TILE_M, TensorCoreConfig::TILE_K)
        );
        
        cute::parallel_for_each(blocks, [&](auto block_coord) {
            auto block_A = cute::slice(A.src_tensor_, block_coord);
            auto block_B = cute::slice(B.src_tensor_, block_coord);
            auto block_C = cute::slice(C, block_coord);
            
            // 异步TMA拷贝
            A.tma_copy_async(block_A.coord(), block_A.coord());
            B.tma_copy_async(block_B.coord(), block_B.coord());
            
            // 执行Tensor Core GEMM
            this->operator()(block_A, block_B, block_C, alpha, beta);
        });
    }
};

// 编译时精度选择和调度
template<Precision P>
struct TensorCoreScheduler {
    static constexpr auto mma_shape = cute::Int<MMA_M>{} * cute::Int<MMA_N>{} * cute::Int<MMA_K>{};
    
    // 自动选择最优的tile大小
    template<typename ProblemShape>
    static constexpr auto select_tile_size(const ProblemShape& shape) {
        auto m = cute::get<0>(shape);
        auto n = cute::get<1>(shape);
        auto k = cute::get<2>(shape);
        
        // 编译时优化选择
        if constexpr (m >= 128 && n >= 128) {
            return cute::make_shape(
                cute::Int<TensorCoreConfig::TILE_M>{},
                cute::Int<TensorCoreConfig::TILE_N>{},
                cute::Int<TensorCoreConfig::TILE_K>{}
            );
        } else {
            return cute::make_shape(
                cute::Int<64>{},
                cute::Int<64>{},
                cute::Int<32>{}
            );
        }
    }
    
    // 自动生成最优的线程块布局
    template<typename TileShape>
    static constexpr auto select_thread_layout(const TileShape& tile_shape) {
        return cute::make_layout(
            cute::make_shape(
                cute::Int<128>{},  // 128 threads per block
                cute::Int<1>{}
            ),
            cute::make_layout(
                cute::Int<32>{},   // 32 warps
                cute::Int<4>{}     // 4 threads per warp
            )
        );
    }
};

// 高层次的矩阵乘法接口
template<Precision P = Precision::FP16>
class Gemm {
public:
    using gemm_engine = TensorCoreGemm<P>;
    
    // 主要的矩阵乘法接口
    template<typename TA, typename TB, typename TC>
    static void run(
        TA* A, int m, int k,
        TB* B, int n,
        TC* C,
        accum_type alpha = accum_type(1),
        accum_type beta = accum_type(0))
    {
        // 创建布局
        auto layout_A = cute::make_layout(cute::make_shape(m, k));
        auto layout_B = cute::make_layout(cute::make_shape(k, n));
        auto layout_C = cute::make_layout(cute::make_shape(m, n));
        
        // 创建张量
        auto tensor_A = cute::make_tensor(A, layout_A);
        auto tensor_B = cute::make_tensor(B, layout_B);
        auto tensor_C = cute::make_tensor(C, layout_C);
        
        // 执行矩阵乘法
        gemm_engine{}(tensor_A, tensor_B, tensor_C, alpha, beta);
    }
    
    // TMA优化的矩阵乘法接口
    template<typename TA, typename TB, typename TC>
    static void run_tma(
        TA* A, int m, int k,
        TB* B, int n,
        TC* C,
        accum_type alpha = accum_type(1),
        accum_type beta = accum_type(0))
    {
        // 创建TMA加速的访问器
        auto layout_A = cute::make_layout(cute::make_shape(m, k));
        auto layout_B = cute::make_layout(cute::make_shape(k, n));
        
        TMAAcceleratedAccessor<TA, decltype(layout_A), decltype(layout_A)> accessor_A(A, A, layout_A, layout_A);
        TMAAcceleratedAccessor<TB, decltype(layout_B), decltype(layout_B)> accessor_B(B, B, layout_B, layout_B);
        
        auto layout_C = cute::make_layout(cute::make_shape(m, n));
        auto tensor_C = cute::make_tensor(C, layout_C);
        
        // 执行TMA优化的矩阵乘法
        gemm_engine{}(accessor_A, accessor_B, tensor_C, alpha, beta);
    }
};

// 编译时精度选择助手
template<Precision P, typename... Args>
auto make_gemm(Args&&... args) {
    return Gemm<P>::run(std::forward<Args>(args)...);
}

template<Precision P, typename... Args>
auto make_gemm_tma(Args&&... args) {
    return Gemm<P>::run_tma(std::forward<Args>(args)...);
}

// 性能分析工具
struct PerformanceProfiler {
    // 编译时计算理论性能
    template<Precision P, int M, int N, int K>
    static constexpr double theoretical_tflops() {
        using traits = precision_traits<P>;
        constexpr int operations = 2 * M * N * K;  // 乘加操作
        constexpr double clock_rate = 1.5e9;  // 假设1.5GHz
        constexpr int tensor_cores = 4;  // 假设4个Tensor Core
        
        return (operations * clock_rate * tensor_cores) / 1e12;
    }
    
    // 编译时内存带宽计算
    template<Precision P, int M, int N, int K>
    static constexpr double theoretical_bandwidth_gbps() {
        using traits = precision_traits<P>;
        constexpr int bytes_read = M * K + K * N;
        constexpr int bytes_write = M * N;
        constexpr double total_bytes = bytes_read + bytes_write;
        
        constexpr double memory_bandwidth = 1000.0;  // 假设1000 GB/s
        
        return memory_bandwidth;
    }
};

} // namespace cute_tensor_core