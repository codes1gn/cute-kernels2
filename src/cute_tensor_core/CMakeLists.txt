cmake_minimum_required(VERSION 3.18)
project(CuteTensorCore VERSION 1.0.0 LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA设置
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA编译器设置
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -O0 -DDEBUG")

# GPU架构设置 (根据实际GPU调整)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_80")  # 支持Tensor Core的架构
# 可选: 添加更多架构支持
# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_75 -arch=sm_80 -arch=sm_86")

# 查找必要的库
find_package(CUDA REQUIRED)
find_package(OpenMP)

# 检查Cute框架
# 如果系统中有Cute框架，可以设置路径
# set(CUTE_DIR "/path/to/cute" CACHE PATH "Path to Cute framework")
# include_directories(${CUTE_DIR}/include)
# link_directories(${CUTE_DIR}/lib)

# 如果没有Cute框架，使用内置实现
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 编译选项优化
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    # 编译时优化
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -DNDEBUG")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -DNDEBUG")
    
    # Tensor Core特定优化
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -ftemplate-backtrace-limit=0")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -O3")
    
    # 启用并行编译
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda --expt-relaxed-constexpr")
endif()

# 调试选项
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -O0 -DDEBUG")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0 -DDEBUG")
endif()

# 头文件目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 库依赖
find_library(CUBLAS_LIBRARY cublas)
find_library(CUDART_LIBRARY cudart)
find_library(CUDA_LIBRARY cuda)

# 源文件列表
set(CUTE_TENSOR_CORE_SOURCES
    cute_tensor_core_mm.h
)

# 性能测试可执行文件
add_executable(cute_tensor_core_benchmark 
    cute_tensor_core_benchmark.cu
    ${CUTE_TENSOR_CORE_SOURCES}
)

target_link_libraries(cute_tensor_core_benchmark
    ${CUBLAS_LIBRARY}
    ${CUDART_LIBRARY}
    ${CUDA_LIBRARY}
)

# 示例可执行文件
add_executable(cute_tensor_core_examples
    cute_tensor_core_examples.cu
    ${CUTE_TENSOR_CORE_SOURCES}
)

target_link_libraries(cute_tensor_core_examples
    ${CUBLAS_LIBRARY}
    ${CUDART_LIBRARY}
    ${CUDA_LIBRARY}
)

# 设置优化级别
if(OpenMP_FOUND)
    target_link_libraries(cute_tensor_core_benchmark OpenMP::OpenMP_CXX)
    target_link_libraries(cute_tensor_core_examples OpenMP::OpenMP_CXX)
endif()

# 性能分析选项
option(ENABLE_NVPROF "Enable NVIDIA profiler support" OFF)
if(ENABLE_NVPROF)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_NVPROF)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_NVPROF)
endif()

# 内存检查选项
option(ENABLE_CUDA_MEMCHECK "Enable CUDA memory checking" OFF)
if(ENABLE_CUDA_MEMCHECK)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_CUDA_MEMCHECK)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_CUDA_MEMCHECK)
endif()

# Tensor Core优化选项
option(ENABLE_TENSOR_CORE "Enable Tensor Core optimizations" ON)
if(ENABLE_TENSOR_CORE)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_TENSOR_CORE)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_TENSOR_CORE)
endif()

# TMA优化选项
option(ENABLE_TMA "Enable TMA (Tensor Memory Accelerator) optimizations" ON)
if(ENABLE_TMA)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_TMA)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_TMA)
endif()

# 编译时精度选择
option(ENABLE_FP16 "Enable FP16 precision support" ON)
option(ENABLE_FP8 "Enable FP8 precision support" ON)
option(ENABLE_INT8 "Enable INT8 precision support" ON)

if(ENABLE_FP16)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_FP16)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_FP16)
endif()

if(ENABLE_FP8)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_FP8)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_FP8)
endif()

if(ENABLE_INT8)
    target_compile_definitions(cute_tensor_core_benchmark PRIVATE ENABLE_INT8)
    target_compile_definitions(cute_tensor_core_examples PRIVATE ENABLE_INT8)
endif()

# 输出目录设置
set_target_properties(cute_tensor_core_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

set_target_properties(cute_tensor_core_examples PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 安装规则
install(TARGETS cute_tensor_core_benchmark cute_tensor_core_examples
    RUNTIME DESTINATION bin
)

install(FILES cute_tensor_core_mm.h
    DESTINATION include
)

# 测试配置
enable_testing()

# 简单的正确性测试
add_test(NAME correctness_test 
    COMMAND cute_tensor_core_benchmark --test-correctness
)

# 性能基准测试
add_test(NAME performance_benchmark
    COMMAND cute_tensor_core_benchmark --test-performance
)

# 精度测试
add_test(NAME precision_test
    COMMAND cute_tensor_core_examples
)

# 设置测试超时
set_tests_properties(correctness_test PROPERTIES TIMEOUT 300)
set_tests_properties(performance_benchmark PROPERTIES TIMEOUT 600)
set_tests_properties(precision_test PROPERTIES TIMEOUT 300)

# 文档生成 (可选)
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/doxygen.conf.in)
    set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/doxygen.conf)
    
    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
    
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM
    )
endif()

# 打印配置信息
message(STATUS "=== Cute Tensor Core Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA version: ${CUDA_VERSION}")
message(STATUS "GPU architecture: sm_80")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Tensor Core support: ${ENABLE_TENSOR_CORE}")
message(STATUS "TMA support: ${ENABLE_TMA}")
message(STATUS "FP16 support: ${ENABLE_FP16}")
message(STATUS "FP8 support: ${ENABLE_FP8}")
message(STATUS "INT8 support: ${ENABLE_INT8}")
message(STATUS "OpenMP support: ${OpenMP_FOUND}")
message(STATUS "======================================")

# 自定义目标
add_custom_target(run_benchmark
    COMMAND cute_tensor_core_benchmark
    DEPENDS cute_tensor_core_benchmark
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

add_custom_target(run_examples
    COMMAND cute_tensor_core_examples
    DEPENDS cute_tensor_core_examples
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 清理目标
add_custom_target(clean_all
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/bin
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_BINARY_DIR}/docs
    COMMENT "Cleaning build artifacts"
)