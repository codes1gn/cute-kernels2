cmake_minimum_required(VERSION 3.18)
project(ElementwiseAddCUDA LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# 获取CUDA版本
set(CUDA_VERSION ${CUDA_VERSION_STRING})

# 设置CUDA编译器标志
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 优化标志
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -arch=sm_70 -use_fast_math")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# 查找CUDA运行时库
find_library(CUDA_RUNTIME_LIBRARY cuda)
if(NOT CUDA_RUNTIME_LIBRARY)
    message(FATAL_ERROR "CUDA runtime library not found")
endif()

# 源文件
set(SOURCES
    elementwise_add.cu
    test_performance.cu
)

# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# 创建可执行文件
cuda_add_executable(test_performance ${SOURCES})

# 链接库
target_link_libraries(test_performance 
    ${CUDA_RUNTIME_LIBRARY}
    cudadevrt
    cudart
)

# 打印配置信息
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA编译器: ${CUDA_NVCC_EXECUTABLE}")
message(STATUS "CUDA标志: ${CMAKE_CUDA_FLAGS}")

# 启用细粒度构建
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# 打印目标信息
get_target_property(TEST_PERF_COMPILE_OPTIONS test_performance CUDA_OPTIONS)
message(STATUS "编译选项: ${TEST_PERF_COMPILE_OPTIONS}")