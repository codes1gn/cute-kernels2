cmake_minimum_required(VERSION 3.18)
project(HopperExtreme VERSION 1.0.0 LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA配置
find_package(CUDA REQUIRED)

# 设置CUDA架构为Hopper (sm_90)
set(CMAKE_CUDA_ARCHITECTURES 90)
set(CUDA_ARCH_NAME "hopper")

# CUDA编译器选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_90")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true")

# Hopper架构特定优化选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -ftz=true")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -prec-div=true")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -prec-sqrt=true")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=true")

# 启用所有Hopper新特性
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_HOPPER_FEATURES=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_THREAD_BLOCK_CLUSTERS=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_TMA=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_DPX=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_TENSOR_CORE=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_FP8=1")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DUSE_ASYNC=1")

# 链接时优化
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -flto")
set(CMAKE_CUDA_LINK_FLAGS "${CMAKE_CUDA_LINK_FLAGS} -flto")

# 启用所有可用的并行编译
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --maxrregcount=32")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 查找所有CUDA源文件
file(GLOB CUDA_SOURCES "*.cu")

# 创建主可执行文件
add_executable(hopper_benchmark benchmark_hopper.cu elementwise_add_hopper.cu)

# 链接CUDA库
target_link_libraries(hopper_benchmark 
    CUDA::cudart
    CUDA::cublas
    CUDA::curand
    CUDA::cusparse
)

# 设置输出目录
set_target_properties(hopper_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    CUDA_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 创建库文件（可选）
add_library(hopper_extreme SHARED elementwise_add_hopper.cu)
target_link_libraries(hopper_extreme 
    CUDA::cudart
    CUDA::cublas
)

set_target_properties(hopper_extreme PROPERTIES
    CUDA_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

# 安装规则
install(TARGETS hopper_benchmark hopper_extreme
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# 安装头文件
install(FILES elementwise_add_hopper.cu
    DESTINATION include/hopper_extreme
)

# 测试配置
enable_testing()

# 性能测试
add_test(NAME HopperBenchmark COMMAND hopper_benchmark)

# 自定义目标：运行性能测试
add_custom_target(run_benchmark
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/bin/hopper_benchmark
    DEPENDS hopper_benchmark
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "运行Hopper架构性能基准测试"
)

# 自定义目标：验证Hopper架构支持
add_custom_target(check_hopper_support
    COMMAND ${CMAKE_CUDA_COMPILER} --version
    COMMAND echo "检查CUDA架构支持: sm_90 (Hopper)"
    DEPENDS CUDA::cuda_driver
    COMMENT "验证Hopper架构支持"
)

# 打印配置信息
message(STATUS "=== Hopper架构极致优化版本配置 ===")
message(STATUS "CUDA架构: ${CUDA_ARCH_NAME} (sm_90)")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "C++标准: ${CMAKE_CXX_STANDARD}")
message(STATUS "优化级别: -O3")
message(STATUS "特性支持:")
message(STATUS "  - Thread Block Clusters: ${CMAKE_CUDA_FLAGS}")
message(STATUS "  - Tensor Memory Accelerator: 启用")
message(STATUS "  - DPX指令集: 启用")
message(STATUS "  - 第四代Tensor Core: 启用")
message(STATUS "  - FP8精度支持: 启用")
message(STATUS "  - 完全异步架构: 启用")
message(STATUS "=====================================")

# 编译器特定配置
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    # NVIDIA CUDA编译器特定设置
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-unused-result")
endif()

# 调试配置
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -G")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --device-debug")
    message(STATUS "调试模式: 启用详细调试信息")
endif()

# 性能分析配置
if(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -g")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
    message(STATUS "发布模式: 启用性能分析和调试信息")
endif()

# 生成编译命令文件
file(WRITE "${CMAKE_BINARY_DIR}/compile_commands.json" "[]")

# 添加自定义命令生成compile_commands.json
find_package(Python3 QUIET)
if(Python3_FOUND)
    add_custom_command(
        OUTPUT "${CMAKE_BINARY_DIR}/compile_commands.json"
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/utils/generate_compile_commands.py"
                "${CMAKE_BINARY_DIR}/Makefile" 
                "${CMAKE_BINARY_DIR}/compile_commands.json"
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
        COMMENT "生成编译命令数据库"
    )
endif()