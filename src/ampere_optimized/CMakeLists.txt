cmake_minimum_required(VERSION 3.18)
project(AmpereElementwiseAdd LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA设置
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# CUDA编译器设置
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -std=c++17 --extended-lambda --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --use_fast_math")
set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g -DDEBUG --use_fast_math")

# 针对Ampere架构的特定优化
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    # 检测GPU架构
    execute_process(
        COMMAND ${CUDA_NVCC_EXECUTABLE} "--version"
        OUTPUT_VARIABLE CUDA_VERSION_OUTPUT
        RESULT_VARIABLE CUDA_VERSION_RESULT
    )
    
    if(CUDA_VERSION_RESULT EQUAL 0)
        string(REGEX MATCH "release ([0-9]+\\.[0-9]+)" CUDA_VERSION_MATCH ${CUDA_VERSION_OUTPUT})
        if(CUDA_VERSION_MATCH)
            set(CUDA_VERSION ${CMAKE_MATCH_1})
            message(STATUS "CUDA版本: ${CUDA_VERSION}")
        endif()
    endif()
    
    # 添加架构特定的编译选项
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_80")  # Ampere架构
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_80,code=sm_80")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_86,code=sm_86")  # RTX 30系列
endif()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 查找CUB库
find_library(CUB_LIBRARY cub)
if(CUB_LIBRARY)
    message(STATUS "找到CUB库: ${CUB_LIBRARY}")
    set(CUB_LIBRARIES ${CUB_LIBRARY})
else()
    message(WARNING "未找到CUB库，将使用CUDA内置版本")
    # CUB已经包含在CUDA SDK中
    set(CUB_LIBRARIES "")
endif()

# 查找cooperative groups支持
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lcudadevrt")

# 创建可执行文件
add_executable(elementwise_add_benchmark
    benchmark.cu
    elementwise_add_ampere.cu
)

# 链接库
target_link_libraries(elementwise_add_benchmark
    ${CUB_LIBRARIES}
    cudart
    cuda
)

# 设置链接属性
set_target_properties(elementwise_add_benchmark PROPERTIES
    CUDA_RESOURCES_FILE ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_add_ampere.cu
)

# 添加编译配置
add_executable(elementwise_add_optimized
    elementwise_add_ampere.cu
)

target_link_libraries(elementwise_add_optimized
    ${CUB_LIBRARIES}
    cudart
    cuda
)

# 创建测试可执行文件（用于单元测试）
add_executable(test_elementwise_add
    test_elementwise_add.cu
    elementwise_add_ampere.cu
)

target_link_libraries(test_elementwise_add
    ${CUB_LIBRARIES}
    cudart
    cuda
)

# 安装目标
install(TARGETS elementwise_add_benchmark elementwise_add_optimized test_elementwise_add
    RUNTIME DESTINATION bin
)

# 安装头文件
install(FILES arch_detector.h
    DESTINATION include
)

# 创建文档目录
add_custom_target(docs
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/docs
)

# 性能测试脚本
add_custom_target(run_benchmark
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/elementwise_add_benchmark
    DEPENDS elementwise_add_benchmark
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

# 创建性能对比脚本
add_custom_target(performance_comparison
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/elementwise_add_benchmark 10
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/elementwise_add_benchmark 50
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/elementwise_add_benchmark 100
    DEPENDS elementwise_add_benchmark
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

# 添加自定义命令来生成优化报告
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/optimization_report.txt
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/elementwise_add_benchmark > optimization_report.txt
    DEPENDS elementwise_add_benchmark
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "生成优化报告"
)

add_custom_target(generate_report
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/optimization_report.txt
)

# 调试信息
message(STATUS "=== Ampere架构优化项目配置 ===")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA编译器: ${CUDA_NVCC_EXECUTABLE}")
message(STATUS "CUDA库路径: ${CUDA_TOOLKIT_ROOT_DIR}")
message(STATUS "CUB库: ${CUB_LIBRARIES}")
message(STATUS "CUDA标志: ${CMAKE_CUDA_FLAGS}")
message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")

# 检查必要的CUDA功能
if(CUDA_VERSION VERSION_LESS "11.0")
    message(WARNING "建议使用CUDA 11.0或更高版本以获得最佳Ampere支持")
endif()

# 检查GPU架构支持
execute_process(
    COMMAND ${CUDA_NVCC_EXECUTABLE} -V
    OUTPUT_VARIABLE NVCC_VERSION
)

if(NVCC_VERSION MATCHES "release 11\\.[0-9]")
    message(STATUS "检测到CUDA 11.x，支持完整的Ampere功能")
elseif(NVCC_VERSION MATCHES "release 12\\.[0-9]")
    message(STATUS "检测到CUDA 12.x，支持最新的Ampere和Ada功能")
else()
    message(WARNING "检测到较旧的CUDA版本，某些Ampere功能可能不可用")
endif()

# 打印构建信息
message(STATUS "=== 构建信息 ===")
message(STATUS "项目根目录: ${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS "构建目录: ${CMAKE_CURRENT_BINARY_DIR}")
message(STATUS "可执行文件将位于: ${CMAKE_CURRENT_BINARY_DIR}/bin")
