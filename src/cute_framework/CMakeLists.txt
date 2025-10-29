cmake_minimum_required(VERSION 3.18)
project(CuteFrameworkElementwiseAdd LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 启用CUDA
enable_language(CUDA)

# CUDA设置
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA编译器设置
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17 --extended-lambda --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --maxrregcount=32 --ptxas-options=-v")
set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g --device-debug")

# 查找Cute框架（如果系统中已安装）
find_library(CUTE_LIBRARY cute)
if(CUTE_LIBRARY)
    message(STATUS "Found Cute library: ${CUTE_LIBRARY}")
    set(CUTE_INCLUDE_DIRS ${CUTE_LIBRARY})
else()
    message(STATUS "Cute library not found, using header-only implementation")
    # 如果没有找到Cute库，我们使用简化的实现
    set(CUTE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CUTE_INCLUDE_DIRS})

# 查找CUDA库
find_package(CUDA REQUIRED)

# 设置CUDA库
set(CUDA_LIBS
    ${CUDA_LIBRARIES}
    ${CUDA_CUDA_LIBRARY}
    ${CUDA_CUDART_LIBRARY}
)

# 如果有cuBLAS，添加支持
find_library(CUBLAS_LIBRARY cublas)
if(CUBLAS_LIBRARY)
    list(APPEND CUDA_LIBS ${CUBLAS_LIBRARY})
    message(STATUS "Found cuBLAS library: ${CUBLAS_LIBRARY}")
endif()

# 查找cuDNN（可选）
find_library(CUDNN_LIBRARY cudnn)
if(CUDNN_LIBRARY)
    list(APPEND CUDA_LIBS ${CUDNN_LIBRARY})
    message(STATUS "Found cuDNN library: ${CUDNN_LIBRARY}")
endif()

# 创建可执行文件
add_executable(cute_elementwise_add
    cute_elementwise_add.cu
)

# 设置可执行文件链接库
target_link_libraries(cute_elementwise_add ${CUDA_LIBS})

# 设置可执行文件属性
set_target_properties(cute_elementwise_add PROPERTIES
    CUDA_STANDARD 17
    CXX_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD_REQUIRED ON
)

# 创建性能测试可执行文件
add_executable(performance_benchmark
    performance_benchmark.cu
)

# 设置性能测试可执行文件链接库
target_link_libraries(performance_benchmark ${CUDA_LIBS})

# 设置性能测试可执行文件属性
set_target_properties(performance_benchmark PROPERTIES
    CUDA_STANDARD 17
    CXX_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD_REQUIRED ON
)

# 创建库（如果需要）
add_library(cute_elementwise_add_lib
    cute_elementwise_add.cu
)

# 设置库属性
set_target_properties(cute_elementwise_add_lib PROPERTIES
    CUDA_STANDARD 17
    CXX_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# 设置库的链接库
target_link_libraries(cute_elementwise_add_lib ${CUDA_LIBS})

# 创建测试
enable_testing()

# 添加基本测试
add_test(NAME CuteBasicTest COMMAND cute_elementwise_add)
add_test(NAME PerformanceTest COMMAND performance_benchmark)

# 设置测试属性
set_tests_properties(CuteBasicTest PROPERTIES
    PASS_REGULAR_EXPRESSION "测试完成"
    TIMEOUT 300
)

set_tests_properties(PerformanceTest PROPERTIES
    PASS_REGULAR_EXPRESSION "性能对比测试完成"
    TIMEOUT 600
)

# 安装目标
install(TARGETS cute_elementwise_add performance_benchmark
    RUNTIME DESTINATION bin
)

install(TARGETS cute_elementwise_add_lib
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# 安装头文件
install(FILES cute_elementwise_add.h
    DESTINATION include
)

# 创建编译脚本
file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/compile.sh" "#!/bin/bash
echo \"编译Cute框架Elementwise Add实现...\"

# 清理之前的构建
rm -rf build
mkdir build
cd build

# 配置CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译
make -j$(nproc)

echo \"编译完成！\"
echo \"可执行文件位置:\"
echo \"  - cute_elementwise_add: build/cute_elementwise_add\"
echo \"  - performance_benchmark: build/performance_benchmark\"
")

# 创建运行脚本
file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/run_benchmark.sh" "#!/bin/bash
echo \"运行Cute框架性能测试...\"

# 检查可执行文件是否存在
if [ ! -f \"./cute_elementwise_add\" ]; then
    echo \"错误: cute_elementwise_add 可执行文件不存在\"
    echo \"请先运行 ./compile.sh 编译代码\"
    exit 1
fi

if [ ! -f \"./performance_benchmark\" ]; then
    echo \"错误: performance_benchmark 可执行文件不存在\"
    echo \"请先运行 ./compile.sh 编译代码\"
    exit 1
fi

echo \"运行基本测试...\"
./cute_elementwise_add

echo -e \"\\n运行性能对比测试...\"
./performance_benchmark

echo -e \"\\n测试完成！\"
")

# 使脚本可执行
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_property(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} APPEND PROPERTY
    ADDITIONAL_MAKE_CLEAN_FILES "compile.sh;run_benchmark.sh"
)

# 打印配置信息
message(STATUS "================================================")
message(STATUS "Cute框架Elementwise Add项目配置完成")
message(STATUS "================================================")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA库: ${CUDA_LIBRARIES}")
message(STATUS "C++标准: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA标准: ${CMAKE_CUDA_STANDARD}")
message(STATUS "编译类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "================================================")

# 检查GPU设备信息
execute_process(
    COMMAND ${CUDA_NVCC_EXECUTABLE} "--version"
    OUTPUT_VARIABLE CUDA_VERSION_INFO
    ERROR_VARIABLE CUDA_VERSION_ERROR
)

if(CUDA_VERSION_INFO)
    message(STATUS "NVCC版本信息:")
    string(REPLACE "\n" "\n  " CUDA_VERSION_INFO_FORMATTED ${CUDA_VERSION_INFO})
    message(STATUS "  ${CUDA_VERSION_INFO_FORMATTED}")
endif()

# 添加自定义目标
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS cute_elementwise_add performance_benchmark
    COMMENT "运行所有测试"
)

add_custom_target(clean_all
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "清理所有构建文件"
)

# 打印帮助信息
message(STATUS "")
message(STATUS "可用目标:")
message(STATUS "  make cute_elementwise_add    - 编译基本测试")
message(STATUS "  make performance_benchmark   - 编译性能测试")
message(STATUS "  make run_tests              - 运行所有测试")
message(STATUS "  make clean_all              - 清理构建文件")
message(STATUS "")
message(STATUS "手动运行:")
message(STATUS "  ./compile.sh                - 编译项目")
message(STATUS "  ./run_benchmark.sh          - 运行性能测试")
message(STATUS "")