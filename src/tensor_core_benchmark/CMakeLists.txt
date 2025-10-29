# Tensor Core基准测试套件CMakeLists.txt
cmake_minimum_required(VERSION 3.18)
project(TensorCoreBenchmark LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA设置
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# CUDA版本检查
if(CUDA_VERSION_MAJOR LESS 11)
    message(FATAL_ERROR "需要CUDA 11.0或更高版本")
endif()

# 查找必要的库
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# 项目配置
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -O0 -g -DDEBUG")

# GPU架构设置
# 自动检测可用架构
execute_process(
    COMMAND ${CUDA_NVCC_EXECUTABLE} --version
    OUTPUT_VARIABLE CUDA_NVCC_VERSION_OUTPUT
    ERROR_VARIABLE CUDA_NVCC_VERSION_ERROR
)

# 根据CUDA版本设置默认架构
if(CUDA_VERSION VERSION_GREATER "11.0")
    # CUDA 11.0+ 支持现代架构
    set(DEFAULT_CUDA_ARCH "7.5;8.0;8.6;8.9;9.0")
else()
    # 较早版本
    set(DEFAULT_CUDA_ARCH "6.0;6.1;7.0;7.5")
endif()

# 允许用户指定架构
if(NOT DEFINED CUDA_ARCH)
    set(CUDA_ARCH ${DEFAULT_CUDA_ARCH})
endif()

message(STATUS "CUDA架构: ${CUDA_ARCH}")

# 为每个架构设置编译标志
foreach(arch ${CUDA_ARCH})
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_${arch}")
endforeach()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 源文件
set(BENCHMARK_SOURCES
    comprehensive_tensor_core_benchmark.cu
    benchmark_report_generator.cu
    integration_test_suite.cu
)

# 性能分析器头文件
set(ANALYZER_HEADERS
    performance_analyzer.h
)

# 创建主基准测试可执行文件
add_executable(tensor_core_benchmark ${BENCHMARK_SOURCES} ${ANALYZER_HEADERS})

# 链接库
target_link_libraries(tensor_core_benchmark
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
    OpenMP::OpenMP_CXX
    Threads::Threads
)

# 设置编译属性
set_target_properties(tensor_core_benchmark PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

# 编译优化设置
target_compile_options(tensor_core_benchmark PRIVATE
    $<$<CONFIG:Release>:-O3 -DNDEBUG -march=native>
    $<$<CONFIG:Debug>:-O0 -g -DDEBUG>
)

target_compile_options(tensor_core_benchmark PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -DNDEBUG>
)

# 创建集成测试可执行文件
add_executable(integration_test_suite integration_test_suite.cu ${ANALYZER_HEADERS})

target_link_libraries(integration_test_suite
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
    OpenMP::OpenMP_CXX
    Threads::Threads
)

set_target_properties(integration_test_suite PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

# 创建报告生成器可执行文件
add_executable(report_generator benchmark_report_generator.cu ${ANALYZER_HEADERS})

target_link_libraries(report_generator
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
    OpenMP::OpenMP_CXX
    Threads::Threads
)

set_target_properties(report_generator PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

# 创建库
add_library(tensor_core_analyzer STATIC ${ANALYZER_HEADERS})

# 设置库属性
set_target_properties(tensor_core_analyzer PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

# 安装规则
install(TARGETS tensor_core_benchmark integration_test_suite report_generator
    RUNTIME DESTINATION bin
)

install(TARGETS tensor_core_analyzer
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES ${ANALYZER_HEADERS}
    DESTINATION include
)

# 创建文档目录
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/docs)

# 创建测试脚本
set(TEST_SCRIPT_CONTENT "#!/bin/bash
# Tensor Core基准测试运行脚本

echo \"=== Tensor Core基准测试套件 ===\"

# 检查CUDA可用性
if ! command -v nvcc &> /dev/null; then
    echo \"错误: 未找到nvcc编译器\"
    exit 1
fi

# 检查GPU
if ! nvidia-smi &> /dev/null; then
    echo \"警告: 未检测到NVIDIA GPU\"
fi

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0

# 创建输出目录
mkdir -p reports
mkdir -p logs

echo \"开始运行基准测试...\"
./tensor_core_benchmark

if [ $? -eq 0 ]; then
    echo \"基准测试完成\"
else
    echo \"基准测试失败\"
    exit 1
fi

echo \"开始运行集成测试...\"
./integration_test_suite

if [ $? -eq 0 ]; then
    echo \"集成测试完成\"
else
    echo \"集成测试失败\"
    exit 1
fi

echo \"所有测试完成！\"
echo \"查看报告: ls -la reports/\"
")

file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/run_benchmark.sh "${TEST_SCRIPT_CONTENT}")
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/run_benchmark.sh
    DESTINATION bin
)

# 创建清理脚本
set(CLEANUP_SCRIPT_CONTENT "#!/bin/bash
# 清理脚本

echo \"清理Tensor Core基准测试文件...\"

# 清理构建文件
rm -rf build/
rm -rf reports/
rm -rf logs/
rm -f *.o
rm -f *.cu.o
rm -f *.a
rm -f *.so
rm -f *.exe

# 清理临时文件
rm -f *.tmp
rm -f *.log
rm -f *.csv
rm -f *.json
rm -f *.html

echo \"清理完成\"
")

file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cleanup.sh "${CLEANUP_SCRIPT_CONTENT}")
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/cleanup.sh
    DESTINATION bin
)

# 设置测试
enable_testing()

# 添加自定义测试
add_test(NAME BasicBenchmark COMMAND tensor_core_benchmark)
add_test(NAME IntegrationTests COMMAND integration_test_suite)

# 性能测试（仅在Release模式下）
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_test(NAME PerformanceBenchmark COMMAND tensor_core_benchmark --performance-mode)
endif()

# 条件测试
add_test(NAME GPUAvailabilityTest COMMAND bash -c "nvidia-smi > /dev/null 2>&1 && echo 'GPU Available' || exit 1")
set_tests_properties(GPUAvailabilityTest PROPERTIES SKIP_RETURN_CODE 1)

# 设置测试属性
set_tests_properties(BasicBenchmark PROPERTIES TIMEOUT 300)
set_tests_properties(IntegrationTests PROPERTIES TIMEOUT 600)
set_tests_properties(PerformanceBenchmark PROPERTIES TIMEOUT 1800)

# 导出配置
set(CPACK_PACKAGE_NAME "tensor-core-benchmark")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Tensor Core性能基准测试套件")
set(CPACK_PACKAGE_VENDOR "Tensor Core Benchmark Team")
set(CPACK_GENERATOR "TGZ;ZIP")

# 包含安装文件
set(CPACK_PACKAGE_CONTACT "support@tensorcore-benchmark.com")
set(CPACK_RESOURCE_FILE_LICENSE ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE)
set(CPACK_RESOURCE_FILE_README ${CMAKE_CURRENT_SOURCE_DIR}/README.md)

include(CPack)

# 打印配置信息
message(STATUS "=== Tensor Core基准测试套件配置 ===")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA架构: ${CUDA_ARCH}")
message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++标准: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA标准: ${CMAKE_CUDA_STANDARD}")
message(STATUS "编译器: ${CMAKE_CXX_COMPILER}")
message(STATUS "CUDA编译器: ${CUDA_NVCC_EXECUTABLE}")

# 验证依赖
message(STATUS "=== 依赖检查 ===")
find_package_handle_standard_args(CUDA REQUIRED_VARS CUDA_VERSION)
find_package_handle_standard_args(OpenMP REQUIRED_VARS OpenMP_CXX_FOUND)

# 创建配置文件
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/config.h.in 
               ${CMAKE_CURRENT_BINARY_DIR}/config.h)

# 添加自定义目标
add_custom_target(format
    COMMAND clang-format -style=file -i *.cu *.h
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "格式化代码"
)

add_custom_target(doc
    COMMAND doxygen ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "生成文档"
)

# 性能分析选项
option(ENABLE_PROFILING "启用性能分析" OFF)
if(ENABLE_PROFILING)
    target_compile_definitions(tensor_core_benchmark PRIVATE ENABLE_PROFILING)
    target_link_libraries(tensor_core_benchmark ${CUDA_CUPTI_LIBRARIES})
endif()

# 调试选项
option(ENABLE_DEBUG_SYMBOLS "启用调试符号" OFF)
if(ENABLE_DEBUG_SYMBOLS)
    target_compile_options(tensor_core_benchmark PRIVATE -g -G)
endif()

# 内存检查选项
option(ENABLE_MEMORY_CHECK "启用内存检查" OFF)
if(ENABLE_MEMORY_CHECK)
    find_package(CUDA REQUIRED)
    target_compile_definitions(tensor_core_benchmark PRIVATE ENABLE_MEMORY_CHECK)
    target_link_libraries(tensor_core_benchmark ${CUDA_CUDART_LIBRARY})
endif()

# 并行编译
if(ENABLE_PARALLEL_BUILD)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --parallel")
endif()

# 输出构建信息
message(STATUS "=== 构建信息 ===")
message(STATUS "构建目录: ${CMAKE_BINARY_DIR}")
message(STATUS "源目录: ${CMAKE_SOURCE_DIR}")
message(STATUS "安装前缀: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "可执行文件: tensor_core_benchmark, integration_test_suite, report_generator")
message(STATUS "库文件: libtensor_core_analyzer.a")
message(STATUS "测试脚本: run_benchmark.sh, cleanup.sh")

# 验证CUDA架构支持
message(STATUS "=== CUDA架构验证 ===")
foreach(arch ${CUDA_ARCH})
    message(STATUS "验证架构 sm_${arch}...")
    execute_process(
        COMMAND ${CUDA_NVCC_EXECUTABLE} --gpu-architecture=sm_${arch} --version
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(result EQUAL 0)
        message(STATUS "架构 sm_${arch} 支持")
    else()
        message(WARNING "架构 sm_${arch} 可能不受支持")
    endif()
endforeach()

message(STATUS "=== 配置完成 ===")