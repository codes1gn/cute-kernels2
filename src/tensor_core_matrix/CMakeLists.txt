cmake_minimum_required(VERSION 3.18)
project(TensorCoreMatrixMultiply VERSION 1.0.0 LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA设置
find_package(CUDA REQUIRED)

# 设置CUDA标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA编译器选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda --expt-relaxed-constexpr")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --maxrregcount=32")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0 --maxrregcount=16")

# 检测GPU架构
execute_process(
    COMMAND ${CUDA_NVCC_EXECUTABLE} --version
    OUTPUT_VARIABLE CUDA_VERSION_OUTPUT
    ERROR_VARIABLE CUDA_VERSION_ERROR
)

if(CUDA_VERSION_OUTPUT MATCHES "release ([0-9]+\\.[0-9]+)")
    set(CUDA_VERSION ${CMAKE_MATCH_1})
endif()

message(STATUS "CUDA版本: ${CUDA_VERSION}")

# 自动检测GPU架构
if(CUDA_VERSION VERSION_GREATER "11.0")
    # 对于CUDA 11.0+，可以使用自动架构检测
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_70,code=sm_70")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_75,code=sm_75")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_80,code=sm_80")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_86,code=sm_86")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_90,code=sm_90")
else()
    # 对于较早版本的CUDA
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_70,code=sm_70")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_75,code=sm_75")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_80,code=sm_80")
endif()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 源文件
set(TENSOR_CORE_SOURCES
    tensor_core_api.cpp
    tensor_core_version_manager.cpp
    tensor_core_matrix_multiply.cu
)

set(TENSOR_CORE_HEADERS
    tensor_core_api.h
    tensor_core_version_manager.h
)

# 测试源文件
set(TENSOR_CORE_TEST_SOURCES
    tensor_core_benchmark.cu
)

# 创建库
add_library(tensor_core_matrix SHARED ${TENSOR_CORE_SOURCES} ${TENSOR_CORE_HEADERS})

# 设置库属性
set_target_properties(tensor_core_matrix PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    PUBLIC_HEADER "${TENSOR_CORE_HEADERS}"
)

# 链接库
target_link_libraries(tensor_core_matrix
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    pthread
)

# 如果有cuBLAS，链接它
find_library(CUBLAS_LIBRARY cublas)
if(CUBLAS_LIBRARY)
    target_link_libraries(tensor_core_matrix ${CUBLAS_LIBRARY})
endif()

# 创建基准测试可执行文件
add_executable(tensor_core_benchmark ${TENSOR_CORE_TEST_SOURCES})

# 链接基准测试
target_link_libraries(tensor_core_benchmark
    tensor_core_matrix
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    pthread
)

# 设置基准测试属性
set_target_properties(tensor_core_benchmark PROPERTIES
    CUDA_STANDARD 17
    CXX_STANDARD 17
)

# 安装目标
install(TARGETS tensor_core_matrix
    LIBRARY DESTINATION lib
    PUBLIC_HEADER DESTINATION include
)

install(TARGETS tensor_core_benchmark
    DESTINATION bin
)

# 创建示例程序
set(EXAMPLE_SOURCES
    examples/simple_gemm_example.cpp
    examples/precision_comparison.cpp
    examples/performance_benchmark.cpp
)

foreach(EXAMPLE ${EXAMPLE_SOURCES})
    get_filename_component(EXAMPLE_NAME ${EXAMPLE} NAME_WE)
    add_executable(${EXAMPLE_NAME} ${EXAMPLE})
    target_link_libraries(${EXAMPLE_NAME} tensor_core_matrix)
    target_compile_features(${EXAMPLE_NAME} PRIVATE cxx_std_17)
endforeach()

# 测试
enable_testing()

# 创建简单测试
set(TEST_SOURCES
    tests/test_tensor_core_api.cpp
    tests/test_version_manager.cpp
    tests/test_performance.cpp
)

foreach(TEST ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST} NAME_WE)
    add_executable(${TEST_NAME} ${TEST})
    target_link_libraries(${TEST_NAME} tensor_core_matrix)
    target_compile_features(${TEST_NAME} PRIVATE cxx_std_17)
    
    # 添加测试
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

# 性能测试
add_custom_target(run_benchmark
    COMMAND tensor_core_benchmark
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "运行Tensor Core基准测试"
)

# 文档生成
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in)
    set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)
    
    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
    
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "生成API文档"
        VERBATIM
    )
endif()

# 包配置
set(CPACK_PACKAGE_NAME "tensor-core-matrix-multiply")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "高性能Tensor Core矩阵乘法库")
set(CPACK_PACKAGE_VENDOR "Tensor Core Team")
set(CPACK_GENERATOR "TGZ;ZIP")

include(CPack)

# 打印配置信息
message(STATUS "=== Tensor Core Matrix Multiply 配置信息 ===")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA库路径: ${CUDA_LIBRARIES}")
message(STATUS "CUDA NVCC: ${CUDA_NVCC_EXECUTABLE}")
message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA标志: ${CMAKE_CUDA_FLAGS}")
message(STATUS "==========================================")

# 可选：启用分析支持
option(ENABLE_PROFILING "启用性能分析支持" OFF)
if(ENABLE_PROFILING)
    target_compile_definitions(tensor_core_matrix PRIVATE ENABLE_PROFILING=1)
    target_compile_definitions(tensor_core_benchmark PRIVATE ENABLE_PROFILING=1)
endif()

# 可选：启用调试支持
option(ENABLE_DEBUG "启用调试支持" OFF)
if(ENABLE_DEBUG)
    target_compile_definitions(tensor_core_matrix PRIVATE ENABLE_DEBUG=1)
    target_compile_definitions(tensor_core_benchmark PRIVATE ENABLE_DEBUG=1)
endif()

# 可选：启用详细日志
option(ENABLE_VERBOSE_LOGGING "启用详细日志" OFF)
if(ENABLE_VERBOSE_LOGGING)
    target_compile_definitions(tensor_core_matrix PRIVATE ENABLE_VERBOSE_LOGGING=1)
    target_compile_definitions(tensor_core_benchmark PRIVATE ENABLE_VERBOSE_LOGGING=1)
endif()

# 导出配置
if(WIN32)
    set_target_properties(tensor_core_matrix PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
endif()

# 创建pkg-config文件
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/tensor-core-matrix-multiply.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/tensor-core-matrix-multiply.pc
    @ONLY
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tensor-core-matrix-multiply.pc
    DESTINATION lib/pkgconfig
)

# 总结
message(STATUS "")
message(STATUS "构建完成!")
message(STATUS "- 库文件: libtensor_core_matrix.so")
message(STATUS "- 基准测试: tensor_core_benchmark")
message(STATUS "- 示例程序: simple_gemm_example, precision_comparison, performance_benchmark")
message(STATUS "")
message(STATUS "使用说明:")
message(STATUS "1. 运行基准测试: ./tensor_core_benchmark")
message(STATUS "2. 查看文档: make docs")
message(STATUS "3. 运行测试: make test")
message(STATUS "")# Tensor Core矩阵乘法项目CMakeLists.txt
# 支持多架构CUDA编译和性能优化

cmake_minimum_required(VERSION 3.18)
project(TensorCoreMatrixMultiply VERSION 1.0.0 LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# CUDA设置
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_70 -arch=sm_80 -arch=sm_90")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --extended-lambda --expt-relaxed-constexpr")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --maxrregcount=32")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --ptxas-options=-v")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -O3 -DNDEBUG")

# 启用优化
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --use_fast_math")
endif()

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 源文件列表
set(TENSOR_CORE_SOURCES
    tensor_core_matrix_multiply.cu
    tensor_core_benchmark.cu
)

# 头文件列表
set(TENSOR_CORE_HEADERS
    tensor_core_api.h
    tensor_core_version_manager.h
)

# 创建库
add_library(tensor_core_matrix SHARED ${TENSOR_CORE_SOURCES} ${TENSOR_CORE_HEADERS})

# 设置库属性
set_target_properties(tensor_core_matrix PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# 链接库
target_link_libraries(tensor_core_matrix
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
)

# 启用GPU架构特定优化
if(CUDA_VERSION VERSION_GREATER_EQUAL "11.0")
    target_compile_options(tensor_core_matrix PRIVATE
        -gencode arch=compute_70,code=sm_70
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_90,code=sm_90
    )
endif()

# 创建可执行文件
add_executable(tensor_core_benchmark tensor_core_benchmark.cu)

# 设置可执行文件属性
set_target_properties(tensor_core_benchmark PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

# 链接可执行文件
target_link_libraries(tensor_core_benchmark
    tensor_core_matrix
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_CURAND_LIBRARIES}
)

# 启用GPU架构特定优化
if(CUDA_VERSION VERSION_GREATER_EQUAL "11.0")
    target_compile_options(tensor_core_benchmark PRIVATE
        -gencode arch=compute_70,code=sm_70
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_90,code=sm_90
    )
endif()

# 安装规则
install(TARGETS tensor_core_matrix tensor_core_benchmark
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES ${TENSOR_CORE_HEADERS}
    DESTINATION include
)

# 测试配置
enable_testing()

# 创建测试可执行文件
if(BUILD_TESTING)
    add_executable(tensor_core_test test_tensor_core.cu)
    target_link_libraries(tensor_core_test tensor_core_matrix)
    add_test(NAME TensorCoreBasicTest COMMAND tensor_core_test)
endif()

# 性能测试目标
add_custom_target(performance_test
    COMMAND tensor_core_benchmark
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "运行Tensor Core性能测试"
)

# 代码格式化目标
find_program(CLANG_FORMAT_EXE clang-format)
if(CLANG_FORMAT_EXE)
    add_custom_target(format
        COMMAND ${CLANG_FORMAT_EXE} -i ${TENSOR_CORE_SOURCES} ${TENSOR_CORE_HEADERS}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "格式化Tensor Core代码"
    )
endif()

# 静态分析目标
find_program(CPPCHECK_EXE cppcheck)
if(CPPCHECK_EXE)
    add_custom_target(static_analysis
        COMMAND ${CPPCHECK_EXE} --enable=all --std=c++17 --language=c++ 
                --template=gcc ${TENSOR_CORE_SOURCES} ${TENSOR_CORE_HEADERS}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "运行静态代码分析"
    )
endif()

# 文档生成
find_program(DOXYGEN_EXE doxygen)
if(DOXYGEN_EXE)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in 
                   ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile @ONLY)
    
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXE} ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "生成API文档"
        VERBATIM
    )
endif()

# 包配置
set(CPACK_PACKAGE_NAME "tensor-core-matrix")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Tensor Core矩阵乘法高性能库")
set(CPACK_PACKAGE_VENDOR "Tensor Core Team")
set(CPACK_GENERATOR "TGZ;ZIP")

include(CPack)

# 打印配置信息
message(STATUS "=== Tensor Core矩阵乘法项目配置 ===")
message(STATUS "CUDA版本: ${CUDA_VERSION}")
message(STATUS "CUDA库路径: ${CUDA_TOOLKIT_ROOT_DIR}")
message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++标准: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA标准: ${CUDA_STANDARD}")
message(STATUS "GPU架构: sm_70 sm_80 sm_90")
message(STATUS "安装前缀: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "=====================================")

# 验证CUDA特性
if(CUDA_VERSION VERSION_LESS "10.0")
    message(WARNING "建议使用CUDA 10.0或更高版本以获得最佳性能")
endif()

# 检查必要的CUDA特性
cuda_check_language(CUDA_AVAILABLE)
if(NOT CUDA_AVAILABLE)
    message(FATAL_ERROR "CUDA语言支持不可用")
endif()

# 性能优化建议
message(STATUS "性能优化提示:")
message(STATUS "- 使用Release模式构建以获得最佳性能")
message(STATUS "- 确保GPU支持Tensor Core (sm_70+)")
message(STATUS "- 考虑使用FP16或FP8精度以提高吞吐量")
message(STATUS "- 大矩阵推荐使用Thread Block Clusters")