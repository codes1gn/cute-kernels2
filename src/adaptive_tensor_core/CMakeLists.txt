cmake_minimum_required(VERSION 3.18)
project(AdaptiveTensorCore VERSION 1.0.0 LANGUAGES CUDA CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找CUDA
find_package(CUDA REQUIRED)

# 设置CUDA标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 编译选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -std=c++17")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g -DDEBUG")

# 启用GPU架构特定优化
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    # 自动检测GPU架构
    execute_process(
        COMMAND ${CUDA_NVCC_EXECUTABLE} --version
        OUTPUT_VARIABLE NVCC_VERSION
    )
    
    if(NVCC_VERSION MATCHES "release.*V([0-9]+)")
        set(CUDA_VERSION ${CMAKE_MATCH_1})
    endif()
endif()

# 添加库
add_library(adaptive_tensor_core STATIC
    adaptive_tensor_core.cu
    adaptive_tensor_core.h
)

# 设置库属性
set_target_properties(adaptive_tensor_core PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# 链接库
target_link_libraries(adaptive_tensor_core
    PRIVATE
        CUDA::cudart
        CUDA::cublas
)

# 包含目录
target_include_directories(adaptive_tensor_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# 添加可执行文件（测试程序）
add_executable(adaptive_tensor_core_test
    adaptive_tensor_core_test.cu
    adaptive_tensor_core.h
)

# 链接测试程序
target_link_libraries(adaptive_tensor_core_test
    PRIVATE
        adaptive_tensor_core
        CUDA::cudart
        CUDA::cublas
)

# 设置测试程序属性
set_target_properties(adaptive_tensor_core_test PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

# 添加编译目标
add_custom_target(build_all
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
    DEPENDS adaptive_tensor_core adaptive_tensor_core_test
)

# 安装规则
install(TARGETS adaptive_tensor_core adaptive_tensor_core_test
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES adaptive_tensor_core.h
    DESTINATION include
)

# 测试
enable_testing()
add_test(NAME adaptive_tensor_core_basic_test
    COMMAND adaptive_tensor_core_test
)

# 打印配置信息
message(STATUS "==============================================")
message(STATUS "Adaptive Tensor Core Build Configuration")
message(STATUS "==============================================")
message(STATUS "CUDA Version: ${CUDA_VERSION}")
message(STATUS "CUDA Compiler: ${CUDA_NVCC_EXECUTABLE}")
message(STATUS "CUDA SDK: ${CUDA_TOOLKIT_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "==============================================")