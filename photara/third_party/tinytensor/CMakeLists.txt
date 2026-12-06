# ============================================================================
# TinyTensor - Standalone Tensor Library
# ============================================================================

cmake_minimum_required(VERSION 3.20)
project(tinytensor LANGUAGES CXX)

option(TINYTENSOR_BUILD_VULKAN_RUNTIME_ONLY
    "Build the independent Vulkan runtime without the legacy tensor/CUDA adapter" OFF)
option(TINYTENSOR_ENABLE_CUDA "Build the CUDA tensor backend" ON)
if(NOT TINYTENSOR_BUILD_VULKAN_RUNTIME_ONLY)
if(TINYTENSOR_ENABLE_CUDA)
    enable_language(CUDA)

# Find CUDA
find_package(CUDAToolkit REQUIRED)
endif()

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Disable RDC to avoid MSBuild path issues
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# CUDA sources
set(TINYTENSOR_CUDA_SOURCES
    ../../src/tensor/matrix_product.cu
    ../../src/tensor/selection.cu
    ../../src/tensor/random.cu
    ../../src/tensor/strided.cu
    ../../src/tensor/scalar_reduce.cu
    ../../src/tensor/pooling.cu
    ../../src/tensor/pointwise.cu
)

# C++ sources
set(TINYTENSOR_CPP_SOURCES
    ../../src/tensor/storage.cpp
    ../../src/tensor/inspect.cpp
    ../../src/tensor/order.cpp
    ../../src/tensor/factory.cpp
    ../../src/tensor/pointwise.cpp
    ../../src/tensor/index.cpp
    ../../src/tensor/matrix_product.cpp
    ../../src/tensor/layers.cpp
    ../../src/tensor/random.cpp
    ../../src/tensor/views.cpp
    ../../src/tensor/creation.cpp
    ../../src/tensor/aggregate.cpp
    ../../src/tensor/stream.cpp
    ../../src/tensor/device_storage.cpp
    ../../src/tensor/host_storage.cpp
    ../../src/tensor/profile.cpp
)

# Create CUDA static library directly
if(TINYTENSOR_ENABLE_CUDA)
add_library(tinytensor_cuda OBJECT ${TINYTENSOR_CUDA_SOURCES})
target_include_directories(tinytensor_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../../include")

# Set CUDA architectures explicitly for the target
# Use the architecture set resolved by the parent project so every CUDA object
# in the final executable has the same deployment coverage.
set_target_properties(tinytensor_cuda PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    FOLDER "external"
)

endif()

# Create C++ static library
find_package(Eigen3 CONFIG REQUIRED)
add_library(tinytensor_cpp OBJECT ${TINYTENSOR_CPP_SOURCES})
target_link_libraries(tinytensor_cpp PRIVATE Eigen3::Eigen)
target_include_directories(tinytensor_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
if(TINYTENSOR_ENABLE_CUDA)
    target_link_libraries(tinytensor_cpp PUBLIC CUDA::cudart)
    target_link_libraries(tinytensor_cuda PUBLIC CUDA::cudart CUDA::cublas)
    add_library(tinytensor STATIC $<TARGET_OBJECTS:tinytensor_cuda> $<TARGET_OBJECTS:tinytensor_cpp>)
    target_link_libraries(tinytensor PUBLIC CUDA::cudart CUDA::cublas)
else()
    target_compile_definitions(tinytensor_cpp PUBLIC TINYTENSOR_NO_CUDA=1)
    add_library(tinytensor STATIC $<TARGET_OBJECTS:tinytensor_cpp>)
    target_compile_definitions(tinytensor PUBLIC TINYTENSOR_NO_CUDA=1)
endif()
target_include_directories(tinytensor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/../../include")

# Set CUDA properties
set_target_properties(tinytensor PROPERTIES FOLDER "external")

# Compile options
# Device lambdas and constexpr host math (e.g. numeric_limits::infinity) need
# these nvcc flags on both MSVC and Linux toolchains.
if(TINYTENSOR_ENABLE_CUDA)
target_compile_options(tinytensor_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>)
endif()
if(MSVC)
    target_compile_options(tinytensor_cpp PRIVATE /EHsc /utf-8)
    find_package(fmt CONFIG REQUIRED)
    if(TINYTENSOR_ENABLE_CUDA)
        target_link_libraries(tinytensor_cuda PRIVATE fmt::fmt-header-only)
        target_compile_definitions(tinytensor_cuda PRIVATE
            FMT_UNICODE=0 TINYTENSOR_USE_FMT_LOGGING=1)
    endif()
    # Consumers also include the logger from CUDA translation units.
    target_link_libraries(tinytensor INTERFACE fmt::fmt-header-only)
    target_compile_definitions(tinytensor INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:TINYTENSOR_USE_FMT_LOGGING=1>
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>)
endif()

# Alias for linking
add_library(tinytensor::tinytensor ALIAS tinytensor)

endif() # legacy tensor/CUDA adapter

# ============================================================================
# Optional Vulkan compute backend (HLSL -> SPIR-V via DXC)
# ============================================================================
option(TINYTENSOR_ENABLE_VULKAN "Build the TinyTensor Vulkan compute backend" ${TINYTENSOR_BUILD_VULKAN_RUNTIME_ONLY})
if(TINYTENSOR_ENABLE_VULKAN)
    find_package(Vulkan 1.2 QUIET)
    find_program(TINYTENSOR_DXC_EXECUTABLE
        NAMES dxc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT Vulkan_FOUND OR NOT TINYTENSOR_DXC_EXECUTABLE)
        message(WARNING
            "TINYTENSOR_ENABLE_VULKAN=ON but Vulkan SDK 1.2+ or dxc was not found; "
            "disabling the Vulkan backend")
        set(TINYTENSOR_ENABLE_VULKAN OFF)
    endif()
endif()

if(TINYTENSOR_ENABLE_VULKAN)
    set(TINYTENSOR_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/shaders")
    set(TINYTENSOR_SHADER_SOURCES
        adam_f32.hlsl
        elementwise.hlsl
        fused_pointwise.hlsl
        strided_copy.hlsl
        index_select.hlsl
        index_fill.hlsl
        mask_flags.hlsl
        scan_block.hlsl
        scan_add.hlsl
        compact.hlsl
        multinomial.hlsl
        reduce.hlsl
        reduce_all_f32.hlsl
        random.hlsl
        cumsum.hlsl
        pool.hlsl
        scatter.hlsl
        select_compact.hlsl
        cat.hlsl
        unpack_rgba.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES sort_bitonic.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES prune.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES panorama_sizes.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES select.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES quantile_bounds.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES count_masks.hlsl remap_append.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES gather.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES reduce_all_arg.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES reduce_axis.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES cumsum_scan.hlsl)
    list(APPEND TINYTENSOR_SHADER_SOURCES sh_adam_quant.hlsl shape_regularizers.hlsl oversize_penalty.hlsl)
    set(TINYTENSOR_SHADER_PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../../src/tensor/matmul.hlsl")
    foreach(shader IN LISTS TINYTENSOR_SHADER_SOURCES)
        list(APPEND TINYTENSOR_SHADER_PATHS "${TINYTENSOR_SHADER_DIR}/${shader}")
    endforeach()
    if(NOT TARGET photara_vk::photara_vk)
        add_subdirectory(
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/photara_vk"
            "${CMAKE_CURRENT_BINARY_DIR}/photara_vk")
    endif()
    if(NOT PHOTARA_VK_DXC)
        set(PHOTARA_VK_DXC "${TINYTENSOR_DXC_EXECUTABLE}")
    endif()
    include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")

    add_library(tinytensor_vulkan_runtime STATIC vulkan/runtime/runtime.cpp)
    add_library(tinytensor::vulkan_runtime ALIAS tinytensor_vulkan_runtime)
    photara_vk_embed_hlsl(
        TARGET tinytensor_vulkan_runtime
        SHADERS ${TINYTENSOR_SHADER_PATHS}
        INCLUDE_DIR "${TINYTENSOR_SHADER_DIR}"
        OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan/generated"
        DEPENDS "${TINYTENSOR_SHADER_DIR}/common.hlsli"
                "${TINYTENSOR_SHADER_DIR}/shape_regularizers_math.hlsli")
    target_include_directories(tinytensor_vulkan_runtime
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
        PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/vulkan/generated)
    target_compile_features(tinytensor_vulkan_runtime PUBLIC cxx_std_20)
    target_compile_definitions(tinytensor_vulkan_runtime PUBLIC TINYTENSOR_HAS_VULKAN=1)
    target_link_libraries(tinytensor_vulkan_runtime PUBLIC Vulkan::Vulkan photara_vk::photara_vk)
    set_target_properties(tinytensor_vulkan_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(NOT TINYTENSOR_BUILD_VULKAN_RUNTIME_ONLY)
        add_library(tinytensor_vulkan OBJECT vulkan/ops.cpp)
        target_include_directories(tinytensor_vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
        target_link_libraries(tinytensor_vulkan PUBLIC tinytensor_vulkan_runtime)
        if(TINYTENSOR_ENABLE_CUDA)
            target_link_libraries(tinytensor_vulkan PUBLIC CUDA::cudart)
        else()
            target_compile_definitions(tinytensor_vulkan PUBLIC TINYTENSOR_NO_CUDA=1)
        endif()
        target_compile_features(tinytensor_vulkan PUBLIC cxx_std_20)
    target_sources(tinytensor PRIVATE $<TARGET_OBJECTS:tinytensor_vulkan>)
    target_link_libraries(tinytensor PUBLIC tinytensor_vulkan_runtime)
    target_compile_definitions(tinytensor PUBLIC TINYTENSOR_HAS_VULKAN=1)
    target_compile_definitions(tinytensor_cpp PUBLIC TINYTENSOR_HAS_VULKAN=1)
    if(TINYTENSOR_ENABLE_CUDA)
        target_compile_definitions(tinytensor_cuda PUBLIC TINYTENSOR_HAS_VULKAN=1)
    endif()
    endif()
    message(STATUS "TinyTensor Vulkan backend: ON (dxc=${TINYTENSOR_DXC_EXECUTABLE})")
    set(TINYTENSOR_HAS_VULKAN_BACKEND ON PARENT_SCOPE)
endif()
