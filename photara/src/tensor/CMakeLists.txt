cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(PhotaraTensor LANGUAGES CXX)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(PHOTARA_TENSOR_BUILD_VULKAN_RUNTIME_ONLY "Build only the Vulkan runtime" OFF)
option(PHOTARA_TENSOR_ENABLE_CUDA "Build the CUDA tensor backend" ON)
option(PHOTARA_TENSOR_ENABLE_VULKAN "Build the Vulkan tensor backend"
    ${PHOTARA_TENSOR_BUILD_VULKAN_RUNTIME_ONLY})

set(photara_tensor_include "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
set(photara_tensor_package_cuda OFF)
if(NOT PHOTARA_TENSOR_BUILD_VULKAN_RUNTIME_ONLY)
    find_package(Eigen3 CONFIG REQUIRED)
    add_library(photara_tensor STATIC
        aggregate.cpp
        composite/cdist.cpp
        composite/conv1x1.cpp
        composite/extrema.cpp
        composite/index_put.cpp
        composite/linear.cpp
        composite/logit.cpp
        composite/norm.cpp
        composite/normalize.cpp
        composite/stack.cpp
        composite/standard_deviation.cpp
        composite/variance.cpp
        creation.cpp
        cuda/creation_ops.cpp
        cuda/random_ops.cpp
        cuda/sort.cpp
        device_storage.cpp
        factory.cpp
        host_storage.cpp
        index.cpp
        inspect.cpp
        layers.cpp
        matrix_product.cpp
        order.cpp
        pointwise.cpp
        profile.cpp
        random.cpp
        storage.cpp
        stream.cpp
        views.cpp)
    add_library(photara_tensor::photara_tensor ALIAS photara_tensor)
    target_include_directories(photara_tensor PUBLIC
        "$<BUILD_INTERFACE:${photara_tensor_include}>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
    target_compile_features(photara_tensor PUBLIC cxx_std_20)
    target_link_libraries(photara_tensor PRIVATE "$<BUILD_INTERFACE:Eigen3::Eigen>")
    set_target_properties(photara_tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(MSVC)
        target_compile_options(photara_tensor PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc;/utf-8>)
    endif()
    if(PHOTARA_TENSOR_ENABLE_CUDA)
        set(photara_tensor_package_cuda ON)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_sources(photara_tensor PRIVATE
            cuda/storage.cu
            cuda/matrix_product.cu
            cuda/storage_ops.cpp
            cuda/aggregate.cpp
            cuda/index.cpp
            cuda/pointwise_ops.cpp
            cuda/pointwise.cu
            cuda/pooling.cu
            cuda/random.cu
            cuda/scalar_reduce.cu
            cuda/selection.cu
            cuda/strided.cu)
        target_link_libraries(photara_tensor PUBLIC CUDA::cudart PRIVATE CUDA::cublas)
        target_compile_options(photara_tensor PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>)
        set_target_properties(photara_tensor PROPERTIES
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_SEPARABLE_COMPILATION OFF)
    else()
        target_compile_definitions(photara_tensor PUBLIC PHOTARA_TENSOR_NO_CUDA=1)
    endif()
endif()

if(PHOTARA_TENSOR_ENABLE_VULKAN)
    find_package(Vulkan 1.2 QUIET)
    find_program(PHOTARA_TENSOR_DXC_EXECUTABLE
        NAMES dxc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT Vulkan_FOUND OR NOT PHOTARA_TENSOR_DXC_EXECUTABLE)
        message(WARNING
            "PHOTARA_TENSOR_ENABLE_VULKAN=ON but Vulkan SDK 1.2+ or dxc was not found; "
            "disabling the Vulkan backend")
        set(PHOTARA_TENSOR_ENABLE_VULKAN OFF)
    endif()
endif()

if(PHOTARA_TENSOR_ENABLE_VULKAN)
    set(PHOTARA_TENSOR_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/shaders")
    set(PHOTARA_TENSOR_SHADER_SOURCES
        adam_f32.hlsl
        elementwise.hlsl
        fused_pointwise.hlsl
        matmul.hlsl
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
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES sort_bitonic.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES prune.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES panorama_sizes.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES select.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES quantile_bounds.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES count_masks.hlsl remap_append.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES gather.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES reduce_all_arg.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES reduce_axis.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES cumsum_scan.hlsl)
    list(APPEND PHOTARA_TENSOR_SHADER_SOURCES sh_adam_quant.hlsl shape_regularizers.hlsl oversize_penalty.hlsl)
    set(PHOTARA_TENSOR_SHADER_PATHS)
    foreach(shader IN LISTS PHOTARA_TENSOR_SHADER_SOURCES)
        list(APPEND PHOTARA_TENSOR_SHADER_PATHS "${PHOTARA_TENSOR_SHADER_DIR}/${shader}")
    endforeach()
    if(NOT TARGET photara_vk::photara_vk)
        add_subdirectory(
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/photara_vk"
            "${CMAKE_CURRENT_BINARY_DIR}/photara_vk")
    endif()
    if(NOT PHOTARA_VK_DXC)
        set(PHOTARA_VK_DXC "${PHOTARA_TENSOR_DXC_EXECUTABLE}")
    endif()
    include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")

    add_library(photara_tensor_vulkan_runtime STATIC vulkan/runtime/runtime.cpp)
    add_library(photara_tensor::vulkan_runtime ALIAS photara_tensor_vulkan_runtime)
    photara_vk_embed_hlsl(
        TARGET photara_tensor_vulkan_runtime
        SHADERS ${PHOTARA_TENSOR_SHADER_PATHS}
        INCLUDE_DIR "${PHOTARA_TENSOR_SHADER_DIR}"
        OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan/generated"
        DEPENDS "${PHOTARA_TENSOR_SHADER_DIR}/common.hlsli"
                "${PHOTARA_TENSOR_SHADER_DIR}/shape_regularizers_math.hlsli")
    target_include_directories(photara_tensor_vulkan_runtime
        PUBLIC "$<BUILD_INTERFACE:${photara_tensor_include}>"
               "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/vulkan/generated)
    target_compile_features(photara_tensor_vulkan_runtime PUBLIC cxx_std_20)
    target_compile_definitions(photara_tensor_vulkan_runtime PUBLIC PHOTARA_TENSOR_HAS_VULKAN=1)
    target_link_libraries(photara_tensor_vulkan_runtime PUBLIC Vulkan::Vulkan photara_vk::photara_vk)
    set_target_properties(photara_tensor_vulkan_runtime PROPERTIES
        EXPORT_NAME vulkan_runtime POSITION_INDEPENDENT_CODE ON)
    if(TARGET photara_tensor)
        target_sources(photara_tensor PRIVATE
            vulkan/aggregate.cpp
            vulkan/dispatch.cpp
            vulkan/index.cpp
            vulkan/matrix_product.cpp
            vulkan/pointwise.cpp
            vulkan/pooling.cpp
            vulkan/random.cpp
            vulkan/selection.cpp
            vulkan/storage.cpp
            vulkan/training.cpp
            vulkan/views.cpp)
        target_link_libraries(photara_tensor PUBLIC photara_tensor::vulkan_runtime)
    endif()
    message(STATUS "Photara Tensor Vulkan backend: ON (dxc=${PHOTARA_TENSOR_DXC_EXECUTABLE})")

endif()

if(TARGET photara_tensor OR TARGET photara_tensor::vulkan_runtime)
    if(TARGET photara_tensor)
        install(TARGETS photara_tensor EXPORT photara_tensorTargets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT photara_tensor)
    endif()
    if(TARGET photara_tensor::vulkan_runtime)
        install(TARGETS photara_tensor_vulkan_runtime EXPORT photara_tensorTargets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT photara_tensor)
    endif()
    install(DIRECTORY "${photara_tensor_include}/photara_tensor"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT photara_tensor)
    set(photara_tensor_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/photara_tensor")
    install(EXPORT photara_tensorTargets NAMESPACE photara_tensor::
        DESTINATION "${photara_tensor_config_dir}" COMPONENT photara_tensor)
    configure_package_config_file(cmake/photara_tensorConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/photara_tensorConfig.cmake"
        INSTALL_DESTINATION "${photara_tensor_config_dir}")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/photara_tensorConfig.cmake"
        DESTINATION "${photara_tensor_config_dir}" COMPONENT photara_tensor)
endif()
