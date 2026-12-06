cmake_minimum_required(VERSION 3.28)

project(splat_drender VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_splat_cuda_default ON)
if(DEFINED PHOTARA_ENABLE_CUDA)
    set(_splat_cuda_default ${PHOTARA_ENABLE_CUDA})
elseif(APPLE)
    set(_splat_cuda_default OFF)
endif()
option(SPLAT_DRENDER_ENABLE_CUDA "Build the CUDA splat rasterizer" ${_splat_cuda_default})

if(SPLAT_DRENDER_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
endif()

option(SPLAT_DRENDER_BUILD_TESTS "Build CUDA geometry gradient checks" OFF)
if(SPLAT_DRENDER_BUILD_TESTS AND SPLAT_DRENDER_ENABLE_CUDA)
    enable_testing()
    add_executable(splat_geometry_gradient_test tests/geometry_gradient_test.cu)
    target_include_directories(splat_geometry_gradient_test PRIVATE include src)
    target_link_libraries(splat_geometry_gradient_test PRIVATE CUDA::cudart)
    target_compile_options(splat_geometry_gradient_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
    set_target_properties(splat_geometry_gradient_test PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    add_test(NAME splat_drender.geometry_gradient COMMAND splat_geometry_gradient_test)
endif()

if(SPLAT_DRENDER_ENABLE_CUDA)
add_library(splat_drender STATIC
    src/gut.cu
    src/pipeline.cu
    src/render_forward.cu
    src/render_backward.cu
    src/point_sampling.cu)
add_library(splat_drender::splat_drender ALIAS splat_drender)
if(SPLAT_DRENDER_BUILD_TESTS)
    add_executable(splat_gut_gradient_test tests/gut_gradient_test.cu)
    target_link_libraries(splat_gut_gradient_test PRIVATE splat_drender)
    set_target_properties(splat_gut_gradient_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME splat_drender.gut_gradient COMMAND splat_gut_gradient_test)
endif()

target_include_directories(splat_drender
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(splat_drender PUBLIC cxx_std_20)
target_link_libraries(splat_drender PUBLIC CUDA::cudart)
set_target_properties(splat_drender PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(splat_drender PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr -use_fast_math -Xcompiler=/EHsc>)
else()
    target_compile_options(splat_drender PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr -use_fast_math>)
endif()

endif() # SPLAT_DRENDER_ENABLE_CUDA

# ---------------------------------------------------------------------------
# Vulkan backend: the same forward rasterizer as Vulkan compute passes, so a
# trained model can be drawn and edited without a CUDA context, and so the
# differentiable pass has a device-side home. The CUDA and Vulkan libraries are
# independent: a consumer can link either one.
# ---------------------------------------------------------------------------
option(SPLAT_DRENDER_ENABLE_VULKAN "Build the Vulkan splat rasterizer" ON)
option(SPLAT_DRENDER_ENABLE_VALIDATION "Enable Vulkan validation by default" OFF)

if(SPLAT_DRENDER_ENABLE_VULKAN)
    find_package(Vulkan 1.2 QUIET)
    find_program(SPLAT_DRENDER_DXC_EXECUTABLE
        NAMES dxc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")

    if(Vulkan_FOUND AND SPLAT_DRENDER_DXC_EXECUTABLE)
        set(SPLAT_DRENDER_VULKAN_SHADERS
            shaders/splat_preprocess.hlsl
            shaders/splat_scan.hlsl
            shaders/splat_emit.hlsl
            shaders/splat_indirect_control.hlsl
            shaders/splat_emit_indirect.hlsl
            shaders/splat_emit_cooperative.hlsl
            shaders/splat_radix_hist.hlsl
            shaders/splat_radix_hist_indirect.hlsl
            shaders/splat_radix_scatter.hlsl
            shaders/splat_radix_scatter_indirect.hlsl
            shaders/splat_ranges.hlsl
            shaders/splat_ranges_indirect.hlsl
            shaders/splat_blend.hlsl
            shaders/splat_blend_gut.hlsl
            shaders/splat_blend_gut_backward.hlsl
            shaders/splat_blend_gut_backward_subgroup.hlsl
            shaders/splat_blend_gut_backward_atomic.hlsl
            shaders/splat_blend_gut_rgba.hlsl
            shaders/splat_blend_no_geometry.hlsl
            shaders/splat_blend_training.hlsl
            shaders/splat_pruning_scores.hlsl
            shaders/splat_pruning_scores_subgroup.hlsl
            shaders/splat_pruning_scores_atomic.hlsl
            shaders/splat_median_backward.hlsl
            shaders/splat_blend_backward.hlsl
            shaders/splat_blend_backward_geometry_subgroup.hlsl
            shaders/splat_blend_backward_geometry_atomic.hlsl
            shaders/splat_blend_backward_no_geometry.hlsl
            shaders/splat_blend_backward_no_geometry_subgroup.hlsl
            shaders/splat_blend_backward_no_geometry_atomic.hlsl
            shaders/splat_sample_depth.hlsl
            shaders/splat_occupancy.hlsl
            shaders/splat_sample_depth_group.hlsl
            shaders/splat_sample_depth_tiled.hlsl
            shaders/splat_sample_depth_backward.hlsl
            shaders/splat_sample_depth_backward_tiled.hlsl
            shaders/splat_sample_depth_backward_tiled_atomic.hlsl
            shaders/splat_sample_depth_backward_atomic.hlsl
            shaders/splat_multi_view.hlsl
            shaders/splat_clear.hlsl
            shaders/splat_project_backward.hlsl
            shaders/splat_project_backward_sh_adam.hlsl
            shaders/splat_project_backward_structure_adam.hlsl
            shaders/splat_project_backward_pinhole_rgb_adam.hlsl
            shaders/splat_pack_rgba.hlsl
            shaders/splat_blend_rings.hlsl
            shaders/splat_ssim_fused_forward.hlsl
            shaders/splat_ssim_fused_backward.hlsl
            shaders/splat_loss_reduce.hlsl
            shaders/splat_color_correction.hlsl
            shaders/splat_color_correction_atomic.hlsl
            shaders/splat_preview_pack.hlsl)

        if(NOT TARGET photara_vk::photara_vk)
            add_subdirectory(
                "${CMAKE_CURRENT_SOURCE_DIR}/../photara_vk"
                "${CMAKE_CURRENT_BINARY_DIR}/photara_vk")
        endif()
        if(NOT PHOTARA_VK_DXC)
            set(PHOTARA_VK_DXC "${SPLAT_DRENDER_DXC_EXECUTABLE}")
        endif()
        include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")

        add_library(splat_drender_vulkan STATIC
            src/vulkan/context.cpp
            src/vulkan/external_preview.cpp
            src/vulkan/splat_rasterizer.cpp)
        add_library(splat_drender::vulkan ALIAS splat_drender_vulkan)
        photara_vk_embed_hlsl(
            TARGET splat_drender_vulkan
            SHADERS ${SPLAT_DRENDER_VULKAN_SHADERS}
            INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated"
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_math.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_gut.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_gut_ray.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_gut_numerics.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_gut_sh_math.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_gut_sh.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_reconstruction.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend_gut_backward.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend_gut_backward_subgroup.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_project_backward.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_project_backward_structure_adam.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_sh_adam_fused.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_structure_adam_fused.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/../../photara/src/tensor/vulkan/shaders/shape_regularizers_math.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_enum.hlsli"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_pruning_scores.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend_backward.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend_backward_geometry_subgroup.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_blend_backward_no_geometry_subgroup.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_sample_depth_backward.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_sample_depth_backward_tiled.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_color_correction.hlsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/splat_ssim_common.hlsli")

        target_include_directories(splat_drender_vulkan
            PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan"
                "${CMAKE_CURRENT_BINARY_DIR}/generated"
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
        target_compile_features(splat_drender_vulkan PUBLIC cxx_std_20)
        target_link_libraries(splat_drender_vulkan PUBLIC Vulkan::Vulkan photara_vk::photara_vk)
        set_target_properties(splat_drender_vulkan PROPERTIES
            EXPORT_NAME vulkan POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(splat_drender_vulkan
            PRIVATE SPLAT_DRENDER_ENABLE_VALIDATION=$<BOOL:${SPLAT_DRENDER_ENABLE_VALIDATION}>)
        if(MSVC)
            target_compile_options(splat_drender_vulkan PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(splat_drender_vulkan PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        message(STATUS "splat_drender: Vulkan backend enabled (${SPLAT_DRENDER_DXC_EXECUTABLE})")
    else()
        message(FATAL_ERROR "SPLAT_DRENDER_ENABLE_VULKAN requires Vulkan SDK 1.2+ and dxc")
    endif()
endif()

if(NOT SPLAT_DRENDER_ENABLE_CUDA AND NOT SPLAT_DRENDER_ENABLE_VULKAN)
    message(FATAL_ERROR "Enable at least one splat_drender backend")
endif()

if(TARGET splat_drender::splat_drender)
    install(TARGETS splat_drender EXPORT splat_drenderTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT splat_drender)
endif()
if(TARGET splat_drender::vulkan)
    install(TARGETS splat_drender_vulkan EXPORT splat_drenderTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT splat_drender)
endif()
install(DIRECTORY include/splat_drender DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT splat_drender)
set(splat_drender_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/splat_drender")
install(EXPORT splat_drenderTargets NAMESPACE splat_drender::
    DESTINATION "${splat_drender_config_dir}" COMPONENT splat_drender)
configure_package_config_file(cmake/splat_drenderConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/splat_drenderConfig.cmake"
    INSTALL_DESTINATION "${splat_drender_config_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/splat_drenderConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/splat_drenderConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/splat_drenderConfigVersion.cmake"
    DESTINATION "${splat_drender_config_dir}" COMPONENT splat_drender)
