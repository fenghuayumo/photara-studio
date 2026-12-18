find_package(OpenMP)
find_package(CGAL QUIET)

if(PHOTARA_HAS_INFERENCE)
    add_library(photara_inference STATIC
        src/inference/model_cache.cpp
        src/inference/models/grounding_dino/detector.cpp
        src/inference/models/grounding_dino/tokenizer.cpp
        src/inference/models/grounding_dino/model.cpp
        src/inference/models/grounding_dino/weights.cpp
        src/inference/models/moge/weights.cpp
        src/inference/models/moge/encoder.cpp
        src/inference/models/moge/decoder.cpp
        src/inference/models/moge/postprocess_gpu.cpp
        src/inference/models/moge/postprocess.cpp
        src/inference/models/moge/preprocess.cpp
        src/inference/models/moge/predictor.cpp
        src/inference/geometry_prior.cpp
        src/inference/runtime/ggml_runtime.cpp)
    add_library(Photara::Inference ALIAS photara_inference)
    target_include_directories(photara_inference PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/inference)
    target_compile_features(photara_inference PUBLIC cxx_std_20)
    target_compile_definitions(photara_inference PUBLIC PHOTARA_HAS_INFERENCE=1)
    target_link_libraries(photara_inference PRIVATE ggml)
    if(TARGET ggml-vulkan)
        target_compile_definitions(photara_inference PRIVATE PHOTARA_INFERENCE_HAS_VULKAN=1)
    endif()
    if(TARGET photara_vk AND PHOTARA_VK_DXC AND PHOTARA_VK_CMAKE_DIR)
        target_link_libraries(photara_inference PRIVATE photara_vk::photara_vk)
        target_compile_definitions(photara_inference PRIVATE PHOTARA_MOGE_GPU_GEOMETRY=1)
        include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")
        photara_vk_embed_hlsl(TARGET photara_inference
            SHADERS "${CMAKE_CURRENT_SOURCE_DIR}/src/inference/models/moge/moge_geometry.hlsl"
            PROFILE cs_6_0 ENV vulkan1.2
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/moge_vulkan")
    endif()
    set_target_properties(photara_inference PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Cache/licence APIs remain available even in builds without inference/SAM.
add_library(photara_sam_cache STATIC src/sam/model_cache.cpp)
add_library(Photara::SAMCache ALIAS photara_sam_cache)
target_include_directories(photara_sam_cache PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(photara_sam_cache PUBLIC cxx_std_20)
if(TARGET photara_inference)
    target_link_libraries(photara_sam_cache PRIVATE Photara::Inference)
endif()

set(PHOTARA_BA_SOURCES
    src/ba/solver_backend.cpp
    src/ba/linearizer_cpu.cpp
    src/ba/optimizer_cpu.cpp)

if(PHOTARA_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        photara_resolve_cuda_architectures(
            _photara_cuda_architectures)
        set(CMAKE_CUDA_ARCHITECTURES
            "${_photara_cuda_architectures}")
        message(STATUS
            "Photara CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
        find_package(CUDAToolkit 12.0 REQUIRED)
        list(APPEND PHOTARA_BA_SOURCES
            src/ba/solver_backend_cuda.cpp
            src/ba/linearizer_cuda.cu
            src/ba/bearing_cuda.cu
            src/ba/optimizer_cuda.cu)
    else()
        message(WARNING "CUDA compiler not found; building CPU-only Photara")
        set(PHOTARA_ENABLE_CUDA OFF)
        # Vulkan splatting remains available without CUDA.
    endif()
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/core/version.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/include/core/version.hpp"
    @ONLY)

add_library(photara_ba ${PHOTARA_BA_SOURCES})
add_library(Photara::BA ALIAS photara_ba)

target_include_directories(photara_ba
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_compile_features(photara_ba PUBLIC cxx_std_20)

if(OpenMP_CXX_FOUND)
    target_link_libraries(photara_ba PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(photara_ba PUBLIC PHOTARA_HAS_OPENMP=1)
endif()

if(PHOTARA_ENABLE_CUDA)
    target_link_libraries(photara_ba PUBLIC CUDA::cudart)
    target_compile_definitions(photara_ba PUBLIC PHOTARA_HAS_CUDA=1)
    set_target_properties(photara_ba PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

if(MSVC)
    target_compile_options(photara_ba PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,-EHsc>)
    if(PHOTARA_ENABLE_NATIVE_ARCH)
        target_compile_options(photara_ba PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    endif()
else()
    target_compile_options(photara_ba PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    if(PHOTARA_ENABLE_NATIVE_ARCH)
        target_compile_options(photara_ba PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
endif()

set_target_properties(photara_ba PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(PHOTARA_HAS_VULKAN_BA FALSE)
if(PHOTARA_ENABLE_VK AND TARGET photara_vk::photara_vk AND PHOTARA_VK_DXC)
    set(PHOTARA_BEARING_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/ba/vulkan")
    set(PHOTARA_BEARING_SHADERS
        bearing_linearize.hlsl
        bearing_sum_cost.hlsl
        bearing_diagonal_scale.hlsl
        bearing_points_inverse.hlsl
        bearing_eliminate.hlsl
        bearing_camera_blocks.hlsl
        bearing_schur.hlsl
        bearing_baseline_gauge.hlsl
        bearing_chol_pivot.hlsl
        bearing_chol_rank1.hlsl
        bearing_chol_forward.hlsl
        bearing_chol_backward.hlsl
        bearing_update_points.hlsl
        bearing_update_cameras.hlsl
        bearing_model_decrease.hlsl
        bearing_sum_model.hlsl)
    set(PHOTARA_BA_OPTIMIZER_SHADERS
        ba_linearize.hlsl
        ba_assemble_points.hlsl
        ba_assemble_cameras.hlsl
        ba_damp_cameras.hlsl
        ba_finalize_intrinsics.hlsl
        ba_invert_points.hlsl
        ba_reduced_rhs.hlsl
        ba_schur_rhs.hlsl
        ba_copy_intrinsic_rhs.hlsl
        ba_intrinsic_schur.hlsl
        ba_point_gather.hlsl
        ba_point_reduce.hlsl
        ba_camera_gather.hlsl
        ba_camera_reduce.hlsl
        ba_factor.hlsl
        ba_precondition.hlsl
        ba_dot.hlsl
        ba_intrinsic_reduce.hlsl
        ba_precondition_intrinsics.hlsl
        ba_update_pcg.hlsl
        ba_direction.hlsl
        ba_alpha.hlsl
        ba_beta.hlsl
        ba_recover_points.hlsl
        ba_update_poses.hlsl
        ba_update_points.hlsl
        ba_mask_intrinsics.hlsl
        ba_update_intrinsics.hlsl
        ba_prior_cost.hlsl
        ba_linearized_cost.hlsl)
    set(PHOTARA_BEARING_SHADER_PATHS)
    foreach(shader IN LISTS PHOTARA_BEARING_SHADERS PHOTARA_BA_OPTIMIZER_SHADERS)
        list(APPEND PHOTARA_BEARING_SHADER_PATHS
            "${PHOTARA_BEARING_SHADER_DIR}/${shader}")
    endforeach()
    target_sources(photara_ba PRIVATE
        src/ba/solver_backend_vulkan.cpp
        src/ba/bearing_vulkan.cpp
        src/ba/optimizer_vulkan.cpp)
    include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")
    photara_vk_embed_hlsl(
        TARGET photara_ba
        SHADERS ${PHOTARA_BEARING_SHADER_PATHS}
        PROFILE cs_6_0
        ENV vulkan1.2
        INCLUDE_DIR "${PHOTARA_BEARING_SHADER_DIR}"
        OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/bearing_vulkan"
        DEPENDS
            "${PHOTARA_BEARING_SHADER_DIR}/bearing_common.hlsli"
            "${PHOTARA_BEARING_SHADER_DIR}/ba_common.hlsli"
            "${PHOTARA_BEARING_SHADER_DIR}/ba_atomic.hlsli"
            "${PHOTARA_BEARING_SHADER_DIR}/ba_trig.hlsli")
    target_link_libraries(photara_ba PRIVATE photara_vk::photara_vk)
    target_compile_definitions(photara_ba PUBLIC PHOTARA_HAS_VULKAN_BA=1)
    set(PHOTARA_HAS_VULKAN_BA TRUE)
    message(STATUS "Photara Vulkan SfM solvers: ON")
else()
    message(STATUS "Photara Vulkan SfM solvers: OFF")
endif()

if(PHOTARA_ENABLE_FEATURES)
    include(PhotaraFindDeps)
    photara_find_freeimage()
    find_package(JPEG REQUIRED)
    find_package(PNG REQUIRED)
    find_package(Eigen3 CONFIG REQUIRED)
    photara_find_poselib()
    # Some Ceres/glog vcpkg exports retain gflags::gflags in their link
    # interface without declaring the dependency themselves. Ubuntu's Ceres
    # instead expects the un-namespaced `gflags` imported target.
    if(WIN32)
        set(GFLAGS_USE_TARGET_NAMESPACE TRUE)
    endif()
    find_package(gflags CONFIG REQUIRED)
    # Ubuntu Ceres exports glog::glog on its link interface; resolve it first.
    find_package(glog CONFIG REQUIRED)
    if(MSVC AND gflags_DIR)
        get_filename_component(_gflags_share_dir "${gflags_DIR}" DIRECTORY)
        get_filename_component(_gflags_prefix "${_gflags_share_dir}" DIRECTORY)
        link_directories("${_gflags_prefix}/lib")
    endif()
    find_package(Ceres CONFIG REQUIRED)
    photara_find_hnswlib()
    find_package(Boost REQUIRED)

    add_library(photara_features
        src/io/image_freeimage.cpp
        src/io/video_frames.cpp
        src/features/extractor.cpp
        src/features/registry.cpp
        src/features/sift_cpu.cpp
        src/features/sift_features.cpp
        src/features/siftgpu_features.cpp
        src/features/superpoint_extractor.cpp
        src/features/aliked_extractor.cpp
        src/features/lightglue_matcher.cpp
        src/features/lightglue_pipeline.cpp)
    add_library(Photara::Features ALIAS photara_features)
    option(PHOTARA_ENABLE_VULKAN_FEATURES
        "Vulkan compute feature extraction/matching (HLSL/DXC)" ON)
    if(PHOTARA_ENABLE_VULKAN_FEATURES)
        find_package(Vulkan 1.1 QUIET)
        find_program(PHOTARA_FEATURES_DXC_EXECUTABLE
            NAMES dxc
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
        if(NOT Vulkan_FOUND OR NOT PHOTARA_FEATURES_DXC_EXECUTABLE)
            message(STATUS
                "PHOTARA_ENABLE_VULKAN_FEATURES=ON but Vulkan SDK 1.1+ or dxc "
                "was not found; the Vulkan feature backend is disabled")
            set(PHOTARA_ENABLE_VULKAN_FEATURES OFF)
        endif()
    endif()
    if(PHOTARA_ENABLE_VULKAN_FEATURES)
        set(PHOTARA_FEATURE_SHADER_DIR
            "${CMAKE_CURRENT_SOURCE_DIR}/src/features/vulkan/shaders")
        set(PHOTARA_FEATURE_SHADER_SOURCES
            sift_convert.hlsl
            sift_upsample.hlsl
            sift_downsample.hlsl
            sift_blur.hlsl
            sift_dog.hlsl
            sift_key.hlsl
            sift_hist_init.hlsl
            sift_hist_reduce.hlsl
            sift_list_gen.hlsl
            sift_orientation.hlsl
            sift_descriptor.hlsl
            sift_descriptor_norm.hlsl
            sift_match_tiles.hlsl
            sift_match_tiles_64.hlsl
            sift_match_tiles_160.hlsl
            sift_match_tiles_dp4a_64.hlsl
            sift_match_tiles_dp4a_128.hlsl
            sift_match_tiles_dp4a_160.hlsl
            sift_match_wave_dp4a.hlsl
            sift_match_finish.hlsl)
        # Every shader includes sift_common.hlsli, and the dp4a variant includes
        # sift_match_tiles.hlsl; track them all so a shared-file edit rebuilds
        # the binaries that include it. Integer-dot-product variants need SM 6.4
        # and emit SPIR-V 1.5, which the host only selects when the device has it.
        file(GLOB PHOTARA_FEATURE_SHADER_DEPENDS
            "${PHOTARA_FEATURE_SHADER_DIR}/*.hlsl"
            "${PHOTARA_FEATURE_SHADER_DIR}/*.hlsli")
        set(PHOTARA_FEATURE_SHADER_CS60)
        set(PHOTARA_FEATURE_SHADER_DP4A)
        foreach(shader IN LISTS PHOTARA_FEATURE_SHADER_SOURCES)
            if(shader MATCHES "dp4a")
                list(APPEND PHOTARA_FEATURE_SHADER_DP4A
                    "${PHOTARA_FEATURE_SHADER_DIR}/${shader}")
            else()
                list(APPEND PHOTARA_FEATURE_SHADER_CS60
                    "${PHOTARA_FEATURE_SHADER_DIR}/${shader}")
            endif()
        endforeach()
        if(NOT TARGET photara_vk::photara_vk)
            add_subdirectory(
                "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/photara_vk"
                "${CMAKE_CURRENT_BINARY_DIR}/photara_vk")
        endif()
        if(NOT PHOTARA_VK_DXC)
            set(PHOTARA_VK_DXC "${PHOTARA_FEATURES_DXC_EXECUTABLE}")
        endif()
        include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")
        target_sources(photara_features PRIVATE
            src/features/vulkan/vk_context.cpp
            src/features/vulkan/sift_vk.cpp
            src/features/vulkan/matcher_vk.cpp)
        photara_vk_embed_hlsl(
            TARGET photara_features
            SHADERS ${PHOTARA_FEATURE_SHADER_CS60}
            PROFILE cs_6_0
            ENV vulkan1.1
            INCLUDE_DIR "${PHOTARA_FEATURE_SHADER_DIR}"
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/features_vulkan"
            DEPENDS ${PHOTARA_FEATURE_SHADER_DEPENDS})
        photara_vk_embed_hlsl(
            TARGET photara_features
            SHADERS ${PHOTARA_FEATURE_SHADER_DP4A}
            PROFILE cs_6_4
            ENV vulkan1.2
            INCLUDE_DIR "${PHOTARA_FEATURE_SHADER_DIR}"
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/features_vulkan"
            DEPENDS ${PHOTARA_FEATURE_SHADER_DEPENDS})
        target_include_directories(photara_features PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}/features_vulkan")
        target_link_libraries(photara_features PRIVATE Vulkan::Vulkan photara_vk::photara_vk)
        target_compile_definitions(photara_features PRIVATE
            PHOTARA_HAS_VULKAN_FEATURES=1)
        message(STATUS "Photara Vulkan feature backend: ON "
            "(dxc=${PHOTARA_FEATURES_DXC_EXECUTABLE})")
        add_executable(photara_vulkan_features_test tests/vulkan_features_test.cpp)
        target_link_libraries(photara_vulkan_features_test PRIVATE
            Photara::Features photara_vk::photara_vk Vulkan::Vulkan)
        target_compile_features(photara_vulkan_features_test PRIVATE cxx_std_20)
        if(WIN32)
            add_custom_command(TARGET photara_vulkan_features_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_vulkan_features_test>
                    $<TARGET_FILE_DIR:photara_vulkan_features_test>
                COMMAND_EXPAND_LISTS)
        endif()
        add_test(NAME photara.features.vulkan COMMAND photara_vulkan_features_test)
        set_tests_properties(photara.features.vulkan PROPERTIES FAIL_REGULAR_EXPRESSION "SYNC-HAZARD")
        # Manual parity/performance harness (not a ctest entry): compares the
        # Vulkan SIFT translation and matcher against the SiftGPU CUDA path.
        add_executable(photara_vulkan_features_parity
            tests/vulkan_features_parity.cpp)
        target_link_libraries(photara_vulkan_features_parity
            PRIVATE Photara::Features)
        target_compile_features(photara_vulkan_features_parity PRIVATE cxx_std_20)
        if(WIN32)
            add_custom_command(TARGET photara_vulkan_features_parity POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_vulkan_features_parity>
                    $<TARGET_FILE_DIR:photara_vulkan_features_parity>
                COMMAND_EXPAND_LISTS)
        endif()
    endif()
    if(PHOTARA_ENABLE_CUDA)
        add_library(photara_match_cuda STATIC
            src/features/matcher_cuda.cu
            src/features/sift_cuda.cu)
        target_include_directories(photara_match_cuda PRIVATE include)
        target_compile_features(photara_match_cuda PUBLIC cxx_std_20)
        target_link_libraries(photara_match_cuda PUBLIC CUDA::cudart)
        set_target_properties(photara_match_cuda PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        target_link_libraries(photara_features PRIVATE photara_match_cuda)
        target_compile_definitions(photara_features PRIVATE PHOTARA_MATCH_HAS_CUDA=1)
    endif()
    target_include_directories(photara_features PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(photara_features PUBLIC cxx_std_20)
    target_link_libraries(photara_features PUBLIC
        freeimage::FreeImage
        JPEG::JPEG
        PNG::PNG
        Eigen3::Eigen
        hnswlib::hnswlib)
    target_compile_definitions(photara_features PUBLIC PHOTARA_HAS_FREEIMAGE=1)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(photara_features PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(photara_features PUBLIC PHOTARA_HAS_OPENMP=1)
    endif()
    if(MSVC AND PHOTARA_ENABLE_NATIVE_ARCH)
        target_compile_options(photara_features PRIVATE /arch:AVX2)
    elseif(PHOTARA_ENABLE_NATIVE_ARCH)
        target_compile_options(photara_features PRIVATE -march=native)
    endif()
    if(PHOTARA_HAS_ONNXRUNTIME AND TARGET onnxruntime::onnxruntime)
        target_link_libraries(photara_features PRIVATE onnxruntime::onnxruntime)
        target_compile_definitions(photara_features PRIVATE PHOTARA_HAS_ONNXRUNTIME=1)
        if(WIN32)
            set(_ort_lib_dir "${PHOTARA_ONNXRUNTIME_ROOT}/lib")
            foreach(_ort_dll IN ITEMS
                    onnxruntime.dll
                    onnxruntime_providers_shared.dll
                    onnxruntime_providers_cuda.dll)
                if(EXISTS "${_ort_lib_dir}/${_ort_dll}")
                    add_custom_command(TARGET photara_features POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            "${_ort_lib_dir}/${_ort_dll}"
                            "$<TARGET_FILE_DIR:photara_features>/${_ort_dll}")
                endif()
            endforeach()
        endif()
    elseif(PHOTARA_ENABLE_ONNX)
        message(WARNING
            "PHOTARA_ENABLE_ONNX=ON but onnxruntime::onnxruntime is unavailable; "
            "LightGlue will not be compiled in")
    endif()
    if(MSVC)
        target_compile_options(photara_features PRIVATE /W4 /permissive- /EHsc)
    endif()

    add_library(photara_sfm
        src/sfm/scene.cpp
        src/sfm/checkpoint.cpp
        src/sfm/retrieval.cpp
        src/sfm/vocabulary.cpp
        src/sfm/geometry.cpp
        src/sfm/pair_weighting.cpp
        src/sfm/triangulation.cpp
        src/sfm/tracks.cpp
        src/sfm/solver_dispatch.cpp
        src/sfm/bundle.cpp
        src/sfm/star_init.cpp
        src/sfm/resection.cpp
        src/sfm/global_rotation.cpp
        src/sfm/rotation_recovery.cpp
        src/sfm/global_positioning.cpp
        src/sfm/hierarchical.cpp
        src/sfm/submap_recovery.cpp
        src/sfm/frontend.cpp
        src/sfm/camera_selection.cpp
        src/sfm/reconstruct.cpp
        src/sfm/export_mvs.cpp
        src/sfm/export_colmap.cpp
        src/sfm/export_nerfstudio.cpp
        src/sfm/asfm.cpp
        src/sfm/appearance.cpp
        src/sfm/preview.cpp
        src/sfm/align_live.cpp
        src/project/archive.cpp
        src/project/document.cpp)

    # Derive cache invalidation from the implementation itself. This removes
    # the need to manually bump ad-hoc "vN"/dated ABI strings whenever an SfM,
    # feature, or BA algorithm changes.
    file(GLOB_RECURSE PHOTARA_FRONTEND_CACHE_ID_FILES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/features/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/checkpoint.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/frontend.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/geometry.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/pair_weighting.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/retrieval.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/scene.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/tracks.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/types.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/vocabulary.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/features/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/features/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/features/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/io/image_freeimage.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/checkpoint.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/frontend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/recovery_cache.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/camera_selection.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/camera_selection.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/submap_recovery.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/submap_recovery.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/resection_seeding.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/reconstruct.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/geometry.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/pair_weighting.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/retrieval.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/tracks.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/vocabulary.cpp")
    file(GLOB_RECURSE PHOTARA_RECONSTRUCTION_CACHE_ID_FILES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ba/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/sfm/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ba/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ba/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/*.cpp")
    list(APPEND PHOTARA_RECONSTRUCTION_CACHE_ID_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/solver_dispatch.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/resection_seeding.hpp")
    list(SORT PHOTARA_FRONTEND_CACHE_ID_FILES)
    list(SORT PHOTARA_RECONSTRUCTION_CACHE_ID_FILES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${PHOTARA_FRONTEND_CACHE_ID_FILES} ${PHOTARA_RECONSTRUCTION_CACHE_ID_FILES})
    set(_photara_cache_build_options
        "cuda=${PHOTARA_ENABLE_CUDA};onnx=${PHOTARA_HAS_ONNXRUNTIME}\n")
    function(photara_source_fingerprint output files_variable)
        set(_material "${_photara_cache_build_options}")
        foreach(_cache_id_file IN LISTS ${files_variable})
            file(RELATIVE_PATH _cache_id_relative
                "${CMAKE_CURRENT_SOURCE_DIR}" "${_cache_id_file}")
            file(SHA256 "${_cache_id_file}" _cache_id_file_hash)
            string(APPEND _material
                "${_cache_id_relative}:${_cache_id_file_hash}\n")
        endforeach()
        string(SHA256 _fingerprint "${_material}")
        set(${output} "${_fingerprint}" PARENT_SCOPE)
    endfunction()
    photara_source_fingerprint(
        PHOTARA_FRONTEND_CACHE_BUILD_ID PHOTARA_FRONTEND_CACHE_ID_FILES)
    photara_source_fingerprint(
        PHOTARA_RECONSTRUCTION_CACHE_BUILD_ID
        PHOTARA_RECONSTRUCTION_CACHE_ID_FILES)

    add_library(Photara::SfM ALIAS photara_sfm)
    target_include_directories(photara_sfm PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(photara_sfm PUBLIC cxx_std_20)
    target_link_libraries(photara_sfm PUBLIC
        Photara::Features
        Photara::BA
        Eigen3::Eigen
        PoseLib::PoseLib
        Ceres::ceres)
    add_executable(photara_sfm_backend_dispatch_test EXCLUDE_FROM_ALL tests/sfm_backend_dispatch_test.cpp)
    target_link_libraries(photara_sfm_backend_dispatch_test PRIVATE Photara::SfM)
    if(BUILD_TESTING)
        add_test(NAME photara.sfm.backend_dispatch COMMAND photara_sfm_backend_dispatch_test)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME photara.sfm.backend_layering
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sfm_backend_layering_test.py")
        endif()
    endif()
    target_compile_definitions(photara_sfm PRIVATE
        PHOTARA_HAS_POSELIB=1
        PHOTARA_FRONTEND_CACHE_BUILD_ID="${PHOTARA_FRONTEND_CACHE_BUILD_ID}"
        PHOTARA_RECONSTRUCTION_CACHE_BUILD_ID="${PHOTARA_RECONSTRUCTION_CACHE_BUILD_ID}")
    if(OpenMP_CXX_FOUND)
        # Link explicitly instead of relying on transitive BA usage
        # requirements: triangulation and mapping own OpenMP regions.
        target_link_libraries(photara_sfm PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(photara_sfm PUBLIC PHOTARA_HAS_OPENMP=1)
    endif()
    if(MSVC)
        target_compile_options(photara_sfm PRIVATE /W4 /permissive- /EHsc)
        if(PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_sfm PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(photara_sfm PRIVATE -Wall -Wextra -Wpedantic)
        if(PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_sfm PRIVATE -march=native)
        endif()
    endif()

    add_library(photara_mvs
        src/mvs/scene_build.cpp
        src/mvs/neighbors.cpp
        src/mvs/patchmatch.cpp
        src/mvs/subject_bounds.cpp
        src/mvs/fuse.cpp
        src/mvs/mesh.cpp
        src/mvs/mesh_cgal.cpp
        src/mvs/mesh_clean.cpp
        src/mvs/mesh_tsdf.cpp
        src/mvs/export.cpp
        src/mvs/mesh_handoff.cpp
        src/io/mesh.cpp  # PLY/OBJ stay in mvs/export; GLB interchange lives in io/
        src/mvs/densify.cpp)
    if(PHOTARA_ENABLE_CUDA)
        # Keep CUDA compilation isolated from image-codec targets whose
        # imported MSVC-only options (for example /EHsc) are invalid for nvcc.
        add_library(photara_mvs_cuda STATIC
            src/mvs/patchmatch_cuda.cu)
        target_compile_features(photara_mvs_cuda PUBLIC cxx_std_20)
        target_link_libraries(photara_mvs_cuda PUBLIC CUDA::cudart)
        if(MSVC)
            target_compile_options(photara_mvs_cuda PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,-EHsc>)
        endif()
        set_target_properties(photara_mvs_cuda PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
            POSITION_INDEPENDENT_CODE ON)
        target_link_libraries(photara_mvs PRIVATE photara_mvs_cuda)
        target_compile_definitions(photara_mvs PUBLIC
            PHOTARA_MVS_HAS_CUDA=1)
    endif()
    add_library(Photara::MVS ALIAS photara_mvs)
    target_include_directories(photara_mvs PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_compile_features(photara_mvs PUBLIC cxx_std_20)
    target_link_libraries(photara_mvs PUBLIC
        Photara::SfM
        Eigen3::Eigen
        Boost::headers)
    if(CGAL_FOUND)
        target_link_libraries(photara_mvs PUBLIC CGAL::CGAL)
        target_compile_definitions(photara_mvs PUBLIC PHOTARA_HAS_CGAL=1)
        message(STATUS "Enabling CGAL global Delaunay MVS meshing")
    else()
        message(WARNING
            "CGAL not found: default/high global MVS meshing is unavailable; "
            "splat TSDF meshing remains supported, but PAM and global "
            "Delaunay meshing require a CGAL-enabled build")
    endif()

    if(PHOTARA_ENABLE_SPLAT)
        include(PhotaraFindDeps)
        photara_find_webpzstd()
        find_package(ZLIB REQUIRED)
        if(NOT TARGET zstd::libzstd AND NOT TARGET zstd::libzstd_shared AND NOT TARGET zstd::libzstd_static)
            message(FATAL_ERROR "zstd target missing after photara_find_webpzstd()")
        endif()
        if(NOT TARGET WebP::webp)
            message(FATAL_ERROR "WebP::webp target missing after photara_find_webpzstd()")
        endif()
        set(PHOTARA_TENSOR_ENABLE_VULKAN ${PHOTARA_ENABLE_VULKAN_COMPUTE})
        set(PHOTARA_TENSOR_ENABLE_CUDA ${PHOTARA_ENABLE_CUDA})
        add_subdirectory(src/tensor)
        if(NOT TARGET photara_tensor::vulkan_runtime)
            set(SPLAT_DRENDER_ENABLE_VULKAN OFF)
        endif()
        add_subdirectory(
            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/drender"
            "${CMAKE_CURRENT_BINARY_DIR}/splat_drender")

        # Shared C++ entry points are always compiled. Each optional backend
        # contributes implementations only; disabling CUDA never requires nvcc.
        add_library(photara_splat_backends STATIC
            src/splat/training/focus_mask.cpp
            src/splat/render/visualize.cpp
            src/splat/training/training_dispatch.cpp
            src/splat/training/training_loss.cpp
            src/splat/training/ops.cpp
            src/splat/training/sh_adam_quant.cpp
            src/splat/training/appearance/ppisp.cpp
            src/splat/training/appearance/bilateral_grid.cpp
            src/splat/training/fused_ssim.cpp
            src/splat/mesh/pam_ops.cpp
            src/splat/training/sog_xt_training.cpp
            src/splat/training/densification/densify_photara_selection.cpp
            src/splat/training/densification/adc_ops.cpp
            src/splat/training/optimizer.cpp)
        target_include_directories(photara_splat_backends PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/splat)
        target_link_libraries(photara_splat_backends PUBLIC photara_tensor::photara_tensor PRIVATE Eigen3::Eigen)
        target_compile_features(photara_splat_backends PUBLIC cxx_std_20)
        set_target_properties(photara_splat_backends PROPERTIES POSITION_INDEPENDENT_CODE ON)
        if(PHOTARA_ENABLE_CUDA)
            target_sources(photara_splat_backends PRIVATE
                src/splat/training/sog_xt_training.cu
                src/splat/render/rasterizer.cu
                src/splat/mesh/pam_cuda.cu
                src/splat/training/sh_adam_quant.cu
                src/splat/training/cuda_ops.cu
                src/splat/training/training_loss_cuda.cu
                src/splat/training/optimizer_cuda.cu
                src/splat/training/densification/densify_photara_selection_cuda.cu
                src/splat/training/appearance/bilateral_grid.cu
                src/splat/training/appearance/ppisp.cu
                src/splat/render/cuda_vulkan_preview.cu
                src/splat/training/fused_ssim.cu
                src/splat/training/focus_mask.cu
                src/splat/render/visualize.cu)
            target_link_libraries(photara_splat_backends PUBLIC
                splat_drender::splat_drender
                CUDA::cudart)
            target_compile_definitions(photara_splat_backends PUBLIC PHOTARA_HAS_SPLAT=1 PHOTARA_HAS_CUDA_SPLAT=1)
            target_compile_options(photara_splat_backends PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr -use_fast_math>)
            # Match CPU nearest-neighbor distance ordering and field arithmetic.
            set_source_files_properties(src/splat/mesh/pam_cuda.cu PROPERTIES
                COMPILE_OPTIONS "--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false")
            set_target_properties(photara_splat_backends PROPERTIES
                CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
                CUDA_SEPARABLE_COMPILATION OFF
                POSITION_INDEPENDENT_CODE ON)

        else()
            target_sources(photara_splat_backends PRIVATE
                src/splat/render/cuda_vulkan_preview_unavailable.cpp)
        endif()

        find_package(nlohmann_json CONFIG REQUIRED)
        find_package(yaml-cpp CONFIG REQUIRED)
        add_library(photara_splat
            src/splat/render/rasterizer.cpp
            src/splat/dataset/colmap.cpp
            src/splat/dataset/dataset.cpp
            src/splat/dataset/dataset_nerfstudio.cpp
            src/splat/dataset/dataset_colmap.cpp
            src/splat/dataset/dataset_openmvs.cpp
            src/splat/dataset/dataset_reality_capture.cpp
            src/splat/training/densification/densification.cpp
            src/splat/training/densification/densify_photara.cpp
            src/splat/training/densification/densification_adc_plus.cpp
            src/splat/training/densification/densification_strategies.cpp
            src/splat/formats/formats.cpp
            src/splat/formats/sog/formats_sog_xt.cpp
            src/splat/training/sog_xt_finetune.cpp
            src/splat/formats/formats_glb.cpp
            src/splat/formats/formats_usdc.cpp
            src/splat/simplify.cpp
            src/splat/deployment.cpp
            src/splat/mesh/mesh.cpp
            src/splat/mesh/pam_mesh.cpp
            src/splat/dataset/training_data_loader.cpp
            src/splat/dataset/priors/prior.cpp
            src/splat/checkpoint.cpp
            src/splat/model_handoff.cpp
            src/splat/training/training_diagnostics.cpp
            src/splat/training/trainer.cpp)
        add_library(Photara::Splat ALIAS photara_splat)
        if(PHOTARA_ENABLE_USDC)
            include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/PhotaraUsd.cmake")
            target_link_libraries(photara_splat PRIVATE lightusd::next)
            target_compile_definitions(photara_splat PUBLIC PHOTARA_HAS_USDC=1)
        endif()
        target_include_directories(photara_splat
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:include>
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/src/splat)
        target_compile_features(photara_splat PUBLIC cxx_std_20)
        target_link_libraries(photara_splat PRIVATE nlohmann_json::nlohmann_json)
        if(TARGET yaml-cpp::yaml-cpp)
            target_link_libraries(photara_splat PRIVATE yaml-cpp::yaml-cpp)
        else()
            target_link_libraries(photara_splat PRIVATE yaml-cpp)
        endif()
        target_link_libraries(photara_splat PUBLIC
            Photara::MVS
            photara_splat_backends
            WebP::webp
            ZLIB::ZLIB
            zstd::libzstd)
        if(APPLE)
            # Resolve SOG-XT's WebP API before FreeImage (via MVS), which can
            # export an incompatible bundled encoder on macOS.
            set_property(TARGET photara_splat APPEND PROPERTY INTERFACE_LINK_LIBRARIES_DIRECT WebP::webp)
        endif()
        target_compile_definitions(photara_splat PUBLIC PHOTARA_HAS_SPLAT=1)
        if(TARGET Photara::Inference)
            target_sources(photara_splat PRIVATE src/splat/dataset/priors/prior_prepare.cpp)
            target_link_libraries(photara_splat PUBLIC Photara::Inference Photara::SAMCache)
            add_executable(photara_splat_prior_prepare src/tools/splat_prior_prepare.cpp)
            target_include_directories(photara_splat_prior_prepare PRIVATE src/splat)
            target_link_libraries(photara_splat_prior_prepare PRIVATE Photara::Splat Photara::Inference)
            if(WIN32)
                add_custom_command(TARGET photara_splat_prior_prepare POST_BUILD
                    COMMAND ${CMAKE_COMMAND}
                        "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_splat_prior_prepare>,|>"
                        "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_splat_prior_prepare>"
                        -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake" VERBATIM)
            endif()
        endif()
        if(TARGET splat_drender::vulkan)
            target_sources(photara_splat_backends PRIVATE
                src/splat/training/training_loss_vulkan.cpp
                src/splat/training/ops_vulkan.cpp
                src/splat/mesh/pam_ops_vulkan.cpp
                src/splat/training/sh_adam_quant_vulkan.cpp
                src/splat/training/optimizer_vulkan.cpp
                src/splat/training/appearance/colour_correction_vulkan.cpp
                src/splat/render/rasterizer_vulkan.cpp
                src/splat/render/geometry_vulkan.cpp
                src/splat/mesh/pam_vulkan.cpp
                src/splat/deployment_vulkan.cpp
                src/splat/training/sog_xt_training_vulkan.cpp
                src/splat/training/sog_xt_dispatch_vulkan.cpp
                src/splat/formats/sog/sog_vulkan.cpp
                src/splat/training/densification/adc_vulkan.cpp
                src/splat/render/visualize_points_vulkan.cpp
                src/splat/render/visualize_vulkan.cpp
                src/splat/training/focus_mask_vulkan.cpp)
            target_link_libraries(photara_splat_backends PUBLIC
                splat_drender::vulkan)
            if(PHOTARA_VK_DXC AND PHOTARA_VK_CMAKE_DIR)
                include("${PHOTARA_VK_CMAKE_DIR}/PhotaraVkShaders.cmake")
                photara_vk_embed_hlsl(
                    TARGET photara_splat_backends
                    SHADERS "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/adc_revised_noise.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/render/visualize_points.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/sog_xt_training.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/focus_mask.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/render/visualize_diagnostics.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/render/splat_geometry.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/mesh/pam_field.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/deployment.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/formats/sog/sog_cluster.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/photara_error_map.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/photara_detail_pair.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/photara_axis_split.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/photara_gumbel.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/adc_stats.hlsl"
                            "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/training/densification/adc_noise.hlsl"
                    PROFILE cs_6_0
                    ENV vulkan1.2
                    INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/splat"
                    OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/splat_vulkan")
            endif()
            add_executable(photara_vulkan_training_features_test EXCLUDE_FROM_ALL tests/vulkan_training_features_test.cpp)
            target_link_libraries(photara_vulkan_training_features_test PRIVATE Photara::Splat)
            if(BUILD_TESTING)
                add_test(NAME photara.splat.vulkan_training_features COMMAND photara_vulkan_training_features_test)
                set_tests_properties(photara.splat.vulkan_training_features PROPERTIES
                    FAIL_REGULAR_EXPRESSION "SYNC-HAZARD")
            endif()
            add_executable(photara_sog_xt_vulkan_test EXCLUDE_FROM_ALL tests/splat_formats_test.cpp)
            target_link_libraries(photara_sog_xt_vulkan_test PRIVATE Photara::Splat nlohmann_json::nlohmann_json)
            if(BUILD_TESTING)
                add_test(NAME photara.splat.sog_xt_vulkan_adaptation
                    COMMAND photara_sog_xt_vulkan_test --sog-xt-vulkan-training-only)
            endif()
            target_sources(photara_splat PRIVATE src/splat/training/photometric_loss.cpp)
            target_link_libraries(photara_splat PUBLIC splat_drender::vulkan)
        endif()
        if(OpenMP_CXX_FOUND)
            target_link_libraries(photara_splat PUBLIC OpenMP::OpenMP_CXX)
            target_compile_definitions(photara_splat PUBLIC PHOTARA_HAS_OPENMP=1)
        endif()
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(photara_mvs PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(photara_mvs PUBLIC PHOTARA_HAS_OPENMP=1)
    endif()
    if(MSVC)
        target_compile_options(photara_mvs PRIVATE /W4 /permissive- /EHsc)
        if(PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_mvs PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(photara_mvs PRIVATE -Wall -Wextra -Wpedantic)
        if(PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_mvs PRIVATE -march=native)
        endif()
    endif()

    if(PHOTARA_HAS_TEXTURE AND TARGET photara::render)
        add_library(photara_texture
            src/texture/bake.cpp
            src/texture/delight.cpp
            src/texture/export.cpp
            src/texture/mask.cpp
            src/texture/mesh_preview.cpp)
        add_library(Photara::Texture ALIAS photara_texture)
        target_include_directories(photara_texture PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>)
        target_compile_features(photara_texture PUBLIC cxx_std_20)
        target_link_libraries(photara_texture PUBLIC
            Photara::MVS
            photara::render)
        target_compile_definitions(photara_texture PUBLIC PHOTARA_HAS_TEXTURE=1)
        if(TARGET photara::mesh)
            target_link_libraries(photara_texture PRIVATE photara::mesh)
            target_compile_definitions(
                photara_texture PRIVATE PHOTARA_HAS_MESH_TOOLS=1)
        endif()
        file(TO_CMAKE_PATH "${PHOTARA_INTRINSIC_MODELS_DIR}"
            PHOTARA_INTRINSIC_MODELS_DIR)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/include/texture/paths.hpp.in"
            "${CMAKE_CURRENT_BINARY_DIR}/generated/texture/paths.hpp"
            @ONLY)
        target_include_directories(photara_texture PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}/generated")
        if(PHOTARA_HAS_ONNXRUNTIME AND TARGET onnxruntime::onnxruntime)
            target_link_libraries(photara_texture PRIVATE onnxruntime::onnxruntime)
            target_compile_definitions(photara_texture
                PRIVATE PHOTARA_HAS_ONNXRUNTIME=1)
            message(STATUS
                "Enabling texture baking + C++ ONNX Intrinsic delighter")
        else()
            message(STATUS
                "Enabling texture baking; delighter disabled until "
                "PHOTARA_ENABLE_ONNX=ON (stage_*.onnx + ORT)")
        endif()
        if(MSVC)
            target_compile_options(photara_texture PRIVATE /W4 /permissive- /EHsc)
            if(PHOTARA_ENABLE_NATIVE_ARCH)
                target_compile_options(photara_texture PRIVATE /arch:AVX2)
            endif()
        else()
            target_compile_options(photara_texture PRIVATE -Wall -Wextra -Wpedantic)
            if(PHOTARA_ENABLE_NATIVE_ARCH)
                target_compile_options(photara_texture PRIVATE -march=native)
            endif()
        endif()
        endif()
    endif()

    if(PHOTARA_BUILD_PYTHON)
        if(NOT TARGET photara_splat)
            message(FATAL_ERROR
                "PHOTARA_BUILD_PYTHON requires CUDA splat support")
        endif()
        find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            RESULT_VARIABLE _photara_nanobind_result
            OUTPUT_VARIABLE nanobind_ROOT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_photara_nanobind_result EQUAL 0)
            find_package(nanobind CONFIG QUIET)
        endif()
        if(NOT nanobind_FOUND)
            include(FetchContent)
            FetchContent_Declare(
                nanobind
                GIT_REPOSITORY https://github.com/wjakob/nanobind.git
                GIT_TAG v2.13.0
                GIT_SHALLOW TRUE)
            FetchContent_MakeAvailable(nanobind)
        endif()

        nanobind_add_module(
            photara_python
            NB_STATIC
            src/python/bindings.cpp)
        set_target_properties(photara_python PROPERTIES
            OUTPUT_NAME photara)
        target_link_libraries(photara_python PRIVATE
            Photara::SfM
            Photara::MVS
            Photara::Splat)
        target_compile_features(photara_python PRIVATE cxx_std_20)
        if(WIN32)
            add_custom_command(TARGET photara_python POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_python>
                    $<TARGET_FILE_DIR:photara_python>
                COMMAND_EXPAND_LISTS)
        endif()
        if(MSVC)
            target_compile_options(photara_python PRIVATE
                /W4 /permissive- /EHsc /bigobj)
        else()
            target_compile_options(photara_python PRIVATE
                -Wall -Wextra -Wpedantic)
        endif()
        if(PHOTARA_BUILD_TESTS)
            add_test(
                NAME photara.python.import
                COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_smoke.py"
                    "$<TARGET_FILE_DIR:photara_python>")
            add_test(NAME photara.python.api
                COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_api_test.py"
                    "$<TARGET_FILE_DIR:photara_python>")
            add_test(NAME photara.python.training
                COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_training_test.py"
                    "$<TARGET_FILE_DIR:photara_python>")
            set_tests_properties(photara.python.training PROPERTIES LABELS "gpu" TIMEOUT 180)
            set_tests_properties(photara.python.api photara.python.training PROPERTIES
                FAIL_REGULAR_EXPRESSION "cudaErrorCudartUnloading;nanobind: leaked")
            if(CGAL_FOUND)
                add_test(NAME photara.python.pam
                    COMMAND "${Python_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_pam_test.py"
                        "$<TARGET_FILE_DIR:photara_python>"
                        "${CMAKE_CURRENT_BINARY_DIR}/python-pam-validation")
                set_tests_properties(photara.python.pam PROPERTIES LABELS "gpu" TIMEOUT 180
                    FAIL_REGULAR_EXPRESSION "cudaErrorCudartUnloading;nanobind: leaked")
            endif()
            add_test(NAME photara.python.loader
                COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_loader_test.py")
            add_test(NAME photara.python.docs
                COMMAND "${Python_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/scripts/generate_api_reference.py" --check)
        endif()
    endif()

if(TARGET photara_features)
    add_library(photara_sam STATIC
        src/sam/language_detector.cpp
        src/sam/masks.cpp)
    add_library(Photara::SAM ALIAS photara_sam)
    target_link_libraries(photara_sam PUBLIC Photara::SAMCache PRIVATE Photara::SfM)
    target_include_directories(photara_sam PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(photara_sam PUBLIC cxx_std_20)
    if(PHOTARA_HAS_SAM)
        target_link_libraries(photara_sam PRIVATE photara_sam3)
        target_compile_definitions(photara_sam PRIVATE PHOTARA_HAS_SAM=1)
    endif()
    if(TARGET photara_inference)
        target_link_libraries(photara_sam PRIVATE Photara::Inference)
        target_compile_definitions(photara_sam PRIVATE PHOTARA_HAS_INFERENCE=1)
    endif()
    add_library(photara_cxxopts INTERFACE)
    add_library(cxxopts::cxxopts ALIAS photara_cxxopts)
    target_include_directories(photara_cxxopts INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cxxopts/include)

    add_executable(photara
        src/tools/reconstruct.cpp)
    target_link_libraries(photara PRIVATE Photara::MVS Photara::SAM cxxopts::cxxopts)
    if(PHOTARA_HAS_SAM)
        target_compile_definitions(photara PRIVATE PHOTARA_HAS_SAM=1)
    endif()
    if(TARGET photara_splat)
        target_link_libraries(photara PRIVATE Photara::Splat)
        target_compile_definitions(photara PRIVATE PHOTARA_HAS_SPLAT=1)
    endif()
    if(TARGET photara_texture)
        target_link_libraries(photara PRIVATE Photara::Texture)
        target_compile_definitions(photara PRIVATE PHOTARA_HAS_TEXTURE=1)
    endif()
    if(TARGET photara::mesh)
        target_link_libraries(photara PRIVATE photara::mesh)
        target_compile_definitions(
            photara PRIVATE PHOTARA_HAS_MESH_TOOLS=1)
    endif()
    if(WIN32)
        add_custom_command(TARGET photara POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:photara>
                $<TARGET_FILE_DIR:photara>
            COMMAND_EXPAND_LISTS)
    endif()

    if(PHOTARA_BUILD_STUDIO)
            find_package(Vulkan 1.2 REQUIRED)
            if(PHOTARA_ENABLE_AGENT_CONTROL)
                find_package(nlohmann_json CONFIG REQUIRED)
            endif()
            find_package(glfw3 CONFIG QUIET)
            if(NOT TARGET glfw)
                find_package(PkgConfig REQUIRED)
                pkg_check_modules(PHOTARA_GLFW IMPORTED_TARGET glfw3)
                if(NOT TARGET PkgConfig::PHOTARA_GLFW)
                    message(FATAL_ERROR
                        "glfw3 was not found. Install the glfw3 development "
                        "package (for example libglfw3-dev) or point CMake at "
                        "a glfw3Config.cmake via CMAKE_PREFIX_PATH.")
                endif()
                add_library(glfw ALIAS PkgConfig::PHOTARA_GLFW)
            endif()
            include(FetchContent)
            set(_photara_imgui_local)
            if(glfw3_DIR)
                get_filename_component(
                    _photara_vcpkg_root "${glfw3_DIR}/../../../.." ABSOLUTE)
                # DockSpace / DockBuilder live on the docking branch. Prefer a
                # local vcpkg docking tree when present so configure stays offline.
                file(GLOB _photara_imgui_local
                    "${_photara_vcpkg_root}/buildtrees/imgui/src/*docking*.clean")
            endif()
            if(_photara_imgui_local)
                list(GET _photara_imgui_local 0 _photara_imgui_source)
                FetchContent_Declare(photara_imgui
                    SOURCE_DIR "${_photara_imgui_source}")
            else()
                FetchContent_Declare(
                    photara_imgui
                    GIT_REPOSITORY https://github.com/ocornut/imgui.git
                    GIT_TAG v1.91.9-docking
                    GIT_SHALLOW TRUE)
            endif()
            FetchContent_MakeAvailable(photara_imgui)
            add_library(photara_imgui STATIC
                ${photara_imgui_SOURCE_DIR}/imgui.cpp
                ${photara_imgui_SOURCE_DIR}/imgui_draw.cpp
                ${photara_imgui_SOURCE_DIR}/imgui_tables.cpp
                ${photara_imgui_SOURCE_DIR}/imgui_widgets.cpp
                ${photara_imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
                ${photara_imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
            target_include_directories(photara_imgui PUBLIC
                ${photara_imgui_SOURCE_DIR}
                ${photara_imgui_SOURCE_DIR}/backends)
            target_link_libraries(photara_imgui PUBLIC
                Vulkan::Vulkan glfw)
            target_compile_features(photara_imgui PUBLIC cxx_std_20)

            set(PHOTARA_STUDIO_DIR
                "${CMAKE_CURRENT_SOURCE_DIR}/../apps/editor")
            add_subdirectory(
                "${CMAKE_CURRENT_SOURCE_DIR}/../apps/editor/splat_render"
                "${CMAKE_CURRENT_BINARY_DIR}/splat_render")
            add_executable(photara_studio
                ${PHOTARA_STUDIO_DIR}/app_commands.cpp
                ${PHOTARA_STUDIO_DIR}/cache_maintenance.cpp
                ${PHOTARA_STUDIO_DIR}/console_view.cpp
                ${PHOTARA_STUDIO_DIR}/file_dialogs.cpp
                ${PHOTARA_STUDIO_DIR}/i18n.cpp
                ${PHOTARA_STUDIO_DIR}/icons.cpp
                ${PHOTARA_STUDIO_DIR}/image_qa_view.cpp
                ${PHOTARA_STUDIO_DIR}/main.cpp
                ${PHOTARA_STUDIO_DIR}/mask_editor.cpp
                ${PHOTARA_STUDIO_DIR}/model_download.cpp
                ${PHOTARA_STUDIO_DIR}/moge_model.cpp
                ${PHOTARA_STUDIO_DIR}/pipeline.cpp
                ${PHOTARA_STUDIO_DIR}/prior_preview.cpp
                ${PHOTARA_STUDIO_DIR}/prior_preview_data.cpp
                ${PHOTARA_STUDIO_DIR}/sam_model.cpp
                ${PHOTARA_STUDIO_DIR}/sparse_view.cpp
                ${PHOTARA_STUDIO_DIR}/splat_edit.cpp
                ${PHOTARA_STUDIO_DIR}/theme.cpp
                ${PHOTARA_STUDIO_DIR}/ui_chrome.cpp
                ${PHOTARA_STUDIO_DIR}/ui_export.cpp
                ${PHOTARA_STUDIO_DIR}/ui_inspector.cpp
                ${PHOTARA_STUDIO_DIR}/ui_view_settings.cpp
                ${PHOTARA_STUDIO_DIR}/ui_preferences.cpp
                ${PHOTARA_STUDIO_DIR}/ui_scene.cpp
                ${PHOTARA_STUDIO_DIR}/ui_viewport.cpp
                ${PHOTARA_STUDIO_DIR}/ui_camera_path.cpp
                ${PHOTARA_STUDIO_DIR}/viewport_gizmo.cpp
                ${PHOTARA_STUDIO_DIR}/video_window.cpp
                ${PHOTARA_STUDIO_DIR}/vulkan_backend.cpp)
            if(PHOTARA_ENABLE_AGENT_CONTROL)
                target_sources(photara_studio PRIVATE
                    ${PHOTARA_STUDIO_DIR}/control/control_bus.cpp
                    ${PHOTARA_STUDIO_DIR}/control/control_commands.cpp
                    ${PHOTARA_STUDIO_DIR}/control/control_paths.cpp
                    ${PHOTARA_STUDIO_DIR}/control/control_server.cpp
                    ${PHOTARA_STUDIO_DIR}/control/control_state.cpp)
                target_link_libraries(photara_studio PRIVATE
                    nlohmann_json::nlohmann_json)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_CONTROL_ENABLED=1)
                if(WIN32)
                    target_link_libraries(photara_studio PRIVATE ws2_32)
                endif()
            endif()
            if(WIN32)
                # Launch Studio as a GUI application without allocating a console.
                set_target_properties(photara_studio PROPERTIES WIN32_EXECUTABLE TRUE)
                if(MSVC)
                    # Keep the existing main(argc, argv) and CRT argument handling.
                    target_link_options(photara_studio PRIVATE /ENTRY:mainCRTStartup)
                endif()
                get_filename_component(_photara_studio_icon
                    "${CMAKE_CURRENT_SOURCE_DIR}/../apps/icons/icon.ico"
                    ABSOLUTE)
                file(TO_CMAKE_PATH
                    "${_photara_studio_icon}" PHOTARA_STUDIO_ICON)
                configure_file(
                    "${PHOTARA_STUDIO_DIR}/photara_studio.rc.in"
                    "${CMAKE_CURRENT_BINARY_DIR}/photara_studio.rc"
                    @ONLY)
                target_sources(photara_studio PRIVATE
                    "${CMAKE_CURRENT_BINARY_DIR}/photara_studio.rc")
                set_source_files_properties(
                    "${CMAKE_CURRENT_BINARY_DIR}/photara_studio.rc"
                    PROPERTIES OBJECT_DEPENDS "${_photara_studio_icon}")
            endif()
            target_include_directories(photara_studio PRIVATE
                ${PHOTARA_STUDIO_DIR})
            target_link_libraries(photara_studio PRIVATE
                photara_imgui Photara::SfM Photara::Splat Photara::SAM
                photara::splat_render photara_vk::photara_vk
                Vulkan::Vulkan glfw)
            if(PHOTARA_HAS_TEXTURE AND TARGET Photara::Texture)
                target_link_libraries(photara_studio PRIVATE Photara::Texture)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_HAS_TEXTURE=1)
            endif()
            if(WIN32)
                # Native folder picker (IFileOpenDialog) and Explorer reveal.
                target_link_libraries(photara_studio PRIVATE ole32 shell32)
            endif()
            target_compile_features(photara_studio PRIVATE cxx_std_20)
            # Offline camera-path reconstruction demonstrations, without opening Studio.
            add_executable(photara_camera_demo
                ${PHOTARA_STUDIO_DIR}/camera_demo.cpp
                ${PHOTARA_STUDIO_DIR}/sparse_view.cpp
                ${PHOTARA_STUDIO_DIR}/theme.cpp
                ${PHOTARA_STUDIO_DIR}/i18n.cpp)
            target_include_directories(photara_camera_demo PRIVATE ${PHOTARA_STUDIO_DIR})
            get_target_property(_camera_demo_libraries photara_studio LINK_LIBRARIES)
            target_link_libraries(photara_camera_demo PRIVATE ${_camera_demo_libraries})
            target_compile_features(photara_camera_demo PRIVATE cxx_std_20)
            if(MSVC)
                target_compile_options(photara_camera_demo PRIVATE /utf-8 /openmp)
            endif()
            if(MSVC)
                target_compile_options(photara_studio PRIVATE /utf-8)
            endif()
            if(PHOTARA_HAS_SAM)
                target_compile_definitions(photara_studio PRIVATE PHOTARA_HAS_SAM=1)
                # The mask editor runs SAM in-process for batch generation and
                # single-image re-runs instead of spawning the CLI.
                target_link_libraries(photara_studio PRIVATE Photara::SAM)
            endif()
            if(PHOTARA_ENABLE_CUDA)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_STUDIO_BA_CUDA=1)
            endif()
            if(PHOTARA_HAS_VULKAN_BA)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_STUDIO_BA_VULKAN=1)
            endif()
            if(TARGET splat_drender::vulkan)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_STUDIO_VULKAN_TRAINING=1)
            endif()
            if(PHOTARA_HAS_SAM AND GGML_CUDA)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_STUDIO_SAM_CUDA=1)
            endif()
            if(PHOTARA_HAS_SAM AND GGML_VULKAN)
                target_compile_definitions(photara_studio PRIVATE
                    PHOTARA_STUDIO_SAM_VULKAN=1)
            endif()
            target_compile_definitions(photara_studio PRIVATE
                PHOTARA_CLI_FILENAME="$<TARGET_FILE_NAME:photara>")
            add_dependencies(photara_studio photara)
            add_custom_command(TARGET photara_studio POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:photara_studio>/licenses"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_SOURCE_DIR}/licenses/MoGe-LICENSE.txt"
                    "$<TARGET_FILE_DIR:photara_studio>/licenses/MoGe-LICENSE.txt"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
                    "$<TARGET_FILE_DIR:photara_studio>/THIRD_PARTY_NOTICES.md"
                VERBATIM)
            add_custom_command(TARGET photara_studio POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_CURRENT_SOURCE_DIR}/../apps/icons/icon.png"
                    "$<TARGET_FILE_DIR:photara_studio>/icon.png")
            if(WIN32)
                add_custom_command(TARGET photara_studio POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_studio>
                        $<TARGET_FILE_DIR:photara_studio>
                    COMMAND_EXPAND_LISTS)
            endif()
    endif()
endif()

if(PHOTARA_ENABLE_AGENT_CONTROL)
    find_package(nlohmann_json CONFIG REQUIRED)
    add_executable(photara_ctl
        ${CMAKE_CURRENT_SOURCE_DIR}/../apps/ctl/photara_ctl.cpp)
    target_include_directories(photara_ctl PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../apps/editor)
    target_link_libraries(photara_ctl PRIVATE nlohmann_json::nlohmann_json)
    target_compile_features(photara_ctl PRIVATE cxx_std_20)
    set_target_properties(photara_ctl PROPERTIES OUTPUT_NAME photara-ctl)
    if(WIN32)
        target_link_libraries(photara_ctl PRIVATE ws2_32)
    endif()
    if(MSVC)
        target_compile_options(photara_ctl PRIVATE /utf-8)
    endif()
endif()

if(PHOTARA_BUILD_BENCHMARKS)
    add_executable(photara_ba_benchmark src/tools/ba_benchmark.cpp)
    target_link_libraries(photara_ba_benchmark PRIVATE Photara::BA)
    if(PHOTARA_HAS_VULKAN_BA AND PHOTARA_ENABLE_CUDA)
        add_executable(
            photara_bearing_backend_benchmark
            src/tools/bearing_backend_benchmark.cpp)
        target_link_libraries(
            photara_bearing_backend_benchmark PRIVATE Photara::BA)
    endif()
    if(TARGET photara_features)
        add_executable(photara_features_match src/tools/features_match.cpp)
        target_link_libraries(photara_features_match PRIVATE Photara::Features)
        if(PHOTARA_ENABLE_CUDA)
            add_executable(photara_cuda_sift_benchmark
                src/tools/cuda_sift_benchmark.cpp)
            target_link_libraries(photara_cuda_sift_benchmark PRIVATE
                Photara::Features CUDA::cudart)
            add_executable(photara_cpu_sift_parity tests/cpu_sift_parity.cpp)
            target_link_libraries(photara_cpu_sift_parity PRIVATE Photara::Features)
            target_compile_features(photara_cpu_sift_parity PRIVATE cxx_std_20)
            if(WIN32)
                add_custom_command(TARGET photara_cpu_sift_parity POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_cpu_sift_parity>
                        $<TARGET_FILE_DIR:photara_cpu_sift_parity>
                    COMMAND_EXPAND_LISTS)
            endif()
        endif()
        if(WIN32)
            add_custom_command(TARGET photara_features_match POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_features_match>
                    $<TARGET_FILE_DIR:photara_features_match>
                COMMAND_EXPAND_LISTS)
        endif()
        add_executable(photara_pair_verify src/tools/pair_verify.cpp)
        add_executable(photara_sfm_realign src/tools/sfm_realign.cpp)
        add_executable(photara_sfm_refine src/tools/sfm_refine_reconstruction.cpp)
        target_link_libraries(photara_sfm_refine PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(TARGET photara_sfm_refine POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_sfm_refine>
                    $<TARGET_FILE_DIR:photara_sfm_refine>
                COMMAND_EXPAND_LISTS)
        endif()
        add_executable(photara_sfm_match_benchmark src/tools/sfm_match_benchmark.cpp)
        add_executable(photara_sfm_positioning_benchmark src/tools/sfm_positioning_benchmark.cpp)
        add_executable(photara_sfm_reconstruction_benchmark src/tools/sfm_reconstruction_benchmark.cpp)
        target_link_libraries(photara_sfm_reconstruction_benchmark PRIVATE Photara::SfM)
        add_executable(photara_sfm_position_diagnostics src/tools/sfm_position_diagnostics.cpp)
        target_link_libraries(photara_sfm_position_diagnostics PRIVATE Photara::SfM)
        add_executable(photara_sfm_position_recovery_probe src/tools/sfm_position_recovery_probe.cpp)
        target_link_libraries(photara_sfm_position_recovery_probe PRIVATE Photara::SfM)
        add_executable(photara_sfm_stable_resection_probe src/tools/sfm_stable_resection_probe.cpp)
        target_link_libraries(photara_sfm_stable_resection_probe PRIVATE Photara::SfM)
        # Experimental Eigen/Ceres code must match the SfM/BA Eigen ABI.
        if(MSVC AND PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_sfm_stable_resection_probe PRIVATE /arch:AVX2)
        endif()
        if(WIN32)
            foreach(_sfm_tool photara_sfm_reconstruction_benchmark photara_sfm_position_diagnostics photara_sfm_position_recovery_probe photara_sfm_stable_resection_probe)
                add_custom_command(TARGET ${_sfm_tool} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:${_sfm_tool}>
                        $<TARGET_FILE_DIR:${_sfm_tool}>
                    COMMAND_EXPAND_LISTS)
            endforeach()
        endif()
        add_executable(photara_sfm_feature_compare
            src/tools/sfm_feature_compare.cpp)
        target_link_libraries(photara_sfm_feature_compare PRIVATE Photara::SfM)
        if(TARGET photara_splat)
            add_executable(photara_sfm_reference_eval
                src/tools/sfm_reference_eval.cpp)
            target_link_libraries(photara_sfm_reference_eval PRIVATE
                Photara::SfM Photara::Splat)
        endif()
        target_link_libraries(photara_sfm_positioning_benchmark PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(TARGET photara_sfm_positioning_benchmark POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_sfm_positioning_benchmark>
                    $<TARGET_FILE_DIR:photara_sfm_positioning_benchmark>
                COMMAND_EXPAND_LISTS)
        endif()
        target_link_libraries(photara_sfm_match_benchmark PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(TARGET photara_sfm_match_benchmark POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_sfm_match_benchmark>
                    $<TARGET_FILE_DIR:photara_sfm_match_benchmark>
                COMMAND_EXPAND_LISTS)
        endif()
        target_link_libraries(photara_sfm_realign PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(TARGET photara_sfm_realign POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_sfm_realign>
                    $<TARGET_FILE_DIR:photara_sfm_realign>
                COMMAND_EXPAND_LISTS)
        endif()
        target_link_libraries(photara_pair_verify PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(TARGET photara_pair_verify POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_pair_verify>
                    $<TARGET_FILE_DIR:photara_pair_verify>
                COMMAND_EXPAND_LISTS)
        endif()
        add_executable(
            photara_triangulation_benchmark
            src/tools/triangulation_benchmark.cpp)
        target_link_libraries(
            photara_triangulation_benchmark PRIVATE Photara::SfM)
        if(WIN32)
            add_custom_command(
                TARGET photara_triangulation_benchmark POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_triangulation_benchmark>
                    $<TARGET_FILE_DIR:photara_triangulation_benchmark>
                COMMAND_EXPAND_LISTS)
        endif()
        if(TARGET photara_splat)
            add_executable(photara_mvs_compare src/tools/mvs_compare.cpp)
            target_link_libraries(photara_mvs_compare PRIVATE
                Photara::Splat Photara::MVS)
        endif()
    endif()
    photara_exclude_from_default(
        photara_ba_benchmark
        photara_bearing_backend_benchmark
        photara_features_match
        photara_cuda_sift_benchmark
        photara_cpu_sift_parity
        photara_pair_verify
        photara_sfm_realign
        photara_sfm_refine
        photara_sfm_match_benchmark
        photara_sfm_positioning_benchmark
        photara_sfm_reconstruction_benchmark
        photara_sfm_position_diagnostics
        photara_sfm_position_recovery_probe
        photara_sfm_stable_resection_probe
        photara_sfm_feature_compare
        photara_sfm_reference_eval
        photara_triangulation_benchmark
        photara_mvs_compare)
endif()

if(PHOTARA_BUILD_TESTS AND BUILD_TESTING)
    get_property(_photara_targets_before_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    add_custom_target(photara_tests)
    if(TARGET photara_vk_test)
        add_dependencies(photara_tests photara_vk_test)
    endif()
    if(TARGET photara_vulkan_features_test)
        add_dependencies(photara_tests photara_vulkan_features_test)
    endif()
    add_executable(photara_model_import_test tests/model_import_test.cpp)
    target_include_directories(photara_model_import_test PRIVATE ../apps/editor)
    target_compile_features(photara_model_import_test PRIVATE cxx_std_20)
    add_test(NAME photara.studio.model_import COMMAND photara_model_import_test)
    photara_exclude_from_default(photara_model_import_test)
    add_dependencies(photara_tests photara_model_import_test)
    if(TARGET photara_studio)
        get_target_property(_session_sources photara_studio SOURCES)
        list(FILTER _session_sources EXCLUDE REGEX "(main\\.cpp|\\.rc)$")
        get_target_property(_session_links photara_studio LINK_LIBRARIES)
        get_target_property(_session_definitions photara_studio COMPILE_DEFINITIONS)
        if(PHOTARA_ENABLE_AGENT_CONTROL)
            add_executable(photara_studio_control_test tests/studio_control_test.cpp ${_session_sources})
            target_include_directories(photara_studio_control_test PRIVATE ${PHOTARA_STUDIO_DIR})
            target_link_libraries(photara_studio_control_test PRIVATE ${_session_links})
            target_compile_features(photara_studio_control_test PRIVATE cxx_std_20)
            if(_session_definitions)
                target_compile_definitions(photara_studio_control_test PRIVATE ${_session_definitions})
            endif()
            if(MSVC)
                target_compile_options(photara_studio_control_test PRIVATE /utf-8)
            endif()
            add_test(NAME photara.studio.control COMMAND photara_studio_control_test)
            set_tests_properties(photara.studio.control PROPERTIES TIMEOUT 45)
            find_package(Python3 COMPONENTS Interpreter QUIET)
            if(Python3_Interpreter_FOUND)
                add_test(NAME photara.studio.control_cli
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_agent_control_cli.py"
                        "$<TARGET_FILE:photara_ctl>")
                set_tests_properties(photara.studio.control_cli PROPERTIES TIMEOUT 30)
            endif()
            photara_exclude_from_default(photara_studio_control_test)
            add_dependencies(photara_tests photara_studio_control_test)
        endif()
        add_executable(photara_gaussian_session_test tests/gaussian_session_test.cpp ${_session_sources})
        target_include_directories(photara_gaussian_session_test PRIVATE ${PHOTARA_STUDIO_DIR})
        target_link_libraries(photara_gaussian_session_test PRIVATE ${_session_links})
        target_compile_features(photara_gaussian_session_test PRIVATE cxx_std_20)
        if(_session_definitions)
            target_compile_definitions(photara_gaussian_session_test PRIVATE ${_session_definitions})
        endif()
        if(MSVC)
            target_compile_options(photara_gaussian_session_test PRIVATE /utf-8)
        endif()
        add_test(NAME photara.studio.gaussian_session COMMAND photara_gaussian_session_test)
        add_test(NAME photara.studio.inspector_workflow COMMAND photara_gaussian_session_test --inspector-only)
        add_test(NAME photara.studio.lasso COMMAND photara_gaussian_session_test --lasso-only)
        add_test(NAME photara.studio.view_shortcuts COMMAND photara_gaussian_session_test --view-shortcuts-only)
        add_test(NAME photara.studio.gaussian_session_vulkan COMMAND photara_gaussian_session_test --vulkan)
        set_tests_properties(photara.studio.gaussian_session_vulkan PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
        set_tests_properties(photara.studio.gaussian_session PROPERTIES TIMEOUT 30)
        photara_exclude_from_default(photara_gaussian_session_test)
        add_dependencies(photara_tests photara_gaussian_session_test)
        add_executable(photara_mesh_preview_test
            tests/mesh_preview_test.cpp
            ${PHOTARA_STUDIO_DIR}/sparse_view.cpp
            ${PHOTARA_STUDIO_DIR}/vulkan_backend.cpp
            ${PHOTARA_STUDIO_DIR}/theme.cpp
            ${PHOTARA_STUDIO_DIR}/i18n.cpp)
        target_include_directories(photara_mesh_preview_test PRIVATE ${PHOTARA_STUDIO_DIR})
        target_link_libraries(photara_mesh_preview_test PRIVATE
            photara_imgui Photara::SfM Photara::Splat Vulkan::Vulkan glfw photara_vk::photara_vk)
        target_compile_features(photara_mesh_preview_test PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(photara_mesh_preview_test PRIVATE /utf-8)
        endif()
        add_test(NAME photara.studio.mesh_preview COMMAND photara_mesh_preview_test)
        add_test(NAME photara.studio.mesh_preview_vulkan COMMAND photara_mesh_preview_test --vulkan)
        set_tests_properties(photara.studio.mesh_preview_vulkan PROPERTIES SKIP_RETURN_CODE 77)
        photara_exclude_from_default(photara_mesh_preview_test)
        add_dependencies(photara_tests photara_mesh_preview_test)
    endif()
    add_executable(photara_sam_model_cache_test tests/sam_model_cache_test.cpp)
    target_link_libraries(photara_sam_model_cache_test PRIVATE Photara::SAMCache)
    add_test(NAME photara.sam.model_cache COMMAND photara_sam_model_cache_test)
    photara_exclude_from_default(photara_sam_model_cache_test)
    add_dependencies(photara_tests photara_sam_model_cache_test)
    if(PHOTARA_HAS_SAM AND TARGET photara_inference)
        if(PHOTARA_BUILD_BENCHMARKS)
            add_executable(photara_sam_masks_smoke tests/sam_masks_smoke.cpp)
            target_link_libraries(photara_sam_masks_smoke PRIVATE Photara::SAM Photara::SfM)
            photara_exclude_from_default(photara_sam_masks_smoke)
        endif()
    endif()
    if(TARGET photara_inference)
        add_executable(photara_inference_test tests/inference/inference_test.cpp)
        target_include_directories(photara_inference_test PRIVATE src/inference)
        target_link_libraries(photara_inference_test PRIVATE Photara::Inference ggml)
        if(WIN32)
            add_custom_command(TARGET photara_inference_test POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_inference_test>,|>"
                    "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_inference_test>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                VERBATIM)
        endif()
        add_test(NAME photara.inference.contracts COMMAND photara_inference_test)
        add_test(NAME photara.inference.vulkan COMMAND photara_inference_test --vulkan)
        set_tests_properties(photara.inference.vulkan PROPERTIES SKIP_RETURN_CODE 77)
        photara_exclude_from_default(photara_inference_test)
        add_dependencies(photara_tests photara_inference_test)

        if(PHOTARA_BUILD_BENCHMARKS)
            add_executable(photara_grounding_dino_smoke
                tests/inference/grounding_dino_smoke.cpp)
            target_link_libraries(photara_grounding_dino_smoke PRIVATE
                Photara::Inference ggml)
            target_compile_features(
                photara_grounding_dino_smoke PRIVATE cxx_std_20)
            photara_exclude_from_default(photara_grounding_dino_smoke)
            # Manual real-checkpoint gate; never downloads model files via ctest.
            add_executable(photara_moge_weights_test tests/inference/moge_weights_test.cpp)
            target_include_directories(photara_moge_weights_test PRIVATE src/inference)
            target_link_libraries(photara_moge_weights_test PRIVATE Photara::Inference ggml)
            if(WIN32)
                add_custom_command(TARGET photara_moge_weights_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND}
                        "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_weights_test>,|>"
                        "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_weights_test>"
                        -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                    VERBATIM)
            endif()
            photara_exclude_from_default(photara_moge_weights_test)
            add_executable(photara_moge_encoder_test tests/inference/moge_encoder_test.cpp)
            target_include_directories(photara_moge_encoder_test PRIVATE src/inference)
            target_link_libraries(photara_moge_encoder_test PRIVATE Photara::Inference ggml)
            if(WIN32)
                add_custom_command(TARGET photara_moge_encoder_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND}
                        "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_encoder_test>,|>"
                        "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_encoder_test>"
                        -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                    VERBATIM)
            endif()
            photara_exclude_from_default(photara_moge_encoder_test)
            add_executable(photara_moge_decoder_test tests/inference/moge_decoder_test.cpp)
            target_include_directories(photara_moge_decoder_test PRIVATE src/inference)
            target_link_libraries(photara_moge_decoder_test PRIVATE Photara::Inference ggml)
            if(WIN32)
                add_custom_command(TARGET photara_moge_decoder_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND}
                        "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_decoder_test>,|>"
                        "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_decoder_test>"
                        -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                    VERBATIM)
            endif()
            photara_exclude_from_default(photara_moge_decoder_test)
        endif()
        add_executable(photara_moge_geometry_test tests/inference/moge_geometry_test.cpp)
        target_include_directories(photara_moge_geometry_test PRIVATE src/inference)
        target_link_libraries(photara_moge_geometry_test PRIVATE Photara::Inference ggml)
        if(WIN32)
            add_custom_command(TARGET photara_moge_geometry_test POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_geometry_test>,|>"
                    "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_geometry_test>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                VERBATIM)
        endif()
        add_test(NAME photara.inference.moge_geometry COMMAND photara_moge_geometry_test)
        if(TARGET photara_vk AND PHOTARA_VK_DXC AND PHOTARA_VK_CMAKE_DIR)
            add_test(NAME photara.inference.moge_geometry_vulkan COMMAND photara_moge_geometry_test --vulkan)
        endif()
        photara_exclude_from_default(photara_moge_geometry_test)
        add_dependencies(photara_tests photara_moge_geometry_test)
        if(PHOTARA_BUILD_BENCHMARKS)
            add_executable(photara_moge_postprocess_compare tests/inference/moge_postprocess_compare.cpp)
            target_include_directories(photara_moge_postprocess_compare PRIVATE src/inference)
            target_link_libraries(photara_moge_postprocess_compare PRIVATE Photara::Inference ggml)
            if(WIN32)
                add_custom_command(TARGET photara_moge_postprocess_compare POST_BUILD
                    COMMAND ${CMAKE_COMMAND}
                        "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_postprocess_compare>,|>"
                        "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_postprocess_compare>"
                        -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                    VERBATIM)
            endif()
            photara_exclude_from_default(photara_moge_postprocess_compare)
        endif()
        add_executable(photara_moge_predict_test tests/inference/moge_predict_test.cpp)
        target_include_directories(photara_moge_predict_test PRIVATE src/inference)
        target_link_libraries(photara_moge_predict_test PRIVATE Photara::Inference ggml)
        if(WIN32)
            add_custom_command(TARGET photara_moge_predict_test POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_moge_predict_test>,|>"
                    "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_moge_predict_test>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
                VERBATIM)
        endif()
        add_test(NAME photara.inference.moge_preprocess COMMAND photara_moge_predict_test --contracts)
        photara_exclude_from_default(photara_moge_predict_test)
        add_dependencies(photara_tests photara_moge_predict_test)
    endif()
    if(PHOTARA_ENABLE_CUDA AND TARGET Ceres::ceres)
        add_executable(photara_bearing_cuda_test tests/bearing_cuda_test.cpp)
        target_link_libraries(photara_bearing_cuda_test PRIVATE Photara::BA Ceres::ceres)
        if(WIN32)
            add_custom_command(TARGET photara_bearing_cuda_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_bearing_cuda_test>
                    $<TARGET_FILE_DIR:photara_bearing_cuda_test> COMMAND_EXPAND_LISTS)
        endif()
        add_test(NAME photara.bearing_cuda COMMAND photara_bearing_cuda_test)
    endif()
    if(PHOTARA_HAS_VULKAN_BA AND TARGET Ceres::ceres)
        add_executable(photara_bearing_vulkan_test tests/bearing_vulkan_test.cpp)
        target_link_libraries(photara_bearing_vulkan_test PRIVATE Photara::BA Ceres::ceres)
        if(WIN32)
            add_custom_command(TARGET photara_bearing_vulkan_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_bearing_vulkan_test>
                    $<TARGET_FILE_DIR:photara_bearing_vulkan_test> COMMAND_EXPAND_LISTS)
        endif()
        add_test(NAME photara.bearing.vulkan COMMAND photara_bearing_vulkan_test)
    endif()
    add_executable(photara_ba_test tests/ba_optimizer_test.cpp)
    target_link_libraries(photara_ba_test PRIVATE Photara::BA)
    add_test(NAME photara.ba.optimizer COMMAND photara_ba_test)
    add_executable(photara_thread_pool_test tests/thread_pool_test.cpp)
    target_link_libraries(photara_thread_pool_test PRIVATE Photara::BA)
    add_test(NAME photara.parallel.thread_pool COMMAND photara_thread_pool_test)
    add_executable(photara_logging_test tests/logging_test.cpp)
    target_link_libraries(photara_logging_test PRIVATE Photara::BA)
    add_test(NAME photara.core.logging COMMAND photara_logging_test)
    if(TARGET photara_splat)
        add_executable(photara_nerfstudio_dataset_test tests/nerfstudio_dataset_test.cpp)
        target_link_libraries(photara_nerfstudio_dataset_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.nerfstudio_dataset COMMAND photara_nerfstudio_dataset_test)
        add_executable(photara_splat_backend_dispatch_test tests/splat_backend_dispatch_test.cpp)
        target_link_libraries(photara_splat_backend_dispatch_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.backend_dispatch COMMAND photara_splat_backend_dispatch_test)
        if(TARGET splat_drender::vulkan)
            add_test(NAME photara.splat.backend_dispatch_vulkan
                COMMAND photara_splat_backend_dispatch_test --vulkan)
        endif()
        if(PHOTARA_ENABLE_CUDA)
            add_test(NAME photara.splat.backend_dispatch_cuda
                COMMAND photara_splat_backend_dispatch_test --cuda)
        endif()
        add_executable(photara_splat_prior_test tests/splat_prior_test.cpp)
        target_include_directories(photara_splat_prior_test PRIVATE src/splat)
        target_link_libraries(photara_splat_prior_test PRIVATE Photara::Splat)
        if(WIN32)
            add_custom_command(TARGET photara_splat_prior_test POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    "-DPHOTARA_RUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:photara_splat_prior_test>,|>"
                    "-DPHOTARA_RUNTIME_DESTINATION=$<TARGET_FILE_DIR:photara_splat_prior_test>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake" VERBATIM)
        endif()
        add_test(NAME photara.splat.ai_prior COMMAND photara_splat_prior_test)
        if(PHOTARA_ENABLE_VULKAN_COMPUTE)
            add_test(NAME photara.splat.ai_prior_vulkan COMMAND photara_splat_prior_test --vulkan)
        endif()
        add_executable(photara_splat_checkpoint_test tests/splat_checkpoint_test.cpp)
        target_link_libraries(photara_splat_checkpoint_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.checkpoint COMMAND photara_splat_checkpoint_test)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND AND TARGET photara)
            add_test(NAME photara.splat.backend_layering
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/splat_backend_layering_test.py")
            add_test(NAME photara.splat.process_resume
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/training_resume_process_test.py"
                    $<TARGET_FILE:photara>)
            set_tests_properties(photara.splat.process_resume PROPERTIES TIMEOUT 150)
            add_test(NAME photara.splat.mode_objectives
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/training_mode_process_test.py"
                    $<TARGET_FILE:photara>)
            set_tests_properties(photara.splat.mode_objectives PROPERTIES TIMEOUT 150)
            if(PHOTARA_ENABLE_VULKAN_COMPUTE)
                add_test(NAME photara.splat.mode_objectives_vulkan
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/training_mode_process_test.py"
                        $<TARGET_FILE:photara> --backend vulkan)
                set_tests_properties(photara.splat.mode_objectives_vulkan PROPERTIES TIMEOUT 150)
            endif()
        endif()
        if(PHOTARA_ENABLE_VULKAN_COMPUTE)
            add_test(NAME photara.splat.checkpoint_vulkan COMMAND photara_splat_checkpoint_test --vulkan)
        endif()
        add_executable(photara_splat_gut_test tests/splat_gut_test.cpp)
        target_link_libraries(photara_splat_gut_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.gut COMMAND photara_splat_gut_test)
        if(WIN32)
            add_custom_command(TARGET photara_splat_gut_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_splat_gut_test>
                    $<TARGET_FILE_DIR:photara_splat_gut_test> COMMAND_EXPAND_LISTS)
        endif()
        add_executable(photara_preview_sidecar_test tests/preview_sidecar_test.cpp)
        target_link_libraries(photara_preview_sidecar_test PRIVATE Photara::Splat)
        target_compile_features(photara_preview_sidecar_test PRIVATE cxx_std_20)
        add_test(NAME photara.splat.preview_sidecar COMMAND photara_preview_sidecar_test)
        photara_exclude_from_default(photara_preview_sidecar_test)
        add_dependencies(photara_tests photara_preview_sidecar_test)
        add_executable(photara_splat_test tests/splat_test.cpp)
        if(PHOTARA_ENABLE_CUDA)
            add_executable(photara_splat_densify_photara_selection_test tests/splat_densify_photara_cuda_selection_test.cpp)
            target_link_libraries(photara_splat_densify_photara_selection_test PRIVATE Photara::Splat)
            add_test(NAME photara.splat.densify_photara_selection COMMAND photara_splat_densify_photara_selection_test)
            if(WIN32)
                add_custom_command(TARGET photara_splat_densify_photara_selection_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_splat_densify_photara_selection_test>
                        $<TARGET_FILE_DIR:photara_splat_densify_photara_selection_test> COMMAND_EXPAND_LISTS)
            endif()
            add_executable(photara_splat_cuda_frontend_test tests/splat_cuda_frontend_test.cpp)
            target_link_libraries(photara_splat_cuda_frontend_test PRIVATE Photara::Splat)
            add_test(NAME photara.splat.cuda_frontend COMMAND photara_splat_cuda_frontend_test)
            if(WIN32)
                add_custom_command(TARGET photara_splat_cuda_frontend_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_splat_cuda_frontend_test>
                        $<TARGET_FILE_DIR:photara_splat_cuda_frontend_test> COMMAND_EXPAND_LISTS)
            endif()
        endif()
        add_executable(photara_splat_formats_test tests/splat_formats_test.cpp)
        target_link_libraries(photara_splat_formats_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.formats COMMAND photara_splat_formats_test)
        if(TARGET splat_drender::vulkan)
            add_test(NAME photara.splat.formats_vulkan COMMAND photara_splat_formats_test --vulkan)
            set_tests_properties(photara.splat.formats_vulkan PROPERTIES TIMEOUT 180)
        endif()
        if(WIN32)
            add_custom_command(TARGET photara_splat_formats_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_splat_formats_test>
                    $<TARGET_FILE_DIR:photara_splat_formats_test> COMMAND_EXPAND_LISTS)
        endif()
        add_executable(photara_model_handoff_test tests/model_handoff_test.cpp)
        target_link_libraries(photara_model_handoff_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.model_handoff COMMAND photara_model_handoff_test)
        set_tests_properties(photara.splat.model_handoff PROPERTIES TIMEOUT 60)
        if(WIN32)
            add_custom_command(TARGET photara_model_handoff_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_model_handoff_test>
                    $<TARGET_FILE_DIR:photara_model_handoff_test> COMMAND_EXPAND_LISTS)
        endif()
        if(PHOTARA_ENABLE_USDC)
            add_executable(photara_splat_usdc_test tests/splat_usdc_test.cpp)
            target_link_libraries(photara_splat_usdc_test PRIVATE Photara::Splat)
            add_test(NAME photara.splat.usdc COMMAND photara_splat_usdc_test)
            if(WIN32)
                add_custom_command(TARGET photara_splat_usdc_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_splat_usdc_test>
                        $<TARGET_FILE_DIR:photara_splat_usdc_test> COMMAND_EXPAND_LISTS)
            endif()
        endif()
        add_executable(photara_splat_deployment_test tests/splat_deployment_test.cpp)
        target_link_libraries(photara_splat_deployment_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.deployment COMMAND photara_splat_deployment_test)
        if(TARGET splat_drender::vulkan)
            add_test(NAME photara.splat.deployment_vulkan COMMAND photara_splat_deployment_test --vulkan)
        endif()
        if(WIN32)
            add_custom_command(TARGET photara_splat_deployment_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_splat_deployment_test>
                    $<TARGET_FILE_DIR:photara_splat_deployment_test> COMMAND_EXPAND_LISTS)
        endif()
        add_executable(photara_splat_merge_test tests/splat_merge_test.cpp)
        target_link_libraries(photara_splat_merge_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.merge COMMAND photara_splat_merge_test)
        if(WIN32)
            add_custom_command(TARGET photara_splat_merge_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_splat_merge_test>
                    $<TARGET_FILE_DIR:photara_splat_merge_test> COMMAND_EXPAND_LISTS)
        endif()
        if(PHOTARA_BUILD_BENCHMARKS)
            add_executable(photara_splat_quality_eval EXCLUDE_FROM_ALL src/tools/splat_quality_eval.cpp)
            photara_exclude_from_default(photara_splat_quality_eval)
            add_executable(photara_splat_popspa_review EXCLUDE_FROM_ALL ../experiments/popspa_review.cpp)
            target_link_libraries(photara_splat_popspa_review PRIVATE Photara::Splat nlohmann_json::nlohmann_json)
            add_executable(photara_splat_sog_xt_field_audit EXCLUDE_FROM_ALL ../experiments/sog_xt_field_audit.cpp)
            target_link_libraries(photara_splat_sog_xt_field_audit PRIVATE Photara::Splat nlohmann_json::nlohmann_json)
            add_executable(photara_splat_training_throughput EXCLUDE_FROM_ALL ../experiments/splat_training_throughput.cpp)
            target_link_libraries(photara_splat_training_throughput PRIVATE Photara::Splat)
            target_link_libraries(photara_splat_quality_eval PRIVATE Photara::Splat)
            add_executable(photara_splat_raster_audit src/tools/splat_raster_audit.cpp)
            target_link_libraries(photara_splat_raster_audit PRIVATE Photara::Splat nlohmann_json::nlohmann_json CUDA::cudart)
            photara_exclude_from_default(photara_splat_raster_audit)
            add_executable(photara_splat_forward_benchmark src/tools/splat_forward_benchmark.cpp)
            target_link_libraries(photara_splat_forward_benchmark PRIVATE Photara::Splat nlohmann_json::nlohmann_json CUDA::cudart)
            photara_exclude_from_default(photara_splat_forward_benchmark)
            add_executable(photara_splat_multiscale_audit src/tools/splat_multiscale_audit.cpp)
            target_link_libraries(photara_splat_multiscale_audit PRIVATE Photara::Splat nlohmann_json::nlohmann_json)
            photara_exclude_from_default(photara_splat_multiscale_audit)
            if(TARGET Photara::Texture)
                add_executable(photara_splat_mesh_preview_audit src/tools/splat_mesh_preview_audit.cpp)
                target_link_libraries(photara_splat_mesh_preview_audit PRIVATE Photara::Texture nlohmann_json::nlohmann_json)
                photara_exclude_from_default(photara_splat_mesh_preview_audit)
            endif()
        endif()
        add_test(NAME photara.splat.sog_xt_adaptation COMMAND photara_splat_formats_test --sog-xt-training-only)
        target_link_libraries(photara_splat_test PRIVATE Photara::Splat)
        add_test(NAME photara.splat.rasterizer COMMAND photara_splat_test)
        add_test(NAME photara.splat.native_geometry COMMAND photara_splat_test --native-geometry-only)
        add_test(NAME photara.splat.panorama_backward COMMAND photara_splat_test --panorama-backward-only)
        add_test(NAME photara.splat.raster_policy COMMAND photara_splat_test --raster-policy-only)
        add_test(NAME photara.splat.shape_regularizers COMMAND photara_splat_test --erank-only)
        add_test(NAME photara.splat.scale_regularizer COMMAND photara_splat_test --scale-reg-only)
        add_test(NAME photara.splat.pruning_schedule COMMAND photara_splat_test --speedy-schedule-only)
        add_test(NAME photara.splat.pruning_camera COMMAND photara_splat_test --speedy-camera-only)
        add_test(NAME photara.splat.popspa COMMAND photara_splat_test --popspa-only)
        if(TARGET splat_drender::vulkan)
            add_executable(photara_vulkan_runtime_smoke tests/vulkan_runtime_smoke.cpp)
            target_link_libraries(photara_vulkan_runtime_smoke PRIVATE
                photara_tensor::vulkan_runtime splat_drender::vulkan)
            add_test(NAME photara.splat.vulkan_runtime_smoke COMMAND photara_vulkan_runtime_smoke)
            # These tests require Vulkan only. CUDA reference comparisons are
            # registered separately, only when the CUDA backend is built.
            add_test(NAME photara.splat.vulkan_photara_refinement
                COMMAND photara_splat_test --vulkan-photara-refinement-only)
            set_tests_properties(photara.splat.vulkan_photara_refinement PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME photara.splat.vulkan_geometry
                COMMAND photara_splat_test --vulkan-geometry-independent-only)
            add_test(NAME photara.splat.vulkan_transparent
                COMMAND photara_splat_test --transparent-vulkan-trainer-only)
            if(PHOTARA_ENABLE_CUDA)
                add_test(NAME photara.splat.vulkan_geometry_cuda_parity
                    COMMAND photara_splat_test --vulkan-geometry-only)
                add_test(NAME photara.splat.vulkan_transparent_cuda_parity
                    COMMAND photara_splat_test --transparent-vulkan-only)
                set_tests_properties(
                    photara.splat.vulkan_geometry_cuda_parity
                    photara.splat.vulkan_transparent_cuda_parity
                    PROPERTIES SKIP_RETURN_CODE 77)
            endif()
            add_test(NAME photara.splat.vulkan_pam
                COMMAND photara_splat_test --pam-vulkan-only)
            add_test(NAME photara.splat.vulkan_rings_preview
                COMMAND photara_splat_test --vulkan-rings-only)
            add_test(NAME photara.splat.vulkan_live_near
                COMMAND photara_splat_test --vulkan-live-near-only)
            set_tests_properties(
                photara.splat.vulkan_pam
                photara.splat.vulkan_rings_preview
                photara.splat.vulkan_live_near
                photara.splat.vulkan_photara_refinement
                PROPERTIES FAIL_REGULAR_EXPRESSION "Validation Error:|SYNC-HAZARD")
        endif()
        if(PHOTARA_ENABLE_CUDA AND TARGET splat_drender::vulkan)
            # Vulkan backend of splat_drender against the CUDA backend it mirrors.
            add_executable(photara_splat_vulkan_forward_test
                "${CMAKE_CURRENT_SOURCE_DIR}/src/splat/drender/tests/vulkan_forward_compare.cpp")
            target_link_libraries(photara_splat_vulkan_forward_test PRIVATE Photara::Splat splat_drender::vulkan)
            if(WIN32)
                add_custom_command(TARGET photara_splat_vulkan_forward_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:photara_splat_vulkan_forward_test>
                        $<TARGET_FILE_DIR:photara_splat_vulkan_forward_test>
                    COMMAND_EXPAND_LISTS)
            endif()
            add_test(NAME photara.splat.vulkan_forward COMMAND photara_splat_vulkan_forward_test)
        if(PHOTARA_BUILD_BENCHMARKS)
                # Manual verification tool (not a ctest entry): renders a trained
                # model through both forward rasterizers and reports the per-channel
                # deltas plus side-by-side images.
                add_executable(photara_splat_vulkan_parity EXCLUDE_FROM_ALL src/tools/splat_vulkan_parity.cpp)
                photara_exclude_from_default(photara_splat_vulkan_parity)
                target_link_libraries(photara_splat_vulkan_parity PRIVATE Photara::Splat splat_drender::vulkan)
                if(WIN32)
                    add_custom_command(TARGET photara_splat_vulkan_parity POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            $<TARGET_RUNTIME_DLLS:photara_splat_vulkan_parity>
                            $<TARGET_FILE_DIR:photara_splat_vulkan_parity>
                        COMMAND_EXPAND_LISTS)
                endif()
        endif()
        endif()
    endif()
    if(TARGET photara_tensor AND TARGET photara_tensor::vulkan_runtime)
        add_executable(photara_tensor_vulkan_test tests/tensor_vulkan_test.cpp)
        target_link_libraries(photara_tensor_vulkan_test PRIVATE photara_tensor::photara_tensor)
        add_test(NAME photara.tensor.vulkan COMMAND photara_tensor_vulkan_test)
        if(PHOTARA_BUILD_BENCHMARKS)
            # Manual verification tool (not a ctest entry): per-op cost of the
            # photara_tensor Vulkan backend.
            add_executable(photara_tensor_vulkan_bench src/tools/tensor_vulkan_bench.cpp)
            photara_exclude_from_default(photara_tensor_vulkan_bench)
            target_link_libraries(photara_tensor_vulkan_bench PRIVATE photara_tensor::photara_tensor)
        endif()
        # The radix selection against a host sort of the same masked rows: the
        # Densify Photara refinement replaced a sort with it, so this is what pins the two
        # to the same answer.
        add_executable(photara_select_check src/tools/select_check.cpp)
        target_link_libraries(photara_select_check PRIVATE photara_tensor::photara_tensor)
        add_test(NAME photara.tensor.select COMMAND photara_select_check)
    endif()
    if(TARGET photara_features)
        add_executable(photara_features_test tests/features_test.cpp)
        target_link_libraries(photara_features_test PRIVATE Photara::Features)
        if(WIN32)
            add_custom_command(TARGET photara_features_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_features_test>
                    $<TARGET_FILE_DIR:photara_features_test>
                COMMAND_EXPAND_LISTS)
        endif()
        add_test(NAME photara.features COMMAND photara_features_test)
        add_executable(photara_video_frames_test tests/video_frames_test.cpp)
        target_link_libraries(photara_video_frames_test PRIVATE Photara::Features)
        if(WIN32)
            add_custom_command(TARGET photara_video_frames_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:photara_video_frames_test>
                    $<TARGET_FILE_DIR:photara_video_frames_test>
                COMMAND_EXPAND_LISTS)
        endif()
        add_test(NAME photara.io.video_frames COMMAND photara_video_frames_test)
        add_executable(photara_two_view_test tests/two_view_test.cpp)
        target_link_libraries(photara_two_view_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.two_view COMMAND photara_two_view_test)
        add_executable(photara_equirect_test tests/equirect_test.cpp)
        target_link_libraries(photara_equirect_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.equirect COMMAND photara_equirect_test)
        if(PHOTARA_BUILD_BENCHMARKS)
            # Manual verification tool (not a ctest entry): aligns a folder of
            # equirectangular panoramas and exports COLMAP text for external checking.
            add_executable(photara_equirect_dataset_check
                tests/equirect_dataset_check.cpp)
            target_link_libraries(photara_equirect_dataset_check PRIVATE Photara::SfM)
        endif()
        add_executable(photara_mapping_test tests/mapping_test.cpp)
        if(PHOTARA_BUILD_BENCHMARKS)
            add_executable(photara_sfm_refine_probe ../experiments/sfm_refine_probe.cpp)
            target_link_libraries(photara_sfm_refine_probe PRIVATE Photara::SfM)
            add_executable(photara_sfm_retrieval_audit src/tools/sfm_retrieval_audit.cpp)
            target_link_libraries(photara_sfm_retrieval_audit PRIVATE Photara::SfM)
            add_executable(photara_sfm_extend src/tools/sfm_extend_reconstruction.cpp)
            target_link_libraries(photara_sfm_extend PRIVATE Photara::SfM)
        endif()
        target_link_libraries(photara_mapping_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.mapping COMMAND photara_mapping_test)
        if(TARGET photara)
            add_test(NAME photara.sfm.cli_weak_cameras COMMAND photara --refine-weak-cameras --help)
            set_tests_properties(photara.sfm.cli_weak_cameras PROPERTIES
                PASS_REGULAR_EXPRESSION "Refine weak registered cameras")
        endif()
        add_executable(photara_vocabulary_test tests/vocabulary_test.cpp)
        target_link_libraries(photara_vocabulary_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.vocabulary COMMAND photara_vocabulary_test)
        add_executable(photara_checkpoint_test tests/checkpoint_test.cpp)
        target_link_libraries(photara_checkpoint_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.checkpoint COMMAND photara_checkpoint_test)
        add_executable(photara_hierarchical_test tests/hierarchical_test.cpp)
        add_executable(photara_submap_recovery_test tests/submap_recovery_test.cpp)
        target_link_libraries(photara_submap_recovery_test PRIVATE Photara::SfM)
        # Keep header-instantiated Eigen/Ceres allocation paths compatible.
        if(MSVC AND PHOTARA_ENABLE_NATIVE_ARCH)
            target_compile_options(photara_submap_recovery_test PRIVATE /arch:AVX2)
        endif()
        add_test(NAME photara.sfm.submap_recovery COMMAND photara_submap_recovery_test)
        target_link_libraries(photara_hierarchical_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.hierarchical COMMAND photara_hierarchical_test)
        if(TARGET photara_studio)
            add_executable(photara_camera_timeline_test ${PHOTARA_STUDIO_DIR}/tests/camera_timeline_test.cpp)
            target_include_directories(photara_camera_timeline_test PRIVATE ${PHOTARA_STUDIO_DIR})
            target_compile_features(photara_camera_timeline_test PRIVATE cxx_std_20)
            add_test(NAME photara.studio.camera_timeline COMMAND photara_camera_timeline_test)
            photara_exclude_from_default(photara_camera_timeline_test)
            add_dependencies(photara_tests photara_camera_timeline_test)
            add_executable(photara_prior_preview_test
                tests/prior_preview_test.cpp
                ${PHOTARA_STUDIO_DIR}/prior_preview_data.cpp)
            target_include_directories(photara_prior_preview_test PRIVATE ${PHOTARA_STUDIO_DIR})
            target_link_libraries(photara_prior_preview_test PRIVATE Photara::Splat)
            add_test(NAME photara.studio.prior_preview COMMAND photara_prior_preview_test)
            add_executable(photara_studio_alignment_test
                tests/studio_alignment_test.cpp
                ${PHOTARA_STUDIO_DIR}/pipeline.cpp
                ${PHOTARA_STUDIO_DIR}/sparse_view.cpp
                ${PHOTARA_STUDIO_DIR}/theme.cpp
                ${PHOTARA_STUDIO_DIR}/i18n.cpp)
            target_include_directories(photara_studio_alignment_test PRIVATE ${PHOTARA_STUDIO_DIR})
            get_target_property(_studio_alignment_test_libraries photara_studio LINK_LIBRARIES)
            target_link_libraries(photara_studio_alignment_test PRIVATE ${_studio_alignment_test_libraries})
            target_compile_definitions(photara_studio_alignment_test PRIVATE
                $<TARGET_PROPERTY:photara_studio,COMPILE_DEFINITIONS>)
            target_compile_features(photara_studio_alignment_test PRIVATE cxx_std_20)
            if(MSVC)
                target_compile_options(photara_studio_alignment_test PRIVATE /utf-8)
            endif()
            add_test(NAME photara.studio.alignment COMMAND photara_studio_alignment_test)
            add_test(NAME photara.studio.camera_effect_render COMMAND photara_studio_alignment_test --camera-effect-render)
            add_executable(photara_model_download_test
                tests/model_download_test.cpp ${PHOTARA_STUDIO_DIR}/model_download.cpp)
            target_include_directories(photara_model_download_test PRIVATE ${PHOTARA_STUDIO_DIR})
            target_link_libraries(photara_model_download_test PRIVATE Photara::Splat)
            target_compile_features(photara_model_download_test PRIVATE cxx_std_20)
            add_test(NAME photara.studio.model_download COMMAND photara_model_download_test)
            photara_exclude_from_default(photara_model_download_test)
        endif()
        add_executable(photara_export_mvs_test tests/export_mvs_test.cpp)
        target_link_libraries(photara_export_mvs_test PRIVATE Photara::SfM)
        add_test(NAME photara.sfm.export_mvs COMMAND photara_export_mvs_test)
        add_executable(photara_project_io_test tests/project_io_test.cpp)
        target_link_libraries(photara_project_io_test PRIVATE Photara::SfM)
        add_test(NAME photara.project.io COMMAND photara_project_io_test)
        add_executable(photara_mvs_test tests/mvs_test.cpp)
        target_link_libraries(photara_mvs_test PRIVATE Photara::MVS)
        add_test(NAME photara.mvs.pipeline COMMAND photara_mvs_test)
        add_executable(photara_mesh_handoff_test tests/mesh_handoff_test.cpp)
        target_link_libraries(photara_mesh_handoff_test PRIVATE Photara::MVS)
        add_test(NAME photara.mesh.handoff COMMAND photara_mesh_handoff_test)
        set_tests_properties(photara.mesh.handoff PROPERTIES TIMEOUT 60)
        photara_exclude_from_default(photara_mesh_handoff_test)
        add_dependencies(photara_tests photara_mesh_handoff_test)
        add_executable(photara_mesh_load_test tests/mesh_load_test.cpp)
        target_link_libraries(photara_mesh_load_test PRIVATE Photara::MVS)
        add_test(NAME photara.mesh.load COMMAND photara_mesh_load_test)
        photara_exclude_from_default(photara_mesh_load_test)
        add_dependencies(photara_tests photara_mesh_load_test)
    endif()
    set(_photara_test_targets
        photara_bearing_cuda_test
        photara_bearing_vulkan_test
        photara_ba_test
        photara_thread_pool_test
        photara_logging_test
        photara_splat_prior_test
        photara_splat_gut_test
        photara_model_handoff_test
        photara_prior_preview_test
        photara_model_download_test
        photara_select_check
        photara_splat_checkpoint_test
        photara_splat_test
        photara_splat_formats_test
        photara_splat_cuda_frontend_test
        photara_splat_densify_photara_selection_test
        photara_splat_usdc_test
        photara_splat_deployment_test
        photara_splat_merge_test
        photara_splat_vulkan_forward_test
        photara_vulkan_training_features_test
        photara_vulkan_runtime_smoke
        photara_tensor_vulkan_test
        photara_features_test
        photara_video_frames_test
        photara_two_view_test
        photara_equirect_test
        photara_mapping_test
        photara_vocabulary_test
        photara_checkpoint_test
        photara_hierarchical_test
        photara_studio_alignment_test
        photara_submap_recovery_test
        photara_export_mvs_test
        photara_project_io_test
        photara_mvs_test)
    photara_exclude_from_default(${_photara_test_targets})
    foreach(_photara_test_target IN LISTS _photara_test_targets)
        if(TARGET "${_photara_test_target}")
            add_dependencies(photara_tests "${_photara_test_target}")
        endif()
    endforeach()
    # Every executable declared in this section is built only on request,
    # including newly added tests and manual diagnostics.
    get_property(_photara_targets_after_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    list(REMOVE_ITEM _photara_targets_after_tests ${_photara_targets_before_tests})
    foreach(_target IN LISTS _photara_targets_after_tests)
        get_target_property(_type "${_target}" TYPE)
        if(_type STREQUAL "EXECUTABLE")
            photara_exclude_from_default("${_target}")
        endif()
    endforeach()

endif()
