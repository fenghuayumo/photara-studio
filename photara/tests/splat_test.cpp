#include "core/camera_projection.hpp"
#include "photara_tensor/profile.hpp"
#include "core/logging.hpp"
#include "splat/trainer.hpp"
#include "splat/visualize.hpp"
#include "splat/colmap.hpp"
#include "splat/dataset.hpp"
#include "splat/formats.hpp"
#include "../src/splat/training/appearance/bilateral_grid.hpp"
#include "../src/splat/training/ops.hpp"
#include "../src/splat/render/geometry_vulkan.hpp"
#include "../src/splat/training/focus_mask.hpp"
#include "../src/splat/training/focus_mask_frame.hpp"
#include "splat/simplify.hpp"
#include "../src/splat/mesh/pam_ops.hpp"
#include "pam_reference_test.hpp"
#include "../src/splat/training/densification/densification.hpp"
#include "../src/splat/training/densification/densification_internal.hpp"
#include "../src/splat/training/sh_adam_quant.hpp"
#include "../src/splat/training/densification/densify_photara.hpp"
#include "../src/splat/training/densification/densification_adc_plus.hpp"
#include "../src/splat/training/fused_ssim.hpp"
#include "../src/splat/training/appearance/ppisp.hpp"
#include "../src/splat/training/multi_view_scheduler.hpp"
#include "splat/training_preset.hpp"

#include "../src/splat/training/point_query_options.hpp"
#include "../src/splat/dataset/training_data_loader.hpp"
#include "io/image.hpp"
#include "sfm/export_mvs.hpp"
#include "sfm/asfm.hpp"
#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "photara_tensor/vulkan/backend.hpp"
#endif

#include <FreeImage.h>

#include "photara_tensor/cuda_runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#if defined(PHOTARA_HAS_OPENMP)
#include <omp.h>
#endif

namespace {

static_assert(photara::splat::training_preset(
    photara::splat::TrainingMode::fast).multi_view_tail_interval == 2);
static_assert(photara::splat::training_preset(
    photara::splat::TrainingMode::standard).multi_view_tail_interval == 1);
static_assert(photara::splat::training_preset(
    photara::splat::TrainingMode::high_quality).multi_view_tail_interval == 1);
static_assert(photara::splat::detail::tail_multi_view_scheduled(7000, 15000, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(7001, 15000, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(14999, 15000, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(15000, 15000, 2));
static_assert(!photara::splat::detail::tail_multi_view_scheduled(15001, 15000, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(15002, 15000, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(15001, 15000, 1));
static_assert(photara::splat::detail::tail_multi_view_scheduled(15001, 15000, 0));
static_assert(!photara::splat::detail::tail_multi_view_scheduled(12002, 12001, 2));
static_assert(photara::splat::detail::tail_multi_view_scheduled(12003, 12001, 2));

void require(const bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void save_rgb_jpeg_for_test(
    const photara::io::RgbImage& image,
    const std::filesystem::path& path) {
    FreeImage_Initialise(FALSE);
    FIBITMAP* bitmap = FreeImage_Allocate(
        static_cast<int>(image.width), static_cast<int>(image.height), 24);
    if (bitmap == nullptr)
        throw std::runtime_error("Failed to allocate test JPEG bitmap");
    for (std::uint32_t y = 0; y < image.height; ++y) {
        BYTE* row = FreeImage_GetScanLine(
            bitmap, static_cast<int>(image.height - 1U - y));
        const std::uint8_t* source = image.pixels.data() +
            static_cast<std::size_t>(y) * image.width * 3U;
        for (std::uint32_t x = 0; x < image.width; ++x) {
            row[3 * x + FI_RGBA_RED] = source[3 * x + 0];
            row[3 * x + FI_RGBA_GREEN] = source[3 * x + 1];
            row[3 * x + FI_RGBA_BLUE] = source[3 * x + 2];
        }
    }
    const bool saved = FreeImage_Save(
        FIF_JPEG, bitmap, path.string().c_str(), 95);
    FreeImage_Unload(bitmap);
    FreeImage_DeInitialise();
    if (!saved) throw std::runtime_error("Failed to save test JPEG");
}

void save_rgba_png_for_test(
    const std::filesystem::path& path,
    const std::vector<std::uint8_t>& rgba,
    const std::uint32_t width, const std::uint32_t height) {
    FreeImage_Initialise(FALSE);
    FIBITMAP* bitmap = FreeImage_Allocate(
        static_cast<int>(width), static_cast<int>(height), 32);
    if (bitmap == nullptr)
        throw std::runtime_error("Failed to allocate test RGBA bitmap");
    for (std::uint32_t y = 0; y < height; ++y) {
        BYTE* row = FreeImage_GetScanLine(
            bitmap, static_cast<int>(height - 1U - y));
        const std::uint8_t* source = rgba.data() +
            static_cast<std::size_t>(y) * width * 4U;
        for (std::uint32_t x = 0; x < width; ++x) {
            row[4 * x + FI_RGBA_RED] = source[4 * x + 0];
            row[4 * x + FI_RGBA_GREEN] = source[4 * x + 1];
            row[4 * x + FI_RGBA_BLUE] = source[4 * x + 2];
            row[4 * x + FI_RGBA_ALPHA] = source[4 * x + 3];
        }
    }
    const bool saved = FreeImage_Save(FIF_PNG, bitmap, path.string().c_str(), 0);
    FreeImage_Unload(bitmap);
    FreeImage_DeInitialise();
    if (!saved) throw std::runtime_error("Failed to save test RGBA PNG");
}

template <typename T>
void write_binary(std::ostream& stream, const T value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void require_finite(
    const photara_tensor::Tensor& tensor, const char* message) {
    const std::vector<float> values = tensor.to_vector();
    require(!values.empty(), message);
    require(
        std::all_of(values.begin(), values.end(), [](const float value) {
            return std::isfinite(value);
        }),
        message);
}

void test_mvs_camera_conversion() {
    photara::mvs::MvsView view;
    view.pose.R = Eigen::AngleAxisd(
        0.73, Eigen::Vector3d(0.2, 1.0, -0.1).normalized()).toRotationMatrix();
    view.pose.C = Eigen::Vector3d(-0.3, 0.25, 1.2);
    const photara::splat::Camera camera =
        photara::splat::camera_from_mvs_view(view);
    const Eigen::Vector3d world(0.4, -0.2, 2.1);
    const Eigen::Vector3d expected =
        view.pose.transform_world_to_camera(world);
    const auto& matrix = camera.world_to_camera;
    const Eigen::Vector3d actual(
        matrix[0] * world.x() + matrix[4] * world.y() +
            matrix[8] * world.z() + matrix[12],
        matrix[1] * world.x() + matrix[5] * world.y() +
            matrix[9] * world.z() + matrix[13],
        matrix[2] * world.x() + matrix[6] * world.y() +
            matrix[10] * world.z() + matrix[14]);
    require(
        (actual - expected).norm() < 1e-5,
        "MVS to GGGS camera conversion changed projection");
}

void test_gggs_3d_filter() {
    using namespace photara::splat;
    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 50.F;
    camera.width = camera.height = 100;
    camera.cx = camera.cy = 50.F;
    const auto means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F, 0.F, 0.F, 4.F,
                           100.F, 0.F, 1.F},
        {3, 3}, photara_tensor::Device::CUDA);
    const auto filter = detail::compute_3d_filter(means, {camera}).to_vector();
    const float unit = std::sqrt(0.1F) / 50.F;
    require(filter.size() == 3 && std::abs(filter[0] - 2.F * unit) < 1e-6F &&
            std::abs(filter[1] - 4.F * unit) < 1e-6F &&
            std::abs(filter[2] - std::sqrt(10001.F) * unit) < 1e-5F,
            "3D filter must use Euclidean distance to each camera");
    const auto behind = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, -2.F}, {1, 3}, photara_tensor::Device::CUDA);
    require(std::abs(detail::compute_3d_filter(behind, {camera}).to_vector()[0] -
                     2.F * unit) < 1e-6F,
            "3D filter must include cameras behind the Gaussian");

    GaussianModel model;
    model.means = means;
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(0.1F), std::log(0.2F), std::log(0.3F),
                           std::log(0.1F), std::log(0.2F), std::log(0.3F),
                           std::log(0.1F), std::log(0.2F), std::log(0.3F)},
        {3, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F,
                           1.F, 0.F, 0.F, 0.F},
        {3, 4}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::zeros(
        {3, 1}, photara_tensor::Device::CUDA);
    model.filter_3d = filter.size() == 3
        ? photara_tensor::Tensor::from_vector(filter, {3, 1}, photara_tensor::Device::CUDA)
        : photara_tensor::Tensor{};
    const auto activated = detail::activate_parameters(model);
    const auto scales = activated.scales.to_vector();
    const auto opacities = activated.opacities.to_vector();
    for (std::size_t row = 0; row < 3; ++row) {
        float determinant_ratio = 1.F;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float raw = 0.1F * static_cast<float>(axis + 1);
            const float expected = std::sqrt(raw * raw + filter[row] * filter[row]);
            require(std::abs(scales[3 * row + axis] - expected) < 1e-6F,
                    "GGGS filtered scale formula differs from pygsplat");
            determinant_ratio *= raw / expected;
        }
        require(std::abs(opacities[row] - 0.5F * determinant_ratio) < 1e-6F,
                "GGGS filtered opacity compensation differs from pygsplat");
    }
    ModelGradients chained;
    detail::chain_parameter_gradients(
        model, activated,
        photara_tensor::Tensor::from_vector(
            std::vector<float>(9, 1.F), {3, 3}, photara_tensor::Device::CUDA),
        photara_tensor::Tensor::zeros({3, 4}, photara_tensor::Device::CUDA),
        photara_tensor::Tensor::from_vector(
            std::vector<float>(3, 1.F), {3, 1}, photara_tensor::Device::CUDA),
        chained);
    const auto scale_gradients = chained.log_scales.to_vector();
    const auto opacity_gradients = chained.opacity_logits.to_vector();
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float raw = 0.1F * static_cast<float>(axis + 1);
            const float filtered = scales[3 * row + axis];
            const float expected = raw * raw / filtered +
                opacities[row] * filter[row] * filter[row] /
                    (filtered * filtered);
            require(std::abs(scale_gradients[3 * row + axis] - expected) < 1e-6F,
                    "GGGS 3D-filter scale/opacity chain gradient is incorrect");
        }
        require(std::abs(opacity_gradients[row] - 0.5F * opacities[row]) < 1e-6F,
                "GGGS filtered-opacity logit gradient is incorrect");
    }

    detail::bake_3d_filter(model);
    require(
        !model.filter_3d.is_valid(),
        "GGGS 3D-filter bake did not clear the separate floor");
    const auto baked = detail::activate_parameters(model);
    const auto baked_scales = baked.scales.to_vector();
    const auto baked_opacities = baked.opacities.to_vector();
    for (std::size_t index = 0; index < scales.size(); ++index)
        require(
            std::abs(baked_scales[index] - scales[index]) < 1e-6F,
            "GGGS 3D-filter bake changed the rendered scale");
    for (std::size_t index = 0; index < opacities.size(); ++index)
        require(
            std::abs(baked_opacities[index] - opacities[index]) < 1e-6F,
            "GGGS 3D-filter bake changed the rendered opacity");
}

void test_gggs_multi_view_geometry_and_ncc(photara_tensor::Device device = photara_tensor::Device::CUDA) {
    using namespace photara::splat;
    constexpr std::uint32_t width = 32;
    constexpr std::uint32_t height = 32;
    constexpr std::size_t pixels = width * height;
    auto make_camera = [](const float center_x) {
        Camera camera;
        camera.world_to_camera[0] = 1.F;
        camera.world_to_camera[5] = 1.F;
        camera.world_to_camera[10] = 1.F;
        camera.world_to_camera[15] = 1.F;
        camera.world_to_camera[12] = -center_x;
        camera.position[0] = center_x;
        camera.fx = camera.fy = 40.F;
        camera.cx = camera.cy = 15.5F;
        camera.width = width;
        camera.height = height;
        return camera;
    };
    TrainingView reference;
    TrainingView neighbour;
    reference.camera = make_camera(0.F);
    neighbour.camera = make_camera(0.1F);
    std::vector<float> reference_rgb(3 * pixels);
    std::vector<float> neighbour_rgb(3 * pixels);
    std::vector<float> reference_gray(pixels, 0.F);
    std::vector<float> neighbour_gray(pixels, 0.F);
    constexpr std::array<float, 3> gray_weights{
        0.299F, 0.587F, 0.114F};
    constexpr std::array<float, 3> channel_scales{
        0.8F, 1.F, 0.6F};
    constexpr std::array<float, 3> channel_offsets{
        0.05F, 0.F, 0.15F};
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const float ref_value = 0.5F + 0.22F * std::sin(0.37F * x) +
                                    0.18F * std::cos(0.29F * y);
            // A fronto-parallel plane at z=2 moves left by fx*b/z=2 pixels
            // in the translated camera.
            const float world_x_pixel = static_cast<float>(x) + 2.F;
            const float neighbour_value =
                0.5F + 0.22F * std::sin(0.37F * world_x_pixel) +
                0.18F * std::cos(0.29F * y);
            for (int channel = 0; channel < 3; ++channel) {
                const float reference_channel =
                    channel_offsets[channel] +
                    channel_scales[channel] * ref_value;
                const float neighbour_channel =
                    channel_offsets[channel] +
                    channel_scales[channel] * neighbour_value;
                reference_rgb[
                    static_cast<std::size_t>(channel) * pixels + pixel] =
                    reference_channel;
                neighbour_rgb[
                    static_cast<std::size_t>(channel) * pixels + pixel] =
                    neighbour_channel;
                reference_gray[pixel] +=
                    gray_weights[channel] * reference_channel;
                neighbour_gray[pixel] +=
                    gray_weights[channel] * neighbour_channel;
            }
        }
    }
    reference.rgb = photara_tensor::Tensor::from_vector(
        reference_rgb, {3, height, width}, device);
    neighbour.rgb = photara_tensor::Tensor::from_vector(
        neighbour_rgb, {3, height, width}, device);
    reference.gray = photara_tensor::Tensor::from_vector(
        reference_gray,
        {height, width}, device);
    neighbour.gray = photara_tensor::Tensor::from_vector(
        neighbour_gray,
        {height, width}, device);
    RenderResult reference_render;
    reference_render.median_depth = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels, 2.F), {height, width},
        device);
    std::vector<float> normals(3 * pixels, 0.F);
    std::fill(normals.begin() + 2 * pixels, normals.end(), 1.F);
    reference_render.normal = photara_tensor::Tensor::from_vector(
        normals, {3, height, width}, device);
    detail::LossGradients gradients;
    gradients.depth = photara_tensor::Tensor::zeros(
        {height, width}, device);
    gradients.normal = photara_tensor::Tensor::zeros(
        {3, height, width}, device);
    TrainingOptions options;
    options.multi_view_geo_weight = 0.02F;
    options.multi_view_ncc_weight = 0.6F;
    std::vector<float> sampled_points(3 * pixels);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            sampled_points[3 * pixel] =
                (static_cast<float>(x) - 15.5F) / 40.F * 2.F - 0.1F;
            sampled_points[3 * pixel + 1] =
                (static_cast<float>(y) - 15.5F) / 40.F * 2.F;
            sampled_points[3 * pixel + 2] = 2.F;
        }
    }
    const auto sampled = photara_tensor::Tensor::from_vector(
        sampled_points, {pixels, std::size_t{3}}, device);
    const auto inside = device == photara_tensor::Device::Vulkan
        ? photara_tensor::Tensor::full({pixels}, 1.F, device, photara_tensor::DataType::Int32)
        : photara_tensor::Tensor::ones_bool({pixels}, device);
    auto stability_accumulator = photara_tensor::Tensor::zeros(
        {std::size_t{3}}, device);
    photara_tensor::Tensor grad_sampled;
    const auto loss = detail::add_multi_view_loss(
        sampled, inside, reference_render, reference, neighbour,
        options, gradients, grad_sampled, true,
        &stability_accumulator);
    require(loss.geometry_pixels > 0 && loss.ncc_pixels > 0,
            "GGGS multi-view consistency rejected a valid planar pair");
    require(
        loss.geometry_candidates >= loss.geometry_pixels &&
            loss.geometry_candidates > 0,
        "GGGS multi-view consistency candidate count is invalid");
    const std::vector<float> stability =
        stability_accumulator.to_vector();
    require(
        static_cast<std::size_t>(stability[0]) == loss.geometry_pixels &&
            static_cast<std::size_t>(stability[1]) ==
                loss.geometry_candidates &&
            stability[2] == 1.F,
        "GGGS multi-view stability window did not accumulate loss terms");
    require(loss.geometry < 1e-3F && loss.ncc < 2e-3F,
            "GGGS multi-view geometry/NCC does not preserve a consistent plane");
    require_finite(gradients.depth, "Non-finite multi-view depth gradient");
    require_finite(gradients.normal, "Non-finite multi-view normal gradient");
    require_finite(grad_sampled, "Non-finite multi-view sampled-point gradient");

    reference.has_mask = true;
    neighbour.has_mask = true;
    reference.mask = photara_tensor::Tensor::zeros(
        {height, width}, device);
    neighbour.mask = photara_tensor::Tensor::ones(
        {height, width}, device);
    photara_tensor::Tensor masked_grad_sampled;
    const auto masked_loss = detail::add_multi_view_loss(
        sampled, inside, reference_render, reference, neighbour,
        options, gradients, masked_grad_sampled, true);
    require(
        masked_loss.geometry_pixels == 0 &&
            masked_loss.geometry_candidates == 0 &&
            masked_loss.ncc_pixels == 0,
        "GGGS multi-view loss ignored the coarse foreground mask");
}

void test_geometry_stability_scheduler() {
    using namespace photara::splat;
    GaussianModel model;
    model.means = photara_tensor::Tensor::zeros(
        {std::size_t{2}, std::size_t{3}}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{
            std::log(0.1F), std::log(0.2F), std::log(0.4F),
            std::log(0.2F), std::log(0.2F), std::log(0.2F)},
        {std::size_t{2}, std::size_t{3}}, photara_tensor::Device::CUDA);
    const auto logit = [](const float value) {
        return std::log(value / (1.F - value));
    };
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{logit(0.2F), logit(0.8F)},
        {std::size_t{2}, std::size_t{1}}, photara_tensor::Device::CUDA);
    const detail::GeometryDistributionSummary distribution =
        detail::summarize_geometry_distribution(model);
    require(
        std::abs(distribution.opacity_mean - 0.5F) < 1e-5F &&
            std::abs(distribution.opacity_stddev - 0.3F) < 1e-5F,
        "GGGS opacity distribution summary is incorrect");
    require(
        std::abs(distribution.log_scale_mean - std::log(0.2F)) <
                1e-5F &&
            distribution.log_scale_stddev < 1e-5F &&
            std::abs(
                distribution.log_anisotropy_mean - std::log(2.F)) <
                1e-5F &&
            std::abs(
                distribution.log_anisotropy_stddev - std::log(2.F)) <
                1e-5F,
        "GGGS scale distribution summary is incorrect");

    TrainingOptions options;
    options.multi_view_adaptive_max_interval = 4;
    options.multi_view_adaptive_stable_refinements = 2;
    options.multi_view_adaptive_count_threshold = 0.01F;
    options.multi_view_adaptive_churn_threshold = 0.01F;
    options.multi_view_adaptive_depth_threshold = 0.03F;
    options.multi_view_adaptive_min_depth_consistency = 0.5F;
    options.multi_view_adaptive_distribution_threshold = 0.03F;
    detail::MultiViewStabilityScheduler scheduler(options);
    detail::GeometryStabilitySample sample{
        1000, 0, 0, 0.8F, distribution};
    require(
        !scheduler.update(sample).reference_ready &&
            scheduler.interval() == 1,
        "GGGS stability scheduler reduced before a reference window");
    sample.gaussian_count = 1002;
    sample.depth_consistency = 0.805F;
    require(
        !scheduler.update(sample).reduced && scheduler.interval() == 1,
        "GGGS stability scheduler reduced too early");
    sample.gaussian_count = 1004;
    sample.depth_consistency = 0.81F;
    require(
        scheduler.update(sample).reduced && scheduler.interval() == 2,
        "GGGS stability scheduler did not reduce after stable windows");
    sample.gaussian_count = 1006;
    sample.depth_consistency = 0.815F;
    scheduler.update(sample);
    sample.gaussian_count = 1008;
    sample.depth_consistency = 0.82F;
    require(
        scheduler.update(sample).reduced && scheduler.interval() == 4,
        "GGGS stability scheduler did not reduce gradually");
    sample.depth_consistency = 0.35F;
    const detail::GeometryStabilityDecision recovery =
        scheduler.update(sample);
    require(
        recovery.recovered && scheduler.interval() == 1,
        "GGGS stability scheduler did not recover on geometry drift");
    scheduler.update(sample);
    sample.depth_consistency = 0.8F;
    scheduler.update(sample);
    sample.depth_consistency = 0.805F;
    scheduler.update(sample);
    sample.depth_consistency = 0.81F;
    require(
        scheduler.update(sample).reduced && scheduler.interval() == 2,
        "GGGS stability scheduler did not resume after recovery");
    const detail::GeometryStabilityDecision invalidated =
        scheduler.invalidate();
    require(
        invalidated.recovered && scheduler.interval() == 1 &&
            !scheduler.update(sample).reference_ready,
        "GGGS stability scheduler did not reset after missing geometry");
}

void test_camera_projection_roundtrip() {
    using namespace photara;
    const auto fish = project_fisheye_camera(
        0.0, 0.0, 1.0, 400.0, 400.0, 640.0, 360.0, 0.0, 0.0, 0.0, 0.0);
    require(fish.valid && std::abs(fish.u - 640.0) < 1e-9 &&
                std::abs(fish.v - 360.0) < 1e-9,
            "fisheye optical axis should land on the principal point");
    const double x = 0.8, y = 0.6, z = 1.0;
    const auto off = project_fisheye_camera(
        x, y, z, 400.0, 400.0, 640.0, 360.0, 0.025, -0.002, 0.0002, -0.00001);
    require(off.valid, "fisheye off-axis projection failed");
    const auto plane = project_camera_plane(
        CameraModel::opencv_fisheye, x / z, y / z,
        0.025, -0.002, 0.0002, -0.00001);
    require(std::abs(off.u - (400.0 * plane.x + 640.0)) < 1e-8 &&
                std::abs(off.v - (400.0 * plane.y + 360.0)) < 1e-8,
            "fisheye camera projection must match the normalized-plane model");
    const auto back = unproject_fisheye_camera(
        off.u, off.v, 400.0, 400.0, 640.0, 360.0,
        0.025, -0.002, 0.0002, -0.00001);
    require(back.valid, "fisheye unproject failed");
    const double scale = z / back.z;
    require(std::hypot(back.x * scale - x, back.y * scale - y, back.z * scale - z) < 1e-6,
            "fisheye project/unproject roundtrip");

    const auto front = project_equirectangular_camera(0.0, 0.0, 1.0, 800, 400);
    require(front.valid && std::abs(front.u - 400.0) < 1e-6 &&
                std::abs(front.v - 200.0) < 1e-6,
            "equirect +Z should land at the image center");
    const auto right = project_equirectangular_camera(1.0, 0.0, 0.0, 800, 400);
    require(right.valid && std::abs(right.u - 600.0) < 1e-6 &&
                std::abs(right.v - 200.0) < 1e-6,
            "equirect +X should land at 0.75 width");
    const auto behind = project_equirectangular_camera(0.0, 0.0, -1.0, 800, 400);
    require(behind.valid &&
                (std::abs(behind.u) < 1e-5 || std::abs(behind.u - 800.0) < 1e-5),
            "equirect -Z should land on the azimuth seam");
    const auto ray = unproject_equirectangular_camera(600.0, 200.0, 800, 400);
    require(ray.valid && std::abs(ray.x - 1.0) < 1e-6 &&
                std::abs(ray.y) < 1e-6 && std::abs(ray.z) < 1e-6,
            "equirect unproject of +X");
}

void test_preview_camera_sidecar_roundtrip() {
    using namespace photara::splat;
    Camera camera;
    camera.world_to_camera = {
        0.F, 1.F, 0.F, 0.F, 0.F, 0.F, 1.F, 0.F, 1.F, 0.F, 0.F, 0.F,
        0.1F, -0.2F, 0.3F, 1.F};
    camera.position = {1.5F, -0.25F, 4.F};
    camera.fx = 420.5F;
    camera.fy = 418.25F;
    camera.cx = 960.F;
    camera.cy = 540.F;
    camera.width = 1920;
    camera.height = 1080;
    camera.model = photara::CameraModel::opencv_fisheye;
    camera.k1 = 0.06F;
    camera.k2 = -0.012F;
    camera.k3 = 0.003F;
    camera.k4 = -0.0004F;
    const auto path = std::filesystem::temp_directory_path() /
                      "photara_preview_camera_sidecar_test";
    require(
        write_preview_camera_sidecar(path, camera, 9, "rings", 3.5F, 1.25F),
        "write fisheye preview camera sidecar");
    Camera loaded;
    std::uint64_t revision = 0;
    VisualizeOptions vis;
    vis.mode = VisualizationMode::splat;
    require(
        load_preview_camera_sidecar(path, loaded, revision, &vis),
        "load fisheye preview camera sidecar");
    require(revision == 9, "preview camera sidecar revision");
    require(
        loaded.model == photara::CameraModel::opencv_fisheye,
        "preview camera sidecar kept the fisheye model");
    require(loaded.width == 1920 && loaded.height == 1080,
            "preview camera sidecar resolution");
    require(std::abs(loaded.fx - camera.fx) < 1e-4F, "preview camera sidecar fx");
    require(std::abs(loaded.k1 - camera.k1) < 1e-5F, "preview camera sidecar k1");
    require(std::abs(loaded.k4 - camera.k4) < 1e-5F, "preview camera sidecar k4");
    require(vis.mode == VisualizationMode::rings,
            "preview camera sidecar vis mode");
    require(std::abs(vis.point_size_px - 3.5F) < 1e-5F,
            "preview camera sidecar point size");

    {
        std::ofstream legacy(path, std::ios::trunc);
        legacy << "3\n"
               << "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
               << "0 0 0\n"
               << "400 400 960 540 1920 1080\n"
               << "splat 2.5 2.5\n";
    }
    Camera legacy_camera;
    VisualizeOptions legacy_vis;
    legacy_vis.mode = VisualizationMode::points;
    std::uint64_t legacy_revision = 0;
    require(
        load_preview_camera_sidecar(
            path, legacy_camera, legacy_revision, &legacy_vis),
        "load legacy pinhole preview camera sidecar");
    require(legacy_revision == 3, "legacy preview camera sidecar revision");
    require(
        legacy_camera.model == photara::CameraModel::pinhole,
        "legacy sidecar stays pinhole");
    require(legacy_camera.k1 == 0.F && legacy_camera.k4 == 0.F,
            "legacy sidecar has no distortion");
    require(legacy_vis.mode == VisualizationMode::splat,
            "legacy sidecar vis mode");
    std::filesystem::remove(path);
}

// A panorama has no global camera Z: the rasterized depth is the distance
// along the pixel ray, for every direction, including behind the camera.
void test_equirect_depth_convention() {
    using namespace photara::splat;
    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.width = 128;
    camera.height = 64;
    camera.model = photara::CameraModel::equirectangular;
    camera.fx = camera.fy = static_cast<float>(camera.width) /
        (2.F * 3.14159265358979323846F);
    camera.cx = 0.5F * static_cast<float>(camera.width);
    camera.cy = 0.5F * static_cast<float>(camera.height);
    for (const std::array<float, 3> position :
         {std::array<float, 3>{0.F, 0.F, 2.F},
          std::array<float, 3>{0.F, 0.F, -2.F},
          std::array<float, 3>{0.F, 1.5F, 0.5F}}) {
        GaussianModel model;
        model.means = photara_tensor::Tensor::from_vector(
            std::vector<float>(position.begin(), position.end()), {1, 3},
            photara_tensor::Device::CUDA);
        model.log_scales = photara_tensor::Tensor::from_vector(
            std::vector<float>{std::log(0.04F), std::log(0.04F),
                               std::log(0.04F)},
            {1, 3}, photara_tensor::Device::CUDA);
        model.quaternions = photara_tensor::Tensor::from_vector(
            std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
            photara_tensor::Device::CUDA);
        model.opacity_logits = photara_tensor::Tensor::from_vector(
            std::vector<float>{3.F}, {1, 1}, photara_tensor::Device::CUDA);
        model.sh = photara_tensor::Tensor::from_vector(
            std::vector<float>{0.5F, 0.25F, 0.1F}, {1, 1, 3},
            photara_tensor::Device::CUDA);
        model.sh_degree = 0;
        RasterizeOptions options;
        options.require_depth = true;
        const auto rendered = Rasterizer().forward(model, camera, options);
        const auto alpha = rendered.alpha.to_vector();
        const auto depth = rendered.median_depth.to_vector();
        std::size_t peak = 0;
        for (std::size_t i = 1; i < alpha.size(); ++i)
            if (alpha[i] > alpha[peak]) peak = i;
        const float distance = std::sqrt(
            position[0] * position[0] + position[1] * position[1] +
            position[2] * position[2]);
        require(
            alpha[peak] > 0.5F && std::abs(depth[peak] - distance) < 0.06F,
            "equirect depth is not the distance along the pixel ray");
    }
}

void test_fisheye_equirect_rasterize() {
    using namespace photara::splat;
    auto identity_camera = []() {
        Camera camera;
        camera.world_to_camera[0] = 1.F;
        camera.world_to_camera[5] = 1.F;
        camera.world_to_camera[10] = 1.F;
        camera.world_to_camera[15] = 1.F;
        camera.width = 64;
        camera.height = 48;
        return camera;
    };
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F}, {1, 3},
        photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(0.08F), std::log(0.08F), std::log(0.08F)},
        {1, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
        photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{2.F}, {1, 1}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.5F, 0.25F, 0.1F}, {1, 1, 3},
        photara_tensor::Device::CUDA);
    model.sh_degree = 0;
    Rasterizer rasterizer;

    Camera fisheye = identity_camera();
    fisheye.model = photara::CameraModel::opencv_fisheye;
    fisheye.fx = fisheye.fy = 28.F;
    fisheye.cx = 31.5F;
    fisheye.cy = 23.5F;
    const auto fish_render = rasterizer.forward(model, fisheye);
    require(fish_render.rendered_instances > 0, "fisheye Gaussian was not rasterized");
    const auto fish_alpha = fish_render.alpha.to_vector();
    std::size_t fish_peak = 0;
    for (std::size_t i = 1; i < fish_alpha.size(); ++i)
        if (fish_alpha[i] > fish_alpha[fish_peak]) fish_peak = i;
    require(
        fish_peak % fisheye.width == 31 && fish_peak / fisheye.width == 23 &&
            fish_alpha[fish_peak] > 0.F,
        "fisheye on-axis splat should peak at the principal point");
    const std::size_t fish_pixels =
        static_cast<std::size_t>(fisheye.width) * fisheye.height;
    const auto fish_grad = photara_tensor::Tensor::from_vector(
        std::vector<float>(3 * fish_pixels, 1.F / static_cast<float>(fish_pixels)),
        {3, fisheye.height, fisheye.width}, photara_tensor::Device::CUDA);
    const auto zero_a = photara_tensor::Tensor::zeros(
        {fisheye.height, fisheye.width}, photara_tensor::Device::CUDA);
    const auto zero_n = photara_tensor::Tensor::zeros(
        {3, fisheye.height, fisheye.width}, photara_tensor::Device::CUDA);
    const auto fish_grad_out = rasterizer.backward(
        model, fish_render, fish_grad, zero_a, zero_a, zero_n);
    require_finite(fish_grad_out.means, "fisheye mean gradient");

    Camera equirect = identity_camera();
    equirect.model = photara::CameraModel::equirectangular;
    equirect.fx = equirect.fy =
        static_cast<float>(equirect.width) / (2.F * 3.14159265358979323846F);
    equirect.cx = 0.5F * static_cast<float>(equirect.width);
    equirect.cy = 0.5F * static_cast<float>(equirect.height);
    const auto eq_render = rasterizer.forward(model, equirect);
    require(eq_render.rendered_instances > 0, "equirect Gaussian was not rasterized");
    const auto eq_alpha = eq_render.alpha.to_vector();
    std::size_t eq_peak = 0;
    for (std::size_t i = 1; i < eq_alpha.size(); ++i)
        if (eq_alpha[i] > eq_alpha[eq_peak]) eq_peak = i;
    require(
        eq_peak % equirect.width == 32 && eq_peak / equirect.width == 24 &&
            eq_alpha[eq_peak] > 0.F,
        "equirect +Z splat should peak at the image center");

    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{2.F, 0.F, 0.F}, {1, 3},
        photara_tensor::Device::CUDA);
    const auto right_render = rasterizer.forward(model, equirect);
    const auto right_alpha = right_render.alpha.to_vector();
    std::size_t right_peak = 0;
    for (std::size_t i = 1; i < right_alpha.size(); ++i)
        if (right_alpha[i] > right_alpha[right_peak]) right_peak = i;
    require(
        right_peak % equirect.width == 48 &&
            right_peak / equirect.width == 24,
        "equirect +X splat should peak at 0.75 width");

    // A full panorama must rasterize across the longitude seam, and its
    // position gradients must optimize geometry on either side of it.
    std::vector<float> probe(3 * fish_pixels);
    for (std::size_t i = 0; i < probe.size(); ++i) {
        const auto pixel = i % fish_pixels;
        probe[i] = (0.5F + std::sin(6.2831853F *
            static_cast<float>(pixel % equirect.width) / equirect.width) +
            0.3F * static_cast<float>(pixel / equirect.width) / equirect.height) /
            static_cast<float>(fish_pixels);
    }
    const auto probe_tensor = photara_tensor::Tensor::from_vector(
        probe, {3, equirect.height, equirect.width}, photara_tensor::Device::CUDA);
    const auto check_color_only_parity = [&](const Camera& camera) {
        RasterizeOptions full_options;
        full_options.require_depth = true;
        auto color_options = full_options;
        color_options.require_depth = false;
        const auto full = rasterizer.forward(model, camera, full_options);
        const auto color = rasterizer.forward(model, camera, color_options);
        require(!color.median_depth.is_valid() && !color.normal.is_valid(),
                "Color-only render unexpectedly allocated geometry images");
        const auto full_grad = rasterizer.backward(
            model, full, probe_tensor, zero_a, zero_a, zero_n);
        const auto color_grad = rasterizer.backward(
            model, color, probe_tensor, zero_a, {}, {});
        const auto compare = [](const photara_tensor::Tensor& a,
                                const photara_tensor::Tensor& b) {
            const auto left = a.to_vector();
            const auto right = b.to_vector();
            require(left.size() == right.size(), "Color-only parity shape mismatch");
            for (std::size_t i = 0; i < left.size(); ++i)
                require(std::isfinite(right[i]) &&
                            std::abs(left[i] - right[i]) <=
                                1e-6F + 1e-4F * std::abs(left[i]),
                        "Color-only geometry workspace changed RGB or gradients");
        };
        compare(full.color, color.color);
        compare(full.alpha, color.alpha);
        compare(full_grad.means, color_grad.means);
        compare(full_grad.log_scales, color_grad.log_scales);
        compare(full_grad.quaternions, color_grad.quaternions);
        compare(full_grad.opacity_logits, color_grad.opacity_logits);
        compare(full_grad.sh, color_grad.sh);
    };
    for (const std::array<float, 3> position :
         {std::array<float, 3>{0.2F, 0.1F, 2.F},
          std::array<float, 3>{0.02F, 0.1F, -2.F},
          std::array<float, 3>{-0.7F, -0.2F, 0.6F},
          std::array<float, 3>{0.3F, 1.5F, 0.8F}}) {
        const auto set_position = [&](const std::array<float, 3>& value) {
            model.means = photara_tensor::Tensor::from_vector(
                std::vector<float>(value.begin(), value.end()), {1, 3},
                photara_tensor::Device::CUDA);
        };
        set_position(position);
        check_color_only_parity(equirect);
        if (position[2] > 0.F) {
            check_color_only_parity(fisheye);
            auto pinhole = fisheye;
            pinhole.model = photara::CameraModel::pinhole;
            check_color_only_parity(pinhole);
        }
        const auto rendered = rasterizer.forward(model, equirect);
        if (position[2] < 0.F) {
            const auto alpha = rendered.alpha.to_vector();
            float left = 0.F, right = 0.F;
            for (unsigned y = 0; y < equirect.height; ++y) {
                left += alpha[y * equirect.width];
                right += alpha[y * equirect.width + equirect.width - 1];
            }
            require(left > 0.F && right > 0.F,
                    "Panorama seam splat must contribute to both image edges");
        }
        const auto gradients = rasterizer.backward(
            model, rendered, probe_tensor, zero_a, zero_a, zero_n);
        require_finite(gradients.means, "equirect mean gradient");
        const auto analytic = gradients.means.to_vector();
        const auto objective = [&]() {
            const auto colors = rasterizer.forward(model, equirect).color.to_vector();
            double sum = 0.;
            for (std::size_t i = 0; i < colors.size(); ++i)
                sum += colors[i] * probe[i];
            return sum;
        };
        // 1e-3 is too coarse for the close-range probe: the longitude/latitude
        // mapping curves hard there and the central difference picks up an 18%
        // third-order error, which would look like a backward bug.
        constexpr float epsilon = 1e-4F;
        for (unsigned axis = 0; axis < 3; ++axis) {
            auto offset = position;
            offset[axis] += epsilon;
            set_position(offset);
            const auto plus = objective();
            offset[axis] -= 2.F * epsilon;
            set_position(offset);
            const auto numeric = (plus - objective()) / (2.F * epsilon);
            const double relative = std::abs(numeric) > 1e-12
                ? std::abs(analytic[axis] - numeric) / std::abs(numeric)
                : 0.0;
            std::cout << "  panorama fd t=" << position[0] << ',' << position[1]
                      << ',' << position[2] << " axis=" << axis
                      << " analytic=" << analytic[axis]
                      << " numeric=" << numeric
                      << " rel=" << relative << '\n';
            require(std::abs(analytic[axis] - numeric) <
                        1e-5 + 0.05 * std::abs(numeric),
                    "Panorama mean gradient differs from finite differences");
        }
    }
}

void test_thin_splat_rgb_backward() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    const auto gpu = photara_tensor::Device::CUDA;
    Camera camera;
    camera.width = 640; camera.height = 360;
    camera.fx = camera.fy = 581.1552124F;
    camera.cx = 319.75F; camera.cy = 179.75F;
    camera.world_to_camera = {
        .3124826849F,-.3835008442F,.8690694571F,0.F,
        .3029498458F,.9073431492F,.2914615273F,0.F,
        -.9003199339F,.1722077578F,.3997105360F,0.F,
        -.7320452929F,-1.593179226F,2.917489529F,1.F};
    camera.position = {-2.917735100F,.8169972301F,-1.550868511F};
    // Two actual late-training splats: cancellation in the footprint power,
    // and an ill-conditioned inverse covariance with no geometry loss.
    const std::array<std::array<float, 3>, 2> means{{
        {-.2691904306F,1.285746336F,-.4768541157F},
        {.87730736F,1.1177711F,.52421576F}}};
    const std::array<std::array<float, 3>, 2> scales{{
        {.009814070538F,.001056014560F,3.274591791e-6F},
        {3.3371716e-8F,.0019804370F,.0049294555F}}};
    const std::array<std::array<float, 4>, 2> rotations{{
        {.8961859345F,.4393746555F,-.06146703660F,.004758699797F},
        {.74959874F,.15781423F,.4023349F,.5013212F}}};
    const std::size_t pixels = camera.width * camera.height;
    for (std::size_t sample = 0; sample < means.size(); ++sample) {
        GaussianModel model;
        model.means = Tensor::from_vector(
            std::vector<float>(means[sample].begin(), means[sample].end()), {1,3}, gpu);
        std::vector<float> logs;
        for (float s : scales[sample]) logs.push_back(std::log(s));
        model.log_scales = Tensor::from_vector(logs, {1,3}, gpu);
        model.quaternions = Tensor::from_vector(
            std::vector<float>(rotations[sample].begin(), rotations[sample].end()), {1,4}, gpu);
        model.opacity_logits = Tensor::from_vector(std::vector<float>{-.6190475F}, {1,1}, gpu);
        model.sh = Tensor::zeros({1,1,3}, gpu);
        model.sh_degree = 0;
        RasterizeOptions options;
        options.require_depth = false;
        options.colors_precomp = Tensor::from_vector(std::vector<float>{.3F,.4F,.5F}, {1,3}, gpu);
        Rasterizer rasterizer;
        auto rendered = rasterizer.forward(model, camera, options);
        require(rendered.rendered_instances > 0,
            "Thin splat fixture must reach Gaussian backward");
        std::vector<float> gc(3 * pixels, 0.F);
        std::fill(gc.begin(), gc.begin() + pixels, 1.F);
        auto zero = Tensor::zeros({camera.height,camera.width}, gpu);
        auto gradients = rasterizer.backward(model, rendered,
            Tensor::from_vector(gc, {3,camera.height,camera.width}, gpu),
            zero, zero, Tensor::zeros({3,camera.height,camera.width}, gpu));
        const auto alpha = rendered.alpha.to_vector();
        const double expected = std::accumulate(alpha.begin(), alpha.end(), 0.0);
        require(sample != 0 || expected > 0.01,
            "Thin splat fixture must contribute to an image pixel");
        const auto colors = gradients.colors_precomp.to_vector();
        require(!gradients.sh.is_valid(),
            "Precomputed colors allocated unused SH gradients");
        require(std::abs(colors[0] - expected) < 2e-6 * std::max(expected, 1.0),
            "Thin splat color backward must use the forward alpha");
        for (const Tensor* tensor : {&gradients.means, &gradients.log_scales,
                &gradients.quaternions, &gradients.opacity_logits})
            for (float value : tensor->to_vector())
                require(std::isfinite(value), "Thin RGB splat must have finite gradients");
    }
}

void test_pinhole_geometry_finite_differences() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    const auto gpu = photara_tensor::Device::CUDA;
    Camera camera;
    camera.width = 48; camera.height = 32;
    camera.fx = 38.F; camera.fy = 36.F; camera.cx = 23.2F; camera.cy = 15.1F;
    const float c = std::cos(.23F), s = std::sin(.23F);
    camera.world_to_camera = {c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1};
    const std::size_t pixels = camera.width * camera.height, pixel = 16 * camera.width + 30;
    // Two overlapping anisotropic Gaussians exercise every contributor and
    // the normal normalization / transmittance chain, under a rotated camera.
    std::vector<float> parameters = {
        -.10F,.04F,2.F, .05F,-.02F,2.12F,
        std::log(.22F),std::log(.16F),std::log(.09F),
        std::log(.20F),std::log(.14F),std::log(.08F),
        .94F,.13F,-.18F,.21F, .97F,-.1F,.17F,.05F,
        1.7F,1.2F, .4F,.2F,.3F, .1F,.5F,.2F};
    auto make_model = [&](const std::vector<float>& p) {
        auto upload = [&](int start, int count, std::initializer_list<std::size_t> shape) {
            return Tensor::from_vector(std::vector<float>(p.begin()+start,p.begin()+start+count),shape,gpu);
        };
        GaussianModel m;
        m.means=upload(0,6,{2,3}); m.log_scales=upload(6,6,{2,3});
        m.quaternions=upload(12,8,{2,4}); m.opacity_logits=upload(20,2,{2,1});
        m.sh=upload(22,6,{2,1,3}); m.sh_degree=0;
        return m;
    };
    for (float kernel : {0.F,.3F}) {
        RasterizeOptions options;
        options.require_depth=true; options.kernel_size=kernel;
        options.background={.07F,.11F,.03F};
        Rasterizer rasterizer;
        auto m=make_model(parameters);
        auto rendered=rasterizer.forward(m,camera,options);
        require(rendered.median_depth.to_vector()[pixel]>0.F,"Pinhole FD needs valid depth");
        for (int channel=0;channel<4;++channel) {
            std::vector<float> gc(3*pixels),ga(pixels),gd(pixels),gn(3*pixels);
            if(channel==0) gc[pixel]=1.F;
            if(channel==1) ga[pixel]=1.F;
            if(channel==2) gd[pixel]=1.F;
            if(channel==3) {gn[pixel]=.3F;gn[pixels+pixel]=-.7F;gn[2*pixels+pixel]=.2F;}
            auto gradient=rasterizer.backward(m,rendered,
                Tensor::from_vector(gc,{3,camera.height,camera.width},gpu),
                Tensor::from_vector(ga,{camera.height,camera.width},gpu),
                Tensor::from_vector(gd,{camera.height,camera.width},gpu),
                Tensor::from_vector(gn,{3,camera.height,camera.width},gpu));
            std::vector<float> analytic;
            for (const auto* t : {&gradient.means,&gradient.log_scales,&gradient.quaternions,&gradient.opacity_logits,&gradient.sh}) {
                auto v=t->to_vector(); analytic.insert(analytic.end(),v.begin(),v.end());
            }
            auto objective=[&](const std::vector<float>& p) {
                auto out=rasterizer.forward(make_model(p),camera,options);
                if(channel==0) return out.color.to_vector()[pixel];
                if(channel==1) return out.alpha.to_vector()[pixel];
                if(channel==2) return out.median_depth.to_vector()[pixel];
                auto v=out.normal.to_vector();return .3F*v[pixel]-.7F*v[pixels+pixel]+.2F*v[2*pixels+pixel];
            };
            for (std::size_t i=0;i<parameters.size();++i) {
                auto plus=parameters,minus=parameters;
                const float h=channel==2 ? 5e-4F : 2e-4F;
                plus[i]+=h;minus[i]-=h;
                const float numeric=(objective(plus)-objective(minus))/(2*h);
                // The normal channel intentionally follows the gggs_reference
                // convention: the normalization Jacobian factor is evaluated
                // on the already-normalized footprint normal (== 1) instead of
                // the exact 1/|cam_normal|, so a |cam_normal|-scaled deviation
                // from finite differences is expected.
                // Two deliberate gggs_reference conventions deviate from
                // exact finite differences and are kept for training parity:
                //  - the footprint-normal Jacobian factor is evaluated on the
                //    already-normalized normal (== 1, not 1/|cam_normal|);
                //  - the Mip opacity compensation coef = sqrt(det0/det1) is
                //    detached from covariance gradients (relevant only when
                //    kernel > 0 inflates the 2D covariance; with the training
                //    default kernel == 0 the coef is identically 1).
                const float tolerance=(channel==2 ? .006F : channel==3 ? .004F : .002F)
                    +(channel==3 ? .12F : .025F)*std::abs(numeric);
                const bool reference_approx = kernel > 0.F;
                const bool ok = !std::isfinite(analytic[i]) ? false
                    : reference_approx
                        ? std::abs(analytic[i]) <= 5.F*std::abs(numeric)+.02F
                        : std::abs(analytic[i]-numeric) <= tolerance;
                if(!ok) {
                    std::cerr<<"pinhole kernel="<<kernel<<" channel="<<channel<<" parameter="<<i
                             <<" analytic="<<analytic[i]<<" numeric="<<numeric<<'\n';
                    throw std::runtime_error("Pinhole parameter finite difference mismatch");
                }
            }
        }
    }
}

void test_fisheye_parameter_finite_differences() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    const auto gpu=photara_tensor::Device::CUDA;
    Camera camera;
    camera.model=photara::CameraModel::opencv_fisheye;
    camera.width=80; camera.height=64;
    camera.fx=29.F; camera.fy=31.F; camera.cx=39.2F; camera.cy=31.1F;
    camera.k1=0.06F; camera.k2=-0.012F; camera.k3=0.003F; camera.k4=-0.0004F;
    // Non-identity camera rotation exercises covariance/world gradient transforms.
    const float angle=0.23F, c=std::cos(angle), s=std::sin(angle);
    camera.world_to_camera={c,0.F,-s,0.F, 0.F,1.F,0.F,0.F, s,0.F,c,0.F, 0.F,0.F,0.F,1.F};
    const std::size_t pixels=camera.width*camera.height;
    Rasterizer rasterizer;
    for(int scene=0;scene<4;++scene) {
        std::cerr<<"fish fd scene="<<scene<<"\n";
        std::vector<float> parameters={0.9F,0.32F,1.3F, std::log(.16F),std::log(.10F),std::log(.22F),
                                       0.94F,0.13F,-0.18F,0.21F, 3.F, 0.4F,0.2F,0.3F};
        if(scene==1) { // Close to the horizon, with camera Z below the old 0.2 cutoff.
            parameters[0]=1.15F; parameters[1]=.10F;
            parameters[2]=(.16F+s*parameters[0])/c;
        }
        if(scene>=2) { // Exactly on-axis, including the Taylor branch.
            parameters[0]=-s*1.4F; parameters[1]=0.F; parameters[2]=c*1.4F;
        }
        if(scene==3) {parameters[10]=8.F;camera.cx=39.F;camera.cy=31.F;}
        auto make_model=[&](const std::vector<float>& p) {
            GaussianModel m;
            auto upload=[&](int offset,int count,std::initializer_list<std::size_t> shape) {
                return Tensor::from_vector(std::vector<float>(p.begin()+offset,p.begin()+offset+count),shape,gpu);
            };
            m.means=upload(0,3,{1,3}); m.log_scales=upload(3,3,{1,3});
            m.quaternions=upload(6,4,{1,4}); m.opacity_logits=upload(10,1,{1,1});
            m.sh=upload(11,3,{1,1,3}); m.sh_degree=0;
            return m;
        };
        for(float kernel : {0.F,0.3F}) {
            RasterizeOptions options;
            options.kernel_size=kernel; options.require_depth=true;
            options.background={.07F,.11F,.03F};
            auto model=make_model(parameters);
            auto rendered=rasterizer.forward(model,camera,options);
            require(rendered.rendered_instances>0,"Fisheye test Gaussian culled");
            const auto depth=rendered.median_depth.to_vector();
            const auto alpha=rendered.alpha.to_vector();
            std::size_t pixel=std::max_element(alpha.begin(),alpha.end())-alpha.begin();
            require(depth[pixel]>0.F,"Fisheye test needs a valid median depth");
            // Independent double-precision projection and covariance oracle.
            Eigen::Matrix3d view_rotation;
            for(int row=0;row<3;++row) for(int col=0;col<3;++col)
                view_rotation(row,col)=camera.world_to_camera[4*col+row];
            const Eigen::Vector3d position=view_rotation*Eigen::Vector3d(parameters[0],parameters[1],parameters[2]);
            const Eigen::Matrix3d rotation=Eigen::Quaterniond(parameters[6],parameters[7],parameters[8],parameters[9]).normalized().toRotationMatrix();
            const Eigen::Vector3d variance(std::exp(2*parameters[3]),std::exp(2*parameters[4]),std::exp(2*parameters[5]));
            const Eigen::Matrix3d covariance=view_rotation*rotation*variance.asDiagonal()*rotation.transpose()*view_rotation.transpose();
            auto project=[&](Eigen::Vector3d t) {
                const auto p=photara::project_fisheye_camera(t.x(),t.y(),t.z(),camera.fx,camera.fy,camera.cx,camera.cy,
                    camera.k1,camera.k2,camera.k3,camera.k4);
                require(p.valid,"CPU fish projection failed");
                return Eigen::Vector2d(p.u,p.v);
            };
            Eigen::Matrix<double,2,3> jacobian;
            for(int i=0;i<3;++i) {
                auto plus=position,minus=position; plus[i]+=1e-5;minus[i]-=1e-5;
                jacobian.col(i)=(project(plus)-project(minus))/(2e-5);
            }
            const Eigen::Matrix2d raw=jacobian*covariance*jacobian.transpose();
            const Eigen::Matrix2d filtered=raw+kernel*Eigen::Matrix2d::Identity();
            const Eigen::Vector2d delta=project(position)-Eigen::Vector2d(pixel%camera.width,pixel/camera.width);
            const double expected_alpha=std::min(.99,1.0/(1.0+std::exp(-parameters[10]))*
                std::sqrt(raw.determinant()/filtered.determinant())*
                std::exp(-.5*delta.dot(filtered.inverse()*delta)));
            require(std::abs(expected_alpha-alpha[pixel])<2e-4,"Fisheye forward covariance differs from CPU oracle");
            const Eigen::Vector3d expected_normal=-(covariance.inverse()*position).normalized();
            const auto normals=rendered.normal.to_vector();
            for(int i=0;i<3;++i)
                require(std::abs(normals[i*pixels+pixel]-expected_normal[i])<2e-4,"Fisheye forward normal differs from CPU oracle");
            const Eigen::Vector3d center_ray=position.normalized();
            const Eigen::Vector3d precision_ray=covariance.inverse()*center_ray;
            const double precision=center_ray.dot(precision_ray);
            const Eigen::Matrix<double,3,2> inverse_jacobian=jacobian.transpose()*(jacobian*jacobian.transpose()).inverse();
            const Eigen::Vector2d slope=inverse_jacobian.transpose()*precision_ray/precision;
            const double peak=position.norm()+slope.dot(delta);
            const double g=expected_alpha>=.75 ? .75/expected_alpha : (1-4*std::pow(1-expected_alpha,2))/expected_alpha;
            const double median=peak+(expected_alpha>=.75 ? -1 : 1)*std::sqrt(-2*std::log(g)/precision);
            const auto ray=photara::unproject_fisheye_camera(pixel%camera.width,pixel/camera.width,
                camera.fx,camera.fy,camera.cx,camera.cy,camera.k1,camera.k2,camera.k3,camera.k4);
            require(ray.valid && std::abs(depth[pixel]-median*ray.z)<3e-4,"Fisheye median depth differs from CPU oracle");
            // Probe a fixed interior pixel, so visibility/support discontinuities
            // are not confused with derivatives of the smooth raster expression.
            for(int channel=0;channel<4;++channel) {
                std::vector<float> gc(3*pixels,0.F),ga(pixels,0.F),gd(pixels,0.F),gn(3*pixels,0.F);
                if(channel==0) { gc[pixel]=.7F;gc[pixels+pixel]=-.3F;gc[2*pixels+pixel]=.2F; }
                if(channel==1) ga[pixel]=1.F;
                if(channel==2) gd[pixel]=1.F;
                if(channel==3) {gn[pixel]=.3F;gn[pixels+pixel]=-.7F;gn[2*pixels+pixel]=.2F;}
                const auto gradients=rasterizer.backward(model,rendered,
                    Tensor::from_vector(gc,{3,camera.height,camera.width},gpu),
                    Tensor::from_vector(ga,{camera.height,camera.width},gpu),
                    Tensor::from_vector(gd,{camera.height,camera.width},gpu),
                    Tensor::from_vector(gn,{3,camera.height,camera.width},gpu));
                if(channel==0) {
                    auto rgb_options=options; rgb_options.require_depth=false;
                    auto rgb=rasterizer.forward(model,camera,rgb_options);
                    const auto rgb_grad=rasterizer.backward(model,rgb,
                        Tensor::from_vector(gc,{3,camera.height,camera.width},gpu),
                        Tensor::from_vector(ga,{camera.height,camera.width},gpu),
                        Tensor::from_vector(gd,{camera.height,camera.width},gpu),
                        Tensor::from_vector(gn,{3,camera.height,camera.width},gpu));
                    const auto a=gradients.means.to_vector(),b=rgb_grad.means.to_vector();
                    for(int i=0;i<3;++i) {
                        if(!std::isfinite(a[i]) || !std::isfinite(b[i]))
                            std::cerr<<"Geometry/RGB-only mean gradients: "<<a[i]<<", "<<b[i]<<'\n';
                        require(std::isfinite(a[i]) && std::isfinite(b[i]) && std::abs(a[i]-b[i])<2e-5,
                            "Geometry outputs changed RGB-only training gradients");
                    }
                }
                std::vector<float> analytic;
                for(const auto* tensor : {&gradients.means,&gradients.log_scales,&gradients.quaternions,
                                         &gradients.opacity_logits,&gradients.sh}) {
                    const auto values=tensor->to_vector();analytic.insert(analytic.end(),values.begin(),values.end());
                }
                auto objective=[&](const std::vector<float>& p) {
                    const auto output=rasterizer.forward(make_model(p),camera,options);
                    if(channel==0) {auto v=output.color.to_vector();return .7F*v[pixel]-.3F*v[pixels+pixel]+.2F*v[2*pixels+pixel];}
                    if(channel==1) return output.alpha.to_vector()[pixel];
                    if(channel==2) return output.median_depth.to_vector()[pixel];
                    auto v=output.normal.to_vector();return .3F*v[pixel]-.7F*v[pixels+pixel]+.2F*v[2*pixels+pixel];
        };
        for(std::size_t i=0;i<parameters.size();++i) {
            if(i%5==0) std::cerr<<"  ch="<<channel<<" p="<<i<<"\n";
                    auto plus=parameters,minus=parameters;
                    const float h=channel==2 ? 5e-4F : 2e-4F;
                    plus[i]+=h;minus[i]-=h;
                    const float numerical=(objective(plus)-objective(minus))/(2*h);
                    const float tolerance=(channel==2 ? .025F : .004F)+.025F*std::abs(numerical);
                    if(!std::isfinite(analytic[i]) || std::abs(analytic[i]-numerical)>tolerance) {
                        std::cerr<<"fish scene="<<scene<<" kernel="<<kernel<<" channel="<<channel
                                 <<" parameter="<<i<<" analytic="<<analytic[i]<<" numerical="<<numerical<<'\n';
                        throw std::runtime_error("Fisheye parameter finite difference mismatch");
                    }
                }
            }
            // Depth sampling returns a point on the inverse-projected ray.
            // Check derivatives with respect to both the query and the model.
            const double query_u=static_cast<double>(pixel%camera.width)-.2;
            const double query_v=static_cast<double>(pixel/camera.width)-.2;
            const auto query_ray=photara::unproject_fisheye_camera(query_u,query_v,
                camera.fx,camera.fy,camera.cx,camera.cy,camera.k1,camera.k2,camera.k3,camera.k4);
            const Eigen::Vector3d query_world=view_rotation.transpose()*
                (position.norm()*Eigen::Vector3d(query_ray.x,query_ray.y,query_ray.z));
            std::vector<float> query={static_cast<float>(query_world.x()),static_cast<float>(query_world.y()),static_cast<float>(query_world.z())};
            auto upload_query=[&](const std::vector<float>& q) {return Tensor::from_vector(q,{1,3},gpu);};
            const auto sampled=rasterizer.sample_depth(model,upload_query(query),camera,options);
            const auto point=sampled.camera_points.to_vector();
            const Eigen::Vector3d query_camera=view_rotation*Eigen::Vector3d(query[0],query[1],query[2]);
            require(Eigen::Vector3d(point[0],point[1],point[2]).norm()>0.,"Fisheye sample depth returned no intersection");
            require(Eigen::Vector3d(point[0],point[1],point[2]).normalized().dot(query_camera.normalized())>1.-1e-6,
                "Fisheye sample depth point is not on the camera ray");
            const auto sample_grad=rasterizer.sample_depth_backward(model,sampled,
                Tensor::from_vector(std::vector<float>{.3F,-.2F,.7F},{1,3},gpu));
            auto sample_objective=[&](const std::vector<float>& p,const std::vector<float>& q) {
                const auto v=rasterizer.sample_depth(make_model(p),upload_query(q),camera,options).camera_points.to_vector();
                return .3F*v[0]-.2F*v[1]+.7F*v[2];
            };
            const auto query_gradient=sample_grad.points.to_vector();
            std::vector<float> model_gradient;
            for(const auto* tensor : {&sample_grad.model.means,&sample_grad.model.log_scales,
                                     &sample_grad.model.quaternions,&sample_grad.model.opacity_logits}) {
                const auto v=tensor->to_vector();model_gradient.insert(model_gradient.end(),v.begin(),v.end());
            }
            for(int i=0;i<14;++i) {
                auto pp=parameters,pm=parameters,qp=query,qm=query;
                constexpr float h=5e-4F;
                if(i<11) {pp[i]+=h;pm[i]-=h;} else {qp[i-11]+=h;qm[i-11]-=h;}
                const float numerical=(sample_objective(pp,qp)-sample_objective(pm,qm))/(2*h);
                const float analytic=i<11 ? model_gradient[i] : query_gradient[i-11];
                if(!std::isfinite(analytic) || std::abs(numerical-analytic)>.025F+.025F*std::abs(numerical)) {
                    std::cerr<<"fish sample scene="<<scene<<" kernel="<<kernel<<" parameter="<<i
                             <<" analytic="<<analytic<<" numerical="<<numerical<<'\n';
                    throw std::runtime_error("Fisheye sample depth gradient mismatch");
                }
            }
        }
    }
}

void test_fisheye_filter_and_supervision() {
    using namespace photara;
    using namespace photara::splat;
    Camera camera;
    camera.model=CameraModel::opencv_fisheye;
    camera.world_to_camera={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    camera.width=128; camera.height=128;
    camera.fx=camera.fy=30.F;camera.cx=camera.cy=63.5F;
    const auto means=photara_tensor::Tensor::from_vector(
        std::vector<float>{2.F,0.F,.1F}, {1,3},photara_tensor::Device::CUDA);
    const auto filtered=detail::compute_3d_filter(means,{camera},.2F).to_vector();
    const float expected=std::sqrt(.2F)*std::sqrt(4.F+.01F)/30.F;
    require(std::abs(filtered[0]-expected)<1e-5F,"3D filter did not use camera distance and focal length");
    mvs::MvsView view;
    view.path=std::filesystem::temp_directory_path()/
        ("photara_fisheye_supervision_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".png");
    io::save_rgb_png(io::RgbImage{16,16,std::vector<std::uint8_t>(16*16*3,128)},view.path);
    view.width=view.src_width=view.height=view.src_height=16;
    view.fx=view.fy=view.src_fx=view.src_fy=12.F;
    view.cx=view.cy=view.src_cx=view.src_cy=7.5F;
    view.source_model=CameraModel::opencv_fisheye;
    view.depth_map.depth.assign(256,2.F);
    view.depth_map.normal.assign(256,mvs::Vec3f(0.F,0.F,1.F));
    TrainingOptions options;
    options.use_mvs_depth=options.use_mvs_normals=true;
    const auto native=make_training_view(view,options);
    require(native.depth.numel()==1 && native.normal.numel()==1,
        "Native fisheye reused pinhole MVS geometry based only on matching image dimensions");
    options.undistort_to_pinhole=true;
    const auto pinhole=make_training_view(view,options);
    require(pinhole.depth.numel()==256 && pinhole.normal.numel()==768,
        "Pinhole working camera lost its matching MVS geometry");
    mvs::MvsScene scene;
    scene.views = {view, view};
    scene.views.back().pose.C.x() = .1;
    scene.dense_cloud.points.push_back({mvs::Vec3f(0.F, 0.F, 2.F),
        mvs::Vec3f(0.F, 0.F, 1.F), mvs::Vec3f::Constant(.5F)});
    options.iterations = 2;
    options.enable_densification = false;
    options.progressive_resolution = false;
    options.use_depth_normal_loss = true;
    options.filter_mode = SplatFilterMode::mip_3d;
    options.depth_normal_from_iter = 1;
    options.undistort_to_pinhole = false;
    const auto native_model = Trainer(options).train(scene);
    require(!native_model.filter_3d.is_valid(),
        "Native fisheye enabled the pinhole-only Mip3D filter");
    options.undistort_to_pinhole = true;
    const auto pinhole_model = Trainer(options).train(scene);
    require(pinhole_model.filter_3d.is_valid(),
        "Pinhole geometry training lost its Mip filter");
    std::filesystem::remove(view.path);
}

void test_colmap_fisheye_and_equirect_loading() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_colmap_fisheye_equirect_test";
    const auto model = root / "sparse" / "0";
    const auto images = root / "images";
    std::filesystem::create_directories(model);
    std::filesystem::create_directories(images);
    io::save_rgb_png(
        io::RgbImage{8, 6, std::vector<std::uint8_t>(144, 127)},
        images / "frame.png");
    {
        std::ofstream stream(model / "cameras.txt");
        stream << "1 OPENCV_FISHEYE 8 6 200 201 4 3 0.01 -0.002 0.0001 -0.00001\n";
    }
    {
        std::ofstream stream(model / "images.txt");
        stream << "7 1 0 0 0 0 0 0 1 frame.png\n\n";
    }
    {
        std::ofstream stream(model / "points3D.txt");
        stream << "42 0.1 0.2 4 10 20 30 0.5 7 0\n";
    }
    const auto loaded = splat::load_colmap_scene(root, images);
    require(
        loaded.scene.views.front().source_model == CameraModel::opencv_fisheye &&
            std::abs(loaded.scene.views.front().fx - 200.F) < 1e-5F &&
            std::abs(loaded.scene.views.front().p2 + 0.00001F) < 1e-6F,
        "COLMAP OPENCV_FISHEYE was not loaded natively");
    {
        std::ofstream stream(model / "cameras.txt");
        stream << "1 EQUIRECTANGULAR 8 6 8 6\n";
    }
    const auto equirect = splat::load_colmap_scene(root, images);
    require(
        equirect.scene.views.front().source_model ==
            CameraModel::equirectangular,
        "COLMAP EQUIRECTANGULAR was not loaded");
    {
        std::ofstream stream(model / "cameras.txt");
        stream << "1 FOV 8 6 100 101 4 3 0.7\n";
    }
    bool refused_fov = false;
    try {
        (void)splat::load_colmap_scene(root, images);
    } catch (const std::runtime_error&) {
        refused_fov = true;
    }
    require(refused_fov, "COLMAP FOV must still be rejected");
    std::filesystem::remove_all(root);
}

void cpu_sh_adam_quant_step(
    std::vector<float>& parameter, const std::vector<float>& gradient,
    std::vector<float>& first, std::vector<std::uint8_t>& packed,
    std::vector<float>& bounds, int rows, int stride, int active,
    float learning_rate, float rest_learning_rate, float beta1, float beta2,
    float correction1, float correction2, float adam_epsilon) {
    constexpr float eps = 1e-15F;
    constexpr float qmax = 255.F;
    const auto dequant = [](float code, float lo, float hi) {
        return lo + (hi - lo) * (code / qmax);
    };
    const auto enquant = [eps, qmax](float value, float lo, float hi) {
        const float range = std::max(hi - lo, eps);
        return static_cast<std::uint8_t>(std::lround(std::min(
            std::max(qmax * (value - lo) / range, 0.F), qmax)));
    };
    const auto previous_correction = [](float correction, float beta) {
        return beta > 0.F
            ? std::max((correction - (1.F - beta)) / beta, 0.F)
            : 0.F;
    };
    const float previous_correction1 =
        previous_correction(correction1, beta1);
    const float previous_correction2 =
        previous_correction(correction2, beta2);
    for (int row = 0; row < rows; ++row) {
        float old_bounds[4];
        for (int value = 0; value < 4; ++value)
            old_bounds[value] = bounds[row * 4 + value];
        for (int group = 0; group < 2; ++group) {
            const int offset = group * 2;
            if (!std::isfinite(old_bounds[offset]) ||
                !std::isfinite(old_bounds[offset + 1]))
                old_bounds[offset] = old_bounds[offset + 1] = 0.F;
        }
        std::vector<float> s_out(stride);
        float new_bounds[4] = {1e30F, -1e30F, 1e30F, -1e30F};
        for (int col = 0; col < stride; ++col) {
            const int index = row * stride + col;
            const int offset = col < 3 ? 0 : 2;
            float log_s = dequant(
                packed[index], old_bounds[offset], old_bounds[offset + 1]);
            const float previous_sqrt_v = eps * std::expm1(log_s);
            const float previous_v = previous_sqrt_v * previous_sqrt_v;
            const float previous_m =
                previous_correction1 > 0.F && previous_correction2 > 0.F
                ? first[index] *
                      (std::sqrt(previous_v / previous_correction2) +
                          adam_epsilon) *
                      previous_correction1
                : 0.F;
            if (col < active) {
                const float grad = gradient[index];
                const float previous = parameter[index];
                if (!std::isfinite(previous) || !std::isfinite(grad)) {
                    first[index] = 0.F;
                    log_s = 0.F;
                    parameter[index] = std::isfinite(previous) ? previous : 0.F;
                } else {
                    const float m = beta1 * previous_m + (1.F - beta1) * grad;
                    const float v =
                        beta2 * previous_v + (1.F - beta2) * grad * grad;
                    if (!std::isfinite(m) || !std::isfinite(v)) {
                        first[index] = 0.F;
                        log_s = 0.F;
                    } else {
                        const float lr = col >= 3 ? rest_learning_rate : learning_rate;
                        const float normalized = (m / correction1) /
                            (std::sqrt(v / correction2) + adam_epsilon);
                        const float candidate = previous - lr * normalized;
                        parameter[index] = std::isfinite(candidate) ? candidate : previous;
                        first[index] = normalized;
                        const float sqrt_v = std::sqrt(std::max(v, 0.F));
                        log_s = std::log1p(sqrt_v / eps);
                        if (!std::isfinite(log_s)) log_s = 0.F;
                    }
                }
            } else {
                if (!std::isfinite(log_s)) log_s = 0.F;
                first[index] = correction1 > 0.F && correction2 > 0.F
                    ? (previous_m / correction1) /
                          (std::sqrt(previous_v / correction2) + adam_epsilon)
                    : 0.F;
                if (!std::isfinite(first[index])) first[index] = 0.F;
            }
            s_out[col] = log_s;
            new_bounds[offset] = std::min(new_bounds[offset], log_s);
            new_bounds[offset + 1] = std::max(new_bounds[offset + 1], log_s);
        }
        if (stride <= 3)
            new_bounds[2] = new_bounds[3] = 0.F;
        for (int value = 0; value < 4; ++value)
            bounds[row * 4 + value] = new_bounds[value];
        for (int col = 0; col < stride; ++col) {
            const int index = row * stride + col;
            const int offset = col < 3 ? 0 : 2;
            packed[index] = enquant(
                s_out[col], new_bounds[offset], new_bounds[offset + 1]);
        }
    }
}

void test_vulkan_sh_adam_quant() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    using namespace photara::splat;
    using photara_tensor::Tensor;
    using photara_tensor::Device;
    if (!photara_tensor::vulkan::available()) {
        std::cout << "SKIP: no Vulkan device for quantized SH Adam\n";
        return;
    }
    const auto compare = [](const std::vector<float>& a, const std::vector<float>& b,
                            float atol, float rtol, const char* message) {
        require(a.size() == b.size(), message);
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(b[i]) || std::abs(a[i] - b[i]) >
                atol + rtol * std::max(std::abs(a[i]), std::abs(b[i]))) {
                std::cerr << message << " index=" << i << " cuda=" << a[i]
                          << " vulkan=" << b[i] << '\n';
                require(false, message);
            }
        }
    };
    // Odd row sizes exercise shared-word masked writes; 48/64 exercise both
    // coefficients owned by a lane and full-word packing. Degree transitions
    // and a temporarily inactive prefix must preserve future parameters.
    for (int stride : {3, 12, 27, 48, 64}) {
        constexpr std::size_t rows = 17;
        const std::size_t count = rows * stride;
        for (float epsilon : {1e-8F, 1e-15F}) {
            std::vector<float> values(count);
            for (std::size_t i = 0; i < count; ++i)
                values[i] = .05F * std::sin(.17F * float(i));
            auto cuda_parameter = Tensor::from_vector(values, {rows, std::size_t(stride)}, Device::CUDA);
            auto vk_parameter = cuda_parameter.to(Device::Vulkan);
            auto cuda_state = detail::make_sh_adam_quant(rows, stride, Device::CUDA);
            auto vk_state = detail::make_sh_adam_quant(rows, stride, Device::Vulkan);
            require(vk_state.first.bytes() + vk_state.packed.bytes() + vk_state.bounds.bytes() ==
                    rows * (stride * 3 + 16), "Vulkan SH state lost its compact layout");
            for (unsigned step = 1; step <= 24; ++step) {
                const int active = step <= 3 || step == 15 ? 3 :
                    step <= 6 ? std::min(stride, 12) :
                    step <= 9 ? std::min(stride, 27) : stride;
                std::vector<float> gradient(count);
                for (std::size_t i = 0; i < count; ++i) {
                    const float scale = std::pow(10.F, -2.F - float(i % 9));
                    gradient[i] = scale * std::cos(.11F * float(i + step * 7));
                    if (i >= count - stride || step == 13) gradient[i] = 0.F;
                }
                if (step == 17) {
                    gradient[0] = std::numeric_limits<float>::quiet_NaN();
                    gradient[stride + 1] = std::numeric_limits<float>::infinity();
                }
                const auto before = vk_parameter.to_vector();
                const auto cuda_gradient = Tensor::from_vector(gradient, {rows, std::size_t(stride)}, Device::CUDA);
                const auto vk_gradient = cuda_gradient.to(Device::Vulkan);
                const float c1 = 1.F - std::pow(.9F, float(step));
                const float c2 = 1.F - std::pow(.999F, float(step));
                // Apply L2 inside the optimizer, as the Vulkan trainer does.
                for (auto device : {Device::CUDA, Device::Vulkan}) {
                    auto& p = device == Device::CUDA ? cuda_parameter : vk_parameter;
                    auto& state = device == Device::CUDA ? cuda_state : vk_state;
                    const auto& g = device == Device::CUDA ? cuda_gradient : vk_gradient;
                    detail::sh_adam_quant_step(p, g, state, active, .0025F, .000125F,
                        .9F, .999F, c1, c2, epsilon, step > 18 ? .003F : 0.F);
                }
                const auto after = vk_parameter.to_vector();
                compare(cuda_parameter.to_vector(), after, 2e-5F, 2e-3F,
                    "Vulkan quantized SH parameter trajectory differs from CUDA");
                // Across eight gradient orders of magnitude, last-bit math
                // differences can cross a Q8 rounding boundary. Repeated
                // decode/re-encode amplifies differences in internal u/v;
                // compare the actual parameter trajectory, not raw state.
                const auto updates = vk_state.first.to(photara_tensor::DataType::Float32).to_vector();
                const auto codec_bounds = vk_state.bounds.to_vector();
                require(std::all_of(updates.begin(), updates.end(), [](float x) { return std::isfinite(x); }) &&
                        std::all_of(codec_bounds.begin(), codec_bounds.end(), [](float x) { return std::isfinite(x); }),
                    "Vulkan SH codec produced non-finite state");
                if (step == 1) {
                    compare(cuda_state.first.to(photara_tensor::DataType::Float32).to_vector(),
                        updates, 1e-5F, 1e-3F, "Vulkan SH first update differs from CUDA");
                    compare(cuda_state.bounds.to_vector(), codec_bounds, 2e-5F, 2e-6F,
                        "Vulkan SH first codec bounds differ from CUDA");
                }
                for (std::size_t row = 0; row < rows; ++row)
                    for (int col = active; col < stride; ++col)
                        require(after[row * stride + col] == before[row * stride + col],
                            "Vulkan quantized Adam changed an inactive SH parameter");
            }
            // Topology remapping must be bit-preserving, including odd row
            // strides, reordered/duplicated parents and CPU Int64 indices.
            const auto old_first = vk_state.first.to(photara_tensor::DataType::Float32).to_vector();
            const auto old_packed = vk_state.packed.to_vector_uint8();
            const auto old_bounds = vk_state.bounds.to_vector();
            const std::vector<int> keep{16, 1, 4, 1};
            const auto indices = Tensor::from_vector(keep, {keep.size()}, Device::CPU)
                .to(photara_tensor::DataType::Int64);
            detail::sh_adam_quant_select_rows(vk_state, indices);
            const auto selected_first = vk_state.first.to(photara_tensor::DataType::Float32).to_vector();
            const auto selected_packed = vk_state.packed.to_vector_uint8();
            const auto selected_bounds = vk_state.bounds.to_vector();
            for (std::size_t row = 0; row < keep.size(); ++row) {
                for (int col = 0; col < stride; ++col) {
                    require(selected_first[row * stride + col] == old_first[keep[row] * stride + col],
                        "Vulkan SH row selection changed half values");
                    require(selected_packed[row * stride + col] == old_packed[keep[row] * stride + col],
                        "Vulkan SH row selection changed codes");
                }
                for (int col = 0; col < 4; ++col)
                    require(selected_bounds[row * 4 + col] == old_bounds[keep[row] * 4 + col],
                        "Vulkan SH row selection changed bounds");
            }
            detail::sh_adam_quant_zero_rows(vk_state,
                Tensor::from_vector(std::vector<int>{1, 1}, {2}, Device::CPU));
            detail::sh_adam_quant_append_zeros(vk_state, 3);
            const auto final_first = vk_state.first.to(photara_tensor::DataType::Float32).to_vector();
            const auto final_packed = vk_state.packed.to_vector_uint8();
            const auto final_bounds = vk_state.bounds.to_vector();
            require(final_first.size() == 7 * stride, "Vulkan SH append lost rows");
            for (std::size_t row = 0; row < 7; ++row) {
                const bool zero = row == 1 || row >= 4;
                for (int col = 0; col < stride; ++col) {
                    require(final_first[row * stride + col] == (zero ? 0.F : selected_first[row * stride + col]),
                        "Vulkan SH topology changed half state");
                    require(final_packed[row * stride + col] == (zero ? 0 : selected_packed[row * stride + col]),
                        "Vulkan SH topology changed packed state");
                }
                for (int col = 0; col < 4; ++col)
                    require(final_bounds[row * 4 + col] == (zero ? 0.F : selected_bounds[row * 4 + col]),
                        "Vulkan SH topology changed bounds");
            }
            detail::sh_adam_quant_select_rows(vk_state, Tensor{});
            require(vk_state.first.numel() == 0 && vk_state.packed.numel() == 0 &&
                vk_state.bounds.numel() == 0, "Vulkan SH empty selection retained state");
            detail::sh_adam_quant_append_zeros(vk_state, 2);
            auto empty_parameter = Tensor::zeros({0, std::size_t(stride)}, Device::Vulkan);
            auto empty_state = detail::make_sh_adam_quant(0, stride, Device::Vulkan);
            detail::sh_adam_quant_step(empty_parameter, empty_parameter, empty_state,
                stride, .0025F, .000125F, .9F, .999F, .1F, .001F, epsilon, 0.F);
        }
    }
    // Vulkan guarantees only 65535 workgroups per dimension; the second
    // dispatch row and its padded tail must be covered safely.
    constexpr std::size_t large_rows = 65537;
    auto large_parameter = Tensor::zeros({large_rows, 3}, Device::Vulkan);
    const auto large_gradient = Tensor::full({large_rows, 3}, .01F, Device::Vulkan);
    auto large_state = detail::make_sh_adam_quant(large_rows, 3, Device::Vulkan);
    detail::sh_adam_quant_step(large_parameter, large_gradient, large_state, 3,
        .0025F, .000125F, .9F, .999F, 1.F - .9F, 1.F - .999F, 1e-15F, 0.F);
    for (float value : large_parameter.to_vector())
        require(std::isfinite(value) && std::abs(value + .0025F) < 1e-6F,
            "Vulkan SH dispatch did not update every row across the 65535 boundary");

    // Exercise the trainer wiring: raster gradient slices, SH regularization,
    // degree 0 -> 3, and Densify Photara densification on the resident Vulkan state.
    const auto root = std::filesystem::temp_directory_path() / "photara_vulkan_sh_quant_smoke";
    std::filesystem::create_directories(root);
    const auto image_path = root / "frame.png";
    photara::io::save_rgb_png(
        photara::io::RgbImage{32, 32, std::vector<std::uint8_t>(32 * 32 * 3, 128)}, image_path);
    photara::mvs::MvsScene scene;
    photara::mvs::MvsView view;
    view.path = image_path;
    view.width = view.src_width = view.height = view.src_height = 32;
    view.fx = view.fy = view.src_fx = view.src_fy = 20.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 15.5F;
    scene.views.push_back(view);
    view.id = 1;
    view.pose.C.x() = 0.1;
    scene.views.push_back(view);
    for (float x : {-0.5F, 0.5F}) {
        photara::mvs::DensePoint point;
        point.position = photara::mvs::Vec3f(x, 0.F, 2.F);
        point.normal = photara::mvs::Vec3f::UnitZ();
        point.color = photara::mvs::Vec3f::Constant(0.5F);
        point.views = {0};
        scene.dense_cloud.points.push_back(point);
    }
    TrainingOptions training;
    training.backend = TrainingBackend::vulkan;
    training.iterations = 6;
    training.sh_degree = 3;
    training.sh_degree_interval = 1;
    training.input_is_dense = false;
    training.maximum_scale_fraction = 1.F;
    training.densification_cap = 8;
    training.refine_start_iter = 1;
    training.refine_stop_iter = training.grow_stop_iter = 5;
    training.refine_every = 2;
    training.densify_gradient_threshold = -1.F;
    training.densify_select_fraction = 1.F;
    training.mean_noise_weight = 0.F;
    training.log_interval = 1;
    training.sh_regularization_weight = .03F;
    unsigned completed = 0;
    const auto trained = Trainer(training).train(scene, [&](const TrainingProgress& p) {
        ++completed;
        require(std::isfinite(p.loss), "Vulkan quantized trainer loss is non-finite");
        return true;
    });
    require(completed == training.iterations && trained.size() > scene.dense_cloud.points.size(),
        "Vulkan quantized trainer did not complete training with densification");
    require(trained.sh.device() == Device::Vulkan && trained.sh.dtype() == photara_tensor::DataType::Float32,
        "Vulkan quantized trainer changed SH parameter storage");
    const auto trained_sh = trained.sh.to_vector();
    require(std::all_of(trained_sh.begin(), trained_sh.end(), [](float x) { return std::isfinite(x); }),
        "Vulkan quantized trainer produced non-finite SH parameters");
    std::filesystem::remove(image_path);
    std::filesystem::remove(root);
    std::cout << "Vulkan quantized SH Adam parity and topology tests passed\n";
#endif
}

void test_sh_adam_quant() {
    using namespace photara::splat;
    using photara::CameraModel;
    using photara_tensor::Tensor;
    constexpr auto device = photara_tensor::Device::CUDA;
    const auto compare = [](const std::vector<float>& reference,
                            const std::vector<float>& actual, float abs_tol,
                            float rel_tol, const char* message) {
        require(reference.size() == actual.size(), message);
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const float scale = std::max(
                std::abs(reference[i]), std::abs(actual[i]));
            if (!std::isfinite(actual[i]) ||
                std::abs(reference[i] - actual[i]) > abs_tol + rel_tol * scale) {
                std::cerr << message << " index=" << i
                          << " reference=" << reference[i]
                          << " actual=" << actual[i] << '\n';
                require(false, message);
            }
        }
    };

    constexpr int rows = 17;
    constexpr int stride = 48;
    constexpr int active = 12;

    // Quantized topology state is owned explicitly by each trainer. There is
    // no process- or thread-global slot for concurrent runs to overwrite.
    detail::ShAdamQuant binding_a, binding_b;
    densification::AdamStates topology_a{
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &binding_a};
    densification::AdamStates topology_b{
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &binding_b};
    require(topology_a.sh_quant == &binding_a &&
            topology_b.sh_quant == &binding_b &&
            topology_a.sh_quant != topology_b.sh_quant,
        "concurrent trainers did not retain independent quantized topology state");
    std::vector<float> parameter(rows * stride), gradient(rows * stride);
    for (int i = 0; i < rows * stride; ++i) {
        parameter[i] = 0.05F * std::sin(0.17F * float(i));
        gradient[i] = 0.02F * std::cos(0.11F * float(i + 3));
    }
    for (int col = 0; col < stride; ++col) gradient[(rows - 1) * stride + col] = 0.F;
    TrainingOptions options;
    constexpr unsigned step = 3;
    const float correction1 = 1.F - std::pow(options.beta1, float(step));
    const float correction2 = 1.F - std::pow(options.beta2, float(step));
    auto param_fp = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    auto param_q = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    const auto grad = Tensor::from_vector(
        gradient, {std::size_t(rows), 16, 3}, device);
    auto fp_state = detail::make_adam_state(param_fp);
    auto quant = detail::make_sh_adam_quant(rows, stride, device);
    const auto packed_init = quant.packed.to_vector_uint8();
    require(std::all_of(packed_init.begin(), packed_init.end(),
                [](std::uint8_t byte) { return byte == 0; }),
        "zero packed SH Adam did not start at zero");
    detail::adam_step_active_prefix(
        param_fp, grad, fp_state, options.sh0_lr, step, options, stride, active,
        options.sh_rest_lr);
    detail::sh_adam_quant_step(
        param_q, grad, quant, active, options.sh0_lr, options.sh_rest_lr,
        options.beta1, options.beta2, correction1, correction2,
        options.adam_epsilon, 0.F);
    compare(param_fp.to_vector(), param_q.to_vector(), 2e-6F, 3e-4F,
        "first quantized SH step diverged from FP32 Adam");
    const auto packed_step = quant.packed.to_vector_uint8();
    require(std::any_of(packed_step.begin(), packed_step.end(),
                [](std::uint8_t byte) { return byte != 0; }),
        "quantized SH Adam step left every code at zero");
    const auto split_bounds = quant.bounds.to_vector();
    require(split_bounds.size() == std::size_t(rows) * 4,
        "quantized SH Adam did not allocate DC/non-DC bounds");
    bool groups_differ = false;
    for (int row = 0; row < rows; ++row)
        for (int value = 0; value < 2; ++value)
            groups_differ = groups_differ ||
                split_bounds[row * 4 + value] !=
                    split_bounds[row * 4 + 2 + value];
    require(groups_differ,
        "quantized SH Adam collapsed DC and non-DC bounds");
    const auto quant_param = param_q.to_vector();
    for (int row = 0; row < rows; ++row)
        for (int col = active; col < stride; ++col)
            require(quant_param[row * stride + col] == parameter[row * stride + col],
                "inactive SH coefficient was updated");
    std::vector<float> second_gradient = gradient;
    for (float& value : second_gradient) value = 0.7F * value + 0.001F;
    for (int col = 0; col < stride; ++col)
        second_gradient[(rows - 1) * stride + col] = 0.F;
    auto host_param = quant_param;
    auto host_first = quant.first.to(photara_tensor::DataType::Float32).to_vector();
    auto host_packed = packed_step;
    auto host_bounds = quant.bounds.to_vector();
    const float correction1_b = 1.F - std::pow(options.beta1, float(step + 1));
    const float correction2_b = 1.F - std::pow(options.beta2, float(step + 1));
    cpu_sh_adam_quant_step(
        host_param, second_gradient, host_first, host_packed, host_bounds, rows,
        stride, active, options.sh0_lr, options.sh_rest_lr, options.beta1,
        options.beta2, correction1_b, correction2_b, options.adam_epsilon);
    const auto grad2 = Tensor::from_vector(
        second_gradient, {std::size_t(rows), 16, 3}, device);
    detail::sh_adam_quant_step(
        param_q, grad2, quant, active, options.sh0_lr, options.sh_rest_lr,
        options.beta1, options.beta2, correction1_b, correction2_b,
        options.adam_epsilon, 0.F);
    compare(host_param, param_q.to_vector(), 2e-4F, 2e-3F,
        "second quantized SH step diverged from the host codec");

    // Preferred codec: FP16 stores the normalized update u, not raw m. Run a
    // multi-step comparison with the 1e-15 epsilon used by Densify Photara so the
    // test exercises the small-gradient regime that raw FP16 m cannot retain.
    auto normalized_param = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    auto normalized_reference = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    auto normalized_state = detail::make_sh_adam_quant(rows, stride, device);
    auto normalized_fp_state = detail::make_adam_state(normalized_reference);
    TrainingOptions normalized_options = options;
    normalized_options.adam_epsilon = 1.e-15F;
    for (unsigned iteration = 1; iteration <= 8; ++iteration) {
        std::vector<float> step_gradient(rows * stride);
        for (int i = 0; i < rows * stride; ++i)
            step_gradient[i] = 2.e-6F * std::cos(
                .07F * float(i + 5 * int(iteration)));
        const auto step_grad = Tensor::from_vector(
            step_gradient, {std::size_t(rows), 16, 3}, device);
        detail::adam_step_active_prefix(
            normalized_reference, step_grad, normalized_fp_state,
            normalized_options.sh0_lr, iteration, normalized_options, stride,
            stride, normalized_options.sh_rest_lr);
        detail::sh_adam_quant_step(
            normalized_param, step_grad, normalized_state, stride,
            normalized_options.sh0_lr, normalized_options.sh_rest_lr,
            normalized_options.beta1, normalized_options.beta2,
            1.F - std::pow(normalized_options.beta1, float(iteration)),
            1.F - std::pow(normalized_options.beta2, float(iteration)),
            normalized_options.adam_epsilon, 0.F);
    }
    compare(normalized_reference.to_vector(), normalized_param.to_vector(),
        3e-5F, 5e-3F,
        "FP16 normalized-update codec diverged from FP32 Adam");
    const auto stored_u = normalized_state.first
        .to(photara_tensor::DataType::Float32).to_vector();
    require(std::all_of(stored_u.begin(), stored_u.end(),
                [](float value) { return std::isfinite(value); }) &&
            std::any_of(stored_u.begin(), stored_u.end(),
                [](float value) { return value != 0.F; }),
        "FP16 normalized updates were non-finite or collapsed to zero");

    // Exercise the actual training schedule on one persistent quantized state:
    // degree 0 -> 1 -> 2 -> 3. A degree transition may only start changing
    // the newly activated prefix; higher coefficients must remain untouched.
    auto progressive_parameter = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    auto progressive_reference = Tensor::from_vector(
        parameter, {std::size_t(rows), 16, 3}, device);
    const auto progressive_gradient = Tensor::from_vector(
        gradient, {std::size_t(rows), 16, 3}, device);
    auto progressive_quant = detail::make_sh_adam_quant(rows, stride, device);
    auto progressive_fp_state = detail::make_adam_state(progressive_reference);
    int previous_active = 0;
    for (unsigned degree = 0; degree <= 3; ++degree) {
        const int degree_active =
            int(degree + 1) * int(degree + 1) * 3;
        const auto before = progressive_parameter.to_vector();
        const unsigned iteration = degree + 1;
        detail::adam_step_active_prefix(
            progressive_reference, progressive_gradient, progressive_fp_state,
            options.sh0_lr, iteration, options, stride, degree_active,
            options.sh_rest_lr);
        detail::sh_adam_quant_step(
            progressive_parameter, progressive_gradient, progressive_quant,
            degree_active, options.sh0_lr, options.sh_rest_lr, options.beta1,
            options.beta2,
            1.F - std::pow(options.beta1, float(iteration)),
            1.F - std::pow(options.beta2, float(iteration)),
            options.adam_epsilon, 0.F);
        const auto after = progressive_parameter.to_vector();
        bool newly_active_changed = false;
        for (int row = 0; row < rows; ++row) {
            for (int col = degree_active; col < stride; ++col)
                require(after[row * stride + col] == before[row * stride + col],
                    "progressive SH activation updated a future degree");
            for (int col = previous_active; col < degree_active; ++col)
                newly_active_changed = newly_active_changed ||
                    after[row * stride + col] != before[row * stride + col];
        }
        require(newly_active_changed,
            "progressive SH activation did not update the newly enabled degree");
        compare(progressive_reference.to_vector(), after, 3e-5F, 5e-3F,
            "progressive SH activation diverged from FP32 Adam");
        previous_active = degree_active;
    }

    // Storing normalized u rather than raw m must retain useful Adam updates
    // when the raw first moment is below the FP16 subnormal boundary.
    std::vector<float> tiny_parameter(stride, 0.F);
    std::vector<float> tiny_gradient(stride, 1.e-6F);
    auto tiny_param = Tensor::from_vector(
        tiny_parameter, {std::size_t{1}, 16, 3}, device);
    const auto tiny_grad = Tensor::from_vector(
        tiny_gradient, {std::size_t{1}, 16, 3}, device);
    auto tiny_quant = detail::make_sh_adam_quant(1, stride, device);
    for (unsigned iteration = 1; iteration <= 4; ++iteration)
        detail::sh_adam_quant_step(
            tiny_param, tiny_grad, tiny_quant, stride, options.sh0_lr,
            options.sh_rest_lr, options.beta1, options.beta2,
            1.F - std::pow(options.beta1, float(iteration)),
            1.F - std::pow(options.beta2, float(iteration)),
            options.adam_epsilon, 0.F);
    for (float value : tiny_param.to_vector())
        require(std::isfinite(value) && std::abs(value) < .1F,
            "FP16 normalized update destabilized a tiny-gradient Adam step");

    std::vector<int> keep{1, 4, rows - 1};
    const auto kept_first = quant.first.to(photara_tensor::DataType::Float32).to_vector();
    const auto kept_packed = quant.packed.to_vector_uint8();
    const auto kept_bounds = quant.bounds.to_vector();
    GaussianModel model;
    model.means = Tensor::zeros({std::size_t(rows), 3}, device);
    model.log_scales = Tensor::zeros({std::size_t(rows), 3}, device);
    model.quaternions = Tensor::zeros({std::size_t(rows), 4}, device);
    model.opacity_logits = Tensor::zeros({std::size_t(rows), 1}, device);
    model.sh = param_q;
    model.sh_degree = 3;
    auto means = detail::make_adam_state(model.means);
    auto scales = detail::make_adam_state(model.log_scales);
    auto rotations = detail::make_adam_state(model.quaternions);
    auto opacity = detail::make_adam_state(model.opacity_logits);
    detail::AdamState sh_empty;
    detail::AdamState normals;
    const auto indices = Tensor::from_vector(keep, {keep.size()}, device);
    densification::gpu_detail::select_training_rows_gpu(
        model, indices,
        {&means, &scales, &rotations, &opacity, &sh_empty, &normals, &quant});
    densification::gpu_detail::select_adam_rows(sh_empty, indices);
    densification::gpu_detail::append_zero_adam(sh_empty, 2);
    require(model.size() == keep.size(), "quant densify did not compact the model");
    require(quant.packed.shape()[0] == keep.size(),
        "quant densify did not compact packed moments");
    const auto selected_first =
        quant.first.to(photara_tensor::DataType::Float32).to_vector();
    const auto selected_packed = quant.packed.to_vector_uint8();
    const auto selected_bounds = quant.bounds.to_vector();
    for (std::size_t row = 0; row < keep.size(); ++row) {
        const int source = keep[row];
        require(std::equal(
                    selected_first.begin() + row * stride,
                    selected_first.begin() + (row + 1) * stride,
                    kept_first.begin() + source * stride),
            "quant row select changed FP16 first moments");
        require(std::equal(
                    selected_packed.begin() + row * stride,
                    selected_packed.begin() + (row + 1) * stride,
                    kept_packed.begin() + source * stride),
            "quant row select changed packed bytes");
        for (int lane = 0; lane < 4; ++lane)
            require(selected_bounds[row * 4 + lane] == kept_bounds[source * 4 + lane],
                "quant row select changed bounds");
    }
    const auto zero_index = Tensor::from_vector(std::vector<int>{0}, {1}, device);
    detail::sh_adam_quant_zero_rows(quant, zero_index);
    const auto zeroed_first =
        quant.first.to(photara_tensor::DataType::Float32).to_vector();
    const auto zeroed_packed = quant.packed.to_vector_uint8();
    const auto zeroed_bounds = quant.bounds.to_vector();
    require(std::all_of(zeroed_first.begin(), zeroed_first.begin() + stride,
                [](float value) { return value == 0.F; }),
        "zeroed quant row kept FP16 first moments");
    require(std::all_of(zeroed_packed.begin(), zeroed_packed.begin() + stride,
                [](std::uint8_t byte) { return byte == 0; }),
        "zeroed quant row kept packed codes");
    for (int lane = 0; lane < 4; ++lane)
        require(zeroed_bounds[lane] == 0.F, "zeroed quant row kept bounds");
    require(std::equal(zeroed_packed.begin() + stride, zeroed_packed.end(),
                selected_packed.begin() + stride),
        "zeroing one quant row changed another row");
    detail::sh_adam_quant_append_zeros(quant, 2);
    require(quant.packed.shape()[0] == keep.size() + 2,
        "quant append did not grow the packed rows");
    const auto appended_first =
        quant.first.to(photara_tensor::DataType::Float32).to_vector();
    const auto appended = quant.packed.to_vector_uint8();
    require(std::equal(appended.begin(), appended.begin() + zeroed_packed.size(),
                zeroed_packed.begin()),
        "quant append changed existing rows");
    require(std::all_of(appended.begin() + zeroed_packed.size(), appended.end(),
                [](std::uint8_t byte) { return byte == 0; }),
        "appended quant rows were not zero");
    require(std::all_of(
                appended_first.begin() + zeroed_first.size(),
                appended_first.end(), [](float value) { return value == 0.F; }),
        "appended FP16 first moments were not zero");

    constexpr std::size_t n = 33;
    std::vector<float> means_v(n * 3), rotation_values(n * 4), coefficients(n * 48);
    for (std::size_t i = 0; i < n; ++i) {
        means_v[i * 3] = .02F * float(int(i % 11) - 5);
        means_v[i * 3 + 1] = .02F * float(int(i % 7) - 3);
        means_v[i * 3 + 2] = 2.F + .001F * i;
        rotation_values[i * 4] = 1.F;
        for (std::size_t j = 0; j < 48; ++j)
            coefficients[i * 48 + j] = .04F * std::sin(float(i + j));
    }
    means_v[(n - 1) * 3 + 2] = -2.F;
    Camera camera;
    camera.width = 37;
    camera.height = 29;
    camera.fx = 25;
    camera.fy = 25;
    camera.cx = 18;
    camera.cy = 14;
    camera.model = CameraModel::pinhole;
    camera.world_to_camera = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const std::size_t pixels = camera.width * camera.height;
    std::vector<float> probe(pixels * 3);
    for (std::size_t i = 0; i < probe.size(); ++i)
        probe[i] = .001F * std::cos(float(i));
    const auto color_grad = Tensor::from_vector(
        probe, {3, camera.height, camera.width}, device);
    const auto alpha_grad = Tensor::from_vector(
        std::vector<float>(pixels, .001F), {camera.height, camera.width}, device);
    Rasterizer rasterizer;
    TrainingOptions training;
    training.sh_regularization_weight = .03F;
    for (unsigned degree : {0U, 1U, 2U, 3U}) {
        GaussianModel reference;
        reference.means = Tensor::from_vector(means_v, {n, 3}, device);
        reference.log_scales = Tensor::from_vector(
            std::vector<float>(n * 3, -.7F), {n, 3}, device);
        reference.quaternions = Tensor::from_vector(rotation_values, {n, 4}, device);
        reference.opacity_logits = Tensor::from_vector(
            std::vector<float>(n, -3.F), {n, 1}, device);
        reference.sh = Tensor::from_vector(coefficients, {n, 16, 3}, device);
        reference.sh_degree = 3;
        auto fused = reference;
        fused.means = reference.means.clone();
        fused.log_scales = reference.log_scales.clone();
        fused.quaternions = reference.quaternions.clone();
        fused.opacity_logits = reference.opacity_logits.clone();
        fused.sh = reference.sh.clone();
        auto reference_quant = detail::make_sh_adam_quant(n, 48, device);
        auto fused_quant = detail::make_sh_adam_quant(n, 48, device);
        RasterizeOptions raster_options;
        raster_options.active_sh_degree = degree;
        raster_options.require_depth = false;
        const int active_stride = int(degree + 1) * int(degree + 1) * 3;
        for (unsigned iteration : {4U, 5U}) {
            const auto ref_render = rasterizer.forward(
                reference, camera, raster_options);
            const auto fused_render = rasterizer.forward(
                fused, camera, raster_options);
            auto grads = rasterizer.backward(
                reference, ref_render, color_grad, alpha_grad, {}, {});
            detail::add_sh_regularization(
                reference.sh, grads.sh, training.sh_regularization_weight);
            const float c1 = 1.F - std::pow(training.beta1, float(iteration));
            const float c2 = 1.F - std::pow(training.beta2, float(iteration));
            detail::sh_adam_quant_step(
                reference.sh, grads.sh, reference_quant, active_stride,
                training.sh0_lr, training.sh_rest_lr, training.beta1,
                training.beta2, c1, c2, training.adam_epsilon, 0.F);
            SHAdamUpdate update;
            update.first = fused_quant.first;
            update.packed = fused_quant.packed;
            update.bounds = fused_quant.bounds;
            update.lr = training.sh0_lr;
            update.rest_lr = training.sh_rest_lr;
            update.beta1 = training.beta1;
            update.beta2 = training.beta2;
            update.correction1 = c1;
            update.correction2 = c2;
            update.epsilon = training.adam_epsilon;
            update.regularization_weight = training.sh_regularization_weight;
            const auto fused_grads = rasterizer.backward(
                fused, fused_render, color_grad, alpha_grad, {}, {}, {},
                &update);
            require(!fused_grads.sh.is_valid(),
                "quantized fused SH backward kept a gradient buffer");
            compare(reference.sh.to_vector(), fused.sh.to_vector(), 2e-5F, 1e-4F,
                "fused quant SH degree diverged from the standalone kernel");
        }
    }
}

void test_vulkan_fused_sh_adam() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    using namespace photara::splat;
    using photara::CameraModel;
    using photara_tensor::Tensor;
    constexpr auto device = photara_tensor::Device::Vulkan;
    if (!photara_tensor::vulkan::available()) return;
    const auto compare = [](const std::vector<float>& reference,
                            const std::vector<float>& actual, float abs_tol,
                            float rel_tol, const char* message) {
        require(reference.size() == actual.size(), message);
        for (std::size_t i = 0; i < reference.size(); ++i) {
            if (!std::isfinite(actual[i]) || std::abs(reference[i] - actual[i]) >
                abs_tol + rel_tol * std::max(std::abs(reference[i]), std::abs(actual[i]))) {
                std::cerr << message << " index=" << i << " reference=" << reference[i]
                          << " actual=" << actual[i] << '\n';
                require(false, message);
            }
        }
    };
    constexpr std::size_t n = 33;
    std::vector<float> means_v(n * 3), rotation_values(n * 4), coefficients(n * 48);
    for (std::size_t i = 0; i < n; ++i) {
        means_v[i * 3] = .02F * float(int(i % 11) - 5);
        means_v[i * 3 + 1] = .02F * float(int(i % 7) - 3);
        means_v[i * 3 + 2] = 2.F + .001F * i;
        rotation_values[i * 4] = 1.F;
        for (std::size_t j = 0; j < 48; ++j)
            coefficients[i * 48 + j] = .04F * std::sin(float(i + j));
    }
    means_v[(n - 1) * 3 + 2] = -2.F;
    Camera camera;
    camera.width = 37;
    camera.height = 29;
    camera.fx = 25;
    camera.fy = 25;
    camera.cx = 18;
    camera.cy = 14;
    camera.model = CameraModel::pinhole;
    camera.world_to_camera = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const std::size_t pixels = camera.width * camera.height;
    std::vector<float> probe(pixels * 3);
    for (std::size_t i = 0; i < probe.size(); ++i)
        probe[i] = .001F * std::cos(float(i));
    const auto color_grad = Tensor::from_vector(
        probe, {3, camera.height, camera.width}, device);
    const auto alpha_grad = Tensor::from_vector(
        std::vector<float>(pixels, .001F), {camera.height, camera.width}, device);
    Rasterizer rasterizer, fused_rasterizer;
    TrainingOptions training;
    training.sh_regularization_weight = .03F;
    for (bool geometry : {false, true}) {
    for (unsigned bases : {1U, 4U, 9U, 16U}) {
    for (unsigned degree = 0; (degree + 1) * (degree + 1) <= bases; ++degree) {
        GaussianModel reference;
        reference.means = Tensor::from_vector(means_v, {n, 3}, device);
        reference.log_scales = Tensor::from_vector(
            std::vector<float>(n * 3, -.7F), {n, 3}, device);
        reference.quaternions = Tensor::from_vector(rotation_values, {n, 4}, device);
        reference.opacity_logits = Tensor::from_vector(
            std::vector<float>(n, -3.F), {n, 1}, device);
        reference.sh = Tensor::from_vector(std::vector<float>(coefficients.begin(), coefficients.begin() + n * bases * 3), {n, bases, 3}, device);
        reference.sh_degree = unsigned(std::sqrt(float(bases))) - 1;
        auto fused = reference;
        fused.means = reference.means.clone();
        fused.log_scales = reference.log_scales.clone();
        fused.quaternions = reference.quaternions.clone();
        fused.opacity_logits = reference.opacity_logits.clone();
        fused.sh = reference.sh.clone();
        auto reference_quant = detail::make_sh_adam_quant(n, int(bases * 3), device);
        auto fused_quant = detail::make_sh_adam_quant(n, int(bases * 3), device);
        RasterizeOptions raster_options;
        raster_options.active_sh_degree = degree;
        raster_options.require_depth = geometry;
        const int active_stride = int(degree + 1) * int(degree + 1) * 3;
        for (unsigned iteration = 1; iteration <= 24; ++iteration) {
            const auto ref_render = rasterizer.forward(
                reference, camera, raster_options);
            const auto fused_render = fused_rasterizer.forward(
                fused, camera, raster_options);
            auto grads = rasterizer.backward(
                reference, ref_render, color_grad, alpha_grad, {}, {});
            const float c1 = 1.F - std::pow(training.beta1, float(iteration));
            const float c2 = 1.F - std::pow(training.beta2, float(iteration));
            detail::sh_adam_quant_step(
                reference.sh, grads.sh, reference_quant, active_stride,
                training.sh0_lr, training.sh_rest_lr, training.beta1,
                training.beta2, c1, c2, training.adam_epsilon,
                bases > 1 ? 2.F * training.sh_regularization_weight / float(n * (bases * 3 - 3)) : 0.F);
            SHAdamUpdate update;
            update.first = fused_quant.first;
            update.packed = fused_quant.packed;
            update.bounds = fused_quant.bounds;
            update.lr = training.sh0_lr;
            update.rest_lr = training.sh_rest_lr;
            update.beta1 = training.beta1;
            update.beta2 = training.beta2;
            update.correction1 = c1;
            update.correction2 = c2;
            update.epsilon = training.adam_epsilon;
            update.regularization_weight = training.sh_regularization_weight;
            const auto fused_grads = fused_rasterizer.backward(
                fused, fused_render, color_grad, alpha_grad, {}, {}, {},
                &update);
            require(!fused_grads.sh.is_valid(),
                "quantized fused SH backward kept a gradient buffer");
            compare(reference.sh.to_vector(), fused.sh.to_vector(), 2e-5F, 1e-4F,
                "fused quant SH degree diverged from the standalone kernel");
            compare(grads.means.to_vector(), fused_grads.means.to_vector(), 2e-6F, 1e-4F,
                "fused SH changed the mean gradient");
            compare(grads.opacity_logits.to_vector(), fused_grads.opacity_logits.to_vector(), 2e-6F, 1e-4F,
                "fused SH changed the opacity gradient layout");
            compare(grads.log_scales.to_vector(), fused_grads.log_scales.to_vector(), 2e-6F, 1e-4F,
                "fused SH changed the scale gradient layout");
            compare(grads.quaternions.to_vector(), fused_grads.quaternions.to_vector(), 2e-6F, 1e-4F,
                "fused SH changed the rotation gradient layout");
            compare(reference_quant.first.to(photara_tensor::DataType::Float32).to_vector(),
                fused_quant.first.to(photara_tensor::DataType::Float32).to_vector(), 2e-3F, 2e-3F,
                "fused SH first state diverged");
            compare(reference_quant.bounds.to_vector(), fused_quant.bounds.to_vector(), 2e-4F, 1e-4F,
                "fused SH bounds diverged");
        }
    }
    }
    }
    std::cout << "Vulkan fused SH Adam trajectory and gradient layout tests passed\n";
#endif
}

photara::splat::GaussianModel test_fused_structure_adam(
    photara_tensor::Device device = photara_tensor::Device::CUDA, unsigned sh_degree = 1,
    std::size_t storage_bases = 0, bool shape_penalties = false, bool geometry = false,
    bool extreme_shapes = false) {
    using namespace photara::splat;
    using photara::CameraModel;
    using photara_tensor::Tensor;
    const bool vk = device == photara_tensor::Device::Vulkan;
    constexpr std::size_t n = 257;
    std::cout << "fused_structure_adam device=" << static_cast<int>(device)
              << " degree=" << sh_degree << " shape=" << shape_penalties
              << " geometry=" << geometry << " extreme=" << extreme_shapes << '\n';
    const std::size_t bases = storage_bases ? storage_bases : (sh_degree + 1) * (sh_degree + 1);
    const std::size_t stride = bases * 3;
    std::vector<float> means(n * 3), rotations(n * 4), log_scales(n * 3),
        logits(n), coefficients(n * stride);
    for (std::size_t i = 0; i < n; ++i) {
        means[i * 3] = .02F * float(int(i % 11) - 5);
        means[i * 3 + 1] = .02F * float(int(i % 7) - 3);
        means[i * 3 + 2] = 2.F + .001F * i;
        rotations[i * 4] = 1.03F;
        rotations[i * 4 + 1] = .08F;
        rotations[i * 4 + 2] = -.04F;
        if (shape_penalties) rotations[i * 4 + 3] = .03F;
        log_scales[i * 3] = -.7F;
        log_scales[i * 3 + 1] = -.5F;
        log_scales[i * 3 + 2] = -.9F;
        if (extreme_shapes) {
            // Include rank < 2, tied extrema, and a vanishing smallest share.
            const float cases[][3]{{-.7F,-.5F,-.9F}, {-.6F,-3.F,-5.F},
                {-.6F,-.6F,-5.F}, {-.6F,-5.F,-5.F}, {-.6F,-60.F,-90.F},
                {-.7F,-.7F,-.7F}};
            for (unsigned a = 0; a < 3; ++a) log_scales[i*3+a] = cases[i % 6][a];
        }
        logits[i] = -3.F + .01F * float(i % 17);
        for (std::size_t j = 0; j < stride; ++j)
            coefficients[i * stride + j] = .04F * std::sin(float(i + j));
    }
    means[(n - 1) * 3 + 2] = -2.F;
    // Visible large splats exercise both sides of the pinhole Jacobian clamp.
    means[0] = -2.2F;
    means[3] = 2.2F;
    means[7] = -1.8F;
    means[10] = 1.8F;
    GaussianModel model;
    model.means = Tensor::from_vector(means, {n, 3}, device);
    model.log_scales = Tensor::from_vector(log_scales, {n, 3}, device);
    model.quaternions = Tensor::from_vector(rotations, {n, 4}, device);
    model.opacity_logits = Tensor::from_vector(logits, {n, 1}, device);
    model.sh = Tensor::from_vector(coefficients, {n, bases, 3}, device);
    model.sh_degree = sh_degree;
    model.filter_3d = Tensor::full({n,1}, .04F, device);
    Camera camera;
    camera.width = 37; camera.height = 29; camera.fx = 25; camera.fy = 25;
    camera.cx = 18; camera.cy = 14;
    camera.world_to_camera = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    const std::size_t pixels = camera.width * camera.height;
    std::vector<float> probe(pixels * 3);
    for (std::size_t i = 0; i < probe.size(); ++i) probe[i] = .001F * std::cos(float(i));
    const auto color_grad = Tensor::from_vector(probe, {3, camera.height, camera.width}, device);
    const auto alpha_grad = Tensor::from_vector(std::vector<float>(pixels, .001F), {camera.height, camera.width}, device);
    const auto compare = [](const Tensor& a, const Tensor& b, const char* message) {
        const auto x = a.to_vector(), y = b.to_vector();
        require(x.size() == y.size(), message);
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!std::isfinite(y[i]) || std::abs(x[i] - y[i]) > 2e-6F + 3e-4F * std::abs(x[i])) {
                std::cerr << message << " index=" << i << " reference=" << x[i] << " actual=" << y[i] << '\n';
                require(false, message);
            }
    };
    Rasterizer rasterizer;
    camera.model = CameraModel::pinhole;
    auto fused_model = model;
    fused_model.means = Tensor::from_vector(means, {n, 3}, device);
    fused_model.log_scales = Tensor::from_vector(log_scales, {n, 3}, device);
    fused_model.quaternions = Tensor::from_vector(rotations, {n, 4}, device);
    fused_model.opacity_logits = Tensor::from_vector(logits, {n, 1}, device);
    fused_model.sh = Tensor::from_vector(coefficients, {n, bases, 3}, device);
    fused_model.sh_degree = sh_degree;
    auto means_state = detail::make_adam_state(model.means);
    auto scales_state = detail::make_adam_state(model.log_scales);
    auto rotations_state = detail::make_adam_state(model.quaternions);
    auto opacity_state = detail::make_adam_state(model.opacity_logits);
    auto fused_means = detail::make_adam_state(fused_model.means);
    auto fused_scales = detail::make_adam_state(fused_model.log_scales);
    auto fused_rotations = detail::make_adam_state(fused_model.quaternions);
    auto fused_opacity = detail::make_adam_state(fused_model.opacity_logits);
    const std::vector<float> moment(n * 3, .002F);
    means_state.first = Tensor::from_vector(moment, {n, 3}, device);
    fused_means.first = Tensor::from_vector(moment, {n, 3}, device);
    RasterizeOptions options;
    options.active_sh_degree = sh_degree;
    options.require_depth = geometry;
    TrainingOptions training;
    training.opacity_regularization_weight = .02F;
    training.scale_regularization_weight = .03F;
    training.adam_epsilon = 1e-15F;
    if (shape_penalties) {
        training.shape_erank_reg = 0.001F;
        training.shape_erank_s3_reg = 0.0007F;
        training.shape_quat_norm_reg = 0.002F;
        training.shape_axis_ratio_reg = 0.003F;
        training.shape_max_axis_ratio = 1.1F;
    }
    auto reference_sh = detail::make_sh_adam_quant(n, int(stride), device);
    auto fused_sh = detail::make_sh_adam_quant(n, int(stride), device);
    // Extreme shape probes check one update from identical parameters. Once
    // thin axes are clamped, tiny raster rounding can change later gradients;
    // the ordinary cases below separately check a multi-step trajectory.
    for (unsigned step = 7; step < (extreme_shapes ? 8U : 10U); ++step) {
        const auto ref = rasterizer.forward(model, camera, options);

        auto g = rasterizer.backward(model, ref, color_grad, alpha_grad, {}, {});
        const float inverse = 1.F / float(n);
        StructureAdamUpdate update{
            fused_means.first, fused_means.second, fused_scales.first,
            fused_scales.second, fused_rotations.first, fused_rotations.second,
            fused_opacity.first, fused_opacity.second, 0.01F,
            training.scales_lr, training.quaternions_lr, training.opacities_lr,
            training.beta1, training.beta2,
            1.F - std::pow(training.beta1, float(step)),
            1.F - std::pow(training.beta2, float(step)),
            training.adam_epsilon, -.8F, -.4F,
            training.opacity_regularization_weight * inverse,
            training.scale_regularization_weight * inverse / 3.F,
            0.F, 0.F, 0.F, true};
        update.shape_erank_reg = training.shape_erank_reg * inverse;
        update.shape_erank_s3_reg = training.shape_erank_s3_reg * inverse;
        update.shape_quat_norm_reg = training.shape_quat_norm_reg * inverse;
        update.shape_axis_ratio_reg = training.shape_axis_ratio_reg * inverse;
        update.shape_max_axis_ratio = training.shape_max_axis_ratio;
        SHAdamUpdate sh_update;
        sh_update.first = fused_sh.first; sh_update.packed = fused_sh.packed;
        sh_update.bounds = fused_sh.bounds;
        sh_update.lr = training.sh0_lr; sh_update.rest_lr = training.sh_rest_lr;
        sh_update.beta1 = training.beta1; sh_update.beta2 = training.beta2;
        sh_update.correction1 = update.correction1; sh_update.correction2 = update.correction2;
        sh_update.epsilon = training.adam_epsilon;
        const auto fused = rasterizer.forward(fused_model, camera, options);
        const auto fg = rasterizer.backward(
            fused_model, fused, color_grad, alpha_grad, {}, {}, {}, &sh_update, &update);
        if (vk) {
            bool rejected = false;
            try { (void)rasterizer.backward(fused_model, fused, color_grad, alpha_grad, {}, {}); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "Fused structure update did not invalidate old backward state");
        }
        require(!fg.means.is_valid(), "Fused structure backward retained mean gradients");
        require(!fg.log_scales.is_valid(),
            "Fused structure backward retained scale gradients");
        if (vk) {
            // Independent host oracle for the priors.
            auto opacity_gradient = g.opacity_logits.to_vector();
            auto scale_gradient = g.log_scales.to_vector();
            const auto raw_opacity = model.opacity_logits.to_vector();
            const auto raw_scale = model.log_scales.to_vector();
            for (std::size_t i = 0; i < n; ++i) {
                const float alpha = 1.F / (1.F + std::exp(-raw_opacity[i]));
                opacity_gradient[i] += update.opacity_reg * alpha * (1.F - alpha);
                for (std::size_t axis = 0; axis < 3; ++axis)
                    scale_gradient[3*i+axis] += update.scale_reg * std::exp(raw_scale[3*i+axis]);
            }
            // Detach packed views before replacing them: Tensor view assignment copies in place.
            g.opacity_logits = {}; g.log_scales = {};
            g.opacity_logits = Tensor::from_vector(opacity_gradient, {n,1}, device);
            g.log_scales = Tensor::from_vector(scale_gradient, {n,3}, device);
        } else detail::add_geometry_regularization(
            model, g, training.opacity_regularization_weight,
            training.scale_regularization_weight);
        if (shape_penalties)
            detail::apply_shape_regularizers(model, g, update.shape_erank_reg,
                update.shape_erank_s3_reg, update.shape_quat_norm_reg,
                update.shape_axis_ratio_reg, update.shape_max_axis_ratio);
        require(fg.opacity_logits.is_valid(),
            "Fused structure diagnostics dropped opacity gradients");
        compare(g.opacity_logits, fg.opacity_logits,
            "Fused structure opacity diagnostic parity");
        detail::adam_step_structure(
            model, g, means_state, scales_state, rotations_state, opacity_state,
            0.01F, step, training, -.8F, -.4F);
        detail::sh_adam_quant_step(model.sh, g.sh, reference_sh, int(stride),
            training.sh0_lr, training.sh_rest_lr, training.beta1, training.beta2,
            update.correction1, update.correction2, training.adam_epsilon, 0.F);
        compare(model.means, fused_model.means, "Fused structure mean parity");
        compare(model.log_scales, fused_model.log_scales,
            "Fused structure scale parity");
        compare(model.quaternions, fused_model.quaternions,
            "Fused structure quaternion parity");
        compare(model.opacity_logits, fused_model.opacity_logits,
            "Fused structure opacity parity");
        compare(model.sh, fused_model.sh, "Fused structure SH parity");
        compare(means_state.first, fused_means.first, "Fused structure mean m parity");
        compare(scales_state.second, fused_scales.second,
            "Fused structure scale v parity");
        compare(means_state.second, fused_means.second, "Fused structure mean v parity");
        compare(scales_state.first, fused_scales.first, "Fused structure scale m parity");
        compare(rotations_state.first, fused_rotations.first, "Fused structure quaternion m parity");
        compare(rotations_state.second, fused_rotations.second, "Fused structure quaternion v parity");
        compare(opacity_state.second, fused_opacity.second, "Fused structure opacity v parity");
        compare(opacity_state.first, fused_opacity.first,
            "Fused structure opacity m parity");
    }
    return fused_model;
}

void test_forward_backward() {
    using namespace photara::splat;
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.5F, 0.F, 2.F}, {1, 3},
        photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(0.15F), std::log(0.15F),
                           std::log(0.15F)},
        {1, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
        photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{2.F}, {1, 1}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.5F, 0.25F, 0.1F}, {1, 1, 3},
        photara_tensor::Device::CUDA);
    model.sh_degree = 0;

    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = 40.F;
    camera.fy = 40.F;
    // Deliberately use an off-centre Gaussian on a non-square tile grid.
    // This catches x/y-transposed AccuTile keys that square-image tests hide.
    camera.cx = 23.5F;
    camera.cy = 15.5F;
    camera.width = 48;
    camera.height = 32;

    Rasterizer rasterizer;
    RenderResult rendered = rasterizer.forward(model, camera);
    require(rendered.rendered_instances > 0, "Gaussian was not rasterized");
    const std::vector<float> alpha = rendered.alpha.to_vector();
    require(
        *std::max_element(alpha.begin(), alpha.end()) > 0.F,
        "Rasterized alpha is empty");
    require(
        rendered.visibility.to_vector() == std::vector<float>{1.F},
        "Contributing Gaussian was not marked visible");

    const std::size_t pixels =
        static_cast<std::size_t>(camera.width) * camera.height;
    RasterizeOptions colored_background;
    colored_background.background = {0.1F, 0.3F, 0.7F};
    const auto colored = rasterizer.forward(model, camera, colored_background);
    const auto black_rgb = rendered.color.to_vector();
    const auto colored_rgb = colored.color.to_vector();
    // Independent closed form: one unclipped primitive on a constant
    // background has d(sum RGB)/d Gaussian = opacity * sum(colour-bg)
    // at every supported pixel. Check both draw-list storage layouts.
    const float opacity = 1.F / (1.F + std::exp(-2.F));
    const float colour_sum = 1.5F + 0.2820947918F * (0.5F + 0.25F + 0.1F);
    const auto supported = std::count_if(alpha.begin(), alpha.end(), [](float a) { return a > 0.F; });
    const float contrast = colour_sum - 1.1F;
    const float expected_score = supported * opacity * opacity * contrast * contrast;
    for (bool compact : {false, true}) {
        auto score_options = colored_background;
        score_options.compact_instance_storage = compact;
        const auto scores = rasterizer.pruning_scores(model, camera, score_options).to_vector();
        require(scores.size() == 1 && std::abs(scores[0] - expected_score) < expected_score * 2e-4F,
            "Speedy-Splat sensitivity differs from single-primitive analytic score");
    }
    auto rear = densification::clone_model(model);
    rear.means = photara_tensor::Tensor::from_vector(std::vector<float>{0.5F, 0.F, 2.2F}, {1,3}, photara_tensor::Device::CUDA);
    rear.sh = photara_tensor::Tensor::zeros({1,1,3}, photara_tensor::Device::CUDA);
    const auto rear_alpha = rasterizer.forward(rear, camera).alpha.to_vector();
    auto pair = densification::clone_model(model);
    densification::gpu_detail::append_model(pair, rear);
    double front_score = 0, rear_score = 0;
    for (std::size_t p = 0; p < pixels; ++p) {
        if (alpha[p] > 0.F) {
            const double d = opacity * (colour_sum - (rear_alpha[p] * 1.5F + (1.F-rear_alpha[p]) * 1.1F));
            front_score += d*d;
        }
        if (rear_alpha[p] > 0.F) {
            const double d = opacity * (1.F-alpha[p]) * (1.5F-1.1F);
            rear_score += d*d;
        }
    }
    const auto pair_score = rasterizer.pruning_scores(pair, camera, colored_background).to_vector();
    require(std::abs(pair_score[0]-front_score) < front_score*2e-4 &&
            std::abs(pair_score[1]-rear_score) < rear_score*2e-4,
        "Speedy-Splat sensitivity ignores occlusion or background");
    for (std::size_t channel = 0; channel < 3; ++channel)
        for (std::size_t pixel = 0; pixel < pixels; ++pixel)
            require(std::abs(colored_rgb[channel * pixels + pixel] -
                        black_rgb[channel * pixels + pixel] -
                        (1.F - alpha[pixel]) * colored_background.background[channel]) < 5e-6F,
                    "Raster camera constants changed the background blend");
    const auto grad_color = photara_tensor::Tensor::from_vector(
        std::vector<float>(3 * pixels, 1.F / static_cast<float>(pixels)),
        {3, camera.height, camera.width}, photara_tensor::Device::CUDA);
    const auto grad_alpha = photara_tensor::Tensor::zeros(
        {camera.height, camera.width}, photara_tensor::Device::CUDA);
    const auto grad_depth = photara_tensor::Tensor::zeros(
        {camera.height, camera.width}, photara_tensor::Device::CUDA);
    const auto grad_normal = photara_tensor::Tensor::zeros(
        {3, camera.height, camera.width}, photara_tensor::Device::CUDA);
    const ModelGradients gradients = rasterizer.backward(
        model, rendered, grad_color, grad_alpha, grad_depth, grad_normal);
    require_finite(gradients.means, "Non-finite mean gradient");
    require_finite(gradients.log_scales, "Non-finite scale gradient");
    require_finite(gradients.quaternions, "Non-finite quaternion gradient");
    require_finite(gradients.opacity_logits, "Non-finite opacity gradient");
    require_finite(gradients.sh, "Non-finite SH gradient");

    // The GGGS kernels atomicAdd into a backward-only geometry chunk. Running
    // the same pass twice must not retain values from the memory pool.
    const RenderResult rendered_again = rasterizer.forward(model, camera);
    const ModelGradients gradients_again = rasterizer.backward(
        model, rendered_again, grad_color, grad_alpha, grad_depth, grad_normal);
    const auto first_opacity_gradient = gradients.opacity_logits.to_vector();
    const auto second_opacity_gradient =
        gradients_again.opacity_logits.to_vector();
    require(
        first_opacity_gradient.size() == second_opacity_gradient.size() &&
            std::equal(
                first_opacity_gradient.begin(), first_opacity_gradient.end(),
                second_opacity_gradient.begin(),
                [](const float first, const float second) {
                    return std::abs(first - second) < 1e-6F;
                }),
        "GGGS backward retained stale geometry gradients between calls");
}

void test_normal_field_parameterization_and_occupancy() {
    using namespace photara::splat;
    const float sign_logit = std::atanh(0.5F);
    const auto features = photara_tensor::Tensor::from_vector(
        std::vector<float>{2.F, 0.F, 0.F, sign_logit}, {1, 4},
        photara_tensor::Device::CUDA);
    const auto normals =
        detail::normal_features_to_normals(features).to_vector();
    require(
        normals.size() == 3 && std::abs(normals[0] - 0.5F) < 1e-6F &&
            std::abs(normals[1]) < 1e-6F &&
            std::abs(normals[2]) < 1e-6F,
        "GaussianWrapping normal feature conversion changed");
    const auto feature_gradients = detail::normal_features_backward(
        features,
        photara_tensor::Tensor::from_vector(
            std::vector<float>{1.F, 2.F, 3.F}, {1, 3},
            photara_tensor::Device::CUDA)).to_vector();
    require(
        feature_gradients.size() == 4 &&
            std::abs(feature_gradients[0]) < 1e-6F &&
            std::abs(feature_gradients[1] - 0.5F) < 1e-6F &&
            std::abs(feature_gradients[2] - 0.75F) < 1e-6F &&
            std::abs(feature_gradients[3] - 0.75F) < 1e-6F,
        "GaussianWrapping normal feature chain rule changed");

    Camera loss_camera;
    loss_camera.world_to_camera[0] = 1.F;
    loss_camera.world_to_camera[5] = 1.F;
    loss_camera.world_to_camera[10] = 1.F;
    loss_camera.world_to_camera[15] = 1.F;
    loss_camera.fx = loss_camera.fy = 20.F;
    loss_camera.cx = loss_camera.cy = 2.F;
    loss_camera.width = loss_camera.height = 5;
    RenderResult normal_render;
    normal_render.median_depth = photara_tensor::Tensor::from_vector(
        std::vector<float>(25, 2.F), {5, 5},
        photara_tensor::Device::CUDA);
    std::vector<float> oriented(75, 0.F);
    std::fill(oriented.begin() + 50, oriented.end(), 1.F);
    normal_render.color = photara_tensor::Tensor::from_vector(
        oriented, {3, 5, 5}, photara_tensor::Device::CUDA);
    normal_render.alpha = photara_tensor::Tensor::zeros(
        {5, 5}, photara_tensor::Device::CUDA);
    normal_render.normal = photara_tensor::Tensor::zeros(
        {3, 5, 5}, photara_tensor::Device::CUDA);
    const detail::LossGradients normal_loss =
        detail::compute_normal_field_loss(
            normal_render, loss_camera, 0.05F, true);
    require(
        normal_loss.total > 0.F && std::isfinite(normal_loss.total),
        "GaussianWrapping normal-field alignment loss was not evaluated");
    require_finite(
        normal_loss.color,
        "Normal-field alignment produced non-finite normal gradients");
    require_finite(
        normal_loss.depth,
        "Normal-field alignment produced non-finite depth gradients");

    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F}, {1, 3},
        photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(0.25F), std::log(0.25F),
                           std::log(0.08F)},
        {1, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
        photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{5.F}, {1, 1}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::zeros(
        {1, 1, 3}, photara_tensor::Device::CUDA);
    model.normal_features = features;
    model.sh_degree = 0;
    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 40.F;
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = 32;
    const auto query = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F}, {1, 3},
        photara_tensor::Device::CUDA);
    const OccupancyResult occupancy =
        Rasterizer().evaluate_occupancy(model, query, camera);
    require(
        occupancy.inside.to_vector_bool() == std::vector<bool>{true} &&
            occupancy.occupancy.to_vector()[0] > 0.5F,
        "PAM integrated occupancy did not classify a Gaussian center");

    // Repeated queries must preserve exact values, including the host-spill
    // path and empty draw lists, without keeping mutable training state.
    Camera outside_camera = camera;
    outside_camera.world_to_camera[14] = -20.F;
    const std::vector<Camera> cache_cameras{camera, outside_camera};
    for (const auto budget : {std::size_t{1} << 28,
                             std::numeric_limits<std::size_t>::max()}) {
        Rasterizer rasterizer;
        auto cache = rasterizer.prepare_occupancy_cache(model, cache_cameras, {}, budget);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto queries = photara_tensor::Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 2.F, .02F * repeat, 0.F, 2.1F,
                                   100.F, 0.F, 2.F, 0.F, 0.F, -2.F},
                {4, 3}, photara_tensor::Device::CUDA);
            auto accumulated = photara_tensor::Tensor::ones({7}, photara_tensor::Device::CUDA);
            auto observed = photara_tensor::Tensor::zeros(
                {7}, photara_tensor::Device::CUDA, photara_tensor::DataType::Bool);
            std::vector<float> expected(7, 1.F);
            std::vector<bool> expected_observed(7, false);
            for (std::size_t view = 0; view < cache_cameras.size(); ++view) {
                const auto reference = rasterizer.evaluate_occupancy(model, queries, cache_cameras[view]);
                const auto pinned_before = photara_tensor::VramProfiler::instance().snapshot().process.pinned_host_used;
                const auto cached = rasterizer.evaluate_occupancy(cache, view, queries);
                for (const auto& row : photara_tensor::VramProfiler::instance().snapshot().rows)
                    if (row.scope.starts_with("occupancy.prepare."))
                        require(row.live_bytes == 0, "PAM query retained preparation scratch");
                require(photara_tensor::VramProfiler::instance().snapshot().process.pinned_host_used == pinned_before,
                    "PAM host cache retained pinned memory");
                require(reference.occupancy.to_vector() == cached.occupancy.to_vector() &&
                        reference.inside.to_vector_bool() == cached.inside.to_vector_bool(),
                        "PAM cached occupancy differs from uncached query");
                auto values = accumulated.slice(0, 1, 5);
                auto visible = observed.slice(0, 1, 5);
                detail::pam_accumulate_occupancy_cuda(values, visible, cached.occupancy, cached.inside);
                const auto reference_values = reference.occupancy.to_vector();
                const auto reference_inside = reference.inside.to_vector_bool();
                for (std::size_t i = 0; i < reference_values.size(); ++i)
                    if (reference_inside[i]) {
                        expected[1 + i] = std::min(expected[1 + i], reference_values[i]);
                        expected_observed[1 + i] = true;
                    }
                require(accumulated.to_vector() == expected &&
                            observed.to_vector_bool() == expected_observed,
                        "PAM fused occupancy changed view votes or slice boundaries");
            }
        }
        {
            const auto mask = [](std::vector<float> bits) {
                return photara_tensor::Tensor::from_vector(bits, {bits.size()}, photara_tensor::Device::CUDA).gt(0.F);
            };
            auto occupancy = photara_tensor::Tensor::ones({6}, photara_tensor::Device::CUDA);
            auto observed = mask({0, 0, 0, 0, 0, 0});
            const auto values = photara_tensor::Tensor::from_vector(
                std::vector<float>{.2F, .3F, .4F, .5F, .6F, .7F}, {6}, photara_tensor::Device::CUDA);
            detail::pam_accumulate_occupancy_cuda(occupancy, observed, values,
                mask({1, 0, 0, 1, 0, 0}), mask({1, 1, 0, 0, 0, 1}), mask({1, 1, 1, 0, 0, 0}));
            require(occupancy.to_vector() == std::vector<float>{.2F, 0.F, 1.F, .5F, 1.F, 0.F} &&
                    observed.to_vector_bool() == std::vector<bool>{true, true, true, false, false, false},
                "PAM fused mask votes changed foreground precedence, background or visibility");
        }
        const auto stats = rasterizer.occupancy_cache_stats(cache);
        require(stats.prepared_views == 2 && stats.queries == 6,
                "PAM occupancy cache repeated draw preparation");
        require(budget == std::numeric_limits<std::size_t>::max()
                    ? stats.host_bytes > 0 && stats.device_bytes == 0
                    : stats.device_bytes > 0 && stats.host_bytes == 0,
                "PAM occupancy cache did not respect residency budget");
    }

    {
        Rasterizer rasterizer;
        auto cache = rasterizer.prepare_occupancy_cache(
            model, cache_cameras, {}, std::numeric_limits<std::size_t>::max(), 0);
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto queries = photara_tensor::Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 2.F, .02F * repeat, 0.F, 2.1F},
                {2, 3}, photara_tensor::Device::CUDA);
            for (std::size_t view = 0; view < cache_cameras.size(); ++view) {
                const auto reference = rasterizer.evaluate_occupancy(model, queries, cache_cameras[view]);
                const auto cached = rasterizer.evaluate_occupancy(cache, view, queries);
                require(reference.occupancy.to_vector() == cached.occupancy.to_vector(),
                    "PAM bounded cache changed occupancy");
            }
        }
        const auto stats = rasterizer.occupancy_cache_stats(cache);
        require(stats.host_bytes == 0 && stats.device_bytes == 0 &&
                stats.prepared_views == 2 && stats.preparations == 6,
            "PAM cache exceeded residency budgets");
    }

    // Keep only the active view when both residency budgets are exhausted.
    // Changed query points must not reuse previous occupancy values, and a
    // camera switch must replace the temporary preparation/upload.
    for (bool host_spill : {false, true}) {
        Rasterizer rasterizer;
        auto cache = rasterizer.prepare_occupancy_cache(model, cache_cameras, {},
            std::numeric_limits<std::size_t>::max(), host_spill ? 1 << 20 : 0);
        for (std::size_t view : {0U, 0U, 0U, 1U, 0U, 0U}) {
            const auto queries = photara_tensor::Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 2.F, .02F * float(rasterizer.occupancy_cache_stats(cache).queries),
                                   0.F, 2.1F}, {2, 3}, photara_tensor::Device::CUDA);
            const auto reference = rasterizer.evaluate_occupancy(model, queries, cache_cameras[view]);
            const auto cached = rasterizer.evaluate_occupancy(cache, view, queries);
            require(reference.occupancy.to_vector() == cached.occupancy.to_vector() &&
                        reference.inside.to_vector_bool() == cached.inside.to_vector_bool(),
                    "PAM active-view reuse returned stale query results");
        }
        const auto stats = rasterizer.occupancy_cache_stats(cache);
        require(stats.queries == 6 && stats.prepared_views == 2 &&
                    stats.preparations == (host_spill ? 2 : 3) &&
                    stats.uploads == (host_spill ? 3 : 0) && stats.device_bytes == 0,
                "PAM active-view preparation/upload was not reused");
    }

    // Enough overlapping footprints to exercise depth-sort + stable tile-sort,
    // with tied depths and a culled Gaussian between visible source indices.
    GaussianModel crowded;
    const std::size_t crowded_count = 12000;
    std::vector<float> crowded_means(crowded_count * 3, 0.F);
    std::vector<float> crowded_rotations(crowded_count * 4, 0.F);
    for (std::size_t i = 0; i < crowded_count; ++i) {
        crowded_means[3 * i + 2] = i % 7 == 0 ? -2.F : 2.F;
        crowded_rotations[4 * i] = 1.F;
    }
    crowded.means = photara_tensor::Tensor::from_vector(
        crowded_means, {crowded_count, 3}, photara_tensor::Device::CUDA);
    crowded.quaternions = photara_tensor::Tensor::from_vector(
        crowded_rotations, {crowded_count, 4}, photara_tensor::Device::CUDA);
    crowded.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>(crowded_count * 3, std::log(.5F)),
        {crowded_count, 3}, photara_tensor::Device::CUDA);
    crowded.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>(crowded_count, -4.F), {crowded_count, 1}, photara_tensor::Device::CUDA);
    crowded.sh = photara_tensor::Tensor::zeros({crowded_count, 1, 3}, photara_tensor::Device::CUDA);
    crowded.sh_degree = 0;
    Camera crowded_camera = camera;
    crowded_camera.width = crowded_camera.height = 128;
    crowded_camera.fx = crowded_camera.fy = 80.F;
    crowded_camera.cx = crowded_camera.cy = 63.5F;
    Rasterizer crowded_rasterizer;
    auto crowded_cache = crowded_rasterizer.prepare_occupancy_cache(crowded, {crowded_camera});
    const auto crowded_reference = crowded_rasterizer.evaluate_occupancy(crowded, query, crowded_camera);
    const auto crowded_cached = crowded_rasterizer.evaluate_occupancy(crowded_cache, 0, query);
    require(crowded_reference.occupancy.to_vector() == crowded_cached.occupancy.to_vector() &&
            crowded_reference.inside.to_vector_bool() == crowded_cached.inside.to_vector_bool(),
            "PAM cached double-sort occupancy differs for tied depths/culled indices");

    const auto ply = std::filesystem::temp_directory_path() /
        "photara_normal_field_roundtrip.ply";
    save_gaussians_ply(model, ply);
    const GaussianModel loaded = load_gaussians_ply(ply);
    std::filesystem::remove(ply);
    const auto loaded_features = loaded.normal_features.to_vector();
    const auto original_features = features.to_vector();
    require(
        loaded_features == original_features,
        "GaussianWrapping gaussian_features PLY round trip changed values");
}

void test_gaussian_format_roundtrip() {
    using namespace photara::splat;
    require(
        gaussian_format_from_path("scene.sog") == GaussianFormat::sog &&
            gaussian_format_from_path("scene.spz") == GaussianFormat::spz &&
            gaussian_format_from_path("scene.glb") == GaussianFormat::glb &&
            gaussian_format_from_path("scene.ply") == GaussianFormat::ply &&
            gaussian_format_from_path("scene.ascan") == GaussianFormat::ply,
        "Gaussian format should follow the file suffix");

    constexpr std::size_t count = 3;
    constexpr unsigned degree = 1;
    const std::vector<float> means{
        0.F, 0.F, 2.F, 1.25F, -0.5F, 3.5F, -1.75F, 0.75F, 1.2F};
    const std::vector<float> scales{
        -1.4F, -1.1F, -1.8F, -0.3F, -0.9F, -1.2F, -2.1F, -1.7F, -0.6F};
    const std::vector<float> rotations{
        1.F, 0.F, 0.F, 0.F, 0.9238795F, 0.F, 0.3826834F, 0.F,
        0.8660254F, 0.2886751F, -0.2886751F, 0.2886751F};
    const std::vector<float> opacities{-2.F, 0.5F, 3.F};
    const std::vector<float> sh{
        0.2F, -0.1F, 0.35F, 0.04F, -0.08F, 0.12F, -0.2F, 0.16F, -0.1F,
        -0.3F, 0.25F, 0.1F, 0.45F, 0.05F, -0.25F, -0.12F, -0.2F, 0.28F,
        0.1F, 0.4F, 0.2F, -0.18F, 0.09F, -0.14F, 0.02F, -0.3F, 0.22F,
        -0.05F, 0.18F, 0.31F, 0.12F, -0.16F, 0.07F, -0.22F, 0.14F,
        0.19F};
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        means, {count, 3U}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        scales, {count, 3U}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        rotations, {count, 4U}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        opacities, {count, 1U}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(
        sh, {count, 4U, 3U}, photara_tensor::Device::CUDA);
    model.sh_degree = degree;

    const auto verify = [&](const std::filesystem::path& path,
                            const GaussianFormat format, const float tolerance,
                            const char* label) {
        save_gaussians(model, path, format);
        const GaussianModel loaded = load_gaussians(path);
        require(loaded.size() == count, label);
        require(loaded.sh_degree == degree, label);
        const auto loaded_means = loaded.means.to_vector();
        const auto loaded_scales = loaded.log_scales.to_vector();
        const auto loaded_rotations = loaded.quaternions.to_vector();
        const auto loaded_opacities = loaded.opacity_logits.to_vector();
        const auto loaded_sh = loaded.sh.to_vector();
        require(loaded_means.size() == means.size(), label);
        require(loaded_sh.size() == sh.size(), label);
        for (std::size_t index = 0; index < means.size(); ++index)
            if (std::abs(loaded_means[index] - means[index]) >= tolerance)
                throw std::runtime_error(
                    std::string(label) + " (means index " +
                    std::to_string(index) + ", error=" +
                    std::to_string(std::abs(loaded_means[index] - means[index])) +
                    ", actual=" + std::to_string(loaded_means[index]) +
                    ")");
        for (std::size_t index = 0; index < sh.size(); ++index)
            if (std::abs(loaded_sh[index] - sh[index]) >= tolerance)
                throw std::runtime_error(
                    std::string(label) + " (SH index " +
                    std::to_string(index) + ", error=" +
                    std::to_string(std::abs(loaded_sh[index] - sh[index])) +
                    ")");
        for (std::size_t index = 0; index < scales.size(); ++index)
            require(
                std::abs(loaded_scales[index] - scales[index]) < tolerance,
                label);
        for (std::size_t index = 0; index < opacities.size(); ++index)
            require(
                std::abs(loaded_opacities[index] - opacities[index]) < tolerance,
                label);
        for (std::size_t index = 0; index < count; ++index) {
            float distance = 0.F;
            float antipodal_distance = 0.F;
            for (std::size_t component = 0; component < 4U; ++component) {
                const float actual = loaded_rotations[index * 4U + component];
                const float expected = rotations[index * 4U + component];
                distance += (actual - expected) * (actual - expected);
                antipodal_distance += (actual + expected) * (actual + expected);
            }
            require(
                std::sqrt(std::min(distance, antipodal_distance)) < tolerance,
                label);
        }
        std::error_code error;
        std::filesystem::remove(path, error);
    };

    verify(
        std::filesystem::temp_directory_path() /
            "photara_splat_roundtrip.sog",
        GaussianFormat::sog, 0.03F, "SOG Gaussian round trip changed values");
    verify(
        std::filesystem::temp_directory_path() /
            "photara_splat_roundtrip.spz",
        GaussianFormat::spz, 0.04F, "SPZ Gaussian round trip changed values");
    verify(
        std::filesystem::temp_directory_path() /
            "photara_splat_roundtrip.glb",
        GaussianFormat::glb, 1e-5F, "GLB Gaussian round trip changed values");

    restrict_sh_degree(model, 0);
    require(model.sh_degree == 0, "SH restrict did not lower the degree");
    require(
        model.sh.shape()[1] == 1, "SH restrict did not drop higher bands");
    const auto ply = std::filesystem::temp_directory_path() /
                     "photara_splat_sh0.ply";
    save_gaussians(model, ply, GaussianFormat::ply);
    const GaussianModel truncated = load_gaussians(ply);
    std::filesystem::remove(ply);
    require(truncated.sh_degree == 0, "PLY export did not keep SH degree 0");
    require(
        truncated.sh.shape()[1] == 1, "PLY export kept extra SH bands");
}

void test_pam_cuda_field() {
    using namespace photara::splat;
    GaussianModel model;
    constexpr std::size_t count = 130;
    std::vector<float> means, scales, rotations, features;
    for (std::size_t i = 0; i < count; ++i) {
        // Duplicate centers exercise equal-distance heap ordering; rotated,
        // anisotropic covariances exercise the full field transform.
        const float x = static_cast<float>(i / 2 % 7) * 0.3F;
        const float y = static_cast<float>(i / 14 % 5) * 0.2F;
        const float z = static_cast<float>(i / 70) * 0.4F;
        means.insert(means.end(), {x, y, z});
        scales.insert(scales.end(), {std::log(0.11F), std::log(0.27F), std::log(0.43F)});
        const float angle = static_cast<float>(i) * 0.02F;
        rotations.insert(rotations.end(), {std::cos(angle), 0.F, 0.F, std::sin(angle)});
        features.insert(features.end(), {0.3F, -0.2F, 0.8F, i % 2 ? -2.F : 2.F});
    }
    model.means = photara_tensor::Tensor::from_vector(means, {count, std::size_t{3}}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(scales, {count, std::size_t{3}}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(rotations, {count, std::size_t{4}}, photara_tensor::Device::CUDA);
    model.normal_features = photara_tensor::Tensor::from_vector(features, {count, std::size_t{4}}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(std::vector<float>(count, 1.1F),
        {count, std::size_t{1}}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::zeros({count, std::size_t{1}, std::size_t{3}}, photara_tensor::Device::CUDA);
    const auto field = detail::make_pam_gpu_field(model);
    std::vector<float> queries;
    for (int i = 0; i < 1031; ++i)
        queries.insert(queries.end(), {static_cast<float>(i % 37) * 0.053F,
            static_cast<float>(i % 19) * 0.047F, static_cast<float>(i % 11) * 0.061F});
    const auto points = photara_tensor::Tensor::from_vector(queries,
        {queries.size()/3, std::size_t{3}}, photara_tensor::Device::CUDA);
    for (unsigned neighbors : {1U, 4U, 32U, 33U, 48U, 49U, 64U}) {
        const auto reference = detail::pam_field_gradients_reference(model, queries, neighbors);
        const auto gpu = detail::pam_field_gradients(field, points, neighbors).to_vector();
        for (std::size_t i = 0; i < gpu.size(); ++i) {
            if (std::abs(gpu[i] - reference[i]) > 2e-4F * (1.F + std::abs(reference[i])))
                std::cerr << "PAM field mismatch: k=" << neighbors << " component=" << i
                          << " gpu=" << gpu[i] << " cpu=" << reference[i] << '\n';
            require(std::abs(gpu[i] - reference[i]) <= 2e-4F * (1.F + std::abs(reference[i])),
                "PAM CUDA exact-neighbor field differs from CPU");
        }
        auto updated = points.clone();
        const std::vector<float> occupancy(queries.size()/3, 0.7F);
        detail::pam_refine_points(field, updated, photara_tensor::Tensor::from_vector(
            occupancy, {occupancy.size()}, photara_tensor::Device::CUDA), neighbors, 0.5F, 0.5F, 0.5F);
        const auto actual = updated.to_vector();
        for (std::size_t i = 0; i < occupancy.size(); ++i) {
            const Eigen::Vector3f g(reference[3*i], reference[3*i+1], reference[3*i+2]);
            Eigen::Vector3f expected(queries[3*i], queries[3*i+1], queries[3*i+2]);
            if (g.squaredNorm() > 0.5F)
                expected += 0.5F * std::clamp(0.2F/g.squaredNorm(), -1.F, 1.F) * g;
            for (int axis = 0; axis < 3; ++axis)
                require(std::abs(actual[3*i+axis] - expected[axis]) <= 2e-5F,
                    "PAM CUDA fused point update differs from CPU");
        }
    }
    // Cross the launch chunk boundary without a second large CPU search.
    constexpr std::size_t large_count = 65537;
    std::vector<float> large_queries(large_count * 3);
    for (std::size_t i = 0; i < large_queries.size(); ++i)
        large_queries[i] = queries[i % queries.size()];
    const auto reference = detail::pam_field_gradients_reference(model, queries, 32);
    const auto large_points = photara_tensor::Tensor::from_vector(large_queries,
        {large_count, std::size_t{3}}, photara_tensor::Device::CUDA);
    const auto large_gradients = detail::pam_field_gradients(field, large_points, 32).to_vector();
    for (std::size_t i = 0; i < large_gradients.size(); ++i)
        require(std::abs(large_gradients[i] - reference[i % reference.size()]) <=
                2e-4F * (1.F + std::abs(reference[i % reference.size()])),
            "PAM CUDA chunked field differs from CPU");
    auto large_updated = large_points.clone();
    detail::pam_refine_points(field, large_updated, photara_tensor::Tensor::from_vector(
        std::vector<float>(large_count, 0.7F), {large_count}, photara_tensor::Device::CUDA),
        32, 0.5F, 0.5F, 0.5F);
    const auto actual = large_updated.to_vector();
    for (std::size_t i = 0; i < large_count; ++i) {
        const std::size_t offset = 3 * (i % (queries.size()/3));
        const Eigen::Vector3f g(reference[offset], reference[offset+1], reference[offset+2]);
        Eigen::Vector3f expected(queries[offset], queries[offset+1], queries[offset+2]);
        if (g.squaredNorm() > 0.5F)
            expected += 0.5F * std::clamp(0.2F/g.squaredNorm(), -1.F, 1.F) * g;
        for (int axis = 0; axis < 3; ++axis)
            require(std::abs(actual[3*i+axis] - expected[axis]) <= 2e-5F,
                "PAM CUDA chunked point update differs from CPU");
    }
    // Wide Gaussians keep distant queries' gradients nonzero, so pruning
    // beyond the root bounding box is checked against actual field values.
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>(count * 3, std::log(3.F)),
        {count, std::size_t{3}}, photara_tensor::Device::CUDA);
    const auto wide_field = detail::make_pam_gpu_field(model);
    std::vector<float> distant_queries;
    for (int i = 0; i < 159; ++i)
        distant_queries.insert(distant_queries.end(), {
            3.F + 0.7F * static_cast<float>(i % 17), -3.F, 1.F});
    const auto distant_points = photara_tensor::Tensor::from_vector(distant_queries,
        {distant_queries.size()/3, std::size_t{3}}, photara_tensor::Device::CUDA);
    for (unsigned neighbors : {1U, 32U, 64U}) {
        const auto cpu = detail::pam_field_gradients_reference(model, distant_queries, neighbors);
        const auto gpu = detail::pam_field_gradients(wide_field, distant_points, neighbors).to_vector();
        for (std::size_t i = 0; i < cpu.size(); ++i)
            require(std::abs(gpu[i] - cpu[i]) <= 2e-5F * (1.F + std::abs(cpu[i])),
                "PAM subtree bounding-box pruning changed distant field values");
    }
}

void test_pam_smoke() {
#if defined(PHOTARA_HAS_CGAL)
    namespace mvs = photara::mvs;
    namespace splat = photara::splat;
    const std::vector<mvs::Vec3f> shell{
        {1.F, 0.F, 0.F}, {-1.F, 0.F, 0.F},
        {0.F, 1.F, 0.F}, {0.F, -1.F, 0.F},
        {0.F, 0.F, 1.F}, {0.F, 0.F, -1.F}};
    std::vector<float> means;
    std::vector<float> features;
    for (const mvs::Vec3f& point : shell) {
        means.insert(means.end(), point.data(), point.data() + 3);
        features.insert(features.end(), point.data(), point.data() + 3);
        features.push_back(3.F);
    }
    splat::GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        means, {shell.size(), std::size_t{3}}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>(shell.size() * 3, std::log(0.65F)),
        {shell.size(), std::size_t{3}}, photara_tensor::Device::CUDA);
    std::vector<float> quaternions(shell.size() * 4, 0.F);
    for (std::size_t index = 0; index < shell.size(); ++index)
        quaternions[4 * index] = 1.F;
    model.quaternions = photara_tensor::Tensor::from_vector(
        quaternions, {shell.size(), std::size_t{4}},
        photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>(shell.size(), 8.F),
        {shell.size(), std::size_t{1}}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::zeros(
        {shell.size(), std::size_t{1}, std::size_t{3}},
        photara_tensor::Device::CUDA);
    model.normal_features = photara_tensor::Tensor::from_vector(
        features, {shell.size(), std::size_t{4}},
        photara_tensor::Device::CUDA);

    mvs::MvsScene scene;
    mvs::MvsView view;
    view.pose.R = Eigen::Matrix3d::Identity();
    view.pose.C = Eigen::Vector3d(0.0, 0.0, -4.0);
    view.fx = view.fy = 50.F;
    view.cx = view.cy = 31.5F;
    view.width = view.height = 64;
    scene.views.push_back(view);
    mvs::Mesh seed;
    seed.vertices = shell;
    seed.faces = {
        {0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
        {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    splat::PamMeshOptions options;
    options.max_points = 64;
    options.oversampling_factor = 8;
    options.max_resample_rounds = 4;
    options.scene_crop = false;
    options.manifold_cleanup = true;
    options.refinement_steps = 0;
    options.vector_field_neighbors = shell.size();
    options.points_per_tetrahedron = 1;
    options.occupancy_iso_value = 0.05F;
    options.vacancy_threshold = 1.F;
    options.occupancy_chunk_size = 512;
    const auto result = splat::extract_pam_mesh(
        model, scene, seed, splat::TrainingOptions{}, options);
    require(
        result.candidate_cloud.points.size() == options.max_points &&
            result.tetrahedron_count > 0 &&
            result.occupied_tetrahedron_count > 0 &&
            !result.mesh.vertices.empty() && !result.mesh.faces.empty(),
        "PAM smoke extraction did not produce a boundary mesh");
    std::vector<std::pair<int, int>> edges;
    edges.reserve(result.mesh.faces.size() * 3);
    for (const Eigen::Vector3i& face : result.mesh.faces) {
        for (int corner = 0; corner < 3; ++corner) {
            int a = face[corner];
            int b = face[(corner + 1) % 3];
            if (a > b) std::swap(a, b);
            edges.emplace_back(a, b);
        }
    }
    std::sort(edges.begin(), edges.end());
    for (std::size_t begin = 0; begin < edges.size();) {
        std::size_t end = begin + 1;
        while (end < edges.size() && edges[end] == edges[begin]) ++end;
        require(
            end - begin <= 2,
            "PAM topology orientation retained a non-manifold edge");
        begin = end;
    }
#if defined(PHOTARA_HAS_OPENMP)
    // Ensure host sampling scheduling does not change the optimized extraction.
    auto parallel_seed = seed;
    for (int level = 0; level < 5; ++level) {
        std::vector<Eigen::Vector3i> faces;
        for (const auto& face : parallel_seed.faces) {
            const int first = static_cast<int>(parallel_seed.vertices.size());
            const mvs::Vec3f a = parallel_seed.vertices[face[0]];
            const mvs::Vec3f b = parallel_seed.vertices[face[1]];
            const mvs::Vec3f c = parallel_seed.vertices[face[2]];
            parallel_seed.vertices.push_back(0.5F * (a + b));
            parallel_seed.vertices.push_back(0.5F * (b + c));
            parallel_seed.vertices.push_back(0.5F * (c + a));
            faces.emplace_back(face[0], first, first + 2);
            faces.emplace_back(first, face[1], first + 1);
            faces.emplace_back(first + 2, first + 1, face[2]);
            faces.emplace_back(first, first + 1, first + 2);
        }
        parallel_seed.faces = std::move(faces);
    }
    options.oversampling_factor = 32;
    options.refinement_steps = 1;
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto serial = splat::extract_pam_mesh(
        model, scene, parallel_seed, splat::TrainingOptions{}, options);
    omp_set_num_threads(4);
    const auto parallel = splat::extract_pam_mesh(
        model, scene, parallel_seed, splat::TrainingOptions{}, options);
    omp_set_num_threads(previous_threads);
    require(serial.candidate_cloud.points.size() == parallel.candidate_cloud.points.size(),
            "PAM parallel refinement changed candidate count");
    for (std::size_t i = 0; i < serial.candidate_cloud.points.size(); ++i)
        require((serial.candidate_cloud.points[i].position.array() ==
                 parallel.candidate_cloud.points[i].position.array()).all(),
                "PAM parallel refinement changed candidate positions");
    require(serial.mesh.vertices.size() == parallel.mesh.vertices.size() &&
                serial.mesh.faces.size() == parallel.mesh.faces.size(),
            "PAM parallel refinement changed mesh topology size");
    // Cover device slices, accumulated updates and the CPU mask projection.
    scene.views[0].foreground_mask.assign(64 * 64, 255);
    for (std::size_t y = 0; y < 64; ++y)
        for (std::size_t x = 0; x < 24; ++x)
            scene.views[0].foreground_mask[64*y+x] = 0;
    options.refinement_steps = 3;
    options.occupancy_chunk_size = 4096;
    const auto masked_reference = splat::extract_pam_mesh(
        model, scene, parallel_seed, splat::TrainingOptions{}, options);
    options.occupancy_chunk_size = 257;
    const auto masked_chunked = splat::extract_pam_mesh(
        model, scene, parallel_seed, splat::TrainingOptions{}, options);
    require(!masked_reference.candidate_cloud.points.empty() &&
            masked_reference.candidate_cloud.points.size() == masked_chunked.candidate_cloud.points.size(),
        "PAM masked CUDA extraction changed candidate count");
    for (std::size_t i = 0; i < masked_reference.candidate_cloud.points.size(); ++i)
        require((masked_reference.candidate_cloud.points[i].position -
                 masked_chunked.candidate_cloud.points[i].position).norm() < 2e-5F,
            "PAM masked CUDA extraction changed refined candidate geometry");
#endif
#endif
}

void test_geometry_loss_buffer_finite_differences() {
    using namespace photara::splat;
    constexpr std::size_t side = 7, pixels = side * side;
    const auto tensor = [](const std::vector<float>& values, photara_tensor::TensorShape shape) {
        return photara_tensor::Tensor::from_vector(values, shape, photara_tensor::Device::CUDA);
    };
    std::vector<float> depth(pixels), normals(3 * pixels);
    for (std::size_t y = 0; y < side; ++y) for (std::size_t x = 0; x < side; ++x) {
        const auto i = y * side + x;
        depth[i] = 2.F + 0.03F * x + 0.02F * y + 0.004F * x * y;
        normals[i] = 0.2F + 0.01F * x;
        normals[pixels + i] = -0.3F + 0.015F * y;
        normals[2 * pixels + i] = -0.7F;
    }
    RenderResult rendered;
    rendered.color = tensor(normals, {3, side, side});
    rendered.normal = tensor(normals, {3, side, side});
    rendered.median_depth = tensor(depth, {side, side});
    rendered.alpha = photara_tensor::Tensor::zeros({side, side}, photara_tensor::Device::CUDA);
    TrainingView target;
    target.camera.width = target.camera.height = side;
    target.camera.fx = 5.F; target.camera.fy = 6.F;
    target.camera.cx = 3.F; target.camera.cy = 3.F;
    const float c = std::cos(0.37F), a = std::sin(0.37F);
    target.camera.world_to_camera = {c, 0.F, -a, 0.F, 0.F, 1.F, 0.F, 0.F,
                                    a, 0.F, c, 0.F, 0.F, 0.F, 0.F, 1.F};
    target.rgb = photara_tensor::Tensor::zeros_like(rendered.color);
    target.depth = photara_tensor::Tensor::zeros_like(rendered.median_depth);
    target.normal = photara_tensor::Tensor::zeros_like(rendered.normal);
    target.mask = tensor(std::vector<float>(pixels, 1.F), {side, side});
    TrainingOptions options;
    options.photometric_weight = 0.F;
    options.use_mask = false;
    options.use_depth_normal_loss = true;
    options.depth_normal_weight = 0.05F;
    for (const bool field : {false, true}) {
        const auto evaluate = [&]() {
            return field ? detail::compute_normal_field_loss(rendered, target.camera, 0.05F, true)
                         : detail::compute_training_loss(rendered, target, options, true, true);
        };
        const auto loss = evaluate();
        const auto depth_gradient = loss.depth.to_vector();
        const auto normal_gradient = (field ? loss.color : loss.normal).to_vector();
        double max_error = 0;
        for (const bool perturb_depth : {true, false}) {
            auto& values = perturb_depth ? depth : normals;
            auto& parameter = perturb_depth ? rendered.median_depth
                                            : field ? rendered.color : rendered.normal;
            const auto& analytical = perturb_depth ? depth_gradient : normal_gradient;
            for (std::size_t i = 0; i < values.size(); ++i) {
                const float plus = values[i] + 0.002F, minus = values[i] - 0.002F;
                require(cudaMemcpy(parameter.ptr<float>() + i, &plus, sizeof(float),
                                   cudaMemcpyHostToDevice) == cudaSuccess, "Loss FD upload failed");
                const double upper = evaluate().normal_value;
                require(cudaMemcpy(parameter.ptr<float>() + i, &minus, sizeof(float),
                                   cudaMemcpyHostToDevice) == cudaSuccess, "Loss FD upload failed");
                const double lower = evaluate().normal_value;
                require(cudaMemcpy(parameter.ptr<float>() + i, &values[i], sizeof(float),
                                   cudaMemcpyHostToDevice) == cudaSuccess, "Loss FD restore failed");
                const double numerical = (upper - lower) / (double(plus) - minus);
                const double error = std::abs(numerical - analytical[i]);
                max_error = std::max(max_error, error);
                require(std::isfinite(analytical[i]) && error < 4e-6 + 0.005 * std::abs(numerical),
                        "Geometry loss buffer gradient disagrees with finite differences");
            }
        }
        std::cerr << (field ? "normal-field" : "depth-normal")
                  << " buffer FD maximum absolute error: " << max_error << '\n';
    }
}

void test_default_multiview_thin_depth_gradient() {
    using namespace photara::splat;
    const auto tensor = [](std::vector<float> values, photara_tensor::TensorShape shape) {
        return photara_tensor::Tensor::from_vector(values, shape, photara_tensor::Device::CUDA);
    };
    Camera camera;
    camera.width = camera.height = 32;
    camera.fx = camera.fy = 25.F;
    camera.cx = camera.cy = 16.F;
    for (int i = 0; i < 4; ++i) camera.world_to_camera[i * 5] = 1.F;
    const auto points = tensor({0.F, 0.F, 4.F}, {1, 3});
    const auto upstream = tensor({0.F, 0.F, 1.F}, {1, 3});
    const auto query = detail::multi_view_depth_query_options(TrainingOptions{}, 4.9829F);
    RasterizeOptions options;
    options.require_depth = true;
    options.point_depth_bracket = query.bracket;
    options.point_depth_tolerance = query.tolerance;
    Rasterizer rasterizer;
    for (const float sigma : {0.0002F, 0.002F, 0.02F}) {
        GaussianModel model;
        model.means = tensor({0.01F, 0.F, 4.F}, {1, 3});
        model.log_scales = tensor(
            {std::log(0.03F), std::log(0.03F), std::log(sigma)}, {1, 3});
        model.quaternions = tensor({1.F, 0.F, 0.F, 0.F}, {1, 4});
        model.opacity_logits = tensor({std::log(4.F)}, {1, 1});
        model.sh = photara_tensor::Tensor::zeros({1, 1, 3}, photara_tensor::Device::CUDA);
        model.sh_degree = 0;
        const auto sample = rasterizer.sample_depth(model, points, camera, options);
        require(sample.inside.to_vector_bool()[0], "Thin-Gaussian depth query missed surface");
        // Identity camera: sampled camera coordinates are also world coordinates.
        const float occupancy = rasterizer.evaluate_occupancy(
            model, sample.camera_points, camera, options).occupancy.to_vector()[0];
        require(std::abs(occupancy - 0.5F) < 0.001F,
                "Default multiview query stopped before the thin-Gaussian median root");
        const auto gradient = rasterizer.sample_depth_backward(model, sample, upstream);
        const float analytical = gradient.model.means.to_vector()[2];
        constexpr float plus = 4.F + 0.0001F, minus = 4.F - 0.0001F;
        require(cudaMemcpy(model.means.ptr<float>() + 2, &plus, sizeof(float),
                           cudaMemcpyHostToDevice) == cudaSuccess, "Depth FD upload failed");
        const float upper = rasterizer.sample_depth(model, points, camera, options)
                                .camera_points.to_vector()[2];
        require(cudaMemcpy(model.means.ptr<float>() + 2, &minus, sizeof(float),
                           cudaMemcpyHostToDevice) == cudaSuccess, "Depth FD upload failed");
        const float lower = rasterizer.sample_depth(model, points, camera, options)
                                .camera_points.to_vector()[2];
        const double numerical = (double(upper) - lower) / (double(plus) - minus);
        require(std::isfinite(analytical) && std::abs(analytical - numerical) < 0.005,
                "Default thin-Gaussian depth backward disagrees with finite differences");
    }
}

void test_sample_depth_batch_boundary() {
    using namespace photara::splat;
    auto& profiler = photara_tensor::VramProfiler::instance();
    struct RestoreProfiler {
        photara_tensor::VramProfiler& profiler;
        bool enabled;
        ~RestoreProfiler() { profiler.setEnabled(enabled); }
    } restore_profiler{profiler, profiler.enabled()};
    profiler.setEnabled(true);
    const auto pixel_allocated_bytes = [&]() {
        std::uint64_t bytes = 0;
        for (const auto& row : profiler.snapshot().rows)
            if (row.scope.ends_with("workspace.pixel")) bytes += row.allocated_bytes;
        return bytes;
    };
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F}, {1, 3},
        photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{
            std::log(0.25F), std::log(0.25F), std::log(0.08F)},
        {1, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
        photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{5.F}, {1, 1}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::zeros(
        {1, 1, 3}, photara_tensor::Device::CUDA);
    model.sh_degree = 0;

    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 40.F;
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = 32;

    struct SampleRun {
        std::vector<float> camera_points;
        std::vector<bool> inside;
        std::vector<float> point_gradients;
    };
    Rasterizer rasterizer;
    const auto run = [&](const std::size_t count, const int invalid_every = 0) {
        std::vector<float> points(3 * count, 0.F);
        for (std::size_t index = 0; index < count; ++index)
            points[3 * index + 2] = invalid_every && index % invalid_every == 0 ? -2.F : 2.F;
        const auto world_points = photara_tensor::Tensor::from_vector(
            points, {count, std::size_t{3}}, photara_tensor::Device::CUDA);
        const DepthSampleResult sampled =
            rasterizer.sample_depth(model, world_points, camera);
        std::vector<float> output_gradient(3 * count, 0.F);
        for (std::size_t index = 0; index < count; ++index)
            output_gradient[3 * index + 2] =
                1.F / static_cast<float>(count);
        const auto pixel_bytes_before = pixel_allocated_bytes();
        const auto gradients = rasterizer.sample_depth_backward(
            model, sampled,
            photara_tensor::Tensor::from_vector(
                output_gradient, {count, std::size_t{3}},
                photara_tensor::Device::CUDA));
        require(pixel_allocated_bytes() == pixel_bytes_before,
                "Point-depth backward allocated unused raster pixel snapshots");
        require_finite(
            gradients.points,
            "Non-finite sample-depth point gradient at tail boundary");
        return SampleRun{
            sampled.camera_points.to_vector(),
            sampled.inside.to_vector_bool(),
            gradients.points.to_vector()};
    };

    // Exercise both sides of the per-tile 256-thread sample-slot boundary.
    const SampleRun one_sample_tail = run(255);
    const SampleRun two_sample_tail = run(257);
    require(
        std::all_of(
            one_sample_tail.inside.begin(), one_sample_tail.inside.end(),
            [](const bool value) { return value; }) &&
        std::all_of(
            two_sample_tail.inside.begin(), two_sample_tail.inside.end(),
            [](const bool value) { return value; }),
        "GGGS sample-depth tail test did not intersect the Gaussian surface");
    for (std::size_t index = 0; index < 255 * 3; ++index) {
        require(
            std::abs(
                one_sample_tail.camera_points[index] -
                two_sample_tail.camera_points[index]) < 1e-6F,
            "GGGS sample-depth batch-boundary forward results differ");
    }
    // The loss above is averaged over the number of points, so remove that
    // known scale before comparing the two batch-boundary cases.
    for (std::size_t index = 0; index < 255 * 3; ++index) {
        require(
            std::abs(
                255.F * one_sample_tail.point_gradients[index] -
                257.F * two_sample_tail.point_gradients[index]) < 2e-5F,
            "GGGS sample-depth batch-boundary point gradients differ");
    }
    // Mixed and all-sentinel tails must leave invalid outputs and gradients zero.
    for (int period : {1, 2}) {
        const auto mixed = run(513, period);
        for (std::size_t i = 0; i < mixed.inside.size(); ++i) {
            const bool valid = i % period != 0;
            require(mixed.inside[i] == valid, "Point-list sentinel leaked into a real tile");
            for (int c = 0; c < 3; ++c) {
                if (!valid)
                    require(mixed.camera_points[3 * i + c] == 0.F && mixed.point_gradients[3 * i + c] == 0.F,
                        "Invalid point retained sample output or gradient");
                else
                    require(std::abs(mixed.camera_points[3 * i + c] - two_sample_tail.camera_points[c]) < 1e-6F,
                        "Compaction changed valid sample depth");
            }
        }
    }

}

void test_contribution_visibility_rejects_occluded_gaussians() {
    using namespace photara::splat;
    // The footprint cap reduces alpha at the corners. A stack of 63 front
    // splats still occludes the last splat across the whole viewport.
    constexpr std::size_t count = 64;
    GaussianModel model;
    std::vector<float> means(count * 3, 0.F);
    for (std::size_t i = 0; i < count; ++i)
        means[3*i+2] = i+1 == count ? 2.F : 1.F+.001F*float(i);
    model.means = photara_tensor::Tensor::from_vector(
        means,
        {count, std::size_t{3}}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>(count * 3, std::log(10.F)),
        {count, std::size_t{3}}, photara_tensor::Device::CUDA);
    std::vector<float> rotations(count * 4, 0.F);
    for (std::size_t index = 0; index < count; ++index)
        rotations[4 * index] = 1.F;
    model.quaternions = photara_tensor::Tensor::from_vector(
        rotations, {count, std::size_t{4}}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>(count, 12.F), {count, std::size_t{1}},
        photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::zeros(
        {count, std::size_t{1}, std::size_t{3}},
        photara_tensor::Device::CUDA);
    model.sh_degree = 0;

    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 40.F;
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = 32;

    const RenderResult rendered = Rasterizer().forward(model, camera);
    const auto radii = rendered.radii.to_vector();
    const auto visibility = rendered.visibility.to_vector();
    require(
        radii.back() > 0,
        "Occlusion test Gaussian did not project into the camera");
    require(
        visibility.front() == 1.F && visibility.back() == 0.F,
        "Projected-but-occluded Gaussian was incorrectly marked visible");
}

void test_compact_pixel_snapshots() {
    using namespace photara::splat;
    constexpr std::size_t count = 256;
    GaussianModel model;
    std::vector<float> means(count * 3, 0.F), rotations(count * 4, 0.F);
    for (std::size_t i = 0; i < count; ++i) {
        means[3 * i + 2] = 2.F + float(i) * 0.001F;
        rotations[4 * i] = 1.F;
    }
    model.means = photara_tensor::Tensor::from_vector(means, {count, 3}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(rotations, {count, 4}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>(count * 3, std::log(1.5F)), {count, 3}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(
        std::vector<float>(count * 3, 0.25F), {count, 1, 3}, photara_tensor::Device::CUDA);
    model.sh_degree = 0;
    Camera camera;
    camera.world_to_camera[0] = camera.world_to_camera[5] =
        camera.world_to_camera[10] = camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 40.F;
    // Keep the corners opaque enough to terminate the front stack even after
    // the viewport-sized footprint cap; a wide image leaves a visible tail.
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = 32;
    Rasterizer rasterizer;
    auto& profiler = photara_tensor::VramProfiler::instance();
    struct RestoreProfiler {
        photara_tensor::VramProfiler& profiler;
        bool enabled;
        ~RestoreProfiler() { profiler.setEnabled(enabled); }
    } restore{profiler, profiler.enabled()};
    profiler.setEnabled(true);
    const auto pixel_bytes = [&]() {
        std::size_t bytes = 0;
        for (const auto& row : profiler.snapshot().rows)
            if (row.scope.ends_with("workspace.pixel")) bytes += row.allocated_bytes;
        return bytes;
    };
    const auto instance_live_bytes = [&]() {
        std::size_t bytes = 0;
        for (const auto& row : profiler.snapshot().rows)
            if (row.scope.ends_with("workspace.instance")) bytes += row.live_bytes;
        return bytes;
    };
    // Occluded tails, contributors spanning several buckets, and zero accepted
    // contributors exercise the shortened lists and empty backward grid.
    for (float opacity : {12.F, -2.F, -20.F}) {
        model.opacity_logits = photara_tensor::Tensor::from_vector(
            std::vector<float>(count, opacity), {count, 1}, photara_tensor::Device::CUDA);
        for (bool geometry : {false, true}) {
            RasterizeOptions options;
            options.require_depth = geometry;
            options.compact_pixel_snapshots = false;
            options.compact_instance_storage = false;
            const auto before = pixel_bytes();
            const auto original = rasterizer.forward(model, camera, options);
            const auto original_bytes = pixel_bytes() - before;
            options.compact_pixel_snapshots = true;
            options.compact_instance_storage = true;
            options.snapshot_compaction_threshold = 0;
            const auto compact_before = pixel_bytes();
            const auto instance_before = instance_live_bytes();
            const auto compact = rasterizer.forward(model, camera, options);
            require(instance_live_bytes() == instance_before,
                "Compact render retained sort preparation storage");
            const auto compact_bytes = pixel_bytes() - compact_before;
            if (opacity == 12.F)
                require(compact_bytes < original_bytes / 2,
                    "Snapshot compaction retained occluded tail storage");
            for (const auto& pair : {
                     std::pair{original.color, compact.color},
                     std::pair{original.alpha, compact.alpha},
                     std::pair{original.visibility, compact.visibility}})
                require(pair.first.to_vector() == pair.second.to_vector(),
                    "Snapshot compaction changed render outputs");
            if (geometry) {
                require(original.median_depth.to_vector() == compact.median_depth.to_vector(),
                    "Snapshot compaction changed depth");
                require(original.normal.to_vector() == compact.normal.to_vector(),
                    "Snapshot compaction changed normals");
            }
            options.record_backward_state = false;
            const auto inference_before = pixel_bytes();
            const auto inference = rasterizer.forward(model, camera, options);
            require(pixel_bytes() == inference_before,
                "Inference-only render allocated backward pixel state");
            require(inference.color.to_vector() == original.color.to_vector() &&
                    inference.alpha.to_vector() == original.alpha.to_vector() &&
                    inference.visibility.to_vector() == original.visibility.to_vector(),
                "Inference-only render changed outputs");
            if (geometry)
                require(inference.median_depth.to_vector() == original.median_depth.to_vector() &&
                        inference.normal.to_vector() == original.normal.to_vector(),
                    "Inference-only render changed geometry");
            const auto gc = photara_tensor::Tensor::full({3, camera.height, camera.width},
                0.01F, photara_tensor::Device::CUDA);
            const auto ga = photara_tensor::Tensor::full({camera.height, camera.width},
                0.02F, photara_tensor::Device::CUDA);
            const auto gd = photara_tensor::Tensor::full({camera.height, camera.width},
                0.03F, photara_tensor::Device::CUDA);
            const auto gn = photara_tensor::Tensor::full({3, camera.height, camera.width},
                0.04F, photara_tensor::Device::CUDA);
            bool inference_rejected = false;
            try { rasterizer.backward(model, inference, gc, ga, gd, gn); }
            catch (const std::logic_error&) { inference_rejected = true; }
            require(inference_rejected,
                "Inference-only render allowed backward without snapshots");
            const auto a = rasterizer.backward(model, original, gc, ga, gd, gn);
            const auto b = rasterizer.backward(model, compact, gc, ga, gd, gn);
            options.record_backward_state = true;
            options.record_refine_weight = false;
            options.contribution_peak = photara_tensor::Tensor::zeros(
                {count}, photara_tensor::Device::CUDA);
            const auto fine_tune = rasterizer.forward(model, camera, options);
            const auto c = rasterizer.backward(model, fine_tune, gc, ga, gd, gn);
            const auto peaks = options.contribution_peak.to_vector();
            if (opacity == 12.F)
                require(peaks.front() > 0.8F && peaks.back() == 0.F,
                        "Contribution must exclude the occluded tail");
            if (opacity == -2.F)
                require(peaks[0] > 0.1F && peaks[0] < 0.12F && peaks[1] < peaks[0] && peaks[1] > 0.F,
                        "Contribution must include front-to-back transmittance");
            if (opacity == -20.F)
                require(std::all_of(peaks.begin(), peaks.end(), [](float p) { return p == 0.F; }),
                        "An empty render recorded contribution");
            require(b.refine_weight.is_valid() && !c.refine_weight.is_valid(),
                    "CUDA backward must omit refinement weights when requested");
            float max_relative_delta = 0.F;
            for (const auto& pair : {
                     std::pair{a.means, b.means},
                     std::pair{a.log_scales, b.log_scales},
                     std::pair{a.quaternions, b.quaternions},
                     std::pair{a.opacity_logits, b.opacity_logits},
                     std::pair{a.sh, b.sh},
                     std::pair{b.means, c.means},
                     std::pair{b.log_scales, c.log_scales},
                     std::pair{b.quaternions, c.quaternions},
                     std::pair{b.opacity_logits, c.opacity_logits},
                     std::pair{b.sh, c.sh}}) {
                const auto av = pair.first.to_vector(), bv = pair.second.to_vector();
                require(av.size() == bv.size(), "Snapshot gradient shape mismatch");
                // Compacting the grid changes inter-tile atomic addition order.
                // Scale by the vector norm: nearly cancelling components in
                // the opaque depth fixture sit beside gradients of order 1e7.
                float norm = 1.F;
                for (float value : av) norm = std::max(norm, std::abs(value));
                for (std::size_t i = 0; i < av.size(); ++i)
                {
                    max_relative_delta = std::max(max_relative_delta,
                        std::abs(av[i] - bv[i]) / norm);
                    require(std::isfinite(av[i]) && std::isfinite(bv[i]) &&
                        std::abs(av[i] - bv[i]) <= 1e-6F * norm,
                        ("Snapshot compaction changed parameter gradients: opacity=" +
                        std::to_string(opacity) + " geometry=" + std::to_string(geometry) +
                        " index=" + std::to_string(i) + " original=" +
                        std::to_string(av[i]) + " compact=" + std::to_string(bv[i])).c_str());
                }
            }
            std::cerr << "snapshot parity opacity=" << opacity << " geometry=" << geometry
                << " pixel_bytes_original=" << original_bytes
                << " pixel_bytes_compact=" << compact_bytes
                << " max_gradient_relative_delta=" << max_relative_delta << '\n';
        }
    }
}

void test_alpha_parameter_gradients() {
    using namespace photara::splat;
    const auto make_model = [](const float log_scale_x,
                               const float opacity_logit) {
        GaussianModel model;
        model.means = photara_tensor::Tensor::from_vector(
            std::vector<float>{0.F, 0.F, 2.F}, {1, 3},
            photara_tensor::Device::CUDA);
        model.log_scales = photara_tensor::Tensor::from_vector(
            std::vector<float>{log_scale_x, std::log(0.15F),
                               std::log(0.15F)},
            {1, 3}, photara_tensor::Device::CUDA);
        model.quaternions = photara_tensor::Tensor::from_vector(
            std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4},
            photara_tensor::Device::CUDA);
        model.opacity_logits = photara_tensor::Tensor::from_vector(
            std::vector<float>{opacity_logit}, {1, 1},
            photara_tensor::Device::CUDA);
        model.sh = photara_tensor::Tensor::from_vector(
            std::vector<float>{0.5F, 0.25F, 0.1F}, {1, 1, 3},
            photara_tensor::Device::CUDA);
        model.sh_degree = 0;
        return model;
    };
    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = 40.F;
    camera.fy = 40.F;
    camera.cx = 15.5F;
    camera.cy = 15.5F;
    camera.width = 32;
    camera.height = 32;
    const std::size_t pixels =
        static_cast<std::size_t>(camera.width) * camera.height;
    const std::size_t sample_pixel =
        static_cast<std::size_t>(camera.cy) * camera.width +
        static_cast<std::size_t>(camera.cx) + 2;
    const auto sampled_alpha = [&](
                                   GaussianModel model,
                                   const RasterizeOptions& options) {
        const auto values =
            Rasterizer().forward(model, camera, options).alpha.to_vector();
        return values[sample_pixel];
    };

    constexpr float base_log_scale = -1.8971199849F;  // log(0.15)
    // Match training initialization and stay away from the rasterizer's
    // per-splat alpha=0.99 clamp, whose derivative is intentionally clipped.
    constexpr float base_opacity_logit = -2.19722458F;
    {
        Camera centered_camera = camera;
        centered_camera.cx = 16.F;
        centered_camera.cy = 16.F;
        RasterizeOptions classic_options;
        RasterizeOptions mip_options;
        mip_options.kernel_size = 0.1F;
        const GaussianModel centered_model =
            make_model(base_log_scale, base_opacity_logit);
        const RenderResult classic =
            Rasterizer().forward(centered_model, centered_camera, classic_options);
        const RenderResult mip =
            Rasterizer().forward(centered_model, centered_camera, mip_options);
        const std::size_t center_pixel =
            16U * centered_camera.width + 16U;
        const auto classic_alpha_image = classic.alpha.to_vector();
        const auto mip_alpha_image = mip.alpha.to_vector();
        const float classic_alpha = classic_alpha_image[center_pixel];
        const float mip_alpha = mip_alpha_image[center_pixel];
        // Projected std-dev is fx/z*scale = 3px on both axes, so the
        // determinant compensation is sqrt(9*9 / (9.1*9.1)) = 9/9.1.
        const float expected_mip_alpha = 0.1F * 9.F / 9.1F;
        require(
            std::abs(classic_alpha - 0.1F) < 1e-5F &&
                std::abs(mip_alpha - expected_mip_alpha) < 1e-5F,
            "GGGS screen-space opacity compensation is incorrect");
        const std::size_t tail_pixel = center_pixel + 6U;
        require(
            mip_alpha_image[tail_pixel] > classic_alpha_image[tail_pixel],
            "GGGS screen-space covariance low-pass did not expand the support");
    }
    const auto zero_color = photara_tensor::Tensor::zeros(
        {3, camera.height, camera.width}, photara_tensor::Device::CUDA);
    std::vector<float> alpha_chain(pixels, 0.F);
    alpha_chain[sample_pixel] = 1.F;
    const auto grad_alpha = photara_tensor::Tensor::from_vector(
        alpha_chain,
        {camera.height, camera.width}, photara_tensor::Device::CUDA);
    const auto zero_scalar = photara_tensor::Tensor::zeros(
        {camera.height, camera.width}, photara_tensor::Device::CUDA);
    const auto zero_normal = photara_tensor::Tensor::zeros(
        {3, camera.height, camera.width}, photara_tensor::Device::CUDA);
    constexpr float epsilon = 1e-3F;
    for (const float kernel_size : {0.F, 0.1F}) {
        RasterizeOptions options;
        options.kernel_size = kernel_size;
        GaussianModel model = make_model(base_log_scale, base_opacity_logit);
        Rasterizer rasterizer;
        const RenderResult rendered =
            rasterizer.forward(model, camera, options);
        const ModelGradients gradients = rasterizer.backward(
            model, rendered, zero_color, grad_alpha, zero_scalar, zero_normal);
        const float analytic_opacity =
            gradients.opacity_logits.to_vector()[0];
        const float analytic_scale = gradients.log_scales.to_vector()[0];

        const float numeric_opacity =
            (sampled_alpha(
                 make_model(
                     base_log_scale, base_opacity_logit + epsilon),
                 options) -
             sampled_alpha(
                 make_model(
                     base_log_scale, base_opacity_logit - epsilon),
                 options)) /
            (2.F * epsilon);
        const float numeric_scale =
            (sampled_alpha(
                 make_model(
                     base_log_scale + epsilon, base_opacity_logit),
                 options) -
             sampled_alpha(
                 make_model(
                     base_log_scale - epsilon, base_opacity_logit),
                 options)) /
            (2.F * epsilon);
        require(
            analytic_opacity > 0.F && numeric_opacity > 0.F &&
                std::isfinite(analytic_opacity) &&
                std::isfinite(numeric_opacity),
            "GGGS alpha-to-opacity-logit gradient is not a descent direction");
        require(
            analytic_scale > 0.F && numeric_scale > 0.F &&
                std::isfinite(analytic_scale) &&
                std::isfinite(numeric_scale),
            "GGGS alpha-to-log-scale gradient is not a descent direction");
        const auto relative_error = [](const float analytic,
                                       const float numeric) {
            return std::abs(analytic - numeric) /
                std::max(std::abs(numeric), 1e-6F);
        };
        require(
            relative_error(analytic_opacity, numeric_opacity) < 2e-2F,
            "GGGS opacity-compensation opacity gradient differs from finite "
            "differences");
        // Brush/Faster-GS intentionally detach Mip opacity compensation from
        // the covariance gradient. The unfiltered path still provides a
        // strict end-to-end finite-difference check for scale derivatives.
        if (kernel_size == 0.F)
            require(
                relative_error(analytic_scale, numeric_scale) < 2e-2F,
                "GGGS covariance scale gradient differs from finite "
                "differences");
    }
}

// Colour correction is only safe to optimize if its gradients are exact. The
// identity checks above cannot see a wrong scatter weight, so both models are
// probed away from identity against central differences of the same forward
// kernel: grid coefficients and colours for the bilateral grid, per-layout
// parameters and colours for PPISP.
namespace {

struct ColourProbe {
    std::uint32_t height;
    std::uint32_t width;
    std::size_t pixels;
    std::vector<float> colors;
    std::vector<float> weights;
};

ColourProbe make_colour_probe() {
    ColourProbe probe;
    probe.height = 7;
    probe.width = 9;
    probe.pixels = static_cast<std::size_t>(probe.height) * probe.width;
    probe.colors.resize(3 * probe.pixels);
    for (std::size_t i = 0; i < probe.colors.size(); ++i)
        probe.colors[i] =
            0.25F + 0.5F * static_cast<float>((i * 7 + 3) % 11) / 10.F;
    // A sign-changing weight vector: every row of the Jacobian is exercised.
    probe.weights.resize(3 * probe.pixels);
    for (std::size_t i = 0; i < probe.weights.size(); ++i)
        probe.weights[i] =
            std::sin(0.7F * static_cast<float>(i)) * 0.6F + 0.25F;
    return probe;
}

}  // namespace

// The backward kernel merges a run of pixels that shares all eight trilinear
// neighbours into one set of grid reductions. Both the coarse-grid run (where
// neighbouring pixels share cells and the merge triggers) and the fine-grid
// run (where they do not, and the per-pixel path runs) are probed against
// central differences.
void test_bilateral_grid_finite_differences() {
    using namespace photara::splat;
    for (const auto grid_size :
         {std::array<unsigned, 3>{5, 4, 3}, std::array<unsigned, 3>{2, 2, 2}}) {
    ColourProbe probe = make_colour_probe();
    TrainingOptions options;
    options.use_bilateral_grid = true;
    options.bilateral_grid_width = grid_size[0];
    options.bilateral_grid_height = grid_size[1];
    options.bilateral_grid_luma = grid_size[2];
    auto state = detail::make_bilateral_grid_state(1, options);

    // Move the grid off identity, but stay inside the deviation bound so the
    // clamp never activates and the map stays smooth.
    const auto shape = state.grids.shape();
    std::vector<float> coefficients = state.grids.to_vector();
    for (std::size_t cell = 0; cell < coefficients.size() / 12; ++cell)
        for (std::size_t channel = 0; channel < 12; ++channel)
            coefficients[cell * 12 + channel] +=
                0.18F * std::sin(0.31F * static_cast<float>(
                    cell * 12 + channel + 1));
    const auto set_coefficients = [&](const std::vector<float>& values) {
        state.grids = photara_tensor::Tensor::from_vector(
            values, shape, photara_tensor::Device::CUDA);
    };
    const auto set_colors = [&](const std::vector<float>& values) {
        return photara_tensor::Tensor::from_vector(
            values, {std::size_t{3}, probe.height, probe.width},
            photara_tensor::Device::CUDA);
    };
    set_coefficients(coefficients);
    const auto weights = photara_tensor::Tensor::from_vector(
        probe.weights, {std::size_t{3}, probe.height, probe.width},
        photara_tensor::Device::CUDA);
    const auto loss = [&](const std::vector<float>& values) {
        detail::apply_bilateral_grid(set_colors(values), state, 0);
        const std::vector<float> rendered = state.output.to_vector();
        double total = 0.0;
        for (std::size_t i = 0; i < rendered.size(); ++i)
            total += static_cast<double>(rendered[i]) * probe.weights[i];
        return total;
    };

    const auto analytic_color = set_colors(probe.colors);
    detail::backward_bilateral_grid(state, analytic_color, weights, 0);
    const std::vector<float> grid_gradient = state.gradient.to_vector();
    const std::vector<float> colour_gradient = state.input_grad.to_vector();

    // 1e-3 is below the float32 noise floor of the rendered probe image: the
    // loss difference cancels to a few machine epsilons. 1e-2 keeps the
    // central difference truncation error near 1e-4 relative while staying
    // clear of that floor.
    constexpr float step = 1e-2F;
    const auto relative_error = [](const double analytic, const double numeric) {
        return std::abs(analytic - numeric) /
            std::max(std::abs(numeric), 1e-4);
    };
    for (std::size_t index :
         {std::size_t{0}, std::size_t{5}, std::size_t{23}, std::size_t{61},
          std::size_t{119}, std::size_t{181}, std::size_t{250}}) {
        if (index >= coefficients.size()) continue;
        const float original = coefficients[index];
        coefficients[index] = original + step;
        set_coefficients(coefficients);
        const double plus = loss(probe.colors);
        coefficients[index] = original - step;
        set_coefficients(coefficients);
        const double minus = loss(probe.colors);
        coefficients[index] = original;
        const double numeric = (plus - minus) / (2.0 * step);
        set_coefficients(coefficients);
        require(
            relative_error(grid_gradient[index], numeric) < 2e-2,
            "bilateral grid coefficient gradient differs from finite "
            "differences");
    }
    for (std::size_t index : {std::size_t{0}, std::size_t{37}, std::size_t{95},
                              std::size_t{150}}) {
        if (index >= probe.colors.size()) continue;
        const float original = probe.colors[index];
        probe.colors[index] = original + step;
        const double plus = loss(probe.colors);
        probe.colors[index] = original - step;
        const double minus = loss(probe.colors);
        probe.colors[index] = original;
        const double numeric = (plus - minus) / (2.0 * step);
        require(
            relative_error(colour_gradient[index], numeric) < 2e-2,
            "bilateral grid colour gradient differs from finite differences");
    }
    }
}

void test_ppisp_finite_differences() {
    using namespace photara::splat;
    ColourProbe probe = make_colour_probe();
    for (const auto type :
         {PpispParamType::no_crf_no_vig, PpispParamType::no_crf,
          PpispParamType::original}) {
        TrainingOptions options;
        options.use_ppisp = true;
        options.ppisp_type = type;
        auto state = detail::make_ppisp_state(1, options);
        Camera camera;
        camera.width = static_cast<int>(probe.width);
        camera.height = static_cast<int>(probe.height);
        camera.cx = 0.5F * static_cast<float>(probe.width);
        camera.cy = 0.5F * static_cast<float>(probe.height);

        const auto shape = state.parameters.shape();
        std::vector<float> parameters = state.parameters.to_vector();
        // Perturb the layout's own identity initialisation instead of drawing
        // parameters from scratch: a synthetic table can land in a degenerate
        // corner (a vignetting falloff clamped to zero, a saturated tone
        // curve) where the forward map is flat and its finite differences say
        // nothing about the gradient.
        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters[i] +=
                0.04F * std::sin(0.53F * static_cast<float>(i + 2));
        const auto set_parameters = [&](const std::vector<float>& values) {
            state.parameters = photara_tensor::Tensor::from_vector(
                values, shape, photara_tensor::Device::CUDA);
        };
        const auto set_colors = [&](const std::vector<float>& values) {
            return photara_tensor::Tensor::from_vector(
                values, {std::size_t{3}, probe.height, probe.width},
                photara_tensor::Device::CUDA);
        };
        set_parameters(parameters);
        const auto weights = photara_tensor::Tensor::from_vector(
            probe.weights, {std::size_t{3}, probe.height, probe.width},
            photara_tensor::Device::CUDA);
        const auto loss = [&](const std::vector<float>& values) {
            detail::apply_ppisp(set_colors(values), state, camera, 0);
            const std::vector<float> rendered = state.output.to_vector();
            double total = 0.0;
            for (std::size_t i = 0; i < rendered.size(); ++i)
                total += static_cast<double>(rendered[i]) * probe.weights[i];
            return total;
        };

        const auto analytic_color = set_colors(probe.colors);
        detail::backward_ppisp(state, analytic_color, weights, camera, 0);
        const std::vector<float> parameter_gradient = state.gradient.to_vector();
        const std::vector<float> colour_gradient = state.input_grad.to_vector();

        constexpr float step = 1e-2F;
        const auto relative_error = [](const double analytic,
                                       const double numeric) {
            return std::abs(analytic - numeric) /
                std::max(std::abs(numeric), 1e-4);
        };
        const int parameters_count = state.num_params;
        // Every rendered channel is probed: a broken stage shows up as a
        // single-pixel outlier long before it moves a per-parameter average.
        for (std::size_t index = 0; index < probe.colors.size(); ++index) {
            const float original = probe.colors[index];
            probe.colors[index] = original + step;
            const double plus = loss(probe.colors);
            probe.colors[index] = original - step;
            const double minus = loss(probe.colors);
            probe.colors[index] = original;
            const double numeric = (plus - minus) / (2.0 * step);
            require(
                relative_error(colour_gradient[index], numeric) < 3e-2,
                "PPISP colour gradient differs from finite differences");
        }
        for (int index = 0; index < parameters_count; ++index) {
            const float original = parameters[index];
            parameters[index] = original + step;
            set_parameters(parameters);
            const double plus = loss(probe.colors);
            parameters[index] = original - step;
            set_parameters(parameters);
            const double minus = loss(probe.colors);
            parameters[index] = original;
            set_parameters(parameters);
            const double numeric = (plus - minus) / (2.0 * step);
            // The colour-homography Jacobian is a device-side central
            // difference (see k_color_eps), so it agrees with the host-side
            // probe to a few percent rather than to the exact-derivative
            // tolerance used everywhere else.
            const bool homography_parameter =
                index >= 16 || (parameters_count == 9 && index >= 1);
            const double tolerance = homography_parameter ? 5e-2 : 3e-2;
            if (relative_error(parameter_gradient[index], numeric) >=
                tolerance) {
                std::cout << "ppisp fd layout=" << static_cast<int>(type)
                          << " parameter=" << index
                          << " analytic=" << parameter_gradient[index]
                          << " numeric=" << numeric
                          << " rel="
                          << relative_error(parameter_gradient[index], numeric)
                          << '\n';
                throw std::runtime_error(
                    "PPISP parameter gradient differs from finite differences");
            }
        }
        for (std::size_t index : {std::size_t{0}, std::size_t{37}, std::size_t{95},
                                  std::size_t{150}}) {
            if (index >= probe.colors.size()) continue;
            const float original = probe.colors[index];
            probe.colors[index] = original + step;
            const double plus = loss(probe.colors);
            probe.colors[index] = original - step;
            const double minus = loss(probe.colors);
            probe.colors[index] = original;
            const double numeric = (plus - minus) / (2.0 * step);
            if (relative_error(colour_gradient[index], numeric) >= 3e-2) {
                std::cout << "ppisp color fd layout=" << static_cast<int>(type)
                          << " index=" << index
                          << " analytic=" << colour_gradient[index]
                          << " numeric=" << numeric << '\n';
                throw std::runtime_error(
                    "PPISP colour gradient differs from finite differences");
            }
        }
    }
}

void test_photometric_colour_correction_identity() {
    using namespace photara::splat;
    const std::uint32_t width = 8;
    const std::uint32_t height = 6;
    std::vector<float> pixels(3 * height * width);
    for (std::size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = 0.15F + 0.7F * static_cast<float>(i % 17) / 16.F;
    const auto color = photara_tensor::Tensor::from_vector(
        pixels, {std::size_t{3}, height, width}, photara_tensor::Device::CUDA);
    TrainingOptions options;
    options.use_bilateral_grid = true;
    options.use_ppisp = true;
    auto grid = detail::make_bilateral_grid_state(2, options);
    detail::apply_bilateral_grid(color, grid, 1);
    const auto grid_out = grid.output.to_vector();
    for (std::size_t i = 0; i < pixels.size(); ++i)
        require(
            std::abs(grid_out[i] - pixels[i]) < 1e-4F,
            "identity bilateral grid changed the rendered colour");
    auto ppisp = detail::make_ppisp_state(2, options);
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.cx = 0.5F * static_cast<float>(width);
    camera.cy = 0.5F * static_cast<float>(height);
    detail::apply_ppisp(color, ppisp, camera, 1);
    const auto ppisp_out = ppisp.output.to_vector();
    for (std::size_t i = 0; i < pixels.size(); ++i)
        require(
            std::abs(ppisp_out[i] - pixels[i]) < 2e-4F,
            "identity PPISP changed the rendered colour");
    auto exposure = ppisp.parameters.to_vector();
    exposure[ppisp.num_params] = 1.F;
    ppisp.parameters = photara_tensor::Tensor::from_vector(
        exposure, ppisp.parameters.shape(), photara_tensor::Device::CUDA);
    detail::apply_ppisp(color, ppisp, camera, 1);
    const auto exposed = ppisp.output.to_vector();
    const float gain = std::exp2(1.F);
    for (std::size_t i = 0; i < pixels.size(); ++i)
        require(
            std::abs(exposed[i] - pixels[i] * gain) < 5e-4F,
            "PPISP exposure did not scale the rendered colour");
    const auto ones = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels.size(), 1.F), color.shape(),
        photara_tensor::Device::CUDA);
    ppisp.parameters = photara_tensor::Tensor::zeros_like(ppisp.parameters);
    detail::backward_ppisp(ppisp, color, ones, camera, 0);
    const auto ppisp_grad = ppisp.input_grad.to_vector();
    for (std::size_t i = 0; i < pixels.size(); ++i)
        require(
            std::abs(ppisp_grad[i] - 1.F) < 2e-3F,
            "identity PPISP backward did not pass the colour gradient through");
    detail::backward_bilateral_grid(grid, color, ones, 0);
    const auto grid_grad = grid.input_grad.to_vector();
    for (std::size_t i = 0; i < pixels.size(); ++i)
        require(
            std::abs(grid_grad[i] - 1.F) < 2e-3F,
            "identity bilateral grid backward did not pass the colour "
            "gradient through");
}

#ifdef PHOTARA_TENSOR_HAS_VULKAN
void test_vulkan_colour_correction() {
    if (!photara_tensor::vulkan::available()) {
        std::cout << "Vulkan colour correction test skipped (unavailable)\n";
        return;
    }
    using namespace photara::splat;
    TrainingOptions options;
    constexpr std::size_t width = 4, height = 3, pixels = width * height;
    std::vector<float> rgb(3 * pixels);
    for (std::size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = 0.15F + static_cast<float>(i % 9) * 0.06F;
    const auto image = photara_tensor::Tensor::from_vector(
        rgb, {3, height, width}, photara_tensor::Device::Vulkan);
    const auto ones = photara_tensor::Tensor::from_vector(
        std::vector<float>(rgb.size(), 1.F), image.shape(),
        photara_tensor::Device::Vulkan);
    Camera camera;
    camera.width = static_cast<std::uint32_t>(width);
    camera.height = static_cast<std::uint32_t>(height);
    camera.cx = 2.F;
    camera.cy = 1.5F;
    for (const auto type : {PpispParamType::no_crf_no_vig,
                            PpispParamType::no_crf,
                            PpispParamType::original}) {
        options.ppisp_type = type;
        auto state = detail::make_ppisp_state_vulkan(2, options);
        detail::apply_ppisp_vulkan(image, state, camera, 1);
        const auto out = state.output.to_vector();
        for (std::size_t i = 0; i < out.size(); ++i)
            require(std::abs(out[i] - rgb[i]) < 3.e-4F,
                    "Vulkan PPISP identity changed the image");
        auto params = state.parameters.to_vector();
        params[state.num_params] = 0.5F;
        state.parameters = photara_tensor::Tensor::from_vector(
            params, state.parameters.shape(), photara_tensor::Device::Vulkan);
        detail::apply_ppisp_vulkan(image, state, camera, 1);
        const auto exposed = state.output.to_vector();
        if (type != PpispParamType::original)
            for (std::size_t i = 0; i < exposed.size(); ++i)
                require(std::abs(exposed[i] - rgb[i] * std::exp2(0.5F)) < 1.e-3F,
                        "Vulkan PPISP exposure differs");
        state.parameters = photara_tensor::Tensor::from_vector(
            std::vector<float>(params.size(), 0.F),
            state.parameters.shape(), photara_tensor::Device::Vulkan);
        if (type == PpispParamType::original)
            state = detail::make_ppisp_state_vulkan(2, options);
        detail::backward_ppisp_vulkan(state, image, ones, camera, 1);
        const auto input_grad = state.input_grad.to_vector();
        for (float value : input_grad)
            require(std::abs(value - 1.F) < 5.e-3F,
                    "Vulkan PPISP identity gradient differs");
        detail::step_ppisp_vulkan(state, options, 1);
        for (float value : state.parameters.to_vector())
            require(std::isfinite(value), "Vulkan PPISP step is non-finite");
        auto cuda_state = detail::make_ppisp_state(2, options);
        auto parity_params = cuda_state.parameters.to_vector();
        parity_params[cuda_state.num_params] = 0.35F;
        parity_params[cuda_state.num_params +
            (cuda_state.num_params == 9 ? 1 : 16)] = 0.2F;
        if (cuda_state.num_params >= 24)
            parity_params[cuda_state.num_params + 3] = -0.25F;
        cuda_state.parameters = photara_tensor::Tensor::from_vector(
            parity_params, cuda_state.parameters.shape(),
            photara_tensor::Device::CUDA);
        state.parameters = photara_tensor::Tensor::from_vector(
            parity_params, state.parameters.shape(),
            photara_tensor::Device::Vulkan);
        const auto cuda_image = photara_tensor::Tensor::from_vector(
            rgb, image.shape(), photara_tensor::Device::CUDA);
        const auto cuda_ones = photara_tensor::Tensor::from_vector(
            std::vector<float>(rgb.size(), 1.F), image.shape(),
            photara_tensor::Device::CUDA);
        detail::apply_ppisp(cuda_image, cuda_state, camera, 1);
        detail::apply_ppisp_vulkan(image, state, camera, 1);
        const auto cuda_output = cuda_state.output.to_vector();
        const auto vulkan_output = state.output.to_vector();
        for (std::size_t i = 0; i < cuda_output.size(); ++i)
            require(std::abs(cuda_output[i] - vulkan_output[i]) < 2.e-3F,
                    "Vulkan PPISP output differs from CUDA");
        detail::backward_ppisp(cuda_state, cuda_image, cuda_ones, camera, 1);
        detail::backward_ppisp_vulkan(state, image, ones, camera, 1);
        const auto cuda_input_grad = cuda_state.input_grad.to_vector();
        const auto vulkan_input_grad = state.input_grad.to_vector();
        for (std::size_t i = 0; i < cuda_input_grad.size(); ++i)
            require(std::abs(cuda_input_grad[i] - vulkan_input_grad[i]) < 1.e-2F,
                    "Vulkan PPISP input gradient differs from CUDA");
        const auto cuda_param_grad = cuda_state.gradient.to_vector();
        const auto vulkan_param_grad = state.gradient.to_vector();
        for (std::size_t i = 0; i < cuda_param_grad.size(); ++i)
            if (std::abs(cuda_param_grad[i] - vulkan_param_grad[i]) >= 5.e-2F)
                std::cout << "PPISP parity layout=" << state.num_params
                          << " index=" << i << " CUDA=" << cuda_param_grad[i]
                          << " Vulkan=" << vulkan_param_grad[i] << '\n';
        for (std::size_t i = 0; i < cuda_param_grad.size(); ++i)
            require(std::abs(cuda_param_grad[i] - vulkan_param_grad[i]) < 5.e-2F,
                    "Vulkan PPISP parameter gradient differs from CUDA");
    }
    auto grid = detail::make_bilateral_grid_state_vulkan(2, options);
    detail::apply_bilateral_grid_vulkan(image, grid, 1);
    const auto out = grid.output.to_vector();
    for (std::size_t i = 0; i < out.size(); ++i)
        require(std::abs(out[i] - rgb[i]) < 1.e-4F,
                "Vulkan bilateral grid identity changed the image");
    detail::backward_bilateral_grid_vulkan(grid, image, ones, 1);
    for (float value : grid.input_grad.to_vector())
        require(std::abs(value - 1.F) < 2.e-3F,
                "Vulkan bilateral grid identity gradient differs");
    auto coefficients = grid.grids.to_vector();
    const std::size_t coefficient_index =
        2 * options.bilateral_grid_height * options.bilateral_grid_width * 12;
    coefficients[coefficient_index] += 0.2F;
    grid.grids = photara_tensor::Tensor::from_vector(
        coefficients, grid.grids.shape(), photara_tensor::Device::Vulkan);
    detail::backward_bilateral_grid_vulkan(grid, image, ones, 1);
    const float analytic = grid.gradient.to_vector()[coefficient_index];
    const auto sum_output = [&](const std::vector<float>& values) {
        grid.grids = photara_tensor::Tensor::from_vector(
            values, grid.grids.shape(), photara_tensor::Device::Vulkan);
        detail::apply_bilateral_grid_vulkan(image, grid, 1);
        const auto corrected = grid.output.to_vector();
        return std::accumulate(corrected.begin(), corrected.end(), 0.F);
    };
    auto plus = coefficients, minus = coefficients;
    plus[coefficient_index] += 1.e-3F;
    minus[coefficient_index] -= 1.e-3F;
    const float numeric = (sum_output(plus) - sum_output(minus)) / 2.e-3F;
    require(std::abs(analytic - numeric) < 2.e-3F,
            "Vulkan bilateral grid coefficient gradient differs");
    grid.grids = photara_tensor::Tensor::from_vector(
        coefficients, grid.grids.shape(), photara_tensor::Device::Vulkan);
    const auto cuda_image = photara_tensor::Tensor::from_vector(
        rgb, image.shape(), photara_tensor::Device::CUDA);
    const auto cuda_ones = photara_tensor::Tensor::from_vector(
        std::vector<float>(rgb.size(), 1.F), image.shape(),
        photara_tensor::Device::CUDA);
    auto cuda_grid = detail::make_bilateral_grid_state(2, options);
    cuda_grid.grids = photara_tensor::Tensor::from_vector(
        coefficients, cuda_grid.grids.shape(), photara_tensor::Device::CUDA);
    detail::apply_bilateral_grid(cuda_image, cuda_grid, 1);
    detail::apply_bilateral_grid_vulkan(image, grid, 1);
    const auto cuda_grid_output = cuda_grid.output.to_vector();
    const auto vulkan_grid_output = grid.output.to_vector();
    for (std::size_t i = 0; i < cuda_grid_output.size(); ++i)
        require(std::abs(cuda_grid_output[i] - vulkan_grid_output[i]) < 1.e-4F,
                "Vulkan bilateral grid output differs from CUDA");
    detail::backward_bilateral_grid(cuda_grid, cuda_image, cuda_ones, 1);
    detail::backward_bilateral_grid_vulkan(grid, image, ones, 1);
    const auto cuda_grid_input_grad = cuda_grid.input_grad.to_vector();
    const auto vulkan_grid_input_grad = grid.input_grad.to_vector();
    for (std::size_t i = 0; i < cuda_grid_input_grad.size(); ++i)
        require(std::abs(cuda_grid_input_grad[i] - vulkan_grid_input_grad[i]) < 2.e-3F,
                "Vulkan bilateral grid input gradient differs from CUDA");
    detail::step_bilateral_grid_vulkan(grid, options, 1);
    for (float value : grid.grids.to_vector())
        require(std::isfinite(value), "Vulkan bilateral grid step is non-finite");
    std::cout << "Vulkan colour correction tests passed\n";
}

void test_vulkan_large_grid_backward() {
    if (!photara_tensor::vulkan::available()) return;
    using namespace photara::splat;
    constexpr std::size_t side = 512, pixels = side * side;
    std::vector<float> rgb(3 * pixels), upstream(3 * pixels);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = 0.1F + 0.7F * static_cast<float>(i % 31) / 30.F;
        upstream[i] = 0.2F + 0.3F * static_cast<float>(i % 17) / 16.F;
    }
    TrainingOptions options;
    options.bilateral_grid_width = 4;
    options.bilateral_grid_height = 3;
    options.bilateral_grid_luma = 2;
    for (const bool wrap : {false, true}) {
        options.bilateral_grid_shared = wrap;
        const std::size_t view = wrap ? 0 : 1;
        auto cuda_state = detail::make_bilateral_grid_state(2, options);
        auto vulkan_state = detail::make_bilateral_grid_state_vulkan(2, options);
        auto coefficients = cuda_state.grids.to_vector();
        for (std::size_t i = 0; i < coefficients.size(); ++i)
            coefficients[i] += 0.02F * static_cast<float>(i % 7);
        cuda_state.grids = photara_tensor::Tensor::from_vector(
            coefficients, cuda_state.grids.shape(), photara_tensor::Device::CUDA);
        vulkan_state.grids = photara_tensor::Tensor::from_vector(
            coefficients, vulkan_state.grids.shape(), photara_tensor::Device::Vulkan);
        const auto cuda_image = photara_tensor::Tensor::from_vector(
            rgb, {3, side, side}, photara_tensor::Device::CUDA);
        const auto vulkan_image = photara_tensor::Tensor::from_vector(
            rgb, {3, side, side}, photara_tensor::Device::Vulkan);
        const auto cuda_upstream = photara_tensor::Tensor::from_vector(
            upstream, {3, side, side}, photara_tensor::Device::CUDA);
        const auto vulkan_upstream = photara_tensor::Tensor::from_vector(
            upstream, {3, side, side}, photara_tensor::Device::Vulkan);
        detail::backward_bilateral_grid(
            cuda_state, cuda_image, cuda_upstream, view, wrap);
        detail::backward_bilateral_grid_vulkan(
            vulkan_state, vulkan_image, vulkan_upstream, view, wrap);
        const auto expected = cuda_state.gradient.to_vector();
        const auto actual = vulkan_state.gradient.to_vector();
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::abs(actual[i] - expected[i]) <
                        0.02F + 0.005F * std::abs(expected[i]),
                    "Vulkan large grid gradient differs from CUDA");
    }
    // Exercise the large-image CUDA gather path with a full-size grid and
    // compare both outputs against the independently implemented Vulkan path.
    constexpr std::size_t large_side = 1024;
    std::vector<float> large_rgb(3 * large_side * large_side);
    std::vector<float> large_upstream(large_rgb.size());
    for (std::size_t i = 0; i < large_rgb.size(); ++i) {
        large_rgb[i] = 0.05F + 0.85F * static_cast<float>((i * 23) % 97) / 96.F;
        large_upstream[i] = static_cast<float>((i * 11) % 29) / 29.F;
    }
    options.bilateral_grid_width = 16;
    options.bilateral_grid_height = 16;
    options.bilateral_grid_luma = 8;
    for (const bool wrap : {false, true}) {
        options.bilateral_grid_shared = wrap;
        const std::size_t view = wrap ? 0 : 1;
        auto cuda_state = detail::make_bilateral_grid_state(2, options);
        auto vulkan_state = detail::make_bilateral_grid_state_vulkan(2, options);
        const auto cuda_image = photara_tensor::Tensor::from_vector(
            large_rgb, {3, large_side, large_side}, photara_tensor::Device::CUDA);
        const auto vulkan_image = photara_tensor::Tensor::from_vector(
            large_rgb, {3, large_side, large_side}, photara_tensor::Device::Vulkan);
        const auto cuda_upstream = photara_tensor::Tensor::from_vector(
            large_upstream, {3, large_side, large_side}, photara_tensor::Device::CUDA);
        const auto vulkan_upstream = photara_tensor::Tensor::from_vector(
            large_upstream, {3, large_side, large_side}, photara_tensor::Device::Vulkan);
        detail::backward_bilateral_grid(
            cuda_state, cuda_image, cuda_upstream, view, wrap);
        detail::backward_bilateral_grid_vulkan(
            vulkan_state, vulkan_image, vulkan_upstream, view, wrap);
        const auto cuda_gradient = cuda_state.gradient.to_vector();
        const auto vulkan_gradient = vulkan_state.gradient.to_vector();
        for (std::size_t i = 0; i < cuda_gradient.size(); ++i)
            require(std::abs(cuda_gradient[i] - vulkan_gradient[i]) <
                        0.02F + 0.005F * std::abs(vulkan_gradient[i]),
                    "CUDA gathered grid gradient differs from Vulkan");
        const auto cuda_input = cuda_state.input_grad.to_vector();
        const auto vulkan_input = vulkan_state.input_grad.to_vector();
        for (std::size_t i = 0; i < cuda_input.size(); ++i)
            require(std::abs(cuda_input[i] - vulkan_input[i]) < 1.e-3F,
                    "CUDA gathered grid input gradient differs from Vulkan");
    }
}

void test_vulkan_ppisp_analytic_gradients() {
    if (!photara_tensor::vulkan::available()) return;
    using namespace photara::splat;
    constexpr std::size_t width = 32, height = 24, pixels = width * height;
    std::vector<float> rgb(3 * pixels), upstream(3 * pixels);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = 0.05F + 0.85F * static_cast<float>(i % 37) / 36.F;
        upstream[i] = (static_cast<float>(i % 19) - 7.F) /
            static_cast<float>(pixels);
    }
    Camera camera;
    camera.width = static_cast<std::uint32_t>(width);
    camera.height = static_cast<std::uint32_t>(height);
    camera.cx = 15.5F;
    camera.cy = 11.5F;
    for (const auto type : {PpispParamType::no_crf, PpispParamType::original})
        for (const bool clamp : {false, true}) {
            TrainingOptions options;
            options.ppisp_type = type;
            options.ppisp_clamp_output = clamp;
            auto cuda_state = detail::make_ppisp_state(2, options);
            auto vulkan_state = detail::make_ppisp_state_vulkan(2, options);
            auto parameters = cuda_state.parameters.to_vector();
            const std::size_t base = cuda_state.num_params;
            parameters[base] = 0.2F;
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t q = base + 1 + c * 5;
                parameters[q] = 0.01F * static_cast<float>(c + 1);
                parameters[q + 1] = -0.015F * static_cast<float>(c + 1);
                parameters[q + 2] = -0.25F - 0.05F * static_cast<float>(c);
                parameters[q + 3] = -0.08F;
                parameters[q + 4] = -0.03F;
            }
            for (std::size_t k = 0; k < 8; ++k)
                parameters[base + 16 + k] =
                    0.1F * static_cast<float>(static_cast<int>(k % 3) - 1);
            if (type == PpispParamType::original)
                for (std::size_t k = 0; k < 12; ++k)
                    parameters[base + 24 + k] +=
                        0.08F * static_cast<float>(static_cast<int>(k % 5) - 2);
            cuda_state.parameters = photara_tensor::Tensor::from_vector(
                parameters, cuda_state.parameters.shape(), photara_tensor::Device::CUDA);
            vulkan_state.parameters = photara_tensor::Tensor::from_vector(
                parameters, vulkan_state.parameters.shape(), photara_tensor::Device::Vulkan);
            const auto cuda_image = photara_tensor::Tensor::from_vector(
                rgb, {3, height, width}, photara_tensor::Device::CUDA);
            const auto vulkan_image = photara_tensor::Tensor::from_vector(
                rgb, {3, height, width}, photara_tensor::Device::Vulkan);
            const auto cuda_upstream = photara_tensor::Tensor::from_vector(
                upstream, {3, height, width}, photara_tensor::Device::CUDA);
            const auto vulkan_upstream = photara_tensor::Tensor::from_vector(
                upstream, {3, height, width}, photara_tensor::Device::Vulkan);
            detail::apply_ppisp(cuda_image, cuda_state, camera, 1);
            detail::apply_ppisp_vulkan(vulkan_image, vulkan_state, camera, 1);
            const auto cuda_output = cuda_state.output.to_vector();
            const auto vulkan_output = vulkan_state.output.to_vector();
            for (std::size_t i = 0; i < cuda_output.size(); ++i)
                require(std::abs(cuda_output[i] - vulkan_output[i]) < 2.e-3F,
                        "Vulkan analytic PPISP output differs from CUDA");
            detail::backward_ppisp(
                cuda_state, cuda_image, cuda_upstream, camera, 1);
            detail::backward_ppisp_vulkan(
                vulkan_state, vulkan_image, vulkan_upstream, camera, 1);
            const auto cuda_input = cuda_state.input_grad.to_vector();
            const auto vulkan_input = vulkan_state.input_grad.to_vector();
            for (std::size_t i = 0; i < cuda_input.size(); ++i)
                require(std::abs(cuda_input[i] - vulkan_input[i]) < 5.e-4F,
                        "Vulkan analytic PPISP input gradient differs from CUDA");
            const auto cuda_gradient = cuda_state.gradient.to_vector();
            const auto vulkan_gradient = vulkan_state.gradient.to_vector();
            for (std::size_t i = 0; i < cuda_gradient.size(); ++i)
                require(std::abs(cuda_gradient[i] - vulkan_gradient[i]) <
                            0.01F + 0.01F * std::abs(cuda_gradient[i]),
                        "Vulkan analytic PPISP parameter gradient differs from CUDA");
        }
}

void test_vulkan_corrected_photometric_loss() {
    if (!photara_tensor::vulkan::available()) return;
    using namespace photara::splat;
    const auto device = photara_tensor::Device::Vulkan;
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F}, {1, 3}, device);
    model.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{-1.4F, -1.4F, -2.F}, {1, 3}, device);
    model.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F}, {1, 4}, device);
    model.opacity_logits = photara_tensor::Tensor::from_vector(
        std::vector<float>{3.F}, {1, 1}, device);
    model.sh = photara_tensor::Tensor::zeros({1, 1, 3}, device);
    model.sh_degree = 0;
    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 32.F;
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = 32;
    RasterizeOptions raster_options;
    raster_options.require_depth = false;
    raster_options.copy_attachments = true;
    raster_options.background = {0.2F, 0.2F, 0.2F};
    Rasterizer rasterizer;
    auto rendered = rasterizer.forward(model, camera, raster_options);
    const auto target = photara_tensor::Tensor::zeros(
        {3, 32, 32}, device);
    const float raw_loss = rasterizer.photometric_loss(
        rendered, target, {}, false, 0.F, 1.F);
    TrainingOptions options;
    auto ppisp = detail::make_ppisp_state_vulkan(2, options);
    auto parameters = ppisp.parameters.to_vector();
    parameters[ppisp.num_params] = 1.F;
    ppisp.parameters = photara_tensor::Tensor::from_vector(
        parameters, ppisp.parameters.shape(), device);
    detail::apply_ppisp_vulkan(rendered.color, ppisp, camera, 1);
    auto corrected = rendered;
    corrected.color = ppisp.output;
    photara_tensor::Tensor gradient;
    const float corrected_loss = rasterizer.photometric_loss(
        corrected, target, {}, false, 0.F, 1.F, true, &gradient);
    require(corrected_loss > raw_loss + 0.01F,
            "Vulkan loss ignored corrected colour");
    require(gradient.is_valid() && gradient.numel() == rendered.color.numel(),
            "Vulkan corrected loss did not return a colour gradient");
    detail::backward_ppisp_vulkan(ppisp, rendered.color, gradient, camera, 1);
    float magnitude = 0.F;
    for (float value : ppisp.input_grad.to_vector()) magnitude += std::abs(value);
    require(magnitude > 0.F, "Vulkan corrected gradient did not reach raster colour");
}

void test_vulkan_colour_steps_match_cuda() {
    if (!photara_tensor::vulkan::available()) return;
    using namespace photara::splat;
    TrainingOptions options;
    for (const auto type : {PpispParamType::no_crf_no_vig,
                            PpispParamType::no_crf,
                            PpispParamType::original}) {
        options.ppisp_type = type;
        auto cuda_state = detail::make_ppisp_state(3, options);
        auto vulkan_state = detail::make_ppisp_state_vulkan(3, options);
        auto values = cuda_state.parameters.to_vector();
        std::vector<float> gradient(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] += 0.03F * std::sin(static_cast<float>(i) * 0.7F);
            gradient[i] = 0.1F * std::cos(static_cast<float>(i) * 0.31F);
        }
        cuda_state.parameters = photara_tensor::Tensor::from_vector(
            values, cuda_state.parameters.shape(), photara_tensor::Device::CUDA);
        vulkan_state.parameters = photara_tensor::Tensor::from_vector(
            values, vulkan_state.parameters.shape(), photara_tensor::Device::Vulkan);
        cuda_state.gradient = photara_tensor::Tensor::from_vector(
            gradient, cuda_state.gradient.shape(), photara_tensor::Device::CUDA);
        vulkan_state.gradient = photara_tensor::Tensor::from_vector(
            gradient, vulkan_state.gradient.shape(), photara_tensor::Device::Vulkan);
        detail::step_ppisp(cuda_state, options, 1);
        detail::step_ppisp_vulkan(vulkan_state, options, 1);
        const auto expected = cuda_state.parameters.to_vector();
        const auto got = vulkan_state.parameters.to_vector();
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::abs(expected[i] - got[i]) < 2.e-4F,
                    "Vulkan PPISP step differs from CUDA");
        const std::size_t large_views =
            (std::size_t{256} / cuda_state.num_params) + 1;
        auto cuda_large = detail::make_ppisp_state(large_views, options);
        auto vulkan_large = detail::make_ppisp_state_vulkan(large_views, options);
        auto large_values = cuda_large.parameters.to_vector();
        std::vector<float> large_gradient(large_values.size());
        for (std::size_t i = 0; i < large_values.size(); ++i) {
            large_values[i] += 0.02F * std::sin(static_cast<float>(i) * 0.13F);
            large_gradient[i] = 0.1F * std::cos(static_cast<float>(i) * 0.19F);
        }
        cuda_large.parameters = photara_tensor::Tensor::from_vector(
            large_values, cuda_large.parameters.shape(), photara_tensor::Device::CUDA);
        vulkan_large.parameters = photara_tensor::Tensor::from_vector(
            large_values, vulkan_large.parameters.shape(), photara_tensor::Device::Vulkan);
        cuda_large.gradient = photara_tensor::Tensor::from_vector(
            large_gradient, cuda_large.gradient.shape(), photara_tensor::Device::CUDA);
        vulkan_large.gradient = photara_tensor::Tensor::from_vector(
            large_gradient, vulkan_large.gradient.shape(), photara_tensor::Device::Vulkan);
        detail::step_ppisp(cuda_large, options, 1);
        detail::step_ppisp_vulkan(vulkan_large, options, 1);
        const auto expected_large = cuda_large.parameters.to_vector();
        const auto got_large = vulkan_large.parameters.to_vector();
        for (std::size_t i = 0; i < expected_large.size(); ++i)
            require(std::abs(expected_large[i] - got_large[i]) < 2.e-4F,
                    "Vulkan large PPISP step differs from CUDA");
    }
    options.bilateral_grid_width = 4;
    options.bilateral_grid_height = 3;
    options.bilateral_grid_luma = 2;
    for (bool shared : {false, true})
        for (bool wrap : {false, true}) {
            options.bilateral_grid_shared = shared;
            auto cuda_state = detail::make_bilateral_grid_state(3, options);
            auto vulkan_state = detail::make_bilateral_grid_state_vulkan(3, options);
            auto values = cuda_state.grids.to_vector();
            std::vector<float> gradient(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] += 0.05F * std::sin(static_cast<float>(i) * 0.17F);
                gradient[i] = 0.02F * std::cos(static_cast<float>(i) * 0.23F);
            }
            cuda_state.grids = photara_tensor::Tensor::from_vector(
                values, cuda_state.grids.shape(), photara_tensor::Device::CUDA);
            vulkan_state.grids = photara_tensor::Tensor::from_vector(
                values, vulkan_state.grids.shape(), photara_tensor::Device::Vulkan);
            cuda_state.gradient = photara_tensor::Tensor::from_vector(
                gradient, cuda_state.gradient.shape(), photara_tensor::Device::CUDA);
            vulkan_state.gradient = photara_tensor::Tensor::from_vector(
                gradient, vulkan_state.gradient.shape(), photara_tensor::Device::Vulkan);
            detail::step_bilateral_grid(cuda_state, options, 1, wrap);
            detail::step_bilateral_grid_vulkan(vulkan_state, options, 1, wrap);
            const auto expected = cuda_state.grids.to_vector();
            const auto got = vulkan_state.grids.to_vector();
            for (std::size_t i = 0; i < expected.size(); ++i)
                require(std::abs(expected[i] - got[i]) < 2.e-4F,
                        "Vulkan bilateral grid step differs from CUDA");
        }
    options.bilateral_grid_width = 16;
    options.bilateral_grid_height = 16;
    options.bilateral_grid_luma = 8;
    options.bilateral_grid_shared = false;
    for (const bool projection : {false, true}) {
        options.bilateral_grid_identity_projection = projection;
        auto cuda_state = detail::make_bilateral_grid_state(3, options);
        auto vulkan_state = detail::make_bilateral_grid_state_vulkan(3, options);
        auto values = cuda_state.grids.to_vector();
        std::vector<float> gradient(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] += 0.04F * std::sin(static_cast<float>(i) * 0.17F);
            gradient[i] = 0.02F * std::cos(static_cast<float>(i) * 0.23F);
        }
        cuda_state.grids = photara_tensor::Tensor::from_vector(
            values, cuda_state.grids.shape(), photara_tensor::Device::CUDA);
        vulkan_state.grids = photara_tensor::Tensor::from_vector(
            values, vulkan_state.grids.shape(), photara_tensor::Device::Vulkan);
        cuda_state.gradient = photara_tensor::Tensor::from_vector(
            gradient, cuda_state.gradient.shape(), photara_tensor::Device::CUDA);
        vulkan_state.gradient = photara_tensor::Tensor::from_vector(
            gradient, vulkan_state.gradient.shape(), photara_tensor::Device::Vulkan);
        detail::step_bilateral_grid(cuda_state, options, 1);
        detail::step_bilateral_grid_vulkan(vulkan_state, options, 1);
        const auto expected = cuda_state.grids.to_vector();
        const auto got = vulkan_state.grids.to_vector();
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::abs(expected[i] - got[i]) < 2.e-4F,
                    "Vulkan default-size bilateral grid step differs from CUDA");
    }
}

#endif

void test_panorama_bilateral_grid_wraps_horizontal_seam() {
    using namespace photara::splat;
    constexpr std::uint32_t width = 64;
    constexpr std::uint32_t height = 1;
    TrainingOptions options;
    options.bilateral_grid_width = 4;
    options.bilateral_grid_height = 1;
    options.bilateral_grid_luma = 1;
    auto state = detail::make_bilateral_grid_state(1, options);
    std::vector<float> coefficients = state.grids.to_vector();
    // Red affine bias: the last two cells differ from the first two.  A
    // panorama must interpolate from the last cell back to the first one near
    // x=W, instead of pinning the last image column to the last grid cell.
    coefficients[2 * 12 + 3] = 1.F;
    coefficients[3 * 12 + 3] = 1.F;
    state.grids = photara_tensor::Tensor::from_vector(
        coefficients, state.grids.shape(), photara_tensor::Device::CUDA);
    const auto color = photara_tensor::Tensor::zeros(
        {std::size_t{3}, height, width}, photara_tensor::Device::CUDA);
    detail::apply_bilateral_grid(color, state, 0, true);
    const std::vector<float> wrapped = state.output.to_vector();
    require(
        std::abs(wrapped.front() - wrapped[width - 1]) < 0.1F,
        "panorama bilateral grid is discontinuous at the horizontal seam");
    detail::apply_bilateral_grid(color, state, 0, false);
    const std::vector<float> clamped = state.output.to_vector();
    require(
        clamped[width - 1] > 0.9F,
        "rectilinear bilateral grid unexpectedly wrapped horizontally");
}

void test_ppisp_identity_projection_and_bounds() {
    using namespace photara::splat;
    TrainingOptions options;
    options.ppisp_type = PpispParamType::no_crf;
    options.ppisp_lr = 0.F;
    options.ppisp_reg_exposure_mean = 0.F;
    options.ppisp_reg_color_mean = 0.F;
    options.ppisp_exposure_limit = 0.75F;
    options.ppisp_color_limit = 0.5F;
    auto state = detail::make_ppisp_state(4, options);
    std::vector<float> parameters = state.parameters.to_vector();
    for (int view = 0; view < 4; ++view) {
        parameters[view * state.num_params] = 4.F - view;
        for (int component = 0; component < 8; ++component)
            parameters[view * state.num_params + 16 + component] =
                10.F + static_cast<float>(view) + 0.1F * component;
    }
    state.parameters = photara_tensor::Tensor::from_vector(
        parameters, state.parameters.shape(), photara_tensor::Device::CUDA);
    state.gradient.zero_();
    detail::step_ppisp(state, options, 1);
    parameters = state.parameters.to_vector();
    for (int component = 0; component < 9; ++component) {
        const int parameter = component == 0 ? 0 : 15 + component;
        const float limit = component == 0
            ? options.ppisp_exposure_limit
            : options.ppisp_color_limit;
        float mean = 0.F;
        for (int view = 0; view < 4; ++view) {
            const float value = parameters[view * state.num_params + parameter];
            require(
                std::abs(value) <= limit + 1e-5F,
                "PPISP residual escaped its configured bound");
            mean += value;
        }
        require(
            std::abs(mean / 4.F) < 1e-5F,
            "PPISP identity projection did not remove the shared colour gauge");
    }
}

void test_adam_rejects_non_finite_gradients() {
    using namespace photara::splat;
    auto parameter = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 2.F, 3.F}, {3}, photara_tensor::Device::CUDA);
    const auto gradient = photara_tensor::Tensor::from_vector(
        std::vector<float>{
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            -std::numeric_limits<float>::infinity()},
        {3}, photara_tensor::Device::CUDA);
    auto state = detail::make_adam_state(parameter);
    detail::adam_step(
        parameter, gradient, state, 1e-3F, 1, TrainingOptions{});
    require_finite(parameter, "Adam accepted a non-finite gradient");
    require_finite(state.first, "Adam first moment became non-finite");
    require_finite(state.second, "Adam second moment became non-finite");
    const auto values = parameter.to_vector();
    require(
        values == std::vector<float>({1.F, 2.F, 3.F}),
        "Adam changed parameters for rejected gradients");
}

void test_fused_adam_parity() {
    using namespace photara::splat;
    auto parameter = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, -2.F}, {2}, photara_tensor::Device::CUDA);
    const auto gradient = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.25F, -0.5F}, {2}, photara_tensor::Device::CUDA);
    auto state = detail::make_adam_state(parameter);
    TrainingOptions options;
    options.adam_epsilon = 1e-15F;
    detail::adam_step(parameter, gradient, state, 1e-3F, 1, options);
    const auto values = parameter.to_vector();
    const auto first = state.first.to_vector();
    const auto second = state.second.to_vector();
    require(
        std::abs(values[0] - 0.999F) < 1e-6F &&
            std::abs(values[1] + 1.999F) < 1e-6F &&
            std::abs(first[0] - 0.025F) < 1e-7F &&
            std::abs(first[1] + 0.05F) < 1e-7F &&
            std::abs(second[0] - 0.0000625F) < 1e-8F &&
            std::abs(second[1] - 0.00025F) < 1e-8F,
        "CUDA Adam differs from FasterGS FusedAdam on its first step");
}

void test_structure_adam_parity() {
    using namespace photara::splat;
    constexpr std::size_t rows = 257; // Full CTA plus a partial final CTA.
    const auto tensor = [](std::size_t stride, bool gradients) {
        std::vector<float> values(rows * stride);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = float(int(i % 17) - 8) * (gradients ? 0.03F : 2.F);
        values[0] = std::numeric_limits<float>::quiet_NaN();
        values.back() = std::numeric_limits<float>::infinity();
        return photara_tensor::Tensor::from_vector(values, {rows, stride}, photara_tensor::Device::CUDA);
    };
    GaussianModel model[2];
    std::array<detail::AdamState, 4> states[2];
    for (int k = 0; k < 2; ++k) {
        model[k].means = tensor(3, false);
        model[k].log_scales = tensor(3, false);
        model[k].quaternions = tensor(4, false);
        model[k].opacity_logits = tensor(1, false);
        states[k] = {detail::make_adam_state(model[k].means),
            detail::make_adam_state(model[k].log_scales),
            detail::make_adam_state(model[k].quaternions),
            detail::make_adam_state(model[k].opacity_logits)};
    }
    ModelGradients g;
    g.means = tensor(3, true); g.log_scales = tensor(3, true);
    g.quaternions = tensor(4, true); g.opacity_logits = tensor(1, true);
    TrainingOptions options;
    for (unsigned step = 1; step <= 3; ++step) {
        detail::adam_step(model[0].means, g.means, states[0][0], 0.01F, step, options);
        detail::adam_step(model[0].log_scales, g.log_scales, states[0][1], options.scales_lr, step, options, 0, 0.F, -8.F, 2.F);
        detail::adam_step(model[0].quaternions, g.quaternions, states[0][2], options.quaternions_lr, step, options);
        detail::adam_step(model[0].opacity_logits, g.opacity_logits, states[0][3], options.opacities_lr, step, options, 0, 0.F, -12.F, 12.F);
        detail::adam_step_structure(model[1], g, states[1][0], states[1][1], states[1][2], states[1][3], 0.01F, step, options, -8.F, 2.F);
    }
    const auto equal = [](const photara_tensor::Tensor& a, const photara_tensor::Tensor& b) {
        const auto av = a.to_vector(), bv = b.to_vector();
        for (std::size_t i = 0; i < av.size(); ++i)
            require(std::isfinite(av[i]) && std::isfinite(bv[i]) && std::abs(av[i] - bv[i]) < 1e-6F,
                "Fused structure Adam changed parameters or moments");
    };
    equal(model[0].means, model[1].means);
    equal(model[0].log_scales, model[1].log_scales);
    equal(model[0].quaternions, model[1].quaternions);
    equal(model[0].opacity_logits, model[1].opacity_logits);
    for (int k = 0; k < 4; ++k) {
        equal(states[0][k].first, states[1][k].first);
        equal(states[0][k].second, states[1][k].second);
    }
}

void test_adam_warp_rows_and_reset() {
    using namespace photara::splat;
    constexpr std::size_t rows = 9, stride = 48;
    auto p = photara_tensor::Tensor::zeros({rows, 16, 3}, photara_tensor::Device::CUDA);
    std::vector<float> values(rows * stride);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = float(i % 13 + 1) * 0.01F;
    auto g = photara_tensor::Tensor::from_vector(values, {rows, 16, 3}, photara_tensor::Device::CUDA);
    auto state = detail::make_adam_state(p);
    TrainingOptions options;
    std::vector<float> expected(rows * stride, 0.F);
    unsigned step = 0;
    for (std::size_t active : {3U, 12U, 27U, 48U}) {
        ++step;
        const auto before = p.to_vector();
        detail::adam_step_active_prefix(p, g, state, 0.001F, step, options, stride, active, 0.0001F);
        const auto actual = state.second.to_vector();
        const auto after = p.to_vector();
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t c = 0; c < active; ++c) {
                const auto index = row * stride + c;
                expected[index] = options.beta2 * expected[index] +
                    (1.F - options.beta2) * values[index] * values[index];
                require(std::abs(actual[index] - expected[index]) < 1e-8F,
                    "active-prefix Adam mixed rows or SH bands");
            }
            for (std::size_t c = active; c < stride; ++c)
                require(before[row * stride + c] == after[row * stride + c], "Warp Adam updated inactive SH bands");
        }
    }
    auto dense = detail::make_adam_state(g);
    detail::adam_step(g, g, dense, 0.001F, 1, options);
    const auto dense_before = dense.first.to_vector();
    const auto first_before = state.first.to_vector();
    const auto second_before = state.second.to_vector();
    auto indices = photara_tensor::Tensor::from_vector(std::vector<int>{1, 8}, {2}, photara_tensor::Device::CUDA);
    detail::zero_adam_rows(indices, {&state, &dense, nullptr, nullptr, nullptr, nullptr});
    const auto first_after = state.first.to_vector();
    const auto second_after = state.second.to_vector();
    const auto dense_after = dense.first.to_vector();
    for (std::size_t row = 0; row < rows; ++row) {
        const bool reset = row == 1 || row == 8;
        for (std::size_t c = 0; c < stride; ++c) {
            const auto i = row * stride + c;
            require(first_after[i] == (reset ? 0.F : first_before[i]) &&
                    second_after[i] == (reset ? 0.F : second_before[i]) &&
                    dense_after[i] == (reset ? 0.F : dense_before[i]),
                "Parent reset changed wrong dense moment row");
        }
    }
}

void test_active_sh_prefix_adam() {
    using namespace photara::splat;
    std::vector<float> initial(24);
    std::iota(initial.begin(), initial.end(), 1.F);
    auto parameter = photara_tensor::Tensor::from_vector(
        initial, {2, 4, 3}, photara_tensor::Device::CUDA);
    const auto gradient = photara_tensor::Tensor::from_vector(
        std::vector<float>(24, 0.25F), {2, 4, 3},
        photara_tensor::Device::CUDA);
    auto state = detail::make_adam_state(parameter);
    TrainingOptions options;
    options.adam_epsilon = 1e-15F;
    detail::adam_step_active_prefix(
        parameter, gradient, state, 1e-3F, 1, options, 12, 3, 1e-4F);

    const auto values = parameter.to_vector();
    const auto first = state.first.to_vector();
    const auto second = state.second.to_vector();
    for (std::size_t index = 0; index < values.size(); ++index) {
        const bool active = index < 3 || (index >= 12 && index < 15);
        if (active) {
            require(
                std::abs(values[index] - (initial[index] - 1e-3F)) < 1e-6F &&
                    std::abs(first[index] - 0.025F) < 1e-7F &&
                    std::abs(second[index] - 0.0000625F) < 1e-8F,
                "active-prefix Adam did not update an active SH coefficient");
        } else {
            require(
                values[index] == initial[index] && first[index] == 0.F &&
                    second[index] == 0.F,
                "active-prefix Adam touched an inactive SH coefficient");
        }
    }
}

void test_mask_loading() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_splat_mask_test";
    const auto masks = root / "masks";
    std::filesystem::create_directories(masks);
    io::RgbImage source{2, 2, std::vector<std::uint8_t>(12, 128)};
    io::RgbImage mask{2, 2, {
        255, 255, 255, 0, 0, 0,
        0, 0, 0, 255, 255, 255}};
    const auto image_path = root / "frame.png";
    io::save_rgb_png(source, image_path);
    io::save_rgb_png(mask, masks / "frame.png");
    const io::ImageSize image_size = io::load_image_size(image_path);
    require(
        image_size.width == 2 && image_size.height == 2,
        "Header-only image probing lost the source dimensions");
    require(
        !io::image_has_alpha(image_path),
        "Header-only alpha probing reported alpha on an RGB PNG");
    const auto alpha_path = root / "alpha.png";
    save_rgba_png_for_test(
        alpha_path, {255, 0, 0, 10, 0, 255, 0, 128,
                     0, 0, 255, 200, 255, 255, 255, 255},
        2, 2);
    const io::GrayImage alpha = io::load_alpha(alpha_path);
    require(
        io::image_has_alpha(alpha_path) &&
            alpha.width == 2 && alpha.height == 2 &&
            alpha.pixels == std::vector<std::uint8_t>({10, 128, 200, 255}),
        "Direct PNG alpha decode did not preserve the alpha channel");
    io::save_rgb_png(mask, masks / "metadata-only.png");
    mvs::MvsView metadata_only;
    metadata_only.path = root / "metadata-only.png";
    metadata_only.width = metadata_only.src_width = 2;
    metadata_only.height = metadata_only.src_height = 2;
    metadata_only.fx = metadata_only.fy =
        metadata_only.src_fx = metadata_only.src_fy = 1.F;
    metadata_only.cx = metadata_only.cy =
        metadata_only.src_cx = metadata_only.src_cy = 0.5F;
    splat::TrainingOptions metadata_options;
    metadata_options.use_mask = true;
    metadata_options.mask_dir = masks;
    metadata_options.training_prefetch_views = 0;
    const std::vector<mvs::MvsView> metadata_sources{metadata_only};
    splat::training_data::TrainingDataLoader metadata_cache(
        metadata_sources, metadata_options);
    require(
        metadata_cache.has_mask(0),
        "Mask validation decoded the source image instead of probing metadata");
    mvs::MvsView view;
    view.path = image_path;
    view.width = view.src_width = 2;
    view.height = view.src_height = 2;
    view.fx = view.fy = view.src_fx = view.src_fy = 1.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 0.5F;
    view.foreground_mask = {255, 255, 255, 0};
    splat::TrainingOptions options;
    options.use_mask = true;
    options.mask_dir = masks;
    const splat::TrainingView training =
        splat::make_training_view(view, options);
    require(training.has_mask, "GGGS did not load the matching mask file");
    require(
        training.mask.to_vector() == std::vector<float>({1.F, 0.F, 0.F, 0.F}),
        "GGGS did not intersect the input and coarse-mesh masks");
    view.foreground_mask = {1, 1, 1, 0};
    const splat::TrainingView binary_training =
        splat::make_training_view(view, options);
    require(
        binary_training.mask.to_vector() ==
            std::vector<float>({1.F, 0.F, 0.F, 0.F}),
        "GGGS interpreted a binary MVS mask as 8-bit fractional coverage");
    io::RgbImage soft_mask{2, 2, {
        128, 128, 128, 0, 0, 0,
        0, 0, 0, 255, 255, 255}};
    io::save_rgb_png(soft_mask, masks / "frame.png");
    view.foreground_mask.clear();
    const splat::TrainingView soft_training =
        splat::make_training_view(view, options);
    const auto soft_values = soft_training.mask.to_vector();
    require(
        soft_values.size() == 4 &&
            std::abs(soft_values[0] - 128.F / 255.F) < 1e-6F &&
            soft_values[1] == 0.F && soft_values[2] == 0.F &&
            soft_values[3] == 1.F,
        "GGGS discarded grayscale coverage from an photara_drender mesh mask");
    source = io::RgbImage{5, 5, std::vector<std::uint8_t>(75, 128)};
    for (int c = 0; c < 3; ++c) source.pixels[3 * 12 + c] = 0;
    io::save_rgb_png(source, image_path);
    view.width = view.src_width = view.height = view.src_height = 5;
    view.fx = view.fy = view.src_fx = view.src_fy = 2.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 2.F;
    view.k1 = 0.5F;
    options.use_mask = false;
    options.ignore_undistortion_border = true;
    options.training_prefetch_views = 0;
    const auto valid_training = splat::make_training_view(view, options);
    const auto validity = valid_training.mask.to_vector();
    require(valid_training.mask_is_validity && validity.front() == 0.F &&
                validity[12] == 1.F && valid_training.rgb.to_vector()[12] == 0.F,
            "Undistortion validity must reject absent rays, not genuine black pixels");
    const std::vector<mvs::MvsView> validity_views{view};
    splat::training_data::TrainingDataLoader validity_cache(validity_views, options);
    const auto cached_validity = validity_cache.get(0);
    require(cached_validity.mask_is_validity &&
                cached_validity.mask.to_vector() == validity && !validity_cache.has_mask(0),
            "Validity metadata must survive the cache without impersonating an object mask");
    std::filesystem::remove_all(root);
}

void test_jpeg_dct_scaled_training_view() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_splat_jpeg_dct_test";
    std::filesystem::create_directories(root);
    constexpr std::uint8_t red = 34;
    constexpr std::uint8_t green = 119;
    constexpr std::uint8_t blue = 204;
    io::RgbImage source;
    source.width = 64;
    source.height = 32;
    source.pixels.reserve(64 * 32 * 3);
    for (std::size_t pixel = 0; pixel < 64 * 32; ++pixel)
        source.pixels.insert(
            source.pixels.end(), {red, green, blue});
    const auto path = root / "frame.jpg";
    save_rgb_jpeg_for_test(source, path);

    const auto eighth = io::load_rgb_with_minimum_size(path, 16, 8);
    const auto quarter = io::load_rgb_with_minimum_size(path, 32, 16);
    const auto full = io::load_rgb_with_minimum_size(path, 64, 32);
    const io::GrayImage direct_gray = io::load_gray(path);
    require(
        eighth.width == 16 && eighth.height == 8 &&
            quarter.width == 32 && quarter.height == 16 &&
            full.width == 64 && full.height == 32 &&
            direct_gray.width == 64 && direct_gray.height == 32 &&
            direct_gray.pixels.size() == 64 * 32,
        "JPEG DCT scale selection did not cover the requested dimensions");

    mvs::MvsView view;
    view.path = path;
    view.width = view.src_width = 64;
    view.height = view.src_height = 32;
    view.source_model = CameraModel::pinhole;
    view.fx = view.fy = view.src_fx = view.src_fy = 64.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 31.5F;
    splat::TrainingOptions options;
    options.max_image_dimension = 16;
    const splat::TrainingView training =
        splat::make_training_view(view, options);
    const auto rgb = training.rgb.to_vector();
    bool colors_match = true;
    constexpr std::array<float, 3> expected{
        red / 255.F, green / 255.F, blue / 255.F};
    const std::size_t plane_size = rgb.size() / 3;
    for (std::size_t channel = 0; channel < 3; ++channel)
        for (std::size_t index = 0; index < plane_size; ++index)
            colors_match = colors_match &&
                std::abs(
                    rgb[channel * plane_size + index] -
                    expected[channel]) <= 2.F / 255.F;
    require(
        training.camera.width == 16 && training.camera.height == 8 &&
            rgb.size() == 3 * 16 * 8 &&
            colors_match,
        "DCT-scaled JPEG training view changed source supervision");
    std::filesystem::remove_all(root);
}

void test_training_device_cache(
    const photara::splat::TrainingBackend backend = photara::splat::TrainingBackend::cuda) {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
        (backend == splat::TrainingBackend::cuda ? "photara_training_device_cache_test_cuda"
                                                : "photara_training_device_cache_test_vulkan");
    std::filesystem::create_directories(root);
    std::vector<mvs::MvsView> views(4);
    for (std::size_t i = 0; i < views.size(); ++i) {
        auto& view = views[i];
        view.path = root / (std::to_string(i) + ".png");
        io::save_rgb_png(
            io::RgbImage{16, 16, std::vector<std::uint8_t>(
                16 * 16 * 3, static_cast<std::uint8_t>(40 + 50 * i))},
            view.path);
        view.width = view.src_width = view.height = view.src_height = 16;
        view.fx = view.fy = view.src_fx = view.src_fy = 12.F;
        view.cx = view.cy = view.src_cx = view.src_cy = 7.5F;
        view.foreground_mask.assign(256, 255);
        view.foreground_mask[0] = 0;
        view.depth_map.depth.assign(256, 2.F + static_cast<float>(i));
        view.depth_map.normal.assign(256, mvs::Vec3f(0.F, 0.F, 1.F));
    }
    splat::TrainingOptions options;
    options.backend = backend;
    options.use_mask = options.use_mvs_depth = options.use_mvs_normals = true;
    options.multi_view_ncc_weight = 0.6F;
    options.training_prefetch_views = 0;
    options.training_view_cache_bytes = 0;
    options.adaptive_training_cache = false;
    // Exactly one RGBA8 + depth + normal frame; the next view must evict it.
    options.training_device_cache_bytes = 256 * (4 + 4 + 12);
    splat::training_data::TrainingDataLoader cache(views, options);
    const auto reference = splat::make_training_view(views[0], options);
    const auto first = cache.get(0);
    const auto hit = cache.get(0);
    const auto compare = [](const splat::TrainingView& a,
                            const splat::TrainingView& b,
                            const char* stage) {
        const auto same = [stage](const photara_tensor::Tensor& x, const photara_tensor::Tensor& y,
                                  const char* channel) {
            if (x.to_vector() != y.to_vector())
                throw std::runtime_error(std::string(stage) + ": " + channel);
        };
        same(a.rgb, b.rgb, "rgb"); same(a.gray, b.gray, "gray");
        same(a.mask, b.mask, "mask"); same(a.depth, b.depth, "depth");
        same(a.normal, b.normal, "normal");
        require(a.has_mask == b.has_mask, stage);
    };
    compare(reference, first, "first changed supervision");
    compare(reference, hit, "device hit changed supervision");
    require(cache.stats().device_hits == 1 &&
            cache.stats().uploaded_bytes == options.training_device_cache_bytes,
            "Training cache hit uploaded the frame again");

    // With two resident entries, LRU would evict view 2 after seeding 2 and 3.
    // The published epoch plan knows that 2 is needed before 3 and retains it.
    options.training_device_cache_bytes = 2 * 256 * (4 + 4 + 12);
    splat::training_data::TrainingDataLoader planned(views, options);
    const std::vector<std::size_t> epoch_plan{0, 1, 2, 3};
    (void)planned.get(2);
    (void)planned.get(3);
    planned.set_epoch_plan(&epoch_plan, 0);
    (void)planned.get(0);
    planned.set_epoch_plan(&epoch_plan, 1);
    (void)planned.get(1);
    planned.set_epoch_plan(&epoch_plan, 2);
    compare(planned.get(2), splat::make_training_view(views[2], options),
            "Next-use cache eviction changed supervision");
    require(planned.stats().device_hits == 1,
            "Next-use cache eviction discarded the nearer planned view");
    const auto neighbour = cache.get(1);
    compare(first, reference,
            "first changed after LRU eviction");  // Tensors must survive eviction.
    compare(neighbour, splat::make_training_view(views[1], options),
            "neighbour changed supervision");
    compare(cache.get(0), reference, "reload changed supervision");
    require(cache.stats().device_hits == 1 &&
            cache.stats().device_resident_bytes <= options.training_device_cache_bytes,
            "Training device LRU did not enforce its budget");
    cache.set_resolution_scale(0.5F);
    require(cache.stats().device_resident_bytes == 0,
            "Resolution transition retained stale CUDA views");
    const auto resized = cache.get(0);
    require(resized.camera.width == 8 && resized.camera.height == 8 &&
            resized.rgb.numel() == 3 * 8 * 8 &&
            cache.stats().device_hits == 1,
            "Resolution transition reused old-size CUDA supervision");
    options.adaptive_training_cache = true;
    options.training_device_cache_bytes = 1;
    splat::training_data::TrainingDataLoader adaptive(views, options);
    require(adaptive.stats().device_budget_bytes == 1,
            "Adaptive CUDA cache exceeded the explicit upper bound");
    const auto adaptive_first = adaptive.get(0);
    const auto adaptive_hit = adaptive.get(0);
    const auto adaptive_second = adaptive.get(1);
    require(adaptive_first.rgb.numel() == 3 * 16 * 16 &&
                    adaptive_hit.rgb.numel() == 3 * 16 * 16 &&
                    adaptive_second.rgb.numel() == 3 * 16 * 16 &&
                    adaptive.stats().device_hits == 0,
            "Adaptive CUDA cache retained an oversized view");
    for (const std::size_t budget : {std::size_t{0}, std::size_t{1}}) {
        options.adaptive_training_cache = false;
        options.training_prefetch_views = 1;
        options.training_view_cache_bytes = 64 * 1024;
        options.training_device_cache_bytes = budget;
        splat::training_data::TrainingDataLoader uncached(views, options);
        compare(uncached.get(0), reference,
                "uncached first changed supervision");
        compare(uncached.get(0), reference,
                "uncached second changed supervision");
        require(uncached.stats().device_hits == 0 &&
                uncached.stats().device_resident_bytes == 0,
                "Disabled/undersized CUDA cache retained an oversized view");
        uncached.prefetch(0);
        compare(uncached.get(0), reference, "uncached prefetch changed supervision");
        require(uncached.stats().device_resident_bytes == 0,
                "Undersized CUDA cache retained packed views");
    }

    options.adaptive_training_cache = false;
    options.training_prefetch_views = 1;
    options.training_view_cache_bytes = 64 * 1024;
    // Exactly one packed frame fits, so the neighbour request must evict it and
    // the repeat must be served from the host cache and re-uploaded.
    options.training_device_cache_bytes = 256 * (4 + 4 + 12);
    // The copy-stream pipeline is opt-in (see TrainingOptions), so the test
    // enables it explicitly.
    options.training_async_upload = true;
    splat::training_data::TrainingDataLoader asynchronous(views, options);
    asynchronous.prefetch(0);
    const auto async_first = asynchronous.get(0);
    const auto async_neighbour = asynchronous.get(1);
    asynchronous.prefetch(0);
    const auto async_prefetched = asynchronous.get(0);
    compare(async_first, reference,
            "asynchronous first changed supervision");
    compare(async_prefetched, reference,
            "asynchronous prefetch changed supervision");
    compare(async_neighbour, splat::make_training_view(views[1], options),
            "asynchronous neighbour changed supervision");
    require(asynchronous.stats().device_hits == 0 &&
                    asynchronous.stats().async_upload_hits == 1 &&
                    asynchronous.stats().async_upload_issued == 1 &&
                    asynchronous.stats().async_upload_failures == 0 &&
                    asynchronous.stats().device_resident_bytes <=
                        options.training_device_cache_bytes,
            "Asynchronous upload did not safely populate the single-frame cache");
    require(asynchronous.stats().uploaded_bytes ==
                3 * options.training_device_cache_bytes,
            "Host prefetch did not re-upload the evicted view");
    const auto before_scale_memory = asynchronous.stats();
    require(backend != splat::TrainingBackend::cuda || (before_scale_memory.device_ring_bytes > 0 &&
            before_scale_memory.device_logical_peak_bytes >= before_scale_memory.device_ring_bytes &&
            before_scale_memory.pinned_host_bytes > 0),
            "Loader memory accounting omitted upload staging");
    asynchronous.set_resolution_scale(0.5F);
    const auto after_scale_memory = asynchronous.stats();
    require(after_scale_memory.device_tensor_live_bytes >=
                async_first.rgb.bytes() + async_neighbour.rgb.bytes() + async_prefetched.rgb.bytes(),
            "Loader memory accounting lost outputs retained across a scale transition");
    require(after_scale_memory.device_ring_bytes == before_scale_memory.device_ring_bytes,
            "Scale transition unexpectedly changed retained upload-ring accounting");
    require(asynchronous.stats().device_resident_bytes == 0,
            "Resolution transition retained packed CUDA views");

    // Adaptive device budget: the configured value is the floor, the loader
    // grows into a ceiling derived from the dataset and the idle VRAM once the
    // observed hit rate falls short, and a growth step is only kept while the
    // measured iteration time improves. A toy dataset cannot show a real
    // speed-up, so this checks the budget movement and the supervision; the
    // following complete window performs the keep/rollback decision.
    options.adaptive_training_cache = true;
    options.training_prefetch_views = 1;
    options.training_view_cache_bytes = 64 * 1024;
    options.training_device_cache_bytes = 256 * (4 + 4 + 12);
    options.training_device_cache_max_bytes = 4 * 256 * (4 + 4 + 12);
    splat::training_data::TrainingDataLoader tuner(views, options);
    require(tuner.stats().device_budget_bytes ==
                options.training_device_cache_bytes,
            "Adaptive device cache did not start at the configured floor");
    require(tuner.stats().device_budget_ceiling_bytes >
                options.training_device_cache_bytes,
            "Adaptive device cache derived no ceiling");
    for (std::size_t step = 0; step < 520; ++step) {
        const auto loaded = tuner.get(step % views.size());
        require(loaded.rgb.numel() == 3 * 16 * 16,
                "Adaptive budget changed supervision");
    }
    require(tuner.stats().device_budget_growths >= 1,
            "Adaptive device cache never grew below its hit-rate target");
    require(tuner.stats().device_budget_bytes >
                options.training_device_cache_bytes,
            "Adaptive device cache did not raise its budget");
    require(tuner.stats().device_budget_bytes <=
                tuner.stats().device_budget_ceiling_bytes,
            "Adaptive device cache exceeded its ceiling");
    compare(tuner.get(0), reference,
            "Adaptive device cache changed supervision");

    // Both backends apply the same automatic host budget and drain lookahead
    // entries at a resolution transition, including uploads never consumed.
    options.training_view_cache_bytes = 1024;
    options.training_device_cache_bytes = 2 * 256 * (4 + 4 + 12);
    splat::training_data::TrainingDataLoader transition(views, options);
    require(transition.stats().host_budget_bytes >= transition.stats().dataset_packed_bytes,
            "Automatic host budget did not cover the small dataset");
    (void)transition.get(0);
    (void)transition.get(1);
    (void)transition.get(2);
    transition.prefetch(0);
    require(transition.stats().async_upload_pending > 0,
            "Upcoming view was not uploaded before get");
    transition.set_resolution_scale(0.5F);
    require(transition.stats().async_upload_pending == 0 &&
            transition.stats().async_upload_pending_bytes == 0,
            "Resolution transition retained upcoming packed uploads");
    require(transition.get(0).rgb.numel() == 3 * 8 * 8,
            "Upcoming upload survived the resolution transition");

    std::filesystem::remove_all(root);
}

// Independent scalar interpolation/rounding oracle for the optimized CPU
// image path. Noninteger resize ratios exercise RGB rounding and border pixels.
void test_training_image_sampling_reference() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() / "photara_sampling_reference";
    std::filesystem::create_directories(root);
    io::RgbImage source{323, 259, std::vector<std::uint8_t>(323 * 259 * 3)};
    std::uint32_t random = 0x12345678U;
    for (auto& byte : source.pixels) {
        random ^= random << 13; random ^= random >> 17; random ^= random << 5;
        byte = static_cast<std::uint8_t>(random);
    }
    const auto path = root / "source.png";
    io::save_rgb_png(source, path);
    for (int projection = 0; projection < 3; ++projection) {
        for (const auto size : {std::pair{257U, 193U}, std::pair{646U, 518U}}) {
            mvs::MvsView view;
            view.path = path;
            if (projection != 0) {
                view.source_model = projection == 2 ? CameraModel::opencv_fisheye : CameraModel::pinhole;
                view.k1 = -0.04F; view.k2 = 0.003F; view.p1 = 0.001F; view.p2 = -0.002F;
            }
            view.src_width = source.width; view.src_height = source.height;
            view.width = size.first; view.height = size.second;
            view.fx = view.fy = view.src_fx = view.src_fy = 200.F;
            view.cx = view.src_cx = 161.F; view.cy = view.src_cy = 129.F;
            splat::TrainingOptions options;
            options.use_source_resolution = false; options.use_mask = false;
            options.undistort_to_pinhole = true;
            options.max_image_dimension = 0;
            const auto image = splat::training_data::load_training_image(view, options);
            const auto width = image.rgb.width, height = image.rgb.height;
            const float scale_x = static_cast<float>(width) / source.width;
            const float scale_y = static_cast<float>(height) / source.height;
            for (std::uint32_t y = 0; y < height; ++y) {
                for (std::uint32_t x = 0; x < width; ++x) {
                    float sx = (static_cast<float>(x) + .5F) / scale_x - .5F;
                    float sy = (static_cast<float>(y) + .5F) / scale_y - .5F;
                    if (projection != 0) {
                        const auto& camera = image.camera;
                        const double xn = (static_cast<double>(x) - camera.cx) / camera.fx;
                        const double yn = (static_cast<double>(y) - camera.cy) / camera.fy;
                        const auto projected = project_camera_plane(
                            view.source_model, xn, yn, view.k1, view.k2, view.p1, view.p2);
                        sx = static_cast<float>(view.src_fx * projected.x + view.src_cx);
                        sy = static_cast<float>(view.src_fy * projected.y + view.src_cy);
                    }
                    const bool outside = sx < 0 || sy < 0 || sx > source.width - 1 || sy > source.height - 1;
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        std::uint8_t expected = 0;
                        if (!outside) {
                            const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
                            const int x1 = std::min(x0 + 1, static_cast<int>(source.width) - 1);
                            const int y1 = std::min(y0 + 1, static_cast<int>(source.height) - 1);
                            const float tx = sx - x0, ty = sy - y0;
                            const auto at = [&](int px, int py) {
                                return static_cast<float>(source.pixels[(py * source.width + px) * 3 + channel]);
                            };
                            const float value = at(x0, y0) * ((1.F-tx)*(1.F-ty)) +
                                at(x1, y0) * (tx*(1.F-ty)) + at(x0, y1) * ((1.F-tx)*ty) +
                                at(x1, y1) * (tx*ty);
                            expected = static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.F, 255.F)));
                        }
                        require(image.rgb.pixels[(static_cast<std::size_t>(y)*width+x)*3+channel] == expected,
                                "Optimized image sampling changed scalar reference bytes");
                    }
                }
            }
        }
    }
    std::filesystem::remove_all(root);
}

void test_compressed_training_cache(
    const photara::splat::TrainingBackend backend = photara::splat::TrainingBackend::cuda) {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
        (backend == splat::TrainingBackend::cuda ?
            "photara_compressed_training_cache_test_cuda" :
            "photara_compressed_training_cache_test_vulkan");
    std::filesystem::create_directories(root);
    constexpr std::size_t pixels = 256 * 256;
    std::vector<mvs::MvsView> views(6);
    for (std::size_t i = 0; i < views.size(); ++i) {
        auto& view = views[i];
        view.path = root / (std::to_string(i) + ".png");
        io::RgbImage image{256, 256, std::vector<std::uint8_t>(pixels * 3)};
        for (std::size_t p = 0; p < pixels; ++p)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * p + c] = static_cast<std::uint8_t>(p + 17 * i + 31 * c);
        io::save_rgb_png(image, view.path);
        view.width = view.src_width = view.height = view.src_height = 256;
        view.fx = view.fy = view.src_fx = view.src_fy = 200.F;
        view.cx = view.cy = view.src_cx = view.src_cy = 127.5F;
        view.k1 = -0.04F;
        view.k2 = 0.003F;
        view.p1 = 0.001F;
        view.p2 = -0.002F;
        view.foreground_mask.resize(pixels);
        view.depth_map.depth.resize(pixels);
        view.depth_map.normal.resize(pixels);
        for (std::size_t p = 0; p < pixels; ++p) {
            view.foreground_mask[p] = static_cast<std::uint8_t>(p % 256);
            view.depth_map.depth[p] = 1.F + static_cast<float>(p % 97) / 128.F;
            view.depth_map.normal[p] = mvs::Vec3f(0.F, -0.F, 1.F);
        }
    }
    splat::TrainingOptions options;
    options.backend = backend;
    options.use_mask = options.use_mvs_depth = options.use_mvs_normals = true;
    options.multi_view_ncc_weight = 0.6F;
    options.adaptive_training_cache = false;
    options.training_device_cache_bytes = 0;
    options.training_view_cache_bytes = 3 * 1024 * 1024;
    options.training_prefetch_views = 1;
    const auto expected = splat::make_training_view(views[0], options);
    const auto compare = [&](const splat::TrainingView& actual) {
        const auto same_bits = [](const photara_tensor::Tensor& a, const photara_tensor::Tensor& b) {
            const auto av = a.to_vector(), bv = b.to_vector();
            return av.size() == bv.size() &&
                std::equal(av.begin(), av.end(), bv.begin(), [](float x, float y) {
                    return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
                });
        };
        require(same_bits(actual.rgb, expected.rgb) &&
                same_bits(actual.gray, expected.gray) &&
                same_bits(actual.mask, expected.mask) &&
                same_bits(actual.depth, expected.depth) &&
                same_bits(actual.normal, expected.normal) &&
                actual.has_mask == expected.has_mask &&
                actual.mask_is_validity == expected.mask_is_validity,
                "Compressed cache changed RGB/mask/gray/depth/normal supervision");
    };
    splat::training_data::TrainingDataLoader cache(views, options);
    for (std::size_t i = 0; i < views.size(); ++i) {
        const auto camera = cache.get_camera(i);
        const auto loaded = cache.get(i);
        require(camera.width == loaded.camera.width && camera.height == loaded.camera.height &&
                camera.fx == loaded.camera.fx && camera.fy == loaded.camera.fy &&
                camera.cx == loaded.camera.cx && camera.cy == loaded.camera.cy &&
                camera.world_to_camera == loaded.camera.world_to_camera &&
                camera.position == loaded.camera.position && camera.model == loaded.camera.model,
                "Camera-only request differs from the decoded training view");
        (void)loaded.rgb.to_vector();
    }
    require(cache.stats().host_compressed_bytes > 0 &&
            cache.stats().host_resident_bytes <= options.training_view_cache_bytes,
            "Compressed cache failed to share the host RAM budget");
    require(cache.stats().host_decodes == views.size() &&
            cache.stats().read_decode_ms > 0 && cache.stats().pack_ms > 0 &&
            cache.stats().compress_ms > 0,
            "Cold host stages were not recorded");
    // View 0 no longer fits in the decoded hot set. Removing its source makes
    // an accidental re-decode fail instead of silently passing the comparison.
    std::filesystem::rename(views[0].path, root / "saved.png");
    compare(cache.get(0));
    require(cache.stats().host_restores == 1 && cache.stats().decompress_ms > 0 &&
            cache.stats().host_decodes == views.size(),
            "Compressed restore was counted as image decode");
    require(cache.stats().host_compressed_hits == 1,
            "Cold hot-set miss did not restore the compressed supervision");
    (void)cache.get(1).rgb.to_vector();
    (void)cache.get(2).rgb.to_vector();
    (void)cache.get(3).rgb.to_vector();
    const auto hits_before_prefetch = cache.stats().host_compressed_hits;
    cache.prefetch(0);
    compare(cache.get(0));
    require(cache.stats().host_compressed_hits == hits_before_prefetch + 1 &&
            cache.stats().host_resident_bytes <= options.training_view_cache_bytes,
            "Background prefetch did not restore bounded compressed supervision");
    cache.set_resolution_scale(0.5F);
    require(cache.stats().host_resident_bytes == 0 &&
            cache.stats().host_compressed_bytes == 0,
            "Resolution transition retained compressed supervision");
    std::filesystem::rename(root / "saved.png", views[0].path);
    const auto resized = cache.get(0);
    require(resized.camera.width == 128 && resized.camera.height == 128,
            "Resolution transition restored a stale compressed view");

    // A cold prefetch delivers the decoded channels before its independent
    // compression job completes. A scale change must drain that job without
    // inserting an old-resolution entry into the new cache.
    {
        splat::training_data::TrainingDataLoader pipeline(views, options);
        pipeline.prefetch(0);
        compare(pipeline.get(0));
        pipeline.set_resolution_scale(0.5F);
        require(pipeline.stats().host_resident_bytes == 0 &&
                pipeline.stats().host_compressed_bytes == 0,
                "Deferred compression survived a resolution transition");
        const auto half = pipeline.get(0);
        require(half.camera.width == 128 && half.rgb.numel() == 3 * 128 * 128,
                "Deferred compression changed resized supervision");
    }

    // Incompressible supervision must fall back to the full decoded budget,
    // rather than repeatedly recompressing it in a tiny hot set.
    std::uint32_t random_state = 0x12345678;
    const auto random_byte = [&] {
        random_state ^= random_state << 13;
        random_state ^= random_state >> 17;
        random_state ^= random_state << 5;
        return static_cast<std::uint8_t>(random_state);
    };
    for (auto& view : views) {
        view.k1 = view.k2 = view.p1 = view.p2 = 0.F;
        io::RgbImage image{256, 256, std::vector<std::uint8_t>(pixels * 3)};
        for (auto& channel : image.pixels)
            channel = random_byte();
        for (auto& alpha : view.foreground_mask)
            alpha = random_byte();
        io::save_rgb_png(image, view.path);
    }
    options.use_mvs_depth = options.use_mvs_normals = false;
    options.training_view_cache_bytes = 1024 * 1024;
    splat::training_data::TrainingDataLoader noise_cache(views, options);
    const auto noise_first = noise_cache.get(0).rgb.to_vector();
    // Keep the intervening view alive while Vulkan's deferred upload/unpack
    // commands are submitted, as the training loop does for its target.
    const auto noise_second = noise_cache.get(1);
    (void)noise_second.rgb.to_vector();
    require(noise_cache.get(0).rgb.to_vector() == noise_first,
            "Incompressible supervision changed on decoded cache hit");
    require(noise_cache.stats().host_hits == 1,
            "Incompressible supervision did not reuse the full decoded cache");
    require(noise_cache.stats().host_compressed_bytes == 0,
            "Incompressible supervision was retained in the compressed tier");
    require(noise_cache.stats().host_resident_bytes <= options.training_view_cache_bytes,
            "Incompressible supervision exceeded the decoded RAM budget");

    options.training_view_cache_bytes = 16 * 1024 * 1024;
    splat::training_data::TrainingDataLoader fitting_cache(views, options);
    (void)fitting_cache.get(0).rgb.to_vector();
    (void)fitting_cache.get(1).rgb.to_vector();
    (void)fitting_cache.get(0).rgb.to_vector();
    require(fitting_cache.stats().host_hits == 1 &&
            fitting_cache.stats().host_compressed_bytes == 0,
            "Dataset that fits in RAM was needlessly compressed");
    std::filesystem::remove_all(root);
}

void test_splat_quantile_selection() {
    using namespace photara;
    for (const std::size_t count : {1U, 2U, 11U, 257U, 100003U}) {
        std::vector<float> xyz(count * 3);
        for (std::size_t i = 0; i < xyz.size(); ++i)
            xyz[i] = i % 37 == 0 ? 0.F
                : static_cast<float>((i * 73 + 19) % (count * 3)) -
                    static_cast<float>(count);
        // Include ties and independently missing coordinates, as the original
        // full-sort implementation filters non-finite values per axis.
        if (count > 2) xyz[4] = std::numeric_limits<float>::quiet_NaN();
        for (const float p : {0.F, 0.5F, 0.8F, 0.95F, 1.F}) {
            mvs::Vec3f low, high;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                std::vector<float> sorted;
                for (std::size_t i = 0; i < count; ++i)
                    if (std::isfinite(xyz[3 * i + axis]))
                        sorted.push_back(xyz[3 * i + axis]);
                std::sort(sorted.begin(), sorted.end());
                low[axis] = sorted[static_cast<std::size_t>(
                    (1.F - p) * 0.5F * static_cast<float>(sorted.size()))];
                high[axis] = sorted[std::min(sorted.size() - 1,
                    static_cast<std::size_t>(
                        (1.F + p) * 0.5F * static_cast<float>(sorted.size())))];
            }
            const auto actual = splat::densification::splat_scene_geometry(xyz, p);
            const auto device = splat::densification::splat_scene_geometry_device(
                photara_tensor::Tensor::from_vector(
                    xyz, {count, 3}, photara_tensor::Device::CUDA), p);
            require(actual.center == device.center && actual.scale == device.scale &&
                    actual.maximum_extent == device.maximum_extent,
                    "GPU ADC quantiles differ from finite CPU order statistics");
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (photara_tensor::vulkan::available()) {
                const auto vk = splat::densification::splat_scene_geometry_device(
                    photara_tensor::Tensor::from_vector(xyz, {count, 3}, photara_tensor::Device::Vulkan), p);
                require(actual.center == vk.center && actual.scale == vk.scale &&
                        actual.maximum_extent == vk.maximum_extent,
                        "Vulkan ADC quantiles differ from finite CPU order statistics");
            }
#endif
            const mvs::Vec3f half = 0.5F * (high - low);
            std::array<float, 3> extents{half.x(), half.y(), half.z()};
            std::sort(extents.begin(), extents.end());
            require(actual.center == 0.5F * (low + high) &&
                    actual.scale == 2.F * extents[1] &&
                    actual.maximum_extent == extents[2],
                    "ADC quantile selection differs from full-sort reference");
        }
    }
    for (const std::vector<float>& xyz : {
             std::vector<float>{},
             std::vector<float>{std::numeric_limits<float>::infinity(), 1.F, 2.F}}) {
        const auto actual = splat::densification::splat_scene_geometry_device(
            photara_tensor::Tensor::from_vector(
                xyz, {xyz.size() / 3, 3}, photara_tensor::Device::CUDA));
        require(actual.center.isZero() && actual.scale == 2.F &&
                actual.maximum_extent == 1.F,
                "GPU ADC quantiles lost the empty/non-finite fallback");
#ifdef PHOTARA_TENSOR_HAS_VULKAN
        if (photara_tensor::vulkan::available()) {
            const auto vk = splat::densification::splat_scene_geometry_device(
                photara_tensor::Tensor::from_vector(xyz, {xyz.size() / 3, 3}, photara_tensor::Device::Vulkan));
            require(vk.center.isZero() && vk.scale == 2.F && vk.maximum_extent == 1.F,
                    "Vulkan ADC quantiles lost the empty/non-finite fallback");
        }
#endif
    }
}

void test_source_resolution_and_knn_initialization() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_splat_source_resolution_test";
    std::filesystem::create_directories(root);
    io::RgbImage source;
    source.width = source.height = 4;
    source.pixels.resize(4 * 4 * 3);
    std::iota(source.pixels.begin(), source.pixels.end(), std::uint8_t{0});
    const auto image_path = root / "frame.png";
    io::save_rgb_png(source, image_path);
    const io::RgbImage loaded_source = io::load_rgb(image_path);

    mvs::MvsView view;
    view.path = image_path;
    view.width = view.height = 2;
    view.fx = view.fy = 2.F;
    view.cx = view.cy = 0.5F;
    view.src_width = view.src_height = 4;
    view.src_fx = view.src_fy = 4.F;
    view.src_cx = view.src_cy = 1.5F;
    view.k1 = 0.1F;
    view.foreground_mask = {255, 0, 0, 255};
    splat::TrainingOptions options;
    options.use_source_resolution = true;
    const auto training = splat::make_training_view(view, options);
    require(
        training.camera.width == 4 && training.camera.height == 4 &&
            std::abs(training.camera.fx - 4.F) < 1e-6F,
        "GGGS training did not restore source-resolution intrinsics");
    const auto projected_mask = training.mask.to_vector();
    require(
        training.has_mask && projected_mask.size() == 16 &&
            projected_mask[0] > 0.5F && projected_mask[15] > 0.5F &&
            projected_mask[3] < 0.1F && projected_mask[12] < 0.1F &&
            std::any_of(
                projected_mask.begin(), projected_mask.end(),
                [](const float coverage) {
                    return coverage > 0.F && coverage < 1.F;
                }),
        "GGGS did not softly reproject the coarse MVS mask to source resolution");
    const auto rgb = training.rgb.to_vector();
    const float xn = (2.F - view.src_cx) / view.src_fx;
    const float yn = (1.F - view.src_cy) / view.src_fy;
    const float radial = 1.F + view.k1 * (xn * xn + yn * yn);
    const float sx = view.src_fx * xn * radial + view.src_cx;
    const float sy = view.src_fy * yn * radial + view.src_cy;
    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = std::min(x0 + 1, 3);
    const int y1 = std::min(y0 + 1, 3);
    const float tx = sx - x0;
    const float ty = sy - y0;
    const auto red = [&](const int x, const int y) {
        return loaded_source.pixels[
                   (static_cast<std::size_t>(y) * 4 + x) * 3] /
               255.F;
    };
    const float expected_red =
        (red(x0, y0) * (1.F - tx) + red(x1, y0) * tx) * (1.F - ty) +
        (red(x0, y1) * (1.F - tx) + red(x1, y1) * tx) * ty;
    // Training targets are cached as packed RGBA8, matching Brush's
    // GPU-ready representation. Brown resampling therefore has one final
    // 8-bit quantization step after bilinear interpolation.
    if (std::abs(rgb[6] - expected_red) > 0.5F / 255.F + 1e-6F)
        throw std::runtime_error(
            "GGGS packed source-resolution Brown mapping differs: actual=" +
            std::to_string(rgb[6]) +
            " expected=" + std::to_string(expected_red));

    options.max_image_dimension = 2;
    const auto resized = splat::make_training_view(view, options);
    require(
        resized.camera.width == 2 && resized.camera.height == 2 &&
            std::abs(resized.camera.fx - 2.F) < 1e-6F &&
            resized.rgb.numel() == 12,
        "GGGS max image dimension did not resize the camera and target");

    mvs::MvsScene scene;
    for (const mvs::Vec3f& position : {
             mvs::Vec3f(0.F, 0.F, 0.F),
             mvs::Vec3f(1.F, 0.F, 0.F),
             mvs::Vec3f(0.F, 1.F, 0.F),
             mvs::Vec3f(0.F, 0.F, 1.F)}) {
        mvs::DensePoint point;
        point.position = position;
        point.color = mvs::Vec3f::Constant(0.5F);
        scene.dense_cloud.points.push_back(point);
    }
    options.densification_cap = 2;
    options.sh_degree = 0;
    options.initialize_scale_from_knn = true;
    options.constrain_scale_range = false;
    options.densification_strategy =
        splat::DensificationStrategy::dense_adaptive;
    const auto model = splat::initialize_from_dense_cloud(scene, options);
    require(
        model.size() == 4,
        "splat init subsampled the source cloud against densification_cap");
    const auto scales = model.log_scales.to_vector();
    const float expected_offset_scale = std::sqrt(5.F / 3.F);
    require(
        std::abs(std::exp(scales[0]) - 1.F) < 1e-5F &&
            std::abs(std::exp(scales[1]) - 1.F) < 1e-5F &&
            std::abs(std::exp(scales[2]) - 1.F) < 1e-5F &&
            std::abs(std::exp(scales[3]) - expected_offset_scale) < 1e-5F &&
            std::abs(std::exp(scales[6]) - expected_offset_scale) < 1e-5F &&
            std::abs(std::exp(scales[9]) - expected_offset_scale) < 1e-5F,
        "GGGS KNN initialization does not match three-neighbour RMS scale");
    options.densification_strategy =
        splat::DensificationStrategy::adc_plus;
    const auto splat_model =
        splat::initialize_from_dense_cloud(scene, options);
    const auto splat_scales = splat_model.log_scales.to_vector();
    const auto splat_rotations = splat_model.quaternions.to_vector();
    require(
        std::all_of(
            splat_scales.begin(), splat_scales.end(),
            [](const float log_scale) {
                return std::abs(std::exp(log_scale) - 0.1F) < 1e-5F;
            }) &&
            splat_rotations[0] == 1.F && splat_rotations[1] == 0.F &&
            splat_rotations[2] == 0.F && splat_rotations[3] == 0.F &&
            std::abs(splat_model.opacity_logits.to_vector()[0]) < 1e-6F,
        "ADC+ sparse initialization does not match brush");
    options.densification_strategy = splat::DensificationStrategy::densify_photara;
    for (const auto strategy : {splat::DensificationStrategy::adc_plus,
                                splat::DensificationStrategy::densify_photara}) {
        auto shared = options;
        shared.densification_strategy = strategy;
        shared.input_is_dense = false;
        shared.progressive_resolution = true;
        splat::apply_strategy_defaults(shared);
        require(shared.means_lr == 2e-5F && shared.opacities_lr == 0.012F &&
                    shared.initial_opacity == 0.5F &&
                    shared.densify_gradient_threshold == 0.0025F &&
                    shared.densify_select_fraction == 0.25F &&
                    shared.densify_screen_threshold == 0.5F &&
                    shared.progressive_resolution,
                "Both ADC presets must share Brush parameters and preserve progressive resolution");
        const auto initialized = splat::initialize_from_dense_cloud(scene, shared);
        for (const float logit : initialized.opacity_logits.to_vector())
            require(std::abs(logit) < 1e-6F,
                    "Both ADC presets must initialize opacity at 0.5");
    }
    for (const float initial_opacity : {0.1F, 0.25F}) {
        options.initial_opacity = initial_opacity;
        const auto densify_photara_model = splat::initialize_from_dense_cloud(scene, options);
        require(densify_photara_model.log_scales.to_vector() != splat_scales ||
                    densify_photara_model.quaternions.to_vector() != splat_rotations,
                "Densify Photara must keep the legacy KNN/random-quaternion initialization");
        for (const float logit : densify_photara_model.opacity_logits.to_vector())
            require(std::abs(1.F / (1.F + std::exp(-logit)) - initial_opacity) < 1e-6F,
                    "Densify Photara ignored the configured initial opacity");
    }
    options.densification_strategy =
        splat::DensificationStrategy::dense_adaptive;
    options.constrain_scale_range = true;
    options.minimum_scale_fraction = 1e-4F;
    options.maximum_scale_fraction = 0.1F;
    const auto clamped_model =
        splat::initialize_from_dense_cloud(scene, options);
    const auto clamped_scales = clamped_model.log_scales.to_vector();
    const float maximum_scale = std::sqrt(3.F) * 0.1F;
    require(
        std::all_of(
            clamped_scales.begin(), clamped_scales.end(),
            [maximum_scale](const float log_scale) {
                return std::exp(log_scale) <= maximum_scale + 1e-5F;
            }),
        "GGGS KNN initialization ignored the configured maximum scale");
    mvs::MvsView left_camera;
    left_camera.pose.C = sfm::Vec3(-1.0, 0.0, 0.0);
    mvs::MvsView right_camera;
    right_camera.pose.C = sfm::Vec3(1.0, 0.0, 0.0);
    scene.views = {left_camera, right_camera};
    options.input_is_dense = false;
    const auto sparse_model =
        splat::initialize_from_dense_cloud(scene, options);
    const auto sparse_scales = sparse_model.log_scales.to_vector();
    const float sparse_maximum_scale = 1.1F * 0.1F;
    const float observed_sparse_maximum = std::exp(
        *std::max_element(sparse_scales.begin(), sparse_scales.end()));
    require(
        std::all_of(
            sparse_scales.begin(), sparse_scales.end(),
            [sparse_maximum_scale](const float log_scale) {
                return std::exp(log_scale) <= sparse_maximum_scale + 1e-5F;
            }) &&
            std::abs(observed_sparse_maximum - sparse_maximum_scale) < 1e-5F,
        "Sparse GGGS scale bounds did not use the camera-based scene scale");
    std::filesystem::remove_all(root);
}

void test_colmap_text_loading() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_colmap_splat_test";
    const auto model = root / "sparse" / "0";
    const auto images = root / "images";
    std::filesystem::create_directories(model);
    std::filesystem::create_directories(images);
    io::save_rgb_png(
        io::RgbImage{4, 3, std::vector<std::uint8_t>(36, 127)},
        images / "frame.png");
    {
        std::ofstream stream(model / "cameras.txt");
        stream << "1 OPENCV 4 3 100 101 2 1.5 0.01 -0.02 0.001 -0.002\n";
    }
    {
        std::ofstream stream(model / "images.txt");
        stream << "7 1 0 0 0 1 2 3 1 frame.png\n";
        stream << "2 1 42\n";
    }
    {
        std::ofstream stream(model / "points3D.txt");
        stream << "42 0.1 0.2 4 10 20 30 0.5 7 0\n";
    }
    const auto loaded = splat::load_colmap_scene(root, images);
    require(!loaded.binary, "COLMAP text model was reported as binary");
    require(loaded.scene.views.size() == 1, "COLMAP camera pose was not loaded");
    require(
        loaded.scene.dense_cloud.points.size() == 1 &&
            loaded.scene.sparse_points.size() == 1,
        "COLMAP sparse point was not loaded");
    const auto& view = loaded.scene.views.front();
    require(
        std::abs(view.fx - 100.F) < 1e-6F &&
            std::abs(view.fy - 101.F) < 1e-6F &&
            std::abs(view.k1 - 0.01F) < 1e-6F,
        "COLMAP intrinsics were decoded incorrectly");
    require(
        (view.pose.C - Eigen::Vector3d(-1, -2, -3)).norm() < 1e-9,
        "COLMAP world-to-camera translation was decoded incorrectly");
    const auto& point = loaded.scene.dense_cloud.points.front();
    require(
        point.views == std::vector<mvs::Index>{0} &&
            (point.position - mvs::Vec3f(0.1F, 0.2F, 4.F)).norm() < 1e-6F,
        "COLMAP track mapping or sparse position is wrong");

    const auto images_2 = root / "images_2";
    std::filesystem::create_directories(images_2);
    io::save_rgb_png(
        io::RgbImage{2, 2, std::vector<std::uint8_t>(12, 127)},
        images_2 / "frame.png");
    const auto half_loaded = splat::load_colmap_scene(root, images_2);
    const auto& half_view = half_loaded.scene.views.front();
    require(
        half_view.width == 2 && half_view.height == 2 &&
            half_view.src_width == 2 && half_view.src_height == 2 &&
            std::abs(half_view.fx - 50.F) < 1e-5F &&
            std::abs(half_view.fy - 101.F * (2.F / 3.F)) < 1e-5F &&
            std::abs(half_view.cx - 0.75F) < 1e-5F &&
            std::abs(half_view.cy - (5.F / 6.F)) < 1e-5F,
        "COLMAP intrinsics did not follow the selected image resolution");

    {
        std::ofstream stream(model / "cameras.bin", std::ios::binary);
        write_binary<std::uint64_t>(stream, 1);
        write_binary<std::uint32_t>(stream, 1);
        write_binary<std::int32_t>(stream, 1);  // PINHOLE
        write_binary<std::uint64_t>(stream, 4);
        write_binary<std::uint64_t>(stream, 3);
        for (const double value : {100.0, 101.0, 2.0, 1.5})
            write_binary(stream, value);
    }
    {
        std::ofstream stream(model / "images.bin", std::ios::binary);
        write_binary<std::uint64_t>(stream, 1);
        write_binary<std::uint32_t>(stream, 7);
        for (const double value : {1.0, 0.0, 0.0, 0.0})
            write_binary(stream, value);
        for (const double value : {1.0, 2.0, 3.0})
            write_binary(stream, value);
        write_binary<std::uint32_t>(stream, 1);
        stream.write("frame.png", 10);
        write_binary<std::uint64_t>(stream, 0);
    }
    {
        std::ofstream stream(model / "points3D.bin", std::ios::binary);
        write_binary<std::uint64_t>(stream, 1);
        write_binary<std::uint64_t>(stream, 42);
        for (const double value : {0.1, 0.2, 4.0})
            write_binary(stream, value);
        for (const std::uint8_t value : {10, 20, 30})
            write_binary(stream, value);
        write_binary(stream, 0.5);
        write_binary<std::uint64_t>(stream, 1);
        write_binary<std::uint32_t>(stream, 7);
        write_binary<std::uint32_t>(stream, 0);
    }
    const auto binary_loaded = splat::load_colmap_scene(root, images);
    require(
        binary_loaded.binary && binary_loaded.scene.views.size() == 1 &&
            binary_loaded.scene.dense_cloud.points.size() == 1,
        "COLMAP binary model was not loaded");
    std::filesystem::remove_all(root);
}

void test_reality_capture_dataset_loading() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_reality_capture_splat_test";
    const auto images = root / "images";
    std::filesystem::create_directories(images);
    for (const char* name : {"left.png", "right.png"})
        io::save_rgb_png(
            io::RgbImage{8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 127)},
            images / name);
    const auto csv = root / "cameras.csv";
    {
        std::ofstream stream(csv);
        stream << "#name,x,y,alt,heading,pitch,roll,f,px,py,k1,k2,t1,t2\n";
        stream << "left.png,1,2,3,0,0,0,18,0,0,0.01,-0.02,0.001,-0.002\n";
        stream << "right.png,2,2,3,0,0,0,18,0,0,0,0,0,0\n";
    }
    splat::DatasetLoadRequest request;
    request.source = root;
    request.image_directory = images;
    request.random_initial_point_count = 16;
    const auto loaded = splat::load_splat_dataset(request);
    require(
        loaded.format == splat::DatasetFormat::reality_capture &&
            loaded.scene.views.size() == 2 &&
            loaded.generated_initial_points &&
            loaded.scene.dense_cloud.points.size() == 16,
        "RealityCapture dataset was not detected or initialized");
    const auto& view = loaded.scene.views.front();
    require(
        std::abs(view.fx - 4.F) < 1e-6F &&
            std::abs(view.cx - 4.F) < 1e-6F &&
            std::abs(view.k1 - 0.01F) < 1e-6F &&
            (view.pose.C - Eigen::Vector3d(1, 2, 3)).norm() < 1e-9,
        "RealityCapture intrinsics or pose conversion is incorrect");
    const Eigen::Vector3d forward_world =
        view.pose.R.transpose() * Eigen::Vector3d::UnitZ();
    require(
        (forward_world - Eigen::Vector3d(0, 0, -1)).norm() < 1e-9,
        "RealityCapture OpenGL-to-pinhole basis conversion is incorrect");
    std::filesystem::remove_all(root);
}

void test_sparse_init_keeps_photo_colors() {
    using namespace photara;
    mvs::MvsScene scene;
    mvs::SparsePoint sparse;
    sparse.position = mvs::Vec3f(0.F, 0.F, 1.F);
    sparse.color = mvs::Vec3f(0.8F, 0.1F, 0.25F);
    sparse.view_ids = {0, 1};
    scene.sparse_points.push_back(sparse);
    splat::initialize_scene_from_sparse_points(scene);
    require(
        scene.dense_cloud.points.size() == 1 &&
            (scene.dense_cloud.points[0].color - sparse.color).norm() < 1e-6F,
        "SfM sparse colours were not copied into the Gaussian seed cloud");
}

void test_openmvs_dataset_loading() {
    using namespace photara;
    const auto root = std::filesystem::temp_directory_path() /
                      "photara_openmvs_splat_test";
    std::filesystem::create_directories(root);
    const auto first_path = root / "first.png";
    const auto second_path = root / "second.png";
    io::save_rgb_png(
        io::RgbImage{8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 64)},
        first_path);
    io::save_rgb_png(
        io::RgbImage{8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 192)},
        second_path);

    sfm::Scene source;
    sfm::PinholeCamera camera;
    camera.id = 0;
    camera.width = 8;
    camera.height = 6;
    camera.fx = 7;
    camera.fy = 7.5;
    camera.cx = 4;
    camera.cy = 3;
    source.cameras.push_back(camera);
    for (std::uint32_t index = 0; index < 2; ++index) {
        sfm::Image image;
        image.id = index;
        image.camera_id = 0;
        image.path = index == 0 ? first_path : second_path;
        image.registered = true;
        image.pose.C = Eigen::Vector3d(index, 0, 0);
        image.features.keypoints.push_back({4.F, 3.F});
        source.images.push_back(std::move(image));
    }
    sfm::Track track;
    track.position = Eigen::Vector3d(0.5, 0, 4);
    track.observations = {{0, 0}, {1, 0}};
    track.num_inliers = 2;
    source.tracks.push_back(track);
    const auto mvs_path = root / "scene.mvs";
    sfm::ExportMvsOptions export_options;
    export_options.image_path_base = root;
    export_options.sample_colors = false;
    sfm::export_openmvs_interface(source, mvs_path, export_options);

    splat::DatasetLoadRequest request;
    request.source = mvs_path;
    request.image_directory = root;
    const auto loaded = splat::load_splat_dataset(request);
    require(
        loaded.format == splat::DatasetFormat::openmvs &&
            loaded.scene.views.size() == 2 &&
            loaded.scene.dense_cloud.points.size() == 1 &&
            !loaded.generated_initial_points,
        "OpenMVS interface dataset was not loaded");
    require(
        std::abs(loaded.scene.views[0].fx - 7.F) < 1e-6F &&
            (loaded.scene.views[1].pose.C -
             Eigen::Vector3d(1, 0, 0)).norm() < 1e-9 &&
            (loaded.scene.dense_cloud.points[0].position -
             mvs::Vec3f(0.5F, 0.F, 4.F)).norm() < 1e-6F,
        "OpenMVS intrinsics, pose, or initial point conversion is incorrect");
    require(
        loaded.scene.sparse_points.size() == 1 &&
            loaded.scene.sparse_points[0].view_ids ==
                std::vector<mvs::Index>{0, 1},
        "OpenMVS vertex observations were not read in archive order");
    std::filesystem::remove_all(root);
}

void test_mask_loss_modes() {
    using namespace photara::splat;
    RenderResult rendered;
    rendered.color = photara_tensor::Tensor::from_vector(
        std::vector<float>(6, 0.8F), {3, 1, 2}, photara_tensor::Device::CUDA);
    rendered.alpha = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.8F, 0.8F}, {1, 2}, photara_tensor::Device::CUDA);
    rendered.median_depth = photara_tensor::Tensor::zeros(
        {1, 2}, photara_tensor::Device::CUDA);
    rendered.normal = photara_tensor::Tensor::zeros(
        {3, 1, 2}, photara_tensor::Device::CUDA);
    TrainingView target;
    target.camera.width = 2;
    target.camera.height = 1;
    target.rgb = photara_tensor::Tensor::from_vector(
        std::vector<float>(6, 0.2F), {3, 1, 2}, photara_tensor::Device::CUDA);
    target.depth = photara_tensor::Tensor::zeros({1, 2}, photara_tensor::Device::CUDA);
    target.normal = photara_tensor::Tensor::zeros(
        {3, 1, 2}, photara_tensor::Device::CUDA);
    target.mask = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F}, {1, 2}, photara_tensor::Device::CUDA);
    target.has_mask = true;
    TrainingOptions options;
    options.use_mask = true;
    options.use_mvs_depth = false;
    options.use_mvs_normals = false;

    options.alpha_mode = AlphaMode::masked;
    auto loss = detail::compute_training_loss(rendered, target, options, true);
    auto rgb_gradient = loss.color.to_vector();
    auto alpha_gradient = loss.alpha.to_vector();
    require(rgb_gradient[0] != 0.F && rgb_gradient[1] == 0.F,
            "masked mode did not restrict RGB supervision to foreground");
    require(std::abs(alpha_gradient[0]) < 1e-6F &&
                std::abs(alpha_gradient[1]) < 1e-6F,
            "masked mode incorrectly supervised alpha on an occluded ray");
    require(std::abs(loss.alpha_value) < 1e-6F,
            "masked mode reported an alpha loss");

    options.alpha_mode = AlphaMode::transparent;
    options.match_alpha_weight = 0.25F;
    loss = detail::compute_training_loss(rendered, target, options, true);
    alpha_gradient = loss.alpha.to_vector();
    require(std::abs(alpha_gradient[0] + 0.15625F) < 1e-5F &&
                std::abs(alpha_gradient[1] - 0.625F) < 1e-5F,
            "transparent mode BCE gradient differs from pygsplat");

    constexpr float finite_difference_step = 1e-3F;
    const auto alpha_loss_at = [&](const float foreground_alpha) {
        rendered.alpha = photara_tensor::Tensor::from_vector(
            std::vector<float>{foreground_alpha, 0.8F}, {1, 2},
            photara_tensor::Device::CUDA);
        return detail::compute_training_loss(
                   rendered, target, options, true).alpha_value;
    };
    const float numerical_gradient =
        (alpha_loss_at(0.8F + finite_difference_step) -
         alpha_loss_at(0.8F - finite_difference_step)) /
        (2.F * finite_difference_step);
    require(
        std::abs(numerical_gradient - alpha_gradient[0]) < 2e-4F,
        "transparent BCE analytic gradient failed finite differences");
    rendered.alpha = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 1.F}, {1, 2},
        photara_tensor::Device::CUDA);
    loss = detail::compute_training_loss(rendered, target, options, true);
    alpha_gradient = loss.alpha.to_vector();
    require(
        alpha_gradient[0] == 0.F && alpha_gradient[1] == 0.F,
        "transparent BCE did not match torch.clamp's saturated gradient");
    rendered.alpha = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.8F, 0.8F}, {1, 2},
        photara_tensor::Device::CUDA);

    target.has_mask = false;
    loss = detail::compute_training_loss(rendered, target, options, false);
    rgb_gradient = loss.color.to_vector();
    alpha_gradient = loss.alpha.to_vector();
    require(rgb_gradient[0] != 0.F && rgb_gradient[1] != 0.F,
            "missing per-view mask incorrectly suppressed RGB training");
    require(std::all_of(alpha_gradient.begin(), alpha_gradient.end(),
                        [](float value) { return value == 0.F; }),
            "missing per-view mask incorrectly enabled alpha supervision");
    target.has_mask = true;
    target.mask_is_validity = true;
    options.use_mask = false;
    loss = detail::compute_training_loss(rendered, target, options, true);
    rgb_gradient = loss.color.to_vector();
    alpha_gradient = loss.alpha.to_vector();
    require(rgb_gradient[0] != 0.F && rgb_gradient[1] == 0.F &&
                loss.alpha_value == 0.F &&
                std::all_of(alpha_gradient.begin(), alpha_gradient.end(),
                    [](float value) { return value == 0.F; }),
            "Missing image rays must have neither RGB nor alpha supervision");
}

// The photometric loss has two paths through the fused L1+SSIM kernels: with
// and without a foreground mask. The masked path pre-multiplies the images and
// then masks the gradient, so it is checked against central differences of the
// same loss rather than against its own backward.
void test_masked_photometric_gradient() {
    using namespace photara::splat;
    constexpr std::size_t side = 13;
    constexpr std::size_t pixels = side * side;
    std::vector<float> prediction(3 * pixels, 0.4F);
    std::vector<float> reference(3 * pixels, 0.35F);
    prediction[5 * side + 5] = 0.75F;
    std::vector<float> mask(pixels, 1.F);
    for (std::size_t y = 2; y < 5; ++y)
        for (std::size_t x = 2; x < 5; ++x) mask[y * side + x] = 0.F;

    RenderResult rendered;
    rendered.alpha = photara_tensor::Tensor::zeros(
        {side, side}, photara_tensor::Device::CUDA);
    rendered.median_depth = photara_tensor::Tensor::zeros(
        {side, side}, photara_tensor::Device::CUDA);
    rendered.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, photara_tensor::Device::CUDA);
    TrainingView target;
    target.camera.width = target.camera.height = side;
    target.rgb = photara_tensor::Tensor::from_vector(
        reference, {3, side, side}, photara_tensor::Device::CUDA);
    target.depth = photara_tensor::Tensor::zeros(
        {side, side}, photara_tensor::Device::CUDA);
    target.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, photara_tensor::Device::CUDA);
    target.mask = photara_tensor::Tensor::from_vector(
        mask, {side, side}, photara_tensor::Device::CUDA);
    target.has_mask = true;
    TrainingOptions options;
    options.use_mask = true;
    options.alpha_mode = AlphaMode::masked;
    options.ssim_weight = 0.2F;
    options.use_mvs_depth = false;
    options.use_mvs_normals = false;

    const auto loss_at = [&](const std::vector<float>& values) {
        rendered.color = photara_tensor::Tensor::from_vector(
            values, {3, side, side}, photara_tensor::Device::CUDA);
        return static_cast<double>(detail::compute_training_loss(
            rendered, target, options, true).rgb);
    };
    rendered.color = photara_tensor::Tensor::from_vector(
        prediction, {3, side, side}, photara_tensor::Device::CUDA);
    const auto loss = detail::compute_training_loss(
        rendered, target, options, true);
    const auto gradients = loss.color.to_vector();
    require(
        std::isfinite(loss.rgb) && loss.rgb > 0.F,
        "masked photometric loss is not finite and positive");
    require(
        gradients[2 * side + 2] == 0.F && gradients[4 * side + 4] == 0.F,
        "masked photometric loss left a gradient outside the foreground");
    constexpr float step = 1e-2F;
    for (const std::size_t pixel : {std::size_t{5 * side + 5},
                                    std::size_t{7 * side + 8}}) {
        std::vector<float> probe = prediction;
        probe[pixel] += step;
        const double plus = loss_at(probe);
        probe[pixel] -= 2.F * step;
        const double minus = loss_at(probe);
        const double numeric = (plus - minus) / (2.0 * step);
        const double analytic = gradients[pixel];
        require(
            std::abs(analytic - numeric) <=
                0.05 * std::max(std::abs(numeric), 1e-4) + 1e-6,
            "masked photometric gradient differs from finite differences");
    }
}

void test_ssim_metric_large_reduction() {
    using photara_tensor::Device;
    using photara_tensor::Tensor;
    const std::array<double, 11> weights{
        0.001028380123898387F, 0.0075987582094967365F,
        0.036000773310661316F, 0.10936068743467331F,
        0.21300552785396576F, 0.26601171493530273F,
        0.21300552785396576F, 0.10936068743467331F,
        0.036000773310661316F, 0.0075987582094967365F,
        0.001028380123898387F};
    for (const bool masked : {false, true}) {
        const unsigned width = masked ? 191 : 1920;
        const unsigned height = masked ? 137 : 1276;
        const std::size_t pixels = std::size_t{width} * height;
        std::vector<float> prediction(3 * pixels), target(3 * pixels), mask(pixels);
        for (std::size_t p = 0; p < pixels; ++p) {
            mask[p] = ((p % width + p / width) % 7 == 0) ? 1.F : 0.F;
            for (unsigned c = 0; c < 3; ++c) {
                const float base = .15F + .7F * float((p * 37 + c * 71) % 1021) / 1021.F;
                target[c * pixels + p] = base;
                prediction[c * pixels + p] = std::clamp(
                    base + .13F * std::sin(float(p % width) * .19F + float(p / width) * .11F + c),
                    0.F, 1.F);
            }
        }
        // Independent host separable convolution and FP64 metric reduction.
        std::vector<std::array<double, 5>> horizontal(pixels);
        double reference_sum = 0.0;
        std::size_t reference_count = 0;
        for (unsigned c = 0; c < 3; ++c) {
            for (unsigned y = 0; y < height; ++y) {
                for (unsigned x = 0; x < width; ++x) {
                    auto& moments = horizontal[std::size_t{y} * width + x];
                    moments = {};
                    for (int d = -5; d <= 5; ++d) {
                        const int sx = int(x) + d;
                        if (sx < 0 || sx >= int(width)) continue;
                        const std::size_t p = std::size_t{y} * width + sx;
                        const double coverage = masked ? mask[p] : 1.0;
                        const double a = prediction[c * pixels + p] * coverage;
                        const double b = target[c * pixels + p] * coverage;
                        const std::array<double, 5> values{a, a*a, b, b*b, a*b};
                        for (unsigned k = 0; k < 5; ++k)
                            moments[k] += weights[d + 5] * values[k];
                    }
                }
            }
            for (unsigned y = 5; y + 5 < height; ++y) {
                for (unsigned x = 5; x + 5 < width; ++x) {
                    if (masked && mask[std::size_t{y} * width + x] == 0.F) continue;
                    std::array<double, 5> moments{};
                    for (int d = -5; d <= 5; ++d) {
                        const auto& row = horizontal[std::size_t(int(y) + d) * width + x];
                        for (unsigned k = 0; k < 5; ++k)
                            moments[k] += weights[d + 5] * row[k];
                    }
                    const auto [a, aa, b, bb, ab] = moments;
                    reference_sum += (2*a*b + .0001) * (2*(ab-a*b) + .0009) /
                        ((a*a + b*b + .0001) * (aa-a*a + bb-b*b + .0009));
                    ++reference_count;
                }
            }
        }
        const auto a = Tensor::from_vector(prediction, {3, height, width}, Device::CUDA);
        const auto b = Tensor::from_vector(target, {3, height, width}, Device::CUDA);
        auto m = Tensor::from_vector(mask, {height, width}, Device::CUDA);
        const double reference = reference_sum / reference_count;
        const auto start = std::chrono::steady_clock::now();
        const float score = photara::splat::detail::fused_ssim_metric(a, b, m, masked, width, height);
        const double milliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << "SSIM metric " << width << 'x' << height << " masked=" << masked
                  << " host=" << reference << " cuda=" << score
                  << " error=" << std::abs(score-reference) << " ms=" << milliseconds << '\n';
        require(std::abs(score-reference) < 2e-5, "SSIM metric differs from FP64 host oracle");
        require(score == photara::splat::detail::fused_ssim_metric(a, b, m, masked, width, height),
                "SSIM reduction is not deterministic");
        if (masked) {
            m = Tensor::zeros({height, width}, Device::CUDA);
            require(photara::splat::detail::fused_ssim_metric(a, b, m, true, width, height) == 0.F,
                    "Empty SSIM mask should return zero");
        }
    }
}

void test_ssim_loss_large_reduction() {
    using namespace photara::splat;
    // Non-tile-aligned dimensions exercise partial blocks and valid cropping.
    constexpr std::size_t width = 2051, height = 1027;
    constexpr float predicted = 0.25F, reference = 0.75F;
    const auto shape = photara_tensor::TensorShape{3, height, width};
    const auto prediction = photara_tensor::Tensor::from_vector(
        std::vector<float>(3 * width * height, predicted), shape,
        photara_tensor::Device::CUDA);
    const auto target = photara_tensor::Tensor::from_vector(
        std::vector<float>(3 * width * height, reference), shape,
        photara_tensor::Device::CUDA);
    auto reported_gradient = photara_tensor::Tensor::zeros_like(prediction);
    auto silent_gradient = photara_tensor::Tensor::zeros_like(prediction);
    auto terms = photara_tensor::Tensor::zeros({4}, photara_tensor::Device::CUDA);
    const photara_tensor::Tensor mask;
    detail::fused_l1_ssim_loss(prediction, target, mask, false, .2F, 1.F,
        reported_gradient, terms.ptr<float>(), width, height);
    detail::fused_l1_ssim_loss(prediction, target, mask, false, .2F, 1.F,
        silent_gradient, nullptr, width, height);
    const double expected_ssim = (2.0 * predicted * reference + .0001) /
        (predicted * predicted + reference * reference + .0001);
    const double expected_loss = .8 * (reference - predicted) +
        .2 * (1.0 - expected_ssim);
    require(std::abs(terms.to_vector()[0] - expected_loss) < 3e-5,
        "High-resolution L1+SSIM scalar reduction lost accuracy");
    require(reported_gradient.to_vector() == silent_gradient.to_vector(),
        "Scalar reporting changed the photometric training gradient");
}

void test_ssim_loss() {
    using namespace photara::splat;
    constexpr std::size_t side = 13;
    constexpr std::size_t pixels = side * side;
    std::vector<float> prediction(3 * pixels, 0.4F);
    std::vector<float> reference(3 * pixels, 0.4F);
    prediction[6 * side + 6] = 0.8F;
    RenderResult rendered;
    rendered.color = photara_tensor::Tensor::from_vector(
        prediction, {3, side, side}, photara_tensor::Device::CUDA);
    rendered.alpha = photara_tensor::Tensor::zeros({side, side}, photara_tensor::Device::CUDA);
    rendered.median_depth = photara_tensor::Tensor::zeros(
        {side, side}, photara_tensor::Device::CUDA);
    rendered.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, photara_tensor::Device::CUDA);
    TrainingView target;
    target.camera.width = target.camera.height = side;
    target.rgb = photara_tensor::Tensor::from_vector(
        reference, {3, side, side}, photara_tensor::Device::CUDA);
    target.depth = photara_tensor::Tensor::zeros({side, side}, photara_tensor::Device::CUDA);
    target.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, photara_tensor::Device::CUDA);
    target.mask = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels, 1.F), {side, side}, photara_tensor::Device::CUDA);
    TrainingOptions options;
    options.ssim_weight = 1.F;
    options.use_mvs_depth = false;
    options.use_mvs_normals = false;
    const auto loss = detail::compute_training_loss(
        rendered, target, options, true);
    require(
        std::abs(loss.rgb - 0.299324721F) < 2e-5F,
        "fused SSIM forward does not match the Python CUDA reference");
    const float identical_ssim = detail::fused_ssim_metric(
        target.rgb, target.rgb, target.mask, true, side, side);
    require(
        identical_ssim > 0.999F,
        "identical images should have SSIM near 1");
    require_finite(loss.color, "SSIM produced a non-finite gradient");
    for (const auto* channel : {&loss.alpha, &loss.depth, &loss.normal}) {
        const auto values = channel->to_vector();
        require(std::all_of(values.begin(), values.end(), [](float v) { return v == 0.F; }),
            "Disabled loss channel retained uninitialized gradients");
    }
    const auto gradients = loss.color.to_vector();
    require(
        std::any_of(gradients.begin(), gradients.end(),
                    [](float value) { return std::abs(value) > 1e-6F; }),
        "SSIM did not backpropagate into rendered color");
    const std::size_t center = 6 * side + 6;
    require(
        std::abs(gradients[center] - 0.152631640F) < 2e-5F,
        "fused SSIM backward does not match the Python CUDA reference");
    const float gradient_sum = std::accumulate(
        gradients.begin(), gradients.end(), 0.F);
    const float gradient_abs_sum = std::accumulate(
        gradients.begin(), gradients.end(), 0.F,
        [](float total, float value) { return total + std::abs(value); });
    require(
        std::abs(gradient_sum - 0.004020121F) < 2e-5F &&
            std::abs(gradient_abs_sum - 0.301243156F) < 2e-5F,
        "fused SSIM gradient field differs from the Python CUDA reference");
}

#include "native_geometry_test.hpp"

void test_gggs_depth_normal_consistency(photara_tensor::Device device = photara_tensor::Device::CUDA) {
    using namespace photara::splat;
    constexpr std::size_t side = 5;
    constexpr std::size_t pixels = side * side;
    RenderResult rendered;
    rendered.color = photara_tensor::Tensor::zeros(
        {3, side, side}, device);
    rendered.alpha = photara_tensor::Tensor::zeros(
        {side, side}, device);
    rendered.median_depth = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels, 1.F), {side, side},
        device);
    std::vector<float> raster_normals(3 * pixels, 0.F);
    std::fill(
        raster_normals.begin(), raster_normals.begin() + pixels, 1.F);
    rendered.normal = photara_tensor::Tensor::from_vector(
        raster_normals, {3, side, side}, device);

    TrainingView target;
    target.camera.width = target.camera.height = side;
    target.camera.fx = target.camera.fy = 5.F;
    target.camera.cx = target.camera.cy = 2.F;
    target.rgb = photara_tensor::Tensor::zeros(
        {3, side, side}, device);
    target.depth = photara_tensor::Tensor::zeros(
        {side, side}, device);
    target.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, device);
    target.mask = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels, 1.F), {side, side},
        device);

    TrainingOptions options;
    options.ssim_weight = 0.F;
    options.photometric_weight = 0.F;
    options.use_depth_normal_loss = true;
    options.depth_normal_weight = 0.05F;
    const auto loss = detail::compute_training_loss(
        rendered, target, options, true, true);
    require(
        std::abs(loss.normal_value - 0.018F) < 1e-5F,
        "GGGS depth-normal forward differs from the Python definition");
    const auto normal_gradient = loss.normal.to_vector();
    const std::size_t center = 2 * side + 2;
    require(
        std::abs(normal_gradient[2 * pixels + center] - 0.002F) < 1e-6F,
        "GGGS depth-normal raster-normal gradient is incorrect");
    const auto depth_gradient = loss.depth.to_vector();
    const float maximum_depth_gradient = *std::max_element(
        depth_gradient.begin(), depth_gradient.end(),
        [](const float a, const float b) {
            return std::abs(a) < std::abs(b);
        });
    require(
        std::abs(std::abs(maximum_depth_gradient) - 0.005F) < 1e-6F,
        "GGGS median-depth gradient differs from Python autograd");
}

void test_gggs_depth_normal_parameter_gradients(photara_tensor::Device device = photara_tensor::Device::CUDA) {
    using namespace photara::splat;
    constexpr std::size_t side = 32;
    constexpr std::size_t pixels = side * side;
    const auto make_model = [device](const float z_offset) {
        GaussianModel model;
        model.means = photara_tensor::Tensor::from_vector(
            std::vector<float>{
                -0.07F, -0.02F, 2.00F + z_offset,
                 0.08F,  0.03F, 2.08F},
            {2, 3}, device);
        model.log_scales = photara_tensor::Tensor::from_vector(
            std::vector<float>{
                std::log(0.20F), std::log(0.16F), std::log(0.035F),
                std::log(0.18F), std::log(0.15F), std::log(0.030F)},
            {2, 3}, device);
        model.quaternions = photara_tensor::Tensor::from_vector(
            std::vector<float>{
                0.98480775F, 0.F, 0.17364818F, 0.F,
                0.97629601F, -0.08583165F, -0.17298739F, 0.01513444F},
            {2, 4}, device);
        model.opacity_logits = photara_tensor::Tensor::from_vector(
            std::vector<float>{1.5F, 1.2F}, {2, 1},
            device);
        model.sh = photara_tensor::Tensor::from_vector(
            std::vector<float>{0.4F, 0.3F, 0.2F, 0.2F, 0.3F, 0.4F},
            {2, 1, 3}, device);
        model.sh_degree = 0;
        return model;
    };

    Camera camera;
    camera.world_to_camera[0] = 1.F;
    camera.world_to_camera[5] = 1.F;
    camera.world_to_camera[10] = 1.F;
    camera.world_to_camera[15] = 1.F;
    camera.fx = camera.fy = 45.F;
    camera.cx = camera.cy = 15.5F;
    camera.width = camera.height = side;

    TrainingView target;
    target.camera = camera;
    target.rgb = photara_tensor::Tensor::zeros(
        {3, side, side}, device);
    target.depth = photara_tensor::Tensor::zeros(
        {side, side}, device);
    target.normal = photara_tensor::Tensor::zeros(
        {3, side, side}, device);
    target.mask = photara_tensor::Tensor::from_vector(
        std::vector<float>(pixels, 1.F), {side, side},
        device);

    TrainingOptions options;
    options.photometric_weight = 0.F;
    options.ssim_weight = 0.F;
    options.use_depth_normal_loss = true;
    options.depth_normal_weight = 0.05F;
    RasterizeOptions raster_options;
    raster_options.require_depth = true;

    GaussianModel model = make_model(0.F);
    Rasterizer rasterizer;
    const RenderResult rendered = rasterizer.forward(
        model, camera, raster_options);
    const auto loss = detail::compute_training_loss(
        rendered, target, options, true, true);
    const ModelGradients gradients = rasterizer.backward(
        model, rendered, loss.color, loss.alpha, loss.depth, loss.normal);
    const float analytic = gradients.means.to_vector()[2];

    const auto evaluate = [&](const float offset) {
        const auto candidate = make_model(offset);
        const auto candidate_rendered = Rasterizer().forward(
            candidate, camera, raster_options);
        return detail::compute_training_loss(
            candidate_rendered, target, options, true, true).normal_value;
    };
    constexpr float epsilon = 2e-4F;
    const float numeric =
        (evaluate(epsilon) - evaluate(-epsilon)) / (2.F * epsilon);
    const float scale = std::max({std::abs(analytic), std::abs(numeric), 1e-5F});
    require(
        std::isfinite(analytic) && std::isfinite(numeric) &&
            std::abs(analytic - numeric) / scale < 0.08F,
        "GGGS depth-normal loss does not backpropagate through median depth "
        "and raster normals into Gaussian means");
}

void require_close(
    const std::vector<float>& actual, const std::vector<float>& expected,
    const float tolerance, const char* message) {
    require(actual.size() == expected.size(), message);
    for (std::size_t index = 0; index < actual.size(); ++index)
        require(std::abs(actual[index] - expected[index]) <= tolerance, message);
}

struct RefineHarness {
    photara::splat::GaussianModel model;
    photara::splat::detail::AdamState means;
    photara::splat::detail::AdamState scales;
    photara::splat::detail::AdamState rotations;
    photara::splat::detail::AdamState opacity;
    photara::splat::detail::AdamState sh;
    photara::splat::detail::AdamState normals;
    photara::splat::densification::AdamStates states() {
        return {&means, &scales, &rotations, &opacity, &sh, &normals};
    }
};

RefineHarness make_refine_harness(photara::splat::GaussianModel model) {
    RefineHarness harness;
    harness.model = std::move(model);
    harness.means = photara::splat::detail::make_adam_state(
        harness.model.means);
    harness.scales = photara::splat::detail::make_adam_state(
        harness.model.log_scales);
    harness.rotations = photara::splat::detail::make_adam_state(
        harness.model.quaternions);
    harness.opacity = photara::splat::detail::make_adam_state(
        harness.model.opacity_logits);
    harness.sh = photara::splat::detail::make_adam_state(
        harness.model.sh);
    harness.normals = photara::splat::detail::make_adam_state(
        harness.model.normal_features.is_valid()
            ? harness.model.normal_features
            : photara_tensor::Tensor::zeros(
                  {harness.model.size(), std::size_t{4}},
                  photara_tensor::Device::CUDA));
    return harness;
}

photara::splat::GaussianModel make_default_refine_model(
    const std::vector<float>& sh_values) {
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    photara::splat::GaussianModel model;
    model.means = Tensor::from_vector(
        std::vector<float>{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0},
        {4, 3}, gpu);
    model.log_scales = Tensor::from_vector(
        std::vector<float>{
            std::log(0.001F), std::log(0.001F), std::log(0.001F),
            std::log(0.001F), std::log(0.001F), std::log(0.001F),
            std::log(0.05F), std::log(0.05F), std::log(0.05F),
            std::log(0.001F), std::log(0.001F), std::log(0.001F)},
        {4, 3}, gpu);
    model.quaternions = Tensor::from_vector(
        std::vector<float>{
            1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0},
        {4, 4}, gpu);
    model.opacity_logits = Tensor::from_vector(
        std::vector<float>{-3.F, 0.F, 0.F, 0.F}, {4, 1}, gpu);
    model.sh = Tensor::from_vector(sh_values, {4, 1, 3}, gpu);
    model.sh_degree = 0;
    return model;
}

photara::splat::detail::DensificationStats make_default_refine_stats() {
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    auto stats = photara::splat::detail::make_densification_stats(4);
    stats.gradient = Tensor::from_vector(
        std::vector<float>{1.F, 10.F, 10.F, 0.1F}, {4}, gpu);
    stats.count = Tensor::full({4}, 10.F, gpu);
    stats.view_support = Tensor::full({4}, 2.F, gpu);
    stats.priority = Tensor::full({4}, 10.F, gpu);
    stats.max_screen_radius = Tensor::zeros({4}, gpu);
    return stats;
}

photara::splat::TrainingOptions make_default_refine_options() {
    photara::splat::TrainingOptions options;
    options.densification_strategy =
        photara::splat::DensificationStrategy::dense_adaptive;
    options.refine_start_iter = 1;
    options.refine_stop_iter = 200;
    options.refine_every = 100;
    options.prune_opacity = 0.1F;
    options.densify_gradient_threshold = 0.1F;
    options.densification_cap = 100;
    return options;
}

void test_opacity_progress_summary_matches_host() {
    using namespace photara::splat;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    const auto empty = detail::summarize_opacity_progress(
        photara_tensor::Tensor{}, photara_tensor::Tensor{});
    require(
        empty.gradient_mean == 0.F &&
            empty.positive_gradient_fraction == 0.F &&
            empty.opacity_mean == 0.F,
        "empty opacity progress summary is not zero");

    const std::vector<float> logits{0.F, 2.F, -2.F};
    const std::vector<float> gradients{-1.F, 2.F, 0.5F};
    const auto stats = detail::summarize_opacity_progress(
        photara_tensor::Tensor::from_vector(logits, {3, 1}, gpu),
        photara_tensor::Tensor::from_vector(gradients, {3, 1}, gpu));
    double gradient_sum = 0.0;
    double opacity_sum = 0.0;
    std::size_t positive = 0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        gradient_sum += gradients[index];
        positive += gradients[index] > 0.F;
        opacity_sum += 1.0 / (1.0 + std::exp(-static_cast<double>(logits[index])));
    }
    const double inverse = 1.0 / static_cast<double>(logits.size());
    require(
        std::abs(stats.gradient_mean -
                 static_cast<float>(gradient_sum * inverse)) < 1e-6F,
        "opacity gradient mean does not match host reduction");
    require(
        std::abs(stats.positive_gradient_fraction -
                 static_cast<float>(positive * inverse)) < 1e-6F,
        "positive opacity-gradient fraction does not match host reduction");
    require(
        std::abs(stats.opacity_mean -
                 static_cast<float>(opacity_sum * inverse)) < 1e-6F,
        "opacity mean does not match host sigmoid reduction");

    std::vector<float> many_logits(4096, 0.F);
    std::vector<float> many_gradients(4096);
    for (std::size_t index = 0; index < many_gradients.size(); ++index)
        many_gradients[index] = (index % 2U) == 0U ? 1.F : -1.F;
    const auto many = detail::summarize_opacity_progress(
        photara_tensor::Tensor::from_vector(many_logits, {4096}, gpu),
        photara_tensor::Tensor::from_vector(many_gradients, {4096}, gpu));
    require(
        std::abs(many.gradient_mean) < 1e-5F &&
            std::abs(many.positive_gradient_fraction - 0.5F) < 1e-5F &&
            std::abs(many.opacity_mean - 0.5F) < 1e-5F,
        "large opacity progress summary drifted from the host pattern");

    bool threw = false;
    try {
        detail::summarize_opacity_progress(
            photara_tensor::Tensor::zeros({4, 1}, gpu),
            photara_tensor::Tensor::zeros({3, 1}, gpu));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "mismatched opacity progress tensors were accepted");
}

void test_dense_adaptive_still_prunes_nonfinite_geometry() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    GaussianModel model = make_default_refine_model(std::vector<float>(12, 0.F));
    auto sh = model.sh.to_vector();
    sh[9] = std::numeric_limits<float>::quiet_NaN();
    sh[10] = std::numeric_limits<float>::quiet_NaN();
    sh[11] = std::numeric_limits<float>::quiet_NaN();
    model.sh = Tensor::from_vector(sh, {4, 1, 3}, gpu);
    model.opacity_logits = Tensor::zeros({4, 1}, gpu);
    auto harness = make_refine_harness(std::move(model));
    auto stats = make_default_refine_stats();
    TrainingOptions options = make_default_refine_options();
    options.densification_strategy = DensificationStrategy::dense_adaptive;
    options.dense_recycle_fraction = 0.F;
    options.dense_growth_fraction = 0.F;
    options.densify_gradient_threshold = 100.F;
    options.densification_cap = 3;
    std::mt19937 random(42);
    const auto result = densification::refine_gaussians(
        harness.model, stats, 100, 1.F, photara::mvs::Vec3f::Zero(),
        options, random, harness.states());
    require(
        result.pruned == 1 && result.grown == 0 && harness.model.size() == 3,
        "dense_adaptive no longer hard-prunes non-finite SH rows");
    require_finite(
        harness.model.sh, "dense_adaptive kept a non-finite SH row");
}

// Densify Photara takes every refinement decision on the device. These are the exact
// decisions the host path used to take, asserted directly: the hard prune, the
// opacity-floor recycle budget, the best-row rescue, the cap clamp and the
// growth budget.
void test_densify_photara_refinement_decisions(bool vulkan_only = false) {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    for (const auto gpu : {photara_tensor::Device::CUDA, photara_tensor::Device::Vulkan}) {
    if (vulkan_only && gpu != photara_tensor::Device::Vulkan) continue;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (gpu == photara_tensor::Device::Vulkan && !photara_tensor::vulkan::available()) continue;
#else
    if (gpu == photara_tensor::Device::Vulkan) continue;
#endif

    const auto build_model = [gpu](
        const std::vector<float>& opacity_logits,
        const std::vector<float>& means) {
        const std::size_t count = opacity_logits.size();
        std::vector<float> quaternions;
        quaternions.reserve(4 * count);
        for (std::size_t index = 0; index < count; ++index)
            quaternions.insert(quaternions.end(), {1.F, 0.F, 0.F, 0.F});
        GaussianModel model;
        model.means = Tensor::from_vector(
            means, {count, std::size_t{3}}, gpu);
        model.log_scales = Tensor::full(
            {count, std::size_t{3}}, -3.F, gpu);
        model.quaternions = Tensor::from_vector(
            quaternions, {count, std::size_t{4}}, gpu);
        model.opacity_logits = Tensor::from_vector(
            opacity_logits, {count, std::size_t{1}}, gpu);
        model.sh = Tensor::zeros(
            {count, std::size_t{1}, std::size_t{3}}, gpu);
        model.normal_features = Tensor::zeros(
            {count, std::size_t{3}}, gpu);
        return model;
    };
    // Means encode the row index, so the surviving rows are readable.
    const auto indexed_means = [](
        const std::size_t count,
        const std::size_t out_of_bounds = std::numeric_limits<std::size_t>::max()) {
        std::vector<float> means;
        means.reserve(3 * count);
        for (std::size_t index = 0; index < count; ++index) {
            const float x = index == out_of_bounds
                ? 200.F
                : static_cast<float>(index);
            means.insert(means.end(), {x, 0.F, 0.F});
        }
        return means;
    };
    struct Arm {
        RefineHarness harness;
        densification::RefinementCounts counts{};
    };
    const auto run = [&](const TrainingOptions& arm,
                         const GaussianModel& seed,
                         const std::size_t count,
                         const std::size_t growth_cap = 0) {
        Arm result;
        result.harness = make_refine_harness(densification::clone_model(seed));
        auto stats = detail::make_densification_stats(count, gpu);
        stats.growth_cap = growth_cap;
        stats.gradient = Tensor::full({count}, 1.F, gpu);
        stats.count = Tensor::full({count}, 10.F, gpu);
        stats.view_support = Tensor::full({count}, 2.F, gpu);
        stats.priority = Tensor::full({count}, 10.F, gpu);
        stats.max_screen_radius = Tensor::full({count}, 0.01F, gpu);
        std::mt19937 random(42);
        result.counts = densification::refine_gaussians(
            result.harness.model, stats, 100, 1.F,
            photara::mvs::Vec3f::Zero(), arm, random,
            result.harness.states());
        return result;
    };

    TrainingOptions options;
    options.densification_strategy = DensificationStrategy::densify_photara;
    options.refine_start_iter = 0;
    options.refine_stop_iter = 200;
    options.refine_every = 100;

    {
        auto active = options;
        active.refine_stop_iter = 1200;
        active.grow_stop_iter = 1000;
        active.densification_cap = 8;
        active.densify_select_fraction = 1.F;
        active.opacity_decay = active.scale_decay = 0.F;
        auto harness = make_refine_harness(build_model(
            {-4.F, -4.F, -4.F, -4.F, -4.F, -4.F, 1.F, 2.F}, indexed_means(8)));
        harness.means.first = Tensor::full({8, 3}, 1.F, gpu);
        auto stats = detail::make_densification_stats(8, gpu);
        std::mt19937 random(42);
        const auto window = [&](unsigned step, float donor_support) {
            stats.count = Tensor::full({8}, 10.F, gpu);
            stats.max_screen_radius = Tensor::full({8}, 0.01F, gpu);
            stats.contribution_peak = Tensor::from_vector(
                std::vector<float>{0.008F, 0.004F, 0.F, 0.05F, 0.009F, 0.01F, 0.5F, 0.6F}, {8}, gpu);
            stats.view_support = Tensor::from_vector(
                std::vector<float>{2.F, 1.F, 2.F, 2.F, 2.F, 2.F, 2.F, donor_support}, {8}, gpu);
            // Row 6 has much higher gradient, but only a faint paired edge.
            stats.gradient = Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 0.F, 0.F, 0.01F, 0.F, 1.F, 0.02F}, {8}, gpu);
            stats.exchange_pair = Tensor::from_vector(
                std::vector<float>{0, 0, 0, 0, 0, 0, 0.05F, step == 300 ? 0.F : 0.2F}, {8}, gpu);
            stats.exchange_mass = Tensor::from_vector(
                std::vector<float>{0.04F, 0.01F, 0.F, 1.F, 0.5F, 0.2F, 2.F, 4.F}, {8}, gpu);
            return densification::refine_gaussians(harness.model, stats, step, 1.F,
                photara::mvs::Vec3f::Zero(), active, random, harness.states());
        };
        require(window(100, 2.F).pruned == 0 && window(200, 2.F).pruned == 0,
                "An immature contribution history triggered exchange");
        require(window(300, 2.F).pruned == 0 && harness.model.size() == 8,
                "Exchange fell back to gradients without a matching target edge");
        require(stats.weak_windows.to_vector() == std::vector<float>{3, 0, 0, 0, 0, 3, 0, 0},
                "Exchange failed to protect single-view, unseen, strong or high-gradient rows");
        require(window(400, 1.F).pruned == 0, "Exchange pruned without a supported parent");
        const auto counts = window(500, 2.F);
        const auto means = harness.model.means.to_vector();
        require(counts.pruned == 1 && counts.grown == 1 && harness.model.size() == 8 &&
                    means[0] == 1.F && means[15] == 6.F && means[18] > 6.9F && means[21] > 6.9F,
                "Full-cap exchange did not match the weakest row to its eligible parent");
        require(stats.weak_windows.to_vector() == std::vector<float>{0, 0, 0, 0, 5, 0, 0, 0} &&
                    !stats.contribution_peak.is_valid() && !stats.exchange_pair.is_valid() &&
                    !stats.exchange_mass.is_valid(),
                "Exchange lost survivor history or inherited evidence across a split");
        const auto moments = harness.means.first.to_vector();
        require(moments[15] == 1.F && moments[18] == 0.F && moments[21] == 0.F,
                "Exchange did not preserve unrelated Adam rows or clear both split halves");
        active.dense_recycle_fraction = 0.F;
        require(window(600, 2.F).pruned == 0 && !stats.weak_windows.is_valid(),
                "An empty recycling budget retained stale exchange evidence");
        active.dense_recycle_fraction = options.dense_recycle_fraction;
        stats.weak_windows = Tensor::full({8}, 3.F, gpu);
        require(window(1000, 2.F).pruned == 0 && !stats.weak_windows.is_valid(),
                "Exchange continued past growth stop");

        // Ordinary recycling frees row 0. A cross-view reservation uses row 7.
        // Only a second slot may trade weak row 1 for a split of row 6.
        // Even weaker row 3 carries a supported edge. Row 2 is faint but
        // covers more than one pixel. Both must survive.
        for (const bool spare : {false, true}) {
            active.dense_recycle_fraction = spare ? 0.25F : 0.125F;
            auto combined = make_refine_harness(build_model(
                {-10.F, -4.F, -4.F, -4.F, 1.F, 1.F, 1.F, 2.F}, indexed_means(8)));
            auto history = detail::make_densification_stats(8, gpu);
            history.count = Tensor::full({8}, 10.F, gpu);
            history.view_support = Tensor::full({8}, 2.F, gpu);
            history.weak_windows = Tensor::full({8}, 2.F, gpu);
            history.contribution_peak = Tensor::from_vector(
                std::vector<float>{0.F, 0.006F, 0.005F, 0.005F, 0.2F, 0.3F, 0.4F, 0.5F}, {8}, gpu);
            history.exchange_mass = Tensor::from_vector(
                std::vector<float>{0.F, 0.04F, 1.5F, 0.02F, 1.F, 1.F, 2.F, 2.F}, {8}, gpu);
            history.gradient = Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.02F, 0.02F}, {8}, gpu);
            history.detail_pair = Tensor::from_vector(
                std::vector<float>{0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F, 1.F}, {8}, gpu);
            history.exchange_pair = Tensor::from_vector(
                std::vector<float>{0, 0, 0, 0.05F, 0, 0, 0.2F, 1.F}, {8}, gpu);
            const auto result = densification::refine_gaussians(combined.model, history, 300, 1.F,
                photara::mvs::Vec3f::Zero(), active, random, combined.states());
            const auto positions = combined.model.means.to_vector();
            require(result.grown == (spare ? 2 : 1) && result.pruned == result.grown &&
                        combined.model.size() == 8 && positions[0] == (spare ? 2.F : 1.F) &&
                        std::abs(positions[18] - (spare ? 6.F : 7.F)) < 0.1F &&
                        std::abs(positions[21] - 7.F) < 0.1F,
                    "Exchange overspent the recycling budget or reused a detail parent");
            require(history.weak_windows.to_vector() ==
                        (spare ? std::vector<float>{0, 0, 0, 0, 0, 0, 0, 0}
                               : std::vector<float>{3, 0, 0, 0, 0, 0, 0, 0}),
                    "Ordinary pruning and exchange remapped the contribution history incorrectly");
        }

        // Only the gradient-qualified quarter of the budget should respond
        // to paired edges. Keep the same draws across all comparisons.
        constexpr std::size_t group = 2048, slots = 512, n = 2 * group + slots;
        const auto rank_parents = [&](float gradient, float score) {
            std::vector<float> opacity(n, 0.F), pair(n, 0.F);
            std::fill(opacity.begin() + 2 * group, opacity.end(), -12.F);
            std::fill(pair.begin() + group, pair.end(), score);
            auto ranked = make_refine_harness(build_model(opacity, indexed_means(n)));
            auto window_stats = detail::make_densification_stats(n, gpu);
            window_stats.count = Tensor::full({n}, 10.F, gpu);
            window_stats.gradient = Tensor::full({n}, gradient, gpu);
            window_stats.exchange_pair = Tensor::from_vector(pair, {n}, gpu);
            window_stats.contribution_peak = Tensor::full({n}, .5F, gpu);
            window_stats.exchange_mass = Tensor::full({n}, 2.F, gpu);
            active.densification_cap = n;
            active.dense_recycle_fraction = 0.25F;
            active.densify_select_fraction = 0.125F;
            std::mt19937 seed(42);
            const auto picked = densification::refine_gaussians(
                ranked.model, window_stats, 500, 100.F,
                photara::mvs::Vec3f::Zero(), active, seed, ranked.states());
            require(picked.grown == slots && picked.pruned == slots && ranked.model.size() == n,
                    "Parent ranking changed the split or recycling budget");
            const auto positions = ranked.model.means.to_vector();
            std::vector<std::size_t> parents;
            for (std::size_t i = ranked.model.size() - slots; i < ranked.model.size(); ++i) {
                const auto parent = static_cast<std::size_t>(std::lround(positions[3 * i]));
                require(parent < 2 * group, "Ineligible parent gained a split");
                parents.push_back(parent);
            }
            return parents;
        };
        const auto count_paired = [](const auto& parents) {
            return std::count_if(parents.begin(), parents.end(), [](auto row) { return row >= group; });
        };
        const auto uniform = rank_parents(.01F, 0.F);
        const auto paired = rank_parents(.01F, .5F);
        require(count_paired(paired) > count_paired(uniform) && paired == rank_parents(.01F, 1.F),
                "Paired growth evidence should favor detail and saturate at half contrast score");
        require(rank_parents(0.F, 0.F) == rank_parents(0.F, 1.F),
                "Edge ranking changed opacity replacements without eligible growth");
    }
    {
        // Row 5 sits outside the 100x scene bound, rows 0..2 are below the
        // opacity floor. The recycle budget is ceil(8 * 0.25) = 2 slots, one
        // of them spent on the hard row: only row 0 is recycled.
        TrainingOptions pruning = options;
        pruning.prune_opacity = 0.05F;
        pruning.dense_recycle_fraction = 0.25F;
        pruning.densification_cap = 6;
        pruning.grow_stop_iter = 0;
        auto arm = run(pruning, build_model(
            {-8.F, -7.F, -6.F, -1.F, 0.F, 1.F, 2.F, 3.F},
            indexed_means(8, 5)), 8);
        require(arm.counts.pruned == 2 && arm.counts.grown == 0 &&
                    arm.harness.model.size() == 6,
            "Densify Photara device prune/recycle budget diverged");
        require(arm.harness.model.means.to_vector() ==
                    std::vector<float>{1.F, 0.F, 0.F, 2.F, 0.F, 0.F,
                                       3.F, 0.F, 0.F, 4.F, 0.F, 0.F,
                                       6.F, 0.F, 0.F, 7.F, 0.F, 0.F},
            "Densify Photara device prune kept different rows");
    }
    {
        // Cap clamp: the two least opaque rows go, the strongest survives.
        TrainingOptions capped = options;
        capped.prune_opacity = 0.001F;
        capped.dense_recycle_fraction = 0.F;
        capped.densification_cap = 4;
        auto arm = run(capped, build_model(
            {-5.F, -4.F, -3.F, 0.F, 2.F, 3.F}, indexed_means(6)), 6);
        require(arm.counts.pruned == 2 && arm.counts.grown == 0 &&
                    arm.harness.model.size() == 4,
            "Densify Photara device cap clamp diverged");
        require(arm.harness.model.means.to_vector() ==
                    std::vector<float>{2.F, 0.F, 0.F, 3.F, 0.F, 0.F,
                                       4.F, 0.F, 0.F, 5.F, 0.F, 0.F},
            "Densify Photara device cap clamp kept different rows");
    }
    {
        // Growth budget: half of the six gradient-qualified parents, nothing
        // oversized and nothing pruned, so the split count is exact.
        TrainingOptions growing = options;
        growing.densification_cap = 12;
        growing.densify_select_fraction = 0.5F;
        growing.densify_gradient_threshold = 0.F;
        growing.densify_screen_threshold = 10.F;
        growing.grow_stop_iter = 1000;
        auto arm = run(growing, build_model(
            {0.F, 0.F, 0.F, 0.F, 0.F, 0.F}, indexed_means(6)), 6);
        require(arm.counts.pruned == 0 && arm.counts.grown == 3 &&
                    arm.harness.model.size() == 9,
            "Densify Photara device growth budget diverged");
        const auto states = arm.harness.states();
        require(std::all_of(
                    states.begin(), states.end(),
                    [&](const detail::AdamState* state) {
                        return state != nullptr &&
                            state->first.shape()[0] == 9 &&
                            state->second.shape()[0] == 9;
                    }),
            "Densify Photara device growth misaligned Adam rows");
        require_finite(arm.harness.model.means, "Densify Photara produced non-finite means");
        require_finite(
            arm.harness.model.log_scales, "Densify Photara produced non-finite scales");
    }
    {
        auto harness = make_refine_harness(build_model(std::vector<float>(6, 0.F), indexed_means(6)));
        auto stats = detail::make_densification_stats(6, gpu);
        auto stationary = options;
        stationary.dense_recycle_fraction = 0.F;
        stationary.densification_cap = 6;
        const auto means_owner = harness.model.means.storage_ptr();
        const auto moment_owner = harness.means.first.storage_ptr();
        std::mt19937 random(42);
        const auto counts = densification::refine_gaussians(harness.model, stats, 100, 1.F,
            photara::mvs::Vec3f::Zero(), stationary, random, harness.states());
        require(counts.pruned == 0 && counts.grown == 0 &&
                harness.model.means.storage_ptr() == means_owner &&
                harness.means.first.storage_ptr() == moment_owner,
            "Zero-prune Densify Photara needlessly remapped model/Adam storage");
    }
    {
        auto harness = make_refine_harness(build_model(
            {-8.F,-7.F,-6.F,-1.F,0.F,1.F,2.F,3.F}, indexed_means(8, 5)));
        for (auto* state : harness.states()) {
            state->first = Tensor::full(state->first.shape(), 1.F, gpu);
            state->second = Tensor::full(state->second.shape(), 2.F, gpu);
        }
        auto stats = detail::make_densification_stats(8, gpu);
        stats.count = Tensor::full({8}, 10.F, gpu);
        stats.priority = Tensor::full({8}, 10.F, gpu);
        stats.max_screen_radius = Tensor::full({8}, 0.01F, gpu);
        auto recycling = options;
        recycling.prune_opacity = 0.05F;
        recycling.dense_recycle_fraction = 0.25F;
        recycling.densification_cap = 8;
        recycling.grow_stop_iter = 0;
        std::mt19937 random(42);
        const auto counts = densification::refine_gaussians(harness.model, stats, 100, 1.F,
            photara::mvs::Vec3f::Zero(), recycling, random, harness.states());
        require(counts.pruned == 2 && counts.grown == 2 && harness.model.size() == 8,
            "Fused Densify Photara prune/append lost its replacement budget");
        for (auto* state : harness.states()) {
            const auto values = state->first.to_vector();
            const auto width = values.size() / 8;
            require(std::count(values.begin(), values.end(), 0.F) == 4 * width,
                "Fused Densify Photara remap did not clear both parent and child moments");
            require(std::all_of(values.end() - 2 * width, values.end(), [](float v) { return v == 0.F; }),
                "Fused Densify Photara append did not zero child moments");
        }
    }
    }

}

void test_densify_photara_budgeted_selection_and_panorama_sizes() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    const auto vector = [&](std::initializer_list<float> values) {
        return Tensor::from_vector(std::vector<float>(values), {values.size()}, gpu);
    };
    // A high-index replacement must survive, and the most oversized parent
    // must win the one remaining slot even when stored after weaker parents.
    auto selected = densification::select_densify_photara_parents(
        vector({0,0,0,0,1}), vector({1,2,9,3,0}), vector({1,1,1,1,1}), 1, 5, 2);
    require(selected.parents.to_vector_int() == std::vector<int>({2,4}) &&
        selected.replacement == 1 && selected.oversized == 1 && selected.growth == 0,
        "Densify Photara cap must preserve replacements and rank oversize by severity");
    selected = densification::select_densify_photara_parents(
        vector({1,0,0,0,0}), vector({0,3,9,2,1}), {}, 1, 0, 2);
    require(selected.parents.to_vector_int() == std::vector<int>({0,2}),
        "Densify Photara selection must follow scores after permuting parent rows");
    selected = densification::select_densify_photara_parents(
        vector({0,0,0,0,1}), vector({0,0,9,0,0}), vector({1,1,1,1,1}), 1, 5, 5);
    require(selected.parents.numel() == 5 && selected.growth == 3,
        "Densify Photara growth must exclude already selected parents and fill available slots");

    GaussianModel model;
    model.means = Tensor::from_vector(std::vector<float>{
        0,0,2, 0,2,0, 0,0,-2, 2,0,0, 0,0,2, 0,0,2}, {6,3}, gpu);
    std::vector<float> scales(18, std::log(0.1F));
    scales[14] = scales[17] = 0.F; // Long radial axis for rows 4/5.
    model.log_scales = Tensor::from_vector(scales, {6,3}, gpu);
    const float q = std::sqrt(0.5F);
    model.quaternions = Tensor::from_vector(std::vector<float>{
        1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0, q,0,q,0}, {6,4}, gpu);
    const auto sizes = detail::panorama_densification_sizes(
        model, {0,0,0}, 0.5F).to_vector();
    const float expected = std::atan(0.15F) / (30.F * 3.14159265F / 180.F) * 0.5F;
    for (int i = 0; i < 5; ++i)
        require(std::abs(sizes[i] - expected) < 1e-5F,
            "Panorama angular size must be pole/seam invariant and ignore radial elongation");
    require(sizes[5] > 0.5F && sizes[4] < 0.5F,
        "Panorama size must detect rotated tangent elongation");
    model.means = model.means.mul(10.F);
    model.log_scales = model.log_scales.add(std::log(10.F));
    const auto scaled = detail::panorama_densification_sizes(
        model, {0,0,0}, 0.5F).to_vector();
    for (int i = 0; i < 6; ++i)
        require(std::abs(scaled[i] - sizes[i]) < 1e-5F,
            "Panorama angular size must be invariant to scene units");
    auto stats = detail::make_densification_stats(6);
    detail::accumulate_densification_stats(Tensor::full({6}, 1.F, gpu),
        Tensor::full({6}, 1.F, gpu),
        Tensor::from_vector(std::vector<int>(6, 10000), {6}, gpu),
        stats, 1920, 960, true, true, 1.F, 0.5F, {}, 0, {},
        Tensor::from_vector(sizes, {6}, gpu));
    const auto recorded = stats.max_screen_radius.to_vector();
    require(std::abs(recorded[0] - expected) < 1e-5F,
        "Densify Photara statistics must use angular size instead of stretched raster radius");

    TrainingOptions options;
    options.iterations = 30000;
    options.densification_cap = 1000;
    options.progressive_resolution = true;
    require(densification::panorama_progressive_growth_cap(100, 3400, options) == 550 &&
        densification::panorama_progressive_growth_cap(100, 6001, options) == 550 &&
        densification::panorama_progressive_growth_cap(100, 7501, options) == 775 &&
        densification::panorama_progressive_growth_cap(100, 9001, options) == 1000,
        "Panorama must reserve growth until full resolution and release it gradually");
    options.progressive_resolution = false;
    require(densification::panorama_progressive_growth_cap(100, 1, options) == 1000,
        "Full-resolution-only runs must not reserve growth");
    options.progressive_resolution = true;
    options.grow_stop_iter = 5000;
    require(densification::panorama_progressive_growth_cap(100, 1, options) == 1000,
        "Short runs must not strand growth after growth stops");
}

void test_densification_cap_stops_densify_photara_growth() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    GaussianModel model;
    model.means = Tensor::zeros({4, 3}, gpu);
    model.log_scales = Tensor::full({4, 3}, -3.F, gpu);
    model.quaternions = Tensor::from_vector(
        std::vector<float>{1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0}, {4,4}, gpu);
    model.opacity_logits = Tensor::zeros({4,1}, gpu);
    model.sh = Tensor::zeros({4,1,3}, gpu);
    auto harness = make_refine_harness(std::move(model));
    auto stats = detail::make_densification_stats(4);
    stats.gradient = Tensor::full({4}, 1.F, gpu);
    stats.count = Tensor::full({4}, 10.F, gpu);
    stats.view_support = Tensor::full({4}, 2.F, gpu);
    stats.max_screen_radius = Tensor::full({4}, 0.01F, gpu);
    TrainingOptions options;
    options.densification_strategy = DensificationStrategy::densify_photara;
    apply_strategy_defaults(options);
    // This test drives refinements itself and checks the budget arithmetic, so
    // it pins the interval instead of inheriting the preset cadence.
    options.refine_every = 100;
    options.densification_cap = 4;
    options.grow_stop_iter = 10'000;
    std::mt19937 random(42);
    const auto result = densification::DensifyPhotaraStrategy{}.refine(
        harness.model, stats, 600, 1.F, photara::mvs::Vec3f::Zero(),
        options, random, harness.states());
    require(harness.model.size() == 4,
            "densification_cap did not stop Densify Photara from growing past the cap");
    require(result.grown == 0,
            "Densify Photara still scheduled extra splits after hitting densification_cap");
}

void test_adc_recycled_capacity_repairs_oversize() {
    using namespace photara::splat;
    struct ExposedStrategy : densification::AdcPlusStrategy {
        using AdcPlusStrategy::growth_candidates;
    };
    const auto eligible = photara_tensor::Tensor::ones({3}, photara_tensor::Device::CUDA).gt(0.F);
    const auto selected = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.F, 1.F, 0.F}, {3}, photara_tensor::Device::CUDA).gt(0.F);
    const auto candidates = ExposedStrategy().growth_candidates(eligible, selected);
    require(candidates.numel() == 2 &&
                candidates.to(photara_tensor::DataType::Float32).to_vector() ==
                    std::vector<float>({0.F, 2.F}),
            "ADC growth must exclude parents selected by earlier paths");
    for (const bool sampled : {false, true}) {
        GaussianModel model;
        model.means = photara_tensor::Tensor::from_vector(
            std::vector<float>{0,0,0, 0,0,0, 10,0,0}, {3,3}, photara_tensor::Device::CUDA);
        model.log_scales = photara_tensor::Tensor::from_vector(
            std::vector<float>{0,0,0, std::log(2.F),0,std::log(.5F), 0,0,0},
            {3,3}, photara_tensor::Device::CUDA);
        model.quaternions = photara_tensor::Tensor::from_vector(
            std::vector<float>{1,0,0,0, 1,0,0,0, 1,0,0,0}, {3,4}, photara_tensor::Device::CUDA);
        model.opacity_logits = photara_tensor::Tensor::from_vector(
            std::vector<float>{-20,0,0}, {3,1}, photara_tensor::Device::CUDA);
        model.sh = photara_tensor::Tensor::zeros({3,1,3}, photara_tensor::Device::CUDA);
        model.normal_features = photara_tensor::Tensor::zeros({3,3}, photara_tensor::Device::CUDA);
        std::array<detail::AdamState, 6> adam{
            detail::make_adam_state(model.means), detail::make_adam_state(model.log_scales),
            detail::make_adam_state(model.quaternions), detail::make_adam_state(model.opacity_logits),
            detail::make_adam_state(model.sh), detail::make_adam_state(model.normal_features)};
        densification::AdamStates states;
        for (std::size_t i = 0; i < adam.size(); ++i) states[i] = &adam[i];
        auto stats = detail::make_densification_stats(3);
        stats.growth_cap = 3;
        stats.count.fill_(2.F);
        stats.view_support.fill_(2.F);
        stats.gradient.fill_(1.F);
        stats.priority.fill_(1.F);
        stats.max_screen_radius = photara_tensor::Tensor::from_vector(
            std::vector<float>{0,1,0}, {3}, photara_tensor::Device::CUDA);
        if (sampled)
            stats.priority = stats.max_screen_radius.clone();
        TrainingOptions options;
        options.densification_strategy = sampled ? DensificationStrategy::densify_photara : DensificationStrategy::adc_plus;
        options.densification_cap = 8;
        options.iterations = 1000;
        options.grow_stop_iter = 0;
        options.opacity_decay = 0;
        options.densify_oversize_split_fraction = sampled ? 1.F : 0.F;
        const auto counts = ExposedStrategy().refine(
            model, stats, 200, 1.F, photara::mvs::Vec3f::Zero(), options, states);
        require(model.size() == 3 && counts.grown == 1 && counts.pruned == 1,
                "ADC+ recycled refinement must honor the temporary panorama growth cap");
        const auto centers = model.means.to_vector();
        require(centers[0] < -1.F && centers[6] > 1.F && centers[3] == 10.F,
                "ADC must repair the oversized parent before generic replacement at cap");
        for (const auto& state : adam)
            require(state.first.shape()[0] == 3 && state.second.shape()[0] == 3,
                    "ADC topology repair misaligned optimizer rows");
    }
}

void test_adc_plus_split_preserves_covariance() {
    using namespace photara::splat;
    GaussianModel parents;
    parents.means = photara_tensor::Tensor::zeros(
        {1, 3}, photara_tensor::Device::CUDA);
    parents.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(2.F), 0.F, std::log(0.5F)},
        {1, 3}, photara_tensor::Device::CUDA);
    parents.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F},
        {1, 4}, photara_tensor::Device::CUDA);
    parents.opacity_logits = photara_tensor::Tensor::zeros(
        {1, 1}, photara_tensor::Device::CUDA);
    parents.sh = photara_tensor::Tensor::zeros(
        {1, 1, 3}, photara_tensor::Device::CUDA);
    parents.sh_degree = 0;
    GaussianModel children;
    children.means = photara_tensor::Tensor::zeros(
        {1, 3}, photara_tensor::Device::CUDA);
    children.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(2.F), 0.F, std::log(0.5F)},
        {1, 3}, photara_tensor::Device::CUDA);
    children.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F},
        {1, 4}, photara_tensor::Device::CUDA);
    children.opacity_logits = photara_tensor::Tensor::zeros(
        {1, 1}, photara_tensor::Device::CUDA);
    children.sh = photara_tensor::Tensor::zeros(
        {1, 1, 3}, photara_tensor::Device::CUDA);
    children.sh_degree = 0;
    const auto indices = photara_tensor::Tensor::from_vector(
        std::vector<int>{0}, {1}, photara_tensor::Device::CUDA);
    const auto unused_random = photara_tensor::Tensor::zeros(
        {1, 3}, photara_tensor::Device::CUDA);
    const auto screen_sizes = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F}, {1}, photara_tensor::Device::CUDA);

    detail::split_gaussians(
        parents, children, indices, unused_random, screen_sizes,
        detail::SplitMode::adc_covariance, 1.F / 255.F, 0.5F);

    const auto parent_means = parents.means.to_vector();
    const auto child_means = children.means.to_vector();
    const auto parent_scales = parents.log_scales.to_vector();
    const auto child_scales = children.log_scales.to_vector();
    const float k[3]{0.5F, 1.F, 1.F};
    const float scale[3]{2.F, 1.F, 0.5F};
    for (int axis = 0; axis < 3; ++axis) {
        const float offset =
            std::sqrt(1.F - k[axis] * k[axis]) * scale[axis];
        require(
            std::abs(parent_means[axis] + offset) < 1e-5F &&
                std::abs(child_means[axis] - offset) < 1e-5F,
            "ADC+ split must offset only along its major principal axis");
        const float expected_log_scale =
            std::log(scale[axis] * k[axis]);
        require(
            std::abs(parent_scales[axis] - expected_log_scale) < 1e-5F &&
                std::abs(child_scales[axis] - expected_log_scale) < 1e-5F,
            "ADC+ split must preserve its transverse scales");
    }
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) {
            const float covariance =
                0.5F * (parent_means[row] * parent_means[col] +
                        child_means[row] * child_means[col]) +
                (row == col ? std::exp(2.F * parent_scales[row]) : 0.F);
            require(std::abs(covariance -
                        (row == col ? scale[row] * scale[row] : 0.F)) < 1e-5F,
                    "ADC+ split changed the full mixture covariance");
        }
    const float expected_opacity =
        1.F - std::pow(0.5F, std::numbers::sqrt2_v<float> / 2.F);
    const float expected_logit =
        std::log(expected_opacity / (1.F - expected_opacity));
    require(
        std::abs(parents.opacity_logits.to_vector()[0] - expected_logit) <
                1e-5F &&
            std::abs(children.opacity_logits.to_vector()[0] -
                     expected_logit) < 1e-5F,
        "ADC+ split opacity does not match brush's transmittance power");
}

void test_revised_noise_scales_with_scene_units() {
    using namespace photara::splat;
    GaussianModel parents;
    parents.means = photara_tensor::Tensor::zeros(
        {1, 3}, photara_tensor::Device::CUDA);
    parents.log_scales = photara_tensor::Tensor::from_vector(
        std::vector<float>{std::log(2.F), 0.F, std::log(0.5F)},
        {1, 3}, photara_tensor::Device::CUDA);
    parents.quaternions = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F},
        {1, 4}, photara_tensor::Device::CUDA);
    parents.opacity_logits = photara_tensor::Tensor::zeros(
        {1, 1}, photara_tensor::Device::CUDA);
    parents.sh = photara_tensor::Tensor::zeros(
        {1, 1, 3}, photara_tensor::Device::CUDA);
    parents.sh_degree = 0;
    {
        auto noise_model = densification::clone_model(parents);
        noise_model.opacity_logits = photara_tensor::Tensor::full(
            {1, 1}, std::log(0.01F / 0.99F), photara_tensor::Device::CUDA);
        auto scaled_model = densification::clone_model(noise_model);
        scaled_model.log_scales = scaled_model.log_scales + std::log(10.F);
        const auto visible = photara_tensor::Tensor::ones({1}, photara_tensor::Device::CUDA);
        const auto radii = photara_tensor::Tensor::from_vector(
            std::vector<int>{1}, {1}, photara_tensor::Device::CUDA);
        detail::inject_adc_noise(noise_model, visible, 80.F, 1.F, 123, radii, true);
        detail::inject_adc_noise(scaled_model, visible, 80.F, 1.F, 123, radii, true);
        const auto displacement = noise_model.means.to_vector();
        const auto scaled_displacement = scaled_model.means.to_vector();
        float magnitude = 0.F;
        for (int axis = 0; axis < 3; ++axis) {
            magnitude += std::abs(displacement[axis]);
            require(std::abs(scaled_displacement[axis] - 10.F * displacement[axis]) < 1e-4F,
                    "Revised noise must scale linearly with scene units");
        }
        require(magnitude > 1e-6F, "Revised noise test must exercise nonzero motion");
        const auto invisible = photara_tensor::Tensor::zeros({1}, photara_tensor::Device::CUDA);
        detail::inject_adc_noise(noise_model, invisible, 80.F, 1.F, 456, radii, true);
        require(noise_model.means.to_vector() == displacement,
                "Revised noise must leave invisible Gaussians stationary");
    }
}

void test_geometry_regularization(photara_tensor::Device gpu = photara_tensor::Device::CUDA) {
    using namespace photara::splat;
    const std::vector<float> logits{-3.F, 3.F};
    const std::vector<float> scales{-41.F, -2.F, 0.F, -1.F, 0.5F, 2.F};
    GaussianModel model;
    model.means = photara_tensor::Tensor::zeros({2, 3}, gpu);
    model.opacity_logits = photara_tensor::Tensor::from_vector(logits, {2, 1}, gpu);
    model.log_scales = photara_tensor::Tensor::from_vector(scales, {2, 3}, gpu);
    ModelGradients gradients;
    gradients.opacity_logits = photara_tensor::Tensor::full({2, 1}, 0.2F, gpu);
    gradients.log_scales = photara_tensor::Tensor::full({2, 3}, 0.3F, gpu);
    detail::add_geometry_regularization(model, gradients, 0.02F, 0.6F);
    const auto opacity_grad = gradients.opacity_logits.to_vector();
    const auto scale_grad = gradients.log_scales.to_vector();
    constexpr double eps = 1e-3;
    // Both priors are means over the model: `opacity_reg * mean(sigmoid(x))`
    // and `scale_reg * mean(exp(log s))` per axis. The scale prior is
    // linear in the scale itself, so a millimetre splat keeps its data
    // gradient while a metre-wide sheet is pushed down hard, and the prior is
    // skipped entirely at or below the -40 log-scale floor.
    const auto opacity_loss = [](double x) {
        return 0.02 / 2.0 * (1.0 / (1.0 + std::exp(-x)));
    };
    const auto scale_loss = [](double x) {
        return x > -40.0 ? 0.6 / 6.0 * std::exp(x) : 0.0;
    };
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double fd = (opacity_loss(logits[i] + eps) - opacity_loss(logits[i] - eps)) / (2 * eps);
        require(std::abs(opacity_grad[i] - 0.2 - fd) < 1e-6,
                "Opacity prior gradient disagrees with mean(sigmoid(x))");
    }
    for (std::size_t i = 0; i < scales.size(); ++i) {
        const double fd = (scale_loss(scales[i] + eps) - scale_loss(scales[i] - eps)) / (2 * eps);
        require(std::abs(scale_grad[i] - 0.3 - fd) < 1e-6,
                "Scale prior gradient disagrees with mean(exp(log s)) under the floor");
    }
    detail::add_geometry_regularization(model, gradients, 0.F, 0.F);
    require(gradients.opacity_logits.to_vector() == opacity_grad &&
                gradients.log_scales.to_vector() == scale_grad,
            "Disabled geometry priors changed data gradients");
}

// EMC consumes the error evidence directly and ADC+ keeps it beside the
// gradient score, so the two statistics have to accumulate independently.
void test_image_error_statistics_are_independent() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    auto stats = detail::make_densification_stats(2);
    const auto gradient = Tensor::from_vector(std::vector<float>{.003F, .001F}, {2}, gpu);
    const auto visible = Tensor::ones({2}, gpu);
    const auto radii = Tensor::from_vector(std::vector<int>{1,1}, {2}, gpu);
    const auto errors = Tensor::from_vector(std::vector<float>{.1F, 100.F}, {2}, gpu);
    for (const int view : {0, 1})
        detail::accumulate_densification_stats(
            gradient, visible, radii, stats, 100, 100, true, true,
            1.F, .5F, gradient, view, errors);
    require(stats.gradient.to_vector() == gradient.to_vector(),
            "Image error must not replace the legacy maximum gradient");
    require(stats.image_error.to_vector() == std::vector<float>({.2F, 200.F}),
            "Image error must accumulate independently across observations");
}

void test_emc_long_axis_split_math() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    auto model = make_default_refine_model(std::vector<float>(12, 0.5F));
    auto scales = model.log_scales.to_vector();
    scales[0] = std::log(0.001F);
    scales[1] = std::log(0.05F);
    scales[2] = std::log(0.002F);
    model.log_scales = Tensor::from_vector(scales, {4, 3}, gpu);
    model.opacity_logits = Tensor::zeros({4, 1}, gpu);

    GaussianModel children;
    children.means = model.means.clone();
    children.log_scales = model.log_scales.clone();
    children.opacity_logits = model.opacity_logits.clone();
    children.quaternions = model.quaternions.clone();
    const auto indices =
        Tensor::from_vector(std::vector<int>{0}, {1}, gpu);
    const auto noise =
        Tensor::from_vector(std::vector<float>{0.3F, 0.2F, 0.7F}, {1, 3}, gpu);
    const auto screens = Tensor::zeros({1}, gpu);
    photara::splat::detail::split_gaussians(
        model, children, indices, noise, screens,
        photara::splat::detail::SplitMode::long_axis, 1e-3F, 0.F, 0.5F);

    const auto parent_means = model.means.to_vector();
    const auto child_means = children.means.to_vector();
    // Identity rotation: the offset stays on the local Y (major) axis and is
    // half the major scale (0.5 * 0.05).
    require(std::fabs(parent_means[1] - (-0.025F)) < 1e-6F &&
                std::fabs(child_means[1] - 0.025F) < 1e-6F &&
                std::fabs(parent_means[0]) < 1e-6F &&
                std::fabs(child_means[2]) < 1e-6F,
            "EMC long-axis split offset left the major axis");
    const auto parent_scales = model.log_scales.to_vector();
    const auto child_scales = children.log_scales.to_vector();
    require(std::fabs(parent_scales[0] - std::log(0.001F * 0.85F)) < 1e-5F &&
                std::fabs(parent_scales[1] - std::log(0.05F * 0.5F)) < 1e-5F &&
                std::fabs(parent_scales[2] - std::log(0.002F * 0.85F)) < 1e-5F,
            "EMC parent scale shrink does not follow 0.5/0.85");
    require(std::fabs(child_scales[1] - parent_scales[1]) < 1e-6F,
            "EMC child scale diverged from the parent");
    // a' = k / (1 + (1-a) + ...): with a = 0.5, k = 0.5 -> 1/3.
    const auto parent_opacity = model.opacity_logits.to_vector();
    const auto child_opacity = children.opacity_logits.to_vector();
    require(std::fabs(parent_opacity[0] - std::log(0.5F)) < 1e-4F &&
                std::fabs(child_opacity[0] - std::log(0.5F)) < 1e-4F,
            "EMC opacity mapping does not match the scheduled k factor");
}

void test_emc_refine_relocates_and_grows() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    auto model = make_default_refine_model(std::vector<float>(12, 0.5F));
    auto logits = model.opacity_logits.to_vector();
    logits[0] = -4.F;  // sigmoid -> 0.018, below the prune threshold.
    model.opacity_logits = Tensor::from_vector(logits, {4, 1}, gpu);
    auto harness = make_refine_harness(std::move(model));
    auto stats = make_default_refine_stats();
    stats.image_error = Tensor::from_vector(
        std::vector<float>{0.2F, 0.4F, 0.8F, 0.F}, {4}, gpu);
    stats.priority = Tensor::zeros({4}, gpu);
    TrainingOptions options;
    options.densification_strategy = DensificationStrategy::emc;
    options.densification_cap = 10;
    options.densify_growth_factor = 2.F;
    options.densify_oversize_split_fraction = 0.F;
    options.densify_score_power = 1.F;
    options.prune_opacity = 0.1F;
    std::mt19937 random(42);
    const auto result = densification::refine_emc(
        harness.model, stats, 600, options, random, harness.states());
    // Target count is floor(2 * 4) = 8, but only two rows carry positive
    // error score, and the draws are without replacement.
    require(result.grown == 2,
            "EMC growth must draw unique error-scored parents");
    require(result.pruned == 0,
            "EMC relocation must not remove rows");
    require(harness.model.size() == 6,
            "EMC count changed by something other than its growth budget");
    for (const auto* state : harness.states())
        require(state->first.shape()[0] == 6 && state->second.shape()[0] == 6,
                "EMC topology and Adam rows diverged");
    require_finite(harness.model.means, "EMC produced non-finite means");
    require_finite(harness.model.log_scales,
                   "EMC produced non-finite scales");

    // A dead row was recycled in place through a parent with real error
    // evidence: its opacity must now follow the scheduled split factor.
    const auto recycled = harness.model.opacity_logits.to_vector();
    const float k = 0.5F + 0.1F * std::min(1.F, 600.F / 15'000.F);
    const float mapped = k / (2.F - k);  // parent logit 0 -> exp(-l) = 1.
    require(std::fabs(recycled[0] -
                      std::log(mapped / (1.F - mapped))) < 1e-4F,
            "EMC did not recycle the dead row in place");
}

void test_emc_revised_noise_gates_and_scales() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    auto model = make_default_refine_model(std::vector<float>(12, 0.F));
    auto logits = model.opacity_logits.to_vector();
    // Row 0: opacity 0.5, the (1-a)^150 gate vanishes -> no movement.
    // Row 1: opacity ~0.01 -> active gate, reachable exploration.
    logits[0] = 0.F;
    logits[1] = std::log(0.01F / 0.99F);
    model.opacity_logits = Tensor::from_vector(logits, {4, 1}, gpu);
    const auto before = model.means.to_vector();
    const auto radii =
        Tensor::from_vector(std::vector<int>{1, 1, 1, 1}, {4}, gpu);
    photara::splat::detail::inject_emc_noise(model, radii, 80.F, 7U);
    const auto after = model.means.to_vector();
    require(std::fabs(after[0] - before[0]) < 1e-7F &&
                std::fabs(after[1] - before[1]) < 1e-7F &&
                std::fabs(after[2] - before[2]) < 1e-7F,
            "EMC revised noise moved a half-opaque splat");
    const float dx = std::fabs(after[3] - before[3]);
    const float dy = std::fabs(after[4] - before[4]);
    const float dz = std::fabs(after[5] - before[5]);
    // Row 1 carries 1e-3 scales (sqrt -> 0.0316) and noise_lr <= 1, so a
    // per-axis displacement near the local scale means broken math.
    require((dx + dy + dz) > 1e-12F && dx < 1.F && dy < 1.F && dz < 1.F,
            "EMC revised noise ignored the low-opacity gate or scale axes");
    require_finite(model.means, "EMC revised noise produced non-finite means");
}

void test_effective_rank_regularizer(photara_tensor::Device device) {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    const std::vector<float> scales{-2.F, -4.F, -6.F, -2.F, -2.F, -9.F, -2.F, -2.F, -2.F};
    GaussianModel model;
    model.means = Tensor::zeros({3, 3}, device);
    model.log_scales = Tensor::from_vector(scales, {3, 3}, device);
    model.quaternions = Tensor::from_vector(std::vector<float>{1,0,0,0, 1,0,0,0, 1,0,0,0}, {3, 4}, device);
    ModelGradients gradients;
    gradients.log_scales = Tensor::zeros_like(model.log_scales);
    gradients.quaternions = Tensor::zeros_like(model.quaternions);
    detail::apply_shape_regularizers(model, gradients, 0.F, 0.F, 0.F);
    for (float g : gradients.log_scales.to_vector()) require(g == 0.F, "disabled rank penalty changed gradient");
    constexpr float weight = 0.001F;
    detail::apply_shape_regularizers(model, gradients, weight, 0.F, 0.F);
    const auto g = gradients.log_scales.to_vector();
    const auto loss = [](std::vector<float> v) {
        double sum = 0, entropy = 0;
        for (int i=0; i<3; ++i) sum += std::exp(2.0 * v[i]);
        for (int i=0; i<3; ++i) {
            const double p = std::exp(2.0 * v[i]) / sum;
            entropy -= p * std::log(p);
        }
        return double(weight) * std::max(-std::log(std::exp(entropy) - 0.99999), 0.0);
    };
    for (int axis=0; axis<3; ++axis) {
        auto up = scales, down = scales;
        up[axis] += 0.001F; down[axis] -= 0.001F;
        const double fd = (loss(up) - loss(down)) / 0.002;
        require(std::isfinite(g[axis]) && std::abs(fd-g[axis]) < 1e-5,
            "effective-rank gradient differs from finite differences");
    }
    require(g[0] > 0.F && g[1] < 0.F, "rank penalty does not suppress needle shape");
    for (int i=3; i<9; ++i) require(std::abs(g[i]) < 1e-7F, "rank penalty altered plane or sphere");
    require(model.log_scales.to_vector() == scales, "rank regularizer directly changed scales");
    // A very thin planar splat can have rank near two and an extreme axis ratio.
    // The independent ratio penalty must still act, smoothly and only above threshold.
    auto ratio_scales = scales;
    ratio_scales[4] = -2.2F;
    model.log_scales = Tensor::from_vector(ratio_scales, {3, 3}, device);
    gradients.log_scales = Tensor::zeros_like(model.log_scales);
    detail::apply_shape_regularizers(model, gradients, 0.F, 0.F, 0.F, 0.002F, 100.F);
    const auto ratio_grad = gradients.log_scales.to_vector();
    const float excess = 7.F - std::log(100.F);
    require(std::abs(ratio_grad[3] - 0.002F * excess) < 1e-7F &&
        std::abs(ratio_grad[5] + 0.002F * excess) < 1e-7F && ratio_grad[4] == 0.F,
        "axis-ratio gradient did not penalize extreme planar splat");
    for (int i : {0, 1, 2, 6, 7, 8})
        require(ratio_grad[i] == 0.F, "axis-ratio penalty affected splat below threshold");
    const auto ratio_loss = [](float longest, float shortest) {
        const double e = std::max(double(longest) - shortest - std::log(100.0), 0.0);
        return 0.001 * e * e;
    };
    const double fd = (ratio_loss(-1.999F, -9.F) - ratio_loss(-2.001F, -9.F)) / 0.002;
    require(std::abs(ratio_grad[3] - fd) < 1e-6, "soft ratio gradient differs from finite differences");
    require(model.log_scales.to_vector() == ratio_scales, "soft ratio penalty hard-clamped scales");
    gradients.log_scales = Tensor::zeros_like(model.log_scales);
    detail::apply_shape_regularizers(model, gradients, 0.F, 0.F, 0.F, 0.002F, 10000.F);
    for (float value : gradients.log_scales.to_vector())
        require(value == 0.F, "axis-ratio threshold does not control penalty");

}

void test_screen_size_constraint(photara_tensor::Device device) {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    GaussianModel model;
    model.means = Tensor::zeros({3, 3}, device);
    const std::vector<float> before{-1.F,-2.F,-3.F, -1.F,-2.F,-3.F, -1.F,-2.F,-3.F};
    model.log_scales = Tensor::from_vector(before, {3, 3}, device);
    const auto radii = Tensor::from_vector(std::vector<int>{0,20,80}, {3}, device);
    detail::apply_oversize_penalty(model, radii, .01F, .3F, .5F, .01F);
    const auto actual = model.log_scales.to_vector();
    for (int i = 0; i < 9; ++i) {
        const float expected = before[i] - (i < 6 ? 0.F :
            .01F * .5F * std::log2(.8F / .3F) * std::exp(2.F * (before[i] + 1.F)));
        require(std::abs(actual[i] - expected) < 1e-6F, "Screen-size constraint differs from its axis-weighted update");
    }
    detail::apply_oversize_penalty(model, radii, .01F, 0.F, .5F, .01F);
    require(model.log_scales.to_vector() == actual, "Disabled screen-size limit changed scales");
}

void test_emc_regularizers_match_finite_differences(
    photara_tensor::Device gpu = photara_tensor::Device::CUDA, float k_erank = 0.0021F) {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    auto model = make_default_refine_model(std::vector<float>(12, 0.F));
    auto scales = model.log_scales.to_vector();
    // Distinct axes keep the minimum-eigenvalue term differentiable.
    // Rows 1/2 have rank above two, so only the flatness term is active.
    scales[0] = std::log(0.01F);   scales[1] = std::log(0.001F);
    scales[2] = std::log(0.0001F);
    scales[3] = std::log(0.01F);   scales[4] = std::log(0.008F);
    scales[5] = std::log(0.006F);
    scales[6] = std::log(0.01F);   scales[7] = std::log(0.009F);
    scales[8] = std::log(0.008F);
    scales[9] = std::log(0.02F);   scales[10] = std::log(0.0002F);
    scales[11] = std::log(0.00002F);
    model.log_scales = Tensor::from_vector(scales, {4, 3}, gpu);
    auto quats = model.quaternions.to_vector();
    for (int component = 0; component < 4; ++component)
        quats[component] *= 0.8F;  // non-unit norm row 0.
    model.quaternions = Tensor::from_vector(quats, {4, 4}, gpu);

    constexpr float k_s3 = 0.0007F;
    constexpr float k_quat = 0.0173F;
    ModelGradients gradients;
    auto scale_storage = Tensor::zeros({6, 3}, gpu);
    auto quat_storage = Tensor::zeros({6, 4}, gpu);
    gradients.log_scales = scale_storage.slice(0, 1, 5);
    gradients.quaternions = quat_storage.slice(0, 1, 5);
    photara::splat::detail::apply_shape_regularizers(
        model, gradients, k_erank, k_s3, k_quat);
    const auto scale_grad = gradients.log_scales.to_vector();
    const auto quat_grad = gradients.quaternions.to_vector();
    const auto host_scales = model.log_scales.to_vector();
    const auto host_quats = model.quaternions.to_vector();

    const auto host_loss = [&](const std::size_t row,
                               const std::vector<float>& ls_override,
                               const std::vector<float>& quat_override) {
        // Double precision: near-degenerate rows carry r - c ~ 1e-3, and a
        // float host cannot resolve finite differences through that
        // subtraction (the perturbation is below one ulp of r).
        double loss = 0.0;
        double largest = ls_override[3 * row];
        for (int axis = 1; axis < 3; ++axis)
            largest = std::max<double>(
                largest, ls_override[3 * row + axis]);
        double x[3]{};
        for (int axis = 0; axis < 3; ++axis)
            x[axis] = std::exp(
                2.0 * (ls_override[3 * row + axis] - largest));
        const double sum = x[0] + x[1] + x[2];
        const double p1 = std::max({x[0], x[1], x[2]}) / sum;
        const double p3 = std::max(
            std::min({x[0], x[1], x[2]}) / sum, 1e-30);
        const double p2 = std::max(1.0 - p1 - p3, 1e-30);
        const double entropy = -(
            p1 * std::log(p1) + p2 * std::log(p2) + p3 * std::log(p3));
        const double rank = std::exp(entropy);
        loss += static_cast<double>(k_erank) * std::max(
            -std::log(std::max(rank - 0.99999, 1e-12)), 0.0);
        loss += static_cast<double>(k_s3) * p3;
        const double norm = std::sqrt(
            static_cast<double>(quat_override[4 * row]) *
                quat_override[4 * row] +
            static_cast<double>(quat_override[4 * row + 1]) *
                quat_override[4 * row + 1] +
            static_cast<double>(quat_override[4 * row + 2]) *
                quat_override[4 * row + 2] +
            static_cast<double>(quat_override[4 * row + 3]) *
                quat_override[4 * row + 3]);
        loss += static_cast<double>(k_quat) *
            (norm - 1.0 - std::log(std::max(norm, 1e-12)));
        return loss;
    };

    const float eps = 1e-4F;
    for (std::size_t row = 0; row < 4; ++row) {
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<float> up = host_scales;
            std::vector<float> down = host_scales;
            up[3 * row + axis] += eps;
            down[3 * row + axis] -= eps;
            const double fd =
                (host_loss(row, up, host_quats) -
                 host_loss(row, down, host_quats)) / (2.F * eps);
            const float kernel = scale_grad[3 * row + axis];
            if (!(std::fabs(fd - kernel) < 2e-4 + 0.05 * std::fabs(fd)))
                std::cerr << "Shape gradient row=" << row << " axis=" << axis
                          << " device=" << static_cast<int>(gpu) << " rank_weight=" << k_erank
                          << " finite_difference=" << fd << " actual=" << kernel << '\n';
            require(std::fabs(fd - kernel) < 2e-4 + 0.05 * std::fabs(fd),
                    "EMC erank/scale gradient diverged from host math");
        }
        for (int component = 0; component < 4; ++component) {
            std::vector<float> up = host_quats;
            std::vector<float> down = host_quats;
            up[4 * row + component] += eps;
            down[4 * row + component] -= eps;
            const double fd =
                (host_loss(row, host_scales, up) -
                 host_loss(row, host_scales, down)) / (2.F * eps);
            const float kernel = quat_grad[4 * row + component];
            require(std::fabs(fd - kernel) < 2e-4 + 0.05 * std::fabs(fd),
                    "EMC quaternion regularizer gradient diverged");
        }
    }
}

void test_vulkan_adc_fused() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    using namespace photara::splat;
    using photara_tensor::Tensor;
    using photara_tensor::Device;
    constexpr std::size_t n = 257;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> refine(n), visible(n), geometry(n), error(n), screen(n);
    std::vector<int> radii(n);
    for (std::size_t i = 0; i < n; ++i) {
        refine[i] = i % 11 == 0 ? nan : i % 13 == 0 ? inf : float(int(i % 17) - 4) * .1F;
        visible[i] = float(int(i % 3) - 1);
        radii[i] = int(i % 9) - 2;
        geometry[i] = i % 7 == 0 ? nan : float(int(i % 19) - 3) * .03F;
        error[i] = i % 5 == 0 ? inf : float(int(i % 23) - 2) * .01F;
        screen[i] = float(i % 12) * .09F;
    }
    const auto fields = [](detail::DensificationStats& s) {
        return std::array<Tensor*, 6>{&s.gradient, &s.count, &s.max_screen_radius,
            &s.priority, &s.geometry_gradient, &s.image_error};
    };
    for (unsigned scenario = 0; scenario < 6; ++scenario) {
        std::array<std::vector<float>, 6> expected;
        for (unsigned k = 0; k < 6; ++k) expected[k].assign(n, .1F * (k + 1));
        const bool maximum = scenario % 2 == 0;
        const bool require_visibility = scenario % 3 != 0;
        const bool optional = scenario >= 3;
        const float power = scenario % 3 == 0 ? .5F : scenario % 3 == 1 ? 1.F : 2.F;
        const float threshold = scenario % 2 == 0 ? .25F : 0.F;
        constexpr unsigned repeats = 13; // Cross multiple encoder-ring wraps.
        for (unsigned repeat = 0; repeat < repeats; ++repeat) {
            for (std::size_t i = 0; i < n; ++i) {
                if (radii[i] <= 0 || (require_visibility && visible[i] <= 0.F)) continue;
                const float raw = std::isfinite(refine[i]) ? std::max(refine[i], 0.F) : 0.F;
                const float weight = power == 1.F ? raw : std::pow(raw, power);
                expected[0][i] = maximum ? std::max(expected[0][i], weight) : expected[0][i] + weight;
                expected[1][i] += 1.F;
                const float size = optional ? screen[i] : radii[i] / 1276.F;
                expected[2][i] = std::max(expected[2][i], size);
                expected[3][i] += threshold > 0.F
                    ? std::log2(std::max(size / threshold, 1.F)) : weight * (1.F + size);
                if (optional && std::isfinite(geometry[i]))
                    expected[4][i] = std::max(expected[4][i], geometry[i]);
                if (optional && std::isfinite(error[i])) expected[5][i] += std::max(error[i], 0.F);
            }
        }
        for (auto device : {Device::CUDA, Device::Vulkan}) {
            auto stats = detail::make_densification_stats(n, device);
            auto output = fields(stats);
            for (unsigned k = 0; k < output.size(); ++k)
                *output[k] = Tensor::full({n + 6}, .1F * (k + 1), device).slice(0, 3, n + 3);
            const auto upload = [device]<class T>(const std::vector<T>& values) {
                std::vector<T> padded(n + 6);
                std::copy(values.begin(), values.end(), padded.begin() + 3);
                return Tensor::from_vector(padded, {n + 6}, device).slice(0, 3, n + 3);
            };
            const auto r = upload(refine);
            const auto v = require_visibility || device == Device::CUDA ? upload(visible) : Tensor{};
            const auto radius = upload(radii);
            const auto g = optional ? upload(geometry) : Tensor{};
            const auto e = optional ? upload(error) : Tensor{};
            const auto s = optional ? upload(screen) : Tensor{};
            for (unsigned repeat = 0; repeat < repeats; ++repeat)
                detail::accumulate_densification_stats(r, v, radius, stats,
                    1920, 1276, maximum, require_visibility, power, threshold, g, -1, e, s);
            for (unsigned k = 0; k < output.size(); ++k) {
                const auto actual = output[k]->to_vector();
                for (std::size_t i = 0; i < n; ++i)
                    require(std::isfinite(actual[i]) && std::abs(actual[i] - expected[k][i]) <
                        2e-5F * std::max(1.F, std::abs(expected[k][i])),
                        "ADC statistics differ from independent host reference");
            }
        }
    }
    const auto pcg = [](std::uint32_t value) {
        const std::uint32_t state = value * 747796405u + 2891336453u;
        const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    };
    std::vector<float> means((n + 2) * 3, .25F), logits(n), visibility(n);
    for (std::size_t i = 0; i < n; ++i) {
        logits[i] = std::array<float, 6>{-12.F, -5.F, -2.F, 0.F, 6.F, 30.F}[i % 6];
        visibility[i] = i % 11 == 0 ? nan : float(int(i % 3) - 1);
    }
    auto storage = Tensor::from_vector(means, {n + 2, 3}, Device::Vulkan);
    GaussianModel model;
    model.means = storage.slice(0, 1, n + 1);
    model.opacity_logits = Tensor::from_vector(logits, {n, 1}, Device::Vulkan);
    const auto v = Tensor::from_vector(visibility, {n}, Device::Vulkan);
    const auto original_buffer = photara_tensor::vulkan::buffer_view(model.means);
    for (unsigned step = 0; step < 17; ++step) {
        const unsigned seed = step == 0 ? 0xffffffffu : 42u + step;
        const float cap = step == 8 ? 0.F : .03F;
        detail::inject_adc_noise(model, v, .07F, cap, seed);
        const auto random01 = [&](std::uint32_t index) {
            return float(pcg(seed ^ pcg(index + 1u)) >> 8u) / 16777216.F;
        };
        for (std::size_t i = 0; i < n; ++i) {
            if (!(visibility[i] > 0.F)) continue;
            const float opacity = 1.F / (1.F + std::exp(-logits[i]));
            const float weight = std::pow(1.F - opacity, 150.F) * .07F;
            for (unsigned axis = 0; axis < 3; ++axis) {
                const std::uint32_t index = static_cast<std::uint32_t>(3 * i + axis);
                const float sample = std::sqrt(-2.F * std::log(std::max(random01(index * 2u), 1e-7F))) *
                    std::cos(6.28318530718F * random01(index * 2u + 1u));
                means[3 * (i + 1) + axis] += std::clamp(sample * weight, -cap, cap);
            }
        }
    }
    const auto actual = storage.to_vector();
    for (std::size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - means[i]) < 2e-5F,
                "Fused ADC noise differs from PCG host reference or modifies sentinel rows");
    const auto updated_buffer = photara_tensor::vulkan::buffer_view(model.means);
    require(updated_buffer.buffer == original_buffer.buffer && updated_buffer.offset == original_buffer.offset,
            "Fused ADC noise replaced the means allocation");
    std::cout << "CUDA/Vulkan ADC statistics and Vulkan fused noise tests passed\n";
#endif
}

void test_densify_statistics_and_oversize_weights() {
    using namespace photara::splat;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    const auto visible = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 1.F}, {2}, gpu);
    const auto radii = photara_tensor::Tensor::from_vector(
        std::vector<int>{1, 1}, {2}, gpu);
    auto support_stats = detail::make_densification_stats(2);
    const auto one_visible = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F}, {2}, gpu);
    // Photara keeps the largest contributing Brush score in a refinement
    // window even when the priority buffer tracks projected size.
    auto replacement = detail::make_densification_stats(2);
    for (float score : {0.25F, 0.5F, 0.125F}) {
        const auto weights = photara_tensor::Tensor::from_vector(
            std::vector<float>{score, 1.F}, {2}, gpu);
        detail::accumulate_densification_stats(
            weights, one_visible, radii, replacement, 100, 100, true, true, 1.F, 0.005F);
    }
    require(replacement.count.to_vector() == std::vector<float>({3.F, 0.F}) &&
            replacement.gradient.to_vector() == std::vector<float>({0.5F, 0.F}) &&
            replacement.priority.to_vector() == std::vector<float>({3.F, 0.F}) &&
            replacement.max_screen_radius.to_vector() == std::vector<float>({0.01F, 0.F}),
            "Photara lost contribution-filtered Brush scores or oversize statistics");
    for (int repeat = 0; repeat < 3; ++repeat)
        detail::accumulate_densification_stats(
            visible, visible, radii, support_stats, 100, 100,
            false, true, 1.F, 0.F, {}, 7);
    require(support_stats.view_support.to_vector() ==
                std::vector<float>({1.F, 1.F}),
            "Repeated training camera must not qualify as multi-view support");
    detail::accumulate_densification_stats(
        visible, one_visible, radii, support_stats, 100, 100,
        false, true, 1.F, 0.F, {}, 8);
    require(support_stats.view_support.to_vector() ==
                std::vector<float>({2.F, 1.F}) &&
                support_stats.count.to_vector() == std::vector<float>({4.F, 3.F}),
            "Only contributing distinct cameras qualify; score denominator stays per-step");
    auto oversize_stats = detail::make_densification_stats(2);
    for (const auto& radius : {std::vector<int>{20, 20}, std::vector<int>{1, 20}}) {
        detail::accumulate_densification_stats(
            visible, visible, photara_tensor::Tensor::from_vector(radius, {2}, gpu),
            oversize_stats, 100, 100, false, true, 1.F, 0.1F);
    }
    const auto oversize_evidence = oversize_stats.priority.to_vector();
    require(std::abs(oversize_evidence[0] - 1.F) < 1e-5F &&
                std::abs(oversize_evidence[1] - 2.F) < 1e-5F,
            "Densify Photara oversize budget must prefer repeated support over one close view");
    const auto sh_prior = photara_tensor::Tensor::ones({2, 2, 3}, gpu);
    auto sh_gradient = photara_tensor::Tensor::full({2, 2, 3}, 0.2F, gpu);
    detail::add_sh_regularization(sh_prior, sh_gradient, 0.3F);
    const auto regularized = sh_gradient.to_vector();
    for (std::size_t i = 0; i < regularized.size(); ++i)
        require(std::abs(regularized[i] - (i % 6 < 3 ? 0.2F : 0.3F)) < 1e-6F,
                "SH prior must preserve DC and normalize over non-DC coefficients");
    const auto scores = photara_tensor::Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 4.F}, {3}, gpu);
    const auto screens = photara_tensor::Tensor::from_vector(
        std::vector<float>{0.6F, 0.1F, 0.9F}, {3}, gpu);
    const auto weights = detail::densify_oversize_weights(
        scores, screens, 0.3F, 1.F);
    const auto w = weights.to_vector();
    require(
        w[0] > 0.F && w[1] == 0.F && w[2] > w[0],
        "oversize weights should rank only rows above the screen cap");
}

void test_densification_strategies_and_dense_bypass() {
    using namespace photara;
    require(
        splat::TrainingOptions{}.densification_strategy ==
            splat::DensificationStrategy::densify_photara,
        "Densify Photara is no longer the default densification strategy");
    require(
        static_cast<int>(splat::DensificationStrategy::densify_photara) == 0 &&
            static_cast<int>(splat::DensificationStrategy::adc_plus) == 1 &&
            static_cast<int>(splat::DensificationStrategy::dense_adaptive) ==
                2,
        "Densification strategy indices no longer match the project encoding");
    require(
        splat::TrainingOptions{}.adam_epsilon == 1e-15F,
        "ADC+ Adam epsilon no longer matches Brush");

    std::vector<float> splat_points;
    for (const float value : {
             -100.F, 0.F, 1.F, 2.F, 3.F, 4.F,
             5.F, 6.F, 7.F, 8.F, 100.F})
        splat_points.insert(
            splat_points.end(), {value, 2.F * value, 3.F * value});
    const auto splat_bounds =
        splat::densification::splat_scene_geometry(splat_points);
    require(
        (splat_bounds.center - mvs::Vec3f(4.F, 8.F, 12.F)).norm() <
                1e-6F &&
            std::abs(splat_bounds.scale - 16.F) < 1e-6F &&
            std::abs(splat_bounds.maximum_extent - 12.F) < 1e-6F,
        "ADC+ percentile bounds no longer match Brush");
    const auto fallback_bounds =
        splat::densification::splat_scene_geometry({});
    require(
        fallback_bounds.center.isZero() &&
            fallback_bounds.scale == 2.F &&
            fallback_bounds.maximum_extent == 1.F,
        "ADC+ bounds fallback no longer matches Brush");

    const auto root = std::filesystem::temp_directory_path() /
                      "photara_densification_test";
    std::filesystem::create_directories(root);
    const auto image_path = root / "frame.png";
    io::save_rgb_png(
        io::RgbImage{32, 32, std::vector<std::uint8_t>(32 * 32 * 3, 128)},
        image_path);
    mvs::MvsScene scene;
    mvs::MvsView view;
    view.id = 0;
    view.path = image_path;
    view.width = view.src_width = 32;
    view.height = view.src_height = 32;
    view.fx = view.fy = view.src_fx = view.src_fy = 20.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 15.5F;
    scene.views.push_back(view);
    view.id = 1;
    view.pose.C.x() = 0.1;
    scene.views.push_back(view);
    for (const float x : {-1.F, 1.F}) {
        mvs::DensePoint point;
        point.position = mvs::Vec3f(x, 0.F, 2.F);
        point.normal = mvs::Vec3f::UnitZ();
        point.color = mvs::Vec3f::Constant(0.5F);
        point.views = {0};
        scene.dense_cloud.points.push_back(point);
    }
    splat::TrainingOptions options;
    options.iterations = 3;
    options.sh_degree = 0;
    options.use_mvs_depth = false;
    options.use_mvs_normals = false;
    options.input_is_dense = false;
    options.maximum_scale_fraction = 1.F;
    options.densification_cap = 8;
    options.refine_start_iter = 1;
    options.refine_stop_iter = 3;
    options.refine_every = 2;
    options.densify_gradient_threshold = -1.F;
    options.densify_select_fraction = 1.F;
    options.log_interval = 1;
    // Toy schedule: the default cutoff is half the run, which is inside the
    // first refinement at this scale, so pin it to the refine window.
    options.grow_stop_iter = options.refine_stop_iter;
    for (const auto strategy : {
             splat::DensificationStrategy::adc_plus,
             splat::DensificationStrategy::densify_photara}) {
        options.densification_strategy = strategy;
        unsigned progress_steps = 0;
        const auto model = splat::Trainer(options).train(
            scene, [&](const splat::TrainingProgress& progress) {
                ++progress_steps;
                require(
                    std::isfinite(progress.opacity_mean) &&
                        std::isfinite(progress.opacity_gradient_mean),
                    "progress callback received non-finite opacity stats "
                    "across a densify step");
                return true;
            });
        require(
            progress_steps == options.iterations,
            "progress callback skipped a densify logging iteration");
        require(
            !model.filter_3d.is_valid(),
            "appearance-only sparse 3DGS unexpectedly enabled filter_3d");
        require(
            model.size() > scene.dense_cloud.points.size(),
            strategy == splat::DensificationStrategy::adc_plus
                ? "sparse-input ADC+ did not grow Gaussians"
                : "sparse-input Densify Photara did not grow Gaussians");
        require(model.size() <= options.densification_cap,
                "densification exceeded its hard Gaussian cap");
    }
    // brush ADC+ refines from iteration 200 with no warm-up delay.
    auto splat_schedule = options;
    splat_schedule.iterations = 220;
    splat_schedule.densification_strategy =
        splat::DensificationStrategy::adc_plus;
    splat_schedule.refine_start_iter = 0;
    splat_schedule.refine_stop_iter = 0;
    splat_schedule.refine_every = 0;
    splat_schedule.densify_gradient_threshold = -1.F;
    splat_schedule.densify_select_fraction = 1.F;
    // Same pinning as the toy run above: this schedule only spans one step.
    splat_schedule.grow_stop_iter = splat_schedule.iterations;
    auto full_splat_schedule = splat_schedule;
    full_splat_schedule.iterations = 30'000;
    // The default cutoff follows Brush's proportion: half of the run, which is
    // its 15000 of 30000.
    full_splat_schedule.grow_stop_iter = 0;
    full_splat_schedule.densification_strategy =
        splat::DensificationStrategy::adc_plus;
    splat::apply_strategy_defaults(full_splat_schedule);
    require(full_splat_schedule.grow_stop_iter == 15'000U,
            "ADC+ growth should stop at half of the run by default");
    full_splat_schedule.grow_stop_iter = 0;
    full_splat_schedule.iterations = 10'000;
    splat::apply_strategy_defaults(full_splat_schedule);
    require(full_splat_schedule.grow_stop_iter == 5'000U,
            "ADC+ growth should scale with the run length");
    full_splat_schedule.iterations = 30'000;
    full_splat_schedule.grow_stop_iter = 0;
    splat::apply_strategy_defaults(full_splat_schedule);
    require(
        splat::densification::is_refinement_iteration(
            28'400, full_splat_schedule),
        "ADC+ stopped before Brush's final 30k refinement");
    require(
        !splat::densification::is_refinement_iteration(
            28'600, full_splat_schedule) &&
            !splat::densification::is_refinement_iteration(
                29'800, full_splat_schedule),
        "ADC+ refined after Brush's 95% cutoff");
    auto densify_photara_schedule = full_splat_schedule;
    densify_photara_schedule.densification_strategy = splat::DensificationStrategy::densify_photara;
    splat::apply_strategy_defaults(densify_photara_schedule);
    // Both ADC presets start at step 200 without a warmup. Densify Photara retains its
    // existing stop window; explicit schedule overrides remain supported.
    require(
        !splat::densification::is_refinement_iteration(100, densify_photara_schedule) &&
            !splat::densification::is_refinement_iteration(499, densify_photara_schedule),
        "Densify Photara must only refine at multiples of 200 by default");
    require(
        splat::densification::is_refinement_iteration(200, densify_photara_schedule) &&
            splat::densification::is_refinement_iteration(400, densify_photara_schedule) &&
            !splat::densification::is_refinement_iteration(700, densify_photara_schedule),
        "Densify Photara should start at step 200 with no warmup and refine every 200 steps");
    require(
        splat::densification::is_refinement_iteration(24'000, densify_photara_schedule),
        "Densify Photara should keep densifying until max(14000, N-2500)");
    require(
        !splat::densification::is_refinement_iteration(28'400, densify_photara_schedule),
        "Densify Photara should stop densify at max(14000, N-2500)");
    require(densify_photara_schedule.densify_screen_threshold == 0.5F,
            "Densify Photara oversized screen threshold should match Brush");
    auto emc_schedule = full_splat_schedule;
    emc_schedule.densification_strategy =
        splat::DensificationStrategy::emc;
    splat::apply_strategy_defaults(emc_schedule);
    require(emc_schedule.densify_growth_factor == 1.05F &&
                emc_schedule.densify_oversize_split_fraction == 0.15F,
            "EMC preset lost its fixed-budget growth controls");
    require(!splat::densification::is_refinement_iteration(
                    400, emc_schedule) &&
                !splat::densification::is_refinement_iteration(
                    500, emc_schedule) &&
                splat::densification::is_refinement_iteration(
                    600, emc_schedule) &&
                splat::densification::is_refinement_iteration(
                    700, emc_schedule),
            "EMC does not follow its start-500 every-100 cadence");
    require(
        splat::densification::is_refinement_iteration(24'000, emc_schedule),
        "EMC stopped refining before the 75% mark");
    auto overridden_schedule = densify_photara_schedule;
    overridden_schedule.refine_start_iter = 500;
    overridden_schedule.refine_every = 100;
    require(!splat::densification::is_refinement_iteration(400, overridden_schedule) &&
                splat::densification::is_refinement_iteration(600, overridden_schedule) &&
                splat::densification::is_refinement_iteration(700, overridden_schedule),
            "Explicit refinement schedule overrides must remain effective");
    const auto splat_schedule_model =
        splat::Trainer(splat_schedule).train(scene);
    require(
        splat_schedule_model.size() > scene.dense_cloud.points.size(),
        "ADC+ did not use brush's first refinement at iteration 200");

    options.input_is_dense = true;
    options.densification_strategy = splat::DensificationStrategy::densify_photara;
    options.evaluation_iterations = {2};
    options.evaluation_split_every = 2;
    options.preview_interval = 2;
    std::size_t evaluations = 0;
    std::vector<std::size_t> trained_views;
    std::vector<unsigned> preview_steps;
    const auto dense_model = splat::Trainer(options).train(
        scene,
        [&](const splat::TrainingProgress& progress) {
            trained_views.push_back(progress.view_index);
            return true;
        },
        [&](const unsigned iteration, const splat::GaussianModel&) {
            require(iteration == 2, "GGGS evaluation callback used wrong iteration");
            ++evaluations;
        }, {},
        [&](const unsigned iteration, const std::size_t view,
            const splat::Camera& camera, const photara_tensor::Tensor& color) {
            require(view == 0 && color.numel() == 3 * camera.width * camera.height,
                    "Training preview changed camera or image shape");
            preview_steps.push_back(iteration);
            return true;
        });
    require(
        dense_model.size() == scene.dense_cloud.points.size(),
        "dense point-cloud initialization incorrectly enabled densification");
    require(
        !dense_model.filter_3d.is_valid(),
        "appearance-only dense 3DGS unexpectedly enabled filter_3d");
    require(evaluations == 1, "GGGS evaluation callback was not invoked");
    require(preview_steps == std::vector<unsigned>{1, 2, 3},
            "Preview polling dropped the first, scheduled, or final frame");
    options.preview_interval = 0;
    require(
        !trained_views.empty() &&
            std::all_of(
                trained_views.begin(), trained_views.end(),
                [](const std::size_t index) { return index == 1; }),
        "GGGS evaluation split leaked a held-out view into training");

    options.evaluation_iterations.clear();
    options.evaluation_split_every = 0;
    options.use_depth_normal_loss = true;
    options.depth_normal_from_iter = 1;
    options.use_normal_field = true;
    options.normal_field_from_iter = 1;
    options.multi_view_geo_weight = 0.02F;
    // Filtering is explicitly selected; geometry supervision alone keeps
    // the current Classic default and does not enable Mip3D.
    options.filter_mode = splat::SplatFilterMode::mip_3d;
    options.profile_cuda = true;
    options.cuda_profile_interval = 2;
    const auto geometry_dense_model = splat::Trainer(options).train(scene,
        [](const splat::TrainingProgress& progress) {
            const float sum = progress.rgb_loss + progress.alpha_loss + progress.depth_loss +
                progress.normal_loss + progress.multi_view_geometry_loss + progress.multi_view_ncc_loss;
            require(std::abs(progress.loss - sum) < 1e-5F * std::max(1.F, std::abs(sum)),
                "Displayed objective components must be disjoint weighted losses");
            return true;
        });
    require(
        geometry_dense_model.filter_3d.is_valid(),
        "explicit Mip3D mesh training did not enable filter_3d");
    require_finite(
        geometry_dense_model.normal_features,
        "normal-field training produced non-finite features");
    require(
        geometry_dense_model.normal_features.shape() ==
            photara_tensor::TensorShape{
                geometry_dense_model.size(), std::size_t{4}},
        "normal-field training changed the feature row layout");
    options.profile_cuda = false;
    options.multi_view_geo_weight = 0.F;
    options.use_depth_normal_loss = false;
    options.use_normal_field = false;
    options.densification_strategy =
        splat::DensificationStrategy::dense_adaptive;
    options.dense_growth_fraction = 1.F;
    const auto adaptive_dense_model = splat::Trainer(options).train(scene);
    require(
        adaptive_dense_model.size() > scene.dense_cloud.points.size(),
        "dense_adaptive did not allocate Gaussians to high-gradient regions");
    require(adaptive_dense_model.size() <= options.densification_cap,
            "dense_adaptive exceeded its hard Gaussian cap");
    std::filesystem::remove_all(root);
}

}  // namespace

void test_thin_gaussian_sample_depth_precision() {
    using namespace photara::splat;
    using photara_tensor::Tensor;
    constexpr auto gpu = photara_tensor::Device::CUDA;
    GaussianModel model;
    model.means = Tensor::from_vector(std::vector<float>{0.F,0.F,2.F},{1,3},gpu);
    model.log_scales = Tensor::from_vector(
        std::vector<float>{std::log(.1F),std::log(.1F),std::log(.00005F)},{1,3},gpu);
    model.quaternions = Tensor::from_vector(std::vector<float>{1.F,0.F,0.F,0.F},{1,4},gpu);
    model.opacity_logits = Tensor::from_vector(std::vector<float>{2.F},{1,1},gpu);
    model.sh = Tensor::zeros({1,1,3},gpu);
    model.sh_degree = 0;
    Camera camera;
    camera.world_to_camera[0]=camera.world_to_camera[5]=camera.world_to_camera[10]=camera.world_to_camera[15]=1.F;
    camera.fx=camera.fy=40.F; camera.cx=camera.cy=15.5F;
    camera.width=camera.height=32;
    const auto query = Tensor::from_vector(std::vector<float>{0.F,0.F,2.F},{1,3},gpu);
    const auto upstream = Tensor::from_vector(std::vector<float>{0.F,0.F,1.F},{1,3},gpu);
    Rasterizer rasterizer;
    RasterizeOptions options;
    options.require_depth=true;
    options.point_depth_bracket=40.F;
    options.point_depth_tolerance=.02F;
    const auto coarse=rasterizer.sample_depth(model,query,camera,options);
    const auto coarse_gradient=rasterizer.sample_depth_backward(model,coarse,upstream);
    options.point_depth_tolerance=0.F;
    const auto precise=rasterizer.sample_depth(model,query,camera,options);
    const auto gradient=rasterizer.sample_depth_backward(model,precise,upstream);
    const float coarse_z=coarse.camera_points.to_vector()[2];
    const float precise_z=precise.camera_points.to_vector()[2];
    const float coarse_opacity=coarse_gradient.model.opacity_logits.to_vector()[0];
    const float analytic=gradient.model.opacity_logits.to_vector()[0];
    std::cout<<"thin sample: coarse_z="<<coarse_z<<" precise_z="<<precise_z
             <<" coarse_opacity_grad="<<coarse_opacity<<" precise_opacity_grad="<<analytic<<'\n';
    require(std::abs(precise_z-2.F)<.0002F,"Thin Gaussian precise depth missed the surface");
    require(std::isfinite(analytic) && std::abs(analytic)<.001F,
            "Thin Gaussian exact-query opacity gradient is unstable");
    const auto objective=[&](float opacity) {
        GaussianModel perturbed=model;
        perturbed.opacity_logits=Tensor::from_vector(std::vector<float>{opacity},{1,1},gpu);
        return rasterizer.sample_depth(perturbed,query,camera,options).camera_points.to_vector()[2];
    };
    const float numerical=(objective(2.01F)-objective(1.99F))/.02F;
    require(std::abs(analytic-numerical)<.00005F,
            "Thin Gaussian exact-query opacity gradient differs from finite difference");
}

void test_nanogs_simplify() {
    using namespace photara::splat;
    GaussianModel model;
    constexpr std::size_t n = 12;
    std::vector<float> means(n * 3, 0.F);
    std::vector<float> logs(n * 3, std::log(0.04F));
    std::vector<float> quats(n * 4, 0.F);
    std::vector<float> logits(n, 2.F);
    std::vector<float> sh(n * 3, 0.2F);
    for (std::size_t i = 0; i < n; ++i) {
        means[i * 3] = 0.02F * static_cast<float>(i);
        quats[i * 4] = 1.F;
    }
    logits[0] = -10.F;
    const auto cpu = photara_tensor::Device::CPU;
    model.means = photara_tensor::Tensor::from_vector(means, {n, 3}, cpu);
    model.log_scales = photara_tensor::Tensor::from_vector(logs, {n, 3}, cpu);
    model.quaternions = photara_tensor::Tensor::from_vector(quats, {n, 4}, cpu);
    model.opacity_logits = photara_tensor::Tensor::from_vector(logits, {n, 1}, cpu);
    model.sh = photara_tensor::Tensor::from_vector(sh, {n, 1, 3}, cpu);
    model.sh_degree = 0;
    SimplifyOptions options;
    options.keep_ratio = 0.5F;
    options.min_opacity = 0.05F;
    options.knn = 4;
    options.merge_cap = 0.5F;
    const auto out = simplify_gaussians(model, options);
    require(out.size() < n, "NanoGS simplify should reduce the Gaussian count");
    require(out.size() >= 1, "NanoGS simplify should keep at least one Gaussian");

    GaussianModel pair;
    constexpr std::size_t pair_n = 2;
    std::vector<float> pair_means(pair_n * 3, 0.F);
    std::vector<float> pair_logs(pair_n * 3, std::log(0.05F));
    std::vector<float> pair_quats(pair_n * 4, 0.F);
    std::vector<float> pair_logits(pair_n, 1.5F);
    std::vector<float> pair_sh(pair_n * 3, 0.1F);
    pair_quats[0] = pair_quats[4] = 1.F;
    pair_means[3] = 0.2F;
    pair.means = photara_tensor::Tensor::from_vector(pair_means, {pair_n, 3}, cpu);
    pair.log_scales = photara_tensor::Tensor::from_vector(pair_logs, {pair_n, 3}, cpu);
    pair.quaternions = photara_tensor::Tensor::from_vector(pair_quats, {pair_n, 4}, cpu);
    pair.opacity_logits = photara_tensor::Tensor::from_vector(pair_logits, {pair_n, 1}, cpu);
    pair.sh = photara_tensor::Tensor::from_vector(pair_sh, {pair_n, 1, 3}, cpu);
    pair.sh_degree = 0;
    SimplifyOptions pair_options;
    pair_options.keep_ratio = 0.5F;
    pair_options.min_opacity = 0.F;
    pair_options.knn = 1;
    const auto merged = simplify_gaussians(pair, pair_options);
    require(merged.size() == 1, "Two Gaussians should merge into one");
    const float merged_logit = merged.opacity_logits.to_vector().front();
    require(std::abs(merged_logit - 1.5F) < 0.05F,
            "Merged opacity must stay a weighted blend, not mass divided by volume");
}

void test_focus_view_mask_cuda() {
    using namespace photara;
    auto camera_for = [](const CameraModel model) {
        splat::Camera camera;
        camera.world_to_camera = {
            1.F, 0.F, 0.F, 0.F,
            0.F, 1.F, 0.F, 0.F,
            0.F, 0.F, 1.F, 0.F,
            0.F, 0.F, 0.F, 1.F};
        camera.position = {0.F, 0.F, 0.F};
        camera.fx = 8.F;
        camera.fy = 8.F;
        camera.cx = 7.5F;
        camera.cy = 5.5F;
        camera.width = 16;
        camera.height = 12;
        camera.model = model;
        camera.k1 = model == CameraModel::opencv_fisheye ? -0.15F : 0.F;
        camera.k2 = model == CameraModel::opencv_fisheye ? 0.02F : 0.F;
        return camera;
    };
    mvs::OrientedBoundingBox bounds;
    bounds.valid = true;
    bounds.center = mvs::Vec3f(0.F, 0.F, 2.F);
    bounds.axes = mvs::Mat3f::Identity();
    bounds.half_extent = mvs::Vec3f(0.3F, 0.3F, 0.5F);
    const splat::Camera cameras[] = {
        camera_for(CameraModel::pinhole),
        camera_for(CameraModel::opencv_fisheye),
        camera_for(CameraModel::equirectangular)};
    for (const splat::Camera& camera : cameras) {
        const auto frame = splat::detail::make_focus_mask_frame(camera, bounds);
        const auto cpu = splat::detail::focus_view_mask_cpu(
            frame, photara_tensor::Device::CPU);
        const auto gpu = splat::detail::focus_view_mask_cuda(frame);
        const auto cpu_values = cpu.to_vector();
        const auto gpu_values = gpu.to_vector();
        require(cpu_values.size() == gpu_values.size() &&
                    cpu_values == gpu_values,
                "CUDA focus mask diverges from the CPU ray test");
        const std::size_t center =
            static_cast<std::size_t>(6) * camera.width + 8;
        require(gpu_values[center] == 1.F,
                "Focus mask missed the ray through the box center");
        require(gpu_values.front() == 0.F,
                "Focus mask kept a ray outside the box");
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
        if (photara_tensor::vulkan::available()) {
            const auto vk_mask = splat::detail::focus_view_mask_vulkan(frame);
            const auto vk_values = vk_mask.to_vector();
            require(vk_values.size() == gpu_values.size() &&
                        vk_values[center] == 1.F && vk_values.front() == 0.F,
                    "Vulkan focus mask missed the box center or kept a miss ray");
            if (camera.model == CameraModel::pinhole)
                require(vk_values == cpu_values,
                        "Vulkan pinhole focus mask diverges from the CPU ray test");
        }
#endif
    }
}

// Independent reverse compositing oracle, following the official Speedy-Splat
// backward recurrence rather than the forward residual walk used in our scorer.
// Isolated alpha images supply projected coverage, so this checks the score
// calculation without duplicating our projection or draw-list implementation.
void test_speedy_reverse_compositing_oracle(
    photara_tensor::Device device = photara_tensor::Device::CUDA,
    photara::CameraModel mode = photara::CameraModel::pinhole,
    bool gaussian_pop = false) {
    using namespace photara::splat;
    constexpr std::size_t count = 32;
    constexpr float sh0 = 0.2820947918F;
    std::vector<float> means, scales, rotations, logits, coefficients, opacity;
    std::vector<std::array<float,3>> colours;
    for (std::size_t g = 0; g < count; ++g) {
        const float depth = 2.F + float(g)*0.08F;
        // Place panoramas at the horizontal seam to exercise wrapped deltas.
        means.insert(means.end(), {0.F, 0.F,
            mode == photara::CameraModel::equirectangular ? -depth : depth});
        scales.insert(scales.end(), 3, std::log(0.25F));
        rotations.insert(rotations.end(), {1.F,0.F,0.F,0.F});
        const float o = g % 6 == 0 ? 0.995F : g % 3 == 0 ? 0.08F : 0.65F;
        logits.push_back(std::log(o/(1.F-o)));
        opacity.push_back(1.F/(1.F+std::exp(-logits.back())));
        std::array<float,3> rgb{0.05F+0.13F*(g%6), 0.1F+0.11F*(g%5), 0.12F+0.07F*(g%7)};
        for (float& c : rgb) {
            coefficients.push_back((c-0.5F)/sh0);
            c = 0.5F + sh0*coefficients.back();
        }
        colours.push_back(rgb);
    }
    GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(means, {count,3}, device);
    model.log_scales = photara_tensor::Tensor::from_vector(scales, {count,3}, device);
    model.quaternions = photara_tensor::Tensor::from_vector(rotations, {count,4}, device);
    model.opacity_logits = photara_tensor::Tensor::from_vector(logits, {count,1}, device);
    model.sh = photara_tensor::Tensor::from_vector(coefficients, {count,1,3}, device);
    model.sh_degree = 0;
    Camera camera;
    camera.model = mode;
    camera.world_to_camera[0] = camera.world_to_camera[5] = camera.world_to_camera[10] = camera.world_to_camera[15] = 1.F;
    camera.width = 47; camera.height = 31;
    camera.fx = camera.fy = 40.F; camera.cx = 24.F; camera.cy = 16.F;
    Rasterizer raster;
    RasterizeOptions options;
    options.require_depth = false;
    options.background = {0.1F,0.3F,0.7F};
    std::vector<std::vector<float>> alpha;
    for (std::size_t g = 0; g < count; ++g) {
        const auto index = photara_tensor::Tensor::from_vector(std::vector<int>{int(g)}, {1}, device);
        alpha.push_back(raster.forward(densification::gpu_detail::select_model_rows(model,index),camera,options).alpha.to_vector());
    }
    const auto pixels = std::size_t(camera.width)*camera.height;
    const auto rendered = raster.forward(model,camera,options).color.to_vector();
    std::vector<double> expected(count, 0.0);
    unsigned early_stops = 0;
    for (std::size_t p = 0; p < pixels; ++p) {
        std::vector<std::size_t> accepted;
        double final_t = 1.;
        std::array<double,3> composite{};
        for (std::size_t g = 0; g < count; ++g) {
            const double a = alpha[g][p];
            if (a == 0.) continue;
            if (final_t*(1.-a) < 1e-4) { ++early_stops; break; }
            for (unsigned ch = 0; ch < 3; ++ch) composite[ch] += final_t*a*colours[g][ch];
            final_t *= 1.-a;
            accepted.push_back(g);
        }
        for (unsigned ch = 0; ch < 3; ++ch)
            require(std::abs(composite[ch]+final_t*options.background[ch]-rendered[ch*pixels+p]) < 3e-5,
                "Reverse score oracle does not describe the forward compositing");
        // Official backward starts from final T and reconstructs the colour
        // behind each primitive while traversing accepted contributors backwards.
        double t = final_t, last_alpha = 0.;
        std::array<double,3> behind{}, last_colour{};
        for (auto it = accepted.rbegin(); it != accepted.rend(); ++it) {
            const auto g = *it;
            const double a = alpha[g][p];
            t /= 1.-a;
            double derivative = 0., deletion_error = 0.;
            for (unsigned ch = 0; ch < 3; ++ch) {
                behind[ch] = last_alpha*last_colour[ch]+(1.-last_alpha)*behind[ch];
                const double dc = t*(colours[g][ch]-behind[ch])-final_t/(1.-a)*options.background[ch];
                derivative += dc;
                deletion_error += a*a*dc*dc;
                last_colour[ch] = colours[g][ch];
            }
            last_alpha = a;
            derivative *= opacity[g];
            expected[g] += gaussian_pop ? deletion_error : derivative*derivative;
        }
    }
    require(early_stops > 0, "Reverse score oracle did not exercise transmittance early stopping");
    for (bool compact : {false,true}) {
        options.compact_instance_storage = compact;
        const auto actual = raster.pruning_scores(model,camera,options,gaussian_pop).to_vector();
        for (std::size_t g = 0; g < count; ++g)
            require(std::abs(actual[g]-expected[g]) < 2e-4+expected[g]*3e-3,
                "Speedy-Splat score differs from independent reverse compositing oracle");
    }
}


void test_popspa(photara::splat::TrainingBackend backend) {
    using namespace photara::splat;
    const auto device = backend == TrainingBackend::vulkan ? photara_tensor::Device::Vulkan : photara_tensor::Device::CUDA;
    std::cout << "POPSpa testing backend=" << int(backend) << std::endl;
    for (auto projection : {photara::CameraModel::pinhole, photara::CameraModel::opencv_fisheye,
                           photara::CameraModel::equirectangular})
        test_speedy_reverse_compositing_oracle(device, projection, true);
    const auto root = std::filesystem::temp_directory_path() / "photara_popspa_test";
    std::filesystem::create_directories(root);
    const auto image = root / "frame.png";
    photara::io::save_rgb_png(photara::io::RgbImage{32,32,std::vector<std::uint8_t>(32*32*3,128)}, image);
    photara::mvs::MvsScene scene;
    for (int i = 0; i < 4; ++i) {
        photara::mvs::MvsView view;
        view.id = i;
        // Held-out images must never be loaded by either scoring or refinement.
        view.path = i % 2 == 0 ? root / "missing-held-out.png" : image;
        view.width = view.src_width = view.height = view.src_height = 32;
        view.fx = view.fy = view.src_fx = view.src_fy = 20.F;
        view.cx = view.cy = view.src_cx = view.src_cy = 15.5F;
        view.pose.C.x() = i * 0.02;
        scene.views.push_back(view);
    }
    for (int i = 0; i < 8; ++i) {
        photara::mvs::DensePoint point;
        point.position = photara::mvs::Vec3f((i-4)*0.1F, 0.F, 2.F);
        point.normal = photara::mvs::Vec3f::UnitZ();
        point.color = photara::mvs::Vec3f::Constant(0.5F);
        point.views = {1,3};
        scene.dense_cloud.points.push_back(point);
    }
    TrainingOptions options;
    options.backend = backend; options.iterations = 4;
    options.popspa = true; options.popspa_keep_ratio = 0.25F;
    options.popspa_refine_iterations = options.popspa_finetune_iterations = 4;
    options.popspa_sparsify_every = 1;
    options.enable_densification = false; options.sh_degree = 0;
    options.filter_mode = SplatFilterMode::mip_2d;
    options.use_mask = options.use_normal_field = options.use_depth_normal_loss = false;
    options.use_mvs_depth = options.use_mvs_normals = false;
    options.multi_view_geo_weight = options.multi_view_ncc_weight = 0.F;
    options.lambda_d = options.lambda_n = 0.F;
    options.evaluation_split_every = 2; options.log_interval = 1;
    options.use_ppisp = options.use_bilateral_grid = true;
    unsigned last = 0;
    auto result = Trainer(options).train(scene, [&](const TrainingProgress& p) {
        require(p.total_iterations == 12 && p.iteration >= last, "POPSpa overall progress is inconsistent");
        require(std::isfinite(p.loss), "Non-finite POPSpa training loss");
        last = p.iteration;
        return true;
    });
    require(last == 12 && result.size() == 2, "POPSpa failed to complete both optimization stages at exact target count");
    require_finite(result.means, "Non-finite POPSpa means");
    require_finite(result.opacity_logits, "Non-finite POPSpa opacities");
    require_finite(result.sh, "Non-finite POPSpa colors");
    // Independently compact an imported model without normal-field attributes.
    result.normal_features = {};
    const auto before = result.means.to_vector();
    options.popspa_keep_ratio = 0.5F;
    options.popspa_reference_weight = 2.F;
    options.filter_mode = SplatFilterMode::classic; // Imported metadata must win.
    const auto compacted = Trainer(options).compact_popspa(result, scene);
    require(compacted.size() == 1 && result.means.to_vector() == before &&
            compacted.filter_mode == result.filter_mode,
        "Independent POPSpa compaction modified the source model or missed its target");
    const auto cancelled = Trainer(options).compact_popspa(result, scene,
        [](const TrainingProgress&) { return false; });
    require(cancelled.size() == result.size(), "Cancelled POPSpa performed pruning");
    auto invalid = options; invalid.popspa_keep_ratio = 0.F;
    bool rejected = false;
    try { Trainer bad(invalid); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "POPSpa accepted an invalid target");
    std::filesystem::remove(image); std::filesystem::remove(root);
    std::cout << "POPSpa score oracle, two stages, exact count, held-out split and cancellation passed\n";
}

void test_speedy_vulkan() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    using namespace photara::splat;
    using photara_tensor::Device;
    using photara_tensor::Tensor;
    if (!photara_tensor::vulkan::available()) {
        std::cout << "SKIP: no Vulkan device for Speedy-Splat\n";
        return;
    }
    for (auto mode : {photara::CameraModel::pinhole,
                      photara::CameraModel::opencv_fisheye,
                      photara::CameraModel::equirectangular})
        test_speedy_reverse_compositing_oracle(Device::Vulkan, mode);

    // More than one staged batch, with varying SH, anisotropy, opacity,
    // filtering and view direction. Compare per-row scores and prune order.
    constexpr std::size_t count = 320;
    std::vector<float> means, scales, rotations, logits, sh, filter;
    for (std::size_t g = 0; g < count; ++g) {
        means.insert(means.end(), {float(int(g % 13) - 6) * .025F,
            float(int(g % 11) - 5) * .02F, 2.F + float(g) * .004F});
        scales.insert(scales.end(), {std::log(.07F + .0002F * g), std::log(.05F), std::log(.03F)});
        rotations.insert(rotations.end(), {1.F, .1F, .02F * float(g % 5), 0.F});
        logits.push_back(-3.F + .013F * g);
        filter.push_back(.001F * float(g % 4));
        for (std::size_t c = 0; c < 48; ++c)
            sh.push_back(c < 3 ? .2F + .01F * float(g % 17) : .015F * float(int((g+c) % 9)-4));
    }
    const auto make_model = [&](Device device) {
        GaussianModel m;
        m.means = Tensor::from_vector(means, {count,3}, device);
        m.log_scales = Tensor::from_vector(scales, {count,3}, device);
        m.quaternions = Tensor::from_vector(rotations, {count,4}, device);
        m.opacity_logits = Tensor::from_vector(logits, {count,1}, device);
        m.sh = Tensor::from_vector(sh, {count,16,3}, device);
        m.filter_3d = Tensor::from_vector(filter, {count,1}, device);
        m.sh_degree = 3;
        return m;
    };
    auto vk_model = make_model(Device::Vulkan);
    const auto original_sh = vk_model.sh.to_vector();
    const auto original_opacity = vk_model.opacity_logits.to_vector();
    Camera camera;
    camera.world_to_camera[0] = camera.world_to_camera[5] = camera.world_to_camera[10] = camera.world_to_camera[15] = 1.F;
    camera.width = 63; camera.height = 35;
    camera.fx = camera.fy = 50.F; camera.cx = 31.F; camera.cy = 17.F;
    RasterizeOptions options;
    options.active_sh_degree = 3;
    options.background = {.1F,.3F,.7F};
    // Scoring must ignore precomputed features and attachment/backward flags.
    options.colors_precomp = Tensor::zeros({count,3}, Device::Vulkan);
    options.copy_attachments = false;
    options.record_backward_state = false;
    Rasterizer vk_raster;
    int cuda_count = 0;
    const bool has_cuda = cudaGetDeviceCount(&cuda_count) == cudaSuccess && cuda_count > 0;
    double max_relative = 0.;
    std::vector<float> reference;
    std::array<std::vector<float>,3> per_view_reference;
    for (int view = 0; view < 3; ++view) {
        camera.position[0] = .1F * view;
        camera.world_to_camera[12] = -camera.position[0];
        const auto actual = vk_raster.pruning_scores(vk_model, camera, options).to_vector();
        require(actual.size() == count, "Vulkan Speedy-Splat lost score rows");
        for (float s : actual) require(std::isfinite(s) && s >= 0.F, "Invalid Vulkan pruning score");
        if (view == 0) reference = actual;
        per_view_reference[view] = actual;
        if (has_cuda) {
            const auto expected = Rasterizer().pruning_scores(make_model(Device::CUDA), camera, options).to_vector();
            for (std::size_t g = 0; g < count; ++g) {
                max_relative = std::max(max_relative, double(std::abs(actual[g]-expected[g]) / std::max(expected[g], 1e-5F)));
                require(std::abs(actual[g]-expected[g]) < 2e-4F + expected[g]*3e-3F,
                        "Vulkan Speedy-Splat score differs from CUDA");
            }
            const auto prune_rows = [&](const std::vector<float>& scores) {
                std::vector<int> order(count);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return scores[a] != scores[b] ? scores[a] < scores[b] : a < b;
                });
                order.resize(count * 3 / 10);
                std::sort(order.begin(), order.end());
                return order;
            };
            require(prune_rows(actual) == prune_rows(expected), "Vulkan and CUDA selected different pruning rows");
        }
    }
    camera.position[0] = 0.F;
    camera.world_to_camera[12] = 0.F;
    const auto repeated = vk_raster.pruning_scores(vk_model, camera, options).to_vector();
    for (std::size_t g = 0; g < count; ++g)
        require(std::abs(repeated[g]-reference[g]) < 2e-4F+reference[g]*1e-4F,
                "Repeated Vulkan scoring reused stale accumulation");
    auto accumulated = Tensor::zeros({count}, Device::Vulkan);
    for (int v = 0; v < 12; ++v) {
        camera.position[0] = .1F * (v % 3);
        camera.world_to_camera[12] = -camera.position[0];
        accumulated = accumulated.add(vk_raster.pruning_scores(vk_model, camera, options));
    }
    const auto accumulated_values = accumulated.to_vector();
    for (std::size_t g = 0; g < count; ++g) {
        const float expected = 4.F * (per_view_reference[0][g] + per_view_reference[1][g] + per_view_reference[2][g]);
        require(std::abs(accumulated_values[g]-expected) < 2e-4F + expected*1e-4F,
                "Asynchronous Vulkan multi-view scoring differs from synchronized scores");
    }
    camera.position[0] = camera.world_to_camera[12] = 0.F;
    require(vk_model.sh.to_vector() == original_sh && vk_model.opacity_logits.to_vector() == original_opacity,
            "Vulkan scoring mutated model parameters");
    // Reuse a live rasterizer after an all-culled view, then shrink topology.
    camera.world_to_camera[14] = -20.F;
    const auto culled = vk_raster.pruning_scores(vk_model, camera, options).to_vector();
    require(std::all_of(culled.begin(), culled.end(), [](float s) { return s == 0.F; }),
            "Vulkan all-culled scoring retained stale scores");
    camera.world_to_camera[14] = 0.F;
    auto rows = Tensor::from_vector(std::vector<int>{0,7,23}, {3}, Device::Vulkan);
    auto smaller = densification::gpu_detail::select_model_rows(vk_model, rows);
    require(vk_raster.pruning_scores(smaller, camera, options).numel() == 3,
            "Vulkan scoring failed after topology compaction");
    std::cout << "Vulkan Speedy-Splat score/oracle/prune-row parity passed; max_relative=" << max_relative << '\n';

    const auto root = std::filesystem::temp_directory_path() / "photara_speedy_vulkan_smoke";
    std::filesystem::create_directories(root);
    const auto image = root / "frame.png";
    photara::io::save_rgb_png(photara::io::RgbImage{32,32,std::vector<std::uint8_t>(32*32*3,128)}, image);
    photara::mvs::MvsScene scene;
    photara::mvs::MvsView view;
    view.path = image;
    view.width = view.src_width = view.height = view.src_height = 32;
    view.fx = view.fy = view.src_fx = view.src_fy = 20.F;
    view.cx = view.cy = view.src_cx = view.src_cy = 15.5F;
    scene.views.push_back(view);
    view.id = 1; view.pose.C.x() = .1;
    scene.views.push_back(view);
    for (int g = 0; g < 8; ++g) {
        photara::mvs::DensePoint point;
        point.position = photara::mvs::Vec3f((g-4)*.1F, 0.F, 2.F);
        point.normal = photara::mvs::Vec3f::UnitZ();
        point.color = photara::mvs::Vec3f::Constant(.5F);
        point.views = {0,1};
        scene.dense_cloud.points.push_back(point);
    }
    for (bool dense : {true,false}) {
        TrainingOptions training;
        training.backend = TrainingBackend::vulkan;
        training.iterations = 8;
        training.input_is_dense = dense;
        training.sh_degree = 3;
        training.sh_degree_interval = 1;
        training.maximum_scale_fraction = 1.F;
        training.densification_cap = 32;
        training.refine_start_iter = 1;
        training.refine_stop_iter = 8;
        training.grow_stop_iter = 6;
        training.refine_every = 2;
        training.densify_gradient_threshold = -1.F;
        training.densify_select_fraction = 1.F;
        training.mean_noise_weight = 0.F;
        training.speedy_pruning = true;
        training.speedy_start = 3;
        training.speedy_every = 2;
        training.speedy_stop = 8;
        training.speedy_soft_ratio = training.speedy_hard_ratio = .5F;
        training.sh_regularization_weight = .03F;
        training.log_interval = 1;
        unsigned completed = 0, pruning_events = 0;
        const auto trained = Trainer(training).train(scene, [&](const TrainingProgress& p) {
            ++completed;
            require(std::isfinite(p.loss), "Non-finite Vulkan loss after Speedy-Splat compaction");
            if (p.iteration == 3 || p.iteration == 5 || p.iteration == 7) {
                require(p.pruned_count > 0, "Vulkan Speedy-Splat did not run at its scheduled step");
                ++pruning_events;
            }
            return true;
        });
        require(completed == 8 && pruning_events == 3 && trained.size() > 0,
                "Vulkan Speedy-Splat training did not finish after repeated compaction");
        if (dense) require(trained.size() == 1, "Vulkan fixed-model pruning removed the wrong number of rows");
        require_finite(trained.sh, "Non-finite SH after Vulkan pruning/Adam updates");
        require_finite(trained.means, "Non-finite geometry after Vulkan pruning/Adam updates");
    }
    std::filesystem::remove(image);
    std::filesystem::remove(root);
    std::cout << "Vulkan Speedy-Splat dense and Densify Photara training tests passed\n";
#endif
}

void test_speedy_conservative_schedule() {
    using namespace photara::splat;
    for (const auto mode : {TrainingMode::fast, TrainingMode::standard, TrainingMode::high_quality})
        require(!training_preset(mode).speedy_pruning, "all presets must leave pruning opt-in");
    TrainingOptions options;
    const auto events = [&](bool growth) {
        std::vector<std::pair<unsigned, SpeedyPruningPhase>> result;
        for (unsigned i = 0; i <= options.iterations; ++i) {
            const auto phase = speedy_pruning_phase(options, i, growth);
            if (phase != SpeedyPruningPhase::none) result.emplace_back(i, phase);
        }
        return result;
    };
    require(events(true).empty(), "disabled pruning emitted an event");
    options.speedy_pruning = true;
    options.iterations = 30'000;
    using Phase = SpeedyPruningPhase;
    require(events(true) == std::vector<std::pair<unsigned, Phase>>{
        {9000, Phase::soft}, {12000, Phase::soft}, {18000, Phase::hard}, {24000, Phase::hard}},
        "30k pruning must have exactly two soft and two hard events");
    options.iterations = 50'000;
    require(events(true) == std::vector<std::pair<unsigned, Phase>>{
        {15000, Phase::soft}, {20000, Phase::soft}, {30000, Phase::hard}, {40000, Phase::hard}},
        "50k pruning must scale both phases and leave a recovery tail");
    options.iterations = 30'000;
    options.grow_stop_iter = 10'000;
    require(events(true) == std::vector<std::pair<unsigned, Phase>>{
        {6000, Phase::soft}, {8000, Phase::soft}, {14000, Phase::hard}, {22000, Phase::hard}},
        "pruning must respect the actual growth cutoff");
    require(events(false) == std::vector<std::pair<unsigned, Phase>>{
        {14000, Phase::hard}, {22000, Phase::hard}},
        "disabled growth must not turn soft events into extra hard prunes");
    options.grow_stop_iter = 0;
    for (unsigned total = 1; total <= 100; ++total) {
        options.iterations = total;
        unsigned soft = 0, hard = 0;
        for (const auto& [iteration, phase] : events(true)) {
            require(iteration > 0 && iteration < total, "short run prunes at a boundary");
            if (phase == Phase::soft) ++soft; else ++hard;
        }
        require(soft <= 2 && hard <= 2, "short run exceeds conservative pruning budget");
    }
    options.iterations = 8;
    options.speedy_start = 3;
    options.speedy_every = 2;
    options.speedy_stop = 8;
    require(events(true) == std::vector<std::pair<unsigned, Phase>>{
        {3, Phase::soft}, {5, Phase::hard}, {7, Phase::hard}},
        "explicit periodic schedule compatibility changed");
    std::cout << "Conservative Speedy-Splat schedule checks passed\n";
}

void test_speedy_camera_only() {
    using namespace photara;
    for (auto mode : {CameraModel::pinhole, CameraModel::opencv_fisheye, CameraModel::equirectangular}) {
        mvs::MvsView view;
        view.path = std::filesystem::temp_directory_path() / "photara-missing-score-image.png";
        view.source_model = mode;
        view.width = view.src_width = 127;
        view.height = view.src_height = 65;
        view.fx = view.src_fx = 80; view.fy = view.src_fy = 81;
        view.cx = view.src_cx = 63; view.cy = view.src_cy = 32;
        view.k1 = .01F; view.p1 = .002F;
        const std::vector<mvs::MvsView> views{view};
        splat::TrainingOptions options;
        options.adaptive_training_cache = false;
        options.training_device_cache_bytes = options.training_view_cache_bytes = 0;
        options.training_async_upload = false;
        options.max_image_dimension = 93;
        splat::training_data::TrainingDataLoader loader(views, options);
        for (float scale : {1.F, .25F, .5F}) {
            loader.set_resolution_scale(scale);
            const auto actual = loader.get_camera(0);
            const auto expected = splat::training_data::training_camera(view, options, scale);
            require(actual.width == expected.width && actual.height == expected.height &&
                    actual.fx == expected.fx && actual.fy == expected.fy &&
                    actual.cx == expected.cx && actual.cy == expected.cy &&
                    actual.model == expected.model && actual.k1 == expected.k1 && actual.k3 == expected.k3 &&
                    actual.world_to_camera == expected.world_to_camera && actual.position == expected.position,
                    "Camera-only scoring changed projection or training resolution");
        }
        const auto stats = loader.stats();
        require(stats.requests == 0 && stats.host_decodes == 0 && stats.uploaded_bytes == 0 &&
                stats.prefetch_issued == 0, "Camera-only scoring touched image caches");
        bool rejected = false;
        try { (void)loader.get_camera(1); } catch (const std::out_of_range&) { rejected = true; }
        require(rejected, "Camera-only scoring accepted an invalid view index");
    }
}

void benchmark_speedy_native(const char* ply, const char* sfm_path, unsigned repeats) {
    using namespace photara;
    using namespace photara::splat;
    require(repeats > 0, "Positive benchmark repeat count required");
    auto& profiler = photara_tensor::VramProfiler::instance();
    profiler.setEnabled(true);
    const auto model = load_gaussians(ply);
    const auto scene = sfm::load_asfm(sfm_path);
    std::vector<std::size_t> registered;
    for (std::size_t i = 0; i < scene.images.size(); ++i) if (scene.images[i].registered) registered.push_back(i);
    require(!registered.empty(), "No registered cameras");
    Rasterizer raster;
    RasterizeOptions options;
    options.active_sh_degree = model.sh_degree;
    options.require_depth = false;
    for (std::size_t v = 0; v < std::min<std::size_t>(3, registered.size()); ++v) {
        const auto& image = scene.images[registered[v * registered.size() / std::min<std::size_t>(3, registered.size())]];
        const auto& intr = scene.camera_of(image);
        mvs::MvsView view;
        view.pose = image.pose; view.source_model = intr.model;
        view.width = view.src_width = intr.width; view.height = view.src_height = intr.height;
        view.fx = view.src_fx = intr.fx; view.fy = view.src_fy = intr.fy;
        view.cx = view.src_cx = intr.cx; view.cy = view.src_cy = intr.cy;
        view.k1 = intr.k1; view.k2 = intr.k2; view.p1 = intr.p1; view.p2 = intr.p2;
        TrainingOptions camera_options; camera_options.max_image_dimension = 960;
        const auto camera = training_data::training_camera(view, camera_options);
        std::vector<float> reference;
        for (bool snapshots : {true, false}) {
            auto forward_options = options;
            forward_options.record_backward_state = snapshots;
            forward_options.record_contributor_counts = !snapshots;
            for (unsigned warm = 0; warm < 2; ++warm) {
                const auto frame = raster.forward(model, camera, forward_options);
                require(cudaDeviceSynchronize() == cudaSuccess, "Forward warmup failed");
            }
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < repeats; ++i) {
                const auto frame = raster.forward(model, camera, forward_options);
                require(cudaDeviceSynchronize() == cudaSuccess, "Forward benchmark failed");
            }
            const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count() / repeats;
            const auto frame = raster.forward(model, camera, forward_options);
            const auto rgb = frame.color.to_vector();
            if (snapshots) reference = rgb;
            else require(rgb == reference, "Contributor-only forward changed real-scene pixels");
            std::size_t pixel_bytes = 0;
            for (const auto& row : profiler.snapshot().rows)
                if (row.scope.ends_with("workspace.pixel")) pixel_bytes += row.live_bytes;
            std::cout << "speedy_forward view=" << v << " snapshots=" << snapshots << " ms=" << ms
                      << " gaussians=" << model.size() << " resolution=" << camera.width << 'x' << camera.height
                      << " pixel_workspace_bytes=" << pixel_bytes << std::endl;
        }
        const auto start = std::chrono::steady_clock::now();
        auto scores = raster.pruning_scores(model, camera, options).to_vector();
        require(std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x) && x >= 0; }), "Invalid real-scene score");
        std::cout << "speedy_scores view=" << v << " ms=" <<
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count() << std::endl;
    }
}


void benchmark_popspa(const char* ply, const char* sfm_path, const char* images,
                      const char* output_path, unsigned steps, float keep_ratio = 0.2F) {
    using namespace photara;
    using namespace photara::splat;
    const auto source = sfm::load_asfm(sfm_path);
    mvs::MvsScene scene;
    for (const auto& image : source.images) if (image.registered) {
        const auto& intr = source.camera_of(image);
        mvs::MvsView view;
        view.id = static_cast<mvs::Index>(scene.views.size());
        view.path = std::filesystem::path(images) / image.path.filename();
        require(std::filesystem::is_regular_file(view.path), "POPSpa benchmark image missing");
        view.pose = image.pose; view.source_model = intr.model;
        view.width = view.src_width = intr.width; view.height = view.src_height = intr.height;
        view.fx = view.src_fx = intr.fx; view.fy = view.src_fy = intr.fy;
        view.cx = view.src_cx = intr.cx; view.cy = view.src_cy = intr.cy;
        view.k1 = intr.k1; view.k2 = intr.k2; view.p1 = intr.p1; view.p2 = intr.p2;
        scene.views.push_back(std::move(view));
    }
    require(scene.views.size() >= 16, "POPSpa benchmark needs at least 16 cameras");
    const auto model = load_gaussians(ply);
    TrainingOptions options;
    options.popspa = true; options.popspa_keep_ratio = keep_ratio;
    options.filter_mode = model.filter_mode;
    options.render_method = model.render_method;
    options.max_image_dimension = 960;
    options.popspa_refine_iterations = options.popspa_finetune_iterations = steps;
    options.use_mask = options.use_mvs_depth = options.use_mvs_normals = false;
    options.use_normal_field = options.use_depth_normal_loss = false;
    options.lambda_d = options.lambda_n = options.multi_view_geo_weight = options.multi_view_ncc_weight = 0.F;
    options.evaluation_split_every = 0;
    options.log_interval = 100;
    const auto output = std::filesystem::path(output_path);
    std::filesystem::create_directories(output);
    photara::core::Logger::instance().configure(output, "popspa", photara::core::LogLevel::warning);
    std::vector<RenderMetrics> baseline;
    std::vector<std::size_t> evaluation_views(scene.views.size());
    std::iota(evaluation_views.begin(), evaluation_views.end(), 0);
    std::mt19937 evaluation_random(42);
    std::shuffle(evaluation_views.begin(), evaluation_views.end(), evaluation_random);
    evaluation_views.resize(8);
    // Also keep the previously regressed view as an explicit diagnostic.
    if (scene.views.size() > 368 && std::find(evaluation_views.begin(), evaluation_views.end(), 368) == evaluation_views.end())
        evaluation_views.push_back(368);
    for (unsigned k = 0; k < evaluation_views.size(); ++k) {
        const auto v = evaluation_views[k];
        baseline.push_back(render_evaluation_png(model, scene.views[v], output / ("before-" + std::to_string(k) + ".png"), options));
    }
    std::cout << "popspa_benchmark_start gaussians=" << model.size() << " views=" << scene.views.size()
              << " steps=" << steps << '+' << steps << std::endl;
    const auto start = std::chrono::steady_clock::now();
    const auto compacted = [&] {
        if (steps == 0) {
            // Diagnostic control: one-shot GaussianPOP only, without any fitting.
            training_data::TrainingDataLoader cameras(scene.views, options);
            Rasterizer raster;
            RasterizeOptions score_options;
            configure_rasterization(score_options, options);
            score_options.require_depth = false;
            score_options.active_sh_degree = model.sh_degree;
            auto scores = photara_tensor::Tensor::zeros({model.size()}, model.means.device());
            for (std::size_t v = 0; v < scene.views.size(); ++v) {
                if (options.evaluation_split_every && v % options.evaluation_split_every == 0) continue;
                scores = scores.add(raster.pruning_scores(model, cameras.get_camera(v), score_options, true));
            }
            const auto values = scores.to_vector();
            std::vector<int> rows(model.size()); std::iota(rows.begin(), rows.end(), 0);
            const auto keep = std::clamp<std::size_t>(std::llround(model.size() * double(keep_ratio)), 1, model.size());
            std::partial_sort(rows.begin(), rows.begin() + keep, rows.end(), [&](int a, int b) {
                return values[a] != values[b] ? values[a] > values[b] : a < b;
            });
            rows.resize(keep); std::sort(rows.begin(), rows.end());
            return densification::gpu_detail::select_model_rows(model,
                photara_tensor::Tensor::from_vector(rows, {rows.size()}, model.means.device()));
        }
        return Trainer(options).compact_popspa(model, scene, [](const TrainingProgress& p) {
        std::cout << "popspa_progress iteration=" << p.iteration << '/' << p.total_iterations
                  << " gaussians=" << p.gaussian_count << " loss=" << p.loss << std::endl;
        return true;
    });
    }();
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::ofstream json(output / "result.json");
    json << "{\"input_count\":" << model.size() << ",\"output_count\":" << compacted.size()
         << ",\"registered_views\":" << scene.views.size() << ",\"steps_per_stage\":" << steps
         << ",\"seconds\":" << seconds << ",\"views\":[";
    double psnr_before = 0., psnr_after = 0.;
    for (unsigned k = 0; k < evaluation_views.size(); ++k) {
        const auto v = evaluation_views[k];
        const auto metric = render_evaluation_png(compacted, scene.views[v], output / ("after-" + std::to_string(k) + ".png"), options);
        if (k) json << ',';
        json << "{\"view\":" << v << ",\"psnr_before\":" << baseline[k].psnr << ",\"psnr_after\":" << metric.psnr
             << ",\"ssim_before\":" << baseline[k].ssim << ",\"ssim_after\":" << metric.ssim << '}';
        psnr_before += baseline[k].psnr; psnr_after += metric.psnr;
    }
    json << "],\"mean_psnr_before\":" << psnr_before / evaluation_views.size() << ",\"mean_psnr_after\":" << psnr_after / evaluation_views.size() << "}";
    save_gaussians_ply(compacted, output / "compacted.ply");
    std::cout << "popspa_benchmark_done input=" << model.size() << " output=" << compacted.size()
              << " seconds=" << seconds << " mean_psnr_before=" << psnr_before / evaluation_views.size()
              << " mean_psnr_after=" << psnr_after / evaluation_views.size() << std::endl;
}

void benchmark_speedy_image_pass(const char* ply, const char* sfm_path, const char* images) {
    using namespace photara;
    using namespace photara::splat;
    const auto model = load_gaussians(ply);
    const auto scene = sfm::load_asfm(sfm_path);
    std::vector<mvs::MvsView> views;
    for (const auto& image : scene.images) if (image.registered) {
        const auto& intr = scene.camera_of(image);
        mvs::MvsView view;
        view.path = std::filesystem::path(images) / image.path.filename();
        require(std::filesystem::is_regular_file(view.path), "Registered image missing from supplied directory");
        view.pose = image.pose; view.source_model = intr.model;
        view.width = view.src_width = intr.width; view.height = view.src_height = intr.height;
        view.fx = view.src_fx = intr.fx; view.fy = view.src_fy = intr.fy;
        view.cx = view.src_cx = intr.cx; view.cy = view.src_cy = intr.cy;
        view.k1 = intr.k1; view.k2 = intr.k2; view.p1 = intr.p1; view.p2 = intr.p2;
        views.push_back(std::move(view));
    }
    require(!views.empty(), "No registered views");
    TrainingOptions training;
    training.max_image_dimension = 960;
    training.adaptive_training_cache = false;
    training.training_device_cache_bytes = 0;
    training.training_view_cache_bytes = 64 * 1024 * 1024;
    training.training_async_upload = false;
    training.training_prefetch_views = 1;
    training.use_mask = training.use_mvs_depth = training.use_mvs_normals = false;
    training.lambda_d = training.lambda_n = training.multi_view_ncc_weight = 0;
    RasterizeOptions options;
    options.active_sh_degree = model.sh_degree;
    options.require_depth = false;
    Rasterizer raster;
    std::cout << "image_pass_start views=" << views.size() << " gaussians=" << model.size()
              << " max_dimension=960 host_cache_mb=64 device_cache_mb=0" << std::endl;
    std::vector<float> baseline;
    for (bool camera_only : {false, true}) {
        training_data::TrainingDataLoader loader(views, training);
        auto total = photara_tensor::Tensor::zeros({model.size()}, photara_tensor::Device::CUDA);
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t v = 0; v < views.size(); ++v) {
            Camera camera;
            if (camera_only) camera = loader.get_camera(v);
            else {
                const auto loaded = loader.get(v);
                camera = loaded.camera;
                const auto expected = loader.get_camera(v);
                require(camera.width == expected.width && camera.height == expected.height && camera.fx == expected.fx &&
                        camera.fy == expected.fy && camera.cx == expected.cx && camera.cy == expected.cy &&
                        camera.world_to_camera == expected.world_to_camera && camera.model == expected.model,
                        "Real image decode changed scoring camera");
            }
            total = total.add(raster.pruning_scores(model, camera, options));
            if ((v + 1) % 100 == 0) std::cout << "image_pass_progress camera_only=" << camera_only << " views=" << v + 1 << std::endl;
        }
        const auto scores = total.to_vector();
        const auto stats = loader.stats();
        double delta = 0, magnitude = 0;
        if (!camera_only) baseline = scores;
        for (std::size_t i = 0; i < scores.size(); ++i) {
            require(std::isfinite(scores[i]) && scores[i] >= 0, "Invalid full-view score");
            delta += std::abs(double(scores[i]) - baseline[i]); magnitude += baseline[i];
        }
        const double relative = delta / std::max(magnitude, 1e-20);
        require(relative < 1e-5, "Camera-only full pass changed scores");
        if (camera_only) require(stats.host_decodes == 0 && stats.requests == 0 && stats.uploaded_bytes == 0,
                                "Camera-only pass loaded image data");
        std::cout << "image_pass_result camera_only=" << camera_only << " views=" << views.size()
                  << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " host_decodes=" << stats.host_decodes << " uploaded_bytes=" << stats.uploaded_bytes
                  << " image_requests=" << stats.requests << " score_relative_l1=" << relative << std::endl;
    }
}

void benchmark_speedy_scores(const char* ply, const char* colmap, const char* images,
                            unsigned repeats) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    using namespace photara::splat;
    using photara_tensor::Device;
    require(photara_tensor::vulkan::available() && repeats > 0, "Speedy benchmark needs Vulkan and positive repeats");
    const auto cuda_model = load_gaussians_ply(ply);
    auto vk_model = cuda_model;
    for (auto* tensor : {&vk_model.means, &vk_model.log_scales, &vk_model.quaternions,
                         &vk_model.opacity_logits, &vk_model.sh, &vk_model.filter_3d,
                         &vk_model.normal_features})
        if (tensor->is_valid()) *tensor = tensor->to(Device::Vulkan);
    const auto scene = load_colmap_scene(colmap, images).scene;
    require(!scene.views.empty(), "Speedy benchmark has no cameras");
    RasterizeOptions options;
    options.active_sh_degree = cuda_model.sh_degree;
    Rasterizer cuda_raster, vk_raster;
    std::vector<Camera> cameras;
    std::vector<std::vector<float>> vk_reference;
    for (std::size_t v = 0; v < std::min<std::size_t>(3, scene.views.size()); ++v) {
        auto camera = camera_from_mvs_view(scene.views[v * scene.views.size() / 3]);
        const float scale = std::min(1.F, 960.F / std::max(camera.width, camera.height));
        const auto width = std::max(1u, unsigned(std::round(camera.width * scale)));
        const auto height = std::max(1u, unsigned(std::round(camera.height * scale)));
        const float sx = float(width) / camera.width, sy = float(height) / camera.height;
        camera.width = width; camera.height = height;
        camera.fx *= sx; camera.cx *= sx; camera.fy *= sy; camera.cy *= sy;
        cameras.push_back(camera);
        std::vector<float> scores[2];
        double ms[2]{};
        for (unsigned backend = 0; backend < 2; ++backend) {
            auto& raster = backend == 0 ? cuda_raster : vk_raster;
            const auto& model = backend == 0 ? cuda_model : vk_model;
            const auto sync = [&] {
                if (backend == 0) require(cudaDeviceSynchronize() == cudaSuccess, "CUDA score benchmark failed");
                else photara_tensor::vulkan::synchronize();
            };
            for (unsigned warm = 0; warm < 3; ++warm) {
                auto score = raster.pruning_scores(model, camera, options);
                sync();
            }
            photara_tensor::Tensor score;
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < repeats; ++i) {
                score = raster.pruning_scores(model, camera, options);
                sync();
            }
            ms[backend] = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/repeats;
            scores[backend] = score.to_vector();
        }
        vk_reference.push_back(scores[1]);
        double error = 0., magnitude = 0.;
        for (std::size_t g = 0; g < cuda_model.size(); ++g) {
            require(std::isfinite(scores[1][g]) && scores[1][g] >= 0.F, "Non-finite real-scene Vulkan score");
            error += std::abs(scores[0][g]-scores[1][g]);
            magnitude += scores[0][g];
        }
        const auto drops = [&](const std::vector<float>& s) {
            std::vector<int> order(s.size());
            std::iota(order.begin(), order.end(), 0);
            const auto n = std::size_t(.3 * s.size());
            std::partial_sort(order.begin(), order.begin()+n, order.end(), [&](int a, int b) {
                return s[a] != s[b] ? s[a] < s[b] : a < b;
            });
            order.resize(n); std::sort(order.begin(), order.end());
            return order;
        };
        const auto a = drops(scores[0]), b = drops(scores[1]);
        std::vector<int> difference;
        std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(difference));
        std::cout << "speedy_benchmark gaussians=" << cuda_model.size() << " view=" << v
                  << " resolution=" << width << 'x' << height << " repeats=" << repeats
                  << " cuda_ms=" << ms[0] << " vulkan_ms=" << ms[1]
                  << " score_relative_l1=" << error/std::max(magnitude,1e-20)
                  << " prune_rows_symmetric_difference=" << difference.size() << '\n' << std::flush;
    }
    auto accumulated = photara_tensor::Tensor::zeros({vk_model.size()}, Device::Vulkan);
    for (unsigned repeat = 0; repeat < 3; ++repeat)
        for (const auto& camera : cameras)
            accumulated = accumulated.add(vk_raster.pruning_scores(vk_model, camera, options));
    const auto summed = accumulated.to_vector();
    double error = 0., magnitude = 0.;
    for (std::size_t g = 0; g < vk_model.size(); ++g) {
        double expected = 0.;
        for (const auto& score : vk_reference) expected += 3. * score[g];
        error += std::abs(summed[g] - expected);
        magnitude += expected;
    }
    const double relative_l1 = error / std::max(magnitude,1e-20);
    require(relative_l1 < 1e-4, "Real-scene asynchronous multi-view scoring changed scores");
    std::cout << "speedy_benchmark_async views=" << cameras.size()*3
              << " score_relative_l1=" << relative_l1 << '\n';
#endif
}

#include "splat_geometry_vulkan.hpp"
#include "splat_transparent_vulkan.hpp"
#include "pam_vulkan_test.hpp"
#include "splat_rings_vulkan.hpp"
#include "splat_raster_policy.hpp"

#include "splat_panorama_backward.hpp"

static int run_splat_tests(int argc, char** argv) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (argc > 1 && std::string(argv[1]) == "--vulkan-photara-refinement-only") {
        if (!photara_tensor::vulkan::available())
            return 77;
        try {
            test_densify_photara_refinement_decisions(true);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "--vulkan-photo-only") {
        try {
            test_vulkan_corrected_photometric_loss();
            test_vulkan_large_grid_backward();
            test_vulkan_colour_steps_match_cuda();
            std::cout << "Vulkan corrected photometric tests passed\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Vulkan corrected photometric test failed: " << error.what() << '\n';
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "--data-cache-vulkan-only") {
        try {
            test_training_device_cache(photara::splat::TrainingBackend::vulkan);
            test_compressed_training_cache(photara::splat::TrainingBackend::vulkan);
            std::cout << "Vulkan training data cache tests passed\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Vulkan training data cache test failed: " << error.what() << '\n';
            return 1;
        }
    }
#endif
    if (argc > 1 && std::string(argv[1]) == "--data-cache-only") {
        try {
            test_jpeg_dct_scaled_training_view();
            test_training_device_cache();
            test_training_image_sampling_reference();
            test_compressed_training_cache();
            std::cout << "Training data cache tests passed\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Training data cache test failed: " << error.what() << '\n';
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "--panorama-backward-only") {
        try {
            test_panorama_side_ray_backward();
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "--ssim-metric-only") {
        try {
            test_ssim_metric_large_reduction();
            test_ssim_loss_large_reduction();
            test_ssim_loss();
            test_masked_photometric_gradient();
            std::cout << "SSIM metric tests passed\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "SSIM metric test failed: " << error.what() << '\n';
            return 1;
        }
    }
    try {
        if (argc > 1 && std::string(argv[1]) == "--raster-policy-only") {
            test_filter_mode_resolution();
            test_raster_policy(photara_tensor::Device::CUDA);
            test_raster_policy(photara_tensor::Device::Vulkan);
            std::cout << "Raster policy CPU-oracle tests passed on CUDA and Vulkan\n";
            return 0;
        }
        const bool cuda_parity = argc > 1 &&
            (std::string(argv[1]) == "--transparent-vulkan-only" ||
             std::string(argv[1]) == "--vulkan-geometry-only");
        if (cuda_parity) {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
                std::cout << "SKIP: CUDA/Vulkan parity requires a CUDA device\n";
                return 77;
            }
        }
        if (argc > 1 && std::string(argv[1]) == "--transparent-vulkan-trainer-only") {
            test_vulkan_rgb_backward_off_diagonal_bounds();
            test_vulkan_transparent_trainer();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--transparent-vulkan-only") {
            test_vulkan_transparent_loss();
            test_vulkan_transparent_trainer();
            return 0;
        }
        if ((argc == 7 || argc == 8) && std::string(argv[1]) == "--popspa-benchmark") {
            benchmark_popspa(argv[2], argv[3], argv[4], argv[5], unsigned(std::stoul(argv[6])), argc == 8 ? std::stof(argv[7]) : 0.2F);
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--popspa-only") {
            test_popspa(photara::splat::TrainingBackend::cuda);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            test_popspa(photara::splat::TrainingBackend::vulkan);
#endif
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--speedy-schedule-only") {
            test_speedy_conservative_schedule();
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--speedy-native-bench") {
            benchmark_speedy_native(argv[2], argv[3], unsigned(std::stoul(argv[4])));
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--speedy-image-pass") {
            benchmark_speedy_image_pass(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--speedy-camera-only") {
            test_speedy_camera_only();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--adc-fused-only") {
            test_vulkan_adc_fused();
            test_densify_statistics_and_oversize_weights();
            return 0;
        }
        if (argc>1 && std::string(argv[1])=="--native-geometry-only") {
            test_native_geometry(photara_tensor::Device::CUDA);
            test_native_geometry_trainer(photara::splat::TrainingBackend::cuda);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            test_native_geometry(photara_tensor::Device::Vulkan);
            test_native_geometry_trainer(photara::splat::TrainingBackend::vulkan);
#endif
            return 0;
        }
        if (argc>1 && std::string(argv[1])=="--geometry-audit") {
            test_gggs_3d_filter();
            test_gggs_multi_view_geometry_and_ncc();
            test_gggs_depth_normal_consistency();
            test_gggs_depth_normal_parameter_gradients();
            test_thin_gaussian_sample_depth_precision();
            std::cout<<"CUDA geometry audit tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--vulkan-live-near-only") {
            test_vulkan_live_near_clip();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--vulkan-rings-only") {
            test_vulkan_rings_preview();
            return 0;
        }
        if (argc > 1 &&
            (std::string(argv[1]) == "--vulkan-geometry-only" ||
             std::string(argv[1]) == "--vulkan-geometry-independent-only")) {
            std::cout << "Vulkan depth-normal oracle\n";
            test_gggs_depth_normal_consistency(photara_tensor::Device::Vulkan);
            std::cout << "Vulkan depth-normal finite differences\n";
            test_gggs_depth_normal_parameter_gradients(photara_tensor::Device::Vulkan);
            std::cout << "Vulkan planar MV oracle\n";
            test_gggs_multi_view_geometry_and_ncc(photara_tensor::Device::Vulkan);
            std::cout << "Vulkan complete MV gradient chain\n";
            test_vulkan_geometry_chain(cuda_parity);
            if (cuda_parity)
                test_vulkan_normal_field();
            std::cout << "Vulkan geometry trainer and mesh\n";
            test_vulkan_geometry_trainer();
            std::cout << "Vulkan geometry tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--speedy-vulkan-only") {
            test_speedy_vulkan();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--pam-vulkan-only") {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            test_pam_vulkan();
#else
            throw std::runtime_error("PAM Vulkan is not compiled");
#endif
            return 0;
        }
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            std::cout << "SKIP: no CUDA device\n";
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--speedy-bench") {
            benchmark_speedy_scores(argv[2], argv[3], argv[4], unsigned(std::stoul(argv[5])));
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--occupancy-memory-bench") {
            using namespace photara::splat;
            auto& profiler = photara_tensor::VramProfiler::instance();
            profiler.setEnabled(true);
            const auto model = load_gaussians_ply(argv[2]);
            const auto dataset = load_colmap_scene(argv[3], argv[4]);
            std::vector<Camera> cameras;
            for (std::size_t index : {56U, 180U, 185U})
                if (index < dataset.scene.views.size())
                    cameras.push_back(camera_from_mvs_view(dataset.scene.views[index]));
            const auto query = model.means.slice(0, 0, std::min<std::size_t>(8192, model.size())).contiguous();
            Rasterizer rasterizer;
            constexpr std::size_t gpu_budget = std::size_t{2} << 30;
            constexpr std::size_t host_budget = std::size_t{1} << 30;
            auto cache = rasterizer.prepare_occupancy_cache(model, cameras, {}, gpu_budget, host_budget);
            for (std::size_t view = 0; view < cameras.size(); ++view) {
                const auto reference = rasterizer.evaluate_occupancy(model, query, cameras[view]);
                const auto expected = reference.occupancy.to_vector();
                const auto inside = reference.inside.to_vector_bool();
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const auto actual = rasterizer.evaluate_occupancy(cache, view, query);
                    require(actual.occupancy.to_vector() == expected && actual.inside.to_vector_bool() == inside,
                        "Real-scene cache changed occupancy");
                    const auto memory = profiler.snapshot();
                    std::size_t scratch_live = 0, scratch_peak = 0;
                    for (const auto& row : memory.rows)
                        if (row.scope.starts_with("occupancy.prepare.")) {
                            scratch_live += row.live_bytes;
                            scratch_peak += row.peak_bytes;
                        }
                    require(scratch_live == 0, "Real-scene query retained preparation scratch");
                    const auto stats = rasterizer.occupancy_cache_stats(cache);
                    require(stats.device_bytes <= gpu_budget && stats.host_bytes <= host_budget,
                        "Real-scene cache exceeded residency budgets");
                    std::cout << "occupancy_memory gaussians=" << model.size() << " view=" << view
                        << " resolution=" << cameras[view].width << 'x' << cameras[view].height
                        << " repeat=" << repeat << " live_bytes=" << memory.accounted_live_bytes
                        << " preparation_scratch_live=" << scratch_live
                        << " preparation_scratch_peak=" << scratch_peak
                        << " cache_gpu_bytes=" << stats.device_bytes << " cache_host_bytes=" << stats.host_bytes
                        << " occupancy_exact=1\n" << std::flush;
                }
            }
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--raster-memory-bench") {
            // Read-only real-scene comparison of retained sort storage.
            using namespace photara::splat;
            auto& profiler = photara_tensor::VramProfiler::instance();
            profiler.setEnabled(true);
            const auto model = load_gaussians_ply(argv[2]);
            const auto dataset = load_colmap_scene(argv[3], argv[4]);
            TrainingOptions training;
            training.use_mask = false;
            training.max_image_dimension = 1920;
            for (std::size_t view_index : {56U, 180U, 185U}) {
                if (view_index >= dataset.scene.views.size()) continue;
                const auto target = make_training_view(dataset.scene.views[view_index], training);
                std::vector<float> reference_color, reference_mean_gradient;
                std::vector<float> reference_depth, reference_normal, reference_alpha;
                std::uint64_t original_live = 0;
                float baseline_repeat_relative_delta = 0.F;
                for (bool compact : {false, true}) {
                    RasterizeOptions options;
                    options.active_sh_degree = model.sh_degree;
                    options.compact_instance_storage = compact;
                    const auto rendered = Rasterizer().forward(model, target.camera, options);
                    require(cudaDeviceSynchronize() == cudaSuccess, "Benchmark forward failed");
                    const auto memory = profiler.snapshot();
                    std::uint64_t sort_live = 0, draw_live = 0;
                    for (const auto& row : memory.rows) {
                        if (row.scope.ends_with("workspace.instance")) sort_live += row.live_bytes;
                        if (row.scope.ends_with("workspace.draw_indices")) draw_live += row.live_bytes;
                    }
                    if (!compact) original_live = memory.accounted_live_bytes;
                    std::cout << "raster_memory gaussians=" << model.size()
                        << " view=" << view_index << " instances=" << rendered.rendered_instances
                        << " compact=" << compact << " live_bytes=" << memory.accounted_live_bytes
                        << " sort_live_bytes=" << sort_live << " draw_live_bytes=" << draw_live
                        << " saved_bytes=" << (compact ? original_live - memory.accounted_live_bytes : 0)
                        << '\n';
                    const auto gc = photara_tensor::Tensor::full(rendered.color.shape(), .01F, photara_tensor::Device::CUDA);
                    const auto ga = photara_tensor::Tensor::zeros_like(rendered.alpha);
                    const auto gd = photara_tensor::Tensor::full(rendered.median_depth.shape(), .001F, photara_tensor::Device::CUDA);
                    const auto gn = photara_tensor::Tensor::full(rendered.normal.shape(), .002F, photara_tensor::Device::CUDA);
                    const auto gradients = Rasterizer().backward(model, rendered, gc, ga, gd, gn);
                    const auto color = rendered.color.to_vector();
                    const auto mean_gradient = gradients.means.to_vector();
                    if (!compact) {
                        reference_color = color;
                        reference_depth = rendered.median_depth.to_vector();
                        reference_normal = rendered.normal.to_vector();
                        reference_alpha = rendered.alpha.to_vector();
                        reference_mean_gradient = mean_gradient;
                        float repeat_norm = 1.F, repeat_delta = 0.F;
                        // Atomic accumulation is nondeterministic even for
                        // identical backward calls on this dense scene. Measure
                        // that noise before comparing the storage layouts.
                        for (int repeat = 0; repeat < 4; ++repeat) {
                            const auto repeated = Rasterizer().backward(model, rendered, gc, ga, gd, gn).means.to_vector();
                            for (std::size_t i = 0; i < repeated.size(); ++i) {
                                repeat_norm = std::max(repeat_norm, std::abs(mean_gradient[i]));
                                repeat_delta = std::max(repeat_delta, std::abs(repeated[i] - mean_gradient[i]));
                            }
                        }
                        baseline_repeat_relative_delta = repeat_delta / repeat_norm;
                        std::cout << "raster_repeat view=" << view_index
                            << " mean_gradient_relative_delta=" << repeat_delta / repeat_norm << '\n';
                    } else {
                        require(color == reference_color, "Compact indices changed real-scene color");
                        float norm = 1.F, delta = 0.F;
                        for (std::size_t i = 0; i < mean_gradient.size(); ++i) {
                            require(std::isfinite(mean_gradient[i]) && std::isfinite(reference_mean_gradient[i]),
                                "Non-finite real-scene gradient");
                            norm = std::max(norm, std::abs(reference_mean_gradient[i]));
                            delta = std::max(delta, std::abs(mean_gradient[i] - reference_mean_gradient[i]));
                        }
                        std::cout << "raster_parity view=" << view_index << " color_exact=1 mean_gradient_relative_delta="
                            << delta / norm << '\n';
                        require(delta / norm <= std::max(1e-4F, 2.F * baseline_repeat_relative_delta),
                            "Compact indices changed real-scene gradient beyond baseline atomic variation");
                    }
                }
                RasterizeOptions inference_options;
                inference_options.active_sh_degree = model.sh_degree;
                inference_options.record_backward_state = false;
                auto inference = Rasterizer().forward(model, target.camera, inference_options);
                inference.context.impl.reset();
                require(inference.color.to_vector() == reference_color &&
                        inference.median_depth.to_vector() == reference_depth &&
                        inference.normal.to_vector() == reference_normal &&
                        inference.alpha.to_vector() == reference_alpha,
                    "Mesh inference changed real-scene depth/normal/alpha/color");
                const auto inference_memory = profiler.snapshot();
                std::size_t backward_live = 0;
                for (const auto& row : inference_memory.rows)
                    if (row.scope.ends_with("workspace.pixel") ||
                        row.scope.ends_with("workspace.instance") ||
                        row.scope.ends_with("workspace.draw_indices"))
                        backward_live += row.live_bytes;
                require(backward_live == 0, "Mesh inference retained backward workspace");
                std::cout << "mesh_inference_memory view=" << view_index
                    << " live_bytes=" << inference_memory.accounted_live_bytes
                    << " saved_bytes=" << original_live - inference_memory.accounted_live_bytes
                    << " backward_workspace_live=" << backward_live << " geometry_exact=1\n" << std::flush;
            }
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--simplify-only") {
            test_nanogs_simplify();
            std::cout << "Simplify tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--focus-mask-only") {
            test_focus_view_mask_cuda();
            std::cout << "Focus mask tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--pam-only") {
            test_pam_cuda_field();
            test_normal_field_parameterization_and_occupancy();
            test_pam_smoke();
            std::cout << "PAM tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--geometry-only") {
            test_compact_pixel_snapshots();
            std::cerr << "geometry: pinhole finite differences\n";
            test_pinhole_geometry_finite_differences();
            std::cerr << "geometry: multi view\n";
            test_gggs_multi_view_geometry_and_ncc();
            std::cerr << "geometry: sample depth\n";
            test_geometry_loss_buffer_finite_differences();
            test_default_multiview_thin_depth_gradient();
            test_sample_depth_batch_boundary();
            std::cerr << "geometry: depth normal\n";
            test_gggs_depth_normal_consistency();
            test_gggs_depth_normal_parameter_gradients();
            test_densification_strategies_and_dense_bypass();
            std::cout << "Geometry tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--scale-reg-only") {
            test_geometry_regularization();
            test_geometry_regularization(photara_tensor::Device::Vulkan);
            std::cout << "Actual-scale regularizer tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--erank-only") {
            test_screen_size_constraint(photara_tensor::Device::CUDA);
            test_screen_size_constraint(photara_tensor::Device::Vulkan);
            test_emc_regularizers_match_finite_differences();
            test_emc_regularizers_match_finite_differences(photara_tensor::Device::Vulkan);
            test_emc_regularizers_match_finite_differences(photara_tensor::Device::CUDA, 0.F);
            test_emc_regularizers_match_finite_differences(photara_tensor::Device::Vulkan, 0.F);
            test_effective_rank_regularizer(photara_tensor::Device::CUDA);
            test_effective_rank_regularizer(photara_tensor::Device::Vulkan);
            test_fused_structure_adam(photara_tensor::Device::CUDA, 1, 0, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 1, 0, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 3, 0, true, true);
            std::cout << "Shape regularizer tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--structure-adam-only") {
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 3, 0, true, false, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 3, 0, true, true, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 0, 16, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 3, 0, true);
            test_fused_structure_adam(photara_tensor::Device::Vulkan, 3, 0, true, true);
            for (unsigned degree : {0U, 2U, 3U})
                test_fused_structure_adam(photara_tensor::Device::Vulkan, degree);
            // Progressive SH keeps all 16 bases allocated while only a subset
            // is active; inactive compressed state must retain its semantics.
            for (unsigned degree : {0U, 1U, 2U})
                test_fused_structure_adam(photara_tensor::Device::Vulkan, degree, 16);
            const auto cuda = test_fused_structure_adam();
            const auto vk = test_fused_structure_adam(photara_tensor::Device::Vulkan);
            const std::pair<const photara_tensor::Tensor*, const photara_tensor::Tensor*> pairs[]{
                {&cuda.means,&vk.means},{&cuda.log_scales,&vk.log_scales},
                {&cuda.quaternions,&vk.quaternions},{&cuda.opacity_logits,&vk.opacity_logits},
                {&cuda.sh,&vk.sh}};
            for (const auto& [reference,actual] : pairs) {
                const auto x=reference->to_vector(), y=actual->to_vector();
                double error=0.,norm=0.;
                for(std::size_t i=0;i<x.size();++i) {
                    error+=(x[i]-y[i])*(x[i]-y[i]); norm+=x[i]*x[i];
                }
                const auto relative=std::sqrt(error/std::max(norm,1e-16));
                std::cout << "CUDA/Vulkan fused trajectory relative_l2=" << relative << '\n';
                require(relative < 2e-3, "CUDA/Vulkan fused structure trajectory mismatch");
            }
            std::cout << "Structure Adam tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--memory-only") {
            test_sh_adam_quant();
            test_vulkan_sh_adam_quant();
            test_vulkan_fused_sh_adam();
            test_fused_structure_adam();
            test_fused_structure_adam(photara_tensor::Device::Vulkan);
            test_training_device_cache();
            std::cout << "Memory optimization tests passed\n";
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--sh-quant-only") {
            test_sh_adam_quant();
            test_vulkan_sh_adam_quant();
            test_vulkan_fused_sh_adam();
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "--speedy-only") {
            test_speedy_conservative_schedule();
            test_forward_backward();
            test_speedy_reverse_compositing_oracle();
            test_speedy_vulkan();
            for (auto backend : {photara::splat::TrainingBackend::cuda, photara::splat::TrainingBackend::vulkan}) {
                photara::splat::TrainingOptions invalid;
                invalid.backend = backend;
                invalid.speedy_pruning = true;
                invalid.speedy_every = 0;
                bool rejected = false;
                try { photara::splat::Trainer trainer(invalid); }
                catch (const std::invalid_argument&) { rejected = true; }
                require(rejected, "Speedy-Splat accepted a zero interval");
            }
            std::cout << "Speedy-Splat tests passed\n";
            return 0;
        }
        test_thin_splat_rgb_backward();
        test_pinhole_geometry_finite_differences();
        if (argc > 1 && std::string(argv[1]) == "--densify-photara-only") {
            test_image_error_statistics_are_independent();
            test_source_resolution_and_knn_initialization();
            test_mask_loading();
            test_mask_loss_modes();
            test_contribution_visibility_rejects_occluded_gaussians();
            test_revised_noise_scales_with_scene_units();
            test_geometry_regularization();
            test_densify_statistics_and_oversize_weights();
            test_densify_photara_refinement_decisions();
            test_densify_photara_budgeted_selection_and_panorama_sizes();
            test_densification_cap_stops_densify_photara_growth();
            test_densification_strategies_and_dense_bypass();
            std::cout << "Densify Photara tests passed\n";
            return 0;
        }
        if(argc>1 && std::string(argv[1])=="--fisheye-only") {
            test_colmap_fisheye_and_equirect_loading();
            test_fisheye_parameter_finite_differences();
            test_fisheye_filter_and_supervision();
            test_equirect_depth_convention();
            test_fisheye_equirect_rasterize();
            test_preview_camera_sidecar_roundtrip();
            std::cout<<"Fisheye tests passed\n";
            return 0;
        }
        test_fisheye_parameter_finite_differences();
        test_fisheye_filter_and_supervision();
        test_mvs_camera_conversion();
        test_camera_projection_roundtrip();
        test_equirect_depth_convention();
        test_fisheye_equirect_rasterize();
        test_preview_camera_sidecar_roundtrip();
        test_gggs_3d_filter();
        test_gggs_multi_view_geometry_and_ncc();
        test_geometry_stability_scheduler();
        test_forward_backward();
        test_speedy_conservative_schedule();
        test_speedy_reverse_compositing_oracle();
        test_speedy_vulkan();
        test_compact_pixel_snapshots();
        test_sh_adam_quant();
        test_vulkan_sh_adam_quant();
        test_vulkan_fused_sh_adam();
        test_fused_structure_adam();
        test_fused_structure_adam(photara_tensor::Device::Vulkan);
        test_normal_field_parameterization_and_occupancy();
        test_gaussian_format_roundtrip();
        test_pam_smoke();
        test_pam_cuda_field();
        test_geometry_loss_buffer_finite_differences();
        test_default_multiview_thin_depth_gradient();
        test_sample_depth_batch_boundary();
        test_contribution_visibility_rejects_occluded_gaussians();
        test_alpha_parameter_gradients();
        test_photometric_colour_correction_identity();
        test_bilateral_grid_finite_differences();
        test_ppisp_finite_differences();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
        test_vulkan_colour_correction();
        test_vulkan_ppisp_analytic_gradients();
        test_vulkan_large_grid_backward();
        test_vulkan_corrected_photometric_loss();
        test_vulkan_colour_steps_match_cuda();
#endif
        test_panorama_bilateral_grid_wraps_horizontal_seam();
        test_ppisp_identity_projection_and_bounds();
        test_adam_rejects_non_finite_gradients();
        test_fused_adam_parity();
        test_structure_adam_parity();
        test_active_sh_prefix_adam();
        test_adam_warp_rows_and_reset();
        test_mask_loading();
        test_jpeg_dct_scaled_training_view();
        test_training_device_cache();
        test_training_image_sampling_reference();
        test_compressed_training_cache();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
        test_compressed_training_cache(photara::splat::TrainingBackend::vulkan);
#endif
        test_splat_quantile_selection();
        test_source_resolution_and_knn_initialization();
        test_colmap_text_loading();
        test_colmap_fisheye_and_equirect_loading();
        test_reality_capture_dataset_loading();
        test_openmvs_dataset_loading();
        test_sparse_init_keeps_photo_colors();
        test_mask_loss_modes();
        test_ssim_metric_large_reduction();
        test_ssim_loss_large_reduction();
        test_ssim_loss();
        test_masked_photometric_gradient();
        test_gggs_depth_normal_consistency();
        test_gggs_depth_normal_parameter_gradients();
        test_thin_gaussian_sample_depth_precision();
        test_adc_plus_split_preserves_covariance();
        test_adc_recycled_capacity_repairs_oversize();
        test_revised_noise_scales_with_scene_units();
        test_geometry_regularization();
        test_image_error_statistics_are_independent();
        test_emc_long_axis_split_math();
        test_emc_refine_relocates_and_grows();
        test_emc_revised_noise_gates_and_scales();
        test_effective_rank_regularizer(photara_tensor::Device::CUDA);
        test_effective_rank_regularizer(photara_tensor::Device::Vulkan);
        test_emc_regularizers_match_finite_differences();
        test_densify_statistics_and_oversize_weights();
        test_vulkan_adc_fused();
        test_opacity_progress_summary_matches_host();
        test_dense_adaptive_still_prunes_nonfinite_geometry();
        test_densify_photara_refinement_decisions();
        test_densify_photara_budgeted_selection_and_panorama_sizes();
        test_densification_cap_stops_densify_photara_growth();
        test_densification_strategies_and_dense_bypass();
        std::cout << "splat tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "splat test failed: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (argc > 1 && std::string_view(argv[1]).find("vulkan") != std::string_view::npos) {
        // Retire thread-local rasterizers before the shared device, and the
        // device before the validation layer destroys its process-wide state.
        int status = 1;
        std::thread worker([&] { status = run_splat_tests(argc, argv); });
        worker.join();
        photara_tensor::vulkan::shutdown();
        return status;
    }
#endif
    return run_splat_tests(argc, argv);
}
