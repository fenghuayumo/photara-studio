#include "vulkan_backend.hpp"
#include "render/geometry_vulkan.hpp"
#include "photara_tensor/vulkan/ops.hpp"
#include "photara_tensor/vulkan/backend.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <climits>
#include <stdexcept>

namespace photara::splat::detail {

std::array<float, 6> vulkan_backend::percentile_bounds(
    const photara_tensor::Tensor& means,
    const float percentile) {

    if (means.numel() == 0)
        return {-1.F, -1.F, -1.F, 1.F, 1.F, 1.F};
    return photara_tensor::vulkan::quantile_bounds(means, percentile);
}

photara_tensor::Tensor vulkan_backend::normal_features_to_normals(
    const photara_tensor::Tensor& normal_features) {

    return normal_features_to_normals_vulkan(normal_features);
}

photara_tensor::Tensor vulkan_backend::normal_features_backward(
    const photara_tensor::Tensor& normal_features,
    const photara_tensor::Tensor& grad_normals) {

    return normal_features_backward_vulkan(normal_features, grad_normals);
}

PruneMasks vulkan_backend::prune_masks(
    const GaussianModel& model,
    const float minimum_opacity,
    const float maximum_bounds,
    const std::array<float, 3>& scene_center) {

    const std::size_t count = model.size();
    const auto device = model.means.device();
    PruneMasks masks{
        photara_tensor::Tensor::zeros_bool({count}, device),
        photara_tensor::Tensor::zeros_bool({count}, device),
        photara_tensor::Tensor::empty({count}, device)};
    if (count == 0)
        return masks;

    // One fused dispatch, matching the CUDA implementation. The first
    // version of this port composed ~30 Photara Tensor ops; besides paying a
    // barrier per dispatch it also tripped the [N] x [N, 3] broadcast
    // outer-product quirk (a 41 GB request). Row-local logic belongs in
    // one shader.
    photara_tensor::vulkan::prune_masks(
        model.means, model.log_scales, model.quaternions, model.opacity_logits, model.sh,
        masks.keep, masks.hard, masks.opacities, minimum_opacity, maximum_bounds, scene_center[0],
        scene_center[1], scene_center[2]);
    return masks;
}

photara_tensor::Tensor vulkan_backend::compute_3d_filter(
    const photara_tensor::Tensor& means,
    const std::vector<Camera>& cameras,
    const float minimum_scale_factor) {

    return compute_3d_filter_vulkan(means, cameras, minimum_scale_factor);
}

MultiViewLoss vulkan_backend::add_multi_view_loss(
    const photara_tensor::Tensor& sampled_neighbour_points,
    const photara_tensor::Tensor& sampled_inside,
    const RenderResult& reference_render,
    const TrainingView& reference,
    const TrainingView& neighbour,
    const TrainingOptions& options,
    LossGradients& gradients,
    photara_tensor::Tensor& grad_sampled_points,
    const bool collect_scalar_terms,
    photara_tensor::Tensor* stability_accumulator) {

    const std::size_t pixels =
        static_cast<std::size_t>(reference.camera.width) * reference.camera.height;
    if (pixels == 0 ||
        (options.multi_view_geo_weight <= 0.F && options.multi_view_ncc_weight <= 0.F))
        return {};

    return add_multi_view_loss_vulkan(
        sampled_neighbour_points, sampled_inside, reference_render, reference, neighbour, options,
        gradients, grad_sampled_points, collect_scalar_terms, stability_accumulator);
}

GeometryDistributionSummary vulkan_backend::summarize_geometry_distribution(
    const GaussianModel& model) {

    return summarize_geometry_distribution_vulkan(model);
}

photara_tensor::Tensor vulkan_backend::unproject_depth_to_world(
    const photara_tensor::Tensor& depth,
    const Camera& camera,
    const photara_tensor::Tensor& reference_mask) {
    return unproject_depth_to_world_vulkan(depth, camera, reference_mask);
}

void vulkan_backend::add_sample_depth_point_gradients(
    const Camera& reference_camera,
    const photara_tensor::Tensor& grad_world_points,
    LossGradients& image_gradients) {

    add_sample_depth_point_gradients_vulkan(reference_camera, grad_world_points, image_gradients);
    return;
}

void vulkan_backend::add_sample_depth_model_gradients(
    const DepthSampleGradients& sample_gradients,
    ModelGradients& model_gradients) {

    // Raster gradients are slices of a packed device allocation. Generic
    // Tensor view assignment uses host pointers; copy_from preserves the
    // slice and records a Vulkan copy, including its byte offset.
    model_gradients.means.copy_from(model_gradients.means.add(sample_gradients.model.means));
    model_gradients.log_scales.copy_from(
        model_gradients.log_scales.add(sample_gradients.model.log_scales));
    model_gradients.quaternions.copy_from(
        model_gradients.quaternions.add(sample_gradients.model.quaternions));
    model_gradients.opacity_logits.copy_from(
        model_gradients.opacity_logits.add(sample_gradients.model.opacity_logits));
    return;
}

void vulkan_backend::add_geometry_regularization(
    const GaussianModel& model,
    ModelGradients& gradients,
    const float opacity_weight,
    const float scale_weight) {

    const std::size_t count = model.size();
    if (count == 0 || (!(opacity_weight > 0.F) && !(scale_weight > 0.F)))
        return;

    if (opacity_weight > 0.F) {
        const auto invalid = model.opacity_logits.isfinite().logical_not();
        const auto logits = model.opacity_logits.masked_fill(invalid, 0.F);
        const auto alpha = logits.neg().exp().add(1.F).reciprocal();
        const auto prior =
            (alpha * alpha.neg().add(1.F) * (opacity_weight / static_cast<float>(count)))
                .masked_fill(invalid, 0.F);
        gradients.opacity_logits.copy_from(gradients.opacity_logits.add(prior));
    }
    if (scale_weight > 0.F) {
        const auto invalid =
            model.log_scales.isfinite().logical_not().logical_or(model.log_scales.le(-40.F));
        const auto scales = model.log_scales.masked_fill(invalid, 0.F).exp();
        const auto prior =
            (scales * (scale_weight / (3.F * static_cast<float>(count)))).masked_fill(invalid, 0.F);
        gradients.log_scales.copy_from(gradients.log_scales.add(prior));
    }
    return;
}

photara_tensor::Tensor vulkan_backend::panorama_densification_sizes(
    const GaussianModel& model,
    const std::array<float, 3>& camera_position,
    const float screen_threshold,
    const float scale_modifier) {

    const auto device = model.means.device();
    auto sizes = photara_tensor::Tensor::empty({model.size()}, device);
    if (model.size() == 0)
        return sizes;
    constexpr float k_angular_threshold_radians = 30.F * std::numbers::pi_v<float> / 180.F;

    photara_tensor::vulkan::panorama_sizes(
        model.means, model.log_scales, model.quaternions, sizes, camera_position[0],
        camera_position[1], camera_position[2], screen_threshold / k_angular_threshold_radians,
        scale_modifier);
    return sizes;
}

void vulkan_backend::apply_shape_regularizers(
    GaussianModel& model,
    ModelGradients& gradients,
    const float erank_weight,
    const float erank_s3_weight,
    const float quat_weight,
    const float axis_ratio_weight,
    const float max_axis_ratio) {

    if (model.size() == 0)
        return;

    photara_tensor::vulkan::apply_shape_regularizers(
        model.log_scales, model.quaternions, gradients.log_scales, gradients.quaternions,
        erank_weight, erank_s3_weight, quat_weight, axis_ratio_weight, max_axis_ratio);
    return;
}

void vulkan_backend::apply_oversize_penalty(
    GaussianModel& model,
    const photara_tensor::Tensor& radii,
    const float inverse_resolution,
    const float screen_limit,
    const float penalty,
    const float scales_lr) {

    if (model.size() == 0 || !radii.is_valid() || radii.numel() != model.size() ||
        !(screen_limit > 0.F) || !(penalty > 0.F))
        return;

    photara_tensor::vulkan::apply_oversize_penalty(
        model.log_scales, radii, inverse_resolution, screen_limit, penalty, scales_lr);
    return;
}

void vulkan_backend::apply_adc_decay(
    GaussianModel& model,
    const float opacity_decay,
    const float scale_decay) {

    if (model.size() == 0)
        return;
    const float scale_factor = std::max(1.F - scale_decay, 1e-6F);

    auto opacity =
        model.opacity_logits.sigmoid().sub(std::max(opacity_decay, 0.F)).clamp(1e-7F, 1.F - 1e-7F);
    model.opacity_logits = opacity.div(opacity.mul(-1.F).add(1.F)).log();
    model.log_scales = model.log_scales.add(std::log(scale_factor));
    return;
}

void vulkan_backend::clip_log_scale_by_screen(
    photara_tensor::Tensor& log_scales,
    const photara_tensor::Tensor& screens,
    const float screen_threshold,
    const float hardness) {

    const std::size_t count = screens.numel();
    if (count == 0 || !(screen_threshold > 0.F))
        return;

    auto oversize = screens.div(screen_threshold).clamp_min(1.F);
    if (std::isfinite(hardness))
        oversize = oversize.clamp_max(hardness);
    log_scales = log_scales.sub(oversize.log().unsqueeze(1));
    return;
}

} // namespace photara::splat::detail
