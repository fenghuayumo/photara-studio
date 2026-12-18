#include "training_loss_backends.hpp"
#include "render/geometry_vulkan_dispatch.hpp"
#include "render/rasterizer_vulkan.hpp"

#include <limits>
#include <stdexcept>

namespace photara::splat::detail {

using photara_tensor::Tensor;
using vulkan_geometry::Push;
using vulkan_geometry::camera_push;
using vulkan_geometry::device;
using vulkan_geometry::geometry_gradients;
using vulkan_geometry::launch;
using vulkan_geometry::matrix;

LossGradients compute_normal_field_loss_vulkan(
    const RenderResult& rendered,
    const Camera& camera,
    float weight,
    bool collect_scalar_terms) {
    auto push = camera_push(9, camera);
    if (!rendered.median_depth.is_valid() || !rendered.normal.is_valid() ||
        rendered.median_depth.numel() != push.count || rendered.color.numel() != 3u * push.count)
        throw std::invalid_argument(
            "Normal field loss requires matching color and depth attachments");
    LossGradients result{
        Tensor::zeros_like(rendered.color), Tensor::zeros_like(rendered.alpha),
        Tensor::zeros_like(rendered.median_depth), Tensor::zeros_like(rendered.normal)};
    if (!(weight > 0.F))
        return result;
    push.weight = weight;
    push.camera_count = collect_scalar_terms;
    auto terms = collect_scalar_terms ? Tensor::zeros({std::size_t{push.count}}, device) : Tensor{};
    launch(
        push,
        {rendered.median_depth, rendered.color, matrix(camera), result.depth, result.color, terms});
    if (collect_scalar_terms) {
        result.normal_value = terms.sum().to_vector()[0];
        result.total = result.normal_value;
    }
    return result;
}

void add_depth_normal_loss_vulkan(
    const RenderResult& rendered,
    const Camera& camera,
    float weight,
    LossGradients& gradients,
    bool collect_scalar_terms) {
    if (!rendered.median_depth.is_valid() || !rendered.normal.is_valid()) {
        if (weight > 0.F)
            throw std::invalid_argument("Vulkan depth-normal loss requires geometry attachments");
        return;
    }
    geometry_gradients(rendered, gradients);
    if (!(weight > 0.F))
        return;
    auto push = camera_push(0, camera);
    push.weight = weight;
    push.camera_count = collect_scalar_terms;
    auto terms = collect_scalar_terms ? Tensor::zeros({std::size_t{push.count}}, device) : Tensor{};
    launch(
        push,
        {rendered.median_depth, rendered.normal, {}, gradients.depth, gradients.normal, terms});
    if (collect_scalar_terms) {
        const float value = terms.sum().to_vector()[0];
        gradients.normal_value += value;
        gradients.total += value;
    }
}

void add_alpha_mask_loss_vulkan(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    LossGradients& gradients,
    bool collect_scalar_terms) {
    // Missing rays are not evidence of empty space; validity masks must never
    // supervise opacity, even if transparent mode was selected for the dataset.
    if (!options.use_mask || !target.has_mask || target.mask_is_validity ||
        options.alpha_mode != AlphaMode::transparent || !(options.match_alpha_weight > 0.F))
        return;
    const std::size_t count = static_cast<std::size_t>(target.camera.width) * target.camera.height;
    if (count == 0 || count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid Vulkan transparent mask dimensions");
    for (const auto* tensor : {&rendered.alpha, &target.mask})
        if (!tensor->is_valid() || tensor->device() != device ||
            tensor->dtype() != photara_tensor::DataType::Float32 || !tensor->is_contiguous() ||
            tensor->numel() != count)
            throw std::invalid_argument(
                "Missing or mismatched Vulkan transparent alpha/mask tensors");
    Push push;
    push.mode = 13;
    push.count = static_cast<std::uint32_t>(count);
    push.weight = options.match_alpha_weight;
    push.camera_count = collect_scalar_terms;
    gradients.alpha = Tensor::empty(rendered.alpha.shape(), device);
    const auto terms = collect_scalar_terms ? Tensor::empty({count}, device) : Tensor{};
    launch(push, {rendered.alpha, target.mask, {}, gradients.alpha, {}, terms});
    if (collect_scalar_terms) {
        const float value = terms.sum().to_vector()[0];
        gradients.alpha_value += value;
        gradients.total += value;
    }
}

static void add_supervision_loss_vulkan(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    LossGradients& gradients,
    bool collect_scalar_terms, bool mvs) {
    if (!(options.lambda_d > 0.F || options.lambda_n > 0.F))
        return;
    auto push = camera_push(11, target.camera);
    const auto check = [&](const Tensor& tensor, std::size_t count) {
        if (!tensor.is_valid() || tensor.device() != device || !tensor.is_contiguous() ||
            tensor.dtype() != photara_tensor::DataType::Float32 || tensor.numel() != count)
            throw std::invalid_argument("Missing or mismatched Vulkan AI prior maps");
    };
    geometry_gradients(rendered, gradients);
    const bool mask = target.has_mask && (options.use_mask || target.mask_is_validity);
    if (mask)
        check(target.mask, push.count);
    push.euclidean = (mask ? 1u : 0u) | (mvs ? 2u : 0u);
    push.camera_count = collect_scalar_terms;
    push.focal = options.geometry_epsilon;
    const auto terms =
        collect_scalar_terms ? Tensor::zeros({std::size_t{push.count}}, device) : Tensor{};
    if (options.lambda_d > 0.F) {
        check(rendered.median_depth, push.count);
        check(target.depth, push.count);
        push.weight = options.lambda_d;
        launch(
            push, {rendered.median_depth, target.depth, target.mask, gradients.depth, {}, terms});
        if (collect_scalar_terms) {
            const float value = terms.sum().to_vector()[0];
            gradients.depth_value += value;
            gradients.total += value;
        }
    }
    if (options.lambda_n > 0.F) {
        check(rendered.normal, 3ull * push.count);
        check(target.normal, 3ull * push.count);
        push.mode = 12;
        push.weight = options.lambda_n;
        // A separate zeroed term image is necessary when the depth dispatch
        // skipped pixels that are valid in the independent normal prior.
        const auto normal_terms =
            collect_scalar_terms ? Tensor::zeros({std::size_t{push.count}}, device) : Tensor{};
        launch(
            push,
            {rendered.normal, target.normal, target.mask, gradients.normal, {}, normal_terms});
        if (collect_scalar_terms) {
            const float value = normal_terms.sum().to_vector()[0];
            gradients.normal_value += value;
            gradients.total += value;
        }
    }
}

void add_prior_loss_vulkan(const RenderResult& r,const TrainingView& t,const TrainingOptions& o,
    LossGradients& g,bool collect) {
    add_supervision_loss_vulkan(r,t,o,g,collect,false);
}
void add_mvs_loss_vulkan(const RenderResult& r,const TrainingView& t,const TrainingOptions& o,
    LossGradients& g,bool collect) {
    auto weights=o;
    weights.lambda_d=o.use_mvs_depth?o.depth_weight:0.F;
    weights.lambda_n=o.use_mvs_normals?o.normal_weight:0.F;
    add_supervision_loss_vulkan(r,t,weights,g,collect,true);
}

LossGradients vulkan_backend::compute_training_loss(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    const bool collect_scalar_terms,
    const bool depth_normal_active,
    const bool need_geometry_gradients,
    const bool ai_prior_active) {

    LossGradients result;
    result.alpha = photara_tensor::Tensor::zeros_like(rendered.alpha);
    if (options.photometric_weight > 0.F) {
        const bool mask = target.has_mask && (options.use_mask || target.mask_is_validity);
        result.rgb = vulkan_photometric_loss(
            rendered, target.rgb, target.mask, mask, options.ssim_weight,
            options.photometric_weight, collect_scalar_terms, &result.color);
        result.total = result.rgb;
    } else {
        result.color = photara_tensor::Tensor::zeros_like(rendered.color);
    }
    add_alpha_mask_loss_vulkan(rendered, target, options, result, collect_scalar_terms);
    if (need_geometry_gradients)
        add_depth_normal_loss_vulkan(
            rendered, target.camera, depth_normal_active ? options.depth_normal_weight : 0.F,
            result, collect_scalar_terms);
    if (options.use_mvs_depth || options.use_mvs_normals)
        add_mvs_loss_vulkan(rendered, target, options, result, collect_scalar_terms);
    if (ai_prior_active && (options.lambda_d > 0.F || options.lambda_n > 0.F))
        add_prior_loss_vulkan(rendered, target, options, result, collect_scalar_terms);
    return result;
}

LossGradients vulkan_backend::compute_normal_field_loss(
    const RenderResult& rendered,
    const Camera& camera,
    const float weight,
    const bool collect_scalar_terms) {

    return compute_normal_field_loss_vulkan(rendered, camera, weight, collect_scalar_terms);
}

LossGradients compute_step_loss_vulkan(
    const Rasterizer& rasterizer,
    const RenderResult& rendered,
    const RenderResult& loss_render,
    const TrainingView& target,
    const TrainingView& geometry_target,
    const TrainingOptions& options_,
    bool report_progress,
    bool depth_normal_active,
    bool allocate_geometry_gradients,
    bool ai_prior_active,
    bool owned_color_gradient) {
    LossGradients loss;
    const bool mask_enabled = target.has_mask && (options_.use_mask || target.mask_is_validity);
    // Leave the destination empty so photometric_loss allocates a separate
    // gradient. Edge scores and split directions still read the corrected RGB.
    loss.total = loss.rgb = rasterizer.photometric_loss(
        loss_render, target.rgb, target.mask, mask_enabled, options_.ssim_weight,
        options_.photometric_weight, report_progress, owned_color_gradient ? &loss.color : nullptr);
    loss.alpha = rendered.alpha.is_valid() ? photara_tensor::Tensor::zeros_like(rendered.alpha)
                                           : photara_tensor::Tensor{};
    detail::add_alpha_mask_loss_vulkan(rendered, target, options_, loss, report_progress);
    if (allocate_geometry_gradients)
        detail::add_depth_normal_loss_vulkan(
            rendered, geometry_target.camera,
            depth_normal_active ? options_.depth_normal_weight : 0.F, loss, report_progress);
    if (options_.use_mvs_depth || options_.use_mvs_normals)
        detail::add_mvs_loss_vulkan(rendered, target, options_, loss, report_progress);
    if (ai_prior_active)
        detail::add_prior_loss_vulkan(rendered, target, options_, loss, report_progress);
    return loss;
}

} // namespace photara::splat::detail
