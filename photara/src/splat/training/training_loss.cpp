#include "training_loss_backends.hpp"

#include <stdexcept>

namespace photara::splat::detail {

LossGradients compute_step_loss(
    const Rasterizer& rasterizer,
    const RenderResult& rendered,
    const RenderResult& loss_render,
    const TrainingView& target,
    const TrainingView& geometry_target,
    const TrainingOptions& options,
    bool report_progress,
    bool depth_normal_active,
    bool allocate_geometry_gradients,
    bool ai_prior_active,
    bool owned_color_gradient) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (target.rgb.device() == photara_tensor::Device::Vulkan)
        return compute_step_loss_vulkan(
            rasterizer, rendered, loss_render, target, geometry_target, options, report_progress,
            depth_normal_active, allocate_geometry_gradients, ai_prior_active,
            owned_color_gradient);
#endif
    return compute_training_loss(
        loss_render, geometry_target, options, report_progress, depth_normal_active,
        allocate_geometry_gradients, ai_prior_active);
}

LossGradients compute_training_loss(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    const bool collect_scalar_terms,
    const bool depth_normal_active,
    const bool need_geometry_gradients,
    const bool ai_prior_active) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (rendered.median_depth.device() == photara_tensor::Device::Vulkan ||
        rendered.color.device() == photara_tensor::Device::Vulkan)
        return vulkan_backend::compute_training_loss(
            rendered, target, options, collect_scalar_terms, depth_normal_active,
            need_geometry_gradients, ai_prior_active);
#endif
#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (rendered.median_depth.device() == photara_tensor::Device::CUDA ||
        rendered.color.device() == photara_tensor::Device::CUDA)
        return cuda_backend::compute_training_loss(
            rendered, target, options, collect_scalar_terms, depth_normal_active,
            need_geometry_gradients, ai_prior_active);
#endif
    throw std::runtime_error("compute_training_loss: requested backend is not enabled");
}

LossGradients compute_normal_field_loss(
    const RenderResult& rendered,
    const Camera& camera,
    const float weight,
    const bool collect_scalar_terms) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (rendered.color.device() == photara_tensor::Device::Vulkan)
        return vulkan_backend::compute_normal_field_loss(
            rendered, camera, weight, collect_scalar_terms);
#endif
#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (rendered.color.device() == photara_tensor::Device::CUDA)
        return cuda_backend::compute_normal_field_loss(
            rendered, camera, weight, collect_scalar_terms);
#endif
    throw std::runtime_error("compute_normal_field_loss: requested backend is not enabled");
}

} // namespace photara::splat::detail
