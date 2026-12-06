#pragma once

#include "../training/ops.hpp"

namespace photara::splat::detail {

photara_tensor::Tensor normal_features_to_normals_vulkan(const photara_tensor::Tensor& features);
photara_tensor::Tensor normal_features_from_smallest_axis_vulkan(const GaussianModel& model);
photara_tensor::Tensor normal_features_backward_vulkan(
    const photara_tensor::Tensor& features,
    const photara_tensor::Tensor& gradient);
LossGradients compute_normal_field_loss_vulkan(
    const RenderResult& rendered,
    const Camera& camera,
    float weight,
    bool collect_scalar_terms);

// These passes use the shared Photara Tensor Vulkan device. Only optional reduced
// logging terms cross to the host; images and parameter gradients stay resident.
void add_depth_normal_loss_vulkan(
    const RenderResult& rendered,
    const Camera& camera,
    float weight,
    LossGradients& gradients,
    bool collect_scalar_terms);
void add_mvs_loss_vulkan(const RenderResult&, const TrainingView&, const TrainingOptions&,
    LossGradients&, bool collect_scalar_terms);
void add_prior_loss_vulkan(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    LossGradients& gradients,
    bool collect_scalar_terms);
void add_alpha_mask_loss_vulkan(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    LossGradients& gradients,
    bool collect_scalar_terms);
photara_tensor::Tensor compute_3d_filter_vulkan(
    const photara_tensor::Tensor& means,
    const std::vector<Camera>& cameras,
    float minimum_scale_factor);
photara_tensor::Tensor unproject_depth_to_world_vulkan(
    const photara_tensor::Tensor& depth,
    const Camera& camera,
    const photara_tensor::Tensor& reference_mask);
void add_sample_depth_point_gradients_vulkan(
    const Camera& camera,
    const photara_tensor::Tensor& points,
    LossGradients& gradients);
MultiViewLoss add_multi_view_loss_vulkan(
    const photara_tensor::Tensor& points,
    const photara_tensor::Tensor& inside,
    const RenderResult& rendered,
    const TrainingView& reference,
    const TrainingView& neighbour,
    const TrainingOptions& options,
    LossGradients& gradients,
    photara_tensor::Tensor& point_gradient,
    bool collect_scalar_terms,
    photara_tensor::Tensor* stability);
GeometryDistributionSummary summarize_geometry_distribution_vulkan(const GaussianModel& model);

} // namespace photara::splat::detail
