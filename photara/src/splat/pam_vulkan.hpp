#pragma once
#include "pam_ops.hpp"
namespace photara::splat::detail {
photara_tensor::Tensor pam_field_gradients_vulkan(
    const PamGpuField&,
    const photara_tensor::Tensor&,
    unsigned);
void pam_refine_points_vulkan(
    const PamGpuField&,
    photara_tensor::Tensor&,
    const photara_tensor::Tensor&,
    unsigned,
    float,
    float,
    float);
} // namespace photara::splat::detail
