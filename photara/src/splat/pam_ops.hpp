#pragma once

#include "splat/types.hpp"

namespace photara::splat::detail {

// Balanced KD tree and activated Gaussian field for device projection.
// Nodes: [point, left, right, axis]. Field rows: mean(3), normal(3),
// inverse variance(3), column-major rotation(9), opacity(1).
struct PamGpuField {
    photara_tensor::Tensor nodes;
    photara_tensor::Tensor values;
    int root{-1};
    photara_tensor::Tensor bounds; // Per-node subtree bounds: minimum(3), maximum(3).
};

inline constexpr unsigned pam_gpu_max_neighbors = 64;

PamGpuField make_pam_gpu_field(const GaussianModel& model);

photara_tensor::Tensor pam_field_gradients(
    const PamGpuField& field,
    const photara_tensor::Tensor& points,
    unsigned neighbors);

void pam_refine_points(
    const PamGpuField& field,
    photara_tensor::Tensor& points,
    const photara_tensor::Tensor& occupancy,
    unsigned neighbors,
    float iso_value,
    float minimum_gradient_norm_squared,
    float step);

// Reduce a view into initialized occupancy/visibility accumulators. Foreground
// votes min occupancy; explicit background votes zero. Missing background means
// no background votes; missing visibility uses the foreground/frustum mask.
void pam_accumulate_occupancy_cuda(
    photara_tensor::Tensor& occupancy,
    photara_tensor::Tensor& observed,
    const photara_tensor::Tensor& view_occupancy,
    const photara_tensor::Tensor& foreground,
    const photara_tensor::Tensor& background = {},
    const photara_tensor::Tensor& visibility = {});

} // namespace photara::splat::detail
