#include "training/cuda_backend.hpp"
#include "training/vulkan_backend.hpp"
#include "photara_tensor/profile.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace photara::splat::detail {
void pam_accumulate_occupancy_cuda(
    photara_tensor::Tensor& occupancy,
    photara_tensor::Tensor& observed,
    const photara_tensor::Tensor& values,
    const photara_tensor::Tensor& foreground,
    const photara_tensor::Tensor& background,
    const photara_tensor::Tensor& visibility) {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (occupancy.device() == photara_tensor::Device::CUDA)
        return cuda_backend::pam_accumulate_occupancy_cuda(
            occupancy, observed, values, foreground, background, visibility);
#endif
    throw std::runtime_error(
        "pam_accumulate_occupancy_cuda: this operation requires the CUDA backend");
}

photara_tensor::Tensor pam_field_gradients(
    const PamGpuField& field,
    const photara_tensor::Tensor& points,
    unsigned neighbors) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (points.device() == photara_tensor::Device::Vulkan)
        return vulkan_backend::pam_field_gradients(field, points, neighbors);
#endif
#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (points.device() == photara_tensor::Device::CUDA)
        return cuda_backend::pam_field_gradients(field, points, neighbors);
#endif
    throw std::runtime_error("pam_field_gradients: requested backend is not enabled");
}

void pam_refine_points(
    const PamGpuField& field,
    photara_tensor::Tensor& points,
    const photara_tensor::Tensor& occupancy,
    unsigned neighbors,
    float iso_value,
    float minimum_gradient_norm_squared,
    float step) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (points.device() == photara_tensor::Device::Vulkan)
        return vulkan_backend::pam_refine_points(
            field, points, occupancy, neighbors, iso_value, minimum_gradient_norm_squared, step);
#endif
#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (points.device() == photara_tensor::Device::CUDA)
        return cuda_backend::pam_refine_points(
            field, points, occupancy, neighbors, iso_value, minimum_gradient_norm_squared, step);
#endif
    throw std::runtime_error("pam_refine_points: requested backend is not enabled");
}

} // namespace photara::splat::detail
