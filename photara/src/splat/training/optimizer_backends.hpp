#pragma once

#include "optimizer.hpp"

namespace photara::splat::detail {

void adam_step_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t group_stride,
    float secondary_learning_rate,
    float clamp_min,
    float clamp_max);
void adam_step_structure_cuda(
    GaussianModel& model,
    const ModelGradients& gradient,
    AdamState& means,
    AdamState& scales,
    AdamState& rotations,
    AdamState& opacity,
    float means_lr,
    unsigned step,
    const TrainingOptions& options,
    float minimum_log_scale,
    float maximum_log_scale);
void adam_step_reduced_second_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t row_stride,
    float secondary_learning_rate);
void adam_step_active_prefix_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t full_row_stride,
    std::size_t active_row_stride,
    float secondary_learning_rate);

#if defined(PHOTARA_HAS_CUDA_SPLAT)
namespace cuda_backend {

void adam_step_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t group_stride,
    const float secondary_learning_rate,
    const float clamp_min,
    const float clamp_max);

void zero_adam_rows(const photara_tensor::Tensor& indices, const std::array<AdamState*, 6>& states);

void adam_step_structure_cuda(
    GaussianModel& model,
    const ModelGradients& gradient,
    AdamState& means,
    AdamState& scales,
    AdamState& rotations,
    AdamState& opacity,
    float means_lr,
    unsigned step,
    const TrainingOptions& options,
    float minimum_log_scale,
    float maximum_log_scale);

void adam_step_reduced_second_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t row_stride,
    const float secondary_learning_rate);

void adam_step_active_prefix_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float secondary_learning_rate);

} // namespace cuda_backend
#endif

#ifdef PHOTARA_TENSOR_HAS_VULKAN
namespace vulkan_backend {

void zero_adam_rows(const photara_tensor::Tensor& indices, const std::array<AdamState*, 6>& states);

} // namespace vulkan_backend

void adam_step_vulkan(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t group_stride,
    float secondary_learning_rate,
    float clamp_min,
    float clamp_max,
    std::size_t active_row_stride = 0,
    float grouped_rest_regularization = 0.F);
void adam_step_structure_vulkan(
    GaussianModel& model,
    const ModelGradients& gradient,
    AdamState& means,
    AdamState& scales,
    AdamState& rotations,
    AdamState& opacity,
    float means_lr,
    unsigned step,
    const TrainingOptions& options,
    float minimum_log_scale,
    float maximum_log_scale);
#endif

} // namespace photara::splat::detail
