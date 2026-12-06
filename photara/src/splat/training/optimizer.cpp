#include "optimizer.hpp"
#include "optimizer_backends.hpp"

#include "photara_tensor/profile.hpp"

#include <stdexcept>

namespace photara::splat::detail {

AdamState make_adam_state(const photara_tensor::Tensor& parameter) {
    photara_tensor::VramScope scope("optimizer.state");
    return {photara_tensor::Tensor::zeros_like(parameter), photara_tensor::Tensor::zeros_like(parameter)};
}

void adam_step(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t group_stride,
    const float secondary_learning_rate,
    const float clamp_min,
    const float clamp_max,
    const float grouped_rest_regularization) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (parameter.device() == photara_tensor::Device::Vulkan) {
        adam_step_vulkan(
            parameter, gradient, state, learning_rate, step, options, group_stride,
            secondary_learning_rate, clamp_min, clamp_max, 0, grouped_rest_regularization);
        return;
    }
#endif
    adam_step_cuda(
        parameter, gradient, state, learning_rate, step, options, group_stride,
        secondary_learning_rate, clamp_min, clamp_max);
}

void adam_step_structure(
    GaussianModel& model,
    const ModelGradients& gradient,
    AdamState& means,
    AdamState& scales,
    AdamState& rotations,
    AdamState& opacity,
    const float means_lr,
    const unsigned step,
    const TrainingOptions& options,
    const float minimum_log_scale,
    const float maximum_log_scale) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (model.means.device() == photara_tensor::Device::Vulkan) {
        adam_step_structure_vulkan(
            model, gradient, means, scales, rotations, opacity, means_lr, step, options,
            minimum_log_scale, maximum_log_scale);
        return;
    }
#endif
    adam_step_structure_cuda(
        model, gradient, means, scales, rotations, opacity, means_lr, step, options,
        minimum_log_scale, maximum_log_scale);
}

void adam_step_active_prefix(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float secondary_learning_rate,
    const float grouped_rest_regularization) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (parameter.device() == photara_tensor::Device::Vulkan) {
        adam_step_vulkan(
            parameter, gradient, state, learning_rate, step, options, full_row_stride,
            secondary_learning_rate, -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), active_row_stride, grouped_rest_regularization);
        return;
    }
#endif
    adam_step_active_prefix_cuda(
        parameter, gradient, state, learning_rate, step, options, full_row_stride,
        active_row_stride, secondary_learning_rate);
}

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
    const float clamp_max) {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (parameter.device() == photara_tensor::Device::CUDA)
        return cuda_backend::adam_step_cuda(
            parameter, gradient, state, learning_rate, step, options, group_stride,
            secondary_learning_rate, clamp_min, clamp_max);
#endif
    throw std::runtime_error("adam_step_cuda: this operation requires the CUDA backend");
}

void zero_adam_rows(const photara_tensor::Tensor& indices, const std::array<AdamState*, 6>& states) {
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
    if (indices.device() == photara_tensor::Device::Vulkan)
        return vulkan_backend::zero_adam_rows(indices, states);
#endif
#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (indices.device() == photara_tensor::Device::CUDA)
        return cuda_backend::zero_adam_rows(indices, states);
#endif
    throw std::runtime_error("zero_adam_rows: requested backend is not enabled");
}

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
    float maximum_log_scale) {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (model.means.device() == photara_tensor::Device::CUDA)
        return cuda_backend::adam_step_structure_cuda(
            model, gradient, means, scales, rotations, opacity, means_lr, step, options,
            minimum_log_scale, maximum_log_scale);
#endif
    throw std::runtime_error("adam_step_structure_cuda: this operation requires the CUDA backend");
}

void adam_step_reduced_second_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t row_stride,
    const float secondary_learning_rate) {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (parameter.device() == photara_tensor::Device::CUDA)
        return cuda_backend::adam_step_reduced_second_cuda(
            parameter, gradient, state, learning_rate, step, options, row_stride,
            secondary_learning_rate);
#endif
    throw std::runtime_error(
        "adam_step_reduced_second_cuda: this operation requires the CUDA backend");
}

void adam_step_active_prefix_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float secondary_learning_rate) {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
    if (parameter.device() == photara_tensor::Device::CUDA)
        return cuda_backend::adam_step_active_prefix_cuda(
            parameter, gradient, state, learning_rate, step, options, full_row_stride,
            active_row_stride, secondary_learning_rate);
#endif
    throw std::runtime_error(
        "adam_step_active_prefix_cuda: this operation requires the CUDA backend");
}

} // namespace photara::splat::detail
