#pragma once

#include "splat/options.hpp"
#include "splat/types.hpp"

#include <array>
#include <cstddef>
#include <limits>

namespace photara::splat::detail {

// Backend-neutral Adam state. The tensor device selects the CUDA or Vulkan
// implementation; callers use the same functions and training options.
struct AdamState {
    photara_tensor::Tensor first;
    photara_tensor::Tensor second;
};

AdamState make_adam_state(const photara_tensor::Tensor& parameter);

void adam_step(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t group_stride = 0,
    float secondary_learning_rate = 0.F,
    float clamp_min = -std::numeric_limits<float>::infinity(),
    float clamp_max = std::numeric_limits<float>::infinity(),
    float grouped_rest_regularization = 0.F);

// CUDA fuses the four structure groups into one kernel. Vulkan dispatches the
// same operation through device Adam while preserving the identical public API.
void adam_step_structure(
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

// Leave inactive higher-order SH coefficients and both moments untouched.
void adam_step_active_prefix(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    float learning_rate,
    unsigned step,
    const TrainingOptions& options,
    std::size_t full_row_stride,
    std::size_t active_row_stride,
    float secondary_learning_rate,
    float grouped_rest_regularization = 0.F);

// Clear selected parent moments without temporary zero tensors or per-state scatters.
void zero_adam_rows(const photara_tensor::Tensor& indices, const std::array<AdamState*, 6>& states);

} // namespace photara::splat::detail
