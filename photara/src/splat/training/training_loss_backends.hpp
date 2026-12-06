#pragma once

#include "training_dispatch.hpp"

namespace photara::splat::detail {

#if defined(PHOTARA_HAS_CUDA_SPLAT)
namespace cuda_backend {

decltype(detail::compute_training_loss) compute_training_loss;
decltype(detail::compute_normal_field_loss) compute_normal_field_loss;

} // namespace cuda_backend
#endif

#if defined(PHOTARA_TENSOR_HAS_VULKAN)
namespace vulkan_backend {

decltype(detail::compute_training_loss) compute_training_loss;
decltype(detail::compute_normal_field_loss) compute_normal_field_loss;

} // namespace vulkan_backend

decltype(compute_step_loss) compute_step_loss_vulkan;
#endif

} // namespace photara::splat::detail
