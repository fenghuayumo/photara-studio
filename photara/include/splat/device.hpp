#pragma once

#include "splat/options.hpp"
#include "photara_tensor/tensor.hpp"

namespace photara::splat {

[[nodiscard]] constexpr photara_tensor::Device training_device(const TrainingBackend backend) noexcept {
    return backend == TrainingBackend::vulkan ? photara_tensor::Device::Vulkan
                                              : photara_tensor::Device::CUDA;
}

[[nodiscard]] constexpr photara_tensor::Device training_device(
    const TrainingOptions& options) noexcept {
    return training_device(options.backend);
}

} // namespace photara::splat
