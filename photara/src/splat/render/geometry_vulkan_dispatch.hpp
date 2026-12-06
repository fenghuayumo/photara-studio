#pragma once

#include "geometry_vulkan.hpp"

#include <array>
#include <cstdint>

namespace photara::splat::detail::vulkan_geometry {

inline constexpr auto device = photara_tensor::Device::Vulkan;

struct Push {
    std::uint32_t mode{}, count{}, width{}, height{};
    float fx{}, fy{}, cx{}, cy{}, weight{}, focal{};
    std::uint32_t camera_count{}, euclidean{};
    std::uint32_t camera_model{};
    float k1{}, k2{}, k3{}, k4{};
    std::uint32_t has_reference_mask{};
};
static_assert(sizeof(Push) == 72);

void launch(Push push, const std::array<photara_tensor::Tensor, 6>& tensors);
Push camera_push(std::uint32_t mode, const Camera& camera);
photara_tensor::Tensor matrix(const Camera& camera);
void geometry_gradients(const RenderResult& rendered, LossGradients& gradients);

} // namespace photara::splat::detail::vulkan_geometry
