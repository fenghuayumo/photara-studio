#pragma once
#include "splat/visualize.hpp"
#include <limits>

namespace photara::splat::detail {
struct DiagnosticPush {
    unsigned pixels{}, stage{}, channel{}, grayscale{}, world{};
    float near_depth{}, far_depth{};
    float rotation[9]{};
};
inline DiagnosticPush diagnostic_push(const Camera& camera, const VisualizeOptions& options) {
    DiagnosticPush push;
    push.pixels = camera.width * camera.height;
    push.channel = static_cast<unsigned>(options.channel);
    push.grayscale = options.grayscale_depth;
    push.world = options.world_normals;
    push.near_depth = options.depth_near;
    push.far_depth = options.depth_far;
    const auto& m = camera.world_to_camera;
    const float rotation[] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
    std::copy(std::begin(rotation), std::end(rotation), push.rotation);
    return push;
}
#if defined(PHOTARA_HAS_CUDA_SPLAT)
photara_tensor::Tensor visualize_overlay_cuda(
    const GaussianModel&,
    const Camera&,
    const VisualizeOptions&);
photara_tensor::Tensor visualize_diagnostics_cuda(
    const RenderResult&,
    const Camera&,
    const VisualizeOptions&);
#endif
#if defined(PHOTARA_TENSOR_HAS_VULKAN)
photara_tensor::Tensor visualize_points_vulkan(const GaussianModel&, const Camera&, const VisualizeOptions&);
photara_tensor::Tensor visualize_diagnostics_vulkan(
    const RenderResult& rendered,
    const Camera& camera,
    const VisualizeOptions& options);
#endif
} // namespace photara::splat::detail
