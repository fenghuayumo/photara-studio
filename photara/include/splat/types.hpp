#pragma once

#include "core/camera_projection.hpp"
#include "splat/options.hpp"
#include "photara_tensor/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace photara::splat {

// Camera matrices follow Photara's world-to-camera convention. The
// rasterizer-facing matrix is stored transposed/contiguous, matching the
// column-major layout used by the CUDA GGGS kernels.
struct Camera {
    std::array<float, 16> world_to_camera{};
    std::array<float, 3> position{};
    float fx{1.F};
    float fy{1.F};
    float cx{0.F};
    float cy{0.F};
    std::uint32_t width{};
    std::uint32_t height{};
    CameraModel model{CameraModel::pinhole};
    // Editor preview only: parallel rays; fx/fy are pixels per world unit.
    bool orthographic{false};
    // OpenCV fisheye k1..k4. Unused for pinhole and equirectangular.
    float k1{0.F};
    float k2{0.F};
    float k3{0.F};
    float k4{0.F};
};

struct GaussianModel {
    RenderMethod render_method{RenderMethod::gaussian_3dgs};
    SplatFilterMode filter_mode{SplatFilterMode::classic};
    photara_tensor::Tensor means;          // [N,3], world space
    photara_tensor::Tensor log_scales;     // [N,3]
    photara_tensor::Tensor quaternions;    // [N,4], scalar-first
    photara_tensor::Tensor opacity_logits; // [N,1]
    photara_tensor::Tensor sh;             // [N,K,3]
    // GaussianWrapping normal-field features. xyz is a learnable direction;
    // w is an orientation logit. The surface normal used by training/PAM is
    // normalize(xyz) * tanh(w). Kept optional for legacy 3DGS PLY files.
    photara_tensor::Tensor normal_features; // [N,4], optional
    // Mip-Splatting screen-space footprint converted to a world-space radius.
    // This is derived state (no gradient) and is recomputed as means change.
    photara_tensor::Tensor filter_3d; // [N,1], optional
    unsigned sh_degree{3};

    [[nodiscard]] std::size_t size() const noexcept {
        return means.is_valid() && means.shape().rank() > 0 ? means.shape()[0] : 0;
    }
};

struct TrainingView {
    Camera camera;
    photara_tensor::Tensor rgb;    // [3,H,W], linear float RGB
    photara_tensor::Tensor gray;   // [H,W], optional NCC luminance
    photara_tensor::Tensor depth;  // [H,W], zero when unavailable
    photara_tensor::Tensor normal; // [3,H,W], camera space
    photara_tensor::Tensor mask;   // [H,W], 0 or 1
    bool has_mask{false};
    // The mask denotes available source pixels, not object occupancy.
    // Such a mask never generates alpha supervision.
    bool mask_is_validity{false};
};

struct ModelGradients {
    photara_tensor::Tensor means;
    photara_tensor::Tensor log_scales;
    photara_tensor::Tensor quaternions;
    photara_tensor::Tensor opacity_logits;
    photara_tensor::Tensor sh;
    photara_tensor::Tensor normal_features;
    // Gradient of RasterizeOptions::colors_precomp. This is populated only
    // for an explicit precomputed-color render (normal-field training).
    photara_tensor::Tensor colors_precomp;
    // Per-Gaussian image-plane refine weight emitted by the GGGS backward
    // kernel. This drives default/ADC+/Densify Photara densification.
    photara_tensor::Tensor refine_weight;
    // Error-map densify score: sum(error * alpha * T) and sum(alpha * T).
    photara_tensor::Tensor densify_weight;
    photara_tensor::Tensor densify_weight_den;
    // Packed 3DGS key [N,2] (pixel ID, float bits of error * alpha * T).
    photara_tensor::Tensor detail_pixels;
};

struct RasterContextImpl;

struct RasterContext {
    std::shared_ptr<RasterContextImpl> impl;
    // Backend-owned opaque state. CUDA continues to use impl; Vulkan keeps
    // its device frame/loss state here without leaking Vulkan types into the
    // public model and trainer API.
    std::shared_ptr<void> backend_impl;
};

struct RenderResult {
    photara_tensor::Tensor color;        // [3,H,W]
    photara_tensor::Tensor alpha;        // [H,W]
    photara_tensor::Tensor median_depth; // [H,W]
    photara_tensor::Tensor normal;       // [3,H,W]
    photara_tensor::Tensor radii;        // [N], int32
    // [N], 1 only when the Gaussian survives alpha/transmittance tests and
    // contributes to at least one pixel. This is stricter than radii > 0,
    // which only means that the Gaussian projected into the camera frustum.
    photara_tensor::Tensor visibility;
    RasterContext context;
    int rendered_instances{};
};

struct DepthSampleContextImpl;

struct DepthSampleResult {
    photara_tensor::Tensor camera_points; // [P,3], neighbour camera space
    photara_tensor::Tensor inside;        // [P], CUDA bool / Vulkan int32 flags
    std::shared_ptr<DepthSampleContextImpl> context;
    std::shared_ptr<void> backend_impl;
};

struct DepthSampleGradients {
    ModelGradients model;
    photara_tensor::Tensor points; // [P,3], world space
};

struct OccupancyResult {
    // GaussianWrapping calls this alpha_integrated: 1 - transmittance at each
    // world-space query point along the selected camera ray.
    photara_tensor::Tensor occupancy; // [P]
    photara_tensor::Tensor inside;    // [P], bool camera-frustum membership
};

} // namespace photara::splat
