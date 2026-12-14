#pragma once

#include "splat/types.hpp"

#include <limits>

namespace photara::splat {

struct RasterizeOptions {
    RasterizationPolicy rasterization;
    unsigned active_sh_degree{0};
    std::array<float, 3> background{0.F, 0.F, 0.F};
    float kernel_size{0.F};
    float scale_modifier{1.F};
    bool require_depth{true};
    // Forward-only Vulkan preview. Never enabled on a training render.
    bool preview_rings{false};
    float preview_ring_scale{2.828427F};
    // Vulkan keeps its live render frame in the backend context. Training can
    // skip color/alpha materialization unless a host preview needs the copies.
    bool copy_attachments{true};
    // Vulkan colour correction only needs an owned RGB tensor. Skipping the
    // alpha copy also avoids allocating a matching zero-gradient tensor.
    bool copy_color_only{false};
    // Transparent-mask supervision needs owned alpha without forcing an RGB
    // copy or any depth/normal attachments.
    bool copy_alpha{false};
    // Vulkan training consumes contribution visibility only after backward.
    // Deferring its uint32-to-float conversion lets that dispatch join the
    // densification/optimizer batch instead of forcing a queue hand-off before
    // the photometric loss. Regular render callers keep the eager default.
    bool defer_visibility{false};
    // Vulkan auxiliary colors: consume primary backward first and keep
    // geometry/camera unchanged. Overwrites internal frame and snapshots.
    bool reuse_projection{false};
    bool debug{false};
    // Inference/preview callers can omit all backward-only pixel state.
    bool record_backward_state{true};
    // 3DGS analysis passes can keep contributor counts and sorted indices
    // without the per-bucket snapshots needed by backward().
    bool record_contributor_counts{false};
    bool compact_pixel_snapshots{true};
    bool compact_instance_storage{true};
    std::size_t snapshot_compaction_threshold{512ULL * 1024 * 1024};
    // Multi-view point queries (sample_depth): median-depth seed window in
    // world units, and the bracket width at which refinement stops. Zero keeps
    // the wide default search (+/-200 with 8 refinements). Thin surfaces need
    // accurate roots for the implicit median-depth backward pass.
    float point_depth_bracket{0.F};
    float point_depth_tolerance{0.F};
    // Optional [N,3] world-space feature colors. When present, SH evaluation
    // is bypassed and backward returns ModelGradients::colors_precomp.
    photara_tensor::Tensor colors_precomp;
    // Request per-Gaussian visible residual peaks in CUDA 3DGS backward.
    bool record_detail_pixels{false};
    // CUDA backward can omit the screen-gradient reduction after refinement stops.
    bool record_refine_weight{true};
    // Optional CUDA 3DGS [N] accumulator. Backward takes max(alpha * T)
    // in place across views until the caller starts a new window.
    photara_tensor::Tensor contribution_peak;
};

template <typename RenderOptions>
inline void configure_rasterization(RenderOptions& raster, const TrainingOptions& training) {
    raster.rasterization = training.rasterization;
    const bool mip2d = training.filter_mode == SplatFilterMode::mip_2d ||
                       training.filter_mode == SplatFilterMode::mip;
    raster.kernel_size = mip2d ? 0.1F : 0.3F;
    raster.rasterization.compensate_2d = mip2d;
}

// Geometry consumers use integer pixel indices. Match the rays sampled by
// rasterization when the requested convention places samples at x+0.5/y+0.5.
inline Camera raster_sample_camera(Camera camera, const RasterizeOptions& options) {
    camera.cx -= options.rasterization.pixel_center_offset;
    camera.cy -= options.rasterization.pixel_center_offset;
    return camera;
}

struct SHAdamUpdate {
    photara_tensor::Tensor first;
    float lr{}, rest_lr{}, beta1{.9F}, beta2{.999F};
    float correction1{1.F}, correction2{1.F}, epsilon{1e-8F};
    float regularization_weight{};
    // `first` stores FP16 normalized update u; packed/bounds store the
    // uint8 log-second state.
    photara_tensor::Tensor packed;
    photara_tensor::Tensor bounds;
};

struct StructureAdamUpdate {
    photara_tensor::Tensor means_first, means_second;
    photara_tensor::Tensor scales_first, scales_second;
    photara_tensor::Tensor rotations_first, rotations_second;
    photara_tensor::Tensor opacity_first, opacity_second;
    float means_lr{}, scales_lr{}, quaternions_lr{}, opacities_lr{};
    float beta1{.9F}, beta2{.999F};
    float correction1{1.F}, correction2{1.F}, epsilon{1e-15F};
    float minimum_log_scale{-std::numeric_limits<float>::infinity()};
    float maximum_log_scale{std::numeric_limits<float>::infinity()};
    float opacity_reg{};
    float scale_reg{};
    float shape_erank_reg{};
    float shape_erank_s3_reg{};
    float shape_quat_norm_reg{};
    // Logging-only: retain the fused opacity-logit gradient without bringing
    // back the other structure-gradient tensors.
    bool capture_opacity_gradient{};
    float shape_axis_ratio_reg{};
    float shape_max_axis_ratio{100.F};
};

// An extraction-local snapshot for immutable Gaussians/cameras. Recreate this
// cache after changing the model; never reuse it across training updates.
struct OccupancyCache {
    std::shared_ptr<void> state;
};

struct OccupancyCacheStats {
    std::size_t prepared_views{}, queries{}, device_bytes{}, host_bytes{};
    std::size_t preparations{};
    std::size_t uploads{}, upload_bytes{};
};

class Rasterizer {
  public:
    // Sum over pixels of (opacity * d(sum RGB)/d alpha)^2, as in
    // Faster-GS / Speedy-Splat. Evaluates canonical colours, independent of
    // training residuals, and does not update parameters or Adam moments.
    // GaussianPOP sums the squared per-channel counterfactual deletion change.
    photara_tensor::Tensor pruning_scores(
        const GaussianModel& model,
        const Camera& camera,
        RasterizeOptions options = {}, bool gaussian_pop = false) const;
    RenderResult forward(
        const GaussianModel& model,
        const Camera& camera,
        const RasterizeOptions& options = {}) const;

    // CUDA 3DGS auxiliary colors, after source.backward() and before updating
    // model geometry. Consumes source's exclusive context and overwrites its
    // pixel snapshots, retaining its owned geometry/visibility attachments.
    // Camera and raster settings are inherited from source. In-place model
    // geometry changes between the calls are forbidden.
    RenderResult forward_colors(
        const GaussianModel& model,
        RenderResult& source,
        const photara_tensor::Tensor& colors_precomp) const;

    // Fused training objective primitive. The Vulkan implementation keeps the
    // image gradient in its render context for backward(); CUDA training keeps
    // using the existing fused loss path.
    float photometric_loss(
        const RenderResult& rendered,
        const photara_tensor::Tensor& target,
        const photara_tensor::Tensor& mask,
        bool mask_enabled,
        float ssim_weight,
        float photometric_weight,
        bool read_loss_value = true,
        photara_tensor::Tensor* color_gradient = nullptr) const;

    ModelGradients backward(
        const GaussianModel& model,
        const RenderResult& rendered,
        const photara_tensor::Tensor& grad_color,
        const photara_tensor::Tensor& grad_alpha,
        const photara_tensor::Tensor& grad_depth,
        const photara_tensor::Tensor& grad_normal,
        const photara_tensor::Tensor& densify_map = {},
        const SHAdamUpdate* sh_adam = nullptr,
        const StructureAdamUpdate* structure_adam = nullptr) const;

    // Materialize a deferred Vulkan contribution-visibility tensor. This is a
    // no-op when forward() already returned the regular Float32 visibility.
    void materialize_visibility(RenderResult& rendered) const;

    DepthSampleResult sample_depth(
        const GaussianModel& model,
        const photara_tensor::Tensor& world_points,
        const Camera& camera,
        const RasterizeOptions& options = {}) const;

    DepthSampleGradients sample_depth_backward(
        const GaussianModel& model,
        const DepthSampleResult& sampled,
        const photara_tensor::Tensor& grad_camera_points) const;

    OccupancyResult evaluate_occupancy(
        const GaussianModel& model,
        const photara_tensor::Tensor& world_points,
        const Camera& camera,
        const RasterizeOptions& options = {}) const;

    // Budgets bound resident draw lists on both devices. Views exceeding both
    // budgets are prepared on demand, with identical query results. One active
    // view can temporarily reside beyond the permanent budget until a camera
    // switch, so consecutive point chunks share preparation and upload.
    // Zero selects a budget from currently available VRAM; SIZE_MAX forces host
    // storage (useful for verifying the spill path).
    OccupancyCache prepare_occupancy_cache(
        const GaussianModel& model,
        const std::vector<Camera>& cameras,
        const RasterizeOptions& options = {},
        std::size_t device_budget = 0,
        std::size_t host_budget = std::size_t{4} << 30) const;
    OccupancyResult evaluate_occupancy(
        OccupancyCache& cache,
        std::size_t camera_index,
        const photara_tensor::Tensor& world_points) const;
    OccupancyCacheStats occupancy_cache_stats(const OccupancyCache& cache) const;

    // Packed [N,2] xy pixel centres from the last forward, or null.
    const float* projected_mean2d(const RenderResult& rendered) const;

  private:
    mutable std::shared_ptr<void> backend_;
};

} // namespace photara::splat
