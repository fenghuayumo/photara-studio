// Public host API of splat_drender.
//
// The rasterizer keeps its forward intermediates in caller-owned device
// workspaces ("pools") described by buffers.h. forward() fills them,
// backward() consumes them; both must observe the same Gaussian/camera
// inputs and pool contents between the two calls.
#pragma once

#include "splat/drender/camera.h"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace splat_drender {

enum class Primitive : int { gaussian_3dgs = 0, gaussian_3dgut = 1 };

struct CameraView {
    float alpha_clip = 0.99f;
    float near_plane = 0.2f;
    bool compensate_2d = true;
    int width = 0, height = 0;
    float fx = 1.f, fy = 1.f, cx = 0.f, cy = 0.f;
    CameraMode mode = CameraMode::pinhole;
    float k1 = 0.f, k2 = 0.f, k3 = 0.f, k4 = 0.f;
    // Column-major 4x4 world-to-camera transform (16 floats, device).
    const float* world_to_camera = nullptr;
    // Camera center in world space (3 floats, device).
    const float* center = nullptr;
};

// Optional raw training parameters. CUDA projection can activate these in
// registers for both 3DGS and 3DGUT. Native activated/covariance inputs remain
// supported by the low-level API.
struct RawActivation {
    const float* log_scales = nullptr;
    const float* quaternions = nullptr;
    const float* opacity_logits = nullptr;
    const float* filter_3d = nullptr;
};

struct Gaussians {
    int count = 0;
    const float* means = nullptr; // [N,3]
    // Exactly one of sh / colors must be non-null.
    const float* sh = nullptr;        // [N,sh_bases,3]
    const float* colors = nullptr;    // [N,3] precomputed view color
    const float* opacities = nullptr; // [N], already activated
    // Exactly one of (scales, rotations), covariances, or raw must be provided.
    const float* scales = nullptr;      // [N,3], already activated
    const float* rotations = nullptr;   // [N,4], scalar-first
    const float* covariances = nullptr; // [N,6], upper triangular
    int sh_degree = 0;
    int sh_bases = 0;
    Primitive primitive = Primitive::gaussian_3dgs;
    RawActivation raw{};
};

struct RenderSettings {
    float background[3] = {0.f, 0.f, 0.f};
    float scale_modifier = 1.f;
    float kernel_size = 0.f;
    bool need_depth = true;
    bool debug = false;
    // Point-query (sample_depth) median-depth search. Zero keeps the
    // reference behavior: a +/-SAMPLE_RANGE_TESTING*2 seed window refined
    // kDepthRefinementsTesting times. A positive bracket narrows that window
    // (world units) and a positive tolerance stops refining once the block's
    // bracket is that tight, which is what makes the multi-view geometry pass
    // affordable: the loss needs ~1e-3 of the ray length, not 1e-5.
    float point_depth_bracket = 0.f;
    float point_depth_tolerance = 0.f;
    // Allocate and fill the per-Gaussian ray-plane / footprint-normal scratch
    // even when this render does not produce depth or normals. Only used to
    // A/B the workspace reduction; the default matches "allocate when the
    // channels are rendered".
    bool force_geometry_workspace = false;
    // Point queries: sort a fixed-size list with a sentinel for invalid points,
    // eliminating the point-count host readback. SampleCounts::point_instances
    // is -1 (not collected) on this path; per-tile ranges remain exact.
    bool device_point_lists = false;
    // Bound snapshot storage by contributors actually reached before opacity
    // termination. The prepass preserves blending and gradient arithmetic.
    bool compact_pixel_snapshots = true;
    bool record_backward_state = true;
    // 3DGS forward analysis: retain only n_contrib, not backward snapshots.
    bool record_contributor_counts = false;
    std::size_t snapshot_compaction_threshold = 512ULL * 1024 * 1024;
};

struct RenderOutputs {
    float* color = nullptr;        // [3,H,W]
    float* alpha = nullptr;        // [H,W]   1 - final transmittance
    float* median_depth = nullptr; // [H,W]   camera-space Z
    float* normal = nullptr;       // [3,H,W] camera space, alpha-normalized
    float* visibility = nullptr;   // [N]     contributed >=1 accepted splat
    int* radii = nullptr;          // [N]     pixel radius, 0 = invisible
};

// Read-only view of the forward outputs consumed by backward().
struct ForwardOutputsView {
    const float* alpha = nullptr;        // [H,W]
    const float* median_depth = nullptr; // [H,W]
    const float* normal = nullptr;       // [3,H,W]
    const int* radii = nullptr;          // [N]
};

struct LossGradients {
    const float* color = nullptr;        // [3,H,W]
    const float* alpha = nullptr;        // [H,W]
    const float* median_depth = nullptr; // [H,W]
    const float* normal = nullptr;       // [3,H,W]
    // Optional [H,W] densify error map. Backward accumulates
    // error * alpha * T onto densify_weight / densify_weight_den.
    const float* densify_map = nullptr;
};

// Optional SH-only Adam update after the projection derivative has consumed
// the original coefficients. No global SH gradient buffer is needed.
struct SHAdam {
    float* parameter = nullptr;
    float lr = 0.f, rest_lr = 0.f;
    float beta1 = .9f, beta2 = .999f;
    float correction1 = 1.f, correction2 = 1.f, epsilon = 1e-8f;
    float regularization_factor = 0.f;
    // first stores the FP16 normalized Adam update u; packed/bounds store the
    // uint8 log-second moment.
    void* first = nullptr;
    std::uint8_t* packed = nullptr;
    float* bounds = nullptr;
    int stride = 0;
};

// Optional structure Adam after the projection derivative has consumed the
// activated scale/quaternion/opacity. No global structure gradient buffers
// are needed. The previous resident-gradient path remains when this is empty.
struct StructureAdam {
    float* means = nullptr;
    float* log_scales = nullptr;
    float* quaternions = nullptr;
    float* opacity_logits = nullptr;
    float* means_first = nullptr;
    float* means_second = nullptr;
    float* scales_first = nullptr;
    float* scales_second = nullptr;
    float* rotations_first = nullptr;
    float* rotations_second = nullptr;
    float* opacity_first = nullptr;
    float* opacity_second = nullptr;
    const float* filter_3d = nullptr;
    float means_lr = 0.f, scales_lr = 0.f, quaternions_lr = 0.f, opacities_lr = 0.f;
    float beta1 = .9f, beta2 = .999f;
    float correction1 = 1.f, correction2 = 1.f, epsilon = 1e-15f;
    float minimum_log_scale = -1.e30f, maximum_log_scale = 1.e30f;
    float opacity_reg = 0.f;
    float scale_reg = 0.f;
    float shape_erank_reg = 0.f;
    float shape_erank_s3_reg = 0.f;
    float shape_quat_norm_reg = 0.f;
    float* opacity_gradient = nullptr;
    float shape_axis_ratio_reg{};
    float shape_max_axis_ratio{100.F};
};

struct ModelGradients {
    SHAdam sh_adam{};
    StructureAdam structure_adam{};
    float* means = nullptr;       // [N,3]
    float* sh = nullptr;          // [N,sh_bases,3]
    float* colors = nullptr;      // [N,3]
    float* opacities = nullptr;   // [N]
    float* scales = nullptr;      // [N,3]
    float* rotations = nullptr;   // [N,4]
    float* covariances = nullptr; // [N,6]
    // Brush-style densification signal: accumulated per-Gaussian
    // ||dL/d(mean2d)|| * (W,H) / final alpha. Null disables it.
    float* refine_weight = nullptr;      // [N]
    float* densify_weight = nullptr;     // [N] sum(error * alpha * T)
    float* densify_weight_den = nullptr; // [N] sum(alpha * T)
    unsigned long long* detail_pixels = nullptr; // [N] max visible error and its pixel ID
    float* contribution_peak = nullptr; // [N] running max of alpha * transmittance
};

// Forward outputs that backward() needs again.
struct ForwardResult {
    int instance_count = 0;
    int visible_count = 0;
    // CUB DoubleBuffer selector after the tile-id sort (0 or 1).
    int instance_selector = 0;
    int snapshot_buckets = 0;
    int snapshot_bucket_size = 32;
    bool compact_instances = false;
};

struct SampleOutputs {
    float3* ray_points = nullptr;  // [P] median-depth point along pixel ray
    float* median_depth = nullptr; // [P]
    unsigned* n_contrib = nullptr; // [P] last contributing instance + 1
    bool* inside = nullptr;        // [P]
};

// Read-only view of the sample outputs consumed by sample_depth_backward().
struct SampleOutputsView {
    const float* median_depth = nullptr; // [P]
    const unsigned* n_contrib = nullptr; // [P]
    const bool* inside = nullptr;        // [P]
};

struct OccupancyOutputs {
    float* occupancy = nullptr; // [P] 1 - transmittance along the ray
    bool* inside = nullptr;     // [P]
};

// Compact immutable draw list. Storage is supplied by pools.pixel and must
// outlive queries; no Gaussian model or preparation scratch is retained.
struct OccupancyDrawList {
    char* storage = nullptr;
    std::size_t bytes = 0;
    int visible = 0, instances = 0;
};

struct SampleGradients {
    float3* points = nullptr; // [P] dL/d(world query point)
};

// Workspace pools. Each callback grows its pool to the requested number of
// bytes and returns the current base pointer (like a cached cudaMalloc).
struct WorkspacePools {
    std::function<char*(std::size_t)> gaussian; // per-Gaussian forward state
    std::function<char*(std::size_t)> grad;     // per-Gaussian backward scratch
    std::function<char*(std::size_t)> instance; // sorted draw/sort scratch
    std::function<char*(std::size_t)> pixel;    // per-pixel forward state
    std::function<char*(std::size_t)> tile;     // per-tile state
    std::function<char*(std::size_t)> point;    // point-query state
    // Optional final draw indices; lets callers release sort preparation pools
    // after forward/sample_depth without retaining them through backward.
    std::function<char*(std::size_t)> compact_instance;
    // Optional stream-ordered release after compact draw indices have been
    // copied. Lets GUT discard sorting storage before allocating snapshots.
    std::function<void()> release_instance;
};

class Rasterizer {
  public:
    // Renders one view. Returns the number of (Gaussian, tile) instances
    // drawn; keep it for the matching backward() call.
    static ForwardResult forward(const WorkspacePools& pools, const Gaussians& g,
                                 const CameraView& cam, const RenderSettings& s,
                                 const RenderOutputs& out);

    // 3DGS feature-color pass over an unchanged forward draw list. Consumes
    // the original pixel snapshots: finish its backward before this call.
    // Camera, geometry, settings and workspace layout must remain unchanged.
    // Only out.color is required; omitted geometry attachments are preserved.
    static void forward_colors(
        const WorkspacePools& pools,
        const Gaussians& g,
        const CameraView& cam,
        const RenderSettings& s,
        const ForwardResult& fwd,
        const RenderOutputs& out);

    // Consumes the pools filled by forward() plus per-pixel loss gradients
    // and accumulates model gradients (buffers are NOT zeroed here).
    static void backward(const WorkspacePools& pools, const Gaussians& g, const CameraView& cam,
                         const RenderSettings& s, const ForwardResult& fwd,
                         const ForwardOutputsView& fwd_out, const LossGradients& dL,
                         const ModelGradients& grads);

    // Median-depth sampling of world-space query points (multi-view
    // photometric / geometric losses).
    struct SampleCounts {
        int point_instances = 0; // -1 when device_point_lists skips count readback
        int gaussian_instances = 0;
        int visible_count = 0;
        int tile_blocks = 0;
        int instance_selector = 0;
        int point_selector = 0;
        bool compact_instances = false;
    };
    static SampleCounts sample_depth(const WorkspacePools& pools, const Gaussians& g,
                                     const CameraView& cam, const RenderSettings& s,
                                     const float* world_points, int point_count,
                                     const SampleOutputs& out);

    static void sample_depth_backward(const WorkspacePools& pools, const Gaussians& g,
                                      const CameraView& cam, const RenderSettings& s,
                                      const float* world_points, int point_count,
                                      const SampleCounts& counts, const SampleOutputsView& fwd,
                                      const float3* dL_dray_points,
                                      const SampleGradients& point_grads,
                                      const ModelGradients& grads);

    // Occupancy = 1 - transmittance at each query point's ray position.
    static void evaluate_occupancy(const WorkspacePools& pools, const Gaussians& g,
                                   const CameraView& cam, const RenderSettings& s,
                                   const float* world_points, int point_count,
                                   const OccupancyOutputs& out);

    static OccupancyDrawList prepare_occupancy(const WorkspacePools& pools, const Gaussians& g,
                                               const CameraView& cam, const RenderSettings& s);
    static void evaluate_prepared_occupancy(const WorkspacePools& pools,
                                            const OccupancyDrawList& prepared,
                                            const CameraView& cam, const RenderSettings& s,
                                            const float* world_points, int point_count,
                                            const OccupancyOutputs& out);
};

} // namespace splat_drender
