#pragma once

#include "splat/options.hpp"
#include "splat/types.hpp"
#include "optimizer.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace photara::splat::detail {

struct ActivatedParameters {
    photara_tensor::Tensor scales;
    photara_tensor::Tensor quaternions;
    photara_tensor::Tensor opacities;
};

struct LossGradients {
    photara_tensor::Tensor color;
    photara_tensor::Tensor alpha;
    photara_tensor::Tensor depth;
    photara_tensor::Tensor normal;
    float total{};
    float rgb{};
    float alpha_value{};
    float depth_value{};
    float normal_value{};
};

struct DecodedTrainingPixels {
    photara_tensor::Tensor rgb;
    photara_tensor::Tensor gray;
    photara_tensor::Tensor mask;
};

struct DensificationStats {
    photara_tensor::Tensor gradient;
    photara_tensor::Tensor count;
    photara_tensor::Tensor max_screen_radius;
    // Dense/ADC+: weighted priority. Densify Photara: accumulated log2 screen oversize.
    photara_tensor::Tensor priority;
    photara_tensor::Tensor geometry_gradient;
    // Distinct contributing camera support, saturated at two per window.
    photara_tensor::Tensor first_view;
    photara_tensor::Tensor view_support;
    // Sum of contribution-normalized image error, independent of gradients.
    photara_tensor::Tensor image_error;
    // Optional temporary growth ceiling; never used to prune existing rows.
    std::size_t growth_cap{};
    // Optional per-window strongest observation (camera xyz, score) and best supported pair.
    photara_tensor::Tensor detail_peak;
    photara_tensor::Tensor detail_pair;
    // Signed local coordinates in sigma units and signed dominant axis.
    photara_tensor::Tensor detail_anchor;
    // One-based axis for the best pair. Zero keeps the longest-axis split.
    photara_tensor::Tensor detail_axis;
    // Photara at capacity: visible contribution in this window and the
    // number of consecutive weak windows for each surviving Gaussian.
    photara_tensor::Tensor contribution_peak;
    photara_tensor::Tensor weak_windows;
    // Separate edge evidence for active exchange. Never used by ordinary splits.
    photara_tensor::Tensor exchange_peak;
    photara_tensor::Tensor exchange_pair;
    // Maximum sum of alpha*T over an entire sampled image, in pixel units.
    photara_tensor::Tensor exchange_mass;
};

struct AdcPlusPruneResult {
    photara_tensor::Tensor keep_indices;
    photara_tensor::Tensor opacities;
    std::size_t pruned{};
};

struct MultiViewLoss {
    float geometry{};
    float ncc{};
    std::size_t geometry_pixels{};
    std::size_t geometry_candidates{};
    std::size_t ncc_pixels{};
};

struct GeometryDistributionSummary {
    float opacity_mean{};
    float opacity_stddev{};
    float log_scale_mean{};
    float log_scale_stddev{};
    float log_anisotropy_mean{};
    float log_anisotropy_stddev{};
};

// Logging-only opacity stats. The three scalars are reduced on CUDA so a
// progress callback does not download every Gaussian.
struct OpacityProgressStats {
    float gradient_mean{};
    float positive_gradient_fraction{};
    float opacity_mean{};
};

ActivatedParameters activate_parameters(const GaussianModel& model);

// Exact per-axis finite quantiles, returned as min.xyz/max.xyz. Only six
// floats cross to the CPU; the full position array stays on the device.
std::array<float, 6> percentile_bounds(const photara_tensor::Tensor& means, float percentile);

// Convert GaussianWrapping's [direction.xyz, orientation_logit] features to
// normalize(direction) * tanh(logit), and chain gradients back to features.
photara_tensor::Tensor normal_features_to_normals(const photara_tensor::Tensor& normal_features);
photara_tensor::Tensor normal_features_backward(
    const photara_tensor::Tensor& normal_features,
    const photara_tensor::Tensor& grad_normals);

// Expand a resident RGBA8 image without another host upload.
DecodedTrainingPixels decode_packed_training_pixels(
    const photara_tensor::Tensor& packed,
    std::uint32_t width,
    std::uint32_t height,
    bool decode_mask,
    bool decode_gray);

photara_tensor::Tensor decode_packed_training_normals(
    const photara_tensor::Tensor& packed,
    std::uint32_t width,
    std::uint32_t height);

// Fold the Mip-Splatting 3D-filter floor into the canonical scale/opacity
// parameters and clear model.filter_3d. This is available for explicit model
// conversion; ADC+ training keeps the filter separate from canonical values.
void bake_3d_filter(GaussianModel& model);

// Build ADC+ opacity/non-finite/bounds pruning and compacted keep indices on
// CUDA. Only scalar counts cross back to the host.
AdcPlusPruneResult adc_plus_prune(
    const GaussianModel& model,
    float minimum_opacity,
    float maximum_bounds,
    const std::array<float, 3>& scene_center,
    std::size_t maximum_count);

// The same opacity/non-finite/bounds sweep as adc_plus_prune, returned as raw
// device masks so a caller can keep its own recycle/cap policy on the GPU
// instead of paying a host round trip. Nothing crosses back to the host.
struct PruneMasks {
    photara_tensor::Tensor keep;      // Bool {N}: not hard and opacity >= floor
    photara_tensor::Tensor hard;      // Bool {N}: non-finite / out of bounds
    photara_tensor::Tensor opacities; // Float32 {N}: sigmoid(opacity_logits)
};

PruneMasks prune_masks(
    const GaussianModel& model,
    float minimum_opacity,
    float maximum_bounds,
    const std::array<float, 3>& scene_center);

photara_tensor::Tensor compute_3d_filter(
    const photara_tensor::Tensor& means,
    const std::vector<Camera>& cameras,
    float minimum_scale_factor = 0.1F);

MultiViewLoss add_multi_view_loss(
    const photara_tensor::Tensor& sampled_neighbour_points,
    const photara_tensor::Tensor& sampled_inside,
    const RenderResult& reference_render,
    const TrainingView& reference,
    const TrainingView& neighbour,
    const TrainingOptions& options,
    LossGradients& gradients,
    photara_tensor::Tensor& grad_sampled_points,
    bool collect_scalar_terms,
    photara_tensor::Tensor* stability_accumulator = nullptr);

GeometryDistributionSummary summarize_geometry_distribution(const GaussianModel& model);

OpacityProgressStats summarize_opacity_progress(
    const photara_tensor::Tensor& opacity_logits,
    const photara_tensor::Tensor& opacity_gradients);

// The multi-view loss discards pixels outside the mask. Backends may mark
// their coordinates invalid to skip the neighbour depth queries.
photara_tensor::Tensor unproject_depth_to_world(
    const photara_tensor::Tensor& depth,
    const Camera& camera,
    const photara_tensor::Tensor& reference_mask = {});

void add_sample_depth_point_gradients(
    const Camera& reference_camera,
    const photara_tensor::Tensor& grad_world_points,
    LossGradients& image_gradients);

void add_sample_depth_model_gradients(
    const DepthSampleGradients& sample_gradients,
    ModelGradients& model_gradients);

void chain_parameter_gradients(
    const GaussianModel& model,
    const ActivatedParameters& activated,
    const photara_tensor::Tensor& grad_scales,
    const photara_tensor::Tensor& grad_quaternions,
    const photara_tensor::Tensor& grad_opacities,
    ModelGradients& gradients);

LossGradients compute_training_loss(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    bool collect_scalar_terms,
    bool depth_normal_active = false,
    // False when the render carried no depth/normal channels
    // (RasterizeOptions::require_depth off): the two full-image gradient
    // tensors are then neither allocated nor written.
    bool need_geometry_gradients = true,
    // Trainer gates AI priors with the shared depth_normal_from_iter schedule.
    bool ai_prior_active = true);

LossGradients compute_normal_field_loss(
    const RenderResult& rendered,
    const Camera& camera,
    float weight,
    bool collect_scalar_terms = false);

void add_model_gradients(
    const ModelGradients& source,
    ModelGradients& destination,
    bool include_refine_weight = false);

DensificationStats make_densification_stats(
    std::size_t count,
    photara_tensor::Device device = photara_tensor::Device::CUDA);

void add_sh_regularization(
    const photara_tensor::Tensor& sh,
    photara_tensor::Tensor& gradient,
    float weight);

void add_geometry_regularization(
    const GaussianModel& model,
    ModelGradients& gradients,
    float opacity_weight,
    float scale_weight);

void accumulate_densification_stats(
    const photara_tensor::Tensor& refine_weight,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    DensificationStats& stats,
    std::uint32_t width,
    std::uint32_t height,
    bool use_maximum,
    bool require_contribution_visibility,
    float step_score_power = 1.F,
    float oversize_screen_threshold = 0.F,
    const photara_tensor::Tensor& geometry_gradient = {},
    int view_index = -1,
    const photara_tensor::Tensor& image_error = {},
    const photara_tensor::Tensor& normalized_size = {});

// World-covariance tangent-plane 3-sigma angular radius, normalized to the
// shared screen threshold with an internal 30-degree oversize gate. Independent
// of image resolution, camera orientation, longitude seam and latitude stretch.
photara_tensor::Tensor panorama_densification_sizes(
    const GaussianModel& model,
    const std::array<float, 3>& camera_position,
    float screen_threshold,
    float scale_modifier = 1.F);

// Per-pixel nonnegative (1 - SSIM contrast-structure)^power, shape [H, W].
photara_tensor::Tensor compute_ssim_cs_error_map(
    const photara_tensor::Tensor& prediction,
    const photara_tensor::Tensor& target,
    const photara_tensor::Tensor& mask,
    bool mask_enabled,
    float power = 1.F);

// Target edge strength weighted by the unresolved local contrast, shape [H,W].
photara_tensor::Tensor compute_edge_error_map(
    const photara_tensor::Tensor& prediction,
    const photara_tensor::Tensor& target,
    const photara_tensor::Tensor& mask,
    bool mask_enabled);

// Per-view Avg reduction: sum(error*alpha*T) / sum(alpha*T).
photara_tensor::Tensor densify_avg_scores(
    const photara_tensor::Tensor& numerator,
    const photara_tensor::Tensor& denominator);

// Sample the error map at each Gaussian's projected mean (3x3 max).
photara_tensor::Tensor scatter_error_map_to_gaussians(
    const photara_tensor::Tensor& error_hw,
    const float* mean2d,
    const photara_tensor::Tensor& radii,
    const photara_tensor::Tensor& visibility);

struct DetailFootprint {
    const GaussianModel& model;
    const TrainingView& target;
    const photara_tensor::Tensor& prediction;
    const photara_tensor::Tensor& pixels;
    float pixel_center_offset{};
    float scale_modifier{1.F};
};

void accumulate_detail_pairs(
    DensificationStats& stats,
    const photara_tensor::Tensor& means,
    const std::array<float, 3>& camera_position,
    const photara_tensor::Tensor& numerator,
    const photara_tensor::Tensor& denominator,
    const DetailFootprint* footprint = nullptr,
    bool for_exchange = false);

photara_tensor::Tensor densify_oversize_weights(
    const photara_tensor::Tensor& scores,
    const photara_tensor::Tensor& screens,
    float screen_threshold,
    float blend);

void clip_log_scale_by_screen(
    photara_tensor::Tensor& log_scales,
    const photara_tensor::Tensor& screens,
    float screen_threshold,
    float hardness);

// Split operators with a live caller, one per densification strategy.
enum class SplitMode {
    // ADC+ (Brush) split along the major variance axis only: k = 1/sqrt(2)
    // keeps the rank-one mixture covariance, and a parent whose projected
    // radius exceeds split_at_screen_size tightens k so the children land on
    // that size. Offsets stay on the major axis, so thin surfaces keep their
    // normal thickness, and the alpha maps (1-a) -> (1-a')^sqrt(2).
    adc_covariance,
    // Dense MVS tangent-plane split: local Z keeps the fused normal thickness.
    dense_tangent,
    // Preserve the mixture covariance and two-way alpha. CUDA may override
    // the longest axis with a corroborated local direction per parent.
    photara_axis,
    // EMC long-axis split, arXiv:2508.12313: the largest axis halves, the
    // other two shrink to 0.85, and both children move apart along the major
    // axis by half its scale. Opacity maps through the scheduled factor k:
    // a' = k / (1 + exp(-l) - k) so the two children composite back to
    // the parent.
    long_axis,
};

// Mutate selected parents and their already-cloned children in place.
// Optional split_axes is in child order (1..3, zero for longest axis).
void split_gaussians(
    GaussianModel& parents,
    GaussianModel& children,
    const photara_tensor::Tensor& parent_indices,
    const photara_tensor::Tensor& random_samples,
    const photara_tensor::Tensor& screen_sizes,
    SplitMode mode,
    float minimum_opacity,
    float split_at_screen_size,
    float split_opacity_k = 0.5F,
    const photara_tensor::Tensor& split_axes = {});

// EMC relocation: overwrite each destination row with the +delta child of a
// long-axis split while the parent takes the -delta side in place. Only
// means/scales/opacity/quaternions are touched; the caller copies appearance
// rows and clears the destination optimizer moments.
void relocate_long_axis(
    GaussianModel& model,
    const photara_tensor::Tensor& parent_indices,
    const photara_tensor::Tensor& destination_indices,
    float split_opacity_k);

// EMC revised mean noise: per-step, opacity-gated exploration whose
// reach scales with each local sqrt(scale) axis. `scaler` follows the
// noise_lr -> noise_lr_final exponential schedule.
void inject_emc_noise(
    GaussianModel& model,
    const photara_tensor::Tensor& radii,
    float scaler,
    unsigned seed);

// Per-splat shape regularizer gradients: effective-rank (entropy) penalty on the relative squared
// scale shares, the soft log-axis-ratio hinge, and quaternion norm pull. Weights arrive already
// decay-scheduled and divided by the splat count.
void apply_shape_regularizers(
    GaussianModel& model,
    ModelGradients& gradients,
    float erank_weight,
    float erank_s3_weight,
    float quat_weight,
    float axis_ratio_weight = 0.F,
    float max_axis_ratio = 100.F);

// EMC soft on-screen limit: over the limit, each step spends
// penalty * log2(screen / limit) shares of one scale learning-rate step,
// distributed across the local axes by exp(2 * (log_scale - log_scale_max))
// so a flat splat stays flat while it shrinks.
void apply_oversize_penalty(
    GaussianModel& model,
    const photara_tensor::Tensor& radii,
    float inverse_resolution,
    float screen_limit,
    float penalty,
    float scales_lr);

void apply_adc_decay(GaussianModel& model, float opacity_decay, float scale_decay);

photara_tensor::Tensor adc_plus_footprint_weights(
    const photara_tensor::Tensor& gradients,
    const photara_tensor::Tensor& screens);

void inject_adc_noise(
    GaussianModel& model,
    const photara_tensor::Tensor& visibility,
    float standard_deviation,
    float maximum_noise,
    unsigned seed,
    const photara_tensor::Tensor& radii = {},
    bool revised = false);

void reset_opacity(GaussianModel& model, float maximum_opacity);

} // namespace photara::splat::detail
