#pragma once

#include "mvs/types.hpp"
#include "mvs/options.hpp"
#include "splat/options.hpp"
#include "splat/rasterizer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

namespace photara::splat {

struct TrainingProgress {
    unsigned iteration{};
    unsigned total_iterations{};
    std::size_t gaussian_count{};
    std::size_t rendered_instances{};
    std::size_t view_index{};
    std::size_t grown_count{};
    std::size_t pruned_count{};
    float loss{};
    float rgb_loss{};
    float alpha_loss{};
    float depth_loss{};
    float normal_loss{};
    float opacity_gradient_mean{};
    float opacity_gradient_positive_fraction{};
    float opacity_mean{};
    double milliseconds{};
    float multi_view_geometry_loss{};
    float multi_view_ncc_loss{};
    std::size_t multi_view_geometry_pixels{};
    std::size_t multi_view_ncc_pixels{};
    float resolution_scale{1.F};
    std::uint32_t image_width{};
    std::uint32_t image_height{};
    unsigned active_sh_degree{};
    // Actual cadence at this step (tail or adaptive scheduling).
    unsigned multi_view_interval{1};
    float multi_view_depth_consistency{};
    // Device-wide dedicated VRAM at this sample (cudaMemGetInfo on CUDA,
    // VK_EXT_memory_budget on Vulkan). Zero total means the probe failed.
    std::uint64_t vram_used_bytes{};
    std::uint64_t vram_total_bytes{};
};

struct RenderMetrics {
    float mae{};
    // PSNR over every image pixel. Comparable across runs with and without a
    // mask, which is what an "is this run better" question needs.
    float psnr{};
    // PSNR over the unmasked (foreground) samples only: with a mask this is
    // the static region, without one it equals `psnr`. Stricter than
    // a full-image average because masked-out zeros never enter it.
    float foreground_psnr{};
    // PSNR with prediction and target masked, then MSE averaged over every
    // image pixel. Only use it when comparing against tools that score this
    // way.
    float masked_psnr{};
    // Mean 11x11 Gaussian SSIM on the valid interior, matching training.
    float ssim{};
    float alpha_bce{};
    float alpha_coverage{};
};

struct TrainingPreview {
    unsigned iteration{};
    std::size_t view_index{};
    std::uint32_t width{};
    std::uint32_t height{};
    // Top-left-origin, interleaved 8-bit RGB. Ownership is transferred to the
    // callback so an editor can enqueue the frame without retaining tensors.
    std::vector<std::uint8_t> rgb;
};

struct SplatMeshOptions {
    // Fallback threshold when the dataset has no input mask. With a mask,
    // the mask alone defines valid extraction pixels.
    float alpha_threshold{0.5F};
    // Zero selects the automatic cutoff (2 * camera scene extent).
    float max_depth{0.F};
    // Optional directory for representative median-depth, normal and alpha
    // PNGs used to audit geometry before TSDF fusion.
    std::filesystem::path diagnostics_dir;
    // Optional MVS-inspired extraction guard. Values below -1 disable it.
    // Set 0.5 explicitly to request the strict 60-degree filter.
    float min_depth_normal_cosine{-2.F};
    mvs::DensifyOptions fusion;
};

struct SplatMeshResult {
    mvs::DenseCloud surface_cloud;
    mvs::Mesh mesh;
    std::size_t valid_depth_pixels{};
};

struct PamMeshOptions {
    // Candidate points are sampled from a coarse seed mesh with probability
    // proportional to face area / nearest-visible-camera-distance^2.
    std::size_t max_points{1'000'000};
    // Maximum number of Gaussian pivot vertices used by the initial
    // tetra_triangulation stage. Two-pivot extraction uses a Gaussian center
    // and one learned-normal offset per selected Gaussian.
    // Zero uses every Gaussian, matching GW's default.
    std::size_t pivot_max_points{0};
    // GaussianWrapping's default learned-normal pivot displacement.
    float pivot_std_factor{3.F};
    // Match GW's default edge-intersection binary search; zero uses linear interpolation.
    unsigned pivot_binary_steps{8};
    bool pivot_filter_large_edges{false};
    // GW's scene crop is an origin-centered cube, with half extent equal to
    // 1.1 * maximum training-camera distance from their mean, times this scale.
    bool scene_crop{true};
    float bounding_box_scaling{1.F};
    // GW preserves the raw tetrahedral boundary by default. Optional splitting
    // is useful for consumers requiring a combinatorially manifold surface.
    bool manifold_cleanup{false};
    // Reserve part of the candidate budget for opacity/anisotropy-weighted
    // Gaussian means offset along their learned normal.  Unlike surface-area
    // sampling, this gives sub-pixel wires and other small disconnected
    // structures a chance to enter the Delaunay complex.
    float gaussian_seed_fraction{0.F};
    unsigned oversampling_factor{2};
    // Zero fills max_points as in GW; a nonzero value limits sampling rounds.
    unsigned max_resample_rounds{0};
    unsigned refinement_steps{10};
    unsigned vector_field_neighbors{32};
    unsigned points_per_tetrahedron{10};
    float occupancy_iso_value{0.5F};
    float vacancy_threshold{0.1F};
    float minimum_gradient_norm_squared{0.5F};
    float refinement_step{0.5F};
    float mask_background_threshold{0.01F};
    // Amortize per-camera Gaussian preparation without reducing samples.
    std::size_t occupancy_chunk_size{4'000'000};
    // Zero selects a bounded budget from available system memory. Positive
    // values cap immutable CUDA draw lists on the host (bytes, pageable RAM).
    std::size_t occupancy_cache_host_budget{0};
    unsigned seed{0};
};

struct PamMeshResult {
    mvs::Mesh seed_mesh;
    mvs::Mesh mesh;
    mvs::DenseCloud candidate_cloud;
    std::size_t tetrahedron_count{};
    std::size_t occupied_tetrahedron_count{};
};

using ProgressCallback = std::function<bool(const TrainingProgress&)>;
using EvaluationCallback = std::function<void(unsigned iteration, const GaussianModel& model)>;
using PreviewCallback = std::function<void(TrainingPreview)>;
// Called while the raster color tensor is still resident on the training
// device. The tensor is planar float RGB [3,H,W] and is valid only for the
// duration of the call. CUDA training fills the editor image through CUDA
// interop; Vulkan training copies this tensor into the same image.
// Return false when the frame was dropped; the trainer will retry its camera.
using DevicePreviewCallback = std::function<bool(
    unsigned iteration,
    std::size_t view_index,
    const Camera& camera,
    const photara_tensor::Tensor& color)>;

Camera camera_from_mvs_view(const mvs::MvsView& view);

GaussianModel initialize_from_dense_cloud(
    const mvs::MvsScene& scene,
    const TrainingOptions& options = {},
    const mvs::OrientedBoundingBox* focus_override = nullptr);

TrainingView make_training_view(const mvs::MvsView& view, const TrainingOptions& options = {});

class Trainer {
  public:
    explicit Trainer(TrainingOptions options = {});

    GaussianModel train(
        const mvs::MvsScene& scene,
        ProgressCallback progress = {},
        EvaluationCallback evaluate = {},
        PreviewCallback preview = {},
        DevicePreviewCallback device_preview = {}) const;

    // Compact an existing trained model using registered views and source images.
    // The input model is never modified. No initialization or densification occurs.
    GaussianModel compact_popspa(
        const GaussianModel& model, const mvs::MvsScene& scene,
        ProgressCallback progress = {}, PreviewCallback preview = {},
        DevicePreviewCallback device_preview = {}) const;

    // CUDA encoding-aware adaptation. Writes the fixed-layout SOG-XT assets,
    // without re-clustering on export; returns the actual decoded model.
    GaussianModel finetune_sog_xt(const GaussianModel& model, const mvs::MvsScene& scene,
        const std::filesystem::path& output, ProgressCallback progress = {}) const;

  private:
    GaussianModel train_impl(
        const mvs::MvsScene& scene, ProgressCallback progress,
        EvaluationCallback evaluate, PreviewCallback preview,
        DevicePreviewCallback device_preview, const GaussianModel* initial = nullptr,
        std::size_t sparsity_budget = 0, const GaussianModel* reference = nullptr) const;
    TrainingOptions options_;
};

void save_gaussians_ply(const GaussianModel& model, const std::filesystem::path& path);
void save_gaussians_ply_with_progress(const GaussianModel& model,
    const std::filesystem::path& path, const std::function<void(float)>& progress);
GaussianModel load_gaussians_ply(
    const std::filesystem::path& path,
    photara_tensor::Device device = photara_tensor::Device::CUDA);

inline constexpr std::uint32_t k_gaussian_chunk_version = 3;
std::vector<std::uint8_t> encode_gaussians(const GaussianModel& model);
GaussianModel decode_gaussians(
    std::span<const std::uint8_t> bytes,
    photara_tensor::Device device = photara_tensor::Device::CUDA);

// Blocks until the process is killed. Renders whenever the orbit-camera
// sidecar revision changes, and submits the CUDA color tensor to the
// editor preview callback.
void run_orbit_preview(
    const GaussianModel& model,
    const std::filesystem::path& camera_file,
    DevicePreviewCallback device_preview,
    const std::filesystem::path& vis_file = {});

RenderMetrics render_evaluation_png(
    const GaussianModel& model,
    const mvs::MvsView& view,
    const std::filesystem::path& path,
    const TrainingOptions& options = {});

// Render learned median-depth/normal maps, fuse them across the registered
// cameras, then run the selected surface backend and topology cleanup. The
// geometry losses follow GGGS ideas, but this is Photara's splat API.
SplatMeshResult extract_splat_mesh(
    const GaussianModel& model,
    const mvs::MvsScene& scene,
    const TrainingOptions& training_options = {},
    const SplatMeshOptions& mesh_options = {});

// GaussianWrapping Primal Adaptive Meshing (PAM). An empty seed_mesh first
// builds the native learned-normal Gaussian pivot mesh using Delaunay
// tetra_triangulation and marching tetrahedra. PAM then samples that coarse
// mesh, projects candidates onto the occupancy isosurface, tetrahedralizes
// again, and returns the occupied/free-space boundary.
PamMeshResult extract_pam_mesh(
    const GaussianModel& model,
    const mvs::MvsScene& scene,
    const mvs::Mesh& seed_mesh,
    const TrainingOptions& training_options = {},
    const PamMeshOptions& pam_options = {});

} // namespace photara::splat
