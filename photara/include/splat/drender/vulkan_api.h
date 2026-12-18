#pragma once

// Vulkan backend of splat_drender: CUDA-equivalent 3DGS/3DGUT forward, complete
// 3DGS geometry/RGB and 3DGUT appearance backward, and multi-view sampling/loss compute
// passes. It also renders a trained model without a CUDA context. Per-Gaussian
// state, sorted instances and pixel snapshots stay alive on the device.

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace splat_drender {
namespace vulkan {

// Column-major world-to-camera, matching splat_drender::CameraView.
// mode: 0 pinhole, 1 OpenCV fisheye (k1..k4), 3 equirectangular,
// 4 orthographic (fx/fy are pixels per world unit).
struct SplatCamera {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    float fx = 1.0F;
    float fy = 1.0F;
    float cx = 0.0F;
    float cy = 0.0F;
    std::uint32_t mode = 0;
    float k1 = 0.0F;
    float k2 = 0.0F;
    float k3 = 0.0F;
    float k4 = 0.0F;
    std::span<const float> world_to_camera;
    std::span<const float> center;
};

// Activated opacity, activated scales, and scalar-first quaternions.
// Exactly one of sh / colors, and exactly one of scales / covariances.
struct SplatGaussians {
    std::span<const float> means;
    std::span<const float> sh;
    std::span<const float> colors;
    std::span<const float> opacities;
    std::span<const float> scales;
    std::span<const float> rotations;
    std::span<const float> covariances;
    // Optional pre-activation parameters used by the training backward pass.
    // When all three are supplied, gradients are also propagated through
    // exp/filter_3d, quaternion normalization, and sigmoid/determinant scaling.
    std::span<const float> log_scales;
    std::span<const float> raw_rotations;
    std::span<const float> opacity_logits;
    // Per-Gaussian isotropic 3D filter radius. Empty means zero.
    std::span<const float> filter_3d;
    std::uint32_t sh_degree = 0;
    std::uint32_t sh_bases = 0;
};

enum class SplatPrimitive : std::uint32_t { gaussian_3dgs = 0, gaussian_3dgut = 1 };

// Editor forward-only placement of a contiguous range in the uploaded cloud.
// Ranges are ordered by end_index, and the last one covers the whole cloud.
struct SplatPreviewTransform {
    std::uint32_t end_index{};
    std::array<float, 3> translation{};
    float scale{1.F};
    // Unit quaternion, scalar first.
    std::array<float, 4> rotation{1.F, 0.F, 0.F, 0.F};
};

struct SplatSettings {
    // Forward-only Gaussian reconstruction animation. Arrival times are
    // immutable model-sized data; camera motion only changes scalar parameters.
    std::span<const float> preview_arrivals;
    std::array<float, 8> preview_reconstruction{}; // time,start,end,hold,growth,radius,density,glow
    // Preview-only: training leaves this empty and uses the original model.
    std::span<const SplatPreviewTransform> preview_transforms;
    float alpha_clip = 0.99F;
    float near_plane = 0.2F;
    float pixel_center_offset = 0.F;
    bool compensate_2d = true;
    float background[3] = {0.0F, 0.0F, 0.0F};
    float scale_modifier = 1.0F;
    float kernel_size = 0.0F;
    bool need_depth = true;
    // Keeps the per-pixel bucket snapshots the backward pass consumes. A
    // forward-only caller (the editor preview) leaves it off: at a million
    // instances the buffer is hundreds of megabytes of unused writes.
    bool pixel_snapshots = false;
    // Preview-only shaded covariance ellipses; incompatible with geometry
    // attachments and backward snapshots.
    bool preview_rings = false;
    float preview_ring_scale = 2.828427F;
    // Editor-only colour cue. Centres outside this range are darkened without
    // changing opacity, geometry, model attributes, or exported output.
    bool preview_selection_depth = false;
    float preview_selection_near = 0.F;
    float preview_selection_far = 100.F;
    float point_depth_bracket = 0.0F;
    float point_depth_tolerance = 0.0F;
    // 3DGUT training supports appearance objectives (RGB and alpha).
    // Geometry attachments are available for inference only.
    SplatPrimitive primitive = SplatPrimitive::gaussian_3dgs;
    // RGB 3DGS sizes large snapshot buffers from actual tile ranges.
    // VK_WHOLE_SIZE keeps the conservative instance-capacity bound.
    VkDeviceSize snapshot_compaction_threshold = 512ULL * 1024 * 1024;
    // In a capped 3DGS window, visibility words hold float bits of max(alpha*T).
    bool record_contribution_peak = false;
    bool record_refine_weight = true;
};

// Channel-major images: color and normal are [3, H, W], alpha and median depth are [H, W].
// median_depth and normal are empty when settings.need_depth is false.
struct SplatForwardOutput {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    int instance_count = 0;
    int visible_count = 0;
    std::vector<float> color;
    std::vector<float> alpha;
    std::vector<float> median_depth;
    std::vector<float> normal;
    std::vector<float> visibility;
    std::vector<int> radii;
};

// Intermediate gradients produced by the alpha-compositing backward pass.
// These are the inputs to the projection/SH parameter backward pass: mean2d
// is [N,3] (xy gradient plus the densification magnitude), conic_opacity is
// [N,4], and colors is [N,3].
// For 3DGUT the geometry slots contain local-origin and camera-to-principal
// transform derivatives; backward() converts them to model parameters.
struct SplatBlendGradients {
    std::vector<float> mean2d;
    std::vector<float> conic_opacity;
    std::vector<float> colors;
    std::vector<float> ray_plane;
    std::vector<float> normal;
};

// Gradients of every model input consumed by the forward pass. Activated
// gradients match splat_drender::ModelGradients directly. The final three
// arrays are populated when SplatGaussians supplied the corresponding raw
// parameters, and include the complete activation chain used by training.
struct SplatModelGradients {
    std::vector<float> means;
    std::vector<float> sh;
    std::vector<float> colors;
    std::vector<float> opacities;
    std::vector<float> scales;
    std::vector<float> rotations;
    std::vector<float> covariances;
    std::vector<float> log_scales;
    std::vector<float> raw_rotations;
    std::vector<float> opacity_logits;
    // Screen-space projected-mean gradient magnitude used by the shared
    // densification policy.
    std::vector<float> refine_weight;
};

struct SplatDepthSamples {
    std::vector<float> camera_points; // [P,3]
    std::vector<float> median_depth;  // [P], ray length
    std::vector<std::uint32_t> n_contrib;
    std::vector<std::uint32_t> inside;
};

struct SplatDepthSampleGradients {
    SplatModelGradients model;
    std::vector<float> points; // [P,3] world-space query-point gradient
};

// Inputs and weights for the GGGS multi-view round-trip and planar-NCC loss.
// Both cameras must be pinhole, matching the CUDA training path. Images are
// channel-major where applicable; sampled_neighbour_points are interleaved
// [P,3] camera-space points returned by sample_depth().
struct SplatMultiViewInput {
    SplatCamera reference_camera;
    SplatCamera neighbour_camera;
    std::span<const float> reference_depth;          // [P]
    std::span<const float> reference_normal;         // [3,P]
    std::span<const float> reference_gray;           // [P]
    std::span<const float> neighbour_gray;           // [Hn,Wn]
    std::span<const float> sampled_neighbour_points; // [P,3]
    std::span<const std::uint32_t> sampled_inside;   // [P]
    std::span<const float> reference_mask;           // optional [P]
    std::span<const float> neighbour_mask;           // optional [Hn,Wn]
    float geometry_weight = 0.0F;
    float ncc_weight = 0.0F;
    float pixel_noise_threshold = 1.0F;
    bool robust_ncc = true;
    float ncc_lambda_reference = 0.2F;
    float ncc_sharpness = 10.0F;
    float ncc_min_weight = 0.0F;
};

struct SplatMultiViewOutput {
    float geometry = 0.0F;
    float ncc = 0.0F;
    std::uint64_t geometry_pixels = 0;
    std::uint64_t geometry_candidates = 0;
    std::uint64_t ncc_pixels = 0;
    // Already multiplied by geometry_weight / ncc_weight and normalized by
    // their respective accepted-pixel counts, exactly like CUDA.
    std::vector<float> reference_depth_gradient;  // [P]
    std::vector<float> reference_normal_gradient; // [3,P]
    std::vector<float> sampled_point_gradient;    // [P,3]
};

struct SplatPhotometricOutput {
    float loss = 0.0F;
    std::vector<float> gradient; // [3,H,W]
};

// Non-owning storage-buffer slice for zero-copy interop (for example with a
// Photara Tensor Vulkan tensor). The caller owns the buffer and must synchronize
// any earlier writes before calling the rasterizer.
struct SplatBufferView {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

struct SplatDeviceMultiViewInput {
    SplatCamera reference_camera, neighbour_camera;
    SplatBufferView reference_depth, reference_normal, reference_gray;
    SplatBufferView neighbour_gray, sampled_neighbour_points, sampled_inside;
    SplatBufferView reference_mask, neighbour_mask;
    float geometry_weight = 0.F, ncc_weight = 0.F;
    float pixel_noise_threshold = 1.F;
    bool robust_ncc = true;
    float ncc_lambda_reference = 0.45F, ncc_sharpness = 12.F, ncc_min_weight = 0.F;
};

// Caller-owned destinations. Terms contain [geo sum, geo count, NCC sum,
// NCC count, geo candidates]; gradients already include weights/counts.
struct SplatDeviceMultiViewOutput {
    SplatBufferView reference_depth_gradient, reference_normal_gradient;
    SplatBufferView sampled_point_gradient, terms;
};

struct SplatColorCorrectionCommand {
    std::array<SplatBufferView, 6> buffers;
    std::array<std::uint32_t, 20> push_words;
    std::uint32_t groups_x = 0;
};

// Float32 CHW render attachments that remain in device-local memory. The
// slices are owned by the rasterizer and remain valid until its next render.
// Empty geometry slices mean the render used need_depth=false.
struct SplatDeviceFrame {
    SplatBufferView color;        // [3,H,W]
    SplatBufferView alpha;        // [H,W]
    SplatBufferView normal;       // [3,H,W], optional
    SplatBufferView median_depth; // [H,W], optional
    SplatBufferView radii;        // [N], int32
    // Raw uint32 contribution flags. A non-zero value means visible.
    SplatBufferView visibility_bits; // [N], uint32
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    int instance_count = 0;
    int visible_count = 0;
};

// Fused L1+SSIM output kept on the Vulkan device. `gradient` is consumed
// directly by backward_device(); `loss_scalar` contains one reduced float and
// is intended for the occasional logging readback only.
struct SplatDevicePhotometricOutput {
    SplatBufferView gradient;    // [3,H,W]
    SplatBufferView loss_map;    // [3,H,W]
    SplatBufferView loss_scalar; // [1]
};

// Raw trainable Gaussian parameters owned by the caller. This is the Vulkan
// counterpart of photara::splat::GaussianModel: activation (exp scales,
// quaternion normalization and filtered sigmoid opacity) happens in the
// raster shaders, so Adam can update these exact buffers in place.
struct SplatDeviceGaussians {
    SplatBufferView means;          // [N,3]
    SplatBufferView sh;             // [N,B,3], or signed [N,3] if colors_precomputed
    SplatBufferView log_scales;     // [N,3]
    SplatBufferView raw_rotations;  // [N,4]
    SplatBufferView opacity_logits; // [N]
    SplatBufferView filter_3d;      // [N]
    std::uint32_t count = 0;
    std::uint32_t sh_degree = 0;
    std::uint32_t sh_bases = 0;
    bool colors_precomputed = false;
};

// 8-bit RGBA frame that stayed on the device. The buffer is owned by the
// rasterizer and stays valid until the next render call; copy it into an image
// on the same queue, or read it back through the context's staging path.
struct SplatRgbaImage {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t bytes = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// Device a Context runs on. Set this to adopt a device the caller already owns
// (the editor's, for example) instead of letting the Context create a private
// instance and device: the two then share one VkDevice, so a later pass can
// hand its result over without leaving the GPU. `instance` and
// `physical_device` are only used for reporting; `queue_family` must be the
// family `queue` was created from and must support compute. An adopted device
// is never destroyed by the Context.
struct ExternalDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = VK_QUEUE_FAMILY_IGNORED;
    // Set when the caller created the device with VK_KHR_push_descriptor
    // enabled. Every dispatch then records its storage buffers directly into
    // the command buffer instead of allocating, updating and binding a
    // descriptor set, which is the per-dispatch host cost that dominates a
    // frame with a hundred small compute passes.
    bool push_descriptors = false;
    // Set when the caller created the device with VK_EXT_shader_atomic_float
    // and shaderBufferFloat32AtomicAdd enabled, so the backward can commit
    // gradients with hardware float atomics instead of a CAS retry loop.
    bool buffer_float32_atomic_add = false;
    // The caller enabled VK_EXT_subgroup_size_control/subgroupSizeControl and
    // verified that compute stages support a required size of 32 at 256 threads.
    bool compute_subgroup_size32 = false;

    [[nodiscard]]
    bool valid() const noexcept {
        return device != VK_NULL_HANDLE;
    }
};

struct ContextOptions {
    std::uint32_t device_index = 0;
    bool enable_validation = false;
    // When valid(), this replaces instance/device creation entirely.
    ExternalDevice external_device{};
};

struct DeviceInfo {
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t api_version = 0;
};

// Owns the Vulkan instance, device, queue and descriptor pool the Vulkan
// backend runs on. Create one, then build rasterizers against it.
class Context {
  public:
    class Impl;

    explicit Context(const ContextOptions& options = {});
    ~Context();

    Context(Context&&) noexcept;
    Context& operator=(Context&&) noexcept;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    [[nodiscard]]
    const DeviceInfo& device_info() const noexcept;
    [[nodiscard]]
    static std::vector<DeviceInfo> enumerate_devices();

    // Handles every rasterizer built on this Context submits to. They are the
    // adopted ones when ContextOptions::external_device was set.
    [[nodiscard]]
    VkInstance instance() const noexcept;
    [[nodiscard]]
    VkPhysicalDevice physical_device() const noexcept;
    [[nodiscard]]
    VkDevice device() const noexcept;
    [[nodiscard]]
    VkQueue queue() const noexcept;
    [[nodiscard]]
    std::uint32_t queue_family() const noexcept;

  private:
    std::unique_ptr<Impl> impl_;

    friend class SplatRasterizer;
};

// Optional fused SH update. Buffer views start at aligned descriptor offsets;
// first/packed views include the final word padding for half/byte accesses.
struct SplatSHAdamUpdate {
    SplatBufferView parameter, first, packed, bounds;
    std::array<float, 8> settings{}; // DC/rest LR, beta1/2, corrections1/2, epsilon, regularization
};

// Fused raw structure update; consumes the same buffers bound by render().
// Moment views are means/scales/rotations/opacity, first then second per group.
struct SplatStructureAdamUpdate {
    std::array<SplatBufferView, 8> moments;
    // LRs (4), beta1/2, corrections1/2, epsilon, scale min/max,
    // opacity/scale regularization, effective rank, smallest scale share,
    // quaternion norm, axis ratio weight and maximum ratio.
    std::array<float, 18> settings{};
    bool capture_opacity_gradient{};
};

// Vulkan EWA forward rasterizer. The per-Gaussian state, sorted instances, and
// pixel snapshots from the latest forward() stay alive for a later backward pass.
class SplatRasterizer {
  public:
    explicit SplatRasterizer(Context& context);
    ~SplatRasterizer();

    SplatRasterizer(SplatRasterizer&&) noexcept;
    SplatRasterizer& operator=(SplatRasterizer&&) noexcept;
    SplatRasterizer(const SplatRasterizer&) = delete;
    SplatRasterizer& operator=(const SplatRasterizer&) = delete;

    [[nodiscard]]
    SplatForwardOutput forward(const SplatGaussians& gaussians, const SplatCamera& camera,
                               const SplatSettings& settings);

    // Keeps the activated Gaussian attributes on the device. render() and
    // render_rgba() reuse them until the next upload or clear.
    void upload_model(const SplatGaussians& gaussians);
    // Zero-copy training model. The caller retains ownership and must keep all
    // views alive until another model is bound or clear_model() is called.
    void bind_model_device(const SplatDeviceGaussians& gaussians);
    void update_means_and_opacities(std::span<const float> means, std::span<const float> opacities);
    void clear_model();
    [[nodiscard]]
    bool has_model() const noexcept;
    [[nodiscard]]
    SplatForwardOutput render(const SplatCamera& camera, const SplatSettings& settings);
    // Render without downloading color, alpha, depth, normals, visibility or
    // radii. The returned attachments can feed loss/backward passes directly.
    [[nodiscard]]
    SplatDeviceFrame render_device(const SplatCamera& camera, const SplatSettings& settings);
    // Same as render_device(), but records the selected attachment copies into
    // the frame's final command buffer. The caller preallocates destination
    // buffers and retains them until the call returns.
    [[nodiscard]]
    SplatDeviceFrame render_device_copy(const SplatCamera& camera, const SplatSettings& settings,
                                        const SplatDeviceFrame& destination);
    // Reblend precomputed colors using the latest geometry projection/sort.
    // Consume primary backward first and keep model parameters unchanged.
    // Overwrites the previous colors, attachments and snapshots.
    [[nodiscard]]
    SplatDeviceFrame
    render_colors_device_copy(const SplatDeviceGaussians& gaussians, const SplatCamera& camera,
                              const SplatSettings& settings, const SplatDeviceFrame& destination);
    // Copies selected attachments into caller-owned VkBuffer slices on the
    // adopted device. Empty destination slices are skipped. This is the bridge
    // used by backend-neutral tensor code without staging through the CPU.
    void copy_frame_device(const SplatDeviceFrame& source, const SplatDeviceFrame& destination);
    // Score the latest render()/render_device() frame. Clears and
    // writes N Float32 values: sum_pixels (opacity * d(sum RGB)/d alpha)^2.
    // Uses canonical rendered colour/background and never updates model/Adam
    // state. The caller owns the destination on this Context's device and
    // must keep it alive until the submitted GPU work completes.
    // Accumulates into zeroed [2,N] numerator/mass and optional [N,2] pixel/score words.
    void densify_evidence_device(const SplatBufferView& error, const SplatBufferView& sums,
                                 const SplatBufferView& keys);
    void pruning_scores_device(const SplatBufferView& scores, bool gaussian_pop = false);
    // Consumes the most recent render() made with pixel_snapshots=true.
    // Loss images are channel-major: color/normal [3,H,W], alpha/depth [H,W].
    // The geometry losses may be empty only when the matching forward used
    // need_depth=false; otherwise an empty span means a zero upstream gradient.
    [[nodiscard]]
    SplatBlendGradients backward_blend(std::span<const float> dL_color,
                                       std::span<const float> dL_alpha,
                                       std::span<const float> dL_median_depth = {},
                                       std::span<const float> dL_normal = {});
    // Full RGB/alpha/depth/normal backward through compositing,
    // projection/covariance, SH, and the optional model activation chain.
    [[nodiscard]]
    SplatModelGradients backward(std::span<const float> dL_color, std::span<const float> dL_alpha,
                                 std::span<const float> dL_median_depth = {},
                                 std::span<const float> dL_normal = {});
    // Device-resident form of backward_blend. `packed_gradients` contains
    // [mean2d:3*N, conic_opacity:4*N, colors:3*N, ray_plane:4*N, normal:3*N]
    // Float32 values and is zeroed before accumulation. All buffers must belong
    // to this Context's VkDevice.
    void backward_blend_device(const SplatBufferView& dL_color, const SplatBufferView& dL_alpha,
                               const SplatBufferView& packed_gradients,
                               const SplatBufferView& dL_median_depth = {},
                               const SplatBufferView& dL_normal = {});
    [[nodiscard]]
    std::uint64_t blend_gradient_float_count() const noexcept;
    // Fully device-resident color/alpha backward. The output layout is
    // [means, SH-or-colors, opacities, scales, rotations,
    //  log_scales, raw_rotations, opacity_logits, refine_weight] for the normal
    // scale/rotation representation. Covariance-only models retain six
    // covariance slots between rotations and log_scales. Slots that do not
    // apply to the uploaded representation remain zero. With sh_adam, the SH
    // slots are omitted and parameters/state are updated directly in backward.
    // With structure_adam (requires sh_adam and raw scale/rotation parameters),
    // only [refine_weight, optional regularized opacity-logit gradient] is
    // written. Structural parameters and FP32 moments update in projection
    // backward after all old-row reads; model_gradient_float_count() describes
    // the unfused layout, so this output needs N or 2*N floats instead.
    // In-place structure updates invalidate projection reuse and this frame's
    // backward snapshots; render a fresh frame before another backward.
    void backward_device(const SplatBufferView& dL_color, const SplatBufferView& dL_alpha,
                         const SplatBufferView& packed_model_gradients,
                         const SplatBufferView& dL_median_depth = {},
                         const SplatBufferView& dL_normal = {},
                         const SplatSHAdamUpdate* sh_adam = nullptr,
                         const SplatStructureAdamUpdate* structure_adam = nullptr);
    [[nodiscard]]
    std::uint64_t model_gradient_float_count() const noexcept;
    // GGGS multi-view median-depth query and its complete backward pass.
    // sample_depth_backward consumes the most recent sample_depth call.
    [[nodiscard]]
    SplatDepthSamples sample_depth(std::span<const float> world_points, const SplatCamera& camera,
                                   const SplatSettings& settings = {});
    [[nodiscard]]
    SplatDepthSampleGradients sample_depth_backward(std::span<const float> dL_camera_points);
    // These calls retain their own latest query state, but render a neighbour
    // frame internally. Use a separate rasterizer from the reference frame.
    void sample_depth_device(const SplatBufferView& world_points, std::uint32_t point_count,
                             const SplatCamera& camera, const SplatSettings& settings,
                             const SplatBufferView& camera_points, const SplatBufferView& inside);
    // Forward-only integrated occupancy; inside denotes frustum visibility,
    // including rays whose occupancy is zero.
    // reuse_prepared_view queries the preceding occupancy call's projection.
    // Model, camera and settings must match, with no intervening bind or frame.
    void occupancy_device(const SplatBufferView& world_points, std::uint32_t point_count,
                          const SplatCamera& camera, const SplatSettings& settings,
                          const SplatBufferView& occupancy, const SplatBufferView& inside,
                          bool reuse_prepared_view = false);
    void sample_depth_backward_device(const SplatBufferView& dL_camera_points,
                                      const SplatBufferView& packed_model_gradients,
                                      const SplatBufferView& point_gradients,
                                      bool omit_appearance_gradients = false);
    // Depth queries have zero appearance derivatives. The optional layout
    // removes the SH/color section and otherwise preserves the model layout.
    [[nodiscard]]
    std::uint64_t
    sample_gradient_float_count(bool omit_appearance_gradients = false) const noexcept;
    void multi_view_loss_device(const SplatDeviceMultiViewInput& input,
                                const SplatDeviceMultiViewOutput& output);
    // CUDA-equivalent multi-view loss stage. Feed sampled_point_gradient to
    // sample_depth_backward(); add that result's point gradient through the
    // reference unprojection, and feed the reference gradients to backward().
    [[nodiscard]]
    SplatMultiViewOutput multi_view_loss(const SplatMultiViewInput& input);
    // Host parity/debug adapter. It uploads both images and downloads the
    // gradient, so training code must use photara/splat/photometric_loss and
    // fused_l1_ssim_device() instead. Statistics use the CUDA-compatible
    // zero-padded 11x11 Gaussian window and valid 5-pixel reduction crop.
    [[nodiscard]]
    SplatPhotometricOutput
    photometric_loss(std::span<const float> prediction, std::span<const float> target,
                     std::uint32_t width, std::uint32_t height, float ssim_weight = 0.2F,
                     float photometric_weight = 1.0F, std::span<const float> mask = {});
    // Low-level device primitive used by photara/splat/photometric_loss. All
    // views must belong to this Context's VkDevice. No image or gradient is
    // copied to the host. compute_loss_value=false writes only the gradient;
    // the returned loss_map and loss_scalar views are empty in that mode.
    [[nodiscard]]
    SplatDevicePhotometricOutput
    fused_l1_ssim_device(const SplatBufferView& prediction, const SplatBufferView& target,
                         std::uint32_t width, std::uint32_t height, float ssim_weight = 0.2F,
                         float photometric_weight = 1.0F, const SplatBufferView& mask = {},
                         const SplatBufferView& gradient_destination = {},
                         bool compute_loss_value = true);
    // Dispatch Photara's training-only PPISP/bilateral-grid compute kernel.
    // All buffers remain on the adopted Vulkan device.
    void color_correction_device(const std::array<SplatBufferView, 6>& buffers,
                                 const std::array<std::uint32_t, 20>& push_words,
                                 std::uint32_t groups_x);
    void color_correction_batch_device(std::span<const SplatColorCorrectionCommand> commands);
    // Reads exactly one float from the most recent device loss result.
    [[nodiscard]]
    float read_photometric_loss(const SplatDevicePhotometricOutput& output);
    // Same frame as render() with need_depth off, but the color stays on the
    // device as RGBA8: no float readback and no host-side quantization.
    [[nodiscard]]
    SplatRgbaImage render_rgba_device(const SplatCamera& camera, const SplatSettings& settings);
    void render_rgba(const SplatCamera& camera, const SplatSettings& settings,
                     std::vector<std::uint8_t>& rgba);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Device the preview importer records on. It must be the same physical device
// that exported the shared image, and it must have been created with the
// platform external-memory and external-semaphore extensions enabled
// (Win32 handles, or opaque fds on Linux).
struct PreviewDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = VK_QUEUE_FAMILY_IGNORED;
};

// Editor-owned RGBA8 image and timeline semaphore. Windows passes inheritable
// Win32 handles; Linux passes opaque fds that the child inherited. Frame f is
// announced by signalling 2f-1 and may be overwritten only after the editor
// answers with 2f.
struct ExternalPreviewOptions {
    std::uint64_t memory_handle = 0;
    std::uint64_t semaphore_handle = 0;
    std::uint64_t allocation_size = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint64_t device_luid = 0;
    std::uint32_t device_node_mask = 0;
    std::array<std::uint8_t, 16> device_uuid{};
    bool has_device_uuid = false;
};

// Copies a device-resident planar float RGB buffer into the editor's shared
// preview image. The source buffer has to stay alive through submit(); the
// call waits until the copy has finished.
class ExternalImagePreview {
  public:
    ExternalImagePreview(const PreviewDevice& device, const ExternalPreviewOptions& options);
    ~ExternalImagePreview();
    ExternalImagePreview(const ExternalImagePreview&) = delete;
    ExternalImagePreview& operator=(const ExternalImagePreview&) = delete;

    // A single producer must check availability before rendering; only this
    // producer can turn a free slot into an occupied slot.
    [[nodiscard]] bool available() const;
    void set_camera_revision(std::uint64_t revision);
    bool submit(const SplatBufferView& color, std::uint32_t source_width,
                std::uint32_t source_height);
    [[nodiscard]]
    std::uint64_t frame_count() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vulkan
} // namespace splat_drender
