# Photara Splat C++ and Photara Tensor backend

## 1. Current implementation

Photara provides a compiled, differentiable Gaussian Splat training path that
is available through the CLI. The implementation combines ADC-style adaptive
density control, learned Gaussian normal fields, Mip-Splatting filtering,
TSDF/PAM mesh extraction, and the repository's `splat_drender` CUDA rasterizer.

```text
images -> SfM or imported cameras/sparse points
       -> Gaussian initialization
       -> CUDA rasterization and backward
       -> fused L1 + SSIM and optional geometry/mask losses
       -> Photara Tensor Adam
       -> PLY / SOG / SPZ / GLB
```

The default path does not run MVS. SfM sparse points initialize Gaussians and
logs report `splat_input=sfm_sparse` and `patchmatch=false`. `--dense` is the
explicit MVS path.

Imported alignment data is selected with `--splat-dataset`; COLMAP,
RealityCapture, and OpenMVS layouts are detected automatically. Output format
follows the requested suffix. Other suffixes produce `<stem>_splat.ply` next
to the requested output.

The path has no LibTorch, PyBind, or Python runtime dependency. Projection,
sorting, blending, losses, backward, and optimizer updates execute on CUDA.

## 2. Source layout

- `photara/include/splat/`: public model, camera, training, and mesh APIs.
- `src/splat/render/rasterizer.cu`: Photara Tensor to `splat_drender` bridge.
- `src/splat/training/cuda_ops.cu`: parameter activation and chain-rule gradients.
- `src/splat/training/training_loss.cpp`: shared training loss entry points,
  with backend implementations in `training_loss_cuda.cu` and
  `training_loss_vulkan.cpp`.
- `src/splat/training/optimizer.cpp`: shared Adam entry points, with backend
  implementations in `optimizer_cuda.cu` and `optimizer_vulkan.cpp`.
- `src/splat/training/fused_ssim.cu`: 11×11 valid-window SSIM forward/backward.
- `src/splat/training/appearance/bilateral_grid.cu`: spatially varying affine
  color correction.
- `src/splat/training/appearance/ppisp.cu`: exposure, white balance, vignetting,
  and CRF models.
- `src/splat/training/trainer.cpp`: initialization, topology changes, training,
  and model I/O.
- `src/splat/training/training_diagnostics.cpp`: device memory sampling,
  CUDA event timing, and synchronization at the end of training.
- `src/splat/training/training_dispatch.*`: shared C++ execution boundary for
  raster attachment policy, auxiliary normal renders, reference gradients,
  normal initialization, and SH updates.
- `src/splat/training/appearance/` (`ppisp.cpp` and `bilateral_grid.cpp`) and
  `src/splat/training/focus_mask.cpp`: shared dispatch for appearance correction
  and region masks. State creation uses the requested backend; subsequent
  operations follow the state's device.
- `src/splat/dataset/training_data_loader.cpp`: bounded decode, host/device caches,
  masks, alpha, depth, and neighbor data.
- `src/splat/dataset/colmap.cpp`: imported camera and sparse-model loading.
- `src/splat/mesh/mesh.cpp`: rendered-frame TSDF extraction.
- `src/splat/mesh/pam_mesh.cpp`: learned-normal occupancy and PAM extraction.
- `photara/include/photara_tensor/tensor.hpp`: public C++ tensor interface.
- `photara/src/tensor/`: tensor storage, operations and compute backends.

Backend selection belongs in shared C++ dispatchers. CUDA translation units
implement CUDA operations and must not call Vulkan implementations. Training
scheduling remains shared for Densify Photara; backend-specific synchronization and
profiling diagnostics retain their existing behavior. The hardware-independent
`photara/tests/splat_backend_layering_test.py` guards this boundary, while
`photara_splat_backend_dispatch_test --cuda/--vulkan` exercises device dispatch.

## 3. Model and optimization

Each Gaussian stores a trainable world-space mean, log scale, quaternion,
opacity logit, and spherical harmonics up to degree three. Sparse or dense
input normals initialize orientation, pixel footprint initializes scale, and
point color initializes SH0.

The baseline photometric objective is compatible with the common
`0.8 * L1 + 0.2 * SSIM` formulation. SSIM uses an explicit separable 11×11
CUDA implementation with valid-window boundary semantics. Optional mask/alpha,
depth-normal, multi-view reprojection, planar NCC, and regularization terms are
added by configuration.

All gradients are explicit CUDA backward implementations and are applied by
Photara Tensor Adam. Clone, split, prune, and recycle operations update parameters
and optimizer state together.

## 4. Masks and alpha

Splat masks are independent of the SfM feature-mask threshold:

- `--splat-use-mask` enables mask-aware training.
- `--masks` selects the shared external mask directory.
- If no external mask exists, Splat may use source-image alpha.
- Projected MVS validity masks can also contribute where the selected path
  provides them.
- Source and projected coverage are resampled to the training camera.
- Masked training requires every training view to have a real mask or source
  alpha; validity-only undistortion masks do not satisfy that requirement.

Two alpha modes are available:

- `masked` (default): the mask marks observed pixels; masked-out rays provide
  no RGB, geometry, or alpha target. This is appropriate for moving people and
  other occluders because another view may still observe the static background.
- `transparent`: the mask is the desired output alpha, so foreground RGB is
  combined with full-image alpha BCE supervision.

Soft coverage is preserved. The two modes encode mask meaning directly; there
is no separate background-alpha leakage weight to tune.

SfM uses the same mask directory earlier in the pipeline but interprets zero
as invalid and every non-zero value as valid. Therefore binary lossless PNG
masks are the safest shared format.

## 5. Color correction

Two optional training-time models compensate for exposure and white-balance
variation without changing the exported Gaussian model:

- PPISP: `--splat-ppisp` with `no_crf_no_vig`, `no_crf`, or `original`.
- Affine bilateral grid: `--splat-bilateral-grid`.

PPISP is projected back to an identity mean across views after every update,
and its exposure and white-balance residuals are bounded so the training-only
table cannot absorb the canonical Gaussian colour. The bilateral grid is
projected back to identity mean after updates so it represents spatial
variation while PPISP handles global exposure. For equirectangular cameras its
horizontal lookup and total variation wrap across the panorama seam. When both
are enabled, PPISP is applied first.

The Vulkan training backend accepts both corrections, including all three
PPISP layouts and per-view or shared bilateral grids. Their forward, backward,
regularization and constraint stages run as HLSL compute shaders on Vulkan
buffers. The trained Gaussian colour remains canonical.

## 6. Geometry supervision

Mesh-oriented training can enable:

- splat depth-normal consistency;
- multi-view depth reprojection with gradients through reference depth,
  projected query points, and neighboring-view Gaussians;
- half-pixel planar homography NCC with robust confidence;
- learned normal-field alignment;
- Mip-Splatting 3D filtering.

Depth-normal consistency back-projects the center neighborhood of median
depth, computes a normal from finite differences, and minimizes
`mean(1 - dot(rendered_normal, depth_normal))`. Gradients flow to both rendered
normal and median depth.

The 3D filter expands sub-pixel Gaussians according to visible camera distance
and compensates opacity by the scale-determinant ratio. It is recomputed after
topology changes and periodically during training and is stored as
`filter_3D` in PLY output.

Vulkan supports the pinhole depth-normal loss, 3D-filter computation and
refresh, and the complete multi-view geometry/NCC gradient chain. Neighbour
queries use a separate raster workspace so they cannot overwrite reference
snapshots or the fused RGB gradient. Images, query points, filter radii, and
gradients stay on the shared Vulkan device; only reduced logging terms are
read back. Filter refresh follows resolution changes, topology changes, and
the configured periodic schedule. Adaptive multi-view statistics are also
computed on Vulkan. Native fisheye/equirectangular training still disables
the pinhole geometry losses. Learned normal fields also run on Vulkan using
signed precomputed-color rasterization, world-to-camera field consistency,
and independent feature Adam state. Pinhole external MVS depth/normal targets
at the working image resolution and transparent-alpha supervision are supported.
MVS masks gate geometry validity without attenuating valid geometry gradients;
AI-prior supervision retains its fractional mask weighting.

The Vulkan Densify Photara path supports the revised covariance-oriented exploration
noise in addition to the original bounded noise. Other densification strategies
remain outside the Vulkan training scope. The `visualize()` points mode also
runs on Vulkan, including SH0–3 colors, pinhole/fisheye/equirectangular and
orthographic projection, and overlap/background compositing. It uses integer
CAS accumulation and does not require floating-point atomic-add extensions.

## 7. Learned normal field and PAM

The trainer can learn four GaussianWrapping-style channels named
`gaussian_features_0..3`. The first three normalize to a direction; the fourth
uses `tanh` to represent orientation sign. The field has independent optimizer
state and follows clone, split, prune, and recycle operations.

PAM (`--mesh --mesh-method pam`) is available in CGAL-enabled builds and does
not use TSDF:

1. Create center/normal-offset pivots from every Gaussian by default.
2. Evaluate multi-view occupancy and build a Delaunay tetrahedralization.
3. Extract a pivot mesh with Marching Tetrahedra and refine intersected edges
   with eight binary-search steps (GW's default).
4. Crop the initial mesh with GW's default scene box, then sample candidates
   by face area / nearest-visible-camera-distance squared.
5. Project candidates toward the occupancy isosurface with the learned normal
   field, resampling until the candidate budget is filled by default.
6. Tetrahedralize again and extract the occupied/free boundary.

PAM follows the model device: CUDA and Vulkan both provide integrated occupancy
queries and exact KD-tree vector-field projection (up to 64 neighbours). Vulkan
keeps the model and refinement points on its device; KD-tree construction and
CGAL tetrahedralization remain CPU stages. `--splat-mesh-only --backend vulkan`
loads the saved model directly on Vulkan. Both backends always use device
vector-field projection; the CPU numerical oracle is confined to tests.
CUDA reuses the active view's draw list across consecutive point chunks, including
host-spilled and uncached views. PAM selects a pageable host cache from available
RAM, leaving 4 GiB plus half the remaining headroom for staging, Delaunay and other
applications, with an 8 GiB cache ceiling. `--pam-occupancy-host-cache-mb` overrides
this budget (0 selects automatic sizing). Quality presets and sample counts are
unaffected. The default 32-neighbour and High 48-neighbour CUDA kernels use smaller
private heaps than the 64-neighbour fallback.
GW PLY opacity logits of positive/negative infinity are loaded as finite logits
with the same saturated float32 sigmoid values; NaNs remain rejected.

Foreground mask views contribute occupancy; explicit background votes empty;
views outside the frustum abstain. When `--splat-eval-split-every` is enabled,
PAM uses the same training views as training, excluding held-out views from
occupancy queries and camera-weighted sampling. The default scene crop is a
cube centered at the world origin. Its half extent is 1.1 times the largest
training-camera distance from the mean camera center, multiplied by
`--pam-bounding-box-scaling`. Faces crossing the crop boundary are discarded,
matching Open3D/GW; they are not clipped. This does not implement GW's optional
ground-truth transform or Blender convex-hull crop modes.
Intermediate outputs include the uncropped `*_pam_pivot_mesh.ply` and
`*_pam_candidates.ply`.

`--pam-input-mesh` reuses an existing GW initial PLY mesh. Without it, the
initial mesh is generated natively. `--pam-pivot-max-points=0` uses all
Gaussians; a positive cap uniformly subsamples Gaussians as an explicit
resource-saving extension. Long-edge filtering defaults off as in GW;
`--pam-pivot-filter-large-edges=true` enables it. Initial occupancy follows
GW's mask > 0.5 validity rule with background abstaining, whereas PAM
refinement uses the separate mask-background threshold and empty votes.
Both use GW's grid_sample pixel-center/align_corners convention.
The final boundary preserves GW's raw connectivity by default;
`--pam-manifold-cleanup=true` enables CGAL singular-vertex splitting.

Important options include `--pam-scene-crop`, `--pam-pivot-max-points`,
`--pam-pivot-std-factor`, `--pam-pivot-binary-steps` (8; 0 uses linear
interpolation), `--pam-max-resample-rounds` (0 fills the budget; a positive
value caps the rounds), `--pam-max-points`, `--pam-refinement-steps`,
`--pam-neighbors`, `--pam-points-per-tetrahedron`, and
`--pam-occupancy-iso-value`.
Unlimited resampling reports an error if three consecutive rounds accept no
points, rather than remaining stuck on an incompatible seed or isovalue.

## 8. Densification strategies

Studio uses Densify Photara for both regular and smoke training. It ignores
the strategy field in older projects and saves the Photara value. Checkpoints
include the strategy in their fingerprint, so projects with a checkpoint
from a different strategy need a new training run in Studio. The standalone
trainer supports the following strategies.

- **Densify Photara** is the default (`--splat-strategy photara`, aliases `densify_photara` and `adc_igs`).
  By default each split halves the longest local scale and places both children symmetrically
  along that axis, preserving the parent midpoint and equal-weight spatial covariance.
- **ADC+**: aggressive budget-aware growth and recycling.
- **EMC**: deterministic topology schedule useful for controlled comparisons.

Strategies share the same renderer, losses, optimizer, masks, and export
formats. Topology changes preserve all active model fields and optimizer state.
An initialization point budget can cap the sparse seed without changing the
source SfM scene.

When the model is at its cap and still in the growth phase, Densify Photara
reserves up to a quarter of the replacement slots for gradient-qualified
parents. Unused reservations return to the replacement pool.

Densify Photara fills the remaining replacement slots, ranks oversized parents
by size times persistent oversize evidence, then samples disjoint gradient
growth parents. All three stages weight evidence by `n / (n + 1)`, where
`n` counts contributing observations during this refinement window. Gradient
sampling also weights by the square root of opacity, so a translucent feature
can still grow. CUDA and Vulkan draw the same 64-bit seed and use the same
per-row SplitMix64 sequence for weighted sampling without replacement. Equal
Gumbel scores favor the larger row index. The union is never truncated in
storage-index order. Logs distinguish `oversized_candidates` from the actual
`oversized_selected` count.

At the point cap, 3DGS on CUDA and Vulkan also uses the remaining recycling and growth
budgets to exchange persistently weak Gaussians for missing edges. This runs
automatically during Photara growth. Each of three consecutive refinement
windows must show support from two views, low opacity, weak screen gradients
and low peak pixel contribution. Every fourth step, the trainer also sums
`alpha * transmittance` over each Gaussian's visible pixels. A total of one
fully covered pixel or more in any sampled view protects that Gaussian
from exchange. Missing observations break the streak.

An extra split requires a gradient-qualified parent with unresolved RGB
contrast on a target edge in two views separated by 12 to under 90 degrees.
The weaker observation weights the parent's growth score. The trainer pairs
each extra split with one removal, keeping the model at its cap. Each window
can exchange up to 0.1% of the model (at least one if the budgets allow)
and at most 2% of eligible parents rounded up. The refinement log records
`edge_candidates` and `exchanged`. Ordinary pruning keeps its existing rules.

The edge map also checks for narrow bright or dark strokes along both image
axes. It measures missing contrast two pixels from the center on both sides
and uses the weaker deficit. All five pixels must be valid. For a Gaussian
with less than one pixel of accumulated weight `m`, the edge score divides
the weighted residual by `(1 + m) / 2`. This preserves evidence from partially
covered strokes while the score still approaches zero as coverage vanishes.
During capped growth, the paired score `s` gives gradient-qualified parents
a weight multiplier of `1 + min(4s, 2)`. Extra exchanges use the original
gradient weight times `s` once. Replacement weights, budgets and eligibility
tests stay the same.

Photara collects Brush-style `refine_weight` throughout growth and
replacement. The 3DGS backward pass accumulates the magnitude of each
pixel's resolution-scaled screen gradient before different directions
can cancel. The refinement window retains the largest contributing score
for each Gaussian. Gradient selection uses this score during growth.
After growth stops, replacement weights use opacity, observation support
and projected size with the default screen threshold.
At the end of refinement the trainer releases the window statistics and
skips the screen-gradient score reduction. Parameter optimization continues as usual.

The experimental C++ and Python option `TrainingOptions.cross_view_detail`
defaults to false. On CUDA and Vulkan, Densify Photara samples the local SSIM contrast
and structure error every fourth step during the last quarter of growth.
Two views must have a ray separation of at least 12 and less than 90 degrees.
The weaker score of each supporting pair competes with the best pair so far.

For pinhole 3DGS, backward rendering records the pixel with maximum
`error * alpha * transmittance` per Gaussian. The trainer intersects that
pixel's ray with the plane of the two widest local axes. It checks the
dominant signed luminance residual derivative along those axes. A pair must
agree on the signed axis and be within 0.65 local standard deviations and
1.25 projected pixels in the second view. This approximates correspondence
on the Gaussian. A moving highlight can still match, and a stronger peak
can hide other strokes. Any selected parent with a matching pair splits
along the supported axis. Other parents retain the longest-axis rule.
Other camera models and 3DGUT use contribution-normalized scalar scores
and retain the longest-axis rule.

When free capacity exceeds requested gradient growth, extra detail picks
follow replacements, oversized splits and ordinary growth. They can add up
to 0.5% of retained rows per refinement (minimum one if space and evidence
permit). Otherwise detail shares one eighth of the available growth budget,
with a minimum of one when possible, and may use reserved recycling slots.
`detail_selected` counts these picks within `growth_selected`. It does not
count axis changes. Set `SPLAT_DENSIFY_PHOTARA_PROFILE=1` to log timings
for `scripts/summarize_densify_photara_profile.ps1`.

For equirectangular views, both ADC-Plus and Densify Photara use
`atan(3 * tangent_sigma / distance)` from the world-space Gaussian covariance,
with an internal 30-degree oversize gate. This angular footprint estimate avoids
longitude stretching at the poles; it is not an exact projection of a large 3D
ellipsoid. Pinhole and fisheye retain their existing pixel-size criterion. For
mixed datasets each observation is normalized to the same oversize gate.

When panorama ADC uses progressive resolution, half the capacity above the
initial model count is reserved until full resolution. The reserve is released
over one resolution interval, shortened when necessary to finish before growth
stops. This temporary cap never prunes existing Gaussians. Full-resolution-only
and short runs that cannot grow at full resolution bypass the reserve. These are
internal panorama policies rather than additional CLI tuning controls.

### Photara quality checks on objects and large scenes

Use [the paired benchmark](../scripts/benchmark_photara_densification.py)
with an archived baseline and the candidate Release executable. Keep each
executable next to its runtime libraries. The following command uses the
local dataset locations in `SCENES`. Edit that mapping for other machines.

```powershell
$results = Join-Path 'artifacts' ('photara-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python scripts/benchmark_photara_densification.py `
    --baseline ./build/photara/Release/photara-benchmark-0ece839.exe `
    --candidate ./build/photara/Release/photara.exe --output $results `
    tube london nyc bieshu1 D5XR_06bc92
```

Runs are sequential on CUDA with seed 42, 30,000 steps and a 1280-pixel
long edge. The tube uses object mode, a one-million-point cap and 3 held-out
views. London, NYC and the two D5XR scenes use scene mode, a three-million-point
cap and 12 held-out views. COLMAP scenes use `sparse/0`. For D5XR, pass
`transforms.json` to the trainer and leave `sparse_pc.ply` beside it for
automatic sparse initialization. The benchmark checks the initial point count,
held-out IDs and logged training views. It exits with code 2 at the first drop
in mean held-out PSNR. Change the algorithm and retest that scene first.

Each run records its command, binary and reconstruction hashes, per-view
scores, point count and training time. Reuse the output directory for the
same inputs and baseline. Keep the images unchanged between runs.
Inspect the individual renders alongside PSNR and SSIM. Compare
`allocator_live_requested_bytes` in the last 2,000 steps separately from
peak device usage.

## 9. Training data and memory

The data loader uses bounded host caches, pinned staging buffers, asynchronous
upload, view prefetch, and adaptive cache sizing. It records source dimensions
and camera calibration without decoding every full-resolution image during
metadata discovery.

CUDA and Vulkan share the host budget, lossless compression, adaptive host
prefetch, packed-device cache, epoch-aware eviction, and upcoming-upload
scheduling. With `--splat-cache-auto=true`, both may grow the configured host
budget to fit the dataset, limited to 16 GiB and 75% of available RAM. Datasets
larger than that budget use a decoded hot set and lossless compressed views.
`--splat-cache-auto=false` keeps the explicit `--splat-view-cache-mb` budget.

Both backends reserve at most two upcoming packed uploads inside the device
cache budget; `--splat-device-cache-mb 0` disables device caching and this
lookahead. CUDA uses its copy stream and loader-owned staging. Vulkan uses its
fenced staging ring and shared queue, then unpacks the packed entry on demand.
Vulkan publishes pending compute readers before an immediate upload can reuse
a pooled buffer. Upload enqueue and cache mutation remain on the training
thread; background jobs only prepare host data.

`--splat-max-resolution 0` keeps the selected source files at their actual
resolution. Positive limits downscale the working camera and targets while
preserving calibration and source-to-working coordinate mapping.

Evaluation views can be held out with `--splat-eval-split-every`. Masked and
foreground metrics are reported on explicitly defined pixel sets so masked and
unmasked runs are not compared on incompatible support.

## 10. Mesh extraction

The default Splat mesh path renders median depth, normals, and alpha from each
registered view and integrates them into the shared sparse-block TSDF backend.
Marching Cubes output is cleaned and optionally repaired/decimated.

TSDF quality depends on source resolution, pixel sampling step, alpha support,
grazing-angle weights, voxel size, truncation, and minimum accumulated weight.
Thin structures can be lost when any of those gates are too coarse. TSDF is
not guaranteed to be watertight.

PAM is the alternative learned-normal occupancy path described above.

## 11. Build and run

```powershell
cmake -S . -B build `
  -DPHOTARA_ENABLE_CUDA=ON `
  -DPHOTARA_ENABLE_SPLAT=ON
cmake --build build --config Release --target photara --parallel
```

Sparse-initialized training:

```powershell
build\photara\Release\photara.exe `
  --images data\images `
  --output output\scene.ply `
  --splat `
  --splat-iterations 10000
```

Masked object training and TSDF mesh:

```powershell
build\photara\Release\photara.exe `
  --images data\images `
  --masks data\masks `
  --output output\object.ply `
  --capture-mode object
```

PAM:

```powershell
build\photara\Release\photara.exe `
  --images data\images `
  --splat-dataset data\sparse\0 `
  --output output\scene.ply `
  --splat --mesh --mesh-method pam
```

## 12. Performance design

- Keep rasterization, losses, backward, optimizer, and topology operations on
  the GPU.
- Use compact parameter and optimizer layouts.
- Bound image and target caches by memory budget.
- Prefetch and upload asynchronously.
- Reuse temporary storage and avoid per-iteration allocation.
- Use CUDA events and profiler categories for stage timing.
- Prefer a compile-time no-geometry blend-backward pipeline for RGB/alpha
  training. With the required compute subgroup operations, a logical 32-lane
  team uses prefix products/sums instead of replaying the preceding 31 entries
  independently in every lane. Devices with a default wave64 can reuse this
  wave32 shader when subgroup size control is supported and enabled. Set
  `SPLAT_DRENDER_DISABLE_SUBGROUP_BACKWARD=1` to force the portable fallback.
- Stage the backward's per-pixel constants 32 pixels at a time, one per lane,
  instead of having lane 0 load one pixel and the subgroup broadcast it. That
  tail of the kernel is memory-latency bound: a lane 0 load plus six
  broadcasts pays a full round trip per pixel and reads one element per
  transaction, while 32 lane-parallel loads pay one round trip per 32 pixels
  and read out_u/out_f/loss_color contiguously. Lane j's staged values reach
  the rest of the subgroup through the same `WaveReadLaneAt` broadcast, so the
  arithmetic is unchanged.
- Measure Vulkan host-side stage cost directly; dispatch count alone does not
  predict iteration time.
- Do not drain the Vulkan queue at the end of a stage that only feeds later GPU
  work. The queue is in order, so the next stage already sees the previous one's
  writes; draining there only stops the host from recording the next stage (and
  from uploading the next view) while the GPU is still busy. `flush_batch()` is
  now `submit_batch(true)` and the forward, the fused loss and the backward
  submit with `wait=false`; the count pass, a loss scalar read and every
  download still drain, which is also what bounds how far the host can run
  ahead of the GPU.
- Anything shared with an in-flight submission has to respect that: the
  rasterizer keeps a command buffer / fence ring (a submission no longer frees
  its command buffer to be reset), double buffers the per-frame camera
  constants, and a growth that replaces a live buffer waits for the queue
  first.
- When the device enables
  `VK_EXT_shader_atomic_float` with `shaderBufferFloat32AtomicAdd` (both the
  Photara Tensor shared device and splat_drender's own device do so when
  available), the `splat_blend_backward_no_geometry_atomic.hlsl` variant
  replaces the loop with one `OpAtomicFAddEXT`, emitted through
  `[[vk::ext_extension("SPV_EXT_shader_atomic_float_add")]]` +
  `[[vk::ext_capability(6033)]]` + `[[vk::ext_instruction(6035)]]` (the value
  operands must not be `[[vk::ext_reference]]`, which passes variable ids
  where the instruction needs constant ids).
  Devices without the extension keep the CAS subgroup shader as fallback.
- Record needed Vulkan frame-to-tensor attachment copies in the same command
  buffer as the final blend dispatch, with buffer-scoped compute-to-transfer
  barriers. RGB/alpha copies are skipped for Vulkan training views because the
  live backend frame already feeds the fused loss; live previews use their own
  explicitly rendered camera instead of the training-view attachments.
- Keep Vulkan contribution flags on the device, defer non-reporting loss scalar
  reads to log iterations, and retain packed supervision in the shared bounded
  device cache instead of re-uploading every host-cached view.
- Size backward snapshot storage for the channels the frame records. The
  color-only path writes one float4 per bucket/pixel; the geometry path also
  writes a second float4 for normals. Ordinary RGB training does not allocate
  the normal snapshot plane.
- Upload Vulkan training images in their packed RGBA form and expand them into
  the planar float planes on the device (`unpack_rgba.hlsl` in the Photara Tensor
  Vulkan backend, called from `upload_training_view`). The host conversion it
  replaces was a scalar loop over every pixel and tripled the staging copy:
  a 1080x1920 view uploaded 24.9 MB of float planes instead of 8.3 MB of packed
  words. The CUDA path always worked this way, so the two backends now share the
  same decode semantics (`rgb`/`gray`/`mask` planes, `1/255` scaling, BT.601
  luma). The regular render API is unchanged; only the training loader uses it.
- Radix passes follow the caller's meaningful key bits. The two-phase instance
  sort keys by tile id alone and relies on radix stability to keep the depth
  order the emitter produced, so a 13-bit tile field needs two 8-bit passes
  instead of four; the extra two passes were histogram, scan and scatter traffic
  over every instance that could never move a key.
- Prefer `VK_KHR_push_descriptor` in `splat_drender` when the device has it
  (Photara Tensor enables the extension on the device it shares with the
  rasterizer). Every dispatch records its storage buffers into the command
  buffer instead of allocating, updating and binding a descriptor set, which is
  the per-dispatch host cost that dominates a Vulkan frame with dozens of small
  compute passes. Descriptor-set binding remains the fallback for devices
  without the extension.
- Reuse the depth-query tile counts/order in Vulkan sample backward. Each
  128-thread group stages projected splats once for its point batch, then
  32-lane subgroups sum the mean/conic/opacity/ray-plane gradients before
  global atomics. Skip reductions for waves with no contribution. Tail and
  invalid points still reach all barriers; off-screen point gradients are
  cleared before dispatch. Devices without 32-lane arithmetic/vote support
  retain the per-point path. Native float atomics and CAS remain supported.
  `SPLAT_DRENDER_DISABLE_TILED_SAMPLE_BACKWARD=1` selects the reference path;
  disabling tiled depth queries also selects that path because no grouping
  state exists to reuse.
- After primary backward, the Vulkan learned-normal render uses
  `RasterizeOptions::reuse_projection` to refresh only precomputed feature
  colors and reblend. It preserves projected geometry, radii, sorted instances,
  tile ranges and bucket offsets, while regenerating attachments and snapshots
  for its own backward. The model geometry must remain unchanged until this
  auxiliary backward completes; camera/projection settings and geometry buffer
  identity are checked before reuse.
  `SPLAT_VULKAN_DISABLE_NORMAL_REUSE=1` selects a full auxiliary forward for A/B
  comparison. Keep the primary owned radii/visibility tensors for ADC because
  the auxiliary render overwrites the backend's internal attachments.
- CUDA 3DGS normal-field training uses `Rasterizer::forward_colors` after
  primary backward. It consumes the primary context, reuses projected geometry,
  sorted draw indices, tile ranges and compact contributor buckets, and refreshes
  feature-color snapshots for auxiliary backward. Alpha, median depth, footprint
  normals, radii and visibility share the original owned tensors; a specialized
  blend skips the repeated median-depth search. No second projection, sort,
  contributor prepass or count readback is performed. The source context must
  have exclusive ownership and completed backward, and geometry must remain
  unchanged through auxiliary backward. Geometry buffer replacement and fused
  structure-Adam updates are rejected; callers must also avoid in-place geometry
  edits. The regular RGB path retains no extra CUDA workspace. This optimization
  applies to 3DGS; normal-field training remains disabled for 3DGUT.
- Vulkan's default RGB path fuses FP32 Adam for means, log scales, raw
  quaternions and opacity logits into projection backward, together with SH
  Adam. Intermediate structure gradients remain invocation-local; only ADC
  refine weights (and an optional diagnostic opacity gradient) are written.
  At one million Gaussians this removes 76 MB of packed-gradient output and
  four independent optimizer dispatches. Scale bounds/ratio, finite-value
  handling, opacity/scale priors and moment decay for culled rows are preserved.
  No additional performance-selection environment variable is introduced.
  Shape priors (effective rank, smallest scale share, quaternion norm and axis
  ratio) run on the old row inside fused Adam, including culled rows. Fused and
  standalone Vulkan updates share their shape-gradient math; enabling the
  default effective-rank prior no longer materializes structure gradients.
  Auxiliary gradient merges, frozen structure and empty
  renders retain their distinct required update paths.
- Pinhole RGB training uses a compile-time specialization of the Vulkan fused
  projection backward and Adam shader. It removes other camera models,
  covariance-only parameters and geometry-gradient branches, and indexes the
  invocation-local SH gradient by subtracting its row base. The specialization
  uses the same buffers and compressed SH optimizer state, with no additional
  workspace or performance-selection switch. Geometry attachments and other
  camera types use the general shader.
- `photara_splat_vulkan_parity --bench-rgb MODEL IMAGES OUTPUT SFM [ITERS] [VIEW]`
  compares the current CUDA and Vulkan RGB render/loss/fused backward+Adam
  chain from the same initial model and camera. Three warmups are excluded.
  The next argument selects `streamed` (the default, boundary waits only) or
  `phases` (diagnostic waits after each stage). Image I/O is outside the timed
  loop. Set `PHOTARA_RGB_BENCH_FREEZE=1` and `PHOTARA_RGB_BENCH_NO_ADC=1` for a
  fixed workload: parameters are checked after warmup safety clamps, the
  rendered RGB/alpha are compared across backends, and parameters are checked
  again after measurement.
- Vulkan L1+SSIM uses two shared-memory 16x16 tile kernels with a five-pixel
  halo, fusing the horizontal and vertical convolutions. Only three derivative
  planes are retained between forward and backward. Non-reporting steps skip
  the loss map and scalar reduction; every gradient pixel is overwritten, so
  no full-image output clear is needed. Masked/valid-crop math is unchanged.
  The superseded four-pass shader and its intermediate planes have been removed.
- GPU-driven, non-wrapping 3DGS instance emission uses 32 cooperating lanes per
  visible Gaussian. The lanes share each row's original prefix range and write
  distinct entries in the same order, without atomic allocation. Other
  primitives/wrapped views retain the general emitter.
  The dispatch respects the device's X workgroup-count limit and grid-strides
  over larger visible sets. `SPLAT_DRENDER_EMIT_MAX_GROUPS` can reduce this limit
  for coverage testing.
- The RGB and geometry subgroup backward shaders keep
  lane-private Gaussian inputs in registers, removing shared-memory
  stores/loads and a workgroup barrier.
- These optimizations add no tensor-core, ray-tracing, cooperative-matrix,
  FP16-arithmetic, or fixed subgroup-size requirement to the portable path.
  Cooperative emission uses ordinary thread indices rather than subgroup
  intrinsics; the SSIM tiles use 256 threads and less than 18 KiB of shared
  memory per workgroup. Optional wave32 blend shaders are created and
  selected only with compute-stage basic/arithmetic/shuffle subgroup support.
  Other subgroup sizes use wave32 only when the optional size-control feature,
  compute-stage range, and workgroup subgroup-count limit permit it. Otherwise,
  or when subgroup operations are missing, they use the portable blend shaders;
  missing float atomic add uses integer CAS accumulation. RGB native-atomic
  and CAS variants include the same register-based shader body. Size control
  reuses that shader without additional entry points or per-pixel buffers.
  `SPLAT_DRENDER_DISABLE_SUBGROUP_SIZE_CONTROL=1` disables this optional path.
  Set both `SPLAT_DRENDER_DISABLE_ATOMIC_BACKWARD=1` and
  `SPLAT_DRENDER_DISABLE_SUBGROUP_BACKWARD=1` to exercise that fallback on a
  capable device. This checks the fallback implementation, but does not
  substitute for testing memory limits, drivers, and throughput on other GPUs.
- Round-trip projection refines its float32 quotient with a fused residual.
  This avoids amplifying a vendor's division rounding error into a normalized
  geometry gradient near zero reprojection error, without float64 support.
  Cross-vendor query-Jacobian tests hold upstream gradients fixed; loss tests
  hold rendered inputs fixed, and full model gradients are also compared.
- The tensor buffer pool retains freed buffers up to heap/32, clamped to
  64 MiB--1 GiB. Small-memory devices no longer inherit a 256 MiB retention
  floor; live model, raster scratch, and bounded image-cache memory remain
  separate from this reusable-buffer budget.
- Photara Tensor compute uses four reusable submission slots, each with its own
  command encoder, fence, and CPU upload staging. A new batch waits only when
  it reuses its slot; downloads and explicit synchronization retire all slots.
  Staging exhaustion rotates slots instead of draining the queue. Cached buffers
  are trimmed only after submissions that may reference them have retired.
  `PHOTARA_TENSOR_VULKAN_COMPUTE_SLOTS=1` selects serial scheduling for A/B checks.
  Timestamp op profiling uses one slot because query indices are shared;
  `PHOTARA_TENSOR_VULKAN_PROFILE_BATCHES=1` reports fence waits without changing
  normal scheduling.
- Use `SPLAT_DRENDER_PROFILE_BACKWARD=1` to collect Vulkan timestamp-query
  averages for the backward gradient fill, blend backward, and projection
  backward kernels; `SPLAT_DRENDER_PROFILE_BACKWARD_INTERVAL` selects the
  aggregation window (default 100 iterations). Profiling is disabled by
  default because timestamp queries add measurable overhead.
- `SPLAT_DRENDER_PROFILE_LOSS=1` splits the GPU loss into convolution and
  reduction intervals. The fused implementation combines horizontal/vertical
  work into one interval per forward/backward kernel. Timestamp diagnostics
  explicitly wait for completion and are not sustained-throughput baselines.
- Use `SPLAT_DRENDER_PROFILE_FORWARD=1` (with
  `SPLAT_DRENDER_PROFILE_FORWARD_INTERVAL`, default 100 frames) for the matching
  forward split: the count pass (preprocess, the per-Gaussian scans and the
  instance tally), the tile sort, and the blend.
- Compare the Vulkan host-side stage totals with `SPLAT_VULKAN_PROFILE_STAGES=1`
  and the `--splat-profile-cuda` per-stage timeline. A stage whose host time
  exceeds its GPU time is a host-side recording cost, not a kernel.
- Use `PHOTARA_TENSOR_VULKAN_PROFILE_OPS=1` for the compute the Photara Tensor queue
  carries (parameter Adam, the training-image unpack, densification statistics):
  every recorded dispatch gets a timestamp pair, accumulated per shader and per
  element-count bucket and printed every
  `PHOTARA_TENSOR_VULKAN_PROFILE_OPS_INTERVAL` flushes plus once at shutdown. Those
  dispatches are submitted inside a later stage's host wait, so read their
  totals per flush window / per iteration rather than adding them to the
  `SPLAT_VULKAN_PROFILE_STAGES` numbers.
- Treat GPU model, driver/toolkit, build type, image resolution, Gaussian
  count, strategy, and iteration schedule as part of every benchmark.

Dataset-specific Nsight captures and A/B tables belong under `artifacts/`.
Architecture documentation records the stable conclusions: sample-depth cost
and occupancy vary with scene coverage and reduction strategy, and scheduling
changes must be validated for geometry
quality rather than timing alone.

## 13. Validation

`photara.splat.rasterizer` covers renderer forward/backward behavior, fused
loss gradients, masks, model serialization, topology operations, and training
data paths. Additional smoke tests validate imported datasets, short training
runs, mesh extraction, and finite exported model values.

`photara.splat.vulkan_geometry` (`photara_splat_test --vulkan-geometry-only`)
checks depth-normal finite differences, CUDA/Vulkan filter and full MV gradient
parity, grouped-query tails and invalid points, reused normal-field render/
gradient parity and changed-camera rejection, masked planar NCC, deferred
statistics, and synthetic training through
densification, resolution changes, and TSDF extraction. These are numerical and
integration gates; real-scene mesh quality still needs dataset evaluation.

Quality acceptance must include held-out rendering, mask support, thin
structures, connected components, topology diagnostics, and visual inspection;
iteration speed and triangle count are insufficient.

## 14. Current delivery and remaining work

Delivered:

- sparse SfM and imported-dataset initialization;
- CUDA forward/backward and Photara Tensor Adam;
- Densify Photara, ADC+, and EMC;
- external masks and source-alpha fallback;
- PPISP and bilateral-grid correction;
- geometry losses, learned normal field, and 3D filtering;
- TSDF and PAM mesh extraction;
- PLY/SOG/SPZ/GLB model I/O;
- editor preview and project archive integration.

Remaining quality work includes automatic subject-mask bootstrap, stronger
thin-structure preservation, broader end-to-end dataset gates, topology
quality thresholds, and resumable warmup/mask/final-training stages.

## 15. License boundaries

- Photara is developed by Bingyang Hu. See [LICENSE](../LICENSE) and
  [NOTICE](../NOTICE) for this branch's license and attribution documents.
- Splat training links Photara Tensor and the enabled compute backends. See
  [tensor source and release history](../THIRD_PARTY_NOTICES.md#tensor-source-and-release-history)
  for the history of the tensor sources and the retained Vulkan backend.
- Delight/Intrinsic model weights are not distributed here and have a
  separate academic/non-commercial boundary; see
  [LICENSE-Intrinsic.md](LICENSE-Intrinsic.md).
- CUDA, ONNX Runtime, CGAL, FreeImage, cxxopts, and
  `photara_drender` retain their respective upstream licenses.
- The full inventory is [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- Before commercial distribution, review every enabled optional dependency and
  every externally supplied model weight.
