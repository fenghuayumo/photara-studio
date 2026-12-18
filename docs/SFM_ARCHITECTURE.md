# Photara SfM architecture

This document describes the current `Photara::SfM` implementation in
`photara/include/sfm` and `photara/src/sfm`: the frontend, mapping modes,
bundle adjustment, camera models, exports, checkpoints, and quality gates.
See [MVS architecture](MVS_ARCHITECTURE.md),
[Splat C++ backend](SPLAT_CPP.md), and [Pipeline overview](PIPELINE.md) for
downstream stages.
Key experiment findings and priorities for further improvement are recorded
in [SfM improvement notes](SFM_VALIDATION.md).

## 1. Scope

- Input is an image directory or video frames.
- Output is a set of registered camera poses, sparse landmarks, and
  observations.
- The default build does not require OpenCV. Image I/O uses FreeImage,
  libjpeg, and libpng; geometry uses Eigen.
- The default frontend is `siftgpu × gpu_mutual_ratio`. ONNX-backed
  LightGlue, SuperPoint, DISK, and ALIKED are optional alternatives.
- SfM produces geometry and track colors. It does not produce dense depth.
  The CLI can optionally generate foreground masks with SAM 3 before it calls
  the SfM library.

## 2. Data model

### Performance diagnostics

SfM stage completion logs include inclusive wall time (`elapsed_s`) and a
`backend` field where the execution path is known. CPU-only retrieval,
geometry verification, rotation estimation, track processing and triangulation
are labelled `cpu`. Extraction and match/verify containers are labelled `mixed`:
they can include decoding, cache I/O, GPU work, and CPU preparation/verification.
The fused pair pipeline performs feature extraction inside the matching stage;
its initial extraction container only prepares or restores the image scene.
Feature-selection logs record requested and normalized extractor/matcher names,
including automatic CUDA-to-Vulkan normalization. ONNX provider details remain
in the inference runtime logs; a requested device is not proof of GPU execution.

`sfm.bundle_solve` and `sfm.positioning_solve` report each CPU/CUDA/Vulkan attempt
separately, including failed GPU attempts followed by CPU recovery. Their wall
times include host preparation and transfers inside the solver call; they are
not GPU kernel utilization measurements. Backend-selection records explain
thresholds, pose-lock restrictions, unsupported positioning attempts, and GPU
availability. Runtime failure messages retain the exception or rejection reason.

Summarize one run's log (use file log level `debug` or `trace` to retain
triangulation/filter timing and CUDA matcher transfer measurements):

```powershell
python scripts/summarize_sfm_profile.py path/to/run.log
python scripts/summarize_sfm_profile.py path/to/run.log --json
```

The report aggregates repeated stage calls by backend, lists cache hits and
fallback reasons, and includes existing CUDA matcher upload/compute/download
event measurements when present. Pipelined geometry work is a sum across CPU
workers and may exceed elapsed time. Parent/child stages and pipelined work
overlap: do not sum report rows to estimate total runtime, CPU/GPU shares, or
speedup. Cached stages represent restoration cost, not fresh computation.

`sfm::Scene` is the single reconstruction-state container:

```text
Scene
  cameras[]      intrinsics, distortion, camera model, focal prior
  images[]       path, features, camera identity, pose, registered flag
  pairs[]        verified matches, relative pose, E/F/H, pair weights
  tracks[]       3D position, observations, color, inlier count
  image_tracks[] image_id -> observed tracks
  resection_progress / registration_generation / thread_count
```

The projection convention is `P = K R [I | -C]`, where `R` maps world to
camera and `C` is the camera center in world coordinates. `Pose3D` provides
world-to-camera and camera-to-world transforms, composition, and inversion.
Equirectangular residuals and Jacobians are evaluated in a local tangent plane.

## 3. Frontend

Entry point: `sfm::run_frontend` in `src/sfm/frontend.cpp`, logged as stage
`sfm.frontend`.

```text
1. Fingerprint source images and masks
2. Extract features
3. Propose pairs: sequential window + BoW retrieval
4. Match descriptors
5. Verify geometry with E/F/H RANSAC
6. Compute pair weights, refresh relative poses, and build tracks
```

### 3.1 Feature extraction

| Backend | Description |
|---|---|
| `siftgpu` (default) | Native CUDA SIFT; `--sift-contrast` controls the peak threshold |
| `vulkan_sift` | Vulkan implementation of the same SIFT pipeline; automatic fallback when CUDA is unavailable |
| `sift` | Native CPU SIFT/RootSIFT (same pipeline as CUDA / Vulkan) |
| `superpoint`, `disk`, `aliked` | ONNX extractors configured by `--extractor-model` |

`--max-features` defaults to 27,000. Descriptors are compressed to `uint8` by
default. The CUDA extractor uses a thread-affine coordinator; other extractors
are cloned per worker when required.

CUDA uses shared-memory Gaussian filtering and rolling/reused pyramid and
gradient buffers to reduce device memory. Vulkan also uses rolling pyramid
buffers and a descriptor reconstruction pass, with one reusable GPU workspace
shared by extractor clones. Matching releases that workspace, shares its
descriptor cache across clones and uses the frontend batch coordinator.
Bounded idle buffer pools prevent extraction allocations persisting into BA.
Keypoint compaction and scheduling
differ from Vulkan, and cross-backend floating-point results need not be
bit-identical. Earlier extraction timings predate the native CUDA replacement
and do not establish which current backend is faster. See
[Feature backends](FEATURES_BACKENDS.md#current-sift-implementation-and-parity)
for current parity requirements, optimizations and benchmark commands.

#### SfM valid-region masks

`--masks <directory>` and `FrontEndOptions::mask_dir` provide optional
per-image masks. `--masks auto` uses a sibling `masks/` directory when it
exists; `--masks -` disables discovery.

Masks are matched by exact image filename first, then by image stem with
`.png`, `.jpg`, or `.jpeg` in lowercase or uppercase form. Zero is invalid;
every non-zero value is valid. Keypoint centers are mapped proportionally when
mask and source resolutions differ.

Extraction still runs on the source image. Photara then removes invalid
keypoints and their descriptor rows before grid selection, descriptor
compression, BoW retrieval, matching, geometric verification, and track
construction. Weak-view SiftGPU augmentation applies the same filter.

Every composable extractor/matcher combination consumes the filtered
`FeatureSet`, including the default `siftgpu × gpu_mutual_ratio` path. The
fused `lightglue_end2end` pipeline does not yet filter its final pair-wise
detections and matches and must not be used for masked alignment.

SfM requires separate mask files and does not fall back to source-image alpha.
Missing masks produce a warning and those images are processed without a mask.
Mask paths and contents are included in the feature checkpoint fingerprint.
Prefer lossless binary PNG masks because the non-zero rule can retain JPEG
compression noise or small soft-matte values.

See [Feature backends](FEATURES_BACKENDS.md#sfm-valid-region-masks) for the
support matrix.

#### Optional SAM 3 mask generation

When Photara is built with `PHOTARA_ENABLE_SAM=ON`, a non-empty
`--sam-text` runs in-process SAM 3 before SfM and writes one
source-resolution `<image-stem>.png` keep-mask per image. The generated mask
directory becomes `--masks` for SfM and downstream stages. The default output
is the sibling `masks/` directory; an explicit `--masks` path overrides it.

`--sam-neg-text` removes named distractors, `--sam-keep-prompted=false`
interprets the main prompt as the content to remove, `--sam-video` enables
ordered-frame tracking, and `--sam-max-size=0` uses the checkpoint's native
inference resolution (the default). Existing masks are reused unless
`--sam-refresh` is set.

SAM support is compiled from `third_party/sam3` with ggml. Builds always have
the CPU backend, add CUDA when the CUDA toolkit is available, and add Vulkan
when a Vulkan SDK with `glslc` is available. `--sam-backend` accepts `auto`,
`cpu`, `cuda`, `vulkan`, or `metal`; `auto` prefers CUDA, then Vulkan/Metal,
and finally CPU. An explicitly requested unavailable backend is an error and
never silently falls back.
Model weights are not bundled. `--sam-model` selects a local GGML checkpoint;
otherwise Photara searches its user cache and `PHOTARA_SAM_MODEL`. The editor
requires explicit acceptance of Meta's SAM 3 license before downloading the
model.

### 3.2 Pair proposal

- The sequential window proposes `(i, i+k)` pairs. The CLI default is 3.
- For at least 50 images, hierarchical BoW retrieval can augment the
  sequential window. Defaults are `top_k=50`,
  `max_descriptors_per_image=2000`, `sample_grid=3`,
  `stop_word_ratio=0.5`, and `max_posting_images=64`.
- A learned vocabulary can be persisted as `<cache-dir>/vocabulary.bin`.
  The training planner selects the prefix or systematic sample indices
  before converting byte descriptors to float. The default 200,000-row
  training cap also bounds the expanded descriptor buffer.
  K-means stops when assignments reproduce the last repaired partition.
  Small nodes limit worker fan-out. The inverted index uses document
  frequencies as posting lengths and scatters in image order, keeping
  the previous sorted accumulation order and all-stop-word fallback.
- Both GPU matchers accept 128-dimensional float and byte descriptors in
  the same batch. The Vulkan matcher quantizes float inputs on cache misses
  using the same scale of 512 and byte saturation as CUDA. The original
  float descriptors stay available to the caller.
- The CUDA matcher zero-pads uploaded descriptors to whole 32-row tiles.
  Tensor Core kernels read aligned 16-byte slices and independent warps
  reduce rows and columns. The Vulkan tiled matcher also uses aligned
  16-byte loads and independent row/column reductions. Its 32-lane integer
  dot-product variant broadcasts query words within each subgroup. It requires
  a 512-thread workgroup in X and compute subgroup arithmetic and shuffle.
  Vulkan uses the actual subgroup ID to assign query blocks. A workgroup
  with fewer than 32 active lanes in any subgroup computes its row and
  column reductions directly without shuffles.
  Both paths skip absent query blocks and preserve first-index tie handling.
  The Vulkan ratio test looks up the same float-rounded angular distances
  that CUDA computes with double-precision `acos`.
- In small graphs with underconnected views, isolated cameras retain
  exhaustive rescue. When retrieval is enabled and the scene exceeds
  the per-image rescue budget, weak cameras with enough verified edges
  and newly detected features retry primary pairs, temporal neighbors
  and two-hop neighbors. A weak camera without new features keeps the
  full search. Larger graphs use the bounded retrieval path.
- Byte-identical pairs are marked as zero-baseline and use an identity
  constraint instead of ordinary two-view pose estimation.

### 3.3 Matching and geometry verification

| Matcher | Description |
|---|---|
| `gpu_mutual_ratio` (default; alias `siftgpu`) | CUDA mutual ratio matching; default ratio 0.8 |
| `mutual_ratio` | CPU/AVX2 mutual ratio matching |
| `lightglue` | ONNX descriptor matching |
| `hybrid_lightglue` | SiftGPU first, followed by selective LightGlue rescue |
| `--pipeline lightglue_end2end` | Fused pair-wise detection and matching |

`verify_pair_geometry` estimates essential, fundamental, and homography
models and records relative pose, `E/F/H`, mean ray angle, homography ratio,
and planar degeneracy. Planar or low-parallax pairs are down-weighted instead
of deleted so they may still bridge the view graph.

Weak-view augmentation is enabled by default for `gpu_mutual_ratio`. Images
with insufficient verified degree or fewer than three non-planar neighbors are
re-extracted with a larger feature budget and selectively rematched.
Structural pair expansion remains experimental and disabled by default.

### 3.4 Pair weights and tracks

`sfm::compute_pair_weights` combines the inlier count with spatial proximity,
geometry quality, endpoint connectivity, triplet support, and cycle
consistency. `build_tracks` merges observations above `min_pair_weight`.
`filter_tracks` applies reprojection, triangulation-angle, and depth-ratio
gates. `colour_triangulated_tracks` samples source images for Splat and MVS.

### 3.5 Camera models and intrinsics

| `--camera-model` | Model | Notes |
|---|---|---|
| `auto` (default) | `automatic` | Resolved for the scene |
| `pinhole` | `pinhole` | fx, fy, cx, cy + k1, k2, p1, p2 |
| `fisheye` / `opencv_fisheye` | `opencv_fisheye` | k1..k4 angular coefficients |
| `equirectangular` and aliases | `equirectangular` | fixed panorama intrinsics |

When `--focal` is zero, the initial focal is `1.2 * max(W,H)`, or
`0.5 * max(W,H)` for fisheye, followed by view-graph consensus and BA.
`--trust-focal` locks externally calibrated intrinsics. EXIF metadata can
provide focal and physical-camera grouping priors.

## 4. Mapping modes

Entry point: `sfm::reconstruct` in `src/sfm/reconstruct.cpp`.

CLI, Studio, and default Python/C++ frontend configurations use automatic camera
selection, a sequential window of 3, and retrieval augmentation. Explicit
`neighbor_window=0` / `--window 0` selects automatic pair selection; CLI retrieval
augmentation can be disabled with `--retrieval-augmentation=false`.
`ReconstructionConfig.global_rotation` and `global_positioning` apply to both
Global and Hierarchical, including single-cluster fast paths and cluster retries.
Direct `run_hierarchical_mapping` callers configure these in `HierarchicalConfig`.

### 4.1 `global` (default)

```text
rotation averaging: MST -> LAD/ADMM L1 -> robust IRLS
  -> reject inconsistent rotations and rebuild tracks
  -> global positioning with fixed rotations
  -> repair position outliers, triangulate, and filter tracks
  -> BA: structure/translation, then rotation/focal, then distortion
  -> optional orbit regularization for strict turntable sequences
  -> incremental resection fallback for unregistered views
  -> enforce zero-baseline pose groups and retriangulate
```

### 4.2 `hierarchical`

The scene is split by weighted covisibility. A single cluster uses the Global
fast path; the default capacity is 2048 views. Multiple clusters use Star
initialization and PnP registration, followed by Sim(3) RANSAC, Umeyama
refinement and protected track merging.
Before extracting multiple clusters, physical camera identities and measured
focal lengths partition the parent calibration groups. Local refinements then
merge into those groups instead of collapsing distinct lenses into one camera.

A failed local initialization, or coverage below 98%, triggers a cluster-local
Global retry with the original intrinsics. A supported candidate replaces a
failed seed or a valid seed with fewer registered views. Retry candidates pass
the final observation-support audit and retain the caller's rotation and
positioning options. Logs identify both attempts and accepted results.
After merged BA and densification, a bounded polish reconciles the newly added
observations before the final audit. Its budget uses
`resection.final_ba_additional_iterations` (60 by default; zero disables it).
The polish restores its input poses, calibration, tracks and track index if BA
fails or introduces a new rotation conflict supported by two distinct strong,
nonplanar, cycle-consistent neighbors. Existing conflicts remain eligible for
the independent pose recovery below; a smaller pixel cost alone does not justify
introducing a new verified graph conflict.

After a multi-cluster merge, independent global rotation averaging screens
camera poses against a dominant common rotation gauge. A rotation discrepancy
only nominates a candidate: replacement poses require PnP against stable-only
depths, held-out pixel validation and verified baseline checks. Validated
repairs can anchor the next recovery pass; rejected candidates retain their
geometry. The audit copies only weighted edges, not feature-match arrays.
After all registration and weak-branch recovery, multi-cluster results also
exclude poses still contradicted by a dominant weight of strong, verified
neighbors. Their observations leave the inlier prefix before summary/export.
The CLI and Python `run_sfm_mapping` share `reconstruct_from_frontend`, including
camera metadata, mapping options, recovery and final support/rotation audits.

All modes finish with a `ReconstructionSummary`, observability analysis, and
`prune_unsupported_registrations`.

The complete reconstruction also screens position support using strong,
nonplanar pairs with measured bearing parallax, without optimized depths.
Views outside the largest bridge-free block are marked `unverified`; this
conservative screen preserves geometry and registration. Summary counts, CLI
warnings and diagnostic CSV expose the status. ASFM v4 stores it; files with
unverified registered poses require a v4 reader. Graph support and `valid`
describe available evidence and usability, not guaranteed position accuracy.

Reprojection summaries, support audits and recovery validation use the camera
model's checked residual. Equirectangular cameras include the rear hemisphere
with a seam- and pole-safe tangent residual in pixels. An oriented-ray check
rejects antipodal observations, whose tangent residual alone can be zero.

Stable-depth resection retains independent fit/held-out samples, checked pixel
support, 3D conditioning and verified pair rotation/direction gates. For an
unregistered image whose held-out inliers occupy fewer than three frame-aligned
cells, localized support can be considered only with two distinct frozen pair
rotation witnesses within 2 degrees and a direction certificate. The held-out
patch must span at least 5% of both image dimensions, have normalized pixel
covariance eigenvalue ratio at least 0.01, and occupy three patch-relative cells.
These extra checks reuse the existing PnP result and correspondences. Registered
poses retain the original frame-cell gate.

After geometry refinement, a registered view with fewer than 200 inlier
observations can be nominated if two distinct anchors with at least 200
observations predict orientations agreeing within 2 degrees. Each vote needs
an active nonplanar edge with at least 100 matches. An eligible edge within
3 degrees of the current pose or a zero-baseline tie vetoes the nomination.
At most eight nominees enter independent resection. Acceptance requires
held-out improvement and preservation of other poses and reliable views.
The broader weak-camera refinement remains opt-in.

The automatic post-refinement pass applies to nearly complete maps. Zero
`missing_view_retry_max_neighbors` disables it. Budgets up to 16 allow at
most eight missing views. With a larger neighbor budget the limit grows to
one missing view per 64 inputs, clamped to [8, 32]. The initial recovery
before refinement still uses its original 16-view search.

The strict pass first tries the usual visual and temporal anchors. With
an extended budget (24 by default, capped at 32), a failed target can use
two more neighborhoods.

1. Rank overlap by distinct target features linked through a shared anchor.
   At least three distinct features are needed for priority. Pairs whose
   relative pose failed recalibration may propose neighbors with 15 or more
   matches. Recompute matches and geometry locally before solving.
2. For a gap bracketed by two distinct registered camera centers at the
   start of the round, retain up to eight leading candidates and fill the
   budget with cameras near the midpoint. Skip equivalent neighborhoods.
   The midpoint is used only for retrieval. No camera pose is interpolated.

Uncached two-view checks run in parallel and results enter the graph in
anchor order. With at least 16 seed inliers the strict extended pass uses a
3 px guided search radius. The narrower-budget strict pass uses 4 px and
weak seeds use 8 px. Acceptance still requires a 2 px residual threshold,
at least half-consensus in both fit and validation, 12 held-out inliers,
30 total inliers, and the depth, direction and coverage checks.

When new anchors become available and at most eight targets remain, the
extended pass can reuse the extracted features with the higher rescue
match ratio once. Low-contrast detection remains a fallback for small
residual gaps. The final registration and observability audits still run.

Weak-branch propagation reuses successful and failed triangulations when their
canonical observation topology, participating registered poses and registration
flags are unchanged. New anchors invalidate incident cached failures too.
Frozen-boundary local BA packs points observed by free views; its surrounding
triangulation therefore selects only tracks incident to free or recovered
images. It retains all observations of those tracks, including distant frozen
anchors. The development-only full-rebuild path remains available as a numerical
comparison through `WeakBranchRecoveryOptions::reuse_verified_geometry=false`.

## 5. Bundle adjustment

`Photara::BA` provides Levenberg-Marquardt optimization with analytic
Jacobians, Huber IRLS, Schur elimination, matrix-free Schur products,
block-preconditioned PCG, gauge fixing, and independent intrinsic groups.

`CudaOptimizer` and `VulkanOptimizer` keep linearization, Schur assembly,
preconditioning, PCG, state updates, and cost evaluation on the GPU. The
Vulkan matrix-free Schur product uses observation-parallel point accumulation
and workgroup-parallel camera/intrinsic reduction to avoid global atomic
contention. `sfm::run_bundle_adjustment` builds full and local problems,
freezes poorly observable intrinsic groups, and falls back to CPU if the
requested GPU backend cannot solve the problem.

`--ba-backend automatic|cpu|cuda|vulkan` selects the process-level preference;
automatic uses CUDA when a device is present, otherwise Vulkan, then CPU.
Global positioning has the matching `--positioning-backend automatic|cpu|cuda|vulkan`
selector. CUDA and
Vulkan share the bearing-Schur formulation, robust IRLS passes, gauge
constraints, and stopping rules so backend comparisons preserve the mapping
semantics.

Backend boundaries are implemented in shared C++:
`src/sfm/solver_dispatch.cpp` owns selection, size/parameterization gates, and
CPU fallback. `bundle.cpp` packs the scene; `global_positioning.cpp` retains
shared problem assembly, gauge handling, and IRLS scheduling. Neither directly
constructs a concrete CUDA/Vulkan optimizer.

`ba/bearing_problem.hpp` defines backend-neutral bearing data.
`ba/solver_backend.hpp` exposes the common solver operations and persistent
bearing interface. `src/ba/solver_backend_cuda.cpp` and
`solver_backend_vulkan.cpp` adapt their respective implementations. Disabled
backends report unavailable through `solver_backend.cpp`; explicit GPU requests
retain CPU fallback without switching to another GPU backend.

`photara_sfm_backend_dispatch_test` checks BA cost reduction, selection gates,
and failure fallback; available GPU backends also exercise the persistent
bearing adapter. Unavailable GPU numeric checks are reported as skipped.
`photara/tests/sfm_backend_layering_test.py` guards the source boundaries.

Camera warm-start selection remains internal to CLI and Studio. The default
large-scene policy starts at 512 registered cameras. For 128–511 cameras,
the default random point-only solve can first try a translation initializer
if there are at least four pairs and four selected tracks per camera on
average. A custom size threshold or disabling warm starts bypasses this trial.
Research comparisons use the positioning benchmark and low-level library fields.
Before accepting the warm-start bearing refinement, compare its geometry to the
camera initializer using unweighted original relative-translation directions,
including the worst per-camera mean angle. Independently sample up to four tracks
per registered camera (minimum sample target 256, cap 4096 tracks)
excluded from positioning (up to 32 observations each), fit two separated rays
and evaluate observations excluded from each two-ray fit. Alternate pairs also
validate the two anchors, so endpoint cameras retain independent scores. No optimized point coordinates,
IRLS weights or external reference enter this screen. Behind-camera and missing
predictions remain in the score. Reject nonfinite/collapsed centers, changed
whole-scene validation coverage, a whole-scene positive-depth drop greater than
2%, or held-out angular P90 degradation greater than the larger of half a degree
and 25% of the initializer's error. With at least 16 eligible held-out tracks,
two-view translation disagreement alone need not veto an independently supported
refinement. Without sufficient held-out tracks, retain the conservative
relative-direction screen.

Per-camera depth/angle regressions and direction changes without local coverage
are logged separately. They do not force an entire scene into a fresh CPU solve
before triangulation, BA and final position auditing. Full Alameda regression
showed that such a local veto both increased runtime and degraded final poses.
These intermediate risk logs do not become a position-accuracy certificate or
replace the independently computed final persisted observability audit. Missing
evidence does not establish small-scene eligibility. The mid-size trial also
requires at least four usable translation constraints, two held-out tracks
and four held-out observations per camera on average, 98% positive depth,
a held-out angular P90 of at most 1 degree and a translation disagreement
P90 of at most 6 degrees. On rejection the original solver starts with the
original random seed, poses, points and inlier counts. The large-scene path
can retain a validated camera-only initializer on a rejected refinement.
Cache fingerprints invalidate results from older screening and resection policies.

Low-degree cameras can be nominated for independent resection when two
discarded edges from distinct registered anchors agree within 5 degrees on
an orientation at least 150 degrees from the current pose. Both edges must
have at least 100 matches and exceed the strongest active non-planar support.
The alternative rotation only nominates a camera. Fresh resection and
held-out geometry checks determine whether to accept a replacement.

Stable-only resection additionally compares a proposed rotation to active pair
rotations from distinct frozen anchors (at least 30 matches and positive finite
weight). With two witnesses, reject a weighted mean disagreement increase above
the larger of 0.5 degrees and 25% of the inherited disagreement. This guards
against repetitive-structure pixel consensuses introducing new rotation errors,
while permitting correction of an already inaccurate inherited rotation. Existing
held-out pixel, spatial coverage, noncollinearity and baseline checks still apply.
Repeated promotion of recovered anchors remains a development-only experiment;
it is not enabled in the default global reconstruction.

CPU positioning reports IRLS convergence, iteration limit, time limit, stall
or failure separately from solution usability. Evaluation iteration zero is
excluded from accepted updates. A pass without an accepted update cannot
change robust weights unless Ceres genuinely converged. Subsequent CPU slices
reserve measured preprocessing and an attempted step, within the shared budget;
time-limited passes cannot report IRLS convergence from stable weights alone.
An unchanged timed-out pass retries with a larger slice only if the measured
step fits the remaining shared budget; its robust weights remain unchanged.
Ceres checks deadlines between steps, so actual wall time can exceed a slice.
Rotation averaging scopes OpenMP to one thread for its small sparse CG products
and restores the caller's thread setting before positioning and BA.

## 6. Outputs

Studio's photo-alignment compute preference selects both positioning and BA.
Advanced CLI and Python/C++ callers can still choose their backends separately.
Studio displays position-risk counts and per-camera status from native scenes
and diagnostic CSV, with warning markers on flagged image thumbnails. Imported
or older scenes without audit metadata remain explicitly unaudited.

New Studio projects reuse compatible alignment caches by default; saved projects
retain their choice. Turning reuse off sends `--cache-dir -` and recomputes
alignment stages, while working cameras remain available for training/preview.
CLI and library caching requires an explicit directory. Image fingerprints,
parameters, and implementation versions invalidate affected cached stages;
final recovery and position audits still run on reconstruction-cache hits.

| API / CLI | Output |
|---|---|
| `save_asfm` / `.asfm` | Native scene with cameras, poses, keypoints, and tracks |
| `project::Archive` / `.ascan` | Project container with SfM and optional Gaussians/mesh |
| `export_openmvs_interface` / `.mvs` | OpenMVS cameras and colored landmarks |
| `save_sparse_ply` | Sparse XYZRGB PLY |
| `save_colmap_text` | COLMAP text model |
| `save_nerfstudio_transforms` | Nerfstudio/Blender `transforms.json` |

## 7. Checkpoints and diagnostics

- `CheckpointStore` supports `features`, `matches`, `geometry`, `tracks`, and
  `reconstruction` stages.
- Schema 9 keypoints, matches and observations use bulk array I/O.
  Compile-time layout checks guard the existing field order and sizes.
- Keys include build identity, frontend parameters, source images, masks, and
  the selected positioning/BA backend, so A/B runs do not reuse each other's
  reconstruction checkpoint.
- `--cache-dir` enables reuse; a tracks hit skips the entire frontend.
- `--working-sfm` writes editor sidecars: `*.live` and periodic
  `*.preview.asfm` snapshots.
- `*_sfm_diagnostics.csv` reports intrinsics, camera centers, quaternions,
  observations, reprojection statistics, pose deltas, reliability, pair
  weights, ray angles, and camera models.

## 8. Common options

| Option | Default | Description |
|---|---|---|
| `--mode` | `global` | `global` or `hierarchical` |
| `--window` | 3 | Sequential pair window |
| `--max-features` | 27,000 | Limit after 3×3 grid selection |
| `--extractor` × `--matcher` | `siftgpu` × `gpu_mutual_ratio` | Default frontend |
| `--masks` | `auto` | Sibling `masks/`; `-` disables discovery |
| `--match-ratio` | 0.8 | Descriptor ratio test |
| `--camera-model` | `auto` | See section 3.5 |
| `--focal` | 0 | Automatic initial focal |
| `--trust-focal` | false | Lock supplied intrinsics |
| `--positioning-backend` | `automatic` | May be forced to `cpu`, `cuda`, or `vulkan` |
| `--ba-backend` | `automatic` | May be forced to `cpu`, `cuda`, or `vulkan` |
| `--cache-dir` | empty | Enable checkpoints |

## 9. Tests

SfM CTests cover two-view geometry, equirectangular residuals, PnP registration and
global mapping, vocabulary retrieval, checkpoint equivalence, submap recovery,
hierarchical Sim(3) merge, OpenMVS export, and project I/O. `photara.features`
also covers feature storage, CPU/CUDA matcher consistency, and mask filtering.

## 10. Known limitations

- Degenerate self-calibration can produce a low reprojection error but an
  incorrect trajectory. Inspect `*_sfm_diagnostics.csv` and
  `alignment_reliable` on real datasets.
- Structural pair expansion remains experimental.
- The SfM library does not generate dense depth or masks; optional SAM mask
  generation is CLI/editor preprocessing.
- `lightglue_end2end` is not yet mask-aware for final pair-wise matches.
