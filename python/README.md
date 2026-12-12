# Photara Python API

The Python API calls the same C++ libraries as the desktop application and CLI.
It does not start `photara.exe` or translate Python options into CLI arguments.

This page is a quick start. See the [Python API reference](../docs/api/python.md)
for every bound function, method, result handle, callback and failure contract;
the [type reference](../docs/api/types.md) lists all bound fields, defaults and
enumerations. Native integrations are covered by the
[corresponding C++ guide](../docs/api/cpp.md).

## Install a Windows wheel

For a `cp312-cp312-win_amd64` wheel, use 64-bit CPython 3.12. In PowerShell,
run these commands from a folder containing one matching wheel.

```powershell
py -3.12 -m venv .venv
$wheel = Get-Item .\photara-*-cp312-cp312-win_amd64.whl
.\.venv\Scripts\python.exe -m pip install --no-index $wheel.FullName
.\.venv\Scripts\python.exe -I -c "import photara as p; print(p.__version__, p.__file__)"
```

Check that the printed path is inside the virtual environment. Use its Python
interpreter for the [SfM examples](#sfm). The wheel needs no `PYTHONPATH` or
`PHOTARA_NATIVE_DIR`. The host supplies GPU drivers and the Vulkan loader.
See [wheel packaging](../docs/api/python.md#local-windows-x64-wheel) to build your own.

## Build from source

Build the native nanobind module with Visual Studio:

```powershell
python -m pip install nanobind
cmake -S . -B build -DPHOTARA_BUILD_PYTHON=ON
cmake --build build --config Release --target photara/photara_python
$env:PYTHONPATH = "$PWD\python"
```

With a single-configuration generator such as Ninja, the target name is
`photara_python`.

The import name is `photara`. The package searches common local build
directories for the compiled extension. For a custom build:

```powershell
$env:PHOTARA_NATIVE_DIR = "D:\path\to\build\photara\Release"
```

## SfM

For a quick alignment check, select up to 24 overlapping photos. This example
assumes adjacent filenames correspond to nearby viewpoints. Use
`aes.run_sfm_directory("images", options)` to process the entire directory.

```python
import photara as aes

images = aes.discover_images("images")[:24]
options = aes.SfmOptions()
# For a known OpenCV fisheye camera, uncomment the next line.
# options.frontend.camera_model = aes.CameraModel.OPENCV_FISHEYE
scene = aes.run_sfm(images, options)
s = scene.summary
print(f"Registered {s.registered_views}/{len(images)}, unverified positions {s.position_unverified_views}")
if not s.valid:
    raise RuntimeError("SfM did not produce a usable reconstruction")
print(f"{s.landmarks} landmarks, RMS {s.rms_reprojection_error_pixels:.3f} px")
scene.save_asfm("scene.asfm")
restored = aes.load_sfm("scene.asfm")
print(restored.summary.registered_views, restored.summary.landmarks)
```

ASFM preserves geometry and position audit flags. Check alignment reliability
on the original scene before saving. The [loaded summary](../docs/api/python.md#minimal-reconstruction)
cannot recover those two counts without the pair graph.

### Custom feature and solver settings

Feature algorithms and compiled recipes can be inspected at runtime:

```python
import photara

print(photara.available_extractors())
print(photara.available_matchers())
print(photara.available_pair_pipelines())
print(photara.available_bundle_backends())
```

SfM options mirror the public C++ configuration, including the frontend,
relative-pose verification, retrieval, mapping, resection, global rotation,
global positioning, and bundle-adjustment controls:

```python
import photara as aes

options = aes.SfmOptions()
options.mode = aes.ReconstructionMode.GLOBAL
options.frontend.camera_model = aes.CameraModel.AUTOMATIC
options.frontend.extractor = "superpoint"
options.frontend.matcher = "lightglue"
options.frontend.extractor_model_path = "models/superpoint.onnx"
options.frontend.lightglue_model_path = "models/superpoint_lightglue.onnx"
options.frontend.relative.max_epipolar_error_px = 3.0
options.global_positioning.backend = aes.PositioningBackend.CUDA

aes.set_bundle_backend(aes.BundleBackend.CUDA)
scene = aes.run_sfm_directory("images", options)
scene.save_asfm("scene.asfm")
scene.save_colmap("sparse/0", image_path_base="images")
```

The frontend and mapping can be reused independently. Global rotation,
positioning, and bundle adjustment are also callable separately for solver
experiments:

```python
scene = aes.run_sfm_frontend(aes.discover_images("images"), options.frontend)
aes.estimate_global_rotations(scene, options.global_rotation)
aes.solve_global_positions(scene, options.global_positioning)
aes.bundle_adjust(scene, aes.BundleOptions())

# Or run the selected mapping mode with all nested mapping options.
scene = aes.run_sfm_frontend(aes.discover_images("images"), options.frontend)
summary = aes.run_sfm_mapping(scene, options)
```

## MVS and 3DGS

MVS and training are independently callable stages. `TrainingOptions` exposes
the public C++ training fields, including backend, optimization, loss,
densification, cache, evaluation, and preview controls:

`build_mvs_scene()` alone does not populate the training initialization cloud.
The example below initializes directly from sparse landmarks. To use dense MVS
initialization instead, select neighbors, estimate depth maps and fuse them.
`load_dataset()` also prepares imported initial points.

```python
import photara as aes

sfm = aes.run_sfm_directory("images", aes.SfmOptions())
mvs = aes.build_mvs_scene(sfm, aes.MvsOptions())
aes.initialize_scene_from_sparse_points(mvs)

training = aes.training_options_for_scene(mvs)
training.backend = aes.TrainingBackend.CUDA
training.densification_strategy = aes.DensificationStrategy.EMC
training.apply_strategy_defaults()
training.iterations = 30_000
gaussians = aes.train_3dgs(
    mvs, training, progress=lambda stats: print(stats.iteration, stats.loss)
)

tsdf = aes.TsdfOptions()
tsdf.fusion.mesh_tsdf_truncation_voxels = 6
mesh = aes.extract_tsdf(gaussians, mvs, training, tsdf)
mesh.save("mesh.ply")
```

Use `compiled_training_backends()` to inspect which training backends were
compiled into the current native module. Selecting an unavailable device raises
an exception from the C++ backend rather than silently launching another
process or changing the requested backend.

For paired Densify Photara experiments, edit
`examples/densify_photara_shape_experiment.json` and run from the repository root:

```powershell
python python/examples/densify_photara_shape_experiment.py --config python/examples/densify_photara_shape_experiment.json --validate
python python/examples/densify_photara_shape_experiment.py --config python/examples/densify_photara_shape_experiment.json
```

The runner sets the existing Python `TrainingOptions` after applying the
strategy preset. `scale_regularization_weight` and `shape_erank_reg` correspond to the
actual-scale and effective-rank penalties. The example leaves scale regularization
disabled; weights from the retired log-scale penalty are not interchangeable. Changing their JSON values requires no
C++ changes or recompilation. Each variant trains in a separate Python
process, saves its resolved settings, progress, and model, and can run the
existing projection evaluator. Cached SfM cameras and sparse points are reused;
image alignment and depth estimation are not rerun. Use a new output directory
for a different configuration.

`examples/tsdf_experiment.py` loads an existing COLMAP model and trained splat
PLY, so TSDF parameters can be tested without rerunning SfM or 3DGS training.
