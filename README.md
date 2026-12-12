<h1 align="center">Photara</h1>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg"></a>
  <a href="https://github.com/fenghuayumo/photara-studio/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/fenghuayumo/photara-studio"></a>
  <img alt="Platform: Windows, Linux, macOS (Apple Silicon)" src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS%20%28Apple%20Silicon%29-informational">
</p>

**Photara** is an open-source C++20 photogrammetry and 3D Gaussian Splatting
system with CUDA and Vulkan training backends. Built for fast training on
Windows, Linux, and Apple Silicon Macs, it turns photographs or video into Gaussian scenes, meshes,
and textured assets through **Photara Studio** or the `photara` CLI.

<p align="center">
  <a href="https://github.com/fenghuayumo/photara-studio/releases/latest">Download the latest release</a>
  · <a href="https://fenghuayumo.github.io/photara-webgs/">Online 3DGS viewer</a>
  · <a href="https://github.com/fenghuayumo/photara-studio/issues">Report an issue</a>
</p>

<p align="center">
  <img src="docs/media/teaser-preview.gif" alt="Photara Studio training preview">
</p>

## Features

- **CUDA and Vulkan training** — choose a GPU backend for 3D Gaussian Splatting;
  train and preview scenes in Photara Studio.
- **Windows, Linux, and macOS** — use the desktop editor or command-line pipeline.
- **Designed for fast training** — GPU-accelerated rasterization and optimized
  training pipelines reduce work per iteration. Performance depends on hardware,
  scene, and settings.
- **Flexible 3DGS editing** — edit Gaussian scenes in Studio, manage and
  combine multiple models, and export the result.
- **3DGS and mesh viewer** — open and inspect Gaussian and mesh models directly
  in the viewport, without running reconstruction.
- **From images to 3D assets** — reconstruct cameras and geometry with SfM and
  MVS, train Gaussians, extract meshes, and bake textures.
- **Flexible workflows** — use SAM 3 masks, optional learned feature matching,
  the CLI and Python API, and exports including COLMAP, PLY, OBJ, GLB, SOG,
  SPZ, and USDC.

See the [training backend documentation](docs/SPLAT_CPP.md) for supported
features and backend-specific limitations.

## Get started

The **macOS arm64 DMG** requires an **Apple M2 or newer chip** and **macOS 27.0
or later**. The app is ad-hoc signed and has no Apple notarization. If Gatekeeper
blocks the first launch, confirm you downloaded it from the project's GitHub
Release and use **System Settings → Privacy & Security → Open Anyway**. See the
[macOS installation guide](docs/BUILD_AND_USAGE.md#install-the-macos-release).

[Build Photara from source](docs/BUILD_AND_USAGE.md#build). Source builds require
CMake 3.28+, a C++20 compiler, and the dependencies listed in the
[build guide](docs/BUILD_AND_USAGE.md#requirements). Studio requires Vulkan.
The CUDA backend also requires the CUDA Toolkit.

For a Windows CUDA build with vcpkg:

```powershell
git submodule update --init --recursive
cmake -S . -B build `
  -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" `
  -DPHOTARA_ENABLE_CUDA=ON
cmake --build build --config Release --parallel
```

Run `build/photara/Release/photara_studio.exe` to open Studio, or use the CLI:

```powershell
.\build\photara\Release\photara.exe `
  --images D:\captures\object\images `
  --output object.ascan
```

For Linux, other build configurations, and more CLI examples, see the
[build and usage reference](docs/BUILD_AND_USAGE.md).

## View trained Gaussians online

Gaussian models trained with Photara can also be viewed in your browser using
[Photara WebGS](https://fenghuayumo.github.io/photara-webgs/).
Export your trained Gaussian model from Photara, then open it in the online viewer
to inspect the scene.

## Documentation

- [Build and usage reference](docs/BUILD_AND_USAGE.md) — requirements, configuration, CLI examples, and output formats.
- [SOG and SOG-XT](docs/SOG.md) — Gaussian exports, compression, compatibility, and validation.
- [Pipeline overview](docs/PIPELINE.md) — reconstruction stages and artifacts.
- [Python quick start](python/README.md) · [Windows wheel](docs/api/python.md#local-windows-x64-wheel) · [Python API](docs/api/python.md) · [C++ API](docs/api/cpp.md) · [API index](docs/api/README.md).
- [macOS Vulkan Release build](docs/BUILD_AND_USAGE.md#macos-vulkan-release) — local Apple Silicon build and current limitations.
- [Windows packaging](docs/PACKAGING_WINDOWS.md) · [Agent control](docs/AGENT_CONTROL.md).
- [SfM](docs/SFM_ARCHITECTURE.md) · [MVS](docs/MVS_ARCHITECTURE.md) · [Gaussian Splatting](docs/SPLAT_CPP.md) · [Feature backends](docs/FEATURES_BACKENDS.md).

## Contributing and support

Contributions are welcome!

- **Bugs & features** — [open an issue](https://github.com/fenghuayumo/photara-studio/issues).
- **Questions & ideas** — start a conversation in
  [Discussions](https://github.com/fenghuayumo/photara-studio/discussions).
- **Pull requests** — welcome! Fork the repo, make your change, and
  [open a pull request](https://github.com/fenghuayumo/photara-studio/pulls).


## License

Photara Studio is distributed as a whole under [GPL-3.0-or-later](LICENSE).
This applies to the combined source code and binaries.

See [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and component
licenses, including the [Intrinsic/Delight model license](docs/LICENSE-Intrinsic.md).
