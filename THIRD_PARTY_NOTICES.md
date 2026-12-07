# Third-party notices

Photara's independently authored source code and Photara Studio's combined
source code and binaries are distributed under [GPL-3.0-or-later](LICENSE).
Photara's independently authored code is copyright © 2026 Bingyang Hu.
See [NOTICE](NOTICE) for attribution.

Third-party components and model weights retain their own license terms.

This file lists third-party code, SDKs, and model weights that a Photara
build can pull in. Licenses below are the upstream terms as of this writing.
They are not legal advice. Before distribution, review the license text that
ships with each enabled dependency.

## Restricted and copyleft components

These are the terms that most often change what a binary may do. Everything
in this section is either optional, gated by a CMake option, or a model that
is never bundled.

| Component | License | How it enters a build | Notes |
|---|---|---|---|
| CGAL | GPL-3.0-or-later, or a CGAL commercial license | Delaunay / PAM meshing, and `PHOTARA_ENABLE_MESH_TOOLS` | The MIT `photara_drender` library does not link CGAL. Mesh repair/decimation tools do. |
| GNU MP (GMP) | LGPL-3.0-or-later or GPL-2.0-or-later | Copied beside Windows CGAL mesh tools | Only when those tools are enabled. |
| FreeImage | GPL-2.0, GPL-3.0, or FreeImage Public License (FIPL) | Feature I/O fallback (`find_package(freeimage)`) | JPEG/PNG go through libjpeg and libpng. FreeImage covers the remaining formats. Redistribution must ship the chosen FreeImage license text and the upstream acknowledgement. |
| SuperPoint weights and inference | Magic Leap restrictive license | Optional `--extractor superpoint` | LightGlue itself is Apache-2.0. SuperPoint weights and the SuperPoint inference path follow Magic Leap's terms. |
| Intrinsic / Delight ONNX weights | Academic / non-commercial (verify upstream) | Optional `--delight` | Weights are not in this repository. See [docs/LICENSE-Intrinsic.md](docs/LICENSE-Intrinsic.md). |
| SAM 3 checkpoints | [Meta SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | Optional SAM masks; editor download | No weights are bundled. Each user must accept the model terms before download or use. |
| SAM 2 / SAM 2.1 checkpoints | [Apache-2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE) | GDINO + SAM masks | No weights are bundled; user acceptance is required by Photara policy. |
| EdgeTAM checkpoints | [Apache-2.0](https://github.com/facebookresearch/EdgeTAM/blob/main/LICENSE) | GDINO + EdgeTAM masks | No weights are bundled; user acceptance is required by Photara policy. |
| Grounding DINO checkpoints | [Apache-2.0](https://github.com/IDEA-Research/GroundingDINO/blob/main/LICENSE) | Text-to-box mask prompts | No weights or vocabulary are bundled; user acceptance is required by Photara policy. |
| Instant Meshes | BSD-style (Wenzel Jakob et al.) | `PHOTARA_ENABLE_INSTANT_REMESH` via PyNanoInstantMeshes | Linked into mesh tools, not into the core `photara_drender` library. |
| oneTBB (vendored with Instant Meshes) | Apache-2.0 | Same Instant Meshes fetch | |
| FFmpeg | Typically LGPL-2.1+ (build-dependent; GPL if `--enable-gpl`) | Separate executable for video input | The macOS DMG bundles the selected FFmpeg executable and its non-system libraries. The terms depend on the FFmpeg build used for packaging. |

A default CUDA Studio build, when Vulkan and the submodule are present,
links texture/mesh tools. Splat training additionally links Photara Tensor. The
default SIFT extractor is Photara's own CUDA implementation and does not link
Changchang Wu's SiftGPU. Turn the remaining options off if the corresponding
terms do not fit the intended distribution.

## Vendored source

| Component | Path | License | Copyright / origin |
|---|---|---|---|
| cxxopts | `photara/third_party/cxxopts` | MIT | Jarryd Beck, 2014–2022 |
| Open3D marching-cubes tables | `photara/src/mvs/marching_cubes_const.hpp` | MIT | Open3D, 2018–2024 |
| fused-ssim | `photara/src/splat/training/fused_ssim.cu` | MIT | Rahul Goel, 2024 (ported from fused-ssim) |
| sam3.cpp | `third_party/sam3` | MIT | Pierre-Antoine Bannier, 2025–2026 |
| ggml | `third_party/sam3/ggml` | MIT | The ggml authors, 2023–2026 |
| stb_image / stb_image_write | `third_party/sam3/stb` | Public domain / MIT | Sean Barrett |

## Submodule and fetched native libraries

USDC support (`PHOTARA_ENABLE_USDC=ON`) fetches and statically links
[LightUSD](https://github.com/lighttransport/tinyusdz), revision
`d1ede90f919f6fe7c0014487be5441afb919cc79`, under Apache-2.0 (Light Transport
Entertainment Inc. and contributors). Its native crate writer uses the upstream
bundled LZ4 (BSD-2-Clause); retain that source tree's license notices when
distributing the library. No Python USD package is required at runtime.

| Component | License | Used for |
|---|---|---|
| photara_drender | [MIT](third_party/photara_drender/LICENSE), © 2026 photara_drender contributors | UV unwrap, projective texture bake, optional mesh tools |
| [photara_vk](third_party/photara_vk) | Standalone license unspecified at the pinned revision [`4928425`](https://github.com/fenghuayumo/photara_vk/commit/4928425a655f92bfa43cd75d36977304180845f7) | Vulkan compute runtime used by Studio and Photara Tensor |
| Microsoft UVAtlas | MIT | Chart parameterization when texture is enabled |
| Instant Meshes (PyNanoInstantMeshes vendored core) | BSD-style | Optional field-aligned remeshing |
| Dear ImGui (docking branch) | MIT | Photara Studio |
| nanobind | BSD-3-Clause | Optional Python module (`PHOTARA_BUILD_PYTHON`) |
| pybind11 | BSD-3-Clause | photara_drender Python bindings (that submodule) |

## Packages resolved by CMake / vcpkg

| Component | Typical SPDX / terms | Used for |
|---|---|---|
| Eigen | MPL-2.0 | Linear algebra |
| Ceres Solver | BSD-3-Clause | Bundle adjustment |
| PoseLib | BSD-3-Clause | Minimal pose solvers |
| gflags | BSD-3-Clause | Pulled in by Ceres/glog on some vcpkg exports |
| Boost | BSL-1.0 | Utilities |
| hnswlib | Apache-2.0 | Vocabulary / retrieval |
| libjpeg / libjpeg-turbo | IJG and/or BSD-3-Clause / zlib | JPEG decode |
| libpng | libpng License | PNG decode |
| libwebp | BSD-3-Clause | WebP I/O on the splat path |
| zlib | Zlib | Compression |
| zstd | BSD-3-Clause or GPL-2.0 (dual) | Compression |
| GLFW | Zlib / libpng | Photara Studio windowing |
| OpenMP | Compiler/runtime license | Parallel CPU paths when available |

## SDKs and toolchains

| Component | Terms | Used for |
|---|---|---|
| CUDA Toolkit | NVIDIA CUDA EULA | CUDA BA, CUDA MVS, splat training, Photara Tensor |
| Vulkan SDK, SPIR-V tools, DXC | Khronos / LunarG / LLVM (DXC) terms | Studio, texture baking, Photara Tensor Vulkan compute. The macOS DMG includes the Vulkan loader and MoltenVK. |
| ONNX Runtime | MIT | Optional learned features, LightGlue, delight |
| CGAL | GPL-3.0-or-later or commercial | Meshing and optional mesh tools |

The [macOS packaging script](scripts/package_macos.py) collects available
dependency notices under `Photara Studio.app/Contents/Resources/licenses/`.
When the runtime prefix is prepared with
[build_macos_runtime_deps.sh](scripts/build_macos_runtime_deps.sh), it also
includes the supplied SVT-AV1 and LLVM OpenMP license texts.

## Optional learned models (not shipped)

| Model | Upstream terms | Photara flag / path |
|---|---|---|
| LightGlue | Apache-2.0 | `--matcher lightglue` / `hybrid_lightglue` |
| DISK | Apache-2.0 | `--extractor disk` |
| ALIKED | BSD-3-Clause | `--extractor aliked` |
| SuperPoint | Magic Leap restrictive license | `--extractor superpoint` |
| Intrinsic `stage_0.onnx`–`stage_3.onnx` | Academic / non-commercial; verify [compphoto/Intrinsic](https://github.com/compphoto/Intrinsic) | `--delight` |
| SAM 3 checkpoints | Meta SAM 3 license | `--sam-*` / Studio download |
| SAM 2 / SAM 2.1 / EdgeTAM checkpoints | Apache-2.0 | `--sam-engine language` / Studio download |
| Grounding DINO checkpoints | Apache-2.0 | `--detector-model` / Studio download |

## Acknowledgements required by upstream

FreeImage requires an acknowledgement when it is used, for example:

> This software uses the FreeImage open source image library.
> See http://freeimage.sourceforge.net for details.

CGAL, SAM 3, SuperPoint, and Intrinsic each keep
their own notices in addition to this file.

Full texts for some nested components live next to those trees:

- [third_party/photara_drender/LICENSE](third_party/photara_drender/LICENSE)
- [third_party/photara_drender/THIRD_PARTY_NOTICES.md](third_party/photara_drender/THIRD_PARTY_NOTICES.md)
- [third_party/photara_drender/third_party/UVAtlas.LICENSE](third_party/photara_drender/third_party/UVAtlas.LICENSE)
- [third_party/sam3/LICENSE](third_party/sam3/LICENSE)
- [third_party/sam3/ggml/LICENSE](third_party/sam3/ggml/LICENSE)
- [docs/LICENSE-Intrinsic.md](docs/LICENSE-Intrinsic.md)

## Tensor source and release history

Earlier Apache-2.0 grants for Photara-authored code continue to apply to the
code they covered. The
[Apache-2.0 license text](https://github.com/fenghuayumo/photara-studio/blob/d782d6bdbd91f4da91b8aa60c1adfa166c38f5f9/licenses/Apache-2.0.txt)
is available in the repository history.

Photara Studio v0.3.0 through v0.9.0 included TinyTensor, which adapted
GPL-3.0-or-later code from [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio),
copyright © 2025 LichtFeld Studio Authors. TinyTensor also included
MIT-licensed [OffsetAllocator](https://github.com/sebbbi/OffsetAllocator),
copyright © 2023 Sebastian Aaltonen.

The [archived release notice](https://github.com/fenghuayumo/photara-studio/blob/d782d6bdbd91f4da91b8aa60c1adfa166c38f5f9/LICENSE-RELEASES.md)
records the GPL-3.0-or-later terms for those combined distributions, the
tagged source revisions, and the pinned submodules. It also records that
verification of the complete Corresponding Source for the original binary
downloads was still in progress.

The current Photara Tensor core replaces the legacy TinyTensor core. Its
sources live in [photara/src/tensor](photara/src/tensor) and
[photara/include/photara_tensor](photara/include/photara_tensor). The current
Vulkan runtime, tensor adapter, and shaders carry forward parts of the Vulkan
extension introduced in [a162102](https://github.com/fenghuayumo/photara-studio/commit/a1621029fecfa7df994efeb5ef84921031e70768).
The [copyright report](https://github.com/fenghuayumo/photara-studio/issues/2)
records the discussion of that extension's provenance. A separate license
grant for the carried-forward code remains unverified.

## MoGe-2 geometry-prior model

Studio optionally downloads `moge-2-vitb-normal-f32.gguf` from the project's
[GitHub release](https://github.com/fenghuayumo/photara-studio/releases/download/v0.5.0/moge-2-vitb-normal-f32.gguf).
The [official model card](https://huggingface.co/Ruicheng/moge-2-vitb-normal)
labels its weights MIT. The original checkpoint revision is
`ca5f0e07ff01d3e5a364c1d954ed12ee1814b368`. Photara converts the checkpoint to
GGUF with `python/models/moge/convert_weights.py`, preserving F32 tensor values;
it does not retrain or fine-tune the model. SHA-256 of this converted asset:
`b515fd1ac1a187f46871aabd346870eaad22d2f20d2848637758c5c6e674b1c2`.

[MoGe](https://github.com/microsoft/MoGe) code is copyright Microsoft Corporation,
MIT licensed. Its included DINOv2 code is copyright Meta Platforms, Inc. and
affiliates, Apache-2.0 licensed. The upstream combined license text is reproduced
in [licenses/MoGe-LICENSE.txt](licenses/MoGe-LICENSE.txt). Distribute these notices
and the license text with Photara distributions that include this integration
or redistribute the converted model. The model is downloaded on demand and
is not embedded in the installer.
