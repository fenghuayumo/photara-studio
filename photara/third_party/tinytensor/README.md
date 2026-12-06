# Photara tensor build target

Photara includes the tensor API through `photara_tensor/tensor.hpp`. CPU and CUDA implementations live in `photara/src/tensor`. This directory builds the `tinytensor` CMake target and the optional Vulkan compute backend used by splat training. The target retains its name for existing Photara callers.

The Vulkan runtime uses DXC to compile its HLSL compute shaders to SPIR-V. The CPU implementation uses Eigen for matrix products. CUDA builds use the CUDA Toolkit, cuBLAS, CUB, Thrust and the cuRAND device headers.

Earlier versions vendored the GPL-3.0-or-later tensor implementation from LichtFeld Studio. The files identified in upstream issue 2 have been replaced or removed in this branch. The existing Vulkan extension is still included. See the repository's third-party notices for provenance.
