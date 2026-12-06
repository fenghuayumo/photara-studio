#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VULKAN_SDK:?Set VULKAN_SDK to the macOS SDK directory}"
export PATH="$VULKAN_SDK/bin${PHOTARA_DEPS_PREFIX:+:$PHOTARA_DEPS_PREFIX/bin}:$PATH"
build_dir="${PHOTARA_VULKAN_CHECK_BUILD_DIR:-build/checks/photara-vulkan}"
cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="${PHOTARA_DEPS_PREFIX:-}" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-27.0}" \
  -DPHOTARA_HNSWLIB_INCLUDE="${PHOTARA_HNSWLIB_INCLUDE:-}" \
  -DPHOTARA_ENABLE_CUDA=OFF -DPHOTARA_ENABLE_SPLAT=ON \
  -DPHOTARA_ENABLE_VULKAN_COMPUTE=ON -DPHOTARA_BUILD_STUDIO=OFF \
  -DPHOTARA_ENABLE_TEXTURE=OFF -DPHOTARA_ENABLE_USDC=OFF \
  -DPHOTARA_INFERENCE_VULKAN=OFF -DPHOTARA_BUILD_TESTS=ON -DBUILD_TESTING=ON "$@"
cmake --build "$build_dir" --target photara_vulkan_runtime_smoke --parallel 8
export VK_ICD_FILENAMES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
ctest --test-dir "$build_dir" -R '^photara[.]splat[.]vulkan_runtime_smoke$' --output-on-failure
