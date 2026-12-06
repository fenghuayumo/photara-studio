#pragma once
#include "core/cuda_runtime_api.hpp"
#include <cstdint>
namespace photara::tensor {
#ifndef TINYTENSOR_NO_CUDA
void select_axis_cuda(
    const void* source,
    void* destination,
    const int64_t* indices,
    size_t count,
    size_t width,
    size_t keys,
    size_t inner,
    size_t bytes,
    int boundary,
    cudaStream_t stream);
#endif
} // namespace photara::tensor
