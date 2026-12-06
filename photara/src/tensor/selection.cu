#include "photara_tensor/selection.hpp"
#include <algorithm>
#include <stdexcept>
namespace photara::tensor {
namespace {
__global__ void read_axis(
    const uint8_t* src,
    uint8_t* dst,
    const int64_t* indices,
    size_t n,
    int64_t width,
    size_t keys,
    size_t inner,
    size_t bytes,
    int mode) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        size_t row = i / inner;
        auto k = indices[row % keys];
        if (mode == 1)
            k = k < 0 ? 0 : (k >= width ? width - 1 : k);
        else if (mode == 2 && width)
            k = (k % width + width) % width;
        else if (k < 0)
            k += width;
        for (size_t j = 0; j < bytes; ++j)
            dst[i * bytes + j] =
                k < 0 || k >= width
                    ? 0
                    : src[((row / keys * width + k) * inner + i % inner) * bytes + j];
    }
}
} // namespace
void select_axis_cuda(
    const void* src,
    void* dst,
    const int64_t* idx,
    size_t n,
    size_t width,
    size_t keys,
    size_t inner,
    size_t bytes,
    int mode,
    cudaStream_t stream) {
    if (!n)
        return;
    read_axis<<<std::min<size_t>(65535, 1 + (n - 1) / 256), 256, 0, stream>>>(
        static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), idx, n, width, keys, inner,
        bytes, mode);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace photara::tensor

#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
namespace photara_tensor::tensor_ops {
void launch_sort_1d(
    float* values,
    int64_t* indices,
    size_t count,
    bool descending,
    cudaStream_t stream) {
    auto queue = thrust::cuda::par.on(stream);
    thrust::sequence(queue, indices, indices + count, int64_t{});
    if (descending)
        thrust::stable_sort_by_key(
            queue, values, values + count, indices, thrust::greater<float>());
    else
        thrust::stable_sort_by_key(queue, values, values + count, indices);
}
} // namespace photara_tensor::tensor_ops
