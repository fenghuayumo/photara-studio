#include "internal/tensor_impl.hpp"
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include "photara_tensor/device_scratch.hpp"
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/functional.h>
#include <cfloat>

namespace tinytensor::tensor_ops {
namespace {
template<class T, class Map, class Combine>
void reduce_indices(size_t count, T* output, T identity, cudaStream_t stream, Map map, Combine op) {
    auto input = thrust::make_transform_iterator(thrust::counting_iterator<size_t>{0}, map);
    size_t bytes = 0;
    auto run = [&](void* workspace) {
        auto status = cub::DeviceReduce::Reduce(workspace, bytes, input, output, count,
                                                op, identity, stream);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    };
    run(nullptr);
    ::photara::tensor::DeviceScratch<unsigned char> scratch(bytes, stream);
    run(scratch.get());
}

template<class T> void nonzero(const T* data, size_t* output, size_t n, cudaStream_t stream) {
    reduce_indices(n, output, size_t{0}, stream,
                   [=] __device__(size_t i) { return size_t(data[i] != 0); }, thrust::plus<size_t>{});
}

__global__ void finish(float* output, bool norm, size_t count) {
    *output = norm ? sqrtf(*output) : (count ? *output / count : 0.0f);
}
}
void launch_dot_product(const float* a, const float* b, float* out, size_t n, cudaStream_t stream) {
    reduce_indices(n, out, 0.f, stream, [=] __device__(size_t i) { return a[i] * b[i]; },
                   thrust::plus<float>{});
}
void launch_sum_scalar(const float* data, float* out, size_t n, cudaStream_t stream) {
    reduce_indices(n, out, 0.f, stream, [=] __device__(size_t i) { return data[i]; },
                   thrust::plus<float>{});
}
void launch_mean_scalar(const float* data, float* out, size_t n, cudaStream_t stream) {
    launch_sum_scalar(data, out, n, stream);
    finish<<<1, 1, 0, stream>>>(out, false, n);
}
void launch_min_scalar(const float* data, float* out, size_t n, cudaStream_t stream) {
    reduce_indices(n, out, FLT_MAX, stream, [=] __device__(size_t i) { return data[i]; },
                   thrust::minimum<float>{});
}
void launch_max_scalar(const float* data, float* out, size_t n, cudaStream_t stream) {
    reduce_indices(n, out, -FLT_MAX, stream, [=] __device__(size_t i) { return data[i]; },
                   thrust::maximum<float>{});
}
void launch_l1_norm(const float* data, float* out, size_t n, cudaStream_t stream) {
    reduce_indices(n, out, 0.f, stream, [=] __device__(size_t i) { return fabsf(data[i]); },
                   thrust::plus<float>{});
}
void launch_l2_norm(const float* data, float* out, size_t n, cudaStream_t stream) {
    launch_dot_product(data, data, out, n, stream);
    finish<<<1, 1, 0, stream>>>(out, true, n);
}
void launch_count_nonzero_scalar_float(const float* data, size_t* out, size_t n, cudaStream_t stream) {
    nonzero(data, out, n, stream);
}
void launch_count_nonzero_scalar_bool(const unsigned char* data, size_t* out, size_t n, cudaStream_t stream) {
    nonzero(data, out, n, stream);
}
}

namespace tinytensor::tensor_ops {
namespace {
constexpr int threads = 256;
template<class Combine>
__global__ void fold_axis(const float* input, float* output, size_t outputs, size_t length,
                          size_t stride, Combine combine, float identity, bool mean) {
    using Block = cub::BlockReduce<float, threads>;
    __shared__ typename Block::TempStorage scratch;
    for (size_t row = blockIdx.x; row < outputs; row += gridDim.x) {
        const size_t first = row / stride * length * stride + row % stride;
        float value = identity;
        for (size_t i = threadIdx.x; i < length; i += threads)
            value = combine(value, input[first + i * stride]);
        float reduced = Block(scratch).Reduce(value, combine);
        if (!threadIdx.x)
            output[row] = mean ? reduced / length : reduced;
        __syncthreads();
    }
}

void reduce(const float* input, float* output, size_t outputs, size_t length, size_t stride,
            ReduceOp op, cudaStream_t stream) {
    if (!outputs || !length)
        return;
    auto blocks = static_cast<unsigned>(std::min<size_t>(65535, outputs));
    auto dispatch = [&](auto combine, float identity) {
        fold_axis<<<blocks, threads, 0, stream>>>(input, output, outputs, length, stride,
                                                  combine, identity, op == ReduceOp::Mean);
    };
    switch (op) {
    case ReduceOp::Min: dispatch(thrust::minimum<float>{}, FLT_MAX); break;
    case ReduceOp::Max: dispatch(thrust::maximum<float>{}, -FLT_MAX); break;
    case ReduceOp::Prod: dispatch(thrust::multiplies<float>{}, 1); break;
    case ReduceOp::Sum:
    case ReduceOp::Mean: dispatch(thrust::plus<float>{}, 0); break;
    default: throw std::invalid_argument("Unsupported CUDA axis reduction");
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
}

void launch_warp_reduce_full(const float* input, float* output, size_t n, ReduceOp op,
                             cudaStream_t stream) {
    switch (op) {
    case ReduceOp::Mean:
    case ReduceOp::Sum: return launch_sum_scalar(input, output, n, stream);
    case ReduceOp::Min: return launch_min_scalar(input, output, n, stream);
    case ReduceOp::Max: return launch_max_scalar(input, output, n, stream);
    default: reduce(input, output, 1, n, 1, op, stream);
    }
}
void launch_warp_segmented_reduce(const float* input, float* output, size_t groups, size_t count,
                                  ReduceOp op, cudaStream_t stream) {
    reduce(input, output, groups, count, 1, op, stream);
}
void launch_warp_strided_reduce(const float* input, float* output, size_t outer, size_t count,
                                size_t inner, ReduceOp op, cudaStream_t stream) {
    reduce(input, output, outer * inner, count, inner, op, stream);
}
void launch_warp_multi_axis_reduce(const float* input, float* output, size_t groups, size_t count,
                                   ReduceOp op, cudaStream_t stream) {
    reduce(input, output, groups, count, 1, op == ReduceOp::Mean ? ReduceOp::Sum : op, stream);
}
void launch_column_reduce(const float* input, float* output, size_t rows, size_t cols,
                          ReduceOp op, cudaStream_t stream) {
    reduce(input, output, cols, rows, cols, op, stream);
}
}
