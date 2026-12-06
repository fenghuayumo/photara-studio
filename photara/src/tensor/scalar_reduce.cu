#include "photara_tensor/tensor.hpp"
#include <cub/block/block_reduce.cuh>
#include <thrust/functional.h>
#include <cfloat>

namespace photara_tensor::tensor_ops {
namespace {
constexpr int threads = 256;
template <class Combine>
__global__ void fold_axis(
    const float* input,
    float* output,
    size_t outputs,
    size_t length,
    size_t stride,
    Combine combine,
    float identity,
    bool mean) {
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

void reduce(
    const float* input,
    float* output,
    size_t outputs,
    size_t length,
    size_t stride,
    ReduceOp op,
    cudaStream_t stream) {
    if (!outputs || !length)
        return;
    auto blocks = static_cast<unsigned>(std::min<size_t>(65535, outputs));
    auto dispatch = [&](auto combine, float identity) {
        fold_axis<<<blocks, threads, 0, stream>>>(
            input, output, outputs, length, stride, combine, identity, op == ReduceOp::Mean);
    };
    switch (op) {
    case ReduceOp::Min:
        dispatch(thrust::minimum<float>{}, FLT_MAX);
        break;
    case ReduceOp::Max:
        dispatch(thrust::maximum<float>{}, -FLT_MAX);
        break;
    case ReduceOp::Prod:
        dispatch(thrust::multiplies<float>{}, 1);
        break;
    case ReduceOp::Sum:
    case ReduceOp::Mean:
        dispatch(thrust::plus<float>{}, 0);
        break;
    default:
        throw std::invalid_argument("Unsupported CUDA axis reduction");
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace

void launch_warp_strided_reduce(
    const float* input,
    float* output,
    size_t outer,
    size_t count,
    size_t inner,
    ReduceOp op,
    cudaStream_t stream) {
    reduce(input, output, outer * inner, count, inner, op, stream);
}
} // namespace photara_tensor::tensor_ops
