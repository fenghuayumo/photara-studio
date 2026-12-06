#pragma once
#include "photara_tensor/device_scratch.hpp"
#include <algorithm>
#include <vector>

namespace tinytensor::tensor_ops {
namespace broadcast_detail {
struct Axis {
    size_t length, left_step, right_step;
};

struct InlineAxes {
    Axis data[8];
    __device__ const Axis& operator[](size_t i) const { return data[i]; }
};

template<class T, class Out, class Op, class Axes>
__global__ void evaluate(const T* left, const T* right, Out* result, size_t count,
                         size_t rank, Axes axes, Op fn) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += size_t(blockDim.x) * gridDim.x) {
        size_t linear = i, a = 0, b = 0;
        for (size_t axis = 0; axis < rank; ++axis) {
            const auto layout = axes[axis];
            auto coord = linear % layout.length;
            linear /= layout.length;
            a += coord * layout.left_step;
            b += coord * layout.right_step;
        }
        result[i] = fn(left[a], right[b]);
    }
}
}

template<class T, class Out, class Op>
void launch_broadcast_binary(const T* left, const T* right, Out* result, const size_t* a,
                             const size_t* b, const size_t* shape, size_t na, size_t nb,
                             size_t rank, size_t count, Op fn, cudaStream_t stream) {
    if (!count)
        return;
    using namespace broadcast_detail;
    InlineAxes local{};
    std::vector<Axis> overflow(rank > 8 ? rank : 0);
    Axis* axes = overflow.empty() ? local.data : overflow.data();
    size_t left_step = 1, right_step = 1;
    for (size_t i = 0; i < rank; ++i) {
        size_t l = i < na ? a[na - 1 - i] : 1;
        size_t r = i < nb ? b[nb - 1 - i] : 1;
        axes[i] = {shape[rank - 1 - i], l == 1 ? 0 : left_step, r == 1 ? 0 : right_step};
        left_step *= l;
        right_step *= r;
    }
    auto blocks = static_cast<unsigned>(std::min<size_t>(65535, 1 + (count - 1) / 256));
    if (overflow.empty()) {
        evaluate<<<blocks, 256, 0, stream>>>(left, right, result, count, rank, local, fn);
    } else {
        ::photara::tensor::DeviceScratch<Axis> metadata(rank, stream);
        auto status = cudaMemcpyAsync(metadata.get(), axes, rank * sizeof(Axis),
                                      cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        evaluate<<<blocks, 256, 0, stream>>>(left, right, result, count, rank, metadata.get(), fn);
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
}
