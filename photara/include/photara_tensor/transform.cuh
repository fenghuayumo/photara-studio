#pragma once
#include <cuda_runtime.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>

namespace tinytensor::tensor_ops {
template<class F> inline void run_with_thrust_policy(cudaStream_t stream, F&& algorithm) {
    algorithm(thrust::cuda::par.on(stream));
}

template<class Input, class Output, class Function>
void launch_unary_op_generic(const Input* src, Output* dst, size_t count, Function fn,
                             cudaStream_t stream = nullptr) {
    if (count)
        thrust::transform(thrust::cuda::par.on(stream), src, src + count, dst, fn);
}

template<class Input, class Output, class Function>
void launch_binary_op_generic(const Input* left, const Input* right, Output* dst, size_t count,
                              Function fn, cudaStream_t stream = nullptr) {
    if (count)
        thrust::transform(thrust::cuda::par.on(stream), left, left + count, right, dst, fn);
}

template<class Input, class Output, class Function>
void launch_scalar_op_generic(const Input* src, Input scalar, Output* dst, size_t count,
                              Function fn, cudaStream_t stream = nullptr) {
    if (count)
        thrust::transform(thrust::cuda::par.on(stream), src, src + count,
                          thrust::make_constant_iterator(scalar), dst, fn);
}
}
