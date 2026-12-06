#include "photara_tensor/pooling.hpp"
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

namespace photara::tensor {
void pool_cuda(const float* src, float* dst, size_t elements, PoolWindow window, cudaStream_t stream) {
    auto first = thrust::counting_iterator<size_t>(0);
    thrust::transform(thrust::cuda::par.on(stream), first, first + elements, dst,
                      [=] __device__(size_t i) -> float { return window.evaluate(src, i); });
}
}
