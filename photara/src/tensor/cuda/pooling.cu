#include "photara_tensor/cuda/ops.hpp"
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

namespace photara_tensor::cuda {
void max_pool2d(
    const Tensor& src,
    Tensor& dst,
    int kernel,
    int stride,
    int padding,
    int h_out,
    int w_out) {
    ::photara::tensor::PoolWindow window{int(src.size(2)), int(src.size(3)), h_out, w_out, kernel, stride, padding};
    ::photara::tensor::pool_cuda(src.ptr<float>(), dst.ptr<float>(), dst.numel(), window, dst.stream());
}
void adaptive_avg_pool2d(const Tensor& src, Tensor& dst, int h_out, int w_out) {
    max_pool2d(src, dst, 0, 0, 0, h_out, w_out);
}
} // namespace photara_tensor::cuda
