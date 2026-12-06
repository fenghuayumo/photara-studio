#include "../pointwise_impl.hpp"
#include "photara_tensor/cuda/ops.hpp"

namespace photara_tensor::cuda {
Tensor pointwise(const Tensor& a, const Tensor* rhs, vulkan::ElementwiseOp op, float scalar) {
    return detail::pointwise<Device::CUDA>(a, rhs, op, scalar);
}
Tensor clamp(const Tensor& src, float lo, float hi) {
    return src.maximum(lo).minimum(hi);
}
}
