#include "pointwise_impl.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/pointwise.hpp"
#include "photara_tensor/stream.hpp"

namespace photara_tensor {
Tensor Tensor::pointwise(vulkan::ElementwiseOp op, const Tensor* rhs, float scalar) const {
    if (!is_valid())
        return {};
    if (rhs)
        validate_binary_op(*rhs, false, true);
    const auto type = rhs ? promote_dtypes(dtype(), rhs->dtype()) : dtype();
    Tensor a = type == dtype() ? *this : to(type);
    Tensor b = !rhs ? Tensor{} : rhs->dtype() == type ? *rhs : rhs->to(type);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::pointwise(a, rhs ? &b : nullptr, op, scalar);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::pointwise(a, rhs ? &b : nullptr, op, scalar);
#endif
    return detail::pointwise<Device::CPU>(a, rhs ? &b : nullptr, op, scalar);
}
}
