#include "photara_tensor/tensor.hpp"
#include "photara_tensor/pointwise.hpp"
#include "photara_tensor/stream.hpp"

namespace photara_tensor {
Tensor Tensor::pointwise(vulkan::ElementwiseOp op, const Tensor* rhs, float scalar) const {
    using Operation = vulkan::ElementwiseOp;
    if (!is_valid())
        return {};
    if (rhs)
        validate_binary_op(*rhs, false, true);
    const bool predicate = (op >= Operation::Not && op <= Operation::Ge) ||
                           (op >= Operation::IsNan && op <= Operation::IsFinite);
    const auto type = rhs ? promote_dtypes(dtype(), rhs->dtype()) : dtype();
    Tensor a = type == dtype() ? *this : to(type);
    Tensor b = !rhs ? Tensor{} : rhs->dtype() == type ? *rhs : rhs->to(type);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan) {
        if (rhs)
            return vulkan::elementwise_binary(a, b, op);
        if (op >= Operation::Add || (op >= Operation::Eq && op <= Operation::Ge))
            return vulkan::elementwise_scalar(a, scalar, op);
        return vulkan::elementwise_unary(a, op);
    }
#endif
    if (type == DataType::Float16) {
        auto right = rhs ? b.to(DataType::Float32) : Tensor{};
        auto result = a.to(DataType::Float32).pointwise(op, rhs ? &right : nullptr, scalar);
        return predicate ? result : result.to(type);
    }
    auto target = rhs ? a.broadcast_shape(b.shape()) : a.shape();
    const auto stream = ::photara::tensor::current_stream() ? ::photara::tensor::current_stream() : a.stream();
    ::photara::tensor::StreamScope scope(stream);
    if (device() == Device::CUDA) {
        ::photara::tensor::wait_for_producer(stream, a.stream());
        if (rhs) ::photara::tensor::wait_for_producer(stream, b.stream());
    }
    auto left = a.shape() == target ? a.contiguous() : a.broadcast_to(target);
    auto right = !rhs ? Tensor{} : b.shape() == target ? b.contiguous() : b.broadcast_to(target);
    auto output = empty(target, device(), predicate ? DataType::Bool : type);
    if (!output.numel())
        return output;
    auto apply = [&]<class T, class Out>() {
        ::photara::tensor::EvaluateAt<T, Out> operation{
            op, left.ptr<T>(), rhs ? right.ptr<T>() : nullptr, output.ptr<Out>(), static_cast<T>(scalar)};
#ifndef PHOTARA_TENSOR_NO_CUDA
        if (device() == Device::CUDA) {
            ::photara::tensor::evaluate_cuda(operation, output.numel(), stream);
            return;
        }
#endif
        for (size_t i = 0; i < output.numel(); ++i)
            operation(i);
    };
    auto dispatch = [&]<class T>() {
        if (predicate) apply.template operator()<T, uint8_t>();
        else apply.template operator()<T, T>();
    };
    switch (type) {
    case DataType::Int32: dispatch.template operator()<int>(); break;
    case DataType::Int64: dispatch.template operator()<int64_t>(); break;
    case DataType::Float32: dispatch.template operator()<float>(); break;
    default: dispatch.template operator()<uint8_t>(); break;
    }
    return output;
}
}
