#pragma once
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/pointwise.hpp"
#include "photara_tensor/stream.hpp"

namespace photara_tensor::detail {
template<Device backend>
Tensor pointwise(const Tensor& a, const Tensor* rhs, vulkan::ElementwiseOp op, float scalar) {
    using Operation = vulkan::ElementwiseOp;
    const bool predicate = (op >= Operation::Not && op <= Operation::Ge) ||
                           (op >= Operation::IsNan && op <= Operation::IsFinite);
    const auto type = a.dtype();
    if (type == DataType::Float16) {
        auto left = a.to(DataType::Float32);
        auto right = rhs ? rhs->to(DataType::Float32) : Tensor{};
        auto result = pointwise<backend>(left, rhs ? &right : nullptr, op, scalar);
        return predicate ? result : result.to(type);
    }
    const Tensor b = rhs ? *rhs : Tensor{};
    auto target = rhs ? a.broadcast_shape(b.shape()) : a.shape();
    const auto stream = ::photara::tensor::current_stream() ? ::photara::tensor::current_stream() : a.stream();
    ::photara::tensor::StreamScope scope(stream);
    if constexpr (backend == Device::CUDA) {
        ::photara::tensor::wait_for_producer(stream, a.stream());
        if (rhs) ::photara::tensor::wait_for_producer(stream, b.stream());
    }
    auto left = a.shape() == target ? a.contiguous() : a.broadcast_to(target);
    auto right = !rhs ? Tensor{} : b.shape() == target ? b.contiguous() : b.broadcast_to(target);
    auto output = Tensor::empty(target, backend, predicate ? DataType::Bool : type);
    if (!output.numel())
        return output;
    auto apply = [&]<class T, class Out>() {
        ::photara::tensor::EvaluateAt<T, Out> operation{
            op, left.ptr<T>(), rhs ? right.ptr<T>() : nullptr, output.ptr<Out>(), static_cast<T>(scalar)};
#ifndef PHOTARA_TENSOR_NO_CUDA
        if constexpr (backend == Device::CUDA) {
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
} // namespace photara_tensor::detail
