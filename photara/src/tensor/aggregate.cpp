#include "composite/ops.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/stream.hpp"
#include "cuda/selection.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>

namespace photara_tensor {
namespace {
Tensor reduce_host(
    const Tensor& source, ReduceOp op, const std::vector<bool>& reduced,
    const std::vector<size_t>& dims, size_t count) {
    const bool predicate = op == ReduceOp::Any || op == ReduceOp::All;
    const bool index = op == ReduceOp::Argmin || op == ReduceOp::Argmax;
    const DataType type = predicate                            ? DataType::Bool
                          : index || source.dtype() == DataType::Bool ? DataType::Int64
                                                               : source.dtype();
    auto result = Tensor::empty(TensorShape(dims), source.device(), type);
    if (source.dtype() == DataType::Float16) {
        auto r = reduce_host(source.to(DataType::Float32), op, reduced, dims, count);
        return r.to(type);
    }
    std::vector<long double> accum(
        result.numel(), op == ReduceOp::All || op == ReduceOp::Prod ? 1 : 0);
    std::vector<int64_t> positions(result.numel());
    auto accumulate = [&]<class T>() {
        const T* data = source.ptr<T>();
        for (size_t i = 0; i < source.numel(); ++i) {
            size_t in = i, out = 0, out_stride = 1, k = 0, k_stride = 1;
            for (size_t d = source.ndim(); d-- > 0;) {
                const size_t coordinate = in % source.size(d);
                in /= source.size(d);
                if (reduced[d]) {
                    k += coordinate * k_stride;
                    k_stride *= source.size(d);
                } else {
                    out += coordinate * out_stride;
                    out_stride *= source.size(d);
                }
            }
            auto& v = accum[out];
            const long double x = data[i];
            switch (op) {
            case ReduceOp::Sum:
            case ReduceOp::Mean:
                v += x;
                break;
            case ReduceOp::Any:
                v = v || x;
                break;
            case ReduceOp::All:
                v = v && x;
                break;
            case ReduceOp::Prod:
                v *= x;
                break;
            case ReduceOp::Max:
            case ReduceOp::Argmax:
                if (!k || x > v) {
                    v = x;
                    positions[out] = k;
                }
                break;
            case ReduceOp::Min:
            case ReduceOp::Argmin:
                if (!k || x < v) {
                    v = x;
                    positions[out] = k;
                }
                break;
            default:
                throw std::logic_error("unsupported reduction");
            }
        }
    };
    switch (source.dtype()) {
    case DataType::Int32:
        accumulate.template operator()<int>();
        break;
    case DataType::Int64:
        accumulate.template operator()<int64_t>();
        break;
    case DataType::Float32:
        accumulate.template operator()<float>();
        break;
    default:
        accumulate.template operator()<uint8_t>();
        break;
    }
    for (size_t i = 0; i < result.numel(); ++i) {
        auto v = index ? positions[i] : accum[i];
        if (op == ReduceOp::Mean)
            v = count ? v / count : 0;
        switch (type) {
        case DataType::Int32:
            result.ptr<int>()[i] = int(v);
            break;
        case DataType::Int64:
            result.ptr<int64_t>()[i] = int64_t(v);
            break;
        case DataType::Float32:
            result.ptr<float>()[i] = float(v);
            break;
        default:
            result.ptr<uint8_t>()[i] = uint8_t(v);
            break;
        }
    }
    return result;
}
} // namespace

namespace {
Tensor where_host(const Tensor& mask, const Tensor& a, const Tensor& b) {
    auto out = Tensor::empty(mask.shape(), Device::CPU, a.dtype());
    const size_t unit = dtype_size(a.dtype());
    for (size_t i = 0; i < out.numel(); ++i) {
        auto& src = mask.ptr<uint8_t>()[i] ? a : b;
        std::memcpy(out.ptr<char>() + i * unit, src.ptr<char>() + i * unit, unit);
    }
    return out;
}
} // namespace

Tensor Tensor::reduce(ReduceOp op, std::span<const int> requested_axes, bool keep_dims,
                      bool unbiased) const {
    if (!is_valid())
        return {};
    std::vector<int> axes(requested_axes.begin(), requested_axes.end());
    if (axes.empty()) {
        axes.resize(ndim());
        std::iota(axes.begin(), axes.end(), 0);
    }
    std::vector<bool> reduced(ndim());
    for (int& axis : axes) {
        axis = resolve_dim(axis);
        if (axis < 0 || size_t(axis) >= ndim() || reduced[axis])
            throw std::invalid_argument("invalid reduction axes");
        reduced[axis] = true;
    }
    size_t count = 1;
    std::vector<size_t> dims;
    for (size_t d = 0; d < ndim(); ++d) {
        if (!reduced[d])
            dims.push_back(size(d));
        else {
            count *= size(d);
            if (keep_dims)
                dims.push_back(1);
        }
    }
    if (op == ReduceOp::Var)
        return composite::variance(*this, axes, keep_dims, unbiased, count);
    if (op == ReduceOp::Std)
        return composite::standard_deviation(*this, axes, keep_dims, unbiased, count);
    auto source = contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::reduce(source, axes, keep_dims, static_cast<vulkan::ReduceKind>(op));
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::reduce(source, axes, keep_dims, static_cast<vulkan::ReduceKind>(op));
#endif
    return reduce_host(source, op, reduced, dims, count);
}
std::pair<Tensor, Tensor> Tensor::_broadcasted(const Tensor& rhs, bool cast) const {
    const auto target = broadcast_shape(rhs.shape());
    auto expand = [&](const Tensor& t) {
        auto x = t.shape() == target ? t : t.broadcast_to(target);
        return cast ? x.to(promote_dtypes(dtype(), rhs.dtype())) : x;
    };
    return {expand(*this), expand(rhs)};
}
Tensor Tensor::where(const Tensor& mask, const Tensor& yes, const Tensor& no) {
    return mask.ternary(yes, no);
}
Tensor Tensor::ternary(const Tensor& yes, const Tensor& no) const {
    auto [a, b] = yes._broadcasted(no);
    auto target = broadcast_shape(a.shape());
    auto expand = [&](const Tensor& t) {
        return t.shape() == target ? t.contiguous() : t.broadcast_to(target);
    };
    auto mask = expand(to(DataType::Bool));
    a = expand(a);
    b = expand(b);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::where(mask, a, b);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::where(mask, a, b);
#endif
    if (device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    return where_host(mask, a, b);
}
Tensor Tensor::cat(const std::vector<Tensor>& inputs, int axis) {
    if (inputs.empty())
        throw std::invalid_argument("cat requires input tensors");
    const auto& first = inputs.front();
    axis = first.resolve_dim(axis);
    auto dims = first.shape().dims();
    if (axis < 0 || size_t(axis) >= dims.size())
        throw std::invalid_argument("invalid cat axis");
    dims[axis] = 0;
    for (auto& t : inputs) {
        if (t.ndim() != dims.size() || t.device() != first.device() || t.dtype() != first.dtype())
            throw std::invalid_argument("incompatible cat input");
        for (size_t d = 0; d < t.ndim(); ++d)
            if (int(d) != axis && dims[d] != t.size(d))
                throw std::invalid_argument("cat shape mismatch");
        dims[axis] += t.size(axis);
    }
    const bool reuse =
        axis == 0 && first.owns_memory() && !first.is_view() && first.capacity() >= dims[axis];
    Tensor out;
    if (reuse) {
        out = first;
        out.state_ = std::make_shared<TensorState>(*first.state_);
        out.shape_ = TensorShape(dims);
        out.strides_ = out.shape_.strides();
        out.state_->logical_size = dims[0];
    } else
        out = empty(TensorShape(dims), first.device(), first.dtype());
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (out.device() == Device::Vulkan) {
        if (axis == 0)
            vulkan::cat_dim0_into(out, inputs, reuse ? first.size(0) : 0);
        else
            vulkan::cat_along(out, inputs, axis);
        return out;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (out.device() == Device::CUDA) {
        if (axis == 0)
            cuda::cat_dim0_into(out, inputs, reuse ? first.size(0) : 0);
        else
            cuda::cat_along(out, inputs, axis);
        return out;
    }
#endif
    size_t offset = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const size_t next = offset + inputs[i].size(axis);
        if ((!reuse || i) && next > offset)
            out.slice(axis, offset, next).copy_from(inputs[i]);
        offset = next;
    }
    return out;
}
Tensor Tensor::clamp(float lo, float hi) const {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::clamp(*this, lo, hi);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::clamp(*this, lo, hi);
#endif
    return pointwise(vulkan::ElementwiseOp::Maximum, nullptr, lo)
        .pointwise(vulkan::ElementwiseOp::Minimum, nullptr, hi);
}
} // namespace photara_tensor
