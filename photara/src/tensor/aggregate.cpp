#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/stream.hpp"
#include "cuda_selection.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>

namespace photara_tensor {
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
    if (op == ReduceOp::Var || op == ReduceOp::Std) {
        auto centered = *this - mean(axes, true);
        auto var = centered.square().sum(axes, keep_dims).div(float(count) - int(unbiased));
        return op == ReduceOp::Std ? var.sqrt() : var;
    }
    auto source = contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::reduce(source, axes, keep_dims, static_cast<vulkan::ReduceKind>(op));
#endif
    const bool predicate = op == ReduceOp::Any || op == ReduceOp::All;
    const bool index = op == ReduceOp::Argmin || op == ReduceOp::Argmax;
    const DataType type = predicate                            ? DataType::Bool
                          : index || dtype() == DataType::Bool ? DataType::Int64
                                                               : dtype();
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA && dtype() == DataType::Float32 && op == ReduceOp::Argmax &&
        axes.size() == ndim() && numel() && numel() <= INT_MAX) {
        ::photara::tensor::StreamScope scope(source.stream());
        auto index_result = empty(TensorShape(dims), device(), type);
        ::photara::tensor::argmax_f32_cuda(source, index_result);
        return index_result;
    }
#endif
    auto result = empty(TensorShape(dims), device(), type);
    if (device() == Device::CUDA && numel() && dtype() == DataType::Float32 &&
        op <= ReduceOp::Prod && (axes.size() == 1 || axes.size() == ndim())) {
        size_t inner = axes.size() == 1 ? source.stride(axes.front()) : 1;
        tensor_ops::launch_warp_strided_reduce(
            source.ptr<float>(), result.ptr<float>(), result.numel() / inner, count, inner, op,
            result.stream());
        return result;
    }
    if (device() != Device::CPU)
        return cpu().reduce(op, axes, keep_dims, unbiased).to(device());
    if (dtype() == DataType::Float16) {
        auto r = to(DataType::Float32).reduce(op, axes, keep_dims, unbiased);
        return r.to(type);
    }
    std::vector<long double> accum(
        result.numel(), op == ReduceOp::All || op == ReduceOp::Prod ? 1 : 0);
    std::vector<int64_t> positions(result.numel());
    auto accumulate = [&]<class T>() {
        const T* data = source.ptr<T>();
        for (size_t i = 0; i < numel(); ++i) {
            size_t in = i, out = 0, out_stride = 1, k = 0, k_stride = 1;
            for (size_t d = ndim(); d-- > 0;) {
                const size_t coordinate = in % size(d);
                in /= size(d);
                if (reduced[d]) {
                    k += coordinate * k_stride;
                    k_stride *= size(d);
                } else {
                    out += coordinate * out_stride;
                    out_stride *= size(d);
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
    switch (dtype()) {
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
float Tensor::norm(float p) const {
    return is_valid() ? norm(p, std::span<const int>{}, false).item() : 0.f;
}
Tensor Tensor::norm(float p, std::span<const int> axes, bool keep) const {
    if (p == 0)
        return ne(0.f).to(DataType::Float32).sum(axes, keep);
    if (std::isinf(p))
        return p > 0 ? abs().max(axes, keep) : abs().min(axes, keep);
    if (p == 2)
        return square().sum(axes, keep).sqrt();
    if (p == 1)
        return abs().sum(axes, keep);
    return abs().pow(p).sum(axes, keep).pow(1.f / p);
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
    if (device() == Device::CUDA && a.device() == Device::CUDA && b.device() == Device::CUDA &&
        a.stream() == mask.stream() && b.stream() == mask.stream() &&
        a.shape() == target && b.shape() == target && mask.shape() == target) {
        ::photara::tensor::StreamScope scope(mask.stream());
        auto out = empty(target, device(), a.dtype());
        ::photara::tensor::select_values_cuda(mask, a, b, out);
        return out;
    }
#endif
    if (device() != Device::CPU)
        return where(mask.cpu(), a.cpu(), b.cpu()).to(device());
    auto out = empty(target, device(), a.dtype());
    const size_t unit = dtype_size(a.dtype());
    for (size_t i = 0; i < out.numel(); ++i) {
        auto& src = mask.ptr<uint8_t>()[i] ? a : b;
        std::memcpy(out.ptr<char>() + i * unit, src.ptr<char>() + i * unit, unit);
    }
    return out;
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
    size_t offset = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const size_t next = offset + inputs[i].size(axis);
        if ((!reuse || i) && next > offset)
            out.slice(axis, offset, next).copy_from(inputs[i]);
        offset = next;
    }
    return out;
}
Tensor Tensor::stack(const std::vector<Tensor>& inputs, int axis) {
    std::vector<Tensor> expanded;
    for (auto& t : inputs)
        expanded.push_back(t.unsqueeze(axis));
    return cat(expanded, axis);
}
Tensor Tensor::clamp(float lo, float hi) const {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::clamp(*this, lo, hi);
#endif
    return pointwise(vulkan::ElementwiseOp::Maximum, nullptr, lo)
        .pointwise(vulkan::ElementwiseOp::Minimum, nullptr, hi);
}
} // namespace photara_tensor
