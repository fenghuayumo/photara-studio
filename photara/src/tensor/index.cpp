#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/selection.hpp"
#include "photara_tensor/stream.hpp"
#include "composite/ops.hpp"
#include "index_host.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace photara_tensor {
namespace {
Tensor nonzero_host(const Tensor& flags) {
    std::vector<size_t> offsets;
    for (size_t i = 0; i < flags.numel(); ++i)
        if (flags.ptr<uint8_t>()[i])
            offsets.push_back(i);
    auto out = Tensor::empty({offsets.size(), flags.ndim()}, Device::CPU, DataType::Int64);
    for (size_t i = 0; i < offsets.size(); ++i) {
        size_t v = offsets[i];
        for (size_t d = flags.ndim(); d-- > 0;) {
            out.ptr<int64_t>()[i * flags.ndim() + d] = v % flags.size(d);
            v /= flags.size(d);
        }
    }
    return out;
}
} // namespace

namespace {
Tensor on(const Tensor& t, Device device) {
    return t.device() == device ? t : t.to(device);
}
Tensor host(const Tensor& t) {
    return on(t, Device::CPU).contiguous();
}
size_t axis_of(const Tensor& t, int d) {
    if (d < 0)
        d += int(t.ndim());
    if (d < 0 || size_t(d) >= t.ndim())
        throw std::out_of_range("tensor axis");
    return size_t(d);
}
int64_t bound(int64_t k, int64_t n, BoundaryMode mode) {
    if (!n)
        return -1;
    if (mode == BoundaryMode::Clamp)
        return std::clamp(k, int64_t{0}, n - 1);
    if (mode == BoundaryMode::Wrap)
        return (k % n + n) % n;
    return k < 0 ? k + n : k;
}
size_t address(const Tensor& t, std::span<const size_t> coords) {
    if (coords.size() != t.ndim())
        throw std::invalid_argument("coordinate rank mismatch");
    size_t offset = 0;
    for (size_t d = 0; d < t.ndim(); ++d) {
        if (coords[d] >= t.size(d))
            throw std::out_of_range("tensor coordinate");
        offset += coords[d] * t.stride(d);
    }
    return offset;
}
Tensor keys(const Tensor& indices) {
    return is_bool_like(indices.dtype()) ? indices.nonzero().squeeze(1) : indices;
}
Tensor gather_host(const Tensor& src, const Tensor& ids, Tensor out, size_t axis, BoundaryMode mode, bool vector) {
    const auto& shape = out.shape().dims();
    const auto strides = src.shape().strides();
    auto data = src.contiguous();
    auto list = ids.to_vector_int64();
    const size_t bytes = dtype_size(src.dtype());
    for (size_t i = 0; i < out.numel(); ++i) {
        size_t in = 0, n = i;
        bool valid = true;
        for (size_t d = shape.size(); d-- > 0;) {
            int64_t coord = n % shape[d];
            n /= shape[d];
            if (d == axis)
                coord = bound(list[vector ? coord : i], src.size(d), mode);
            if (coord < 0 || size_t(coord) >= src.size(d)) {
                valid = false;
                break;
            }
            in += size_t(coord) * strides[d];
        }
        if (valid)
            std::memcpy(out.ptr<char>() + i * bytes, data.ptr<char>() + in * bytes, bytes);
    }
    return out;
}

Tensor read_indices(const Tensor& src, int dim, const Tensor& idx, BoundaryMode mode, bool vector) {
    const size_t axis = axis_of(src, dim);
    auto shape = vector ? src.shape().dims() : idx.shape().dims();
    if (vector)
        shape[axis] = idx.numel();
    else if (idx.ndim() != src.ndim())
        throw std::invalid_argument("gather rank mismatch");
    ::photara::tensor::StreamScope scope(src.stream());
    // The CUDA gather writes every output element, including invalid indices.
    const bool device_gather = src.device() == Device::CUDA && vector;
    auto out = device_gather ? Tensor::empty(TensorShape(shape), src.device(), src.dtype())
                             : Tensor::zeros(TensorShape(shape), src.device(), src.dtype());
    if (!out.numel())
        return out;
    Tensor ids = on(idx, src.device()).contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (src.device() == Device::Vulkan) {
        if (vector)
            vulkan::index_select_into(src, ids, out, int(axis), int(mode));
        else
            vulkan::gather(src, ids, out, int(axis), int(mode));
        return out;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (src.device() == Device::CUDA) {
        if (!vector)
            cuda::gather(src, ids, out, int(axis), int(mode));
        else
            cuda::index_select_into(src, ids, out, int(axis), int(mode));
        return out;
    }
#endif
    if (src.device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    return gather_host(src, ids, std::move(out), axis, mode, vector);
}
} // namespace
Tensor Tensor::index_select(int d, const Tensor& idx) const {
    return index_select(d, idx, BoundaryMode::Assert);
}
Tensor Tensor::index_select(int d, const Tensor& idx, BoundaryMode mode) const {
    if (idx.ndim() != 1 || (is_bool_like(idx.dtype()) && idx.numel() != size(axis_of(*this, d))))
        return {};
    return read_indices(*this, d, keys(idx), mode, true);
}
void Tensor::index_select_into(Tensor& out, int d, const Tensor& idx, BoundaryMode mode) const {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan && !is_bool_like(idx.dtype()) && out.is_contiguous()) {
        vulkan::index_select_into(*this, on(idx, device()), out, axis_of(*this, d), int(mode));
        return;
    }
#endif
    out.copy_from(index_select(d, idx, mode));
}
Tensor Tensor::gather(int d, const Tensor& idx) const {
    return gather(d, idx, BoundaryMode::Assert);
}
Tensor Tensor::gather(int d, const Tensor& idx, BoundaryMode mode) const {
    return read_indices(*this, d, idx, mode, idx.ndim() == 1);
}
Tensor Tensor::take(const Tensor& idx) const {
    return reshape({-1}).index_select(0, idx.reshape({-1})).reshape(idx.shape());
}
size_t Tensor::count_nonzero() const {
    if (!numel())
        return 0;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::count_nonzero(*this);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::count_nonzero(*this);
#endif
    if (device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    auto bits = ne(0.f);
    return std::count_if(
        bits.ptr<uint8_t>(), bits.ptr<uint8_t>() + numel(), [](auto x) { return x != 0; });
}
Tensor Tensor::nonzero() const {
    if (!numel())
        return empty({0, ndim()}, device(), DataType::Int64);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::nonzero(contiguous());
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::nonzero(*this);
#endif
    if (device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    auto flags = ne(0.f);
    return nonzero_host(flags);
}
std::vector<Tensor> Tensor::nonzero_split() const {
    return {nonzero()};
}
Tensor Tensor::masked_select(const Tensor& mask) const {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::masked_select(*this, mask);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA) {
        return cuda::masked_select(*this, mask);
    }
#endif
    return reshape({-1}).index_select(0, mask.reshape({-1}));
}
Tensor& Tensor::masked_fill_(const Tensor& mask, float value) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan) {
        vulkan::masked_fill(*this, mask, value);
        return *this;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA) {
        cuda::masked_fill(*this, mask, value);
        return *this;
    }
#endif
    return copy_from(where(mask, full_like(*this, value), *this));
}
Tensor Tensor::masked_fill(const Tensor& mask, float value) const {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::masked_fill_copy(*this, mask, value);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::masked_fill_copy(*this, mask, value);
#endif
    auto out = clone();
    out.masked_fill_(mask, value);
    return out;
}
namespace {
void write_indices(
    Tensor& dst,
    int dim,
    const Tensor& indices,
    const Tensor& values,
    ScatterMode mode,
    bool wrap) {
    const auto axis = axis_of(dst, dim);
    auto idx = on(indices, dst.device());
    auto src = on(values, dst.device()).to(dst.dtype());
    const bool vector = idx.ndim() == 1;
    auto dims = vector ? dst.shape().dims() : idx.shape().dims();
    if (vector)
        dims[axis] = idx.numel();
    if (dims.size() != dst.ndim() || src.shape() != TensorShape(dims))
        throw std::invalid_argument("scatter shape mismatch");
    if (!src.numel())
        return;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (dst.device() == Device::Vulkan) {
        vulkan::scatter(dst, idx, src, int(axis), mode, wrap);
        return;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (dst.device() == Device::CUDA) {
        cuda::scatter(dst, idx, src, int(axis), mode, wrap);
        return;
    }
#endif
    if (dst.device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    detail::scatter_host(dst, idx, src, int(axis), mode, wrap);
}
} // namespace

void detail::scatter_host(
    Tensor& dst, const Tensor& idx, const Tensor& values, int axis, ScatterMode mode, bool wrap) {
    if (dst.dtype() == DataType::Float16) {
        auto promoted = dst.to(DataType::Float32);
        scatter_host(promoted, idx, values.to(DataType::Float32), axis, mode, wrap);
        dst.copy_from(promoted.to(dst.dtype()));
        return;
    }
    auto ids = idx.to_vector_int64();
    auto src = values.contiguous();
    const auto& dims = src.shape().dims();
    const bool vector = idx.ndim() == 1;
    auto apply = [&]<class T>() {
        for (size_t i = 0; i < src.numel(); ++i) {
            size_t index = 0, linear = i;
            bool valid = true;
            for (size_t d = dims.size(); d-- > 0;) {
                int64_t c = linear % dims[d];
                linear /= dims[d];
                if (d == static_cast<size_t>(axis)) {
                    c = ids[vector ? size_t(c) : i];
                    if (wrap && c < 0)
                        c += dst.size(d);
                }
                if (c < 0 || size_t(c) >= dst.size(d)) {
                    valid = false;
                    break;
                }
                index += size_t(c) * dst.stride(d);
            }
            if (!valid)
                continue;
            T& x = dst.ptr<T>()[index];
            const T y = src.ptr<T>()[i];
            switch (mode) {
            case ScatterMode::Add:
                x += y;
                break;
            case ScatterMode::Multiply:
                x *= y;
                break;
            case ScatterMode::Max:
                x = std::max(x, y);
                break;
            case ScatterMode::Min:
                x = std::min(x, y);
                break;
            case ScatterMode::None:
                x = y;
                break;
            }
        }
    };
    switch (dst.dtype()) {
    case DataType::Float32:
        apply.template operator()<float>();
        break;
    case DataType::Int32:
        apply.template operator()<int>();
        break;
    case DataType::Int64:
        apply.template operator()<int64_t>();
        break;
    default:
        apply.template operator()<uint8_t>();
        break;
    }
}
namespace {
template <class T>
Tensor import(const std::vector<T>& data, TensorShape shape, Device dev, DataType type) {
    if (data.size() != shape.elements())
        throw std::invalid_argument("tensor input length does not match shape");
    auto out = Tensor::empty(shape, Device::CPU, type);
    if (!data.empty())
        std::memcpy(out.data_ptr(), data.data(), out.bytes());
    return on(out, dev);
}
} // namespace
Tensor& Tensor::scatter_(int d, const Tensor& idx, const Tensor& src, ScatterMode mode) {
    write_indices(*this, d, idx, src, mode, true);
    return *this;
}
Tensor& Tensor::scatter_(int d, const Tensor& idx, float v, ScatterMode mode) {
    auto dims = idx.shape().dims();
    if (idx.ndim() == 1) {
        dims = shape().dims();
        dims[axis_of(*this, d)] = idx.numel();
    }
    return scatter_(d, idx, full(TensorShape(dims), v, device(), dtype()), mode);
}
Tensor& Tensor::index_fill_(int d, const Tensor& idx, float v) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan) {
        vulkan::index_fill(*this, on(idx, device()), v, axis_of(*this, d));
        return *this;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA) {
        cuda::index_fill(*this, idx, v, axis_of(*this, d));
        return *this;
    }
#endif
    return scatter_(d, idx, v, ScatterMode::None);
}
Tensor& Tensor::index_copy_(int d, const Tensor& idx, const Tensor& src) {
    write_indices(*this, d, idx, src, ScatterMode::None, false);
    return *this;
}
Tensor& Tensor::index_add_(int d, const Tensor& idx, const Tensor& src) {
    write_indices(*this, d, idx, src, ScatterMode::Add, false);
    return *this;
}
Tensor& Tensor::index_put_(const Tensor& idx, const Tensor& src) {
    if (idx.ndim() == 1 && src.ndim() == ndim())
        return index_copy_(0, keys(idx), src);
    auto flat = reshape({-1});
    flat.index_copy_(0, keys(idx.reshape({-1})), src.reshape({-1}));
    return copy_from(flat.reshape(shape()));
}
Tensor& Tensor::index_put_(const std::vector<Tensor>& idx, const Tensor& src) {
    if (idx.empty())
        return *this;
    if (idx.size() == 1)
        return index_put_(idx.front(), src);
    if (idx.size() != ndim())
        throw std::invalid_argument("index tuple rank mismatch");
    auto linear = composite::linear_indices(shape(), idx);
    auto flat = reshape({-1});
    flat.index_copy_(0, on(linear.reshape({-1}), device()), src.reshape({-1}));
    return copy_from(flat.reshape(shape()));
}
Tensor& Tensor::append_gather(const Tensor& ids) {
    if (!ids.numel())
        return *this;
    if (!ndim() || ids.numel() > capacity() - std::min(size(0), capacity()))
        throw std::length_error("append exceeds reserved tensor rows");
    return *this = cat({*this, index_select(0, ids)}, 0);
}
Tensor& Tensor::append_zeros(size_t rows) {
    if (!rows)
        return *this;
    if (!ndim() || rows > capacity() - std::min(size(0), capacity()))
        throw std::length_error("append exceeds reserved tensor rows");
    auto dims = shape().dims();
    dims[0] = rows;
    return *this = cat({*this, zeros(TensorShape(dims), device(), dtype())}, 0);
}
Tensor Tensor::from_vector(const std::vector<float>& v, TensorShape s, Device d) {
    return import(v, s, d, DataType::Float32);
}
Tensor Tensor::from_vector(const std::vector<int>& v, TensorShape s, Device d) {
    return import(v, s, d, DataType::Int32);
}
Tensor Tensor::from_vector(const std::vector<bool>& v, TensorShape s, Device d) {
    return import(std::vector<uint8_t>(v.begin(), v.end()), s, d, DataType::Bool);
}
float& Tensor::at(std::initializer_list<size_t> c) {
    if (device() != Device::CPU || dtype() != DataType::Float32)
        throw std::invalid_argument("mutable element reference needs CPU float storage");
    return ptr<float>()[address(*this, c)];
}
float Tensor::at(std::initializer_list<size_t> c) const {
    const auto h = host(*this).to(DataType::Float32);
    return h.ptr<float>()[address(h, c)];
}
bool Tensor::get_bool(std::span<const size_t> c) const {
    const auto h = host(*this).to(DataType::Bool);
    return h.ptr<uint8_t>()[address(h, c)] != 0;
}
void Tensor::set_bool(std::span<const size_t> c, bool v) {
    if (dtype() != DataType::Bool)
        throw std::invalid_argument("set_bool needs a boolean tensor");
    const auto offset = address(*this, c);
    if (device() == Device::CPU) {
        ptr<uint8_t>()[offset] = v;
        return;
    }
    strided_view(TensorShape{1}, {1}, offset).fill_(v ? 1.F : 0.F);
}
bool Tensor::get_bool(std::initializer_list<size_t> c) const {
    return get_bool(std::span<const size_t>(c));
}
void Tensor::set_bool(std::initializer_list<size_t> c, bool v) {
    set_bool(std::span<const size_t>(c), v);
}
TensorIndexer Tensor::operator[](const Tensor& idx) {
    return {this, {idx}};
}
TensorIndexer Tensor::operator[](const std::vector<Tensor>& idx) {
    return {this, idx};
}
MaskedTensorProxy Tensor::operator[](const Tensor& mask) const {
    return {this, mask};
}
MaskedTensorProxy::operator Tensor() const {
    return tensor_->index_select(0, mask_);
}
void MaskedTensorProxy::operator=(float v) {
    const_cast<Tensor*>(tensor_)->masked_fill_(mask_, v);
}
void MaskedTensorProxy::operator=(const Tensor& src) {
    auto data = tensor_->reshape({-1});
    data.index_copy_(0, keys(mask_.reshape({-1})), src.reshape({-1}));
    const_cast<Tensor*>(tensor_)->copy_from(data.reshape(tensor_->shape()));
}
TensorIndexer::operator Tensor() const {
    if (indices_.size() != 1)
        return {};
    const auto& idx = indices_.front();
    return idx.ndim() == 1 ? tensor_->index_select(0, idx) : tensor_->take(idx);
}
void TensorIndexer::operator=(const Tensor& src) {
    if (indices_.size() == 1 && is_bool_like(indices_[0].dtype())) {
        MaskedTensorProxy mask(tensor_, indices_[0]);
        mask = src;
    } else
        tensor_->index_put_(indices_, src);
}
void TensorIndexer::operator=(float v) {
    if (indices_.size() == 1 && is_bool_like(indices_[0].dtype()))
        tensor_->masked_fill_(indices_[0], v);
    else if (indices_.size() == 1)
        tensor_->index_fill_(0, indices_[0], v);
    else if (!indices_.empty())
        tensor_->index_put_(
            indices_, Tensor::full(indices_[0].shape(), v, tensor_->device(), tensor_->dtype()));
}
Tensor Tensor::logical_not() const {
    return pointwise(vulkan::ElementwiseOp::Not);
}

Tensor Tensor::logical_and(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::And, &rhs);
}
Tensor Tensor::logical_or(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Or, &rhs);
}
Tensor Tensor::logical_xor(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Xor, &rhs);
}
Tensor Tensor::eq(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Eq, &rhs);
}
Tensor Tensor::ne(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Ne, &rhs);
}
Tensor Tensor::lt(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Lt, &rhs);
}
Tensor Tensor::le(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Le, &rhs);
}
Tensor Tensor::gt(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Gt, &rhs);
}
Tensor Tensor::ge(const Tensor& rhs) const {
    return pointwise(vulkan::ElementwiseOp::Ge, &rhs);
}

} // namespace photara_tensor
