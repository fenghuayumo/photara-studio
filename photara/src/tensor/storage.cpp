#include "core/logging.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/device_storage.hpp"
#include "photara_tensor/device_scratch.hpp"
#include "photara_tensor/profile.hpp"
#include "photara_tensor/stream.hpp"
#include "cuda_fill.hpp"
#include "cuda_selection.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

namespace photara_tensor {
namespace {
struct Counters {
    std::atomic<size_t> live{}, total{};
};
std::array<Counters, 2> counters;
void check(cudaError_t code) {
    if (code != cudaSuccess)
        throw TensorError(cudaGetErrorString(code));
}
size_t offset_at(size_t i, const Tensor& t) {
    size_t offset = 0;
    for (size_t d = t.ndim(); d-- > 0;) {
        offset += i % t.size(d) * t.stride(d);
        i /= t.size(d);
    }
    return offset;
}
void cuda_layout(const Tensor& layout, const void* src, void* dst, bool scatter) {
    const auto& dims = layout.shape().dims();
    const auto& strides = layout.strides();
    const auto stream = layout.stream();
    if (dims.size() <= 4) {
        auto launch = scatter ? tensor_ops::launch_strided_scatter_immediate
                              : tensor_ops::launch_strided_copy_immediate;
        launch(src, dst, dims, strides, layout.numel(), layout.dtype(), stream);
    } else {
        ::photara::tensor::DeviceScratch<size_t> shape(dims.size(), stream),
            steps(dims.size(), stream);
        auto bytes = dims.size() * sizeof(size_t);
        check(cudaMemcpyAsync(shape.get(), dims.data(), bytes, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(steps.get(), strides.data(), bytes, cudaMemcpyHostToDevice, stream));
        auto launch =
            scatter ? tensor_ops::launch_strided_scatter : tensor_ops::launch_strided_copy;
        launch(
            src, dst, shape.get(), steps.get(), dims.size(), layout.numel(), layout.dtype(),
            stream);
    }
}
template <class Callback> void numeric_type(DataType type, Callback&& fn) {
    switch (type) {
    case DataType::Bool:
    case DataType::UInt8:
        fn.template operator()<uint8_t>();
        break;
    case DataType::Int32:
        fn.template operator()<int32_t>();
        break;
    case DataType::Int64:
        fn.template operator()<int64_t>();
        break;
    case DataType::Float16:
        fn.template operator()<Half>();
        break;
    case DataType::Float32:
        fn.template operator()<float>();
        break;
    }
}
} // namespace
std::atomic<size_t> Tensor::next_id_{1};
Tensor::Tensor(void* address, TensorShape shape, Device device, DataType dtype)
    : data_(address), shape_(std::move(shape)), strides_(shape_.strides()), device_(device),
      dtype_(dtype), is_view_(true), id_(next_id_++) {
}
Tensor::Tensor(const Tensor& rhs) {
    data_ = rhs.data_;
    data_owner_ = rhs.data_owner_;
    shape_ = rhs.shape_;
    strides_ = rhs.strides_;
    storage_offset_ = rhs.storage_offset_;
    is_contiguous_ = rhs.is_contiguous_;
    device_ = rhs.device_;
    dtype_ = rhs.dtype_;
    is_view_ = rhs.is_view_;
    storage_meta_ = rhs.storage_meta_;
    view_generation_snapshot_ = rhs.view_generation_snapshot_;
    *state_ = *rhs.state_;
    id_ = next_id_++;
}
void Tensor::swap_storage(Tensor& rhs) noexcept {
    using std::swap;
    swap(state_, rhs.state_);
    swap(storage_meta_, rhs.storage_meta_);
    swap(data_owner_, rhs.data_owner_);
    swap(shape_, rhs.shape_);
    swap(strides_, rhs.strides_);
    swap(data_, rhs.data_);
    swap(is_contiguous_, rhs.is_contiguous_);
    swap(is_view_, rhs.is_view_);
    swap(id_, rhs.id_);
    swap(storage_offset_, rhs.storage_offset_);
    swap(view_generation_snapshot_, rhs.view_generation_snapshot_);
    swap(device_, rhs.device_);
    swap(dtype_, rhs.dtype_);
}
Tensor::Tensor(Tensor&& rhs) noexcept {
    swap_storage(rhs);
}
Tensor& Tensor::operator=(const Tensor& rhs) {
    if (this == &rhs)
        return *this;
    if (is_view_ && rhs.is_valid() && shape() == rhs.shape() && dtype() == rhs.dtype())
        return copy_from(rhs);
    Tensor replacement(rhs);
    swap_storage(replacement);
    return *this;
}
Tensor& Tensor::operator=(Tensor&& rhs) {
    if (this == &rhs)
        return *this;
    if (is_view_ && rhs.is_valid() && shape() == rhs.shape() && dtype() == rhs.dtype())
        return copy_from(rhs);
    Tensor replacement(std::move(rhs));
    swap_storage(replacement);
    return *this;
}
Tensor::~Tensor() = default;
size_t Tensor::storage_allocation_bytes(const TensorShape& shape, size_t cap, DataType dtype) {
    size_t n = dtype_size(dtype);
    for (size_t d = 0; d < shape.rank(); ++d)
        n *= d == 0 ? std::max(shape[0], cap) : shape[d];
    return n;
}
void Tensor::record_storage_allocation(StorageAccountingKind k, size_t bytes) {
    auto& c = counters[size_t(k)];
    c.live += bytes;
    c.total += bytes;
}
void Tensor::record_storage_deallocation(StorageAccountingKind k, size_t bytes) {
    counters[size_t(k)].live -= bytes;
}
std::string Tensor::storage_memory_summary() {
    return std::format(
        "CUDA live bytes {}, Vulkan external live bytes {} ({} allocated)",
        ::photara::tensor::device_bytes_in_use(), counters[1].live.load(),
        counters[1].total.load());
}
void Tensor::log_storage_memory(std::string_view label) {
    photara::core::Logger::instance().info(label, ' ', storage_memory_summary());
}
void Tensor::print_memory_pool_stats() {
    log_storage_memory();
}
void Tensor::trim_memory_pool() {
    ::photara::tensor::trim_device_storage();
}
void Tensor::shutdown_memory_pool() {
    trim_memory_pool();
}
void Tensor::set_memory_pool_iteration(int) {
}
void Tensor::relabel_allocation_for_profiler() {
    if (device() == Device::CUDA)
        VramProfiler::instance().relabelAllocation(data_, name());
}

Tensor Tensor::contiguous() const {
    if (!is_valid() || is_contiguous())
        return *this;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::make_contiguous(*this);
#endif
    ::photara::tensor::StreamScope scope(stream());
    auto out = empty(shape(), device(), dtype());
    if (device() == Device::CUDA)
        cuda_layout(*this, data_ptr(), out.data_ptr(), false);
    else {
        const size_t unit = dtype_size(dtype());
        for (size_t i = 0; i < numel(); ++i)
            std::memcpy(out.ptr<char>() + i * unit, ptr<char>() + offset_at(i, *this) * unit, unit);
    }
    return out;
}
Tensor Tensor::clone() const {
    if (!is_valid())
        return {};
    if (!is_contiguous())
        return contiguous();
    ::photara::tensor::StreamScope scope(stream());
    auto out = empty(shape(), device(), dtype());
    out.copy_from(*this);
    return out;
}
Tensor Tensor::to(Device target, cudaStream_t selected) const {
    if (!is_valid())
        return {};
    if (target == device())
        return clone();
    if (!is_contiguous())
        return contiguous().to(target, selected);
    if (!selected)
        selected = stream();
    ::photara::tensor::StreamScope scope(selected);
    auto out = empty(shape(), target, dtype());
    if (!numel())
        return out;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan || target == Device::Vulkan) {
        if (target == Device::CPU)
            vulkan::download(*this, out.data_ptr(), bytes());
        else if (device() == Device::CPU)
            vulkan::upload(out, data_ptr(), bytes());
        else
            return cpu().to(target, selected);
        return out;
    }
#endif
    ::photara::tensor::wait_for_producer(selected, stream());
    auto direction = target == Device::CPU ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    check(cudaMemcpyAsync(out.data_ptr(), data_ptr(), bytes(), direction, selected));
    check(cudaStreamSynchronize(selected));
    return out;
}
Tensor Tensor::to(DataType target) const {
    if (!is_valid() || target == dtype())
        return *this;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::convert(*this, target);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA &&
        ((dtype() == DataType::Int32 && target == DataType::Int64) ||
         (dtype() == DataType::Int64 && target == DataType::Int32))) {
        auto in = contiguous();
        ::photara::tensor::StreamScope scope(in.stream());
        auto out = empty(shape(), device(), target);
        ::photara::tensor::convert_indices_cuda(in, out);
        return out;
    }
#endif
    if (device() != Device::CPU)
        return cpu().to(target).to(device(), stream());
    auto in = contiguous();
    auto out = empty(shape(), device(), target);
    numeric_type(dtype(), [&]<class Src>() {
        numeric_type(target, [&]<class Dst>() {
            for (size_t i = 0; i < numel(); ++i) {
                auto x = in.ptr<Src>()[i];
                if constexpr (std::is_same_v<Src, Half>)
                    out.ptr<Dst>()[i] =
                        static_cast<Dst>(target == DataType::Bool ? float(x) != 0 : float(x));
                else if constexpr (std::is_same_v<Dst, Half>)
                    out.ptr<Dst>()[i] = Half(static_cast<float>(x));
                else
                    out.ptr<Dst>()[i] =
                        target == DataType::Bool ? static_cast<Dst>(x != 0) : static_cast<Dst>(x);
            }
        });
    });
    return out;
}
Tensor& Tensor::copy_from(const Tensor& rhs) {
    if (this == &rhs || !rhs.is_valid() || !is_valid())
        return *this;
    if (shape() != rhs.shape())
        throw TensorError("copy shape mismatch");
    if (!numel())
        return *this;
    if (device() != rhs.device())
        return copy_from(rhs.to(device(), stream()));
    if (dtype() != rhs.dtype())
        return copy_from(rhs.to(dtype()));
    if (data_ == rhs.data_) {
        if (storage_offset() == rhs.storage_offset() && strides() == rhs.strides())
            return *this;
        return copy_from(rhs.clone());
    }
    auto src = rhs.contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan) {
        if (is_contiguous())
            vulkan::copy_same_layout(*this, src);
        else {
            size_t span = 1;
            for (size_t d = 0; d < ndim(); ++d)
                span += (size(d) - 1) * stride(d);
            auto storage = strided_view(TensorShape{span}, {1}, 0);
            auto host = storage.cpu();
            auto view = host.strided_view(shape(), strides(), 0);
            view.copy_from(src.cpu());
            vulkan::upload(storage, host.data_ptr(), host.bytes());
        }
        return *this;
    }
#endif
    if (device() == Device::CUDA) {
        ::photara::tensor::wait_for_producer(stream(), src.stream());
        if (is_contiguous())
            check(cudaMemcpyAsync(
                data_ptr(), src.data_ptr(), bytes(), cudaMemcpyDeviceToDevice, stream()));
        else
            cuda_layout(*this, src.data_ptr(), data_ptr(), true);
        // src may be a temporary allocated on another stream.
        ::photara::tensor::wait_for_producer(src.stream(), stream());
    } else if (is_contiguous())
        std::memmove(data_ptr(), src.data_ptr(), bytes());
    else {
        const size_t unit = dtype_size(dtype());
        for (size_t i = 0; i < numel(); ++i)
            std::memcpy(ptr<char>() + offset_at(i, *this) * unit, src.ptr<char>() + i * unit, unit);
    }
    return *this;
}
Tensor& Tensor::fill_(float value, cudaStream_t selected) {
    if (!numel())
        return *this;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan) {
        vulkan::fill(*this, value);
        return *this;
    }
#endif
    if (device() == Device::CUDA) {
        if (!value && is_contiguous()) {
            check(cudaMemsetAsync(data_ptr(), 0, bytes(), selected));
            return *this;
        }
#ifndef PHOTARA_TENSOR_NO_CUDA
        if (is_contiguous()) {
            ::photara::tensor::fill_contiguous_cuda(*this, value, stream());
            return *this;
        }
        ::photara::tensor::StreamScope scope(stream());
        auto dense = full(shape(), value, device(), dtype());
        return copy_from(dense);
#else
        throw TensorError("CUDA backend unavailable");
#endif
    }
    numeric_type(dtype(), [&]<class T>() {
        const T x = static_cast<T>(dtype() == DataType::Bool ? value != 0 : value);
        if (is_contiguous())
            std::fill_n(ptr<T>(), numel(), x);
        else
            for (size_t i = 0; i < numel(); ++i)
                ptr<T>()[offset_at(i, *this)] = x;
    });
    return *this;
}
Tensor& Tensor::fill_(float x) {
    return fill_(x, stream());
}
Tensor& Tensor::zero_() {
    return fill_(0);
}
Tensor Tensor::zeros_direct(TensorShape shape, size_t cap, Device dev, DataType type) {
    if (shape.rank())
        cap = std::max(cap, shape[0]);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (dev == Device::Vulkan) {
        auto out = vulkan::TensorStorage::empty(shape, type, cap);
        out.zero_();
        return out;
    }
#endif
    auto dims = shape.dims();
    if (!dims.empty())
        dims[0] = cap;
    auto out = zeros(TensorShape(dims), dev, type);
    out.shape_ = shape;
    out.strides_ = shape.strides();
    out.state_->capacity = cap;
    out.state_->logical_size = shape.rank() ? shape[0] : 0;
    return out;
}
void Tensor::reserve(size_t cap) {
    if (!owns_memory() || is_view() || !ndim())
        throw TensorError("reserve requires an owning tensor with rows");
    if (cap <= capacity()) {
        state_->logical_size = size(0);
        return;
    }
    if (has_external_storage())
        throw TensorError("cannot resize external tensor storage");
    auto out = zeros_direct(shape(), cap, device(), dtype());
    out.copy_from(*this);
    out.set_name(name());
    bump_storage_generation();
    swap_storage(out);
}
} // namespace photara_tensor
