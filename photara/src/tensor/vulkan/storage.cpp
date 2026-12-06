#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

Tensor TensorStorage::empty(const TensorShape& shape, DataType dtype, std::size_t dim0_capacity) {
    const std::size_t elem = dtype_size(dtype);
    const std::size_t logical = shape.elements();
    std::size_t row = 1;
    if (shape.rank() > 0) {
        for (std::size_t i = 1; i < shape.rank(); ++i) {
            row *= shape[i];
        }
    }
    const std::size_t capacity = dim0_capacity == 0 && shape.rank() > 0 ? shape[0] : dim0_capacity;
    const std::size_t bytes = std::max(logical * elem, capacity * row * elem);
    auto buffer = Context::get().alloc(bytes == 0 ? 16 : bytes);
    return Tensor::from_external_owner(
        buffer.get(), shape, Device::Vulkan, dtype, std::shared_ptr<void>(buffer), capacity,
        nullptr, "vulkan");
}

Tensor TensorStorage::alias(const Tensor& source, TensorShape shape, std::size_t logical_dim0) {
    Tensor result = source;
    result.shape_ = std::move(shape);
    result.strides_ = result.shape_.strides();
    result.storage_offset_ = 0;
    result.is_contiguous_ = true;
    result.is_view_ = false;
    result.state_ = std::make_shared<Tensor::TensorState>(*source.state_);
    result.state_->capacity = source.capacity();
    result.state_->logical_size = logical_dim0;
    result.id_ = Tensor::next_id_++;
    return result;
}

bool is_vulkan_tensor(const Tensor& tensor) {
    return tensor.device() == Device::Vulkan;
}

BufferView buffer_view(const Tensor& tensor) {
    if (!is_vulkan_tensor(tensor))
        throw std::invalid_argument("buffer_view requires a Vulkan tensor");
    Buffer& buffer = buffer_of(tensor);
    return {
        buffer.handle(), static_cast<VkDeviceSize>(byte_offset(tensor)),
        static_cast<VkDeviceSize>(tensor.bytes())};
}

namespace {

enum class StridedCopyMode : std::uint32_t { Pack, Unpack, Fill };
constexpr std::size_t strided_shader_rank = 8;

void dispatch_strided_copy(
    const Tensor& layout, const Tensor* src, Tensor& dst, StridedCopyMode mode,
    float value = 0.0F) {
    struct Push {
        std::uint32_t count;
        std::uint32_t rank;
        std::uint32_t elem_size;
        std::uint32_t strided_offset;
        std::uint32_t packed_offset;
        std::uint32_t mode;
        std::uint32_t fill_bits;
        std::uint32_t dtype;
        std::uint32_t shape[strided_shader_rank];
        std::uint32_t stride[strided_shader_rank];
    } push{};
    static_assert(sizeof(push) == 96);
    push.count = u32(layout.numel());
    push.rank = u32(layout.ndim());
    push.elem_size = u32(dtype_size(layout.dtype()));
    push.strided_offset = u32(layout.storage_offset());
    if (mode == StridedCopyMode::Pack)
        push.packed_offset = u32(dst.storage_offset());
    else if (mode == StridedCopyMode::Unpack)
        push.packed_offset = u32(src->storage_offset());
    push.mode = static_cast<std::uint32_t>(mode);
    push.dtype = static_cast<std::uint32_t>(layout.dtype());
    std::memcpy(&push.fill_bits, &value, sizeof(value));
    for (std::size_t i = 0; i < layout.ndim(); ++i) {
        push.shape[i] = u32(layout.size(i));
        push.stride[i] = u32(layout.stride(i));
    }
    std::array<BufferBinding, 2> bindings{src ? bind(*src) : dummy_binding(), bind(dst)};
    Context::get().dispatch(
        ShaderId::StridedCopy, bindings, &push, sizeof(push), groups_for(layout.numel()));
}

std::vector<std::byte> download_strided_storage(const Tensor& layout) {
    std::size_t span = 1;
    for (std::size_t i = 0; i < layout.ndim(); ++i)
        span += (layout.size(i) - 1) * layout.stride(i);
    std::vector<std::byte> raw(span * dtype_size(layout.dtype()));
    download(layout, raw.data(), raw.size());
    return raw;
}

std::size_t strided_offset(const Tensor& layout, std::size_t index) {
    std::size_t offset = 0;
    for (std::size_t axis = layout.ndim(); axis-- > 0;) {
        offset += (index % layout.size(axis)) * layout.stride(axis);
        index /= layout.size(axis);
    }
    return offset;
}

} // namespace

void fill(Tensor& tensor, float value) {
    if (!tensor.is_valid() || tensor.numel() == 0)
        return;
    if (!tensor.is_contiguous()) {
        if (tensor.ndim() <= strided_shader_rank) {
            dispatch_strided_copy(tensor, nullptr, tensor, StridedCopyMode::Fill, value);
        } else {
            auto raw = download_strided_storage(tensor);
            const auto scalar = Tensor::full({1}, value, Device::CPU, tensor.dtype());
            const auto elem = dtype_size(tensor.dtype());
            for (std::size_t i = 0; i < tensor.numel(); ++i)
                std::memcpy(raw.data() + strided_offset(tensor, i) * elem, scalar.data_ptr(), elem);
            upload(tensor, raw.data(), raw.size());
        }
        return;
    }
    const bool aligned = byte_offset(tensor) % 4 == 0 && tensor.bytes() % 4 == 0;
    if (value == 0.0F && aligned) {
        Context::get().fill_zero(buffer_of(tensor), byte_offset(tensor), tensor.bytes());
        return;
    }
    dispatch_elementwise(
        ElementwiseOp::Fill, tensor.numel(), nullptr, nullptr, nullptr, tensor, value, 0.0F);
}

void copy_same_layout(Tensor& dst, const Tensor& src) {
    if (!dst.numel())
        return;
    if (dst.is_contiguous()) {
        Context::get().copy(
            buffer_of(dst), byte_offset(dst), buffer_of(src), byte_offset(src), src.bytes());
    } else if (dst.ndim() <= strided_shader_rank) {
        dispatch_strided_copy(dst, &src, dst, StridedCopyMode::Unpack);
    } else {
        auto raw = download_strided_storage(dst);
        const auto packed = src.cpu();
        const auto elem = dtype_size(dst.dtype());
        for (std::size_t i = 0; i < dst.numel(); ++i)
            std::memcpy(raw.data() + strided_offset(dst, i) * elem, packed.ptr<char>() + i * elem, elem);
        upload(dst, raw.data(), raw.size());
    }
}

Tensor transfer(const Tensor& src, Device target) {
    if (src.numel() && src.device() != Device::CPU && target != Device::CPU)
        return src.cpu().to(target, ::photara::tensor::current_stream());

    auto out = Tensor::empty(src.shape(), target, src.dtype());
    if (!src.numel())
        return out;
    if (target == Device::CPU)
        download(src, out.data_ptr(), src.bytes());
    else
        upload(out, src.data_ptr(), src.bytes());
    return out;
}

void upload(Tensor& dst, const void* data, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    Context::get().upload(buffer_of(dst), byte_offset(dst), data, bytes);
}

void upload_async(Tensor& dst, const void* data, std::size_t bytes) {
    if (bytes == 0)
        return;
    if (bytes > dst.bytes())
        throw std::invalid_argument("Vulkan asynchronous upload exceeds the destination tensor");
    Context::get().upload_async(buffer_of(dst), byte_offset(dst), data, bytes);
}

void download(const Tensor& src, void* data, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    Context::get().download(buffer_of(src), byte_offset(src), data, bytes);
}

Tensor convert(const Tensor& src, DataType dtype) {
    Tensor input = prepared(src);
    Tensor out = TensorStorage::empty(input.shape(), dtype, input.capacity());
    if (input.numel() == 0) {
        return out;
    }
    dispatch_elementwise(
        ElementwiseOp::Convert, input.numel(), &input, nullptr, nullptr, out, 0.0F, 0.0F);
    return out;
}

Tensor make_contiguous(const Tensor& src) {
    if (src.is_contiguous()) {
        return src;
    }
    Tensor out = TensorStorage::empty(src.shape(), src.dtype());
    if (src.numel() == 0) {
        return out;
    }
    if (src.ndim() <= strided_shader_rank) {
        dispatch_strided_copy(src, &src, out, StridedCopyMode::Pack);
    } else {
        const auto raw = download_strided_storage(src);
        const auto elem = dtype_size(src.dtype());
        std::vector<std::byte> packed(src.bytes());
        for (std::size_t i = 0; i < src.numel(); ++i)
            std::memcpy(packed.data() + i * elem, raw.data() + strided_offset(src, i) * elem, elem);
        upload(out, packed.data(), packed.size());
    }
    return out;
}

} // namespace photara_tensor::vulkan
