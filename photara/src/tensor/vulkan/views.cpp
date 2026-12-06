#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

Tensor broadcast_to(const Tensor& src, const TensorShape& target) {
    if (target.rank() > 8) {
        throw std::invalid_argument("Vulkan broadcast supports rank <= 8");
    }
    if (src.shape() == target) {
        return src.clone();
    }
    Tensor input = prepared(src);
    Tensor out = TensorStorage::empty(target, input.dtype());
    if (out.numel() == 0) {
        return out;
    }
    struct Push {
        std::uint32_t count;
        std::uint32_t rank;
        std::uint32_t elem_size;
        std::uint32_t src_offset_elems;
        std::uint32_t dst_offset_elems;
        std::uint32_t mode;
        std::uint32_t fill_bits;
        std::uint32_t dtype;
        std::uint32_t shape[8];
        std::uint32_t stride[8];
    } push{};
    static_assert(sizeof(push) == 96);
    push.count = u32(out.numel());
    push.rank = u32(target.rank());
    push.elem_size = u32(dtype_size(input.dtype()));
    push.src_offset_elems = u32(input.storage_offset());
    push.dtype = static_cast<std::uint32_t>(input.dtype());
    const std::size_t leading = target.rank() - input.ndim();
    for (std::size_t axis = 0; axis < target.rank(); ++axis) {
        push.shape[axis] = u32(target[axis]);
        if (axis < leading) {
            push.stride[axis] = 0;
            continue;
        }
        const std::size_t src_axis = axis - leading;
        push.stride[axis] =
            input.size(src_axis) == 1 && target[axis] != 1 ? 0U : u32(input.stride(src_axis));
    }
    std::array<BufferBinding, 2> bindings{bind(input), bind(out)};
    Context::get().dispatch(
        ShaderId::StridedCopy, bindings, &push, sizeof(push), groups_for(out.numel()));
    return out;
}

void cat_dim0_into(Tensor& dst, const std::vector<Tensor>& tensors, std::size_t first_rows) {
    auto& ctx = Context::get();
    const std::size_t elem = dtype_size(dst.dtype());
    std::size_t row = 1;
    if (dst.ndim() > 0) {
        for (std::size_t i = 1; i < dst.ndim(); ++i) {
            row *= dst.size(i);
        }
    }
    std::size_t offset = byte_offset(dst) + first_rows * row * elem;
    const std::size_t start = first_rows == 0 ? 0 : 1;
    for (std::size_t i = start; i < tensors.size(); ++i) {
        Tensor src = prepared(tensors[i]);
        ctx.copy(buffer_of(dst), offset, buffer_of(src), byte_offset(src), src.bytes());
        offset += src.bytes();
    }
}

void cat_along(Tensor& dst, const std::vector<Tensor>& tensors, int dim) {
    if (tensors.empty() || dst.numel() == 0)
        return;
    auto& ctx = Context::get();
    std::vector<Tensor> inputs;
    inputs.reserve(tensors.size());
    std::size_t packed_bytes = 0;
    for (const Tensor& tensor : tensors) {
        inputs.push_back(prepared(tensor));
        packed_bytes += inputs.back().bytes();
    }
    auto packed = ctx.alloc(std::max<std::size_t>(packed_bytes, 16));
    std::vector<std::uint32_t> metadata(inputs.size() * 2);
    std::size_t packed_offset = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        ctx.copy(
            *packed, packed_offset, buffer_of(inputs[i]), byte_offset(inputs[i]),
            inputs[i].bytes());
        metadata[i * 2] = u32(packed_offset);
        metadata[i * 2 + 1] = u32(inputs[i].size(static_cast<std::size_t>(dim)));
        packed_offset += inputs[i].bytes();
    }
    auto meta = ctx.alloc(std::max<std::size_t>(metadata.size() * sizeof(std::uint32_t), 16));
    ctx.upload(*meta, 0, metadata.data(), metadata.size() * sizeof(std::uint32_t));
    std::size_t outer = 1;
    std::size_t inner = 1;
    for (int axis = 0; axis < dim; ++axis)
        outer *= dst.size(static_cast<std::size_t>(axis));
    for (std::size_t axis = static_cast<std::size_t>(dim) + 1; axis < dst.ndim(); ++axis)
        inner *= dst.size(axis);
    struct Push {
        std::uint32_t count, outer, inner, n_tensors, elem_size, dst_offset;
    } push{u32(dst.numel()),
           u32(outer),
           u32(inner),
           u32(inputs.size()),
           u32(dtype_size(dst.dtype())),
           u32(byte_offset(dst))};
    std::array<BufferBinding, 3> bindings{packed->binding(), bind(dst), meta->binding()};
    ctx.dispatch(ShaderId::Cat, bindings, &push, sizeof(push), groups_for(dst.numel()));
}

} // namespace photara_tensor::vulkan
