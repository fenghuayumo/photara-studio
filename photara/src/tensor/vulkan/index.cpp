#include "dispatch.hpp"
#include "../index_host.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

void index_select_into(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode) {
    Tensor input = prepared(src);
    Tensor idx = prepared(indices);
    std::size_t outer = 1;
    std::size_t inner = 1;
    for (int i = 0; i < dim; ++i) {
        outer *= input.size(static_cast<std::size_t>(i));
    }
    for (std::size_t i = static_cast<std::size_t>(dim) + 1; i < input.ndim(); ++i) {
        inner *= input.size(i);
    }
    struct Push {
        std::uint32_t outer;
        std::uint32_t dim_size;
        std::uint32_t inner;
        std::uint32_t n_indices;
        std::uint32_t elem_size;
        std::uint32_t src_offset;
        std::uint32_t dst_offset;
        std::uint32_t idx_offset;
        std::uint32_t idx_is_i64;
        std::uint32_t mode;
    } push{};
    push.outer = u32(outer);
    push.dim_size = u32(input.size(static_cast<std::size_t>(dim)));
    push.inner = u32(std::max<std::size_t>(inner, 1));
    push.n_indices = u32(idx.numel());
    push.elem_size = u32(dtype_size(input.dtype()));
    push.src_offset = u32(byte_offset(input));
    push.dst_offset = u32(byte_offset(out));
    push.idx_offset = u32(byte_offset(idx));
    push.idx_is_i64 = idx.dtype() == DataType::Int64 ? 1U : 0U;
    push.mode = static_cast<std::uint32_t>(mode);
    const std::size_t total = outer * idx.numel() * std::max<std::size_t>(inner, 1);
    std::array<BufferBinding, 3> bindings{bind(input), bind(idx), bind(out)};
    Context::get().dispatch(
        ShaderId::IndexSelect, bindings, &push, sizeof(push), groups_for(total));
}

void index_fill(Tensor& dst, const Tensor& indices, float value, int dim) {
    if (!dst.is_contiguous()) {
        dst.scatter_(dim, indices, value, ScatterMode::None);
        return;
    }
    Tensor idx = prepared(indices);
    std::size_t outer = 1;
    std::size_t inner = 1;
    for (int axis = 0; axis < dim; ++axis) {
        outer *= dst.size(static_cast<std::size_t>(axis));
    }
    for (std::size_t axis = static_cast<std::size_t>(dim) + 1; axis < dst.ndim(); ++axis) {
        inner *= dst.size(axis);
    }
    struct Push {
        std::uint32_t n_indices;
        std::uint32_t outer;
        std::uint32_t dim_size;
        std::uint32_t inner;
        std::uint32_t elem_size;
        std::uint32_t dst_offset;
        std::uint32_t idx_offset;
        std::uint32_t idx_is_i64;
        std::uint32_t dtype;
        std::uint32_t value_bits;
    } push{};
    static_assert(sizeof(push) == 40);
    push.n_indices = u32(idx.numel());
    push.outer = u32(outer);
    push.dim_size = u32(dst.size(static_cast<std::size_t>(dim)));
    push.inner = u32(inner);
    push.elem_size = u32(dtype_size(dst.dtype()));
    push.dst_offset = u32(byte_offset(dst));
    push.idx_offset = u32(byte_offset(idx));
    push.idx_is_i64 = idx.dtype() == DataType::Int64 ? 1U : 0U;
    push.dtype = static_cast<std::uint32_t>(dst.dtype());
    std::memcpy(&push.value_bits, &value, sizeof(value));
    std::array<BufferBinding, 2> bindings{bind(dst), bind(idx)};
    Context::get().dispatch(
        ShaderId::IndexFill, bindings, &push, sizeof(push),
        groups_for(outer * idx.numel() * inner));
}

void scatter(
    Tensor& dst,
    const Tensor& indices,
    const Tensor& src,
    int dim,
    bool accumulate,
    bool wrap_negative) {
    Tensor idx = prepared(indices);
    Tensor values = prepared(src);
    std::size_t outer = 1;
    std::size_t inner = 1;
    for (int axis = 0; axis < dim; ++axis)
        outer *= dst.size(static_cast<std::size_t>(axis));
    for (std::size_t axis = static_cast<std::size_t>(dim) + 1; axis < dst.ndim(); ++axis)
        inner *= dst.size(axis);
    struct Push {
        std::uint32_t op, outer, dim_size, inner, n_indices, elem_size;
        std::uint32_t src_offset, dst_offset, idx_offset, idx_is_i64, dtype, wrap;
    } push{};
    static_assert(sizeof(push) == 48);
    push.op = accumulate ? 1U : 0U;
    push.outer = u32(outer);
    push.dim_size = u32(dst.size(static_cast<std::size_t>(dim)));
    push.inner = u32(inner);
    push.n_indices = u32(idx.numel());
    push.elem_size = u32(dtype_size(dst.dtype()));
    push.src_offset = u32(byte_offset(values));
    push.dst_offset = u32(byte_offset(dst));
    push.idx_offset = u32(byte_offset(idx));
    push.idx_is_i64 = idx.dtype() == DataType::Int64 ? 1U : 0U;
    push.dtype = static_cast<std::uint32_t>(dst.dtype());
    push.wrap = wrap_negative ? 1U : 0U;
    std::array<BufferBinding, 3> bindings{bind(values), bind(idx), bind(dst)};
    Context::get().dispatch(
        ShaderId::Scatter, bindings, &push, sizeof(push), groups_for(outer * idx.numel() * inner));
}

void scatter(
    Tensor& dst, const Tensor& indices, const Tensor& src, int dim, ScatterMode mode,
    bool wrap_negative) {
    const bool native_add = mode == ScatterMode::Add &&
                            (dst.dtype() == DataType::Float32 || dst.dtype() == DataType::Int32);
    const bool native_indices =
        indices.dtype() == DataType::Int32 || indices.dtype() == DataType::Int64;
    if (dst.is_contiguous() && indices.ndim() == 1 && native_indices &&
        (mode == ScatterMode::None || native_add)) {
        scatter(dst, indices, src, dim, native_add, wrap_negative);
        return;
    }
    auto host = dst.cpu();
    photara_tensor::detail::scatter_host(host, indices.cpu(), src.cpu(), dim, mode, wrap_negative);
    dst.copy_from(host);
}

void gather(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode) {
    if (src.ndim() > 8 || indices.ndim() > 8) {
        throw std::runtime_error("Vulkan gather supports rank <= 8");
    }
    if (out.numel() == 0)
        return;
    Tensor input = prepared(src);
    Tensor idx = prepared(indices);
    struct Push {
        std::uint32_t rank;
        std::uint32_t dim;
        std::uint32_t count;
        std::uint32_t mode;
        std::uint32_t elem_size;
        std::uint32_t src_offset;
        std::uint32_t dst_offset;
        std::uint32_t idx_offset;
        std::uint32_t idx_is_i64;
        std::uint32_t idx_rank;
        std::uint32_t src_shape[8];
        std::uint32_t idx_shape[8];
    } push{};
    static_assert(sizeof(push) == 104);
    push.rank = u32(input.ndim());
    push.dim = u32(static_cast<std::size_t>(dim));
    push.count = u32(out.numel());
    push.mode = static_cast<std::uint32_t>(mode);
    push.elem_size = u32(dtype_size(input.dtype()));
    push.src_offset = u32(byte_offset(input));
    push.dst_offset = u32(byte_offset(out));
    push.idx_offset = u32(byte_offset(idx));
    push.idx_is_i64 = idx.dtype() == DataType::Int64 ? 1U : 0U;
    push.idx_rank = u32(idx.ndim());
    for (std::size_t axis = 0; axis < input.ndim() && axis < 8; ++axis) {
        push.src_shape[axis] = u32(input.size(axis));
    }
    for (std::size_t axis = 0; axis < idx.ndim() && axis < 8; ++axis) {
        push.idx_shape[axis] = u32(idx.size(axis));
    }
    std::array<BufferBinding, 3> bindings{bind(input), bind(idx), bind(out)};
    Context::get().dispatch(
        ShaderId::Gather, bindings, &push, sizeof(push), groups_for(out.numel()));
}

std::vector<std::size_t> count_masks(const std::vector<Tensor>& masks) {
    if (masks.empty() || masks.size() > 3)
        throw std::invalid_argument("Vulkan count_masks requires one to three masks");
    std::vector<Tensor> input;
    for (const auto& mask : masks) {
        if (mask.device() != Device::Vulkan || mask.dtype() != DataType::Bool ||
            mask.numel() != masks.front().numel())
            throw std::invalid_argument("Vulkan count_masks requires equally sized Bool masks");
        input.push_back(prepared(mask));
    }
    if (input.front().numel() == 0)
        return std::vector<std::size_t>(input.size(), 0);
    auto& ctx = Context::get();
    auto result = ctx.alloc(input.size() * sizeof(std::uint32_t));
    ctx.fill_zero(*result, 0, input.size() * sizeof(std::uint32_t));
    struct Push {
        std::uint32_t count, offset0, offset1, offset2;
    };
    Push push{
        u32(input.front().numel()), u32(byte_offset(input[0])),
        input.size() > 1 ? u32(byte_offset(input[1])) : 0,
        input.size() > 2 ? u32(byte_offset(input[2])) : 0};
    const std::array<BufferBinding, 4> bindings{
        bind(input[0]), input.size() > 1 ? bind(input[1]) : dummy_binding(),
        input.size() > 2 ? bind(input[2]) : dummy_binding(), result->binding()};
    ctx.dispatch(
        ShaderId::CountMasks, bindings, &push, sizeof(push), groups_for(push.count),
        u32(input.size()));
    std::array<std::uint32_t, 3> host{};
    ctx.download(*result, 0, host.data(), input.size() * sizeof(std::uint32_t));
    return std::vector<std::size_t>(host.begin(), host.begin() + input.size());
}

std::size_t count_nonzero(const Tensor& src) {
    Tensor input = prepared(src);
    if (input.numel() == 0)
        return 0;
    auto mask = input.dtype() == DataType::Bool ? input : input.ne(0.F);
    return count_masks({mask}).front();
}

Tensor nonzero(const Tensor& src) {
    return nonzero(src, count_nonzero(src));
}

Tensor nonzero(const Tensor& src, const std::size_t found, DataType index_type) {
    Tensor input = prepared(src);
    if (found > input.numel())
        throw std::invalid_argument("Vulkan nonzero count exceeds input size");
    if (index_type != DataType::Int64 &&
        (index_type != DataType::Int32 || input.ndim() != 1 ||
         input.numel() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())))
        throw std::invalid_argument("Vulkan Int32 nonzero requires one-dimensional input within Int32 indexing range");
    const std::size_t ndim = std::max<std::size_t>(input.ndim(), 1);
    if (found == 0) {
        return TensorStorage::empty(TensorShape{std::size_t{0}, ndim}, index_type);
    }
    auto& ctx = Context::get();
    const std::uint32_t count = u32(input.numel());
    auto flags = ctx.alloc(count * 4U);
    auto scan = ctx.alloc(count * 4U);
    struct MaskPush {
        std::uint32_t count;
        std::uint32_t dtype;
        std::uint32_t src_offset;
        std::uint32_t dst_offset;
    } mask{count, static_cast<std::uint32_t>(input.dtype()), u32(byte_offset(input)), 0};
    std::array<BufferBinding, 2> mask_bindings{bind(input), flags->binding()};
    ctx.dispatch(ShaderId::MaskFlags, mask_bindings, &mask, sizeof(mask), groups_for(count));
    exclusive_or_inclusive_scan(*flags, 0, *scan, 0, count, false, true);

    Tensor out = TensorStorage::empty(TensorShape{found, ndim}, index_type);
    struct CompactPush {
        std::uint32_t count;
        std::uint32_t ndim;
        std::uint32_t flags_offset;
        std::uint32_t scan_offset;
        std::uint32_t out_offset;
        std::uint32_t shape0;
        std::uint32_t shape1;
        std::uint32_t shape2;
        std::uint32_t shape3;
        std::uint32_t shape4;
        std::uint32_t shape5;
        std::uint32_t shape6;
        std::uint32_t shape7;
        std::uint32_t found;
        std::uint32_t narrow;
    } compact{};
    static_assert(sizeof(compact) == 60);
    compact.count = count;
    compact.ndim = u32(ndim);
    compact.out_offset = u32(byte_offset(out));
    compact.found = u32(found);
    compact.narrow = index_type == DataType::Int32 ? 1U : 0U;
    if (input.ndim() > 0) {
        compact.shape0 = u32(input.size(0));
    }
    if (input.ndim() > 1) {
        compact.shape1 = u32(input.size(1));
    }
    if (input.ndim() > 2) {
        compact.shape2 = u32(input.size(2));
    }
    if (input.ndim() > 3) {
        compact.shape3 = u32(input.size(3));
    }
    if (input.ndim() > 4)
        compact.shape4 = u32(input.size(4));
    if (input.ndim() > 5)
        compact.shape5 = u32(input.size(5));
    if (input.ndim() > 6)
        compact.shape6 = u32(input.size(6));
    if (input.ndim() > 7)
        compact.shape7 = u32(input.size(7));
    std::array<BufferBinding, 3> compact_bindings{flags->binding(), scan->binding(), bind(out)};
    ctx.dispatch(ShaderId::Compact, compact_bindings, &compact, sizeof(compact), groups_for(count));
    return out;
}

Tensor masked_select(const Tensor& src, const Tensor& mask) {
    Tensor input = prepared(src);
    Tensor selector = prepared(mask);
    const std::size_t found = count_nonzero(selector);
    Tensor out = TensorStorage::empty(TensorShape{found}, input.dtype());
    if (found == 0)
        return out;
    auto& ctx = Context::get();
    const std::uint32_t count = u32(input.numel());
    auto flags = ctx.alloc(count * sizeof(std::uint32_t));
    auto scan = ctx.alloc(count * sizeof(std::uint32_t));
    struct MaskPush {
        std::uint32_t count, dtype, src_offset, dst_offset;
    } mask_push{count, static_cast<std::uint32_t>(selector.dtype()), u32(byte_offset(selector)), 0};
    std::array<BufferBinding, 2> mask_bindings{bind(selector), flags->binding()};
    ctx.dispatch(
        ShaderId::MaskFlags, mask_bindings, &mask_push, sizeof(mask_push), groups_for(count));
    exclusive_or_inclusive_scan(*flags, 0, *scan, 0, count, false, true);
    struct SelectPush {
        std::uint32_t count, elem_size, dtype, src_offset;
        std::uint32_t flags_offset, scan_offset, dst_offset;
    } push{
        count,
        u32(dtype_size(input.dtype())),
        static_cast<std::uint32_t>(input.dtype()),
        u32(byte_offset(input)),
        0,
        0,
        u32(byte_offset(out))};
    std::array<BufferBinding, 4> bindings{
        bind(input), flags->binding(), scan->binding(), bind(out)};
    ctx.dispatch(ShaderId::SelectCompact, bindings, &push, sizeof(push), groups_for(count));
    return out;
}

void masked_fill(Tensor& dst, const Tensor& mask, float value) {
    if (!dst.is_contiguous()) {
        dst.copy_from(Tensor::where(mask, Tensor::full_like(dst, value), dst));
        return;
    }
    Tensor selector = prepared(mask);
    dispatch_elementwise(
        ElementwiseOp::MaskFill, dst.numel(), &dst, &selector, nullptr, dst, value, 0.0F);
}

Tensor masked_fill_copy(const Tensor& src, const Tensor& mask, float value) {
    if (!src.is_contiguous() || !mask.is_valid() || mask.device() != Device::Vulkan ||
        src.shape() != mask.shape()) {
        auto out = src.clone();
        masked_fill(out, mask, value);
        return out;
    }
    auto out = TensorStorage::empty(src.shape(), src.dtype());
    Tensor selector = prepared(mask);
    dispatch_elementwise(
        ElementwiseOp::MaskFill, src.numel(), &src, &selector, nullptr, out, value, 0.0F);
    return out;
}

namespace {
struct RemapAppendPush {
    std::uint32_t count, row_width, retained, elem_size;
    std::uint32_t src_offset, indices_offset, added_offset, dst_offset;
    std::uint32_t has_indices, has_added;
};
static_assert(sizeof(RemapAppendPush) == 40);
} // namespace

Tensor remap_append_rows(
    const Tensor& src,
    const Tensor& indices,
    const Tensor& added,
    const std::size_t added_rows) {
    if (src.device() != Device::Vulkan || src.ndim() == 0)
        throw std::invalid_argument("Vulkan remap_append requires a row tensor");
    auto input = prepared(src);
    auto keep = indices.is_valid() ? prepared(indices) : Tensor{};
    auto append = added.is_valid() ? prepared(added) : Tensor{};
    const std::size_t retained = keep.is_valid() ? keep.numel() : src.size(0);
    if (keep.is_valid() &&
        (keep.device() != Device::Vulkan || keep.dtype() != DataType::Int32 || keep.ndim() != 1))
        throw std::invalid_argument("Vulkan remap_append requires Int32 row indices");
    auto dimensions = src.shape().dims();
    std::size_t row_width = 1;
    for (std::size_t i = 1; i < dimensions.size(); ++i)
        row_width *= dimensions[i];
    if (append.is_valid()) {
        auto added_dimensions = dimensions;
        added_dimensions[0] = added_rows;
        if (append.device() != Device::Vulkan || append.dtype() != src.dtype() ||
            append.shape() != TensorShape(added_dimensions))
            throw std::invalid_argument("Vulkan remap_append added rows must match source layout");
    }
    dimensions[0] = retained + added_rows;
    Tensor out = TensorStorage::empty(TensorShape(dimensions), src.dtype());
    if (out.numel() == 0)
        return out;
    if (out.numel() > std::numeric_limits<std::uint32_t>::max() / dtype_size(src.dtype()))
        throw std::invalid_argument("Vulkan remap_append output exceeds addressable size");
    RemapAppendPush push{
        u32(out.numel()),
        u32(row_width),
        u32(retained),
        u32(dtype_size(src.dtype())),
        u32(byte_offset(input)),
        keep.is_valid() ? u32(byte_offset(keep)) : 0,
        append.is_valid() ? u32(byte_offset(append)) : 0,
        u32(byte_offset(out)),
        keep.is_valid(),
        append.is_valid()};
    // Packed SH moments can be copied as whole words rather than issuing an
    // atomic byte/halfword store for every coefficient.
    const std::size_t row_bytes = row_width * dtype_size(src.dtype());
    if (row_bytes % 4 == 0 && push.src_offset % 4 == 0 && push.added_offset % 4 == 0) {
        push.count = u32(out.numel() * dtype_size(src.dtype()) / 4);
        push.row_width = u32(row_bytes / 4);
        push.elem_size = 4;
    }
    const std::array<BufferBinding, 4> bindings{
        bind(input), keep.is_valid() ? bind(keep) : dummy_binding(),
        append.is_valid() ? bind(append) : dummy_binding(), bind(out)};
    Context::get().dispatch(
        ShaderId::RemapAppend, bindings, &push, sizeof(push), groups_for(push.count));
    return out;
}

bool try_compact_append_rows_(
    Tensor& src, const Tensor& indices, const Tensor& added, std::size_t added_rows) {
    if (src.device() != Device::Vulkan || src.ndim() == 0 || !src.is_contiguous() ||
        src.is_view() || src.storage_offset() != 0 || !indices.is_valid() ||
        indices.device() != Device::Vulkan ||
        !indices.is_contiguous() || indices.dtype() != DataType::Int32 || indices.ndim() != 1 ||
        added_rows == 0 || added_rows > src.size(0) ||
        indices.numel() != src.size(0) - added_rows)
        return false;

    constexpr std::size_t max_address = std::numeric_limits<std::uint32_t>::max();
    constexpr std::size_t scratch_bytes = 16 * 1024 * 1024;
    const std::size_t row_bytes = src.bytes() / src.size(0);
    if (row_bytes == 0 || row_bytes % 4 != 0 || row_bytes > scratch_bytes ||
        src.bytes() > max_address || byte_offset(indices) > max_address - indices.bytes() ||
        src.storage_ptr() == indices.storage_ptr())
        return false;

    if (added.is_valid()) {
        auto shape = src.shape().dims();
        shape[0] = added_rows;
        if (added.device() != Device::Vulkan || !added.is_contiguous() ||
            added.dtype() != src.dtype() || added.shape() != TensorShape(shape) ||
            byte_offset(added) % 4 != 0 || src.storage_ptr() == added.storage_ptr())
            return false;
    }

    auto& context = Context::get();
    auto& buffer = buffer_of(src);
    const auto retained_rows = indices.numel();
    if (retained_rows != 0) {
        const auto chunk_rows = std::min(retained_rows, scratch_bytes / row_bytes);
        auto scratch = context.alloc(chunk_rows * row_bytes);
        const std::array<BufferBinding, 4> bindings{
            buffer.binding(), bind(indices), dummy_binding(), scratch->binding()};
        RemapAppendPush push{};
        push.row_width = u32(row_bytes / 4);
        push.elem_size = 4;
        push.has_indices = 1;
        // A sorted keep list has indices[i] >= i. After gathering a chunk,
        // writing it back cannot touch a row that a later chunk still needs.
        for (std::size_t row = 0; row < retained_rows; row += chunk_rows) {
            const auto rows = std::min(chunk_rows, retained_rows - row);
            push.count = u32(rows * row_bytes / 4);
            push.retained = u32(rows);
            push.indices_offset = u32(byte_offset(indices) + row * sizeof(std::int32_t));
            context.dispatch(
                ShaderId::RemapAppend, bindings, &push, sizeof(push), groups_for(push.count));
            context.copy(buffer, row * row_bytes, *scratch, 0, rows * row_bytes);
        }
    }

    const auto tail_offset = retained_rows * row_bytes;
    if (added.is_valid())
        context.copy(buffer, tail_offset, buffer_of(added), byte_offset(added), added.bytes());
    else
        context.fill_zero(buffer, tail_offset, added_rows * row_bytes);
    return true;
}

} // namespace photara_tensor::vulkan
