#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

Tensor reduce(const Tensor& src, const std::vector<int>& axes, bool keepdim, ReduceKind kind) {
    Tensor input = prepared(src);
    if (input.ndim() > 8)
        throw std::invalid_argument("Vulkan reduce supports rank <= 8");
    std::array<bool, 8> reduced{};
    if (axes.empty()) {
        for (std::size_t i = 0; i < input.ndim(); ++i)
            reduced[i] = true;
    } else {
        for (int axis : axes) {
            if (axis < 0)
                axis += static_cast<int>(input.ndim());
            if (axis < 0 || axis >= static_cast<int>(input.ndim()))
                throw std::invalid_argument("Vulkan reduce axis out of range");
            reduced[static_cast<std::size_t>(axis)] = true;
        }
    }
    std::vector<std::size_t> out_dims;
    std::size_t reduce_count = 1;
    for (std::size_t axis = 0; axis < input.ndim(); ++axis) {
        if (reduced[axis]) {
            reduce_count *= input.size(axis);
            if (keepdim)
                out_dims.push_back(1);
        } else {
            out_dims.push_back(input.size(axis));
        }
    }
    DataType out_dtype = input.dtype();
    if (kind == ReduceKind::Any || kind == ReduceKind::All)
        out_dtype = DataType::Bool;
    if (kind == ReduceKind::Argmax || kind == ReduceKind::Argmin ||
        (input.dtype() == DataType::Bool && kind != ReduceKind::Any && kind != ReduceKind::All))
        out_dtype = DataType::Int64;
    Tensor out = TensorStorage::empty(TensorShape(out_dims), out_dtype);
    if (out.numel() == 0)
        return out;
    if (input.numel() == 0) {
        float identity = 0.0F;
        if (kind == ReduceKind::Prod || kind == ReduceKind::All)
            identity = 1.0F;
        if (kind == ReduceKind::Max)
            identity = -std::numeric_limits<float>::infinity();
        if (kind == ReduceKind::Min)
            identity = std::numeric_limits<float>::infinity();
        fill(out, identity);
        return out;
    }

    // The generic shader assigns one thread to each output and walks the whole
    // reduced axis. A full reduction is then a single thread, and a long
    // contiguous row is a long serial loop. Workgroup trees and one group per
    // row cover those cases. Intermediate buffers stay alive until this call
    // returns; the context keeps recorded batches from recycling them.
    const bool all_axes = axes.empty() || std::all_of(
                                              reduced.begin(), reduced.begin() + input.ndim(),
                                              [](bool value) { return value; });
    const bool scalar_float = all_axes && input.dtype() == DataType::Float32 &&
                              out_dtype == DataType::Float32 &&
                              (kind == ReduceKind::Sum || kind == ReduceKind::Mean ||
                               kind == ReduceKind::Max || kind == ReduceKind::Min);
    const bool scalar_mask =
        all_axes && (kind == ReduceKind::Any || kind == ReduceKind::All) &&
        (input.dtype() == DataType::Bool || input.dtype() == DataType::Float32);
    if (scalar_float || scalar_mask) {
        constexpr std::uint32_t items_per_group = kGroupSize * 4U;
        struct FastPush {
            std::uint32_t count, op, src_offset, dst_offset, original_count, final_pass, src_elem;
        } push{};
        static_assert(sizeof(push) == 28);
        push.op = static_cast<std::uint32_t>(kind);
        push.original_count = u32(input.numel());
        std::uint32_t src_elem = scalar_mask ? u32(dtype_size(input.dtype())) : 4U;

        auto& ctx = Context::get();
        Buffer* current = &buffer_of(input);
        std::uint32_t current_offset = u32(byte_offset(input));
        std::uint32_t current_count = u32(input.numel());
        std::vector<std::shared_ptr<Buffer>> partials;
        while (true) {
            const std::uint32_t groups = std::max(1U, ceil_div(current_count, items_per_group));
            const bool final_pass = groups == 1U;
            std::shared_ptr<Buffer> partial;
            Buffer* destination = nullptr;
            std::uint32_t destination_offset = 0;
            if (final_pass) {
                destination = &buffer_of(out);
                destination_offset = u32(byte_offset(out));
            } else {
                partial = ctx.alloc(static_cast<std::size_t>(groups) * sizeof(float));
                destination = partial.get();
            }
            push.count = current_count;
            push.src_offset = current_offset;
            push.dst_offset = destination_offset;
            push.final_pass = final_pass ? 1U : 0U;
            push.src_elem = src_elem;
            std::array<BufferBinding, 2> bindings{current->binding(), destination->binding()};
            ctx.dispatch(ShaderId::ReduceAllF32, bindings, &push, sizeof(push), groups);
            if (final_pass)
                break;
            partials.push_back(std::move(partial));
            current = partials.back().get();
            current_offset = 0;
            current_count = groups;
            src_elem = 4U;
        }
        return out;
    }
    if (all_axes && input.dtype() == DataType::Float32 &&
        (kind == ReduceKind::Argmax || kind == ReduceKind::Argmin)) {
        constexpr std::uint32_t items_per_group = kGroupSize * 4U;
        struct ArgPush {
            std::uint32_t count, argmax, src_offset, dst_offset, src_is_pair, final_pass;
        } push{};
        static_assert(sizeof(push) == 24);
        push.argmax = kind == ReduceKind::Argmax ? 1U : 0U;
        auto& ctx = Context::get();
        Buffer* current = &buffer_of(input);
        std::uint32_t current_offset = u32(byte_offset(input));
        std::uint32_t current_count = u32(input.numel());
        std::uint32_t src_is_pair = 0;
        std::vector<std::shared_ptr<Buffer>> partials;
        while (true) {
            const std::uint32_t groups = std::max(1U, ceil_div(current_count, items_per_group));
            const bool final_pass = groups == 1U;
            std::shared_ptr<Buffer> partial;
            Buffer* destination = nullptr;
            std::uint32_t destination_offset = 0;
            if (final_pass) {
                destination = &buffer_of(out);
                destination_offset = u32(byte_offset(out));
            } else {
                partial = ctx.alloc(static_cast<std::size_t>(groups) * sizeof(float) * 2U);
                destination = partial.get();
            }
            push.count = current_count;
            push.src_offset = current_offset;
            push.dst_offset = destination_offset;
            push.src_is_pair = src_is_pair;
            push.final_pass = final_pass ? 1U : 0U;
            std::array<BufferBinding, 2> bindings{current->binding(), destination->binding()};
            ctx.dispatch(ShaderId::ReduceAllArg, bindings, &push, sizeof(push), groups);
            if (final_pass)
                break;
            partials.push_back(std::move(partial));
            current = partials.back().get();
            current_offset = 0;
            current_count = groups;
            src_is_pair = 1U;
        }
        return out;
    }
    int reduced_axis = -1;
    int reduced_axes = 0;
    for (std::size_t axis = 0; axis < input.ndim(); ++axis) {
        if (!reduced[axis])
            continue;
        reduced_axis = static_cast<int>(axis);
        ++reduced_axes;
    }
    if (reduced_axes == 1 && input.is_contiguous() &&
        (input.dtype() == DataType::Float32 || input.dtype() == DataType::Bool)) {
        std::size_t outer = 1;
        std::size_t inner = 1;
        for (int axis = 0; axis < reduced_axis; ++axis)
            outer *= input.size(static_cast<std::size_t>(axis));
        for (std::size_t axis = static_cast<std::size_t>(reduced_axis) + 1; axis < input.ndim();
             ++axis)
            inner *= input.size(axis);
        const std::size_t reduce_n = input.size(static_cast<std::size_t>(reduced_axis));
        const bool supported =
            kind == ReduceKind::Sum || kind == ReduceKind::Mean || kind == ReduceKind::Max ||
            kind == ReduceKind::Min || kind == ReduceKind::Prod || kind == ReduceKind::Any ||
            kind == ReduceKind::All || kind == ReduceKind::Argmax || kind == ReduceKind::Argmin;
        if (supported && outer * std::max<std::size_t>(inner, 1) > 1) {
            struct AxisPush {
                std::uint32_t mode, outer, reduce, inner, op;
                std::uint32_t src_offset, dst_offset, elem_in, elem_out, dtype_in, dtype_out;
            } push{};
            static_assert(sizeof(push) == 44);
            const bool contiguous_row = inner == 1 && reduce_n >= 64;
            push.mode = contiguous_row ? 1U : 0U;
            push.outer = u32(outer);
            push.reduce = u32(reduce_n);
            push.inner = u32(std::max<std::size_t>(inner, 1));
            push.op = static_cast<std::uint32_t>(kind);
            push.src_offset = u32(byte_offset(input));
            push.dst_offset = u32(byte_offset(out));
            push.elem_in = u32(dtype_size(input.dtype()));
            push.elem_out = u32(dtype_size(out.dtype()));
            push.dtype_in = static_cast<std::uint32_t>(input.dtype());
            push.dtype_out = static_cast<std::uint32_t>(out_dtype);
            std::array<BufferBinding, 2> bindings{bind(input), bind(out)};
            const std::uint32_t groups = contiguous_row
                                             ? std::max(1U, push.outer)
                                             : groups_for(outer * std::max<std::size_t>(inner, 1));
            Context::get().dispatch(ShaderId::ReduceAxis, bindings, &push, sizeof(push), groups);
            return out;
        }
    }

    std::array<std::uint32_t, 24> metadata{};
    for (std::size_t axis = 0; axis < input.ndim(); ++axis) {
        metadata[axis] = u32(input.size(axis));
        metadata[8 + axis] = reduced[axis] ? 1U : 0U;
        metadata[16 + axis] = reduced[axis] ? 1U : u32(input.size(axis));
    }
    auto meta = Context::get().alloc(sizeof(metadata));
    Context::get().upload(*meta, 0, metadata.data(), sizeof(metadata));
    struct Push {
        std::uint32_t out_count, rank, reduce_count, op, dtype_in;
        std::uint32_t dtype_out, src_offset, dst_offset, elem_in, elem_out;
    } push{
        u32(out.numel()),
        u32(input.ndim()),
        u32(reduce_count),
        static_cast<std::uint32_t>(kind),
        static_cast<std::uint32_t>(input.dtype()),
        static_cast<std::uint32_t>(out_dtype),
        u32(byte_offset(input)),
        u32(byte_offset(out)),
        u32(dtype_size(input.dtype())),
        u32(dtype_size(out_dtype))};
    std::array<BufferBinding, 3> bindings{bind(input), bind(out), meta->binding()};
    Context::get().dispatch(
        ShaderId::Reduce, bindings, &push, sizeof(push), groups_for(out.numel()));
    return out;
}

Tensor cumsum(const Tensor& src, int dim) {
    Tensor input = prepared(src);
    Tensor out = TensorStorage::empty(input.shape(), input.dtype());
    std::size_t outer = 1, inner = 1;
    for (int axis = 0; axis < dim; ++axis)
        outer *= input.size(static_cast<std::size_t>(axis));
    for (std::size_t axis = static_cast<std::size_t>(dim) + 1; axis < input.ndim(); ++axis)
        inner *= input.size(axis);
    const std::size_t length = input.size(static_cast<std::size_t>(dim));
    // A single thread walking a million-element line dominates the step.
    // Contiguous Float32 lines of at least 4096 elements scan in 1024-wide
    // chunks, then one group turns the chunk totals into exclusive prefixes.
    constexpr std::uint32_t kChunk = 1024;
    const std::uint32_t chunks = length == 0 ? 0U : ceil_div(u32(length), kChunk);
    if (input.dtype() == DataType::Float32 && inner == 1 && length >= 4096 && chunks <= kChunk &&
        outer > 0) {
        auto& ctx = Context::get();
        auto sums = ctx.alloc(outer * static_cast<std::size_t>(chunks) * sizeof(float));
        struct ScanPush {
            std::uint32_t mode, rows, length, num_chunks, src_offset, dst_offset, sums_offset,
                chunk;
        } scan{};
        static_assert(sizeof(scan) == 32);
        scan.rows = u32(outer);
        scan.length = u32(length);
        scan.num_chunks = chunks;
        scan.chunk = kChunk;
        scan.sums_offset = 0;
        std::array<BufferBinding, 3> bindings{bind(input), bind(out), sums->binding()};
        scan.mode = 0;
        scan.src_offset = u32(byte_offset(input));
        scan.dst_offset = u32(byte_offset(out));
        ctx.dispatch(
            ShaderId::CumsumScan, bindings, &scan, sizeof(scan), std::max(1U, scan.rows * chunks));
        if (chunks > 1U) {
            scan.mode = 1;
            scan.src_offset = 0;
            scan.dst_offset = 0;
            scan.length = chunks;
            std::array<BufferBinding, 3> sum_bindings{
                sums->binding(), sums->binding(), sums->binding()};
            ctx.dispatch(ShaderId::CumsumScan, sum_bindings, &scan, sizeof(scan), scan.rows);
            scan.mode = 2;
            scan.length = u32(length);
            scan.src_offset = u32(byte_offset(out));
            scan.dst_offset = u32(byte_offset(out));
            std::array<BufferBinding, 3> add_bindings{bind(out), bind(out), sums->binding()};
            ctx.dispatch(
                ShaderId::CumsumScan, add_bindings, &scan, sizeof(scan),
                groups_for(outer * length));
        }
        return out;
    }
    struct Push {
        std::uint32_t outer, dim_size, inner, src_offset, dst_offset, dtype, elem_size;
    } push{
        u32(outer),
        u32(length),
        u32(inner),
        u32(byte_offset(input)),
        u32(byte_offset(out)),
        static_cast<std::uint32_t>(input.dtype()),
        u32(dtype_size(input.dtype()))};
    std::array<BufferBinding, 2> bindings{bind(input), bind(out)};
    Context::get().dispatch(
        ShaderId::Cumsum, bindings, &push, sizeof(push), groups_for(outer * inner));
    return out;
}

} // namespace photara_tensor::vulkan
