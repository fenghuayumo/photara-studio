#include "dispatch.hpp"

namespace photara_tensor::vulkan::detail {
runtime::Buffer& buffer_of(const Tensor& tensor) {
    // This is also the materialization boundary for a deferred Vulkan tensor.
    // storage_ptr() is valid for externally owned storage and, unlike ptr(),
    // deliberately does not expose a host-dereferenceable Vulkan address.
    (void)tensor.storage_ptr();
    auto owner = tensor.external_storage_owner();
    if (!owner) {
        throw std::runtime_error("Vulkan tensor is missing its buffer owner");
    }
    return *static_cast<runtime::Buffer*>(owner.get());
}

std::size_t byte_offset(const Tensor& tensor) {
    return tensor.storage_offset() * dtype_size(tensor.dtype());
}

std::uint32_t u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

std::uint32_t groups_for(std::size_t count) {
    return std::max(1U, ceil_div(u32(count), kGroupSize));
}

BufferBinding bind(const Tensor& tensor) {
    return buffer_of(tensor).binding();
}

BufferBinding dummy_binding() {
    return Context::get().dummy().binding();
}

bool writes_bool(ElementwiseOp op) {
    return op == ElementwiseOp::Not || op == ElementwiseOp::And || op == ElementwiseOp::Or ||
           op == ElementwiseOp::Xor || op == ElementwiseOp::Eq || op == ElementwiseOp::Ne ||
           op == ElementwiseOp::Lt || op == ElementwiseOp::Le || op == ElementwiseOp::Gt ||
           op == ElementwiseOp::Ge || op == ElementwiseOp::IsNan || op == ElementwiseOp::IsInf ||
           op == ElementwiseOp::IsFinite;
}

void dispatch_elementwise(
    ElementwiseOp op,
    std::size_t count,
    const Tensor* a,
    const Tensor* b,
    const Tensor* c,
    Tensor& out,
    float scalar,
    float scalar2) {
    struct Push {
        std::uint32_t op;
        std::uint32_t count;
        std::uint32_t dtype_a;
        std::uint32_t dtype_b;
        std::uint32_t dtype_c;
        std::uint32_t dtype_out;
        std::uint32_t off_a;
        std::uint32_t off_b;
        std::uint32_t off_c;
        std::uint32_t off_out;
        std::uint32_t elem_size_a;
        std::uint32_t elem_size_b;
        std::uint32_t elem_size_c;
        std::uint32_t elem_size_out;
        std::uint32_t has_b;
        std::uint32_t has_c;
        std::uint32_t scalar_bits;
        std::uint32_t scalar2_bits;
    } push{};
    static_assert(sizeof(push) == 72);
    push.op = static_cast<std::uint32_t>(op);
    push.count = u32(count);
    push.dtype_out = static_cast<std::uint32_t>(out.dtype());
    push.off_out = u32(byte_offset(out));
    push.elem_size_out = u32(dtype_size(out.dtype()));
    std::memcpy(&push.scalar_bits, &scalar, sizeof(scalar));
    std::memcpy(&push.scalar2_bits, &scalar2, sizeof(scalar2));
    if (a != nullptr) {
        push.dtype_a = static_cast<std::uint32_t>(a->dtype());
        push.off_a = u32(byte_offset(*a));
        push.elem_size_a = u32(dtype_size(a->dtype()));
    }
    if (b != nullptr) {
        push.dtype_b = static_cast<std::uint32_t>(b->dtype());
        push.off_b = u32(byte_offset(*b));
        push.elem_size_b = u32(dtype_size(b->dtype()));
        push.has_b = 1;
    }
    if (c != nullptr) {
        push.dtype_c = static_cast<std::uint32_t>(c->dtype());
        push.off_c = u32(byte_offset(*c));
        push.elem_size_c = u32(dtype_size(c->dtype()));
        push.has_c = 1;
    }

    std::array<BufferBinding, 4> bindings{
        a != nullptr ? bind(*a) : dummy_binding(),
        b != nullptr ? bind(*b) : dummy_binding(),
        bind(out),
        c != nullptr ? bind(*c) : dummy_binding(),
    };
    Context::get().dispatch(
        ShaderId::Elementwise, bindings, &push, sizeof(push), groups_for(count));
}

void exclusive_or_inclusive_scan(
    Buffer& input,
    std::uint32_t src_offset,
    Buffer& output,
    std::uint32_t dst_offset,
    std::uint32_t count,
    bool is_float,
    bool exclusive) {
    if (count == 0) {
        return;
    }
    auto& ctx = Context::get();
    const std::uint32_t groups = groups_for(count);
    auto sums = ctx.alloc(groups * sizeof(std::uint32_t));
    struct ScanPush {
        std::uint32_t count;
        std::uint32_t is_float;
        std::uint32_t src_offset;
        std::uint32_t dst_offset;
        std::uint32_t sums_offset;
        std::uint32_t exclusive;
    } push{count, is_float ? 1U : 0U, src_offset, dst_offset, 0, exclusive ? 1U : 0U};
    std::array<BufferBinding, 3> bindings{input.binding(), output.binding(), sums->binding()};
    ctx.dispatch(ShaderId::ScanBlock, bindings, &push, sizeof(push), groups);
    if (groups == 1) {
        return;
    }
    auto sums_scan = ctx.alloc(groups * sizeof(std::uint32_t));
    exclusive_or_inclusive_scan(*sums, 0, *sums_scan, 0, groups, is_float, true);
    struct AddPush {
        std::uint32_t count;
        std::uint32_t is_float;
        std::uint32_t data_offset;
        std::uint32_t sums_offset;
    } add{count, is_float ? 1U : 0U, 0, 0};
    std::array<BufferBinding, 2> add_bindings{output.binding(), sums_scan->binding()};
    ctx.dispatch(ShaderId::ScanAdd, add_bindings, &add, sizeof(add), groups);
}

Tensor prepared(const Tensor& tensor) {
    if (!tensor.is_contiguous()) {
        return make_contiguous(tensor);
    }
    return tensor;
}
} // namespace photara_tensor::vulkan::detail
