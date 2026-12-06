#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y) {
    Tensor condition = prepared(cond);
    Tensor lhs = prepared(x);
    Tensor rhs = prepared(y);
    Tensor out = TensorStorage::empty(lhs.shape(), lhs.dtype());
    if (out.numel() != 0)
        dispatch_elementwise(
            ElementwiseOp::Where, out.numel(), &condition, &lhs, &rhs, out, 0.0F, 0.0F);
    return out;
}

Tensor pointwise(const Tensor& a, const Tensor* rhs, vulkan::ElementwiseOp op, float scalar) {
    if (rhs)
        return elementwise_binary(a, *rhs, op);
    if (op >= ElementwiseOp::Add || (op >= ElementwiseOp::Eq && op <= ElementwiseOp::Ge))
        return elementwise_scalar(a, scalar, op);
    return elementwise_unary(a, op);
}

Tensor elementwise_unary(const Tensor& src, ElementwiseOp op) {
    Tensor input = prepared(src);
    const DataType out_dtype = writes_bool(op) ? DataType::Bool : input.dtype();
    Tensor out = TensorStorage::empty(input.shape(), out_dtype);
    if (input.numel() == 0) {
        return out;
    }
    dispatch_elementwise(op, input.numel(), &input, nullptr, nullptr, out, 0.0F, 0.0F);
    return out;
}

Tensor elementwise_binary(const Tensor& a, const Tensor& b, ElementwiseOp op) {
    Tensor left = prepared(a);
    Tensor right = prepared(b);
    if (left.shape() != right.shape()) {
        auto broadcast = left.broadcast_shape(right.shape());
        if (left.shape() != broadcast) {
            left = make_contiguous(left.broadcast_to(broadcast));
        }
        if (right.shape() != broadcast) {
            right = make_contiguous(right.broadcast_to(broadcast));
        }
    }
    Tensor out =
        TensorStorage::empty(left.shape(), writes_bool(op) ? DataType::Bool : left.dtype());
    if (left.numel() == 0) {
        return out;
    }
    dispatch_elementwise(op, left.numel(), &left, &right, nullptr, out, 0.0F, 0.0F);
    return out;
}

Tensor elementwise_scalar(const Tensor& a, float scalar, ElementwiseOp op, float scalar2) {
    Tensor input = prepared(a);
    Tensor out =
        TensorStorage::empty(input.shape(), writes_bool(op) ? DataType::Bool : input.dtype());
    if (input.numel() == 0) {
        return out;
    }
    dispatch_elementwise(op, input.numel(), &input, nullptr, nullptr, out, scalar, scalar2);
    return out;
}

Tensor fused_pointwise(
    const Tensor& src,
    std::span<const std::uint32_t> kinds,
    std::span<const float> scalars) {
    if (kinds.empty() || kinds.size() != scalars.size() || kinds.size() > 16)
        throw std::invalid_argument("Vulkan fused pointwise recipe must contain 1..16 ops");
    Tensor input = prepared(src);
    if (input.dtype() != DataType::Float32)
        throw std::invalid_argument("Vulkan fused pointwise requires Float32");
    Tensor out = TensorStorage::empty(input.shape(), DataType::Float32);
    struct RecipeOp {
        std::uint32_t kind;
        float scalar;
    };
    std::array<RecipeOp, 16> recipe{};
    for (std::size_t i = 0; i < kinds.size(); ++i)
        recipe[i] = {kinds[i], scalars[i]};
    auto& ctx = Context::get();
    auto recipe_buffer = ctx.alloc(kinds.size() * sizeof(RecipeOp));
    ctx.upload(*recipe_buffer, 0, recipe.data(), kinds.size() * sizeof(RecipeOp));
    struct Push {
        std::uint32_t count, src_offset, dst_offset, num_ops;
    } push{u32(input.numel()), u32(byte_offset(input)), u32(byte_offset(out)), u32(kinds.size())};
    std::array<BufferBinding, 3> bindings{bind(input), bind(out), recipe_buffer->binding()};
    ctx.dispatch(
        ShaderId::FusedPointwise, bindings, &push, sizeof(push), groups_for(input.numel()));
    return out;
}

Tensor clamp(const Tensor& src, float lo, float hi) {
    return elementwise_scalar(src, lo, ElementwiseOp::Clamp, hi);
}

} // namespace photara_tensor::vulkan
