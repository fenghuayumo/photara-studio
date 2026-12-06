#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_b, std::size_t batch) {
    Tensor left = prepared(a);
    Tensor right = prepared(b);
    if (left.dtype() != DataType::Float32 || right.dtype() != DataType::Float32)
        throw std::invalid_argument("Vulkan matmul currently requires Float32 tensors");
    const std::size_t m = left.size(left.ndim() - 2);
    const std::size_t k = left.size(left.ndim() - 1);
    const std::size_t n = transpose_b ? right.size(right.ndim() - 2) : right.size(right.ndim() - 1);
    const bool batched_output = left.ndim() == 3 || right.ndim() == 3;
    TensorShape out_shape = batched_output ? TensorShape{batch, m, n} : TensorShape{m, n};
    Tensor out = TensorStorage::empty(out_shape, DataType::Float32);
    struct Push {
        std::uint32_t m, n, k, batch, a_offset, b_offset, c_offset;
        std::uint32_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
        std::uint32_t batch_stride_a, batch_stride_b, batch_stride_c;
    } push{};
    static_assert(sizeof(push) == 56);
    push.m = u32(m);
    push.n = u32(n);
    push.k = u32(k);
    push.batch = u32(batch);
    push.a_offset = u32(byte_offset(left));
    push.b_offset = u32(byte_offset(right));
    push.c_offset = u32(byte_offset(out));
    push.a_row_stride = u32(k);
    push.a_col_stride = 1;
    push.b_row_stride = transpose_b ? 1U : u32(n);
    push.b_col_stride = transpose_b ? u32(k) : 1U;
    push.batch_stride_a = left.ndim() == 3 ? u32(m * k) : 0U;
    push.batch_stride_b = right.ndim() == 3 ? u32(k * n) : 0U;
    push.batch_stride_c = u32(m * n);
    std::array<BufferBinding, 3> bindings{bind(left), bind(right), bind(out)};
    Context::get().dispatch(
        ShaderId::Matmul, bindings, &push, sizeof(push), std::max(1U, ceil_div(u32(n), 16)),
        std::max(1U, ceil_div(u32(m), 16)), u32(batch));
    return out;
}

} // namespace photara_tensor::vulkan
