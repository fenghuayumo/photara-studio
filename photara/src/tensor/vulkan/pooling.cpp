#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

namespace {

void dispatch_pool(
    const Tensor& src,
    Tensor& dst,
    std::uint32_t op,
    int kernel,
    int stride,
    int padding,
    int h_out,
    int w_out) {
    Tensor input = prepared(src);
    struct Push {
        std::uint32_t op, n, c, h_in, w_in, h_out, w_out, kernel, stride, padding;
        std::uint32_t src_offset, dst_offset;
    } push{
        op,
        u32(input.size(0)),
        u32(input.size(1)),
        u32(input.size(2)),
        u32(input.size(3)),
        u32(h_out),
        u32(w_out),
        u32(kernel),
        u32(stride),
        u32(padding),
        u32(byte_offset(input)),
        u32(byte_offset(dst))};
    std::array<BufferBinding, 2> bindings{bind(input), bind(dst)};
    Context::get().dispatch(ShaderId::Pool, bindings, &push, sizeof(push), groups_for(dst.numel()));
}
} // namespace

void max_pool2d(
    const Tensor& src,
    Tensor& dst,
    int kernel,
    int stride,
    int padding,
    int h_out,
    int w_out) {
    dispatch_pool(src, dst, 0, kernel, stride, padding, h_out, w_out);
}

void adaptive_avg_pool2d(const Tensor& src, Tensor& dst, int h_out, int w_out) {
    dispatch_pool(src, dst, 1, 0, 0, 0, h_out, w_out);
}

} // namespace photara_tensor::vulkan
