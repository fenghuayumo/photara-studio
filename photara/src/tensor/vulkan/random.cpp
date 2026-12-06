#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

namespace {
void dispatch_random(
    Tensor& dst,
    const Tensor* src,
    std::uint32_t op,
    float p0,
    float p1,
    std::uint32_t seed,
    std::uint32_t rows = 0,
    std::uint32_t cols = 0) {
    struct Push {
        std::uint32_t op, count, seed, dst_offset, src_offset, dtype;
        std::uint32_t elem_size, rows, cols, p0_bits, p1_bits;
    } push{};
    static_assert(sizeof(push) == 44);
    push.op = op;
    push.count = u32(dst.numel());
    push.seed = seed;
    push.dst_offset = u32(byte_offset(dst));
    push.src_offset = src != nullptr ? u32(byte_offset(*src)) : 0U;
    push.dtype = static_cast<std::uint32_t>(dst.dtype());
    push.elem_size = u32(dtype_size(dst.dtype()));
    push.rows = rows;
    push.cols = cols;
    std::memcpy(&push.p0_bits, &p0, sizeof(p0));
    std::memcpy(&push.p1_bits, &p1, sizeof(p1));
    std::array<BufferBinding, 2> bindings{bind(dst), src != nullptr ? bind(*src) : dummy_binding()};
    Context::get().dispatch(
        ShaderId::Random, bindings, &push, sizeof(push), groups_for(dst.numel()));
}

} // namespace

void random_uniform(Tensor& dst, float low, float high, std::uint64_t seed) {
    dispatch_random(dst, nullptr, 0, low, high, seed);
}

void random_normal(Tensor& dst, float mean, float stddev, std::uint64_t seed) {
    dispatch_random(dst, nullptr, 1, mean, stddev, seed);
}

void random_bernoulli(Tensor& dst, float p, std::uint64_t seed) {
    dispatch_random(dst, nullptr, 2, p, 0.0F, seed);
}

void random_randint(Tensor& dst, int low, int high, std::uint64_t seed) {
    dispatch_random(dst, nullptr, 3, static_cast<float>(low), static_cast<float>(high), seed);
}

void arange(Tensor& dst, float start, float step) {
    dispatch_random(dst, nullptr, 4, start, step, 0);
}

void eye(Tensor& dst, std::size_t rows, std::size_t cols) {
    dispatch_random(dst, nullptr, 5, 0.0F, 0.0F, 0, rows, cols);
}

void diag(Tensor& dst, const Tensor& diagonal) {
    Tensor src = diagonal.dtype() == DataType::Float32 ? prepared(diagonal)
                                                       : convert(diagonal, DataType::Float32);
    dispatch_random(dst, &src, 6, 0.0F, 0.0F, 0, u32(src.numel()), u32(dst.size(1)));
}

Tensor multinomial(const Tensor& weights, int num_samples, bool replacement) {
    Tensor input = prepared(weights);
    const int samples =
        replacement ? num_samples : std::min(num_samples, static_cast<int>(input.numel()));
    Tensor out =
        TensorStorage::empty(TensorShape{static_cast<std::size_t>(samples)}, DataType::Int64);
    if (samples <= 0 || input.numel() == 0) {
        return out;
    }
    auto& ctx = Context::get();
    const std::uint32_t n = u32(input.numel());
    auto cdf = ctx.alloc(n * 4U);
    exclusive_or_inclusive_scan(buffer_of(input), u32(byte_offset(input)), *cdf, 0, n, true, false);
    const std::uint32_t seed =
        static_cast<std::uint32_t>(::photara::tensor::next_device_seed());

    struct Push {
        std::uint32_t op;
        std::uint32_t n_weights;
        std::uint32_t n_samples;
        std::uint32_t seed;
        std::uint32_t weights_offset;
        std::uint32_t cdf_offset;
        std::uint32_t keys_offset;
        std::uint32_t out_offset;
    } push{};
    push.n_weights = n;
    push.seed = seed;
    push.weights_offset = u32(byte_offset(input));
    push.out_offset = u32(byte_offset(out));

    if (replacement) {
        push.op = 0;
        push.n_samples = static_cast<std::uint32_t>(samples);
        std::array<BufferBinding, 3> bindings{bind(input), cdf->binding(), bind(out)};
        ctx.dispatch(ShaderId::Multinomial, bindings, &push, sizeof(push), groups_for(samples));
        return out;
    }

    auto keys = ctx.alloc(n * 4U);
    push.op = 1;
    push.keys_offset = 0;
    std::array<BufferBinding, 3> key_bindings{bind(input), keys->binding(), bind(out)};
    ctx.dispatch(ShaderId::Multinomial, key_bindings, &push, sizeof(push), groups_for(n));
    for (int sample = 0; sample < samples; ++sample) {
        push.op = 2;
        push.n_samples = static_cast<std::uint32_t>(sample);
        std::array<BufferBinding, 3> argmax_bindings{bind(input), keys->binding(), bind(out)};
        ctx.dispatch(ShaderId::Multinomial, argmax_bindings, &push, sizeof(push), 1);
    }
    return out;
}

} // namespace photara_tensor::vulkan
