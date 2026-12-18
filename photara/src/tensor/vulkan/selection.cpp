#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

std::pair<Tensor, Tensor> sort(const Tensor& values, int dim, bool descending) {
    if (values.ndim() == 1 && values.dtype() == DataType::Float32)
        return sort_1d_f32(values.contiguous(), descending);
    if (values.dtype() == DataType::Float16) {
        auto [sorted, indices] = values.to(DataType::Float32).sort(dim, descending);
        return {sorted.to(values.dtype()), indices};
    }
    auto [sorted, indices] = values.cpu().sort(dim, descending);
    return {sorted.to(Device::Vulkan), indices.to(Device::Vulkan)};
}

std::pair<Tensor, Tensor> sort_1d_f32(const Tensor& values, bool descending) {
    const std::size_t count = values.numel();
    if (count == 0) {
        return {
            Tensor::empty({0}, Device::Vulkan, DataType::Float32),
            Tensor::empty({0}, Device::Vulkan, DataType::Int64)};
    }
    if (count == 1) {
        return {values.clone(), Tensor::zeros({1}, Device::Vulkan, DataType::Int64)};
    }
    std::size_t padded = 1;
    while (padded < count)
        padded <<= 1;
    if (padded > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Vulkan sort exceeds 32-bit indexing");
    }
    auto a_values = Tensor::empty({padded}, Device::Vulkan, DataType::Float32);
    auto a_indices = Tensor::empty({padded}, Device::Vulkan, DataType::Int64);
    auto b_values = Tensor::empty({padded}, Device::Vulkan, DataType::Float32);
    auto b_indices = Tensor::empty({padded}, Device::Vulkan, DataType::Int64);
    auto current_values = values;
    Tensor current_indices;
    bool write_a = true;
    bool first_pass = true;
    struct Push {
        std::uint32_t count;
        std::uint32_t padded;
        std::uint32_t merge_size;
        std::uint32_t compare_distance;
        std::uint32_t descending;
        std::uint32_t first_pass;
        std::uint32_t src_offset;
    } push{};
    static_assert(sizeof(push) == 28);
    push.count = u32(count);
    push.padded = u32(padded);
    push.descending = descending ? 1U : 0U;
    auto& ctx = Context::get();
    for (std::size_t merge = 2; merge <= padded; merge <<= 1) {
        push.merge_size = u32(merge);
        for (std::size_t distance = merge >> 1; distance != 0; distance >>= 1) {
            push.compare_distance = u32(distance);
            push.first_pass = first_pass ? 1U : 0U;
            push.src_offset = first_pass ? u32(byte_offset(values)) : 0U;
            auto& dst_values = write_a ? a_values : b_values;
            auto& dst_indices = write_a ? a_indices : b_indices;
            std::array<BufferBinding, 4> bindings{
                bind(current_values), first_pass ? dummy_binding() : bind(current_indices),
                bind(dst_values), bind(dst_indices)};
            ctx.dispatch(
                ShaderId::SortBitonic, bindings, &push, sizeof(push), groups_for(padded / 2));
            current_values = dst_values;
            current_indices = dst_indices;
            write_a = !write_a;
            first_pass = false;
        }
    }
    return {current_values.slice(0, 0, count), current_indices.slice(0, 0, count)};
}

std::array<float, 6> quantile_bounds(const Tensor& means, const float percentile) {
    if (means.device() != Device::Vulkan || means.dtype() != DataType::Float32 ||
        means.shape().rank() != 2 || means.shape()[1] != 3 ||
        means.shape()[0] > std::numeric_limits<std::uint32_t>::max() / 12U)
        throw std::invalid_argument("Vulkan bounds require float32 [N,3] means");
    if (means.shape()[0] == 0)
        return {-1.F, -1.F, -1.F, 1.F, 1.F, 1.F};
    auto input = prepared(means);
    auto& ctx = Context::get();
    auto bins = ctx.alloc(6 * 256 * sizeof(std::uint32_t));
    auto state = ctx.alloc(6 * 4 * sizeof(std::uint32_t));
    auto result = ctx.alloc(6 * sizeof(float));
    ctx.fill_zero(*state, 0, 6 * 4 * sizeof(std::uint32_t));
    struct Push {
        std::uint32_t count, src_offset, pass, mode;
        float percentile;
    };
    static_assert(sizeof(Push) == 20);
    Push push{
        u32(input.shape()[0]), u32(byte_offset(input)), 0, 0, std::clamp(percentile, 0.F, 1.F)};
    const std::array<BufferBinding, 4> bindings{
        bind(input), bins->binding(), state->binding(), result->binding()};
    for (std::uint32_t pass = 0; pass < 4; ++pass) {
        ctx.fill_zero(*bins, 0, 6 * 256 * sizeof(std::uint32_t));
        push.pass = pass;
        push.mode = 0;
        ctx.dispatch(
            ShaderId::QuantileBounds, bindings, &push, sizeof(push), groups_for(push.count),
            pass == 0 ? 3 : 6);
        push.mode = 1;
        ctx.dispatch(ShaderId::QuantileBounds, bindings, &push, sizeof(push), 1, 6);
    }
    push.mode = 2;
    ctx.dispatch(ShaderId::QuantileBounds, bindings, &push, sizeof(push), 1);
    std::array<float, 6> host{};
    ctx.download(*result, 0, host.data(), sizeof(host));
    return host;
}

namespace {

// Two 16-bit digits resolve a value, four resolve float/index tie ordering.
// Histogram thresholds stay device-local; only the final result is read back.
constexpr std::uint32_t kSelectBinCount = 1U << 16;

struct SelectPush {
    std::uint32_t count;
    std::uint32_t src_offset;
    std::uint32_t mask_offset;
    std::uint32_t has_mask;
    std::uint32_t bins_offset;
    std::uint32_t dst_offset;
    std::uint32_t prefix_bits;
    std::uint32_t limit;
    std::uint32_t flags;
    std::uint32_t mode;
};
static_assert(sizeof(SelectPush) == 40);

// Host twin of the shader's key transform, used to turn the resolved key back
// into the value it came from without a third pass.
float value_of_select_key(std::uint32_t select_key, bool descending) {
    const std::uint32_t ordered = descending ? ~select_key : select_key;
    const std::uint32_t bits = (ordered & 0x80000000U) != 0U ? (ordered & 0x7FFFFFFFU) : ~ordered;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Queue all histogram/threshold passes before the single result readback.
std::shared_ptr<Buffer> select_resolve_rank(
    const Tensor& values,
    Buffer& bins,
    const Tensor& mask,
    const std::uint32_t rank,
    const std::uint32_t flags,
    const bool resolve_indices) {
    if (mask.is_valid() && (mask.numel() != values.numel() || mask.dtype() != DataType::Bool))
        throw std::invalid_argument("Vulkan select requires a matching Bool mask");
    if (values.dtype() != DataType::Float32)
        throw std::invalid_argument("Vulkan select requires Float32 values");
    auto& ctx = Context::get();
    auto state = ctx.alloc(5 * sizeof(std::uint32_t));
    ctx.fill_zero(*state, 0, 5 * sizeof(std::uint32_t));
    const std::array<BufferBinding, 5> bindings{
        bind(values), mask.is_valid() ? bind(mask) : dummy_binding(), bins.binding(),
        dummy_binding(), state->binding()};
    SelectPush push{};
    push.count = u32(values.numel());
    push.src_offset = u32(byte_offset(values));
    push.mask_offset = mask.is_valid() ? u32(byte_offset(mask)) : 0;
    push.has_mask = mask.is_valid();
    push.limit = rank;
    push.flags = flags;
    for (std::uint32_t pass = 0; pass < (resolve_indices ? 4U : 2U); ++pass) {
        ctx.fill_zero(bins, 0, kSelectBinCount * sizeof(std::uint32_t));
        push.prefix_bits = pass * 16;
        push.mode = 0;
        ctx.dispatch(ShaderId::Select, bindings, &push, sizeof(push), groups_for(values.numel()));
        push.mode = 2;
        ctx.dispatch(ShaderId::Select, bindings, &push, sizeof(push), 1);
    }
    return state;
}

} // namespace

bool select_nth_value(
    const Tensor& values,
    const Tensor& mask,
    const std::uint32_t rank,
    const bool descending,
    float* value) {
    if (value == nullptr || rank == 0 || values.numel() == 0)
        return false;
    Tensor input = prepared(values);
    Tensor selector = mask.is_valid() ? prepared(mask) : Tensor{};
    auto& ctx = Context::get();
    auto bins = ctx.alloc(kSelectBinCount * sizeof(std::uint32_t));
    auto state = select_resolve_rank(input, *bins, selector, rank, descending, false);
    std::array<std::uint32_t, 4> host{};
    ctx.download(*state, 0, host.data(), sizeof(host));
    if (host[3] == 0)
        return false;
    *value = value_of_select_key(host[0], descending);
    return true;
}

Tensor select_topk_indices(
    const Tensor& values,
    const Tensor& mask,
    const std::uint32_t count,
    const bool descending,
    std::uint32_t* emitted) {
    return select_topk_indices(values, mask, count, descending, IndexTieBreak::smallest_first, emitted);
}

Tensor select_topk_indices(
    const Tensor& values, const Tensor& mask, const std::uint32_t count, const bool descending,
    const IndexTieBreak ties, std::uint32_t* emitted) {
    if (emitted != nullptr)
        *emitted = 0;
    if (count == 0 || values.numel() == 0)
        return {};
    Tensor input = prepared(values);
    Tensor selector = mask.is_valid() ? prepared(mask) : Tensor{};
    auto& ctx = Context::get();
    auto bins = ctx.alloc(kSelectBinCount * sizeof(std::uint32_t));
    const std::uint32_t flags = std::uint32_t(descending) | (ties == IndexTieBreak::largest_first ? 2U : 0U);
    auto state = select_resolve_rank(input, *bins, selector, count, flags, true);
    const std::uint32_t limit = std::min(count, u32(input.numel()));
    Tensor out = TensorStorage::empty(TensorShape{limit}, DataType::Int32);
    SelectPush push{};
    push.count = u32(input.numel());
    push.src_offset = u32(byte_offset(input));
    push.mask_offset = selector.is_valid() ? u32(byte_offset(selector)) : 0;
    push.has_mask = selector.is_valid();
    push.dst_offset = u32(byte_offset(out));
    push.limit = limit;
    push.flags = flags;
    push.mode = 1;
    const std::array<BufferBinding, 5> bindings{
        bind(input), selector.is_valid() ? bind(selector) : dummy_binding(), bins->binding(),
        bind(out), state->binding()};
    ctx.dispatch(ShaderId::Select, bindings, &push, sizeof(push), groups_for(input.numel()));
    std::uint32_t written = 0;
    ctx.download(*state, 16, &written, sizeof(written));
    if (written == 0)
        return {};
    const std::size_t keep = std::min<std::size_t>(written, limit);
    if (emitted != nullptr)
        *emitted = u32(keep);
    return out.slice(0, 0, keep);
}

} // namespace photara_tensor::vulkan
