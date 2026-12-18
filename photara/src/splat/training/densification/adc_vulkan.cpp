#include "adc_backends.hpp"
#include "../vulkan_backend.hpp"
#include "adc_stats.hlsl.embedded.hpp"
#include "photara_error_map.hlsl.embedded.hpp"
#include "photara_detail_pair.hlsl.embedded.hpp"
#include "photara_axis_split.hlsl.embedded.hpp"
#include "photara_gumbel.hlsl.embedded.hpp"
#include "adc_noise.hlsl.embedded.hpp"
#include "adc_revised_noise.hlsl.embedded.hpp"
#include "photara_vk/photara_vk.hpp"
#include "photara_tensor/vulkan/backend.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace photara::splat::detail {
namespace {
using photara_tensor::Tensor;
constexpr auto device = photara_tensor::Device::Vulkan;
struct StatsPush {
    std::uint32_t count, flags;
    float inverse_resolution, power, screen_threshold;
    int view_index;
    std::array<std::uint32_t, 14> offsets{};
};
struct NoisePush {
    std::uint32_t count, seed;
    float standard_deviation, maximum_noise;
    std::array<std::uint32_t, 3> offsets{};
};
static_assert(sizeof(StatsPush) == 80 && sizeof(NoisePush) == 28);

template <std::size_t N> struct Backend {
    photara::vk::Device device;
    photara::vk::ComputePipeline pipeline;
    photara::vk::EncoderRing ring;
    std::array<std::unique_ptr<std::array<Tensor, N>>, 4> retained;
    Backend(std::span<const std::byte> shader, std::uint32_t push_bytes) {
        const auto handles = photara_tensor::vulkan::device_handles();
        const auto info = photara_tensor::vulkan::device_info();
        photara::vk::ExternalDevice external;
        external.instance = handles.instance;
        external.physical = handles.physical_device;
        external.device = handles.device;
        external.queue = handles.queue;
        external.queue_family = handles.queue_family;
        external.enabled.push_descriptors = info.push_descriptors;
        external.enabled.buffer_atomic_f32 = info.buffer_atomic_f32;
        device = photara::vk::Device::adopt(external);
        pipeline = device.create_compute(shader, N, push_bytes);
        ring = photara::vk::EncoderRing(device, 4, photara::vk::BarrierPolicy::after_compute);
    }
    ~Backend() {
        for (std::uint32_t i = 0; i < ring.size(); ++i)
            ring.at(i).wait();
    }
    template <class Push> void launch(const Push& push, const std::array<Tensor, N>& tensors, std::uint64_t groups = 0) {
        photara_tensor::vulkan::submit_async();
        std::array<photara::vk::BufferBinding, N> bindings;
        auto adjusted = push;
        for (std::size_t i = 0; i < N; ++i) {
            const auto view =
                photara_tensor::vulkan::buffer_view(tensors[i].is_valid() ? tensors[i] : tensors[0]);
            // Tensor slices need not satisfy descriptor-offset alignment.
            // Bind from zero and carry their element offsets in push constants.
            if (view.offset / 4 > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("Vulkan ADC tensor offset exceeds shader range");
            adjusted.offsets[i] = static_cast<std::uint32_t>(view.offset / 4);
            bindings[i] = {view.buffer, 0, view.offset + view.bytes};
        }
        auto& encoder = ring.acquire();
        // Acquire retires this slot's fence before releasing previous owners.
        // Retain fresh handles, avoiding assignment into an existing Tensor view.
        retained[ring.index()] = std::make_unique<std::array<Tensor, N>>(tensors);
        if (!groups)
            groups = (static_cast<std::uint64_t>(push.count) + 255u) / 256u;
        encoder.dispatch(
            pipeline, bindings, &adjusted, sizeof(adjusted),
            static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, 65535u)),
            static_cast<std::uint32_t>((groups + 65534u) / 65535u));
        ring.submit();
    }
};

void validate(const Tensor& t, std::size_t size, photara_tensor::DataType dtype) {
    if (!t.is_valid() || t.device() != device || t.dtype() != dtype || !t.is_contiguous() ||
        t.numel() != size)
        throw std::invalid_argument("Vulkan ADC requires matching contiguous tensors");
}
std::uint32_t checked_count(std::size_t count) {
    if (count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Vulkan ADC Gaussian count exceeds shader range");
    return static_cast<std::uint32_t>(count);
}
} // namespace

Tensor vulkan_backend::photara_gumbel_scores(const Tensor& weights, std::uint64_t seed) {
    const auto n = weights.numel();
    validate(weights, n, photara_tensor::DataType::Float32);
    if (n > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("Photara sampling requires at most INT_MAX rows");
    auto scores = Tensor::empty({n}, device);
    if (n) {
        struct Push {
            std::uint32_t count, seed_lo, seed_hi;
            std::array<std::uint32_t, 2> offsets{};
        };
        static thread_local Backend<2> vk(
            std::as_bytes(std::span{photara_gumbel_hlsl_spv}), sizeof(Push));
        vk.launch(Push{checked_count(n), std::uint32_t(seed), std::uint32_t(seed >> 32)}, {weights, scores});
    }
    return scores;
}

Tensor vulkan_backend::photara_error_map(
    const Tensor& prediction,
    const Tensor& target,
    const Tensor& mask,
    bool mask_enabled,
    bool edge,
    float power) {
    if (prediction.ndim() != 3 || prediction.shape()[0] != 3 ||
        target.shape() != prediction.shape())
        throw std::invalid_argument("Photara error maps require matching planar RGB images");
    checked_count(prediction.numel());
    const auto h = prediction.shape()[1], w = prediction.shape()[2];
    validate(prediction, 3 * h * w, photara_tensor::DataType::Float32);
    validate(target, prediction.numel(), photara_tensor::DataType::Float32);
    if (mask_enabled)
        validate(mask, h * w, photara_tensor::DataType::Float32);
    auto map = Tensor::empty({h, w}, device);
    if (!map.numel())
        return map;
    struct Push {
        std::uint32_t count, width, height, masked, edge;
        float power;
        std::array<std::uint32_t, 4> offsets{};
    };
    static thread_local Backend<4> vk(
        std::as_bytes(std::span{photara_error_map_hlsl_spv}), sizeof(Push));
    const auto tiles = ((w + 15) / 16) * ((h + 15) / 16);
    vk.launch(
        Push{checked_count(h * w), checked_count(w), checked_count(h), mask_enabled, edge, power},
        {prediction, target, mask_enabled ? mask : Tensor{}, map}, tiles);
    return map;
}

void vulkan_backend::accumulate_detail_pairs(
    DensificationStats& stats,
    const Tensor& means,
    const std::array<float, 3>& camera_position,
    const Tensor& numerator,
    const Tensor& denominator,
    const DetailFootprint* footprint,
    bool exchange) {
    const auto n = means.numel() / 3;
    if (!n)
        return;
    checked_count(n * 4);
    constexpr auto f32 = photara_tensor::DataType::Float32;
    validate(means, n * 3, f32);
    validate(numerator, n, f32);
    validate(denominator, n, f32);
    auto& peak = exchange ? stats.exchange_peak : stats.detail_peak;
    auto& pair = exchange ? stats.exchange_pair : stats.detail_pair;
    Tensor camera;
    std::uint32_t width = 0, height = 0;
    if (footprint) {
        const auto& c = footprint->target.camera;
        width = c.width;
        height = c.height;
        if (exchange || c.model != CameraModel::pinhole || c.orthographic || !width || !height ||
            !(c.fx > 0 && c.fy > 0))
            throw std::invalid_argument("Photara footprints require a perspective pinhole view");
        const auto rgb_size = checked_count(std::uint64_t(width) * height * 3);
        validate(footprint->pixels, 2 * n, f32);
        validate(footprint->model.log_scales, 3 * n, f32);
        validate(footprint->model.quaternions, 4 * n, f32);
        validate(footprint->prediction, rgb_size, f32);
        validate(footprint->target.rgb, rgb_size, f32);
        std::vector<float> params(c.world_to_camera.begin(), c.world_to_camera.end());
        params.insert(
            params.end(), {c.fx, c.fy, c.cx - footprint->pixel_center_offset,
                           c.cy - footprint->pixel_center_offset, footprint->scale_modifier});
        camera = Tensor::from_vector(params, {params.size()}, device);
        if (!stats.detail_anchor.is_valid()) {
            stats.detail_anchor = Tensor::zeros({n, 4}, device);
            stats.detail_axis = Tensor::zeros({n}, device);
        }
    }
    if (!peak.is_valid()) {
        peak = Tensor::zeros({n, 4}, device);
        pair = Tensor::zeros({n}, device);
        if (exchange)
            stats.exchange_mass = Tensor::zeros({n}, device);
    }
    validate(peak, 4 * n, f32);
    validate(pair, n, f32);
    if (exchange)
        validate(stats.exchange_mass, n, f32);
    bool has_anchor = !exchange && stats.detail_anchor.is_valid();
    if (has_anchor) {
        validate(stats.detail_anchor, 4 * n, f32);
        validate(stats.detail_axis, n, f32);
    }
    struct Push {
        std::uint32_t count, width, height, flags;
        std::array<float, 3> camera_position;
        std::array<std::uint32_t, 14> offsets{};
    };
    const unsigned flags = (exchange ? 1u : 0u) | (footprint ? 2u : 0u) | (has_anchor ? 4u : 0u);
    static thread_local Backend<14> vk(
        std::as_bytes(std::span{photara_detail_pair_hlsl_spv}), sizeof(Push));
    vk.launch(
        Push{checked_count(n), width, height, flags, camera_position},
        {means, numerator, denominator, peak, pair, has_anchor ? stats.detail_anchor : Tensor{},
         has_anchor ? stats.detail_axis : Tensor{}, exchange ? stats.exchange_mass : Tensor{},
         footprint ? footprint->pixels : Tensor{},
         footprint ? footprint->model.log_scales : Tensor{},
         footprint ? footprint->model.quaternions : Tensor{},
         footprint ? footprint->prediction : Tensor{}, footprint ? footprint->target.rgb : Tensor{},
         camera});
}

void vulkan_backend::split_gaussians(
    GaussianModel& parents,
    GaussianModel& children,
    const Tensor& indices,
    const Tensor&,
    const Tensor&,
    SplitMode mode,
    float minimum_opacity,
    float,
    float,
    const Tensor& split_axes) {
    const auto n = indices.numel();
    if (!n)
        return;
    if (mode != SplitMode::photara_axis)
        throw std::invalid_argument("Vulkan split primitive requires Densify Photara");
    constexpr auto f32 = photara_tensor::DataType::Float32;
    const auto rows = parents.size();
    checked_count(4 * rows);
    validate(parents.means, 3 * rows, f32);
    validate(parents.log_scales, 3 * rows, f32);
    validate(parents.quaternions, 4 * rows, f32);
    validate(parents.opacity_logits, rows, f32);
    validate(children.means, 3 * n, f32);
    validate(children.log_scales, 3 * n, f32);
    validate(children.opacity_logits, n, f32);
    validate(indices, n, photara_tensor::DataType::Int32);
    if (split_axes.is_valid())
        validate(split_axes, n, f32);
    struct Push {
        std::uint32_t count, has_axes;
        float min_opacity;
        std::array<std::uint32_t, 9> offsets{};
    };
    static thread_local Backend<9> vk(
        std::as_bytes(std::span{photara_axis_split_hlsl_spv}), sizeof(Push));
    vk.launch(
        Push{checked_count(n), split_axes.is_valid(), minimum_opacity},
        {indices, split_axes, parents.quaternions, parents.means, parents.log_scales,
         parents.opacity_logits, children.means, children.log_scales, children.opacity_logits});
}

void accumulate_densification_stats_vulkan(
    const Tensor& refine_weight,
    const Tensor& visibility,
    const Tensor& radii,
    DensificationStats& stats,
    const AdcStatsOptions& options,
    const Tensor& geometry_gradient,
    const Tensor& image_error,
    const Tensor& normalized_size) {
    const auto n = options.count;
    validate(radii, n, photara_tensor::DataType::Int32);
    if (options.require_contribution_visibility)
        validate(visibility, n, photara_tensor::DataType::Float32);
    for (const auto* t : std::array<const Tensor*, 7>{
             &refine_weight, &stats.gradient, &stats.count, &stats.max_screen_radius,
             &stats.priority, &stats.geometry_gradient, &stats.image_error})
        validate(*t, n, photara_tensor::DataType::Float32);
    for (const auto* t : {&geometry_gradient, &image_error, &normalized_size})
        if (t->is_valid())
            validate(*t, n, photara_tensor::DataType::Float32);
    if (options.view_index >= 0) {
        validate(stats.first_view, n, photara_tensor::DataType::Int32);
        validate(stats.view_support, n, photara_tensor::DataType::Float32);
    }
    const std::uint32_t flags =
        (options.use_maximum ? 1u : 0u) | (options.require_contribution_visibility ? 2u : 0u) |
        (geometry_gradient.is_valid() ? 4u : 0u) | (image_error.is_valid() ? 8u : 0u) |
        (normalized_size.is_valid() ? 16u : 0u);
    const StatsPush push{
        checked_count(n), flags, options.inverse_resolution, options.step_score_power,
        options.oversize_screen_threshold, options.view_index};
    static thread_local Backend<14> vk(
        std::as_bytes(std::span{adc_stats_hlsl_spv}), sizeof(StatsPush));
    vk.launch(
        push, {refine_weight, visibility, radii, geometry_gradient, image_error, normalized_size,
               stats.gradient, stats.count, stats.max_screen_radius, stats.priority,
               stats.geometry_gradient, stats.image_error, stats.first_view, stats.view_support});
}

void inject_adc_revised_noise_vulkan(
    GaussianModel& model,
    const Tensor& visibility,
    const Tensor& radii,
    const AdcNoiseOptions& options) {
    const auto n = model.size();
    if (!n)
        return;
    validate(model.means, n * 3, photara_tensor::DataType::Float32);
    validate(model.log_scales, n * 3, photara_tensor::DataType::Float32);
    validate(model.quaternions, n * 4, photara_tensor::DataType::Float32);
    validate(model.opacity_logits, n, photara_tensor::DataType::Float32);
    validate(visibility, n, photara_tensor::DataType::Float32);
    if (radii.is_valid())
        validate(radii, n, photara_tensor::DataType::Int32);
    checked_count(n * 4);
    struct Push {
        std::uint32_t count, seed;
        float scaler;
        std::uint32_t has_radii;
        std::array<std::uint32_t, 6> offsets{};
    };
    const Push push{
        checked_count(n), options.seed, options.standard_deviation, radii.is_valid() ? 1u : 0u};
    static thread_local Backend<6> vk(
        std::as_bytes(std::span{adc_revised_noise_hlsl_spv}), sizeof(Push));
    vk.launch(
        push, {model.means, model.log_scales, model.quaternions, model.opacity_logits, visibility,
               radii});
}

void inject_adc_noise_vulkan(
    GaussianModel& model,
    const Tensor& visibility,
    const AdcNoiseOptions& options) {
    const auto n = model.size();
    validate(model.means, n * 3, photara_tensor::DataType::Float32);
    validate(model.opacity_logits, n, photara_tensor::DataType::Float32);
    validate(visibility, n, photara_tensor::DataType::Float32);
    checked_count(n * 3);
    const NoisePush push{
        checked_count(n), options.seed, options.standard_deviation, options.maximum_noise};
    static thread_local Backend<3> vk(
        std::as_bytes(std::span{adc_noise_hlsl_spv}), sizeof(NoisePush));
    vk.launch(push, {model.means, model.opacity_logits, visibility});
}
} // namespace photara::splat::detail
