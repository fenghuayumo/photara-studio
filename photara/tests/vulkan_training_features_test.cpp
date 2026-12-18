#include "splat_densify_photara_evidence.hpp"
#include "splat_densify_photara_sampling.hpp"
#include "splat/visualize.hpp"
#include "splat/trainer.hpp"
#include "core/camera_projection.hpp"
#include "io/image.hpp"
#include "../src/splat/training/appearance/bilateral_grid.hpp"
#include "../src/splat/training/appearance/ppisp.hpp"
#include "../src/splat/training/densification/adc_backends.hpp"
#include "../src/splat/training/densification/densify_photara.hpp"
#include "../src/splat/training/training_dispatch.hpp"
#include "../src/splat/render/geometry_vulkan.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
using namespace photara::splat;
using photara_tensor::Tensor;
constexpr auto gpu = photara_tensor::Device::Vulkan;
void require(bool b, const char* message) {
    if (!b)
        throw std::runtime_error(message);
}

void parent_sampling_test() {
    const auto check = [](const std::vector<float>& weights, std::size_t k, unsigned seed) {
        std::mt19937 random(seed), reference(seed);
        const std::uint64_t high = reference();
        const std::uint64_t low = reference();
        auto expected = test::gumbel_reference(weights, k, (high << 32) | low);
        std::sort(expected.begin(), expected.end()); // The public selector compacts in row order.
        // Exercise a nonzero storage offset, as in candidate subsets.
        std::vector<float> backing{123.F};
        backing.insert(backing.end(), weights.begin(), weights.end());
        const auto input = Tensor::from_vector(backing, {backing.size()}, gpu).slice(0, 1, backing.size());
        const auto selected = densification::select_densify_photara_parents(
            input, {}, {}, k, 0, k, &random);
        require(selected.parents.to_vector_int() == expected, "Vulkan parents differ from CUDA ranking");
        require(random == reference, "Vulkan parent sampling advanced the host RNG differently");
    };
    std::vector<float> varied(513);
    for (std::size_t i = 0; i < varied.size(); ++i)
        varied[i] = std::exp(float(int(i % 41) - 20) * .4F);
    for (unsigned seed : {0U, 42U, 0xFFFFFFFFU}) {
        check(std::vector<float>(64, 1.F), 8, seed);
        check(varied, 65, seed);
        check({1e-12F, 1e-27F}, 1, seed);
        check({0.F, -1.F, -0.F, NAN, INFINITY, std::numeric_limits<float>::denorm_min(), 1e-38F},
              7, seed);
    }
    // These rows draw the same 23-bit variate with seed 42. CUDA's packed
    // key selects the higher row when both have the same weight.
    std::vector<float> tied(2679, 0.F);
    tied[1453] = tied[2678] = 1.F;
    check(tied, 1, 42);
}
Camera camera() {
    Camera c;
    c.width = 32;
    c.height = 24;
    c.fx = c.fy = 15;
    c.cx = 15.37F;
    c.cy = 11.63F;
    c.world_to_camera = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    return c;
}

void masked_depth_query_test() {
    auto c = camera();
    c.width = 4;
    c.height = 1;
    const auto depth = Tensor::from_vector({2.F, 2.F, 2.F, 2.F}, {1, 4}, gpu);
    const auto mask = Tensor::from_vector({0.F, .5F, .75F, 1.F}, {1, 4}, gpu);
    const auto baseline = detail::unproject_depth_to_world_vulkan(depth, c, {}).to_vector();
    const auto masked = detail::unproject_depth_to_world_vulkan(depth, c, mask).to_vector();
    for (std::size_t i = 0; i < masked.size(); ++i) {
        require(i < 6 ? std::isnan(masked[i]) : masked[i] == baseline[i],
                "Masked depth unprojection changed a foreground query or retained a background query");
    }
}

GaussianModel model(unsigned n) {
    GaussianModel m;
    m.sh_degree = 0;
    std::vector<float> means(n * 3), sh(n * 3), q(n * 4);
    for (unsigned i = 0; i < n; ++i) {
        means[i * 3] = .07F * float(int(i % 7) - 3);
        means[i * 3 + 1] = .09F * float(int(i % 5) - 2);
        means[i * 3 + 2] = 2 + .1F * (i % 3);
        if (i % 11 == 0)
            means[i * 3] = 50;
        if (i % 13 == 0)
            means[i * 3 + 2] = -1;
        q[4 * i] = 1;
        sh[3 * i] = .4F;
        sh[3 * i + 1] = -.3F;
        sh[3 * i + 2] = .2F;
    }
    m.means = Tensor::from_vector(means, {n, 3}, gpu);
    m.sh = Tensor::from_vector(sh, {n, 1, 3}, gpu);
    m.quaternions = Tensor::from_vector(q, {n, 4}, gpu);
    m.log_scales = Tensor::full({n, 3}, -2.F, gpu);
    m.opacity_logits = Tensor::full({n, 1}, -4.F, gpu);
    return m;
}

void resolution_sort_lifetime_test() {
    auto m = model(257);
    auto c = camera();
    RasterizeOptions options;
    options.require_depth = false;
    Rasterizer resized, fresh;
    // First frame seeds the direct sort. The next uses the other ping-pong
    // buffer for indirect sorting. Adding a tile then restores the direct sort.
    (void)resized.forward(m, c, options);
    (void)resized.forward(m, c, options);
    ++c.width;
    const auto target = Tensor::full({3, c.height, c.width}, .3F, gpu);
    const auto backward_after_loss = [&](Rasterizer& raster) {
        const auto frame = raster.forward(m, c, options);
        raster.photometric_loss(frame, target, {}, false, .2F, 1.F);
        return raster.backward(m, frame, {}, {}, {}, {}).means.to_vector();
    };
    const auto expected = backward_after_loss(fresh);
    const auto actual = backward_after_loss(resized);
    require(expected.size() == actual.size() &&
                std::any_of(expected.begin(), expected.end(), [](float x) { return std::abs(x) > 1e-8F; }),
            "Resolution transition fixture has no position gradients");
    for (std::size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - expected[i]) <= 1e-7F + 1e-4F * std::abs(expected[i]),
                "Resolution transition corrupted the sorted instances used by backward");
}

void corrected_densification_test() {
    // An exact colour match must not create exchange or detail demand after
    // the photometric loss exports its gradient for colour correction.
    TrainingOptions options;
    options.backend = TrainingBackend::vulkan;
    options.use_ppisp = options.use_bilateral_grid = true;
    auto ppisp = detail::make_ppisp_state(1, options);
    auto grid = detail::make_bilateral_grid_state(1, options);
    TrainingView target;
    target.camera = camera();
    target.rgb = Tensor::empty({3, target.camera.height, target.camera.width}, gpu);
    const auto m = model(257);
    Rasterizer raster;
    RasterizeOptions settings;
    settings.require_depth = false;
    settings.contribution_peak = Tensor::zeros({m.size()}, gpu);
    detail::configure_training_raster(settings, options, target, true);
    for (bool ppisp_first : {false, true}) {
        auto frame = raster.forward(m, target.camera, settings);
        auto corrected = frame;
        if (ppisp_first) {
            detail::apply_ppisp(frame.color, ppisp, target.camera, 0);
            detail::apply_bilateral_grid(ppisp.output, grid, 0);
            corrected.color = grid.output;
        } else {
            detail::apply_bilateral_grid(frame.color, grid, 0);
            detail::apply_ppisp(grid.output, ppisp, target.camera, 0);
            corrected.color = ppisp.output;
        }
        target.rgb.copy_from(corrected.color);
        const auto loss = detail::compute_step_loss(
            raster, frame, corrected, target, target, options, false, false, false, false, true);
        require(loss.color.is_valid() && loss.color.shape() == target.rgb.shape(),
                "Colour correction requires an owned RGB gradient");
        const auto edges = detail::compute_edge_error_map(corrected.color, target.rgb, {}, false);
        const auto cs = detail::compute_ssim_cs_error_map(corrected.color, target.rgb, {}, false, 1.F);
        const auto expected = target.rgb.to_vector();
        require(*std::max_element(expected.begin(), expected.end()) > .01F &&
                    corrected.color.to_vector() == expected,
                "Photometric loss overwrote corrected RGB needed by cross-view splits");
        const auto near_zero = [](const Tensor& map) {
            const auto values = map.to_vector();
            return std::all_of(values.begin(), values.end(),
                               [](float x) { return std::abs(x) < 1e-5F; });
        };
        require(near_zero(edges) && near_zero(cs),
                "Matched colours generated spurious densification evidence");
    }
}

void densification_storage_test() {
    // Submit more than one generation before synchronizing. The pool can
    // reuse temporary inputs, but the final output must still be readable.
    std::vector<std::weak_ptr<void>> released;
    Tensor last_child;
    for (int step = 0; step < 4; ++step) {
        const auto pred = Tensor::zeros({3, 24, 32}, gpu);
        const auto target = Tensor::ones_like(pred);
        const auto map = detail::compute_edge_error_map(pred, target, {}, false);
        auto parents = model(8);
        const auto indices = Tensor::from_vector(std::vector<int>{1}, {1}, gpu);
        auto child = densification::gpu_detail::select_model_rows(parents, indices);
        detail::split_gaussians(
            parents, child, indices, {}, {}, detail::SplitMode::photara_axis, .005F, 0.F);
        last_child = child.log_scales;
        for (const auto* tensor : {&pred, &target, &map, &indices})
            released.push_back(tensor->storage_lifetime());
        released.push_back(parents.means.storage_lifetime());
    }
    photara_tensor::vulkan::synchronize();
    require(std::all_of(released.begin(), released.end(), [](const auto& p) { return p.expired(); }),
            "Completed densification commands retained frames or pre-split models");
    require(std::abs(last_child.to_vector()[0] - (-2.F + std::log(.5F))) < 1e-6F,
            "A recycled allocation corrupted the queued split");
}

void split_opacity_limits_test() {
    const auto indices = Tensor::from_vector(std::vector<int>{1}, {1}, gpu);
    for (float minimum : {0.F, .65F}) {
        auto parents = model(2);
        parents.opacity_logits = Tensor::full({2, 1}, -30.F, gpu);
        auto child = densification::gpu_detail::select_model_rows(parents, indices);
        detail::split_gaussians(
            parents, child, indices, {}, {}, detail::SplitMode::photara_axis, minimum, 0.F);
        const float alpha = minimum == 0.F ? 1e-8F : .49F;
        const float expected = std::log(alpha / (1.F - alpha));
        require(std::abs(child.opacity_logits.to_vector()[0] - expected) < 1e-5F &&
                    std::abs(parents.opacity_logits.to_vector()[1] - expected) < 1e-5F,
                "Axis split diverged from CUDA's minimum opacity bounds");
    }
}

void densification_evidence_test() {
    // A single Gaussian's alpha image gives an independent oracle for every
    // contributing pixel, including empty pixels and tile-boundary ties.
    const auto c = camera();
    auto m = model(1);
    m.means = Tensor::from_vector({0.F, 0.F, 2.F}, {1, 3}, gpu);
    m.log_scales = Tensor::full({1, 3}, -.8F, gpu);
    m.opacity_logits = Tensor::full({1, 1}, 1.F, gpu);
    for (auto method : {RenderMethod::gaussian_3dgs, RenderMethod::gaussian_3dgut}) {
        m.render_method = method;
        const bool gs = method == RenderMethod::gaussian_3dgs;
        Rasterizer raster;
        RasterizeOptions options;
        options.require_depth = false;
        options.record_detail_pixels = gs;
        options.record_refine_weight = false;
        if (gs)
            options.contribution_peak = Tensor::zeros({1}, gpu);
        auto frame = raster.forward(m, c, options);
        auto ones = Tensor::ones({c.height, c.width}, gpu);
        auto gradients = raster.backward(m, frame, Tensor::zeros_like(frame.color), {}, {}, {}, ones);
        const auto alpha = frame.alpha.to_vector();
        const float mass = std::accumulate(alpha.begin(), alpha.end(), 0.F);
        require(mass > 1.F && std::abs(gradients.densify_weight.to_vector()[0] - mass) < 1e-4F * mass &&
                    std::abs(gradients.densify_weight_den.to_vector()[0] - mass) < 1e-4F * mass,
                "Vulkan densification mass differs from visible alpha");
        require(!gradients.refine_weight.is_valid(), "Fixed topology retained refinement weights");
        if (gs) {
            const auto peak = *std::max_element(alpha.begin(), alpha.end());
            const auto key = gradients.detail_pixels.to_vector();
            const auto pixel = std::bit_cast<std::uint32_t>(key[0]);
            require(pixel < alpha.size() && std::abs(alpha[pixel] - peak) < 1e-5F &&
                        std::abs(key[1] - peak) < 1e-5F &&
                        std::abs(options.contribution_peak.to_vector()[0] - peak) < 1e-5F &&
                        frame.visibility.to_vector()[0] == 1.F,
                    "Vulkan peak pixel, contribution or visibility differs from forward");
        }
    }

    auto stats = detail::make_densification_stats(2, gpu);
    auto weights = Tensor::ones({2}, gpu);
    auto visible = Tensor::from_vector({1.F, 0.F}, {2}, gpu);
    auto radii = Tensor::from_vector(std::vector<int>{1, 1}, {2}, gpu);
    for (int view : {0, 0, 3}) {
        detail::accumulate_densification_stats(weights, visible, radii, stats, c.width, c.height,
                                               true, true, 1.F, 0.F, {}, view);
        require(stats.view_support.to_vector() == std::vector<float>{view == 3 ? 2.F : 1.F, 0.F},
                "Distinct view support counted a duplicate camera or an invisible Gaussian");
    }
}

void compact_rgb_snapshots_test() {
    constexpr std::size_t count = 192;
    auto m = model(count);
    std::vector<float> means(count * 3);
    for (std::size_t i = 0; i < count; ++i) {
        means[3 * i] = .035F * static_cast<float>(i % 5);
        means[3 * i + 2] = 1.5F + .005F * static_cast<float>(i);
    }
    m.means = Tensor::from_vector(means, {count, std::size_t{3}}, gpu);
    m.log_scales = Tensor::full({count, 3}, -1.5F, gpu);
    m.opacity_logits = Tensor::full({count, 1}, -1.F, gpu);
    auto c = camera();
    c.width = 35;
    c.height = 27;
    const auto grad_color = Tensor::full({3, c.height, c.width}, .031F, gpu);
    const auto grad_alpha = Tensor::full({c.height, c.width}, -.019F, gpu);
    RasterizeOptions options;
    options.require_depth = false;
    options.compact_pixel_snapshots = false;
    Rasterizer reference_rasterizer;
    (void)reference_rasterizer.forward(m, c, options);
    c.cx += .5F;
    const auto reference = reference_rasterizer.forward(m, c, options);
    const auto reference_grad =
        reference_rasterizer.backward(m, reference, grad_color, grad_alpha, {}, {});

    options.compact_pixel_snapshots = true;
    options.snapshot_compaction_threshold = 0;
    Rasterizer compact_rasterizer;
    auto first_camera = c;
    first_camera.cx -= .5F;
    (void)compact_rasterizer.forward(m, first_camera, options);
    const auto compact = compact_rasterizer.forward(m, c, options);
    const auto compact_grad = compact_rasterizer.backward(m, compact, grad_color, grad_alpha, {}, {});
    require(compact.rendered_instances > 32 &&
                compact.rendered_instances == reference.rendered_instances,
            "Snapshot compaction changed the tile draw list");
    require(compact.color.to_vector() == reference.color.to_vector() &&
                compact.alpha.to_vector() == reference.alpha.to_vector() &&
                compact.visibility.to_vector() == reference.visibility.to_vector() &&
                compact.radii.to_vector_int() == reference.radii.to_vector_int(),
            "Snapshot compaction changed RGB, alpha, visibility, or radii");
    const auto check_gradient = [](const Tensor& actual, const Tensor& expected) {
        const auto a = actual.to_vector();
        const auto b = expected.to_vector();
        require(a.size() == b.size(), "Snapshot compaction changed a gradient shape");
        for (std::size_t i = 0; i < a.size(); ++i)
            require(std::abs(a[i] - b[i]) <= 2e-5F * (1.F + std::abs(b[i])),
                    "Snapshot compaction changed a backward gradient");
    };
    check_gradient(compact_grad.means, reference_grad.means);
    check_gradient(compact_grad.sh, reference_grad.sh);
    check_gradient(compact_grad.log_scales, reference_grad.log_scales);
    check_gradient(compact_grad.quaternions, reference_grad.quaternions);
    check_gradient(compact_grad.opacity_logits, reference_grad.opacity_logits);
    check_gradient(compact_grad.refine_weight, reference_grad.refine_weight);
}

void zero_depth_query_gradient_test() {
    using photara_tensor::TensorShape;
    auto m = model(1);
    m.means = Tensor::from_vector({0.F, 0.F, 2.F}, {1, 3}, gpu);
    m.opacity_logits = Tensor::full({1, 1}, 4.F, gpu);
    const auto points = Tensor::from_vector(
        {0.F, 0.F, 2.F, .02F, .01F, 2.F}, {2, 3}, gpu);
    Rasterizer rasterizer;
    RasterizeOptions options;
    options.point_depth_bracket = .8F;
    const auto sampled = rasterizer.sample_depth(m, points, camera(), options);
    require(sampled.inside.to_vector_int() == std::vector<int>{1, 1},
            "Zero gradient test requires valid depth queries");
    const auto upstream = Tensor::from_vector({.2F, -.1F, .3F, 0.F, 0.F, 0.F}, {2, 3}, gpu);
    const auto gradients = rasterizer.sample_depth_backward(m, sampled, upstream);
    const auto point_gradients = gradients.points.to_vector();
    require(gradients.points.shape() == TensorShape{2, 3} &&
                point_gradients[3] == 0.F && point_gradients[4] == 0.F && point_gradients[5] == 0.F,
            "Zero upstream depth gradient must leave the point gradient zero");
    require(std::isfinite(point_gradients[0]) && std::abs(point_gradients[0]) > 1e-6F,
            "The neighbouring nonzero gradient must survive");
}

void points_test() {
    auto m = model(1025);
    auto positions = m.means.to_vector();
    VisualizeOptions o;
    o.mode = VisualizationMode::points;
    o.point_size_px = 1.4F;
    o.background = {.1F, .2F, .3F};
    auto c = camera();
    for (unsigned mode : {0u, 1u, 3u, 4u}) {
        c.orthographic = mode == 4;
        c.model = static_cast<photara::CameraModel>(mode == 4 ? 0 : mode);
        c.k1 = .03F;
        auto actual = visualize(m, c, o).to_vector();
        std::vector<unsigned> hits(c.width * c.height);
        for (unsigned i = 0; i < m.size(); ++i) {
            double x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2], u{},
                   v{};
            bool valid = true;
            if (mode == 3) {
                auto p = photara::project_equirectangular_camera(x, y, z, c.width, c.height);
                u = p.u;
                v = p.v;
                valid = p.valid;
            } else if (mode == 1) {
                auto p = photara::project_fisheye_camera(
                    x, y, z, c.fx, c.fy, c.cx, c.cy, c.k1, c.k2, c.k3, c.k4);
                u = p.u;
                v = p.v;
                valid = p.valid;
            } else {
                valid = z > o.rasterization.near_plane;
                u = c.fx * x / (mode == 4 ? 1 : z) + c.cx;
                v = c.fy * y / (mode == 4 ? 1 : z) + c.cy;
            }
            if (!valid)
                continue;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx * dx + dy * dy > o.point_size_px * o.point_size_px)
                        continue;
                    int xx = int(std::floor(u)) + dx, yy = int(std::floor(v)) + dy;
                    if (xx >= 0 && yy >= 0 && xx < int(c.width) && yy < int(c.height))
                        ++hits[yy * c.width + xx];
                }
        }
        for (unsigned channel = 0; channel < 3; ++channel)
            for (unsigned i = 0; i < hits.size(); ++i) {
                const float coeff[] = {.4F, -.3F, .2F};
                float expected =
                    hits[i] ? .5F + .28209479177387814F * coeff[channel] : o.background[channel];
                if (std::abs(actual[channel * hits.size() + i] - expected) >= 3e-5F) {
                    std::cerr << "points mode=" << mode << " pixel=" << i << " channel=" << channel
                              << " hits=" << hits[i] << " expected=" << expected
                              << " actual=" << actual[channel * hits.size() + i] << '\n';
                    throw std::runtime_error(
                        "Vulkan points pixels differ from CPU projection/compositing");
                }
            }
    }
    // The optical axis has known SH basis values for each degree.
    m = model(1);
    m.means = Tensor::from_vector({0.F, 0.F, 2.F}, {1, 3}, gpu);
    m.sh_degree = 3;
    std::vector<float> coeff(48);
    coeff[0] = .1F;
    coeff[6] = .1F;
    coeff[18] = .1F;
    coeff[36] = .1F;
    m.sh = Tensor::from_vector(coeff, {1, 16, 3}, gpu);
    c = camera();
    const float basis[] = {
        .28209479177387814F, .4886025119029199F, .6307831305050401F, .7463526651802308F};
    float expected = .5F;
    for (unsigned degree = 0; degree <= 3; ++degree) {
        o.active_sh_degree = degree;
        expected += .1F * basis[degree];
        auto image = visualize(m, c, o).to_vector();
        require(std::abs(image[11 * 32 + 15] - expected) < 1e-6F, "Points SH degree mismatch");
    }
    std::cout
        << "Vulkan points: pinhole, fisheye, panorama, orthographic, overlap and SH0..3 passed\n";
}
std::uint32_t hash(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
float normal(unsigned i, unsigned seed, unsigned axis) {
    float u1 = (hash(i * 3 + axis + seed * 17) + 1.F) / 4294967297.F,
          u2 = (hash(i * 7 + axis + seed * 29) + 1.F) / 4294967297.F;
    return std::sqrt(-2 * std::log(std::max(u1, 1e-12F))) * std::cos(6.283185307179586F * u2);
}
void noise_test() {
    auto m = model(257);
    const auto before = m.means.to_vector();
    std::vector<float> scales(257 * 3), quats(257 * 4), opacity(257), vis(257, 1.F);
    std::vector<int> radii(257, 2);
    for (unsigned i = 0; i < 257; ++i) {
        scales[i * 3] = std::log(.1F);
        scales[i * 3 + 1] = std::log(.2F);
        scales[i * 3 + 2] = std::log(.3F);
        quats[i * 4] = i % 2 ? std::sqrt(.5F) : 1;
        quats[i * 4 + 3] = i % 2 ? std::sqrt(.5F) : 0;
        opacity[i] = i % 5 == 0 ? -20.F : -4.F;
        if (i % 7 == 0)
            vis[i] = 0;
        if (i % 11 == 0)
            radii[i] = 0;
    }
    m.log_scales = Tensor::from_vector(scales, {257, 3}, gpu);
    m.quaternions = Tensor::from_vector(quats, {257, 4}, gpu);
    m.opacity_logits = Tensor::from_vector(opacity, {257, 1}, gpu);
    auto v = Tensor::from_vector(vis, {257}, gpu);
    auto r = Tensor::from_vector(radii, {257}, gpu);
    detail::inject_adc_noise(m, v, 10.F, 0.F, 42, r, true);
    auto after = m.means.to_vector();
    for (unsigned i = 0; i < 257; ++i) {
        float a = 1 / (1 + std::exp(-opacity[i]));
        float rate = std::min(
            .05F * 10 * std::sqrt(2 * std::log(std::max(255 * a, 1.F))) * std::pow(1 - a, 150.F),
            1.F);
        float x = .1F * rate * normal(i, 42, 0), y = .2F * rate * normal(i, 42, 1),
              z = .3F * rate * normal(i, 42, 2);
        std::array<float, 3> delta =
            i % 2 ? std::array<float, 3>{-y, x, z} : std::array<float, 3>{x, y, z};
        for (unsigned d = 0; d < 3; ++d) {
            float expected = before[i * 3 + d] + (vis[i] > 0 && radii[i] > 0 ? delta[d] : 0);
            require(
                std::abs(after[i * 3 + d] - expected) < 3e-6F,
                "Revised Densify Photara noise differs from CPU oracle");
        }
    }
    std::cout << "Densify Photara revised noise: CPU oracle and visibility/radius gates passed\n";
}
void supervision_test() {
    auto c = camera();
    const unsigned n = c.width * c.height;
    RenderResult rendered;
    rendered.color = Tensor::zeros({3, c.height, c.width}, gpu);
    rendered.median_depth = Tensor::full({c.height, c.width}, 3.F, gpu);
    rendered.normal = Tensor::zeros({3, c.height, c.width}, gpu);
    TrainingView target;
    target.camera = c;
    target.has_mask = true;
    std::vector<float> mask(n, 1.F), depth(n, 2.F), normal(n * 3);
    for (unsigned i = 0; i < n; ++i) {
        mask[i] = i % 3 == 0 ? 0.F : i % 3 == 1 ? .25F : 1.F;
        normal[2 * n + i] = 1.F;
        if (i % 5 == 0)
            depth[i] = 0;
    }
    target.mask = Tensor::from_vector(mask, {c.height, c.width}, gpu);
    target.depth = Tensor::from_vector(depth, {c.height, c.width}, gpu);
    target.normal = Tensor::from_vector(normal, {3, c.height, c.width}, gpu);
    TrainingOptions o;
    o.use_mvs_depth = o.use_mvs_normals = true;
    o.use_mask = true;
    o.depth_weight = .2F;
    o.normal_weight = .3F;
    detail::LossGradients g;
    detail::add_mvs_loss_vulkan(rendered, target, o, g, true);
    auto gd = g.depth.to_vector(), gn = g.normal.to_vector();
    double dl = 0, nl = 0;
    for (unsigned i = 0; i < n; ++i) {
        float expected =
            mask[i] > 0 && depth[i] > 0
                ? .2F / n * .5F / (std::sqrt(.25F + o.geometry_epsilon * o.geometry_epsilon) * 2)
                : 0;
        require(std::abs(gd[i] - expected) < 1e-7F, "MVS depth gradient mismatch");
        require(
            std::abs(gn[2 * n + i] - (mask[i] > 0 ? -.3F / n : 0.F)) < 1e-7F,
            "MVS normal validity mask mismatch");
        if (mask[i] > 0) {
            nl += .3 / n;
            if (depth[i] > 0)
                dl += .2 / n * std::sqrt(.25 + o.geometry_epsilon * o.geometry_epsilon);
        }
    }
    require(std::abs(g.total - dl - nl) < 1e-5, "MVS scalar losses mismatch");
    std::cout << "MVS depth/normal supervision: CPU loss and gradient oracle passed\n";
}
void training_test() {
    const auto root = std::filesystem::temp_directory_path() / "photara-vulkan-densify-photara-regression";
    std::filesystem::create_directories(root);
    photara::mvs::MvsScene scene;
    auto image = root / "rgb.png";
    photara::io::save_rgb_png({32, 32, std::vector<std::uint8_t>(32 * 32 * 3, 128)}, image);
    for (unsigned i = 0; i < 3; ++i) {
        photara::mvs::MvsView v;
        v.id = i;
        v.path = image;
        v.width = v.height = v.src_width = v.src_height = 32;
        v.fx = v.fy = v.src_fx = v.src_fy = 20;
        v.cx = v.cy = v.src_cx = v.src_cy = 15.5F;
        v.pose.C.x() = .1 * i;
        scene.views.push_back(v);
    }
    for (float x : {-.2F, .2F})
        for (float y : {-.2F, .2F}) {
            photara::mvs::DensePoint p;
            p.position = {x, y, 2.F};
            p.normal = photara::mvs::Vec3f::UnitZ();
            p.color = photara::mvs::Vec3f::Constant(.5F);
            scene.dense_cloud.points.push_back(p);
        }
    TrainingOptions o;
    o.backend = TrainingBackend::vulkan;
    o.densification_strategy = DensificationStrategy::densify_photara;
    o.iterations = 8;
    o.sh_degree = 1;
    o.input_is_dense = false;
    o.use_ppisp = o.use_bilateral_grid = true;
    o.use_mvs_depth = o.use_mvs_normals = false;
    o.use_depth_normal_loss = o.use_normal_field = false;
    o.initialize_scale_from_knn = true;
    o.initial_scale = .1F;
    o.prune_opacity = 0;
    o.opacity_reset_every = 0;
    o.densification_cap = 16;
    o.refine_start_iter = 1;
    o.refine_stop_iter = o.grow_stop_iter = 7;
    o.refine_every = 2;
    o.refine_stop_num_iter = 0;
    o.densify_gradient_threshold = -1;
    o.densify_select_fraction = 1;
    o.maximum_scale_fraction = 1;
    o.densify_revised_noise = true;
    o.mean_noise_weight = 1.F;
    o.log_interval = 1;
    o.training_async_upload = false;
    unsigned reports = 0;
    auto result = Trainer(o).train(scene, [&](const TrainingProgress& p) {
        require(std::isfinite(p.loss), "Densify Photara produced non-finite loss");
        ++reports;
        return true;
    });
    require(
        result.size() > 4 && result.size() <= 16 && reports >= 8,
        "Densify Photara training did not refine/report");
    auto capped = o;
    capped.iterations = capped.grow_stop_iter = capped.refine_stop_iter = 17;
    capped.densification_cap = 4;
    capped.densify_gradient_threshold = .001F;
    capped.cross_view_detail = true;
    for (bool correct_color : {false, true}) {
        capped.use_ppisp = capped.use_bilateral_grid = correct_color;
        auto capped_result = Trainer(capped).train(scene);
        require(capped_result.size() == 4, "Capped Photara training changed the row budget");
    }
    for (float x : result.means.to_vector())
        require(std::isfinite(x), "Densify Photara produced invalid positions");
    // Busy transports must skip rasterization, and a rejected submission must
    // leave its camera pending instead of waiting for the next 100-step tick.
    auto preview_options = o;
    preview_options.iterations = 6;
    preview_options.preview_interval = 100;
    preview_options.preview_vis_file = root / "unused-vis";
    unsigned readiness_checks = 0, attempts = 0, preview_reports = 0;
    unsigned first_attempt = 0;
    bool retried_before_final = false;
    preview_options.preview_ready = [&] { return ++readiness_checks > 2; };
    auto preview_model = Trainer(preview_options).train(scene,
        [&](const TrainingProgress&) {
            ++preview_reports;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return true;
        }, {}, {}, [&](unsigned iteration, std::size_t, const Camera&, const Tensor&) {
            if (!first_attempt) first_attempt = iteration;
            if (++attempts <= 2) return false;
            retried_before_final |= iteration < preview_options.iterations;
            return true;
        });
    require(first_attempt >= 3 && attempts >= 3 && retried_before_final && preview_reports == 6,
            "Busy/rejected previews lost the pending camera or skipped optimizer steps");
    for (auto& view : scene.views) {
        view.foreground_mask.resize(32 * 32);
        for (unsigned i = 0; i < 32 * 32; ++i)
            view.foreground_mask[i] = i % 32 < 8 ? 0 : 255;
        view.depth_map.depth.assign(32 * 32, 2.F);
        view.depth_map.normal.assign(32 * 32, photara::mvs::Vec3f::UnitZ());
    }
    o.use_mvs_depth = o.use_mvs_normals = true;
    o.use_depth_normal_loss = o.use_normal_field = true;
    o.depth_normal_from_iter = 1;
    o.normal_field_from_iter = 1;
    o.multi_view_geo_weight = .02F;
    o.multi_view_ncc_weight = .1F;
    o.filter_mode = SplatFilterMode::mip_3d;
    o.filter_3d_update_interval = 2;
    o.opacity_reset_every = 2;
    o.densify_revised_noise = false;
    reports = 0;
    bool saw_depth = false, saw_alpha = false;
    o.alpha_mode = AlphaMode::transparent;
    o.use_mask = true;
    o.initial_opacity = .9F;
    o.input_is_dense = true;
    o.initialize_scale_from_knn = false;
    o.initial_scale = 1.F;
    o.constrain_scale_range = false;
    auto supervised = Trainer(o).train(scene, [&](const TrainingProgress& p) {
        require(std::isfinite(p.loss), "Supervised Densify Photara produced non-finite loss");
        saw_depth = saw_depth || p.depth_loss > 0;
        saw_alpha = saw_alpha || p.alpha_loss > 0;
        ++reports;
        return true;
    });
    require(
        supervised.size() && reports >= 8 && saw_depth && saw_alpha,
        "Supervised Densify Photara did not consume MVS targets/masks");
    o.use_mvs_depth = o.use_mvs_normals = false;
    o.use_depth_normal_loss = o.use_normal_field = false;
    o.multi_view_geo_weight = o.multi_view_ncc_weight = 0;
    o.filter_mode = SplatFilterMode::classic;
    o.render_method = RenderMethod::gaussian_3dgut;
    o.densify_revised_noise = true;
    reports = 0;
    auto gut = Trainer(o).train(scene, [&](const TrainingProgress& p) {
        require(std::isfinite(p.loss), "3DGUT Densify Photara produced non-finite loss");
        ++reports;
        return true;
    });
    require(gut.size() && reports >= 8, "3DGUT Densify Photara did not complete");
    std::filesystem::remove_all(root);
    std::cout << "Densify Photara end-to-end: 3DGS, MVS/normal field/multi-view/Mip3D, opacity resets and "
                 "3DGUT passed\n";
}
int main() {
    int status = 0;
    std::thread worker([&] {
        try {
            parent_sampling_test();
            resolution_sort_lifetime_test();
            test::cross_view_detail_observation_correctness(gpu);
            test::exchange_edge_evidence_correctness(gpu);
            test::cross_view_footprint_correctness(gpu);
            corrected_densification_test();
            densification_storage_test();
            split_opacity_limits_test();
            densification_evidence_test();
            masked_depth_query_test();
            compact_rgb_snapshots_test();
            zero_depth_query_gradient_test();
            points_test();
            noise_test();
            supervision_test();
            training_test();
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            status = 1;
        }
    });
    worker.join();
    photara_tensor::vulkan::shutdown();
    return status;
}
