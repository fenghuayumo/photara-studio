#pragma once

#include "../src/splat/training/densification/densification_internal.hpp"
#include "splat/rasterizer.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace photara::splat::test {
using photara_tensor::Tensor;

inline void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

inline void cross_view_detail_observation_correctness(photara_tensor::Device device) {
    using namespace photara::splat::detail;
    DensificationStats stats;
    const auto means = Tensor::zeros({3, 3}, device);
    const auto mass = Tensor::from_vector({2.F, 0.F, .01F}, {3}, device);
    const auto scores = Tensor::from_vector({.8F, 0.F, .01F}, {3}, device);
    accumulate_detail_pairs(stats, means, {0.F, 0.F, 1.F}, scores, mass);
    accumulate_detail_pairs(stats, means, {.01F, 0.F, 1.F}, scores, mass);
    accumulate_detail_pairs(stats, means, {0.F, 0.F, -1.F}, scores, mass);
    check(stats.detail_pair.count_nonzero() == 0, "Near-duplicate or opposing rays matched");
    accumulate_detail_pairs(stats, means, {.5F, 0.F, 1.F}, scores.mul(.5F), mass);
    const auto paired = stats.detail_pair.to_vector();
    check(std::abs(paired[0] - .2F) < 1e-6F && paired[1] == 0.F && paired[2] == 0.F,
            "Expected the weaker supported residual and no occluded or tiny contributions");
}

inline void exchange_edge_evidence_correctness(photara_tensor::Device device) {
    using namespace photara::splat::detail;
    // A missing red step. The end of one row must never wrap to the next.
    std::vector<float> pixels(3 * 8, 0.F);
    pixels[2] = pixels[3] = pixels[6] = pixels[7] = 0.5F;
    const auto target = Tensor::from_vector(pixels, {3, 2, 4}, device);
    const auto flat = Tensor::zeros_like(target);
    const auto edge = compute_edge_error_map(flat, target, {}, false);
    const auto scores = edge.to_vector();
    check(scores[0] == 0 && scores[1] > 0 && scores[2] == scores[1] &&
                scores[3] == 0 && scores[4] == 0 && scores[7] == 0,
            "Missing target edge was lost or wrapped across the image boundary");
    const auto mask = Tensor::from_vector(std::vector<float>{1, 1, 0, 0, 1, 1, 0, 0}, {2, 4}, device);
    check(!compute_edge_error_map(target, flat, {}, false).count_nonzero() &&
                !compute_edge_error_map(target.add(.25F), target, {}, false).count_nonzero() &&
                !compute_edge_error_map(flat, target, mask, true).count_nonzero(),
            "Predicted edges, exposure offsets or invalid neighbors created exchange demand");

    // A narrow bright/dark stripe has two opposing boundaries, whereas
    // the one-pixel differences at its center can both be zero.
    const auto stripe = Tensor::from_vector(
        std::vector<float>{0, .125F, .125F, .125F, 0, 0, .125F, .125F, .125F, 0,
                           0, .125F, .125F, .125F, 0}, {3, 1, 5}, device);
    const auto blank = Tensor::zeros_like(stripe);
    const auto bright = compute_edge_error_map(blank, stripe, {}, false).to_vector();
    const auto dark = compute_edge_error_map(blank, stripe.mul(-1.F).add(1.F), {}, false).to_vector();
    const auto gap = Tensor::from_vector(std::vector<float>{1, 0, 1, 1, 1}, {1, 5}, device);
    const auto one_side = Tensor::from_vector(
        std::vector<float>{0, .125F, .125F, .125F, .125F, 0, .125F, .125F, .125F, .125F,
                           0, .125F, .125F, .125F, .125F}, {3, 1, 5}, device);
    check(bright[2] > bright[0] && std::abs(bright[2] - dark[2]) < 1e-5F &&
                compute_edge_error_map(blank, stripe, gap, true).to_vector()[2] == 0.F &&
                compute_edge_error_map(one_side, stripe, {}, false).to_vector()[2] == 0.F &&
                !compute_edge_error_map(stripe, stripe, {}, false).count_nonzero(),
            "Stroke evidence missed a flank, crossed a mask gap or boosted an intact stripe");
    const auto column = stripe.reshape({3, 5, 1});
    check(std::abs(compute_edge_error_map(Tensor::zeros_like(column), column, {}, false)
                         .to_vector()[2] - bright[2]) < 1e-5F,
            "Stroke scoring changed under transposition");

    DensificationStats stats;
    const auto means = Tensor::zeros({1, 3}, device);
    const auto mass = Tensor::full({1}, 2.F, device);
    const auto error = Tensor::full({1}, scores[1], device);
    const auto observe = [&](float x, float scale) {
        accumulate_detail_pairs(stats, means, {x, 0.F, 1.F}, error.mul(scale), mass, nullptr, true);
    };
    observe(0.F, 1.F);
    observe(.01F, 1.F);
    check(!stats.exchange_pair.count_nonzero(), "Nearby views confirmed an exchange edge");
    observe(.5F, .5F);
    accumulate_detail_pairs(stats, means, {1.F, 0.F, 1.F}, Tensor::zeros_like(error),
                            mass.mul(3.F), nullptr, true);
    observe(.01F, .25F);
    check(stats.exchange_mass.to_vector()[0] == 6.F,
            "A broad surface with zero edge error lost its maximum visible weight");
    check(std::abs(stats.exchange_pair.to_vector()[0] - .25F * scores[1]) < 1e-6F &&
                !stats.detail_peak.is_valid() && !stats.detail_pair.is_valid(),
            "Exchange observations must retain the weaker score independently of split axes");

    DensificationStats thin;
    const auto centers = Tensor::zeros({2, 3}, device);
    const auto weights = Tensor::from_vector({.1F, .01F}, {2}, device);
    const auto residuals = Tensor::from_vector({.02F, .01F}, {2}, device);
    for (float x : {0.F, .5F})
        accumulate_detail_pairs(thin, centers, {x, 0.F, 1.F}, residuals, weights, nullptr, true);
    const auto pairs = thin.exchange_pair.to_vector();
    check(pairs[0] > .03F && pairs[0] < .125F && pairs[1] == 0.F,
            "Protect a supported faint stroke without promoting a vanishing contribution");
}

inline void cross_view_footprint_correctness(photara_tensor::Device device) {
    using namespace photara::splat;
    using namespace photara::splat::detail;
    GaussianModel model;
    model.means = Tensor::from_vector({0.F, 0.F, 4.F}, {1, 3}, device);
    model.log_scales = Tensor::from_vector(
        {std::log(.4F), std::log(.8F), std::log(.04F)}, {1, 3}, device);
    model.quaternions = Tensor::from_vector({1.F, 0.F, 0.F, 0.F}, {1, 4}, device);
    model.opacity_logits = Tensor::full({1, 1}, 2.F, device);
    model.sh = Tensor::zeros({1, 16, 3}, device);
    Rasterizer rasterizer;
    RasterizeOptions options;
    options.require_depth = false;
    options.record_detail_pixels = true;
    // Vertical splat. Moving the camera by 1.2 shifts its center by 12 px.
    // A vertical stroke should refine the shorter horizontal axis.
    auto observe = [&](DensificationStats& stats, bool shifted, int offset, int sign) {
        TrainingView target;
        auto& cam = target.camera;
        const float x = shifted ? 1.2F : 0.F;
        cam.position = {x, 0, 0};
        cam.world_to_camera = {1,0,0,0, 0,1,0,0, 0,0,1,0, -x,0,0,1};
        cam.width = cam.height = 64;
        cam.fx = cam.fy = 40;
        cam.cx = cam.cy = 32;
        const int pixel = 32 * 64 + (shifted ? 20 : 32) + offset;
        std::vector<float> map(64 * 64), rgb(3 * 64 * 64, .5F);
        map[pixel] = 1.F;
        for (int c = 0; c < 3; ++c) {
            rgb[c * 4096 + pixel - 1] -= .2F * sign;
            rgb[c * 4096 + pixel + 1] += .2F * sign;
        }
        target.rgb = Tensor::from_vector(rgb, {3, 64, 64}, device);
        auto image = rasterizer.forward(model, cam, options);
        auto grad = rasterizer.backward(model, image, Tensor::zeros_like(image.color),
            Tensor::zeros_like(image.alpha), {}, {}, Tensor::from_vector(map, {64, 64}, device));
        const DetailFootprint footprint{model, target, image.color, grad.detail_pixels};
        accumulate_detail_pairs(stats, model.means, cam.position, grad.densify_weight,
                                grad.densify_weight_den, &footprint);
    };
    DensificationStats mismatch, opposite, matched;
    observe(mismatch, false, -3, 1);
    observe(mismatch, true, 3, 1);
    observe(opposite, false, 2, 1);
    observe(opposite, true, 2, -1);
    check(!mismatch.detail_pair.count_nonzero() && !opposite.detail_pair.count_nonzero(),
            "Different stroke locations or opposite residual signs must not agree");
    observe(matched, false, 2, 1);
    observe(matched, true, 2, 1);
    check(matched.detail_pair.count_nonzero() == 1 && matched.detail_axis.to_vector()[0] == 1.F,
            "The same displaced stroke must vote for the horizontal axis");
    const auto parent = Tensor::from_vector(std::vector<int>{0}, {1}, device);
    auto child = densification::gpu_detail::select_model_rows(model, parent);
    split_gaussians(model, child, parent, {}, {}, SplitMode::photara_axis,
                    .005F, 0.F, .5F, matched.detail_axis);
    const auto left = model.means.to_vector(), right = child.means.to_vector();
    const auto scales = child.log_scales.to_vector();
    check(std::abs(left[0] + right[0]) < 1e-6F && left[1] == 0.F && right[1] == 0.F &&
                std::abs(std::exp(2 * scales[0]) + left[0] * left[0] - .16F) < 1e-5F &&
                std::abs(std::exp(scales[0]) - .2F) < 1e-6F &&
                std::abs(std::exp(scales[1]) - .8F) < 1e-6F,
            "Guided split must preserve the centroid, variance and orthogonal scale");
}
} // namespace photara::splat::test
