#include "../src/splat/training/densification/densify_photara_selection_cuda.hpp"
#include "../src/splat/training/densification/densify_photara.hpp"
#include "../src/splat/training/densification/densification_internal.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "splat/rasterizer.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using photara::splat::densification::gpu_detail::densify_photara_weighted_sample_cuda;
using photara_tensor::Tensor;
constexpr auto cuda = photara_tensor::Device::CUDA;
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void sync() {
    require(cudaDeviceSynchronize() == cudaSuccess, "CUDA synchronization failed");
}
std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// Independent host ranking with the same counter sequence, using double log
// so the reference does not simply call the production score kernel.
std::vector<int> oracle(const std::vector<float>& weights, std::size_t k, std::uint64_t seed) {
    std::vector<std::pair<double, int>> scores;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || !(weights[i] > 0))
            continue;
        const auto random = mix(seed + 0x9e3779b97f4a7c15ULL * (i + 1));
        const float u = std::clamp((float(random >> 41) + .5F) * 0x1p-23F, 1e-7F, 1.F - 1e-7F);
        scores.emplace_back(std::log(double(weights[i])) - std::log(-std::log(double(u))), int(i));
    }
    std::sort(scores.begin(), scores.end(), std::greater<>());
    std::vector<int> indices(std::min(k, scores.size()));
    for (std::size_t i = 0; i < indices.size(); ++i)
        indices[i] = scores[i].second;
    return indices;
}
std::vector<int> sample(const std::vector<float>& w, std::size_t k, std::uint64_t seed) {
    auto t = Tensor::from_vector(w, {w.size()}, cuda);
    const auto result = densify_photara_weighted_sample_cuda(t, k, seed);
    if (!result.is_valid())
        return {};
    require(
        result.device() == cuda && result.dtype() == photara_tensor::DataType::Int32,
        "Result must be CUDA Int32");
    return result.to_vector_int();
}
void tensor_selection_correctness() {
    using photara_tensor::DataType;
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    auto mask = Tensor::zeros_bool({5}, cuda);
    const auto ids = Tensor::from_vector(std::vector<int>{4, 1, 1, -1, 8}, {5}, cuda);
    mask.index_fill_(0, ids, 1.F);
    require(mask.count_nonzero() == 2, "CUDA mask fill and count disagree");
    require(mask.nonzero().to_vector_int64() == std::vector<int64_t>{1, 4},
            "CUDA mask compaction changes order");
    mask.index_fill_(0, ids.to(DataType::Int64), 0.F);
    const auto empty = mask.nonzero();
    require(empty.shape() == photara_tensor::TensorShape{0, 1} && mask.count_nonzero() == 0,
            "CUDA empty compaction changed its shape");

    const auto input = Tensor::from_vector({1.F, 2.F, 3.F, 4.F, 5.F, 6.F}, {3, 2}, cuda);
    const auto rows = Tensor::from_vector(std::vector<int>{-1, 0, 5}, {3}, cuda);
    require(input.index_select(0, rows).to_vector() ==
                std::vector<float>{5, 6, 1, 2, 0, 0},
            "CUDA row gather changed negative or invalid indices");
    require(input.index_select(1, rows.to(DataType::Int64).to(DataType::Int32)).to_vector() ==
                std::vector<float>{2, 1, 0, 4, 3, 0, 6, 5, 0},
            "CUDA multi-group gather differs from row-major indexing");
    const auto chosen = Tensor::where(input.gt(2.F), input, Tensor::full_like(input, -1.F));
    require(chosen.to_vector() == std::vector<float>{-1, -1, 3, 4, 5, 6},
            "CUDA masked selection changed values");
    for (const auto& values : {std::vector<float>{-inf, -inf, -inf},
                               std::vector<float>{1.F, nan, 3.F, 3.F},
                               std::vector<float>{nan, 4.F, inf}}) {
        const auto cpu = Tensor::from_vector(values, {values.size()});
        require(cpu.to(cuda).argmax().item<int64_t>() == cpu.argmax().item<int64_t>(),
                "CUDA argmax differs for ties or nonfinite inputs");
    }
}
void cuda_fill_and_remap_correctness() {
    using photara_tensor::DataType;
    using photara_tensor::cuda::remap_append_rows;
    for (const auto type : {DataType::Bool, DataType::UInt8, DataType::Int32, DataType::Int64,
                            DataType::Float16, DataType::Float32}) {
        const auto input = Tensor::full({3, 3}, 7.F, cuda, type);
        require(input.to_vector() == std::vector<float>(9, type == DataType::Bool ? 1.F : 7.F),
                "CUDA fill changed constant conversion");
    }

    auto base = Tensor::from_vector({1.F, 2.F, 3.F, 4.F, 5.F, 6.F}, {3, 2}, cuda);
    auto view = base.slice(1, 1, 2);
    view.fill_(-2.F);
    require(base.to_vector() == std::vector<float>{1, -2, 3, -2, 5, -2},
            "CUDA fill of a strided view wrote outside it");

    const auto rows = Tensor::from_vector(std::vector<int>{2, 0, 2}, {3}, cuda);
    const auto child = Tensor::full({1, 2}, 6.F, cuda);
    require(remap_append_rows(base, rows, child, 1).to_vector() ==
                std::vector<float>{5, -2, 1, -2, 5, -2, 6, 6},
            "CUDA remap changed retained row order or appended values");
    require(remap_append_rows(base, {}, {}, 1).to_vector() ==
                std::vector<float>{1, -2, 3, -2, 5, -2, 0, 0},
            "CUDA remap without a gather failed to append zero rows");
    const auto empty = Tensor::empty({0, 2}, cuda);
    require(remap_append_rows(empty, {}, child, 1).to_vector() == std::vector<float>{6, 6},
            "CUDA remap cannot append to empty source");
}

void cuda_densify_photara_remap_correctness() {
    using namespace photara::splat;
    using namespace photara::splat::densification::gpu_detail;
    using densification::AdamStates;
    using photara_tensor::TensorShape;
    constexpr std::size_t count = 4;
    const auto keep = Tensor::from_vector(std::vector<int>{3, 0, 2}, {3}, cuda);
    const auto parents = Tensor::from_vector(std::vector<int>{0, 2}, {2}, cuda);
    const auto screen = Tensor::zeros({3}, cuda);
    const TrainingOptions options;
    const auto make_model = [] {
        GaussianModel model;
        model.means = Tensor::arange(0.F, 12.F, 1.F, cuda).reshape({4, 3});
        model.log_scales = Tensor::from_vector(
            {-2.F, -2.F, -2.F, -2.F, -2.F, -2.F, -2.F, -2.F, -2.F, -4.F, -2.F, -5.F},
            {count, 3}, cuda);
        model.quaternions = Tensor::from_vector(
            {1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F},
            {count, 4}, cuda);
        model.opacity_logits = Tensor::full({count, 1}, -0.25F, cuda);
        model.sh = Tensor::arange(0.F, 192.F, 1.F, cuda).reshape({4, 16, 3});
        model.normal_features = Tensor::arange(0.F, 16.F, 1.F, cuda).reshape({4, 4});
        return model;
    };
    const auto run = [&](bool fused, const Tensor& source_axes = {}) {
        auto model = make_model();
        const auto make_state = [](TensorShape shape) {
            return detail::AdamState{Tensor::full(shape, 1.F, cuda), Tensor::full(shape, 2.F, cuda)};
        };
        auto means = make_state(model.means.shape());
        auto scales = make_state(model.log_scales.shape());
        auto rotations = make_state(model.quaternions.shape());
        auto opacity = make_state(model.opacity_logits.shape());
        detail::AdamState sh;
        auto normals = make_state(model.normal_features.shape());
        auto quant = detail::make_sh_adam_quant(count, 48, cuda);
        quant.first.fill_(1.5F);
        quant.packed.fill_(19.F);
        quant.bounds.fill_(2.5F);
        const AdamStates states{&means, &scales, &rotations, &opacity, &sh, &normals, &quant};
        if (fused) {
            grow_photara_gpu(model, parents, screen, options, states, keep, source_axes);
        } else {
            select_training_rows_gpu(model, keep, states);
            grow_parents_gpu(model, parents, screen, detail::SplitMode::photara_axis,
                             {},
                             options.prune_opacity, 0.F, false, states);
        }
        std::vector<std::vector<float>> snapshot;
        for (const auto* t : {&model.means, &model.log_scales, &model.quaternions,
                             &model.opacity_logits, &model.sh, &model.normal_features,
                             &quant.first, &quant.packed, &quant.bounds})
            snapshot.push_back(t->to_vector());
        for (const auto* state : states) {
            if (state->first.is_valid()) {
                snapshot.push_back(state->first.to_vector());
                snapshot.push_back(state->second.to_vector());
            }
        }
        return snapshot;
    };
    const auto fused = run(true);
    const auto& centers = fused.front();
    const float offset = 0.8660254F * std::exp(-2.F);
    require(std::abs(centers[1] - (10.F - offset)) < 1e-6F &&
                std::abs(centers[10] - (10.F + offset)) < 1e-6F &&
                centers[0] == 9.F && centers[9] == 9.F &&
                centers[2] == 11.F && centers[11] == 11.F,
            "Photara split must preserve the midpoint and both transverse axes");
    const auto& scales = fused[1];
    require(scales[0] == -4.F && scales[2] == -5.F &&
                std::abs(scales[1] - (-2.F + std::log(0.5F))) < 1e-6F &&
                scales[9] == scales[0] && scales[10] == scales[1] && scales[11] == scales[2],
            "Photara split must halve only the longest scale");
    const auto& opacity = fused[3];
    const float alpha = 1.F / (1.F + std::exp(-opacity[0]));
    require(opacity[0] == opacity[3] &&
                std::abs(alpha * (2.F - alpha) - 1.F / (1.F + std::exp(0.25F))) < 1e-6F,
            "Photara split must preserve the two-way alpha mapping");
    require(fused == run(false), "Fused Densify Photara remap changed the model or Adam moments");
    // Retained row 0 was source row 3. Its first axis must win over the
    // longer second axis. Row 2 has no direction and uses the normal fallback.
    const auto guided = run(true, Tensor::from_vector({0.F, 0.F, 0.F, 1.F}, {4}, cuda));
    require(guided[0][0] < 9.F && guided[0][9] > 9.F &&
                guided[0][1] == 10.F && guided[0][10] == 10.F &&
                guided[0][6] == centers[6] && guided[0][12] == centers[12] &&
                guided[3] == opacity,
            "Guided axes must follow source parents through compaction without changing alpha");
}

void capped_growth_reserve_correctness() {
    using photara::splat::densification::select_densify_photara_parents;
    const auto donors = Tensor::full({6}, 1.F, cuda);
    const auto detail = Tensor::from_vector({0.F, 0.F, 0.F, 0.F, 1.F, 0.F}, {6}, cuda);
    const auto selection = select_densify_photara_parents(donors, {}, detail, 4, 2, 4, nullptr, nullptr, 2);
    const auto indices = selection.parents.to_vector_int();
    const std::set<int> unique(indices.begin(), indices.end());
    require(selection.growth == 1 && selection.replacement == 3 &&
                indices.size() == 4 && unique.size() == 4 && unique.count(4) == 1,
            "Capped refinement must give detail a slot and recycle unused reservations");
}

void cross_view_detail_observation_correctness() {
    using namespace photara::splat::detail;
    DensificationStats stats;
    const auto means = Tensor::zeros({3, 3}, cuda);
    const auto mass = Tensor::from_vector({2.F, 0.F, .01F}, {3}, cuda);
    const auto scores = Tensor::from_vector({.8F, 0.F, .01F}, {3}, cuda);
    accumulate_detail_pairs(stats, means, {0.F, 0.F, 1.F}, scores, mass);
    accumulate_detail_pairs(stats, means, {.01F, 0.F, 1.F}, scores, mass);
    accumulate_detail_pairs(stats, means, {0.F, 0.F, -1.F}, scores, mass);
    require(stats.detail_pair.count_nonzero() == 0, "Near-duplicate or opposing rays matched");
    accumulate_detail_pairs(stats, means, {.5F, 0.F, 1.F}, scores.mul(.5F), mass);
    const auto paired = stats.detail_pair.to_vector();
    require(std::abs(paired[0] - .2F) < 1e-6F && paired[1] == 0.F && paired[2] == 0.F,
            "Expected the weaker supported residual and no occluded or tiny contributions");
}

void exchange_edge_evidence_correctness() {
    using namespace photara::splat::detail;
    // A missing red step. The end of one row must never wrap to the next.
    std::vector<float> pixels(3 * 8, 0.F);
    pixels[2] = pixels[3] = pixels[6] = pixels[7] = 0.5F;
    const auto target = Tensor::from_vector(pixels, {3, 2, 4}, cuda);
    const auto flat = Tensor::zeros_like(target);
    const auto edge = compute_edge_error_map(flat, target, {}, false);
    const auto scores = edge.to_vector();
    require(scores[0] == 0 && scores[1] > 0 && scores[2] == scores[1] &&
                scores[3] == 0 && scores[4] == 0 && scores[7] == 0,
            "Missing target edge was lost or wrapped across the image boundary");
    const auto mask = Tensor::from_vector(std::vector<float>{1, 1, 0, 0, 1, 1, 0, 0}, {2, 4}, cuda);
    require(!compute_edge_error_map(target, flat, {}, false).count_nonzero() &&
                !compute_edge_error_map(target.add(.25F), target, {}, false).count_nonzero() &&
                !compute_edge_error_map(flat, target, mask, true).count_nonzero(),
            "Predicted edges, exposure offsets or invalid neighbors created exchange demand");

    // A narrow bright/dark stripe has two opposing boundaries, whereas
    // the one-pixel differences at its center can both be zero.
    const auto stripe = Tensor::from_vector(
        std::vector<float>{0, .125F, .125F, .125F, 0, 0, .125F, .125F, .125F, 0,
                           0, .125F, .125F, .125F, 0}, {3, 1, 5}, cuda);
    const auto blank = Tensor::zeros_like(stripe);
    const auto bright = compute_edge_error_map(blank, stripe, {}, false).to_vector();
    const auto dark = compute_edge_error_map(blank, stripe.mul(-1.F).add(1.F), {}, false).to_vector();
    const auto gap = Tensor::from_vector(std::vector<float>{1, 0, 1, 1, 1}, {1, 5}, cuda);
    const auto one_side = Tensor::from_vector(
        std::vector<float>{0, .125F, .125F, .125F, .125F, 0, .125F, .125F, .125F, .125F,
                           0, .125F, .125F, .125F, .125F}, {3, 1, 5}, cuda);
    require(bright[2] > bright[0] && std::abs(bright[2] - dark[2]) < 1e-5F &&
                compute_edge_error_map(blank, stripe, gap, true).to_vector()[2] == 0.F &&
                compute_edge_error_map(one_side, stripe, {}, false).to_vector()[2] == 0.F &&
                !compute_edge_error_map(stripe, stripe, {}, false).count_nonzero(),
            "Stroke evidence missed a flank, crossed a mask gap or boosted an intact stripe");
    const auto column = stripe.reshape({3, 5, 1});
    require(std::abs(compute_edge_error_map(Tensor::zeros_like(column), column, {}, false)
                         .to_vector()[2] - bright[2]) < 1e-5F,
            "Stroke scoring changed under transposition");

    DensificationStats stats;
    const auto means = Tensor::zeros({1, 3}, cuda);
    const auto mass = Tensor::full({1}, 2.F, cuda);
    const auto error = Tensor::full({1}, scores[1], cuda);
    const auto observe = [&](float x, float scale) {
        accumulate_detail_pairs(stats, means, {x, 0.F, 1.F}, error.mul(scale), mass, nullptr, true);
    };
    observe(0.F, 1.F);
    observe(.01F, 1.F);
    require(!stats.exchange_pair.count_nonzero(), "Nearby views confirmed an exchange edge");
    observe(.5F, .5F);
    accumulate_detail_pairs(stats, means, {1.F, 0.F, 1.F}, Tensor::zeros_like(error),
                            mass.mul(3.F), nullptr, true);
    observe(.01F, .25F);
    require(stats.exchange_mass.to_vector()[0] == 6.F,
            "A broad surface with zero edge error lost its maximum visible weight");
    require(std::abs(stats.exchange_pair.to_vector()[0] - .25F * scores[1]) < 1e-6F &&
                !stats.detail_peak.is_valid() && !stats.detail_pair.is_valid(),
            "Exchange observations must retain the weaker score independently of split axes");

    DensificationStats thin;
    const auto centers = Tensor::zeros({2, 3}, cuda);
    const auto weights = Tensor::from_vector({.1F, .01F}, {2}, cuda);
    const auto residuals = Tensor::from_vector({.02F, .01F}, {2}, cuda);
    for (float x : {0.F, .5F})
        accumulate_detail_pairs(thin, centers, {x, 0.F, 1.F}, residuals, weights, nullptr, true);
    const auto pairs = thin.exchange_pair.to_vector();
    require(pairs[0] > .03F && pairs[0] < .125F && pairs[1] == 0.F,
            "Protect a supported faint stroke without promoting a vanishing contribution");
}

void cross_view_footprint_correctness() {
    using namespace photara::splat;
    using namespace photara::splat::detail;
    GaussianModel model;
    model.means = Tensor::from_vector({0.F, 0.F, 4.F}, {1, 3}, cuda);
    model.log_scales = Tensor::from_vector(
        {std::log(.4F), std::log(.8F), std::log(.04F)}, {1, 3}, cuda);
    model.quaternions = Tensor::from_vector({1.F, 0.F, 0.F, 0.F}, {1, 4}, cuda);
    model.opacity_logits = Tensor::full({1, 1}, 2.F, cuda);
    model.sh = Tensor::zeros({1, 16, 3}, cuda);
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
        target.rgb = Tensor::from_vector(rgb, {3, 64, 64}, cuda);
        auto image = rasterizer.forward(model, cam, options);
        auto grad = rasterizer.backward(model, image, Tensor::zeros_like(image.color),
            Tensor::zeros_like(image.alpha), {}, {}, Tensor::from_vector(map, {64, 64}, cuda));
        const DetailFootprint footprint{model, target, image.color, grad.detail_pixels};
        accumulate_detail_pairs(stats, model.means, cam.position, grad.densify_weight,
                                grad.densify_weight_den, &footprint);
    };
    DensificationStats mismatch, opposite, matched;
    observe(mismatch, false, -3, 1);
    observe(mismatch, true, 3, 1);
    observe(opposite, false, 2, 1);
    observe(opposite, true, 2, -1);
    require(!mismatch.detail_pair.count_nonzero() && !opposite.detail_pair.count_nonzero(),
            "Different stroke locations or opposite residual signs must not agree");
    observe(matched, false, 2, 1);
    observe(matched, true, 2, 1);
    require(matched.detail_pair.count_nonzero() == 1 && matched.detail_axis.to_vector()[0] == 1.F,
            "The same displaced stroke must vote for the horizontal axis");
    const auto parent = Tensor::from_vector(std::vector<int>{0}, {1}, cuda);
    auto child = densification::gpu_detail::select_model_rows(model, parent);
    split_gaussians(model, child, parent, {}, {}, SplitMode::photara_axis,
                    .005F, 0.F, .5F, matched.detail_axis);
    const auto left = model.means.to_vector(), right = child.means.to_vector();
    const auto scales = child.log_scales.to_vector();
    require(std::abs(left[0] + right[0]) < 1e-6F && left[1] == 0.F && right[1] == 0.F &&
                std::abs(std::exp(2 * scales[0]) + left[0] * left[0] - .16F) < 1e-5F &&
                std::abs(std::exp(scales[0]) - .2F) < 1e-6F &&
                std::abs(std::exp(scales[1]) - .8F) < 1e-6F,
            "Guided split must preserve the centroid, variance and orthogonal scale");
}

void cross_view_detail_budget_correctness() {
    using photara::splat::densification::select_densify_photara_parents;
    const auto ids = Tensor::arange(0.F, 10.F, 1.F, cuda);
    const auto growth = ids.lt(8.F).to(photara_tensor::DataType::Float32);
    const auto detail = ids.eq(9.F).to(photara_tensor::DataType::Float32);
    const auto extra = select_densify_photara_parents(growth, {}, growth, 0, 8, 9, nullptr, nullptr, 0, detail);
    require(extra.detail == 1 && extra.growth == 9 &&
                extra.parents.to_vector_int() == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 9}),
            "Spare capacity should add detail without displacing gradient picks");
    const auto over = select_densify_photara_parents(
        growth, ids.eq(8.F).to(photara_tensor::DataType::Float32), growth, 0, 8, 9,
        nullptr, nullptr, 0, detail);
    require(over.detail == 0 && over.oversized == 1 && over.growth == 8 && over.parents.numel() == 9,
            "Oversize splits must be counted before allocating spare capacity");
    const auto duplicate = select_densify_photara_parents(
        growth, {}, growth, 0, 8, 10, nullptr, nullptr, 0, growth);
    require(duplicate.detail == 0 && duplicate.parents.numel() == 8,
            "Extra detail cannot split the same parent twice");
    std::mt19937 ordinary_rng(42), detail_rng(42);
    const auto ordinary = select_densify_photara_parents(growth, {}, growth, 1, 3, 9, &ordinary_rng);
    const auto enriched = select_densify_photara_parents(
        growth, {}, growth, 1, 3, 9, &detail_rng, nullptr, 0, detail);
    auto expected = ordinary.parents.to_vector_int();
    expected.push_back(9);
    require(enriched.parents.to_vector_int() == expected && ordinary_rng == detail_rng,
            "Extra detail must preserve ordinary parent selection and its random stream");
    const auto many = Tensor::full({800}, 1.F, cuda);
    const auto independent = select_densify_photara_parents(
        many, {}, {}, 0, 0, 800, nullptr, nullptr, 0, many);
    require(independent.detail == 4 && independent.parents.numel() == 4,
            "A zero-gradient round must bound extra detail by the retained population");
    const auto limited = select_densify_photara_parents(
        many, {}, many, 2, 3, 7, nullptr, nullptr, 0, many);
    require(limited.detail == 2 && limited.replacement == 2 && limited.growth == 5 &&
                limited.parents.numel() == 7,
            "Only capacity left after replacement and ordinary growth is available for detail");
    const auto selected = select_densify_photara_parents(growth, {}, growth, 0, 8, 8, nullptr, nullptr, 0, detail);
    const auto rows = selected.parents.to_vector_int();
    require(selected.growth == 8 && std::count(rows.begin(), rows.end(), 9) == 1,
            "A corroborated detail below the gradient threshold must share the existing budget");
    const auto capped = select_densify_photara_parents(growth, {}, growth, 4, 2, 4, nullptr, nullptr, 1, detail);
    require(capped.detail == 1 && capped.replacement == 3 && capped.parents.numel() == 4,
            "Detail should spend a recycled slot even at capacity");
    const auto low = select_densify_photara_parents(growth, {}, {}, 0, 0, 1, nullptr, nullptr, 0, detail);
    require(low.detail == 1 && low.parents.to_vector_int() == std::vector<int>{9},
            "Corroborated detail should grow even without positional gradients");
    const auto full = select_densify_photara_parents(growth, {}, {}, 2, 0, 2, nullptr, nullptr, 0, detail);
    require(full.detail == 0 && full.replacement == 2 && full.parents.numel() == 2,
            "Detail must respect protected replacement slots");
    const auto fallback = select_densify_photara_parents(
        growth, {}, growth, 0, 8, 8, nullptr, nullptr, 0, Tensor::zeros_like(detail));
    require(fallback.parents.to_vector_int() == std::vector<int>({0,1,2,3,4,5,6,7}),
            "Unused detail slots must return to gradient sampling");
}

void correctness() {
    cross_view_detail_observation_correctness();
    exchange_edge_evidence_correctness();
    cross_view_footprint_correctness();
    cross_view_detail_budget_correctness();
    capped_growth_reserve_correctness();
    tensor_selection_correctness();
    cuda_fill_and_remap_correctness();
    cuda_densify_photara_remap_correctness();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    for (std::size_t n : {1U, 31U, 255U, 256U, 257U, 2049U}) {
        std::vector<float> w(n);
        for (std::size_t i = 0; i < n; ++i)
            w[i] = std::exp(float(int(i % 41) - 20) * .4F);
        for (std::size_t k : {std::size_t(0), std::size_t(1), n / 4, n, n + 1}) {
            const auto a = sample(w, k, 42), b = sample(w, k, 42), expected = oracle(w, k, 42);
            require(a == b, "Same CUDA seed must reproduce the same order");
            require(a == expected, "GPU top-k differs from independent Gumbel ranking");
            require(
                std::set<int>(a.begin(), a.end()).size() == a.size(),
                "Sample contains duplicate parents");
        }
    }
    const std::vector<float> edge{
        0,
        -0.F,
        -1,
        nan,
        inf,
        -inf,
        1e-38F,
        std::numeric_limits<float>::denorm_min(),
        1,
        9,
        std::numeric_limits<float>::max()};
    const auto selected = sample(edge, 99, 123);
    require(
        std::set<int>(selected.begin(), selected.end()) == std::set<int>({6, 7, 8, 9, 10}),
        "Invalid weight filtering or subnormal handling changed");
    require(sample(std::vector<float>(257, 0), 10, 42).empty(), "Zero weights must emit no parent");
    require(
        sample({nan, inf, -1}, 100, 42).empty(), "Nonfinite/negative weights must emit no parent");
    require(sample({}, 1, 42).empty(), "Empty weights must emit no parent");
    // A single huge row must not occupy all k slots; selection is without replacement.
    std::vector<float> dominant(257, 1.F);
    dominant[17] = 1e30F;
    const auto heavy = sample(dominant, 64, 123);
    require(heavy.size() == 64 && heavy.front() == 17, "Heavy parent priority changed");
    require(std::set<int>(heavy.begin(), heavy.end()).size() == 64, "Heavy parent repeated");
    // Repeated seeds sample the intended weighted distribution, not uniform IDs.
    const auto pair = Tensor::from_vector({1.F, 9.F}, {2}, cuda);
    unsigned high = 0;
    for (unsigned seed = 0; seed < 512; ++seed)
        high += densify_photara_weighted_sample_cuda(pair, 1, seed).to_vector_int()[0] == 1;
    require(high > 420 && high < 500, "Weighted sampling distribution is biased");
    auto w = Tensor::from_vector(std::vector<float>(2049, 1.F), {2049}, cuda);
    const auto a = densify_photara_weighted_sample_cuda(w, 128, 42).to_vector_int();
    const auto b = densify_photara_weighted_sample_cuda(w, 128, 43).to_vector_int();
    require(a != b, "Changing the CUDA seed must change selection");
    // Async callers can consume default-stream weights on a non-blocking
    // compute stream; scratch must outlive the queued sort/unpack kernels.
    cudaStream_t stream{};
    require(
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
        "Create test stream");
    {
        ::photara::tensor::StreamScope guard(stream);
        for (unsigned repeat = 0; repeat < 8; ++repeat) {
            const auto queued = densify_photara_weighted_sample_cuda(w, 128, 42);
            // Tensor::to_vector_int uses the default stream, so explicitly
            // order this host read after work on the non-blocking stream.
            std::vector<int> observed(queued.numel());
            require(
                cudaMemcpyAsync(
                    observed.data(), queued.data_ptr(), queued.bytes(), cudaMemcpyDeviceToHost,
                    stream) == cudaSuccess,
                "Read stream result");
            require(cudaStreamSynchronize(stream) == cudaSuccess, "Wait stream result");
            require(observed == a, "Non-default stream selection changed");
        }
    }
    require(cudaStreamDestroy(stream) == cudaSuccess, "Destroy test stream");
    // Integration: replacements have priority, oversized rows cannot evict them,
    // growth cannot repeat either set, and the final union respects capacity.
    using namespace photara::splat::densification;
    auto replacement = Tensor::from_vector({1.F, 0.F, 0.F, 0.F, 0.F, 0.F}, {6}, cuda);
    auto oversize = Tensor::from_vector({100.F, 10.F, 9.F, 0.F, 0.F, 0.F}, {6}, cuda);
    auto growth = Tensor::from_vector({10.F, 10.F, 10.F, 1.F, 2.F, 3.F}, {6}, cuda);
    std::mt19937 rng(42), repeat(42);
    auto picked = select_densify_photara_parents(replacement, oversize, growth, 1, 3, 4, &rng);
    auto again = select_densify_photara_parents(replacement, oversize, growth, 1, 3, 4, &repeat);
    const auto ids = picked.parents.to_vector_int();
    require(
        ids == again.parents.to_vector_int(), "Seeded integrated selection is not reproducible");
    require(
        picked.replacement == 1 && picked.oversized == 2 && picked.growth == 1 && ids.size() == 4,
        "Selection budgets changed");
    require(
        std::set<int>(ids.begin(), ids.end()).size() == 4 &&
            std::count(ids.begin(), ids.end(), 0) == 1,
        "Parent union is not disjoint");
    sync();
    std::cout << "CUDA Densify Photara selection correctness passed; heavy frequency=" << high << "/512\n";
}
// Exact previous CUDA boundary, retained only as a benchmark reference:
// full download, mt19937 draws + host logs/partial_sort, then index upload.
Tensor old_host_sample(const Tensor& weights, std::size_t k) {
    const auto w = weights.to_vector();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(1e-7F, 1.F - 1e-7F);
    std::vector<std::pair<float, int>> scores;
    scores.reserve(w.size());
    for (std::size_t i = 0; i < w.size(); ++i)
        if (std::isfinite(w[i]) && w[i] > 0) {
            const float u = uniform(rng);
            scores.emplace_back(std::log(w[i]) - std::log(-std::log(u)), int(i));
        }
    k = std::min(k, scores.size());
    std::partial_sort(scores.begin(), scores.begin() + k, scores.end(), std::greater<>());
    std::vector<int> ids(k);
    for (std::size_t i = 0; i < k; ++i)
        ids[i] = scores[i].second;
    return Tensor::from_vector(ids, {k}, cuda);
}
void benchmark(std::size_t n) {
    std::vector<float> w(n);
    for (std::size_t i = 0; i < n; ++i)
        w[i] = .001F + float((i * 17) % 1000) * .001F;
    const auto weights = Tensor::from_vector(w, {n}, cuda);
    for (const std::size_t k : {std::max<std::size_t>(1, n / 100), n / 4}) {
        for (unsigned warm = 0; warm < 2; ++warm)
            (void)densify_photara_weighted_sample_cuda(weights, k, 42);
        sync();
        for (unsigned round = 0; round < 3; ++round)
            for (unsigned arm = 0; arm < 2; ++arm) {
                const bool gpu = (round % 2 ? 1 - arm : arm) != 0;
                sync();
                cudaMemPool_t pool{};
                if (gpu) {
                    require(
                        cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess, "Default CUDA pool");
                    std::uint64_t zero = 0;
                    require(
                        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero) ==
                            cudaSuccess,
                        "Reset selection memory peak");
                }
                const auto start = std::chrono::steady_clock::now();
                const auto result =
                    gpu ? densify_photara_weighted_sample_cuda(weights, k, 42) : old_host_sample(weights, k);
                sync();
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
                require(result.numel() == k, "Benchmark selection lost parents");
                std::uint64_t peak = 0;
                if (gpu) {
                    require(
                        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &peak) ==
                            cudaSuccess,
                        "Read selection memory peak");
                    // Outside the timing: verify every returned index at scale.
                    const auto ids = result.to_vector_int();
                    std::vector<bool> seen(n, false);
                    for (const int id : ids) {
                        require(
                            id >= 0 && std::size_t(id) < n, "Large selection index out of range");
                        require(!seen[id], "Large selection contains duplicates");
                        seen[id] = true;
                    }
                }
                std::cout << "densify_photara_selection_bench n=" << n << " k=" << k << " round=" << round
                          << " backend=" << (gpu ? "cuda" : "old_cpu") << " ms=" << ms
                          << " peak_bytes=" << peak << std::endl;
            }
    }
}
int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--bench")
            benchmark(argc > 2 ? std::stoul(argv[2]) : 1000000);
        else
            correctness();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
