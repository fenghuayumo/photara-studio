#include "densification_adc_plus.hpp"

#include "core/logging.hpp"
#include "densification_internal.hpp"
#include "training/sh_adam_quant.hpp"
#ifdef PHOTARA_HAS_CUDA_SPLAT
#include "photara_tensor/cuda/ops.hpp"
#endif
#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "photara_tensor/vulkan/ops.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace photara::splat::densification {
namespace gpu_detail {

GaussianModel select_model_rows(const GaussianModel& model, const photara_tensor::Tensor& indices) {
    GaussianModel selected;
    selected.means = model.means.index_select(0, indices);
    selected.log_scales = model.log_scales.index_select(0, indices);
    selected.quaternions = model.quaternions.index_select(0, indices);
    selected.opacity_logits = model.opacity_logits.index_select(0, indices);
    selected.sh = model.sh.index_select(0, indices);
    if (model.normal_features.is_valid())
        selected.normal_features = model.normal_features.index_select(0, indices);
    selected.sh_degree = model.sh_degree;
    selected.render_method = model.render_method;
    selected.filter_mode = model.filter_mode;
    return selected;
}

void append_model(GaussianModel& model, const GaussianModel& added) {
    if (added.size() == 0)
        return;
    model.means = photara_tensor::Tensor::cat({model.means, added.means}, 0);
    model.log_scales = photara_tensor::Tensor::cat({model.log_scales, added.log_scales}, 0);
    model.quaternions = photara_tensor::Tensor::cat({model.quaternions, added.quaternions}, 0);
    model.opacity_logits = photara_tensor::Tensor::cat({model.opacity_logits, added.opacity_logits}, 0);
    model.sh = photara_tensor::Tensor::cat({model.sh, added.sh}, 0);
    if (model.normal_features.is_valid())
        model.normal_features =
            photara_tensor::Tensor::cat({model.normal_features, added.normal_features}, 0);
}

void select_adam_rows(detail::AdamState& state, const photara_tensor::Tensor& indices) {
    if (!state.first.is_valid() || !state.second.is_valid())
        return;
    state.first = state.first.index_select(0, indices);
    state.second = state.second.index_select(0, indices);
}

void append_zero_adam(detail::AdamState& state, const std::size_t count) {
    if (count == 0 || !state.first.is_valid() || !state.second.is_valid())
        return;
    const auto append_zeros = [count](photara_tensor::Tensor& tensor) {
        std::vector<std::size_t> dimensions = tensor.shape().dims();
        dimensions[0] = count;
        tensor = photara_tensor::Tensor::cat(
            {tensor,
             photara_tensor::Tensor::zeros(photara_tensor::TensorShape(dimensions), tensor.device())},
            0);
    };
    append_zeros(state.first);
    append_zeros(state.second);
}

void select_training_rows_gpu(
    GaussianModel& model,
    const photara_tensor::Tensor& indices,
    const AdamStates& states) {
    model = select_model_rows(model, indices);
    for (detail::AdamState* state : states)
        select_adam_rows(*state, indices);
    if (states.sh_quant)
        detail::sh_adam_quant_select_rows(*states.sh_quant, indices);
}

photara_tensor::Tensor weighted_sample_without_replacement(
    const photara_tensor::Tensor& weights,
    const std::size_t count) {
    if (count == 0 || weights.numel() == 0)
        return {};
    // The host rule kept finite, strictly positive weights only; multi-
    // nomial-without-replacement then realises the same ordered draw.
    const auto valid = weights.isfinite().logical_and(weights.gt(0.F));
    const auto indices = valid.nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
    const std::size_t available = indices.numel();
    if (available == 0)
        return {};
    const std::size_t requested = std::min(count, available);
    const auto slots = photara_tensor::Tensor::multinomial(
        weights.index_select(0, indices).clamp_min(1e-12F), static_cast<int>(requested), false);
    return indices.index_select(0, slots).to(photara_tensor::DataType::Int32);
}

void grow_igs_random_gpu(
    GaussianModel& model,
    const photara_tensor::Tensor& parents,
    const photara_tensor::Tensor& screen_sizes,
    const TrainingOptions& options,
    std::mt19937& random,
    const AdamStates& states,
    const photara_tensor::Tensor& retained_indices) {
    const std::size_t count = parents.numel();
    if (count == 0) {
        if (retained_indices.is_valid())
            select_training_rows_gpu(model, retained_indices, states);
        return;
    }
    // One normal per local axis: the random-axis split direction, sampled on
    // the host exactly like the legacy grow path it replaces.
    std::vector<float> samples(3 * count);
    std::normal_distribution<float> normal(0.F, 1.F);
    for (float& value : samples)
        value = normal(random);
    const auto random_tensor =
        photara_tensor::Tensor::from_vector(samples, {count, std::size_t{3}}, model.means.device());
    using photara_tensor::Tensor;
    using RemapRows = Tensor (*)(const Tensor&, const Tensor&, const Tensor&, std::size_t);
    RemapRows remap_rows = nullptr;
#ifdef PHOTARA_HAS_CUDA_SPLAT
    if (model.means.device() == photara_tensor::Device::CUDA)
        remap_rows = photara_tensor::cuda::remap_append_rows;
#endif
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (model.means.device() == photara_tensor::Device::Vulkan)
        remap_rows = photara_tensor::vulkan::remap_append_rows;
#endif
    if (remap_rows) {
        // Split original parents before the single final gather/append. No
        // full retained model or optimizer copy is materialized first.
        const auto source_parents =
            retained_indices.is_valid() ? retained_indices.index_select(0, parents) : parents;
        auto children = select_model_rows(model, source_parents);
        const auto selected_screen = screen_sizes.index_select(0, parents);
        detail::split_gaussians(
            model, children, source_parents, random_tensor, selected_screen,
            detail::SplitMode::igs_random, options.prune_opacity, 0.F);
        detail::zero_adam_rows(source_parents, states.values);
        if (states.sh_quant)
            detail::sh_adam_quant_zero_rows(*states.sh_quant, source_parents);
        const auto merge = [&](Tensor& original, const Tensor& added) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (original.device() == photara_tensor::Device::Vulkan &&
                photara_tensor::vulkan::try_compact_append_rows_(
                    original, retained_indices, added, count))
                return;
#endif
            original = remap_rows(original, retained_indices, added, count);
        };
        merge(model.means, children.means);
        merge(model.log_scales, children.log_scales);
        merge(model.quaternions, children.quaternions);
        merge(model.opacity_logits, children.opacity_logits);
        merge(model.sh, children.sh);
        if (model.normal_features.is_valid())
            merge(model.normal_features, children.normal_features);
        model.filter_3d = {};
        for (auto* state : states) {
            if (!state->first.is_valid() || !state->second.is_valid())
                continue;
            merge(state->first, {});
            merge(state->second, {});
        }
        if (states.sh_quant && states.sh_quant->active()) {
            merge(states.sh_quant->first, {});
            merge(states.sh_quant->packed, {});
            merge(states.sh_quant->bounds, {});
        }
        return;
    }
    if (retained_indices.is_valid())
        select_training_rows_gpu(model, retained_indices, states);
    grow_parents_gpu(
        model, parents, screen_sizes, detail::SplitMode::igs_random, random_tensor,
        options.prune_opacity, 0.F, false, states);
}

void grow_parents_gpu(
    GaussianModel& model,
    const photara_tensor::Tensor& parents,
    const photara_tensor::Tensor& screen_sizes,
    const detail::SplitMode mode,
    const photara_tensor::Tensor& samples,
    const float minimum_opacity,
    const float split_at_screen_size,
    const bool keep_parent_adam,
    const AdamStates& states) {
    const std::size_t count = parents.numel();
    if (count == 0)
        return;
    GaussianModel children = select_model_rows(model, parents);
    const auto split_samples =
        samples.is_valid()
            ? samples
            : photara_tensor::Tensor::zeros({count, std::size_t{3}}, model.means.device());
    const auto selected_screen = screen_sizes.index_select(0, parents);
    detail::split_gaussians(
        model, children, parents, split_samples, selected_screen, mode, minimum_opacity,
        split_at_screen_size);
    // Splitting mutates the retained parent as well as creating a child, so
    // both rows start with clean optimizer moments.
    if (!keep_parent_adam) {
        detail::zero_adam_rows(parents, states.values);
        if (states.sh_quant)
            detail::sh_adam_quant_zero_rows(*states.sh_quant, parents);
    }
    append_model(model, children);
    for (detail::AdamState* state : states)
        append_zero_adam(*state, count);
    if (states.sh_quant)
        detail::sh_adam_quant_append_zeros(*states.sh_quant, count);
}

} // namespace gpu_detail

photara_tensor::Tensor AdcPlusStrategy::growth_candidates(
    const photara_tensor::Tensor& eligible,
    const photara_tensor::Tensor& selected) const {
    return eligible.logical_and(!selected).nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
}

RefinementCounts AdcPlusStrategy::refine(
    GaussianModel& model,
    detail::DensificationStats& stats,
    const unsigned iteration,
    const float scene_extent,
    const mvs::Vec3f& scene_center,
    const TrainingOptions& options,
    const AdamStates& states) const {
    const std::size_t old_count = model.size();
    if (options.densify_clip_screen_size && stats.max_screen_radius.is_valid() &&
        stats.max_screen_radius.numel() == old_count) {
        detail::clip_log_scale_by_screen(
            model.log_scales, stats.max_screen_radius, options.densify_screen_threshold,
            options.densify_screen_clip_hardness);
    }
    const std::size_t count_cap = options.densification_cap;
    auto pruning = detail::adc_plus_prune(
        model, options.prune_opacity, 100.F * scene_extent,
        {scene_center.x(), scene_center.y(), scene_center.z()}, count_cap);
    // Evidence prune: a row that was actually contributing in fewer than two
    // steps of the observation window while carrying soft-floor opacity is a
    // floater in waiting. The opacity floor reuses prune_opacity (12x) so no
    // new strategy parameter is introduced.
    constexpr float k_evidence_visible_steps = 2.F;
    constexpr float k_low_visibility_opacity_factor = 12.F;
    const float low_visibility_opacity =
        std::max(k_low_visibility_opacity_factor * options.prune_opacity, 1e-4F);
    auto keep_indices = pruning.keep_indices;
    std::size_t evidence_pruned = 0;
    if (keep_indices.numel() != 0) {
        const auto kept_counts = stats.count.index_select(0, keep_indices);
        const auto kept_opacities = pruning.opacities.index_select(0, keep_indices);
        const auto evidence = kept_counts.ge(k_evidence_visible_steps);
        const auto supported = evidence.logical_or(kept_opacities.ge(low_visibility_opacity));
        const auto supported_positions =
            supported.nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
        if (supported_positions.numel() != 0) {
            evidence_pruned = keep_indices.numel() - supported_positions.numel();
            keep_indices = keep_indices.index_select(0, supported_positions);
        }
    }
    const std::size_t retained = keep_indices.numel();
    auto retained_gradient = stats.gradient.index_select(0, keep_indices);
    auto retained_count = stats.count.index_select(0, keep_indices);
    auto retained_screen = stats.max_screen_radius.index_select(0, keep_indices);
    auto retained_opacity = pruning.opacities.index_select(0, keep_indices);
    gpu_detail::select_training_rows_gpu(model, keep_indices, states);
    const std::size_t pruned = old_count - retained;

    const std::size_t growth_cap = stats.growth_cap == 0
                                       ? count_cap
                                       : std::min(count_cap, std::max(old_count, stats.growth_cap));
    const std::size_t capacity = growth_cap > retained ? growth_cap - retained : 0;
    auto selected = photara_tensor::Tensor::zeros_bool({retained}, model.means.device());
    std::size_t selected_count = 0;
    std::size_t replacement_selected = 0;
    std::size_t oversized_selected_count = 0;
    std::size_t growth_selected_count = 0;
    if (capacity != 0 && retained != 0) {
        const auto growth_eligible = retained_count.gt(0.F);
        std::size_t extra_budget = 0;
        const unsigned grow_stop_iter = grow_stop_iteration(options);
        if (iteration < grow_stop_iter && selected_count < capacity) {
            auto growth_mask = growth_eligible.logical_and(
                retained_gradient.gt(options.densify_gradient_threshold));
            const auto eligible_count = growth_mask.nonzero().numel();
            const std::size_t threshold_growth = static_cast<std::size_t>(
                std::llround(eligible_count * options.densify_select_fraction));
            extra_budget =
                threshold_growth > pruning.pruned ? threshold_growth - pruning.pruned : 0;
            extra_budget = std::min(extra_budget, capacity - selected_count);
        }

        const bool sampled_oversize = options.densify_oversize_split_fraction > 0.F;
        if (sampled_oversize) {
            // Recycled slots remain usable at the cap. Previously generic
            // replacements consumed every freed slot before size repair.
            const std::size_t repair_budget =
                std::min(capacity, extra_budget + std::min(pruning.pruned, capacity));
            std::size_t n_oversize = repair_budget == 0
                                         ? 0
                                         : static_cast<std::size_t>(std::llround(
                                               static_cast<double>(repair_budget) *
                                               options.densify_oversize_split_fraction));
            n_oversize = std::min(n_oversize, repair_budget);
            auto oversize_weights = detail::densify_oversize_weights(
                retained_gradient, retained_screen, options.densify_screen_threshold,
                options.densify_oversize_score_blend);
            oversize_weights = oversize_weights.masked_fill(selected, 0.F);
            oversize_weights = oversize_weights.masked_fill(growth_eligible.logical_not(), 0.F);
            auto oversize_indices =
                oversize_weights.gt(0.F).nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
            n_oversize = std::min(n_oversize, oversize_indices.numel());
            if (n_oversize != 0) {
                auto sampled =
                    gpu_detail::weighted_sample_without_replacement(oversize_weights, n_oversize);
                selected.index_fill_(0, sampled, 1.F);
                selected_count += n_oversize;
                oversized_selected_count = n_oversize;
            }
        } else {
            auto oversized =
                growth_eligible.logical_and(retained_screen.gt(options.densify_screen_threshold));
            oversized = oversized.logical_and(!selected);
            auto oversized_indices = oversized.nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
            const std::size_t oversized_count =
                std::min(oversized_indices.numel(), capacity - selected_count);
            if (oversized_count != 0) {
                if (oversized_count != oversized_indices.numel())
                    oversized_indices = oversized_indices.slice(0, 0, oversized_count);
                selected.index_fill_(0, oversized_indices, 1.F);
                selected_count += oversized_count;
                oversized_selected_count = oversized_count;
            }
        }

        // Repair large splats first, then spend the remaining recycled slots
        // on ordinary replacements. All paths select disjoint parent rows.
        const std::size_t repair_growth =
            selected_count > pruning.pruned ? selected_count - pruning.pruned : 0;
        if (sampled_oversize)
            extra_budget -= std::min(extra_budget, repair_growth);
        auto visible_indices = growth_eligible.logical_and(!selected).nonzero().squeeze(1).to(
            photara_tensor::DataType::Int32);
        const std::size_t replacement_count = std::min(
            {pruning.pruned > selected_count ? pruning.pruned - selected_count : 0,
             capacity - selected_count, visible_indices.numel()});
        if (replacement_count != 0) {
            auto weights = options.densify_relocate
                               ? retained_gradient.index_select(0, visible_indices)
                               : retained_opacity.index_select(0, visible_indices);
            auto sampled_slots = photara_tensor::Tensor::multinomial(
                weights.clamp_min(1e-12F), static_cast<int>(replacement_count), false);
            auto sampled =
                visible_indices.index_select(0, sampled_slots).to(photara_tensor::DataType::Int32);
            selected.index_fill_(0, sampled, 1.F);
            selected_count += replacement_count;
            replacement_selected = replacement_count;
        }

        if (extra_budget > 0 && selected_count < capacity) {
            auto growth_mask = growth_eligible.logical_and(
                retained_gradient.gt(options.densify_gradient_threshold));
            auto growth_indices = growth_candidates(growth_mask, selected);
            const std::size_t growth_count =
                std::min({extra_budget, capacity - selected_count, growth_indices.numel()});
            if (growth_count != 0) {
                const auto raw_weights = retained_gradient.index_select(0, growth_indices);
                const auto weights =
                    detail::adc_plus_footprint_weights(
                        raw_weights, retained_screen.index_select(0, growth_indices))
                        .clamp_min(1e-12F);
                auto sampled_slots =
                    photara_tensor::Tensor::multinomial(weights, static_cast<int>(growth_count), false);
                auto sampled =
                    growth_indices.index_select(0, sampled_slots).to(photara_tensor::DataType::Int32);
                selected.index_fill_(0, sampled, 1.F);
                growth_selected_count = growth_count;
            }
        }
    }

    auto split_parents = selected.nonzero().squeeze(1).to(photara_tensor::DataType::Int32);
    gpu_detail::grow_parents_gpu(
        model, split_parents, retained_screen, detail::SplitMode::adc_covariance, {},
        options.prune_opacity, options.densify_screen_threshold, options.densify_keep_parent_adam,
        states);
    const float remaining_progress =
        1.F - static_cast<float>(iteration) / std::max(1.F, static_cast<float>(options.iterations));
    detail::apply_adc_decay(
        model,
        // Calibrated for the shared 200-step refinement interval; the
        // optional scale factor defaults to zero (matching Brush).
        options.opacity_decay * std::max(remaining_progress, 0.F),
        options.scale_decay * std::max(remaining_progress, 0.F));
    stats = detail::make_densification_stats(model.size(), model.means.device());
    photara::core::Logger::instance().info(
        name(), "_refine iteration=", iteration, " gaussians=", model.size(),
        " pruned_total=", pruned, " pruned_low_visibility=", evidence_pruned,
        " replacement_selected=", replacement_selected,
        " oversized_selected=", oversized_selected_count,
        " growth_selected=", growth_selected_count, " capacity=", capacity,
        " growth_cap=", growth_cap, " count_cap=", count_cap,
        " growing=", iteration < grow_stop_iteration(options));
    return {split_parents.numel(), pruned};
}

} // namespace photara::splat::densification
