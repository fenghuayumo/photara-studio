#include "densify_photara.hpp"

#include "core/logging.hpp"
#include "densification_internal.hpp"
#include "densify_photara_selection_cuda.hpp"
#include "photara_tensor/cuda/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "../vulkan_backend.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include "photara_tensor/vulkan/ops.hpp"
#endif

namespace photara::splat::densification {
namespace {

// Wall-clock stopwatch for the optional refinement profile. Each selection
// stage ends with a host readback, so the interesting cost is the total
// (recording + queue drain + wait), not the dispatch time alone.
class PhaseClock {
  public:
    void start() {
        started_ = std::chrono::steady_clock::now();
    }
    double split() {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - started_).count();
        started_ = now;
        return elapsed;
    }

  private:
    std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
};

// Device counters sampled alongside the wall clock. A phase that reports more
// wait than wall time is impossible; a phase whose wait_ms covers most of its
// wall time was stalled draining an earlier phase's recorded work, and a phase
// with many dispatches but little wait is CPU-bound in command recording.
struct DeviceCounters {
    double wait_ms{};
    std::uint64_t dispatches{};
    // Buffer pool traffic, in the same sample: a refine that allocates its
    // whole working set again every event shows up here, not in the wait.
    std::uint64_t pool_hits{};
    std::uint64_t pool_misses{};
    std::uint64_t pool_miss_bytes{};
    std::uint64_t pool_drops{};
    std::uint64_t pool_drop_bytes{};
};

DeviceCounters device_counters() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (photara_tensor::vulkan::available()) {
        const auto pool = photara_tensor::vulkan::buffer_pool_stats();
        return {
            photara_tensor::vulkan::device_wait_ms(),
            photara_tensor::vulkan::dispatch_count(),
            pool.hits,
            pool.misses,
            pool.miss_bytes,
            pool.drops,
            pool.drop_bytes};
    }
#endif
    return {};
}

// Device busy milliseconds, from the timestamp profiler. A phase's wall time
// splits into this, the fence wait reported by device_counters(), and the host
// remainder - command recording, tensor plumbing, driver allocation - which is
// the number that says whether the next fix belongs in a shader or in the
// runtime.
double device_busy_ms() {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (photara_tensor::vulkan::available())
        return photara_tensor::vulkan::device_busy_ms();
#endif
    return 0.0;
}

// "Sort `values` in the requested order and keep the front `count` of the rows
// `mask` selects." Vulkan resolves ranks and thresholds on the GPU, with one
// final count readback and no sort. It preserves the bitonic-selected set and caps
// itself at the number of qualifying rows, so the caller never needs a
// separate count. CUDA uses its device Tensor sort; CPU retains host sorting.
photara_tensor::Tensor select_front(
    const photara_tensor::Tensor& values,
    const photara_tensor::Tensor& mask,
    const std::size_t count,
    const bool descending,
    std::size_t* selected = nullptr) {
    if (selected != nullptr)
        *selected = 0;
    if (count == 0 || values.numel() == 0)
        return {};
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (values.device() == photara_tensor::Device::Vulkan) {
        std::uint32_t emitted = 0;
        auto picked = photara_tensor::vulkan::select_topk_indices(
            values, mask, static_cast<std::uint32_t>(count), descending, &emitted);
        if (selected != nullptr)
            *selected = emitted;
        return picked;
    }
#endif
    const float sentinel = descending ? -std::numeric_limits<float>::infinity()
                                      : std::numeric_limits<float>::infinity();
    const auto ranked = values.masked_fill(mask.logical_not(), sentinel).sort(0, descending);
    const std::size_t found = std::min(count, mask.count_nonzero());
    if (selected != nullptr)
        *selected = found;
    if (found == 0)
        return {};
    return ranked.second.slice(0, 0, found).to(photara_tensor::DataType::Int32);
}

// Device form of the same selection restricted to one order statistic. The
// caller only needs the value, never the indices.
bool device_select_nth(
    const photara_tensor::Tensor& values,
    const photara_tensor::Tensor& mask,
    const std::size_t rank,
    const bool descending,
    float* value) {
    if (rank == 0 || rank > std::numeric_limits<std::uint32_t>::max())
        return false;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (values.device() == photara_tensor::Device::Vulkan)
        return photara_tensor::vulkan::select_nth_value(
            values, mask, static_cast<std::uint32_t>(rank), descending, value);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (values.device() == photara_tensor::Device::CUDA)
        return photara_tensor::cuda::select_nth_value(
            values, mask, static_cast<std::uint32_t>(rank), descending, value);
#endif
    return false;
}

photara_tensor::Tensor compact_rows(const photara_tensor::Tensor& mask, std::size_t count) {
    using photara_tensor::DataType;
    using photara_tensor::Device;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (mask.device() == Device::Vulkan)
        return photara_tensor::vulkan::nonzero(mask, count, DataType::Int32).squeeze(1);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (mask.device() == Device::CUDA && mask.numel() <= std::numeric_limits<int>::max())
        return photara_tensor::cuda::nonzero(mask, count, DataType::Int32).squeeze(1);
#endif
    return mask.nonzero().squeeze(1).to(DataType::Int32);
}

// Upper median of the entries selected by `positive`, computed on the device:
// the host rule was nth_element at position size/2 over the positive subset,
// which is the same order statistic. Unselected entries are pushed to +inf so
// they cannot enter the prefix, and NaN inputs (never positive, never finite)
// are replaced on the way in.
float positive_upper_median(
    const photara_tensor::Tensor& values,
    const photara_tensor::Tensor& positive,
    const std::size_t positive_count) {
    if (positive_count == 0)
        return 0.F;
    // Order statistic, not a sort: the device radix select resolves the exact
    // (middle + 1)-th smallest positive value without sorting or downloading
    // histogram bins.
    float selected = 0.F;
    if (device_select_nth(values, positive, positive_count / 2 + 1, false, &selected)) {
        return selected;
    }
    auto ranked =
        values.masked_fill(positive.logical_not(), std::numeric_limits<float>::infinity());
    auto sorted = ranked.sort(0, false);
    const std::size_t middle = positive_count / 2;
    const auto value =
        sorted.first.slice(0, middle, middle + 1).to(photara_tensor::Device::CPU).to_vector();
    return value.empty() ? 0.F : value.front();
}

photara_tensor::Tensor weighted_gumbel_sample(
    const photara_tensor::Tensor& weights,
    const std::size_t requested,
    std::mt19937& random,
    double* count_ms = nullptr,
    double* sort_ms = nullptr) {
    if (requested == 0 || weights.numel() == 0)
        return {};
    const auto next_seed = [&random] {
        const std::uint64_t high = random();
        const std::uint64_t low = random();
        return (high << 32) | low;
    };
    if (weights.device() == photara_tensor::Device::CUDA)
        return gpu_detail::densify_photara_weighted_sample_cuda(weights, requested, next_seed(), count_ms, sort_ms);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (weights.device() == photara_tensor::Device::Vulkan) {
        // Keep the million-row selection on the GPU. Downloading all weights
        // for a host partial_sort left the queue idle at every Densify Photara refinement.
        PhaseClock clock;
        clock.start();
        const auto scores = detail::vulkan_backend::photara_gumbel_scores(weights, next_seed());
        const auto eligible = scores.isfinite();
        if (count_ms)
            *count_ms += clock.split();
        // Callers mark the selected set, so only the cutoff needs to use
        // CUDA's descending (score, row) ordering.
        auto picked = photara_tensor::vulkan::select_topk_indices(
            scores, eligible, static_cast<std::uint32_t>(std::min(requested, weights.numel())), true,
            photara_tensor::vulkan::IndexTieBreak::largest_first);
        if (sort_ms)
            *sort_ms += clock.split();
        return picked;
    }
#endif
    const auto values = weights.to_vector();
    std::uniform_real_distribution<float> uniform(1e-7F, 1.F - 1e-7F);
    std::vector<std::pair<float, int>> scores;
    scores.reserve(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        const float weight = values[index];
        if (!std::isfinite(weight) || !(weight > 0.F))
            continue;
        const float u = uniform(random);
        scores.emplace_back(std::log(weight) - std::log(-std::log(u)), static_cast<int>(index));
    }
    const std::size_t count = std::min(requested, scores.size());
    if (count == 0)
        return {};
    std::partial_sort(
        scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(count), scores.end(),
        std::greater<>());
    std::vector<int> indices(count);
    for (std::size_t i = 0; i < count; ++i)
        indices[i] = scores[i].second;
    return photara_tensor::Tensor::from_vector(indices, {count}, weights.device());
}

struct ExchangeEvidence {
    photara_tensor::Tensor peak, views, opacity, gradient, growth_weights, detail_scores, edge_pair;
    photara_tensor::Tensor max_mass;
};

// All inputs are in the order left by ordinary pruning. Keep the selected
// parents out of both pools, then compact once more only if a swap is possible.
std::size_t exchange_weak_rows(
    const ExchangeEvidence& evidence,
    float gradient_threshold,
    std::size_t budget,
    std::mt19937 random,
    photara_tensor::Tensor& weak_windows,
    photara_tensor::Tensor& keep_indices,
    photara_tensor::Tensor& screen,
    std::size_t& edge_candidates,
    DensifyPhotaraSelection& selection) {
    using photara_tensor::Tensor;
    constexpr float weak_peak = 0.02F;
    constexpr float surface_opacity = 0.1F;
    constexpr float required_windows = 3.F;
    const auto& [peak, views, opacity, gradient, growth_weights, detail_scores, edge_pair, max_mass] = evidence;
    if (!max_mass.is_valid() || !edge_pair.is_valid()) {
        // A short window with no sampled frame cannot establish low contribution.
        weak_windows = {};
        return 0;
    }
    const auto count = peak.numel();
    const auto supported = views.ge(2.F);
    // Missing observations break the streak. A thin but important edge can
    // veto removal with a single strong pixel, gradient or cross-view pair.
    auto weak = supported.logical_and(peak.gt(0.F)).logical_and(peak.lt(weak_peak))
                    .logical_and(opacity.lt(surface_opacity)).logical_and(gradient.le(gradient_threshold));
    if (detail_scores.is_valid())
        weak = weak.logical_and(detail_scores.le(0.F));
    // Require actual sampled support, below one fully covered pixel in
    // every sampled image. Low peak opacity alone misses broad surfaces.
    weak = weak.logical_and(max_mass.gt(0.F)).logical_and(max_mass.lt(1.F))
               .logical_and(edge_pair.le(0.F));
    const bool has_history = weak_windows.is_valid();
    weak_windows = (has_history ? weak_windows.add(1.F) : Tensor::full({count}, 1.F, peak.device()))
                       .masked_fill(weak.logical_not(), 0.F);
    if (!has_history || !budget)
        return 0;
    if (selection.parents.numel())
        weak_windows.index_fill_(0, selection.parents, 0.F);
    const auto eligible = weak_windows.ge(required_windows);
    const auto available = eligible.count_nonzero();
    if (!available)
        return 0;

    // The weaker of two angularly separated observations must independently
    // support a missing target edge. No gradient-only fallback for extra slots.
    // Protect even faint pairs above, but only pay for clearly unresolved
    // edges or strokes with a clear contrast deficit.
    constexpr float min_edge_score = 0.125F;
    auto demand = supported.logical_and(peak.ge(weak_peak))
                      .logical_and(opacity.ge(surface_opacity))
                      .logical_and(edge_pair.ge(min_edge_score))
                      .logical_and(growth_weights.gt(0.F))
                      .logical_and(growth_weights.isfinite());
    if (selection.parents.numel())
        demand.index_fill_(0, selection.parents, 0.F);
    edge_candidates = demand.count_nonzero();
    if (!edge_candidates)
        return 0;
    // Let demand limit turnover as well as the fixed cap. Sample only the
    // compact candidate set and map it back to ordinary survivor indices.
    const auto candidates = compact_rows(demand, edge_candidates);
    const auto weights = growth_weights.index_select(0, candidates).mul(edge_pair.index_select(0, candidates));
    const auto requested = std::min({budget, available, (edge_candidates + 49) / 50});
    const auto sampled = weighted_gumbel_sample(weights, requested, random);
    if (!sampled.numel())
        return 0;
    const auto parents = candidates.index_select(0, sampled);
    const auto swaps = parents.numel();

    // Sort only confirmed weak rows, and only when some of them will stay.
    auto victims = compact_rows(eligible, available);
    if (available > swaps) {
        const auto rank = max_mass.index_select(0, victims).sort(0, false).second;
        victims = victims.index_select(0, rank.slice(0, 0, swaps));
    }
    auto survive = Tensor::ones_bool({count}, peak.device());
    survive.index_fill_(0, victims, 0.F);
    const auto rows = compact_rows(survive, count - swaps);
    auto chosen = Tensor::zeros_bool({count}, peak.device());
    if (selection.parents.numel())
        chosen.index_fill_(0, selection.parents, 1.F);
    chosen.index_fill_(0, parents, 1.F);
    selection.parents = compact_rows(chosen.index_select(0, rows), selection.parents.numel() + swaps);
    selection.growth += swaps;
    keep_indices = keep_indices.is_valid() ? keep_indices.index_select(0, rows) : rows;
    screen = screen.index_select(0, rows);
    weak_windows = weak_windows.index_select(0, rows);
    return swaps;
}

} // namespace

DensifyPhotaraSelection select_densify_photara_parents(
    const photara_tensor::Tensor& replacement_weights,
    const photara_tensor::Tensor& oversize_scores,
    const photara_tensor::Tensor& growth_weights,
    const std::size_t replacement_slots,
    const std::size_t desired_growth,
    const std::size_t capacity,
    std::mt19937* random,
    DensifyPhotaraSelectionProfile* profile,
    const std::size_t reserved_growth_slots,
    const photara_tensor::Tensor& detail_scores) {
    DensifyPhotaraSelection result;
    const auto device = replacement_weights.device();
    std::mt19937 fallback_random(0);
    std::mt19937& selection_random = random ? *random : fallback_random;
    auto chosen = photara_tensor::Tensor::zeros_bool({replacement_weights.numel()}, device);
    PhaseClock clock;
    clock.start();
    const std::size_t replacement_capacity = std::min(replacement_slots, capacity);
    // Share the growth quota only when it would already fill the model.
    // At the cap a detail pick consumes a reservation, never an extra row.
    const auto reserve = std::min(replacement_capacity, reserved_growth_slots);
    const auto free_slots = capacity - replacement_capacity;
    const auto growth_budget = std::min(desired_growth, free_slots + reserve);
    const bool extra_detail = detail_scores.is_valid() && free_slots > desired_growth;
    if (detail_scores.is_valid() && !extra_detail && (free_slots || reserve)) {
        const auto requested = std::max<std::size_t>(1, growth_budget / 8);
        const auto detail = weighted_gumbel_sample(
            detail_scores, requested, selection_random);
        result.detail = detail.numel();
        result.growth = result.detail;
        if (result.detail)
            chosen.index_fill_(0, detail, 1.F);
    }
    const auto reserved_budget = std::min(reserve, desired_growth);
    if (reserved_budget > result.growth && growth_weights.is_valid()) {
        const auto growth = weighted_gumbel_sample(
            result.detail ? growth_weights.masked_fill(chosen, 0.F) : growth_weights,
            reserved_budget - result.growth, selection_random,
            profile ? &profile->growth_count_ms : nullptr,
            profile ? &profile->growth_sort_ms : nullptr);
        result.growth += growth.numel();
        if (growth.numel())
            chosen.index_fill_(0, growth, 1.F);
    }
    if (profile)
        profile->growth_gumbel_ms = clock.split();
    const auto replacement = weighted_gumbel_sample(
        result.growth ? replacement_weights.masked_fill(chosen, 0.F) : replacement_weights,
        replacement_capacity - std::min(reserve, result.growth), selection_random,
        profile ? &profile->replacement_count_ms : nullptr,
        profile ? &profile->replacement_sort_ms : nullptr);
    if (profile)
        profile->replacement_gumbel_ms = clock.split();
    result.replacement = replacement.numel();
    if (result.replacement)
        chosen.index_fill_(0, replacement, 1.F);
    clock.start();
    std::size_t remaining = capacity - result.replacement - result.growth;
    if (remaining && oversize_scores.is_valid()) {
        const auto eligible = oversize_scores.isfinite()
                                  .logical_and(oversize_scores.gt(0.F))
                                  .logical_and(chosen.logical_not());
        // Rank actual severity, never the storage position. Equal scores are
        // equivalent; no later truncation can evict replacements.
        auto ranked = select_front(oversize_scores, eligible, remaining, true, &result.oversized);
        if (result.oversized) {
            chosen.index_fill_(0, ranked, 1.F);
            remaining -= result.oversized;
        }
    }
    if (profile)
        profile->oversized_rank_ms = clock.split();
    clock.start();
    if (remaining && desired_growth > result.growth && growth_weights.is_valid()) {
        const auto growth = weighted_gumbel_sample(
            growth_weights.masked_fill(chosen, 0.F), std::min(remaining, desired_growth - result.growth),
            selection_random, profile ? &profile->growth_count_ms : nullptr,
            profile ? &profile->growth_sort_ms : nullptr);
        if (growth.numel()) {
            chosen.index_fill_(0, growth, 1.F);
            result.growth += growth.numel();
            remaining -= growth.numel();
        }
    }
    if (extra_detail && remaining) {
        // Allocate up to 0.5% of retained rows per refinement independently of
        // the gradient count. Keep the regular sampler's RNG stream intact.
        const auto limit = std::max<std::size_t>(1, replacement_weights.numel() / 200);
        auto seed_source = selection_random;
        std::mt19937 detail_random(seed_source());
        const auto detail = weighted_gumbel_sample(
            detail_scores.masked_fill(chosen, 0.F), std::min(remaining, limit), detail_random);
        result.detail = detail.numel();
        if (result.detail) {
            chosen.index_fill_(0, detail, 1.F);
            result.growth += result.detail;
        }
    }
    if (profile)
        profile->growth_gumbel_ms += clock.split();
    clock.start();
    result.parents = compact_rows(chosen, result.replacement + result.oversized + result.growth);
    if (profile)
        profile->compact_ms = clock.split();
    return result;
}

RefinementCounts DensifyPhotaraStrategy::refine(
    GaussianModel& model,
    detail::DensificationStats& stats,
    const unsigned iteration,
    const float scene_extent,
    const mvs::Vec3f& scene_center,
    const TrainingOptions& options,
    std::mt19937& random,
    const AdamStates& states) const {
    const std::size_t old_count = model.size();
    if (!is_refinement_iteration(iteration, options) || old_count == 0)
        return {};
    const bool profile_refine = std::getenv("SPLAT_DENSIFY_PHOTARA_PROFILE") != nullptr;
    const DeviceCounters refine_start_counters =
        profile_refine ? device_counters() : DeviceCounters{};
    auto phase_started = std::chrono::steady_clock::now();
    const auto phase_ms = [&phase_started]() {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed =
            std::chrono::duration<double, std::milli>(now - phase_started).count();
        phase_started = now;
        return elapsed;
    };
    double phase_busy = profile_refine ? device_busy_ms() : 0.0;
    const auto phase_gpu = [&phase_busy, profile_refine]() {
        if (!profile_refine)
            return 0.0;
        const double now = device_busy_ms();
        const double delta = now - phase_busy;
        phase_busy = now;
        return delta;
    };

    // The host path clips oversize splats before it reads any statistics, so
    // the mask below already sees the clipped scales.
    if (oversize_penalty_at(options, iteration) > 0.F)
        detail::clip_log_scale_by_screen(
            model.log_scales, stats.max_screen_radius, options.oversize_screen_limit,
            options.oversize_clip_hardness);

    auto masks = detail::prune_masks(
        model, options.prune_opacity, 100.F * scene_extent,
        {scene_center.x(), scene_center.y(), scene_center.z()});
    const double masks_ms = profile_refine ? phase_ms() : 0.0;
    const double masks_gpu = phase_gpu();
    // Rows below the opacity floor are not pruned outright: the host path
    // keeps every non-hard row and spends at most `dense_recycle_fraction` of
    // the model on the least opaque of them.
    const auto recycled_rows = masks.keep.logical_not().logical_and(masks.hard.logical_not());
    auto keep = masks.hard.logical_not();

    // Low-opacity recycling: at most `dense_recycle_fraction` of the model,
    // hard-pruned rows included, spent on the least opaque rows.
    const std::size_t hard_count = masks.hard.count_nonzero();
    const std::size_t recycle_limit = static_cast<std::size_t>(std::ceil(
        static_cast<double>(old_count) *
        static_cast<double>(std::clamp(options.dense_recycle_fraction, 0.F, 1.F))));
    const std::size_t opacity_budget = recycle_limit > hard_count ? recycle_limit - hard_count : 0;
    if (opacity_budget != 0) {
        // Recycling is the `opacity_budget` least opaque rows below the floor;
        // the op caps itself at the rows that exist, which is the count the
        // old `min(opacity_budget, low_count)` read back for.
        std::size_t drop = 0;
        auto recycled = select_front(masks.opacities, recycled_rows, opacity_budget, false, &drop);
        if (drop != 0) {
            // The released rows never re-enter `keep`; clearing them here
            // replaces the mask-and-negate round trip the host rule needed.
            keep.index_fill_(0, recycled, 0.F);
        }
    }

    // Argmax stays on the device and resolves opacity ties by lowest index.
    const auto best =
        masks.opacities
            .masked_fill(
                masks.opacities.isfinite().logical_not(), -std::numeric_limits<float>::infinity())
            .argmax()
            .reshape({1})
            .to(photara_tensor::DataType::Int32);
    auto best_mask = photara_tensor::Tensor::zeros_bool({old_count}, model.means.device());
    if (best.numel() != 0)
        best_mask.index_fill_(0, best, 1.F);
    keep = keep.logical_or(best_mask.logical_and(masks.hard.logical_not()));
    const double recycle_ms = profile_refine ? phase_ms() : 0.0;
    const double recycle_gpu = phase_gpu();

    std::size_t retained = keep.count_nonzero();
    if (retained > options.densification_cap) {
        // Cap: drop the least opaque survivors, never the rescued row.
        // Keeping `best_mask` out of the candidate set is the same protection
        // the removed `best_kept` readback provided, without the round trip.
        const auto removable = keep.logical_and(best_mask.logical_not());
        std::size_t remove = 0;
        auto clamped = select_front(
            masks.opacities, removable, retained - options.densification_cap, false, &remove);
        if (remove != 0) {
            keep.index_fill_(0, clamped, 0.F);
            retained -= remove;
        }
    }

    // A zero-prune refinement keeps storage order unchanged. When pruning,
    // compact only the row map now; defer model/Adam copies until append.
    photara_tensor::Tensor keep_indices;
    if (retained != old_count)
        keep_indices = compact_rows(keep, retained);
    std::size_t pruned = old_count - retained;
    const auto retain = [&](const photara_tensor::Tensor& tensor) {
        return keep_indices.is_valid() ? tensor.index_select(0, keep_indices) : tensor;
    };
    auto retained_screen = retain(stats.max_screen_radius);
    const double prune_ms = profile_refine ? phase_ms() : 0.0;
    const double prune_gpu = phase_gpu();
    // Deferred model/Adam copies are accounted for in growth_ms below.
    const double remap_ms = profile_refine ? phase_ms() : 0.0;
    const double remap_gpu = phase_gpu();

    const std::size_t growth_cap =
        stats.growth_cap == 0
            ? options.densification_cap
            : std::min(options.densification_cap, std::max(old_count, stats.growth_cap));
    std::size_t capacity = growth_cap > retained ? growth_cap - retained : 0;
    const bool allow_growth = iteration < grow_stop_iteration(options);
    const bool track_contribution = allow_growth && old_count == options.densification_cap &&
        stats.contribution_peak.is_valid() && recycle_limit > 0;
    const float remaining_progress =
        1.F - static_cast<float>(iteration) / std::max(1.F, static_cast<float>(options.iterations));
    const auto decay_adc = [&]() {
        detail::apply_adc_decay(
            model, options.opacity_decay * std::max(remaining_progress, 0.F),
            options.scale_decay * std::max(remaining_progress, 0.F));
    };
    if (capacity == 0 && !track_contribution) {
        if (keep_indices.is_valid())
            gpu_detail::select_training_rows_gpu(model, keep_indices, states);
        decay_adc();
        stats = detail::make_densification_stats(model.size(), model.means.device());
        return {0, pruned};
    }

    const auto retained_count = retain(stats.count);
    const auto retained_gradient = retain(stats.gradient);
    const auto retained_priority = retain(stats.priority);
    const auto retained_opacity = retain(masks.opacities);
    const auto candidate = retained_count.gt(0.F);
    // Persistent oversize evidence per contributing observation.
    const auto priority = retained_priority.div(retained_count.clamp_min(1.F));
    const auto positive = candidate.logical_and(priority.gt(0.F));
    photara_tensor::Tensor oversized, growth_mask;
    if (allow_growth) {
        oversized = candidate.logical_and(retained_screen.gt(options.densify_screen_threshold));
        growth_mask = candidate.logical_and(retained_gradient.gt(options.densify_gradient_threshold));
    }
    std::size_t positive_count = 0, growth_candidates = 0, oversized_count = 0;
    using CountMasks = std::vector<std::size_t>(*)(const std::vector<photara_tensor::Tensor>&);
    CountMasks count_masks = nullptr;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (model.means.device() == photara_tensor::Device::Vulkan)
        count_masks = photara_tensor::vulkan::count_masks;
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (model.means.device() == photara_tensor::Device::CUDA &&
        positive.numel() <= std::numeric_limits<int>::max())
        count_masks = photara_tensor::cuda::count_masks;
#endif
    if (count_masks) {
        const auto counts = count_masks(
            allow_growth ? std::vector<photara_tensor::Tensor>{positive, growth_mask, oversized}
                         : std::vector<photara_tensor::Tensor>{positive});
        positive_count = counts[0];
        if (allow_growth) {
            growth_candidates = counts[1];
            oversized_count = counts[2];
        }
    } else {
        positive_count = positive.count_nonzero();
        if (allow_growth) {
            growth_candidates = growth_mask.count_nonzero();
            oversized_count = oversized.count_nonzero();
        }
    }
    const double stats_ms = profile_refine ? phase_ms() : 0.0;
    const double stats_gpu = phase_gpu();
    float priority_median = 1.F;
    if (positive_count != 0)
        priority_median =
            std::max(positive_upper_median(priority, positive, positive_count), 1e-9F);
    const double median_ms = profile_refine ? phase_ms() : 0.0;
    const double median_gpu = phase_gpu();
    const auto edge_factor = priority.masked_fill(priority.gt(0.F).logical_not(), 0.F)
                                 .div(priority_median)
                                 .clamp_max(10.F)
                                 .mul(0.25F)
                                 .add(1.F);

    // Saturate observation support so frequently visited regions cannot
    // dominate a large scene. A single observation still qualifies.
    const auto support = retained_count.div(retained_count.add(1.F));
    const auto supported_edge = edge_factor.mul(support);
    const auto replacement_weights =
        retained_opacity.mul(supported_edge).masked_fill(candidate.logical_not(), 0.F);

    photara_tensor::Tensor growth_weights;
    photara_tensor::Tensor detail_scores;
    std::size_t desired_growth = 0;
    if (allow_growth) {
        // On-screen oversize rows are sampled twice as often as the rest.
        const auto screen_factor = photara_tensor::Tensor::full({retained}, 1.F, model.means.device())
                                       .masked_fill(oversized, 2.F);
        // A translucent edge can still grow, with less weight than an opaque
        // surface carrying the same projected gradient.
        growth_weights = retained_gradient.mul(supported_edge)
                             .mul(retained_opacity.sqrt())
                             .mul(screen_factor)
                             .masked_fill(growth_mask.logical_not(), 0.F);
        if (stats.detail_pair.is_valid()) {
            // The pair already carries visibility and contribution support.
            // Avoid penalizing thin edges a second time by opacity.
            const auto pair = retain(stats.detail_pair);
            detail_scores = pair.square().masked_fill(candidate.logical_not(), 0.F);
        }
        desired_growth = static_cast<std::size_t>(std::llround(
            static_cast<double>(growth_candidates) *
            static_cast<double>(options.densify_select_fraction)));
    }

    const auto oversize_scores =
        allow_growth ? retained_screen.mul(supported_edge).masked_fill(oversized.logical_not(), 0.F)
                     : photara_tensor::Tensor{};
    const double edge_ms = profile_refine ? phase_ms() : 0.0;
    const double edge_gpu = phase_gpu();
    // At the cap, replacements would otherwise consume every available slot.
    // Use a quarter of that capacity for gradient-qualified detail during growth.
    const std::size_t reserved_growth = allow_growth && capacity <= pruned
        ? std::max<std::size_t>(detail_scores.is_valid() ? 1 : 0, capacity / 4)
        : 0;
    // Paired residuals rerank only gradient-qualified growth at capacity.
    // Leave the opacity-based replacement pool and extra swap scores intact.
    photara_tensor::Tensor edge_pair;
    auto ordinary_growth = growth_weights;
    if (track_contribution && stats.exchange_pair.is_valid()) {
        edge_pair = retain(stats.exchange_pair);
        const auto boost = edge_pair.mul(4.F).clamp_max(2.F).add(1.F);
        ordinary_growth = growth_weights.mul(boost);
    }
    DensifyPhotaraSelectionProfile selection_profile;
    auto selection = select_densify_photara_parents(
        replacement_weights, oversize_scores, ordinary_growth, pruned, desired_growth, capacity,
        &random, profile_refine ? &selection_profile : nullptr, reserved_growth, detail_scores);
    photara_tensor::Tensor weak_windows;
    std::size_t exchanged = 0, edge_candidates = 0;
    if (track_contribution) {
        if (stats.weak_windows.is_valid())
            weak_windows = retain(stats.weak_windows);
        // Only supplement full ordinary allocations. Both pruning and growth
        // spend their original quotas, with at most 0.1% extra swaps per window.
        const auto budget = std::min({
            std::max<std::size_t>(1, old_count / 1000),
            recycle_limit > pruned ? recycle_limit - pruned : 0,
            desired_growth > selection.growth ? desired_growth - selection.growth : 0});
        exchanged = exchange_weak_rows(
            {retain(stats.contribution_peak), retain(stats.view_support), retained_opacity,
             retained_gradient, growth_weights, detail_scores,
             edge_pair,
             stats.exchange_mass.is_valid() ? retain(stats.exchange_mass) : photara_tensor::Tensor{}},
            options.densify_gradient_threshold,
            selection.parents.numel() == capacity ? budget : 0, random, weak_windows,
            keep_indices, retained_screen, edge_candidates, selection);
        retained -= exchanged;
        pruned += exchanged;
        capacity += exchanged;
    }
    const auto& split_parents = selection.parents;
    const std::size_t grown = split_parents.numel();
    const double selection_ms = profile_refine ? phase_ms() : 0.0;
    const double selection_gpu = phase_gpu();
    gpu_detail::grow_photara_gpu(
        model, split_parents, retained_screen, options, states, keep_indices,
        allow_growth ? stats.detail_axis : photara_tensor::Tensor{});
    decay_adc();
    if (weak_windows.is_valid() && grown) {
        // Both halves of every split must earn a new history.
        weak_windows.index_fill_(0, split_parents, 0.F);
        weak_windows = photara_tensor::Tensor::cat(
            {weak_windows, photara_tensor::Tensor::zeros({grown}, model.means.device())}, 0);
    }
    stats = detail::make_densification_stats(model.size(), model.means.device());
    stats.weak_windows = std::move(weak_windows);
    const double growth_ms = profile_refine ? phase_ms() : 0.0;
    const double growth_gpu = phase_gpu();

    if (profile_refine) {
        const DeviceCounters end_counters = device_counters();
        const double mib = 1024.0 * 1024.0;
        core::Logger::instance().info(
            "densify_photara_profile iteration=", iteration,
            " wait_ms=", end_counters.wait_ms - refine_start_counters.wait_ms,
            " dispatches=", end_counters.dispatches - refine_start_counters.dispatches,
            " pool_hit=", end_counters.pool_hits - refine_start_counters.pool_hits,
            " pool_miss=", end_counters.pool_misses - refine_start_counters.pool_misses,
            " pool_miss_mib=",
            static_cast<double>(
                end_counters.pool_miss_bytes - refine_start_counters.pool_miss_bytes) /
                mib,
            " pool_drop=", end_counters.pool_drops - refine_start_counters.pool_drops,
            " pool_drop_mib=",
            static_cast<double>(
                end_counters.pool_drop_bytes - refine_start_counters.pool_drop_bytes) /
                mib,
            " masks_ms=", masks_ms, " recycle_ms=", recycle_ms, " prune_ms=", prune_ms,
            " remap_ms=", remap_ms, " selection_ms=", selection_ms, " growth_ms=", growth_ms,
            " gpu_mask_recycle_prune=", masks_gpu, "/", recycle_gpu, "/", prune_gpu,
            " gpu_remap_stats=", remap_gpu, "/", stats_gpu,
            " gpu_median_edge_sel_growth=", median_gpu, "/", edge_gpu, "/", selection_gpu, "/",
            growth_gpu, " | stats_ms=", stats_ms, " median_ms=", median_ms, " edge_ms=", edge_ms,
            " repl_ms=", selection_profile.replacement_gumbel_ms,
            " repl_count_ms=", selection_profile.replacement_count_ms,
            " repl_sort_ms=", selection_profile.replacement_sort_ms,
            " over_ms=", selection_profile.oversized_rank_ms,
            " grow_ms=", selection_profile.growth_gumbel_ms,
            " grow_count_ms=", selection_profile.growth_count_ms,
            " grow_sort_ms=", selection_profile.growth_sort_ms,
            " compact_ms=", selection_profile.compact_ms);
    }

    core::Logger::instance().info(
        "densify_photara_refine iteration=", iteration, " gaussians=", model.size(), " pruned=", pruned,
        " retained=", retained, " replacement_selected=", selection.replacement,
        " oversized_candidates=", oversized_count, " oversized_selected=", selection.oversized,
        " growth_candidates=", growth_candidates,
        " gradient_threshold=", options.densify_gradient_threshold,
        " growth_selected=", selection.growth, " detail_selected=", selection.detail,
        " edge_candidates=", edge_candidates, " exchanged=", exchanged,
        " grown=", grown, " capacity=", capacity,
        " growth_cap=", growth_cap, " growing=", allow_growth);
    return {grown, pruned};
}

} // namespace photara::splat::densification
