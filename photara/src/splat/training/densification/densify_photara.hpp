#pragma once

#include "densification.hpp"

#include <random>

namespace photara::splat::densification {

struct DensifyPhotaraSelection {
    photara_tensor::Tensor parents;
    std::size_t replacement{}, oversized{}, growth{};
    std::size_t detail{}; // Subset of growth, including recycled slots.
};

// Optional per-stage wall time for select_densify_photara_parents, filled only when the
// caller passes a pointer (the SPLAT_DENSIFY_PHOTARA_PROFILE run). Wall time is the right
// unit here: each stage ends in a host readback, so it carries the queue drain
// as well as the dispatch recording.
struct DensifyPhotaraSelectionProfile {
    double replacement_gumbel_ms{};
    double replacement_count_ms{};
    double replacement_sort_ms{};
    double oversized_rank_ms{};
    double growth_gumbel_ms{};
    double growth_count_ms{};
    double growth_sort_ms{};
    double compact_ms{};
};

// Allocate disjoint sets. The reserved growth slots use replacement capacity.
DensifyPhotaraSelection select_densify_photara_parents(
    const photara_tensor::Tensor& replacement_weights,
    const photara_tensor::Tensor& oversize_scores,
    const photara_tensor::Tensor& growth_weights,
    std::size_t replacement_slots,
    std::size_t desired_growth,
    std::size_t capacity,
    std::mt19937* random = nullptr,
    DensifyPhotaraSelectionProfile* profile = nullptr,
    std::size_t reserved_growth_slots = 0,
    const photara_tensor::Tensor& detail_scores = {});

// Densify Photara refinement. Every decision - prune masks, candidate scores and
// weights, replacement and growth sampling, which parents split - is shared
// across the backends from the per-step statistics: the recycle-fraction/best-row/cap
// pruning policy, the accumulated-gradient gate, opacity x edge-factor
// replacement sampling, forced oversized splits and the exact-alpha
// major-axis split. Weighted sampling stays on each GPU backend and preserves
// the Gumbel/Plackett-Luce distribution, with backend-local seeded sequences.
// Shared device plumbing lives in densification_internal.hpp.
class DensifyPhotaraStrategy {
  public:
    RefinementCounts refine(
        GaussianModel& model,
        detail::DensificationStats& stats,
        unsigned iteration,
        float scene_extent,
        const mvs::Vec3f& scene_center,
        const TrainingOptions& options,
        std::mt19937& random,
        const AdamStates& states) const;
};

} // namespace photara::splat::densification
