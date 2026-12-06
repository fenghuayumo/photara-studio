#pragma once

#include "../ops.hpp"
#include "splat/options.hpp"
#include "splat/types.hpp"

#include "photara_tensor/tensor.hpp"

#include <array>
#include <cstddef>

namespace photara::splat::detail {

// Per-view PPISP (per-pixel image signal processing) table. Each camera owns
// an exposure, an optional vignetting model, a colour-homography white-balance,
// and an optional CRF. The transform is training-only: evaluation, preview and
// exported renders keep the canonical Gaussian colour.
struct PpispState {
    photara_tensor::Tensor parameters; // [views, P]
    photara_tensor::Tensor gradient;   // [views, P]
    AdamState adam;
    photara_tensor::Tensor output;     // [3, H, W]
    photara_tensor::Tensor input_grad; // [3, H, W]
    photara_tensor::Tensor raw_sums;   // CUDA regularization / Vulkan reduction scratch
    // CUDA stores a [views, 9] colour pull-back. Vulkan stores the active
    // view's homography and 8x9 Jacobian here for its HLSL backward pass.
    photara_tensor::Tensor colour_pullback;
    PpispParamType type{PpispParamType::no_crf_no_vig};
    int num_params{9};
    bool clamp_output{false};

    [[nodiscard]] bool is_valid() const {
        return parameters.is_valid() && parameters.numel() != 0;
    }
};

PpispState make_ppisp_state(std::size_t views, const TrainingOptions& options);
PpispState make_ppisp_state_vulkan(std::size_t views, const TrainingOptions& options);

void apply_ppisp(
    const photara_tensor::Tensor& color,
    PpispState& state,
    const Camera& camera,
    std::size_t view);
void apply_ppisp_vulkan(
    const photara_tensor::Tensor& color,
    PpispState& state,
    const Camera& camera,
    std::size_t view);

void backward_ppisp(
    PpispState& state,
    const photara_tensor::Tensor& color,
    const photara_tensor::Tensor& output_gradient,
    const Camera& camera,
    std::size_t view);
void backward_ppisp_vulkan(
    PpispState& state,
    const photara_tensor::Tensor& color,
    const photara_tensor::Tensor& output_gradient,
    const Camera& camera,
    std::size_t view);

void step_ppisp(PpispState& state, const TrainingOptions& options, unsigned iteration);
void step_ppisp_vulkan(PpispState& state, const TrainingOptions& options, unsigned iteration);

// Diagnostics for the training log: mean and maximum |2^exposure - 1|
// over the per-view PPISP table.
[[nodiscard]] std::array<float, 2> ppisp_identity_deviation(const PpispState& state);

} // namespace photara::splat::detail
