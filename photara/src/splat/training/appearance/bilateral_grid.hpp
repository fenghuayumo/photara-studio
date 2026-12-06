#pragma once

#include "../ops.hpp"
#include "splat/options.hpp"

#include "photara_tensor/tensor.hpp"

#include <cstddef>

namespace photara::splat::detail {

// Per-view affine bilateral grid. Each cell stores a 3x4 matrix that maps
// rendered RGB onto the training image, interpolated in (x, y, luma). The
// trained Gaussians keep canonical colour: the grid is never applied to
// evaluation, preview, or exported renders.
struct BilateralGridState {
    photara_tensor::Tensor grids;    // [views, L, H, W, 12]
    photara_tensor::Tensor gradient; // [views, L, H, W, 12]
    AdamState adam;
    photara_tensor::Tensor output;           // [3, H, W]
    photara_tensor::Tensor input_grad;       // [3, H, W]
    photara_tensor::Tensor projection_means; // Vulkan scratch, [rows, 12]
    // True when every view shares the first grid row: the grid can then only
    // learn appearance variation that is consistent across views.
    bool shared{true};
    int luma{8};
    int grid_height{16};
    int grid_width{16};

    [[nodiscard]] bool is_valid() const {
        return grids.is_valid() && grids.numel() != 0;
    }
};

BilateralGridState make_bilateral_grid_state(std::size_t views, const TrainingOptions& options);
BilateralGridState make_bilateral_grid_state_vulkan(
    std::size_t views,
    const TrainingOptions& options);

void apply_bilateral_grid(
    const photara_tensor::Tensor& color,
    BilateralGridState& state,
    std::size_t view,
    bool wrap_horizontal = false);
void apply_bilateral_grid_vulkan(
    const photara_tensor::Tensor& color,
    BilateralGridState& state,
    std::size_t view,
    bool wrap_horizontal = false);

void backward_bilateral_grid(
    BilateralGridState& state,
    const photara_tensor::Tensor& color,
    const photara_tensor::Tensor& output_gradient,
    std::size_t view,
    bool wrap_horizontal = false);
void backward_bilateral_grid_vulkan(
    BilateralGridState& state,
    const photara_tensor::Tensor& color,
    const photara_tensor::Tensor& output_gradient,
    std::size_t view,
    bool wrap_horizontal = false);

void step_bilateral_grid(
    BilateralGridState& state,
    const TrainingOptions& options,
    unsigned iteration,
    bool wrap_horizontal = false);
void step_bilateral_grid_vulkan(
    BilateralGridState& state,
    const TrainingOptions& options,
    unsigned iteration,
    bool wrap_horizontal = false);

} // namespace photara::splat::detail
