#pragma once

#include "../ops.hpp"

namespace photara::splat::detail {

struct AdcStatsOptions {
    std::size_t count;
    float inverse_resolution;
    bool use_maximum, require_contribution_visibility;
    float step_score_power, oversize_screen_threshold;
    int view_index;
};
struct AdcNoiseOptions {
    float standard_deviation, maximum_noise;
    unsigned seed;
    bool revised;
};

void accumulate_densification_stats_cuda(
    const photara_tensor::Tensor& refine_weight,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    DensificationStats& stats,
    const AdcStatsOptions& options,
    const photara_tensor::Tensor& geometry_gradient,
    const photara_tensor::Tensor& image_error,
    const photara_tensor::Tensor& normalized_size);
void inject_adc_noise_cuda(
    GaussianModel& model,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    const AdcNoiseOptions& options);

void accumulate_densification_stats_vulkan(
    const photara_tensor::Tensor& refine_weight,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    DensificationStats& stats,
    const AdcStatsOptions& options,
    const photara_tensor::Tensor& geometry_gradient,
    const photara_tensor::Tensor& image_error,
    const photara_tensor::Tensor& normalized_size);

void inject_adc_revised_noise_vulkan(
    GaussianModel&,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    const AdcNoiseOptions&);
void inject_adc_noise_vulkan(
    GaussianModel& model,
    const photara_tensor::Tensor& visibility,
    const AdcNoiseOptions& options);

} // namespace photara::splat::detail
