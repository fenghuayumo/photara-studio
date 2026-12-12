#include "adc_backends.hpp"

#include <algorithm>
#include <stdexcept>

namespace photara::splat::detail {

DensificationStats make_densification_stats(std::size_t count, photara_tensor::Device device) {
    using photara_tensor::Tensor;
    return {Tensor::zeros({count}, device),
            Tensor::zeros({count}, device),
            Tensor::zeros({count}, device),
            Tensor::zeros({count}, device),
            Tensor::zeros({count}, device),
            Tensor::zeros({count}, device).to(photara_tensor::DataType::Int32),
            Tensor::zeros({count}, device),
            Tensor::zeros({count}, device)};
}

// Both backends share the training-facing entry points and parameter rules.
// Their launchers only translate these options to CUDA arguments or Vulkan
// resources/push constants; each executes one kernel for the operation.
void accumulate_densification_stats(
    const photara_tensor::Tensor& refine_weight,
    const photara_tensor::Tensor& visibility,
    const photara_tensor::Tensor& radii,
    DensificationStats& stats,
    std::uint32_t width,
    std::uint32_t height,
    bool use_maximum,
    bool require_contribution_visibility,
    float step_score_power,
    float oversize_screen_threshold,
    const photara_tensor::Tensor& geometry_gradient,
    int view_index,
    const photara_tensor::Tensor& image_error,
    const photara_tensor::Tensor& normalized_size) {
    const auto count = refine_weight.numel();
    if (count == 0)
        return;
    const AdcStatsOptions options{
        count,
        1.F / static_cast<float>(std::max<std::uint32_t>(1, std::min(width, height))),
        use_maximum,
        require_contribution_visibility,
        step_score_power,
        oversize_screen_threshold,
        view_index};
    if (refine_weight.device() == photara_tensor::Device::Vulkan) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
        accumulate_densification_stats_vulkan(
            refine_weight, visibility, radii, stats, options, geometry_gradient, image_error,
            normalized_size);
        // Distinct-view support is not consumed by Densify Photara; unsupported Vulkan
        // strategies are rejected by Trainer before reaching this operation.
        return;
#else
        throw std::invalid_argument("Vulkan ADC backend is not built");
#endif
    }
    accumulate_densification_stats_cuda(
        refine_weight, visibility, radii, stats, options, geometry_gradient, image_error,
        normalized_size);
}

void inject_adc_noise(
    GaussianModel& model,
    const photara_tensor::Tensor& visibility,
    float standard_deviation,
    float maximum_noise,
    unsigned seed,
    const photara_tensor::Tensor& radii,
    bool revised) {
    if (model.size() == 0 || standard_deviation <= 0.F)
        return;
    const AdcNoiseOptions options{standard_deviation, std::max(maximum_noise, 0.F), seed, revised};
    if (model.means.device() == photara_tensor::Device::Vulkan) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
        if (revised)
            inject_adc_revised_noise_vulkan(model, visibility, radii, options);
        else
            inject_adc_noise_vulkan(model, visibility, options);
        return;
#else
        throw std::invalid_argument("Vulkan ADC backend is not built");
#endif
    }
    inject_adc_noise_cuda(model, visibility, radii, options);
}
} // namespace photara::splat::detail
