#pragma once

#include "densification.hpp"

namespace photara::splat::densification {

// Shared GPU topology operations keep the model and optimizer rows aligned.
class AdcPlusStrategy {
  public:
    virtual ~AdcPlusStrategy() = default;
    RefinementCounts refine(
        GaussianModel& model,
        detail::DensificationStats& stats,
        unsigned iteration,
        float scene_extent,
        const mvs::Vec3f& scene_center,
        const TrainingOptions& options,
        const AdamStates& states) const;

  protected:
    virtual photara_tensor::Tensor growth_candidates(
        const photara_tensor::Tensor& eligible,
        const photara_tensor::Tensor& selected) const;
    virtual const char* name() const {
        return "adc_plus";
    }
};

} // namespace photara::splat::densification
