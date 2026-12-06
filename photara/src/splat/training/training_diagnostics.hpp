#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace photara::splat {

struct TrainingOptions;

namespace training_data {
struct CacheStats;
}

namespace training_diagnostics {

enum class CudaTrainingStage : std::size_t {
    data_load,
    raster_forward,
    preview,
    colour_forward,
    training_loss,
    multi_view_unproject,
    multi_view_sample_forward,
    multi_view_loss,
    multi_view_sample_backward,
    colour_backward,
    raster_backward,
    multi_view_gradient_merge,
    densification_stats,
    optimizer,
    adc_noise,
    refinement,
    filter_3d,
    count
};

struct DeviceVramSample {
    std::uint64_t used{};
    std::uint64_t total{};
};

DeviceVramSample sample_device_vram(bool vulkan_backend);
void log_data_diagnostics(
    const training_data::CacheStats& cache,
    const training_data::CacheStats& previous,
    unsigned iteration,
    const char* boundary,
    bool vulkan_backend);

void synchronize_before_timing_report(bool vulkan_backend);
void synchronize_after_evaluation(bool vulkan_backend);

class AllocationProfiling {
  public:
    explicit AllocationProfiling(bool enable);
    ~AllocationProfiling();

  private:
    bool previous_;
};

class CudaTrainingProfiler {
  public:
    explicit CudaTrainingProfiler(const TrainingOptions& options);
    ~CudaTrainingProfiler();

    CudaTrainingProfiler(const CudaTrainingProfiler&) = delete;
    CudaTrainingProfiler& operator=(const CudaTrainingProfiler&) = delete;

    [[nodiscard]] bool enabled() const noexcept {
        return enabled_;
    }

    void begin_iteration(unsigned iteration, std::size_t gaussian_count);
    void mark(CudaTrainingStage stage);
    void end_iteration(
        unsigned iteration,
        std::size_t gaussian_count,
        std::size_t rendered_instances,
        bool depth_normal_active,
        bool multi_view_active,
        bool refined,
        bool filter_refreshed);
    void flush();

  private:
    struct CudaProfileSample;

    void report_and_reset();
    void destroy_events() noexcept;

    bool allocation_scope_ = false;
    bool enabled_{false};
    unsigned interval_{};
    std::vector<CudaProfileSample> samples_;
    std::size_t sample_cursor_{};
    // Device-byte trace of the first step of the current window.
    std::array<std::size_t, static_cast<std::size_t>(CudaTrainingStage::count) + 1> vram_trace_{};
    unsigned vram_trace_iteration_{};
    bool vram_trace_valid_{false};
    std::size_t active_stage_{};
    unsigned first_iteration_{};
    unsigned last_iteration_{};
    std::size_t first_gaussians_{};
    std::size_t last_gaussians_{};
    std::uint64_t rendered_instances_sum_{};
    std::uint64_t depth_normal_steps_{};
    std::uint64_t multi_view_steps_{};
    std::uint64_t refinement_steps_{};
    std::uint64_t filter_refresh_steps_{};
};

} // namespace training_diagnostics
} // namespace photara::splat
