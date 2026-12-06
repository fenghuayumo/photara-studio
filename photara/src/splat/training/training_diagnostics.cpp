#include "training_diagnostics.hpp"

#include "core/logging.hpp"
#include "dataset/training_data_loader.hpp"
#include "photara_tensor/cuda_runtime.hpp"
#include "photara_tensor/device_storage.hpp"
#include "photara_tensor/profile.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include "splat/options.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace photara::splat::training_diagnostics {
namespace {

constexpr std::size_t k_cuda_training_stage_count =
    static_cast<std::size_t>(CudaTrainingStage::count);

// Stage names in enum order; used by the enable banner and the VRAM report.
constexpr std::array<const char*, k_cuda_training_stage_count> k_cuda_training_stage_names{
    "data_load",
    "raster_forward",
    "preview",
    "colour_forward",
    "training_loss",
    "multi_view_unproject",
    "multi_view_sample_forward",
    "multi_view_loss",
    "multi_view_sample_backward",
    "colour_backward",
    "raster_backward",
    "multi_view_gradient_merge",
    "densification_stats",
    "optimizer",
    "adc_noise",
    "refinement",
    "filter_3d"};

std::string cuda_training_stage_list() {
    std::string joined;
    for (const char* name : k_cuda_training_stage_names) {
        if (!joined.empty())
            joined += ',';
        joined += name;
    }
    return joined;
}

// Device-wide memory in use, i.e. the number nvidia-smi reports. It includes
// the allocator cache and the CUDA async pool (so it shows what training
// actually holds, not only what is live), but it also includes every other
// process on the device - treat it as a bounded context number, and use the
// per-stage deltas for attribution. Only queried for the first step of each
// profile window.
std::size_t query_vram_used_bytes() {
    return static_cast<std::size_t>(sample_device_vram(false).used);
}

void check_profile_cuda(const cudaError_t error, const char* operation) {
    if (error == cudaSuccess)
        return;
    throw std::runtime_error(
        std::string{"Splat CUDA profiler "} + operation + " failed: " + cudaGetErrorString(error));
}

} // namespace

// CUDA: device-wide used/total from cudaMemGetInfo (nvidia-smi / Task Manager
// dedicated memory). Vulkan: this process's device-local heap from
// VK_EXT_memory_budget. Do not call cudaMemGetInfo on the Vulkan path: that
// can create a CUDA context beside the compute device.
DeviceVramSample sample_device_vram(const bool vulkan_backend) {
    DeviceVramSample sample;
    if (!vulkan_backend) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes >= free_bytes &&
            total_bytes > 0) {
            sample.used = total_bytes - free_bytes;
            sample.total = total_bytes;
            return sample;
        }
        cudaGetLastError();
    }
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (!photara_tensor::vulkan::available())
        return sample;
    const auto handles = photara_tensor::vulkan::device_handles();
    if (handles.physical_device == VK_NULL_HANDLE)
        return sample;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    properties.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(handles.physical_device, &properties);
    std::uint32_t best = UINT32_MAX;
    VkDeviceSize best_budget = 0;
    const VkPhysicalDeviceMemoryProperties& heaps = properties.memoryProperties;
    for (std::uint32_t i = 0; i < heaps.memoryHeapCount; ++i) {
        if ((heaps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        if (budget.heapBudget[i] > best_budget) {
            best_budget = budget.heapBudget[i];
            best = i;
        }
    }
    if (best == UINT32_MAX || best_budget == 0)
        return sample;
    sample.used = budget.heapUsage[best];
    sample.total = best_budget;
    if (sample.used > sample.total)
        sample.used = sample.total;
#endif
    return sample;
}

// CPU timing sums can exceed wall time because host jobs overlap. GPU times
// below are submission/wait wall times, not CUDA event execution durations.
void log_data_diagnostics(const training_data::CacheStats& cache, const training_data::CacheStats& previous,
                          const unsigned iteration, const char* boundary,
                          const bool vulkan_backend) {
    core::Logger::instance().info(
        "splat_data_stages iteration=", iteration, " boundary=", boundary,
        " decodes=", cache.host_decodes - previous.host_decodes,
        " restores=", cache.host_restores - previous.host_restores,
        " read_decode_ms=", cache.read_decode_ms - previous.read_decode_ms,
        " mask_load_ms=", cache.mask_load_ms - previous.mask_load_ms,
        " pack_ms=", cache.pack_ms - previous.pack_ms,
        " prior_ms=", cache.prior_ms - previous.prior_ms,
        " compress_ms=", cache.compress_ms - previous.compress_ms,
        " decompress_ms=", cache.decompress_ms - previous.decompress_ms,
        " host_wait_ms=", cache.host_wait_ms - previous.host_wait_ms,
        " upload_submit_ms=", cache.upload_submit_ms - previous.upload_submit_ms,
        " transition_wait_ms=", cache.transition_wait_ms - previous.transition_wait_ms);
    std::uint64_t pool_used = 0, pool_reserved = 0, pool_high = 0;
    bool pool_valid = false;
    std::size_t vk_reserved = 0, vk_live = 0, vk_free = 0;
    std::size_t live_requested = 0;
    if (!vulkan_backend) {
        live_requested = tensor::device_bytes_in_use();
        int device = 0;
        cudaMemPool_t pool{};
        pool_valid = cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &pool_used) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &pool_reserved) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &pool_high) == cudaSuccess;
    }
    if (vulkan_backend) {
        const auto pool = photara_tensor::vulkan::buffer_pool_stats();
        vk_reserved = pool.reserved_bytes; vk_live = pool.live_bytes; vk_free = pool.free_bytes;
    }
    const auto vram = sample_device_vram(vulkan_backend);
    core::Logger::instance().info(
        "splat_data_memory iteration=", iteration, " boundary=", boundary,
        " backend=", vulkan_backend ? "vulkan" : "cuda",
        " cache_payload_bytes=", cache.device_resident_bytes,
        " pending_payload_bytes=", cache.async_upload_pending_bytes,
        " tensor_live_bytes=", cache.device_tensor_live_bytes,
        " ring_bytes=", cache.device_ring_bytes,
        " logical_peak_bytes=", cache.device_logical_peak_bytes,
        " ring_growth_peak_bytes=", cache.device_ring_growth_peak_bytes,
        " pinned_host_bytes=", cache.pinned_host_bytes,
        " allocator_live_requested_bytes=", live_requested,
        " pool_valid=", pool_valid, " pool_used_bytes=", pool_used,
        " pool_reserved_bytes=", pool_reserved, " pool_reserved_high_bytes=", pool_high,
        " vulkan_buffer_reserved_bytes=", vk_reserved,
        " vulkan_buffer_live_bytes=", vk_live, " vulkan_buffer_free_bytes=", vk_free,
        " device_used_bytes=", vram.used);
}

void synchronize_before_timing_report(const bool vulkan_backend) {
    if (!vulkan_backend)
        cudaDeviceSynchronize();
}

void synchronize_after_evaluation(const bool vulkan_backend) {
    if (vulkan_backend) {
        photara_tensor::vulkan::synchronize();
        const auto pool = photara_tensor::vulkan::buffer_pool_stats();
        core::Logger::instance().info(
            "splat_vulkan_buffer_pool hits=", pool.hits, " misses=", pool.misses,
            " miss_bytes=", pool.miss_bytes, " drops=", pool.drops, " drop_bytes=", pool.drop_bytes,
            // Live/free attribution for the retained pool memory: free blocks
            // are reclaimable in principle (a smaller budget) while live bytes
            // are tensors the training state still owns.
            " reserved_bytes=", pool.reserved_bytes, " live_bytes=", pool.live_bytes,
            " free_bytes=", pool.free_bytes, " budget_bytes=", pool.budget_bytes,
            " retained_bytes=",
            pool.miss_bytes > pool.drop_bytes ? pool.miss_bytes - pool.drop_bytes : 0);
    } else {
        const cudaError_t error = cudaDeviceSynchronize();
        if (error != cudaSuccess)
            throw std::runtime_error(
                std::string("Splat training synchronization failed: ") + cudaGetErrorString(error));
    }
}

AllocationProfiling::AllocationProfiling(const bool enable)
    : previous_(photara_tensor::VramProfiler::instance().enabled()) {
    if (enable)
        photara_tensor::VramProfiler::instance().setEnabled(true);
}

AllocationProfiling::~AllocationProfiling() {
    photara_tensor::VramProfiler::instance().setEnabled(previous_);
}

struct CudaTrainingProfiler::CudaProfileSample {
    std::array<cudaEvent_t, k_cuda_training_stage_count + 1> boundaries{};
};

CudaTrainingProfiler::CudaTrainingProfiler(const TrainingOptions& options)
    : enabled_(options.profile_cuda),
      interval_(std::clamp(options.cuda_profile_interval, 1U, 1'000U)) {
    if (!enabled_)
        return;
    samples_.resize(interval_);
    try {
        for (CudaProfileSample& sample : samples_)
            for (cudaEvent_t& event : sample.boundaries)
                check_profile_cuda(
                    cudaEventCreateWithFlags(&event, cudaEventDefault), "event creation");
    } catch (...) {
        destroy_events();
        throw;
    }
    core::Logger::instance().info(
        "splat_cuda_profile enabled=1 interval=", interval_,
        " stages=", cuda_training_stage_list(), " vram_probe=1");
}

CudaTrainingProfiler::~CudaTrainingProfiler() {
    if (allocation_scope_)
        photara_tensor::VramProfiler::instance().popScope();
    destroy_events();
}

void CudaTrainingProfiler::begin_iteration(const unsigned iteration, const std::size_t gaussian_count) {
    if (!enabled_)
        return;
    if (sample_cursor_ >= samples_.size())
        throw std::logic_error("Splat CUDA profiler sample window overflow");
    if (sample_cursor_ == 0) {
        first_iteration_ = iteration;
        first_gaussians_ = gaussian_count;
    }
    active_stage_ = 0;
    auto& allocation_profiler = photara_tensor::VramProfiler::instance();
    allocation_profiler.pushScope(k_cuda_training_stage_names[0]);
    allocation_scope_ = true;
    // Device bytes are sampled for the first iteration of each window
    // only: the cudaMemGetInfo driver call is far cheaper to pay once per
    // window than once per stage of every step, and the transient pattern
    // it exposes is the same on every step.
    if (sample_cursor_ == 0) {
        vram_trace_[0] = query_vram_used_bytes();
        vram_trace_iteration_ = iteration;
        vram_trace_valid_ = true;
    }
    check_profile_cuda(
        cudaEventRecord(samples_[sample_cursor_].boundaries.front(), nullptr), "start record");
}

void CudaTrainingProfiler::mark(const CudaTrainingStage stage) {
    if (!enabled_)
        return;
    const std::size_t index = static_cast<std::size_t>(stage);
    if (index != active_stage_)
        throw std::logic_error("Splat CUDA profiler stage order is inconsistent");
    check_profile_cuda(
        cudaEventRecord(samples_[sample_cursor_].boundaries[index + 1], nullptr),
        "stage record");
    if (sample_cursor_ == 0) {
        vram_trace_[index + 1] = query_vram_used_bytes();
    }
    ++active_stage_;
    auto& allocation_profiler = photara_tensor::VramProfiler::instance();
    allocation_profiler.popScope();
    allocation_scope_ = active_stage_ < k_cuda_training_stage_count;
    if (allocation_scope_)
        allocation_profiler.pushScope(k_cuda_training_stage_names[active_stage_]);
}

void CudaTrainingProfiler::end_iteration(
    const unsigned iteration,
    const std::size_t gaussian_count,
    const std::size_t rendered_instances,
    const bool depth_normal_active,
    const bool multi_view_active,
    const bool refined,
    const bool filter_refreshed) {
    if (!enabled_)
        return;
    if (active_stage_ != k_cuda_training_stage_count)
        throw std::logic_error("Splat CUDA profiler iteration ended before every stage");
    last_iteration_ = iteration;
    last_gaussians_ = gaussian_count;
    rendered_instances_sum_ += rendered_instances;
    depth_normal_steps_ += depth_normal_active;
    multi_view_steps_ += multi_view_active;
    refinement_steps_ += refined;
    filter_refresh_steps_ += filter_refreshed;
    ++sample_cursor_;
    if (sample_cursor_ == samples_.size())
        report_and_reset();
}

void CudaTrainingProfiler::flush() {
    if (enabled_ && sample_cursor_ != 0)
        report_and_reset();
}

void CudaTrainingProfiler::report_and_reset() {
    auto& allocation_profiler = photara_tensor::VramProfiler::instance();
    allocation_profiler.sampleCudaMemory();
    const auto memory = allocation_profiler.snapshot();
    const auto& p = memory.process;
    const auto allocator_live = tensor::device_bytes_in_use();
    const bool pool_valid = p.cuda_pool_valid && p.cuda_pool_reserved <= p.cuda_total &&
                            p.cuda_pool_used <= p.cuda_pool_reserved;
    core::Logger::instance().info(
        "splat_vram_alloc iteration=", last_iteration_,
        " live_bytes=", memory.accounted_live_bytes,
        " peak_bytes=", memory.accounted_peak_bytes,
        " allocator_requested_live_bytes=", allocator_live,
        " device_used_bytes=", p.cuda_used,
        " cuda_pool_valid=", pool_valid,
        " cuda_pool_reserved_bytes=", pool_valid ? p.cuda_pool_reserved : 0,
        " cuda_pool_used_bytes=", pool_valid ? p.cuda_pool_used : 0,
        " note=device_used_includes_other_processes;pool_fields_overlap_live");
    for (const auto& row : memory.rows) {
        if (row.peak_bytes == 0)
            continue;
        core::Logger::instance().info(
            "splat_vram_group scope=", row.scope, " label=", row.label,
            " live_bytes=", row.live_bytes, " peak_bytes=", row.peak_bytes,
            " allocated_bytes=", row.allocated_bytes, " freed_bytes=", row.freed_bytes);
    }
    for (const auto& row : memory.tree) {
        if (row.timer_call_count == 0)
            continue;
        core::Logger::instance().info(
            "splat_host_timing scope=", row.path, " calls=", row.timer_call_count,
            " total_ms=", row.total_ms, " mean_ms=", row.total_ms / row.timer_call_count,
            " p95_ms=", row.wall_p95_ms, " max_ms=", row.max_ms);
    }
    check_profile_cuda(
        cudaEventSynchronize(samples_[sample_cursor_ - 1].boundaries.back()),
        "window synchronization");
    std::array<double, k_cuda_training_stage_count> totals{};
    for (std::size_t sample_index = 0; sample_index < sample_cursor_; ++sample_index) {
        const CudaProfileSample& sample = samples_[sample_index];
        for (std::size_t stage = 0; stage < k_cuda_training_stage_count; ++stage) {
            float elapsed_ms = 0.F;
            check_profile_cuda(
                cudaEventElapsedTime(
                    &elapsed_ms, sample.boundaries[stage], sample.boundaries[stage + 1]),
                "elapsed-time query");
            totals[stage] += elapsed_ms;
        }
    }
    const double inverse_samples = 1.0 / static_cast<double>(sample_cursor_);
    std::array<double, k_cuda_training_stage_count> averages{};
    double cuda_timeline_average_ms = 0.0;
    for (std::size_t stage = 0; stage < k_cuda_training_stage_count; ++stage) {
        averages[stage] = totals[stage] * inverse_samples;
        cuda_timeline_average_ms += averages[stage];
    }
    const auto value = [&](const CudaTrainingStage stage) {
        return averages[static_cast<std::size_t>(stage)];
    };
    const auto percent = [&](const CudaTrainingStage stage) {
        return cuda_timeline_average_ms > 0.0 ? value(stage) * 100.0 / cuda_timeline_average_ms
                                              : 0.0;
    };
    const double multi_view_average_ms = value(CudaTrainingStage::multi_view_unproject) +
                                         value(CudaTrainingStage::multi_view_sample_forward) +
                                         value(CudaTrainingStage::multi_view_loss) +
                                         value(CudaTrainingStage::multi_view_sample_backward) +
                                         value(CudaTrainingStage::multi_view_gradient_merge);
    const double multi_view_percent =
        cuda_timeline_average_ms > 0.0
            ? multi_view_average_ms * 100.0 / cuda_timeline_average_ms
            : 0.0;
    core::Logger::instance().info(
        "splat_cuda_profile iterations=", first_iteration_, '-', last_iteration_,
        " samples=", sample_cursor_, " gaussians=[", first_gaussians_, ',', last_gaussians_,
        ']', " avg_tile_instances=", rendered_instances_sum_ * inverse_samples,
        " depth_normal_steps=", depth_normal_steps_, " multi_view_steps=", multi_view_steps_,
        " refinement_steps=", refinement_steps_,
        " filter_refresh_steps=", filter_refresh_steps_,
        " cuda_timeline_avg_ms=", cuda_timeline_average_ms,
        " data_load_ms=", value(CudaTrainingStage::data_load),
        " preview_ms=", value(CudaTrainingStage::preview),
        " raster_forward_ms=", value(CudaTrainingStage::raster_forward),
        " raster_forward_pct=", percent(CudaTrainingStage::raster_forward),
        " training_loss_ms=", value(CudaTrainingStage::training_loss),
        " training_loss_pct=", percent(CudaTrainingStage::training_loss),
        " multi_view_ms=", multi_view_average_ms, " multi_view_pct=", multi_view_percent,
        " multi_view_unproject_ms=", value(CudaTrainingStage::multi_view_unproject),
        " multi_view_unproject_pct=", percent(CudaTrainingStage::multi_view_unproject),
        " multi_view_sample_forward_ms=", value(CudaTrainingStage::multi_view_sample_forward),
        " multi_view_sample_forward_pct=",
        percent(CudaTrainingStage::multi_view_sample_forward),
        " multi_view_loss_ms=", value(CudaTrainingStage::multi_view_loss),
        " multi_view_loss_pct=", percent(CudaTrainingStage::multi_view_loss),
        " multi_view_sample_backward_ms=", value(CudaTrainingStage::multi_view_sample_backward),
        " multi_view_sample_backward_pct=",
        percent(CudaTrainingStage::multi_view_sample_backward),
        " colour_forward_ms=", value(CudaTrainingStage::colour_forward),
        " colour_forward_pct=", percent(CudaTrainingStage::colour_forward),
        " colour_backward_ms=", value(CudaTrainingStage::colour_backward),
        " colour_backward_pct=", percent(CudaTrainingStage::colour_backward),
        " raster_backward_ms=", value(CudaTrainingStage::raster_backward),
        " raster_backward_pct=", percent(CudaTrainingStage::raster_backward),
        " multi_view_gradient_merge_ms=", value(CudaTrainingStage::multi_view_gradient_merge),
        " multi_view_gradient_merge_pct=",
        percent(CudaTrainingStage::multi_view_gradient_merge),
        " densification_stats_ms=", value(CudaTrainingStage::densification_stats),
        " densification_stats_pct=", percent(CudaTrainingStage::densification_stats),
        " optimizer_ms=", value(CudaTrainingStage::optimizer),
        " optimizer_pct=", percent(CudaTrainingStage::optimizer),
        " adc_noise_ms=", value(CudaTrainingStage::adc_noise),
        " adc_noise_pct=", percent(CudaTrainingStage::adc_noise),
        " refinement_ms=", value(CudaTrainingStage::refinement),
        " refinement_pct=", percent(CudaTrainingStage::refinement),
        " filter_3d_ms=", value(CudaTrainingStage::filter_3d),
        " filter_3d_pct=", percent(CudaTrainingStage::filter_3d));
    if (vram_trace_valid_) {
        const auto mib = [&](const std::size_t boundary) {
            return static_cast<long long>(vram_trace_[boundary] >> 20);
        };
        // Per-stage device bytes for one step of the window: a stage whose
        // number is above the step start is the one holding the transient
        // (render workspace, bucket snapshots, loss gradients). Only the
        // stages that move the number are printed.
        std::size_t peak = 0;
        std::size_t peak_stage = k_cuda_training_stage_count;
        std::string per_stage;
        for (std::size_t boundary = 0; boundary <= k_cuda_training_stage_count; ++boundary) {
            const std::size_t used = vram_trace_[boundary];
            if (used == 0)
                continue;
            if (used > peak) {
                peak = used;
                peak_stage = boundary;
            }
            if (boundary == 0)
                continue;
            const long long delta = mib(boundary) - mib(0);
            if (delta > -8 && delta < 16)
                continue;
            if (!per_stage.empty())
                per_stage += ',';
            per_stage += k_cuda_training_stage_names[boundary - 1];
            per_stage += ':';
            per_stage += std::to_string(delta);
        }
        core::Logger::instance().info(
            "splat_cuda_vram iterations=", first_iteration_, '-', last_iteration_,
            " sampled_iteration=", vram_trace_iteration_, " vram_start_mib=", mib(0),
            " vram_peak_mib=", peak >> 20, " vram_peak_stage=",
            peak_stage == 0 ? std::string_view{"iteration_start"}
                            : std::string_view{k_cuda_training_stage_names[peak_stage - 1]},
            " vram_step_end_delta_mib=", mib(k_cuda_training_stage_count) - mib(0),
            " vram_stage_delta_mib=",
            per_stage.empty() ? std::string_view{"-"} : std::string_view{per_stage});
        vram_trace_valid_ = false;
    }
    sample_cursor_ = 0;
    rendered_instances_sum_ = 0;
    depth_normal_steps_ = 0;
    multi_view_steps_ = 0;
    refinement_steps_ = 0;
    filter_refresh_steps_ = 0;
}

void CudaTrainingProfiler::destroy_events() noexcept {
    for (CudaProfileSample& sample : samples_)
        for (cudaEvent_t& event : sample.boundaries) {
            if (event != nullptr)
                cudaEventDestroy(event);
            event = nullptr;
        }
}

} // namespace photara::splat::training_diagnostics
