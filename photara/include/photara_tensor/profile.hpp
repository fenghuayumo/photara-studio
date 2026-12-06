#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace photara_tensor {
struct AllocationGroup {
    std::string scope, label;
    std::size_t live_bytes{}, peak_bytes{}, allocated_bytes{}, freed_bytes{};
};
struct TimingGroup {
    std::string path;
    std::size_t timer_call_count{};
    double total_ms{}, wall_p95_ms{}, max_ms{};
};
struct MemorySample {
    std::size_t pinned_host_used{}, cuda_used{}, cuda_total{}, cuda_pool_used{},
        cuda_pool_reserved{};
    bool cuda_pool_valid{};
};
struct TrainingProfile {
    std::size_t accounted_live_bytes{}, accounted_peak_bytes{};
    MemorySample process;
    std::vector<AllocationGroup> rows;
    std::vector<TimingGroup> tree;
};

class VramProfiler {
  public:
    static VramProfiler& instance();
    void setEnabled(bool value) {
        enabled_ = value;
    }
    bool enabled() const {
        return enabled_.load(std::memory_order_relaxed);
    }
    void pushScope(std::string_view name);
    void popScope();
    void recordAllocation(void* ptr, std::size_t bytes);
    void recordDeallocation(void* ptr);
    void relabelAllocation(void* ptr, std::string_view name);
    void sampleCudaMemory();
    void setPinnedHostUsed(std::size_t bytes);
    void record_time(const std::string& name, double ms);
    TrainingProfile snapshot() const;

  private:
    using Key = std::pair<std::string, std::string>;
    std::atomic<bool> enabled_{};
    mutable std::mutex mutex_;
    std::map<Key, AllocationGroup> groups_;
    std::unordered_map<void*, std::pair<Key, std::size_t>> blocks_;
    std::map<std::string, TimingGroup> times_;
    std::map<std::string, std::vector<double>> recent_times_;
    MemorySample memory_;
    std::size_t live_{}, peak_{};
};
class VramScope {
  public:
    explicit VramScope(std::string_view name);
    ~VramScope();
    VramScope(const VramScope&) = delete;
    VramScope& operator=(const VramScope&) = delete;

  private:
    bool active_;
};
class TraceScope {
  public:
    explicit TraceScope(std::string_view name);
    ~TraceScope();
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;

  private:
    std::string name_;
    std::chrono::steady_clock::time_point start_;
};
} // namespace photara_tensor
