#include "photara_tensor/profile.hpp"
#include "photara_tensor/cuda_runtime.hpp"
#include <algorithm>
#include <cmath>

namespace photara_tensor {
namespace {
thread_local std::vector<std::string> scopes;
std::string qualified(std::string_view name) {
    if (scopes.empty())
        return std::string(name);
    return scopes.back() + "." + std::string(name);
}
} // namespace
VramProfiler& VramProfiler::instance() {
    static VramProfiler data;
    return data;
}
void VramProfiler::pushScope(std::string_view name) {
    scopes.push_back(qualified(name));
}
void VramProfiler::popScope() {
    if (!scopes.empty())
        scopes.pop_back();
}
VramScope::VramScope(std::string_view name) : active_(VramProfiler::instance().enabled()) {
    if (active_)
        VramProfiler::instance().pushScope(name);
}
VramScope::~VramScope() {
    if (active_)
        VramProfiler::instance().popScope();
}
TraceScope::TraceScope(std::string_view name) {
    if (VramProfiler::instance().enabled()) {
        name_ = qualified(name);
        start_ = std::chrono::steady_clock::now();
    }
}
TraceScope::~TraceScope() {
    if (name_.empty())
        return;
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start_;
    VramProfiler::instance().record_time(name_, elapsed.count());
}
void VramProfiler::record_time(const std::string& name, double ms) {
    std::lock_guard lock(mutex_);
    auto& row = times_[name];
    row.path = name;
    auto& ring = recent_times_[name];
    if (ring.size() < 256)
        ring.push_back(ms);
    else
        ring[row.timer_call_count % ring.size()] = ms;
    ++row.timer_call_count;
    row.total_ms += ms;
    row.max_ms = std::max(row.max_ms, ms);
}
void VramProfiler::recordAllocation(void* ptr, std::size_t bytes) {
    if (!enabled())
        return;
    Key key{scopes.empty() ? "tensor" : scopes.back(), ""};
    std::lock_guard lock(mutex_);
    auto& row = groups_[key];
    row.scope = key.first;
    blocks_.emplace(ptr, std::pair{key, bytes});
    row.allocated_bytes += bytes;
    row.live_bytes += bytes;
    row.peak_bytes = std::max(row.peak_bytes, row.live_bytes);
    live_ += bytes;
    peak_ = std::max(peak_, live_);
}
void VramProfiler::recordDeallocation(void* ptr) {
    std::lock_guard lock(mutex_);
    auto block = blocks_.find(ptr);
    if (block == blocks_.end())
        return;
    const auto& [key, bytes] = block->second;
    auto& row = groups_.at(key);
    row.live_bytes -= bytes;
    row.freed_bytes += bytes;
    live_ -= bytes;
    blocks_.erase(block);
}
void VramProfiler::relabelAllocation(void* ptr, std::string_view name) {
    std::lock_guard lock(mutex_);
    auto block = blocks_.find(ptr);
    if (block == blocks_.end())
        return;
    auto& [key, bytes] = block->second;
    if (key.second == name)
        return;
    const Key destination{key.first, std::string(name)};
    auto& row = groups_[destination];
    row.scope = destination.first;
    row.label = destination.second;
    auto& old = groups_.at(key);
    old.live_bytes -= bytes;
    old.allocated_bytes -= bytes;
    row.live_bytes += bytes;
    row.allocated_bytes += bytes;
    row.peak_bytes = std::max(row.peak_bytes, row.live_bytes);
    key = destination;
}
void VramProfiler::sampleCudaMemory() {
#ifndef PHOTARA_TENSOR_NO_CUDA
    std::size_t available{}, total{};
    if (cudaMemGetInfo(&available, &total) != cudaSuccess)
        return;
    int device{};
    cudaMemPool_t pool{};
    std::uint64_t reserved{}, used{};
    const bool valid =
        cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) ==
            cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess;
    std::lock_guard lock(mutex_);
    memory_.cuda_total = total;
    memory_.cuda_used = total - available;
    memory_.cuda_pool_valid = valid;
    memory_.cuda_pool_reserved = reserved;
    memory_.cuda_pool_used = used;
#endif
}
void VramProfiler::setPinnedHostUsed(std::size_t bytes) {
    std::lock_guard lock(mutex_);
    memory_.pinned_host_used = bytes;
}
TrainingProfile VramProfiler::snapshot() const {
    std::lock_guard lock(mutex_);
    TrainingProfile result{live_, peak_, memory_, {}, {}};
    for (const auto& [key, group] : groups_)
        result.rows.push_back(group);
    for (const auto& [name, group] : times_) {
        auto& row = result.tree.emplace_back(group);
        auto values = recent_times_.at(name);
        auto rank = values.begin() + static_cast<std::size_t>(std::ceil(.95 * values.size()) - 1);
        std::nth_element(values.begin(), rank, values.end());
        row.wall_p95_ms = *rank;
    }
    return result;
}
} // namespace photara_tensor
