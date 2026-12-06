#include "photara_tensor/device_storage.hpp"
#include "core/vram_profiler.hpp"
#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace photara::tensor {
namespace {
struct Block {
    std::size_t bytes;
    bool async;
};
struct Ledger {
    std::mutex mutex;
    std::unordered_map<void*, Block> blocks;
    std::size_t live{};
};

Ledger& ledger() {
    static Ledger data;
    return data;
}

void dispose(void* ptr, bool async, cudaStream_t stream) noexcept {
    if (async)
        cudaFreeAsync(ptr, stream);
    else
        cudaFree(ptr);
}
}

void* allocate_device(std::size_t bytes, cudaStream_t stream) {
    bytes = std::max<std::size_t>(bytes, 1);
    void* ptr{};
    const bool async = cudaMallocAsync(&ptr, bytes, stream) == cudaSuccess;
    if (!async) {
        cudaGetLastError();
        if (cudaMalloc(&ptr, bytes) != cudaSuccess)
            return nullptr;
    }
    auto& data = ledger();
    try {
        std::lock_guard lock(data.mutex);
        data.blocks.emplace(ptr, Block{bytes, async});
        data.live += bytes;
    } catch (...) {
        dispose(ptr, async, stream);
        throw;
    }
    try {
        using tinytensor::VramAllocationMethod;
        tinytensor::VramProfiler::instance().recordAllocation(
            ptr, bytes, async ? VramAllocationMethod::Async : VramAllocationMethod::Direct);
    } catch (...) {
        release_device(ptr, stream);
        throw;
    }
    return ptr;
}

void release_device(void* address, cudaStream_t stream) noexcept {
    if (!address)
        return;
    auto& data = ledger();
    bool async;
    {
        std::lock_guard lock(data.mutex);
        const auto it = data.blocks.find(address);
        if (it == data.blocks.end())
            return;
        async = it->second.async;
        data.live -= it->second.bytes;
        data.blocks.erase(it);
    }
    try {
        tinytensor::VramProfiler::instance().recordDeallocation(address);
    } catch (...) {
        // An allocation failure in diagnostics must not leak device storage.
    }
    dispose(address, async, stream);
}

std::size_t device_bytes_in_use() {
    auto& data = ledger();
    std::lock_guard lock(data.mutex);
    return data.live;
}

void trim_device_storage() {
    int device;
    cudaMemPool_t pool{};
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess)
        cudaMemPoolTrimTo(pool, 0);
}
}
