#include "photara_tensor/host_storage.hpp"
#include "photara_tensor/profile.hpp"
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <new>

namespace photara::tensor {
namespace {
void account(std::size_t bytes, bool allocate) {
    static std::mutex mutex;
    static std::size_t live = 0;
    std::lock_guard lock(mutex);
    if (allocate)
        live += bytes;
    else
        live -= bytes;
    photara_tensor::VramProfiler::instance().setPinnedHostUsed(live);
}
}

std::shared_ptr<void> host_storage(std::size_t bytes, cudaStream_t stream, bool pin) {
    bytes = std::max<std::size_t>(1, bytes);
#ifndef PHOTARA_TENSOR_NO_CUDA
    void* pinned = nullptr;
    if (pin && cudaHostAlloc(&pinned, bytes, cudaHostAllocDefault) == cudaSuccess) {
        account(bytes, true);
        return {pinned, [bytes, stream](void* address) {
            cudaStreamSynchronize(stream);
            cudaFreeHost(address);
            account(bytes, false);
        }};
    }
#endif
    void* address = std::malloc(bytes);
    if (!address)
        throw std::bad_alloc();
    return {address, [pin, stream](void* ptr) {
#ifndef PHOTARA_TENSOR_NO_CUDA
        if (pin)
            cudaStreamSynchronize(stream);
#endif
        std::free(ptr);
    }};
}
}
