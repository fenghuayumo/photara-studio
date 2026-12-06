#pragma once
#include "photara_tensor/device_storage.hpp"
#include <limits>
#include <new>
#include <stdexcept>

namespace photara::tensor {
template<class T> class DeviceScratch {
  public:
    DeviceScratch(std::size_t count, cudaStream_t stream) : stream_(stream) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length();
        data_ = static_cast<T*>(allocate_device(count * sizeof(T), stream_));
        if (!data_)
            throw std::bad_alloc();
    }
    ~DeviceScratch() { release_device(data_, stream_); }
    DeviceScratch(const DeviceScratch&) = delete;
    DeviceScratch& operator=(const DeviceScratch&) = delete;
    T* get() const { return data_; }
    template<std::size_t N> void upload(const T (&source)[N]) {
        auto status = cudaMemcpyAsync(data_, source, sizeof(source), cudaMemcpyHostToDevice, stream_);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
  private:
    cudaStream_t stream_;
    T* data_;
};
}
