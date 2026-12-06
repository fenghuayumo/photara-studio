#pragma once
#if !defined(PHOTARA_TENSOR_NO_CUDA)
#include <cuda_runtime.h>
#else
// CUDA calls in shared tensor and training code report an unavailable device
// when the CUDA backend is absent.
#include <cstddef>
#define __host__
#define __device__
#define __forceinline__ inline

using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaMemPool_t = void*;
using cudaError_t = int;
inline constexpr int cudaSuccess = 0;
inline constexpr int cudaErrorInvalidDevice = 101;
inline constexpr int cudaErrorInvalidValue = 1;
inline constexpr int cudaErrorNotReady = 600;
inline constexpr unsigned cudaEventDefault = 0, cudaEventDisableTiming = 2,
                          cudaHostAllocDefault = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaMemPoolAttr {
    cudaMemPoolAttrReleaseThreshold,
    cudaMemPoolAttrReservedMemCurrent,
    cudaMemPoolAttrUsedMemCurrent,
    cudaMemPoolAttrReservedMemHigh
};
struct cudaDeviceProp {
    int multiProcessorCount{}, maxThreadsPerMultiProcessor{}, maxThreadsPerBlock{}, major{},
        minor{};
};
struct cudaPointerAttributes {
    int type{}, device{};
    void* devicePointer{};
    void* hostPointer{};
};
inline const char* cudaGetErrorName(cudaError_t) {
    return "CUDA backend is disabled";
}
inline const char* cudaGetErrorString(cudaError_t) {
    return "This build has no CUDA backend; select Vulkan";
}
inline cudaError_t cudaGetDeviceCount(int* count) {
    *count = 0;
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() {
    return cudaErrorInvalidDevice;
}
#define PHOTARA_TENSOR_DISABLED_CUDA(name)                                                             \
    template <class... Args> inline cudaError_t name(Args...) {                                    \
        return cudaErrorInvalidDevice;                                                             \
    }
PHOTARA_TENSOR_DISABLED_CUDA(cudaDeviceGetDefaultMemPool)
PHOTARA_TENSOR_DISABLED_CUDA(cudaDeviceSynchronize)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventCreate)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventCreateWithFlags)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventDestroy)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventElapsedTime)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventQuery)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventRecord)
PHOTARA_TENSOR_DISABLED_CUDA(cudaEventSynchronize)
PHOTARA_TENSOR_DISABLED_CUDA(cudaFree)
PHOTARA_TENSOR_DISABLED_CUDA(cudaFreeAsync)
PHOTARA_TENSOR_DISABLED_CUDA(cudaFreeHost)
PHOTARA_TENSOR_DISABLED_CUDA(cudaGetDevice)
PHOTARA_TENSOR_DISABLED_CUDA(cudaGetDeviceProperties)
PHOTARA_TENSOR_DISABLED_CUDA(cudaHostAlloc)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMalloc)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMallocAsync)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemGetInfo)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemPoolGetAttribute)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemPoolSetAttribute)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemPoolTrimTo)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemcpy)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemcpyAsync)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemset)
PHOTARA_TENSOR_DISABLED_CUDA(cudaMemsetAsync)
PHOTARA_TENSOR_DISABLED_CUDA(cudaPointerGetAttributes)
PHOTARA_TENSOR_DISABLED_CUDA(cudaStreamSynchronize)
PHOTARA_TENSOR_DISABLED_CUDA(cudaStreamWaitEvent)
inline constexpr unsigned cudaStreamNonBlocking = 1;
PHOTARA_TENSOR_DISABLED_CUDA(cudaStreamCreateWithFlags)
PHOTARA_TENSOR_DISABLED_CUDA(cudaStreamDestroy)
#undef PHOTARA_TENSOR_DISABLED_CUDA
#endif
