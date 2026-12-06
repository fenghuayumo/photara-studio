#pragma once
#include "photara_tensor/cuda_runtime.hpp"
#include "photara_tensor/types.hpp"
#include <stdexcept>
#include <vector>

namespace photara_tensor {
enum class ReduceOp : uint8_t;
namespace tensor_ops {
#ifdef PHOTARA_TENSOR_NO_CUDA
#define PHOTARA_KERNEL(name, args)                                                                 \
    inline void name args {                                                                        \
        throw std::runtime_error("CUDA tensor backend unavailable");                               \
    }
#else
#define PHOTARA_KERNEL(name, args) void name args
#endif
PHOTARA_KERNEL(
    launch_sgemm,
    (const float* a,
     const float* b,
     float* out,
     size_t m,
     size_t n,
     size_t k,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_sgemm_batched,
    (const float* a,
     const float* b,
     float* out,
     size_t batch,
     size_t m,
     size_t n,
     size_t k,
     cudaStream_t stream));
PHOTARA_KERNEL(launch_eye, (float* out, size_t rows, size_t cols, cudaStream_t stream));
PHOTARA_KERNEL(launch_diag, (const float* diagonal, float* out, size_t n, cudaStream_t stream));
PHOTARA_KERNEL(
    launch_uniform,
    (float* dst, size_t n, float low, float high, unsigned long long seed, cudaStream_t stream));
PHOTARA_KERNEL(
    launch_normal,
    (float* dst,
     size_t n,
     float mean,
     float deviation,
     unsigned long long seed,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_bernoulli,
    (float* dst, size_t n, float p, unsigned long long seed, cudaStream_t stream));
PHOTARA_KERNEL(
    launch_randint,
    (int* dst, size_t n, int low, int high, unsigned long long seed, cudaStream_t stream));
PHOTARA_KERNEL(
    launch_multinomial,
    (const float* weights,
     int64_t* dst,
     unsigned long n,
     unsigned long count,
     bool replacement,
     unsigned long long seed,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_sort_1d,
    (float* values, int64_t* indices, size_t count, bool descending, cudaStream_t stream));
PHOTARA_KERNEL(
    launch_strided_copy,
    (const void* src,
     void* dst,
     const size_t* shape,
     const size_t* steps,
     size_t rank,
     size_t count,
     DataType dtype,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_strided_scatter,
    (const void* src,
     void* dst,
     const size_t* shape,
     const size_t* steps,
     size_t rank,
     size_t count,
     DataType dtype,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_strided_copy_immediate,
    (const void* src,
     void* dst,
     const std::vector<size_t>& shape,
     const std::vector<size_t>& steps,
     size_t count,
     DataType dtype,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_strided_scatter_immediate,
    (const void* src,
     void* dst,
     const std::vector<size_t>& shape,
     const std::vector<size_t>& steps,
     size_t count,
     DataType dtype,
     cudaStream_t stream));
PHOTARA_KERNEL(
    launch_warp_strided_reduce,
    (const float* input,
     float* output,
     size_t outer,
     size_t count,
     size_t inner,
     ReduceOp op,
     cudaStream_t stream));
#undef PHOTARA_KERNEL
} // namespace tensor_ops
} // namespace photara_tensor
