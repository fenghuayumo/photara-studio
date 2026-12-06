#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"
#include <cublas_v2.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace photara_tensor::tensor_ops {
namespace {

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS matrix product failed (" + std::to_string(status) + ")");
}

struct DeviceHandle {
    cublasHandle_t handle{};
    DeviceHandle() { check(cublasCreate(&handle)); }
    ~DeviceHandle() { cublasDestroy(handle); }
    DeviceHandle(const DeviceHandle&) = delete;
    DeviceHandle& operator=(const DeviceHandle&) = delete;
};

int dimension(size_t value) {
    if (value > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("Matrix dimension exceeds the cuBLAS integer range");
    return static_cast<int>(value);
}

void multiply(const float* lhs, const float* rhs, float* result, size_t rows, size_t cols,
              size_t inner, size_t batch, bool transpose_rhs, cudaStream_t stream) {
    if (!rows || !cols || !batch)
        return;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        throw std::runtime_error("Cannot select the CUDA device for matrix multiplication");
    thread_local std::unordered_map<int, DeviceHandle> handles;
    auto handle = handles[device].handle;
    check(cublasSetStream(handle, stream));
    constexpr float one = 1, zero = 0;
    const int m = dimension(rows), n = dimension(cols), k = dimension(inner);
    // Row-major C = A B has the same storage as column-major Cᵀ = Bᵀ Aᵀ.
    check(cublasSgemmStridedBatched(handle, transpose_rhs ? CUBLAS_OP_T : CUBLAS_OP_N,
                                    CUBLAS_OP_N, n, m, k, &one, rhs,
                                    std::max(1, transpose_rhs ? k : n), 1LL * k * n,
                                    lhs, std::max(1, k), 1LL * m * k, &zero, result, n,
                                    1LL * m * n, dimension(batch)));
}

template <typename Operation>
__global__ void apply(size_t count, Operation operation) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        operation(i);
}

template <typename Operation>
void for_elements(size_t count, cudaStream_t stream, Operation operation) {
    if (count == 0)
        return;
    const auto blocks = std::min<size_t>(1 + (count - 1) / 256, 65535);
    apply<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(count, operation);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace

void launch_sgemm(const float* a, const float* b, float* out, size_t m, size_t n,
                  size_t k, cudaStream_t stream) {
    multiply(a, b, out, m, n, k, 1, false, stream);
}

void launch_sgemm_tn(const float* a, const float* b, float* out, size_t m, size_t n,
                     size_t k, cudaStream_t stream) {
    multiply(a, b, out, m, n, k, 1, true, stream);
}

void launch_sgemm_batched(const float* a, const float* b, float* out, size_t batch,
                          size_t m, size_t n, size_t k, cudaStream_t stream) {
    multiply(a, b, out, m, n, k, batch, false, stream);
}

void launch_sgemm_bias_relu(const float* a, const float* b, const float* bias, float* out,
                            size_t m, size_t n, size_t k, cudaStream_t stream) {
    multiply(a, b, out, m, n, k, 1, false, stream);
    for_elements(m * n, stream, [=] __device__(size_t i) {
        out[i] = fmaxf(0.0f, out[i] + bias[i / n]);
    });
}

void launch_eye(float* out, size_t rows, size_t cols, cudaStream_t stream) {
    for_elements(rows * cols, stream, [=] __device__(size_t i) {
        out[i] = float(i / cols == i % cols);
    });
}

void launch_diag(const float* diagonal, float* out, size_t n, cudaStream_t stream) {
    for_elements(n * n, stream, [=] __device__(size_t i) {
        out[i] = i / n == i % n ? diagonal[i / n] : 0.0f;
    });
}

void launch_extract_diag(const float* matrix, float* out, size_t n, cudaStream_t stream) {
    for_elements(n, stream, [=] __device__(size_t i) { out[i] = matrix[i * n + i]; });
}
} // namespace photara_tensor::tensor_ops

namespace photara_tensor::cuda {

Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_b, std::size_t batch) {
    const Tensor left = a.contiguous();
    const Tensor right = b.contiguous();
    const auto m = left.size(left.ndim() - 2);
    const auto k = left.size(left.ndim() - 1);
    const auto n = right.size(right.ndim() - (transpose_b ? 2 : 1));
    const bool batched_left = left.ndim() == 3;
    const bool batched_right = right.ndim() == 3;
    auto shape = batched_left || batched_right ? TensorShape{batch, m, n} : TensorShape{m, n};
    Tensor out = Tensor::empty(shape, Device::CUDA, DataType::Float32);
    if (batched_left && batched_right) {
        tensor_ops::multiply(left.ptr<float>(), right.ptr<float>(), out.ptr<float>(), m, n, k,
                             batch, transpose_b, out.stream());
    } else {
        for (std::size_t i = 0; i < batch; ++i) {
            tensor_ops::multiply(left.ptr<float>() + (batched_left ? i * m * k : 0),
                                 right.ptr<float>() + (batched_right ? i * k * n : 0),
                                 out.ptr<float>() + i * m * n, m, n, k, 1, transpose_b, out.stream());
        }
    }
    return out;
}

} // namespace photara_tensor::cuda
