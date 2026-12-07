#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace photara_tensor::tensor_ops {
namespace {

constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kThreadsX = 16;
constexpr int kThreadsY = 16;
constexpr int kThreadTileM = kTileM / kThreadsY;
constexpr int kThreadTileN = kTileN / kThreadsX;

// Row-major batched SGEMM without cuBLAS, keeping the Windows/Linux distribution
// free of cublas64/cublasLt64 (~768 MB). Zero batch strides broadcast a 2D input.
template <bool TransposeRhs>
__global__ void sgemm_tiled_kernel(const float* __restrict__ lhs,
                                   const float* __restrict__ rhs,
                                   float* __restrict__ result,
                                   size_t rows,
                                   size_t cols,
                                   size_t inner,
                                   size_t batch,
                                   size_t lhs_batch_stride,
                                   size_t rhs_batch_stride) {
    __shared__ float As[kTileM][kTileK + 1];
    __shared__ float Bs[kTileK][kTileN + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * kThreadsX + tx;
    const size_t out_batch_stride = rows * cols;

    for (size_t b = blockIdx.z; b < batch; b += gridDim.z) {
        const float* a_mat = lhs + b * lhs_batch_stride;
        const float* b_mat = rhs + b * rhs_batch_stride;
        float* c_mat = result + b * out_batch_stride;

        for (size_t tile_y = blockIdx.y; tile_y * kTileM < rows; tile_y += gridDim.y) {
            const size_t row_base = tile_y * kTileM;
            for (size_t tile_x = blockIdx.x; tile_x * kTileN < cols; tile_x += gridDim.x) {
                const size_t col_base = tile_x * kTileN;
                float acc[kThreadTileM][kThreadTileN] = {};

                for (size_t k_base = 0; k_base < inner; k_base += kTileK) {
                    const int a_col = tid & (kTileK - 1);
                    const int a_row_start = tid / kTileK;
#pragma unroll
                    for (int step = 0; step < kTileM; step += (kThreadsX * kThreadsY) / kTileK) {
                        const int r = a_row_start + step;
                        const size_t global_r = row_base + static_cast<size_t>(r);
                        const size_t global_k = k_base + static_cast<size_t>(a_col);
                        As[r][a_col] = (global_r < rows && global_k < inner)
                                           ? a_mat[global_r * inner + global_k]
                                           : 0.0f;
                    }

                    if constexpr (!TransposeRhs) {
                        const int b_col = tid & (kTileN - 1);
                        const int b_row_start = tid / kTileN;
#pragma unroll
                        for (int step = 0; step < kTileK;
                             step += (kThreadsX * kThreadsY) / kTileN) {
                            const int r = b_row_start + step;
                            const size_t global_k = k_base + static_cast<size_t>(r);
                            const size_t global_c = col_base + static_cast<size_t>(b_col);
                            Bs[r][b_col] = (global_k < inner && global_c < cols)
                                               ? b_mat[global_k * cols + global_c]
                                               : 0.0f;
                        }
                    } else {
                        const int b_k = tid & (kTileK - 1);
                        const int b_col_start = tid / kTileK;
#pragma unroll
                        for (int step = 0; step < kTileN;
                             step += (kThreadsX * kThreadsY) / kTileK) {
                            const int c = b_col_start + step;
                            const size_t global_c = col_base + static_cast<size_t>(c);
                            const size_t global_k = k_base + static_cast<size_t>(b_k);
                            Bs[b_k][c] = (global_c < cols && global_k < inner)
                                             ? b_mat[global_c * inner + global_k]
                                             : 0.0f;
                        }
                    }

                    __syncthreads();

#pragma unroll
                    for (int p = 0; p < kTileK; ++p) {
                        float a_reg[kThreadTileM];
                        float b_reg[kThreadTileN];
#pragma unroll
                        for (int i = 0; i < kThreadTileM; ++i)
                            a_reg[i] = As[ty + i * kThreadsY][p];
#pragma unroll
                        for (int j = 0; j < kThreadTileN; ++j)
                            b_reg[j] = Bs[p][tx + j * kThreadsX];
#pragma unroll
                        for (int i = 0; i < kThreadTileM; ++i) {
#pragma unroll
                            for (int j = 0; j < kThreadTileN; ++j)
                                acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                        }
                    }

                    __syncthreads();
                }

#pragma unroll
                for (int i = 0; i < kThreadTileM; ++i) {
                    const size_t global_r = row_base + static_cast<size_t>(ty + i * kThreadsY);
                    if (global_r >= rows)
                        continue;
#pragma unroll
                    for (int j = 0; j < kThreadTileN; ++j) {
                        const size_t global_c = col_base + static_cast<size_t>(tx + j * kThreadsX);
                        if (global_c < cols)
                            c_mat[global_r * cols + global_c] = acc[i][j];
                    }
                }
            }
        }
    }
}

void multiply(const float* lhs, const float* rhs, float* result, size_t rows, size_t cols,
              size_t inner, size_t batch, size_t lhs_batch_stride, size_t rhs_batch_stride,
              bool transpose_rhs, cudaStream_t stream) {
    if (!rows || !cols || !batch)
        return;
    const dim3 block(kThreadsX, kThreadsY, 1);
    const auto grid_x =
        static_cast<unsigned>(std::min<size_t>((cols + kTileN - 1) / kTileN, 65535));
    const auto grid_y =
        static_cast<unsigned>(std::min<size_t>((rows + kTileM - 1) / kTileM, 65535));
    const auto grid_z = static_cast<unsigned>(std::min<size_t>(batch, 65535));
    const dim3 grid(grid_x, grid_y, grid_z);
    if (transpose_rhs) {
        sgemm_tiled_kernel<true><<<grid, block, 0, stream>>>(
            lhs, rhs, result, rows, cols, inner, batch, lhs_batch_stride, rhs_batch_stride);
    } else {
        sgemm_tiled_kernel<false><<<grid, block, 0, stream>>>(
            lhs, rhs, result, rows, cols, inner, batch, lhs_batch_stride, rhs_batch_stride);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void multiply(const float* lhs, const float* rhs, float* result, size_t rows, size_t cols,
              size_t inner, size_t batch, bool transpose_rhs, cudaStream_t stream) {
    multiply(lhs, rhs, result, rows, cols, inner, batch, rows * inner, inner * cols,
             transpose_rhs, stream);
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
    const size_t lhs_batch_stride = batched_left ? m * k : 0;
    const size_t rhs_batch_stride = batched_right ? k * n : 0;
    tensor_ops::multiply(left.ptr<float>(), right.ptr<float>(), out.ptr<float>(), m, n, k, batch,
                         lhs_batch_stride, rhs_batch_stride, transpose_b, out.stream());
    return out;
}

} // namespace photara_tensor::cuda
