#pragma once
#include "photara_tensor/cuda_runtime.hpp"
#include <cfloat>

namespace photara::tensor {
struct PoolWindow {
    int height, width, out_height, out_width, kernel, stride, pad;

    __host__ __device__ float evaluate(const float* data, size_t index) const {
        int x = index % out_width;
        index /= out_width;
        int y = index % out_height;
        data += index / out_height * size_t(height) * width;
        const int top = kernel ? y * stride - pad : y * height / out_height;
        const int left = kernel ? x * stride - pad : x * width / out_width;
        const int bottom = kernel ? top + kernel : ((y + 1) * height + out_height - 1) / out_height;
        const int right = kernel ? left + kernel : ((x + 1) * width + out_width - 1) / out_width;
        float value = kernel ? -FLT_MAX : 0;
        for (int row = top < 0 ? 0 : top; row < bottom && row < height; ++row) {
            for (int col = left < 0 ? 0 : left; col < right && col < width; ++col) {
                float sample = data[size_t(row) * width + col];
                if (kernel)
                    value = sample > value ? sample : value;
                else
                    value += sample;
            }
        }
        return kernel ? value : value / ((bottom - top) * (right - left));
    }
};
#ifndef PHOTARA_TENSOR_NO_CUDA
void pool_cuda(const float* src, float* dst, size_t elements, PoolWindow window, cudaStream_t stream);
#endif
}
