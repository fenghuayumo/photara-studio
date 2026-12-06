#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace photara_tensor {
namespace {
std::pair<Tensor, Tensor> sort_host(const Tensor& input, int axis, bool descending) {
    const size_t width = input.size(axis);
    const size_t step = input.shape().strides()[axis];
    const auto host = input.contiguous();
    auto values = Tensor::empty(input.shape(), Device::CPU, input.dtype());
    auto indices = Tensor::empty(input.shape(), Device::CPU, DataType::Int64);
    std::vector<size_t> permutation(width);
    auto order = [&]<class T>() {
        for (size_t block = 0; block < input.numel(); block += width * step) {
            for (size_t lane = 0; lane < step; ++lane) {
                auto src = host.ptr<T>() + block + lane;
                std::iota(permutation.begin(), permutation.end(), size_t{});
                std::stable_sort(permutation.begin(), permutation.end(), [&](size_t a, size_t b) {
                    const T x = src[a * step], y = src[b * step];
                    if constexpr (std::is_floating_point_v<T>)
                        if (std::isnan(x) || std::isnan(y))
                            return descending ? std::isnan(x) && !std::isnan(y)
                                              : !std::isnan(x) && std::isnan(y);
                    return descending ? x > y : x < y;
                });
                for (size_t j = 0; j < width; ++j) {
                    const auto index = block + lane + j * step;
                    values.ptr<T>()[index] = src[permutation[j] * step];
                    indices.ptr<int64_t>()[index] = permutation[j];
                }
            }
        }
    };
    switch (input.dtype()) {
    case DataType::Int64:
        order.template operator()<int64_t>();
        break;
    case DataType::Int32:
        order.template operator()<int32_t>();
        break;
    case DataType::Float32:
        order.template operator()<float>();
        break;
    default:
        order.template operator()<uint8_t>();
        break;
    }
    return {values, indices};
}
} // namespace

std::pair<Tensor, Tensor> Tensor::sort(int axis, bool descending) const {
    axis = resolve_dim(axis);
    if (!is_valid() || axis < 0 || size_t(axis) >= ndim())
        return {};
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::sort(*this, axis, descending);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::sort(*this, axis, descending);
#endif
    if (device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    if (dtype() == DataType::Float16) {
        auto [values, indices] = to(DataType::Float32).sort(axis, descending);
        return {values.to(dtype()), indices};
    }
    return sort_host(*this, axis, descending);
}
bool Tensor::any_scalar() const {
    return is_valid() && numel() && count_nonzero() != 0;
}
bool Tensor::all_scalar() const {
    return !is_valid() || !numel() || count_nonzero() == numel();
}
} // namespace photara_tensor
