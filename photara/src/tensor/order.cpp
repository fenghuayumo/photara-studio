#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace photara_tensor {
Tensor Tensor::cdist(const Tensor& rhs, float p) const {
    if (ndim() != 2 || rhs.ndim() != 2 || size(1) != rhs.size(1) || p < 0)
        return {};
    auto other = rhs.device() == device() ? rhs : rhs.to(device());
    auto difference = (unsqueeze(1) - other.unsqueeze(0)).abs();
    if (p == 0)
        return difference.ne(0.f).to(DataType::Float32).sum(2);
    if (std::isinf(p))
        return difference.max(2);
    if (p == 1.f)
        return difference.sum(2);
    return difference.pow(p).sum(2).pow(1.f / p);
}
namespace {
std::pair<Tensor, Tensor> extrema(const Tensor& tensor, int dim, bool keep, bool maximum) {
    if (!tensor.is_valid() || tensor.numel() == 0)
        return {};
    if (dim < 0)
        dim += static_cast<int>(tensor.ndim());
    if (dim < 0 || size_t(dim) >= tensor.ndim())
        return {};
    const std::span<const int> axis(&dim, 1);
    auto indices = maximum ? tensor.argmax(axis, keep) : tensor.argmin(axis, keep);
    return {maximum ? tensor.max(dim, keep) : tensor.min(dim, keep), indices.to(DataType::Int64)};
}
} // namespace
std::pair<Tensor, Tensor> Tensor::min_with_indices(int axis, bool keep) const {
    return extrema(*this, axis, keep, false);
}
std::pair<Tensor, Tensor> Tensor::max_with_indices(int axis, bool keep) const {
    return extrema(*this, axis, keep, true);
}
std::pair<Tensor, Tensor> Tensor::sort(int axis, bool descending) const {
    axis = resolve_dim(axis);
    if (!is_valid() || axis < 0 || size_t(axis) >= ndim())
        return {};
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan && ndim() == 1 && dtype() == DataType::Float32)
        return vulkan::sort_1d_f32(contiguous(), descending);
#endif
    const size_t width = size(axis);
    size_t step = 1;
    for (size_t d = axis + 1; d < ndim(); ++d)
        step *= size(d);
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA && ndim() == 1 && dtype() == DataType::Float32 && numel()) {
        auto out = contiguous().clone();
        auto order = empty(shape(), device(), DataType::Int64);
        tensor_ops::launch_sort_1d(
            out.ptr<float>(), order.ptr<int64_t>(), width, descending, out.stream());
        return {out, order};
    }
#endif
    if (dtype() == DataType::Float16) {
        auto [values, indices] = to(DataType::Float32).sort(axis, descending);
        return {values.to(dtype()), indices};
    }
    const auto host = (device() == Device::CPU ? *this : cpu()).contiguous();
    auto values = empty(shape(), Device::CPU, dtype());
    auto indices = empty(shape(), Device::CPU, DataType::Int64);
    std::vector<size_t> permutation(width);
    auto order = [&]<class T>() {
        for (size_t block = 0; block < numel(); block += width * step) {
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
    switch (dtype()) {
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
    if (device() == Device::CPU)
        return {values, indices};
    return {values.to(device()), indices.to(device())};
}
bool Tensor::any_scalar() const {
    return is_valid() && numel() && count_nonzero() != 0;
}
bool Tensor::all_scalar() const {
    return !is_valid() || !numel() || count_nonzero() == numel();
}
} // namespace photara_tensor
