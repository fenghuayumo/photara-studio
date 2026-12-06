#include "photara_tensor/tensor.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace photara_tensor {
namespace {
bool compact_layout(const TensorShape& shape, std::span<const size_t> strides) {
    size_t stride = 1;
    for (size_t axis = shape.rank(); axis-- > 0;) {
        if (shape[axis] > 1 && strides[axis] != stride)
            return false;
        stride *= shape[axis];
    }
    return true;
}
}

Tensor Tensor::strided_view(TensorShape shape, std::vector<size_t> strides, size_t offset) const {
    Tensor view;
    view.device_ = device_;
    view.dtype_ = dtype_;
    view.data_ = data_;
    view.data_owner_ = data_owner_;
    view.storage_offset_ = storage_offset_ + offset;
    view.is_view_ = true;
    view.is_contiguous_ = compact_layout(shape, strides);
    view.shape_ = std::move(shape);
    view.strides_ = std::move(strides);
    propagate_view_meta(view);
    return view;
}

Tensor Tensor::reshape(TensorShape shape) const {
    if (!is_valid() || numel() != shape.elements())
        return {};
    return create_view(shape);
}

Tensor Tensor::t() const {
    return ndim() < 2 ? clone() : transpose(-2, -1);
}

std::vector<size_t> Tensor::resolve_dims(std::span<const int> axes) const {
    std::vector<size_t> result;
    result.reserve(axes.size());
    for (int axis : axes) {
        const int index = resolve_dim(axis);
        if (index < 0 || static_cast<size_t>(index) >= ndim())
            return {};
        result.push_back(static_cast<size_t>(index));
    }
    return result;
}

Tensor Tensor::permute(std::span<const int> axes) const {
    if (!is_valid() || axes.size() != ndim())
        return {};
    auto order = resolve_dims(axes);
    if (order.size() != ndim())
        return {};
    std::vector<bool> seen(ndim());
    std::vector<size_t> dims, steps;
    for (size_t axis : order) {
        if (seen[axis])
            return {};
        seen[axis] = true;
        dims.push_back(size(axis));
        steps.push_back(strides_[axis]);
    }
    return strided_view(TensorShape(dims), std::move(steps), 0);
}

Tensor Tensor::slice(size_t axis, size_t first, size_t last) const {
    if (axis >= ndim() || first >= last || last > size(axis))
        return {};
    auto dims = shape().dims();
    dims[axis] = last - first;
    return strided_view(TensorShape(dims), strides_, first * strides_[axis]);
}

Tensor Tensor::slice(std::span<const std::pair<int, int>> ranges) const {
    if (!is_valid() || ranges.size() > ndim())
        return {};
    auto dims = shape().dims();
    size_t offset = 0;
    for (size_t axis = 0; axis < ranges.size(); ++axis) {
        auto bound = [length = dims[axis]](int value) -> size_t {
            if (value >= 0)
                return std::min(length, static_cast<size_t>(value));
            return length - std::min(length, static_cast<size_t>(-static_cast<int64_t>(value)));
        };
        auto first = bound(ranges[axis].first);
        auto last = std::max(first, bound(ranges[axis].second));
        offset += first * strides_[axis];
        dims[axis] = last - first;
    }
    return strided_view(TensorShape(dims), strides_, offset).contiguous();
}

Tensor Tensor::expand(const TensorShape& shape) const {
    if (!is_valid() || shape.rank() < ndim())
        return {};
    auto dims = shape.dims();
    const size_t leading = dims.size() - ndim();
    for (size_t axis = 0; axis < dims.size(); ++axis)
        if (dims[axis] == std::numeric_limits<size_t>::max())
            dims[axis] = axis < leading ? 1 : size(axis - leading);
    return broadcast_to(TensorShape(dims));
}

TensorShape Tensor::broadcast_shape(const TensorShape& other) const {
    const size_t rank = std::max(ndim(), other.rank());
    std::vector<size_t> dims(rank);
    for (size_t i = 0; i < rank; ++i) {
        const auto left = i < ndim() ? size(ndim() - i - 1) : 1;
        const auto right = i < other.rank() ? other[other.rank() - i - 1] : 1;
        if (left != right && left != 1 && right != 1)
            return {};
        dims[rank - i - 1] = left == 1 ? right : left;
    }
    return TensorShape(dims);
}

bool Tensor::can_broadcast_to(const TensorShape& target) const {
    if (!is_valid() || ndim() > target.rank())
        return false;
    for (size_t i = 0; i < ndim(); ++i)
        if (size(i) != 1 && size(i) != target[target.rank() - ndim() + i])
            return false;
    return true;
}

Tensor Tensor::broadcast_to(const TensorShape& target) const {
    if (!can_broadcast_to(target))
        return {};
    if (target == shape())
        return clone();
    std::vector<size_t> steps(target.rank(), 0);
    for (size_t i = 0; i < ndim(); ++i)
        if (size(i) != 1)
            steps[target.rank() - ndim() + i] = strides_[i];
    return strided_view(target, std::move(steps), 0).contiguous();
}
}

namespace photara_tensor {
Tensor Tensor::reshape(std::span<const int> sizes) const {
    std::vector<size_t> dims(sizes.size());
    std::optional<size_t> inferred;
    size_t product = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == -1 && !inferred) {
            inferred = i;
            continue;
        }
        if (sizes[i] < 0)
            return {};
        dims[i] = sizes[i];
        if (dims[i] && product > std::numeric_limits<size_t>::max() / dims[i])
            return {};
        product *= dims[i];
    }
    if (inferred) {
        if (!product || numel() % product)
            return {};
        dims[*inferred] = numel() / product;
    }
    return reshape(TensorShape(dims));
}

Tensor Tensor::squeeze(std::optional<int> axis) const {
    auto dims = shape().dims();
    if (axis) {
        int index = resolve_dim(*axis);
        if (index < 0 || static_cast<size_t>(index) >= ndim())
            return {};
        if (dims[index] != 1)
            return clone();
        dims.erase(dims.begin() + index);
    } else {
        std::erase(dims, size_t{1});
    }
    if (dims.empty())
        dims.push_back(1);
    return reshape(TensorShape(dims));
}

Tensor Tensor::squeeze(int axis) const {
    return squeeze(std::optional<int>{axis});
}

Tensor Tensor::unsqueeze(int axis) const {
    auto dims = shape().dims();
    if (axis < 0)
        axis += static_cast<int>(ndim()) + 1;
    if (axis < 0 || static_cast<size_t>(axis) > ndim())
        return {};
    dims.insert(dims.begin() + axis, 1);
    return reshape(TensorShape(dims));
}

Tensor Tensor::expand(std::span<const int> sizes) const {
    if (std::any_of(sizes.begin(), sizes.end(), [](int n) { return n < -1; }))
        return {};
    return expand(TensorShape(std::vector<size_t>(sizes.begin(), sizes.end())));
}

Tensor Tensor::flatten(int first, int last) const {
    first = resolve_dim(first);
    last = resolve_dim(last);
    if (first < 0 || last < first || static_cast<size_t>(last) >= ndim())
        return {};
    auto dims = shape().dims();
    for (int i = first + 1; i <= last; ++i)
        dims[first] *= dims[i];
    dims.erase(dims.begin() + first + 1, dims.begin() + last + 1);
    return reshape(TensorShape(dims));
}

Tensor Tensor::transpose(int first, int second) const {
    first = resolve_dim(first);
    second = resolve_dim(second);
    if (first < 0 || second < 0 || static_cast<size_t>(std::max(first, second)) >= ndim())
        return {};
    std::vector<int> axes(ndim());
    std::iota(axes.begin(), axes.end(), 0);
    std::swap(axes[first], axes[second]);
    return permute(axes);
}
}
