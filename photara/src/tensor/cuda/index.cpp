#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/selection.hpp"
#include "photara_tensor/stream.hpp"
#include "../index_host.hpp"
#include "selection.hpp"

#include <climits>

namespace photara_tensor::cuda {
namespace {
bool can_masked_fill_directly(const Tensor& src, const Tensor& mask) {
    return mask.is_valid() && mask.device() == Device::CUDA && mask.stream() == src.stream() &&
           is_bool_like(mask.dtype()) && src.shape() == mask.shape() && src.is_contiguous() &&
           mask.is_contiguous();
}
} // namespace

std::size_t count_nonzero(const Tensor& src) {
    if (src.numel() > INT_MAX)
        return src.ne(0.F).cpu().count_nonzero();
    const auto flags = is_bool_like(src.dtype()) ? src.contiguous() : src.ne(0.F);
    return ::photara::tensor::count_mask_cuda(flags);
}

Tensor nonzero(const Tensor& src) {
    if (src.ndim() != 1 || src.numel() > INT_MAX)
        return src.ne(0.F).cpu().nonzero().to(Device::CUDA);
    const auto flags = is_bool_like(src.dtype()) ? src.contiguous() : src.ne(0.F);
    return ::photara::tensor::compact_mask_cuda(flags);
}

Tensor nonzero(const Tensor& src, std::size_t known_count, DataType index_type) {
    if (src.device() != Device::CUDA || src.ndim() != 1 || src.dtype() != DataType::Bool ||
        src.numel() > INT_MAX || known_count > src.numel() ||
        (index_type != DataType::Int32 && index_type != DataType::Int64))
        throw std::invalid_argument("CUDA nonzero with a known count requires a one-dimensional Bool mask and integer indices");
    return ::photara::tensor::compact_mask_cuda(src.contiguous(), known_count, index_type);
}

Tensor masked_select(const Tensor& src, const Tensor& mask) {
    return src.reshape({-1}).index_select(0, mask.reshape({-1}));
}

void masked_fill(Tensor& dst, const Tensor& mask, float value) {
    if (can_masked_fill_directly(dst, mask)) {
        const auto src = reinterpret_cast<std::uintptr_t>(dst.data_ptr());
        const auto flags = reinterpret_cast<std::uintptr_t>(mask.data_ptr());
        const bool overlaps = flags >= src ? flags - src < dst.bytes() : src - flags < mask.bytes();
        if (!overlaps) {
            ::photara::tensor::masked_fill_cuda(dst, mask, dst, value);
            return;
        }
    }
    dst.copy_from(Tensor::where(mask, Tensor::full_like(dst, value), dst));
}

Tensor masked_fill_copy(const Tensor& src, const Tensor& mask, float value) {
    if (!can_masked_fill_directly(src, mask)) {
        auto out = src.clone();
        masked_fill(out, mask, value);
        return out;
    }
    ::photara::tensor::StreamScope scope(src.stream());
    auto out = Tensor::empty(src.shape(), src.device(), src.dtype());
    ::photara::tensor::masked_fill_cuda(src, mask, out, value);
    return out;
}

void index_select_into(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode) {
    auto input = src.contiguous();
    auto ids = indices.dtype() == DataType::Int32 ? indices.contiguous() : indices.to(DataType::Int64).contiguous();
    if (ids.stream() != out.stream()) {
        out.copy_from(input.cpu().index_select(dim, ids.cpu(), static_cast<BoundaryMode>(mode)));
        return;
    }
    ::photara::tensor::select_axis_cuda(input.data_ptr(), out.data_ptr(), ids.data_ptr(),
        ids.dtype() == DataType::Int64, out.numel(), src.size(dim), ids.numel(),
        input.stride(dim), dtype_size(src.dtype()), mode, out.stream());
}

Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y) {
    if (x.device() != Device::CUDA || y.device() != Device::CUDA ||
        x.stream() != cond.stream() || y.stream() != cond.stream() ||
        x.shape() != cond.shape() || y.shape() != cond.shape()) {
        return Tensor::where(cond.cpu(), x.cpu(), y.cpu()).to(Device::CUDA);
    }
    ::photara::tensor::StreamScope scope(cond.stream());
    auto out = Tensor::empty(cond.shape(), cond.device(), x.dtype());
    ::photara::tensor::select_values_cuda(cond, x, y, out);
    return out;
}

void index_fill(Tensor& dst, const Tensor& indices, float value, int dim) {
    if (dst.ndim() == 1 && dst.is_contiguous() && is_bool_like(dst.dtype()) && dim == 0 &&
        indices.device() == dst.device() && indices.ndim() == 1 && indices.stream() == dst.stream() &&
        (indices.dtype() == DataType::Int32 || indices.dtype() == DataType::Int64)) {
        ::photara::tensor::fill_mask_indices_cuda(dst, indices.contiguous(), static_cast<uint8_t>(value));
        return;
    }
    dst.scatter_(dim, indices, value, ScatterMode::None);
}
void gather(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode) {
    out.copy_from(src.cpu().gather(dim, indices.cpu(), static_cast<BoundaryMode>(mode)));
}

void scatter(
    Tensor& dst, const Tensor& indices, const Tensor& src, int dim, ScatterMode mode,
    bool wrap_negative) {
    auto host = dst.cpu();
    photara_tensor::detail::scatter_host(host, indices.cpu(), src.cpu(), dim, mode, wrap_negative);
    dst.copy_from(host);
}

} // namespace photara_tensor::cuda
