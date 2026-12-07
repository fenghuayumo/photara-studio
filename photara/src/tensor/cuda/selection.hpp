#pragma once

#include "photara_tensor/tensor.hpp"
#include <optional>

namespace photara::tensor {

// CUDA inputs are contiguous. Multi-input operations use the same stream.
void select_axis_cuda(
    const void* source, void* destination, const void* indices, bool wide_indices,
    std::size_t count, std::size_t width, std::size_t keys, std::size_t inner,
    std::size_t bytes, int boundary, cudaStream_t stream);
void select_values_cuda(
    const photara_tensor::Tensor& mask, const photara_tensor::Tensor& yes,
    const photara_tensor::Tensor& no, photara_tensor::Tensor& output);
void masked_fill_cuda(
    const photara_tensor::Tensor& input, const photara_tensor::Tensor& mask,
    photara_tensor::Tensor& output, float value);
void convert_indices_cuda(
    const photara_tensor::Tensor& input, photara_tensor::Tensor& output);
void fill_mask_indices_cuda(
    photara_tensor::Tensor& output, const photara_tensor::Tensor& indices, uint8_t value);
std::size_t count_mask_cuda(const photara_tensor::Tensor& flags);
photara_tensor::Tensor compact_mask_cuda(
    const photara_tensor::Tensor& flags, std::optional<std::size_t> known_count = std::nullopt,
    photara_tensor::DataType index_type = photara_tensor::DataType::Int64);
void argmax_f32_cuda(
    const photara_tensor::Tensor& input, photara_tensor::Tensor& output);

} // namespace photara::tensor
