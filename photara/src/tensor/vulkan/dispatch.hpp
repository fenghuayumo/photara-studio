#pragma once

#include "photara_tensor/vulkan/ops.hpp"

#include "photara_tensor/tensor.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include "photara_tensor/vulkan/runtime/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace photara_tensor::vulkan::detail {
using runtime::Buffer;
using runtime::BufferBinding;
using runtime::ceil_div;
using runtime::Context;
using runtime::kGroupSize;
using runtime::ShaderId;

runtime::Buffer& buffer_of(const Tensor& tensor);
std::size_t byte_offset(const Tensor& tensor);
std::uint32_t u32(std::size_t value);
std::uint32_t groups_for(std::size_t count);
BufferBinding bind(const Tensor& tensor);
BufferBinding dummy_binding();
bool writes_bool(ElementwiseOp op);
void dispatch_elementwise(
    ElementwiseOp op,
    std::size_t count,
    const Tensor* a,
    const Tensor* b,
    const Tensor* c,
    Tensor& out,
    float scalar,
    float scalar2);
void exclusive_or_inclusive_scan(
    Buffer& input,
    std::uint32_t src_offset,
    Buffer& output,
    std::uint32_t dst_offset,
    std::uint32_t count,
    bool is_float,
    bool exclusive);
Tensor prepared(const Tensor& tensor);
} // namespace photara_tensor::vulkan::detail
