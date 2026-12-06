#include "core/logging.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "photara_tensor/vulkan/ops.hpp"
#endif
#include <cmath>
#include <numeric>

namespace photara_tensor {
Tensor Tensor::from_external_owner(void* address, TensorShape shape, Device device, DataType dtype,
                                   std::shared_ptr<void> owner, size_t capacity, cudaStream_t stream,
                                   std::string kind) {
    if (!owner || (!address && shape.elements()))
        throw TensorError("Invalid external tensor storage");
    Tensor result(address, std::move(shape), device, dtype);
    result.is_view_ = false;
    result.init_storage_meta();
    result.storage_meta_->external_owner = owner;
    result.storage_meta_->external_kind = std::move(kind);
    const size_t rows = result.shape_.rank() ? result.shape_[0] : 0;
    result.state_->capacity = capacity ? capacity : rows;
    result.state_->logical_size = rows;
    result.set_stream(stream);
    const auto bytes = storage_allocation_bytes(result.shape_, result.state_->capacity, dtype);
    record_storage_allocation(StorageAccountingKind::VulkanExternal, bytes);
    result.data_owner_ = std::shared_ptr<void>(address, [owner = std::move(owner), bytes](void*) {
        record_storage_deallocation(StorageAccountingKind::VulkanExternal, bytes);
    });
    return result;
}

Tensor Tensor::empty_unpinned(TensorShape shape, DataType type) {
    return empty(std::move(shape), Device::CPU, type, false);
}
Tensor Tensor::full(TensorShape shape, float value, Device dev, DataType type) {
    auto result = empty(std::move(shape), dev, type);
    result.fill_(value, result.stream());
    return result;
}
Tensor Tensor::zeros(TensorShape shape, Device dev, DataType type) {
    return full(std::move(shape), 0, dev, type);
}
Tensor Tensor::ones(TensorShape shape, Device dev, DataType type) {
    return full(std::move(shape), 1, dev, type);
}
Tensor Tensor::full_bool(TensorShape shape, bool value, Device dev) {
    return full(std::move(shape), static_cast<float>(value), dev, DataType::Bool);
}
Tensor Tensor::ones_bool(TensorShape shape, Device dev) {
    return full_bool(std::move(shape), true, dev);
}
Tensor Tensor::zeros_bool(TensorShape shape, Device dev) {
    return full_bool(std::move(shape), false, dev);
}
Tensor Tensor::rand(TensorShape shape, Device dev, DataType type) {
    return uniform(std::move(shape), 0, 1, dev, type);
}
Tensor Tensor::randn(TensorShape shape, Device dev, DataType type) {
    return normal(std::move(shape), 0, 1, dev, type);
}
Tensor Tensor::arange(float end) {
    return arange(0, end, 1);
}
Tensor Tensor::arange(float first, float end, float step) {
    return arange(first, end, step, Device::CUDA);
}
Tensor Tensor::eye(size_t side, Device dev) {
    return eye(side, side, dev);
}

Tensor Tensor::linspace(float first, float last, size_t count, Device dev) {
    if (!count)
        return {};
    std::vector<float> values(count, first);
    for (size_t i = 1; i < count; ++i)
        values[i] = std::lerp(first, last, static_cast<float>(i) / (count - 1));
    return from_vector(values, {count}, dev);
}
Tensor Tensor::diag(const Tensor& input) {
    if (input.ndim() != 1 || input.dtype() != DataType::Float32)
        return {};
    auto source = input.contiguous();
    const size_t n = source.numel();
    auto result = zeros({n, n}, source.device());
    if (!n)
        return result;
    switch (source.device()) {
    case Device::CUDA:
        tensor_ops::launch_diag(source.ptr<float>(), result.ptr<float>(), n, result.stream());
        break;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    case Device::Vulkan:
        vulkan::diag(result, source);
        break;
#endif
    case Device::CPU:
        for (size_t i = 0; i < n; ++i)
            result.ptr<float>()[i * (n + 1)] = source.ptr<float>()[i];
        break;
    default:
        throw TensorError("Unsupported diagonal tensor device");
    }
    return result;
}

MemoryInfo MemoryInfo::cpu() {
    MemoryInfo result{};
    result.device_id = -1;
    return result;
}
MemoryInfo MemoryInfo::cuda() {
    MemoryInfo result{};
    if (cudaGetDevice(&result.device_id) != cudaSuccess ||
        cudaMemGetInfo(&result.free_bytes, &result.total_bytes) != cudaSuccess)
        return cpu();
    result.allocated_bytes = result.total_bytes - result.free_bytes;
    return result;
}
void MemoryInfo::log() const {
    photara::core::Logger::instance().info(
        "device ", device_id, ": ", allocated_bytes, " of ", total_bytes, " bytes in use");
}
namespace functional {
Tensor map(const Tensor& input, std::function<float(float)> function) {
    auto values = input.to_vector();
    std::transform(values.begin(), values.end(), values.begin(), function);
    return Tensor::from_vector(values, input.shape(), input.device());
}
float reduce(const Tensor& input, float initial, std::function<float(float, float)> function) {
    auto values = input.to_vector();
    return std::accumulate(values.begin(), values.end(), initial, function);
}
Tensor filter(const Tensor& input, std::function<bool(float)> predicate) {
    return map(input, [predicate](float value) { return static_cast<float>(predicate(value)); });
}
}
}
