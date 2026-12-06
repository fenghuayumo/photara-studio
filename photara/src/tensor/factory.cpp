#include "core/logger.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#ifdef TINYTENSOR_HAS_VULKAN
#include "vulkan/ops.hpp"
#endif
#include <cmath>
#include <numeric>

namespace tinytensor {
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

Tensor Tensor::empty(TensorShape shape, Device dev, DataType type, bool pinned) {
    return load(LoadOp::Empty, {std::move(shape), dev, type, pinned, {}});
}
Tensor Tensor::empty_unpinned(TensorShape shape, DataType type) {
    return empty(std::move(shape), Device::CPU, type, false);
}
Tensor Tensor::full(TensorShape shape, float value, Device dev, DataType type) {
    return load(LoadOp::Const, {std::move(shape), dev, type, true, value});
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
Tensor Tensor::uniform(TensorShape shape, float low, float high, Device dev, DataType type) {
    return load(LoadOp::Random, {std::move(shape), dev, type, true, std::pair{low, high}});
}
Tensor Tensor::normal(TensorShape shape, float mean, float sigma, Device dev, DataType type) {
    return load(LoadOp::Normal, {std::move(shape), dev, type, true, std::pair{mean, sigma}});
}
Tensor Tensor::randint(TensorShape shape, int low, int high, Device dev, DataType type) {
    return load(LoadOp::Randint, {std::move(shape), dev, type, true, std::pair{low, high}});
}
Tensor Tensor::bernoulli(TensorShape shape, float p, Device dev, DataType type) {
    return load(LoadOp::Bernoulli, {std::move(shape), dev, type, true, p});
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
Tensor Tensor::arange(float first, float last, float step) {
    return load(LoadOp::Arange, {{}, Device::CUDA, DataType::Float32, true, std::tuple{first, last, step}});
}
Tensor Tensor::eye(size_t rows, size_t columns, Device dev) {
    return load(LoadOp::Eye, {{rows, columns}, dev, DataType::Float32, true, {}});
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
#ifdef TINYTENSOR_HAS_VULKAN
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
    LOG_INFO("device {}: {} of {} bytes in use", device_id, allocated_bytes, total_bytes);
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
