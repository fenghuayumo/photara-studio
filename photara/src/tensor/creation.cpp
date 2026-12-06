#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/device_storage.hpp"
#include "photara_tensor/host_storage.hpp"
#include "photara_tensor/random.hpp"
#include "photara_tensor/stream.hpp"
#include <cmath>
#include <random>

namespace photara_tensor {
namespace {
namespace runtime = ::photara::tensor;

template <class T, class Distribution, class Dispatch>
Tensor sample(
    TensorShape shape,
    Device device,
    DataType dtype,
    DataType sample_dtype,
    Distribution distribution,
    Dispatch dispatch) {
    auto result = Tensor::empty(std::move(shape), device, sample_dtype);
    if (device == Device::CPU) {
        auto random = runtime::host_random();
        T* values = result.ptr<T>();
        for (size_t i = 0; i < result.numel(); ++i)
            values[i] = distribution(random.engine);
    } else if (result.numel()) {
        dispatch(result, runtime::next_device_seed());
    }
    return result.to(dtype);
}
} // namespace

Tensor Tensor::empty(TensorShape shape, Device device, DataType dtype, bool pinned) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device == Device::Vulkan)
        return vulkan::TensorStorage::empty(shape, dtype);
#endif
    const size_t count = shape.elements();
    const size_t width = dtype_size(dtype);
    if (count > SIZE_MAX / width)
        throw std::bad_array_new_length();

    const auto stream = runtime::current_stream();
    const size_t bytes = std::max<size_t>(1, count * width);
    std::shared_ptr<void> storage;
    switch (device) {
    case Device::CPU:
        storage = runtime::host_storage(bytes, stream, pinned);
        break;
    case Device::CUDA: {
        void* address = runtime::allocate_device(bytes, stream);
        if (!address)
            throw std::bad_alloc();
        storage = {address, [stream](void* p) { runtime::release_device(p, stream); }};
        break;
    }
    default:
        throw std::runtime_error("Vulkan backend unavailable");
    }

    Tensor result(count ? storage.get() : nullptr, std::move(shape), device, dtype);
    result.data_owner_ = std::move(storage);
    result.is_view_ = false;
    result.set_stream(stream);
    return result;
}

Tensor Tensor::arange(float first, float end, float step, Device device) {
    if (!std::isfinite(first) || !std::isfinite(end) || !std::isfinite(step) || step == 0)
        throw std::invalid_argument("arange requires finite bounds and a finite nonzero step");
    const double length = std::max(0.0, std::ceil((double(end) - first) / step));
    if (length >= static_cast<double>(SIZE_MAX))
        throw std::length_error("arange result is too large");
    const auto count = static_cast<size_t>(length);
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device == Device::Vulkan) {
        auto result = empty({count}, device);
        if (count)
            vulkan::arange(result, first, step);
        return result;
    }
#endif
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i)
        values[i] = first + i * step;
    return from_vector(values, {count}, device);
}

Tensor Tensor::eye(size_t rows, size_t columns, Device device) {
    auto result = zeros({rows, columns}, device);
    if (!result.numel())
        return result;
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device == Device::Vulkan) {
        vulkan::eye(result, rows, columns);
        return result;
    }
#endif
    if (device == Device::CUDA) {
        tensor_ops::launch_eye(result.ptr<float>(), rows, columns, result.stream());
    } else {
        float* data = result.ptr<float>();
        for (size_t i = 0; i < std::min(rows, columns); ++i)
            data[i * columns + i] = 1.0f;
    }
    return result;
}

Tensor Tensor::uniform(TensorShape shape, float low, float high, Device device, DataType dtype) {
    return sample<float>(
        std::move(shape), device, dtype, DataType::Float32,
        std::uniform_real_distribution<float>(low, high), [=](Tensor& out, auto seed) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (device == Device::Vulkan) {
                vulkan::random_uniform(out, low, high, seed);
                return;
            }
#endif
            tensor_ops::launch_uniform(
                out.ptr<float>(), out.numel(), low, high, seed, out.stream());
        });
}

Tensor Tensor::normal(TensorShape shape, float mean, float sigma, Device device, DataType dtype) {
    return sample<float>(
        std::move(shape), device, dtype, DataType::Float32,
        std::normal_distribution<float>(mean, sigma), [=](Tensor& out, auto seed) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (device == Device::Vulkan) {
                vulkan::random_normal(out, mean, sigma, seed);
                return;
            }
#endif
            tensor_ops::launch_normal(
                out.ptr<float>(), out.numel(), mean, sigma, seed, out.stream());
        });
}

Tensor Tensor::randint(TensorShape shape, int low, int high, Device device, DataType dtype) {
    if (low >= high)
        throw std::invalid_argument("empty randint interval");
    return sample<int>(
        std::move(shape), device, dtype, DataType::Int32,
        std::uniform_int_distribution<int>(low, high - 1), [=](Tensor& out, auto seed) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (device == Device::Vulkan) {
                vulkan::random_randint(out, low, high, seed);
                return;
            }
#endif
            tensor_ops::launch_randint(out.ptr<int>(), out.numel(), low, high, seed, out.stream());
        });
}

Tensor Tensor::bernoulli(TensorShape shape, float probability, Device device, DataType dtype) {
    return sample<float>(
        std::move(shape), device, dtype, DataType::Float32,
        std::bernoulli_distribution(probability), [=](Tensor& out, auto seed) {
#ifdef PHOTARA_TENSOR_HAS_VULKAN
            if (device == Device::Vulkan) {
                vulkan::random_bernoulli(out, probability, seed);
                return;
            }
#endif
            tensor_ops::launch_bernoulli(
                out.ptr<float>(), out.numel(), probability, seed, out.stream());
        });
}

Tensor Tensor::multinomial(const Tensor& weights, int samples, bool replacement) {
    if (samples < 0 || weights.ndim() != 1 || (!replacement && size_t(samples) > weights.numel()))
        throw std::invalid_argument("invalid multinomial sample count");
    auto probabilities = weights.to(DataType::Float32).contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (weights.device() == Device::Vulkan)
        return vulkan::multinomial(probabilities, samples, replacement);
#endif
    auto out = empty({size_t(samples)}, weights.device(), DataType::Int64);
    if (!samples)
        return out;
    if (weights.device() == Device::CUDA)
        tensor_ops::launch_multinomial(
            probabilities.ptr<float>(), out.ptr<int64_t>(), weights.numel(), samples, replacement,
            ::photara::tensor::next_device_seed(), out.stream());
    else {
        auto values = probabilities.to_vector();
        auto random = ::photara::tensor::host_random();
        std::discrete_distribution<size_t> draw(values.begin(), values.end());
        for (int i = 0; i < samples; ++i) {
            auto k = draw(random.engine);
            out.ptr<int64_t>()[i] = k;
            if (!replacement) {
                values[k] = 0;
                draw = std::discrete_distribution<size_t>(values.begin(), values.end());
            }
        }
    }
    return out;
}
} // namespace photara_tensor
