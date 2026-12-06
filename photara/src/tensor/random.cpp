#include "photara_tensor/random.hpp"
#include "photara_tensor/tensor.hpp"

namespace photara::tensor {
namespace {
std::mutex rng_mutex;
std::mt19937_64 engine{42};
std::uint64_t next_seed = 42;
}

HostRandom host_random() {
    return {std::unique_lock{rng_mutex}, engine};
}

std::uint64_t next_device_seed() {
    std::lock_guard lock(rng_mutex);
    auto seed = next_seed;
    next_seed += 1000000; // Preserve the device seed sequence used by training checkpoints.
    return seed;
}

void manual_seed(std::uint64_t seed) {
    std::lock_guard lock(rng_mutex);
    engine.seed(seed);
    next_seed = seed;
}
}

namespace photara_tensor {
Tensor& Tensor::uniform_(float low, float high) {
    if (is_valid() && numel() && dtype() == DataType::Float32) {
        auto values = uniform(shape(), low, high, device(), dtype());
        copy_(values);
    }
    return *this;
}

Tensor& Tensor::normal_(float mean, float deviation) {
    if (is_valid() && numel() && dtype() == DataType::Float32) {
        auto values = normal(shape(), mean, deviation, device(), dtype());
        copy_(values);
    }
    return *this;
}
}
