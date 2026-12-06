#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/random.hpp"

namespace photara_tensor::cuda {

void random_uniform(Tensor& dst, float low, float high, std::uint64_t seed) {
    tensor_ops::launch_uniform(dst.ptr<float>(), dst.numel(), low, high, seed, dst.stream());
}

void random_normal(Tensor& dst, float mean, float stddev, std::uint64_t seed) {
    tensor_ops::launch_normal(dst.ptr<float>(), dst.numel(), mean, stddev, seed, dst.stream());
}

void random_randint(Tensor& dst, int low, int high, std::uint64_t seed) {
    tensor_ops::launch_randint(dst.ptr<int>(), dst.numel(), low, high, seed, dst.stream());
}

void random_bernoulli(Tensor& dst, float p, std::uint64_t seed) {
    tensor_ops::launch_bernoulli(dst.ptr<float>(), dst.numel(), p, seed, dst.stream());
}

Tensor multinomial(const Tensor& weights, int num_samples, bool replacement) {
    auto out = Tensor::empty({size_t(num_samples)}, weights.device(), DataType::Int64);
    if (num_samples)
        tensor_ops::launch_multinomial(weights.ptr<float>(), out.ptr<int64_t>(), weights.numel(),
                                       num_samples, replacement, ::photara::tensor::next_device_seed(), out.stream());
    return out;
}

} // namespace photara_tensor::cuda
