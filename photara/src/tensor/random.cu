#include "photara_tensor/kernels.hpp"
#include "photara_tensor/device_scratch.hpp"
#include <curand_kernel.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/scan.h>
#include <thrust/transform_scan.h>
#include <thrust/functional.h>
#include <thrust/sort.h>
#include <algorithm>
#include <limits>

namespace photara_tensor::tensor_ops {
namespace {
using Engine = curandStatePhilox4_32_10_t;
using Seed = unsigned long long;

template<class F> __global__ void generate(size_t count, Seed seed, F write) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        Engine rng;
        curand_init(seed, i, 0, &rng);
        write(i, rng);
    }
}

template<class F> void draw(size_t count, Seed seed, cudaStream_t stream, F write) {
    if (count == 0)
        return;
    auto blocks = static_cast<unsigned>(std::min<size_t>(65535, 1 + (count - 1) / 256));
    generate<<<blocks, 256, 0, stream>>>(count, seed, write);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
}

void launch_uniform(float* dst, size_t n, float low, float high, Seed seed, cudaStream_t stream) {
    draw(n, seed, stream, [=] __device__(size_t i, Engine& rng) {
        dst[i] = low + (high - low) * (1.0f - curand_uniform(&rng));
    });
}

void launch_normal(float* dst, size_t n, float mean, float deviation, Seed seed, cudaStream_t stream) {
    draw(n, seed, stream, [=] __device__(size_t i, Engine& rng) {
        dst[i] = mean + deviation * curand_normal(&rng);
    });
}

void launch_bernoulli(float* dst, size_t n, float p, Seed seed, cudaStream_t stream) {
    draw(n, seed, stream, [=] __device__(size_t i, Engine& rng) {
        dst[i] = curand_uniform(&rng) <= p ? 1.0f : 0.0f;
    });
}

void launch_randint(int* dst, size_t n, int low, int high, Seed seed, cudaStream_t stream) {
    if (low >= high)
        throw std::invalid_argument("Empty integer sampling interval");
    draw(n, seed, stream, [=] __device__(size_t i, Engine& rng) {
        const unsigned width = static_cast<unsigned>(high) - static_cast<unsigned>(low);
        const unsigned cutoff = (0u - width) % width;
        unsigned value;
        do { value = curand(&rng); } while (value < cutoff);
        dst[i] = static_cast<int>(static_cast<long long>(low) + value % width);
    });
}

void launch_multinomial(const float* weights, int64_t* dst, unsigned long n,
                        unsigned long count, bool replacement, Seed seed, cudaStream_t stream) {
    if (!n || !count)
        return;
    if (!replacement && count > n)
        throw std::invalid_argument("Too many samples requested without replacement");
    ::photara::tensor::DeviceScratch<double> scratch(n, stream);
    double* keys = scratch.get();
    auto policy = thrust::cuda::par.on(stream);
    if (replacement) {
        thrust::transform_inclusive_scan(policy, weights, weights + n, keys,
            [] __device__(float w) -> double { return static_cast<double>(w); },
            thrust::plus<double>{});
        draw(count, seed, stream, [=] __device__(size_t i, Engine& rng) {
            const double point = (1.0 - curand_uniform_double(&rng)) * keys[n - 1];
            size_t lo = 0, hi = n;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (keys[mid] <= point) lo = mid + 1;
                else hi = mid;
            }
            dst[i] = lo < n ? lo : 0;
        });
        return;
    }

    // Ordering independent exponential arrival times samples weighted items without replacement.
    ::photara::tensor::DeviceScratch<int64_t> indices(n, stream);
    draw(n, seed, stream, [=] __device__(size_t i, Engine& rng) {
        keys[i] = weights[i] > 0 ? -log(curand_uniform_double(&rng)) / weights[i]
                                 : std::numeric_limits<double>::infinity();
    });
    thrust::sequence(policy, indices.get(), indices.get() + n, int64_t{0});
    thrust::sort_by_key(policy, keys, keys + n, indices.get());
    const auto status = cudaMemcpyAsync(dst, indices.get(), count * sizeof(*dst),
                                        cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
}
