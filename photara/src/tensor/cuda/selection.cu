#include "photara_tensor/selection.hpp"
#include "photara_tensor/device_scratch.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/stream.hpp"
#include "selection.hpp"
#include <cub/block/block_scan.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <limits>
#include <stdexcept>
namespace photara::tensor {
// CUB instantiates its device entry points with these types.
struct NonzeroByte {
    __device__ __host__ int operator()(uint8_t value) const { return value != 0; }
};

struct MaskCounts {
    unsigned first, second, third;
};

struct CountMaskEntries {
    const uint8_t* first;
    const uint8_t* second;
    const uint8_t* third;

    __device__ __host__ MaskCounts operator()(int i) const {
        return {first[i] != 0, second && second[i] != 0, third && third[i] != 0};
    }
};

struct AddMaskCounts {
    __device__ __host__ MaskCounts operator()(MaskCounts a, MaskCounts b) const {
        return {a.first + b.first, a.second + b.second, a.third + b.third};
    }
};

using ArgMaxPair = cub::KeyValuePair<int, float>;

struct IndexedFloat {
    const float* input;
    __device__ __host__ ArgMaxPair operator()(int index) const {
        const auto value = input[index];
        return {index, value == value ? value : -std::numeric_limits<float>::infinity()};
    }
};

namespace {
constexpr int threads = 256;

unsigned blocks_for(std::size_t n) {
    return static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (n - 1) / threads));
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
__global__ void choose(
    const uint8_t* flags, const T* yes, const T* no, T* output, std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(blockDim.x) * gridDim.x)
        output[i] = flags[i] ? yes[i] : no[i];
}

template<class T>
__global__ void fill_selected(
    const T* input, const uint8_t* mask, T* output, T value, std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(blockDim.x) * gridDim.x) {
        output[i] = mask[i] ? value : input[i];
    }
}

struct RankState {
    unsigned key;
    unsigned rank;
};

// Resolve eight bits at a time. Keep the prefix and remaining rank on the
// stream, and read back only the selected key after all four passes.
__global__ void rank_histogram(
    const float* values, const uint8_t* mask, std::size_t n, bool descending, unsigned shift,
    const RankState* state, unsigned* bins) {
    const unsigned lane = threadIdx.x & 31;
    __shared__ unsigned local[threads];
    local[threadIdx.x] = 0;
    __syncthreads();
    const unsigned prefix = shift == 24 ? 0 : state->key;
    for (std::size_t base = blockIdx.x * std::size_t(blockDim.x); base < n;
         base += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t i = base + threadIdx.x;
        unsigned digit = 0;
        bool qualifies = i < n && (!mask || mask[i]);
        if (qualifies) {
            const unsigned bits = __float_as_uint(values[i]);
            const unsigned ordered = bits & 0x80000000U ? ~bits : bits | 0x80000000U;
            const unsigned key = descending ? ~ordered : ordered;
            qualifies = shift == 24 || (key >> (shift + 8)) == prefix;
            digit = (key >> shift) & 255U;
        }
#if __CUDA_ARCH__ >= 700
        const unsigned active = __ballot_sync(0xffffffffU, qualifies);
        if (qualifies) {
            const unsigned peers = __match_any_sync(active, digit);
            if (lane == static_cast<unsigned>(__ffs(peers) - 1))
                atomicAdd(local + digit, static_cast<unsigned>(__popc(peers)));
        }
#else
        if (qualifies)
            atomicAdd(local + digit, 1U);
#endif
    }
    __syncthreads();
    const unsigned count = local[threadIdx.x];
    if (count)
        atomicAdd(bins + threadIdx.x, count);
}

__global__ void resolve_rank_digit(const unsigned* bins, RankState* state, unsigned requested) {
    using Scan = cub::BlockScan<unsigned, threads>;
    __shared__ Scan::TempStorage scratch;
    const unsigned digit = threadIdx.x;
    const unsigned count = bins[digit];
    unsigned end, total;
    Scan(scratch).InclusiveSum(count, end, total);
    const unsigned prefix = requested ? 0 : state->key;
    const unsigned rank = requested ? min(requested, total) : state->rank;
    // All lanes read the preceding digit's state before the selected lane writes it.
    __syncthreads();
    if (rank == 0) {
        if (digit == 0)
            *state = {};
    } else if (rank > end - count && rank <= end) {
        *state = {(prefix << 8) | digit, rank - (end - count)};
    }
}

template<class Source, class Target>
__global__ void convert(const Source* input, Target* output, std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(blockDim.x) * gridDim.x)
        output[i] = static_cast<Target>(input[i]);
}

__global__ void store_argmax(
    const float* input, const ArgMaxPair* best, int64_t* output) {
    // The CPU reduction initializes from the first value and ignores later NaNs.
    *output = isnan(input[0]) ? 0 : best->key;
}

int read_count(const int* count, cudaStream_t stream) {
    int result = 0;
    check(cudaMemcpyAsync(&result, count, sizeof(result), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return result;
}

template<class T, class Index, bool single_group>
__global__ void read_axis(
    const T* src,
    T* dst,
    const Index* indices,
    size_t n,
    int64_t width,
    size_t keys,
    size_t inner,
    int mode) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        size_t row = i / inner;
        int64_t k = indices[single_group ? row : row % keys];
        if (mode == 1)
            k = k < 0 ? 0 : (k >= width ? width - 1 : k);
        else if (mode == 2 && width)
            k = (k % width + width) % width;
        else if (k < 0)
            k += width;
        const auto group = single_group ? 0 : row / keys;
        dst[i] = k < 0 || k >= width ? T{} : src[(group * width + k) * inner + i % inner];
    }
}

template<class Index>
__global__ void fill_mask(
    uint8_t* output, int64_t width, const Index* indices, size_t n, uint8_t value) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        int64_t index = indices[i];
        if (index < 0)
            index += width;
        if (index >= 0 && index < width) {
            // A relaxed byte store keeps duplicate writes well-defined without
            // touching adjacent elements, including a partial final word.
#if __CUDA_ARCH__ >= 700
            asm volatile("st.relaxed.gpu.global.u8 [%0], %1;"
                         : : "l"(output + index), "r"(unsigned(value)) : "memory");
#else
            asm volatile("st.volatile.global.u8 [%0], %1;"
                         : : "l"(output + index), "r"(unsigned(value)) : "memory");
#endif
        }
    }
}
} // namespace
void select_axis_cuda(
    const void* src,
    void* dst,
    const void* idx,
    bool wide_indices,
    size_t n,
    size_t width,
    size_t keys,
    size_t inner,
    size_t bytes,
    int mode,
    cudaStream_t stream) {
    if (!n)
        return;
    const auto launch = [&]<class T, class Index>() {
        auto kernel = n / inner == keys ? read_axis<T, Index, true> : read_axis<T, Index, false>;
        kernel<<<blocks_for(n), threads, 0, stream>>>(
            static_cast<const T*>(src), static_cast<T*>(dst), static_cast<const Index*>(idx),
            n, width, keys, inner, mode);
    };
    const auto dispatch = [&]<class Index>() {
        switch (bytes) {
        case 1: launch.template operator()<uint8_t, Index>(); break;
        case 2: launch.template operator()<uint16_t, Index>(); break;
        case 4: launch.template operator()<uint32_t, Index>(); break;
        case 8: launch.template operator()<uint64_t, Index>(); break;
        default: throw std::logic_error("unsupported CUDA gather element size");
        }
    };
    if (wide_indices)
        dispatch.template operator()<int64_t>();
    else
        dispatch.template operator()<int32_t>();
    check(cudaGetLastError());
}

void select_axis_cuda(
    const void* src, void* dst, const int64_t* idx, size_t n, size_t width, size_t keys,
    size_t inner, size_t bytes, int mode, cudaStream_t stream) {
    select_axis_cuda(src, dst, idx, true, n, width, keys, inner, bytes, mode, stream);
}

void select_values_cuda(
    const photara_tensor::Tensor& mask, const photara_tensor::Tensor& yes,
    const photara_tensor::Tensor& no, photara_tensor::Tensor& output) {
    const auto n = output.numel();
    if (!n)
        return;
    const auto launch = [&]<class T>() {
        choose<<<blocks_for(n), threads, 0, output.stream()>>>(
            mask.ptr<uint8_t>(), yes.ptr<T>(), no.ptr<T>(), output.ptr<T>(), n);
    };
    switch (photara_tensor::dtype_size(output.dtype())) {
    case 1: launch.template operator()<uint8_t>(); break;
    case 2: launch.template operator()<uint16_t>(); break;
    case 4: launch.template operator()<uint32_t>(); break;
    case 8: launch.template operator()<uint64_t>(); break;
    default: throw std::logic_error("unsupported CUDA selection element size");
    }
    check(cudaGetLastError());
}

void masked_fill_cuda(
    const photara_tensor::Tensor& input, const photara_tensor::Tensor& mask,
    photara_tensor::Tensor& output, float value) {
    using photara_tensor::DataType;
    const auto n = output.numel();
    if (!n)
        return;
    const auto launch = [&]<class T>(T scalar) {
        fill_selected<<<blocks_for(n), threads, 0, output.stream()>>>(
            input.ptr<T>(), mask.ptr<uint8_t>(), output.ptr<T>(), scalar, n);
    };
    switch (output.dtype()) {
    case DataType::Bool: launch(uint8_t(value != 0.F)); break;
    case DataType::UInt8: launch(static_cast<uint8_t>(value)); break;
    case DataType::Int32: launch(static_cast<int32_t>(value)); break;
    case DataType::Int64: launch(static_cast<int64_t>(value)); break;
    case DataType::Float16: launch(photara_tensor::Half(value)); break;
    case DataType::Float32: launch(value); break;
    }
    check(cudaGetLastError());
}

void convert_indices_cuda(
    const photara_tensor::Tensor& input, photara_tensor::Tensor& output) {
    const auto n = input.numel();
    if (!n)
        return;
    if (input.dtype() == photara_tensor::DataType::Int32)
        convert<<<blocks_for(n), threads, 0, input.stream()>>>(
            input.ptr<int32_t>(), output.ptr<int64_t>(), n);
    else
        convert<<<blocks_for(n), threads, 0, input.stream()>>>(
            input.ptr<int64_t>(), output.ptr<int32_t>(), n);
    check(cudaGetLastError());
}

void fill_mask_indices_cuda(
    photara_tensor::Tensor& output, const photara_tensor::Tensor& indices, uint8_t value) {
    const auto n = indices.numel();
    if (!n || !output.numel())
        return;
    if (indices.dtype() == photara_tensor::DataType::Int32)
        fill_mask<<<blocks_for(n), threads, 0, output.stream()>>>(
            output.ptr<uint8_t>(), output.numel(), indices.ptr<int32_t>(), n, value);
    else
        fill_mask<<<blocks_for(n), threads, 0, output.stream()>>>(
            output.ptr<uint8_t>(), output.numel(), indices.ptr<int64_t>(), n, value);
    check(cudaGetLastError());
}

std::size_t count_mask_cuda(const photara_tensor::Tensor& flags) {
    const auto stream = flags.stream();
    const auto n = static_cast<int>(flags.numel());
    cub::TransformInputIterator<int, NonzeroByte, const uint8_t*> values(
        flags.ptr<uint8_t>(), NonzeroByte{});
    DeviceScratch<int> count(1, stream);
    std::size_t bytes = 0;
    check(cub::DeviceReduce::Sum(nullptr, bytes, values, count.get(), n, stream));
    DeviceScratch<uint8_t> scratch(bytes, stream);
    check(cub::DeviceReduce::Sum(scratch.get(), bytes, values, count.get(), n, stream));
    return read_count(count.get(), stream);
}

photara_tensor::Tensor compact_mask_cuda(
    const photara_tensor::Tensor& flags, std::optional<std::size_t> known_count,
    photara_tensor::DataType index_type) {
    using photara_tensor::DataType;
    using photara_tensor::Tensor;
    const auto stream = flags.stream();
    StreamScope scope(stream);
    const auto n = static_cast<int>(flags.numel());
    if (n == 0 || known_count == 0)
        return Tensor::empty({0, 1}, flags.device(), index_type);
    // CUB can emit up to n entries. Keep that capacity even when the caller
    // supplies the length, so an incorrect hint cannot cause an out-of-bounds write.
    auto offsets = Tensor::empty({flags.numel(), std::size_t{1}}, flags.device(), index_type);
    DeviceScratch<int> count(1, stream);
    const auto run = [&]<class Index>() {
        cub::CountingInputIterator<Index> sequence(0);
        const auto select = [&](void* scratch, std::size_t& bytes) {
            check(cub::DeviceSelect::Flagged(
                scratch, bytes, sequence, flags.ptr<uint8_t>(), offsets.ptr<Index>(),
                count.get(), n, stream));
        };
        std::size_t bytes = 0;
        select(nullptr, bytes);
        DeviceScratch<uint8_t> scratch(bytes, stream);
        select(scratch.get(), bytes);
    };
    if (index_type == DataType::Int32)
        run.template operator()<int32_t>();
    else
        run.template operator()<int64_t>();
    const auto selected = known_count ? *known_count :
        static_cast<std::size_t>(read_count(count.get(), stream));
    return selected ? offsets.slice(0, std::size_t{0}, selected)
                    : Tensor::empty({0, 1}, flags.device(), index_type);
}

void argmax_f32_cuda(
    const photara_tensor::Tensor& input, photara_tensor::Tensor& output) {
    const auto stream = input.stream();
    const auto n = static_cast<int>(input.numel());
    cub::TransformInputIterator<ArgMaxPair, IndexedFloat, cub::CountingInputIterator<int>> values(
        cub::CountingInputIterator<int>(0), IndexedFloat{input.ptr<float>()});
    DeviceScratch<ArgMaxPair> best(1, stream);
    const ArgMaxPair initial(INT_MAX, -std::numeric_limits<float>::infinity());
    const auto reduce = [&](void* scratch, std::size_t& bytes) {
        check(cub::DeviceReduce::Reduce(
            scratch, bytes, values, best.get(), n, cub::ArgMax{}, initial, stream));
    };
    std::size_t bytes = 0;
    reduce(nullptr, bytes);
    DeviceScratch<uint8_t> scratch(bytes, stream);
    reduce(scratch.get(), bytes);
    store_argmax<<<1, 1, 0, stream>>>(input.ptr<float>(), best.get(), output.ptr<int64_t>());
    check(cudaGetLastError());
}
} // namespace photara::tensor

namespace photara_tensor::cuda {
using namespace ::photara::tensor;

std::vector<std::size_t> count_masks(const std::vector<Tensor>& masks) {
    if (masks.empty() || masks.size() > 3)
        throw std::invalid_argument("CUDA count_masks requires one to three masks");
    const auto n = masks.front().numel();
    const auto stream = masks.front().stream();
    std::array<Tensor, 3> input;
    std::array<const uint8_t*, 3> flags{};
    for (std::size_t i = 0; i < masks.size(); ++i) {
        const auto& mask = masks[i];
        if (mask.device() != Device::CUDA || mask.dtype() != DataType::Bool || mask.numel() != n ||
            n > INT_MAX)
            throw std::invalid_argument("CUDA count_masks requires equally sized Bool masks");
        if (n) {
            input[i] = mask.contiguous();
            wait_for_producer(stream, input[i].stream());
            flags[i] = input[i].ptr<uint8_t>();
        }
    }
    if (!n)
        return std::vector<std::size_t>(masks.size(), 0);
    if (masks.size() == 1)
        return {count_mask_cuda(input[0])};
    cub::TransformInputIterator<MaskCounts, CountMaskEntries, cub::CountingInputIterator<int>> entries(
        cub::CountingInputIterator<int>(0), CountMaskEntries{flags[0], flags[1], flags[2]});
    DeviceScratch<MaskCounts> result(1, stream);
    const auto reduce = [&](void* scratch, std::size_t& bytes) {
        check(cub::DeviceReduce::Reduce(scratch, bytes, entries, result.get(), static_cast<int>(n),
                                         AddMaskCounts{}, MaskCounts{}, stream));
    };
    std::size_t bytes = 0;
    reduce(nullptr, bytes);
    DeviceScratch<uint8_t> scratch(bytes, stream);
    reduce(scratch.get(), bytes);
    MaskCounts host{};
    check(cudaMemcpyAsync(&host, result.get(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    const std::array<std::size_t, 3> counts{host.first, host.second, host.third};
    return {counts.begin(), counts.begin() + masks.size()};
}

bool select_nth_value(
    const Tensor& values, const Tensor& mask, std::uint32_t rank, bool descending, float* value) {
    if (value == nullptr || rank == 0 || values.numel() == 0)
        return false;
    if (values.device() != Device::CUDA || values.dtype() != DataType::Float32 ||
        values.numel() > std::numeric_limits<unsigned>::max() ||
        (mask.is_valid() && (mask.device() != Device::CUDA || mask.dtype() != DataType::Bool ||
                              mask.numel() != values.numel())))
        throw std::invalid_argument("CUDA select requires Float32 values and a matching Bool mask");
    const auto input = values.contiguous();
    const auto stream = input.stream();
    const auto flags = mask.is_valid() ? mask.contiguous() : Tensor{};
    if (flags.is_valid())
        wait_for_producer(stream, flags.stream());
    DeviceScratch<unsigned> bins(threads, stream);
    DeviceScratch<RankState> state(1, stream);
    for (unsigned pass = 0; pass < 4; ++pass) {
        check(cudaMemsetAsync(bins.get(), 0, threads * sizeof(unsigned), stream));
        rank_histogram<<<std::min(blocks_for(input.numel()), 512U), threads, 0, stream>>>(
            input.ptr<float>(), flags.is_valid() ? flags.ptr<uint8_t>() : nullptr, input.numel(),
            descending, 24 - 8 * pass, state.get(), bins.get());
        resolve_rank_digit<<<1, threads, 0, stream>>>(bins.get(), state.get(), pass == 0 ? rank : 0);
        check(cudaGetLastError());
    }
    RankState host{};
    check(cudaMemcpyAsync(&host, state.get(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (host.rank == 0)
        return false;
    const unsigned ordered = descending ? ~host.key : host.key;
    *value = std::bit_cast<float>(ordered & 0x80000000U ? ordered & 0x7fffffffU : ~ordered);
    return true;
}

} // namespace photara_tensor::cuda

#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
namespace photara_tensor::tensor_ops {
void launch_sort_1d(
    float* values,
    int64_t* indices,
    size_t count,
    bool descending,
    cudaStream_t stream) {
    auto queue = thrust::cuda::par.on(stream);
    thrust::sequence(queue, indices, indices + count, int64_t{});
    if (descending)
        thrust::stable_sort_by_key(
            queue, values, values + count, indices, thrust::greater<float>());
    else
        thrust::stable_sort_by_key(queue, values, values + count, indices);
}
} // namespace photara_tensor::tensor_ops
