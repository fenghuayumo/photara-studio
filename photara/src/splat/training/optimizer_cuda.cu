#include "optimizer_backends.hpp"
#include "cuda_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace photara::splat::detail {
namespace {

__device__ __forceinline__ void adam_element(
    float* parameter,
    const float* gradient,
    float* first,
    float* second,
    const std::size_t index,
    const float learning_rate,
    const float secondary_learning_rate,
    const std::size_t group_stride,
    const float beta1,
    const float beta2,
    const float correction1,
    const float correction2,
    const float epsilon,
    const float clamp_min,
    const float clamp_max) {
    const float previous = parameter[index];
    const float grad = gradient[index];
    // A single degenerate projected Gaussian can occasionally produce a
    // non-finite gradient in the imported rasterizer.  Do not allow it to
    // poison the parameter and both Adam moments permanently.
    if (!isfinite(previous) || !isfinite(grad)) {
        first[index] = 0.F;
        second[index] = 0.F;
        parameter[index] = isfinite(previous) ? fminf(fmaxf(previous, clamp_min), clamp_max)
                                              : fminf(fmaxf(0.F, clamp_min), clamp_max);
        return;
    }
    const float m = beta1 * first[index] + (1.F - beta1) * grad;
    const float v = beta2 * second[index] + (1.F - beta2) * grad * grad;
    if (!isfinite(m) || !isfinite(v)) {
        first[index] = 0.F;
        second[index] = 0.F;
        parameter[index] = fminf(fmaxf(previous, clamp_min), clamp_max);
        return;
    }
    first[index] = m;
    second[index] = v;
    const float lr =
        group_stride != 0 && index % group_stride >= 3 ? secondary_learning_rate : learning_rate;
    const float candidate = previous - lr * (m / correction1) / (sqrtf(v / correction2) + epsilon);
    const float updated = isfinite(candidate) ? candidate : previous;
    parameter[index] = fminf(fmaxf(updated, clamp_min), clamp_max);
}

__global__ void adam_kernel(
    float* parameter,
    const float* gradient,
    float* first,
    float* second,
    const std::size_t count,
    const float learning_rate,
    const float secondary_learning_rate,
    const std::size_t group_stride,
    const float beta1,
    const float beta2,
    const float correction1,
    const float correction2,
    const float epsilon,
    const float clamp_min,
    const float clamp_max) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    adam_element(
        parameter, gradient, first, second, index, learning_rate, secondary_learning_rate,
        group_stride, beta1, beta2, correction1, correction2, epsilon, clamp_min, clamp_max);
}

struct AdamGroup {
    float* parameter;
    const float* gradient;
    float* first;
    float* second;
    float learning_rate;
    float clamp_min;
    float clamp_max;
};

// One owner per Gaussian updates all structure parameters.
__global__ void adam_structure_kernel(
    AdamGroup means,
    AdamGroup scales,
    AdamGroup rotations,
    AdamGroup opacity,
    std::size_t count,
    float beta1,
    float beta2,
    float correction1,
    float correction2,
    float epsilon) {
    const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto update = [&](AdamGroup g, std::size_t index) {
        adam_element(
            g.parameter, g.gradient, g.first, g.second, index, g.learning_rate, 0.F, 0, beta1,
            beta2, correction1, correction2, epsilon, g.clamp_min, g.clamp_max);
    };
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        update(means, row * 3 + c);
        update(scales, row * 3 + c);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        update(rotations, row * 4 + c);
    update(opacity, row);
}

struct AdamRows {
    float* values[12];
    std::size_t stride[12];
    std::size_t rows[12];
};

__global__ void zero_adam_rows_kernel(
    const int* indices,
    std::size_t count,
    std::size_t max_stride,
    AdamRows states) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * max_stride)
        return;
    const int row = indices[index / max_stride];
    const std::size_t column = index % max_stride;
#pragma unroll
    for (int i = 0; i < 12; ++i)
        if (row >= 0 && std::size_t(row) < states.rows[i] && column < states.stride[i])
            states.values[i][std::size_t(row) * states.stride[i] + column] = 0.F;
}

__global__ void adam_reduced_second_kernel(
    float* parameter,
    const float* gradient,
    float* first,
    float* second,
    const std::size_t row_count,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float learning_rate,
    const float secondary_learning_rate,
    const float beta1,
    const float beta2,
    const float correction1,
    const float correction2,
    const float epsilon) {
    const std::size_t row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= row_count)
        return;
    const unsigned lane = threadIdx.x & 31;
    const std::size_t row_begin = row * full_row_stride;

    // Reproduce the original two 32-lane sums (including their association)
    // within one warp. Eight independent rows share a CTA; no CTA barriers.
    float square0 = 0.F, square1 = 0.F;
    for (std::size_t column = lane; column < active_row_stride; column += 64) {
        const float value = gradient[row_begin + column];
        if (isfinite(value))
            square0 += value * value;
    }
    for (std::size_t column = lane + 32; column < active_row_stride; column += 64) {
        const float value = gradient[row_begin + column];
        if (isfinite(value))
            square1 += value * value;
    }
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        square0 += __shfl_down_sync(0xffffffffU, square0, offset);
        square1 += __shfl_down_sync(0xffffffffU, square1, offset);
    }
    float denominator = 1.F;
    int row_valid = 0;
    if (lane == 0) {
        const float square_sum = square0 + square1;
        const float grad_square_mean = square_sum / static_cast<float>(active_row_stride);
        const float v = beta2 * second[row] + (1.F - beta2) * grad_square_mean;
        row_valid = isfinite(v);
        if (row_valid) {
            second[row] = v;
            denominator = sqrtf(v / correction2) + epsilon;
            row_valid = isfinite(denominator) && denominator > 0.F;
        }
        if (!row_valid) {
            second[row] = 0.F;
            denominator = 1.F;
        }
    }
    denominator = __shfl_sync(0xffffffffU, denominator, 0);
    row_valid = __shfl_sync(0xffffffffU, row_valid, 0);

    for (std::size_t column = lane; column < active_row_stride; column += 32) {
        const std::size_t index = row_begin + column;
        const float previous = parameter[index];
        const float grad = gradient[index];
        if (!row_valid) {
            first[index] = 0.F;
            continue;
        }
        if (!isfinite(previous) || !isfinite(grad)) {
            first[index] = 0.F;
            parameter[index] = isfinite(previous) ? previous : 0.F;
            continue;
        }
        const float m = beta1 * first[index] + (1.F - beta1) * grad;
        if (!isfinite(m)) {
            first[index] = 0.F;
            continue;
        }
        first[index] = m;
        const float lr = column >= 3 ? secondary_learning_rate : learning_rate;
        const float candidate = previous - lr * (m / correction1) / denominator;
        parameter[index] = isfinite(candidate) ? candidate : previous;
    }
}

__global__ void adam_active_prefix_kernel(
    float* parameter,
    const float* gradient,
    float* first,
    float* second,
    const std::size_t active_count,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float learning_rate,
    const float secondary_learning_rate,
    const float beta1,
    const float beta2,
    const float correction1,
    const float correction2,
    const float epsilon) {
    const std::size_t active_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (active_index >= active_count)
        return;
    const std::size_t column = active_index % active_row_stride;
    const std::size_t index = active_index / active_row_stride * full_row_stride + column;
    const float previous = parameter[index];
    const float grad = gradient[index];
    if (!isfinite(previous) || !isfinite(grad)) {
        first[index] = 0.F;
        second[index] = 0.F;
        parameter[index] = isfinite(previous) ? previous : 0.F;
        return;
    }
    const float m = beta1 * first[index] + (1.F - beta1) * grad;
    const float v = beta2 * second[index] + (1.F - beta2) * grad * grad;
    if (!isfinite(m) || !isfinite(v)) {
        first[index] = 0.F;
        second[index] = 0.F;
        return;
    }
    first[index] = m;
    second[index] = v;
    const float lr = column >= 3 ? secondary_learning_rate : learning_rate;
    const float candidate = previous - lr * (m / correction1) / (sqrtf(v / correction2) + epsilon);
    parameter[index] = isfinite(candidate) ? candidate : previous;
}

} // namespace

void cuda_backend::adam_step_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t group_stride,
    const float secondary_learning_rate,
    const float clamp_min,
    const float clamp_max) {
    const std::size_t count = parameter.numel();
    if (count == 0)
        return;
    const float correction1 = 1.F - std::pow(options.beta1, static_cast<float>(step));
    const float correction2 = 1.F - std::pow(options.beta2, static_cast<float>(step));
    adam_kernel<<<(count + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
        parameter.ptr<float>(), gradient.ptr<float>(), state.first.ptr<float>(),
        state.second.ptr<float>(), count, learning_rate, secondary_learning_rate, group_stride,
        options.beta1, options.beta2, correction1, correction2, options.adam_epsilon, clamp_min,
        clamp_max);
    check_cuda(cudaGetLastError(), "GGGS Adam update");
}

void cuda_backend::zero_adam_rows(
    const photara_tensor::Tensor& indices,
    const std::array<AdamState*, 6>& states) {
    if (indices.numel() == 0)
        return;

    AdamRows rows{};
    std::size_t max_stride = 0;
    for (int i = 0; i < 6; ++i) {
        if (!states[i])
            continue;
        photara_tensor::Tensor* tensors[] = {&states[i]->first, &states[i]->second};
        for (int m = 0; m < 2; ++m) {
            auto& t = *tensors[m];
            if (!t.is_valid() || t.numel() == 0)
                continue;
            const int slot = 2 * i + m;
            rows.values[slot] = t.ptr<float>();
            rows.rows[slot] = t.shape()[0];
            rows.stride[slot] = t.numel() / t.shape()[0];
            max_stride = std::max(max_stride, rows.stride[slot]);
        }
    }
    if (max_stride == 0)
        return;
    zero_adam_rows_kernel<<<
        (indices.numel() * max_stride + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
        indices.ptr<int>(), indices.numel(), max_stride, rows);
    check_cuda(cudaGetLastError(), "clear split parent Adam moments");
}

void cuda_backend::adam_step_structure_cuda(
    GaussianModel& model,
    const ModelGradients& gradient,
    AdamState& means,
    AdamState& scales,
    AdamState& rotations,
    AdamState& opacity,
    float means_lr,
    unsigned step,
    const TrainingOptions& options,
    float minimum_log_scale,
    float maximum_log_scale) {
    if (model.size() == 0)
        return;
    const auto group = [](photara_tensor::Tensor& p, const photara_tensor::Tensor& g, AdamState& state,
                          float lr, float low, float high) {
        return AdamGroup{p.ptr<float>(),
                         g.ptr<float>(),
                         state.first.ptr<float>(),
                         state.second.ptr<float>(),
                         lr,
                         low,
                         high};
    };
    const float inf = std::numeric_limits<float>::infinity();
    const float correction1 = 1.F - std::pow(options.beta1, static_cast<float>(step));
    const float correction2 = 1.F - std::pow(options.beta2, static_cast<float>(step));
    adam_structure_kernel<<<(model.size() + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
        group(model.means, gradient.means, means, means_lr, -inf, inf),
        group(
            model.log_scales, gradient.log_scales, scales, options.scales_lr, minimum_log_scale,
            maximum_log_scale),
        group(
            model.quaternions, gradient.quaternions, rotations, options.quaternions_lr, -inf, inf),
        group(
            model.opacity_logits, gradient.opacity_logits, opacity, options.opacities_lr, -12.F,
            12.F),
        model.size(), options.beta1, options.beta2, correction1, correction2, options.adam_epsilon);
    check_cuda(cudaGetLastError(), "GGGS fused structure Adam update");
}

void cuda_backend::adam_step_reduced_second_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t row_stride,
    const float secondary_learning_rate) {
    const std::size_t count = parameter.numel();
    if (count == 0)
        return;
    if (row_stride < 3 || count % row_stride != 0)
        throw std::invalid_argument("invalid reduced-second Adam row stride");
    const std::size_t row_count = count / row_stride;
    if (state.first.numel() != count || state.second.numel() != row_count)
        throw std::invalid_argument("reduced-second Adam state has an incompatible shape");
    const float correction1 = 1.F - std::pow(options.beta1, static_cast<float>(step));
    const float correction2 = 1.F - std::pow(options.beta2, static_cast<float>(step));
    adam_reduced_second_kernel<<<(row_count + 7) / 8, 256>>>(
        parameter.ptr<float>(), gradient.ptr<float>(), state.first.ptr<float>(),
        state.second.ptr<float>(), row_count, row_stride, row_stride, learning_rate,
        secondary_learning_rate, options.beta1, options.beta2, correction1, correction2,
        options.adam_epsilon);
    check_cuda(cudaGetLastError(), "GGGS reduced-second Adam update");
}

void cuda_backend::adam_step_active_prefix_cuda(
    photara_tensor::Tensor& parameter,
    const photara_tensor::Tensor& gradient,
    AdamState& state,
    const float learning_rate,
    const unsigned step,
    const TrainingOptions& options,
    const std::size_t full_row_stride,
    const std::size_t active_row_stride,
    const float secondary_learning_rate) {
    const std::size_t count = parameter.numel();
    if (count == 0)
        return;
    if (full_row_stride == 0 || active_row_stride < 3 || active_row_stride > full_row_stride ||
        count % full_row_stride != 0)
        throw std::invalid_argument("invalid active-prefix Adam row strides");
    const std::size_t active_count = count / full_row_stride * active_row_stride;
    const std::size_t row_count = count / full_row_stride;
    const float correction1 = 1.F - std::pow(options.beta1, static_cast<float>(step));
    const float correction2 = 1.F - std::pow(options.beta2, static_cast<float>(step));
    if (state.second.numel() == row_count) {
        if (state.first.numel() != count)
            throw std::invalid_argument("active-prefix reduced-second Adam state has an "
                                        "incompatible shape");
        adam_reduced_second_kernel<<<(row_count + 7) / 8, 256>>>(
            parameter.ptr<float>(), gradient.ptr<float>(), state.first.ptr<float>(),
            state.second.ptr<float>(), row_count, full_row_stride, active_row_stride, learning_rate,
            secondary_learning_rate, options.beta1, options.beta2, correction1, correction2,
            options.adam_epsilon);
        check_cuda(cudaGetLastError(), "GGGS active-prefix reduced-second Adam update");
        return;
    }
    if (state.first.numel() != count || state.second.numel() != count)
        throw std::invalid_argument("active-prefix Adam state has an incompatible shape");
    adam_active_prefix_kernel<<<(active_count + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
        parameter.ptr<float>(), gradient.ptr<float>(), state.first.ptr<float>(),
        state.second.ptr<float>(), active_count, full_row_stride, active_row_stride, learning_rate,
        secondary_learning_rate, options.beta1, options.beta2, correction1, correction2,
        options.adam_epsilon);
    check_cuda(cudaGetLastError(), "GGGS active-prefix Adam update");
}

} // namespace photara::splat::detail
