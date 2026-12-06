#include "dispatch.hpp"

namespace photara_tensor::vulkan {
using namespace detail;

void apply_oversize_penalty(
    Tensor& log_scales,
    const Tensor& radii,
    float inverse_resolution,
    float screen_limit,
    float penalty,
    float scales_lr) {
    const std::size_t count = log_scales.numel() / 3;
    if (!count)
        return;
    if (!is_vulkan_tensor(log_scales) || !is_vulkan_tensor(radii) ||
        log_scales.dtype() != DataType::Float32 || radii.dtype() != DataType::Int32 ||
        radii.numel() != count || !log_scales.is_contiguous() || !radii.is_contiguous())
        throw std::invalid_argument(
            "Vulkan screen-size constraint requires matching scales and radii");
    struct Push {
        std::uint32_t count;
        float inverse_resolution, screen_limit, penalty, scales_lr;
        std::uint32_t scale_offset, radius_offset;
    } push{
        u32(count),
        inverse_resolution,
        screen_limit,
        penalty,
        scales_lr,
        u32(log_scales.storage_offset()),
        u32(radii.storage_offset())};
    static_assert(sizeof(Push) == 28);
    std::array<BufferBinding, 2> bindings{bind(log_scales), bind(radii)};
    Context::get().dispatch(
        ShaderId::OversizePenalty, bindings, &push, sizeof(push), groups_for(count));
}

void apply_shape_regularizers(
    const Tensor& log_scales,
    const Tensor& quaternions,
    Tensor& scale_gradients,
    Tensor& quaternion_gradients,
    const float erank_weight,
    const float erank_s3_weight,
    const float quat_weight,
    const float axis_ratio_weight,
    const float max_axis_ratio) {
    const std::size_t count = log_scales.numel() / 3;
    if (count == 0)
        return;
    const auto valid = [](const Tensor& tensor, std::size_t size) {
        return is_vulkan_tensor(tensor) && tensor.dtype() == DataType::Float32 &&
               tensor.is_contiguous() && tensor.numel() == size;
    };
    if (!valid(log_scales, count * 3) || !valid(quaternions, count * 4) ||
        !valid(scale_gradients, count * 3) || !valid(quaternion_gradients, count * 4))
        throw std::invalid_argument(
            "Vulkan shape regularizers require matching contiguous Float32 tensors");
    struct Push {
        std::uint32_t count;
        float erank_weight, erank_s3_weight, quat_weight;
        float axis_ratio_weight, max_axis_ratio;
        std::uint32_t scale_offset, quat_offset, scale_grad_offset, quat_grad_offset;
    } push{
        u32(count),
        erank_weight,
        erank_s3_weight,
        quat_weight,
        axis_ratio_weight,
        max_axis_ratio,
        u32(log_scales.storage_offset()),
        u32(quaternions.storage_offset()),
        u32(scale_gradients.storage_offset()),
        u32(quaternion_gradients.storage_offset())};
    static_assert(sizeof(Push) == 40);
    std::array<BufferBinding, 4> bindings{
        bind(log_scales), bind(quaternions), bind(scale_gradients), bind(quaternion_gradients)};
    Context::get().dispatch(
        ShaderId::ShapeRegularizers, bindings, &push, sizeof(push), groups_for(count));
}

void adam_step(
    Tensor& parameter,
    const Tensor& gradient,
    Tensor& first,
    Tensor& second,
    const AdamStepOptions& options) {
    const auto valid = [&](const Tensor& tensor) {
        return is_vulkan_tensor(tensor) && tensor.dtype() == DataType::Float32 &&
               tensor.is_contiguous() && tensor.numel() == parameter.numel();
    };
    if (!parameter.is_valid() || !valid(parameter) || !valid(gradient) || !valid(first) ||
        !valid(second))
        throw std::invalid_argument(
            "Vulkan Adam requires equal-size contiguous Float32 Vulkan tensors");
    if (parameter.numel() == 0)
        return;
    if (!(options.correction1 > 0.0F) || !(options.correction2 > 0.0F) ||
        options.clamp_min > options.clamp_max)
        throw std::invalid_argument("Vulkan Adam received invalid correction or clamp bounds");
    if (options.active_row_stride != 0 &&
        (options.group_stride == 0 || options.active_row_stride > options.group_stride))
        throw std::invalid_argument("Vulkan Adam received invalid active row stride");
    struct Push {
        std::uint32_t count, parameter_offset, gradient_offset, first_offset, second_offset;
        float learning_rate, secondary_learning_rate;
        std::uint32_t group_stride, active_row_stride;
        float beta1, beta2, correction1, correction2, epsilon, clamp_min, clamp_max;
        float grouped_rest_regularization;
    } push{
        u32(parameter.numel()),
        u32(byte_offset(parameter)),
        u32(byte_offset(gradient)),
        u32(byte_offset(first)),
        u32(byte_offset(second)),
        options.learning_rate,
        options.secondary_learning_rate,
        options.group_stride,
        options.active_row_stride,
        options.beta1,
        options.beta2,
        options.correction1,
        options.correction2,
        options.epsilon,
        options.clamp_min,
        options.clamp_max,
        options.grouped_rest_regularization};
    static_assert(sizeof(Push) == 68);
    std::array<BufferBinding, 4> bindings{
        bind(parameter), bind(gradient), bind(first), bind(second)};
    Context::get().dispatch(
        ShaderId::AdamF32, bindings, &push, sizeof(push), groups_for(parameter.numel()));
}

void sh_adam_quant_step(
    Tensor& parameter,
    const Tensor& gradient,
    Tensor& first,
    Tensor& packed,
    Tensor& bounds,
    const AdamStepOptions& options) {
    const auto valid = [](const Tensor& tensor, DataType dtype, std::size_t count) {
        return is_vulkan_tensor(tensor) && tensor.dtype() == dtype && tensor.is_contiguous() &&
               tensor.numel() == count;
    };
    const std::size_t count = parameter.numel();
    const std::uint32_t stride = options.group_stride;
    const std::uint32_t active = options.active_row_stride;
    if (stride == 0 || stride > 64 || active == 0 || active > stride || count % stride != 0)
        throw std::invalid_argument("Vulkan quantized SH Adam received invalid row strides");
    const std::size_t rows = count / stride;
    if (!valid(parameter, DataType::Float32, count) || !valid(gradient, DataType::Float32, count) ||
        !valid(first, DataType::Float16, count) || !valid(packed, DataType::UInt8, count) ||
        !valid(bounds, DataType::Float32, rows * 4))
        throw std::invalid_argument(
            "Vulkan quantized SH Adam storage does not match the parameter");
    if (count == 0)
        return;
    struct Push {
        std::uint32_t rows, stride, active;
        std::uint32_t parameter_offset, gradient_offset, first_offset, packed_offset, bounds_offset;
        float dc_lr, rest_lr, beta1, beta2, correction1, correction2, epsilon, regularization;
        std::uint32_t groups_x;
    } push{
        u32(rows),
        stride,
        active,
        u32(byte_offset(parameter)),
        u32(byte_offset(gradient)),
        u32(byte_offset(first)),
        u32(byte_offset(packed)),
        u32(byte_offset(bounds)),
        options.learning_rate,
        options.secondary_learning_rate,
        options.beta1,
        options.beta2,
        options.correction1,
        options.correction2,
        options.epsilon,
        options.grouped_rest_regularization,
        u32(std::min<std::size_t>(rows, 65535))};
    static_assert(sizeof(Push) == 68);
    std::array<BufferBinding, 5> bindings{
        bind(parameter), bind(gradient), bind(first), bind(packed), bind(bounds)};
    Context::get().dispatch(
        ShaderId::ShAdamQuant, bindings, &push, sizeof(push), push.groups_x,
        ceil_div(u32(rows), push.groups_x));
}

static void unpack_training_channels(
    const Tensor& packed,
    Tensor& rgb,
    Tensor* gray,
    Tensor* mask,
    bool normals) {
    const std::size_t pixels = packed.numel();
    if (pixels == 0) {
        return;
    }
    struct Push {
        std::uint32_t pixels;
        std::uint32_t flags;
        std::uint32_t packed_offset;
        std::uint32_t rgb_offset;
        std::uint32_t gray_offset;
        std::uint32_t mask_offset;
    } push{};
    static_assert(sizeof(push) == 24);
    push.pixels = u32(pixels);
    // The optional planes stay bound to the dummy buffer when the caller does
    // not ask for them; the flag keeps the kernel from writing there.
    if (gray != nullptr)
        push.flags |= 1U;
    if (mask != nullptr)
        push.flags |= 2U;
    if (normals)
        push.flags |= 4U;
    push.packed_offset = u32(byte_offset(packed));
    push.rgb_offset = u32(byte_offset(rgb));
    if (gray != nullptr)
        push.gray_offset = u32(byte_offset(*gray));
    if (mask != nullptr)
        push.mask_offset = u32(byte_offset(*mask));
    std::array<BufferBinding, 4> bindings{
        bind(packed),
        bind(rgb),
        gray != nullptr ? bind(*gray) : dummy_binding(),
        mask != nullptr ? bind(*mask) : dummy_binding(),
    };
    Context::get().dispatch(
        ShaderId::UnpackRgba, bindings, &push, sizeof(push), groups_for(pixels));
}

void unpack_training_pixels(const Tensor& packed, Tensor& rgb, Tensor* gray, Tensor* mask) {
    unpack_training_channels(packed, rgb, gray, mask, false);
}

void unpack_training_normals(const Tensor& packed, Tensor& normals) {
    if (packed.device() != Device::Vulkan || normals.device() != Device::Vulkan ||
        packed.dtype() != DataType::Int32 || normals.dtype() != DataType::Float32 ||
        !packed.is_contiguous() || !normals.is_contiguous() ||
        normals.numel() != 3 * packed.numel())
        throw std::invalid_argument("Invalid Vulkan packed normal image");
    unpack_training_channels(packed, normals, nullptr, nullptr, true);
}

void prune_masks(
    const Tensor& means,
    const Tensor& log_scales,
    const Tensor& quaternions,
    const Tensor& opacity_logits,
    const Tensor& sh,
    Tensor& keep,
    Tensor& hard,
    Tensor& opacities,
    const float minimum_opacity,
    const float maximum_bounds,
    const float center_x,
    const float center_y,
    const float center_z) {
    const std::size_t count = static_cast<std::size_t>(means.shape()[0]);
    if (count == 0)
        return;
    const auto prepared_rows = [count](const Tensor& tensor) {
        if (tensor.device() != Device::Vulkan || tensor.dtype() != DataType::Float32 ||
            !tensor.is_contiguous() || tensor.storage_offset() != 0 || tensor.shape()[0] != count)
            throw std::runtime_error("Vulkan prune expects contiguous float32 rows sharing dim0");
        return tensor;
    };
    const auto row_means = prepared_rows(means);
    const auto row_scales = prepared_rows(log_scales);
    const auto row_rotations = prepared_rows(quaternions);
    const auto row_logits = prepared_rows(opacity_logits);
    const auto row_sh = prepared_rows(sh);
    for (const Tensor* mask : {&keep, &hard}) {
        if (mask->dtype() != DataType::Bool || !mask->is_contiguous() || mask->numel() != count)
            throw std::runtime_error("Vulkan prune expects Bool [N] masks");
    }
    if (opacities.dtype() != DataType::Float32 || !opacities.is_contiguous() ||
        opacities.numel() != count)
        throw std::runtime_error("Vulkan prune expects a Float32 [N] output");

    struct Push {
        std::uint32_t count, mean_stride, scale_stride, rotation_stride;
        std::uint32_t opacity_stride, sh_stride;
        float minimum_opacity, maximum_bounds;
        float center_x, center_y, center_z;
    } push{};
    static_assert(sizeof(push) == 44);
    push.count = u32(count);
    push.mean_stride = u32(row_means.numel() / count);
    push.scale_stride = u32(row_scales.numel() / count);
    push.rotation_stride = u32(row_rotations.numel() / count);
    push.opacity_stride = u32(row_logits.numel() / count);
    push.sh_stride = u32(row_sh.numel() / count);
    push.minimum_opacity = minimum_opacity;
    push.maximum_bounds = maximum_bounds;
    push.center_x = center_x;
    push.center_y = center_y;
    push.center_z = center_z;
    std::array<BufferBinding, 8> bindings{bind(row_means),  bind(row_scales), bind(row_rotations),
                                          bind(row_logits), bind(row_sh),     bind(keep),
                                          bind(hard),       bind(opacities)};
    Context::get().dispatch(ShaderId::Prune, bindings, &push, sizeof(push), groups_for(count));
}

void panorama_sizes(
    const Tensor& means,
    const Tensor& log_scales,
    const Tensor& quaternions,
    Tensor& sizes,
    const float camera_x,
    const float camera_y,
    const float camera_z,
    const float angular_normalization,
    const float scale_modifier) {
    const std::size_t count = means.shape()[0];
    if (means.device() != Device::Vulkan || log_scales.device() != Device::Vulkan ||
        quaternions.device() != Device::Vulkan || sizes.device() != Device::Vulkan ||
        means.dtype() != DataType::Float32 || log_scales.dtype() != DataType::Float32 ||
        quaternions.dtype() != DataType::Float32 || sizes.dtype() != DataType::Float32 ||
        !means.is_contiguous() || !log_scales.is_contiguous() || !quaternions.is_contiguous() ||
        !sizes.is_contiguous() || means.storage_offset() != 0 || log_scales.storage_offset() != 0 ||
        quaternions.storage_offset() != 0 || sizes.storage_offset() != 0 ||
        means.shape().rank() != 2 || means.shape()[1] != 3 || log_scales.shape().rank() != 2 ||
        log_scales.shape()[0] != count || log_scales.shape()[1] != 3 ||
        quaternions.shape().rank() != 2 || quaternions.shape()[0] != count ||
        quaternions.shape()[1] != 4 || sizes.numel() != count)
        throw std::invalid_argument(
            "Vulkan panorama sizes require contiguous float32 [N,3], [N,3], [N,4], [N] tensors");
    if (count == 0)
        return;
    struct Push {
        std::uint32_t count;
        float camera_x, camera_y, camera_z;
        float angular_normalization, scale_modifier;
    } push{u32(count), camera_x, camera_y, camera_z, angular_normalization, scale_modifier};
    static_assert(sizeof(push) == 24);
    std::array<BufferBinding, 4> bindings{
        bind(means), bind(log_scales), bind(quaternions), bind(sizes)};
    Context::get().dispatch(
        ShaderId::PanoramaSizes, bindings, &push, sizeof(push), groups_for(count));
}

} // namespace photara_tensor::vulkan
