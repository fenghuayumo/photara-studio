#include "training_loss_backends.hpp"
#include "cuda_backend.hpp"
#include "cuda_common.hpp"
#include "splat/drender/camera.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace photara::splat::detail {
namespace {

__global__ void loss_kernel(
    const float* color,
    const float* alpha,
    const float* depth,
    const float* normal,
    const float* target_color,
    const float* target_depth,
    const float* target_normal,
    const float* mask,
    float* grad_color,
    float* grad_alpha,
    float* grad_depth,
    float* grad_normal,
    float* terms,
    const std::size_t pixels,
    const float photo_weight,
    const float depth_weight,
    const float normal_weight,
    const bool mask_enabled,
    const int alpha_mode,
    const float match_alpha_weight,
    const float l1_weight,
    const float geometry_epsilon,
    const bool ai_prior) {
    const std::size_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixels)
        return;
    // Initialize all optional channels in their owning kernel, avoiding four
    // full-image memset submissions before this pass.
    grad_alpha[pixel] = 0.F;
    // The depth/normal channels are skipped entirely when the caller renders
    // color only; their buffers are then not even allocated.
    if (grad_depth != nullptr)
        grad_depth[pixel] = 0.F;
    if (grad_normal != nullptr) {
        grad_normal[pixel] = 0.F;
        grad_normal[pixels + pixel] = 0.F;
        grad_normal[2 * pixels + pixel] = 0.F;
    }
    const float valid = mask_enabled ? mask[pixel] : 1.F;
    const float inverse_pixels = 1.F / static_cast<float>(pixels);
    float rgb_loss = 0.F;
    for (int channel = 0; channel < 3; ++channel) {
        const std::size_t offset = static_cast<std::size_t>(channel) * pixels + pixel;
        const float difference = color[offset] - target_color[offset];
        rgb_loss += fabsf(difference);
        grad_color[offset] = photo_weight * l1_weight * valid * inverse_pixels / 3.F *
                             ((difference > 0.F) - (difference < 0.F));
    }
    // The fused SSIM path owns the RGB scalar and passes zero here. Even
    // atomicAdd(0) serializes the entire image on that accumulator.
    if (terms && photo_weight != 0.F)
        atomicAdd(terms + 0, photo_weight * l1_weight * valid * rgb_loss * inverse_pixels / 3.F);

    const bool has_depth = depth_weight > 0.F && target_depth[pixel] > 0.F && depth[pixel] > 0.F;
    const float geometry_mask = ai_prior ? valid : 1.F;
    if (has_depth && valid > 0.F) {
        const float scale = fmaxf(target_depth[pixel], 1e-4F);
        const float difference = (depth[pixel] - target_depth[pixel]) / scale;
        const float robust = sqrtf(difference * difference + geometry_epsilon * geometry_epsilon);
        if (grad_depth != nullptr)
            grad_depth[pixel] =
                geometry_mask * depth_weight * inverse_pixels * difference / (robust * scale);
        if (terms)
            atomicAdd(terms + 1, geometry_mask * depth_weight * robust * inverse_pixels);
    }

    float tx = 0.F;
    float ty = 0.F;
    float tz = 0.F;
    float target_length2 = 0.F;
    if (normal_weight > 0.F) {
        tx = target_normal[pixel];
        ty = target_normal[pixels + pixel];
        tz = target_normal[2 * pixels + pixel];
        target_length2 = tx * tx + ty * ty + tz * tz;
    }
    if (target_length2 > 0.25F && valid > 0.F) {
        const float inverse_target_length = rsqrtf(target_length2);
        const float nx = normal[pixel];
        const float ny = normal[pixels + pixel];
        const float nz = normal[2 * pixels + pixel];
        const float dot = nx * tx * inverse_target_length + ny * ty * inverse_target_length +
                          nz * tz * inverse_target_length;
        if (terms)
            atomicAdd(terms + 2, geometry_mask * normal_weight * (1.F - dot) * inverse_pixels);
        if (grad_normal != nullptr) {
            grad_normal[pixel] =
                -geometry_mask * normal_weight * tx * inverse_target_length * inverse_pixels;
            grad_normal[pixels + pixel] =
                -geometry_mask * normal_weight * ty * inverse_target_length * inverse_pixels;
            grad_normal[2 * pixels + pixel] =
                -geometry_mask * normal_weight * tz * inverse_target_length * inverse_pixels;
        }
    }

    // Masked mode deliberately leaves alpha unsupervised: a zero-mask pixel is
    // an unavailable observation (for example a moving person), not evidence
    // that the static scene behind it is empty. Transparent mode is the
    // explicit opt-in where the mask really is an output-alpha target.
    if (mask_enabled && alpha_mode == 1 && match_alpha_weight > 0.F) {
        // Transparent mode: full-image BCE(alpha, mask).
        constexpr float clamp_epsilon = 1e-7F;
        const float raw_prediction = alpha[pixel];
        const float prediction = fminf(fmaxf(raw_prediction, clamp_epsilon), 1.F - clamp_epsilon);
        // Clamping before BCE has zero derivative outside its interval.
        // Continuing to differentiate the clamped value produces
        // enormous gradients at saturated pixels and destabilizes opacity,
        // refine-weight accumulation, and pruning.
        const bool inside_clamp =
            raw_prediction > clamp_epsilon && raw_prediction < 1.F - clamp_epsilon;
        const float background = 1.F - valid;
        grad_alpha[pixel] = inside_clamp
                                ? match_alpha_weight * inverse_pixels *
                                      (background * prediction - valid * (1.F - prediction)) /
                                      (prediction * (1.F - prediction))
                                : 0.F;
        if (terms)
            atomicAdd(
                terms + 3, -match_alpha_weight * inverse_pixels *
                               (valid * logf(prediction) + background * logf(1.F - prediction)));
    }
}

__device__ float3 subtract3(const float3 a, const float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float3 cross3(const float3 a, const float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ float dot3(const float3 a, const float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float3 scale3(const float3 value, const float scale) {
    return make_float3(value.x * scale, value.y * scale, value.z * scale);
}

// Match the rasterizer's depth contract: panorama range; fisheye camera Z.
__device__ float3 geometry_depth_ray(unsigned x, unsigned y, const Camera& camera) {
    if (camera.model == CameraModel::pinhole)
        return make_float3((float(x)-camera.cx)/camera.fx, (float(y)-camera.cy)/camera.fy, 1.F);
    splat_drender::CameraIntrinsics k;
    k.fx=camera.fx; k.fy=camera.fy; k.cx=camera.cx; k.cy=camera.cy;
    k.mode=static_cast<splat_drender::CameraMode>(camera.model);
    k.k1=camera.k1; k.k2=camera.k2; k.k3=camera.k3; k.k4=camera.k4;
    const auto r=splat_drender::pixel_unit_ray(float(x), float(y), k);
    if (camera.model == CameraModel::equirectangular) return r;
    return r.z > 1e-6F ? make_float3(r.x/r.z,r.y/r.z,1.F) : make_float3(0.F,0.F,0.F);
}

__global__ void depth_normal_consistency_kernel(
    const float* depth,
    const float* normal,
    float* grad_depth,
    float* grad_normal,
    float* terms,
    const std::uint32_t width,
    const std::uint32_t height,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const float weight) {
    const std::size_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (pixel >= pixels)
        return;
    const std::uint32_t x = static_cast<std::uint32_t>(pixel % width);
    const std::uint32_t y = static_cast<std::uint32_t>(pixel / width);
    if (x == 0 || y == 0 || x + 1 >= width || y + 1 >= height)
        return;

    const std::size_t top = pixel - width;
    const std::size_t bottom = pixel + width;
    const std::size_t left = pixel - 1;
    const std::size_t right = pixel + 1;
    if (!(depth[pixel] > 0.F && depth[top] > 0.F && depth[bottom] > 0.F && depth[left] > 0.F &&
          depth[right] > 0.F))
        return;

    const auto point = [&](const std::uint32_t px, const std::uint32_t py, const float d) {
        return make_float3(
            (static_cast<float>(px) - cx) / fx * d, (static_cast<float>(py) - cy) / fy * d, d);
    };
    const float3 point_top = point(x, y - 1, depth[top]);
    const float3 point_bottom = point(x, y + 1, depth[bottom]);
    const float3 point_left = point(x - 1, y, depth[left]);
    const float3 point_right = point(x + 1, y, depth[right]);
    const float3 dy = subtract3(point_bottom, point_top);
    const float3 dx = subtract3(point_right, point_left);
    const float3 cross = cross3(dy, dx);
    const float length_squared = dot3(cross, cross);
    if (!(length_squared > 1e-20F) || !isfinite(length_squared))
        return;
    const float inverse_length = rsqrtf(length_squared);
    const float3 depth_normal = scale3(cross, inverse_length);
    const float3 raster_normal =
        make_float3(normal[pixel], normal[pixels + pixel], normal[2 * pixels + pixel]);
    const float normalization = weight / static_cast<float>(pixels);
    const float loss = normalization * (1.F - dot3(raster_normal, depth_normal));
    if (terms)
        atomicAdd(terms + 2, loss);

    atomicAdd(grad_normal + pixel, -normalization * depth_normal.x);
    atomicAdd(grad_normal + pixels + pixel, -normalization * depth_normal.y);
    atomicAdd(grad_normal + 2 * pixels + pixel, -normalization * depth_normal.z);

    // Backpropagate through normalize(cross(dy, dx)), matching PyTorch's
    // autograd path in gggs_depth_to_normal.
    const float3 grad_unit = scale3(raster_normal, -normalization);
    const float projection = dot3(depth_normal, grad_unit);
    const float3 grad_cross =
        scale3(subtract3(grad_unit, scale3(depth_normal, projection)), inverse_length);
    const float3 grad_dy = cross3(dx, grad_cross);
    const float3 grad_dx = cross3(grad_cross, dy);
    const auto ray = [&](const std::uint32_t px, const std::uint32_t py) {
        return make_float3(
            (static_cast<float>(px) - cx) / fx, (static_cast<float>(py) - cy) / fy, 1.F);
    };
    atomicAdd(grad_depth + bottom, dot3(grad_dy, ray(x, y + 1)));
    atomicAdd(grad_depth + top, -dot3(grad_dy, ray(x, y - 1)));
    atomicAdd(grad_depth + right, dot3(grad_dx, ray(x + 1, y)));
    atomicAdd(grad_depth + left, -dot3(grad_dx, ray(x - 1, y)));
}

__global__ void normal_field_consistency_kernel(
    const float* depth,
    const float* oriented_normal,
    float* grad_depth,
    float* grad_oriented_normal,
    float* terms,
    const Camera camera,
    const float weight) {
    const std::size_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    if (pixel >= pixels)
        return;
    const std::uint32_t x = static_cast<std::uint32_t>(pixel % camera.width);
    const std::uint32_t y = static_cast<std::uint32_t>(pixel / camera.width);
    if (x == 0 || y == 0 || x + 1 >= camera.width || y + 1 >= camera.height)
        return;

    const std::size_t top = pixel - camera.width;
    const std::size_t bottom = pixel + camera.width;
    const std::size_t left = pixel - 1;
    const std::size_t right = pixel + 1;
    if (!(depth[pixel] > 0.F && depth[top] > 0.F && depth[bottom] > 0.F && depth[left] > 0.F &&
          depth[right] > 0.F))
        return;
    const auto point = [&](const std::uint32_t px, const std::uint32_t py, const float d) {
        return make_float3(
            (static_cast<float>(px) - camera.cx) / camera.fx * d,
            (static_cast<float>(py) - camera.cy) / camera.fy * d, d);
    };
    const float3 dy = subtract3(point(x, y + 1, depth[bottom]), point(x, y - 1, depth[top]));
    const float3 dx = subtract3(point(x + 1, y, depth[right]), point(x - 1, y, depth[left]));
    const float3 cross = cross3(dy, dx);
    const float length_squared = dot3(cross, cross);
    if (!(length_squared > 1e-20F) || !isfinite(length_squared))
        return;
    const float inverse_length = rsqrtf(length_squared);
    const float3 depth_normal = scale3(cross, inverse_length);

    const float3 normal_world = make_float3(
        oriented_normal[pixel], oriented_normal[pixels + pixel],
        oriented_normal[2 * pixels + pixel]);
    // Camera.world_to_camera is column-major. Apply the conventional R to
    // compare the learned world-space field against the camera-space depth
    // normal, exactly matching GaussianWrapping's world conversion.
    const float3 normal_camera = make_float3(
        camera.world_to_camera[0] * normal_world.x + camera.world_to_camera[4] * normal_world.y +
            camera.world_to_camera[8] * normal_world.z,
        camera.world_to_camera[1] * normal_world.x + camera.world_to_camera[5] * normal_world.y +
            camera.world_to_camera[9] * normal_world.z,
        camera.world_to_camera[2] * normal_world.x + camera.world_to_camera[6] * normal_world.y +
            camera.world_to_camera[10] * normal_world.z);
    const float normalization = weight / static_cast<float>(pixels);
    if (terms)
        atomicAdd(terms + 2, normalization * (1.F - dot3(normal_camera, depth_normal)));

    const float3 grad_camera = scale3(depth_normal, -normalization);
    const float3 grad_world = make_float3(
        camera.world_to_camera[0] * grad_camera.x + camera.world_to_camera[1] * grad_camera.y +
            camera.world_to_camera[2] * grad_camera.z,
        camera.world_to_camera[4] * grad_camera.x + camera.world_to_camera[5] * grad_camera.y +
            camera.world_to_camera[6] * grad_camera.z,
        camera.world_to_camera[8] * grad_camera.x + camera.world_to_camera[9] * grad_camera.y +
            camera.world_to_camera[10] * grad_camera.z);
    atomicAdd(grad_oriented_normal + pixel, grad_world.x);
    atomicAdd(grad_oriented_normal + pixels + pixel, grad_world.y);
    atomicAdd(grad_oriented_normal + 2 * pixels + pixel, grad_world.z);

    const float3 grad_unit = scale3(normal_camera, -normalization);
    const float projection = dot3(depth_normal, grad_unit);
    const float3 grad_cross =
        scale3(subtract3(grad_unit, scale3(depth_normal, projection)), inverse_length);
    const float3 grad_dy = cross3(dx, grad_cross);
    const float3 grad_dx = cross3(grad_cross, dy);
    const auto ray = [&](const std::uint32_t px, const std::uint32_t py) {
        return make_float3(
            (static_cast<float>(px) - camera.cx) / camera.fx,
            (static_cast<float>(py) - camera.cy) / camera.fy, 1.F);
    };
    atomicAdd(grad_depth + bottom, dot3(grad_dy, ray(x, y + 1)));
    atomicAdd(grad_depth + top, -dot3(grad_dy, ray(x, y - 1)));
    atomicAdd(grad_depth + right, dot3(grad_dx, ray(x + 1, y)));
    atomicAdd(grad_depth + left, -dot3(grad_dx, ray(x - 1, y)));
}

template<bool world_field>
__global__ void native_geometry_consistency_kernel(
    const float* depth,
    const float* oriented_normal,
    float* grad_depth,
    float* grad_oriented_normal,
    float* terms,
    const Camera camera,
    const float weight) {
    const std::size_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    if (pixel >= pixels)
        return;
    const std::uint32_t x = static_cast<std::uint32_t>(pixel % camera.width);
    const std::uint32_t y = static_cast<std::uint32_t>(pixel / camera.width);
    const bool wrap = camera.model == CameraModel::equirectangular;
    if ((!wrap && (x == 0 || x + 1 >= camera.width)) || y == 0 || y + 1 >= camera.height)
        return;

    const std::size_t top = pixel - camera.width;
    const std::size_t bottom = pixel + camera.width;
    const unsigned lx = x == 0 ? camera.width - 1 : x - 1;
    const unsigned rx = x + 1 == camera.width ? 0 : x + 1;
    const std::size_t left = y * camera.width + lx;
    const std::size_t right = y * camera.width + rx;
    if (!(depth[pixel] > 0.F && depth[top] > 0.F && depth[bottom] > 0.F && depth[left] > 0.F &&
          depth[right] > 0.F))
        return;
    const float3 rt = geometry_depth_ray(x,y-1,camera);
    const float3 rb = geometry_depth_ray(x,y+1,camera);
    const float3 rl = geometry_depth_ray(lx,y,camera);
    const float3 rr = geometry_depth_ray(rx,y,camera);
    if (!wrap && (geometry_depth_ray(x,y,camera).z == 0.F ||
                  rt.z == 0.F || rb.z == 0.F || rl.z == 0.F || rr.z == 0.F)) return;
    const float3 dy = subtract3(scale3(rb,depth[bottom]),scale3(rt,depth[top]));
    const float3 dx = subtract3(scale3(rr,depth[right]),scale3(rl,depth[left]));
    const float3 cross = cross3(dy, dx);
    const float length_squared = dot3(cross, cross);
    if (!(length_squared > 1e-20F) || !isfinite(length_squared))
        return;
    const float inverse_length = rsqrtf(length_squared);
    const float3 depth_normal = scale3(cross, inverse_length);

    const float3 normal_world = make_float3(
        oriented_normal[pixel], oriented_normal[pixels + pixel],
        oriented_normal[2 * pixels + pixel]);
    // Camera.world_to_camera is column-major. Apply the conventional R to
    // compare the learned world-space field against the camera-space depth
    // normal, exactly matching GaussianWrapping's world conversion.
    const float3 normal_camera = world_field ? make_float3(
        camera.world_to_camera[0] * normal_world.x + camera.world_to_camera[4] * normal_world.y +
            camera.world_to_camera[8] * normal_world.z,
        camera.world_to_camera[1] * normal_world.x + camera.world_to_camera[5] * normal_world.y +
            camera.world_to_camera[9] * normal_world.z,
        camera.world_to_camera[2] * normal_world.x + camera.world_to_camera[6] * normal_world.y +
            camera.world_to_camera[10] * normal_world.z) : normal_world;
    const float normalization = weight / static_cast<float>(pixels);
    if (terms)
        atomicAdd(terms + 2, normalization * (1.F - dot3(normal_camera, depth_normal)));

    const float3 grad_camera = scale3(depth_normal, -normalization);
    const float3 grad_world = world_field ? make_float3(
        camera.world_to_camera[0] * grad_camera.x + camera.world_to_camera[1] * grad_camera.y +
            camera.world_to_camera[2] * grad_camera.z,
        camera.world_to_camera[4] * grad_camera.x + camera.world_to_camera[5] * grad_camera.y +
            camera.world_to_camera[6] * grad_camera.z,
        camera.world_to_camera[8] * grad_camera.x + camera.world_to_camera[9] * grad_camera.y +
            camera.world_to_camera[10] * grad_camera.z) : grad_camera;
    atomicAdd(grad_oriented_normal + pixel, grad_world.x);
    atomicAdd(grad_oriented_normal + pixels + pixel, grad_world.y);
    atomicAdd(grad_oriented_normal + 2 * pixels + pixel, grad_world.z);

    const float3 grad_unit = scale3(normal_camera, -normalization);
    const float projection = dot3(depth_normal, grad_unit);
    const float3 grad_cross =
        scale3(subtract3(grad_unit, scale3(depth_normal, projection)), inverse_length);
    const float3 grad_dy = cross3(dx, grad_cross);
    const float3 grad_dx = cross3(grad_cross, dy);
    atomicAdd(grad_depth + bottom, dot3(grad_dy, rb));
    atomicAdd(grad_depth + top, -dot3(grad_dy, rt));
    atomicAdd(grad_depth + right, dot3(grad_dx, rr));
    atomicAdd(grad_depth + left, -dot3(grad_dx, rl));
}

} // namespace

LossGradients cuda_backend::compute_training_loss(
    const RenderResult& rendered,
    const TrainingView& target,
    const TrainingOptions& options,
    const bool collect_scalar_terms,
    const bool depth_normal_active,
    const bool need_geometry_gradients,
    const bool ai_prior_active) {

    const std::size_t pixels = static_cast<std::size_t>(target.camera.width) * target.camera.height;
    // Depth and normal gradients exist only when the render carried those
    // channels; otherwise they were two full-image allocations plus a
    // full-image zeroing store per step for nothing.
    const std::size_t height = target.camera.height;
    const std::size_t width = target.camera.width;
    const float prior_depth_weight = ai_prior_active ? options.lambda_d : 0.F;
    const float prior_normal_weight = ai_prior_active ? options.lambda_n : 0.F;
    if ((prior_depth_weight > 0.F && target.depth.numel() != pixels) ||
        (prior_normal_weight > 0.F && target.normal.numel() != 3 * pixels))
        throw std::invalid_argument("Missing or mismatched CUDA AI prior maps");
    LossGradients result;
    result.color = photara_tensor::Tensor::empty({3, height, width}, photara_tensor::Device::CUDA);
    result.alpha = photara_tensor::Tensor::empty({height, width}, photara_tensor::Device::CUDA);
    if (need_geometry_gradients) {
        result.depth = photara_tensor::Tensor::empty({height, width}, photara_tensor::Device::CUDA);
        result.normal = photara_tensor::Tensor::empty({3, height, width}, photara_tensor::Device::CUDA);
    }
    photara_tensor::Tensor terms;
    if (collect_scalar_terms)
        terms = photara_tensor::Tensor::zeros({4}, photara_tensor::Device::CUDA);
    const bool mask_enabled = target.has_mask && (options.use_mask || target.mask_is_validity);
    const bool use_fused_photometric = target.camera.width > 10 && target.camera.height > 10;
    const float ssim_weight = std::clamp(options.ssim_weight, 0.F, 1.F);
    // The weights are already zero whenever the geometry path is inactive, so
    // this only expresses the same state to the kernel.
    const float depth_weight = prior_depth_weight > 0.F ? prior_depth_weight
                               : options.use_mvs_depth  ? options.depth_weight
                                                        : 0.F;
    const float normal_weight = prior_normal_weight > 0.F ? prior_normal_weight
                                : options.use_mvs_normals ? options.normal_weight
                                                          : 0.F;
    loss_kernel<<<(pixels + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
        rendered.color.ptr<float>(), rendered.alpha.ptr<float>(),
        rendered.median_depth.ptr<float>(), rendered.normal.ptr<float>(), target.rgb.ptr<float>(),
        target.depth.ptr<float>(), target.normal.ptr<float>(), target.mask.ptr<float>(),
        result.color.ptr<float>(), result.alpha.ptr<float>(), result.depth.ptr<float>(),
        result.normal.ptr<float>(), collect_scalar_terms ? terms.ptr<float>() : nullptr, pixels,
        use_fused_photometric ? 0.F : options.photometric_weight, depth_weight, normal_weight,
        mask_enabled,
        target.mask_is_validity                   ? -1
        : options.alpha_mode == AlphaMode::masked ? 0
                                                  : 1,
        options.match_alpha_weight, 1.F, options.geometry_epsilon,
        prior_depth_weight > 0.F || prior_normal_weight > 0.F);
    check_cuda(cudaGetLastError(), "compute GGGS training loss");
    if (use_fused_photometric)
        cuda_backend::fused_l1_ssim_loss(
            rendered.color, target.rgb, target.mask, mask_enabled, ssim_weight,
            options.photometric_weight, result.color,
            collect_scalar_terms ? terms.ptr<float>() : nullptr, target.camera.width,
            target.camera.height);
    if (depth_normal_active && result.depth.is_valid() && result.normal.is_valid() &&
        options.depth_normal_weight > 0.F) {
        if (target.camera.model == CameraModel::pinhole) {
        depth_normal_consistency_kernel<<<(pixels + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
            rendered.median_depth.ptr<float>(), rendered.normal.ptr<float>(),
            result.depth.ptr<float>(), result.normal.ptr<float>(),
            collect_scalar_terms ? terms.ptr<float>() : nullptr, target.camera.width,
            target.camera.height, target.camera.fx, target.camera.fy, target.camera.cx,
            target.camera.cy, options.depth_normal_weight);
        } else {
        native_geometry_consistency_kernel<false><<<(pixels + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
            rendered.median_depth.ptr<float>(), rendered.normal.ptr<float>(),
            result.depth.ptr<float>(), result.normal.ptr<float>(),
            collect_scalar_terms ? terms.ptr<float>() : nullptr, target.camera,
            options.depth_normal_weight);
        }
        check_cuda(cudaGetLastError(), "compute GGGS depth-normal consistency");
    }
    if (collect_scalar_terms) {
        std::array<float, 4> host{};
        check_cuda(
            cudaMemcpy(host.data(), terms.ptr<float>(), sizeof(host), cudaMemcpyDeviceToHost),
            "download GGGS loss");
        result.rgb = host[0];
        result.alpha_value = host[3];
        result.depth_value = host[1];
        result.normal_value = host[2];
        result.total = host[0] + host[1] + host[2] + host[3];
    }
    return result;
}

LossGradients cuda_backend::compute_normal_field_loss(
    const RenderResult& rendered,
    const Camera& camera,
    const float weight,
    const bool collect_scalar_terms) {
    LossGradients result{
        photara_tensor::Tensor::zeros_like(rendered.color),
        photara_tensor::Tensor::zeros_like(rendered.alpha),
        photara_tensor::Tensor::zeros_like(rendered.median_depth),
        photara_tensor::Tensor::zeros_like(rendered.normal)};
    const std::size_t pixels = static_cast<std::size_t>(camera.width) * camera.height;
    photara_tensor::Tensor terms;
    if (collect_scalar_terms)
        terms = photara_tensor::Tensor::zeros({4}, photara_tensor::Device::CUDA);
    if (pixels != 0 && weight > 0.F) {
        if (camera.model == CameraModel::pinhole) {
        normal_field_consistency_kernel<<<(pixels + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
            rendered.median_depth.ptr<float>(), rendered.color.ptr<float>(),
            result.depth.ptr<float>(), result.color.ptr<float>(),
            collect_scalar_terms ? terms.ptr<float>() : nullptr, camera, weight);
        } else {
        native_geometry_consistency_kernel<true><<<(pixels + k_cuda_threads - 1) / k_cuda_threads, k_cuda_threads>>>(
            rendered.median_depth.ptr<float>(), rendered.color.ptr<float>(),
            result.depth.ptr<float>(), result.color.ptr<float>(),
            collect_scalar_terms ? terms.ptr<float>() : nullptr, camera, weight);
        }
        check_cuda(cudaGetLastError(), "compute GGGS normal-field loss");
    }
    if (collect_scalar_terms) {
        std::array<float, 4> host{};
        check_cuda(
            cudaMemcpy(host.data(), terms.ptr<float>(), sizeof(host), cudaMemcpyDeviceToHost),
            "download GGGS normal-field loss");
        result.normal_value = host[2];
        result.total = host[2];
    }
    return result;
}

} // namespace photara::splat::detail
