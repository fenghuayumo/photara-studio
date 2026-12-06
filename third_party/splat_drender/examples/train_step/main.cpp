#include <photara_tensor/tensor.hpp>
#include <splat_drender/vulkan_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using photara_tensor::Device;
    using photara_tensor::Tensor;
    namespace splat = splat_drender::vulkan;

    constexpr std::array<float, 16> world_to_camera{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    constexpr std::array<float, 3> center{0, 0, 0};
    const splat::SplatCamera camera{
        .width = 32, .height = 32, .fx = 40, .fy = 40, .cx = 16, .cy = 16,
        .world_to_camera = world_to_camera, .center = center,
    };
    constexpr std::array<float, 3> means{0, 0, 3};
    constexpr std::array<float, 3> colors{0.8F, 0.3F, 0.1F};
    constexpr std::array<float, 3> scales{0.25F, 0.25F, 0.25F};
    constexpr std::array<float, 4> rotations{1, 0, 0, 0};
    std::array<float, 1> opacity{0.35F};
    const splat::SplatGaussians model{
        .means = means, .colors = colors, .opacities = opacity,
        .scales = scales, .rotations = rotations,
    };

    splat::Context context;
    splat::SplatRasterizer rasterizer(context);
    splat::SplatSettings settings;
    settings.need_depth = false;
    const auto target_frame = rasterizer.forward(model, camera, settings);
    const photara_tensor::TensorShape image_shape{3, camera.height, camera.width};
    const auto target = Tensor::from_vector(target_frame.color, image_shape, Device::CPU);

    opacity[0] = 0.65F;
    settings.pixel_snapshots = true;
    const auto prediction = rasterizer.forward(model, camera, settings);
    const auto residual = Tensor::from_vector(prediction.color, image_shape, Device::CPU) - target;
    const float before = residual.square().mean().item();
    const auto color_gradient = (residual * (2.F / static_cast<float>(residual.numel()))).to_vector();
    const std::vector<float> alpha_gradient(prediction.alpha.size(), 0.F);
    const auto gradients = rasterizer.backward(color_gradient, alpha_gradient);
    if (gradients.opacities.size() != opacity.size() || !std::isfinite(gradients.opacities[0]))
        throw std::runtime_error("Invalid opacity gradient");

    opacity[0] = std::clamp(opacity[0] - 4.F * gradients.opacities[0], 0.01F, 0.99F);
    rasterizer.update_means_and_opacities(means, opacity);
    settings.pixel_snapshots = false;
    const auto updated = rasterizer.render(camera, settings);
    const auto updated_image = Tensor::from_vector(updated.color, image_shape, Device::CPU);
    const float after = (updated_image - target).square().mean().item();
    std::cout << "RGB MSE: " << before << " -> " << after << '\n';
    if (!(after < before))
        throw std::runtime_error("Opacity update did not reduce the loss");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
