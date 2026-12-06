#include "photara_tensor/vulkan/runtime/runtime.hpp"
#include "splat/drender/vulkan_api.h"

#include <exception>
#include <iostream>

int main() try {
    const auto& tensor = photara_tensor::vulkan::runtime::Context::get();
    std::cout << "Tensor device: " << tensor.info().name << '\n';
    {
        splat_drender::vulkan::Context rasterizer;
        std::cout << "Rasterizer device: " << rasterizer.device_info().name << '\n';
    }
    photara_tensor::vulkan::runtime::Context::shutdown();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
