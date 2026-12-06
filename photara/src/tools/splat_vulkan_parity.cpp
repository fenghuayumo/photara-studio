#include "io/image.hpp"
#include "mvs/densify.hpp"
#include "splat/dataset.hpp"
#include "splat/formats.hpp"
#include "splat/rasterizer.hpp"
#include "splat/trainer.hpp"
#include "../splat/training/optimizer.hpp"
#include "../splat/training/sh_adam_quant.hpp"
#include "../splat/training/photometric_loss.hpp"
#include "../splat/training/ops.hpp"
#include "../splat/render/geometry_vulkan.hpp"
#include "../splat/dataset/training_data_loader.hpp"
#include "../splat/training/densification/densification.hpp"
#include "sfm/asfm.hpp"

#include "splat/drender/vulkan_api.h"
#include "photara_tensor/vulkan/backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Manual verification tool (not a ctest entry): renders a trained model with
// the CUDA forward rasterizer used by training (splat_drender through
// photara::splat::Rasterizer) and with the Vulkan forward rasterizer the editor
// previews through (splat_drender::vulkan::SplatRasterizer), then reports every
// forward channel and writes the images side by side.
//
// Usage:
//   photara_splat_vulkan_parity MODEL IMAGES OUTPUT_DIR [STRIDE] [SFM]
//
// MODEL is a trained splat PLY. IMAGES is the image directory the cameras
// index. SFM selects the camera source: a working SfM cache (*.bin, what the
// trainer reads) or a COLMAP/OpenMVS dataset directory; when it is omitted the
// COLMAP dataset next to IMAGES is used.

namespace {

void require(bool condition, const std::string& message);

struct Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> pixels;  // RGB8
};

template <typename T>
double relative_l2(const std::vector<T>& got, const std::vector<T>& reference) {
    if (got.size() != reference.size()) return std::numeric_limits<double>::infinity();
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double delta = static_cast<double>(got[i]) - static_cast<double>(reference[i]);
        numerator += delta * delta;
        denominator += static_cast<double>(reference[i]) * static_cast<double>(reference[i]);
    }
    if (!(denominator > 1e-30)) return std::sqrt(numerator);
    return std::sqrt(numerator / denominator);
}

double relative_l2_slice(
    const std::vector<float>& packed, const std::size_t offset,
    const std::vector<float>& reference) {
    if (offset + reference.size() > packed.size())
        return std::numeric_limits<double>::infinity();
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double delta = static_cast<double>(packed[offset + i]) - reference[i];
        numerator += delta * delta;
        denominator += static_cast<double>(reference[i]) * reference[i];
    }
    return denominator > 1e-30 ? std::sqrt(numerator / denominator)
                               : std::sqrt(numerator);
}

void print_gradient_detail(const char* name, const std::vector<float>& packed,
                           const std::size_t offset,
                           const std::vector<float>& reference) {
    double error2 = 0.0, reference2 = 0.0;
    float max_abs = 0.0f;
    std::size_t worst = 0, over_1e3 = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const float error = packed[offset + i] - reference[i];
        const float absolute = std::abs(error);
        error2 += double(error) * error;
        reference2 += double(reference[i]) * reference[i];
        if (absolute > max_abs) { max_abs = absolute; worst = i; }
        if (absolute > 1.0e-3f) ++over_1e3;
    }
    std::cout << "gradient detail " << name << " l2=" << std::sqrt(error2)
              << " ref_l2=" << std::sqrt(reference2)
              << " max_abs=" << max_abs << " worst_index=" << worst
              << " vk=" << packed[offset + worst]
              << " cuda=" << reference[worst]
              << " abs_over_1e-3=" << over_1e3 << '/' << reference.size() << '\n';
}

Image to_image(const std::vector<float>& planar, const std::uint32_t width, const std::uint32_t height) {
    Image image;
    image.width = width;
    image.height = height;
    const auto area = static_cast<std::size_t>(width) * height;
    image.pixels.resize(area * 3U);
    for (std::size_t pixel = 0; pixel < area; ++pixel) {
        for (std::size_t channel = 0; channel < 3U; ++channel) {
            const float value = std::clamp(planar[channel * area + pixel], 0.0F, 1.0F);
            image.pixels[pixel * 3U + channel] = static_cast<std::uint8_t>(std::lround(255.0F * value));
        }
    }
    return image;
}

Image difference_image(const Image& left, const Image& right, const int gain) {
    Image image;
    image.width = left.width;
    image.height = left.height;
    image.pixels.resize(left.pixels.size());
    for (std::size_t i = 0; i < left.pixels.size(); ++i) {
        const int delta = std::abs(int(left.pixels[i]) - int(right.pixels[i])) * gain;
        image.pixels[i] = static_cast<std::uint8_t>(std::min(delta, 255));
    }
    return image;
}

double psnr_8bit(const Image& left, const Image& right) {
    double squared = 0.0;
    for (std::size_t i = 0; i < left.pixels.size(); ++i) {
        const double delta = double(left.pixels[i]) - double(right.pixels[i]);
        squared += delta * delta;
    }
    const double count = static_cast<double>(left.pixels.size());
    const double mse = squared / count;
    if (mse <= 0.0) return std::numeric_limits<double>::infinity();
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

double mean_absolute_8bit(const Image& left, const Image& right) {
    double total = 0.0;
    for (std::size_t i = 0; i < left.pixels.size(); ++i)
        total += std::abs(int(left.pixels[i]) - int(right.pixels[i]));
    return total / static_cast<double>(left.pixels.size());
}

template <typename T>
double max_absolute_difference(const std::vector<T>& got, const std::vector<T>& reference, std::size_t* above = nullptr,
                               const double threshold = 0.0) {
    double worst = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < got.size() && i < reference.size(); ++i) {
        const double delta = std::abs(static_cast<double>(got[i]) - static_cast<double>(reference[i]));
        worst = std::max(worst, delta);
        if (above != nullptr && delta > threshold) ++count;
    }
    if (above != nullptr) *above = count;
    return worst;
}

void require(const bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// The flat model dump the trainer writes for the editor (`--splat-packed-model`
// / the GUI handoff): header, then means, log scales, quaternions, opacity
// logits, SH, optional normals and 3D filter. Reading it here exercises the
// exact bytes the editor maps after training.
photara::splat::GaussianModel load_packed_model(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open packed model: " + path.string());
    input.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(input.tellg());
    input.seekg(0);
    std::vector<std::byte> data(bytes);
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));

    constexpr std::uint32_t k_magic = 0x4D475350U;  // "PSGM"
    constexpr std::size_t k_header = 88;
    if (bytes < k_header) throw std::runtime_error("packed model is truncated");
    std::uint32_t magic = 0, version = 0, sh_bases = 1, sh_degree = 0, flags = 0;
    std::uint64_t count = 0;
    std::array<std::uint64_t, 7> offsets{};
    std::memcpy(&magic, data.data() + 0, 4);
    std::memcpy(&version, data.data() + 4, 4);
    std::memcpy(&count, data.data() + 8, 8);
    std::memcpy(&sh_bases, data.data() + 16, 4);
    std::memcpy(&sh_degree, data.data() + 20, 4);
    std::memcpy(&flags, data.data() + 24, 4);
    std::memcpy(offsets.data(), data.data() + 32, 7 * 8);
    require(magic == k_magic && version == 1 && count != 0,
            "packed model has an unexpected header");
    require(offsets[0] == k_header, "packed model does not start with the attribute block");

    const auto read = [&](const std::size_t index, const std::size_t elements) {
        require(offsets[index] + elements * sizeof(float) <= bytes, "packed model array is out of range");
        std::vector<float> values(elements);
        std::memcpy(values.data(), data.data() + offsets[index], elements * sizeof(float));
        return values;
    };
    const std::size_t bases = std::max(1U, sh_bases);
    const auto means = read(0, count * 3U);
    const auto log_scales = read(1, count * 3U);
    const auto quaternions = read(2, count * 4U);
    const auto opacity = read(3, count);
    const auto sh = read(4, count * bases * 3U);

    photara::splat::GaussianModel model;
    model.means = photara_tensor::Tensor::from_vector(means, {count, 3U}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(log_scales, {count, 3U}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(quaternions, {count, 4U}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(opacity, {count, 1U}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(sh, {count, bases, 3U}, photara_tensor::Device::CUDA);
    model.sh_degree = sh_degree;
    std::cout << "packed model: gaussians=" << count << " sh_bases=" << bases << " sh_degree=" << sh_degree
              << " flags=" << flags << '\n';
    return model;
}

// Working SfM cache (*.bin, what the trainer reads) or an external dataset
// directory. Cameras must come from the reconstruction the model was trained
// against, otherwise the view is meaningless.
std::vector<photara::mvs::MvsView> load_views(
    const std::filesystem::path& images, const std::filesystem::path& sfm) {
    std::vector<photara::mvs::MvsView> views;
    if (!sfm.empty() && sfm.extension() == ".bin") {
        photara::sfm::AsfmOptions asfm;
        asfm.path_base = images;
        const auto sfm_scene = photara::sfm::load_asfm(sfm, asfm);
        photara::mvs::DensifyOptions densify;
        views = photara::mvs::build_mvs_scene(sfm_scene, densify).views;
    } else {
        photara::splat::DatasetLoadRequest request;
        request.source = sfm.empty() ? images.parent_path() : sfm;
        request.image_directory = images;
        views = photara::splat::load_splat_dataset(request).scene.views;
    }
    return views;
}

double median_ms(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples.empty() ? 0.0 : samples[samples.size() / 2];
}

// Raw channel dumps for offline analysis, enabled with SPLAT_PARITY_DUMP=<dir>.
// Little-endian, channel-major (matching SplatForwardOutput): one flat array
// per channel and backend, so a Python reader only needs shape and dtype.
void dump_channel(const std::filesystem::path& directory, const std::string& name,
                  const void* data, const std::size_t elements, const std::size_t element_bytes) {
    std::ofstream out(directory / (name + ".bin"), std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + (directory / (name + ".bin")).string());
    out.write(static_cast<const char*>(data),
              static_cast<std::streamsize>(elements * element_bytes));
}

template <typename T>
void dump_channel(const std::filesystem::path& directory, const std::string& name,
                  const std::vector<T>& values) {
    dump_channel(directory, name, values.data(), values.size(), sizeof(T));
}

// Runs `body` `warmup` times untimed and `iterations` times timed, and returns
// the median wall time in milliseconds.
template <typename Body>
double time_ms(Body&& body, const int warmup, const int iterations) {
    for (int i = 0; i < warmup; ++i) body();
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto finish = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(finish - start).count());
    }
    return median_ms(samples);
}

splat_drender::vulkan::SplatCamera to_vulkan_camera(const photara::splat::Camera& camera) {
    splat_drender::vulkan::SplatCamera vulkan_camera;
    vulkan_camera.width = camera.width;
    vulkan_camera.height = camera.height;
    vulkan_camera.fx = camera.fx;
    vulkan_camera.fy = camera.fy;
    vulkan_camera.cx = camera.cx;
    vulkan_camera.cy = camera.cy;
    vulkan_camera.k1 = camera.k1;
    vulkan_camera.k2 = camera.k2;
    vulkan_camera.k3 = camera.k3;
    vulkan_camera.k4 = camera.k4;
    vulkan_camera.mode = static_cast<std::uint32_t>(camera.model);
    vulkan_camera.world_to_camera =
        std::span<const float>(camera.world_to_camera.data(), camera.world_to_camera.size());
    vulkan_camera.center = std::span<const float>(camera.position.data(), camera.position.size());
    return vulkan_camera;
}

// Editor-style orbit camera (same math as the editor's make_preview_camera and
// orbit_intrinsics), aimed at the model's subject.
photara::splat::Camera make_orbit_camera(
    const std::vector<float>& means, const float distance, const float yaw_degrees,
    const float pitch_degrees, const float fov_degrees, const std::uint32_t width,
    const std::uint32_t height) {
    constexpr float k_pi = 3.14159265358979323846F;
    const std::size_t count = means.size() / 3U;
    std::vector<float> xs(count), ys(count), zs(count);
    for (std::size_t i = 0; i < count; ++i) {
        xs[i] = means[i * 3U];
        ys[i] = means[i * 3U + 1U];
        zs[i] = means[i * 3U + 2U];
    }
    const auto median = [](std::vector<float>& values) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    const float cx_world = median(xs), cy_world = median(ys), cz_world = median(zs);
    std::vector<float> radii(count);
    for (std::size_t i = 0; i < count; ++i)
        radii[i] = std::sqrt((xs[i] - cx_world) * (xs[i] - cx_world) + (ys[i] - cy_world) * (ys[i] - cy_world) +
                             (zs[i] - cz_world) * (zs[i] - cz_world));
    const float target[3] = {cx_world, cy_world, cz_world};

    const float yaw = yaw_degrees * k_pi / 180.0F;
    const float pitch = std::clamp(pitch_degrees * k_pi / 180.0F, -1.53F, 1.53F);
    const float offset[3] = {
        std::cos(pitch) * std::sin(yaw), -std::sin(pitch), std::cos(pitch) * std::cos(yaw)};
    const float eye[3] = {
        target[0] + offset[0] * distance, target[1] + offset[1] * distance,
        target[2] + offset[2] * distance};
    float forward[3] = {target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]};
    const auto normalize = [](float* v) {
        const float length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (length > 0.0F) { v[0] /= length; v[1] /= length; v[2] /= length; }
    };
    normalize(forward);
    float right[3] = {
        forward[1] * 0.0F - forward[2] * 1.0F, forward[2] * 0.0F - forward[0] * 0.0F,
        forward[0] * 1.0F - forward[1] * 0.0F};
    normalize(right);
    const float up[3] = {
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0]};
    // OpenCV basis: X right, Y down, Z forward.
    const float x[3] = {right[0], right[1], right[2]};
    const float y[3] = {-up[0], -up[1], -up[2]};
    const float z[3] = {forward[0], forward[1], forward[2]};
    const float tx = -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]);
    const float ty = -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]);
    const float tz = -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]);

    photara::splat::Camera camera;
    camera.world_to_camera = {x[0], y[0], z[0], 0.0F, x[1], y[1], z[1], 0.0F,
                              x[2], y[2], z[2], 0.0F, tx,   ty,   tz,   1.0F};
    camera.position = {eye[0], eye[1], eye[2]};
    camera.width = width;
    camera.height = height;
    const float half = std::clamp(fov_degrees, 10.0F, 170.0F) * 0.5F * k_pi / 180.0F;
    camera.fx = camera.fy = static_cast<float>(height) * 0.5F / std::max(1e-4F, std::tan(half));
    camera.cx = 0.5F * static_cast<float>(width);
    camera.cy = 0.5F * static_cast<float>(height);
    camera.model = photara::CameraModel::pinhole;
    return camera;
}

// Times the forward pass of both rasterizers on one trained model. The CUDA
// model stays resident on the device, exactly like training; the Vulkan model
// is uploaded once, exactly like the editor.
int run_benchmark(int argc, char** argv) {
    require(argc >= 6,
            "Usage: photara_splat_vulkan_parity --bench MODEL IMAGES OUTPUT SFM [WIDTH] [HEIGHT] [ITERS] [GAUSSIANS]");
    const std::filesystem::path model_path(argv[2]);
    const std::filesystem::path images(argv[3]);
    const std::filesystem::path output(argv[4]);
    const std::filesystem::path sfm(argv[5]);
    const std::uint32_t width = argc >= 7 ? static_cast<std::uint32_t>(std::stoul(argv[6])) : 1000U;
    const std::uint32_t height = argc >= 8 ? static_cast<std::uint32_t>(std::stoul(argv[7])) : 1000U;
    const int iterations = argc >= 9 ? std::stoi(argv[8]) : 20;
    const std::size_t limit = argc >= 10 ? std::stoull(argv[9]) : 0;
    std::filesystem::create_directories(output);

    const auto views = load_views(images, sfm);
    const std::size_t view_index = argc >= 11 ? std::stoull(argv[10]) : 0;
    require(view_index < views.size(), "benchmark view out of range");
    require(!views.empty(), "no registered views were found");
    auto model = photara::splat::load_gaussians(model_path);

    photara::splat::TrainingOptions options;
    options.use_mask = false;
    options.use_source_resolution = true;
    options.ignore_undistortion_border = true;
    options.progressive_resolution = false;
    const auto view = photara::splat::make_training_view(views[view_index], options);
    photara::splat::Camera camera = view.camera;
    camera.width = width;
    camera.height = height;
    const float scale_x = static_cast<float>(width) / static_cast<float>(view.camera.width);
    const float scale_y = static_cast<float>(height) / static_cast<float>(view.camera.height);
    camera.fx = view.camera.fx * scale_x;
    camera.fy = view.camera.fy * scale_y;
    camera.cx = view.camera.cx * scale_x;
    camera.cy = view.camera.cy * scale_y;

    if (argc >= 12 && std::string(argv[11]) == "pinhole") {
        camera.model = photara::CameraModel::pinhole;
        camera.fx = camera.fy = float(height)*.5F/std::tan(35.F*3.14159265359F/180.F);
        camera.cx = float(width)*.5F; camera.cy = float(height)*.5F;
        camera.k1 = camera.k2 = camera.k3 = camera.k4 = 0.F;
    }

    // Activated attributes for the Vulkan rasterizer (see the parity path).
    std::size_t count = model.size();
    std::vector<float> means = model.means.to_vector();
    std::vector<float> sh = model.sh.to_vector();
    std::vector<float> log_scales = model.log_scales.to_vector();
    std::vector<float> raw_quaternions = model.quaternions.to_vector();
    std::vector<float> opacity_logits = model.opacity_logits.to_vector();
    std::vector<float> filter_3d =
        model.filter_3d.is_valid() ? model.filter_3d.to_vector() : std::vector<float>{};
    if (limit != 0 && limit < count) {
        // Truncating the model keeps both rasterizers on identical input and
        // shows how the frame time scales with the Gaussian count.
        const std::size_t bases = sh.size() / (count * 3U);
        count = limit;
        means.resize(count * 3U);
        sh.resize(count * bases * 3U);
        log_scales.resize(count * 3U);
        raw_quaternions.resize(count * 4U);
        opacity_logits.resize(count);
        if (!filter_3d.empty()) filter_3d.resize(count);
    }
    // Both sides run off the same host data, so the comparison cannot drift on
    // activation or layout.
    const std::size_t bases = sh.size() / (count * 3U);
    model.means = photara_tensor::Tensor::from_vector(means, {count, 3U}, photara_tensor::Device::CUDA);
    model.log_scales = photara_tensor::Tensor::from_vector(log_scales, {count, 3U}, photara_tensor::Device::CUDA);
    model.quaternions = photara_tensor::Tensor::from_vector(raw_quaternions, {count, 4U}, photara_tensor::Device::CUDA);
    model.opacity_logits = photara_tensor::Tensor::from_vector(opacity_logits, {count, 1U}, photara_tensor::Device::CUDA);
    model.sh = photara_tensor::Tensor::from_vector(sh, {count, bases, 3U}, photara_tensor::Device::CUDA);
    model.filter_3d = filter_3d.empty()
        ? photara_tensor::Tensor{}
        : photara_tensor::Tensor::from_vector(filter_3d, {count, 1U}, photara_tensor::Device::CUDA);
    model.normal_features = {};
    std::vector<float> scales(count * 3U);
    std::vector<float> quaternions(count * 4U);
    std::vector<float> opacities(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float filter_squared = filter_3d.empty() ? 0.0F : filter_3d[i] * filter_3d[i];
        float determinant_ratio = 1.0F;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
            const float raw = std::exp(log_scales[i * 3U + axis]);
            const float filtered = std::sqrt(raw * raw + filter_squared);
            scales[i * 3U + axis] = filtered;
            determinant_ratio *= raw / filtered;
        }
        const float w = raw_quaternions[i * 4U + 0U];
        const float x = raw_quaternions[i * 4U + 1U];
        const float y = raw_quaternions[i * 4U + 2U];
        const float z = raw_quaternions[i * 4U + 3U];
        const float inverse_norm = 1.0F / std::sqrt(std::max(w * w + x * x + y * y + z * z, 1e-20F));
        quaternions[i * 4U + 0U] = w * inverse_norm;
        quaternions[i * 4U + 1U] = x * inverse_norm;
        quaternions[i * 4U + 2U] = y * inverse_norm;
        quaternions[i * 4U + 3U] = z * inverse_norm;
        opacities[i] = (1.0F / (1.0F + std::exp(-opacity_logits[i]))) * determinant_ratio;
    }

    // Adopt Photara Tensor's device so its tensors can be bound directly by the
    // differentiable rasterizer without copies or external-memory export.
    const auto tensor_device = photara_tensor::vulkan::device_handles();
    splat_drender::vulkan::ContextOptions context_options;
    context_options.external_device.instance = tensor_device.instance;
    context_options.external_device.physical_device = tensor_device.physical_device;
    context_options.external_device.device = tensor_device.device;
    context_options.external_device.queue = tensor_device.queue;
    context_options.external_device.queue_family = tensor_device.queue_family;
    context_options.external_device.push_descriptors =
        photara_tensor::vulkan::device_info().push_descriptors;
    context_options.external_device.buffer_float32_atomic_add =
        photara_tensor::vulkan::device_info().buffer_atomic_f32;
    splat_drender::vulkan::Context context(context_options);
    splat_drender::vulkan::SplatRasterizer vulkan(context);
    splat_drender::vulkan::SplatGaussians vulkan_gaussians;
    vulkan_gaussians.means = means;
    vulkan_gaussians.sh = sh;
    vulkan_gaussians.opacities = opacities;
    vulkan_gaussians.scales = scales;
    vulkan_gaussians.rotations = quaternions;
    vulkan_gaussians.log_scales = log_scales;
    vulkan_gaussians.raw_rotations = raw_quaternions;
    vulkan_gaussians.opacity_logits = opacity_logits;
    vulkan_gaussians.filter_3d = filter_3d;
    vulkan_gaussians.sh_degree = model.sh_degree;
    vulkan_gaussians.sh_bases = static_cast<std::uint32_t>(bases);
    const auto upload_start = std::chrono::steady_clock::now();
    vulkan.upload_model(vulkan_gaussians);
    const auto upload_finish = std::chrono::steady_clock::now();
    const auto vulkan_camera = to_vulkan_camera(camera);

    photara::splat::RasterizeOptions color_only;
    color_only.active_sh_degree = model.sh_degree;
    color_only.require_depth = false;
    photara::splat::RasterizeOptions with_geometry = color_only;
    with_geometry.require_depth = true;
    splat_drender::vulkan::SplatSettings vulkan_color;
    vulkan_color.need_depth = false;
    splat_drender::vulkan::SplatSettings vulkan_training = vulkan_color;
    vulkan_training.pixel_snapshots = true;
    splat_drender::vulkan::SplatSettings vulkan_geometry;
    vulkan_geometry.need_depth = true;

    std::cout << "model=" << model_path.string() << " gaussians=" << count
              << " view=" << views[view_index].path.filename().string() << " size=" << width << 'x' << height
              << " device=" << context.device_info().name << " iterations=" << iterations << '\n';
    std::cout << "vulkan upload_model (one-off) = " << std::chrono::duration<double, std::milli>(
                     upload_finish - upload_start).count() << " ms\n\n";
    std::cout << "phase                                  vulkan_ms  cuda_ms  ratio\n";

    volatile double sink = 0.0;
    const auto row = [&](const char* name, const double vulkan_ms, const double cuda_ms) {
        char line[256];
        char ratio[16] = "   n/a";
        if (cuda_ms > 0.0) std::snprintf(ratio, sizeof(ratio), "%5.2fx", vulkan_ms / cuda_ms);
        std::snprintf(line, sizeof(line), "%-38.38s %9.3f  %7.3f  %s\n", name, vulkan_ms, cuda_ms, ratio);
        std::cout << line;
    };

    {
        const auto vulkan_info = vulkan.render(vulkan_camera, vulkan_color);
        const auto cuda_info = photara::splat::Rasterizer().forward(model, camera, color_only);
        cudaDeviceSynchronize();
        std::cout << "instances@" << width << 'x' << height << " vulkan=" << vulkan_info.instance_count
                  << " visible=" << vulkan_info.visible_count
                  << " | cuda instances=" << cuda_info.rendered_instances << "\n\n";
    }

    if (std::string(argv[1]) == "--bench-viewport") {
        std::ofstream csv(output / "viewport.csv");
        csv << "method,width,height,gaussians,mode,median_ms,fps_equivalent\n";
        for (const auto primitive : {splat_drender::vulkan::SplatPrimitive::gaussian_3dgs,
                                    splat_drender::vulkan::SplatPrimitive::gaussian_3dgut}) {
            splat_drender::vulkan::SplatSettings settings;
            settings.need_depth = false;
            settings.primitive = primitive;
            const char* name = primitive == splat_drender::vulkan::SplatPrimitive::gaussian_3dgut ? "3dgut" : "3dgs";
            for (bool rings : {false, true}) {
                settings.preview_rings = rings;
                // Same GPU RGBA path as the viewport. Wait for completion so
                // asynchronous submission cannot masquerade as render time.
                const double ms = time_ms([&] {
                    const auto image = vulkan.render_rgba_device(vulkan_camera, settings);
                    sink += image.bytes;
                    require(vkDeviceWaitIdle(context.device()) == VK_SUCCESS, "viewport benchmark sync");
                }, 5, iterations);
                std::cout << "viewport " << name << " mode=" << (rings ? "rings" : "rgb")
                          << " median_ms=" << ms << " fps_equivalent=" << 1000.0/ms << std::endl;
                csv << name << ',' << width << ',' << height << ',' << count << ','
                    << (rings ? "rings" : "rgb") << ',' << ms << ',' << 1000.0/ms << '\n';
                // Original float-output blender remains the numerical oracle;
                // compare after the identical RGBA quantization used by preview.
                std::vector<std::uint8_t> rgba;
                vulkan.render_rgba(vulkan_camera, settings, rgba);
                const auto filtered_info=vulkan.render(vulkan_camera,settings);
                const char* candidate_env = std::getenv("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE");
                const std::string previous_candidate = candidate_env ? candidate_env : "";
#ifdef _WIN32
                _putenv_s("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE","1");
#else
                setenv("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE","1",1);
#endif
                const auto original = vulkan.render(vulkan_camera, settings);
#ifdef _WIN32
                _putenv_s("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE",previous_candidate.c_str());
#else
                if(previous_candidate.empty()) unsetenv("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE");
                else setenv("SPLAT_DRENDER_GUT_CANDIDATE_REFERENCE",previous_candidate.c_str(),1);
#endif
                std::cout << "candidate_counts method="<<name<<" mode="<<(rings ? "rings" : "rgb")
                          <<" original="<<original.instance_count<<" filtered="<<filtered_info.instance_count<<std::endl;
                unsigned maximum = 0; std::size_t different = 0;
                for (std::size_t p = 0; p < std::size_t(width)*height; ++p) {
                    require(rgba[4*p+3] == 255, "viewport alpha is not opaque");
                    for (unsigned c = 0; c < 3; ++c) {
                        const int reference = int(std::clamp(original.color[c*std::size_t(width)*height+p],0.F,1.F)*255.F+.5F);
                        const unsigned delta = unsigned(std::abs(int(rgba[4*p+c])-reference));
                        maximum = std::max(maximum,delta); different += delta != 0;
                    }
                }
                std::cout << "viewport parity " << name << " mode=" << (rings ? "rings" : "rgb")
                          << " max_byte_delta=" << maximum << " different_channels=" << different << std::endl;
                require(maximum <= 1, "viewport fast path differs from original blender");
            }
        }
        return 0;
    }

    // Color only, the shading the editor actually previews.
    const double vk_color = time_ms(
        [&] {
            const auto result = vulkan.render(vulkan_camera, vulkan_color);
            sink += result.color[0];
        },
        3, iterations);
    const double cuda_color = time_ms(
        [&] {
            const auto result = photara::splat::Rasterizer().forward(model, camera, color_only);
            cudaDeviceSynchronize();
            sink += result.rendered_instances;
        },
        3, iterations);
    // Same, but the caller copies the image back to the host like the editor does.
    const double cuda_color_readback = time_ms(
        [&] {
            const auto result = photara::splat::Rasterizer().forward(model, camera, color_only);
            cudaDeviceSynchronize();
            const auto color = result.color.to_vector();
            const auto alpha = result.alpha.to_vector();
            sink += color[0] + alpha[0];
        },
        3, iterations);
    row("vulkan render (color, need_depth=0)", vk_color, cuda_color);
    row("vulkan render (training snapshots)", time_ms(
            [&] {
                const auto result = vulkan.render(vulkan_camera, vulkan_training);
                sink += result.color[0];
            },
            3, iterations), cuda_color);
    // The host row includes upload/readback. The device rows bind Photara Tensor
    // buffers directly and measure the training path without PCIe staging.
    const std::size_t benchmark_pixels = static_cast<std::size_t>(width) * height;
    std::vector<float> backward_color(benchmark_pixels * 3U, 1.0F / 3.0F);
    std::vector<float> backward_alpha(benchmark_pixels, 0.125F);
    const auto backward_forward = vulkan.render(vulkan_camera, vulkan_training);
    sink += backward_forward.instance_count;
    row("vulkan blend backward (host I/O)", time_ms(
            [&] {
                const auto gradients = vulkan.backward_blend(backward_color, backward_alpha);
                sink += gradients.colors.empty() ? 0.0 : gradients.colors[0];
            },
            3, iterations), 0.0);
    auto device_backward_color = photara_tensor::Tensor::from_vector(
        backward_color, {backward_color.size()}, photara_tensor::Device::Vulkan);
    auto device_backward_alpha = photara_tensor::Tensor::from_vector(
        backward_alpha, {backward_alpha.size()}, photara_tensor::Device::Vulkan);
    auto device_backward_gradient = photara_tensor::Tensor::zeros(
        {static_cast<std::size_t>(vulkan.blend_gradient_float_count())},
        photara_tensor::Device::Vulkan, photara_tensor::DataType::Float32);
    photara_tensor::vulkan::synchronize();
    const auto device_color_view = photara_tensor::vulkan::buffer_view(device_backward_color);
    const auto device_alpha_view = photara_tensor::vulkan::buffer_view(device_backward_alpha);
    const auto device_gradient_view = photara_tensor::vulkan::buffer_view(device_backward_gradient);
    const splat_drender::vulkan::SplatBufferView device_color_loss{
        device_color_view.buffer, device_color_view.offset, device_color_view.bytes};
    const splat_drender::vulkan::SplatBufferView device_alpha_loss{
        device_alpha_view.buffer, device_alpha_view.offset, device_alpha_view.bytes};
    const splat_drender::vulkan::SplatBufferView device_packed_gradient{
        device_gradient_view.buffer, device_gradient_view.offset, device_gradient_view.bytes};
    const double vulkan_blend_device = time_ms(
        [&] {
            vulkan.backward_blend_device(
                device_color_loss, device_alpha_loss, device_packed_gradient);
        },
        3, iterations);
    auto device_model_gradient = photara_tensor::Tensor::zeros(
        {static_cast<std::size_t>(vulkan.model_gradient_float_count())},
        photara_tensor::Device::Vulkan, photara_tensor::DataType::Float32);
    photara_tensor::vulkan::synchronize();
    const auto device_model_gradient_view = photara_tensor::vulkan::buffer_view(device_model_gradient);
    const splat_drender::vulkan::SplatBufferView device_packed_model_gradient{
        device_model_gradient_view.buffer, device_model_gradient_view.offset,
        device_model_gradient_view.bytes};
    const double vulkan_full_device = time_ms(
        [&] {
            vulkan.backward_device(
                device_color_loss, device_alpha_loss, device_packed_model_gradient);
        },
        3, iterations);
    auto cuda_backward_color = photara_tensor::Tensor::from_vector(
        backward_color, {3U, height, width}, photara_tensor::Device::CUDA);
    auto cuda_backward_alpha = photara_tensor::Tensor::from_vector(
        backward_alpha, {height, width}, photara_tensor::Device::CUDA);
    photara::splat::Rasterizer cuda_backward_rasterizer;
    const auto cuda_backward_frame =
        cuda_backward_rasterizer.forward(model, camera, color_only);
    const double cuda_full_backward = time_ms(
        [&] {
            const auto gradients = cuda_backward_rasterizer.backward(
                model, cuda_backward_frame, cuda_backward_color,
                cuda_backward_alpha, {}, {});
            cudaDeviceSynchronize();
            sink += gradients.means.numel();
        },
        3, iterations);
    row("vulkan blend backward (device)", vulkan_blend_device, 0.0);
    row("full backward (device)", vulkan_full_device, cuda_full_backward);
    const auto cuda_reference_gradients = cuda_backward_rasterizer.backward(
        model, cuda_backward_frame, cuda_backward_color,
        cuda_backward_alpha, {}, {});
    cudaDeviceSynchronize();
    const auto packed_model_gradients = device_model_gradient.to_vector();
    const std::size_t mean_offset = 0;
    const std::size_t feature_offset = count * 3U;
    const std::size_t feature_count = count * bases * 3U;
    const std::size_t opacity_offset = feature_offset + feature_count;
    const std::size_t scale_offset = opacity_offset + count;
    const std::size_t rotation_offset = scale_offset + count * 3U;
    const std::size_t log_scale_offset = rotation_offset + count * 4U;
    const std::size_t raw_rotation_offset = log_scale_offset + count * 3U;
    const std::size_t logit_offset = raw_rotation_offset + count * 4U;
    const double mean_gradient_error = relative_l2_slice(
        packed_model_gradients, mean_offset,
        cuda_reference_gradients.means.to_vector());
    const double sh_gradient_error = relative_l2_slice(
        packed_model_gradients, feature_offset,
        cuda_reference_gradients.sh.to_vector());
    const double scale_gradient_error = relative_l2_slice(
        packed_model_gradients, log_scale_offset,
        cuda_reference_gradients.log_scales.to_vector());
    const double rotation_gradient_error = relative_l2_slice(
        packed_model_gradients, raw_rotation_offset,
        cuda_reference_gradients.quaternions.to_vector());
    const double opacity_gradient_error = relative_l2_slice(
        packed_model_gradients, logit_offset,
        cuda_reference_gradients.opacity_logits.to_vector());
    std::cout << "gradient rel_l2: mean=" << mean_gradient_error
              << " sh=" << sh_gradient_error
              << " log_scale=" << scale_gradient_error
              << " quaternion=" << rotation_gradient_error
              << " opacity_logit=" << opacity_gradient_error << '\n';
    if (mean_gradient_error >= 1.0e-3 || scale_gradient_error >= 1.0e-4 ||
        rotation_gradient_error >= 1.0e-4) {
        const auto cuda_means = cuda_reference_gradients.means.to_vector();
        const auto cuda_scales = cuda_reference_gradients.log_scales.to_vector();
        const auto cuda_rotations = cuda_reference_gradients.quaternions.to_vector();
        print_gradient_detail("mean", packed_model_gradients, mean_offset, cuda_means);
        print_gradient_detail("log_scale", packed_model_gradients, log_scale_offset, cuda_scales);
        print_gradient_detail("quaternion", packed_model_gradients, raw_rotation_offset,
                              cuda_rotations);
    }
    // A performance benchmark is also the real-data numerical gate. Mean
    // has a larger cross-API fast-math error than the other groups; these
    // limits remain tight enough to catch shader/layout regressions.
    require(mean_gradient_error < 1.0e-3,
            "Vulkan mean gradients exceed the CUDA parity tolerance");
    require(sh_gradient_error < 1.0e-4 &&
                scale_gradient_error < 1.0e-4 &&
                rotation_gradient_error < 1.0e-4 &&
                opacity_gradient_error < 1.0e-4,
            "Vulkan model gradients exceed the CUDA parity tolerance");
    row("vulkan render_rgba (editor path)", time_ms(
            [&] {
                std::vector<std::uint8_t> rgba;
                vulkan.render_rgba(vulkan_camera, vulkan_color, rgba);
                sink += rgba[0];
            },
            3, iterations), cuda_color_readback);
    row("vulkan render_rgba_device (no copy)", time_ms(
            [&] {
                const auto frame = vulkan.render_rgba_device(vulkan_camera, vulkan_color);
                sink += static_cast<double>(frame.bytes);
            },
            3, iterations), 0.0);
    row("vulkan render (geometry, need_depth=1)", time_ms(
            [&] {
                const auto result = vulkan.render(vulkan_camera, vulkan_geometry);
                sink += result.median_depth[0];
            },
            3, iterations), time_ms(
            [&] {
                const auto result = photara::splat::Rasterizer().forward(model, camera, with_geometry);
                cudaDeviceSynchronize();
                sink += result.median_depth.to_vector()[0];
            },
            3, iterations));

    // Resolution probe: the same scene at 64x64 exposes the cost that does not
    // scale with the pixel count (preprocessing and the instance sort).
    photara::splat::Camera small = camera;
    small.width = 64;
    small.height = 64;
    small.fx = 64.0F * camera.fx / static_cast<float>(width);
    small.fy = 64.0F * camera.fy / static_cast<float>(height);
    small.cx = 64.0F * camera.cx / static_cast<float>(width);
    small.cy = 64.0F * camera.cy / static_cast<float>(height);
    const auto small_vulkan_camera = to_vulkan_camera(small);
    row("vulkan render at 64x64 (color)", time_ms(
            [&] {
                const auto result = vulkan.render(small_vulkan_camera, vulkan_color);
                sink += result.color[0];
            },
            3, iterations), time_ms(
            [&] {
                const auto result = photara::splat::Rasterizer().forward(model, small, color_only);
                cudaDeviceSynchronize();
                sink += result.rendered_instances;
            },
            3, iterations));
    std::cout << "\n(sink=" << sink << ")\n";
    (void)output;
    return 0;
}

#include "splat_geometry_benchmark.hpp"
#include "splat_rgb_benchmark.hpp"

// A deliberately small optimizer smoke test over one real training image.
// It keeps the full Gaussian model and CUDA-compatible Vulkan backward, but
// updates only activated opacity. Backtracking makes this a deterministic test
// of gradient direction rather than a learning-rate tuning benchmark.
int run_train_smoke(int argc, char** argv) {
    require(argc >= 6,
            "Usage: photara_splat_vulkan_parity --train-smoke MODEL IMAGES OUTPUT SFM [ITERS] [MAX_RESOLUTION]");
    const std::filesystem::path model_path(argv[2]);
    const std::filesystem::path images(argv[3]);
    const std::filesystem::path output(argv[4]);
    const std::filesystem::path sfm(argv[5]);
    const int iterations = argc >= 7 ? std::max(1, std::stoi(argv[6])) : 5;
    std::filesystem::create_directories(output);

    const auto views = load_views(images, sfm);
    require(!views.empty(), "no registered views were found");
    auto model = photara::splat::load_gaussians(model_path);
    photara::splat::TrainingOptions options;
    options.use_mask = false;
    options.use_source_resolution = true;
    options.ignore_undistortion_border = true;
    options.progressive_resolution = false;
    if (argc >= 8) options.max_image_dimension = std::stoul(argv[7]);
    const auto view = photara::splat::make_training_view(views.front(), options);
    const photara::splat::Camera camera = view.camera;
    const std::size_t pixels =
        static_cast<std::size_t>(camera.width) * camera.height;
    const std::vector<float> target = view.rgb.to_vector();
    require(target.size() == 3 * pixels, "training target has the wrong shape");

    const std::size_t count = model.size();
    std::vector<float> means = model.means.to_vector();
    std::vector<float> sh = model.sh.to_vector();
    std::vector<float> log_scales = model.log_scales.to_vector();
    std::vector<float> raw_quaternions = model.quaternions.to_vector();
    std::vector<float> opacity_logits = model.opacity_logits.to_vector();
    std::vector<float> filter_3d = model.filter_3d.is_valid()
        ? model.filter_3d.to_vector() : std::vector<float>{};
    const std::size_t bases = sh.size() / (count * 3U);
    std::vector<float> scales(count * 3U);
    std::vector<float> quaternions(count * 4U);
    std::vector<float> opacities(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float filter_squared = filter_3d.empty()
            ? 0.0F : filter_3d[i] * filter_3d[i];
        float determinant_ratio = 1.0F;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
            const float raw = std::exp(log_scales[3U * i + axis]);
            const float filtered = std::sqrt(raw * raw + filter_squared);
            scales[3U * i + axis] = filtered;
            determinant_ratio *= raw / filtered;
        }
        const float w = raw_quaternions[4U * i];
        const float x = raw_quaternions[4U * i + 1U];
        const float y = raw_quaternions[4U * i + 2U];
        const float z = raw_quaternions[4U * i + 3U];
        const float inverse_norm = 1.0F / std::sqrt(
            std::max(w * w + x * x + y * y + z * z, 1e-20F));
        quaternions[4U * i] = w * inverse_norm;
        quaternions[4U * i + 1U] = x * inverse_norm;
        quaternions[4U * i + 2U] = y * inverse_norm;
        quaternions[4U * i + 3U] = z * inverse_norm;
        opacities[i] =
            (1.0F / (1.0F + std::exp(-opacity_logits[i]))) *
            determinant_ratio;
    }

    require(photara_tensor::vulkan::available(),
            "Photara Tensor Vulkan backend is unavailable");
    const auto handles = photara_tensor::vulkan::device_handles();
    splat_drender::vulkan::ContextOptions context_options;
    context_options.external_device.instance = handles.instance;
    context_options.external_device.physical_device = handles.physical_device;
    context_options.external_device.device = handles.device;
    context_options.external_device.queue = handles.queue;
    context_options.external_device.queue_family = handles.queue_family;
    splat_drender::vulkan::Context context(context_options);
    splat_drender::vulkan::SplatRasterizer rasterizer(context);
    splat_drender::vulkan::SplatGaussians gaussians;
    gaussians.means = means;
    gaussians.sh = sh;
    gaussians.opacities = opacities;
    gaussians.scales = scales;
    gaussians.rotations = quaternions;
    gaussians.sh_degree = model.sh_degree;
    gaussians.sh_bases = static_cast<std::uint32_t>(bases);
    rasterizer.upload_model(gaussians);
    const auto vk_camera = to_vulkan_camera(camera);
    splat_drender::vulkan::SplatSettings training_settings;
    training_settings.primitive = model.render_method == photara::splat::RenderMethod::gaussian_3dgut
        ? splat_drender::vulkan::SplatPrimitive::gaussian_3dgut
        : splat_drender::vulkan::SplatPrimitive::gaussian_3dgs;
    training_settings.need_depth = false;
    training_settings.pixel_snapshots = true;
    splat_drender::vulkan::SplatSettings evaluation_settings = training_settings;
    evaluation_settings.pixel_snapshots = false;
    const std::vector<float> zero_alpha(pixels, 0.0F);

    const auto objective = [&](const std::vector<float>& color,
                               std::vector<float>* gradient) {
        double sum = 0.0;
        if (gradient != nullptr) gradient->resize(3 * pixels);
        const float inverse = 1.0F / static_cast<float>(3 * pixels);
        for (std::size_t i = 0; i < 3 * pixels; ++i) {
            const float difference = color[i] - target[i];
            sum += static_cast<double>(difference) * difference;
            if (gradient != nullptr) (*gradient)[i] = 2.0F * difference * inverse;
        }
        return static_cast<float>(sum * inverse);
    };

    float first_loss = -1.0F;
    float current_loss = std::numeric_limits<float>::infinity();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const auto frame = rasterizer.render(vk_camera, training_settings);
        std::vector<float> color_gradient;
        current_loss = objective(frame.color, &color_gradient);
        if (iteration == 0) {
            first_loss = current_loss;
            const auto image=to_image(frame.color,camera.width,camera.height);
            photara::io::save_rgb_png({camera.width,camera.height,image.pixels},output/"initial.png");
        }
        const auto gradients = rasterizer.backward(color_gradient, zero_alpha);
        require(gradients.opacities.size() == count,
                "Vulkan train smoke returned the wrong opacity gradient shape");
        float maximum_gradient = 0.0F;
        for (float value : gradients.opacities) {
            require(std::isfinite(value),
                    "Vulkan train smoke produced a non-finite gradient");
            maximum_gradient = std::max(maximum_gradient, std::abs(value));
        }
        require(maximum_gradient > 0.0F,
                "Vulkan train smoke produced a zero gradient");
        const std::vector<float> base = opacities;
        float step = 0.02F / maximum_gradient;
        bool accepted = false;
        float accepted_loss = current_loss;
        for (int trial = 0; trial < 12; ++trial) {
            for (std::size_t i = 0; i < count; ++i)
                opacities[i] = std::clamp(
                    base[i] - step * gradients.opacities[i], 1.0e-5F, 0.999F);
            rasterizer.update_means_and_opacities(means, opacities);
            const auto candidate = rasterizer.render(vk_camera, evaluation_settings);
            accepted_loss = objective(candidate.color, nullptr);
            if (std::isfinite(accepted_loss) && accepted_loss < current_loss) {
                accepted = true;
                break;
            }
            step *= 0.5F;
        }
        require(accepted, "Vulkan train smoke could not find a descending step");
        current_loss = accepted_loss;
        std::cout << "vulkan train iteration=" << iteration + 1 << '/' << iterations
                  << " mse=" << current_loss << " step=" << step
                  << " max_grad=" << maximum_gradient << '\n';
    }
    require(current_loss < first_loss,
            "Vulkan train smoke did not reduce the real-image objective");
    const auto final_frame=rasterizer.render(vk_camera,evaluation_settings);
    const auto final_image=to_image(final_frame.color,camera.width,camera.height);
    photara::io::save_rgb_png({camera.width,camera.height,final_image.pixels},output/"final.png");
    std::ofstream report(output / "vulkan_train_smoke.txt");
    report << "model=" << model_path.string() << '\n'
           << "render_method=" << (model.render_method == photara::splat::RenderMethod::gaussian_3dgut ? "3dgut" : "3dgs") << '\n'
           << "view=" << views.front().path.string() << '\n'
           << "gaussians=" << count << '\n'
           << "size=" << camera.width << 'x' << camera.height << '\n'
           << "iterations=" << iterations << '\n'
           << "initial_mse=" << first_loss << '\n'
           << "final_mse=" << current_loss << '\n';
    std::cout << "Vulkan real-data train smoke: " << first_loss << " -> "
              << current_loss << " report="
              << (output / "vulkan_train_smoke.txt").string() << '\n';
    return 0;
}


}  // namespace

// Same resident parameters/camera for both methods. This isolates rasterizer
// cost; it is not a comparison of separately trained models or full training.
int run_cuda_method_benchmark(int argc, char** argv) {
    require(argc >= 6,
        "Usage: photara_splat_vulkan_parity --bench-cuda-methods MODEL IMAGES OUTPUT SFM [MAX_RESOLUTION] [ITERS]");
    auto model = photara::splat::load_gaussians(argv[2]);
    const auto views = load_views(argv[3], argv[5]);
    require(!views.empty(), "no registered views");
    const unsigned resolution = argc >= 7 ? std::stoul(argv[6]) : 1000;
    const int iterations = argc >= 8 ? std::max(1, std::stoi(argv[7])) : 10;
    photara::splat::TrainingOptions options;
    options.use_mask = false;
    options.use_source_resolution = true;
    options.progressive_resolution = false;
    options.max_image_dimension = resolution;
    const std::size_t view_index = argc >= 9 ? std::stoul(argv[8]) : 0;
    require(view_index < views.size(), "benchmark view outside dataset");
    const auto target = photara::splat::make_training_view(views[view_index], options);
    const auto& camera = target.camera;
    const std::size_t pixels = std::size_t(camera.width)*camera.height;
    std::vector<float> color_gradient(3*pixels);
    for (std::size_t i=0;i<color_gradient.size();++i)
        color_gradient[i] = (0.5F + 0.25F*std::sin(float(i%1000)))/float(pixels);
    const auto dc = photara_tensor::Tensor::from_vector(color_gradient,
        {3U,camera.height,camera.width},photara_tensor::Device::CUDA);
    const auto da = photara_tensor::Tensor::zeros({camera.height,camera.width},photara_tensor::Device::CUDA);
    const std::filesystem::path output(argv[4]);
    std::filesystem::create_directories(output);
    if (std::string(argv[1]) == "--compare-gut-numerics") {
        // Report all channels before judging parity; CUDA's repeated runs
        // establish the atomic-reduction noise instead of hiding it in a
        // backend-specific tolerance. This is a diagnostic, not a benchmark.
        constexpr unsigned channels = 8;
        using Values = std::array<std::vector<float>, channels>;
        struct Error {
            double relative = 0, maximum = 0;
            std::size_t nonfinite_mismatch = 0;
        };
        auto error = [](const std::vector<float>& a, const std::vector<float>& b) {
            require(a.size()==b.size(), "GUT numerical channel shape mismatch");
            Error e;
            double difference=0, norm=0;
            for(std::size_t i=0;i<a.size();++i) {
                if(!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                    const bool same = (std::isnan(a[i]) && std::isnan(b[i])) ||
                        (std::isinf(a[i]) && a[i]==b[i]);
                    e.nonfinite_mismatch += !same;
                    continue;
                }
                const double d=double(a[i])-double(b[i]);
                difference+=d*d;norm+=double(a[i])*a[i];
                e.maximum=std::max(e.maximum,std::abs(d));
            }
            e.relative=std::sqrt(difference/std::max(norm,1e-30));
            return e;
        };
        auto merge = [](Error& a,const Error& b) {
            a.relative=std::max(a.relative,b.relative);
            a.maximum=std::max(a.maximum,b.maximum);
            a.nonfinite_mismatch=std::max(a.nonfinite_mismatch,b.nonfinite_mismatch);
        };
        std::array<Error,channels> cuda_repeat{},vk_repeat{},cross{};
        Values cuda_reference;
        const unsigned repeats=std::max(2,std::min(iterations,10));
        model.render_method=photara::splat::RenderMethod::gaussian_3dgut;
        for(auto device : {photara_tensor::Device::CUDA,photara_tensor::Device::Vulkan}) {
            const bool vk=device==photara_tensor::Device::Vulkan;
            auto resident=model;
            resident.means=model.means.to(device);resident.log_scales=model.log_scales.to(device);
            resident.quaternions=model.quaternions.to(device);resident.opacity_logits=model.opacity_logits.to(device);
            resident.sh=model.sh.to(device);
            if(model.filter_3d.is_valid()) resident.filter_3d=model.filter_3d.to(device);
            auto color_derivative=dc.to(device);
            std::vector<float> alpha_values(pixels);
            for(std::size_t i=0;i<pixels;++i) alpha_values[i]=.1F*std::cos(float(i%997))/float(pixels);
            auto alpha_derivative=photara_tensor::Tensor::from_vector(alpha_values,
                {camera.height,camera.width},device);
            photara::splat::Rasterizer rasterizer;
            photara::splat::RasterizeOptions raster;
            raster.active_sh_degree=model.sh_degree;raster.require_depth=false;
            raster.copy_attachments=true;raster.background={.13F,.07F,.21F};
            Values first;
            for(unsigned repeat=0;repeat<repeats;++repeat) {
                auto frame=rasterizer.forward(resident,camera,raster);
                auto gradient=rasterizer.backward(resident,frame,color_derivative,alpha_derivative,{},{});
                Values actual{frame.color.to_vector(),frame.alpha.to_vector(),
                    gradient.means.to_vector(),gradient.log_scales.to_vector(),
                    gradient.quaternions.to_vector(),gradient.opacity_logits.to_vector(),
                    gradient.sh.to_vector(),gradient.refine_weight.to_vector()};
                if(repeat==0) if(const char* directory=std::getenv("SPLAT_DRENDER_GUT_DUMP")) {
                    const char* labels[]{"RGB","alpha","means","scales_grad","rotations_grad","opacity_grad","SH","ADC"};
                    for(unsigned k=0;k<channels;++k)
                        dump_channel(directory,std::string(vk ? "vk_" : "cuda_")+labels[k],actual[k]);
                }
                if(vk) for(unsigned k=0;k<channels;++k) merge(cross[k],error(cuda_reference[k],actual[k]));
                if(repeat==0) first=std::move(actual);
                else for(unsigned k=0;k<channels;++k)
                    merge(vk ? vk_repeat[k] : cuda_repeat[k],error(first[k],actual[k]));
            }
            if(!vk) cuda_reference=std::move(first);
        }
        const char* names[]{"RGB","alpha","means","scales","rotations","opacity","SH","ADC"};
        std::ofstream report(output/"gut_numerics.csv");
        report<<"channel,cuda_repeat_relative_l2,cuda_repeat_max_absolute,vulkan_repeat_relative_l2,"
                "cross_relative_l2,cross_max_absolute,nonfinite_mismatch,within_cuda_repeat\n";
        bool aligned=true;
        for(unsigned k=0;k<channels;++k) {
            const bool within=cross[k].relative<=cuda_repeat[k].relative &&
                cross[k].maximum<=cuda_repeat[k].maximum && cross[k].nonfinite_mismatch==0;
            report<<names[k]<<','<<cuda_repeat[k].relative<<','<<cuda_repeat[k].maximum<<','
                  <<vk_repeat[k].relative<<','<<cross[k].relative<<','<<cross[k].maximum<<','
                  <<cross[k].nonfinite_mismatch<<','<<within<<'\n';
            std::cout<<"GUT numerical "<<names[k]<<" cuda_repeat="<<cuda_repeat[k].relative
                     <<" cross="<<cross[k].relative<<" max="<<cross[k].maximum
                     <<" nonfinite_mismatch="<<cross[k].nonfinite_mismatch
                     <<" within_cuda_repeat="<<within<<std::endl;
            // Cross-API arithmetic is not bit-identical. Enforce agreement
            // against CUDA rather than merely writing a diagnostic CSV.
            const double relative_limit=k<2 ? 1e-4 : 3e-4;
            aligned=aligned && cross[k].nonfinite_mismatch==0 &&
                (cross[k].relative<=relative_limit || cross[k].maximum<=2e-5);
        }
        report.close();
        require(aligned,"Vulkan GUT is outside CUDA alignment tolerances; see gut_numerics.csv");
        return 0;
    }
    if (std::string(argv[1]) == "--bench-gut-memory") {
        // Additional arguments: [VIEW] [compact|uncompressed] [dump|timing].
        require(argc < 10 || std::string(argv[9]) == "compact" ||
                std::string(argv[9]) == "uncompressed", "Invalid GUT snapshot mode");
        require(argc < 11 || std::string(argv[10]) == "dump" ||
                std::string(argv[10]) == "timing", "Invalid GUT memory output mode");
        const bool compact = argc < 10 || std::string(argv[9]) == "compact";
        model.render_method = photara::splat::RenderMethod::gaussian_3dgut;
        photara::splat::Rasterizer rasterizer;
        photara::splat::RasterizeOptions raster;
        raster.active_sh_degree = model.sh_degree;
        raster.require_depth = false;
        raster.compact_pixel_snapshots = compact;
        raster.debug = std::getenv("PHOTARA_GUT_BIN_STATS") != nullptr;
        cudaMemPool_t pool{};
        require(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess, "memory benchmark pool");
        std::uint64_t zero = 0, used_high = 0;
        require(cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero) == cudaSuccess,
                "memory benchmark reset");
        auto frame = rasterizer.forward(model, camera, raster);
        auto gradient = rasterizer.backward(model, frame, dc, da, {}, {});
        require(cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_high) == cudaSuccess,
                "memory benchmark peak");
        const photara_tensor::Tensor* channels[]{&frame.color, &frame.alpha, &gradient.means,
            &gradient.log_scales, &gradient.quaternions, &gradient.opacity_logits, &gradient.sh};
        const char* names[]{"rgb", "alpha", "means", "scales", "rotations", "opacity", "sh"};
        if (argc < 11 || std::string(argv[10]) == "dump") {
            for (unsigned k = 0; k < 7; ++k) {
                const auto values = channels[k]->to_vector();
                dump_channel(output, names[k], values.data(), values.size(), sizeof(float));
            }
        }
        const auto instances = frame.rendered_instances;
        frame = {};
        gradient = {};
        const double elapsed = time_ms([&] {
            auto rendered = rasterizer.forward(model, camera, raster);
            auto gradients = rasterizer.backward(model, rendered, dc, da, {}, {});
            require(cudaDeviceSynchronize() == cudaSuccess, "memory benchmark timing sync");
        }, 3, iterations);
        std::ofstream csv(output / "memory.csv");
        csv << "gaussians,width,height,view,compact,instances,used_high_bytes,forward_backward_ms\n"
            << model.size() << ',' << camera.width << ',' << camera.height << ',' << view_index
            << ',' << compact << ',' << instances << ',' << used_high << ',' << elapsed << '\n';
        std::cout << "GUT memory compact=" << compact << " peak_bytes=" << used_high
                  << " forward_backward_ms=" << elapsed << std::endl;
        return 0;
    }
    if(std::string(argv[1]) == "--compare-gut-paths") {
        struct ReferenceMode {
            std::string previous;
            ReferenceMode() { if(const char* value=std::getenv("PHOTARA_GUT_REFERENCE")) previous=value; }
            void set(const std::string& value) {
#ifdef _WIN32
                _putenv_s("PHOTARA_GUT_REFERENCE",value.c_str());
#else
                if(value.empty()) unsetenv("PHOTARA_GUT_REFERENCE");
                else setenv("PHOTARA_GUT_REFERENCE",value.c_str(),1);
#endif
            }
            ~ReferenceMode() {set(previous);}
        } mode;
        model.render_method=photara::splat::RenderMethod::gaussian_3dgut;
        photara::splat::Rasterizer rasterizer;
        photara::splat::RasterizeOptions raster;
        raster.active_sh_degree=model.sh_degree;raster.require_depth=false;
        std::array<std::vector<float>,7> reference,optimized;
        auto collect=[&](auto& values) {
            auto frame=rasterizer.forward(model,camera,raster);
            auto gradient=rasterizer.backward(model,frame,dc,da,{},{});
            values[0]=frame.color.to_vector();values[1]=frame.alpha.to_vector();
            values[2]=gradient.means.to_vector();values[3]=gradient.log_scales.to_vector();
            values[4]=gradient.quaternions.to_vector();values[5]=gradient.opacity_logits.to_vector();
            values[6]=gradient.sh.to_vector();
        };
        mode.set("1");collect(reference);
        mode.set("0");collect(optimized);
        std::ofstream comparison(output/"gut_path_comparison.csv");
        comparison<<"channel,relative_l2,max_absolute\n";
        const char* names[]{"RGB","alpha","means_gradient","log_scales_gradient",
            "quaternions_gradient","opacity_logits_gradient","SH_gradient"};
        const auto debug_scales=model.log_scales.to_vector();
        for(std::size_t k=0;k<reference.size();++k) {
            const double relative=relative_l2(optimized[k],reference[k]);
            double maximum=0;std::size_t worst=0;
            for(std::size_t j=0;j<reference[k].size();++j) {
                require(std::isfinite(optimized[k][j]) && std::isfinite(reference[k][j]),
                        "GUT comparison produced nonfinite values");
                const double error=std::abs(double(optimized[k][j])-reference[k][j]);
                if(error>maximum) {maximum=error;worst=j;}
            }
            comparison<<names[k]<<','<<relative<<','<<maximum<<'\n';
            std::cout<<names[k]<<" relative_l2="<<relative<<" max_absolute="<<maximum<<std::endl;
            require(std::isfinite(relative) && relative < (k < 2 ? 1e-3 : 5e-3),
                    "GUT optimized/reference relative error exceeded tolerance");
            if(k==2 || k==4) {
                const std::size_t row=worst/(k==2?3:4);
                std::cout<<" worst_gaussian="<<row<<" reference="<<reference[k][worst]<<" optimized="<<optimized[k][worst]
                    <<" log_scales="<<debug_scales[3*row]<<','<<debug_scales[3*row+1]<<','<<debug_scales[3*row+2]<<std::endl;
            }
        }
        return 0;
    }
    if (std::string(argv[1]) == "--bench-gut-backends") {
        std::array<std::vector<float>,7> reference;
        std::ofstream csv(output/"gut_backends.csv");
        csv << "backend,gaussians,width,height,instances,forward_ms,backward_ms,loss_backward_ms,inference_ms\n";
        model.render_method = photara::splat::RenderMethod::gaussian_3dgut;
        for (const auto device : {photara_tensor::Device::CUDA, photara_tensor::Device::Vulkan}) {
            const bool vk = device == photara_tensor::Device::Vulkan;
            auto resident = model;
            resident.means=model.means.to(device); resident.log_scales=model.log_scales.to(device);
            resident.quaternions=model.quaternions.to(device); resident.opacity_logits=model.opacity_logits.to(device);
            resident.sh=model.sh.to(device);
            if(model.filter_3d.is_valid()) resident.filter_3d=model.filter_3d.to(device);
            const auto color_gradient=dc.to(device),alpha_gradient=da.to(device),image=target.rgb.to(device);
            photara::splat::Rasterizer rasterizer;
            photara::splat::RasterizeOptions raster;
            raster.active_sh_degree=model.sh_degree;raster.require_depth=false;
            raster.copy_attachments=!vk;raster.defer_visibility=vk;
            const auto synchronize=[&] {
                if(vk) photara_tensor::vulkan::synchronize();
                else require(cudaDeviceSynchronize()==cudaSuccess,"GUT benchmark CUDA synchronize");
            };
            auto frame=rasterizer.forward(resident,camera,raster);
            synchronize();
            const auto instances=frame.rendered_instances;
            const double forward=time_ms([&] {
                frame=rasterizer.forward(resident,camera,raster);synchronize();
            },3,iterations);
            const double backward=time_ms([&] {
                auto gradients=rasterizer.backward(resident,frame,color_gradient,alpha_gradient,{},{});
                synchronize();
            },3,iterations);
            auto photo_gradient=photara_tensor::Tensor::zeros({3U,camera.height,camera.width},device);
            const auto mask=photara_tensor::Tensor::ones({camera.height,camera.width},device);
            const double loss_backward=time_ms([&] {
                if(vk) rasterizer.photometric_loss(frame,image,{},false,.2F,1.F,false,&photo_gradient);
                else {
                    photo_gradient.zero_();
                    photara::splat::detail::photometric_loss(frame.color,image,mask,false,
                        photo_gradient,nullptr,camera.width,camera.height);
                }
                auto gradients=rasterizer.backward(resident,frame,photo_gradient,
                    vk ? photara_tensor::Tensor{} : alpha_gradient,{},{});
                synchronize();
            },3,iterations);
            frame={};raster.record_backward_state=false;
            const double inference=time_ms([&] {
                auto rendered=rasterizer.forward(resident,camera,raster);synchronize();
            },3,iterations);
            raster.record_backward_state=true;raster.copy_attachments=true;
            auto checked_frame=rasterizer.forward(resident,camera,raster);
            auto checked_gradients=rasterizer.backward(resident,checked_frame,color_gradient,alpha_gradient,{},{});
            std::array<std::vector<float>,7> actual{
                checked_frame.color.to_vector(),checked_frame.alpha.to_vector(),
                checked_gradients.means.to_vector(),checked_gradients.log_scales.to_vector(),
                checked_gradients.quaternions.to_vector(),checked_gradients.opacity_logits.to_vector(),
                checked_gradients.sh.to_vector()};
            if(!vk) reference=std::move(actual);
            else {
                const char* names[]{"RGB","alpha","means","scales","rotations","opacity","SH"};
                for(std::size_t k=0;k<actual.size();++k) {
                    const double error=relative_l2(actual[k],reference[k]);
                    std::cout<<"real_scene_parity "<<names[k]<<" relative_l2="<<error<<std::endl;
                    require(std::isfinite(error) && error<(k<2 ? .001 : .005),
                        "real-scene CUDA/Vulkan GUT numerical comparison failed");
                }
            }
            const char* name=vk ? "vulkan" : "cuda";
            csv<<name<<','<<resident.size()<<','<<camera.width<<','<<camera.height<<','<<instances<<','
                <<forward<<','<<backward<<','<<loss_backward<<','<<inference<<'\n';csv.flush();
            std::cout<<"3dgut backend="<<name<<" gaussians="<<resident.size()<<" image="<<camera.width<<'x'<<camera.height
                <<" instances="<<instances<<" forward_ms="<<forward<<" backward_ms="<<backward
                <<" loss_backward_ms="<<loss_backward<<" inference_ms="<<inference<<std::endl;
        }
        return 0;
    }
    std::ofstream csv(output/"cuda_methods.csv");
    csv << "method,gaussians,width,height,instances,forward_ms,backward_ms,inference_ms\n";
    for (const auto method : {photara::splat::RenderMethod::gaussian_3dgs,
                              photara::splat::RenderMethod::gaussian_3dgut}) {
        model.render_method = method;
        photara::splat::Rasterizer rasterizer;
        photara::splat::RasterizeOptions raster;
        raster.active_sh_degree = model.sh_degree;
        raster.require_depth = false;
        auto frame = rasterizer.forward(model,camera,raster);
        require(cudaDeviceSynchronize() == cudaSuccess, "benchmark initial sync");
        const auto instances = frame.rendered_instances;
        const double forward = time_ms([&] {
            frame = rasterizer.forward(model,camera,raster);
            require(cudaDeviceSynchronize() == cudaSuccess, "benchmark forward sync");
        },3,iterations);
        const double backward = time_ms([&] {
            auto gradients = rasterizer.backward(model,frame,dc,da,{},{});
            require(cudaDeviceSynchronize() == cudaSuccess, "benchmark backward sync");
        },3,iterations);
        frame = {};
        raster.record_backward_state = false;
        const double inference = time_ms([&] {
            auto rendered = rasterizer.forward(model,camera,raster);
            require(cudaDeviceSynchronize() == cudaSuccess, "benchmark inference sync");
        },3,iterations);
        const char* name = method == photara::splat::RenderMethod::gaussian_3dgut ? "3dgut" : "3dgs";
        csv << name << ',' << model.size() << ',' << camera.width << ',' << camera.height << ','
            << instances << ',' << forward << ',' << backward << ',' << inference << '\n';
        csv.flush();
        std::cout << name << " gaussians=" << model.size() << " image=" << camera.width << 'x'
            << camera.height << " instances=" << instances << " forward_ms=" << forward
            << " backward_ms=" << backward << " inference_ms=" << inference << std::endl;
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc > 1 && (std::string(argv[1]) == "--bench-cuda-methods" ||
                        std::string(argv[1]) == "--bench-gut-memory" ||
                        std::string(argv[1]) == "--bench-gut-backends" ||
                        std::string(argv[1]) == "--compare-gut-numerics" ||
                        std::string(argv[1]) == "--compare-gut-paths"))
            return run_cuda_method_benchmark(argc, argv);
        if (argc > 1 && (std::string(argv[1]) == "--bench" ||
                         std::string(argv[1]) == "--bench-viewport")) return run_benchmark(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "--bench-rgb")
            return run_rgb_benchmark(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "--eval-rgb")
            return run_rgb_evaluation(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "--bench-geometry")
            return run_geometry_benchmark(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "--train-smoke")
            return run_train_smoke(argc, argv);
        if (argc < 4 || argc > 12)
            throw std::runtime_error(
                "Usage: photara_splat_vulkan_parity MODEL IMAGES OUTPUT_DIR [STRIDE] [SFM]"
                " [ORBIT_DISTANCE ORBIT_YAW ORBIT_PITCH ORBIT_FOV [WIDTH HEIGHT]]");
        const unsigned stride = argc >= 5 ? std::stoul(argv[4]) : 8U;
        if (stride == 0) throw std::runtime_error("STRIDE must be >= 1");
        const std::filesystem::path images(argv[2]);
        const std::filesystem::path output(argv[3]);
        std::filesystem::create_directories(output);

        const std::vector<photara::mvs::MvsView> views = load_views(
            images, argc == 6 ? std::filesystem::path(argv[5]) : std::filesystem::path{});
        require(!views.empty(), "no registered views were found");
        const std::filesystem::path model_path(argv[1]);
        const bool packed_model = model_path.extension() == ".bin";
        const auto model = packed_model ? load_packed_model(model_path)
                                        : photara::splat::load_gaussians(model_path);
        require(model.size() > 0, "the model has no Gaussians");
        std::cout << "model=" << argv[1] << " gaussians=" << model.size()
                  << " sh_degree=" << model.sh_degree << " views=" << views.size() << '\n';

        // Same view preparation as the quality evaluation tool, so the rendered
        // camera is the training camera at source resolution.
        photara::splat::TrainingOptions options;
        options.use_mask = false;
        options.use_source_resolution = true;
        options.ignore_undistortion_border = true;
        options.progressive_resolution = false;

        // Activated attributes for the Vulkan rasterizer. photara::splat's
        // activate_kernel applies exactly this: exp(log scale) with the Mip 3D
        // filter, a normalised quaternion and sigmoid(logit) scaled by the
        // footprint determinant ratio.
        const std::size_t count = model.size();
        const std::vector<float> means = model.means.to_vector();
        const std::vector<float> log_scales = model.log_scales.to_vector();
        const std::vector<float> raw_quaternions = model.quaternions.to_vector();
        const std::vector<float> opacity_logits = model.opacity_logits.to_vector();
        const std::vector<float> sh = model.sh.to_vector();
        const std::vector<float> filter_3d =
            model.filter_3d.is_valid() ? model.filter_3d.to_vector() : std::vector<float>{};
        std::vector<float> scales(count * 3U);
        std::vector<float> quaternions(count * 4U);
        std::vector<float> opacities(count);
        for (std::size_t i = 0; i < count; ++i) {
            const float filter_squared =
                filter_3d.empty() ? 0.0F : filter_3d[i] * filter_3d[i];
            float determinant_ratio = 1.0F;
            for (std::size_t axis = 0; axis < 3U; ++axis) {
                const float raw = std::exp(log_scales[i * 3U + axis]);
                const float filtered = std::sqrt(raw * raw + filter_squared);
                scales[i * 3U + axis] = filtered;
                determinant_ratio *= raw / filtered;
            }
            const float w = raw_quaternions[i * 4U + 0U];
            const float x = raw_quaternions[i * 4U + 1U];
            const float y = raw_quaternions[i * 4U + 2U];
            const float z = raw_quaternions[i * 4U + 3U];
            const float inverse_norm =
                1.0F / std::sqrt(std::max(w * w + x * x + y * y + z * z, 1e-20F));
            quaternions[i * 4U + 0U] = w * inverse_norm;
            quaternions[i * 4U + 1U] = x * inverse_norm;
            quaternions[i * 4U + 2U] = y * inverse_norm;
            quaternions[i * 4U + 3U] = z * inverse_norm;
            opacities[i] = (1.0F / (1.0F + std::exp(-opacity_logits[i]))) * determinant_ratio;
        }

        splat_drender::vulkan::Context context;
        splat_drender::vulkan::SplatRasterizer vulkan(context);
        splat_drender::vulkan::SplatGaussians vulkan_gaussians;
        vulkan_gaussians.means = means;
        vulkan_gaussians.sh = sh;
        vulkan_gaussians.opacities = opacities;
        vulkan_gaussians.scales = scales;
        vulkan_gaussians.rotations = quaternions;
        vulkan_gaussians.sh_degree = model.sh_degree;
        vulkan_gaussians.sh_bases = static_cast<std::uint32_t>(sh.size() / (count * 3U));
        vulkan.upload_model(vulkan_gaussians);

        std::cout << "device=" << context.device_info().name << '\n';
        std::cout << "\nview                     size        color      alpha      depth     normal"
                     "   inst(c/v)   vis(c/v)  radius(max/num)  flag_mm  psnr8(pair/c/v)\n";

        double worst_color = 0.0;
        double worst_alpha = 0.0;
        double worst_depth = 0.0;
        double worst_normal = 0.0;
        double total_psnr_cuda = 0.0;
        double total_psnr_vulkan = 0.0;
        double total_psnr_pair = 0.0;
        std::size_t compared = 0;
        // Optional editor-style orbit camera instead of the training views:
        // DISTANCE YAW PITCH FOV [WIDTH HEIGHT]. The editor lets the user orbit
        // freely, so this is where "close to the model" behaviour is checked.
        const bool orbit_override = argc >= 7;
        const float orbit_distance = orbit_override ? std::stof(argv[6]) : 0.0F;
        const float orbit_yaw = argc >= 8 ? std::stof(argv[7]) : 45.0F;
        const float orbit_pitch = argc >= 9 ? std::stof(argv[8]) : 25.0F;
        const float orbit_fov = argc >= 10 ? std::stof(argv[9]) : 50.0F;
        const auto orbit_width = argc >= 11 ? static_cast<std::uint32_t>(std::stoul(argv[10])) : 872U;
        const auto orbit_height = argc >= 12 ? static_cast<std::uint32_t>(std::stoul(argv[11])) : 558U;
        // Narrowing the field of view of a training view is the same close-up
        // the editor reaches by moving the eye in, without inventing a basis.
        const float zoom_fov = std::getenv("SPLAT_PROBE_FOV") != nullptr
            ? static_cast<float>(std::atof(std::getenv("SPLAT_PROBE_FOV")))
            : 0.0F;
        if (orbit_override) {
            std::cout << "orbit camera: distance=" << orbit_distance << " yaw=" << orbit_yaw
                      << " pitch=" << orbit_pitch << " fov=" << orbit_fov << " raster=" << orbit_width << 'x'
                      << orbit_height << '\n';
        }
        for (std::size_t index = 0; index < views.size(); index += stride) {
            const auto target = photara::splat::make_training_view(views[index], options);
            photara::splat::Camera orbit_camera;
            std::vector<float> orbit_target;
            if (orbit_override) {
                if (index != 0) break;
                orbit_camera = make_orbit_camera(
                    means, orbit_distance, orbit_yaw, orbit_pitch, orbit_fov, orbit_width, orbit_height);
                orbit_target.assign(
                    static_cast<std::size_t>(orbit_width) * orbit_height * 3U, 0.0F);
            }
            photara::splat::Camera camera = orbit_override ? orbit_camera : target.camera;
            if (zoom_fov > 1.0F) {
                const auto zoom_width = orbit_width;
                const auto zoom_height = orbit_height;
                const float half = zoom_fov * 0.5F * 3.14159265358979323846F / 180.0F;
                camera.width = zoom_width;
                camera.height = zoom_height;
                camera.fx = camera.fy = static_cast<float>(zoom_height) * 0.5F / std::tan(half);
                camera.cx = 0.5F * static_cast<float>(zoom_width);
                camera.cy = 0.5F * static_cast<float>(zoom_height);
            }
            require(camera.width > 0 && camera.height > 0, "the view has no resolution");

            photara::splat::RasterizeOptions raster;
            raster.active_sh_degree = model.sh_degree;
            raster.require_depth = true;
            const auto cuda = photara::splat::Rasterizer().forward(model, camera, raster);

            splat_drender::vulkan::SplatCamera vulkan_camera;
            vulkan_camera = to_vulkan_camera(camera);
            splat_drender::vulkan::SplatSettings settings;
            settings.need_depth = true;
            settings.primitive = model.render_method == photara::splat::RenderMethod::gaussian_3dgut
                ? splat_drender::vulkan::SplatPrimitive::gaussian_3dgut
                : splat_drender::vulkan::SplatPrimitive::gaussian_3dgs;
            const auto vulkan_output = vulkan.render(vulkan_camera, settings);

            const std::size_t area = static_cast<std::size_t>(camera.width) * camera.height;
            const std::vector<float> cuda_color = cuda.color.to_vector();
            const std::vector<float> cuda_alpha = cuda.alpha.to_vector();
            const std::vector<float> cuda_depth = cuda.median_depth.to_vector();
            const std::vector<float> cuda_normal = cuda.normal.to_vector();
            const std::vector<float> cuda_visibility = cuda.visibility.to_vector();
            const std::vector<int> cuda_radii = cuda.radii.to_vector_int();

            require(vulkan_output.color.size() == area * 3U, "Vulkan color has the wrong size");
            const double color_error = relative_l2(vulkan_output.color, cuda_color);
            const double alpha_error = relative_l2(vulkan_output.alpha, cuda_alpha);
            const double depth_error = relative_l2(vulkan_output.median_depth, cuda_depth);
            const double normal_error = relative_l2(vulkan_output.normal, cuda_normal);
            worst_color = std::max(worst_color, color_error);
            worst_alpha = std::max(worst_alpha, alpha_error);
            worst_depth = std::max(worst_depth, depth_error);
            worst_normal = std::max(worst_normal, normal_error);

            int radius_delta = 0;
            int radius_mismatches = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const int delta = std::abs(vulkan_output.radii[i] - cuda_radii[i]);
                radius_delta = std::max(radius_delta, delta);
                if (delta != 0) ++radius_mismatches;
            }
            std::size_t visibility_mismatches = 0;
            const std::size_t cuda_flag_count =
                static_cast<std::size_t>(std::count_if(cuda_visibility.begin(), cuda_visibility.end(),
                                                       [](float value) { return value > 0.0F; }));
            std::size_t vulkan_flag_count = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const bool left = vulkan_output.visibility[i] > 0.0F;
                const bool right = cuda_visibility[i] > 0.0F;
                if (left) ++vulkan_flag_count;
                if (left != right) ++visibility_mismatches;
            }

            std::size_t depth_pixels_over = 0;
            const double depth_max = max_absolute_difference(vulkan_output.median_depth, cuda_depth, &depth_pixels_over, 1e-3);
            const double color_max = max_absolute_difference(vulkan_output.color, cuda_color);
            const double normal_max = max_absolute_difference(vulkan_output.normal, cuda_normal);
            std::size_t depth_zero_mismatches = 0;
            for (std::size_t i = 0; i < cuda_depth.size(); ++i) {
                const bool left = vulkan_output.median_depth[i] == 0.0F;
                const bool right = cuda_depth[i] == 0.0F;
                if (left != right) ++depth_zero_mismatches;
            }

            const std::string name = orbit_override ? std::string("orbit-camera") : views[index].path.filename().string();

            // SPLAT_PARITY_DUMP=<dir> writes every forward channel of both
            // backends to disk, which is how median depth and normals are
            // inspected pixel by pixel instead of through one relative-L2
            // number. Channel-major float32, C order, plus a small manifest.
            const char* dump_directory = std::getenv("SPLAT_PARITY_DUMP");
            if (dump_directory != nullptr && *dump_directory != '\0') {
                const std::filesystem::path dump_root(dump_directory);
                const std::string stem = std::to_string(index);
                std::filesystem::create_directories(dump_root);
                dump_channel(dump_root, "cuda_color_" + stem, cuda_color);
                dump_channel(dump_root, "vulkan_color_" + stem, vulkan_output.color);
                dump_channel(dump_root, "cuda_alpha_" + stem, cuda_alpha);
                dump_channel(dump_root, "vulkan_alpha_" + stem, vulkan_output.alpha);
                dump_channel(dump_root, "cuda_depth_" + stem, cuda_depth);
                dump_channel(dump_root, "vulkan_depth_" + stem, vulkan_output.median_depth);
                dump_channel(dump_root, "cuda_normal_" + stem, cuda_normal);
                dump_channel(dump_root, "vulkan_normal_" + stem, vulkan_output.normal);
                dump_channel(dump_root, "cuda_visibility_" + stem, cuda_visibility);
                dump_channel(dump_root, "vulkan_visibility_" + stem, vulkan_output.visibility);
                dump_channel(dump_root, "cuda_radii_" + stem, cuda_radii);
                dump_channel(dump_root, "vulkan_radii_" + stem, vulkan_output.radii);
                std::ofstream meta(dump_root / ("meta_" + stem + ".txt"));
                meta << "view " << name << '\n'
                     << "width " << camera.width << '\n'
                     << "height " << camera.height << '\n'
                     << "fx " << camera.fx << '\n'
                     << "fy " << camera.fy << '\n'
                     << "cx " << camera.cx << '\n'
                     << "cy " << camera.cy << '\n'
                     << "gaussians " << count << '\n'
                     << "cuda_instances " << cuda.rendered_instances << '\n'
                     << "vulkan_instances " << vulkan_output.instance_count << '\n'
                     << "cuda_visible " << cuda_flag_count << '\n'
                     << "vulkan_visible " << vulkan_flag_count << '\n'
                     << "visibility_mismatches " << visibility_mismatches << '\n'
                     << "radius_max_delta " << radius_delta << '\n'
                     << "radius_mismatches " << radius_mismatches << '\n'
                     << "depth_max_abs " << depth_max << '\n'
                     << "depth_pixels_over_1e-3 " << depth_pixels_over << '\n'
                     << "depth_zero_mismatches " << depth_zero_mismatches << '\n'
                     << "normal_max_abs " << normal_max << '\n'
                     << "color_max_abs " << color_max << '\n';
            }

            const Image cuda_image = to_image(cuda_color, camera.width, camera.height);
            const Image vulkan_image = to_image(vulkan_output.color, camera.width, camera.height);
            const Image target_image = to_image(
                orbit_override ? orbit_target : target.rgb.to_vector(), camera.width, camera.height);
            const double pair_psnr = psnr_8bit(cuda_image, vulkan_image);
            const double cuda_psnr = psnr_8bit(cuda_image, target_image);
            const double vulkan_psnr = psnr_8bit(vulkan_image, target_image);
            total_psnr_pair += pair_psnr;
            total_psnr_cuda += cuda_psnr;
            total_psnr_vulkan += vulkan_psnr;
            ++compared;

            char line[512];
            std::snprintf(
                line, sizeof(line),
                "%-22.22s %4ux%-5u %9.2e %9.2e %9.2e %9.2e %7d/%-7d %7zu/%-7zu %4d/%-9d %9zu  %5.2f/%.2f/%.2f\n",
                name.c_str(), camera.width, camera.height, color_error, alpha_error, depth_error,
                normal_error, cuda.rendered_instances, vulkan_output.instance_count, cuda_flag_count,
                vulkan_flag_count, radius_delta, radius_mismatches, visibility_mismatches,
                pair_psnr, cuda_psnr, vulkan_psnr);
            std::cout << line;

            const std::string stem = std::to_string(index);
            photara::io::save_rgb_png(
                photara::io::RgbImage{camera.width, camera.height, cuda_image.pixels}, output / ("cuda_" + stem + ".png"));
            photara::io::save_rgb_png(
                photara::io::RgbImage{camera.width, camera.height, vulkan_image.pixels}, output / ("vulkan_" + stem + ".png"));
            photara::io::save_rgb_png(
                photara::io::RgbImage{camera.width, camera.height, target_image.pixels}, output / ("target_" + stem + ".png"));
            const Image delta = difference_image(cuda_image, vulkan_image, 8);
            photara::io::save_rgb_png(
                photara::io::RgbImage{camera.width, camera.height, delta.pixels}, output / ("delta_" + stem + ".png"));
            std::cout << "    mean|delta|=" << mean_absolute_8bit(cuda_image, vulkan_image)
                      << "/255 max|color|=" << color_max
                      << " depth: max|d|=" << depth_max << " >1e-3 px=" << depth_pixels_over
                      << " zero_mm=" << depth_zero_mismatches
                      << " normal: max|d|=" << normal_max
                      << " files=cuda_/vulkan_/target_/delta_" << stem << ".png\n";
        }
        require(compared > 0, "no views were rendered");
        std::cout << "\nworst relative L2 over " << compared << " views: color=" << worst_color
                  << " alpha=" << worst_alpha << " depth=" << worst_depth << " normal=" << worst_normal << '\n';
        std::cout << "mean 8-bit PSNR: cuda-vs-vulkan=" << total_psnr_pair / compared
                  << " cuda-vs-photo=" << total_psnr_cuda / compared
                  << " vulkan-vs-photo=" << total_psnr_vulkan / compared << '\n';
        std::cout << "images in " << output.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
