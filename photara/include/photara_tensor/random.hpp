#pragma once
#include <cstdint>
#include <mutex>
#include <random>

namespace photara::tensor {
struct HostRandom {
    std::unique_lock<std::mutex> lock;
    std::mt19937_64& engine;
};
HostRandom host_random();
std::uint64_t next_device_seed();
void manual_seed(std::uint64_t seed);
}
