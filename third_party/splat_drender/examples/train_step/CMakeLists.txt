cmake_minimum_required(VERSION 3.28)
project(splat_train_step LANGUAGES CXX)

find_package(photara_tensor CONFIG REQUIRED)
find_package(splat_drender CONFIG REQUIRED)

add_executable(splat_train_step main.cpp)
target_link_libraries(splat_train_step PRIVATE photara_tensor::photara_tensor splat_drender::vulkan)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME splat_drender.consumer_train_step COMMAND splat_train_step)
endif()
