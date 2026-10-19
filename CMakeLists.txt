# Wet Mixwell: builds the Vulkan app.
cmake_minimum_required(VERSION 3.24)
project(WetMixwell LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The Vulkan SDK (headers, the vulkan-1 loader library, glslc), found via VULKAN_SDK.
find_package(Vulkan REQUIRED)

# Libraries downloaded once at configure time, pinned to exact versions.
include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw                       # window + mouse/keyboard input (zlib license)
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE)
FetchContent_Declare(vk-bootstrap               # instance/device/swapchain setup (MIT license)
    GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
    GIT_TAG v1.4.363                            # matches the installed SDK version
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(glfw vk-bootstrap)

add_executable(wet_mixwell
    src/main.cpp
    src/vk_context.cpp
    src/swapchain.cpp
    src/renderer.cpp)
target_link_libraries(wet_mixwell PRIVATE Vulkan::Vulkan glfw vk-bootstrap::vk-bootstrap)
if(MSVC)
    target_compile_options(wet_mixwell PRIVATE /W4)
endif()
