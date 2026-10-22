# Wet Mixwell: builds the Vulkan app.
# One-command build (configure + build, see CMakePresets.json):
#   cmake --workflow --preset release      (or: debug)
cmake_minimum_required(VERSION 3.25)
project(WetMixwell LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The Vulkan SDK (headers, the vulkan-1 loader library, glslc), found via VULKAN_SDK.
find_package(Vulkan REQUIRED COMPONENTS glslc)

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
FetchContent_Declare(vma                        # GPU memory allocator (MIT license)
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.4.0
    GIT_SHALLOW TRUE)
FetchContent_Declare(imgui                      # on-screen UI panel (MIT license)
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.9
    GIT_SHALLOW TRUE)
FetchContent_Declare(json                       # reads the scene files (MIT license)
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(glfw vk-bootstrap vma imgui json)

# Dear ImGui has no CMake build of its own: compile its core files and its GLFW
# (input) and Vulkan (drawing) backends into a small library here.
add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw Vulkan::Vulkan)

# Shaders: glslc compiles each GLSL file to SPIR-V, written as a list of numbers
# (build/shaders/<name>.inc) that the C++ code #includes, so the program has no
# separate shader files to find at runtime.
set(SHADERS
    shaders/walk.comp
    shaders/resolve.comp)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)
foreach(shader ${SHADERS})
    get_filename_component(name ${shader} NAME)
    set(out ${SHADER_OUT_DIR}/${name}.inc)
    add_custom_command(
        OUTPUT ${out}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT_DIR}
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -O -mfmt=num -o ${out} ${CMAKE_SOURCE_DIR}/${shader}
        DEPENDS ${shader}
        COMMENT "glslc ${shader}")
    list(APPEND SHADER_OUTPUTS ${out})
endforeach()
add_custom_target(shaders DEPENDS ${SHADER_OUTPUTS})

add_executable(wet_mixwell
    src/main.cpp
    src/vk_context.cpp
    src/vma.cpp
    src/swapchain.cpp
    src/gpu_image.cpp
    src/gpu_buffer.cpp
    src/compute_pass.cpp
    src/scene.cpp
    src/npy.cpp
    src/gpu_timer.cpp
    src/renderer.cpp
    src/interaction.cpp
    src/ui.cpp)
add_dependencies(wet_mixwell shaders)
target_include_directories(wet_mixwell PRIVATE ${SHADER_OUT_DIR})
target_link_libraries(wet_mixwell PRIVATE
    Vulkan::Vulkan glfw vk-bootstrap::vk-bootstrap GPUOpen::VulkanMemoryAllocator imgui
    nlohmann_json::nlohmann_json)
if(MSVC)
    target_compile_options(wet_mixwell PRIVATE /W4)
endif()
