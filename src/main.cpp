// Wet Mixwell: entry point. Opens a window, connects to the GPU, runs the frame loop.
//
// Usage: wet_mixwell [--frames N]     (--frames: quit by itself after N frames)
#include "renderer.h"

#include <GLFW/glfw3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
bool g_windowResized = false;   // set by GLFW when the window size changes
}

int main(int argc, char** argv) {
    long maxFrames = -1;   // -1 = run until the window is closed
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--frames") == 0) maxFrames = std::atol(argv[i + 1]);

    try {
        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // Vulkan draws, not OpenGL
        GLFWwindow* window = glfwCreateWindow(1280, 720, "Wet Mixwell", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int, int) { g_windowResized = true; });

        VkContext ctx = createContext(window);
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        Swapchain swapchain = createSwapchain(ctx, width, height);
        Renderer renderer = createRenderer(ctx);

        // Rebuild the swapchain at the new window size. While minimized (size 0),
        // wait for the window to come back instead of drawing.
        auto rebuildSwapchain = [&] {
            glfwGetFramebufferSize(window, &width, &height);
            while ((width == 0 || height == 0) && !glfwWindowShouldClose(window)) {
                glfwWaitEvents();
                glfwGetFramebufferSize(window, &width, &height);
            }
            if (width == 0 || height == 0) return;   // closed while minimized
            vkDeviceWaitIdle(ctx.device.device);     // GPU must stop using the old images first
            Swapchain fresh = createSwapchain(ctx, width, height, &swapchain);
            destroySwapchain(swapchain);
            swapchain = fresh;
        };

        for (long frame = 0; !glfwWindowShouldClose(window) && frame != maxFrames; ++frame) {
            glfwPollEvents();
            bool ok = drawFrame(ctx, swapchain, renderer, static_cast<float>(glfwGetTime()));
            if (!ok || g_windowResized) {
                g_windowResized = false;
                rebuildSwapchain();
            }
        }

        vkDeviceWaitIdle(ctx.device.device);   // let the GPU finish before destroying anything
        destroyRenderer(ctx, renderer);
        destroySwapchain(swapchain);
        destroyContext(ctx);
        glfwDestroyWindow(window);
        glfwTerminate();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("validation messages: %d\n", validationMessageCount());
    return validationMessageCount() == 0 ? 0 : 2;
}
