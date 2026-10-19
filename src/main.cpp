// Wet Mixwell: entry point. Opens a window, connects to the GPU, runs the frame loop.
//
// Usage: wet_mixwell [--frames N] [--no-vsync]
//   --frames N   quit by itself after N frames (prints the GPU timings at exit)
//   --no-vsync   start with vsync off (needed for timing runs); key V toggles it
#include "renderer.h"

#include <GLFW/glfw3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
bool g_windowResized = false;   // set by GLFW when the window size changes
bool g_toggleVsync = false;     // set when the V key is pressed
}

int main(int argc, char** argv) {
    long maxFrames = -1;   // -1 = run until the window is closed
    bool vsync = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) maxFrames = std::atol(argv[++i]);
        else if (std::strcmp(argv[i], "--no-vsync") == 0) vsync = false;
    }

    std::string timings;   // GPU timing summary, printed at exit
    try {
        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // Vulkan draws, not OpenGL
        GLFWwindow* window = glfwCreateWindow(1280, 720, "Wet Mixwell", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int, int) { g_windowResized = true; });
        glfwSetKeyCallback(window, [](GLFWwindow*, int key, int, int action, int) {
            if (key == GLFW_KEY_V && action == GLFW_PRESS) g_toggleVsync = true;
        });

        VkContext ctx = createContext(window);
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        Swapchain swapchain = createSwapchain(ctx, width, height, vsync);
        Renderer renderer = createRenderer(ctx);

        // Rebuild the swapchain at the current window size and vsync setting. While
        // minimized (size 0), wait for the window to come back instead of drawing.
        auto rebuildSwapchain = [&] {
            glfwGetFramebufferSize(window, &width, &height);
            while ((width == 0 || height == 0) && !glfwWindowShouldClose(window)) {
                glfwWaitEvents();
                glfwGetFramebufferSize(window, &width, &height);
            }
            if (width == 0 || height == 0) return;   // closed while minimized
            vkDeviceWaitIdle(ctx.device.device);     // GPU must stop using the old images first
            Swapchain fresh = createSwapchain(ctx, width, height, vsync, &swapchain);
            destroySwapchain(swapchain);
            swapchain = fresh;
        };

        double lastTitleUpdate = glfwGetTime();
        long framesSinceTitle = 0;
        for (long frame = 0; !glfwWindowShouldClose(window) && frame != maxFrames; ++frame) {
            glfwPollEvents();
            if (g_toggleVsync) {
                g_toggleVsync = false;
                vsync = !vsync;
                rebuildSwapchain();
            }
            bool ok = drawFrame(ctx, swapchain, renderer, static_cast<float>(glfwGetTime()));
            if (!ok || g_windowResized) {
                g_windowResized = false;
                rebuildSwapchain();
            }

            // Twice a second, show the GPU timings in the window title. The fps number is
            // only a rough CPU-side count; the ms values come from GPU timestamps.
            ++framesSinceTitle;
            double now = glfwGetTime();
            if (now - lastTitleUpdate >= 0.5) {
                std::string title = "Wet Mixwell | " + timerSummary(renderer.timer) +
                                    (swapchain.vkb.present_mode == VK_PRESENT_MODE_FIFO_KHR ? " | vsync on" : " | vsync off") +
                                    " | " + std::to_string(static_cast<int>(framesSinceTitle / (now - lastTitleUpdate))) + " fps";
                glfwSetWindowTitle(window, title.c_str());
                lastTitleUpdate = now;
                framesSinceTitle = 0;
            }
        }

        vkDeviceWaitIdle(ctx.device.device);   // let the GPU finish before destroying anything
        timings = "GPU time per pass, median of " + std::to_string(timerSampleCount(renderer.timer)) +
                  " frames (" + string_VkPresentModeKHR(swapchain.vkb.present_mode) + "): " +
                  timerSummary(renderer.timer);
        destroyRenderer(ctx, renderer);
        destroySwapchain(swapchain);
        destroyContext(ctx);
        glfwDestroyWindow(window);
        glfwTerminate();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", timings.c_str());
    std::printf("validation messages: %d\n", validationMessageCount());
    return validationMessageCount() == 0 ? 0 : 2;
}
