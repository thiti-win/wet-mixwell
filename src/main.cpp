// Wet Mixwell: entry point. Opens a window, connects to the GPU, runs the frame loop.
//
// Usage: wet_mixwell [--frames N]     (--frames: quit by itself after N frames)
#include "vk_context.h"

#include <GLFW/glfw3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

int main(int argc, char** argv) {
    long maxFrames = -1;   // -1 = run until the window is closed
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--frames") == 0) maxFrames = std::atol(argv[i + 1]);

    try {
        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // Vulkan draws, not OpenGL
        GLFWwindow* window = glfwCreateWindow(1280, 720, "Wet Mixwell", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");

        VkContext ctx = createContext(window);

        // Frame loop. Nothing is drawn yet; that comes with the swapchain (step B2).
        for (long frame = 0; !glfwWindowShouldClose(window) && frame != maxFrames; ++frame)
            glfwPollEvents();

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
