// Wet Mixwell: entry point. Opens a window, connects to the GPU, runs the frame loop.
//
// Usage: wet_mixwell [--scene FILE] [--size W H] [--frames N] [--save FILE] [--no-vsync]
//   --scene FILE  scene to render (default scenes/drops.json, relative to the repo folder)
//   --size W H    pixels computed per frame (default 1920 1080)
//   --view X0 Y0 X1 Y1  canvas area to show, top-left to bottom-right (default: the canvas's
//                 full height 0..1, centered, width from the aspect ratio)
//   --frames N    quit by itself after N frames (prints the GPU timings at exit)
//   --save FILE   at exit, save the averaged image (float32 RGB) as a NumPy .npy file
//                 (default: 1 frame, so 1 sample per pixel; --frames N gives N samples)
//   --no-vsync    start with vsync off (needed for timing runs); key V toggles it
//   --hidden      render into an invisible window (for test tools: nothing pops up, and
//                 a window that can't be minimized can't pause the run)
//   --replay K    start with an empty canvas and add the scene's events one by one, one
//                 every K frames (watch a scene being built; uses the same path as drawing)
#include "interaction.h"
#include "renderer.h"
#include "ui.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool g_windowResized = false;   // set by GLFW when the window size changes
bool g_toggleVsync = false;     // set when the V key is pressed
std::vector<int> g_keysPressed; // arrow keys and W pressed since the last frame
}

int main(int argc, char** argv) {
    std::string scenePath = "scenes/drops.json";
    std::string savePath;   // empty = don't save
    VkExtent2D renderSize = kDefaultRenderSize;
    float view[4] = {};
    bool customView = false;
    long maxFrames = -1;    // -1 = run until the window is closed
    bool vsync = true;
    bool hidden = false;
    long replayEvery = 0;   // 0 = no replay
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--scene") == 0 && i + 1 < argc) scenePath = argv[++i];
        else if (std::strcmp(argv[i], "--save") == 0 && i + 1 < argc) savePath = argv[++i];
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) maxFrames = std::atol(argv[++i]);
        else if (std::strcmp(argv[i], "--no-vsync") == 0) vsync = false;
        else if (std::strcmp(argv[i], "--hidden") == 0) hidden = true;
        else if (std::strcmp(argv[i], "--replay") == 0 && i + 1 < argc) replayEvery = std::atol(argv[++i]);
        else if (std::strcmp(argv[i], "--size") == 0 && i + 2 < argc) {
            renderSize.width = static_cast<uint32_t>(std::atol(argv[++i]));
            renderSize.height = static_cast<uint32_t>(std::atol(argv[++i]));
        } else if (std::strcmp(argv[i], "--view") == 0 && i + 4 < argc) {
            for (float& v : view) v = static_cast<float>(std::atof(argv[++i]));
            customView = true;
        }
    }
    if (renderSize.width == 0 || renderSize.height == 0) {
        std::fprintf(stderr, "error: --size needs two positive numbers\n");
        return 1;
    }
    if (!savePath.empty() && maxFrames < 0) maxFrames = 1;   // saving: one frame is enough

    std::string timings;   // GPU timing summary, printed at exit
    try {
        Scene scene = loadScene(scenePath);   // first, so a bad file fails before any window opens
        std::printf("scene: %s (%zu events)\n", scenePath.c_str(), scene.events.size());
        std::vector<GpuEvent> toReplay;       // with --replay: events still to be added
        if (replayEvery > 0) std::swap(toReplay, scene.events);
        size_t replayed = 0;

        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // Vulkan draws, not OpenGL
        if (hidden) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        GLFWwindow* window = glfwCreateWindow(1280, 720, "Wet Mixwell", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int, int) { g_windowResized = true; });
        glfwSetKeyCallback(window, [](GLFWwindow*, int key, int, int action, int) {
            if (action != GLFW_PRESS) return;
            if (key == GLFW_KEY_V) g_toggleVsync = true;
            else g_keysPressed.push_back(key);   // handled in the frame loop
        });

        VkContext ctx = createContext(window);
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        Swapchain swapchain = createSwapchain(ctx, width, height, vsync);
        Renderer renderer = createRenderer(ctx, scene, renderSize);
        if (customView) std::copy(std::begin(view), std::end(view), renderer.view);
        initUi(ctx, window);   // after our GLFW callbacks, so ImGui forwards events to them
        BrushSettings brush;
        MouseState mouse;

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

        for (long frame = 0; !glfwWindowShouldClose(window) && frame != maxFrames; ++frame) {
            glfwPollEvents();

            // Build this frame's UI panel. The vsync checkbox and the V key both change wantVsync.
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            bool wantVsync = vsync;
            UiActions actions = buildUi(ctx, renderer, wantVsync, brush, scene.diffusivity);
            ImGui::Render();
            // Keyboard shortcuts ask for the same things as the panel's buttons (ignored
            // while the panel is using the keyboard, e.g. when typing a number).
            for (int key : g_keysPressed) {
                if (ImGui::GetIO().WantCaptureKeyboard) break;
                if (key == GLFW_KEY_RIGHT) actions.comb = CombDirection::Right;
                if (key == GLFW_KEY_LEFT) actions.comb = CombDirection::Left;
                if (key == GLFW_KEY_DOWN) actions.comb = CombDirection::Down;
                if (key == GLFW_KEY_UP) actions.comb = CombDirection::Up;
                if (key == GLFW_KEY_W) actions.wait = true;
            }
            g_keysPressed.clear();
            if (g_toggleVsync) {
                g_toggleVsync = false;
                wantVsync = !vsync;
            }
            if (wantVsync != vsync) {
                vsync = wantVsync;
                rebuildSwapchain();
            }

            // Editing: Clear empties the canvas; combs, waits, the mouse and --replay add
            // events at the end. The GPU then gets the new event list (only the new part
            // is written).
            if (actions.clear) {
                scene.events.clear();
                setEvents(ctx, renderer, scene.events, 0);
            }
            size_t firstNew = scene.events.size();
            if (actions.comb && scene.events.size() < kMaxEvents)
                scene.events.push_back(makeComb(brush, renderer.view, *actions.comb));
            if (actions.wait && scene.events.size() < kMaxEvents) scene.events.push_back(makeWait(brush.waitDt));
            handleMouse(window, renderer.view, brush, mouse, scene.events);
            if (replayed < toReplay.size() && frame % replayEvery == 0)   // --replay: next event
                scene.events.push_back(toReplay[replayed++]);
            if (firstNew < scene.events.size()) setEvents(ctx, renderer, scene.events, firstNew);

            // D = 0 preview: while a stroke is being drawn, no diffusion, so the picture stays
            // sharp and noise-free; on release the real D returns and the average restarts.
            setDiffusivity(renderer, mouse.drawing ? 0.0f : scene.diffusivity);

            bool ok = drawFrame(ctx, swapchain, renderer, ImGui::GetDrawData());
            if (!ok || g_windowResized) {
                g_windowResized = false;
                rebuildSwapchain();
            }
        }

        vkDeviceWaitIdle(ctx.device.device);   // let the GPU finish before saving or destroying anything
        if (!savePath.empty()) {
            saveImage(ctx, renderer, savePath);
            std::printf("saved %ux%u image, %u samples per pixel, to %s\n", renderSize.width, renderSize.height,
                        renderer.sampleCount, savePath.c_str());
        }
        if (timerSampleCount(renderer.timer) > 0)   // none when only 1-2 frames ran (still in flight)
            timings = "GPU time per pass, median of " + std::to_string(timerSampleCount(renderer.timer)) +
                      " frames (" + string_VkPresentModeKHR(swapchain.vkb.present_mode) + "): " +
                      timerSummary(renderer.timer);
        shutdownUi();
        destroyRenderer(ctx, renderer);
        destroySwapchain(swapchain);
        destroyContext(ctx);
        glfwDestroyWindow(window);
        glfwTerminate();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (!timings.empty()) std::printf("%s\n", timings.c_str());
    std::printf("validation messages: %d\n", validationMessageCount());
    return validationMessageCount() == 0 ? 0 : 2;
}
