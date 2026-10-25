#include "ui.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <GLFW/glfw3.h>

#include <cmath>

void initUi(const VkContext& ctx, GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;   // don't save panel positions to an imgui.ini file

    // Scale the panel on high-DPI screens (e.g. 150% in Windows display settings).
    float scale = ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor());
    ImGui::GetStyle().ScaleAllSizes(scale);
    ImGui::GetStyle().FontScaleDpi = scale;

    // Input: ImGui adds its own GLFW callbacks and still forwards events to ours.
    ImGui_ImplGlfw_InitForVulkan(window, true);

    // Drawing: ImGui creates its own pipeline, font texture and descriptor pool.
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = ctx.instance.instance;
    info.PhysicalDevice = ctx.gpu.physical_device;
    info.Device = ctx.device.device;
    info.QueueFamily = ctx.queueFamily;
    info.Queue = ctx.queue;                    // also used once to upload the font texture
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE;
    info.MinImageCount = 2;
    info.ImageCount = kFramesInFlight;         // one vertex buffer per frame in flight
    info.UseDynamicRendering = true;           // draw with vkCmdBeginRendering, no render pass objects
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &kSwapchainFormat;
    info.CheckVkResultFn = [](VkResult result) { check(result, "ImGui Vulkan backend"); };
    if (!ImGui_ImplVulkan_Init(&info)) throw std::runtime_error("ImGui Vulkan backend init failed");
}

void shutdownUi() {
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

UiActions buildUi(const VkContext& ctx, const Renderer& r, UiState& state, float& diffusivity) {
    UiActions actions;
    BrushSettings& brush = state.brush;
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::Begin("Wet Mixwell", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Text("GPU: %s", ctx.gpu.properties.deviceName);
    ImGui::Text("Render size: %u x %u   Samples per pixel: %u", r.renderSize.width, r.renderSize.height,
                r.sampleCount);

    // Each section can be folded away by clicking its header.
    if (ImGui::CollapsingHeader("GPU time per pass", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("median of the last %zu frames", timerSampleCount(r.timer));
        if (ImGui::BeginTable("timings", 2, ImGuiTableFlags_RowBg)) {
            float sum = 0.0f;
            for (uint32_t pass = 0; pass < r.timer.passNames.size(); ++pass) {
                float ms = timerMedianMs(r.timer, pass);
                sum += ms;
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(r.timer.passNames[pass].c_str());
                ImGui::TableNextColumn();
                ImGui::Text("%.3f ms", ms);
            }
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted("sum");
            ImGui::TableNextColumn();
            ImGui::Text("%.3f ms", sum);
            ImGui::EndTable();
        }
    }

    if (ImGui::CollapsingHeader("Ink and strokes", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextUnformatted("Right click: ink drop    Left drag: stroke");
        ImGui::SliderFloat("drop radius", &brush.dropRadius, 0.005f, 0.2f, "%.3f");
        ImGui::ColorEdit3("drop color", brush.dropColor);
        ImGui::SliderFloat("stroke width (eps)", &brush.strokeEps, 0.002f, 0.05f, "%.3f");
    }

    if (ImGui::CollapsingHeader("Combs (arrow keys)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("tine spacing", &brush.combSpacing, 0.02f, 0.2f, "%.3f");
        ImGui::SliderFloat("tine width (eps)", &brush.combEps, 0.002f, 0.05f, "%.3f");
        if (ImGui::Button("Right")) actions.comb = CombDirection::Right;
        ImGui::SameLine();
        if (ImGui::Button("Left")) actions.comb = CombDirection::Left;
        ImGui::SameLine();
        if (ImGui::Button("Down")) actions.comb = CombDirection::Down;
        ImGui::SameLine();
        if (ImGui::Button("Up")) actions.comb = CombDirection::Up;
        ImGui::Checkbox("shift Left/Up by half a spacing (off: Left undoes Right)", &brush.combShift);
    }

    if (ImGui::CollapsingHeader("Diffusion", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("D (diffusivity)", &diffusivity, 0.0f, 1e-3f, "%.1e", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("wait length", &brush.waitDt, 0.1f, 5.0f, "%.1f");
        actions.wait = ImGui::Button("Wait (key W)");
        ImGui::SameLine();
        // How far one wait spreads the ink: sqrt(2 D dt) canvas units, also shown in pixels.
        float spread = std::sqrt(2.0f * diffusivity * brush.waitDt);
        float pixelsPerUnit = static_cast<float>(r.renderSize.height) / (r.view[3] - r.view[1]);
        if (diffusivity > 0.0f) ImGui::TextDisabled("one wait spreads ink by %.4f (%.0f px)", spread, spread * pixelsPerUnit);
        else ImGui::TextDisabled("D is 0: waits do nothing");
        ImGui::TextDisabled("While you draw, D is 0 (sharp preview); it comes back on release.");
    }

    if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Events: %u", r.eventCount);
        ImGui::SameLine();
        actions.undo = ImGui::Button("Undo (Z)");
        ImGui::SameLine();
        actions.clear = ImGui::Button("Clear canvas");
        ImGui::InputText("file", state.scenePath, sizeof(state.scenePath));
        actions.save = ImGui::Button("Save");
        ImGui::SameLine();
        actions.load = ImGui::Button("Load");
        if (!state.status.empty()) {
            ImGui::SameLine();
            ImGui::TextUnformatted(state.status.c_str());
        }
    }

    if (ImGui::CollapsingHeader("View and samples")) {
        ImGui::TextUnformatted("Mouse wheel: zoom    Middle drag: pan");
        actions.resetView = ImGui::Button("Reset view");
        ImGui::SliderInt("max samples (0 = no limit)", &state.maxSamples, 0, 1024, "%d",
                         ImGuiSliderFlags_Logarithmic);
        actions.restart = ImGui::Button("Restart average");
        ImGui::SameLine();
        ImGui::TextDisabled("max 1 + restart: one sample per pixel (grainy with D > 0)");
    }

    if (ImGui::CollapsingHeader("Settings")) {
        ImGui::Checkbox("vsync (key V)", &state.vsync);
        ImGui::Text("CPU frame rate: %.0f fps (not a GPU measurement)", ImGui::GetIO().Framerate);
    }
    if (validationEnabled()) ImGui::Text("Validation messages: %d", validationMessageCount());
    else ImGui::TextUnformatted("Validation: off (Release build)");
    ImGui::End();
    return actions;
}
