#include "ui.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <GLFW/glfw3.h>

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

bool buildUi(const VkContext& ctx, const Renderer& r, bool& vsync, BrushSettings& brush) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::Begin("Wet Mixwell", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Text("GPU: %s", ctx.gpu.properties.deviceName);
    ImGui::Text("Render size: %u x %u", r.renderSize.width, r.renderSize.height);
    ImGui::Text("Samples per pixel: %u", r.sampleCount);

    ImGui::SeparatorText("GPU time per pass");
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

    ImGui::SeparatorText("Brush");
    ImGui::TextUnformatted("Left drag: stroke    Right click: ink drop");
    ImGui::SliderFloat("drop radius", &brush.dropRadius, 0.005f, 0.2f, "%.3f");
    ImGui::ColorEdit3("drop color", brush.dropColor);
    ImGui::SliderFloat("stroke width (eps)", &brush.strokeEps, 0.002f, 0.05f, "%.3f");
    ImGui::Text("Events: %u (diffusivity D = %g)", r.eventCount, r.diffusivity);
    bool clear = ImGui::Button("Clear canvas");

    ImGui::SeparatorText("Settings");
    ImGui::Checkbox("vsync (key V)", &vsync);
    ImGui::Text("CPU frame rate: %.0f fps (not a GPU measurement)", ImGui::GetIO().Framerate);
    if (validationEnabled()) ImGui::Text("Validation messages: %d", validationMessageCount());
    else ImGui::TextUnformatted("Validation: off (Release build)");
    ImGui::End();
    return clear;
}
