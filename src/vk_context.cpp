#include "vk_context.h"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <cstdio>

namespace {

#ifdef NDEBUG
constexpr bool kValidation = false;   // Release build: no checking, full speed
#else
constexpr bool kValidation = true;    // Debug build: validation layer on
#endif

int g_validationMessages = 0;

// The validation layer calls this whenever it finds a problem. We print and count.
VKAPI_ATTR VkBool32 VKAPI_CALL onValidationMessage(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    ++g_validationMessages;
    const char* level =
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" : "WARNING";
    std::fprintf(stderr, "[validation %s] %s\n\n", level, data->pMessage);
    return VK_FALSE;   // let the Vulkan call continue; we only report
}

}  // namespace

VkContext createContext(GLFWwindow* window) {
    VkContext ctx;

    // 1. Instance. In Debug, require the validation layer and also turn on
    //    synchronization validation, which catches missing or wrong barriers.
    vkb::InstanceBuilder instanceBuilder;
    instanceBuilder.set_app_name("Wet Mixwell").require_api_version(1, 3, 0);
    if (kValidation) {
        instanceBuilder.enable_validation_layers()
            .set_debug_callback(onValidationMessage)
            .add_validation_feature_enable(VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);
    }
    ctx.instance = unwrap(instanceBuilder.build(), "create instance");

    // 2. Surface: lets Vulkan show images in the GLFW window.
    if (glfwCreateWindowSurface(ctx.instance.instance, window, nullptr, &ctx.surface) != VK_SUCCESS)
        throw std::runtime_error("create window surface");

    // 3. Pick the GPU. This laptop also has an Intel GPU, so we require a discrete GPU
    //    with Vulkan 1.3 and the two 1.3 features we use.
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.synchronization2 = VK_TRUE;   // the newer, clearer barrier API
    features13.dynamicRendering = VK_TRUE;   // draw the UI overlay without render-pass objects
    ctx.gpu = unwrap(vkb::PhysicalDeviceSelector(ctx.instance)
                         .set_surface(ctx.surface)
                         .set_minimum_version(1, 3)
                         .set_required_features_13(features13)
                         .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
                         .allow_any_gpu_device_type(false)
                         .select(),
                     "select GPU");

    // Optional, for profiling: VK_KHR_pipeline_executable_properties lets the driver report
    // what its compiler made of our shaders (registers per thread, instruction counts...).
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR statsFeature{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    statsFeature.pipelineExecutableInfo = VK_TRUE;
    ctx.pipelineStats = ctx.gpu.enable_extension_if_present(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) &&
                        ctx.gpu.enable_extension_features_if_present(statsFeature);

    // 4. Logical device and one queue. We need the same queue to also present
    //    (show images on screen); true on NVIDIA, checked here to be sure.
    ctx.device = unwrap(vkb::DeviceBuilder(ctx.gpu).build(), "create device");
    ctx.queue = unwrap(ctx.device.get_queue(vkb::QueueType::graphics), "get queue");
    ctx.queueFamily = unwrap(ctx.device.get_queue_index(vkb::QueueType::graphics), "get queue index");
    if (unwrap(ctx.device.get_queue_index(vkb::QueueType::present), "get present queue") != ctx.queueFamily)
        throw std::runtime_error("GPU needs a separate present queue (not supported)");

    // 5. Memory allocator (VMA): picks the right kind of GPU memory for each image or buffer.
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.instance = ctx.instance.instance;
    allocatorInfo.physicalDevice = ctx.gpu.physical_device;
    allocatorInfo.device = ctx.device.device;
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    check(vmaCreateAllocator(&allocatorInfo, &ctx.allocator), "create memory allocator");

    uint32_t api = ctx.gpu.properties.apiVersion;
    std::printf("GPU: %s (Vulkan %u.%u), validation %s\n", ctx.gpu.properties.deviceName,
                VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), kValidation ? "on" : "off");
    return ctx;
}

void destroyContext(VkContext& ctx) {
    // Destroy in reverse order of creation. The validation layer reports anything left over.
    vmaDestroyAllocator(ctx.allocator);
    vkb::destroy_device(ctx.device);
    vkb::destroy_surface(ctx.instance, ctx.surface);
    vkb::destroy_instance(ctx.instance);   // also removes the validation message callback
}

bool validationEnabled() { return kValidation; }
int validationMessageCount() { return g_validationMessages; }
