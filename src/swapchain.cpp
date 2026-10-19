#include "swapchain.h"

Swapchain createSwapchain(const VkContext& ctx, uint32_t width, uint32_t height, bool vsync,
                          const Swapchain* old) {
    vkb::SwapchainBuilder builder(ctx.device);
    // UNORM: the color numbers we write are shown as they are, with no extra gamma step.
    // The Python reference saves its PNGs the same way, so the two compare 1:1.
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_present_mode(vsync ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR)
        .set_desired_extent(width, height)
        .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT);  // we clear and copy into them
    if (old) builder.set_old_swapchain(old->vkb);

    Swapchain sc;
    sc.vkb = unwrap(builder.build(), "create swapchain");
    if (sc.vkb.image_format != VK_FORMAT_B8G8R8A8_UNORM)
        throw std::runtime_error("swapchain format B8G8R8A8_UNORM is not available");
    sc.images = unwrap(sc.vkb.get_images(), "get swapchain images");
    return sc;
}

void destroySwapchain(Swapchain& sc) { vkb::destroy_swapchain(sc.vkb); }
