#include "swapchain.h"

Swapchain createSwapchain(const VkContext& ctx, uint32_t width, uint32_t height, bool vsync,
                          const Swapchain* old) {
    vkb::SwapchainBuilder builder(ctx.device);
    builder.set_desired_format({kSwapchainFormat, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_present_mode(vsync ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR)
        .set_desired_extent(width, height)
        // We copy into the images (TRANSFER_DST); drawing the UI into them
        // (COLOR_ATTACHMENT) is allowed by default.
        .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (old) builder.set_old_swapchain(old->vkb);

    Swapchain sc;
    sc.vkb = unwrap(builder.build(), "create swapchain");
    if (sc.vkb.image_format != kSwapchainFormat)
        throw std::runtime_error("swapchain format B8G8R8A8_UNORM is not available");
    sc.images = unwrap(sc.vkb.get_images(), "get swapchain images");
    sc.views = unwrap(sc.vkb.get_image_views(), "get swapchain image views");
    return sc;
}

void destroySwapchain(Swapchain& sc) {
    sc.vkb.destroy_image_views(sc.views);
    vkb::destroy_swapchain(sc.vkb);
}
