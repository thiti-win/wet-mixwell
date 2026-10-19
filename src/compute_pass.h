// One compute shader, ready to run: its pipeline, plus the descriptor set that tells
// the shader which images to use.
#pragma once
#include "vk_context.h"

#include <span>
#include <vector>

struct ComputePass {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;   // the shape: "binding 0 is a storage image", ...
    VkPipelineLayout layout = VK_NULL_HANDLE;           // set layout + push constant size
    VkPipeline pipeline = VK_NULL_HANDLE;               // the shader, compiled for this GPU
    VkDescriptorPool pool = VK_NULL_HANDLE;             // memory the descriptor set lives in
    VkDescriptorSet set = VK_NULL_HANDLE;               // the actual images plugged into the bindings
};

// spirv: the compiled shader. storageImages: image views for bindings 0, 1, 2, ...
// (used in layout GENERAL). pushConstantBytes: size of the shader's push_constant block.
ComputePass createComputePass(const VkContext& ctx, std::span<const uint32_t> spirv,
                              const std::vector<VkImageView>& storageImages,
                              uint32_t pushConstantBytes);
void destroyComputePass(const VkContext& ctx, ComputePass& pass);
