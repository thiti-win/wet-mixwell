// One compute shader, ready to run: its pipeline, plus the descriptor set that tells
// the shader which images and buffers to use.
#pragma once
#include "vk_context.h"

#include <span>
#include <vector>

struct ComputePass {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;   // the shape: "binding 0 is a storage image", ...
    VkPipelineLayout layout = VK_NULL_HANDLE;           // set layout + push constant size
    VkPipeline pipeline = VK_NULL_HANDLE;               // the shader, compiled for this GPU
    VkDescriptorPool pool = VK_NULL_HANDLE;             // memory the descriptor set lives in
    VkDescriptorSet set = VK_NULL_HANDLE;               // the actual resources plugged into the bindings
};

// One resource the shader uses. Its binding number is its position in the list.
struct PassResource {
    VkDescriptorType type;                 // STORAGE_IMAGE or STORAGE_BUFFER
    VkImageView image = VK_NULL_HANDLE;    // for a storage image (used in layout GENERAL)
    VkBuffer buffer = VK_NULL_HANDLE;      // for a storage buffer (the whole buffer)
};
inline PassResource storageImage(VkImageView view) { return {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, view, VK_NULL_HANDLE}; }
inline PassResource storageBuffer(VkBuffer buffer) { return {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_NULL_HANDLE, buffer}; }

// spirv: the compiled shader. resources: bindings 0, 1, 2, ... in order.
// pushConstantBytes: size of the shader's push_constant block.
ComputePass createComputePass(const VkContext& ctx, std::span<const uint32_t> spirv,
                              const std::vector<PassResource>& resources,
                              uint32_t pushConstantBytes);
void destroyComputePass(const VkContext& ctx, ComputePass& pass);

// Prints what the driver's compiler reports about the pass's pipeline (registers per thread,
// instruction counts, ...), if the GPU supports VK_KHR_pipeline_executable_properties.
void printPipelineStatistics(const VkContext& ctx, const ComputePass& pass, const char* name);
