#include "compute_pass.h"

ComputePass createComputePass(const VkContext& ctx, std::span<const uint32_t> spirv,
                              const std::vector<VkImageView>& storageImages,
                              uint32_t pushConstantBytes) {
    VkDevice dev = ctx.device.device;
    ComputePass p;
    uint32_t count = static_cast<uint32_t>(storageImages.size());

    // 1. Descriptor set layout: binding i is a storage image the compute shader reads/writes.
    std::vector<VkDescriptorSetLayoutBinding> bindings(count);
    for (uint32_t i = 0; i < count; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = count;
    setInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(dev, &setInfo, nullptr, &p.setLayout), "create descriptor set layout");

    // 2. Pipeline layout: that set layout, plus a small block of push constants
    //    (values we send with every dispatch, like the time).
    VkPushConstantRange pushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &p.setLayout;
    layoutInfo.pushConstantRangeCount = pushConstantBytes > 0 ? 1 : 0;
    layoutInfo.pPushConstantRanges = &pushRange;
    check(vkCreatePipelineLayout(dev, &layoutInfo, nullptr, &p.layout), "create pipeline layout");

    // 3. Pipeline: wrap the SPIR-V in a shader module, let the driver compile it for this
    //    GPU, then drop the module (the pipeline keeps its own compiled copy).
    VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = spirv.size_bytes();
    moduleInfo.pCode = spirv.data();
    VkShaderModule module;
    check(vkCreateShaderModule(dev, &moduleInfo, nullptr, &module), "create shader module");
    VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = module;
    pipelineInfo.stage.pName = "main";           // the shader's entry function
    pipelineInfo.layout = p.layout;
    check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &p.pipeline),
          "create compute pipeline");
    vkDestroyShaderModule(dev, module, nullptr);

    // 4. Descriptor pool and set, then plug each image view into its binding.
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    check(vkCreateDescriptorPool(dev, &poolInfo, nullptr, &p.pool), "create descriptor pool");
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = p.pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &p.setLayout;
    check(vkAllocateDescriptorSets(dev, &allocInfo, &p.set), "allocate descriptor set");

    std::vector<VkDescriptorImageInfo> imageInfos(count);
    std::vector<VkWriteDescriptorSet> writes(count);
    for (uint32_t i = 0; i < count; ++i) {
        imageInfos[i] = {VK_NULL_HANDLE, storageImages[i], VK_IMAGE_LAYOUT_GENERAL};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = p.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &imageInfos[i];
    }
    vkUpdateDescriptorSets(dev, count, writes.data(), 0, nullptr);
    return p;
}

void destroyComputePass(const VkContext& ctx, ComputePass& pass) {
    VkDevice dev = ctx.device.device;
    vkDestroyDescriptorPool(dev, pass.pool, nullptr);   // also frees the set
    vkDestroyPipeline(dev, pass.pipeline, nullptr);
    vkDestroyPipelineLayout(dev, pass.layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, pass.setLayout, nullptr);
}
