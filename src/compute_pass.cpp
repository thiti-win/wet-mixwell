#include "compute_pass.h"

#include <cstdio>

ComputePass createComputePass(const VkContext& ctx, std::span<const uint32_t> spirv,
                              const std::vector<PassResource>& resources,
                              uint32_t pushConstantBytes) {
    VkDevice dev = ctx.device.device;
    ComputePass p;
    uint32_t count = static_cast<uint32_t>(resources.size());

    // 1. Descriptor set layout: binding i holds resource i, used by the compute shader.
    std::vector<VkDescriptorSetLayoutBinding> bindings(count);
    for (uint32_t i = 0; i < count; ++i)
        bindings[i] = {i, resources[i].type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = count;
    setInfo.pBindings = bindings.data();
    check(vkCreateDescriptorSetLayout(dev, &setInfo, nullptr, &p.setLayout), "create descriptor set layout");

    // 2. Pipeline layout: that set layout, plus a small block of push constants
    //    (values we send with every dispatch).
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
    if (ctx.pipelineStats) pipelineInfo.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;   // for profiling
    check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &p.pipeline),
          "create compute pipeline");
    vkDestroyShaderModule(dev, module, nullptr);

    // 4. Descriptor pool (room for exactly our resources) and the set itself.
    uint32_t imageCount = 0, bufferCount = 0;
    for (const PassResource& r : resources)
        (r.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? imageCount : bufferCount)++;
    std::vector<VkDescriptorPoolSize> poolSizes;
    if (imageCount > 0) poolSizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, imageCount});
    if (bufferCount > 0) poolSizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bufferCount});
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    check(vkCreateDescriptorPool(dev, &poolInfo, nullptr, &p.pool), "create descriptor pool");
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = p.pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &p.setLayout;
    check(vkAllocateDescriptorSets(dev, &allocInfo, &p.set), "allocate descriptor set");

    // 5. Plug each resource into its binding.
    std::vector<VkDescriptorImageInfo> imageInfos(count);
    std::vector<VkDescriptorBufferInfo> bufferInfos(count);
    std::vector<VkWriteDescriptorSet> writes(count);
    for (uint32_t i = 0; i < count; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = p.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = resources[i].type;
        if (resources[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            imageInfos[i] = {VK_NULL_HANDLE, resources[i].image, VK_IMAGE_LAYOUT_GENERAL};
            writes[i].pImageInfo = &imageInfos[i];
        } else {
            bufferInfos[i] = {resources[i].buffer, 0, VK_WHOLE_SIZE};
            writes[i].pBufferInfo = &bufferInfos[i];
        }
    }
    vkUpdateDescriptorSets(dev, count, writes.data(), 0, nullptr);
    return p;
}

void printPipelineStatistics(const VkContext& ctx, const ComputePass& pass, const char* name) {
    if (!ctx.pipelineStats) {
        std::printf("%s: this GPU can't report pipeline statistics\n", name);
        return;
    }
    // Extension functions aren't in the Vulkan library itself: ask the driver for them.
    VkDevice dev = ctx.device.device;
    auto getExecutables = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR"));
    auto getStatistics = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR"));

    // A pipeline may consist of several compiled programs ("executables"); ours has one.
    VkPipelineInfoKHR pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pipelineInfo.pipeline = pass.pipeline;
    uint32_t count = 0;
    getExecutables(dev, &pipelineInfo, &count, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> executables(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    getExecutables(dev, &pipelineInfo, &count, executables.data());

    for (uint32_t e = 0; e < count; ++e) {
        VkPipelineExecutableInfoKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        executable.pipeline = pass.pipeline;
        executable.executableIndex = e;
        uint32_t n = 0;
        getStatistics(dev, &executable, &n, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> stats(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        getStatistics(dev, &executable, &n, stats.data());
        std::printf("%s pipeline, %s:\n", name, executables[e].name);
        for (const VkPipelineExecutableStatisticKHR& s : stats) {
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) std::printf("  %s: %g\n", s.name, s.value.f64);
            else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) std::printf("  %s: %lld\n", s.name, static_cast<long long>(s.value.i64));
            else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) std::printf("  %s: %llu\n", s.name, static_cast<unsigned long long>(s.value.u64));
            else std::printf("  %s: %s\n", s.name, s.value.b32 ? "yes" : "no");
        }
    }
}

void destroyComputePass(const VkContext& ctx, ComputePass& pass) {
    VkDevice dev = ctx.device.device;
    vkDestroyDescriptorPool(dev, pass.pool, nullptr);   // also frees the set
    vkDestroyPipeline(dev, pass.pipeline, nullptr);
    vkDestroyPipelineLayout(dev, pass.layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, pass.setLayout, nullptr);
}
