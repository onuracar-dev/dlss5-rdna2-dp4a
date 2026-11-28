#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

namespace fs = std::filesystem;

static std::vector<uint32_t> read_spv(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> v(sz / 4);
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "c:/Users/onura/Desktop/dosyalar/dlss-5-amd/rdna2-port/build/network";
    const char* filter = argc > 2 ? argv[2] : "";

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst{};
    vkCreateInstance(&ici, nullptr, &inst);

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
    std::vector<VkPhysicalDevice> devs(cnt);
    vkEnumeratePhysicalDevices(inst, &cnt, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d;
            std::fprintf(stderr, "GPU: %s\n", p.deviceName);
            break;
        }
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    coop.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.vulkanMemoryModel = VK_TRUE;
    f12.vulkanMemoryModelDeviceScope = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    coop.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;

    const char* exts[] = {
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
        VK_AMD_SHADER_INFO_EXTENSION_NAME
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &coop;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev{};
    VkResult dr = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateDevice failed: %d\n", int(dr));
        return 1;
    }

    auto fnShaderInfo = (PFN_vkGetShaderInfoAMD)vkGetDeviceProcAddr(dev, "vkGetShaderInfoAMD");

    std::vector<fs::path> spvs;
    for (auto& e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() == ".spv") {
            if (!*filter || e.path().filename().string().find(filter) != std::string::npos)
                spvs.push_back(e.path());
        }
    }
    std::sort(spvs.begin(), spvs.end());

    for (auto& p : spvs) {
        auto name = p.filename().string();
        auto code = read_spv(p);
        // Scan SPIR-V OpDecorate Binding & OpTypeImage/OpTypeSampledImage
        std::map<uint32_t, uint32_t> id_binding;
        std::set<uint32_t> sampled_img_types, storage_img_types, ptr_to_sampled, ptr_to_storage;
        std::map<uint32_t, uint32_t> var_type;
        for (size_t i = 5; i < code.size(); ) {
            uint32_t op = code[i] & 0xFFFFu;
            uint32_t wc = code[i] >> 16;
            if (wc == 0) break;
            if (op == 71 && wc >= 4 && code[i+2] == 33) { // OpDecorate Binding
                id_binding[code[i+1]] = code[i+3];
            } else if (op == 25 && wc >= 9) { // OpTypeImage
                uint32_t sampled = code[i+7];
                if (sampled == 2) storage_img_types.insert(code[i+1]);
                else sampled_img_types.insert(code[i+1]);
            } else if (op == 26 && wc >= 3) { // OpTypeSampledImage
                sampled_img_types.insert(code[i+1]);
            } else if (op == 32 && wc >= 4) { // OpTypePointer
                if (sampled_img_types.count(code[i+3])) ptr_to_sampled.insert(code[i+1]);
                if (storage_img_types.count(code[i+3])) ptr_to_storage.insert(code[i+1]);
            } else if (op == 59 && wc >= 4) { // OpVariable
                var_type[code[i+2]] = code[i+1];
            }
            i += wc;
        }
        std::map<uint32_t, VkDescriptorType> dedup;
        for (auto& kv : id_binding) {
            VkDescriptorType dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            uint32_t ty = var_type[kv.first];
            if (ptr_to_sampled.count(ty)) dt = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            else if (ptr_to_storage.count(ty)) dt = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            dedup[kv.second] = dt;
        }
        std::vector<VkDescriptorSetLayoutBinding> lbs;
        for (auto& kv : dedup) {
            lbs.push_back({kv.first, kv.second, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }

        std::fprintf(stderr, "[TRY] %-36s (spv=%6zu KB, bindings=%2zu) ... ", name.c_str(), code.size()*4/1024, lbs.size());
        std::fflush(stderr);

        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = uint32_t(lbs.size()); li.pBindings = lbs.data();
        VkDescriptorSetLayout dsl{};
        vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VkPipelineLayout pl{};
        vkCreatePipelineLayout(dev, &pli, nullptr, &pl);

        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm{};
        vkCreateShaderModule(dev, &smi, nullptr, &sm);

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        req.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.pNext = &req;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm; cpi.stage.pName = "main";
        cpi.layout = pl;

        auto t0 = std::chrono::steady_clock::now();
        VkPipeline pipe{};
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
        auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL rc=%d (%.1f ms)\n", int(r), ms);
        } else {
            VkShaderStatisticsInfoAMD stats{};
            size_t sz = sizeof(stats);
            if (fnShaderInfo && fnShaderInfo(dev, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &sz, &stats) == VK_SUCCESS) {
                std::fprintf(stderr, "OK (%6.1f ms) vgpr=%3u sgpr=%3u lds=%5u scratch=%u\n",
                    ms, stats.resourceUsage.numUsedVgprs, stats.resourceUsage.numUsedSgprs,
                    stats.resourceUsage.ldsUsageSizeInBytes, stats.resourceUsage.scratchMemUsageInBytes);
            } else {
                std::fprintf(stderr, "OK (%6.1f ms)\n", ms);
            }
            vkDestroyPipeline(dev, pipe, nullptr);
        }
        vkDestroyShaderModule(dev, sm, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
