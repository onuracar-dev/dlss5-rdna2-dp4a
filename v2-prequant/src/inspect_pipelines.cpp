// v2-opt Standalone Pipeline & ISA Inspector (Dynamic vulkan-1.dll, ZERO CoopMat!)
// Verifies:
//   1. ZERO GL_KHR_cooperative_matrix capability in SPIR-V
//   2. VK_KHR_pipeline_executable_properties (VGPRs, SGPRs, LDS, Scratch == 0)
//   3. VK_AMD_shader_info (exact VGPRs, SGPRs, LDS, Scratch + optional ISA disassembly dump!)
#include <windows.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<uint32_t> read_spv(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    size_t sz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint32_t> v(sz / 4);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(sz));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <spv_dir> [filter] [--dump-isa <out_dir>]\n", argv[0]);
        return 2;
    }
    const char* dir = argv[1];
    std::string filter;
    std::string dump_isa_dir;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dump-isa") && i + 1 < argc) dump_isa_dir = argv[++i];
        else if (filter.empty()) filter = argv[i];
    }

    HMODULE vkdll = LoadLibraryA("vulkan-1.dll");
    if (!vkdll) { std::fprintf(stderr, "Failed to load vulkan-1.dll\n"); return 1; }
    auto vkGetInstanceProcAddr_p = (PFN_vkGetInstanceProcAddr)GetProcAddress(vkdll, "vkGetInstanceProcAddr");
    auto vkCreateInstance_p = (PFN_vkCreateInstance)vkGetInstanceProcAddr_p(VK_NULL_HANDLE, "vkCreateInstance");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "v2_inspect_pipelines";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst{};
    if (vkCreateInstance_p(&ici, nullptr, &inst) != VK_SUCCESS) return 1;

#define IPROC(fn) auto fn##_p = (PFN_##fn)vkGetInstanceProcAddr_p(inst, #fn)
    IPROC(vkDestroyInstance);
    IPROC(vkEnumeratePhysicalDevices);
    IPROC(vkGetPhysicalDeviceProperties);
    IPROC(vkEnumerateDeviceExtensionProperties);
    IPROC(vkCreateDevice);
    IPROC(vkGetDeviceProcAddr);
#undef IPROC

    uint32_t cnt = 0;
    vkEnumeratePhysicalDevices_p(inst, &cnt, nullptr);
    std::vector<VkPhysicalDevice> devs(cnt);
    vkEnumeratePhysicalDevices_p(inst, &cnt, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties_p(d, &p);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d;
            std::printf("[INSPECT] GPU: %s (driverVersion=0x%08x)\n", p.deviceName, p.driverVersion);
            break;
        }
    }
    if (!phys) { std::fprintf(stderr, "No discrete AMD GPU\n"); return 1; }

    uint32_t ecnt = 0;
    vkEnumerateDeviceExtensionProperties_p(phys, nullptr, &ecnt, nullptr);
    std::vector<VkExtensionProperties> extp(ecnt);
    vkEnumerateDeviceExtensionProperties_p(phys, nullptr, &ecnt, extp.data());
    auto has_ext = [&](const char* name) {
        for (const auto& e : extp) if (!std::strcmp(e.extensionName, name)) return true;
        return false;
    };
    const bool has_pep = has_ext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    const bool has_asi = has_ext(VK_AMD_SHADER_INFO_EXTENSION_NAME);
    const bool has_wml = has_ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
    std::printf("[INSPECT] Extensions: pipeline_executable_properties=%d amd_shader_info=%d workgroup_explicit_layout=%d (COOPMAT=DISABLED!)\n",
                int(has_pep), int(has_asi), int(has_wml));

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = f12.shaderInt8 = f12.storageBuffer8BitAccess = f12.vulkanMemoryModel = f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = f13.shaderIntegerDotProduct = f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    wml.workgroupMemoryExplicitLayout = wml.workgroupMemoryExplicitLayout8BitAccess = wml.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    pep.pipelineExecutableInfo = VK_TRUE;

    f11.pNext = &f12; f12.pNext = &f13;
    void** tail = &f13.pNext;
    std::vector<const char*> exts;
    if (has_wml) { exts.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME); *tail = &wml; tail = &wml.pNext; }
    if (has_pep) { exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME); *tail = &pep; tail = &pep.pNext; }
    if (has_asi) { exts.push_back(VK_AMD_SHADER_INFO_EXTENSION_NAME); }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f11; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(exts.size()); dci.ppEnabledExtensionNames = exts.data();
    VkDevice dev{};
    if (vkCreateDevice_p(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateDevice failed\n"); return 1;
    }

#define DPROC(fn) auto fn##_p = (PFN_##fn)vkGetDeviceProcAddr_p(dev, #fn)
    DPROC(vkDestroyDevice);
    DPROC(vkCreateDescriptorSetLayout);
    DPROC(vkDestroyDescriptorSetLayout);
    DPROC(vkCreatePipelineLayout);
    DPROC(vkDestroyPipelineLayout);
    DPROC(vkCreateShaderModule);
    DPROC(vkDestroyShaderModule);
    DPROC(vkCreateComputePipelines);
    DPROC(vkDestroyPipeline);
    DPROC(vkGetShaderInfoAMD);
    DPROC(vkGetPipelineExecutablePropertiesKHR);
    DPROC(vkGetPipelineExecutableStatisticsKHR);
#undef DPROC

    std::vector<fs::path> spvs;
    for (auto& e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() == ".spv") {
            if (filter.empty() || e.path().filename().string().find(filter) != std::string::npos)
                spvs.push_back(e.path());
        }
    }
    std::sort(spvs.begin(), spvs.end());
    if (!dump_isa_dir.empty()) fs::create_directories(dump_isa_dir);

    int total = 0, failures = 0, coopmat_hits = 0, scratch_hits = 0;
    std::printf("%-34s %7s %5s %5s %7s %8s %7s %s\n",
                "Shader", "CompMs", "VGPR", "SGPR", "LDS_B", "Scratch", "CoopMat", "Status");
    for (auto& p : spvs) {
        ++total;
        auto name = p.filename().string();
        auto code = read_spv(p);
        std::map<uint32_t, uint32_t> id_binding;
        std::set<uint32_t> sampled_img_types, storage_img_types, ptr_to_sampled, ptr_to_storage;
        std::map<uint32_t, uint32_t> var_type;
        bool has_coopmat = false;
        for (size_t i = 5; i < code.size(); ) {
            uint32_t op = code[i] & 0xFFFFu;
            uint32_t wc = code[i] >> 16;
            if (wc == 0) break;
            if (op == 17 && wc >= 2 && (code[i+1] == 4437 || code[i+1] == 5357 || code[i+1] == 6022)) {
                has_coopmat = true; // CooperativeMatrixNV / CooperativeMatrixKHR
            } else if (op == 71 && wc >= 4 && code[i+2] == 33) {
                id_binding[code[i+1]] = code[i+3];
            } else if (op == 25 && wc >= 9) {
                if (code[i+7] == 2) storage_img_types.insert(code[i+1]);
                else sampled_img_types.insert(code[i+1]);
            } else if (op == 26 && wc >= 3) {
                sampled_img_types.insert(code[i+1]);
            } else if (op == 32 && wc >= 4) {
                if (sampled_img_types.count(code[i+3])) ptr_to_sampled.insert(code[i+1]);
                if (storage_img_types.count(code[i+3])) ptr_to_storage.insert(code[i+1]);
            } else if (op == 59 && wc >= 4) {
                var_type[code[i+2]] = code[i+1];
            }
            i += wc;
        }
        if (has_coopmat) ++coopmat_hits;

        std::map<uint32_t, VkDescriptorType> dedup;
        for (auto& kv : id_binding) {
            VkDescriptorType dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            uint32_t ty = var_type[kv.first];
            if (ptr_to_sampled.count(ty)) dt = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            else if (ptr_to_storage.count(ty)) dt = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            dedup[kv.second] = dt;
        }
        std::vector<VkDescriptorSetLayoutBinding> lbs;
        for (auto& kv : dedup) lbs.push_back({kv.first, kv.second, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = uint32_t(lbs.size()); li.pBindings = lbs.data();
        VkDescriptorSetLayout dsl{};
        vkCreateDescriptorSetLayout_p(dev, &li, nullptr, &dsl);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VkPipelineLayout pl{};
        vkCreatePipelineLayout_p(dev, &pli, nullptr, &pl);

        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm{};
        vkCreateShaderModule_p(dev, &smi, nullptr, &sm);

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        req.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.flags = has_pep ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0;
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.pNext = &req;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm; cpi.stage.pName = "main";
        cpi.layout = pl;

        auto t0 = std::chrono::steady_clock::now();
        VkPipeline pipe{};
        VkResult r = vkCreateComputePipelines_p(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r != VK_SUCCESS) {
            ++failures;
            std::printf("%-34s %7.1f %5s %5s %7s %8s %7s FAIL(rc=%d)\n",
                        name.c_str(), ms, "-", "-", "-", "-", has_coopmat ? "YES!" : "0", int(r));
        } else {
            uint32_t vgpr = 0, sgpr = 0, lds = 0, scratch = 0;
            bool got_pep = false;
            if (has_pep && vkGetPipelineExecutablePropertiesKHR_p && vkGetPipelineExecutableStatisticsKHR_p) {
                VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
                pi.pipeline = pipe;
                uint32_t ex_cnt = 0;
                vkGetPipelineExecutablePropertiesKHR_p(dev, &pi, &ex_cnt, nullptr);
                if (ex_cnt > 0) {
                    VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
                    ei.pipeline = pipe; ei.executableIndex = 0;
                    uint32_t st_cnt = 0;
                    vkGetPipelineExecutableStatisticsKHR_p(dev, &ei, &st_cnt, nullptr);
                    std::vector<VkPipelineExecutableStatisticKHR> st(st_cnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
                    vkGetPipelineExecutableStatisticsKHR_p(dev, &ei, &st_cnt, st.data());
                    for (const auto& s : st) {
                        uint64_t val = (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) ? s.value.u64
                                     : (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) ? uint64_t(s.value.i64) : 0;
                        std::string sn(s.name);
                        if (sn.find("VGPR") != std::string::npos && sn.find("Used") != std::string::npos) { vgpr = uint32_t(val); got_pep = true; }
                        else if (sn.find("SGPR") != std::string::npos && sn.find("Used") != std::string::npos) sgpr = uint32_t(val);
                        else if (sn.find("LDS") != std::string::npos && sn.find("Used") != std::string::npos) lds = uint32_t(val);
                        else if (sn.find("Scratch") != std::string::npos) scratch = uint32_t(val);
                    }
                }
            }
            if (has_asi && vkGetShaderInfoAMD_p) {
                VkShaderStatisticsInfoAMD stats{};
                size_t sz = sizeof(stats);
                if (vkGetShaderInfoAMD_p(dev, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &sz, &stats) == VK_SUCCESS) {
                    vgpr = stats.resourceUsage.numUsedVgprs;
                    sgpr = stats.resourceUsage.numUsedSgprs;
                    lds = stats.resourceUsage.ldsUsageSizeInBytes;
                    scratch = stats.resourceUsage.scratchMemUsageInBytes;
                }
                if (!dump_isa_dir.empty()) {
                    size_t dsz = 0;
                    if (vkGetShaderInfoAMD_p(dev, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &dsz, nullptr) == VK_SUCCESS && dsz > 0) {
                        std::string dis(dsz, '\0');
                        vkGetShaderInfoAMD_p(dev, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &dsz, dis.data());
                        std::ofstream ofs(fs::path(dump_isa_dir) / (name + ".isa.txt"), std::ios::binary);
                        ofs.write(dis.data(), std::streamsize(dsz));
                    }
                }
            }
            if (scratch > 0) ++scratch_hits;
            std::printf("%-34s %7.1f %5u %5u %7u %8u %7s %s\n",
                        name.c_str(), ms, vgpr, sgpr, lds, scratch,
                        has_coopmat ? "YES!" : "0",
                        (scratch > 0 || has_coopmat) ? "FAIL!" : (got_pep ? "OK(PEP+AMD)" : "OK(AMD)"));
            vkDestroyPipeline_p(dev, pipe, nullptr);
        }
        vkDestroyShaderModule_p(dev, sm, nullptr);
        vkDestroyPipelineLayout_p(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout_p(dev, dsl, nullptr);
    }
    std::printf("\n[INSPECT SUMMARY] total=%d failures=%d coopmat=%d scratch_spills=%d\n",
                total, failures, coopmat_hits, scratch_hits);
    vkDestroyDevice_p(dev, nullptr);
    vkDestroyInstance_p(inst, nullptr);
    return (failures || coopmat_hits || scratch_hits) ? 1 : 0;
}
