// End-to-end smoke test of the EXACT shipping Windows PE nr_runtime.o + dist-rdna2-rx6700xt/
// on the live AMD Radeon RX 6700 XT with ZERO VK_KHR_cooperative_matrix!
#include <vulkan/vulkan.h>
#include "nr_runtime.hpp"
#include "nr_gpu_arch.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

extern "C" void nr_vk_load(void);

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    throw std::runtime_error("no memory type");
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <dist_root> <in.rgba8> <W> <H> <out.rgba8> [passes]\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1];
    const std::string in_path = argv[2];
    const uint32_t W = uint32_t(std::atoi(argv[3]));
    const uint32_t H = uint32_t(std::atoi(argv[4]));
    const std::string out_path = argv[5];
    const int passes = argc >= 7 ? std::atoi(argv[6]) : 5;

    try {
        nr_vk_load();

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "test_win_rt";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst{};
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) throw std::runtime_error("vkCreateInstance");

        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(inst, &n, pds.data());
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        nr::arch::Identity id{};
        VkPhysicalDeviceProperties props{};
        for (auto pd : pds) {
            vkGetPhysicalDeviceProperties(pd, &props);
            if (props.vendorID == 0x1002) {
                phys = pd;
                id = nr::arch::identify(pd);
                break;
            }
        }
        if (!phys) throw std::runtime_error("no AMD GPU");
        std::printf("[WIN-RT] GPU: %s -> %s\n", props.deviceName, nr::arch::describe(id).c_str());

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qfs.data());
        uint32_t fam = 0;
        for (uint32_t i = 0; i < qn; ++i)
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }

        // Create device with ZERO VK_KHR_cooperative_matrix — pure RDNA 2 DP4A!
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.storageBuffer8BitAccess = f12.shaderFloat16 = f12.shaderInt8 = f12.vulkanMemoryModel = VK_TRUE;
        f12.timelineSemaphore = f12.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.subgroupSizeControl = VK_TRUE;
        f13.shaderIntegerDotProduct = VK_TRUE;
        f13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wml{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        wml.workgroupMemoryExplicitLayout = wml.workgroupMemoryExplicitLayout8BitAccess =
            wml.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
        f11.pNext = &f12; f12.pNext = &f13; f13.pNext = &wml;

        const char* exts[] = { VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME };
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = fam; qi.queueCount = 1; qi.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f11; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi;
        dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
        VkDevice dev{};
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) throw std::runtime_error("vkCreateDevice");
        VkQueue q{};
        vkGetDeviceQueue(dev, fam, 0, &q);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        nr::HostDevice host{};
        host.instance = inst; host.physical = phys; host.device = dev;
        host.queue = q; host.queue_family = fam;
        host.buffer_device_address = true;
        host.arch = id.arch;

        nr::RuntimeConfig cfg{};
        cfg.root = root;
        cfg.width = W; cfg.height = H;
        cfg.colour_format = VK_FORMAT_R8G8B8A8_UNORM;
        cfg.network = 1; // CC_SMALL_FP8

        nr::TemporalConfig tcfg{};
        tcfg.enable = true; // also exercises temporal_pre/post_fp32 + motion estimator!
        nr::ControlMaskConfig mcfg{};

        auto t0 = std::chrono::steady_clock::now();
        nr::Runtime rt(host, cfg, mcfg, tcfg);
        auto t1 = std::chrono::steady_clock::now();
        std::printf("[WIN-RT] Runtime built (incl. temporal!) in %.2fs!\n",
                    std::chrono::duration<double>(t1 - t0).count());

        // Read input RGBA8
        const size_t img_bytes = size_t(W) * H * 4;
        std::vector<uint8_t> in_data(img_bytes);
        std::ifstream ifs(in_path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(in_data.data()), std::streamsize(img_bytes));

        // Create staging buffer + colour image
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = img_bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer stage{};
        vkCreateBuffer(dev, &bci, nullptr, &stage);
        VkMemoryRequirements br{};
        vkGetBufferMemoryRequirements(dev, stage, &br);
        VkMemoryAllocateInfo bai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        bai.allocationSize = br.size;
        bai.memoryTypeIndex = find_mem(mp, br.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory smem{};
        vkAllocateMemory(dev, &bai, nullptr, &smem);
        vkBindBufferMemory(dev, stage, smem, 0);
        void* mapped = nullptr;
        vkMapMemory(dev, smem, 0, img_bytes, 0, &mapped);
        std::memcpy(mapped, in_data.data(), img_bytes);

        VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imci.imageType = VK_IMAGE_TYPE_2D;
        imci.format = VK_FORMAT_R8G8B8A8_UNORM;
        imci.extent = {W, H, 1};
        imci.mipLevels = 1; imci.arrayLayers = 1;
        imci.samples = VK_SAMPLE_COUNT_1_BIT;
        imci.tiling = VK_IMAGE_TILING_OPTIMAL;
        imci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        VkImage img{};
        vkCreateImage(dev, &imci, nullptr, &img);
        VkMemoryRequirements ir{};
        vkGetImageMemoryRequirements(dev, img, &ir);
        VkMemoryAllocateInfo iai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        iai.allocationSize = ir.size;
        iai.memoryTypeIndex = find_mem(mp, ir.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory imem{};
        vkAllocateMemory(dev, &iai, nullptr, &imem);
        vkBindImageMemory(dev, img, imem, 0);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = fam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool pool{};
        vkCreateCommandPool(dev, &cpci, nullptr, &pool);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        vkAllocateCommandBuffers(dev, &cbai, &cmd);

        auto upload = [&]() {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.image = img; bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {W, H, 1};
            vkCmdCopyBufferToImage(cmd, stage, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(q);
        };

        nr::ColourFrame cf{};
        cf.image = img; cf.format = VK_FORMAT_R8G8B8A8_UNORM; cf.width = W; cf.height = H;
        cf.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        nr::Controls ctrls{};
        ctrls.intensity = 1.0f;
        ctrls.seed_fixed = true;

        // Warmup + save exact single-frame output (matching reference single-frame check!)
        upload();
        {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            auto res = rt.record(cmd, cf, ctrls, true);
            std::printf("[WIN-RT] Warmup record: dispatches=%u applied=%d\n", res.network_dispatches, int(res.applied));
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL; bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bar.image = img; bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            bar.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {W, H, 1};
            vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage, 1, &reg);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(q);
            std::ofstream ofs(out_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(mapped), std::streamsize(img_bytes));
        }

        // Timed passes
        upload();
        double total_ms = 0.0;
        for (int p = 0; p < passes; ++p) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cmd, &bi);
            rt.record(cmd, cf, ctrls, true);
            vkEndCommandBuffer(cmd);
            auto s0 = std::chrono::steady_clock::now();
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(q);
            auto s1 = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
        }
        std::printf("[WIN-RT] LIVE Windows nr::Runtime frame_ms = %.3f over %d passes!\n", total_ms / passes, passes);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[WIN-RT] ERROR: %s\n", e.what());
        return 1;
    }
}
