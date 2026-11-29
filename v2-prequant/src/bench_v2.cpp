// v2-opt Live RX 6700 XT Benchmark, GPU Timestamp Profiler & Single-Frame Verifier
// Supports BOTH v1 (FP16 weight twins) and v2-opt (Pre-Quantized INT8 weights) automatically
// based on <root>/dlssnr-amd/shaders/int8-weights.txt!
// ZERO VK_KHR_cooperative_matrix, dynamic vulkan-1.dll loading!
#include <vulkan/vulkan.h>
#include "nr_runtime.hpp"
#include "nr_gpu_arch.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void nr_vk_load(void);

namespace nr {
struct V2StepProfiler {
    VkQueryPool qp{};
    uint32_t max_queries{};
    bool armed{};
    std::vector<std::string> names;
};
extern V2StepProfiler g_v2_prof;
} // namespace nr

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    throw std::runtime_error("no suitable Vulkan memory type");
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <dist_root> <in.rgba8> <W> <H> <out.rgba8> [passes=7] [--profile] [--temporal]\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1];
    const std::string in_path = argv[2];
    const uint32_t W = uint32_t(std::atoi(argv[3]));
    const uint32_t H = uint32_t(std::atoi(argv[4]));
    const std::string out_path = argv[5];
    int passes = 7;
    bool do_profile = (std::getenv("NR_V2_PROFILE") && std::atoi(std::getenv("NR_V2_PROFILE")) != 0);
    bool do_temporal = false;
    for (int i = 6; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--profile")) do_profile = true;
        else if (!std::strcmp(argv[i], "--temporal")) do_temporal = true;
        else passes = std::atoi(argv[i]);
    }

    try {
        nr_vk_load();

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "dlss5_v2_bench";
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
            if (props.vendorID == 0x1002 && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys = pd;
                id = nr::arch::identify(pd);
                break;
            }
        }
        if (!phys) throw std::runtime_error("no discrete AMD GPU found");
        const double ts_ns = double(props.limits.timestampPeriod);
        std::printf("[BENCH-V2] GPU: %s | %s | timestampPeriod=%.2f ns\n",
                    props.deviceName, nr::arch::describe(id).c_str(), ts_ns);
        std::fflush(stdout);

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qfs.data());
        uint32_t fam = 0;
        for (uint32_t i = 0; i < qn; ++i)
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = i; break; }

        // ZERO VK_KHR_cooperative_matrix! Pure RDNA 2 INT8 DP4A device features only!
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
        tcfg.enable = do_temporal;
        nr::ControlMaskConfig mcfg{};

        auto t0 = std::chrono::steady_clock::now();
        {
            nr::Runtime rt(host, cfg, mcfg, tcfg);
            auto t1 = std::chrono::steady_clock::now();
            std::printf("[BENCH-V2] Runtime built (temporal=%d) in %.2fs!\n",
                        int(do_temporal), std::chrono::duration<double>(t1 - t0).count());
            std::fflush(stdout);

            const size_t img_bytes = size_t(W) * H * 4;
            std::vector<uint8_t> in_data(img_bytes);
            std::ifstream ifs(in_path, std::ios::binary);
            ifs.read(reinterpret_cast<char*>(in_data.data()), std::streamsize(img_bytes));
            if (!ifs) throw std::runtime_error("failed reading input rgba8: " + in_path);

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

            // Query pools: 2 timestamps for net_ms + 256 timestamps for per-dispatch profiling
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpi.queryCount = 2;
            VkQueryPool net_qp{};
            vkCreateQueryPool(dev, &qpi, nullptr, &net_qp);

            qpi.queryCount = 256;
            VkQueryPool step_qp{};
            vkCreateQueryPool(dev, &qpi, nullptr, &step_qp);

            auto upload = [&]() {
                std::memcpy(mapped, in_data.data(), img_bytes);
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

            // Warmup passes (ensure cold pipelines/caches + RX 6700 XT SMU MCLK locked hot!)
            for (int w = 0; w < 2; ++w) {
                upload();
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cmd, &bi);
                auto res = rt.record(cmd, cf, ctrls, true);
                if (w == 0) {
                    std::printf("[BENCH-V2] Warmup: dispatches=%u applied=%d\n", res.network_dispatches, int(res.applied));
                }
                vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(q);
            }

            // Verification pass 2: clean re-upload -> exact single-frame output capture
            upload();
            {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cmd, &bi);
                rt.record(cmd, cf, ctrls, true);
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

            // Timed passes (GPU timestamp network_ms + wall-clock submit_ms, 1 pass per submit -> anti-TDR!)
            // Run 4 hot-clock pre-passes AFTER disk write so RX 6700 XT SMU MCLK is locked before Pass 0!
            upload();
            for (int hw = 0; hw < 4; ++hw) {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cmd, &bi);
                rt.record(cmd, cf, ctrls, true);
                vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(q);
            }
            ctrls.network_timestamp = [&](VkCommandBuffer cb, bool begin) {
                if (begin) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, net_qp, 0);
                else vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, net_qp, 1);
            };
            std::vector<double> gpu_runs, wall_runs;
            for (int p = 0; p < passes; ++p) {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                vkBeginCommandBuffer(cmd, &bi);
                vkCmdResetQueryPool(cmd, net_qp, 0, 2);
                rt.record(cmd, cf, ctrls, true);
                vkEndCommandBuffer(cmd);
                auto s0 = std::chrono::steady_clock::now();
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(q);
                auto s1 = std::chrono::steady_clock::now();
                uint64_t ts[2] = {0, 0};
                vkGetQueryPoolResults(dev, net_qp, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                double g_ms = double(ts[1] - ts[0]) * ts_ns / 1e6;
                double w_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
                gpu_runs.push_back(g_ms);
                wall_runs.push_back(w_ms);
            }
            ctrls.network_timestamp = nullptr;

            double g_sum = 0, w_sum = 0;
            for (double v : gpu_runs) g_sum += v;
            for (double v : wall_runs) w_sum += v;
            std::vector<double> g_sorted = gpu_runs;
            std::sort(g_sorted.begin(), g_sorted.end());
            std::printf("[BENCH-V2] %ux%u over %d passes: GPU_TS mean=%.3f ms (median=%.3f ms, min=%.3f ms) | Wall mean=%.3f ms\n",
                        W, H, passes, g_sum / passes, g_sorted[g_sorted.size() / 2], g_sorted.front(), w_sum / passes);
            std::fflush(stdout);

            // Optional per-dispatch GPU timestamp profile (averaged over 3 passes for rock-solid accuracy)
            if (do_profile) {
                nr::g_v2_prof.qp = step_qp;
                nr::g_v2_prof.max_queries = 256;
                nr::g_v2_prof.armed = true;
                std::vector<double> step_acc;
                std::vector<std::string> step_names;
                const int p_iters = 3;
                for (int pi = 0; pi < p_iters; ++pi) {
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    vkBeginCommandBuffer(cmd, &bi);
                    rt.record(cmd, cf, ctrls, true);
                    vkEndCommandBuffer(cmd);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                    vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE);
                    vkQueueWaitIdle(q);
                    const size_t ns = nr::g_v2_prof.names.size();
                    std::vector<uint64_t> ts(ns + 1, 0);
                    vkGetQueryPoolResults(dev, step_qp, 0, uint32_t(ns + 1), (ns + 1) * sizeof(uint64_t),
                                          ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    if (step_acc.empty()) {
                        step_acc.assign(ns, 0.0);
                        step_names = nr::g_v2_prof.names;
                    }
                    for (size_t i = 0; i < ns; ++i)
                        step_acc[i] += double(ts[i + 1] - ts[i]) * ts_ns / 1e6;
                }
                nr::g_v2_prof.armed = false;
                nr::g_v2_prof.qp = VK_NULL_HANDLE;

                std::map<std::string, std::pair<int, double>> by_kern;
                double tot = 0.0;
                for (size_t i = 0; i < step_acc.size(); ++i) {
                    double ms = step_acc[i] / p_iters;
                    tot += ms;
                    by_kern[step_names[i]].first += 1;
                    by_kern[step_names[i]].second += ms;
                }
                std::vector<std::pair<std::string, std::pair<int, double>>> rows(by_kern.begin(), by_kern.end());
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
                std::printf("\n=== Per-Kernel GPU Timestamp Profile (%zu dispatches, %.3f ms total) ===\n", step_acc.size(), tot);
                std::printf("%-26s %5s %10s %7s\n", "Kernel", "Count", "GPU ms", "Share");
                for (const auto& kv : rows) {
                    std::printf("%-26s %5d %10.3f %6.1f%%\n", kv.first.c_str(), kv.second.first,
                                kv.second.second, 100.0 * kv.second.second / std::max(tot, 1e-6));
                }
                std::fflush(stdout);
            }

            vkDestroyQueryPool(dev, step_qp, nullptr);
            vkDestroyQueryPool(dev, net_qp, nullptr);
            vkDestroyCommandPool(dev, pool, nullptr);
            vkDestroyImage(dev, img, nullptr);
            vkFreeMemory(dev, imem, nullptr);
            vkUnmapMemory(dev, smem);
            vkDestroyBuffer(dev, stage, nullptr);
            vkFreeMemory(dev, smem, nullptr);
        }
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[BENCH-V2] ERROR: %s\n", e.what());
        return 1;
    }
}
