#include "vulkan_gemm.hpp"

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "shaders/sgemm_spv.h"
#include "shaders/sgemm_tiled_spv.h"
#include "shaders/sgemm_tiled32_spv.h"
#include "shaders/rms_norm_spv.h"
#include "shaders/bias_silu_mul_spv.h"
#include "shaders/sigmoid_mul_spv.h"
#include "shaders/depthwise_bn_spv.h"

namespace nano {
namespace {

struct DevBuf {
    VkBuffer buf = nullptr;
    VkDeviceMemory mem = nullptr;
    std::size_t bytes = 0;
};

struct VkCtx {
    VkInstance inst = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice dev = nullptr;
    uint32_t queue_family = 0;
    VkQueue queue = nullptr;
    VkCommandPool pool = nullptr;
    VkPipelineLayout layout = nullptr;
    VkDescriptorSetLayout dsl = nullptr;
    VkPipeline pipeline = nullptr;       // register-blocked 64x64-tile kernel
    VkPipeline pipeline_tiled = nullptr; // 16x16-tile kernel
    VkPipeline pipeline_tiled32 = nullptr; // 16x16-tile, BK=32 kernel
    VkDescriptorPool desc_pool = nullptr;
    DevBuf actA, actC;                 // persistent activation buffers (grow-only)
    VkDescriptorSet desc_set = nullptr; // persistent descriptor set, rewritten per call
    VkCommandBuffer cmd = nullptr;      // persistent command buffer, reset per call
    VkFence fence = nullptr;            // persistent fence, reset per call
    VkDescriptorSetLayout dsl_norm = nullptr, dsl_silu = nullptr;
    VkPipelineLayout layout_norm = nullptr, layout_silu = nullptr;
    VkPipeline pipe_norm = nullptr, pipe_silu = nullptr;
    DevBuf ff_in, ff_normed, ff_gate, ff_up, ff_act, ff_down, ff_bg, ff_bu;
    VkDescriptorSet ds_norm = nullptr, ds_gate = nullptr, ds_up = nullptr,
                    ds_down = nullptr, ds_silu = nullptr;
    std::unordered_map<const Tensor*, DevBuf> plain_weights;  // 1D weights (norm)
    VkDescriptorSetLayout dsl_sig = nullptr, dsl_dw = nullptr;
    VkPipelineLayout layout_sig = nullptr, layout_dw = nullptr;
    VkPipeline pipe_sig = nullptr, pipe_dw = nullptr;
    DevBuf cv_wide, cv_sig, cv_tapw, cv_fold, cv_scale, cv_shift, cv_bg, cv_bu;
    VkDescriptorSet ds_sig = nullptr, ds_dw = nullptr, ds_cv_gate = nullptr, ds_cv_down = nullptr;
    std::string device_name;
    bool ready = false;
    bool failed = false;
    bool selected = false;  // set only by configure_vulkan() (--device vulkan)
    std::mutex mutex;
    std::unordered_map<const Tensor*, DevBuf> weights;
};

VkCtx& ctx() { static VkCtx c; return c; }

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t type_bits,
                       VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

DevBuf make_buf(VkCtx& c, std::size_t bytes, const void* data) {
    DevBuf out;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes ? bytes : 4;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c.dev, &bi, nullptr, &out.buf) != VK_SUCCESS) return out;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.dev, out.buf, &req);
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(c.phys, &props);
    const uint32_t mt = find_mem_type(props, req.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) { vkDestroyBuffer(c.dev, out.buf, nullptr); out.buf = nullptr; return out; }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(c.dev, &ai, nullptr, &out.mem) != VK_SUCCESS) {
        vkDestroyBuffer(c.dev, out.buf, nullptr); out.buf = nullptr; return out;
    }
    vkBindBufferMemory(c.dev, out.buf, out.mem, 0);
    out.bytes = bytes;
    if (data && bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, out.mem, 0, bytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(mapped, data, bytes);
            vkUnmapMemory(c.dev, out.mem);
        }
    }
    return out;
}


void free_buf(VkCtx& c, DevBuf& b);

// Device-local buffer filled from a host staging buffer via a one-time copy
// (cached weights live in VRAM, not host-visible memory — avoids RAM pressure).
DevBuf make_buf_local(VkCtx& c, std::size_t bytes, const void* data) {
    DevBuf staging = make_buf(c, bytes, data);
    if (!staging.buf) return DevBuf{};
    DevBuf out;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes ? bytes : 4;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c.dev, &bi, nullptr, &out.buf) != VK_SUCCESS) { free_buf(c, staging); return DevBuf{}; }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c.dev, out.buf, &req);
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(c.phys, &props);
    const uint32_t mt = find_mem_type(props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) { vkDestroyBuffer(c.dev, out.buf, nullptr); free_buf(c, staging); return DevBuf{}; }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(c.dev, &ai, nullptr, &out.mem) != VK_SUCCESS) {
        vkDestroyBuffer(c.dev, out.buf, nullptr); free_buf(c, staging); return DevBuf{};
    }
    vkBindBufferMemory(c.dev, out.buf, out.mem, 0);
    out.bytes = bytes;
    VkCommandBuffer cmd = nullptr;
    bool ok = true;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c.pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    ok = vkAllocateCommandBuffers(c.dev, &cai, &cmd) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(cmd, staging.buf, out.buf, 1, &region);
        vkEndCommandBuffer(cmd);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = nullptr;
        vkCreateFence(c.dev, &fi, nullptr, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
        vkDestroyFence(c.dev, fence, nullptr);
        vkFreeCommandBuffers(c.dev, c.pool, 1, &cmd);
    }
    free_buf(c, staging);
    if (!ok) { free_buf(c, out); return DevBuf{}; }
    return out;
}

void free_buf(VkCtx& c, DevBuf& b) {
    if (b.buf) vkDestroyBuffer(c.dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(c.dev, b.mem, nullptr);
    b = DevBuf{};
}

VkPipeline make_pipeline(VkCtx& c, const uint32_t* code, std::size_t bytes,
                             VkPipelineLayout layout) {
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = bytes;
    sci.pCode = code;
    VkShaderModule mod = nullptr;
    if (vkCreateShaderModule(c.dev, &sci, nullptr, &mod) != VK_SUCCESS) return nullptr;
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = "main";
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = stage;
    pci.layout = layout;
    VkPipeline pipe = nullptr;
    VkResult r = vkCreateComputePipelines(c.dev, nullptr, 1, &pci, nullptr, &pipe);
    vkDestroyShaderModule(c.dev, mod, nullptr);
    return r == VK_SUCCESS ? pipe : nullptr;
}

bool init(VkCtx& c) {
    if (c.ready) return true;
    if (c.failed) return false;
    auto fail = [&]() { c.failed = true; return false; };
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &app;
    if (vkCreateInstance(&ii, nullptr, &c.inst) != VK_SUCCESS) return fail();
    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(c.inst, &ndev, nullptr) != VK_SUCCESS || ndev == 0) return fail();
    std::vector<VkPhysicalDevice> devs(ndev);
    vkEnumeratePhysicalDevices(c.inst, &ndev, devs.data());
    int best_score = -1;
    uint32_t best_family = 0;
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qfs.data());
        int fam = -1;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = static_cast<int>(i); break; }
        }
        if (fam < 0) continue;
        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 100;
        if (std::string(props.deviceName).find("NVIDIA") != std::string::npos) score += 50;
        if (score > best_score) { best_score = score; c.phys = pd; best_family = static_cast<uint32_t>(fam); }
    }
    if (!c.phys) return fail();
    c.queue_family = best_family;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c.phys, &props);
    c.device_name = props.deviceName;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = c.queue_family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    if (vkCreateDevice(c.phys, &di, nullptr, &c.dev) != VK_SUCCESS) return fail();
    vkGetDeviceQueue(c.dev, c.queue_family, 0, &c.queue);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = c.queue_family;
    if (vkCreateCommandPool(c.dev, &pi, nullptr, &c.pool) != VK_SUCCESS) return fail();
    // descriptor set layout: 3 storage buffers (A, W, C)
    VkDescriptorSetLayoutBinding binds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = 3;
    dsl.pBindings = binds;
    if (vkCreateDescriptorSetLayout(c.dev, &dsl, nullptr, &c.dsl) != VK_SUCCESS) return fail();
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(c.dev, &pli, nullptr, &c.layout) != VK_SUCCESS) return fail();
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = sizeof(kSgemmSpv);
    sci.pCode = kSgemmSpv;
    VkShaderModule mod = nullptr;
    if (vkCreateShaderModule(c.dev, &sci, nullptr, &mod) != VK_SUCCESS) return fail();
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = "main";
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = stage;
    pci.layout = c.layout;
    VkResult pr = vkCreateComputePipelines(c.dev, nullptr, 1, &pci, nullptr, &c.pipeline);
    vkDestroyShaderModule(c.dev, mod, nullptr);
    if (pr != VK_SUCCESS) return fail();
    {
        VkShaderModuleCreateInfo sci2{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci2.codeSize = sizeof(kSgemmTiledSpv);
        sci2.pCode = kSgemmTiledSpv;
        VkShaderModule mod2 = nullptr;
        if (vkCreateShaderModule(c.dev, &sci2, nullptr, &mod2) != VK_SUCCESS) return fail();
        VkPipelineShaderStageCreateInfo stage2{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage2.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage2.module = mod2;
        stage2.pName = "main";
        VkComputePipelineCreateInfo pci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci2.stage = stage2;
        pci2.layout = c.layout;
        VkResult pr2 = vkCreateComputePipelines(c.dev, nullptr, 1, &pci2, nullptr, &c.pipeline_tiled);
        vkDestroyShaderModule(c.dev, mod2, nullptr);
        if (pr2 != VK_SUCCESS) return fail();
    }
    {
        VkShaderModuleCreateInfo sci3{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci3.codeSize = sizeof(kSgemmTiled32Spv);
        sci3.pCode = kSgemmTiled32Spv;
        VkShaderModule mod3 = nullptr;
        if (vkCreateShaderModule(c.dev, &sci3, nullptr, &mod3) != VK_SUCCESS) return fail();
        VkPipelineShaderStageCreateInfo stage3{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage3.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage3.module = mod3;
        stage3.pName = "main";
        VkComputePipelineCreateInfo pci3{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci3.stage = stage3;
        pci3.layout = c.layout;
        VkResult pr3 = vkCreateComputePipelines(c.dev, nullptr, 1, &pci3, nullptr, &c.pipeline_tiled32);
        vkDestroyShaderModule(c.dev, mod3, nullptr);
        if (pr3 != VK_SUCCESS) return fail();
    }
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 64;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(c.dev, &dpi, nullptr, &c.desc_pool) != VK_SUCCESS) return fail();
    {
        auto make_dsl = [&](uint32_t nbind, VkDescriptorSetLayout* out) {
            VkDescriptorSetLayoutBinding binds[8]{};
            for (uint32_t i = 0; i < nbind; ++i) {
                binds[i].binding = i;
                binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                binds[i].descriptorCount = 1;
                binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ci.bindingCount = nbind;
            ci.pBindings = binds;
            return vkCreateDescriptorSetLayout(c.dev, &ci, nullptr, out) == VK_SUCCESS;
        };
        auto make_layout = [&](VkDescriptorSetLayout dsl, VkPipelineLayout* out) {
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
            VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            ci.setLayoutCount = 1;
            ci.pSetLayouts = &dsl;
            ci.pushConstantRangeCount = 1;
            ci.pPushConstantRanges = &pcr;
            return vkCreatePipelineLayout(c.dev, &ci, nullptr, out) == VK_SUCCESS;
        };
        if (!make_dsl(3, &c.dsl_norm) || !make_layout(c.dsl_norm, &c.layout_norm)) return fail();
        c.pipe_norm = make_pipeline(c, kRmsNormSpv, sizeof(kRmsNormSpv), c.layout_norm);
        if (!c.pipe_norm) return fail();
        if (!make_dsl(5, &c.dsl_silu) || !make_layout(c.dsl_silu, &c.layout_silu)) return fail();
        c.pipe_silu = make_pipeline(c, kSiluMulSpv, sizeof(kSiluMulSpv), c.layout_silu);
        if (!c.pipe_silu) return fail();
        if (!make_dsl(4, &c.dsl_sig) || !make_layout(c.dsl_sig, &c.layout_sig)) return fail();
        c.pipe_sig = make_pipeline(c, kSigmoidMulSpv, sizeof(kSigmoidMulSpv), c.layout_sig);
        if (!c.pipe_sig) return fail();
        if (!make_dsl(6, &c.dsl_dw) || !make_layout(c.dsl_dw, &c.layout_dw)) return fail();
        c.pipe_dw = make_pipeline(c, kDepthwiseBnSpv, sizeof(kDepthwiseBnSpv), c.layout_dw);
        if (!c.pipe_dw) return fail();
    }
    c.ready = true;
    return true;
}

}  // namespace

void configure_vulkan() {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.selected = true;
    if (init(c)) {
        std::fprintf(stderr, "Vulkan device=\"%s\"\n", c.device_name.c_str());
    } else {
        std::fprintf(stderr, "Vulkan unavailable; CPU fallback\n");
    }
}

bool vulkan_linear(const Matrix& x, const Tensor& w, const Tensor* bias, Matrix& y) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (x.rows < 8 || w.shape.size() != 2) return false;
    if (!init(c)) return false;
    const int M = x.rows, N = w.shape[0], K = w.shape[1];
    if (y.rows != M || y.cols != N) return false;
    // Transposed weight cache [K][N] in device-local memory (E36-style layout):
    // coalesced kernel loads along N; transposed once at cache fill.
    auto wit = c.weights.find(&w);
    if (wit == c.weights.end() || wit->second.bytes != w.data.size() * sizeof(float)) {
        if (wit != c.weights.end()) free_buf(c, wit->second);
        std::vector<float> wt(w.data.size());
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) wt[static_cast<std::size_t>(k) * N + n] = w.data[static_cast<std::size_t>(n) * K + k];
        c.weights[&w] = make_buf_local(c, wt.size() * sizeof(float), wt.data());
        wit = c.weights.find(&w);
        if (!wit->second.buf) return false;
    }
    // Persistent activation buffers (grow-only; no per-call allocation).
    auto ensure = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    const std::size_t xbytes = x.data.size() * sizeof(float);
    const std::size_t ybytes = y.data.size() * sizeof(float);
    if (!ensure(c.actA, xbytes) || !ensure(c.actC, ybytes)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actA.mem, 0, xbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, x.data.data(), xbytes);
        vkUnmapMemory(c.dev, c.actA.mem);
    }
    // Persistent descriptor set, rewritten with current buffer handles.
    if (!c.desc_set) {
        VkDescriptorSetLayout one = c.dsl;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = c.desc_pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &one;
        if (vkAllocateDescriptorSets(c.dev, &dai, &c.desc_set) != VK_SUCCESS) return false;
    }
    {
        const DevBuf* bufs[3] = {&c.actA, &wit->second, &c.actC};
        VkWriteDescriptorSet writes[3]{};
        VkDescriptorBufferInfo infos[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            infos[i].buffer = bufs[i]->buf;
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = c.desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c.dev, 3, writes, 0, nullptr);
    }
    // Persistent command buffer + fence, reset per call.
    if (!c.cmd) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = c.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(c.dev, &cai, &c.cmd) != VK_SUCCESS) return false;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(c.dev, &fi, nullptr, &c.fence) != VK_SUCCESS) return false;
    }
    bool ok = vkResetCommandBuffer(c.cmd, 0) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(c.cmd, &bi);
        const char* kenv = std::getenv("NANO_VULKAN_KERNEL");
        const std::string kmode = kenv ? kenv : "";
        const bool rb = (kmode == "rb");
        const bool t32 = (kmode == "tiled32") || (kmode.empty() && K <= 1024);
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          rb ? c.pipeline : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled));
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &c.desc_set, 0, nullptr);
        const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                static_cast<uint32_t>(K), 0};
        vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        const uint32_t tile = rb ? 64 : 16;
        vkCmdDispatch(c.cmd, (N + tile - 1) / tile, (M + tile - 1) / tile, 1);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    if (ok) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actC.mem, 0, ybytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(y.data.data(), mapped, ybytes);
            vkUnmapMemory(c.dev, c.actC.mem);
        } else {
            ok = false;
        }
    }
    if (!ok) return false;
    if (bias) {
        for (int t = 0; t < y.rows; ++t)
            for (int j = 0; j < y.cols; ++j) y.row(t)[j] += bias->data[j];
    }
    return true;
}


bool vulkan_feed_forward(const Matrix& input, const Tensor& norm_w, const Tensor& gate_w,
                         const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                         const Tensor& down_w, const Tensor& down_b, Matrix& output) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (gate_w.shape.size() != 2 || up_w.shape != gate_w.shape || down_w.shape.size() != 2) return false;
    if (!init(c)) return false;
    const int M = input.rows, H = input.cols;
    const int N = gate_w.shape[0], K = gate_w.shape[1];
    if (K != H || down_w.shape[0] != H || down_w.shape[1] != N) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        gate_bias.data.size() != static_cast<std::size_t>(N) ||
        up_bias.data.size() != static_cast<std::size_t>(N) ||
        down_b.data.size() != static_cast<std::size_t>(H)) return false;
    if (output.rows != M || output.cols != H) output = Matrix(M, H);

    auto ensure = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    auto get_weight_t = [&](const Tensor& w) -> const DevBuf* {
        auto it = c.weights.find(&w);
        if (it == c.weights.end() || it->second.bytes != w.data.size() * sizeof(float)) {
            if (it != c.weights.end()) free_buf(c, it->second);
            const int Nw = w.shape[0], Kw = w.shape[1];
            std::vector<float> wt(w.data.size());
            for (int n = 0; n < Nw; ++n)
                for (int k = 0; k < Kw; ++k)
                    wt[static_cast<std::size_t>(k) * Nw + n] = w.data[static_cast<std::size_t>(n) * Kw + k];
            c.weights[&w] = make_buf_local(c, wt.size() * sizeof(float), wt.data());
            it = c.weights.find(&w);
        }
        return it->second.buf ? &it->second : nullptr;
    };
    auto get_plain = [&](const Tensor& w) -> const DevBuf* {
        auto it = c.plain_weights.find(&w);
        if (it == c.plain_weights.end() || it->second.bytes != w.data.size() * sizeof(float)) {
            if (it != c.plain_weights.end()) free_buf(c, it->second);
            c.plain_weights[&w] = make_buf_local(c, w.data.size() * sizeof(float), w.data.data());
            it = c.plain_weights.find(&w);
        }
        return it->second.buf ? &it->second : nullptr;
    };
    const DevBuf* w_norm = get_plain(norm_w);
    const DevBuf* w_gate = get_weight_t(gate_w);
    const DevBuf* w_up = get_weight_t(up_w);
    const DevBuf* w_down = get_weight_t(down_w);
    if (!w_norm || !w_gate || !w_up || !w_down) return false;

    const std::size_t in_bytes = input.data.size() * sizeof(float);
    const std::size_t gate_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    if (!ensure(c.ff_in, in_bytes) || !ensure(c.ff_normed, in_bytes) ||
        !ensure(c.ff_gate, gate_bytes) || !ensure(c.ff_up, gate_bytes) ||
        !ensure(c.ff_act, gate_bytes) || !ensure(c.ff_down, out_bytes) ||
        !ensure(c.ff_bg, static_cast<std::size_t>(N) * sizeof(float)) ||
        !ensure(c.ff_bu, static_cast<std::size_t>(N) * sizeof(float))) return false;
    auto upload = [&](DevBuf& b, const float* src, std::size_t bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    if (!upload(c.ff_in, input.data.data(), in_bytes) ||
        !upload(c.ff_bg, gate_bias.data.data(), static_cast<std::size_t>(N) * sizeof(float)) ||
        !upload(c.ff_bu, up_bias.data.data(), static_cast<std::size_t>(N) * sizeof(float))) return false;

    auto ensure_set = [&](VkDescriptorSet& set, VkDescriptorSetLayout dsl,
                          const DevBuf* const* bufs, uint32_t n) {
        if (!set) {
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = c.desc_pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &dsl;
            if (vkAllocateDescriptorSets(c.dev, &dai, &set) != VK_SUCCESS) return false;
        }
        VkWriteDescriptorSet writes[5]{};
        VkDescriptorBufferInfo infos[5]{};
        for (uint32_t i = 0; i < n; ++i) {
            infos[i].buffer = bufs[i]->buf;
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c.dev, n, writes, 0, nullptr);
        return true;
    };
    const DevBuf* norm_bufs[3] = {&c.ff_in, w_norm, &c.ff_normed};
    const DevBuf* gate_bufs[3] = {&c.ff_normed, w_gate, &c.ff_gate};
    const DevBuf* up_bufs[3] = {&c.ff_normed, w_up, &c.ff_up};
    const DevBuf* silu_bufs[5] = {&c.ff_gate, &c.ff_up, &c.ff_bg, &c.ff_bu, &c.ff_act};
    const DevBuf* down_bufs[3] = {&c.ff_act, w_down, &c.ff_down};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, 3) ||
        !ensure_set(c.ds_gate, c.dsl, gate_bufs, 3) ||
        !ensure_set(c.ds_up, c.dsl, up_bufs, 3) ||
        !ensure_set(c.ds_silu, c.dsl_silu, silu_bufs, 5) ||
        !ensure_set(c.ds_down, c.dsl, down_bufs, 3)) return false;

    if (!c.cmd) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = c.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(c.dev, &cai, &c.cmd) != VK_SUCCESS) return false;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(c.dev, &fi, nullptr, &c.fence) != VK_SUCCESS) return false;
    }
    bool ok = vkResetCommandBuffer(c.cmd, 0) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(c.cmd, &bi);
        auto barrier = [&]() {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        auto record_gemm = [&](VkDescriptorSet set, int outN, int Kdim) {
            const char* kenv = std::getenv("NANO_VULKAN_KERNEL");
            const std::string kmode = kenv ? kenv : "";
            const bool rb = (kmode == "rb");
            const bool t32 = (kmode == "tiled32") || (kmode.empty() && Kdim <= 1024);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tile = rb ? 64 : 16;
            vkCmdDispatch(c.cmd, (outN + tile - 1) / tile, (M + tile - 1) / tile, 1);
        };
        // rms_norm: one workgroup per row
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        record_gemm(c.ds_gate, N, K);
        record_gemm(c.ds_up, N, K);
        barrier();
        // fused bias + SiLU*mul
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_silu);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_silu, 0, 1, &c.ds_silu, 0, nullptr);
        const uint32_t spc[4] = {static_cast<uint32_t>(M) * static_cast<uint32_t>(N),
                                 static_cast<uint32_t>(N), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_silu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * N + 255) / 256, 1, 1);
        barrier();
        record_gemm(c.ds_down, H, N);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    if (ok) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.ff_down.mem, 0, out_bytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(output.data.data(), mapped, out_bytes);
            vkUnmapMemory(c.dev, c.ff_down.mem);
        } else {
            ok = false;
        }
    }
    if (!ok) return false;
    for (int t = 0; t < output.rows; ++t)
        for (int j = 0; j < output.cols; ++j) output.row(t)[j] += down_b.data[j];
    return true;
}


bool vulkan_convolution(const Matrix& input, const Tensor& norm_w, const Tensor& pw1_w,
                        const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                        const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                        const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b,
                        Matrix& output) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (pw1_w.shape.size() != 2 || pw2_w.shape.size() != 2 || dw_w.shape.size() != 3) return false;
    if (!init(c)) return false;
    const int M = input.rows, H = input.cols;
    const int WIDE = pw1_w.shape[0], KW = pw1_w.shape[1];
    const int kernel = dw_w.shape[2];
    if (KW != H || WIDE != 2 * H || pw2_w.shape[0] != H || pw2_w.shape[1] != WIDE) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        pw1_b.data.size() != static_cast<std::size_t>(WIDE) ||
        pw2_b.data.size() != static_cast<std::size_t>(H) ||
        dw_w.data.size() != static_cast<std::size_t>(H) * kernel ||
        dw_b.data.size() != static_cast<std::size_t>(H)) return false;
    if (output.rows != M || output.cols != H) output = Matrix(M, H);

    auto ensure = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    auto get_weight_t = [&](const Tensor& w) -> const DevBuf* {
        auto it = c.weights.find(&w);
        if (it == c.weights.end() || it->second.bytes != w.data.size() * sizeof(float)) {
            if (it != c.weights.end()) free_buf(c, it->second);
            const int Nw = w.shape[0], Kw = w.shape[1];
            std::vector<float> wt(w.data.size());
            for (int n = 0; n < Nw; ++n)
                for (int k = 0; k < Kw; ++k)
                    wt[static_cast<std::size_t>(k) * Nw + n] = w.data[static_cast<std::size_t>(n) * Kw + k];
            c.weights[&w] = make_buf_local(c, wt.size() * sizeof(float), wt.data());
            it = c.weights.find(&w);
        }
        return it->second.buf ? &it->second : nullptr;
    };
    auto get_plain = [&](const Tensor& w) -> const DevBuf* {
        auto it = c.plain_weights.find(&w);
        if (it == c.plain_weights.end() || it->second.bytes != w.data.size() * sizeof(float)) {
            if (it != c.plain_weights.end()) free_buf(c, it->second);
            c.plain_weights[&w] = make_buf_local(c, w.data.size() * sizeof(float), w.data.data());
            it = c.plain_weights.find(&w);
        }
        return it->second.buf ? &it->second : nullptr;
    };
    const DevBuf* w_norm = get_plain(norm_w);
    const DevBuf* w_pw1 = get_weight_t(pw1_w);
    const DevBuf* w_pw2 = get_weight_t(pw2_w);
    if (!w_norm || !w_pw1 || !w_pw2) return false;

    // Host-prepared per-call params (mirrors CPU convolution() tap transpose):
    std::vector<float> tapw(static_cast<std::size_t>(kernel) * H);
    for (int ch = 0; ch < H; ++ch)
        for (int tap = 0; tap < kernel; ++tap)
            tapw[static_cast<std::size_t>(tap) * H + ch] =
                dw_w.data[static_cast<std::size_t>(ch) * kernel + tap];
    std::vector<float> foldbias(H), bnscale(H);
    for (int ch = 0; ch < H; ++ch) {
        foldbias[ch] = dw_b.data[ch] - bn_mean.data[ch];
        bnscale[ch] = bn_gain.data[ch] / std::sqrt(bn_var.data[ch] + 1e-5f);
    }

    const std::size_t in_bytes = input.data.size() * sizeof(float);
    const std::size_t wide_bytes = static_cast<std::size_t>(M) * WIDE * sizeof(float);
    if (!ensure(c.ff_in, in_bytes) || !ensure(c.ff_normed, in_bytes) ||
        !ensure(c.cv_wide, wide_bytes) || !ensure(c.cv_sig, in_bytes) ||
        !ensure(c.ff_down, in_bytes) ||
        !ensure(c.cv_tapw, tapw.size() * sizeof(float)) ||
        !ensure(c.cv_fold, static_cast<std::size_t>(H) * sizeof(float)) ||
        !ensure(c.cv_scale, static_cast<std::size_t>(H) * sizeof(float)) ||
        !ensure(c.cv_shift, static_cast<std::size_t>(H) * sizeof(float)) ||
        !ensure(c.cv_bg, static_cast<std::size_t>(H) * sizeof(float)) ||
        !ensure(c.cv_bu, static_cast<std::size_t>(H) * sizeof(float))) return false;
    auto upload = [&](DevBuf& b, const float* src, std::size_t bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    const float* bg_ptr = pw1_b.data.data();
    const float* bu_ptr = pw1_b.data.data() + H;
    if (!upload(c.ff_in, input.data.data(), in_bytes) ||
        !upload(c.cv_tapw, tapw.data(), tapw.size() * sizeof(float)) ||
        !upload(c.cv_fold, foldbias.data(), static_cast<std::size_t>(H) * sizeof(float)) ||
        !upload(c.cv_scale, bnscale.data(), static_cast<std::size_t>(H) * sizeof(float)) ||
        !upload(c.cv_shift, bn_shift.data.data(), static_cast<std::size_t>(H) * sizeof(float)) ||
        !upload(c.cv_bg, bg_ptr, static_cast<std::size_t>(H) * sizeof(float)) ||
        !upload(c.cv_bu, bu_ptr, static_cast<std::size_t>(H) * sizeof(float))) return false;

    auto ensure_set = [&](VkDescriptorSet& set, VkDescriptorSetLayout dsl,
                          const DevBuf* const* bufs, uint32_t n) {
        if (!set) {
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = c.desc_pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &dsl;
            if (vkAllocateDescriptorSets(c.dev, &dai, &set) != VK_SUCCESS) return false;
        }
        VkWriteDescriptorSet writes[6]{};
        VkDescriptorBufferInfo infos[6]{};
        for (uint32_t i = 0; i < n; ++i) {
            infos[i].buffer = bufs[i]->buf;
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c.dev, n, writes, 0, nullptr);
        return true;
    };
    const DevBuf* norm_bufs[3] = {&c.ff_in, w_norm, &c.ff_normed};
    const DevBuf* pw1_bufs[3] = {&c.ff_normed, w_pw1, &c.cv_wide};
    const DevBuf* sig_bufs[4] = {&c.cv_wide, &c.cv_bg, &c.cv_bu, &c.cv_sig};
    const DevBuf* dw_bufs[6] = {&c.cv_sig, &c.cv_tapw, &c.cv_fold, &c.cv_scale, &c.cv_shift, &c.ff_down};
    const DevBuf* pw2_bufs[3] = {&c.ff_down, w_pw2, &c.ff_in};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, 3) ||
        !ensure_set(c.ds_cv_gate, c.dsl, pw1_bufs, 3) ||
        !ensure_set(c.ds_sig, c.dsl_sig, sig_bufs, 4) ||
        !ensure_set(c.ds_dw, c.dsl_dw, dw_bufs, 6) ||
        !ensure_set(c.ds_cv_down, c.dsl, pw2_bufs, 3)) return false;

    if (!c.cmd) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = c.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(c.dev, &cai, &c.cmd) != VK_SUCCESS) return false;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(c.dev, &fi, nullptr, &c.fence) != VK_SUCCESS) return false;
    }
    bool ok = vkResetCommandBuffer(c.cmd, 0) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(c.cmd, &bi);
        auto barrier = [&]() {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        auto record_gemm = [&](VkDescriptorSet set, int outN, int Kdim) {
            const char* kenv = std::getenv("NANO_VULKAN_KERNEL");
            const std::string kmode = kenv ? kenv : "";
            const bool rb = (kmode == "rb");
            const bool t32 = (kmode == "tiled32") || (kmode.empty() && Kdim <= 1024);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tile = rb ? 64 : 16;
            vkCmdDispatch(c.cmd, (outN + tile - 1) / tile, (M + tile - 1) / tile, 1);
        };
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        record_gemm(c.ds_cv_gate, WIDE, KW);
        barrier();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_sig);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_sig, 0, 1, &c.ds_sig, 0, nullptr);
        const uint32_t spc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(H), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_sig, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * H + 255) / 256, 1, 1);
        barrier();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_dw);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_dw, 0, 1, &c.ds_dw, 0, nullptr);
        const uint32_t dpc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(H),
                                 static_cast<uint32_t>(kernel), 0};
        vkCmdPushConstants(c.cmd, c.layout_dw, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), dpc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        record_gemm(c.ds_cv_down, H, WIDE);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    if (ok) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.ff_in.mem, 0, in_bytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(output.data.data(), mapped, in_bytes);
            vkUnmapMemory(c.dev, c.ff_in.mem);
        } else {
            ok = false;
        }
    }
    if (!ok) return false;
    for (int t = 0; t < output.rows; ++t)
        for (int j = 0; j < output.cols; ++j) output.row(t)[j] += pw2_b.data[j];
    return true;
}

}  // namespace nano
