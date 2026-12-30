#include "vulkan_gemm.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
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
#include "shaders/sgemm_wtile_spv.h"
#include "shaders/sgemm_tiled32v2_spv.h"
#include "shaders/sgemm_tiled128_spv.h"
#include "shaders/rms_norm_spv.h"
#include "shaders/bias_silu_mul_spv.h"
#include "shaders/sigmoid_mul_spv.h"
#include "shaders/depthwise_bn_spv.h"
#include "shaders/qk_norm_rope_spv.h"
#include "shaders/softmax_rows_spv.h"
#include "shaders/copy_strided_spv.h"
#include "shaders/gemv_i8_spv.h"
#include "shaders/gemv_warp_spv.h"
#include "shaders/gemv_fold_spv.h"
#include "shaders/decode_attn_spv.h"
#include "shaders/residual_add_spv.h"
#include "shaders/gate_up_silu_spv.h"

namespace nano {
namespace {

struct DevBuf {
    VkBuffer buf = nullptr;
    VkDeviceMemory mem = nullptr;
    std::size_t bytes = 0;
    bool local = false;  // true: device-local memory (not mappable)
};

struct GemvWeight {
    DevBuf w8;
    DevBuf scales;
    int rows = 0, cols = 0;
    const Tensor* norm_for = nullptr;  // folded cache only: norm tensor folded in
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
    VkPipeline pipeline_wtile = nullptr;   // warp-tile 128x64, BK=16 kernel
    VkPipeline pipeline_tiled32v2 = nullptr; // BK32 float4-load kernel
    VkPipeline pipeline_tiled128 = nullptr; // 128x128 register-tiled (8x8/thread, BK16)
    VkDescriptorPool desc_pool = nullptr;
    DevBuf actA, actC;                 // persistent activation buffers (grow-only)
    DevBuf staging;                    // host-visible staging for device-local acts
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
    VkDescriptorSetLayout dsl_rope = nullptr, dsl_soft = nullptr, dsl_copy = nullptr;
    VkPipelineLayout layout_rope = nullptr, layout_soft = nullptr, layout_copy = nullptr;
    VkPipeline pipe_rope = nullptr, pipe_soft = nullptr, pipe_copy = nullptr;
    DevBuf att_q, att_k, att_v, att_qh, att_kt, att_vh, att_scores, att_av, att_out768, att_cos, att_sin;
    VkDescriptorSet ds_att_q = nullptr, ds_att_k = nullptr, ds_att_v = nullptr,
                    ds_rope_q = nullptr, ds_rope_k = nullptr, ds_cp_v = nullptr, ds_cp_out = nullptr,
                    ds_soft = nullptr, ds_att_out = nullptr;
    VkDescriptorSet ds_scores[8] = {};
    VkDescriptorSet ds_av[8] = {};
    int cos_cached_rows = -1;
    VkDescriptorSetLayout dsl_gemv = nullptr;
    VkPipelineLayout layout_gemv = nullptr;
    VkPipeline pipe_gemv = nullptr;
    VkPipeline pipe_gemv_warp = nullptr;
    VkPipeline pipe_gemv_fold = nullptr;
    std::unordered_map<const Tensor*, GemvWeight> gemv_folded_weights;
    VkDescriptorSetLayout dsl_decatt = nullptr;
    VkPipelineLayout layout_decatt = nullptr;
    VkPipeline pipe_decatt = nullptr;
    DevBuf cross_k[4], cross_v[4], self_k[4], self_v[4];
    VkDescriptorSet ds_dec_cross = nullptr, ds_dec_self = nullptr;
    int self_cached[4] = {-1, -1, -1, -1};
    DevBuf gemv_bias;
    VkDescriptorSet ds_gemv = nullptr;
    std::unordered_map<const Tensor*, GemvWeight> gemv_weights;
    DevBuf gemv_biases[3];
    VkDescriptorSet ds_gemv_seg[3] = {};
    VkDescriptorSetLayout dsl_resid = nullptr;
    VkPipelineLayout layout_resid = nullptr;
    VkPipeline pipe_resid = nullptr;
    DevBuf enc_state;
    DevBuf enc_tmp;
    int enc_rows = -1, enc_cols = 0;
    VkDescriptorSet ds_resid = nullptr;
    VkDescriptorSetLayout dsl_gateup = nullptr;
    VkPipelineLayout layout_gateup = nullptr;
    VkPipeline pipe_gateup = nullptr;
    VkDescriptorSet ds_gateup = nullptr;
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

// Device-local buffer without initial contents (staging copies fill it later).
DevBuf make_buf_devlocal(VkCtx& c, std::size_t bytes) {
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
    const uint32_t mt = find_mem_type(props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) { vkDestroyBuffer(c.dev, out.buf, nullptr); out.buf = nullptr; return out; }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(c.dev, &ai, nullptr, &out.mem) != VK_SUCCESS) {
        vkDestroyBuffer(c.dev, out.buf, nullptr); out.buf = nullptr; return out;
    }
    vkBindBufferMemory(c.dev, out.buf, out.mem, 0);
    out.bytes = bytes;
    out.local = true;
    return out;
}

// Device-local buffer filled from a host staging buffer via a one-time copy
// (cached weights live in VRAM, not host-visible memory — avoids RAM pressure).
DevBuf make_buf_local(VkCtx& c, std::size_t bytes, const void* data) {
    DevBuf staging = make_buf(c, bytes, data);  // (helper below duplicates alloc for empty dst)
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
    out.local = true;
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
    {
    {
        VkShaderModuleCreateInfo sci5{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci5.codeSize = sizeof(kSgemmTiled32v2Spv);
        sci5.pCode = kSgemmTiled32v2Spv;
        VkShaderModule mod5 = nullptr;
        if (vkCreateShaderModule(c.dev, &sci5, nullptr, &mod5) != VK_SUCCESS) return fail();
        VkPipelineShaderStageCreateInfo stage5{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage5.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage5.module = mod5;
        stage5.pName = "main";
        VkComputePipelineCreateInfo pci5{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci5.stage = stage5;
        pci5.layout = c.layout;
        VkResult pr5 = vkCreateComputePipelines(c.dev, nullptr, 1, &pci5, nullptr, &c.pipeline_tiled32v2);
        vkDestroyShaderModule(c.dev, mod5, nullptr);
        if (pr5 != VK_SUCCESS) return fail();
    }
    {
        VkShaderModuleCreateInfo sci6{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci6.codeSize = sizeof(kSgemmTiled128Spv);
        sci6.pCode = kSgemmTiled128Spv;
        VkShaderModule mod6 = nullptr;
        if (vkCreateShaderModule(c.dev, &sci6, nullptr, &mod6) != VK_SUCCESS) return fail();
        VkPipelineShaderStageCreateInfo stage6{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage6.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage6.module = mod6;
        stage6.pName = "main";
        VkComputePipelineCreateInfo pci6{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci6.stage = stage6;
        pci6.layout = c.layout;
        VkResult pr6 = vkCreateComputePipelines(c.dev, nullptr, 1, &pci6, nullptr, &c.pipeline_tiled128);
        vkDestroyShaderModule(c.dev, mod6, nullptr);
        if (pr6 != VK_SUCCESS) return fail();
    }
        VkShaderModuleCreateInfo sci4{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci4.codeSize = sizeof(kSgemmWtileSpv);
        sci4.pCode = kSgemmWtileSpv;
        VkShaderModule mod4 = nullptr;
        if (vkCreateShaderModule(c.dev, &sci4, nullptr, &mod4) != VK_SUCCESS) return fail();
        VkPipelineShaderStageCreateInfo stage4{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage4.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage4.module = mod4;
        stage4.pName = "main";
        VkComputePipelineCreateInfo pci4{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci4.stage = stage4;
        pci4.layout = c.layout;
        VkResult pr4 = vkCreateComputePipelines(c.dev, nullptr, 1, &pci4, nullptr, &c.pipeline_wtile);
        vkDestroyShaderModule(c.dev, mod4, nullptr);
        if (pr4 != VK_SUCCESS) return fail();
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
        if (!make_dsl(5, &c.dsl_rope) || !make_layout(c.dsl_rope, &c.layout_rope)) return fail();
        c.pipe_rope = make_pipeline(c, kQkNormRopeSpv, sizeof(kQkNormRopeSpv), c.layout_rope);
        if (!c.pipe_rope) return fail();
        if (!make_dsl(1, &c.dsl_soft) || !make_layout(c.dsl_soft, &c.layout_soft)) return fail();
        c.pipe_soft = make_pipeline(c, kSoftmaxRowsSpv, sizeof(kSoftmaxRowsSpv), c.layout_soft);
        if (!c.pipe_soft) return fail();
        if (!make_dsl(2, &c.dsl_copy) || !make_layout(c.dsl_copy, &c.layout_copy)) return fail();
        c.pipe_copy = make_pipeline(c, kCopyStridedSpv, sizeof(kCopyStridedSpv), c.layout_copy);
        if (!c.pipe_copy) return fail();
        if (!make_dsl(3, &c.dsl_resid) || !make_layout(c.dsl_resid, &c.layout_resid)) return fail();
        c.pipe_resid = make_pipeline(c, kResidualAddSpv, sizeof(kResidualAddSpv), c.layout_resid);
        if (!c.pipe_resid) return fail();
        if (!make_dsl(6, &c.dsl_gateup) || !make_layout(c.dsl_gateup, &c.layout_gateup)) return fail();
        c.pipe_gateup = make_pipeline(c, kGateUpSpv, sizeof(kGateUpSpv), c.layout_gateup);
        if (!c.pipe_gateup) return fail();
        if (!make_dsl(5, &c.dsl_gemv) || !make_layout(c.dsl_gemv, &c.layout_gemv)) return fail();
        c.pipe_gemv = make_pipeline(c, kGemvI8Spv, sizeof(kGemvI8Spv), c.layout_gemv);
        if (!c.pipe_gemv) return fail();
        c.pipe_gemv_warp = make_pipeline(c, kGemvWarpSpv, sizeof(kGemvWarpSpv), c.layout_gemv);
        if (!c.pipe_gemv_warp) return fail();
        c.pipe_gemv_fold = make_pipeline(c, kGemvFoldSpv, sizeof(kGemvFoldSpv), c.layout_gemv);
        if (!c.pipe_gemv_fold) return fail();
        if (!make_dsl(5, &c.dsl_decatt) || !make_layout(c.dsl_decatt, &c.layout_decatt)) return fail();
        c.pipe_decatt = make_pipeline(c, kDecodeAttnSpv, sizeof(kDecodeAttnSpv), c.layout_decatt);
        if (!c.pipe_decatt) return fail();
    }
    c.ready = true;
    return true;
}

// Int8 group-64 GEMV for single-token decoding (E38/E40 analog):
// one 256-thread workgroup per output row, packed-uint32 weights unpacked
// on the fly, per-group scales, optional bias. Caller holds c.mutex and
// has already run init().
bool gemv_i8(VkCtx& c, const Matrix& x, const Tensor& w, const Tensor* bias, Matrix& y) {
    const int rows = w.shape[0], K = w.shape[1];
    if (rows <= 0 || K % 64 != 0 || x.cols != K || y.rows != 1 || y.cols != rows) return false;
    const int groups = K / 64;
    const int words_per_row = K / 4;
    auto it = c.gemv_weights.find(&w);
    if (it == c.gemv_weights.end() || it->second.rows != rows || it->second.cols != K) {
        if (it != c.gemv_weights.end()) {
            free_buf(c, it->second.w8);
            free_buf(c, it->second.scales);
        }
        GemvWeight gw;
        gw.rows = rows; gw.cols = K;
        std::vector<uint32_t> packed(static_cast<std::size_t>(rows) * words_per_row, 0);
        std::vector<float> scales(static_cast<std::size_t>(rows) * groups, 1.0f);
        for (int r = 0; r < rows; ++r) {
            const float* rowp = w.data.data() + static_cast<std::size_t>(r) * K;
            for (int g = 0; g < groups; ++g) {
                const int begin = g * 64;
                float maxabs = 0.0f;
                for (int k = begin; k < begin + 64; ++k) maxabs = std::max(maxabs, std::fabs(rowp[k]));
                float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
                if (maxabs > 0.0f) {
                    double best_mse = -1.0;
                    for (const float factor : {1.0f, 0.9f, 0.8f, 0.7f, 0.6f}) {
                        const float trial_scale = scale * factor;
                        const float inverse_trial = 1.0f / trial_scale;
                        double mse = 0.0;
                        for (int k = begin; k < begin + 64; ++k) {
                            const long v = std::clamp(std::lround(rowp[k] * inverse_trial), -127L, 127L);
                            const double err = static_cast<double>(rowp[k]) - static_cast<double>(v) * trial_scale;
                            mse += err * err;
                        }
                        if (best_mse < 0.0 || mse < best_mse) { best_mse = mse; scale = trial_scale; }
                    }
                }
                scales[static_cast<std::size_t>(r) * groups + g] = scale;
                const float inverse = 1.0f / scale;
                for (int kk = 0; kk < 64; kk += 4) {
                    uint32_t word = 0;
                    for (int b = 0; b < 4; ++b) {
                        const long v = std::clamp(std::lround(rowp[begin + kk + b] * inverse), -127L, 127L);
                        word |= static_cast<uint32_t>(static_cast<uint8_t>(v & 0xFF)) << (8 * b);
                    }
                    packed[static_cast<std::size_t>(r) * words_per_row + (begin + kk) / 4] = word;
                }
            }
        }
        gw.w8 = make_buf_local(c, packed.size() * sizeof(uint32_t), packed.data());
        gw.scales = make_buf_local(c, scales.size() * sizeof(float), scales.data());
        if (!gw.w8.buf || !gw.scales.buf) {
            free_buf(c, gw.w8); free_buf(c, gw.scales);
            return false;
        }
        c.gemv_weights[&w] = gw;
        it = c.gemv_weights.find(&w);
    }
    const GemvWeight& gw = it->second;
    auto ensure = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes && !b.local) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    const std::size_t xbytes = x.data.size() * sizeof(float);
    const std::size_t bbytes = static_cast<std::size_t>(rows) * sizeof(float);
    if (!ensure(c.actA, xbytes) || !ensure(c.gemv_bias, bbytes)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actA.mem, 0, xbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, x.data.data(), xbytes);
        vkUnmapMemory(c.dev, c.actA.mem);
        if (vkMapMemory(c.dev, c.gemv_bias.mem, 0, bbytes, 0, &mapped) != VK_SUCCESS) return false;
        if (bias) std::memcpy(mapped, bias->data.data(), bbytes);
        else std::memset(mapped, 0, bbytes);
        vkUnmapMemory(c.dev, c.gemv_bias.mem);
    }
    if (!c.ds_gemv) {
        VkDescriptorSetLayout one = c.dsl_gemv;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = c.desc_pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &one;
        if (vkAllocateDescriptorSets(c.dev, &dai, &c.ds_gemv) != VK_SUCCESS) return false;
    }
    {
        const DevBuf* bufs[5] = {&gw.w8, &gw.scales, &c.actA, &c.gemv_bias, &c.actC};
        if (!ensure(c.actC, bbytes)) return false;
        VkWriteDescriptorSet writes[8]{};
        VkDescriptorBufferInfo infos[8]{};
        for (uint32_t i = 0; i < 5; ++i) {
            infos[i].buffer = bufs[i]->buf;
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = c.ds_gemv;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(c.dev, 5, writes, 0, nullptr);
    }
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
        static const bool warp_gemv = [] {
            const char* e = std::getenv("NANO_VULKAN_GEMV_WARP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, warp_gemv ? c.pipe_gemv_warp : c.pipe_gemv);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_gemv, 0, 1, &c.ds_gemv, 0, nullptr);
        const uint32_t pc[4] = {static_cast<uint32_t>(K), static_cast<uint32_t>(groups),
                                static_cast<uint32_t>(words_per_row), 0};
        vkCmdPushConstants(c.cmd, c.layout_gemv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(c.cmd, warp_gemv ? static_cast<uint32_t>((rows + 3) / 4) : static_cast<uint32_t>(rows), 1, 1);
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
        if (vkMapMemory(c.dev, c.actC.mem, 0, bbytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(y.data.data(), mapped, bbytes);
            vkUnmapMemory(c.dev, c.actC.mem);
        } else {
            ok = false;
        }
    }
    return ok;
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
    if (w.shape.size() != 2) return false;
    if (!init(c)) return false;
    if (x.rows == 1 && w.shape[1] >= 1024 && w.shape[1] % 64 == 0) return gemv_i8(c, x, w, bias, y);
    if (x.rows < 8) return false;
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
    // Default: device-local activations + staging copies (VRAM-resident tiles);
    // NANO_VULKAN_HOST_ACT=1 forces the old host-visible buffers.
    const bool devlocal = std::getenv("NANO_VULKAN_DEVLOCAL_ACT") &&
                            std::string(std::getenv("NANO_VULKAN_DEVLOCAL_ACT")) == "1";  // opt-in: measured neutral (Entry 135)
    const std::size_t xbytes = x.data.size() * sizeof(float);
    const std::size_t ybytes = y.data.size() * sizeof(float);
    auto ensure_act = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes && b.local == devlocal) return true;
        free_buf(c, b);
        b = devlocal ? make_buf_devlocal(c, bytes) : make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    if (!ensure_act(c.actA, xbytes) || !ensure_act(c.actC, ybytes)) return false;
    if (devlocal) {
        if (!c.staging.buf || c.staging.bytes < std::max(xbytes, ybytes) || c.staging.local) {
            free_buf(c, c.staging);
            c.staging = make_buf(c, std::max(xbytes, ybytes), nullptr);
            if (!c.staging.buf) return false;
        }
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.staging.mem, 0, xbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, x.data.data(), xbytes);
        vkUnmapMemory(c.dev, c.staging.mem);
    } else {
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
        const bool wt = (kmode == "wtile");
        const bool aligned4 = (K % 4 == 0) && (N % 4 == 0);
        const bool k128 = (kmode == "tiled128") && aligned4;
        const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && K <= 1024)) && aligned4 && !k128;
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          k128 ? c.pipeline_tiled128 : (rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled)))));
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &c.desc_set, 0, nullptr);
        const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                static_cast<uint32_t>(K), 0};
        vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        const uint32_t tileM = k128 ? 128 : (rb ? 64 : (wt ? 128 : 16));
        const uint32_t tileN = k128 ? 128 : (rb ? 64 : (wt ? 64 : 16));
        if (devlocal) {
            VkBufferCopy up{0, 0, xbytes};
            vkCmdCopyBuffer(c.cmd, c.staging.buf, c.actA.buf, 1, &up);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdDispatch(c.cmd, (N + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        if (devlocal) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            VkBufferCopy down{0, 0, ybytes};
            vkCmdCopyBuffer(c.cmd, c.actC.buf, c.staging.buf, 1, &down);
        }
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
        VkDeviceMemory src_mem = devlocal ? c.staging.mem : c.actC.mem;
        if (vkMapMemory(c.dev, src_mem, 0, ybytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(y.data.data(), mapped, ybytes);
            vkUnmapMemory(c.dev, src_mem);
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
        VkWriteDescriptorSet writes[8]{};
        VkDescriptorBufferInfo infos[8]{};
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
    const DevBuf* gateup_bufs[6] = {&c.ff_normed, w_gate, w_up, &c.ff_bg, &c.ff_bu, &c.ff_act};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, 3) ||
        !ensure_set(c.ds_gate, c.dsl, gate_bufs, 3) ||
        !ensure_set(c.ds_up, c.dsl, up_bufs, 3) ||
        !ensure_set(c.ds_silu, c.dsl_silu, silu_bufs, 5) ||
        !ensure_set(c.ds_gateup, c.dsl_gateup, gateup_bufs, 6) ||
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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        };
        // rms_norm: one workgroup per row
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        static const bool fused_gu = [] {
            const char* e = std::getenv("NANO_VULKAN_FUSED_GATEUP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (fused_gu) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_gateup);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_gateup, 0, 1, &c.ds_gateup, 0, nullptr);
            const uint32_t gpc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                     static_cast<uint32_t>(K), 0};
            vkCmdPushConstants(c.cmd, c.layout_gateup, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), gpc);
            vkCmdDispatch(c.cmd, (N + 15) / 16, (M + 15) / 16, 1);
            barrier();
        } else {
            record_gemm(c.ds_gate, N, K);
            record_gemm(c.ds_up, N, K);
            barrier();
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_silu);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_silu, 0, 1, &c.ds_silu, 0, nullptr);
            const uint32_t spc[4] = {static_cast<uint32_t>(M) * static_cast<uint32_t>(N),
                                     static_cast<uint32_t>(N), 0, 0};
            vkCmdPushConstants(c.cmd, c.layout_silu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
            vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * N + 255) / 256, 1, 1);
            barrier();
        }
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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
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


bool vulkan_attention(const Matrix& input, const Tensor& norm_w, const Tensor& qw,
                      const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                      const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin,
                      Matrix& output) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (qw.shape.size() != 2 || kw.shape != qw.shape || vw.shape != qw.shape || out_w.shape != qw.shape) return false;
    if (!init(c)) return false;
    const int M = input.rows, H = input.cols;
    const int heads = 8;
    if (H % heads != 0) return false;
    const int hd = H / heads;
    if (hd > 96) return false;  // rope shader shared tile is sized for <=96
    if (qw.shape[0] != H || qw.shape[1] != H) return false;
    if (cos.rows < M || sin.rows < M || cos.cols < hd / 2 || sin.cols < hd / 2) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        qn_w.data.size() != static_cast<std::size_t>(hd) ||
        kn_w.data.size() != static_cast<std::size_t>(hd) ||
        out_b.data.size() != static_cast<std::size_t>(H)) return false;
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
    const DevBuf* w_qn = get_plain(qn_w);
    const DevBuf* w_kn = get_plain(kn_w);
    const DevBuf* w_q = get_weight_t(qw);
    const DevBuf* w_k = get_weight_t(kw);
    const DevBuf* w_v = get_weight_t(vw);
    const DevBuf* w_out = get_weight_t(out_w);
    if (!w_norm || !w_qn || !w_kn || !w_q || !w_k || !w_v || !w_out) return false;

    const std::size_t in_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    const std::size_t scores_bytes = static_cast<std::size_t>(heads) * M * M * sizeof(float);
    const std::size_t cos_bytes = static_cast<std::size_t>(M) * (hd / 2) * sizeof(float);
    if (!ensure(c.ff_in, in_bytes) || !ensure(c.ff_normed, in_bytes) ||
        !ensure(c.att_q, in_bytes) || !ensure(c.att_k, in_bytes) || !ensure(c.att_v, in_bytes) ||
        !ensure(c.att_qh, in_bytes) || !ensure(c.att_kt, in_bytes) || !ensure(c.att_vh, in_bytes) ||
        !ensure(c.att_av, in_bytes) || !ensure(c.att_out768, in_bytes) ||
        !ensure(c.ff_down, in_bytes) || !ensure(c.att_scores, scores_bytes) ||
        !ensure(c.att_cos, cos_bytes) || !ensure(c.att_sin, cos_bytes)) return false;
    auto upload = [&](DevBuf& b, const float* src, std::size_t bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    if (!upload(c.ff_in, input.data.data(), in_bytes)) return false;
    if (c.cos_cached_rows != M) {
        if (!upload(c.att_cos, cos.data.data(), cos_bytes) ||
            !upload(c.att_sin, sin.data.data(), cos_bytes)) return false;
        c.cos_cached_rows = M;
    }

    auto ensure_set = [&](VkDescriptorSet& set, VkDescriptorSetLayout dsl,
                          const DevBuf* const* bufs, const std::size_t* offsets, uint32_t n) {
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
            infos[i].offset = offsets ? offsets[i] : 0;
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
    const DevBuf* q_bufs[3] = {&c.ff_normed, w_q, &c.att_q};
    const DevBuf* k_bufs[3] = {&c.ff_normed, w_k, &c.att_k};
    const DevBuf* v_bufs[3] = {&c.ff_normed, w_v, &c.att_v};
    const DevBuf* rope_q_bufs[5] = {&c.att_q, w_qn, &c.att_cos, &c.att_sin, &c.att_qh};
    const DevBuf* rope_k_bufs[5] = {&c.att_k, w_kn, &c.att_cos, &c.att_sin, &c.att_kt};
    const DevBuf* cpv_bufs[2] = {&c.att_v, &c.att_vh};
    const DevBuf* soft_bufs[1] = {&c.att_scores};
    const DevBuf* cpout_bufs[2] = {&c.att_av, &c.att_out768};
    const DevBuf* out_bufs[3] = {&c.att_out768, w_out, &c.ff_down};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_q, c.dsl, q_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_k, c.dsl, k_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_v, c.dsl, v_bufs, nullptr, 3) ||
        !ensure_set(c.ds_rope_q, c.dsl_rope, rope_q_bufs, nullptr, 5) ||
        !ensure_set(c.ds_rope_k, c.dsl_rope, rope_k_bufs, nullptr, 5) ||
        !ensure_set(c.ds_cp_v, c.dsl_copy, cpv_bufs, nullptr, 2) ||
        !ensure_set(c.ds_soft, c.dsl_soft, soft_bufs, nullptr, 1) ||
        !ensure_set(c.ds_cp_out, c.dsl_copy, cpout_bufs, nullptr, 2) ||
        !ensure_set(c.ds_att_out, c.dsl, out_bufs, nullptr, 3)) return false;
    for (int h = 0; h < heads; ++h) {
        const DevBuf* s_bufs[3] = {&c.att_qh, &c.att_kt, &c.att_scores};
        const std::size_t s_off[3] = {static_cast<std::size_t>(h) * M * hd * sizeof(float),
                                      static_cast<std::size_t>(h) * hd * M * sizeof(float),
                                      static_cast<std::size_t>(h) * M * M * sizeof(float)};
        if (!ensure_set(c.ds_scores[h], c.dsl, s_bufs, s_off, 3)) return false;
        const DevBuf* av_bufs[3] = {&c.att_scores, &c.att_vh, &c.att_av};
        const std::size_t av_off[3] = {static_cast<std::size_t>(h) * M * M * sizeof(float),
                                       static_cast<std::size_t>(h) * M * hd * sizeof(float),
                                       static_cast<std::size_t>(h) * M * hd * sizeof(float)};
        if (!ensure_set(c.ds_av[h], c.dsl, av_bufs, av_off, 3)) return false;
    }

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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        };
        // norm
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        // QKV projections
        record_gemm(c.ds_att_q, H, H);
        record_gemm(c.ds_att_k, H, H);
        record_gemm(c.ds_att_v, H, H);
        barrier();
        // qk norm + RoPE (Q scaled by 1/sqrt(hd) fused; K written transposed)
        for (int mode = 0; mode <= 1; ++mode) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_rope);
            VkDescriptorSet set = mode == 0 ? c.ds_rope_q : c.ds_rope_k;
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_rope, 0, 1, &set, 0, nullptr);
            const uint32_t rpc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                     static_cast<uint32_t>(hd), static_cast<uint32_t>(mode)};
            vkCmdPushConstants(c.cmd, c.layout_rope, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), rpc);
            vkCmdDispatch(c.cmd, static_cast<uint32_t>(M * heads), 1, 1);
        }
        // V -> head-major copy
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_copy);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_copy, 0, 1, &c.ds_cp_v, 0, nullptr);
        const uint32_t cpc0[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                  static_cast<uint32_t>(hd), 0};
        vkCmdPushConstants(c.cmd, c.layout_copy, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc0), cpc0);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * heads * hd + 255) / 256, 1, 1);
        barrier();
        // scores per head: Qh [M][hd] x Kt [hd][M] -> S [M][M]
        for (int h = 0; h < heads; ++h) record_gemm(c.ds_scores[h], M, hd);
        barrier();
        // softmax rows (in place on scores)
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_soft);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_soft, 0, 1, &c.ds_soft, 0, nullptr);
        const uint32_t spc[4] = {static_cast<uint32_t>(heads * M), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_soft, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(heads * M), 1, 1);
        barrier();
        // AV per head: S [M][M] x Vh [M][hd] -> AV [M][hd]
        for (int h = 0; h < heads; ++h) record_gemm(c.ds_av[h], hd, M);
        barrier();
        // AV heads -> [M][H] natural layout
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_copy);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_copy, 0, 1, &c.ds_cp_out, 0, nullptr);
        const uint32_t cpc1[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                  static_cast<uint32_t>(hd), 1};
        vkCmdPushConstants(c.cmd, c.layout_copy, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc1), cpc1);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * heads * hd + 255) / 256, 1, 1);
        barrier();
        // output projection
        record_gemm(c.ds_att_out, H, H);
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
        if (vkMapMemory(c.dev, c.ff_down.mem, 0, in_bytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(output.data.data(), mapped, in_bytes);
            vkUnmapMemory(c.dev, c.ff_down.mem);
        } else {
            ok = false;
        }
    }
    if (!ok) return false;
    for (int t = 0; t < output.rows; ++t)
        for (int j = 0; j < output.cols; ++j) output.row(t)[j] += out_b.data[j];
    return true;
}


bool vulkan_enc_load(const Matrix& state) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected || !init(c)) return false;
    const std::size_t bytes = state.data.size() * sizeof(float);
    if (!c.enc_state.buf || c.enc_state.bytes < bytes) {
        free_buf(c, c.enc_state);
        c.enc_state = make_buf(c, bytes, nullptr);
        if (!c.enc_state.buf) return false;
    }
    void* mapped = nullptr;
    if (vkMapMemory(c.dev, c.enc_state.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
    std::memcpy(mapped, state.data.data(), bytes);
    vkUnmapMemory(c.dev, c.enc_state.mem);
    c.enc_rows = state.rows;
    c.enc_cols = state.cols;
    return true;
}

bool vulkan_enc_snapshot(Matrix& out) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected || !init(c) || !c.enc_state.buf || c.enc_rows < 0) return false;
    out = Matrix(c.enc_rows, c.enc_cols);
    const std::size_t bytes = out.data.size() * sizeof(float);
    void* mapped = nullptr;
    if (vkMapMemory(c.dev, c.enc_state.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
    std::memcpy(out.data.data(), mapped, bytes);
    vkUnmapMemory(c.dev, c.enc_state.mem);
    return true;
}

// Resident FFN: state buffer stays on device; norm reads enc_state, residual
// add (with down bias) writes back into enc_state. One submission per call.
bool vulkan_enc_feed_forward(const Tensor& norm_w, const Tensor& gate_w, const Tensor& up_w,
                             const Tensor& gate_bias, const Tensor& up_bias,
                             const Tensor& down_w, const Tensor& down_b, float residual_scale) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected || !c.enc_state.buf || c.enc_rows < 0) return false;
    if (gate_w.shape.size() != 2 || up_w.shape != gate_w.shape || down_w.shape.size() != 2) return false;
    if (!init(c)) return false;
    const int M = c.enc_rows, H = c.enc_cols;
    const int N = gate_w.shape[0], K = gate_w.shape[1];
    if (K != H || down_w.shape[0] != H || down_w.shape[1] != N) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        gate_bias.data.size() != static_cast<std::size_t>(N) ||
        up_bias.data.size() != static_cast<std::size_t>(N) ||
        down_b.data.size() != static_cast<std::size_t>(H)) return false;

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
    const DevBuf* w_downb = get_plain(down_b);
    if (!w_norm || !w_gate || !w_up || !w_down || !w_downb) return false;

    const std::size_t in_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    const std::size_t gate_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    if (!ensure(c.ff_normed, in_bytes) || !ensure(c.ff_gate, gate_bytes) ||
        !ensure(c.ff_up, gate_bytes) || !ensure(c.ff_act, gate_bytes) ||
        !ensure(c.ff_down, in_bytes) ||
        !ensure(c.ff_bg, static_cast<std::size_t>(N) * sizeof(float)) ||
        !ensure(c.ff_bu, static_cast<std::size_t>(N) * sizeof(float))) return false;
    auto upload = [&](DevBuf& b, const float* src, std::size_t bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    if (!upload(c.ff_bg, gate_bias.data.data(), static_cast<std::size_t>(N) * sizeof(float)) ||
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
    const DevBuf* norm_bufs[3] = {&c.enc_state, w_norm, &c.ff_normed};
    const DevBuf* gate_bufs[3] = {&c.ff_normed, w_gate, &c.ff_gate};
    const DevBuf* up_bufs[3] = {&c.ff_normed, w_up, &c.ff_up};
    const DevBuf* silu_bufs[5] = {&c.ff_gate, &c.ff_up, &c.ff_bg, &c.ff_bu, &c.ff_act};
    const DevBuf* down_bufs[3] = {&c.ff_act, w_down, &c.ff_down};
    const DevBuf* gateup_bufs[6] = {&c.ff_normed, w_gate, w_up, &c.ff_bg, &c.ff_bu, &c.ff_act};
    const DevBuf* resid_bufs[3] = {&c.enc_state, &c.ff_down, w_downb};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, 3) ||
        !ensure_set(c.ds_gate, c.dsl, gate_bufs, 3) ||
        !ensure_set(c.ds_up, c.dsl, up_bufs, 3) ||
        !ensure_set(c.ds_silu, c.dsl_silu, silu_bufs, 5) ||
        !ensure_set(c.ds_gateup, c.dsl_gateup, gateup_bufs, 6) ||
        !ensure_set(c.ds_down, c.dsl, down_bufs, 3) ||
        !ensure_set(c.ds_resid, c.dsl_resid, resid_bufs, 3)) return false;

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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        };
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        static const bool fused_gu = [] {
            const char* e = std::getenv("NANO_VULKAN_FUSED_GATEUP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (fused_gu) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_gateup);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_gateup, 0, 1, &c.ds_gateup, 0, nullptr);
            const uint32_t gpc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                     static_cast<uint32_t>(K), 0};
            vkCmdPushConstants(c.cmd, c.layout_gateup, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gpc), gpc);
            vkCmdDispatch(c.cmd, (N + 15) / 16, (M + 15) / 16, 1);
            barrier();
        } else {
            record_gemm(c.ds_gate, N, K);
            record_gemm(c.ds_up, N, K);
            barrier();
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_silu);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_silu, 0, 1, &c.ds_silu, 0, nullptr);
            const uint32_t spc[4] = {static_cast<uint32_t>(M) * static_cast<uint32_t>(N),
                                     static_cast<uint32_t>(N), 0, 0};
            vkCmdPushConstants(c.cmd, c.layout_silu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
            vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * N + 255) / 256, 1, 1);
            barrier();
        }
        record_gemm(c.ds_down, H, N);
        barrier();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_resid);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_resid, 0, 1, &c.ds_resid, 0, nullptr);
        struct ResidPC { uint32_t total; uint32_t cols; float scale; uint32_t pad; };
        const ResidPC rpc{static_cast<uint32_t>(M) * static_cast<uint32_t>(H),
                          static_cast<uint32_t>(H), residual_scale, 0};
        vkCmdPushConstants(c.cmd, c.layout_resid, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * H + 255) / 256, 1, 1);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    return ok;
}

bool vulkan_enc_convolution(const Tensor& norm_w, const Tensor& pw1_w,
                        const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                        const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                        const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (pw1_w.shape.size() != 2 || pw2_w.shape.size() != 2 || dw_w.shape.size() != 3) return false;
    if (!init(c)) return false;
    if (!c.enc_state.buf || c.enc_rows < 0) return false;
    const int M = c.enc_rows, H = c.enc_cols;
    const int WIDE = pw1_w.shape[0], KW = pw1_w.shape[1];
    const int kernel = dw_w.shape[2];
    if (KW != H || WIDE != 2 * H || pw2_w.shape[0] != H || pw2_w.shape[1] != WIDE) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        pw1_b.data.size() != static_cast<std::size_t>(WIDE) ||
        pw2_b.data.size() != static_cast<std::size_t>(H) ||
        dw_w.data.size() != static_cast<std::size_t>(H) * kernel ||
        dw_b.data.size() != static_cast<std::size_t>(H)) return false;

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
    const DevBuf* w_pw2b = get_plain(pw2_b);
    if (!w_norm || !w_pw1 || !w_pw2 || !w_pw2b) return false;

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

    const std::size_t in_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    const std::size_t wide_bytes = static_cast<std::size_t>(M) * WIDE * sizeof(float);
    if (!ensure(c.enc_tmp, in_bytes) || !ensure(c.ff_in, in_bytes) || !ensure(c.ff_normed, in_bytes) ||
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
    if (!upload(c.cv_tapw, tapw.data(), tapw.size() * sizeof(float)) ||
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
    const DevBuf* norm_bufs[3] = {&c.enc_state, w_norm, &c.ff_normed};
    const DevBuf* pw1_bufs[3] = {&c.ff_normed, w_pw1, &c.cv_wide};
    const DevBuf* sig_bufs[4] = {&c.cv_wide, &c.cv_bg, &c.cv_bu, &c.cv_sig};
    const DevBuf* dw_bufs[6] = {&c.cv_sig, &c.cv_tapw, &c.cv_fold, &c.cv_scale, &c.cv_shift, &c.ff_down};
    const DevBuf* pw2_bufs[3] = {&c.ff_down, w_pw2, &c.enc_tmp};
    const DevBuf* resid_bufs[3] = {&c.enc_state, &c.enc_tmp, w_pw2b};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, 3) ||
        !ensure_set(c.ds_cv_gate, c.dsl, pw1_bufs, 3) ||
        !ensure_set(c.ds_sig, c.dsl_sig, sig_bufs, 4) ||
        !ensure_set(c.ds_dw, c.dsl_dw, dw_bufs, 6) ||
        !ensure_set(c.ds_cv_down, c.dsl, pw2_bufs, 3) ||
        !ensure_set(c.ds_resid, c.dsl_resid, resid_bufs, 3)) return false;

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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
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
        barrier();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_resid);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_resid, 0, 1, &c.ds_resid, 0, nullptr);
        struct ResidPC { uint32_t total; uint32_t cols; float scale; uint32_t pad; };
        const ResidPC rpc{static_cast<uint32_t>(M) * static_cast<uint32_t>(H),
                          static_cast<uint32_t>(H), 1.0f, 0};
        vkCmdPushConstants(c.cmd, c.layout_resid, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * H + 255) / 256, 1, 1);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    return ok;
}

bool vulkan_enc_attention(const Tensor& norm_w, const Tensor& qw,
                      const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                      const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (qw.shape.size() != 2 || kw.shape != qw.shape || vw.shape != qw.shape || out_w.shape != qw.shape) return false;
    if (!init(c)) return false;
    if (!c.enc_state.buf || c.enc_rows < 0) return false;
    const int M = c.enc_rows, H = c.enc_cols;
    const int heads = 8;
    if (H % heads != 0) return false;
    const int hd = H / heads;
    if (hd > 96) return false;  // rope shader shared tile is sized for <=96
    if (qw.shape[0] != H || qw.shape[1] != H) return false;
    if (cos.rows < M || sin.rows < M || cos.cols < hd / 2 || sin.cols < hd / 2) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(H) ||
        qn_w.data.size() != static_cast<std::size_t>(hd) ||
        kn_w.data.size() != static_cast<std::size_t>(hd) ||
        out_b.data.size() != static_cast<std::size_t>(H)) return false;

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
    const DevBuf* w_qn = get_plain(qn_w);
    const DevBuf* w_kn = get_plain(kn_w);
    const DevBuf* w_q = get_weight_t(qw);
    const DevBuf* w_k = get_weight_t(kw);
    const DevBuf* w_v = get_weight_t(vw);
    const DevBuf* w_out = get_weight_t(out_w);
    const DevBuf* w_outb = get_plain(out_b);
    if (!w_norm || !w_qn || !w_kn || !w_q || !w_k || !w_v || !w_out || !w_outb) return false;

    const std::size_t in_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
    const std::size_t scores_bytes = static_cast<std::size_t>(heads) * M * M * sizeof(float);
    const std::size_t cos_bytes = static_cast<std::size_t>(M) * (hd / 2) * sizeof(float);
    if (!ensure(c.ff_in, in_bytes) || !ensure(c.ff_normed, in_bytes) ||
        !ensure(c.att_q, in_bytes) || !ensure(c.att_k, in_bytes) || !ensure(c.att_v, in_bytes) ||
        !ensure(c.att_qh, in_bytes) || !ensure(c.att_kt, in_bytes) || !ensure(c.att_vh, in_bytes) ||
        !ensure(c.att_av, in_bytes) || !ensure(c.att_out768, in_bytes) ||
        !ensure(c.ff_down, in_bytes) || !ensure(c.att_scores, scores_bytes) ||
        !ensure(c.att_cos, cos_bytes) || !ensure(c.att_sin, cos_bytes)) return false;
    auto upload = [&](DevBuf& b, const float* src, std::size_t bytes) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    if (c.cos_cached_rows != M) {
        if (!upload(c.att_cos, cos.data.data(), cos_bytes) ||
            !upload(c.att_sin, sin.data.data(), cos_bytes)) return false;
        c.cos_cached_rows = M;
    }

    auto ensure_set = [&](VkDescriptorSet& set, VkDescriptorSetLayout dsl,
                          const DevBuf* const* bufs, const std::size_t* offsets, uint32_t n) {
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
            infos[i].offset = offsets ? offsets[i] : 0;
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
    const DevBuf* norm_bufs[3] = {&c.enc_state, w_norm, &c.ff_normed};
    const DevBuf* q_bufs[3] = {&c.ff_normed, w_q, &c.att_q};
    const DevBuf* k_bufs[3] = {&c.ff_normed, w_k, &c.att_k};
    const DevBuf* v_bufs[3] = {&c.ff_normed, w_v, &c.att_v};
    const DevBuf* rope_q_bufs[5] = {&c.att_q, w_qn, &c.att_cos, &c.att_sin, &c.att_qh};
    const DevBuf* rope_k_bufs[5] = {&c.att_k, w_kn, &c.att_cos, &c.att_sin, &c.att_kt};
    const DevBuf* cpv_bufs[2] = {&c.att_v, &c.att_vh};
    const DevBuf* soft_bufs[1] = {&c.att_scores};
    const DevBuf* cpout_bufs[2] = {&c.att_av, &c.att_out768};
    const DevBuf* out_bufs[3] = {&c.att_out768, w_out, &c.ff_down};
    const DevBuf* resid_bufs[3] = {&c.enc_state, &c.ff_down, w_outb};
    if (!ensure_set(c.ds_norm, c.dsl_norm, norm_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_q, c.dsl, q_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_k, c.dsl, k_bufs, nullptr, 3) ||
        !ensure_set(c.ds_att_v, c.dsl, v_bufs, nullptr, 3) ||
        !ensure_set(c.ds_rope_q, c.dsl_rope, rope_q_bufs, nullptr, 5) ||
        !ensure_set(c.ds_rope_k, c.dsl_rope, rope_k_bufs, nullptr, 5) ||
        !ensure_set(c.ds_cp_v, c.dsl_copy, cpv_bufs, nullptr, 2) ||
        !ensure_set(c.ds_soft, c.dsl_soft, soft_bufs, nullptr, 1) ||
        !ensure_set(c.ds_cp_out, c.dsl_copy, cpout_bufs, nullptr, 2) ||
        !ensure_set(c.ds_att_out, c.dsl, out_bufs, nullptr, 3) ||
        !ensure_set(c.ds_resid, c.dsl_resid, resid_bufs, nullptr, 3)) return false;
    for (int h = 0; h < heads; ++h) {
        const DevBuf* s_bufs[3] = {&c.att_qh, &c.att_kt, &c.att_scores};
        const std::size_t s_off[3] = {static_cast<std::size_t>(h) * M * hd * sizeof(float),
                                      static_cast<std::size_t>(h) * hd * M * sizeof(float),
                                      static_cast<std::size_t>(h) * M * M * sizeof(float)};
        if (!ensure_set(c.ds_scores[h], c.dsl, s_bufs, s_off, 3)) return false;
        const DevBuf* av_bufs[3] = {&c.att_scores, &c.att_vh, &c.att_av};
        const std::size_t av_off[3] = {static_cast<std::size_t>(h) * M * M * sizeof(float),
                                       static_cast<std::size_t>(h) * M * hd * sizeof(float),
                                       static_cast<std::size_t>(h) * M * hd * sizeof(float)};
        if (!ensure_set(c.ds_av[h], c.dsl, av_bufs, av_off, 3)) return false;
    }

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
            const bool wt = (kmode == "wtile");
            const bool v2 = ((kmode == "tiled32v2") || (kmode.empty() && Kdim <= 1024)) && (Kdim % 4 == 0) && (outN % 4 == 0);
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              rb ? c.pipeline : (wt ? c.pipeline_wtile : (v2 ? c.pipeline_tiled32v2 : (t32 ? c.pipeline_tiled32 : c.pipeline_tiled))));
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout, 0, 1, &set, 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(outN),
                                    static_cast<uint32_t>(Kdim), 0};
            vkCmdPushConstants(c.cmd, c.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t tileM = rb ? 64 : (wt ? 128 : 16);
            const uint32_t tileN = rb ? 64 : (wt ? 64 : 16);
            vkCmdDispatch(c.cmd, (outN + tileN - 1) / tileN, (M + tileM - 1) / tileM, 1);
        };
        // norm
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_norm);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_norm, 0, 1, &c.ds_norm, 0, nullptr);
        const uint32_t npc[4] = {static_cast<uint32_t>(H), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_norm, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), npc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(M), 1, 1);
        barrier();
        // QKV projections
        record_gemm(c.ds_att_q, H, H);
        record_gemm(c.ds_att_k, H, H);
        record_gemm(c.ds_att_v, H, H);
        barrier();
        // qk norm + RoPE (Q scaled by 1/sqrt(hd) fused; K written transposed)
        for (int mode = 0; mode <= 1; ++mode) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_rope);
            VkDescriptorSet set = mode == 0 ? c.ds_rope_q : c.ds_rope_k;
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_rope, 0, 1, &set, 0, nullptr);
            const uint32_t rpc[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                     static_cast<uint32_t>(hd), static_cast<uint32_t>(mode)};
            vkCmdPushConstants(c.cmd, c.layout_rope, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), rpc);
            vkCmdDispatch(c.cmd, static_cast<uint32_t>(M * heads), 1, 1);
        }
        // V -> head-major copy
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_copy);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_copy, 0, 1, &c.ds_cp_v, 0, nullptr);
        const uint32_t cpc0[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                  static_cast<uint32_t>(hd), 0};
        vkCmdPushConstants(c.cmd, c.layout_copy, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc0), cpc0);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * heads * hd + 255) / 256, 1, 1);
        barrier();
        // scores per head: Qh [M][hd] x Kt [hd][M] -> S [M][M]
        for (int h = 0; h < heads; ++h) record_gemm(c.ds_scores[h], M, hd);
        barrier();
        // softmax rows (in place on scores)
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_soft);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_soft, 0, 1, &c.ds_soft, 0, nullptr);
        const uint32_t spc[4] = {static_cast<uint32_t>(heads * M), static_cast<uint32_t>(M), 0, 0};
        vkCmdPushConstants(c.cmd, c.layout_soft, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), spc);
        vkCmdDispatch(c.cmd, static_cast<uint32_t>(heads * M), 1, 1);
        barrier();
        // AV per head: S [M][M] x Vh [M][hd] -> AV [M][hd]
        for (int h = 0; h < heads; ++h) record_gemm(c.ds_av[h], hd, M);
        barrier();
        // AV heads -> [M][H] natural layout
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_copy);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_copy, 0, 1, &c.ds_cp_out, 0, nullptr);
        const uint32_t cpc1[4] = {static_cast<uint32_t>(M), static_cast<uint32_t>(heads),
                                  static_cast<uint32_t>(hd), 1};
        vkCmdPushConstants(c.cmd, c.layout_copy, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc1), cpc1);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * heads * hd + 255) / 256, 1, 1);
        barrier();
        // output projection
        record_gemm(c.ds_att_out, H, H);
        barrier();
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_resid);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_resid, 0, 1, &c.ds_resid, 0, nullptr);
        struct ResidPC { uint32_t total; uint32_t cols; float scale; uint32_t pad; };
        const ResidPC rpc{static_cast<uint32_t>(M) * static_cast<uint32_t>(H),
                          static_cast<uint32_t>(H), 1.0f, 0};
        vkCmdPushConstants(c.cmd, c.layout_resid, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(c.cmd, (static_cast<uint32_t>(M) * H + 255) / 256, 1, 1);
        vkEndCommandBuffer(c.cmd);
        vkResetFences(c.dev, 1, &c.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c.cmd;
        ok = vkQueueSubmit(c.queue, 1, &si, c.fence) == VK_SUCCESS &&
             vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }
    return ok;
}


bool vulkan_gemv_multi(const Matrix& x,
                       const std::vector<std::pair<const Tensor*, const Tensor*>>& wb,
                       const std::vector<Matrix*>& outs) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected || !init(c)) return false;
    if (x.rows != 1 || wb.empty() || wb.size() > 3 || wb.size() != outs.size()) return false;
    const Tensor* w0 = wb[0].first;
    if (!w0 || w0->shape.size() != 2) return false;
    const int K = w0->shape[1];
    if (K < 1024 || K % 64 != 0 || x.cols != K) return false;
    const int groups = K / 64;
    const int words_per_row = K / 4;
    int total_rows = 0;
    for (const auto& [w, b] : wb) {
        if (!w || w->shape.size() != 2 || w->shape[1] != K) return false;
        if (b && b->data.size() != static_cast<std::size_t>(w->shape[0])) return false;
        total_rows += w->shape[0];
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        if (outs[i]->rows != 1 || outs[i]->cols != wb[i].first->shape[0])
            *outs[i] = Matrix(1, wb[i].first->shape[0]);
    }
    auto get_gemv_weight = [&](const Tensor& w) -> const GemvWeight* {
        auto it = c.gemv_weights.find(&w);
        if (it == c.gemv_weights.end() || it->second.rows != w.shape[0] || it->second.cols != w.shape[1]) {
            if (it != c.gemv_weights.end()) {
                free_buf(c, it->second.w8);
                free_buf(c, it->second.scales);
            }
            GemvWeight gw;
            gw.rows = w.shape[0]; gw.cols = w.shape[1];
            const int R = gw.rows, G = gw.cols / 64, WPR = gw.cols / 4;
            std::vector<uint32_t> packed(static_cast<std::size_t>(R) * WPR, 0);
            std::vector<float> scales(static_cast<std::size_t>(R) * G, 1.0f);
            for (int r = 0; r < R; ++r) {
                const float* rowp = w.data.data() + static_cast<std::size_t>(r) * gw.cols;
                for (int g = 0; g < G; ++g) {
                    const int begin = g * 64;
                    float maxabs = 0.0f;
                    for (int k = begin; k < begin + 64; ++k) maxabs = std::max(maxabs, std::fabs(rowp[k]));
                    float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
                    if (maxabs > 0.0f) {
                        double best_mse = -1.0;
                        for (const float factor : {1.0f, 0.9f, 0.8f, 0.7f, 0.6f}) {
                            const float trial_scale = scale * factor;
                            const float inverse_trial = 1.0f / trial_scale;
                            double mse = 0.0;
                            for (int k = begin; k < begin + 64; ++k) {
                                const long v = std::clamp(std::lround(rowp[k] * inverse_trial), -127L, 127L);
                                const double err = static_cast<double>(rowp[k]) - static_cast<double>(v) * trial_scale;
                                mse += err * err;
                            }
                            if (best_mse < 0.0 || mse < best_mse) { best_mse = mse; scale = trial_scale; }
                        }
                    }
                    scales[static_cast<std::size_t>(r) * G + g] = scale;
                    const float inverse = 1.0f / scale;
                    for (int kk = 0; kk < 64; kk += 4) {
                        uint32_t word = 0;
                        for (int b = 0; b < 4; ++b) {
                            const long v = std::clamp(std::lround(rowp[begin + kk + b] * inverse), -127L, 127L);
                            word |= static_cast<uint32_t>(static_cast<uint8_t>(v & 0xFF)) << (8 * b);
                        }
                        packed[static_cast<std::size_t>(r) * WPR + (begin + kk) / 4] = word;
                    }
                }
            }
            gw.w8 = make_buf_local(c, packed.size() * sizeof(uint32_t), packed.data());
            gw.scales = make_buf_local(c, scales.size() * sizeof(float), scales.data());
            if (!gw.w8.buf || !gw.scales.buf) {
                free_buf(c, gw.w8); free_buf(c, gw.scales);
                return nullptr;
            }
            c.gemv_weights[&w] = gw;
            it = c.gemv_weights.find(&w);
        }
        return &it->second;
    };
    const GemvWeight* gws[3] = {nullptr, nullptr, nullptr};
    for (std::size_t i = 0; i < wb.size(); ++i) {
        gws[i] = get_gemv_weight(*wb[i].first);
        if (!gws[i]) return false;
    }
    auto ensure_host = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes && !b.local) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    const std::size_t xbytes = x.data.size() * sizeof(float);
    const std::size_t total_bytes = static_cast<std::size_t>(total_rows) * sizeof(float);
    if (!ensure_host(c.actA, xbytes) || !ensure_host(c.actC, total_bytes)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actA.mem, 0, xbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, x.data.data(), xbytes);
        vkUnmapMemory(c.dev, c.actA.mem);
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        const std::size_t bb = static_cast<std::size_t>(wb[i].first->shape[0]) * sizeof(float);
        if (!ensure_host(c.gemv_biases[i], bb)) return false;
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.gemv_biases[i].mem, 0, bb, 0, &mapped) != VK_SUCCESS) return false;
        if (wb[i].second) std::memcpy(mapped, wb[i].second->data.data(), bb);
        else std::memset(mapped, 0, bb);
        vkUnmapMemory(c.dev, c.gemv_bias.mem);
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        if (!c.ds_gemv_seg[i]) {
            VkDescriptorSetLayout one = c.dsl_gemv;
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = c.desc_pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &one;
            if (vkAllocateDescriptorSets(c.dev, &dai, &c.ds_gemv_seg[i]) != VK_SUCCESS) return false;
        }
    }
    {
        std::size_t row_off = 0;
        for (std::size_t i = 0; i < wb.size(); ++i) {
            const DevBuf* bufs[5] = {&gws[i]->w8, &gws[i]->scales, &c.actA, &c.gemv_biases[i], &c.actC};
            const std::size_t offs[5] = {0, 0, 0, 0, row_off * sizeof(float)};
            VkWriteDescriptorSet writes[5]{};
            VkDescriptorBufferInfo infos[5]{};
            for (uint32_t b = 0; b < 5; ++b) {
                infos[b].buffer = bufs[b]->buf;
                infos[b].offset = offs[b];
                infos[b].range = VK_WHOLE_SIZE;
                writes[b] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[b].dstSet = c.ds_gemv_seg[i];
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &infos[b];
            }
            vkUpdateDescriptorSets(c.dev, 5, writes, 0, nullptr);
            row_off += wb[i].first->shape[0];
        }
    }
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
        static const bool warp_gemv = [] {
            const char* e = std::getenv("NANO_VULKAN_GEMV_WARP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        for (std::size_t i = 0; i < wb.size(); ++i) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              warp_gemv ? c.pipe_gemv_warp : c.pipe_gemv);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_gemv, 0, 1, &c.ds_gemv_seg[i], 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(K), static_cast<uint32_t>(groups),
                                    static_cast<uint32_t>(words_per_row), 0};
            vkCmdPushConstants(c.cmd, c.layout_gemv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t rows_i = static_cast<uint32_t>(wb[i].first->shape[0]);
            vkCmdDispatch(c.cmd, warp_gemv ? (rows_i + 3) / 4 : rows_i, 1, 1);
        }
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
        if (vkMapMemory(c.dev, c.actC.mem, 0, total_bytes, 0, &mapped) == VK_SUCCESS) {
            std::size_t row_off = 0;
            for (std::size_t i = 0; i < wb.size(); ++i) {
                const std::size_t rows_i = wb[i].first->shape[0];
                std::memcpy(outs[i]->data.data(),
                            static_cast<const float*>(mapped) + row_off,
                            rows_i * sizeof(float));
                row_off += rows_i;
            }
            vkUnmapMemory(c.dev, c.actC.mem);
        } else {
            ok = false;
        }
    }
    return ok;
}


bool vulkan_gemv_multi_norm(const Matrix& x, const Tensor& norm_w, float eps,
                            const std::vector<std::pair<const Tensor*, const Tensor*>>& wb,
                            const std::vector<Matrix*>& outs) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected || !init(c)) return false;
    if (x.rows != 1 || wb.empty() || wb.size() > 3 || wb.size() != outs.size()) return false;
    static const bool warp_enabled = [] {
        const char* e = std::getenv("NANO_VULKAN_GEMV_WARP");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!warp_enabled) return false;  // folded kernel is warp-per-row only
    const Tensor* w0 = wb[0].first;
    if (!w0 || w0->shape.size() != 2) return false;
    const int K = w0->shape[1];
    if (K < 1024 || K % 64 != 0 || x.cols != K) return false;
    if (norm_w.data.size() != static_cast<std::size_t>(K)) return false;
    const int groups = K / 64;
    const int words_per_row = K / 4;
    int total_rows = 0;
    for (const auto& [w, b] : wb) {
        if (!w || w->shape.size() != 2 || w->shape[1] != K) return false;
        if (b && b->data.size() != static_cast<std::size_t>(w->shape[0])) return false;
        total_rows += w->shape[0];
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        if (outs[i]->rows != 1 || outs[i]->cols != wb[i].first->shape[0])
            *outs[i] = Matrix(1, wb[i].first->shape[0]);
    }
    auto get_folded = [&](const Tensor& w) -> const GemvWeight* {
        auto it = c.gemv_folded_weights.find(&w);
        if (it == c.gemv_folded_weights.end() || it->second.rows != w.shape[0] ||
            it->second.cols != w.shape[1] || it->second.norm_for != &norm_w) {
            if (it != c.gemv_folded_weights.end()) {
                free_buf(c, it->second.w8);
                free_buf(c, it->second.scales);
            }
            GemvWeight gw;
            gw.rows = w.shape[0]; gw.cols = w.shape[1]; gw.norm_for = &norm_w;
            const int R = gw.rows, G = gw.cols / 64, WPR = gw.cols / 4;
            std::vector<uint32_t> packed(static_cast<std::size_t>(R) * WPR, 0);
            std::vector<float> scales(static_cast<std::size_t>(R) * G, 1.0f);
            auto folded = [&](const float* rowp, int k) { return rowp[k] * norm_w.data[k]; };
            for (int r = 0; r < R; ++r) {
                const float* rowp = w.data.data() + static_cast<std::size_t>(r) * gw.cols;
                for (int g = 0; g < G; ++g) {
                    const int begin = g * 64;
                    float maxabs = 0.0f;
                    for (int k = begin; k < begin + 64; ++k) maxabs = std::max(maxabs, std::fabs(folded(rowp, k)));
                    float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
                    if (maxabs > 0.0f) {
                        double best_mse = -1.0;
                        for (const float factor : {1.0f, 0.9f, 0.8f, 0.7f, 0.6f}) {
                            const float trial_scale = scale * factor;
                            const float inverse_trial = 1.0f / trial_scale;
                            double mse = 0.0;
                            for (int k = begin; k < begin + 64; ++k) {
                                const float fv = folded(rowp, k);
                                const long v = std::clamp(std::lround(fv * inverse_trial), -127L, 127L);
                                const double err = static_cast<double>(fv) - static_cast<double>(v) * trial_scale;
                                mse += err * err;
                            }
                            if (best_mse < 0.0 || mse < best_mse) { best_mse = mse; scale = trial_scale; }
                        }
                    }
                    scales[static_cast<std::size_t>(r) * G + g] = scale;
                    const float inverse = 1.0f / scale;
                    for (int kk = 0; kk < 64; kk += 4) {
                        uint32_t word = 0;
                        for (int b = 0; b < 4; ++b) {
                            const long v = std::clamp(std::lround(folded(rowp, begin + kk + b) * inverse), -127L, 127L);
                            word |= static_cast<uint32_t>(static_cast<uint8_t>(v & 0xFF)) << (8 * b);
                        }
                        packed[static_cast<std::size_t>(r) * WPR + (begin + kk) / 4] = word;
                    }
                }
            }
            gw.w8 = make_buf_local(c, packed.size() * sizeof(uint32_t), packed.data());
            gw.scales = make_buf_local(c, scales.size() * sizeof(float), scales.data());
            if (!gw.w8.buf || !gw.scales.buf) {
                free_buf(c, gw.w8); free_buf(c, gw.scales);
                return nullptr;
            }
            c.gemv_folded_weights[&w] = gw;
            it = c.gemv_folded_weights.find(&w);
        }
        return &it->second;
    };
    const GemvWeight* gws[3] = {nullptr, nullptr, nullptr};
    for (std::size_t i = 0; i < wb.size(); ++i) {
        gws[i] = get_folded(*wb[i].first);
        if (!gws[i]) return false;
    }
    auto ensure_host = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes && !b.local) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    const std::size_t xbytes = x.data.size() * sizeof(float);
    const std::size_t total_bytes = static_cast<std::size_t>(total_rows) * sizeof(float);
    if (!ensure_host(c.actA, xbytes) || !ensure_host(c.actC, total_bytes)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actA.mem, 0, xbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, x.data.data(), xbytes);
        vkUnmapMemory(c.dev, c.actA.mem);
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        const std::size_t bb = static_cast<std::size_t>(wb[i].first->shape[0]) * sizeof(float);
        if (!ensure_host(c.gemv_biases[i], bb)) return false;
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.gemv_biases[i].mem, 0, bb, 0, &mapped) != VK_SUCCESS) return false;
        if (wb[i].second) std::memcpy(mapped, wb[i].second->data.data(), bb);
        else std::memset(mapped, 0, bb);
        vkUnmapMemory(c.dev, c.gemv_biases[i].mem);
    }
    for (std::size_t i = 0; i < wb.size(); ++i) {
        if (!c.ds_gemv_seg[i]) {
            VkDescriptorSetLayout one = c.dsl_gemv;
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = c.desc_pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &one;
            if (vkAllocateDescriptorSets(c.dev, &dai, &c.ds_gemv_seg[i]) != VK_SUCCESS) return false;
        }
    }
    {
        std::size_t row_off = 0;
        for (std::size_t i = 0; i < wb.size(); ++i) {
            const DevBuf* bufs[5] = {&gws[i]->w8, &gws[i]->scales, &c.actA, &c.gemv_biases[i], &c.actC};
            const std::size_t offs[5] = {0, 0, 0, 0, row_off * sizeof(float)};
            VkWriteDescriptorSet writes[5]{};
            VkDescriptorBufferInfo infos[5]{};
            for (uint32_t b = 0; b < 5; ++b) {
                infos[b].buffer = bufs[b]->buf;
                infos[b].offset = offs[b];
                infos[b].range = VK_WHOLE_SIZE;
                writes[b] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[b].dstSet = c.ds_gemv_seg[i];
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &infos[b];
            }
            vkUpdateDescriptorSets(c.dev, 5, writes, 0, nullptr);
            row_off += wb[i].first->shape[0];
        }
    }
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
        uint32_t eps_bits = 0;
        std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
        for (std::size_t i = 0; i < wb.size(); ++i) {
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_gemv_fold);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_gemv, 0, 1, &c.ds_gemv_seg[i], 0, nullptr);
            const uint32_t pc[4] = {static_cast<uint32_t>(K), static_cast<uint32_t>(groups),
                                    static_cast<uint32_t>(words_per_row), eps_bits};
            vkCmdPushConstants(c.cmd, c.layout_gemv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            const uint32_t rows_i = static_cast<uint32_t>(wb[i].first->shape[0]);
            vkCmdDispatch(c.cmd, (rows_i + 3) / 4, 1, 1);
        }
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
        if (vkMapMemory(c.dev, c.actC.mem, 0, total_bytes, 0, &mapped) == VK_SUCCESS) {
            std::size_t row_off = 0;
            for (std::size_t i = 0; i < wb.size(); ++i) {
                const std::size_t rows_i = wb[i].first->shape[0];
                std::memcpy(outs[i]->data.data(),
                            static_cast<const float*>(mapped) + row_off,
                            rows_i * sizeof(float));
                row_off += rows_i;
            }
            vkUnmapMemory(c.dev, c.actC.mem);
        } else {
            ok = false;
        }
    }
    return ok;
}


bool vulkan_cross_upload(int layer, const Matrix& keys, const Matrix& values) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (layer < 0 || layer >= 4) return false;
    if (!init(c)) return false;
    auto upload = [&](DevBuf& b, const Matrix& m) {
        const std::size_t bytes = m.data.size() * sizeof(float);
        if (!b.buf || b.bytes < bytes || b.local) {
            free_buf(c, b);
            b = make_buf(c, bytes, nullptr);
            if (!b.buf) return false;
        }
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, m.data.data(), bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    return upload(c.cross_k[layer], keys) && upload(c.cross_v[layer], values);
}

bool vulkan_kv_append(int layer, int pos, const Matrix& k, const Matrix& v) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (layer < 0 || layer >= 4 || pos < 0) return false;
    if (k.rows < 1 || v.rows != k.rows || k.cols != v.cols) return false;
    if (!init(c)) return false;
    const std::size_t need = static_cast<std::size_t>(pos + k.rows) * k.cols * sizeof(float);
    auto ensure = [&](DevBuf& b) {
        if (b.buf && b.bytes >= need && !b.local) return true;
        DevBuf nb = make_buf(c, std::max(need, b.bytes * 2), nullptr);
        if (!nb.buf) return false;
        if (b.buf && b.bytes) {
            void* src = nullptr; void* dst = nullptr;
            if (vkMapMemory(c.dev, b.mem, 0, b.bytes, 0, &src) == VK_SUCCESS &&
                vkMapMemory(c.dev, nb.mem, 0, nb.bytes, 0, &dst) == VK_SUCCESS) {
                std::memcpy(dst, src, b.bytes);
                vkUnmapMemory(c.dev, nb.mem);
                vkUnmapMemory(c.dev, b.mem);
            } else {
                if (src) vkUnmapMemory(c.dev, b.mem);
                free_buf(c, nb);
                return false;
            }
        }
        free_buf(c, b);
        b = nb;
        return true;
    };
    if (!ensure(c.self_k[layer]) || !ensure(c.self_v[layer])) return false;
    const std::size_t bytes = k.data.size() * sizeof(float);
    const std::size_t off = static_cast<std::size_t>(pos) * k.cols * sizeof(float);
    auto copy_in = [&](DevBuf& b, const Matrix& m) {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, b.mem, off, bytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, m.data.data(), bytes);
        vkUnmapMemory(c.dev, b.mem);
        return true;
    };
    if (!copy_in(c.self_k[layer], k) || !copy_in(c.self_v[layer], v)) return false;
    if (pos + k.rows > c.self_cached[layer]) c.self_cached[layer] = pos + k.rows;
    return true;
}

bool vulkan_decode_attention(const Matrix& q, int layer, bool cross, int len,
                             int heads, int kv_heads, int hd, Matrix& out) {
    VkCtx& c = ctx();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (!c.selected) return false;
    if (layer < 0 || layer >= 4 || q.rows != 1 || hd % 4 != 0 || heads > 8 || heads % kv_heads != 0) return false;
    if (!init(c)) return false;
    const int width = heads * hd;
    const int kv_width = kv_heads * hd;
    if (q.cols != width || len <= 0) return false;
    DevBuf& kb = cross ? c.cross_k[layer] : c.self_k[layer];
    DevBuf& vb = cross ? c.cross_v[layer] : c.self_v[layer];
    if (!kb.buf || !vb.buf) return false;
    if (!cross && c.self_cached[layer] < len) return false;
    if (out.rows != 1 || out.cols != width) out = Matrix(1, width);
    auto ensure_host = [&](DevBuf& b, std::size_t bytes) {
        if (b.buf && b.bytes >= bytes && !b.local) return true;
        free_buf(c, b);
        b = make_buf(c, bytes, nullptr);
        return b.buf != nullptr;
    };
    const std::size_t qbytes = q.data.size() * sizeof(float);
    const std::size_t obytes = static_cast<std::size_t>(width) * sizeof(float);
    const std::size_t sbytes = static_cast<std::size_t>(heads) * len * sizeof(float);
    if (!ensure_host(c.actA, qbytes) || !ensure_host(c.actC, obytes) ||
        !ensure_host(c.att_scores, sbytes)) return false;
    {
        void* mapped = nullptr;
        if (vkMapMemory(c.dev, c.actA.mem, 0, qbytes, 0, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, q.data.data(), qbytes);
        vkUnmapMemory(c.dev, c.actA.mem);
    }
    VkDescriptorSet& set = cross ? c.ds_dec_cross : c.ds_dec_self;
    if (!set) {
        VkDescriptorSetLayout one = c.dsl_decatt;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = c.desc_pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &one;
        if (vkAllocateDescriptorSets(c.dev, &dai, &set) != VK_SUCCESS) return false;
    }
    {
        const DevBuf* bufs[5] = {&c.actA, &kb, &vb, &c.att_scores, &c.actC};
        VkWriteDescriptorSet writes[5]{};
        VkDescriptorBufferInfo infos[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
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
        vkUpdateDescriptorSets(c.dev, 5, writes, 0, nullptr);
    }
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
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe_decatt);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.layout_decatt, 0, 1, &set, 0, nullptr);
        const uint32_t pc[4] = {static_cast<uint32_t>(len), static_cast<uint32_t>(kv_width),
                                static_cast<uint32_t>(hd), static_cast<uint32_t>(heads / kv_heads)};
        vkCmdPushConstants(c.cmd, c.layout_decatt, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(c.cmd, 1, 1, 1);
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
        if (vkMapMemory(c.dev, c.actC.mem, 0, obytes, 0, &mapped) == VK_SUCCESS) {
            std::memcpy(out.data.data(), mapped, obytes);
            vkUnmapMemory(c.dev, c.actC.mem);
        } else {
            ok = false;
        }
    }
    return ok;
}

}  // namespace nano
