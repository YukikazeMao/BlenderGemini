/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * Vulkan backend implementation of NVIDIA NGX DLAA (SuperSampling @ Native 1.0x DLAA).
 */

#include "GPU_dlaa.hh"
#include "eevee_optix_bridge.h"

#include "vk_backend.hh"
#include "vk_context.hh"
#include "vk_device.hh"
#include "vk_image_view.hh"
#include "vk_texture.hh"

#include "CLG_log.h"

#include <mutex>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "BLI_time.hh"

#if defined(WITH_DLSS) && defined(_WIN32)
#  include <nvsdk_ngx_helpers_vk.h>
#  if __has_include(<nvsdk_ngx_helpers_dlssd_vk.h>)
#    include <nvsdk_ngx_helpers_dlssd_vk.h>
#    define EEVEE_NGX_RR
#  endif
#  include <nvsdk_ngx_vk.h>
#endif

static CLG_LogRef LOG = {"gpu.vulkan.dlaa"};

namespace blender::gpu {

#if defined(WITH_DLSS) && defined(_WIN32)

static constexpr unsigned long long NGX_BLENDER_APP_ID = 100334311ULL;

struct VKDLAADeviceState {
  std::mutex mutex;
  VkDevice vk_device = VK_NULL_HANDLE;
  bool init_attempted = false;
  bool available = false;
  bool supports_rr = false;
  int last_w = 0, last_h = 0, last_quality = -1;
  bool last_rr = false;
  int optimal_x = 0, optimal_y = 0;
  NVSDK_NGX_Parameter *cap_params = nullptr;
};

static VKDLAADeviceState &dlaa_device_state()
{
  static VKDLAADeviceState state;
  return state;
}

static std::wstring get_executable_dir()
{
  wchar_t path[MAX_PATH] = {};
  DWORD len = GetModuleFileNameW(nullptr, path, MAX_PATH);
  if (len == 0 || len >= MAX_PATH) {
    return L".";
  }
  wchar_t *slash = wcsrchr(path, L'\\');
  if (slash != nullptr) {
    *slash = L'\0';
  }
  return std::wstring(path);
}

static std::wstring get_ngx_appdata_dir()
{
  wchar_t tmp_path[MAX_PATH] = {};
  DWORD len = GetTempPathW(MAX_PATH, tmp_path);
  std::wstring dir = (len > 0 && len < MAX_PATH) ? std::wstring(tmp_path) : L".\\";
  dir += L"blender_ngx";
  CreateDirectoryW(dir.c_str(), nullptr);
  return dir;
}

static bool ensure_ngx_initialized()
{
  VKDLAADeviceState &st = dlaa_device_state();
  std::scoped_lock lock(st.mutex);

  VKDevice &device = VKBackend::get().device;
  if (!device.is_initialized()) {
    return false;
  }

  const VkDevice vk_device = device.vk_handle();
  if (st.init_attempted && st.vk_device == vk_device) {
    return st.available;
  }

  /* If device changed, clean up old NGX session. */
  if (st.vk_device != VK_NULL_HANDLE && st.vk_device != vk_device) {
    if (st.cap_params != nullptr) {
      NVSDK_NGX_VULKAN_DestroyParameters(st.cap_params);
      st.cap_params = nullptr;
    }
    if (st.available) {
      NVSDK_NGX_VULKAN_Shutdown1(st.vk_device);
    }
    st.vk_device = VK_NULL_HANDLE;
    st.available = false;
    st.init_attempted = false;
  }

  st.init_attempted = true;
  st.vk_device = vk_device;
  st.available = false;

  if (device.device_type() != GPU_DEVICE_NVIDIA) {
    return false;
  }

  const VkInstance vk_instance = device.instance_get();
  const VkPhysicalDevice vk_pd = device.physical_device_get();
  PFN_vkGetInstanceProcAddr gipa = volk::vkGetInstanceProcAddr;
  if (gipa == nullptr) {
    return false;
  }
  PFN_vkGetDeviceProcAddr gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      gipa(vk_instance, "vkGetDeviceProcAddr"));
  if (gdpa == nullptr) {
    return false;
  }

  const std::wstring exe_dir = get_executable_dir();
  const wchar_t *search_paths[] = {exe_dir.c_str()};

  NVSDK_NGX_FeatureCommonInfo feature_info = {};
  feature_info.PathListInfo.Path = search_paths;
  feature_info.PathListInfo.Length = 1;
  feature_info.LoggingInfo.MinimumLoggingLevel = std::getenv("BLENDER_HWRT_RR_INSPECT") ?
      NVSDK_NGX_LOGGING_LEVEL_VERBOSE : NVSDK_NGX_LOGGING_LEVEL_OFF;

  const std::wstring app_data_dir = get_ngx_appdata_dir();

  NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init(NGX_BLENDER_APP_ID,
                                               app_data_dir.c_str(),
                                               vk_instance,
                                               vk_pd,
                                               vk_device,
                                               gipa,
                                               gdpa,
                                               &feature_info);
  if (NVSDK_NGX_FAILED(res)) {
    CLOG_WARN(&LOG, "NVSDK_NGX_VULKAN_Init failed: 0x%08x", uint32_t(res));
    return false;
  }

  res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&st.cap_params);
  if (NVSDK_NGX_FAILED(res) || st.cap_params == nullptr) {
    CLOG_WARN(&LOG, "NVSDK_NGX_VULKAN_GetCapabilityParameters failed: 0x%08x", uint32_t(res));
    NVSDK_NGX_VULKAN_Shutdown1(vk_device);
    return false;
  }

  int ss_avail = 0;
  st.cap_params->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &ss_avail);
  if (ss_avail == 0) {
    CLOG_WARN(&LOG, "NVIDIA NGX DLAA / SuperSampling not available (check nvngx_dlss.dll).");
    NVSDK_NGX_VULKAN_DestroyParameters(st.cap_params);
    st.cap_params = nullptr;
    NVSDK_NGX_VULKAN_Shutdown1(vk_device);
    return false;
  }

#ifdef EEVEE_NGX_RR
  int rr_avail = 0;
  st.cap_params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rr_avail);
  st.supports_rr = rr_avail != 0;
#endif
  st.last_quality = -1;
  st.available = true;
  CLOG_INFO(&LOG, "NVIDIA NGX Vulkan DLAA initialized successfully.");
  return true;
}

static NVSDK_NGX_PerfQuality_Value ngx_quality(const int mode)
{
  switch (mode) {
    case 1: return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    case 2: return NVSDK_NGX_PerfQuality_Value_Balanced;
    case 3: return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    default: return NVSDK_NGX_PerfQuality_Value_DLAA;
  }
}

bool vk_dlss_input_size(bool rr, int quality, int w, int h, int &x, int &y)
{
  if (quality < 0 || quality > 3 || w <= 0 || h <= 0 || !ensure_ngx_initialized()) {
    return false;
  }
  auto &st = dlaa_device_state();
  std::scoped_lock lock(st.mutex);
  auto *p = st.cap_params;
  if (!p || (rr && !st.supports_rr)) {
    return false;
  }
  if (quality == 0) {
    x = w;
    y = h;
    return true;
  }
  /* Vulkan exposes the optimal-settings callbacks via capability parameters. */
  if (st.last_w != w || st.last_h != h || st.last_quality != quality || st.last_rr != rr) {
    const char *key = NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback;
#ifdef EEVEE_NGX_RR
    if (rr) {
      key = NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback;
    }
#endif
    void *callback = nullptr;
    p->Get(key, &callback);
    if (!callback) {
      return false;
    }
    p->Set(NVSDK_NGX_Parameter_Width, unsigned(w));
    p->Set(NVSDK_NGX_Parameter_Height, unsigned(h));
    p->Set(NVSDK_NGX_Parameter_PerfQualityValue, int(ngx_quality(quality)));
    p->Set(NVSDK_NGX_Parameter_RTXValue, 0);
    auto query = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback);
    unsigned int iw = 0, ih = 0;
    if (NVSDK_NGX_FAILED(query(p))) {
      return false;
    }
    p->Get(NVSDK_NGX_Parameter_OutWidth, &iw);
    p->Get(NVSDK_NGX_Parameter_OutHeight, &ih);
    if (!iw || !ih || iw > unsigned(w) || ih > unsigned(h)) {
      return false;
    }
    st.last_w = w;
    st.last_h = h;
    st.last_quality = quality;
    st.last_rr = rr;
    st.optimal_x = int(iw);
    st.optimal_y = int(ih);
  }
  x = st.optimal_x;
  y = st.optimal_y;
  return true;
}

/* The denoiser is optional and process resident. The view owns the CUDA/OptiX session. */
struct OptixBridge {
  using Run = int (*)(void **, const EeveeOptixFrame *);
  using Enqueue = int (*)(void **, const EeveeOptixFrame *, const EeveeOptixQueue *);
  Enqueue enqueue = nullptr;
  using Profile = int (*)(void **, const EeveeOptixFrame *, const EeveeOptixQueue *, uint64_t);
  Profile profile = nullptr;
  using Release = void (*)(void *);
  Run run = nullptr;
  Release release = nullptr;

  OptixBridge()
  {
    wchar_t path[32768];
    const DWORD size = GetModuleFileNameW(nullptr, path, 32768);
    if (!size || size >= 32768) {
      return;
    }
    std::wstring file(path, size);
    file.resize(file.find_last_of(L"\\/") + 1);
    file += L"eevee_optix.dll";
    HMODULE dll = LoadLibraryExW(file.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dll) {
      run = reinterpret_cast<Run>(GetProcAddress(dll, "eevee_optix_v1"));
      enqueue = reinterpret_cast<Enqueue>(GetProcAddress(dll, "eevee_optix_v2"));
      profile = reinterpret_cast<Profile>(GetProcAddress(dll, "eevee_optix_v3"));
      release = reinterpret_cast<Release>(GetProcAddress(dll, "eevee_optix_free_v1"));
    }
  }
};
static const OptixBridge &optix_bridge()
{
  static const OptixBridge bridge;
  return bridge;
}

/* F12 can recreate Film at every frame. Reuse just one spatial workspace per device.
 * This lock belongs to the workspace. The queue is shared with the rest
 * of Blender and must stay available through CUDA and fence waits. */
static void *optix_spatial_workspace = nullptr;
static std::mutex optix_spatial_mutex;

static int submit_optix(void *context, const void *info, void *fence)
{
  auto &order = *static_cast<VKRenderGraphWait *>(context);
  order.wait();
  VKDevice &device = VKBackend::get().device;
  std::scoped_lock lock(*device.queue_mutex_get());
  if (!info) {
    return int(device.functions.vkQueueWaitIdle(device.queue_get()));
  }
  return int(device.functions.vkQueueSubmit(device.queue_get(), 1,
                                            static_cast<const VkSubmitInfo *>(info),
                                            static_cast<VkFence>(fence)));
}

static bool optix_denoise(void **state, const GPUDLAAParams &p)
{
  VKContext *ctx = VKContext::get();
  VKDevice &device = VKBackend::get().device;
  const auto &bridge = optix_bridge();
  if (!ctx || !bridge.run || !bridge.release || !p.diffuse || !p.specular || !p.normal_roughness ||
      p.width != p.output_width || p.height != p.output_height ||
      device.device_type() != GPU_DEVICE_NVIDIA) {
    return false;
  }
  EeveeOptixFrame frame{};
  frame.abi = sizeof(frame);
  frame.width = p.width;
  frame.height = p.height;
  frame.device = device.vk_handle();
  frame.physical = device.physical_device_get();
  frame.queue = device.queue_get();
  frame.family = device.queue_family_get();
  frame.temporal = p.interactive;
  frame.reset = p.reset;
  frame.jitter_x = p.jitter_x;
  frame.jitter_y = p.jitter_y;

  ctx->rendering_end();
  auto transition = [&](Texture *tex, bool writing) {
    render_graph::VKSynchronizationNode::CreateInfo sync{};
    sync.vk_image = unwrap(tex)->vk_image_handle();
    sync.vk_image_layout = writing ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL :
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    sync.vk_image_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    sync.vk_access_flags = writing ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT;
    ctx->render_graph().add_node(sync);
    return sync.vk_image;
  };
  int index = 0;
  for (Texture *tex : {p.color_tx, p.normal_roughness, p.diffuse, p.specular, p.motion_tx, p.depth_tx}) {
    frame.images[index++] = transition(tex, false);
  }
  frame.output = transition(p.output_tx, true);
  std::unique_lock<std::mutex> workspace(optix_spatial_mutex, std::defer_lock);
  if (!p.interactive) {
    workspace.lock();
  }
  if (bridge.enqueue) {
    VKRenderGraphWait producer;
    ctx->flush_for_external_work(producer);
    const EeveeOptixQueue submit{sizeof(EeveeOptixQueue), &producer, submit_optix};
    if (p.sample_ticket && bridge.profile) {
      return bridge.profile(p.interactive ? state : &optix_spatial_workspace,
                            &frame, &submit, p.sample_ticket) == 1;
    }
    return bridge.enqueue(p.interactive ? state : &optix_spatial_workspace, &frame, &submit) == 1;
  }
  ctx->flush_render_graph(RenderGraphFlushFlags::SUBMIT |
                          RenderGraphFlushFlags::WAIT_FOR_SUBMISSION |
                          RenderGraphFlushFlags::RENEW_RENDER_GRAPH);
  std::scoped_lock lock(*device.queue_mutex_get());
  return bridge.run(p.interactive ? state : &optix_spatial_workspace, &frame) == 1;
}


struct VKDLAASession {
  void *optix_session = nullptr;
  VkDevice vk_device = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  struct Slot {
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool pending = false;
    VkQueryPool timing = VK_NULL_HANDLE;
    uint64_t ticket = 0, mask = 0;
    bool measured = false;
  };
  static constexpr int slot_count = 3;
  Slot slots[slot_count]{};
  int cursor = 0;
  Slot &slot() { return slots[cursor]; }
  int output_width = 0, output_height = 0, quality = 0;

  NVSDK_NGX_Handle *ngx_handle = nullptr;
  NVSDK_NGX_Parameter *ngx_params = nullptr;
  int width = 0;
  int height = 0;

  bool rr = false;

  /* The resolve runs on the same queue. Only host-side reuse or destruction of
   * this session needs to wait for the previous evaluation. */
  void start_timing(VKDevice &device, uint64_t ticket)
  {
    Slot &s = slot();
    if (!ticket) {
      return;
    }
    if (!s.timing) {
      uint32_t count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device_get(), &count, nullptr);
      std::vector<VkQueueFamilyProperties> families(count);
      vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device_get(), &count, families.data());
      const uint32_t id = device.queue_family_get();
      const uint32_t valid = id < count ? families[id].timestampValidBits : 0;
      VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      ci.queryCount = 2;
      VkQueryPool pool = VK_NULL_HANDLE;
      if (!valid || device.functions.vkCreateQueryPool(vk_device, &ci, nullptr, &pool) != VK_SUCCESS) {
        std::fprintf(stderr, "RTNGX ticket=%llu unavailable=1\n", (unsigned long long)ticket);
        return;
      }
      s.mask = UINT64_MAX >> (64 - valid);
      s.timing = pool;
    }
    s.ticket = ticket;
    s.measured = true;
    device.functions.vkCmdResetQueryPool(s.cmd_buf, s.timing, 0, 2);
    device.functions.vkCmdWriteTimestamp(s.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, s.timing, 0);
  }

  bool wait_pending(VKDevice &device)
  {
    if (!slot().pending) {
      return true;
    }
    const VkResult result = device.functions.vkWaitForFences(
        vk_device, 1, &slot().fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
      CLOG_ERROR(&LOG, "DLAA fence wait failed (%d)", int(result));
      return false;
    }
    if (slot().measured) {
      Slot &s = slot();
      uint64_t ticks[2];
      const VkResult status = device.functions.vkGetQueryPoolResults(
          vk_device, s.timing, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
      const double ns = device.physical_device_properties_get().limits.timestampPeriod;
      const double us = status == VK_SUCCESS ? double((ticks[1] - ticks[0]) & s.mask) * ns * 0.001 : -1.0;
      std::fprintf(stderr, "RTNGX ticket=%llu rr=%d size=%dx%d target=%dx%d evaluate_us=%.3f\n",
                   (unsigned long long)s.ticket, int(rr), width, height, output_width, output_height, us);
      s.measured = false;
    }
    slot().pending = false;
    return true;
  }

  bool drain(VKDevice &device)
  {
    const int first = cursor;
    bool ok = true;
    for (int i = 0; i < slot_count; i++) {
      cursor = i;
      ok &= wait_pending(device);
    }
    cursor = first;
    return ok;
  }

  bool ensure_cmd_resources(VKDevice &device)
  {
    const VkDevice dev = device.vk_handle();
    if (cmd_pool != VK_NULL_HANDLE && vk_device == dev) {
      return wait_pending(device);
    }
    release_all();
    vk_device = dev;

    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = device.queue_family_get();
    if (device.functions.vkCreateCommandPool(dev, &pool_info, nullptr, &cmd_pool) != VK_SUCCESS) {
      return false;
    }

    VkCommandBufferAllocateInfo alloc_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc_info.commandPool = cmd_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (Slot &entry : slots) {
      if (device.functions.vkAllocateCommandBuffers(dev, &alloc_info, &entry.cmd_buf) != VK_SUCCESS ||
          device.functions.vkCreateFence(dev, &fence_info, nullptr, &entry.fence) != VK_SUCCESS)
      {
        release_all();
        return false;
      }
    }
    return true;
  }

  void release_feature()
  {
    if (ngx_handle != nullptr) {
      NVSDK_NGX_VULKAN_ReleaseFeature(ngx_handle);
      ngx_handle = nullptr;
    }
    if (ngx_params != nullptr) {
      NVSDK_NGX_VULKAN_DestroyParameters(ngx_params);
      ngx_params = nullptr;
    }
    width = 0;
    height = 0;
  }

  void release_all()
  {
    if (vk_device != VK_NULL_HANDLE) {
      VKDevice &device = VKBackend::get().device;
      if (device.is_initialized() && device.vk_handle() == vk_device) {
        if (!drain(device)) {
          device.wait_queue_idle();
        }
        release_feature();
        for (Slot &entry : slots) {
          if (entry.timing != VK_NULL_HANDLE) {
            device.functions.vkDestroyQueryPool(vk_device, entry.timing, nullptr);
          }
          if (entry.fence != VK_NULL_HANDLE) {
            device.functions.vkDestroyFence(vk_device, entry.fence, nullptr);
          }
        }
        if (cmd_pool != VK_NULL_HANDLE) {
          device.functions.vkDestroyCommandPool(vk_device, cmd_pool, nullptr);
        }
      }
    }
    for (Slot &entry : slots) {
      entry = {};
    }
    cursor = 0;
    ngx_handle = nullptr;
    ngx_params = nullptr;
    cmd_pool = VK_NULL_HANDLE;
    vk_device = VK_NULL_HANDLE;
  }

  ~VKDLAASession()
  {
    if (optix_session) {
      optix_bridge().release(optix_session);
    }
    release_all();
  }
};

static NVSDK_NGX_Resource_VK make_ngx_image_resource(VKTexture *vk_tex,
                                                     const int width,
                                                     const int height,
                                                     const bool read_write)
{
  const VKImageView &view = vk_tex->image_view_get(VKImageViewArrayed::DONT_CARE,
                                                   VKImageViewFlags::NO_SWIZZLING);
  VkImageSubresourceRange range = {};
  range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  range.baseMipLevel = 0;
  range.levelCount = 1;
  range.baseArrayLayer = 0;
  range.layerCount = 1;

  return NVSDK_NGX_Create_ImageView_Resource_VK(view.vk_handle(),
                                                vk_tex->vk_image_handle(),
                                                range,
                                                /* The cached accessor can be VK_FORMAT_UNDEFINED.
                                                 * Use the format passed to vkCreateImageView. */
                                                view.info.vk_format,
                                                uint32_t(width),
                                                uint32_t(height),
                                                read_write);
}

bool vk_dlaa_is_supported()
{
  return ensure_ngx_initialized();
}

void *vk_dlaa_create(bool optix)
{
  if (!optix && !ensure_ngx_initialized()) {
    return nullptr;
  }
  return new VKDLAASession();
}

void vk_dlaa_destroy(void *handle)
{
  VKDLAASession *session = static_cast<VKDLAASession *>(handle);
  delete session;
}

bool vk_dlaa_evaluate(void *handle, const GPUDLAAParams &params)
{
  if (handle == nullptr || params.color_tx == nullptr || params.depth_tx == nullptr ||
      params.motion_tx == nullptr || params.output_tx == nullptr || params.width <= 0 ||
      params.height <= 0 || params.quality < 0 || params.quality > 3 ||
      (params.output_width && params.output_width < params.width) ||
      (params.output_height && params.output_height < params.height))
  {
    return false;
  }

  if (params.optix) {
    return optix_denoise(&static_cast<VKDLAASession *>(handle)->optix_session, params);
  }
  if (!ensure_ngx_initialized()) {
    return false;
  }

  VKContext *vk_ctx = VKContext::get();
  if (vk_ctx == nullptr) {
    return false;
  }
  VKDevice &device = VKBackend::get().device;
  VKDLAASession *session = static_cast<VKDLAASession *>(handle);

  const bool rr = params.normal_roughness != nullptr;
  if (rr && (!params.diffuse || !params.specular || !params.hit)) {
    return false;
  }
  const int out_w = params.output_width > 0 ? params.output_width : params.width;
  const int out_h = params.output_height > 0 ? params.output_height : params.height;
  if (!session->ensure_cmd_resources(device)) {
    return false;
  }

  VKTexture *color_vk = unwrap(params.color_tx);
  VKTexture *depth_vk = unwrap(params.depth_tx);
  VKTexture *motion_vk = unwrap(params.motion_tx);
  VKTexture *output_vk = unwrap(params.output_tx);

  /* Order Blender's input writes and transitions all 4 textures to the
   * exact Vulkan image layouts expected by NGX DLSS/DLAA, keeping VKResourceStateTracker in sync. */
  vk_ctx->rendering_end();
  {
    render_graph::VKRenderGraph &rg = vk_ctx->render_graph();
    auto add_sync = [&](VKTexture *tex, VkImageLayout layout, VkAccessFlags access) {
      render_graph::VKSynchronizationNode::CreateInfo sync = {};
      sync.vk_image = tex->vk_image_handle();
      sync.vk_image_layout = layout;
      sync.vk_image_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      sync.vk_access_flags = access;
      rg.add_node(sync);
    };
    add_sync(color_vk, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
    add_sync(depth_vk, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
    add_sync(motion_vk, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
    if (rr) {
      for (Texture *guide : {params.normal_roughness, params.diffuse, params.specular, params.hit}) {
        add_sync(unwrap(guide), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT);
      }
    }
    add_sync(output_vk,
             VK_IMAGE_LAYOUT_GENERAL,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  }
  /* The resource barriers and NGX use the same queue. Record independent
   * commands while the producer graph is built. Join before either submit. */
  VKRenderGraphWait producer;
  static const bool batch = [] {
    const char *v = std::getenv("BLENDER_HWRT_NGX_BATCH");
    return !v || v[0] != '0';
  }();
  producer.accept_external = rr && batch;
  vk_ctx->flush_for_external_work(producer);

  const VkDevice vk_dev = device.vk_handle();
  if (device.functions.vkResetCommandBuffer(session->slot().cmd_buf, 0) != VK_SUCCESS ||
      device.functions.vkResetFences(vk_dev, 1, &session->slot().fence) != VK_SUCCESS)
  {
    CLOG_ERROR(&LOG, "Failed to reset DLAA command buffer or fence");
    session->release_all();
    return false;
  }

  VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (device.functions.vkBeginCommandBuffer(session->slot().cmd_buf, &begin_info) != VK_SUCCESS) {
    session->release_all();
    return false;
  }

  /* Create or recreate NGX DLAA feature whenever resolution changes. */
  const bool recreate = session->ngx_handle == nullptr || session->width != params.width ||
                        session->height != params.height || session->rr != rr ||
                        session->output_width != out_w || session->output_height != out_h ||
                        session->quality != params.quality;
  if (recreate) {
    if (!session->drain(device)) {
      session->release_all();
      return false;
    }
    session->release_feature();
    NVSDK_NGX_Result pr = rr ? NVSDK_NGX_VULKAN_GetCapabilityParameters(&session->ngx_params) :
                                NVSDK_NGX_VULKAN_AllocateParameters(&session->ngx_params);
    if (NVSDK_NGX_FAILED(pr) || session->ngx_params == nullptr) {
      session->release_all();
      return false;
    }

    NVSDK_NGX_DLSS_Create_Params dlss_create = {};
    dlss_create.Feature.InWidth = uint32_t(params.width);
    dlss_create.Feature.InHeight = uint32_t(params.height);
    dlss_create.Feature.InTargetWidth = uint32_t(out_w);
    dlss_create.Feature.InTargetHeight = uint32_t(out_h);
    dlss_create.Feature.InPerfQualityValue = ngx_quality(params.quality);
    dlss_create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                       NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                       NVSDK_NGX_DLSS_Feature_Flags_DepthInverted |
                                       NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;

    session->rr = rr;
    NVSDK_NGX_Result cr;
#ifdef EEVEE_NGX_RR
    if (rr) {
      NVSDK_NGX_DLSSD_Create_Params d{};
      d.InWidth = uint32_t(params.width);
      d.InTargetWidth = uint32_t(out_w);
      d.InHeight = uint32_t(params.height);
      d.InTargetHeight = uint32_t(out_h);
      d.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                               NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
      const char *hint = std::getenv("BLENDER_HWRT_RR_MODEL");
      if (hint) {
        const char *keys[] = {NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
                              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
                              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
                              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance};
        session->ngx_params->Set(keys[params.quality], unsigned(std::atoi(hint)));
      }
      d.InPerfQualityValue = ngx_quality(params.quality);
      d.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
      d.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
      d.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
      cr = NGX_VULKAN_CREATE_DLSSD_EXT1(
          vk_dev, session->slot().cmd_buf, 1, 1, &session->ngx_handle, session->ngx_params, &d);
    }
    else
#endif
    {
      cr = NGX_VULKAN_CREATE_DLSS_EXT1(
          vk_dev, session->slot().cmd_buf, 1, 1, &session->ngx_handle, session->ngx_params, &dlss_create);
    }
    if (NVSDK_NGX_FAILED(cr) || session->ngx_handle == nullptr) {
      CLOG_WARN(&LOG,
                "NGX feature creation failed (%dx%d): 0x%08x",
                params.width,
                params.height,
                uint32_t(cr));
      session->release_all();
      return false;
    }
    if (rr) {
      /* Complete one-time model uploads before recording inference. Subsequent
       * evaluations remain ordered on the same Vulkan queue without an idle. */
      if (device.functions.vkEndCommandBuffer(session->slot().cmd_buf) != VK_SUCCESS) {
        session->release_all();
        return false;
      }
      producer.wait();
      VkSubmitInfo init{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      init.commandBufferCount = 1;
      init.pCommandBuffers = &session->slot().cmd_buf;
      {
        std::scoped_lock lock(*device.queue_mutex_get());
        session->slot().pending = device.functions.vkQueueSubmit(
            device.queue_get(), 1, &init, session->slot().fence) == VK_SUCCESS;
      }
      if (!session->slot().pending || !session->wait_pending(device) ||
          device.functions.vkResetFences(vk_dev, 1, &session->slot().fence) != VK_SUCCESS ||
          device.functions.vkResetCommandBuffer(session->slot().cmd_buf, 0) != VK_SUCCESS ||
          device.functions.vkBeginCommandBuffer(session->slot().cmd_buf, &begin_info) != VK_SUCCESS)
      {
        session->release_all();
        return false;
      }
    }
    session->width = params.width;
    session->height = params.height;
    session->output_width = out_w;
    session->output_height = out_h;
    session->quality = params.quality;
  }

  NVSDK_NGX_Resource_VK color_res = make_ngx_image_resource(
      color_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK depth_res = make_ngx_image_resource(
      depth_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK motion_res = make_ngx_image_resource(
      motion_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK output_res = make_ngx_image_resource(
      output_vk, out_w, out_h, true);

  NVSDK_NGX_VK_DLSS_Eval_Params eval_params = {};
  eval_params.Feature.pInColor = &color_res;
  eval_params.Feature.pInOutput = &output_res;
  eval_params.pInDepth = &depth_res;
  eval_params.pInMotionVectors = &motion_res;
  eval_params.InJitterOffsetX = params.jitter_x;
  eval_params.InJitterOffsetY = params.jitter_y;
  eval_params.InRenderSubrectDimensions = {uint32_t(params.width), uint32_t(params.height)};
  eval_params.InReset = (recreate || params.reset) ? 1 : 0;
  eval_params.InMVScaleX = 1.0f;
  eval_params.InMVScaleY = 1.0f;
  eval_params.InPreExposure = 1.0f;

  session->start_timing(device, params.sample_ticket);
  NVSDK_NGX_Result eval_res;
#ifdef EEVEE_NGX_RR
  if (rr) {
    auto resource = [&](Texture *t) {
      return make_ngx_image_resource(unwrap(t), params.width, params.height, false);
    };
    auto dif = resource(params.diffuse);
    auto spec = resource(params.specular);
    auto normal = resource(params.normal_roughness);
    auto hit = resource(params.hit);
    NVSDK_NGX_VK_DLSSD_Eval_Params d{};
    d.pInColor = &color_res;
    d.pInOutput = &output_res;
    d.pInDepth = &depth_res;
    d.pInMotionVectors = &motion_res;
    d.pInDiffuseAlbedo = &dif;
    d.pInSpecularAlbedo = &spec;
    d.pInNormals = &normal;
    d.pInRoughness = &normal;
    d.pInSpecularHitDistance = &hit;
    d.pInWorldToViewMatrix = const_cast<float *>(params.world_to_view);
    d.pInViewToClipMatrix = const_cast<float *>(params.view_to_clip);
    d.InJitterOffsetX = params.jitter_x;
    d.InJitterOffsetY = params.jitter_y;
    d.InRenderSubrectDimensions = eval_params.InRenderSubrectDimensions;
    d.InReset = eval_params.InReset;
    d.InMVScaleX = d.InMVScaleY = 1.0f;
    d.InPreExposure = d.InExposureScale = 1.0f;
    eval_res = NGX_VULKAN_EVALUATE_DLSSD_EXT(
        session->slot().cmd_buf, session->ngx_handle, session->ngx_params, &d);
  }
  else
#endif
  {
    eval_res = NGX_VULKAN_EVALUATE_DLSS_EXT(
        session->slot().cmd_buf, session->ngx_handle, session->ngx_params, &eval_params);
  }
  if (NVSDK_NGX_FAILED(eval_res)) {
    CLOG_WARN(&LOG, "NGX feature evaluation failed: 0x%08x", uint32_t(eval_res));
    session->release_all();
    return false;
  }

  if (session->slot().measured) {
    device.functions.vkCmdWriteTimestamp(session->slot().cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         session->slot().timing, 1);
  }
  /* NGX accesses private history outside the render graph. Order it before resolve
   * and before later inference without a host wait between consecutive frames. */
  VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  device.functions.vkCmdPipelineBarrier(session->slot().cmd_buf,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        0, 1, &memory, 0, nullptr, 0, nullptr);
  if (device.functions.vkEndCommandBuffer(session->slot().cmd_buf) != VK_SUCCESS) {
    session->release_all();
    return false;
  }

  const double wait = params.sample_ticket ? BLI_time_now_seconds() : 0.0;
  const bool merged = producer.offer(session->slot().cmd_buf, session->slot().fence);
  producer.wait();
  VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &session->slot().cmd_buf;

  VkResult result = producer.external_result;
  if (!merged) {
    std::scoped_lock lock_queue(*device.queue_mutex_get());
    result = device.functions.vkQueueSubmit(device.queue_get(), 1, &submit_info, session->slot().fence);
  }
  if (params.sample_ticket) {
    std::fprintf(stderr, "RTNGXSubmit ticket=%llu rr=%d merged=%d init=%d reset=%d join_us=%.3f result=%d\n",
                 (unsigned long long)params.sample_ticket, int(rr), int(merged), int(recreate),
                 int(params.reset), (BLI_time_now_seconds() - wait) * 1.0e6, int(result));
  }
  if (result != VK_SUCCESS) {
    CLOG_ERROR(&LOG, "DLAA queue submission failed (%d)", int(result));
    session->release_all();
    return false;
  }
  CLOG_DEBUG(&LOG, "DLAA submitted %dx%d reset=%d", params.width, params.height, int(eval_params.InReset));
  session->slot().pending = true;
  session->cursor = (session->cursor + 1) % VKDLAASession::slot_count;
  return true;
}

void vk_dlaa_device_shutdown()
{
  {
    std::scoped_lock lock(optix_spatial_mutex);
    if (optix_spatial_workspace) {
      optix_bridge().release(optix_spatial_workspace);
      optix_spatial_workspace = nullptr;
    }
  }
  VKDLAADeviceState &st = dlaa_device_state();
  std::scoped_lock lock(st.mutex);
  st.supports_rr = false;
  st.last_quality = -1;
  if (st.cap_params != nullptr) {
    NVSDK_NGX_VULKAN_DestroyParameters(st.cap_params);
    st.cap_params = nullptr;
  }
  if (st.available && st.vk_device != VK_NULL_HANDLE) {
    NVSDK_NGX_VULKAN_Shutdown1(st.vk_device);
  }
  st.vk_device = VK_NULL_HANDLE;
  st.available = false;
  st.init_attempted = false;
}

#else

bool vk_dlss_input_size(bool, int, int, int, int &, int &)
{
  return false;
}

bool vk_dlaa_is_supported()
{
  return false;
}

void *vk_dlaa_create(bool /*optix*/)
{
  return nullptr;
}

void vk_dlaa_destroy(void * /*handle*/) {}

bool vk_dlaa_evaluate(void * /*handle*/, const GPUDLAAParams & /*params*/)
{
  return false;
}

void vk_dlaa_device_shutdown() {}

#endif

}  // namespace blender::gpu
