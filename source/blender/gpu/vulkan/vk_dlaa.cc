/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * Vulkan backend implementation of NVIDIA NGX DLAA (SuperSampling @ Native 1.0x DLAA).
 */

#include "GPU_dlaa.hh"

#include "vk_backend.hh"
#include "vk_context.hh"
#include "vk_device.hh"
#include "vk_image_view.hh"
#include "vk_texture.hh"

#include "CLG_log.h"

#include <mutex>
#include <string>

#if defined(WITH_DLSS) && defined(_WIN32)
#  include <nvsdk_ngx_helpers_vk.h>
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
  feature_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;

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

  st.available = true;
  CLOG_INFO(&LOG, "NVIDIA NGX Vulkan DLAA initialized successfully.");
  return true;
}

struct VKDLAASession {
  VkDevice vk_device = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;

  NVSDK_NGX_Handle *ngx_handle = nullptr;
  NVSDK_NGX_Parameter *ngx_params = nullptr;
  int width = 0;
  int height = 0;

  bool pending = false;

  /* The resolve runs on the same queue. Only host-side reuse or destruction of
   * this session needs to wait for the previous evaluation. */
  bool wait_pending(VKDevice &device)
  {
    if (!pending) {
      return true;
    }
    const VkResult result = device.functions.vkWaitForFences(
        vk_device, 1, &fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
      CLOG_ERROR(&LOG, "DLAA fence wait failed (%d)", int(result));
      return false;
    }
    pending = false;
    return true;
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
    if (device.functions.vkAllocateCommandBuffers(dev, &alloc_info, &cmd_buf) != VK_SUCCESS) {
      release_all();
      return false;
    }

    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (device.functions.vkCreateFence(dev, &fence_info, nullptr, &fence) != VK_SUCCESS) {
      release_all();
      return false;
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
        if (!wait_pending(device)) {
          device.wait_queue_idle();
        }
        release_feature();
        if (fence != VK_NULL_HANDLE) {
          device.functions.vkDestroyFence(vk_device, fence, nullptr);
        }
        if (cmd_pool != VK_NULL_HANDLE) {
          device.functions.vkDestroyCommandPool(vk_device, cmd_pool, nullptr);
        }
      }
    }
    pending = false;
    ngx_handle = nullptr;
    ngx_params = nullptr;
    fence = VK_NULL_HANDLE;
    cmd_buf = VK_NULL_HANDLE;
    cmd_pool = VK_NULL_HANDLE;
    vk_device = VK_NULL_HANDLE;
  }

  ~VKDLAASession()
  {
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
                                                view.vk_format(),
                                                uint32_t(width),
                                                uint32_t(height),
                                                read_write);
}

bool vk_dlaa_is_supported()
{
  return ensure_ngx_initialized();
}

void *vk_dlaa_create()
{
  if (!ensure_ngx_initialized()) {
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
      params.height <= 0)
  {
    return false;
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
    add_sync(output_vk,
             VK_IMAGE_LAYOUT_GENERAL,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  }
  /* Wait for submission, not GPU completion. The resource barriers above and the
   * following resolve belong to the same queue as the external NGX commands. */
  vk_ctx->flush_render_graph(RenderGraphFlushFlags::SUBMIT |
                             RenderGraphFlushFlags::WAIT_FOR_SUBMISSION |
                             RenderGraphFlushFlags::RENEW_RENDER_GRAPH);

  const VkDevice vk_dev = device.vk_handle();
  if (device.functions.vkResetCommandBuffer(session->cmd_buf, 0) != VK_SUCCESS ||
      device.functions.vkResetFences(vk_dev, 1, &session->fence) != VK_SUCCESS)
  {
    CLOG_ERROR(&LOG, "Failed to reset DLAA command buffer or fence");
    session->release_all();
    return false;
  }

  VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (device.functions.vkBeginCommandBuffer(session->cmd_buf, &begin_info) != VK_SUCCESS) {
    session->release_all();
    return false;
  }

  /* Create or recreate NGX DLAA feature whenever resolution changes. */
  const bool recreate = session->ngx_handle == nullptr || session->width != params.width ||
                        session->height != params.height;
  if (recreate) {
    session->release_feature();
    NVSDK_NGX_Result pr = NVSDK_NGX_VULKAN_AllocateParameters(&session->ngx_params);
    if (NVSDK_NGX_FAILED(pr) || session->ngx_params == nullptr) {
      session->release_all();
      return false;
    }

    NVSDK_NGX_DLSS_Create_Params dlss_create = {};
    dlss_create.Feature.InWidth = uint32_t(params.width);
    dlss_create.Feature.InHeight = uint32_t(params.height);
    dlss_create.Feature.InTargetWidth = uint32_t(params.width);
    dlss_create.Feature.InTargetHeight = uint32_t(params.height);
    dlss_create.Feature.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
    dlss_create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                                       NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                                       NVSDK_NGX_DLSS_Feature_Flags_DepthInverted |
                                       NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;

    NVSDK_NGX_Result cr = NGX_VULKAN_CREATE_DLSS_EXT1(
        vk_dev, session->cmd_buf, 1, 1, &session->ngx_handle, session->ngx_params, &dlss_create);
    if (NVSDK_NGX_FAILED(cr) || session->ngx_handle == nullptr) {
      CLOG_WARN(&LOG,
                "NGX_VULKAN_CREATE_DLSS_EXT1 failed (%dx%d): 0x%08x",
                params.width,
                params.height,
                uint32_t(cr));
      session->release_all();
      return false;
    }
    session->width = params.width;
    session->height = params.height;
  }

  NVSDK_NGX_Resource_VK color_res = make_ngx_image_resource(
      color_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK depth_res = make_ngx_image_resource(
      depth_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK motion_res = make_ngx_image_resource(
      motion_vk, params.width, params.height, false);
  NVSDK_NGX_Resource_VK output_res = make_ngx_image_resource(
      output_vk, params.width, params.height, true);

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

  NVSDK_NGX_Result eval_res = NGX_VULKAN_EVALUATE_DLSS_EXT(
      session->cmd_buf, session->ngx_handle, session->ngx_params, &eval_params);
  if (NVSDK_NGX_FAILED(eval_res)) {
    CLOG_WARN(&LOG, "NGX_VULKAN_EVALUATE_DLSS_EXT failed: 0x%08x", uint32_t(eval_res));
    session->release_all();
    return false;
  }

  if (device.functions.vkEndCommandBuffer(session->cmd_buf) != VK_SUCCESS) {
    session->release_all();
    return false;
  }

  VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &session->cmd_buf;

  VkResult result;
  {
    std::scoped_lock lock_queue(*device.queue_mutex_get());
    result = device.functions.vkQueueSubmit(device.queue_get(), 1, &submit_info, session->fence);
  }
  if (result != VK_SUCCESS) {
    CLOG_ERROR(&LOG, "DLAA queue submission failed (%d)", int(result));
    session->release_all();
    return false;
  }
  CLOG_DEBUG(&LOG, "DLAA submitted %dx%d reset=%d", params.width, params.height, int(eval_params.InReset));
  session->pending = true;
  return true;
}

void vk_dlaa_device_shutdown()
{
  VKDLAADeviceState &st = dlaa_device_state();
  std::scoped_lock lock(st.mutex);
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

bool vk_dlaa_is_supported()
{
  return false;
}

void *vk_dlaa_create()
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
