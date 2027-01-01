/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "GPU_nrd.hh"
#include "GPU_context.hh"
#include "GPU_platform.hh"

#if defined(WITH_VULKAN_BACKEND) && defined(_WIN64)
#  include "vulkan/vk_backend.hh"
#  include "vulkan/vk_context.hh"
#  include "vulkan/vk_device.hh"
#  include "vulkan/vk_texture.hh"
#  include <mutex>
#  include <cstdlib>
#  include <cstdio>
#  include <string>
#endif

namespace blender::gpu {
#if defined(WITH_VULKAN_BACKEND) && defined(_WIN64)
namespace {
struct NrdModule {
  using Run = int (*)(void **, const EEVEE_NRDFRAME *);
  using RunV3 = int (*)(void **, const EEVEE_NRDFRAME *, const EEVEE_NRD_JOB *);
  using Retire = int (*)(void *);
  RunV3 run_v3 = nullptr;
  Retire retire = nullptr;
  using Free = void (*)(void *);
  Run run = nullptr;
  Free release = nullptr;

  NrdModule()
  {
    wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(nullptr, path, 32768);
    if (!length || length >= 32768) {
      return;
    }
    std::wstring file(path, length);
    file.resize(file.find_last_of(L"\\/") + 1);
    file += L"eevee_nrd.dll";
    /* Backend is process resident. Per-view resources use explicit release. */
    HMODULE dll = LoadLibraryExW(file.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dll) {
      run = reinterpret_cast<Run>(GetProcAddress(dll, "eevee_nrd_v2"));
      run_v3 = reinterpret_cast<RunV3>(GetProcAddress(dll, "eevee_nrd_v3"));
      retire = reinterpret_cast<Retire>(GetProcAddress(dll, "eevee_nrd_retire_v3"));
      release = reinterpret_cast<Free>(GetProcAddress(dll, "eevee_nrd_free_v2"));
    }
  }
};
const NrdModule &nrd_bridge()
{
  static const NrdModule library;
  return library;
}
/* v2 records and calls submit synchronously on this thread. Never share
 * a dependency across windows. The stack object outlives the callback. */
thread_local VKRenderGraphWait *nrd_producer = nullptr;
int submit_nrd(void *command, void *fence)
{
  VKDevice &device = VKBackend::get().device;
  VkCommandBuffer cmd = static_cast<VkCommandBuffer>(command);
  VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  info.commandBufferCount = 1;
  info.pCommandBuffers = &cmd;
  /* The worker needs the same mutex. Join before locking. */
  if (nrd_producer) {
    const bool attached = nrd_producer->offer(cmd, static_cast<VkFence>(fence));
    nrd_producer->wait();
    if (attached) {
      return int(nrd_producer->external_result);
    }
  }
  std::scoped_lock lock(*device.queue_mutex_get());
  return int(device.functions.vkQueueSubmit(
      device.queue_get(), 1, &info, static_cast<VkFence>(fence)));
}
}  // namespace
#endif

bool nrd_retire(std::shared_ptr<void> &session)
{
#if defined(WITH_VULKAN_BACKEND) && defined(_WIN64)
  if (session) {
    const NrdModule &module = nrd_bridge();
    return module.run_v3 && module.retire && module.retire(session.get()) == 1;
  }
#else
  (void)session;
#endif
  return false;
}

bool nrd_filter(std::shared_ptr<void> &session,
                 EEVEE_NRDFRAME &frame,
                 Texture *raw, Texture *guide, Texture *links,
                 const EEVEE_NRD_JOB &job)
{
#if defined(WITH_VULKAN_BACKEND) && defined(_WIN64)
  if (GPU_backend_get_type() != GPU_BACKEND_VULKAN || !raw || !guide || !links) {
    return false;
  }
  const NrdModule &module = nrd_bridge();
  VKContext *ctx = VKContext::get();
  VKDevice &device = VKBackend::get().device;
  if (!ctx || !module.run || !module.release ||
      !device.physical_device_features_get().shaderStorageImageWriteWithoutFormat) {
    return false;
  }
  VKRenderGraphWait producer;
  frame.abi = sizeof(frame);
  frame.device = device.vk_handle();
  frame.physical = device.physical_device_get();
  frame.queue_family = device.queue_family_get();
  frame.submit = submit_nrd;
  /* Consecutive single-ray shadow layers share the exact same images. Layer zero
   * publishes the whole array. Subsequent calls only enqueue disjoint writes
   * on this queue, with no intervening Blender commands. */
  if (frame.kind == 2 && frame.layer > 0) {
    frame.raw = unwrap(raw)->vk_image_handle();
    frame.guide = unwrap(guide)->vk_image_handle();
    frame.links = unwrap(links)->vk_image_handle();
  }
  else {
    ctx->rendering_end();
    auto sync = [&](Texture *tex, bool write) -> void * {
      render_graph::VKSynchronizationNode::CreateInfo info{};
      info.vk_image = unwrap(tex)->vk_image_handle();
      info.vk_image_layout = write ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      info.vk_image_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      info.vk_access_flags = VK_ACCESS_SHADER_READ_BIT | (write ? VK_ACCESS_SHADER_WRITE_BIT : 0);
      ctx->render_graph().add_node(info);
      return info.vk_image;
    };
    frame.raw = sync(raw, true);
    frame.guide = sync(guide, false);
    frame.links = sync(links, false);
    static const bool fuse = [] {
      const char *v = std::getenv("BLENDER_HWRT_NRD_BATCH");
      return !v || v[0] != '0';
    }();
    producer.accept_external = fuse && module.run_v3 != nullptr;
    ctx->flush_for_external_work(producer);
  }
  void *state = session.get();
  VKRenderGraphWait *outer = nrd_producer;
  nrd_producer = &producer;
  const int ok = module.run_v3 ? module.run_v3(&state, &frame, &job) :
                                 module.run(&state, &frame);
  nrd_producer = outer;
  producer.wait();
  if (job.ticket) {
    std::fprintf(stderr,
                 "RTNRDSubmit ticket=%llu sample=%u kind=%u merged=%d success=%d\n",
                 (unsigned long long)job.ticket, job.sample, frame.kind,
                 int(producer.external != VK_NULL_HANDLE), int(ok == 1));
  }
  if (!session && state) {
    session.reset(state, module.release);
  }
  return ok == 1;
#else
  (void)session;
  (void)frame;
  (void)raw;
  (void)guide;
  (void)links;
  (void)job;
  return false;
#endif
}
}  // namespace blender::gpu

