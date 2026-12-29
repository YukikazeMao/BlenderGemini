/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include "GPU_context.hh"
#include "GPU_dlaa.hh"
#include "GPU_platform.hh"

using namespace blender;

#ifdef WITH_VULKAN_BACKEND
namespace blender::gpu {
bool vk_dlaa_is_supported();
void *vk_dlaa_create();
void vk_dlaa_destroy(void *handle);
bool vk_dlaa_evaluate(void *handle, const GPUDLAAParams &params);
}  // namespace blender::gpu
#endif

bool GPU_dlaa_is_supported()
{
#ifdef WITH_VULKAN_BACKEND
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    return blender::gpu::vk_dlaa_is_supported();
  }
#endif
  return false;
}

void *GPU_dlaa_create()
{
#ifdef WITH_VULKAN_BACKEND
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    return blender::gpu::vk_dlaa_create();
  }
#endif
  return nullptr;
}

void GPU_dlaa_destroy(void *handle)
{
  if (handle == nullptr) {
    return;
  }
#ifdef WITH_VULKAN_BACKEND
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    blender::gpu::vk_dlaa_destroy(handle);
    return;
  }
#endif
}

bool GPU_dlaa_evaluate(void *handle, const GPUDLAAParams &params)
{
  if (handle == nullptr) {
    return false;
  }
#ifdef WITH_VULKAN_BACKEND
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    return blender::gpu::vk_dlaa_evaluate(handle, params);
  }
#endif
  return false;
}
