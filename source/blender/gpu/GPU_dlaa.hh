/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * NVIDIA NGX DLAA (Deep Learning Anti-Aliasing) native-resolution temporal anti-aliasing bridge.
 */

#pragma once

namespace blender::gpu {
class Texture;
}

struct GPUDLAAParams {
  blender::gpu::Texture *color_tx = nullptr;
  blender::gpu::Texture *depth_tx = nullptr;
  blender::gpu::Texture *motion_tx = nullptr;
  blender::gpu::Texture *output_tx = nullptr;
  int width = 0;
  int height = 0;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  bool reset = true;
};

/** Returns true when running on a Vulkan NVIDIA RTX GPU with NGX DLAA available. */
bool GPU_dlaa_is_supported();

/** Allocate an opaque per-viewport / per-film DLAA state handle. */
void *GPU_dlaa_create();

/** Release a DLAA state handle and its NGX feature resources. */
void GPU_dlaa_destroy(void *handle);

/** Evaluate NVIDIA DLAA at native resolution (width x height). Returns true on success. */
bool GPU_dlaa_evaluate(void *handle, const GPUDLAAParams &params);
