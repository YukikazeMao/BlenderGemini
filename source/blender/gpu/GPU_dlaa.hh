/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 *
 * NVIDIA NGX DLAA (Deep Learning Anti-Aliasing) native-resolution temporal anti-aliasing bridge.
 */

#pragma once

#include <cstdint>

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
  int output_width = 0, output_height = 0;
  int quality = 0;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  bool reset = true;
  bool optix = false;
  bool interactive = false;
  /* A complete guide set selects NGX RayReconstruction instead of SuperSampling. */
  blender::gpu::Texture *normal_roughness = nullptr;
  blender::gpu::Texture *diffuse = nullptr;
  blender::gpu::Texture *specular = nullptr;
  blender::gpu::Texture *hit = nullptr;
  float world_to_view[16]{}, view_to_clip[16]{};
  /* Delayed GPU measurements are keyed by the projection, not the slot. */
  uint64_t sample_ticket = 0;
};

/** Returns true when running on a Vulkan NVIDIA RTX GPU with NGX DLAA available. */
bool GPU_dlaa_is_supported();
/** NGX optimal input for native (0), quality, balanced and performance (1-3). */
bool GPU_dlss_input_size(bool rr, int quality, int w, int h, int &x, int &y);

/** Allocate an opaque per-viewport / per-film DLAA state handle. */
void *GPU_dlaa_create(bool optix = false);

/** Release a DLAA state handle and its NGX feature resources. */
void GPU_dlaa_destroy(void *handle);

/** Evaluate NVIDIA DLAA, SR or RR. Returns true on success. */
bool GPU_dlaa_evaluate(void *handle, const GPUDLAAParams &params);
