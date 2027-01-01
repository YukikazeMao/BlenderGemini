/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shared code between host and client code-bases.
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

/* Per-view SHaRC buffer layout in 32-bit words and dispatch flags.
 * The primary list and the mirror update queue use the same scratch range
 * in non-overlapping dispatches. Keep host and BSL addressing identical. */
#define HWRT_GRID_SLOT_WORDS 12u
/* Compact mode reserves two counters (padded to uint4), an active slot
 * list and the opposite-end candidate, never a full primary snapshot. */
#define HWRT_COMPACT_HEADER_WORDS 4u
#define HWRT_COMPACT_SLOT_WORDS 2u
#define HWRT_MIRROR_SLOT_WORDS 16u
#define HWRT_MIRROR_RECORD_WORDS 9u
#define HWRT_GRID_REPORT_WORDS 92
#define HWRT_GI_SEGMENT 536870912
#define HWRT_GI_GEOMETRY_GUARD 268435456
#define HWRT_GI_L1 16777216
#define HWRT_GI_NET_SHIFT 25
#define HWRT_GI_NET_MASK (7 << HWRT_GI_NET_SHIFT)
#define HWRT_GI_STORE 1048576
#define HWRT_GI_ODD 8388608
#define HWRT_GI_RESAMPLE 2097152
#define HWRT_GI_PREVIOUS 4194304
#define HWRT_GI_RECORD 12u
#define HWRT_SCREEN_AUDIT 262144
#define HWRT_PATH_RECURSIVE 524288
#define HWRT_GRID_MODE_MASK 7
#define HWRT_GRID_OBSERVE 1
#define HWRT_GRID_QUALITY 2
#define HWRT_GRID_FAST 3
#define HWRT_GRID_ADAPTIVE 4
#define HWRT_GRID_COUNTS 8
#define HWRT_GRID_INTERLEAVED 16
#define HWRT_GRID_VARIANCE 32
#define HWRT_GRID_TEMPORAL 64
#define HWRT_GRID_MIRROR 128
#define HWRT_PATH 256
#define HWRT_PATH_UPDATE 512
#define HWRT_PATH_REFERENCE 1024
#define HWRT_PATH_DIRECTION 2048
#define HWRT_PATH_RESPONSIVE 4096
#define HWRT_PATH_SUPPORT 8192
#define HWRT_PATH_DEPTH 16384
#define HWRT_PATH_COMPACT 32768
#define HWRT_PATH_THREE 65536
#define HWRT_PATH_FOUR 131072
#define HWRT_PATH_WORDS 16u

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

struct [[host_shared]] ScreenThicknessParameters {
  float thickness_ndc_scale;
  float thickness_ndc_bias;
  float thickness_vs_scale;
  float thickness_vs_bias;

  /* Return the depth buffer Z thickness of a pixel at a given view space Z depth. */
  static ScreenThicknessParameters build(float4x4 winmat,
                                         float avg_pixel_radius_unit,
                                         float min_pixel_thickness,
                                         float min_constant_thickness)
  {
    ScreenThicknessParameters params;
    avg_pixel_radius_unit *= min_pixel_thickness;
    if (winmat[3][3] == 0.0f) {
      /* Perspective pixels increase footprint with the distance. */
      params.thickness_vs_scale = avg_pixel_radius_unit;
      params.thickness_vs_bias = -min_constant_thickness;
      params.thickness_ndc_scale = winmat[3][2];
      params.thickness_ndc_bias = 0.0f;
      /* Convert from NDC to screen range. */
      params.thickness_ndc_scale *= 0.5f;
    }
    else {
      /* Orthographic pixels have fixed footprint. */
      params.thickness_vs_scale = 0.0f;
      params.thickness_vs_bias = 1.0f; /* Avoid NaN. */
      params.thickness_ndc_scale = 0.0f;
      params.thickness_ndc_bias = -(avg_pixel_radius_unit + min_constant_thickness) * winmat[2][2];
      /* Convert from NDC to screen range. */
      params.thickness_ndc_bias *= 0.5f;
    }
    return params;
  }

  /* Return the depth buffer Z thickness of a pixel at a given view space Z depth. */
  float pixel_depth_thickness_at(float vs_z) const
  {
    float vs_thickness = vs_z * thickness_vs_scale + thickness_vs_bias;
    /* NDC offset from view space offset.
     * From http://terathon.com/gdc07_lengyel.pdf (slide 24) */
    float ndc_thickness = vs_thickness / (vs_z * (vs_z + vs_thickness));
    return ndc_thickness * thickness_ndc_scale + thickness_ndc_bias;
  }
};

struct [[host_shared]] RayTraceData {
  /** ViewProjection matrix used to render the previous frame. */
  float4x4 history_persmat;
  /** ViewProjection matrix used to denoise the previous frame. */
  float4x4 denoise_history_persmat;
  /** Input resolution. */
  int2 full_resolution;
  /** Inverse of input resolution to get screen UVs. */
  float2 full_resolution_inv;
  /** Scale and bias to go from ray-trace resolution to input resolution. */
  int2 trace_pixel_offset;
  int trace_pixel_scale;
  /** View space thickness the objects. */
  float thickness;
  /** Scale and bias to go from fast GI resolution to input resolution. */
  int2 fast_gi_resolution_bias;
  int fast_gi_resolution_scale;
  /** Bias to the full-screen buffer LOD to account for radiance buffer top down-scaling factor. */
  float fast_gi_lod_bias;
  /** Scale to apply to full-screen UVs to remove padding. */
  float2 fast_gi_uv_scale;
  /** Determine how fast the sample steps are getting bigger. */
  float quality;
  /** Maximum roughness for which we will trace a ray. */
  float roughness_mask_scale;
  float roughness_mask_bias;
  /** If set to true will bypass spatial denoising. */
  bool32_t skip_denoise;
  /** If set to false will bypass tracing for refractive closures. */
  bool32_t trace_refraction;
  /** Closure being ray-traced. */
  int closure_index;
  /** If true, consider backface hit as valid. Otherwise, use ray miss pipeline. */
  bool32_t use_backface_hit;
  /** Amount of frontface lighting to use for backface hits. */
  float backface_hit_scale;
  int hwrt_mode;
  float hwrt_max_roughness;
  float hwrt_max_distance;
  int hwrt_lights;
  int hwrt_instances;
  int hwrt_sample;
  /** Bits 13..28 carry the diffuse sequence shift. Bit 29 selects clear
   * transmission and bit 30 allows perceptual reflected sample allocation. */
  int hwrt_options;
  int hwrt_shadow_samples;
  int hwrt_queue_limit;
  int hwrt_history_valid;
  /** Only used for the extra diffuse gather at HWRT reflection hits. */
  float hwrt_diffuse_distance;
  float hwrt_diffuse_clamp;
  int hwrt_diffuse_samples;
  int split_reflection;

  struct ScreenThicknessParameters fast_gi_thickness;
  struct ScreenThicknessParameters ray_thickness;
};

struct [[host_shared]] AOData {
  float2 pixel_size;
  float distance;
  float lod_factor;

  float thickness_near;
  float thickness_far;
  float angle_bias;
  float gi_distance;

  float lod_factor_ao;
  float _pad0;
  float _pad1;
  float _pad2;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
