/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared CPU/GPU structures for Hardware Ray-Traced Subsurface Thickness Estimation.
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

#define RT_THICKNESS_GROUP_SIZE 8

#define RT_THICKNESS_FLAG_GLOBAL_ENABLED (1 << 0)
#define RT_THICKNESS_FLAG_FORCE_OVERRIDE (1 << 1)
#define RT_THICKNESS_FLAG_DENOISE (1 << 2)
#define RT_THICKNESS_FLAG_HISTORY_VALID (1 << 3)
#define RT_THICKNESS_FLAG_WRITE_HISTORY (1 << 4)
#define RT_THICKNESS_MAX_OBJECT_ID 0x00ffffffu

struct [[host_shared]] RTThicknessData {
  /* .xy = trace_extent, .zw = full_extent */
  int4 extents;
  /* .x = samples (1..4), .y = res_scale (1 or 2), .z = flags, .w = frame_index */
  int4 params0;
  /* .x = max_distance, .y = unused, .z = temporal_alpha, .w = unused */
  float4 params1;
  /* Previous frame view-projection matrix for temporal EMA reprojection. */
  float4x4 prev_persmat;
  float4x4 prev_viewmat;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
