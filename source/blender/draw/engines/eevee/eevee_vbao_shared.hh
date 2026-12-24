/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared structures between C++ and BSL shaders for EEVEE VBAO
 * (Visibility Bitmask Ambient Occlusion).
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

struct [[host_shared]] VBAOData {
  /** x: intensity, y: radius, z: thickness, w: ddgi_weight */
  float4 params0;
  /** x: slices (even), y: steps, z: resolution_scale (1 or 2), w: frame_index */
  int4 params1;
  /** x: use_vbao, y: use_denoise, z: fast_gi_active, w: ddgi_active */
  int4 flags;
  /** x: trace_res.x, y: trace_res.y, z: full_res.x, w: full_res.y */
  int4 extents;
  /** Previous frame view-projection matrix for temporal reprojection. */
  float4x4 history_persmat;
  /** x: history_valid (0 or 1), yzw: unused */
  int4 history_flags;
};

#ifndef GPU_SHADER
BLI_STATIC_ASSERT_ALIGN(VBAOData, 16)
}  // namespace blender::eevee
#endif
