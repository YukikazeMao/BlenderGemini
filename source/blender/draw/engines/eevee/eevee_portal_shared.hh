/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

struct [[host_shared]] PortalData {
  float4x4 world_to_clip;
  packed_float3 origin;
  int layer_id;
  packed_float3 forward;
  uint source_resource_id;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
