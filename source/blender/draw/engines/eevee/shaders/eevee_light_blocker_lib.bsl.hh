/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Per-light spatial Mesh Light Blocker (Arnold aiLightBlocker style) and per-collection
 * light intensity override evaluation for EEVEE (Deferred, Forward, Volume, and DDGI).
 */

#pragma once

#include "eevee_defines.hh"
#include "eevee_light_shared.hh"

namespace eevee::light {

float eval_single_light_blocker(LightBlockerData b, sampler3D blocker_sdf_tx, float3 P)
{
  uint flags = uint(round(b.params.w));
  if ((flags & LIGHT_BLOCKER_FLAG_GPU_ENABLED) == 0u) {
    return 1.0f;
  }

  float3 p_norm = (b.world_to_normalized * float4(P, 1.0f)).xyz;
  int shape = int(round(b.params.z));
  float intensity = max(b.params.x, 0.0f);
  float softness = clamp(b.params.y, 0.0f, 1.0f);
  bool invert = (flags & LIGHT_BLOCKER_FLAG_GPU_INVERT) != 0u;

  float d;
  if (shape == LIGHT_BLOCKER_SHAPE_GPU_MESH && b.sdf_info.x >= 0.0f) {
    float3 uvw = p_norm * 0.5f + 0.5f;
    if (any(lessThan(uvw, float3(0.0f))) || any(greaterThan(uvw, float3(1.0f)))) {
      d = 1.0f;
    }
    else {
      float half_texel = 0.5f / float(LIGHT_BLOCKER_SDF_RES);
      float z_inner = clamp(uvw.z, half_texel, 1.0f - half_texel);
      float z_atlas = (b.sdf_info.x + z_inner) / max(b.sdf_info.y, 1.0f);
      d = textureLod(blocker_sdf_tx, float3(uvw.x, uvw.y, z_atlas), 0.0f).r;
    }
  }
  else if (shape == LIGHT_BLOCKER_SHAPE_GPU_SPHERE) {
    d = length(p_norm) - 1.0f;
  }
  else if (shape == LIGHT_BLOCKER_SHAPE_GPU_CYLINDER) {
    float2 c = float2(length(p_norm.xy) - 1.0f, abs(p_norm.z) - 1.0f);
    d = min(max(c.x, c.y), 0.0f) + length(max(c, float2(0.0f)));
  }
  else {
    /* BOX (and fallback for degenerate MESH). */
    float3 q = abs(p_norm) - float3(1.0f);
    d = min(max(q.x, max(q.y, q.z)), 0.0f) + length(max(q, float3(0.0f)));
  }

  float s = max(softness, 1e-4f);
  float mask = 1.0f - smoothstep(-s, 0.0f, d);
  if (invert) {
    mask = 1.0f - mask;
  }
  return mix(1.0f, intensity, mask);
}

struct LightBlockerVolumeResources {
  [[sampler(LIGHT_BLOCKER_SDF_TEX_SLOT)]] sampler3D blocker_sdf_tx;
  [[storage(LIGHT_BLOCKER_BUF_SLOT, read)]] const LightBlockerData (&blocker_buf)[];

  float eval_blocker_list(uint blocker_offset, uint blocker_count, float3 P) const
  {
    if (blocker_count == 0u) {
      return 1.0f;
    }
    float factor = 1.0f;
    for (uint i = 0u; i < blocker_count; i++) {
      LightBlockerData blocker = blocker_buf[blocker_offset + i];
      factor *= eval_single_light_blocker(blocker, blocker_sdf_tx, P);
      if (factor <= 1e-6f) {
        return 0.0f;
      }
    }
    return factor;
  }
};

struct LightBlockerResources {
  [[sampler(LIGHT_BLOCKER_SDF_TEX_SLOT)]] sampler3D blocker_sdf_tx;
  [[storage(LIGHT_BLOCKER_BUF_SLOT, read)]] const LightBlockerData (&blocker_buf)[];
  [[storage(LIGHT_OVERRIDE_BUF_SLOT, read)]] const LightCollectionOverrideData (&override_buf)[];
  [[storage(LIGHT_OBJ_OVERRIDE_MASK_BUF_SLOT, read)]] const uint2 (&obj_override_mask_buf)[];

  float eval_blocker_list(uint blocker_offset, uint blocker_count, float3 P) const
  {
    if (blocker_count == 0u) {
      return 1.0f;
    }
    float factor = 1.0f;
    for (uint i = 0u; i < blocker_count; i++) {
      LightBlockerData blocker = blocker_buf[blocker_offset + i];
      factor *= eval_single_light_blocker(blocker, blocker_sdf_tx, P);
      if (factor <= 1e-6f) {
        return 0.0f;
      }
    }
    return factor;
  }

  float eval_collection_override_mask(uint override_offset,
                                      uint override_count,
                                      uint2 obj_col_mask) const
  {
    if (override_count == 0u || (obj_col_mask.x == 0u && obj_col_mask.y == 0u)) {
      return 1.0f;
    }
    float factor = 1.0f;
    for (uint i = 0u; i < override_count; i++) {
      uint4 entry = override_buf[override_offset + i].data;
      uint bit = entry.x;
      bool hit = (bit < 32u) ? ((obj_col_mask.x & (1u << bit)) != 0u) :
                               ((bit < 64u) && ((obj_col_mask.y & (1u << (bit - 32u))) != 0u));
      if (hit) {
        factor = uintBitsToFloat(entry.y);
      }
    }
    return max(factor, 0.0f);
  }

  float eval_blocker_and_override(uint4 blocker_and_override,
                                  float3 P,
                                  uint receiver_object_id) const
  {
    float factor = 1.0f;
    if (blocker_and_override.w > 0u && receiver_object_id > 0u &&
        receiver_object_id < obj_override_mask_buf[0].x)
    {
      factor *= eval_collection_override_mask(blocker_and_override.z,
                                              blocker_and_override.w,
                                              obj_override_mask_buf[receiver_object_id]);
      if (factor <= 1e-6f) {
        return 0.0f;
      }
    }
    if (blocker_and_override.y > 0u) {
      factor *= eval_blocker_list(blocker_and_override.x, blocker_and_override.y, P);
    }
    return factor;
  }

  float eval_blocker_and_override_direct(uint4 blocker_and_override,
                                         float3 P,
                                         uint direct_index) const
  {
    float factor = 1.0f;
    if (blocker_and_override.w > 0u) {
      factor *= eval_collection_override_mask(blocker_and_override.z,
                                              blocker_and_override.w,
                                              obj_override_mask_buf[direct_index]);
      if (factor <= 1e-6f) {
        return 0.0f;
      }
    }
    if (blocker_and_override.y > 0u) {
      factor *= eval_blocker_list(blocker_and_override.x, blocker_and_override.y, P);
    }
    return factor;
  }
};

}  // namespace eevee::light
