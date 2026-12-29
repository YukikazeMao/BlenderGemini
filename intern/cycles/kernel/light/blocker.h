/* SPDX-FileCopyrightText: 2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

ccl_device_inline float light_blocker_sample_sdf(KernelGlobals kg,
                                                 const int sdf_offset,
                                                 const int res,
                                                 const float3 uvw)
{
  const float fmax = float(res - 1);
  const float fx = clamp(uvw.x * float(res) - 0.5f, 0.0f, fmax);
  const float fy = clamp(uvw.y * float(res) - 0.5f, 0.0f, fmax);
  const float fz = clamp(uvw.z * float(res) - 0.5f, 0.0f, fmax);

  const int x0 = int(floorf(fx));
  const int y0 = int(floorf(fy));
  const int z0 = int(floorf(fz));
  const int x1 = min(x0 + 1, res - 1);
  const int y1 = min(y0 + 1, res - 1);
  const int z1 = min(z0 + 1, res - 1);

  const float tx = fx - float(x0);
  const float ty = fy - float(y0);
  const float tz = fz - float(z0);

  const int stride_y = res;
  const int stride_z = res * res;

  const int idx000 = sdf_offset + z0 * stride_z + y0 * stride_y + x0;
  const int idx100 = sdf_offset + z0 * stride_z + y0 * stride_y + x1;
  const int idx010 = sdf_offset + z0 * stride_z + y1 * stride_y + x0;
  const int idx110 = sdf_offset + z0 * stride_z + y1 * stride_y + x1;
  const int idx001 = sdf_offset + z1 * stride_z + y0 * stride_y + x0;
  const int idx101 = sdf_offset + z1 * stride_z + y0 * stride_y + x1;
  const int idx011 = sdf_offset + z1 * stride_z + y1 * stride_y + x0;
  const int idx111 = sdf_offset + z1 * stride_z + y1 * stride_y + x1;

  const float c000 = kernel_data_fetch(light_blocker_sdfs, idx000);
  const float c100 = kernel_data_fetch(light_blocker_sdfs, idx100);
  const float c010 = kernel_data_fetch(light_blocker_sdfs, idx010);
  const float c110 = kernel_data_fetch(light_blocker_sdfs, idx110);
  const float c001 = kernel_data_fetch(light_blocker_sdfs, idx001);
  const float c101 = kernel_data_fetch(light_blocker_sdfs, idx101);
  const float c011 = kernel_data_fetch(light_blocker_sdfs, idx011);
  const float c111 = kernel_data_fetch(light_blocker_sdfs, idx111);

  const float c00 = mix(c000, c100, tx);
  const float c10 = mix(c010, c110, tx);
  const float c01 = mix(c001, c101, tx);
  const float c11 = mix(c011, c111, tx);
  const float c0 = mix(c00, c10, ty);
  const float c1 = mix(c01, c11, ty);
  return mix(c0, c1, tz);
}

ccl_device_inline float light_blocker_eval_list(KernelGlobals kg,
                                                const ccl_global KernelLight *klight,
                                                const float3 P)
{
  const int count = klight->blocker_count;
  if (count <= 0) {
    return 1.0f;
  }

  const int offset = klight->blocker_offset;
  float factor = 1.0f;

  for (int i = 0; i < count; i++) {
    const ccl_global KernelLightBlocker *b = &kernel_data_fetch(light_blockers, offset + i);

    const float3 p_norm = make_float3(dot(make_float3(b->w2n_row0), P) + b->w2n_row0.w,
                                      dot(make_float3(b->w2n_row1), P) + b->w2n_row1.w,
                                      dot(make_float3(b->w2n_row2), P) + b->w2n_row2.w);

    float d;
    if (b->shape == LIGHT_BLOCKER_SHAPE_MESH && b->sdf_offset >= 0 && b->sdf_res > 1) {
      const float3 uvw = p_norm * 0.5f + make_float3(0.5f);
      if (uvw.x < 0.0f || uvw.x > 1.0f || uvw.y < 0.0f || uvw.y > 1.0f || uvw.z < 0.0f ||
          uvw.z > 1.0f)
      {
        d = 1.0f;
      }
      else {
        d = light_blocker_sample_sdf(kg, b->sdf_offset, b->sdf_res, uvw);
      }
    }
    else if (b->shape == LIGHT_BLOCKER_SHAPE_SPHERE) {
      d = len(p_norm) - 1.0f;
    }
    else if (b->shape == LIGHT_BLOCKER_SHAPE_CYLINDER) {
      const float cx = len(make_float2(p_norm.x, p_norm.y)) - 1.0f;
      const float cy = fabsf(p_norm.z) - 1.0f;
      d = fminf(fmaxf(cx, cy), 0.0f) + len(make_float2(fmaxf(cx, 0.0f), fmaxf(cy, 0.0f)));
    }
    else {
      /* BOX (and fallback for degenerate MESH). */
      const float3 q = fabs(p_norm) - make_float3(1.0f);
      d = fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f) + len(max(q, zero_float3()));
    }

    const float s = fmaxf(clamp(b->softness, 0.0f, 1.0f), 1e-4f);
    const float t = clamp((d + s) / s, 0.0f, 1.0f);
    const float smooth = t * t * (3.0f - 2.0f * t);
    float mask = 1.0f - smooth;
    if (b->flags & LIGHT_BLOCKER_FLAG_INVERT) {
      mask = 1.0f - mask;
    }

    factor *= mix(1.0f, fmaxf(b->intensity, 0.0f), mask);
    if (factor <= 1e-6f) {
      return 0.0f;
    }
  }

  return factor;
}

ccl_device_inline float light_collection_override_eval(KernelGlobals kg,
                                                       const ccl_global KernelLight *klight,
                                                       const int receiver_object)
{
  const int count = klight->override_count;
  if (count <= 0 || receiver_object == OBJECT_NONE) {
    return 1.0f;
  }

  const uint64_t obj_mask = kernel_data_fetch(objects, receiver_object)
                                .light_override_collection_mask;
  if (obj_mask == 0) {
    return 1.0f;
  }

  const int offset = klight->override_offset;
  float factor = 1.0f;
  for (int i = 0; i < count; i++) {
    const ccl_global KernelLightCollectionOverride *ov = &kernel_data_fetch(
        light_collection_overrides, offset + i);
    if (ov->col_bit < 64u && (obj_mask & (uint64_t(1) << uint64_t(ov->col_bit))) != 0) {
      factor = ov->intensity;
    }
  }

  return fmaxf(factor, 0.0f);
}

ccl_device_inline float light_blocker_and_override_eval(KernelGlobals kg,
                                                        const int light_prim,
                                                        const float3 P,
                                                        const int receiver_object)
{
  if (light_prim == PRIM_NONE) {
    return 1.0f;
  }

  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light_prim);
  if (klight->blocker_count <= 0 && klight->override_count <= 0) {
    return 1.0f;
  }

  float factor = 1.0f;
  if (klight->override_count > 0) {
    factor *= light_collection_override_eval(kg, klight, receiver_object);
    if (factor <= 1e-6f) {
      return 0.0f;
    }
  }
  if (klight->blocker_count > 0) {
    factor *= light_blocker_eval_list(kg, klight, P);
  }
  return factor;
}

CCL_NAMESPACE_END
