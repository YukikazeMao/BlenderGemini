/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_light_lib.bsl.hh"
#include "eevee_hwrt_sphere.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "gpu_shader_math_matrix_construct.bsl.hh"

#include "gpu_shader_math_vector.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"

namespace eevee::hwrt {

/* Only closest mode returns a blocker distance in world units. No blocker or invalid
 * coverage has distance zero, and must be disambiguated using visibility. */
struct ShadowQuery {
  [[acceleration_structure(0)]] const accelerationStructure shadow_as;
  [[push_constant]] const int hwrt_coverage_mode;
  [[storage(5, read)]] const uint4 (&shadow_triangles)[];
  [[storage(16, read)]] const float4 (&shadow_coverage)[];
  [[storage(17, read)]] const uint4 (&shadow_uv)[];
  [[resource_table]] OpacityAtlas opacity_atlas;

  bool linked(uint object, uint code) const
  {
    if (code == 0u) {
      return true;
    }
    uint table = floatBitsToUint(shadow_coverage[1].w);
    uint2 mask = floatBitsToUint(shadow_coverage[table + code - 1u].xy);
    uint set_id = floatBitsToUint(shadow_coverage[object * 2u + 1u].y);
    return set_id < 64u && (mask[min(1u, set_id >> 5u)] & (1u << (set_id & 31u))) != 0u;
  }

  float opacity(uint object, uint primitive, float2 bary, bool front) const
  {
    uint4 inst = floatBitsToUint(shadow_coverage[object * 2u]);
    uint tri = inst.x + primitive;
    uint slot = min(shadow_triangles[tri].w & 65535u, inst.z - 1u);
    uint offset = inst.y + slot * 3u;
    float4 info = shadow_coverage[offset];
    /* Material culling is relative to the light (-1). These rays leave the
     * receiver, so the face seen from the emitter is the back of the ray.
     * A point shell (+1) accepts entry only, even for a mirrored instance.
     * Object-space ray queries already preserve the authored mesh winding. */
    if ((info.z < 0.0f && front) || (info.z > 0.0f && !front)) {
      return 0.0f;
    }
    int flags = int(info.w);
    if ((flags & 2) != 0) {
      return 1.0f;
    }
    if ((flags & 1) != 0) {
      return -1.0f;
    }
    if (info.y < 0.0f) {
      return saturate(info.x);
    }
    return opacity_atlas.evaluate(
        info, shadow_coverage[offset + 1u], shadow_coverage[offset + 2u], shadow_uv[tri], bary);
  }

  float2 trace(float3 P, float3 Ng, float3 L, float distance, bool sun, float alpha,
               bool closest, uint link) const
  {
    float bias = max(0.00012f, reduce_max(abs(P)) * 0.0000015f);
    if (!sun) {
      if (distance <= max(1e-6f, bias * 0.5f)) {
        return float2(1.0f, 0.0f);
      }
      bias = min(bias, distance * 0.01f);
    }
    const float3 face = dot(Ng, L) >= 0.0f ? Ng : -Ng;
    const float3 offset = face * bias + L * (bias * 0.25f);
    const float3 origin = P + offset;
    float tmax = 1.0e16f;
    if (!sun) {
      /* Point at the same sample after the normal offset. A blocker behind a local
       * source must never cast a shadow onto a receiver in front of the light. */
      L = normalize_and_get_length(L * distance - offset, tmax);
      tmax -= bias * 0.5f;
    }
    if (hwrt_coverage_mode == 2) {
      return float2(-1.0f, 0.0f);
    }
    /* Linked lights must test all candidates, including opaque instances.
     * In mode 3 Vulkan commits proven opaque triangles directly. A mixed
     * instance still uses the original primitive index for every lookup. */
    const bool mixed = hwrt_coverage_mode == 3 && link == 0u;
    const bool evaluate = mixed || hwrt_coverage_mode == 1 || link != 0u;
    float through = 1.0f;
    bool unknown = false;
    rayQuery q;
    rayQueryInitialize(q,
                       shadow_as,
                       (closest ? 0u : gpu_RayFlagsTerminateOnFirstHit) |
                           (mixed ? 0u : (evaluate ? gpu_RayFlagsNoOpaque : gpu_RayFlagsOpaque)),
                       0x02u,
                       origin,
                       bias * 0.25f,
                       L,
                       tmax);
    while (rayQueryProceed(q)) {
      bool sphere = rayQueryGetIntersectionType(q, false) == gpu_RayQueryCandidateIntersectionAABB;
      if (!evaluate && !sphere) {
        continue;
      }
      uint object = rayQueryGetIntersectionInstanceId(q, false);
      if (!linked(object, link)) {
        continue;
      }
      uint primitive = rayQueryGetIntersectionPrimitiveIndex(q, false);
      float t = -1.0f;
      bool front = true;
      float2 bary = float2(0.0f);
      if (sphere) {
        uint first = floatBitsToUint(shadow_coverage[object * 2u].x);
        float4 data = uintBitsToFloat(shadow_triangles[first + primitive]);
        float3 ro = rayQueryGetIntersectionObjectRayOrigin(q, false);
        float3 rd = rayQueryGetIntersectionObjectRayDirection(q, false);
        float end = tmax;
        if (rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone) {
          end = min(end, rayQueryGetIntersectionT(q, true));
        }
        t = sphere_hit(data, ro, rd, bias * 0.25f, end);
        if (t < 0.0f) {
          continue;
        }
        front = dot(ro + rd * t - data.xyz, rd) < 0.0f;
      }
      else {
        bary = rayQueryGetIntersectionBarycentrics(q, false);
        front = rayQueryGetIntersectionFrontFace(q, false);
      }
      if (evaluate) {
        float coverage = opacity(object, primitive, bary, front);
        if (coverage < 0.0f) {
          /* Traversal order is unspecified. A definite blocker still wins. */
          unknown = true;
          continue;
        }
        if (coverage > 0.0f && !sphere) {
          uint4 entry = floatBitsToUint(shadow_coverage[object * 2u]);
          uint slot = min(shadow_triangles[entry.x + primitive].w & 65535u, entry.z - 1u);
          uint offset = entry.y + slot * 3u;
          if ((int(shadow_coverage[offset].w) & 8) != 0) {
            through *= shadow_coverage[offset + 2u].w;
            continue;
          }
        }
        float xi = fract(alpha + float(floatBitsToUint(shadow_coverage[object * 2u].w) & 255u) * 0.56984029f +
                         float(primitive & 255u) * 0.75487767f);
        if (!(coverage > xi)) {
          continue;
        }
      }
      if (sphere) {
        rayQueryGenerateIntersection(q, t);
      }
      else {
        rayQueryConfirmIntersection(q);
      }
    }
    if (rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone) {
      return float2(unknown ? -1.0f : through, 0.0f);
    }
    return float2(0.0f, closest ? rayQueryGetIntersectionT(q, true) : 0.0f);
  }

  float ray_visibility(float3 P, float3 Ng, float3 L, float distance, bool sun, float alpha, uint link) const
  {
    return trace(P, Ng, L, distance, sun, alpha, false, link).x;
  }

  /* Shared source distribution and finite sample endpoint for all receivers.
   * The third component is receiver-to-source distance for local penumbrae. */
  float3 emitter(LightData lamp, bool sun, float3 P, float3 Ng, LightVector lv,
                 float2 u, float alpha, bool closest) const
  {
    float3 L = lv.L;
    float distance = lv.dist;
    if (sun) {
      float cos_angle = inversesqrt(1.0f + square(lamp.sun.shape_radius));
      L = from_up_axis(lv.L) * sample_uniform_cone(u, cos_angle);
    }
    else if (is_area_light(lamp.type)) {
      float2 unit = lamp.type == LIGHT_RECT ? u * 2.0f - 1.0f : sample_disk(u);
      float2 xy = unit * lamp.area.size;
      float3 delta = lamp.position() - P + lamp.x_axis() * xy.x + lamp.y_axis() * xy.y;
      L = normalize_and_get_length(delta, distance);
    }
    else {
      /* Solid angle of a spherical emitter, clipped at the first intersection with
       * its surface. The shading integral is still evaluated by native EEVEE LTC. */
      float radius = lamp.local.local.shape_radius;
      if (lv.dist <= radius) {
        return float3(1.0f, 0.0f, 0.0f);
      }
      float cos_angle = sqrt(max(0.0f, 1.0f - square(radius / lv.dist)));
      float3 local_dir = sample_uniform_cone(u, cos_angle);
      L = from_up_axis(lv.L) * local_dir;
      float perp_sq = square(lv.dist) * dot(local_dir.xy, local_dir.xy);
      distance = lv.dist * local_dir.z - sqrt(max(0.0f, square(radius) - perp_sq));
    }
    return float3(trace(P, Ng, L, distance, sun, alpha, closest, uint(lamp.flags) >> 24u), distance);
  }
};

}  // namespace eevee::hwrt
