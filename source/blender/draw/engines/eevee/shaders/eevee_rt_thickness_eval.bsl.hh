/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Hardware Ray-Traced Subsurface Thickness Estimation Compute Shader.
 *
 * Casts short cosine-weighted hemisphere ray queries inward (-Ng) for SSS pixels,
 * filters candidate triangle hits strictly by same-object instanceCustomIndex (24-bit),
 * and records the estimated geometric exit thickness in world meters (or -1.0 sentinel).
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_rt_thickness_shared.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_thickness_lib.bsl.hh"
#include "eevee_utility_tx.bsl.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"

namespace eevee::rt_thickness {

struct EvalResources {
  [[uniform(RT_THICKNESS_BUF_SLOT)]] const RTThicknessData &rt_data;
  [[acceleration_structure(0)]] const accelerationStructure scene_as;
  [[sampler(0)]] const sampler2D rt_depth_tx;
  [[image(0, write, SFLOAT_16)]] image2D rt_thickness_raw_img;
};

/* Focus the additional samples on exits near the normal ray. */
float3 sample_cosine_hemisphere(float2 u, float3 axis)
{
  float r2 = saturate(u.x) * 0.25f;
  float r = sqrt(r2);
  float phi = 6.28318530718f * u.y;
  float x = r * cos(phi);
  float y = r * sin(phi);
  float z = sqrt(max(0.0f, 1.0f - r2));

  float3 up = abs(axis.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 tangent = normalize(cross(up, axis));
  float3 bitangent = cross(axis, tangent);
  return normalize(tangent * x + bitangent * y + axis * z);
}

/* Return world-space thickness along the surface normal, or a negative value on miss. */
float trace_thickness_single(const accelerationStructure scene_as,
                             float3 origin,
                             float3 inward,
                             float3 ray_dir,
                             float origin_offset,
                             float entry_tolerance,
                             uint object_id,
                             float t_max)
{
  rayQuery rq;
  rayQueryInitialize(rq, scene_as, gpu_RayFlagsNoOpaque, 0xffu, origin, 0.0f, ray_dir, t_max);

  float entrance_t = t_max;
  while (rayQueryProceed(rq)) {
    if (rayQueryGetIntersectionType(rq, false) != gpu_RayQueryCandidateIntersectionTriangle ||
        rayQueryGetIntersectionInstanceCustomIndex(rq, false) != object_id)
    {
      continue;
    }
    /* Ignore a near entry caused by reconstructing the visible surface, but reject a
     * distant entry into another shell of the same object. Vulkan facing is object-space. */
    const float t = rayQueryGetIntersectionT(rq, false);
    if (rayQueryGetIntersectionFrontFace(rq, false) && t <= entry_tolerance) {
      entrance_t = min(entrance_t, t);
      continue;
    }
    rayQueryConfirmIntersection(rq);
  }

  if (rayQueryGetIntersectionType(rq, true) == gpu_RayQueryCommittedIntersectionNone ||
      rayQueryGetIntersectionFrontFace(rq, true))
  {
    return -1.0f;
  }
  const float hit_t = rayQueryGetIntersectionT(rq, true);
  if (entrance_t < hit_t) {
    return (hit_t - entrance_t) * dot(ray_dir, inward);
  }
  return hit_t * dot(ray_dir, inward) + origin_offset;
}

[[compute, local_size(8, 8)]]
void eval_main([[global_invocation_id]] const uint3 global_id,
               [[resource_table]] EvalResources &srt,
               [[resource_table]] const draw::View &views,
               [[resource_table]] const ::gbuffer::Reader &reader,
               [[resource_table]] const UtilityTexture &util_tx)
{
  int2 trace_texel = int2(global_id.xy);
  int2 trace_extent = srt.rt_data.extents.xy;
  if (any(greaterThanEqual(trace_texel, trace_extent))) {
    return;
  }

  int2 full_extent = srt.rt_data.extents.zw;
  int scale = max(srt.rt_data.params0.y, 1);
  int2 full_texel = min(trace_texel * scale + (scale >> 1), full_extent - 1);

  const float depth = texelFetch(srt.rt_depth_tx, full_texel, 0).r;
  if (depth <= 0.0f) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const gbuffer::Header header = reader.read_header(full_texel);
  const int flags = srt.rt_data.params0.z;
  const bool global_enabled = (flags & RT_THICKNESS_FLAG_GLOBAL_ENABLED) != 0;
  const bool force_override = (flags & RT_THICKNESS_FLAG_FORCE_OVERRIDE) != 0;
  if (!header.has_subsurface() || !header.use_object_id() ||
      !header.rt_thickness_allowed(global_enabled, force_override))
  {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const uint object_id = reader.read_object_id(full_texel);
  if (object_id > RT_THICKNESS_MAX_OBJECT_ID) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  const float2 ndc = (float2(full_texel) + 0.5f) * (2.0f / float2(full_extent)) - 1.0f;
  /* Unproject reverse depth directly to avoid rounding through 1 - depth in the Hi-Z pyramid. */
  const float4 far_plane = view.wininv[2] + view.wininv[3];
  const float4 view_h = far_plane - view.wininv[2] * (2.0f * depth) +
                        view.wininv[0] * ndc.x + view.wininv[1] * ndc.y;
  const float3 P = view.point_view_to_world(view_h.xyz / view_h.w);
  const float3 inward = -header.geometry_normal(reader.read_normal(full_texel));
  const float t_max = srt.rt_data.params1.x;
  /* Offset in world units to keep the error independent of the camera clip planes. */
  const float offset = clamp(reduce_max(abs(P)) * 4.0e-7f, 1e-6f, t_max * 0.01f);
  const float reconstruction_error = 4.0e-7f *
                                     (abs(far_plane.z) + abs(view.wininv[2].z) * (2.0f * depth)) /
                                     max(abs(view_h.w), 1e-6f);
  const float entry_tolerance = max(offset * 4.0f, reconstruction_error * 2.0f);
  const float3 origin = P + inward * offset;
  const float center = trace_thickness_single(
      srt.scene_as, origin, inward, inward, offset, entry_tolerance, object_id, t_max - offset);
  if (center < 0.0f) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  int spp = clamp(srt.rt_data.params0.x, 1, 4);
  int frame_idx = srt.rt_data.params0.w & 0xFFFF;

  float4 bn = util_tx.fetch(float2(trace_texel), UTIL_BLUE_NOISE_LAYER);
  float thickness_sum = center * 2.0f;
  float weight_sum = 2.0f;

  for (int i = 1; i < spp; i++) {
    /* Golden-ratio / R2 sequence jitter over blue noise across samples and frames. */
    float sample_seq = float(frame_idx * spp + i);
    float2 u = fract(bn.xy + float2(0.7548776662f, 0.5698402909f) * sample_seq);
    float3 dir = sample_cosine_hemisphere(u, inward);
    const float hit = trace_thickness_single(
        srt.scene_as, origin, inward, dir, offset, entry_tolerance, object_id, t_max - offset);
    if (hit > 0.0f) {
      /* Keep neighboring rays on the same local shell as the normal exit. */
      const float weight = 1.0f - smoothstep(0.1f, 0.35f, abs(hit - center) / center);
      thickness_sum += hit * weight;
      weight_sum += weight;
    }
  }

  float avg_thickness = thickness_sum / weight_sum;
  imageStore(srt.rt_thickness_raw_img, trace_texel, float4(avg_thickness));
}

}  // namespace eevee::rt_thickness

PipelineCompute eevee_rt_thickness_eval(eevee::rt_thickness::eval_main);
