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
#include "eevee_hiz.bsl.hh"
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
  [[image(0, write, SFLOAT_16)]] image2D rt_thickness_raw_img;
};

/* Wächter & Binder (Ray Tracing Gems Ch.6) robust ray origin offset to avoid self-intersection. */
float3 offset_ray_robust(float3 p, float3 n)
{
  const float origin = 1.0f / 32.0f;
  const float float_scale = 1.0f / 65536.0f;
  const float int_scale = 256.0f;

  int3 of_i = int3(int_scale * n.x, int_scale * n.y, int_scale * n.z);
  float3 p_i = float3(
      intBitsToFloat(floatBitsToInt(p.x) + ((p.x < 0.0f) ? -of_i.x : of_i.x)),
      intBitsToFloat(floatBitsToInt(p.y) + ((p.y < 0.0f) ? -of_i.y : of_i.y)),
      intBitsToFloat(floatBitsToInt(p.z) + ((p.z < 0.0f) ? -of_i.z : of_i.z)));

  return float3(abs(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
                abs(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
                abs(p.z) < origin ? p.z + float_scale * n.z : p_i.z);
}

/* Focused cosine-weighted cone sampling (max ~45 deg around `axis`) to minimize 1-2 spp
 * thickness variance on curved geometry while still capturing local geometric exit distance. */
float3 sample_cosine_hemisphere(float2 u, float3 axis)
{
  float r2 = saturate(u.x) * 0.5f;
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

/* Trace single inward ray query, accepting only back-facing triangles belonging to `object_id`. */
float trace_thickness_single(const accelerationStructure scene_as,
                             float3 P,
                             float3 Ng,
                             float3 ray_dir,
                             uint object_id_24,
                             float t_max)
{
  float3 ray_origin = offset_ray_robust(P, -Ng);

  rayQuery rq;
  /* Cull front faces to detect exit surface; force NoOpaque so candidate loop can filter by
   * instanceCustomIndex (same-object isolation). */
  uint ray_flags = gpu_RayFlagsCullFrontFacingTriangles | gpu_RayFlagsNoOpaque;

  rayQueryInitialize(rq, scene_as, ray_flags, 0xFFu, ray_origin, 1e-4f, ray_dir, t_max);

  while (rayQueryProceed(rq)) {
    if (rayQueryGetIntersectionType(rq, false) == gpu_RayQueryCandidateIntersectionTriangle) {
      uint hit_obj_id = rayQueryGetIntersectionInstanceCustomIndex(rq, false);
      if (hit_obj_id == object_id_24) {
        rayQueryConfirmIntersection(rq);
      }
    }
  }

  if (rayQueryGetIntersectionType(rq, true) != gpu_RayQueryCommittedIntersectionNone) {
    return max(rayQueryGetIntersectionT(rq, true), 1e-4f);
  }
  return t_max;
}

[[compute, local_size(8, 8)]]
void eval_main([[global_invocation_id]] const uint3 global_id,
               [[resource_table]] EvalResources &srt,
               [[resource_table]] const draw::View &views,
               [[resource_table]] const HiZ &hiz,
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

  constexpr float depth_bias = 2.4e-7f;
  float depth = texelFetch(hiz.hiz_tx, full_texel, 0).r;
  if (depth >= 1.0f) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const gbuffer::Layers gbuf = reader.read_layers(full_texel);
  if (!gbuf.header.has_subsurface() || !gbuf.header.use_object_id()) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const int flags = srt.rt_data.params0.z;
  const bool global_enabled = (flags & RT_THICKNESS_FLAG_GLOBAL_ENABLED) != 0;
  const bool force_override = (flags & RT_THICKNESS_FLAG_FORCE_OVERRIDE) != 0;
  const bool mat_rt_enabled = gbuf.header.use_rt_thickness();

  if (!mat_rt_enabled && !global_enabled) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  /* In AUTO mode, respect explicit small Slab thickness (e.g. Thin Wall / Material Output
   * Thickness in Slab mode). Native EEVEE default object bounds thickness uses Sphere mode. */
  if (!force_override) {
    Thickness orig_thickness = reader.read_thickness(gbuf.header, full_texel);
    if (orig_thickness.mode() == ThicknessMode::Slab && orig_thickness.value() > 0.0f &&
        orig_thickness.value() < srt.rt_data.params1.x)
    {
      imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
      return;
    }
  }

  /* Locate the Subsurface closure layer to retrieve world-space scattering radius. */
  float3 sss_radius = float3(0.0f);
  bool found_sss = false;
  uchar closure_len = gbuf.header.closure_len();
  for (uint i = 0u; i < 3u; i++) [[unroll]] {
    if (!found_sss && i < closure_len && gbuf.layer[i].type == CLOSURE_BSSRDF_BURLEY_ID) {
      sss_radius = to_closure_subsurface(gbuf.layer[i]).sss_radius;
      found_sss = true;
    }
  }

  if (!found_sss) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  float max_r = max(sss_radius.r, max(sss_radius.g, sss_radius.b));
  float t_max = min(max_r * srt.rt_data.params1.y, srt.rt_data.params1.x);
  if (t_max <= 1e-4f) {
    imageStore(srt.rt_thickness_raw_img, trace_texel, float4(-1.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 uv = (float2(full_texel) + 0.5f) / float2(full_extent);
  float3 P = view.point_screen_to_world(float3(uv, depth - depth_bias));
  float3 Ng = gbuf.header.geometry_normal(gbuf.surface_N());
  uint object_id_24 = reader.read_object_id(full_texel) & 0x00FFFFFFu;

  int spp = clamp(srt.rt_data.params0.x, 1, 4);
  int frame_idx = srt.rt_data.params0.w;

  float4 bn = util_tx.fetch(float2(trace_texel), UTIL_BLUE_NOISE_LAYER);
  float thickness_sum = 0.0f;

  for (int i = 0; i < spp; i++) {
    /* Golden-ratio / R2 sequence jitter over blue noise across samples and frames. */
    float sample_seq = float(frame_idx * spp + i);
    float2 u = fract(bn.xy + float2(0.7548776662f, 0.5698402909f) * sample_seq);
    float3 dir = sample_cosine_hemisphere(u, -Ng);

    float hit_d = trace_thickness_single(srt.scene_as, P, Ng, dir, object_id_24, t_max);
    /* Project oblique path length back onto approximate normal thickness to avoid grazing
     * overestimation on curved thin surfaces (ears, fingers, nose). */
    float cos_n = max(dot(dir, -Ng), 0.25f);
    thickness_sum += max(hit_d * cos_n, 1e-4f);
  }

  float avg_thickness = thickness_sum / float(spp);
  imageStore(srt.rt_thickness_raw_img, trace_texel, float4(avg_thickness));
}

}  // namespace eevee::rt_thickness

PipelineCompute eevee_rt_thickness_eval(eevee::rt_thickness::eval_main);
