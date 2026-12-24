/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Clean-Room 32-bit Visibility Bitmask Ambient Occlusion (VBAO)
 * based on Therrien et al. (2023) with finite thickness support.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "eevee_vbao_shared.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"

namespace eevee::vbao {

struct VBAOResources {
  [[uniform(VBAO_BUF_SLOT)]] const VBAOData &vbao_data;
  [[sampler(VBAO_RESOLVED_TEX_SLOT)]] const sampler2D vbao_resolved_tx;

  bool is_enabled() const
  {
    return vbao_data.flags.x != 0;
  }

  float ddgi_weight() const
  {
    return vbao_data.params0.w;
  }

  float sample_resolved(int2 texel) const
  {
    return texelFetch(vbao_resolved_tx, texel, 0).r;
  }
};

struct Trace {
  [[uniform(VBAO_BUF_SLOT)]] const VBAOData &vbao_data;
  [[image(0, write, SFLOAT_16)]] image2D vbao_raw_img;
};

/* R2 low-discrepancy blue-noise hash for slice angle & step jitter. */
float2 r2_noise(int2 pixel, int frame_index)
{
  const float2 a = float2(0.7548776662466927f, 0.5698402909980532f);
  float2 p = float2(pixel) + float2(float(frame_index & 63) * 5.588238f,
                                    float(frame_index & 63) * 1.414213f);
  return fract(float2(dot(p, float2(0.06711056f, 0.00583715f)) * 52.9829189f,
                      dot(p, a)));
}

/* Safe 32-bit visibility sector mask: guarantees shift amounts stay strictly in [0, 31]. */
uint sector_mask(float theta_low, float theta_high)
{
  float r0 = saturate(theta_low * M_1_PI + 0.5f);
  float r1 = saturate(theta_high * M_1_PI + 0.5f);
  if (r1 <= r0) {
    return 0u;
  }
  uint b0 = min(uint(floor(32.0f * r0)), 31u);
  uint count = clamp(uint(ceil(32.0f * (r1 - r0))), 0u, 32u - b0);
  if (count == 0u) {
    return 0u;
  }
  if (count >= 32u) {
    return 0xFFFFFFFFu;
  }
  return (((1u << count) - 1u) << b0);
}

[[compute, local_size(VBAO_GROUP_SIZE, VBAO_GROUP_SIZE)]]
void trace_main([[global_invocation_id]] const uint3 global_id,
                [[resource_table]] Trace &srt,
                [[resource_table]] const draw::View &views,
                [[resource_table]] const Uniform &uni,
                [[resource_table]] const HiZ &hiz,
                [[resource_table]] const ::gbuffer::Reader &reader)
{
  int2 trace_texel = int2(global_id.xy);
  int2 trace_extent = srt.vbao_data.extents.xy;
  if (any(greaterThanEqual(trace_texel, trace_extent))) {
    return;
  }

  int2 full_extent = srt.vbao_data.extents.zw;
  int scale = max(srt.vbao_data.params1.z, 1);
  int2 full_texel = min(trace_texel * scale + (scale >> 1), full_extent - 1);

  float depth = texelFetch(hiz.hiz_tx, full_texel, 0).r;
  if (depth >= 1.0f) {
    /* Sky / background: unoccluded. */
    imageStore(srt.vbao_raw_img, trace_texel, float4(1.0f));
    return;
  }

  const gbuffer::Layers gbuf = reader.read_layers(full_texel);
  if (gbuf.header.is_empty()) {
    imageStore(srt.vbao_raw_img, trace_texel, float4(1.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 uv = (float2(full_texel) + 0.5f) / float2(full_extent);
  float3 vP = view.point_screen_to_view(float3(uv, depth));
  float3 vV = view.view_incident_vector(vP);
  float3 wN = gbuf.surface_N();
  float3 vN = normalize(view.normal_world_to_view(wN));

  float intensity = srt.vbao_data.params0.x;
  float world_radius = srt.vbao_data.params0.y;
  float thickness = srt.vbao_data.params0.z;
  int slices = max(srt.vbao_data.params1.x, 2);
  int steps = max(srt.vbao_data.params1.y, 2);
  int frame_index = srt.vbao_data.params1.w;

  /* Project world radius to screen pixels and clamp to avoid cache thrashing up close.
   * Keep physical world_radius unchanged for distance falloff so perspective floors do not
   * exhibit screen-aligned hard brightness rectangles. */
  float3 vP_offset = vP + float3(world_radius, 0.0f, 0.0f);
  float2 uv_offset = view.point_view_to_screen(vP_offset).xy;
  float screen_radius_px = min(abs(uv_offset.x - uv.x) * float(full_extent.x), 256.0f);
  if (screen_radius_px < 1.5f) {
    imageStore(srt.vbao_raw_img, trace_texel, float4(1.0f));
    return;
  }

  float2 noise = r2_noise(trace_texel, frame_index);
  float2 inv_full_extent = 1.0f / float2(full_extent);
  float2 hiz_uv_scale = uni.uniform_buf.hiz.uv_scale;

  float ao_accum = 0.0f;
  float weight_accum = 0.0f;
  int half_slices = max(slices / 2, 1);
  constexpr float4 cos_weights = float4(0.0095061f, 0.0270951f, 0.0405571f, 0.0478421f);
  constexpr uint4 cos_masks = uint4(0xF000000Fu, 0x0F0000F0u, 0x00F00F00u, 0x000FF000u);

  for (int s = 0; s < half_slices; s++) {
    /* Evenly paired opposite slices to eliminate directional swimming. */
    float phi = M_PI * (float(s) + noise.x) / float(half_slices);
    float2 dir_2d = float2(cos(phi), sin(phi));

    float3 vB = normalize(cross(vV, float3(dir_2d, 0.0f)));
    float3 vT = cross(vB, vV);

    float3 n_proj = vN - vB * dot(vN, vB);
    float n_proj_len = length(n_proj);
    if (n_proj_len < 1e-4f) {
      continue;
    }
    n_proj /= n_proj_len;
    float n_angle = sign(dot(n_proj, vT)) * acos(clamp(dot(n_proj, vV), -1.0f, 1.0f));

    uint bitmask = 0u;
    float slice_occ_accum = 0.0f;

    for (int side = 0; side < 2; side++) {
      float side_sign = (side == 0) ? 1.0f : -1.0f;
      float2 march_dir = dir_2d * side_sign;

      for (int st = 0; st < steps; st++) {
        float t = (float(st) + 0.25f + 0.5f * noise.y) / float(steps);
        /* Quadratic step distribution concentrates samples near contact crevices. */
        float step_px = max(1.0f, t * t * screen_radius_px);
        float2 sample_uv = uv + march_dir * (step_px * inv_full_extent);

        if (any(lessThan(sample_uv, float2(0.0f))) || any(greaterThanEqual(sample_uv, float2(1.0f))))
        {
          continue;
        }

        /* Select Hi-Z mip level based on step distance for better texture cache locality. */
        float mip = clamp(floor(log2(max(step_px * 0.25f, 1.0f))), 0.0f, 4.0f);
        float sample_depth = textureLod(hiz.hiz_tx, sample_uv * hiz_uv_scale, mip).r;
        if (sample_depth >= 1.0f) {
          continue;
        }

        float3 sample_vP = view.point_screen_to_view(float3(sample_uv, sample_depth));
        float3 delta_front = sample_vP - vP;
        float dist_front = length(delta_front);
        if (dist_front < 1e-4f || dist_front >= world_radius) {
          continue;
        }

        /* Smooth quadratic distance falloff eliminates hard cutoff borders on floors/walls. */
        float dist_norm = dist_front / max(world_radius, 1e-4f);
        float falloff = saturate(1.0f - dist_norm * dist_norm);
        falloff *= falloff;

        /* Finite thickness back-face offset eliminates dark halos around thin geometry. */
        float3 delta_back = delta_front - vV * thickness;
        float dist_back = length(delta_back);

        float cos_front = clamp(dot(delta_front / dist_front, vV), -1.0f, 1.0f);
        float cos_back = clamp(dot(delta_back / max(dist_back, 1e-4f), vV), -1.0f, 1.0f);

        float theta_front = side_sign * acos(cos_front) - n_angle;
        float theta_back = side_sign * acos(cos_back) - n_angle;

        float theta_low = min(theta_front, theta_back);
        float theta_high = max(theta_front, theta_back);

        uint sample_mask = sector_mask(theta_low, theta_high);
        uint new_bits = sample_mask & (~bitmask);
        if (new_bits != 0u) {
          float delta_occ = dot(float4(bitCount(uint4(new_bits) & cos_masks)), cos_weights);
          slice_occ_accum += delta_occ * falloff;
          bitmask |= sample_mask;
        }
      }
    }

    /* Smooth distance-attenuated cosine-weighted visibility over the hemisphere. */
    float slice_visibility = saturate(1.0f - slice_occ_accum);
    ao_accum += slice_visibility * n_proj_len;
    weight_accum += n_proj_len;
  }

  float ao = (weight_accum > 1e-4f) ? saturate(ao_accum / weight_accum) : 1.0f;
  ao = (intensity > 0.0f) ? pow(ao, intensity) : 1.0f;
  imageStore(srt.vbao_raw_img, trace_texel, float4(ao));
}

}  // namespace eevee::vbao

PipelineCompute eevee_vbao_trace(eevee::vbao::trace_main);
