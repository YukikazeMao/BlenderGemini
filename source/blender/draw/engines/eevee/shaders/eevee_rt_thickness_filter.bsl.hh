/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Joint Bilateral Filtering / Upsampling + Lightweight Temporal EMA for RT Thickness.
 *
 * Writes the stabilized thickness directly back into the G-Buffer additional data layer
 * (ThicknessMode::Slab) so Deferred Lighting and Lightprobes consume it with zero extra overhead.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_gbuffer_types.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_rt_thickness_shared.hh"
#include "eevee_thickness_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"

namespace eevee::rt_thickness {

struct FilterResources {
  [[uniform(RT_THICKNESS_BUF_SLOT)]] const RTThicknessData &rt_data;
  [[sampler(0)]] const sampler2D rt_thickness_raw_tx;
  [[sampler(1)]] const usampler2D rt_thickness_history_prev_tx;
  [[sampler(2)]] const usampler2DArray gbuf_header_tx;
  [[image(0, write, UINT_32_32)]] uimage2D rt_thickness_history_curr_img;
  [[image(1, read_write, UNORM_16_16)]] image2DArray gbuf_normal_img;
};

[[compute, local_size(8, 8)]]
void filter_main([[global_invocation_id]] const uint3 global_id,
                 [[resource_table]] FilterResources &srt,
                 [[resource_table]] const draw::View &views,
                 [[resource_table]] const Uniform &uni,
                 [[resource_table]] const HiZ &hiz)
{
  int2 texel = int2(global_id.xy);
  int2 full_extent = srt.rt_data.extents.zw;
  if (any(greaterThanEqual(texel, full_extent))) {
    return;
  }

  const int flags = srt.rt_data.params0.z;
  const bool write_history = (flags & RT_THICKNESS_FLAG_WRITE_HISTORY) != 0;
  if (write_history) {
    imageStore(srt.rt_thickness_history_curr_img, texel, uint4(0u));
  }

  float depth = texelFetch(hiz.hiz_tx, texel, 0).r;
  if (depth >= 1.0f) {
    return;
  }

  const gbuffer::Header header = gbuffer::Header::from_data(
      texelFetch(srt.gbuf_header_tx, int3(texel, 0), 0).r);
  if (!header.has_subsurface() || !header.use_object_id()) {
    return;
  }

  const bool global_enabled = (flags & RT_THICKNESS_FLAG_GLOBAL_ENABLED) != 0;
  const bool force_override = (flags & RT_THICKNESS_FLAG_FORCE_OVERRIDE) != 0;
  const bool denoise_enabled = (flags & RT_THICKNESS_FLAG_DENOISE) != 0;
  const bool history_valid = (flags & RT_THICKNESS_FLAG_HISTORY_VALID) != 0;

  if (!header.rt_thickness_allowed(global_enabled, force_override)) {
    return;
  }

  uchar data_layer = uni.pipeline_buf.gbuffer_additional_data_layer_id;
  if (data_layer == 0u) {
    return;
  }

  float2 data_packed = imageLoad(srt.gbuf_normal_img, int3(texel, int(data_layer))).rg;
  if (data_packed.y > 0.0f) {
    return;
  }

  const int scale = max(srt.rt_data.params0.y, 1);
  const int2 trace_extent = srt.rt_data.extents.xy;
  const int2 center_trace = clamp(texel / scale, int2(0), trace_extent - 1);

  uint center_obj_id = texelFetch(srt.gbuf_header_tx, int3(texel, 1), 0).r;
  if (center_obj_id > RT_THICKNESS_MAX_OBJECT_ID) {
    return;
  }
  float3 center_N = gbuffer::normal_unpack(imageLoad(srt.gbuf_normal_img, int3(texel, 0)).rg);
  const ViewMatrices view = views.get(0);
  const float linear_depth = max(-view.depth_screen_to_view(depth), 1e-4f);
  const float center_sample = texelFetch(srt.rt_thickness_raw_tx, center_trace, 0).r;

  /* A full-resolution miss is authoritative. At half resolution the nearest ray can
   * belong to a different surface, so rely on the depth, ID and normal guides. */
  if (scale == 1 && center_sample <= 0.0f) {
    return;
  }
  float filtered_thickness = center_sample;
  float min_thickness = center_sample;
  float max_thickness = center_sample;

  if (denoise_enabled || scale != 1) {
    /* 3x3 edge-preserving joint bilateral filter (also acts as bilateral upsample for HALF res). */
    float sum_d = 0.0f;
    float sum_w = 0.0f;
    min_thickness = srt.rt_data.params1.x;
    max_thickness = 0.0f;
    const float depth_tolerance = max(linear_depth * 0.01f, 0.001f);

    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        int2 sample_trace = center_trace + int2(dx, dy);
        if (any(lessThan(sample_trace, int2(0))) ||
            any(greaterThanEqual(sample_trace, trace_extent)))
        {
          continue;
        }
        float sample_d = texelFetch(srt.rt_thickness_raw_tx, sample_trace, 0).r;
        if (sample_d <= 0.0f) {
          continue;
        }

        int2 sample_full = min(sample_trace * scale + (scale >> 1), full_extent - 1);
        uint sample_obj_id = texelFetch(srt.gbuf_header_tx, int3(sample_full, 1), 0).r;
        if (sample_obj_id != center_obj_id) {
          continue;
        }

        float sample_depth = texelFetch(hiz.hiz_tx, sample_full, 0).r;
        float depth_diff = abs(-view.depth_screen_to_view(sample_depth) - linear_depth);
        float w_depth = 1.0f - smoothstep(0.0f, depth_tolerance, depth_diff);

        float3 sample_N = gbuffer::normal_unpack(
            imageLoad(srt.gbuf_normal_img, int3(sample_full, 0)).rg);
        float n_dot = saturate(dot(center_N, sample_N));
        float w_normal = smoothstep(0.8f, 1.0f, n_dot);

        float2 delta = float2(sample_full - texel) / float(scale);
        float w_spatial = exp2(-dot(delta, delta));
        float w = w_spatial * w_depth * w_normal;
        if (scale == 1) {
          /* Avoid borrowing a very different thickness from a nearby bend of the same mesh. */
          float relative_change = abs(sample_d - center_sample) / center_sample;
          w *= 1.0f - smoothstep(0.15f, 0.5f, relative_change);
        }
        if (w <= 1e-4f) {
          continue;
        }

        sum_d += sample_d * w;
        sum_w += w;
        min_thickness = min(min_thickness, sample_d);
        max_thickness = max(max_thickness, sample_d);
      }
    }

    if (sum_w > 1e-4f) {
      filtered_thickness = sum_d / sum_w;
    }
    else {
      return;
    }
  }

  /* Geometry changes invalidate the layer history on the CPU. Reproject camera motion in
   * the previous view, and reject disocclusions by depth and drawing resource ID. */
  if (denoise_enabled && history_valid) {
    float2 uv = (float2(texel) + 0.5f) / float2(full_extent);
    float3 P = view.point_screen_to_world(float3(uv, depth));
    float4 prev_clip = srt.rt_data.prev_persmat * float4(P, 1.0f);
    if (prev_clip.w > 1e-6f) {
      float3 prev_ndc = prev_clip.xyz / prev_clip.w;
      float2 prev_uv = prev_ndc.xy * 0.5f + 0.5f;
      if (all(greaterThanEqual(prev_uv, float2(0.0f))) &&
          all(lessThan(prev_uv, float2(1.0f))))
      {
        int2 prev_texel = clamp(int2(prev_uv * float2(full_extent)), int2(0), full_extent - 1);
        uint2 history_sample = texelFetch(srt.rt_thickness_history_prev_tx, prev_texel, 0).rg;
        float2 prev_hist = unpackHalf2x16(history_sample.x);
        float expected_depth = -(srt.rt_data.prev_viewmat * float4(P, 1.0f)).z;
        if (history_sample.y == center_obj_id + 1u && prev_hist.x > 0.0f && expected_depth > 0.0f &&
            abs(prev_hist.y - log2(expected_depth)) < 0.036f)
        {
          float alpha = srt.rt_data.params1.z;
          float prev_d = clamp(prev_hist.x, min_thickness, max_thickness);
          filtered_thickness = mix(prev_d, filtered_thickness, alpha);
        }
      }
    }
  }

  filtered_thickness = max(filtered_thickness, 2e-5f);
  if (write_history) {
    uint encoded = packHalf2x16(float2(filtered_thickness, log2(linear_depth)));
    imageStore(srt.rt_thickness_history_curr_img, texel, uint4(encoded, center_obj_id + 1u, 0u, 0u));
  }

  /* The second component carries only valid RT SSS thickness. Keep the native thickness
   * in the first component for refraction and for the shadow-thickness fallback. */
  data_packed.y = gbuffer::thickness_pack(Thickness::from(filtered_thickness, ThicknessMode::Sphere));
  imageStore(srt.gbuf_normal_img, int3(texel, int(data_layer)), float4(data_packed, 0.0f, 0.0f));
}

}  // namespace eevee::rt_thickness

PipelineCompute eevee_rt_thickness_filter(eevee::rt_thickness::filter_main);
