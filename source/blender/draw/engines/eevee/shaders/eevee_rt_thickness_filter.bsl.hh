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
#include "eevee_gbuffer_read.bsl.hh"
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
  [[sampler(1)]] const sampler2D rt_thickness_history_prev_tx;
  [[image(0, write, SFLOAT_16_16)]] image2D rt_thickness_history_curr_img;
  [[image(1, read_write, UNORM_16_16)]] image2DArray gbuf_normal_img;
};

[[compute, local_size(8, 8)]]
void filter_main([[global_invocation_id]] const uint3 global_id,
                 [[resource_table]] FilterResources &srt,
                 [[resource_table]] const draw::View &views,
                 [[resource_table]] const Uniform &uni,
                 [[resource_table]] const HiZ &hiz,
                 [[resource_table]] const ::gbuffer::Reader &reader)
{
  int2 texel = int2(global_id.xy);
  int2 full_extent = srt.rt_data.extents.zw;
  if (any(greaterThanEqual(texel, full_extent))) {
    return;
  }

  float depth = texelFetch(hiz.hiz_tx, texel, 0).r;
  if (depth >= 1.0f) {
    imageStore(srt.rt_thickness_history_curr_img, texel, float4(-1.0f, 1.0f, 0.0f, 0.0f));
    return;
  }

  const gbuffer::Header header = reader.read_header(texel);
  if (!header.has_subsurface() || !header.use_object_id()) {
    imageStore(srt.rt_thickness_history_curr_img, texel, float4(-1.0f, depth, 0.0f, 0.0f));
    return;
  }

  const int flags = srt.rt_data.params0.z;
  const bool global_enabled = (flags & RT_THICKNESS_FLAG_GLOBAL_ENABLED) != 0;
  const bool denoise_enabled = (flags & RT_THICKNESS_FLAG_DENOISE) != 0;
  const bool history_valid = (flags & RT_THICKNESS_FLAG_HISTORY_VALID) != 0;

  if (!header.use_rt_thickness() && !global_enabled) {
    imageStore(srt.rt_thickness_history_curr_img, texel, float4(-1.0f, depth, 0.0f, 0.0f));
    return;
  }

  const int scale = max(srt.rt_data.params0.y, 1);
  const int2 trace_extent = srt.rt_data.extents.xy;
  const int2 center_trace = clamp(texel / scale, int2(0), trace_extent - 1);

  uint center_obj_id = reader.read_object_id(texel);
  float3 center_N = gbuffer::normal_unpack(imageLoad(srt.gbuf_normal_img, int3(texel, 0)).rg);

  float filtered_thickness = -1.0f;

  if (!denoise_enabled && scale == 1) {
    filtered_thickness = texelFetch(srt.rt_thickness_raw_tx, center_trace, 0).r;
  }
  else {
    /* 3x3 edge-preserving joint bilateral filter (also acts as bilateral upsample for HALF res). */
    float sum_d = 0.0f;
    float sum_w = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        int2 sample_trace = clamp(center_trace + int2(dx, dy), int2(0), trace_extent - 1);
        float sample_d = texelFetch(srt.rt_thickness_raw_tx, sample_trace, 0).r;
        if (sample_d < 0.0f) {
          continue;
        }

        int2 sample_full = min(sample_trace * scale + (scale >> 1), full_extent - 1);
        uint sample_obj_id = reader.read_object_id(sample_full);
        if (sample_obj_id != center_obj_id) {
          continue;
        }

        float sample_depth = texelFetch(hiz.hiz_tx, sample_full, 0).r;
        float depth_diff = abs(sample_depth - depth);
        float w_depth = exp(-depth_diff * 400.0f);

        float3 sample_N = gbuffer::normal_unpack(
            imageLoad(srt.gbuf_normal_img, int3(sample_full, 0)).rg);
        float n_dot = saturate(dot(center_N, sample_N));
        float w_normal = pow(n_dot, 8.0f);

        float w_spatial = (dx == 0 && dy == 0) ? 1.0f : ((dx == 0 || dy == 0) ? 0.5f : 0.25f);
        float w = w_spatial * w_depth * w_normal;

        sum_d += sample_d * w;
        sum_w += w;
      }
    }

    if (sum_w > 1e-5f) {
      filtered_thickness = sum_d / sum_w;
    }
    else {
      filtered_thickness = texelFetch(srt.rt_thickness_raw_tx, center_trace, 0).r;
    }
  }

  if (filtered_thickness < 0.0f) {
    imageStore(srt.rt_thickness_history_curr_img, texel, float4(-1.0f, depth, 0.0f, 0.0f));
    return;
  }

  /* Lightweight temporal EMA with depth-based disocclusion rejection. */
  if (denoise_enabled && history_valid) {
    const ViewMatrices view = views.get(0);
    float2 uv = (float2(texel) + 0.5f) / float2(full_extent);
    float3 P = view.point_screen_to_world(float3(uv, depth));

    float4 prev_clip = srt.rt_data.prev_persmat * float4(P, 1.0f);
    if (prev_clip.w > 1e-6f) {
      float3 prev_ndc = prev_clip.xyz / prev_clip.w;
      float2 prev_uv = prev_ndc.xy * 0.5f + 0.5f;
      if (all(greaterThanEqual(prev_uv, float2(0.0f))) &&
          all(lessThanEqual(prev_uv, float2(1.0f))))
      {
        int2 prev_texel = clamp(int2(prev_uv * float2(full_extent)), int2(0), full_extent - 1);
        float2 prev_hist = texelFetch(srt.rt_thickness_history_prev_tx, prev_texel, 0).rg;
        float prev_d = prev_hist.x;
        float prev_depth = prev_hist.y;
        float expected_prev_depth = prev_ndc.z * 0.5f + 0.5f;
        if (prev_d >= 0.0f && abs(prev_depth - expected_prev_depth) < 0.005f) {
          float alpha = srt.rt_data.params1.z;
          filtered_thickness = mix(prev_d, filtered_thickness, alpha);
        }
      }
    }
  }

  filtered_thickness = max(filtered_thickness, 1e-4f);
  imageStore(
      srt.rt_thickness_history_curr_img, texel, float4(filtered_thickness, depth, 0.0f, 0.0f));

  /* Write stabilized RT thickness directly into G-Buffer additional data layer (Slab mode). */
  uchar data_layer = uni.pipeline_buf.gbuffer_additional_data_layer_id;
  float2 data_packed = imageLoad(srt.gbuf_normal_img, int3(texel, int(data_layer))).rg;
  data_packed.x = gbuffer::thickness_pack(Thickness::from(filtered_thickness, ThicknessMode::Slab));
  imageStore(srt.gbuf_normal_img, int3(texel, int(data_layer)), float4(data_packed, 0.0f, 0.0f));
}

}  // namespace eevee::rt_thickness

PipelineCompute eevee_rt_thickness_filter(eevee::rt_thickness::filter_main);
