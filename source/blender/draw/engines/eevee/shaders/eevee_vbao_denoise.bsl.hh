/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Temporal variance-clamped accumulation and joint bilateral upsampling / filtering for VBAO.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_vbao_shared.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"

namespace eevee::vbao {

struct Temporal {
  [[uniform(VBAO_BUF_SLOT)]] const VBAOData &vbao_data;
  [[sampler(0)]] const sampler2D vbao_raw_tx;
  [[sampler(1)]] const sampler2D vbao_history_prev_tx;
  [[image(0, write, SFLOAT_16)]] image2D vbao_history_curr_img;
};

[[compute, local_size(VBAO_GROUP_SIZE, VBAO_GROUP_SIZE)]]
void temporal_main([[global_invocation_id]] const uint3 global_id,
                   [[resource_table]] Temporal &srt,
                   [[resource_table]] const draw::View &views,
                   [[resource_table]] const HiZ &hiz,
                   [[resource_table]] const ::gbuffer::Reader &reader)
{
  int2 texel = int2(global_id.xy);
  int2 trace_extent = srt.vbao_data.extents.xy;
  if (any(greaterThanEqual(texel, trace_extent))) {
    return;
  }

  float current_ao = texelFetch(srt.vbao_raw_tx, texel, 0).r;

  if (srt.vbao_data.history_flags.x == 0) {
    imageStore(srt.vbao_history_curr_img, texel, float4(current_ao));
    return;
  }

  int2 full_extent = srt.vbao_data.extents.zw;
  int scale = max(srt.vbao_data.params1.z, 1);
  int2 full_texel = min(texel * scale + (scale >> 1), full_extent - 1);

  float depth = texelFetch(hiz.hiz_tx, full_texel, 0).r;
  if (depth >= 1.0f) {
    imageStore(srt.vbao_history_curr_img, texel, float4(1.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 uv = (float2(full_texel) + 0.5f) / float2(full_extent);
  float3 world_P = view.point_screen_to_world(float3(uv, depth));

  /* Reproject world position using previous frame's view-projection matrix. */
  float4 prev_clip = srt.vbao_data.history_persmat * float4(world_P, 1.0f);
  if (prev_clip.w <= 1e-5f) {
    imageStore(srt.vbao_history_curr_img, texel, float4(current_ao));
    return;
  }
  float2 prev_uv = (prev_clip.xy / prev_clip.w) * 0.5f + 0.5f;
  if (any(lessThan(prev_uv, float2(0.0f))) || any(greaterThanEqual(prev_uv, float2(1.0f)))) {
    imageStore(srt.vbao_history_curr_img, texel, float4(current_ao));
    return;
  }

  /* 3x3 neighborhood variance clamping (mean +/- 1.25 * sigma). */
  float m1 = 0.0f;
  float m2 = 0.0f;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      int2 nb = clamp(texel + int2(dx, dy), int2(0), trace_extent - 1);
      float s = texelFetch(srt.vbao_raw_tx, nb, 0).r;
      m1 += s;
      m2 += s * s;
    }
  }
  float mean = m1 / 9.0f;
  float variance = max(m2 / 9.0f - mean * mean, 0.0f);
  float sigma = sqrt(variance);
  float clamp_min = saturate(mean - 1.25f * sigma);
  float clamp_max = saturate(mean + 1.25f * sigma);

  float history_ao = textureLod(srt.vbao_history_prev_tx, prev_uv, 0.0f).r;
  history_ao = clamp(history_ao, clamp_min, clamp_max);

  float blended = mix(current_ao, history_ao, 0.85f);
  imageStore(srt.vbao_history_curr_img, texel, float4(saturate(blended)));
}

struct Resolve {
  [[uniform(VBAO_BUF_SLOT)]] const VBAOData &vbao_data;
  [[sampler(0)]] const sampler2D vbao_input_tx;
  [[image(0, write, SFLOAT_16)]] image2D vbao_resolved_img;
};

[[compute, local_size(VBAO_GROUP_SIZE, VBAO_GROUP_SIZE)]]
void resolve_main([[global_invocation_id]] const uint3 global_id,
                  [[resource_table]] Resolve &srt,
                  [[resource_table]] const draw::View &views,
                  [[resource_table]] const HiZ &hiz,
                  [[resource_table]] const ::gbuffer::Reader &reader)
{
  int2 full_texel = int2(global_id.xy);
  int2 full_extent = srt.vbao_data.extents.zw;
  if (any(greaterThanEqual(full_texel, full_extent))) {
    return;
  }

  float center_depth = texelFetch(hiz.hiz_tx, full_texel, 0).r;
  if (center_depth >= 1.0f) {
    imageStore(srt.vbao_resolved_img, full_texel, float4(1.0f));
    return;
  }

  int2 trace_extent = srt.vbao_data.extents.xy;
  int scale = max(srt.vbao_data.params1.z, 1);
  bool use_denoise = (srt.vbao_data.flags.y != 0);

  if (scale == 1 && !use_denoise) {
    float raw_ao = texelFetch(srt.vbao_input_tx, full_texel, 0).r;
    imageStore(srt.vbao_resolved_img, full_texel, float4(saturate(raw_ao)));
    return;
  }

  const gbuffer::Layers center_gbuf = reader.read_layers(full_texel);
  if (center_gbuf.header.is_empty()) {
    imageStore(srt.vbao_resolved_img, full_texel, float4(1.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 center_uv = (float2(full_texel) + 0.5f) / float2(full_extent);
  float center_z = view.point_screen_to_view(float3(center_uv, center_depth)).z;
  float3 center_N = center_gbuf.surface_N();

  float sum_ao = 0.0f;
  float sum_w = 0.0f;

  if (scale > 1) {
    /* 4-tap joint bilateral upsampling from half-res to full-res. */
    float2 trace_coord = (float2(full_texel) + 0.5f) / float(scale) - 0.5f;
    int2 base = int2(floor(trace_coord));
    float2 f = saturate(trace_coord - float2(base));

    for (int dy = 0; dy <= 1; dy++) {
      for (int dx = 0; dx <= 1; dx++) {
        int2 tap = clamp(base + int2(dx, dy), int2(0), trace_extent - 1);
        int2 tap_full = min(tap * scale + (scale >> 1), full_extent - 1);

        float tap_depth = texelFetch(hiz.hiz_tx, tap_full, 0).r;
        if (tap_depth >= 1.0f) {
          continue;
        }
        float2 tap_uv = (float2(tap_full) + 0.5f) / float2(full_extent);
        float tap_z = view.point_screen_to_view(float3(tap_uv, tap_depth)).z;
        float3 tap_N = reader.read_layers(tap_full).surface_N();

        float w_bilin = ((dx == 0) ? (1.0f - f.x) : f.x) * ((dy == 0) ? (1.0f - f.y) : f.y);
        float z_diff = abs(tap_z - center_z) / max(abs(center_z), 0.1f);
        float w_depth = exp(-z_diff * 20.0f);
        float w_normal = pow(saturate(dot(center_N, tap_N)), 8.0f);
        float w = w_bilin * w_depth * w_normal + 1e-5f;

        float ao_val = texelFetch(srt.vbao_input_tx, tap, 0).r;
        sum_ao += ao_val * w;
        sum_w += w;
      }
    }
  }
  else {
    /* 3x3 edge-preserving joint bilateral filter at full resolution. */
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        int2 tap = clamp(full_texel + int2(dx, dy), int2(0), full_extent - 1);
        float tap_depth = texelFetch(hiz.hiz_tx, tap, 0).r;
        if (tap_depth >= 1.0f) {
          continue;
        }
        float2 tap_uv = (float2(tap) + 0.5f) / float2(full_extent);
        float tap_z = view.point_screen_to_view(float3(tap_uv, tap_depth)).z;
        float3 tap_N = reader.read_layers(tap).surface_N();

        float w_spatial = (dx == 0 && dy == 0) ? 1.0f : ((dx == 0 || dy == 0) ? 0.5f : 0.25f);
        float z_diff = abs(tap_z - center_z) / max(abs(center_z), 0.1f);
        float w_depth = exp(-z_diff * 20.0f);
        float w_normal = pow(saturate(dot(center_N, tap_N)), 8.0f);
        float w = w_spatial * w_depth * w_normal;

        float ao_val = texelFetch(srt.vbao_input_tx, tap, 0).r;
        sum_ao += ao_val * w;
        sum_w += w;
      }
    }
  }

  float resolved_ao = (sum_w > 1e-5f) ? (sum_ao / sum_w) : 1.0f;
  imageStore(srt.vbao_resolved_img, full_texel, float4(saturate(resolved_ao)));
}

}  // namespace eevee::vbao

PipelineCompute eevee_vbao_temporal(eevee::vbao::temporal_main);
PipelineCompute eevee_vbao_resolve(eevee::vbao::resolve_main);
