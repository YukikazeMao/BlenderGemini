/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hwrt_surface.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_velocity.bsl.hh"

namespace eevee::hwrt {

float3 diffuse_normal(const ::gbuffer::Reader &reader, int2 p)
{
  ::gbuffer::Layers layers = reader.read_layers(p);
  uchar count = layers.header.closure_len();
  float3 normal = float3(0.0f);
  for (int i = 0; i < 3; i++) [[unroll]] {
    if (i < count && layers.layer[i].type == CLOSURE_BSDF_DIFFUSE_ID) {
      normal = layers.layer[i].N;
    }
  }
  return normal;
}

struct DiffuseTrace {
  [[resource_table]] HitMaps maps;
  [[sampler(1)]] sampler2DDepth gi_depth_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2DArray gi_raw_img;
  [[push_constant]] const int2 gi_extent;
  [[push_constant]] const int gi_scale;
  [[push_constant]] const int gi_count;
  [[push_constant]] const int gi_lights;
  [[push_constant]] const int gi_sequence;
  [[push_constant]] const float gi_distance;
  [[push_constant]] const float gi_clamp;
  [[push_constant]] const bool gi_textured;
  [[push_constant]] const bool gi_repair;
};

[[compute, local_size(8, 8)]]
void gi_trace([[resource_table]] DiffuseTrace &srt,
              [[resource_table]] const ddgi::RayTrace &scene,
              [[resource_table]] const LightprobeSphereRenderData &spheres,
              [[resource_table]] const draw::View &views,
              [[resource_table]] const ::gbuffer::Reader &reader,
              [[global_invocation_id]] const uint3 global_id)
{
  int2 cell = int2(global_id.xy);
  if (any(greaterThanEqual(cell, imageSize(srt.gi_raw_img).xy))) {
    return;
  }
  /* Negative values are non-diffuse pixels. The resolve marks only unsupported
   * diffuse receivers with zero, so glossy silhouettes never pay for a ray. */
  if (srt.gi_repair && imageLoad(srt.gi_raw_img, int3(cell, 1)).w != 0.0f) {
    return;
  }
  int scale = srt.gi_scale;
  int2 start = cell * scale;
  int2 p = start;
  int code = 0;
  float3 N = float3(0.0f);
  /* Stratify within the 2x2 cell, but do not throw away a thin diffuse receiver
   * when the other three pixels are sky, chrome or transmission. */
  for (int j = 0; j < scale * scale; j++) {
    int phase = (srt.gi_sequence + j) & (scale * scale - 1);
    p = start + int2(phase & 1, phase >> 1);
    if (all(lessThan(p, srt.gi_extent))) {
      N = diffuse_normal(reader, p);
      if (dot(N, N) > 0.25f) {
        code = phase + 1;
        break;
      }
    }
  }
  if (code == 0) {
    imageStore(srt.gi_raw_img, int3(cell, 0), float4(0.0f));
    imageStore(srt.gi_raw_img, int3(cell, 1), float4(0.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(srt.gi_extent);
  float depth = reverse_z::read(texelFetch(srt.gi_depth_tx, p, 0).r);
  float3 P = view.point_screen_to_world(float3(uv, depth));
  float z = -view.depth_screen_to_view(depth);
  float footprint = 2.0f / max(abs(view.winmat[0][0]) * float(srt.gi_extent.x), 1e-5f);
  if (view.is_perspective()) {
    footprint *= z;
  }
  float4 light = float4(0.0f);
  uint ignored = 0u;
  int count = clamp(srt.gi_count, 1, 64);
  for (int i = 0; i < count; i++) {
    uint seq = uint(srt.gi_sequence);
    float2 u = diffuse_sample(uint2(cell), seq, i, count);
    float3 L = cosine_direction(N, u);
    uint3 seed = uint3(uint2(cell), seq * 65537u + uint(i) * 19u);
    light += gather_diffuse(scene, srt.maps, spheres, srt.gi_lights, srt.gi_textured, P, N,
                            L, srt.gi_distance, srt.gi_clamp, footprint, seed, ignored);
  }
  light /= float(count);
  light.a /= max(srt.gi_distance, 0.01f);
  imageStore(srt.gi_raw_img, int3(cell, 0), clamp(light, float4(-65000.0f), float4(65000.0f)));
  imageStore(srt.gi_raw_img, int3(cell, 1),
             float4(ddgi::oct_encode(N), min(z, 65000.0f), srt.gi_repair ? 0.5f : float(code)));
}

struct DiffuseResolve {
  [[sampler(0)]] sampler2DArray gi_raw_tx;
  [[sampler(1)]] sampler2DDepth gi_depth_tx;
  [[sampler(2)]] sampler2D gi_velocity_tx;
  [[sampler(3)]] sampler2DArray gi_previous_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray gi_resolved_img;
  [[push_constant]] const int gi_scale;
  [[push_constant]] const int gi_mode;
  [[push_constant]] const bool gi_history;
  [[push_constant]] const float4x4 gi_prev_projection;
  [[push_constant]] const float4 gi_prev_depth_row;
};

[[compute, local_size(8, 8)]]
void gi_resolve([[resource_table]] DiffuseResolve &srt,
                [[resource_table]] const draw::View &views,
                [[resource_table]] const ::gbuffer::Reader &reader,
                [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 extent = imageSize(srt.gi_resolved_img).xy;
  if (any(greaterThanEqual(p, extent))) {
    return;
  }
  const int scale = srt.gi_scale;
  int2 cell = p / scale;
  float3 N = diffuse_normal(reader, p);
  if (dot(N, N) < 0.25f) {
    imageStore(srt.gi_resolved_img, int3(p, 0), float4(0.0f));
    imageStore(srt.gi_resolved_img, int3(p, 1), float4(0.0f, 0.0f, 0.0f, -1.0f));
    return;
  }
  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(extent);
  float depth = reverse_z::read(texelFetch(srt.gi_depth_tx, p, 0).r);
  float z = -view.depth_screen_to_view(depth);
  float3 P = view.point_screen_to_world(float3(uv, depth));

  if (srt.gi_mode == 1 || srt.gi_mode == 2) {
    /* Unfiltered full-resolution reference and nearest half-resolution ablation. */
    float4 tap = texelFetch(srt.gi_raw_tx, int3(cell, 0), 0);
    imageStore(srt.gi_resolved_img, int3(p, 0), tap);
    imageStore(srt.gi_resolved_img, int3(p, 1), float4(ddgi::oct_encode(N), min(z, 65000.0f), 1.0f));
    return;
  }

  int2 size = textureSize(srt.gi_raw_tx, 0).xy;
  float weight = 0.0f;
  float4 sum = float4(0.0f);
  float3 lo = float3(65000.0f);
  float3 hi = float3(-65000.0f);
  /* A plane-distance check prevents bleeding between parallel opposing walls even
   * if their depth and view-space normal are similar. */
  float plane_width = max(0.0005f, min(0.01f, abs(z) * 0.001f));
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      int2 t = cell + int2(j, i);
      if (any(lessThan(t, int2(0))) || any(greaterThanEqual(t, size))) {
        continue;
      }
      float4 guide = texelFetch(srt.gi_raw_tx, int3(t, 1), 0);
      if (guide.w < 0.5f) {
        continue;
      }
      int phase = int(guide.w) - 1;
      int2 q = t * scale + int2(phase & 1, phase >> 1);
      float align = dot(ddgi::oct_decode(guide.xy), N);
      if (align < 0.80f) {
        continue;
      }
      float q_depth = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
      float2 q_uv = (float2(q) + 0.5f) / float2(extent);
      float3 Q = view.point_screen_to_world(float3(q_uv, q_depth));
      float plane = abs(dot(Q - P, N)) / plane_width;
      float2 d = float2(q - p) / float(scale);
      float w = exp2(-0.46f * dot(d, d) - 18.0f * (1.0f - align) - plane * plane);
      if (w < 0.002f) {
        continue;
      }
      float4 tap = texelFetch(srt.gi_raw_tx, int3(t, 0), 0);
      sum += tap * w;
      weight += w;
      lo = min(lo, tap.rgb);
      hi = max(hi, tap.rgb);
    }
  }
  float4 light = sum / max(weight, 1e-6f);
  float count = weight > 0.0f ? 1.0f : 0.0f;
  if (srt.gi_history && weight > 0.0f) {
    float4 clip = srt.gi_prev_projection * float4(P, 1.0f);
    float2 prev_uv = clip.xy / max(clip.w, 1e-8f) * 0.5f + 0.5f;
    if (all(equal(textureSize(srt.gi_velocity_tx, 0), extent))) {
      float4 v = texelFetch(srt.gi_velocity_tx, p, 0);
      if (v.x != VELOCITY_INVALID) {
        prev_uv = uv + velocity::unpack(v).xy;
      }
    }
    if (clip.w > 0.0f && all(greaterThanEqual(prev_uv, float2(0.0f))) &&
        all(lessThan(prev_uv, float2(1.0f)))) {
      int2 h = int2(prev_uv * float2(extent));
      float4 old = texelFetch(srt.gi_previous_tx, int3(h, 1), 0);
      float z_prev = dot(srt.gi_prev_depth_row, float4(P, 1.0f));
      if (old.w > 0.0f && dot(ddgi::oct_decode(old.xy), N) > 0.95f &&
          abs(old.z - z_prev) < max(0.001f, abs(z_prev) * 0.007f)) {
        float4 history = texelFetch(srt.gi_previous_tx, int3(h, 0), 0);
        float confidence = exp2(-5.0f * abs(history.a - light.a));
        count += min(old.w, 11.0f) * confidence;
        light.rgb = mix(clamp(history.rgb, lo, hi), light.rgb, 1.0f / count);
      }
    }
  }
  imageStore(srt.gi_resolved_img, int3(p, 0), light);
  imageStore(srt.gi_resolved_img, int3(p, 1), float4(ddgi::oct_encode(N), min(z, 65000.0f), count));
}

}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_gi_trace(eevee::hwrt::gi_trace);
PipelineCompute eevee_hwrt_gi_resolve(eevee::hwrt::gi_resolve);
