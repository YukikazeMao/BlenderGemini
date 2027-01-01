/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_hwrt_shadow_lib.bsl.hh"
#include "eevee_utility_tx.bsl.hh"
#include "eevee_velocity.bsl.hh"
#include "gpu_shader_shared_exponent.bsl.hh"

namespace eevee::hwrt {

bool u_inside(int2 p, int2 extent)
{
  return all(greaterThanEqual(p, int2(0))) && all(lessThan(p, extent));
}

float3 u_normal(uint4 guide)
{
  return ddgi::oct_decode(unpackSnorm2x16(guide.y));
}

float3 u_position(const ViewMatrices &view, int2 p, int2 extent, uint4 guide)
{
  float depth = view.depth_view_to_screen(-uintBitsToFloat(guide.x));
  return view.point_screen_to_world(float3((float2(p) + 0.5f) / float2(extent), depth));
}

int2 u_tap(uint2 link, int i)
{
  return int2(int(link.x & 65535u), int(link.x >> 16u)) - 1 + int2(i & 1, i >> 1);
}

struct UGeometry {
  [[storage(7, read)]] const uint4 (&u_receivers)[];
  [[sampler(0)]] sampler2DDepth u_depth_tx;
  [[sampler(1)]] sampler2D u_motion_tx;
  [[sampler(2)]] usampler2D u_old_tx;
  [[image(0, write, UINT_32_32_32_32)]] uimage2D u_geom_img;
  [[image(1, write, UINT_32_32)]] uimage2D u_links_img;
  [[push_constant]] const float4x4 u_prev_vp;
  [[push_constant]] const float4x4 u_prev_inverse;
  [[push_constant]] const float4 u_prev_depth;
  [[push_constant]] const float4 u_prev_z;
  [[push_constant]] const bool u_reuse;
  [[push_constant]] const bool u_dirty;
  [[push_constant]] const bool u_frame_motion;
  [[push_constant]] const bool u_covector;
  [[push_constant]] const float3 u_bbox_min;
  [[push_constant]] const float3 u_bbox_max;
};

/* One link per receiver, shared by the two continuous lighting estimators. It
 * describes four individually validated taps, never an interpolated reservoir.
 * When no tap survives, x holds the rejection mask instead of a coordinate. */
[[compute, local_size(8, 8)]]
void u_geom([[resource_table]] UGeometry &srt,
            [[resource_table]] const draw::View &views,
            [[resource_table]] const ::gbuffer::Reader &reader,
            [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.u_geom_img);
  if (!u_inside(p, size)) {
    return;
  }
  ::gbuffer::Header header = reader.read_header(p);
  const ViewMatrices view = views.get(0);
  float depth = reverse_z::read(texelFetch(srt.u_depth_tx, p, 0).x);
  float z = -view.depth_screen_to_view(depth);
  uint4 guide = uint4(0u);
  uint motion_offset = 0u;
  if (!header.is_empty() && header.closure_len() > 0 && z > 0.0f && z < 1.0e16f) {
    uint id = header.use_object_id() ? reader.read_object_id(p) : 0u;
    uint2 key = uint2(0u);
    if (id > 0u && id < srt.u_receivers[0].x) {
      uint4 descriptor = srt.u_receivers[id];
      key = descriptor.xy;
      motion_offset = descriptor.z;
    }
    ::gbuffer::Layers layers = reader.read_layers(p);
    float3 N = header.geometry_normal(layers.surface_N());
    guide = uint4(floatBitsToUint(z), packSnorm2x16(ddgi::oct_encode(N)), key.x,
                  key.y * 2654435761u ^ (header.raw() & 4095u));
  }
  imageStore(srt.u_geom_img, p, guide);
  if (any(notEqual(imageSize(srt.u_links_img), size))) {
    return;
  }
  if (!srt.u_reuse || guide.z == 0u) {
    imageStore(srt.u_links_img, p, uint4(!srt.u_reuse ? 1u : 2u, 0u, 0u, 0u));
    return;
  }
  float2 uv = (float2(p) + 0.5f) / float2(size);
  float3 P = view.point_screen_to_world(float3(uv, depth));
  float3 N = u_normal(guide);
  const bool rigid = srt.u_dirty && motion_offset >= srt.u_receivers[0].x &&
                     motion_offset + 3u <= srt.u_receivers[0].y;
  if (rigid) {
    float4 a = uintBitsToFloat(srt.u_receivers[motion_offset]);
    float4 b = uintBitsToFloat(srt.u_receivers[motion_offset + 1u]);
    float4 c = uintBitsToFloat(srt.u_receivers[motion_offset + 2u]);
    float4 target = float4(P, 1.0f);
    P = float3(dot(a, target), dot(b, target), dot(c, target));
    if (srt.u_covector) {
      /* Rows of the cofactor matrix. A^-T N has the sign of det(A).
       * Reject collapsed or ill-conditioned transforms before normalizing. */
      float3 bc = cross(b.xyz, c.xyz);
      float3 ca = cross(c.xyz, a.xyz);
      float3 ab = cross(a.xyz, b.xyz);
      float det = dot(a.xyz, bc);
      float3 v = float3(dot(bc, N), dot(ca, N), dot(ab, N));
      float scale = max(length(a.xyz), max(length(b.xyz), length(c.xyz)));
      if (!(abs(det) > 1.0e-6f * scale * scale * scale) ||
          !(dot(v, v) > 1.0e-24f && dot(v, v) < 1.0e30f)) {
        imageStore(srt.u_links_img, p, uint4(512u, 0u, 0u, 0u));
        return;
      }
      N = normalize(v) * sign(det);
    }
    else {
      N = normalize(float3(dot(a.xyz, N), dot(b.xyz, N), dot(c.xyz, N)));
    }
  }
  float4 clip = srt.u_prev_vp * float4(P, 1.0f);
  float2 projected = (clip.xy / max(1.0e-8f, clip.w)) * 0.5f + 0.5f;
  float expected = dot(srt.u_prev_depth, float4(P, 1.0f));
  uint reason = 0u;
  if (!rigid && srt.u_dirty && all(greaterThanEqual(P, srt.u_bbox_min)) &&
      all(lessThanEqual(P, srt.u_bbox_max))) {
    reason |= 256u;
  }
  if (clip.w <= 0.0f || expected <= 0.0f || any(lessThan(projected, float2(0.0f))) ||
      any(greaterThanEqual(projected, float2(1.0f)))) {
    reason |= 4u;
  }
  /* Validate raster velocity against the old 3D point. A missing vector on
   * a static surface means camera motion is resolved by projection. Do not
   * add that motion twice. Unmodelled swept receivers were rejected above. */
  if (srt.u_frame_motion && all(equal(textureSize(srt.u_motion_tx, 0), size))) {
    float4 v = texelFetch(srt.u_motion_tx, p, 0);
    if (v.x != VELOCITY_INVALID) {
      float2 prev_uv = uv + velocity::unpack(v).xy;
      if (length((prev_uv - projected) * float2(size)) > 2.5f) {
        reason |= 8u;
      }
    }
  }
  if (reason != 0u) {
    imageStore(srt.u_links_img, p, uint4(reason, 0u, 0u, 0u));
    return;
  }
  float2 coord = projected * float2(size) - 0.5f;
  float2 f = fract(coord);
  int2 base = int2(floor(coord));
  float4 taps = float4(0.0f);
  for (int i = 0; i < 4; i++) {
    int2 offset = int2(i & 1, i >> 1);
    int2 q = base + offset;
    if (!u_inside(q, size)) {
      reason |= 4u;
      continue;
    }
    uint4 old = texelFetch(srt.u_old_tx, q, 0);
    if (old.z != guide.z || old.w != guide.w) {
      reason |= 16u;
      continue;
    }
    float3 M = u_normal(old);
    float a = dot(M, N);
    float d = uintBitsToFloat(old.x);
    if (a < 0.94f || abs(d - expected) > max(0.003f, expected * 0.016f)) {
      reason |= a < 0.94f ? 32u : 64u;
      continue;
    }
    float2 ndc = (float2(q) + 0.5f) * (2.0f / float2(size)) - 1.0f;
    float2 zw = srt.u_prev_z.xy * d + srt.u_prev_z.zw;
    float4 world = srt.u_prev_inverse * float4(ndc * zw.y, zw);
    float3 delta = world.xyz / max(world.w, 1.0e-8f) - P;
    float plane = max(abs(dot(delta, N)), abs(dot(delta, M))) /
                  clamp(expected * 0.0012f, 0.0006f, 0.018f);
    float2 w = 1.0f - abs(float2(offset) - f);
    taps[i] = w.x * w.y * exp2(-plane * plane - 8.0f * (1.0f - a));
  }
  bool enough = dot(taps, float4(1.0f)) >= 0.12f;
  uint xy = uint(base.x + 1) | (uint(base.y + 1) << 16u);
  imageStore(srt.u_links_img, p, uint4(enough ? xy : reason | 128u,
                                      enough ? packUnorm4x8(taps) : 0u, 0u, 0u));
}


float u_y(float3 c)
{
  return dot(c, float3(0.2722f, 0.6741f, 0.0537f));
}

/* Joint support in both tangent planes. Distance is in world units. */
float u_support(const ViewMatrices &view, float3 P, uint4 center, uint4 other,
                int2 q, int2 extent, float width)
{
  if (other.x == 0u || center.z != other.z || center.w != other.w) {
    return 0.0f;
  }
  float3 N = u_normal(center);
  float3 M = u_normal(other);
  float a = dot(N, M);
  if (a < 0.82f) {
    return 0.0f;
  }
  float3 delta = u_position(view, q, extent, other) - P;
  float d = max(abs(dot(delta, N)), abs(dot(delta, M))) / width;
  return exp2(-d * d - 14.0f * (1.0f - a));
}

struct UTemporal {
  [[sampler(0)]] sampler2DArray u_raw_tx;
  [[sampler(1)]] usampler2D u_guide_tx;
  [[sampler(2)]] usampler2D u_links_tx;
  [[sampler(3)]] sampler2DArray u_history_tx;
  [[sampler(4)]] sampler2D u_prev_moments_tx;
  [[image(1, write, SFLOAT_32_32)]] image2D u_moments_img;
  [[push_constant]] const bool u_moments;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray u_current_img;
  [[push_constant]] const bool u_reuse_gi;
  [[push_constant]] const bool u_fast;
  [[push_constant]] const bool u_outliers;
  [[push_constant]] const bool u_local_change;
  [[push_constant]] const int u_response;
  [[push_constant]] const float3 u_swept_min;
  [[push_constant]] const float3 u_swept_max;
  [[push_constant]] const bool u_fix;
};

[[compute, local_size(8, 8)]]
void u_temporal([[resource_table]] UTemporal &srt,
                [[resource_table]] const draw::View &views,
                [[global_invocation_id]] const uint3 global_id)
{
  const ViewMatrices view = views.get(0);
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.u_current_img).xy;
  if (!u_inside(p, size)) {
    return;
  }
  float4 raw = texelFetch(srt.u_raw_tx, int3(p, 0), 0);
  float4 info = texelFetch(srt.u_raw_tx, int3(p, 1), 0);
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  if (info.w < 0.0f || guide.x == 0u) {
    imageStore(srt.u_current_img, int3(p, 0), raw);
    imageStore(srt.u_current_img, int3(p, 1), info);
    imageStore(srt.u_current_img, int3(p, 2), float4(raw.rgb, 0.0f));
    if (srt.u_moments) {
      imageStore(srt.u_moments_img, p, float4(0.0f));
    }
    return;
  }
  float3 P = u_position(view, p, size, guide);
  float3 N = ddgi::oct_decode(info.xy);
  float width = clamp(uintBitsToFloat(guide.x) * 0.0015f, 0.0006f, 0.015f);
  float4 sum = float4(0.0f);
  const bool unified = srt.u_response == 5;
  float square_sum = 0.0f;
  float norm = 0.0f;
  float3 lo = float3(65000.0f);
  float3 hi = float3(-65000.0f);
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      /* Adjacent pixels in the half-rate resolve often share the same
       * ray. Gather one independent cell away, with the same plane/ID gate. */
      int2 q = p + int2(i, j) * (unified ? 2 : 1);
      if ((i == 0 && j == 0) || !u_inside(q, size)) {
        continue;
      }
      float4 h = texelFetch(srt.u_raw_tx, int3(q, 1), 0);
      if (h.w <= 0.0f || dot(N, ddgi::oct_decode(h.xy)) < 0.90f) {
        continue;
      }
      uint4 other = texelFetch(srt.u_guide_tx, q, 0);
      float w = u_support(view, P, guide, other, q, size, width);
      if (w <= 0.01f) {
        continue;
      }
      float4 tap = texelFetch(srt.u_raw_tx, int3(q, 0), 0);
      norm += w;
      sum += tap * w;
      square_sum += square(u_y(tap.rgb)) * w;
      lo = min(lo, tap.rgb);
      hi = max(hi, tap.rgb);
    }
  }
  float4 mean = sum / max(1.0e-6f, norm);
  float y = u_y(mean.rgb);
  float sigma = sqrt(max(0.0f, square_sum / max(1.0e-6f, norm) - y * y));
  float hits = info.w > 0.0f ? 1.0f : 0.0f;
  if (hits == 0.0f && srt.u_fix && norm > 0.1f) {
    raw = mean;
  }
  if (srt.u_outliers && norm > (unified ? 2.5f : 4.0f) && hits > 0.0f) {
    /* Only an isolated outlier above every neighbour, never an entire bright
     * region. Scale chroma with luminance, not independent RGB clipping. */
    float limit = unified ? max(0.002f, max(1.75f * u_y(hi), y + 4.0f * sigma)) :
                            max(0.002f, max(4.0f * u_y(hi), y + 8.0f * sigma));
    float lum = u_y(raw.rgb);
    if (lum > limit) {
      raw.rgb *= limit / lum;
    }
  }
  float lum_sample = hits > 0.0f ? u_y(raw.rgb) : 0.0f;
  if (unified && hits > 0.0f) {
    /* Filter irradiance, never base color. Stable matching support controls
     * the footprint so silhouettes and thin receivers retain the center.
     * Only the observation above contributes to the variance estimate. */
    float share = 0.74f * smoothstep(1.5f, 6.0f, norm);
    raw.rgb = mix(raw.rgb, mean.rgb, share);
  }
  float3 fast = raw.rgb;
  float3 result = raw.rgb;
  /* FP32 moments of real observations only. The spatial estimate below never
   * counts as an additional path, and no display-pass result is fed back. */
  float2 moment = float2(lum_sample, lum_sample * lum_sample);
  float2 prev_moment = float2(0.0f);
  if (srt.u_reuse_gi) {
    uint2 link = texelFetch(srt.u_links_tx, p, 0).xy;
    float4 support = unpackUnorm4x8(link.y);
    float3 prior = float3(0.0f);
    float3 quick = float3(0.0f);
    float length_sum = 0.0f;
    float weight = 0.0f;
    for (int i = 0; i < 4; i++) {
      if (support[i] <= 0.0f) {
        continue;
      }
      int2 q = u_tap(link, i);
      float4 old = texelFetch(srt.u_history_tx, int3(q, 1), 0);
      float4 value = texelFetch(srt.u_history_tx, int3(q, 0), 0);
      float a = dot(N, ddgi::oct_decode(old.xy));
      if (old.w <= 0.0f || a < 0.92f) {
        continue;
      }
      /* Hit range is stochastic for a cosine ray. A sky sample following a
       * near hit does not mean the first visible surface changed. */
      float hit_penalty = unified ? 0.12f : 2.0f;
      float w = support[i] * exp2(-6.0f * (1.0f - a) - hit_penalty * abs(value.a - raw.a));
      prior += w * value.rgb;
      quick += w * texelFetch(srt.u_history_tx, int3(q, 2), 0).rgb;
      weight += w;
      length_sum += w * old.w;
      if (srt.u_moments) {
        prev_moment += w * texelFetch(srt.u_prev_moments_tx, q, 0).xy;
      }
    }
    if (weight >= 0.12f) {
      prior /= weight;
      quick /= weight;
      prev_moment /= weight;
      float history = min(29.0f, length_sum / weight) * smoothstep(0.1f, 0.8f, weight);
      float tolerance = max(0.0002f, 2.0f * sigma + 0.12f * abs(y));
      if (unified && hits > 0.0f) {
        /* Compare two independent spatial/time estimates, not a single noisy path
         * with history. Use the short history to distinguish change from variance. */
        float3 estimate = norm > 1.0f ? mean.rgb : raw.rgb;
        float signal = max(0.001f, abs(y) + abs(u_y(prior)));
        float deviation = sigma * inversesqrt(max(1.0f, norm)) + 0.065f * signal + 0.0005f;
        float error = u_y(abs(estimate - prior));
        float fast_error = u_y(abs(quick - prior));
        /* Half-rate GI shares samples between neighbours. A low local
         * variance is inconclusive. Require a sustained, same-sign shift. */
        float trend = (u_y(estimate) - u_y(prior)) * (u_y(quick) - u_y(prior));
        float change = smoothstep(2.0f, 5.0f, error / deviation) *
                       smoothstep(0.10f, 0.34f, fast_error / signal) *
                       smoothstep(0.0f, 0.025f * signal * signal, trend);
        tolerance = max(tolerance, mix(0.5f, 0.09f, change) * signal);
        int2 old_base = int2(int(link.x & 65535u), int(link.x >> 16u)) - 1;
        float movement = length(float2(old_base - p) + float2(support.y + support.w,
                                                               support.z + support.w));
        float span = mix(26.0f, 12.0f, smoothstep(1.0f, 12.0f, movement));
        history = min(history, mix(span, 0.5f, change));
      }
      else if (srt.u_response >= 3 && hits > 0.0f) {
        /* In regions with a changing radiance signal, a long counter causes a
         * different response after a disocclusion than on a steady receiver.
         * Use the same finite impulse timescale on both sides of the event.
         * Flat, stable surfaces can still reach the full 30 observations. */
        float baseline = max(0.001f, abs(y) + abs(u_y(quick)));
        float change = abs(u_y(raw.rgb - quick));
        float variation = max(sigma, change) / baseline;
        float react = smoothstep(0.025f, 0.16f, variation);
        float span = srt.u_response == 3 ? 4.0f : 2.5f;
        history = mix(history, min(history, span), react);
      }
      if (srt.u_local_change) {
        /* The geometry pass invalidates the swept receiver itself. Indirect
         * light may change outside that volume. Estimate its angular extent
         * and test consistency against a same-surface spatial estimate.
         * Avoid shortening all stable histories on every animation tick. */
        if (srt.u_response == 0) {
          history = min(history, 2.0f);
        }
        else {
          float3 ext = (srt.u_swept_max - srt.u_swept_min) * 0.5f;
          float3 rel = srt.u_swept_min + ext - P;
          float3 outside = max(abs(rel) - ext, float3(0.0f));
          float area = dot(ext, ext.yzx);
          float omega = area / max(0.000001f, area + dot(outside, outside));
          float facing = dot(N, rel) + dot(abs(N), ext);
          float risk = facing <= 0.0f ? 0.0f : sqrt(omega);
          float3 estimate = norm > 0.1f ? mean.rgb : raw.rgb;
          float diff = u_y(abs(estimate - prior));
          float signal = max(0.0005f, sigma + 0.075f * (abs(y) + abs(u_y(prior))));
          float changed = smoothstep(0.65f, 2.0f, diff / signal);
          float confidence = saturate(norm * 0.35f);
          float response = max(changed, risk * (1.0f - confidence));
          if (srt.u_response >= 2) {
            response = max(response, risk * smoothstep(0.25f, 1.0f, diff / signal));
          }
          history = mix(history, min(history, 0.5f), response);
        }
      }
      if (norm > 1.0f) {
        float3 slack = float3(tolerance);
        prior = clamp(prior, min(lo, raw.rgb) - slack, max(hi, raw.rgb) + slack);
        quick = clamp(quick, min(lo, raw.rgb) - slack, max(hi, raw.rgb) + slack);
      }
      if (srt.u_fast) {
        float delta = abs(u_y(prior - quick));
        float shock = norm > 2.0f ? abs(u_y(quick) - y) : 0.0f;
        float pull = smoothstep(tolerance, 3.0f * tolerance, max(delta, shock));
        if (!unified) {
          history *= 1.0f - 0.98f * pull;
        }
        fast = mix(quick, raw.rgb, 1.0f / (1.0f + min(history, 5.0f)));
      }
      if (hits != 0.0f) {
        hits += history;
        result = mix(prior, raw.rgb, 1.0f / hits);
        if (srt.u_moments) {
          moment = mix(prev_moment, moment, 1.0f / hits);
        }
      }
      else if (srt.u_fix && history > 0.25f) {
        result = prior;
        fast = quick;
        hits = history * 0.85f;
        moment = prev_moment;
      }
    }
  }
  info.w = hits;
  imageStore(srt.u_current_img, int3(p, 0), float4(result, raw.a));
  imageStore(srt.u_current_img, int3(p, 1), info);
  /* Store spatial deviation rather than a squared HDR value in the half bank.
   * Include the center in the short-history estimate, even on isolated highlights. */
  float local_var = norm > 0.01f ? sigma * sigma : 0.0f;
  if (hits > 0.0f && norm > 0.01f) {
    float center = 1.0f / (norm + 1.0f);
    local_var = (1.0f - center) * (local_var + center * square(lum_sample - y));
  }
  imageStore(srt.u_current_img, int3(p, 2), float4(fast, min(sqrt(local_var), 65000.0f)));
  if (srt.u_moments) {
    imageStore(srt.u_moments_img, p, float4(moment, 0.0f, 0.0f));
  }
}

struct UBlur {
  [[sampler(0)]] sampler2DArray u_input_tx;
  [[sampler(1)]] usampler2D u_guide_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray u_output_img;
  [[push_constant]] const int u_stride;
  [[push_constant]] const float u_angle;
  [[push_constant]] const int u_normal_mode;
  [[push_constant]] const int u_spatial_mode;
  [[push_constant]] const bool u_repair;
};

/* Main spatial result goes to the display layers. The temporal bank remains
 * immutable after u_temporal, including for high sample count stills. */
[[compute, local_size(8, 8)]]
void u_blur([[resource_table]] UBlur &srt,
            [[resource_table]] const draw::View &views,
            [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.u_output_img).xy;
  if (!u_inside(p, size)) {
    return;
  }
  float4 c = texelFetch(srt.u_input_tx, int3(p, 0), 0);
  float4 info = texelFetch(srt.u_input_tx, int3(p, 1), 0);
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  imageStore(srt.u_output_img, int3(p, 1), info);
  if (srt.u_stride == 0 || info.w < 0.0f || guide.x == 0u || (!srt.u_repair && info.w == 0.0f)) {
    imageStore(srt.u_output_img, int3(p, 0), c);
    return;
  }
  const ViewMatrices view = views.get(0);
  float3 P = u_position(view, p, size, guide);
  float3 N = ddgi::oct_decode(info.xy);
  float width = clamp(uintBitsToFloat(guide.x) * 0.0015f, 0.0006f, 0.015f);
  float trust = saturate((info.w - 1.0f) / 12.0f);
  float range = smoothstep(0.0f, 0.05f, c.a);
  float radius = float(srt.u_stride) * mix(0.73f, 1.05f, range) * mix(1.0f, 0.65f, trust);
  if (srt.u_spatial_mode == 1) {
    radius *= 1.35f;
  }
  float2 rot = float2(cos(srt.u_angle), sin(srt.u_angle));
  float norm = info.w > 0.0f ? 1.0f : 0.0f;
  float3 sum = c.rgb * norm;
  float variance = 0.0f;
  float y = u_y(c.rgb);
  /* Estimate the RGB response to small deviations of the shading normal.
   * A tangent-plane fit removes the colour shift of an asymmetric kernel on
   * bump maps. It never bypasses the geometric visibility or ID checks. */
  const bool regression = srt.u_normal_mode >= 2;
  float3 tangent = normalize(cross(N, abs(N.z) < 0.95f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f)));
  float3 bitangent = cross(N, tangent);
  float2 total_uv = float2(0.0f);
  float3 moments = float3(0.0f);
  float3 color_u = float3(0.0f);
  float3 color_v = float3(0.0f);
  float3 lo = c.rgb;
  float3 hi = c.rgb;
  for (int i = 0; i < 8; i++) {
    float2 disk = rot * ((i & 1) == 0 ? 1.0f : 1.41421356f);
    rot = (rot + float2(-rot.y, rot.x)) * 0.70710678f;
    int2 q = p + int2(round(disk * max(0.8f, radius)));
    if (!u_inside(q, size)) {
      continue;
    }
    float4 h = texelFetch(srt.u_input_tx, int3(q, 1), 0);
    if (h.w <= 0.0f) {
      continue;
    }
    float a = dot(N, ddgi::oct_decode(h.xy));
    if (a < 0.84f) {
      continue;
    }
    uint4 other = texelFetch(srt.u_guide_tx, q, 0);
    float w = u_support(view, P, guide, other, q, size, width);
    if (w <= 0.005f) {
      continue;
    }
    float4 value = texelFetch(srt.u_input_tx, int3(q, 0), 0);
    float d = abs(value.a - c.a);
    const float sharpness = srt.u_normal_mode == 1 ? 256.0f :
                            srt.u_normal_mode == 3 ? 64.0f : 16.0f;
    /* A single stochastic hit distance is noisy. Do not classify a bright
     * nearby emitter as a different receiver merely because another sample
     * escaped to the sky. The surface tests still delimit the footprint. */
    float distance_weight = srt.u_spatial_mode >= 2 ? 0.4f : 2.5f;
    w *= exp2(-0.42f * dot(disk, disk) - sharpness * max(0.0f, 1.0f - a) - distance_weight * d);
    if (regression) {
      float3 M = ddgi::oct_decode(h.xy);
      float2 dv = float2(dot(M, tangent), dot(M, bitangent));
      total_uv += w * dv;
      moments += w * float3(dv.x * dv.x, dv.x * dv.y, dv.y * dv.y);
      color_u += value.rgb * (w * dv.x);
      color_v += value.rgb * (w * dv.y);
      lo = min(lo, value.rgb);
      hi = max(hi, value.rgb);
    }
    sum += value.rgb * w;
    norm += w;
    variance += square(u_y(value.rgb) - y) * w;
  }
  float gain = variance / max(0.0000001f, norm * y * y);
  float amount = info.w > 0.0f ? mix(0.55f, 1.0f, saturate(gain * 16.0f)) *
                                    (1.0f - 0.35f * trust) : 1.0f;
  if (norm > 0.01f) {
    float3 mean = sum / norm;
    if (regression && norm > 1.2f && info.w > 0.0f) {
      float2 mu = total_uv / norm;
      float3 cov = moments - float3(mu.x * total_uv.x, mu.x * total_uv.y, mu.y * total_uv.y);
      float ridge = 0.00045f * norm;
      cov.x += ridge;
      cov.z += ridge;
      float det = cov.x * cov.z - cov.y * cov.y;
      if (det > 0.25f * ridge * ridge) {
        float2 slope = float2(cov.z * mu.x - cov.y * mu.y, cov.x * mu.y - cov.y * mu.x) / det;
        float3 correction = (color_u - mean * total_uv.x) * slope.x +
                            (color_v - mean * total_uv.y) * slope.y;
        mean = clamp(mean - correction, lo, hi);
      }
    }
    c.rgb = mix(c.rgb, mean, amount);
  }
  imageStore(srt.u_output_img, int3(p, 0), c);
}


/* Independent variance-guided à-trous path. Each level reads a completed
 * previous level. A temporary z stores deviation, restored from geometry
 * at the final level. The distance alpha is never used as a variance field. */
struct URelax {
  [[sampler(0)]] sampler2DArray u_input_tx;
  [[sampler(1)]] usampler2D u_guide_tx;
  [[sampler(2)]] sampler2D u_current_moments_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray u_output_img;
  [[push_constant]] const int u_stride;
  [[push_constant]] const bool u_repair;
  [[push_constant]] const bool u_last;

  float variance(int2 p, float4 guide) const
  {
    if (u_stride != 1) {
      return square(guide.z);
    }
    float spatial = square(texelFetch(u_input_tx, int3(p, 2), 0).w);
    if (guide.w < 2.0f) {
      return spatial;
    }
    float2 m = texelFetch(u_current_moments_tx, p, 0).xy;
    float temporal = max(0.0f, m.y - m.x * m.x);
    /* Reprojection and re-use correlate paths. Do not use a reservoir M as spp. */
    return mix(spatial, temporal, smoothstep(1.0f, 6.0f, guide.w)) / sqrt(max(guide.w, 1.0f));
  }
};

[[compute, local_size(8, 8)]]
void u_relax([[resource_table]] URelax &srt,
             [[resource_table]] const draw::View &views,
             [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.u_output_img).xy;
  if (!u_inside(p, size)) {
    return;
  }
  float4 c = texelFetch(srt.u_input_tx, int3(p, 0), 0);
  float4 info = texelFetch(srt.u_input_tx, int3(p, 1), 0);
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  if (info.w < 0.0f || guide.x == 0u || (!srt.u_repair && info.w == 0.0f)) {
    imageStore(srt.u_output_img, int3(p, 1), info);
    imageStore(srt.u_output_img, int3(p, 0), c);
    return;
  }
  const ViewMatrices view = views.get(0);
  float3 P = u_position(view, p, size, guide);
  float3 N = ddgi::oct_decode(info.xy);
  float width = clamp(uintBitsToFloat(guide.x) * 0.0015f, 0.0006f, 0.015f);
  float y = u_y(c.rgb);
  float vc = srt.variance(p, info);
  float3 sum = float3(0.0f);
  float norm = 0.0f;
  float var_sum = 0.0f;
  /* Separable [1 4 6 4 1] weights in one edge-aware 2-D pass. */
  for (int j = -2; j <= 2; j++) {
    for (int i = -2; i <= 2; i++) {
      int2 q = p + int2(i, j) * srt.u_stride;
      if (!u_inside(q, size)) {
        continue;
      }
      float4 h = texelFetch(srt.u_input_tx, int3(q, 1), 0);
      if (h.w <= 0.0f) {
        continue;
      }
      float a = dot(N, ddgi::oct_decode(h.xy));
      if (a < 0.87f) {
        continue;
      }
      uint4 other = texelFetch(srt.u_guide_tx, q, 0);
      float w = u_support(view, P, guide, other, q, size, width);
      if (w < 0.005f) {
        continue;
      }
      float4 v = texelFetch(srt.u_input_tx, int3(q, 0), 0);
      float vq = srt.variance(q, h);
      float error = abs(y - u_y(v.rgb));
      float band = max(0.00012f, 2.3f * sqrt(vc + vq) + 0.035f * abs(y));
      w *= (i == 0 ? 6.0f : abs(i) == 1 ? 4.0f : 1.0f) *
           (j == 0 ? 6.0f : abs(j) == 1 ? 4.0f : 1.0f);
      w *= exp2(-28.0f * max(0.0f, 1.0f - a) -
                (info.w > 0.0f ? error / band + 3.5f * abs(v.a - c.a) : 0.0f));
      norm += w;
      sum += v.rgb * w;
      var_sum += w * w * vq;
    }
  }
  if (norm > 1.0e-4f) {
    c.rgb = sum / norm;
    vc = max(0.0f, var_sum / (norm * norm));
  }
  info.z = min(srt.u_last ? uintBitsToFloat(guide.x) : sqrt(vc), 65000.0f);
  imageStore(srt.u_output_img, int3(p, 1), info);
  imageStore(srt.u_output_img, int3(p, 0), c);
}

struct UTrace {
  [[resource_table]] ShadowQuery query;
  [[resource_table]] UtilityTexture utility;
  [[sampler(0)]] usampler2D u_guide_tx;
  [[storage(4, read)]] const LightData (&u_lamps)[];
  [[sampler(1)]] usampler2D u_phase_tx;
  [[push_constant]] const int u_phase;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray u_shadow_img;
  [[push_constant]] const int4 u_slots;
  [[push_constant]] const int u_fifth;
  [[push_constant]] const int u_count;
  [[push_constant]] const float3 u_shift;
  [[push_constant]] const float u_pixel;
  [[push_constant]] const bool u_perspective;
  [[push_constant]] const bool u_shadow_dirty;
  [[push_constant]] const float3 u_box_lo;
  [[push_constant]] const float3 u_box_hi;
};

[[compute, local_size(8, 8)]]
void u_trace([[resource_table]] UTrace &srt,
             [[resource_table]] const HiZ &hiz,
             [[resource_table]] const draw::View &views,
             [[global_invocation_id]] const uint3 global_id)
{
  int3 out_p = int3(global_id);
  int2 p = out_p.xy;
  int2 size = imageSize(srt.u_shadow_img).xy;
  if (!u_inside(p, size)) {
    return;
  }
  int slot = out_p.z == 4 ? srt.u_fifth : srt.u_slots[min(out_p.z, 3)];
  LightData lamp = srt.u_lamps[slot];
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  if (guide.x == 0u) {
    imageStore(srt.u_shadow_img, out_p, float4(0.0f));
    return;
  }
  const ViewMatrices view = views.get(0);
  /* Match deferred shading exactly. A view-depth round trip loses enough
   * precision at grazing angles to trace into the receiver itself. */
  float depth = texelFetch(hiz.hiz_tx, p, 0).x - 2.4e-7f;
  float3 P = view.point_screen_to_world(float3((float2(p) + 0.5f) / float2(size), depth));
  float3 Ng = u_normal(guide);
  bool sun = is_sun_light(lamp.type);
  LightVector lv = LightVector::get(lamp, sun, P);
  if (!sun && (lv.dist <= 1.0e-6f ||
               light_attenuation_surface(lamp, false, lv) < LIGHT_ATTENUATION_THRESHOLD)) {
    imageStore(srt.u_shadow_img, out_p, float4(1.0f, 0.0f, 0.0f, 1.0f));
    return;
  }
  float3 noise = srt.utility.fetch(float2(p), UTIL_BLUE_NOISE_LAYER).xyz;
  if (srt.u_phase >= 0) {
    int2 a = p & int2(31);
    int2 b = (p - int2(15, 9)) & int2(31);
    a.y += srt.u_phase * 32;
    b.y += srt.u_phase * 32;
    noise.x = (float(texelFetch(srt.u_phase_tx, a, 0).x) + 0.5f) * (1.0f / 256.0f);
    noise.y = (float(texelFetch(srt.u_phase_tx, b, 0).x) + 0.5f) * (1.0f / 256.0f);
  }
  float3 scramble = fract(noise + srt.u_shift +
                          float((uint(lamp.flags) >> 16u) & 255u) *
                              float3(0.75487767f, 0.56984029f, 0.41f));
  float sum = 0.0f;
  float closest = 1.0e20f;
  float radius = 0.0f;
  for (int i = 0; i < srt.u_count; i++) {
    float2 u = fract(random::hammersley_2d(i, srt.u_count) + scramble.xy);
    float3 hit = srt.query.emitter(lamp, sun, P, Ng, lv, u,
                                   fract(scramble.z + float(i) * 0.618034f), true);
    if (hit.x < 0.0f) {
      imageStore(srt.u_shadow_img, out_p, float4(0.0f));
      return;
    }
    sum += hit.x;
    if (hit.x == 0.0f && hit.y < closest) {
      closest = hit.y;
      if (sun) {
        radius = closest * lamp.sun.shape_radius;
      }
      else {
        float r = is_area_light(lamp.type) ? 0.5f * (lamp.area.size.x + lamp.area.size.y) :
                                            lamp.local.local.shape_radius;
        radius = r * closest / max(1.0e-5f, lv.dist - closest);
      }
    }
  }
  float pixel = srt.u_pixel * (srt.u_perspective ? uintBitsToFloat(guide.x) : 1.0f);
  float width = min(48.0f, radius / max(pixel, 1.0e-8f));
  float d = closest == 1.0e20f ? 0.0f : log2(1.0f + closest);
  bool changed = false;
  if (srt.u_shadow_dirty) {
    /* Conservative intersection with the swept caster volume dilated by
     * the source cone. Static receivers underneath dynamic shadows must reset. */
    float3 center = (srt.u_box_hi + srt.u_box_lo) * 0.5f;
    float r = length(srt.u_box_hi - center);
    float t = dot(center - P, lv.L);
    float bound = sun ? max(0.0f, t + r) * lamp.sun.shape_radius :
                        is_area_light(lamp.type) ? length(lamp.area.size) :
                                                  lamp.local.local.shape_radius;
    float nearest = max(0.0f, sun ? t : min(t, lv.dist));
    changed = length(P + nearest * lv.L - center) <= r + bound;
  }
  imageStore(srt.u_shadow_img, out_p, float4(sum / float(srt.u_count), d, width,
                                           changed ? 2.0f : 1.0f));
}

struct UPenumbra {
  [[sampler(0)]] sampler2DArray u_noisy_tx;
  [[sampler(1)]] usampler2D u_guide_tx;
  [[sampler(2)]] usampler2D u_links_tx;
  [[sampler(3)]] sampler2DArray u_last_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray u_filtered_img;
  [[push_constant]] const bool u_dual_rate;
  [[push_constant]] const int u_valid_lights;
  [[push_constant]] const int u_sigma;
  [[push_constant]] const float u_rotation;
};

[[compute, local_size(8, 8)]]
void u_penumbra([[resource_table]] UPenumbra &srt,
                [[resource_table]] const draw::View &views,
                [[global_invocation_id]] const uint3 global_id)
{
  int3 addr = int3(global_id);
  int2 p = addr.xy;
  int2 size = imageSize(srt.u_filtered_img).xy;
  if (!u_inside(p, size)) {
    return;
  }
  const ViewMatrices view = views.get(0);
  float4 center = texelFetch(srt.u_noisy_tx, addr, 0);
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  if ((srt.u_sigma & (1 << addr.z)) != 0 || guide.x == 0u || center.w == 0.0f) {
    imageStore(srt.u_filtered_img, addr, center);
    return;
  }
  float3 P = u_position(view, p, size, guide);
  float width = clamp(uintBitsToFloat(guide.x) * 0.0012f, 0.0005f, 0.012f);
  float norm = 1.0f;
  float sum = center.x;
  float lo = center.x;
  float hi = center.x;
  float radius = center.z;
  float near_d = center.y;
  /* A miss has no blocker extent. Look in a small symmetric footprint before
   * deciding whether to stop at a contact edge or widen the kernel. */
  for (int i = 0; i < 8; i++) {
    int2 q = p + int2((i + int(i >= 4)) % 3 - 1, (i + int(i >= 4)) / 3 - 1);
    if (!u_inside(q, size)) {
      continue;
    }
    float4 v = texelFetch(srt.u_noisy_tx, int3(q, addr.z), 0);
    uint4 other = texelFetch(srt.u_guide_tx, q, 0);
    float w = u_support(view, P, guide, other, q, size, width);
    if (v.w <= 0.0f || w < 0.05f) {
      continue;
    }
    if (v.y > 0.0f && (near_d == 0.0f || v.y < near_d)) {
      near_d = v.y;
      radius = v.z;
    }
    lo = min(lo, v.x);
    hi = max(hi, v.x);
    norm += w;
    sum += w * v.x;
  }
  float softness = smoothstep(0.35f, 1.75f, radius);
  if (softness > 0.0f && hi - lo > 0.001f) {
    float2 rot = float2(cos(srt.u_rotation), sin(srt.u_rotation));
    for (int i = 0; i < 8; i++) {
      float r = min(7.0f, radius * 0.85f) * sqrt((float(i) + 0.5f) / 8.0f);
      int2 q = p + int2(round(rot * r));
      rot = -0.73736888f * rot + 0.67549029f * float2(-rot.y, rot.x);
      if (r < 1.5f || !u_inside(q, size)) {
        continue;
      }
      uint4 other = texelFetch(srt.u_guide_tx, q, 0);
      float4 v = texelFetch(srt.u_noisy_tx, int3(q, addr.z), 0);
      float w = u_support(view, P, guide, other, q, size, width);
      if (v.w == 0.0f || (v.y > 0.0f && (v.z < r * 0.65f || abs(v.y - near_d) > 0.9f))) {
        continue;
      }
      w *= exp2(-square(r / max(radius, 0.01f)));
      norm += w;
      sum += w * v.x;
    }
  }
  float visibility = mix(center.x, sum / norm, softness);
  float length_now = 1.0f;
  /* Temporal only. Consumers read x and the positive validity of w. The blocker
   * footprint in z belongs to the raw pass, so no extra history allocation is
   * needed for the fast estimate and a quantized second moment. */
  float fast_vis = visibility;
  float moment = square(visibility);
  if (center.w == 1.0f && (srt.u_valid_lights & (1 << addr.z)) != 0) {
    uint2 link = texelFetch(srt.u_links_tx, p, 0).xy;
    float4 taps = unpackUnorm4x8(link.y);
    float prev_m2 = 0.0f;
    float4 prior = float4(0.0f);
    float weight = 0.0f;
    for (int i = 0; i < 4; i++) {
      if (taps[i] <= 0.0f) {
        continue;
      }
      float4 v = texelFetch(srt.u_last_tx, int3(u_tap(link, i), addr.z), 0);
      if (v.w <= 0.0f || (near_d > 0.0f && v.y > 0.0f && abs(near_d - v.y) > 0.45f)) {
        continue;
      }
      if (srt.u_dual_rate) {
        prev_m2 += taps[i] * (2.0f * fract(v.w));
        v.w = floor(v.w);
      }
      weight += taps[i];
      prior += taps[i] * v;
    }
    if (weight >= 0.15f) {
      prior /= weight;
      float stability = smoothstep(0.15f, 0.8f, weight);
      if (srt.u_dual_rate) {
        prev_m2 /= weight;
        float sigma = sqrt(max(prev_m2 - square(prior.x), 0.0025f));
        fast_vis = mix(clamp(prior.z, lo, hi), visibility, 0.55f);
        float innovation = abs(fast_vis - prior.x);
        float reset = smoothstep(sigma * 0.4f + 0.035f, sigma * 1.8f + 0.12f, innovation);
        stability *= 1.0f - reset;
      }
      length_now += min(prior.w, 15.0f) * stability * softness;
      if (srt.u_dual_rate) {
        moment = mix(prev_m2, moment, 1.0f / length_now);
      }
      visibility = mix(clamp(prior.x, lo, hi), visibility, 1.0f / length_now);
    }
  }
  if (srt.u_dual_rate) {
    radius = saturate(fast_vis);
    length_now = floor(length_now + 0.5f) + 0.5f * saturate(moment);
  }
  imageStore(srt.u_filtered_img, addr, float4(saturate(visibility), near_d, radius, length_now));
}

struct UDirect {
  [[sampler(0)]] usampler2D u_guide_tx;
  [[sampler(1)]] usampler2D u_links_tx;
  [[sampler(2)]] sampler2D u_direct_prev;
  [[image(0, read_write, DEFERRED_RADIANCE_FORMAT)]] uimage2DArray u_lighting;
  [[image(1, write, SFLOAT_16_16_16_16)]] image2D u_direct_next;
  [[push_constant]] const bool u_direct_reuse;
};

/* Radiance only, after the fresh visibility test. Neighbours read immutable
 * layers 3 and 4. A single invocation owns each destination in layers 0..2. */
[[compute, local_size(8, 8)]]
void u_direct([[resource_table]] UDirect &srt,
              [[resource_table]] const draw::View &views,
              [[global_invocation_id]] const uint3 gid)
{
  int2 p = int2(gid.xy);
  int2 size = imageSize(srt.u_direct_next);
  if (!u_inside(p, size)) {
    return;
  }
  uint bin = imageLoad(srt.u_lighting, int3(p, 4)).r;
  uint4 guide = texelFetch(srt.u_guide_tx, p, 0);
  if (bin == 0u || bin > 3u || guide.x == 0u) {
    imageStore(srt.u_direct_next, p, float4(0.0f));
    return;
  }
  const ViewMatrices view = views.get(0);
  float3 P = u_position(view, p, size, guide);
  float width = clamp(uintBitsToFloat(guide.x) * 0.001f, 0.0005f, 0.012f);
  float3 raw = rgb9e5_decode(imageLoad(srt.u_lighting, int3(p, 3)).r);
  float3 sum = raw;
  float3 upper = raw;
  float3 lower = raw;
  float weight = 1.0f;
  for (int k = 0; k < 8; k++) {
    int i = k + int(k >= 4);
    int2 d = int2(i % 3, i / 3) - 1;
    int2 q = p + d;
    if (!u_inside(q, size) || imageLoad(srt.u_lighting, int3(q, 4)).r != bin) {
      continue;
    }
    uint4 g = texelFetch(srt.u_guide_tx, q, 0);
    float w = u_support(view, P, guide, g, q, size, width);
    if (w < 0.05f) {
      continue;
    }
    float3 v = rgb9e5_decode(imageLoad(srt.u_lighting, int3(q, 3)).r);
    lower = min(lower, v);
    upper = max(upper, v);
    w *= (d.x * d.y == 0) ? 0.55f : 0.31f;
    sum += w * v;
    weight += w;
  }
  float3 display = sum / weight;
  float3 history = raw;
  float count = 1.0f;
  if (srt.u_direct_reuse) {
    uint2 link = texelFetch(srt.u_links_tx, p, 0).xy;
    float4 support = unpackUnorm4x8(link.y);
    float4 prev = float4(0.0f);
    float w = 0.0f;
    for (int i = 0; i < 4; i++) {
      if (support[i] > 0.0f) {
        float4 tap = texelFetch(srt.u_direct_prev, u_tap(link, i), 0);
        if (tap.w > 0.0f) {
          prev += support[i] * tap;
          w += support[i];
        }
      }
    }
    if (w > 0.12f) {
      prev /= w;
      float3 slack = float3(0.001f) + (upper - lower) * 0.2f;
      float3 bounded = clamp(prev.rgb, lower - slack, upper + slack);
      float n = min(11.0f, prev.w) * smoothstep(0.1f, 0.83f, w);
      if (abs(u_y(prev.rgb - bounded)) > 0.2f * (u_y(display) + 0.001f)) {
        n = min(n, 1.0f);
      }
      count += n;
      history = (n * bounded + raw) / count;
      display = (n * bounded + display) / count;
    }
  }
  imageStore(srt.u_direct_next, p, float4(history, count));
  int3 dst = int3(p, int(bin) - 1);
  float3 full = rgb9e5_decode(imageLoad(srt.u_lighting, dst).r);
  float3 result = max(full - raw, float3(0.0f)) + display;
  imageStore(srt.u_lighting, dst, uint4(rgb9e5_encode(result)));
}

}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_u_geom(eevee::hwrt::u_geom);
PipelineCompute eevee_hwrt_u_temporal(eevee::hwrt::u_temporal);
PipelineCompute eevee_hwrt_u_blur(eevee::hwrt::u_blur);
PipelineCompute eevee_hwrt_u_relax(eevee::hwrt::u_relax);
PipelineCompute eevee_hwrt_u_trace(eevee::hwrt::u_trace);
PipelineCompute eevee_hwrt_u_penumbra(eevee::hwrt::u_penumbra);
PipelineCompute eevee_hwrt_u_direct(eevee::hwrt::u_direct);
