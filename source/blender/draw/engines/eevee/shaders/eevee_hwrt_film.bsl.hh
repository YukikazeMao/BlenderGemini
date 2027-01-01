/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "draw_math_geom.bsl.hh"
#include "eevee_camera_lib.bsl.hh"
#include "eevee_cryptomatte.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"
#include "eevee_hwrt_film_grid.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "eevee_velocity.bsl.hh"
#include "gpu_shader_fullscreen.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"

namespace eevee::film_temporal {

bool inside(int2 p, int2 size)
{
  return all(greaterThanEqual(p, int2(0))) && all(lessThan(p, size));
}

float4 finite_color(float4 value)
{
  if (any(isnan(value)) || any(isinf(value))) {
    return float4(0.0f);
  }
  value.rgb = clamp(value.rgb, float3(-65000.0f), float3(65000.0f));
  value.a = saturate(value.a);
  return value;
}

float luma(float3 c)
{
  return max(0.0f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
}

/* Keep the linear RGB estimate intact. Only use compression for measuring
 * local excursions and bounding a potentially stale history. */
float3 encode_color(float3 c)
{
  float3 ycc = colorspace::YCoCg_from_scene_linear(c) * 0.25f;
  return ycc / (1.0f + max(ycc.x, 0.0f));
}

float3 decode_color(float3 c)
{
  return colorspace::scene_linear_from_YCoCg(
      c * (4.0f / max(1.0f - max(c.x, 0.0f), 1.0e-5f)));
}

/* One invocation owns one output pixel. History is never read from a
 * quantized image while FP32 backing is resident. The display and render
 * result remain premultiplied scene-linear RGBA, independent of exposure. */
struct Integrate {
  [[sampler(0)]] sampler2D fi_source;
  [[sampler(1)]] sampler2DDepth fi_depth;
  [[sampler(2)]] sampler2D fi_last;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D fi_result;
  [[image(1, read_write, SFLOAT_32_32_32_32)]] image2D fi_sum;
  [[image(2, read_write, SFLOAT_32_32)]] image2D fi_measure;
  [[image(3, write, SFLOAT_32)]] image2D fi_z;
  [[push_constant]] const bool fi_full;
  [[push_constant]] const int fi_count;
  [[push_constant]] const int fi_policy;
};

[[compute, local_size(8, 8)]]
void integrate([[resource_table]] Integrate &srt,
               [[resource_table]] const Uniform &uni,
               [[resource_table]] const draw::View &views,
               [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.fi_result);
  if (!inside(p, size)) {
    return;
  }
  const FilmData film = uni.uniform_buf.film;
  int2 raster = textureSize(srt.fi_source, 0);
  if ((srt.fi_policy & 1) != 0) {
    int2 center_px = p + film.overscan;
    float4 weighted = float4(0.0f);
    float normalization = 0.0f;
    for (int i = 0; i < film.samples_len; i++) {
      int2 tap = center_px + film.samples[i].texel;
      if (inside(tap, raster)) {
        float w = film.samples[i].weight;
        weighted += finite_color(texelFetch(srt.fi_source, tap, 0)) * w;
        normalization += w;
      }
    }
    float4 value = normalization > 1.0e-8f ? weighted / normalization :
                                              finite_color(texelFetch(srt.fi_source, center_px, 0));
    value.a = 1.0f - value.a;
    float4 total = value;
    if (srt.fi_count > 0) {
      total += imageLoad(srt.fi_sum, p);
    }
    imageStore(srt.fi_sum, p, total);
    if ((srt.fi_policy & 2) != 0) {
      float z = reverse_z::read(texelFetch(srt.fi_depth, center_px, 0).x);
      imageStore(srt.fi_z, p, float4(-views.get(0).depth_screen_to_view(z)));
    }
    if ((srt.fi_policy & 4) != 0) {
      float4 published = finite_color(total / float(srt.fi_count + 1));
      published.rgb = max(published.rgb, float3(0.0f));
      imageStore(srt.fi_result, p, published);
    }
    return;
  }
  float2 ratio = film.scaling_factor > 1 ? float2(1.0f / float(film.scaling_factor)) :
                         float2(raster - 2 * film.overscan) / float2(size);
  float2 pin = film_grid::sensor_to_pinhole(
      float2(p) + 0.5f, uni.uniform_buf.camera, float2(size));
  float2 q = pin * ratio + float2(film.overscan) + film.subpixel_offset;
  if (any(isnan(q)) || any(isinf(q))) {
    q = (float2(p) + 0.5f) * ratio + float2(film.overscan);
  }
  q = clamp(q, float2(0.0001f), float2(raster) - 0.001f);
  int2 center = clamp(int2(floor(q)), int2(0), raster - 1);
  float2 dc = (float2(center) + 0.5f - q) / ratio;
  float score = 1.0f / (1.0f + dot(dc, dc));
  /* Normalize each projection independently, also at overscan cuts. A
   * constant emitter must have the same radiance at every jitter phase.
   * The small-radius disk and a single real sample need no spatial blur. */
  float4 sum = float4(0.0f);
  float mass = 0.0f;
  bool scaled = any(notEqual(raster - 2 * film.overscan, size));
  float radius = scaled ? max(0.8f, film.filter_radius) : film.filter_radius;
  if (radius > 0.7f && radius < 2.0f) {
    int taps = radius <= 1.5f ? 9 : 25;
    int width = taps == 9 ? 3 : 5;
    for (int i = 0; i < taps; i++) {
      int2 t = center + int2(i % width, i / width) - width / 2;
      if (!inside(t, raster)) {
        continue;
      }
      float2 d = (float2(t) + 0.5f - q) / ratio;
      float r2 = dot(d, d) / (radius * radius);
      if (r2 < 1.0f) {
        float w = exp2(-8.94f * r2);
        sum += finite_color(texelFetch(srt.fi_source, t, 0)) * w;
        mass += w;
      }
    }
  }
  else if (radius >= 2.0f) {
    /* Bound the cost of extra-wide custom filters. */
    for (int i = 0; i < FILM_PRECOMP_SAMPLE_MAX; i++) {
      if (i >= film.samples_len) {
        break;
      }
      int2 t = center + film.samples[i].texel;
      if (inside(t, raster)) {
        float2 d = (float2(t) + 0.5f - q) / ratio;
        float w = film.samples_weight_total > 0.0f ? film.samples[i].weight :
                      exp2(-8.94f * dot(d, d) / (radius * radius));
        sum += finite_color(texelFetch(srt.fi_source, t, 0)) * w;
        mass += w;
      }
    }
  }
  float4 value = mass > 1.0e-8f ? sum / mass :
                                    finite_color(texelFetch(srt.fi_source, center, 0));
  value.a = 1.0f - value.a;
  float4 result = value;
  bool closest = true;
  if (srt.fi_full) {
    float2 measure = float2(0.0f);
    float4 integral = float4(0.0f);
    if (srt.fi_count > 0) {
      measure = imageLoad(srt.fi_measure, p).xy;
      integral = imageLoad(srt.fi_sum, p);
    }
    closest = score > measure.y;
    measure = float2(measure.x + 1.0f, max(measure.y, score));
    integral += value;
    result = integral / measure.x;
    imageStore(srt.fi_sum, p, integral);
    imageStore(srt.fi_measure, p, float4(measure, 0.0f, 0.0f));
  }
  else if (srt.fi_count > 0) {
    /* Low-memory path also integrates in the linear domain. */
    float4 old = finite_color(texelFetch(srt.fi_last, p, 0));
    result = mix(old, value, 1.0f / (float(srt.fi_count) + 1.0f));
  }
  if (closest) {
    float z = reverse_z::read(texelFetch(srt.fi_depth, center, 0).x);
    imageStore(srt.fi_z, p, float4(-views.get(0).depth_screen_to_view(z)));
  }
  result = finite_color(result);
  result.rgb = max(result.rgb, float3(0.0f));
  imageStore(srt.fi_result, p, result);
}

/* Panoramic coverage is split between raster faces. Faces are disjoint
 * owners of a sample, not independent observations of the whole image. */
ePanoramicFace owner_face(float3 v)
{
  float3 a = abs(v);
  if (a.x >= max(a.y, a.z)) {
    return v.x >= 0.0f ? PANORAMIC_FACE_POS_X : PANORAMIC_FACE_NEG_X;
  }
  if (a.y >= a.z) {
    return v.y >= 0.0f ? PANORAMIC_FACE_POS_Y : PANORAMIC_FACE_NEG_Y;
  }
  return v.z >= 0.0f ? PANORAMIC_FACE_POS_Z : PANORAMIC_FACE_NEG_Z;
}

[[compute, local_size(8, 8)]]
void panorama([[resource_table]] Integrate &srt,
              [[resource_table]] const Uniform &uni,
              [[resource_table]] const Sampling &sampling,
              [[resource_table]] const draw::View &views,
              [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.fi_result);
  if (!inside(p, size)) {
    return;
  }
  const CameraData cam = uni.uniform_buf.camera;
  const ViewMatrices view = views.get(0);
  const float4x4 face_mat = view.viewmat * cam.viewinv;
  const float3x3 to_face = to_float3x3(face_mat);
  ePanoramicFace face = owner_face(transpose(to_face) * float3(0.0f, 0.0f, -1.0f));
  float radius = max(uni.uniform_buf.film.filter_radius, 0.0001f);
  int2 raster = textureSize(srt.fi_depth, 0);
  float2 measure = float2(0.0f);
  float4 integral = float4(0.0f);
  if (srt.fi_count > 0) {
    measure = imageLoad(srt.fi_measure, p).xy;
    integral = srt.fi_full ? imageLoad(srt.fi_sum, p) :
                             texelFetch(srt.fi_last, p, 0) * measure.x;
  }
  float z = 1.0e10f;
  float original = measure.y;
  float2 shift = sampling.rng_2D_get(SAMPLING_PANORAMIC_U);
  for (int i = 0; i < FILM_PANORAMIC_SAMPLE_LEN; i++) {
    float seed = float(i) * 2.0f;
    float2 jitter = sample_disk(random::interleaved_gradient_2d(
                        float2(p), float2(seed, seed + 1.0f), shift)) * radius;
    float2 uv = (float2(p) + 0.5f + jitter) / float2(size);
    float3 dir = eevee::camera::view_from_uv(cam, uv);
    float4 color = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float d2 = dot(jitter, jitter);
    int2 pixel = int2(-1);
    if (all(equal(dir, float3(0.0f)))) {
      /* Invalid projection samples contribute opaque black exactly once. */
      if (int(face) != findLSB(cam.panoramic_view_mask)) {
        continue;
      }
    }
    else {
      if (owner_face(dir) != face) {
        continue;
      }
      float3 ndc = project_point(view.winmat, to_face * dir);
      pixel = clamp(int2(floor((ndc.xy * 0.5f + 0.5f) * float2(raster))), int2(0), raster - 1);
      float2 site = (float2(pixel) + 0.5f) / float2(raster);
      float3 ray = transpose(to_face) * eevee::camera::view_from_uv(view.wininv, site);
      float2 delta = (eevee::camera::uv_from_view(cam, normalize(ray)) -
                      eevee::camera::uv_from_view(cam, normalize(dir))) * float2(size);
      d2 = dot(jitter + delta, jitter + delta);
      color = finite_color(texelFetch(srt.fi_source, pixel, 0));
      color.a = 1.0f - color.a;
    }
    float w = max(film_filter_weight(radius, d2), 1.0e-8f);
    integral += color * w;
    measure.x += w;
    if (w > measure.y) {
      measure.y = w;
      z = 1.0e10f;
      if (pixel.x >= 0) {
        float depth = reverse_z::read(texelFetch(srt.fi_depth, pixel, 0).x);
        float2 site = (float2(pixel) + 0.5f) / float2(raster);
        z = length(view.point_screen_to_view(float3(site, depth)));
      }
    }
  }
  if (srt.fi_full) {
    imageStore(srt.fi_sum, p, integral);
  }
  imageStore(srt.fi_measure, p, float4(measure, 0.0f, 0.0f));
  if (measure.y > original || srt.fi_count == 0) {
    imageStore(srt.fi_z, p, float4(z));
  }
  float4 result = finite_color(integral / max(measure.x, 1.0e-8f));
  result.rgb = max(result.rgb, float3(0.0f));
  imageStore(srt.fi_result, p, result);
}

struct Present {
  [[sampler(0)]] sampler2D fp_color;
  [[sampler(1)]] sampler2D fp_depth;
  [[sampler(2)]] sampler2D fp_snapshot;
  [[sampler(3)]] sampler2DArray fp_values;
  [[sampler(4)]] sampler2DArray fp_colors;
  [[sampler(5)]] sampler2DArray fp_hash;
  [[sampler(6)]] sampler2D fp_guide;
  [[push_constant]] const float fp_mix;
};
struct PresentOutput {
  [[frag_color(0)]] float4 color;
};

[[vertex]] void present_vert([[vertex_id]] const int vertex, [[position]] float4 &position)
{
  fullscreen_vertex(vertex, position);
}

[[fragment]]
void present_frag([[resource_table]] const Present &srt,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const draw::View &views,
                  [[out]] PresentOutput &out_color,
                  [[frag_coord]] const float4 frag_co,
                  [[frag_depth(any)]] float out_depth)
{
  int2 p = int2(frag_co.xy) - uni.uniform_buf.film.offset;
  const FilmData film = uni.uniform_buf.film;
  int3 site = int3(p, film.display_id);
  float4 color;
  if (film.display_id < 0) {
    color = texelFetch(srt.fp_color, p, 0);
  }
  else if (film.display_storage_type == PASS_STORAGE_VALUE) {
    color = float4(texelFetch(srt.fp_values, site, 0).rrr, 1.0f);
  }
  else if (film.display_storage_type == PASS_STORAGE_COLOR) {
    color = texelFetch(srt.fp_colors, site, 0);
  }
  else if (film.display_storage_type == PASS_STORAGE_CRYPTOMATTE) {
    color = cryptomatte::false_color(texelFetch(srt.fp_hash, site, 0).r);
  }
  else {
    color = float4(texelFetch(srt.fp_guide, p, 0).rrr, 1.0f);
  }
  if (film.display_id < 0 && srt.fp_mix > 0.0f) {
    float4 old = texelFetch(srt.fp_snapshot, p, 0);
    float coverage = saturate(1.0f - 4.0f * abs(old.a - color.a));
    color = mix(color, old, srt.fp_mix * coverage);
  }
  out_color.color = color;
  float depth = texelFetch(srt.fp_depth, p, 0).x;
  float z = views.get(0).depth_view_to_screen(-depth);
  out_depth = saturate(z + 9.6e-7f + gpu_fwidth(z));
}

struct ForwardBaseline {
  [[sampler(0)]] sampler2D ft_base_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D ft_base_img;
};

/* Compare on the same raster grid, after volume resolve, before forward blending.
 * Opacity alone does not identify a transparent object in front of an opaque wall. */
[[compute, local_size(8, 8)]]
void coverage([[resource_table]] ForwardBaseline &srt,
              [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  if (!inside(p, imageSize(srt.ft_base_img))) {
    return;
  }
  float4 raw = finite_color(texelFetch(srt.ft_base_tx, p, 0));
  float y = log2(1.0f + luma(raw.rgb));
  float3 c = encode_color(raw.rgb);
  imageStore(srt.ft_base_img, p, float4(y, raw.a, c.yz));
}

struct Resolve {
  [[resource_table]] CameraVelocity cameras;
  [[sampler(0)]] sampler2D ft_color_tx;
  [[sampler(1)]] sampler2DDepth ft_depth_tx;
  [[sampler(2)]] sampler2D ft_velocity_tx;
  [[sampler(3)]] usampler2D ft_surface_tx;
  [[sampler(4)]] usampler2D ft_previous_tx;
  [[sampler(5)]] usampler2D ft_links_tx;
  [[sampler(6)]] sampler2D ft_history_tx;
  [[sampler(7)]] sampler2D ft_meta_tx;
  [[sampler(8)]] sampler2D ft_base_tx;
  [[sampler(9)]] usampler2D ft_virtual_tx;
  [[sampler(10)]] usampler2D ft_virtual_old_tx;
  [[push_constant]] const int4 ft_virtual_phase;
  [[push_constant]] const int ft_virtual_scale;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D ft_color_img;
  [[image(1, write, SFLOAT_16_16)]] image2D ft_meta_img;
  [[image(2, write, SFLOAT_16_16_16_16)]] image2D ft_signal_img;
  [[image(3, write, UINT_32_32)]] uimage2D ft_check_img;
  [[image(4, write, SFLOAT_32)]] image2D ft_view_depth;
  [[push_constant]] const bool ft_response;
  [[push_constant]] const bool ft_cross;
  [[push_constant]] const float2 ft_old_jitter;
  [[push_constant]] const int ft_border;
  [[push_constant]] const int ft_scale;
  [[push_constant]] const bool ft_valid;
  [[push_constant]] const bool ft_coverage;
  [[push_constant]] const bool ft_dilate;
  [[push_constant]] const bool ft_clip;
  [[push_constant]] const bool ft_neighbor;
  [[push_constant]] const float ft_age;
  [[push_constant]] const int ft_policy;
};

bool same_boundary_surface(uint4 a, uint4 b)
{
  if (a.z == 0u || any(notEqual(a.zw, b.zw))) {
    return false;
  }
  float z = uintBitsToFloat(a.x);
  float3 na = ddgi::oct_decode(unpackSnorm2x16(a.y));
  float3 nb = ddgi::oct_decode(unpackSnorm2x16(b.y));
  return abs(z - uintBitsToFloat(b.x)) < max(0.002f, 0.018f * z) && dot(na, nb) > 0.97f;
}

[[compute, local_size(8, 8)]]
void resolve([[resource_table]] Resolve &srt,
             [[resource_table]] const Uniform &uni,
             [[resource_table]] const draw::View &views,
             [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.ft_color_img);
  if (!inside(p, size)) {
    return;
  }
  int2 raster = textureSize(srt.ft_color_tx, 0).xy;
  float2 q = float2(p) + 0.5f;
  float2 padding = float2(uni.uniform_buf.film.overscan);
  float2 pin = film_grid::sensor_to_pinhole(q, uni.uniform_buf.camera, float2(size));
  float2 ratio = srt.ft_scale > 1 ? float2(1.0f / float(srt.ft_scale)) :
                     float2(raster - 2 * uni.uniform_buf.film.overscan) / float2(size);
  float2 base = pin * ratio + padding + uni.uniform_buf.film.subpixel_offset;
  bool pin_valid = !any(isnan(base)) && !any(isinf(base)) &&
                   all(greaterThanEqual(base, float2(0.0f))) && all(lessThan(base, float2(raster)));
  if (!pin_valid) {
    if (any(isnan(base)) || any(isinf(base))) {
      base = q * ratio + padding;
    }
    base = clamp(base, float2(0.5f), float2(raster) - 0.5f);
  }
  int2 center = clamp(int2(floor(base)), int2(0), raster - 1);
  float4 raw = finite_color(texelFetch(srt.ft_color_tx, center, 0));
  float react = 0.0f;
  if (srt.ft_coverage) {
    float4 early = texelFetch(srt.ft_base_tx, center, 0);
    /* A colour-changing transparent foreground can leave both luminance
     * and alpha untouched. Such pixels have opaque background velocity. */
    float2 chroma = abs(encode_color(raw.rgb).yz - early.zw);
    react = saturate(3.0f * abs(log2(1.0f + luma(raw.rgb)) - early.x) +
                     4.0f * abs(raw.a - early.y));
    react = max(react, smoothstep(0.004f, 0.090f, max(chroma.x, chroma.y)));
  }

  float4 current = float4(0.0f);
  float3 m = float3(0.0f);
  float3 m2 = float3(0.0f);
  float total = 0.0f;
  float amin = 1.0f;
  float amax = 0.0f;
  float front = 1.0f;
  int2 nearest = center;
  float center_depth = reverse_z::read(texelFetch(srt.ft_depth_tx, center, 0).x);
  imageStore(srt.ft_view_depth, p, float4(-views.get(0).depth_screen_to_view(center_depth)));
  /* A three-tap quadratic B-spline has unit mass, zero centroid error
   * and constant variance of 1/4 pixel^2 at every phase. In particular its
   * blur does not alternate between center and corner samples. */
  bool invariant_sensor = (srt.ft_policy & 4) != 0 && srt.ft_neighbor;
  float3 lower_bound = float3(1.0e6f);
  float3 upper_bound = float3(-1.0e6f);
  float2 phase = base - (float2(center) + 0.5f);
  float2 left = 0.5f * (0.5f - phase) * (0.5f - phase);
  float2 middle = 0.75f - phase * phase;
  float2 right = 1.0f - (left + middle);
  /* A constant second-moment correction, using exactly the current nine
   * reads. Its zeroth and first moments are zero on both axes. It cannot
   * shift a ramp when the jitter phase changes. */
  bool correct_detail = (srt.ft_policy & 16) != 0 && srt.ft_neighbor &&
                        all(greaterThan(center, int2(0))) && all(lessThan(center + 1, raster));
  float3 curvature = float3(0.0f);
  /* Current-frame interpolation and variance statistics share one bounded
   * neighborhood. Do not filter the old spatially filtered Combined again. */
  for (int i = 0; i < 9; ++i) {
    int2 t = center + int2(i % 3 - 1, i / 3 - 1);
    if (!inside(t, raster)) {
      continue;
    }
    int2 offset = t - center;
    float wx = offset.x < 0 ? left.x : offset.x > 0 ? right.x : middle.x;
    float wy = offset.y < 0 ? left.y : offset.y > 0 ? right.y : middle.y;
    float w = max(wx * wy, 0.0f);
    float4 color = finite_color(texelFetch(srt.ft_color_tx, t, 0));
    color.a = 1.0f - color.a;
    float3 v = encode_color(color.rgb);
    current += color * w;
    total += w;
    m += w * v;
    if (correct_detail) {
      float dx = offset.x == 0 ? 2.0f : -1.0f;
      float dy = offset.y == 0 ? 2.0f : -1.0f;
      curvature += (dx * wy + dy * wx) * color.rgb;
    }
    m2 += w * v * v;
    if (invariant_sensor) {
      lower_bound = min(lower_bound, v);
      upper_bound = max(upper_bound, v);
    }
    amin = min(amin, color.a);
    amax = max(amax, color.a);
    if (srt.ft_dilate && (!srt.ft_cross || t.x == center.x || t.y == center.y)) {
      float z = reverse_z::read(texelFetch(srt.ft_depth_tx, t, 0).x);
      if (z < front || (z == front && all(equal(t, center)))) {
        front = z;
        nearest = t;
      }
    }
  }
  current /= max(total, 1.0e-6f);
  m /= max(total, 1.0e-6f);
  float3 sigma = sqrt(max(m2 / max(total, 1.0e-6f) - m * m, float3(0.0f)));
  uint4 guide = texelFetch(srt.ft_surface_tx, center, 0);
  bool sky = center_depth == 1.0f;
  int2 anchor = center;
  if (srt.ft_dilate && any(notEqual(nearest, center))) {
    uint4 fg = texelFetch(srt.ft_surface_tx, nearest, 0);
    if (fg.z != 0u && all(equal(fg.zw, guide.zw)) &&
        abs(uintBitsToFloat(fg.x) - uintBitsToFloat(guide.x)) <=
            0.012f * uintBitsToFloat(guide.x))
    {
      anchor = nearest;
    }
    else {
      /* A jitter phase can move the center between two opaque surfaces
       * without a change to the physical footprint. Distinguish that case
       * from a moving occluder. The center must still pass its own motion,
       * surface, opacity, radiance support and history tests below. */
      bool common_footprint = false;
      if (invariant_sensor && fg.z != 0u && guide.z != 0u && amin > 0.999f &&
          react < 0.05f)
      {
        float2 velocity = srt.cameras.resolve_local(views, srt.ft_velocity_tx, nearest, front).xy *
                          float2(raster);
        common_footprint = dot(velocity, velocity) < 0.0004f;
      }
      if (!common_footprint) {
        react = max(react, 0.28f);
      }
    }
  }

  float depth = reverse_z::read(texelFetch(srt.ft_depth_tx, anchor, 0).x);
  float2 v = srt.cameras.resolve_local(views, srt.ft_velocity_tx, anchor, depth).xy;
  float2 motion = v * float2(size + 2 * srt.ft_border);
  bool finite_motion = !any(isnan(motion)) && !any(isinf(motion));
  bool vector_invalid = !finite_motion;
  if (!finite_motion) {
    motion = float2(0.0f);
  }
  float2 previous;
  bool mapped = film_grid::pinhole_to_sensor(
      pin + motion, q, uni.uniform_buf.camera, float2(size), previous);
  if (mapped) {
    motion = previous - q;
  }
  else {
    previous = q;
    motion = float2(0.0f);
  }
  finite_motion = finite_motion && mapped && pin_valid;
  uint2 link = texelFetch(srt.ft_links_tx, center, 0).xy;
  /* Links are quantized geometric support, including partial disocclusion.
   * Their sum is a confidence, not a second copy of display interpolation. */
  const bool visibility = (srt.ft_policy & 8) != 0;
  float support_mass = !sky && visibility ? saturate(dot(unpackUnorm4x8(link.y),
                                                        float4(1.0f))) : 1.0f;
  float speed_px = length(motion);
  float crossing = smoothstep(0.3f, 2.75f, speed_px);
  float exposed = 0.0f;
  if (visibility && srt.ft_valid && !sky && !invariant_sensor) {
    float missing = 1.0f - smoothstep(0.18f, 0.92f, support_mass);
    /* Static thin geometry can be valid at just one sensor phase. A
     * moving silhouette or disagreeing background may not borrow it. */
    exposed = missing * max(crossing, smoothstep(0.08f, 0.45f, react));
    if (link.y == 0u && (link.x & 0x30cu) != 0u) {
      exposed = 1.0f;
    }
    react = max(react, exposed);
  }
  uint reflection = 0u;
  bool virtual_veto = false;
  if (srt.ft_virtual_scale > 0 && srt.ft_valid && !sky && guide.z != 0u &&
      link.y != 0u && finite_motion && react < 0.12f && amin > 0.995f) {
    int scale = srt.ft_virtual_scale;
    int2 offset = srt.ft_virtual_phase.xy;
    int2 tile = (center - offset + int2(scale / 2)) / scale;
    int2 source = tile * scale + offset;
    if (inside(source, raster) && inside(tile, textureSize(srt.ft_virtual_tx, 0))) {
      uint2 hit = texelFetch(srt.ft_virtual_tx, tile, 0).xy;
      if (any(notEqual(hit, uint2(0u))) &&
          same_boundary_surface(guide, texelFetch(srt.ft_surface_tx, source, 0)))
      {
        virtual_veto = hit.y == 0u;
        if (!virtual_veto) {
          reflection = hit.y;
          motion += unpackHalf2x16(hit.x);
          previous = q + motion;
        }
      }
    }
  }
  if (virtual_veto) {
    react = 1.0f;
  }
  bool valid = srt.ft_valid && !virtual_veto && finite_motion &&
               (sky || (guide.z != 0u && link.y != 0u)) &&
               all(greaterThanEqual(previous, float2(0.0f))) &&
               all(lessThan(previous, float2(size)));
  float weight = 0.0f;
  float4 old = float4(0.0f);
  float2 metadata = float2(0.0f);
  bool nearby = false;
  /* The visible support of an unchanging pixel is its aperture integral,
   * not a single ray. Evaluate its history once at the same display site
   * only when scene versions and projection are unchanged, its neighborhood
   * is opaque and the current 3x3 samples span the previous estimate.
   * Reprojection with U's per-surface validation is retained for motion. */
  float repeated = 0.0f;
  if (reflection == 0u && invariant_sensor && srt.ft_valid && !sky && guide.z != 0u &&
      finite_motion && dot(motion, motion) < 0.0004f && react < 0.05f && amin > 0.999f &&
      (link.y != 0u || (link.x & 0x30fu) == 0u))
  {
    uint4 previous_center = texelFetch(srt.ft_previous_tx, center, 0);
    float4 h = texelFetch(srt.ft_history_tx, p, 0);
    float3 value = encode_color(h.rgb);
    float3 span = upper_bound - lower_bound;
    float3 margin = min(float3(0.035f), span * 0.2f + 0.003f);
    if (previous_center.z != 0u && h.a > 0.999f &&
        all(greaterThanEqual(value, lower_bound - margin)) &&
        all(lessThanEqual(value, upper_bound + margin)))
    {
      old = h;
      metadata = texelFetch(srt.ft_meta_tx, p, 0).xy;
      weight = 1.0f;
      repeated = 1.0f - smoothstep(0.42f, 1.1f, abs(metadata.y));
      if (repeated > 0.0f && any(notEqual(nearest, center))) {
        /* Limit how much a single phase can perturb a supported pixel
         * just after the camera stops. Never insert a missing sample. */
        float agreement = 1.0f - smoothstep(0.07f, 0.4f, abs(metadata.y));
        metadata.x = max(metadata.x, min(5.0f, srt.ft_age) * agreement);
      }
    }
  }
  if (valid && weight == 0.0f) {
    float2 xy = previous - 0.5f;
    float2 f = fract(xy);
    int2 first = int2(floor(xy));
    int2 reference = int2(int(link.x & 65535u), int(link.x >> 16u)) - 1;
    float4 support = unpackUnorm4x8(link.y);
    /* U validated 3D positions in its own jittered raster. Re-map each
     * display tap to that raster, then require a validated surface there. */
    for (int i = 0; i < 4; ++i) {
      int2 offset = int2(i & 1, i >> 1);
      int2 t = first + offset;
      if (!inside(t, size)) {
        continue;
      }
      float2 prev_pin = film_grid::sensor_to_pinhole(
          float2(t) + 0.5f, uni.uniform_buf.camera, float2(size));
      if (any(isnan(prev_pin)) || any(isinf(prev_pin)) ||
          any(greaterThan(abs(prev_pin), float2(raster) / ratio * 2.0f))) {
        continue;
      }
      int2 pixel = int2(floor(prev_pin * ratio + padding + srt.ft_old_jitter));
      if (!inside(pixel, raster)) {
        continue;
      }
      float virtual_mass = 1.0f;
      uint4 g = texelFetch(srt.ft_previous_tx, pixel, 0);
      if (sky) {
        if (g.x != 0u || g.z != 0u) {
          continue;
        }
      }
      else if (reflection != 0u) {
        /* Validate the actual receiver link above, then independently
         * validate the virtual footprint. They do not share coordinates. */
        if (any(notEqual(g.zw, guide.zw))) {
          continue;
        }
        int scale = srt.ft_virtual_scale;
        int2 offset_old = srt.ft_virtual_phase.zw;
        float2 phase_pos = float2(pixel - offset_old) / float(scale);
        int2 base_cell = int2(floor(phase_pos));
        float2 phase_frac = fract(phase_pos);
        virtual_mass = 0.0f;
        for (int n = 0; n < 4; ++n) {
          int2 shift = int2(n & 1, n >> 1);
          float2 coeff = mix(1.0f - phase_frac, phase_frac, float2(shift));
          int2 tile = base_cell + shift;
          int2 source = tile * scale + offset_old;
          if (coeff.x * coeff.y <= 0.0f || !inside(source, raster) ||
              !inside(tile, textureSize(srt.ft_virtual_old_tx, 0))) {
            continue;
          }
          uint tag = texelFetch(srt.ft_virtual_old_tx, tile, 0).y;
          if ((tag & 1048575u) == (reflection & 1048575u) &&
              abs(int(tag >> 20u) - int(reflection >> 20u)) <= 25 &&
              same_boundary_surface(g, texelFetch(srt.ft_previous_tx, source, 0))) {
            virtual_mass += coeff.x * coeff.y;
          }
        }
        if (virtual_mass < 0.10f) {
          continue;
        }
      }
      else {
        int2 o = pixel - reference;
        if (any(notEqual(g.zw, guide.zw)) || !inside(o, int2(2))) {
          continue;
        }
        if (support[o.x + 2 * o.y] <= 0.0f) {
          continue;
        }
      }
      float2 w = mix(1.0f - f, f, float2(offset));
      float tap = w.x * w.y * virtual_mass;
      if (visibility && !sky && reflection == 0u && !invariant_sensor) {
        int2 o = pixel - reference;
        /* Only attenuate marginal taps while the footprint crosses an
         * edge. The display and raster have different subpixel phases. */
        float confidence = smoothstep(0.0f, 0.045f, support[o.x + 2 * o.y]);
        tap *= mix(1.0f, confidence, max(exposed, crossing * (1.0f - support_mass)));
      }
      old += texelFetch(srt.ft_history_tx, t, 0) * tap;
      metadata += texelFetch(srt.ft_meta_tx, t, 0).xy * tap;
      weight += tap;
    }
    /* At rest the D-grid bilinear footprint can collapse to one pixel. That
     * pixel's jittered R tap may be occluded, even though the validated 3D
     * footprint contains two other reliable taps. Only on a 1:1 undistorted
     * grid, invert the old phase to find a safe adjacent display sample.
     * Never substitute the rejected pixel itself or an unvalidated neighbor. */
    if (reflection == 0u && srt.ft_neighbor && !sky && weight < 0.15f && react < 0.25f &&
        (!visibility || (exposed < 0.05f && (invariant_sensor || support_mass > 0.65f))) &&
        dot(motion, motion) < 0.01f)
    {
      int2 delta = int2(floor(padding + srt.ft_old_jitter + 0.5f));
      int2 chosen = int2(0);
      float best = 0.25f;
      int count = 0;
      for (int i = 0; i < 4; ++i) {
        count += int(support[i] > 0.016f);
        int2 pixel = reference + int2(i & 1, i >> 1);
        int2 t = pixel - delta;
        int2 dist = abs(t - p);
        if (support[i] > best && dist.x + dist.y == 1 && inside(t, size) &&
            inside(pixel, raster))
        {
          best = support[i];
          chosen = t;
        }
      }
      int2 other = center + (chosen - p);
      if (count >= 2 && best > 0.25f && inside(other, raster)) {
        uint4 before = texelFetch(srt.ft_previous_tx, chosen + delta, 0);
        uint4 now = texelFetch(srt.ft_surface_tx, other, 0);
        if (all(equal(before.zw, guide.zw)) && all(equal(now.zw, guide.zw)) &&
            abs(uintBitsToFloat(now.x) - uintBitsToFloat(guide.x)) <=
                0.012f * uintBitsToFloat(guide.x))
        {
          float2 history = texelFetch(srt.ft_meta_tx, chosen, 0).xy;
          float4 alternate = texelFetch(srt.ft_history_tx, chosen, 0);
          if (abs(log2(1.0f + luma(current.rgb)) - log2(1.0f + luma(alternate.rgb))) < 0.35f) {
            nearby = true;
            weight = best;
            old = alternate * best;
            metadata = history * best;
          }
        }
      }
    }
  }
  /* Coverage is an estimate over the whole pixel. At rest the pixel center
   * can switch between two static opaque layers on successive jitter phases.
   * Accept only a repeated boundary: each layer still needs a stable,
   * separately validated surface on BOTH grids at the same cardinal tap.
   * Never bridge a swept receiver, a view change, a new occlusion or alpha.
   * Only the displayed pixel receives this history, never the RT signals. */
  bool boundary = false;
  if (reflection == 0u && (srt.ft_policy & 2) != 0 && srt.ft_valid && srt.ft_neighbor &&
      !sky && guide.z != 0u && finite_motion && dot(motion, motion) < 0.0004f &&
      (weight < 0.15f || nearby) && react < 0.05f && current.a > 0.999f &&
      (link.y != 0u || (link.x & 0x30fu) == 0u))
  {
    uint4 other = texelFetch(srt.ft_previous_tx, center, 0);
    if (invariant_sensor && other.z != 0u) {
      /* A static footprint can contain more than two thin surfaces. Each
       * phase is a sample of the pixel integral, not of its center layer.
       * Only read the exact same display pixel with locally supported color.
       * A one-sided reveal or changed geometry cannot enter this mode. */
      float4 h = texelFetch(srt.ft_history_tx, p, 0);
      float3 err = abs(encode_color(h.rgb) - m);
      if (h.a > 0.999f && all(lessThan(err, 2.0f * sigma + float3(0.002f)))) {
        metadata = texelFetch(srt.ft_meta_tx, p, 0).xy;
        old = h;
        weight = 1.0f;
        nearby = false;
        boundary = true;
      }
    }
    else if (other.z != 0u && !same_boundary_surface(guide, other)) {
      bool found_a = false;
      bool found_b = false;
      for (int i = 0; i < 4; ++i) {
        int2 off = (i & 1) == 0 ? int2(1, 0) : int2(0, 1);
        int2 t = center + off * (i < 2 ? 1 : -1);
        if (!inside(t, raster)) {
          continue;
        }
        uint4 current_site = texelFetch(srt.ft_surface_tx, t, 0);
        uint4 previous_site = texelFetch(srt.ft_previous_tx, t, 0);
        if (!same_boundary_surface(current_site, previous_site) ||
            texelFetch(srt.ft_links_tx, t, 0).y == 0u) {
          continue;
        }
        float z = reverse_z::read(texelFetch(srt.ft_depth_tx, t, 0).x);
        float2 speed = srt.cameras.resolve_local(views, srt.ft_velocity_tx, t, z).xy *
                       float2(raster);
        if (dot(speed, speed) < 0.0004f) {
          found_a = found_a || same_boundary_surface(guide, current_site);
          found_b = found_b || same_boundary_surface(other, current_site);
        }
      }
      if (found_a && found_b) {
        float4 h = texelFetch(srt.ft_history_tx, p, 0);
        float3 err = abs(encode_color(h.rgb) - m);
        if (h.a > 0.999f && all(lessThan(err, 2.25f * sigma + float3(0.003f)))) {
          metadata = texelFetch(srt.ft_meta_tx, p, 0).xy;
          old = h;
          weight = 1.0f;
          nearby = false;
          boundary = true;
        }
      }
    }
  }
  float2 dc = float2(center) + 0.5f - base;
  float coverage = max(0.25f, exp2(-2.0f * dot(dc, dc)));
  float age = 0.0f;
  float y = log2(1.0f + luma(current.rgb));
  bool reconstructed = (srt.ft_policy & 1) != 0;
  float stationary = 0.0f;
  float phase_confidence = 0.0f;
  float flat_support = 0.0f;
  float delta_y = 0.0f;
  float innovation = 0.0f;
  if (weight >= 0.15f) {
    metadata /= weight;
    old = finite_color(old / weight);
    float motion_factor = saturate(length(motion) * 0.045f);
    react = max(react, saturate(3.0f * abs(current.a - old.a)));
    float previous_y = log2(1.0f + luma(old.rgb));
    float luminance_delta = abs(y - previous_y);
    float repeatable = 0.0f;
    if (!nearby) {
      /* At rest a subpixel edge repeatedly changes sides. Discount one
       * innovation inside its measured variance. Never relax alpha,
       * independent composition or the geometry/reprojection tests. */
      float quality = smoothstep(0.75f, 0.99f, weight) *
                      (1.0f - smoothstep(0.15f, 1.50f, length(motion)));
      float spatial = smoothstep(0.035f, 0.25f, sigma.x / max(0.012f, m.x));
      repeatable = quality * spatial * (1.0f - react);
      luminance_delta = max(0.0f, luminance_delta - repeatable * min(0.65f, 3.0f * sigma.x));
    }
    luminance_delta *= 1.0f - repeated;
    react = max(react, smoothstep(0.15f, 1.0f, luminance_delta));
    {
      /* Signed normalized innovations survive a multi-tap reprojection.
       * A sustained change and a zero-mean fluctuation must not receive the
       * same blend. Limit the response in the dark via a soft luminance floor.
       * No invalid geometric support can be reactivated by this estimator. */
      float current_l = max(luma(current.rgb), 0.0f);
      float old_l = max(luma(old.rgb), 0.0f);
      float scale_l = 0.012f + 0.5f * (current_l + old_l);
      delta_y = clamp((current_l - old_l) / scale_l, -1.5f, 1.5f);
      innovation = mix(metadata.y, delta_y, 0.45f);
      float local = sigma.x / max(m.x + 0.012f, 0.012f);
      float detail = smoothstep(0.045f, 0.26f, local);
      float trend = smoothstep(0.12f, 0.55f, abs(innovation)) *
                       smoothstep(0.05f, 0.36f, abs(delta_y));
      float change = smoothstep(0.27f, 0.88f, abs(delta_y));
      float speed = smoothstep(2.0f, 13.0f, length(motion));
      float confidence = smoothstep(0.48f, 0.98f, weight) *
                         (1.0f - max(react, speed)) * (1.0f - detail);
      phase_confidence = nearby ? 0.0f : confidence;
      if (visibility && !nearby && !boundary && reflection == 0u && !sky &&
          raw.a < 0.005f && amin > 0.995f && link.y != 0u)
      {
        /* Extend only a low-gradient, independently verified patch. Keep
         * the short branch on a sustained luminance drift, even at rest. */
        float drift = smoothstep(0.035f, 0.22f, abs(innovation)) *
                      smoothstep(0.0f, 0.04f, delta_y * metadata.y);
        float stable = smoothstep(0.83f, 0.995f, min(weight, support_mass)) *
                       (1.0f - smoothstep(0.015f, 0.12f, local));
        flat_support = stable * (1.0f - max(react, drift)) *
                       (1.0f - smoothstep(3.0f, 14.0f, speed_px));
      }
      /* A stationary, well-covered edge can be sub-pixel text or a highlight.
       * Jitter is expected to move the sample to both sides of it. Respond to
       * a persistent signed change, not to a single sub-pixel excursion. */
      float still = 1.0f - smoothstep(0.5f, 3.0f, length(motion));
      float support = nearby ? 0.0f : smoothstep(0.78f, 0.99f, weight) * (1.0f - react);
      float subpixel = support * still * (1.0f - trend);
      phase_confidence = max(phase_confidence, subpixel);
      /* At low velocity a virtual image or a sliver of text can jitter across
       * a pixel without any change in coverage. Give the signed residual a
       * chance to cancel. A cut, a new surface or a persistent innovation
       * still suppresses the previous estimate. */
      {
        stationary = still * support;
        float coherence = smoothstep(0.18f, 0.65f, abs(metadata.y)) *
                          smoothstep(0.0f, 0.28f, delta_y * metadata.y);
        coherence *= 1.0f - repeatable * (1.0f - smoothstep(0.4f, 0.95f, abs(metadata.y)));
        trend *= 1.0f - stationary * (1.0f - coherence);
        subpixel = max(subpixel, stationary * (1.0f - coherence));
      }
      float unstable = max(trend, change * (1.0f - subpixel)) * (1.0f - 0.45f * detail);
      react = max(react, unstable * (1.0f - repeated));
      coverage = mix(coverage, 0.63f, 0.5f * phase_confidence);
    }
    if (srt.ft_clip) {
      float3 history = encode_color(old.rgb);
      float gamma = mix(2.1f, 0.85f, max(react, motion_factor));
      float3 extent = gamma * sigma + float3(0.0025f, 0.003f, 0.003f);
      if (srt.ft_response) {
        /* Low-light path variance can move a coherent neighborhood together.
         * Allow the validated estimate to survive this common-mode change.
         * Never expand a disoccluded, reactive or fast-moving footprint. */
        float support = smoothstep(0.55f, 0.98f, weight) * (1.0f - react);
        float stable = support * (1.0f - smoothstep(1.0f, 12.0f, length(motion)));
        float floor_y = 0.002f + min(0.045f, 0.27f * max(m.x, 0.0f));
        extent += stable * float3(floor_y, floor_y * 0.55f, floor_y * 0.55f);
      }
      if (invariant_sensor && repeated > 0.0f) {
        extent = max(extent, repeated * (max(upper_bound - m, m - lower_bound) + 0.002f));
      }
      float3 direction = history - m;
      float distance = reduce_max(abs(direction) / extent);
      if (distance > 1.0f) {
        old.rgb = decode_color(m + direction / distance);
      }
      old.a = clamp(old.a, amin, amax);
    }
    age = min(metadata.x, srt.ft_age) * (1.0f - react) * saturate(weight * 1.5f);
    if (srt.ft_response) {
      /* An inset or a specular image can move independently of its receiver.
       * Large innovations spend at most a fraction of one frame of trust. */
      float change = luminance_delta;
      float response = smoothstep(0.045f + 2.0f * sigma.x, 0.35f + 3.0f * sigma.x, change);
      float wrong_layer = (1.0f - smoothstep(0.15f, 0.72f, weight)) *
                          smoothstep(0.5f, 3.0f, length(motion));
      age *= 1.0f - max(response, wrong_layer);
    }
    {
      /* RELAX already denoises individual lobes. Limit the display history
       * on detail, moving highlights, newly visible and ambiguous surfaces.
       * Preserve area coverage only on well supported, low contrast patches. */
      float max_length = reconstructed ? 3.0f : 5.0f;
      float allowed = min(8.0f + 4.0f * repeated, srt.ft_age);
      float responsive = max(react, smoothstep(4.0f, 20.0f, length(motion)));
      float limit = mix(max_length, allowed, max(phase_confidence, stationary));
      /* A receiver with full geometry support can amortize Monte Carlo
       * error across camera motion. Keep edges, independent highlights
       * and signed lighting drift on the short path. */
      limit = mix(limit, max(limit, min(srt.ft_age, 14.0f)), flat_support);
      responsive *= 1.0f - 0.70f * flat_support;
      coverage *= 1.0f - 0.28f * flat_support;
      age = min(age, mix(limit, min(limit, 1.5f), responsive));
      if (repeated > 0.0f) {
        coverage = mix(coverage, 1.0f, repeated);
      }
    }
    if (exposed > 0.0f) {
      /* A partially swept background gets less than a frame of old
       * support. A complete rejection can never be resurrected here. */
      age = min(age, mix(age, min(0.5f * coverage, age), exposed));
    }
    if (reflection != 0u) {
      /* A high confidence virtual point may carry a short display history.
       * Do not treat its motion as receiver samples for direct light or GI. */
      float max_virtual = 3.5f;
      if (visibility && invariant_sensor && !boundary && weight > 0.99f &&
          min(support_mass, amin) > 0.98f && dot(motion, motion) < 0.0004f)
      {
        /* All virtual taps have already passed target, distance and
         * receiver checks. Only an unchanged view can cover an entire
         * 2x2 ray cycle. Never carry this age into a moving highlight. */
        float steady = 1.0f - smoothstep(0.06f, 0.30f, abs(innovation)) *
                                  smoothstep(0.0f, 0.08f, delta_y * metadata.y);
        max_virtual = mix(3.5f, 8.0f, steady);
      }
      age = min(age, mix(max_virtual, 1.0f, max(react, smoothstep(1.0f, 10.0f, length(motion)))));
    }
    if (boundary) {
      /* A moving silhouette must not inherit the stale foreground.
       * Keep stationary text and fine edges on the normal coverage path. */
      float sweep = visibility ? crossing * (1.0f - repeated) : 0.0f;
      age = min(age, mix(3.0f, coverage * 0.33f, sweep));
    }
    if (nearby) {
      /* At most one quarter of the final color. Never inherit a full-length
       * history from an adjacent pixel. */
      age = min(age, coverage / 3.0f);
    }
  }
  /* Make a rejected history exactly zero even with approximate reciprocal. */
  if (correct_detail && amin > 0.995f && react < 0.12f && !sky && exposed < 0.05f) {
    /* The history has already been clipped to the unmodified sensor
     * footprint. Retain low-contrast noise filtering, avoid ringing at
     * uncovered contours and never use sharpening as a history guide. */
    float detail = smoothstep(0.060f, 0.24f, sigma.x / (0.012f + max(0.0f, m.x)));
    float moving = smoothstep(0.1f, 1.7f, length(motion));
    float trust = smoothstep(0.70f, 0.99f, weight) * (1.0f - smoothstep(0.0f, 0.12f, react));
    float3 bound = max(current.rgb, float3(0.0f)) * 0.12f;
    current.rgb += clamp(curvature * (0.035f + 0.02f * moving), -bound, bound) *
                   (trust * detail);
  }
  float amount = age > 0.0f ? coverage / (coverage + age) : 1.0f;
  float4 color = finite_color(age > 0.0f ? mix(old, current, amount) : current);
  /* Match Film::store_combined at the output only, after signed filtering. */
  color.rgb = max(color.rgb, float3(0.0f));
  if (color.a > 0.995f) {
    color.a = 1.0f;
  }
  /* Quantize once in storage, after all scene-linear reconstruction. */
  float next_age = min(age + coverage, srt.ft_age);
  imageStore(srt.ft_color_img, p, color);
  float next_y = age > 0.0f ? innovation : 0.0f;
  imageStore(srt.ft_meta_img, p, float4(next_age, next_y, 0.0f, 0.0f));
  if (all(equal(imageSize(srt.ft_signal_img), size))) {
    imageStore(srt.ft_signal_img, p, float4(clamp(motion, float2(-65000.0f), float2(65000.0f)),
                                             react, 1.0f - amount));
  }
  if (all(equal(imageSize(srt.ft_check_img), size))) {
    /* Bitfield, not interpolated data. 0..8 rejection; 9..11 source/acceptance;
     * 12..21 reasons from U; 22 validated adjacent sample; 23 static support; top byte coverage. */
    uint flags = uint(!srt.ft_valid) | (uint(!pin_valid) << 1u) |
                 (uint(vector_invalid) << 2u) | (uint(!mapped) << 3u) |
                 (uint(!sky && guide.z == 0u) << 4u) |
                 (uint(!sky && link.y == 0u) << 5u) |
                 (uint(finite_motion && (any(lessThan(previous, float2(0.0f))) ||
                                         any(greaterThanEqual(previous, float2(size))))) << 6u) |
                 (uint(valid && weight < 0.15f) << 7u) |
                 (uint(react >= 1.0f) << 8u) |
                 (uint(sky) << 9u) | (uint(any(notEqual(anchor, center))) << 10u) |
                 (uint(age > 0.0f) << 11u) |
                 ((link.y == 0u ? link.x & 1023u : 0u) << 12u) |
                 (uint(nearby) << 22u) | (uint(boundary || repeated > 0.0f) << 23u) |
                 (uint(saturate(weight) * 255.0f + 0.5f) << 24u);
    imageStore(srt.ft_check_img, p, uint4(uint(center.x) | (uint(center.y) << 16u), flags, 0u, 0u));
  }
}

/* This pass executes once per output frame, after all independent samples.
 * No cache update, surface modification or time stepping occurs here. */
struct Sequence {
  [[sampler(0)]] sampler2D sq_cur;
  [[sampler(1)]] sampler2D sq_prior;
  [[sampler(2)]] usampler2D sq_geometry;
  [[sampler(3)]] usampler2D sq_old;
  [[sampler(4)]] sampler2D sq_front;
  [[sampler(5)]] sampler2D sq_raw;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D sq_out;
  [[image(1, write, UINT_32)]] uimage2D sq_check;
  [[image(2, write, UINT_32_32_32_32)]] uimage2D sq_save;
  [[push_constant]] const bool sq_reuse;
  [[push_constant]] const bool sq_coverage;
  [[push_constant]] const float4x4 sq_prev_vp;
  [[push_constant]] const float4 sq_prev_z;
};

[[compute, local_size(8, 8)]]
void sequence([[resource_table]] Sequence &srt,
              [[resource_table]] const Uniform &uni,
              [[resource_table]] const draw::View &views,
              [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.sq_out);
  if (!inside(p, size)) {
    return;
  }
  int border = uni.uniform_buf.film.overscan;
  int2 r = p + border;
  int2 raster = size + 2 * border;
  float4 cur = texelFetch(srt.sq_cur, p, 0);
  uint4 geom = texelFetch(srt.sq_geometry, r, 0);
  bool usable = geom.z != 0u && cur.a > 0.998f;
  if (srt.sq_coverage && usable) {
    float4 raw = texelFetch(srt.sq_raw, r, 0);
    float2 early = texelFetch(srt.sq_front, r, 0).xy;
    usable = abs(log2(1.0f + max(luma(raw.rgb), 0.0f)) - early.x) < 0.003f &&
             abs(raw.a - early.y) < 0.001f;
  }
  uint state = usable ? 1u : 0u;
  float weight = 0.0f;
  float3 previous = float3(0.0f);
  if (srt.sq_reuse && usable) {
    const ViewMatrices view = views.get(0);
    float2 uv = (float2(r) + 0.5f) / float2(raster);
    float depth = view.depth_view_to_screen(-uintBitsToFloat(geom.x));
    float3 P = view.point_screen_to_world(float3(uv, depth));
    float4 clip = srt.sq_prev_vp * float4(P, 1.0f);
    float expected = dot(srt.sq_prev_z, float4(P, 1.0f));
    float3 N = ddgi::oct_decode(unpackSnorm2x16(geom.y));
    float2 t = (clip.xy / max(clip.w, 1.0e-6f) * 0.5f + 0.5f) * float2(raster) -
               float(border) - 0.5f + uni.uniform_buf.film.subpixel_offset;
    if (clip.w > 0.0f && expected > 0.0f && all(greaterThan(t, float2(-1.0f))) &&
        all(lessThan(t, float2(size)))) {
      for (int i = 0; i < 4; ++i) {
        int2 q = int2(floor(t)) + int2(i & 1, i >> 1);
        if (!inside(q, size)) {
          continue;
        }
        uint4 old = texelFetch(srt.sq_old, q, 0);
        if (any(notEqual(old.zw, geom.zw))) {
          continue;
        }
        float agreement = dot(N, ddgi::oct_decode(unpackSnorm2x16(old.y)));
        float dz = abs(uintBitsToFloat(old.x) - expected);
        if (agreement < 0.975f || dz > max(0.003f, 0.012f * expected)) {
          continue;
        }
        float4 color = texelFetch(srt.sq_prior, q, 0);
        if (color.a < 0.998f || any(isnan(color)) || any(isinf(color))) {
          continue;
        }
        float2 w = max(float2(0.0f), 1.0f - abs(float2(q) - t));
        float tap = w.x * w.y * saturate(agreement);
        previous += color.rgb * tap;
        weight += tap;
      }
    }
  }
  if (weight > 0.25f) {
    float3 mean = float3(0.0f);
    float3 moment = float3(0.0f);
    float count = 0.0f;
    for (int i = 0; i < 9; ++i) {
      int2 q = p + int2(i % 3 - 1, i / 3 - 1);
      if (!inside(q, size)) {
        continue;
      }
      uint4 other = texelFetch(srt.sq_geometry, q + border, 0);
      if (any(notEqual(other.zw, geom.zw))) {
        continue;
      }
      float3 value = colorspace::YCoCg_from_scene_linear(texelFetch(srt.sq_cur, q, 0).rgb);
      mean += value;
      moment += value * value;
      count += 1.0f;
    }
    if (count >= 3.0f) {
      mean /= count;
      float3 sigma = sqrt(max(moment / count - mean * mean, float3(0.0f)));
      float3 history = colorspace::YCoCg_from_scene_linear(previous / weight);
      float3 bound = 1.6f * sigma + float3(0.001f);
      float3 offset = history - mean;
      float ratio = reduce_max(abs(offset) / bound);
      history = mean + offset / max(1.0f, ratio);
      float delta = abs(luma(previous / weight) - luma(cur.rgb));
      float tolerance = 0.01f + sigma.x + 0.05f * abs(luma(cur.rgb));
      float trust = 1.0f - smoothstep(1.0f, 3.0f, delta / tolerance);
      /* Match chroma before clipping. An equal-luminance color cut can pass
       * both a luma gate and a broad neighborhood box at a checker edge. */
      float2 chroma = colorspace::YCoCg_from_scene_linear(cur.rgb).yz;
      float2 old_chroma = colorspace::YCoCg_from_scene_linear(previous / weight).yz;
      float scale = 0.01f + 0.08f * max(abs(luma(cur.rgb)), abs(luma(previous / weight)));
      float chroma_delta = reduce_max(abs(old_chroma - chroma));
      trust *= 1.0f - smoothstep(scale, 3.0f * scale, chroma_delta);
      float strength = 0.6f * trust * saturate(weight);
      if (strength > 0.0f) {
        cur.rgb = mix(cur.rgb, colorspace::scene_linear_from_YCoCg(history), strength);
        state = 2u;
      }
    }
  }
  imageStore(srt.sq_save, p, usable ? geom : uint4(0u));
  if (state == 2u) {
    cur.rgb = clamp(cur.rgb, float3(0.0f), float3(65000.0f));
  }
  imageStore(srt.sq_out, p, cur);
  if (all(equal(imageSize(srt.sq_check), size))) {
    imageStore(srt.sq_check, p, uint4(state, 0u, 0u, 0u));
  }
}

}  // namespace eevee::film_temporal

PipelineCompute eevee_hwrt_film_panorama(eevee::film_temporal::panorama);
PipelineCompute eevee_hwrt_film_integrate(eevee::film_temporal::integrate);
PipelineGraphic eevee_hwrt_film_present(eevee::film_temporal::present_vert,
                                       eevee::film_temporal::present_frag);
PipelineCompute eevee_hwrt_film_coverage(eevee::film_temporal::coverage);
PipelineCompute eevee_hwrt_film_resolve(eevee::film_temporal::resolve);
PipelineCompute eevee_hwrt_film_sequence(eevee::film_temporal::sequence);
