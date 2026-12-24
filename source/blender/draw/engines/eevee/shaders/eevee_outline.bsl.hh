/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_outline_lib.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"

namespace eevee::outline {

/* -------------------------------------------------------------------- */
/** \name Outline Edge Detection Pass
 * \{ */

struct DetectResources {
  [[sampler(0)]] const sampler2DDepth depth_tx;
  [[sampler(1)]] const sampler2D prepass_normal_tx;
  [[sampler(2)]] const sampler2D outline_color_tx;
  [[sampler(3)]] const usampler2D outline_info_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D out_outline_seed_img;
};

float outline_edge_width_factor(float strength, float threshold, float range, float edge_width)
{
  if (strength <= threshold) {
    return 0.0f;
  }
  if (range <= 0.0f) {
    return edge_width;
  }
  const float t = saturate((strength - threshold) / range);
  return t * edge_width;
}

float outline_pixel_world_size_at(ViewMatrices view, float depth, int2 extent, int2 texel)
{
  float2 uv = (float2(texel) + 0.5f) / float2(extent);
  int2 next_texel = min(texel + int2(1, 0), extent - int2(1));
  float2 next_uv = (float2(next_texel) + 0.5f) / float2(extent);
  return distance(view.point_screen_to_view(float3(uv, depth)),
                  view.point_screen_to_view(float3(next_uv, depth)));
}

float3 outline_fetch_view(ViewMatrices view,
                          const sampler2DDepth depth_tx,
                          int2 t,
                          int2 texel_max,
                          int2 extent)
{
  int2 ct = clamp(t, int2(0), texel_max);
  float d = reverse_z::read(texelFetch(depth_tx, ct, 0).r);
  float2 uv = (float2(ct) + 0.5f) / float2(extent);
  return view.point_screen_to_view(float3(uv, d));
}

float3 outline_reconstruct_normal(ViewMatrices view,
                                  const sampler2DDepth depth_tx,
                                  int2 texel,
                                  int2 extent,
                                  float3 current_view_direction)
{
  const int2 texel_max = extent - int2(1);

  const float3 t0 = outline_fetch_view(view, depth_tx, texel, texel_max, extent);
  const float3 x1 = outline_fetch_view(view, depth_tx, texel + int2(-1, 0), texel_max, extent);
  const float3 x2 = outline_fetch_view(view, depth_tx, texel + int2(1, 0), texel_max, extent);
  const float3 y1 = outline_fetch_view(view, depth_tx, texel + int2(0, -1), texel_max, extent);
  const float3 y2 = outline_fetch_view(view, depth_tx, texel + int2(0, 1), texel_max, extent);

  const float3 x = (abs(x1.z - t0.z) < abs(x2.z - t0.z)) ? x1 : x2;
  const float3 y = (abs(y1.z - t0.z) < abs(y2.z - t0.z)) ? y1 : y2;

  float3 n = normalize(cross(x - t0, y - t0));
  n = (dot(n, current_view_direction) < 0.0f) ? n : -n;
  return view.normal_view_to_world(n);
}

float3 outline_surface_normal_or_reconstructed(const ::gbuffer::Reader &reader,
                                               const sampler2D prepass_normal_tx,
                                               int2 texel,
                                               float3 reconstructed_normal,
                                               bool use_prepass_normal,
                                               bool &has_surface_normal)
{
  const gbuffer::Header header = reader.read_header(texel);
  if (!header.is_empty()) {
    has_surface_normal = true;
    return reader.read_normal(texel);
  }

  if (use_prepass_normal) {
    const float3 packed_normal = texelFetch(prepass_normal_tx, texel, 0).rgb;
    if (any(greaterThan(packed_normal, float3(0.0f)))) {
      has_surface_normal = true;
      return normalize(packed_normal * 2.0f - 1.0f);
    }
  }

  has_surface_normal = false;
  return reconstructed_normal;
}

[[compute, local_size(8, 8)]]
void detect_comp([[resource_table]] DetectResources &srt,
                 [[resource_table]] const draw::View &views,
                 [[resource_table]] const ::gbuffer::Reader &reader,
                 [[global_invocation_id]] const uint3 global_id)
{
  const int2 texel = int2(global_id.xy);
  const int2 extent = imageSize(srt.out_outline_seed_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  const bool use_prepass_normal = all(equal(textureSize(srt.prepass_normal_tx, 0), extent));
  const float4 outline_color = texelFetch(srt.outline_color_tx, texel, 0);
  const uint4 outline_info = texelFetch(srt.outline_info_tx, texel, 0);
  const float line_width = outline_width_unpack(outline_info.r);
  const float depth_threshold_input = outline_depth_threshold_unpack(outline_info.g);
  const float depth_threshold_range_input = outline_depth_threshold_range_unpack(outline_info.r);
  const float depth_edge_width = outline_depth_edge_width_unpack(outline_info.r);
  const float normal_threshold_input = outline_normal_threshold_unpack(outline_info.b);
  const float normal_threshold_range = outline_normal_threshold_range_unpack(outline_info.g);
  const float normal_edge_width = outline_normal_edge_width_unpack(outline_info.g);
  const float id_edge_width = outline_id_edge_width_unpack(outline_info.b);
  const bool use_depth_outline = depth_threshold_input < 1.0f;
  const bool use_normal_outline = normal_threshold_input < 1.0f;
  const bool use_geometry_outline = use_depth_outline || use_normal_outline;
  const bool center_id_edge = outline_id_edge_unpack(outline_info.a);
  const float depth_threshold = use_depth_outline ? pow(depth_threshold_input, 10.0f) * 999.0f +
                                                        1.0f :
                                                    0.0f;
  const float depth_threshold_range = (use_depth_outline && depth_threshold_range_input > 0.0f) ?
                                          pow(depth_threshold_range_input, 10.0f) * 1000.0f :
                                          0.0f;
  const float normal_threshold = max(0.01f, normal_threshold_input);

  if (line_width <= 0.0f || outline_color.a <= 0.0f || (!center_id_edge && !use_geometry_outline))
  {
    imageStore(srt.out_outline_seed_img, texel, float4(0.0f));
    return;
  }

  const float center_depth = reverse_z::read(texelFetch(srt.depth_tx, texel, 0).r);
  if (center_depth >= 1.0f) {
    imageStore(srt.out_outline_seed_img, texel, float4(0.0f));
    return;
  }

  const uint center_outline_id = outline_id_unpack(outline_info.a);
  ViewMatrices view = views.get(0);

  float3 center_position = float3(0.0f);
  float3 center_normal = float3(0.0f);
  float3 true_normal_camera = float3(0.0f);
  float3 current_view_direction = float3(0.0f);
  bool mask_only_outline = false;

  if (use_geometry_outline) {
    const float2 center_uv = (float2(texel) + 0.5f) / float2(extent);
    center_position = view.point_screen_to_view(float3(center_uv, center_depth));
    current_view_direction = view.point_screen_to_view(float3(center_uv, 1.0f));

    float3 true_normal = float3(0.0f);
    for (int x = -1; x <= 1; x++) {
      for (int y = -1; y <= 1; y++) {
        const int2 sample_texel = texel + int2(x, y);
        if (any(lessThan(sample_texel, int2(0))) || any(greaterThanEqual(sample_texel, extent))) {
          continue;
        }
        true_normal += outline_reconstruct_normal(
            view, srt.depth_tx, sample_texel, extent, current_view_direction);
      }
    }
    true_normal = normalize(true_normal);
    if (any(isnan(true_normal))) {
      imageStore(srt.out_outline_seed_img, texel, float4(0.0f));
      return;
    }
    bool center_has_surface_normal = false;
    const float3 center_surface_normal = outline_surface_normal_or_reconstructed(
        reader, srt.prepass_normal_tx, texel, true_normal, use_prepass_normal, center_has_surface_normal);
    const float center_normal_alignment = dot(center_surface_normal, true_normal);
    center_normal = (center_has_surface_normal && center_normal_alignment > 0.5f) ?
                        center_surface_normal :
                        true_normal;
    mask_only_outline = !(center_has_surface_normal && center_normal_alignment > 0.5f);
    true_normal_camera = view.normal_world_to_view(true_normal);
  }

  const int2 offsets[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
  float max_delta_distance = 0.0f;
  float max_delta_angle = 0.0f;
  bool has_id_edge = false;
  float seed_line_width = line_width;

  for (int i = 0; i < 4; i++) {
    const int2 sample_texel = texel + offsets[i];
    if (any(lessThan(sample_texel, int2(0))) || any(greaterThanEqual(sample_texel, extent))) {
      continue;
    }

    const float sample_depth = reverse_z::read(texelFetch(srt.depth_tx, sample_texel, 0).r);
    const bool center_is_not_behind_sample = center_depth <= sample_depth + 1.0e-5f;

    if (center_id_edge && center_is_not_behind_sample) {
      const uint4 sample_outline_info = texelFetch(srt.outline_info_tx, sample_texel, 0);
      const float sample_line_width = outline_width_unpack(sample_outline_info.r);
      const uint sample_outline_id = outline_id_unpack(sample_outline_info.a);
      if (sample_outline_id != center_outline_id) {
        has_id_edge = true;
        seed_line_width = max(seed_line_width, sample_line_width);
      }
    }

    if (use_geometry_outline && !mask_only_outline && center_is_not_behind_sample) {
      const float3 sample_true_normal = outline_reconstruct_normal(
          view, srt.depth_tx, sample_texel, extent, current_view_direction);
      bool sample_has_surface_normal = false;
      const float3 sample_surface_normal = outline_surface_normal_or_reconstructed(
          reader, srt.prepass_normal_tx, sample_texel, sample_true_normal, use_prepass_normal, sample_has_surface_normal);
      const float sample_normal_alignment = dot(sample_surface_normal, sample_true_normal);
      const float3 sample_normal = (sample_has_surface_normal && sample_normal_alignment > 0.5f) ?
                                       sample_surface_normal :
                                       sample_true_normal;
      const float2 s_uv = (float2(sample_texel) + 0.5f) / float2(extent);
      const float3 sample_position = view.point_screen_to_view(float3(s_uv, sample_depth));
      const float delta_normal = dot(center_normal, sample_normal);
      const float plane_distance = dot(true_normal_camera, center_position);
      const float sample_plane_distance = dot(true_normal_camera, sample_position);
      const float pixel_world_size = max(
          outline_pixel_world_size_at(view, sample_depth, extent, sample_texel), 1e-6f);
      const float delta_distance = abs(plane_distance - sample_plane_distance) / pixel_world_size;

      if (use_depth_outline) {
        max_delta_distance = max(max_delta_distance, delta_distance);
      }
      if (use_normal_outline) {
        max_delta_angle = max(max_delta_angle, 1.0f - delta_normal);
      }
    }
  }

  const bool has_silhouette = has_id_edge || (!mask_only_outline && use_depth_outline &&
                                              max_delta_distance > depth_threshold);
  const bool has_internal_edge = !mask_only_outline && use_normal_outline &&
                                 max_delta_angle > normal_threshold;

  float4 out_seed = float4(0.0f);
  if (has_silhouette || has_internal_edge) {
    float width_factor = 0.0f;
    if (has_id_edge) {
      width_factor = max(width_factor, id_edge_width);
    }
    if (has_silhouette && !has_id_edge) {
      width_factor = max(width_factor,
                         outline_edge_width_factor(max_delta_distance,
                                                   depth_threshold,
                                                   depth_threshold_range,
                                                   depth_edge_width));
    }
    if (has_internal_edge) {
      width_factor = max(width_factor,
                         outline_edge_width_factor(max_delta_angle,
                                                   normal_threshold,
                                                   normal_threshold_range,
                                                   normal_edge_width));
    }
    out_seed = float4(width_factor, 0.0f, 0.0f, seed_line_width);
  }
  imageStore(srt.out_outline_seed_img, texel, out_seed);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Outline Factor Blur Pass
 * \{ */

struct FactorBlurResources {
  [[sampler(0)]] const sampler2D outline_seed_tx;
  [[sampler(1)]] const usampler2D outline_info_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D out_outline_seed_img;
};

[[compute, local_size(8, 8)]]
void factor_blur_comp([[resource_table]] FactorBlurResources &srt,
                      [[global_invocation_id]] const uint3 global_id)
{
  const int2 texel = int2(global_id.xy);
  const int2 extent = imageSize(srt.out_outline_seed_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  const float4 center = texelFetch(srt.outline_seed_tx, texel, 0);
  if (center.a <= 0.0f) {
    imageStore(srt.out_outline_seed_img, texel, center);
    return;
  }

  const uint center_id = outline_id_unpack(texelFetch(srt.outline_info_tx, texel, 0).a);
  float factor_sum = clamp(center.r, 0.0f, 1.0f);
  float weight_sum = 1.0f;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      const int2 tap = texel + int2(dx, dy);
      if (any(lessThan(tap, int2(0))) || any(greaterThanEqual(tap, extent))) {
        continue;
      }
      const float4 neighbor = texelFetch(srt.outline_seed_tx, tap, 0);
      if (neighbor.a <= 0.0f) {
        continue;
      }
      if (outline_id_unpack(texelFetch(srt.outline_info_tx, tap, 0).a) != center_id) {
        continue;
      }
      factor_sum += clamp(neighbor.r, 0.0f, 1.0f);
      weight_sum += 1.0f;
    }
  }

  imageStore(
      srt.out_outline_seed_img, texel, float4(factor_sum / weight_sum, 0.0f, 0.0f, center.a));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Outline JFA Init & Step Passes
 * \{ */

struct JfaInitResources {
  [[sampler(0)]] const sampler2D outline_seed_tx;
  [[image(0, write, SFLOAT_32_32)]] image2D out_jfa_img;
};

[[compute, local_size(8, 8)]]
void jfa_init_comp([[resource_table]] JfaInitResources &srt,
                   [[global_invocation_id]] const uint3 global_id)
{
  const int2 texel = int2(global_id.xy);
  const int2 extent = imageSize(srt.out_jfa_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  const float4 seed = texelFetch(srt.outline_seed_tx, texel, 0);
  const float2 coord = (seed.a > 0.0f) ? (float2(texel) + 0.5f) : float2(-1e10f);
  imageStore(srt.out_jfa_img, texel, float4(coord, 0.0f, 0.0f));
}

struct JfaStepResources {
  [[image(0, read, SFLOAT_32_32)]] image2D jfa_in_img;
  [[image(1, write, SFLOAT_32_32)]] image2D jfa_out_img;
  [[push_constant]] const int jfa_step_size;
};

[[compute, local_size(OUTLINE_JFA_STEP_GROUP_SIZE, OUTLINE_JFA_STEP_GROUP_SIZE)]]
void jfa_step_comp([[resource_table]] JfaStepResources &srt,
                   [[global_invocation_id]] const uint3 global_id)
{
  const int2 texel = int2(global_id.xy);
  const int2 extent = imageSize(srt.jfa_out_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  float2 best_coord = imageLoad(srt.jfa_in_img, texel).rg;
  float best_dist_sq = 1e20f;
  if (best_coord.x > -1e9f) {
    float2 diff = float2(texel) + 0.5f - best_coord;
    best_dist_sq = dot(diff, diff);
  }

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      const int2 sample_texel = texel + int2(dx, dy) * srt.jfa_step_size;
      if (any(lessThan(sample_texel, int2(0))) || any(greaterThanEqual(sample_texel, extent))) {
        continue;
      }
      const float2 sample_coord = imageLoad(srt.jfa_in_img, sample_texel).rg;
      if (sample_coord.x < -1e9f) {
        continue;
      }
      const float2 diff = float2(texel) + 0.5f - sample_coord;
      const float dist_sq = dot(diff, diff);
      if (dist_sq < best_dist_sq) {
        best_dist_sq = dist_sq;
        best_coord = sample_coord;
      }
    }
  }

  imageStore(srt.jfa_out_img, texel, float4(best_coord, 0.0f, 0.0f));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Outline Resolve & Composite Pass
 * \{ */

struct ResolveResources {
  [[sampler(0)]] const sampler2DDepth depth_tx;
  [[sampler(1)]] const sampler2D outline_seed_tx;
  [[sampler(2)]] const sampler2D outline_color_tx;
  [[sampler(3)]] const usampler2D outline_info_tx;
  [[sampler(4)]] const sampler2D jfa_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2D combined_img;
};

[[compute, local_size(8, 8)]]
void resolve_comp([[resource_table]] ResolveResources &srt,
                  [[global_invocation_id]] const uint3 global_id)
{
  const int2 texel = int2(global_id.xy);
  const int2 extent = imageSize(srt.combined_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  const float2 seed_coord = texelFetch(srt.jfa_tx, texel, 0).rg;
  if (seed_coord.x < -1e9f) {
    return;
  }

  const int2 seed_texel = int2(seed_coord);
  const float2 offset = float2(texel) + 0.5f - seed_coord;
  const float offset_length = length(offset) - 0.5f;

  const float4 seed = texelFetch(srt.outline_seed_tx, seed_texel, 0);
  const float seed_width = seed.a;
  const float width_factor = clamp(seed.r, 0.0f, 1.0f);
  const float effective_width = seed_width * width_factor;
  if (effective_width <= 0.0f || offset_length > effective_width * 0.5f) {
    return;
  }

  const float4 outline_color = texelFetch(srt.outline_color_tx, seed_texel, 0);
  float alpha = outline_color.a;
  if (offset_length <= 0.0f && effective_width <= 1.0f) {
    alpha *= effective_width;
  }
  else {
    alpha *= clamp(effective_width * 0.5f - offset_length, 0.0f, 1.0f);
  }
  if (alpha <= 0.0f) {
    return;
  }

  const float center_depth = reverse_z::read(texelFetch(srt.depth_tx, texel, 0).r);
  const float sample_depth = reverse_z::read(texelFetch(srt.depth_tx, seed_texel, 0).r);
  const uint center_outline_id = outline_id_unpack(texelFetch(srt.outline_info_tx, texel, 0).a);
  const uint sample_outline_id = outline_id_unpack(
      texelFetch(srt.outline_info_tx, seed_texel, 0).a);
  const bool blocked_by_scene_surface = sample_outline_id != center_outline_id &&
                                        center_depth < sample_depth;
  if (blocked_by_scene_surface) {
    return;
  }

  float4 combined = imageLoad(srt.combined_img, texel);
  combined.rgb = mix(combined.rgb, outline_color.rgb, alpha);
  imageStore(srt.combined_img, texel, combined);
}

/** \} */

}  // namespace eevee::outline

PipelineCompute eevee_outline_detect(eevee::outline::detect_comp);
PipelineCompute eevee_outline_factor_blur(eevee::outline::factor_blur_comp);
PipelineCompute eevee_outline_jfa_init(eevee::outline::jfa_init_comp);
PipelineCompute eevee_outline_jfa_step(eevee::outline::jfa_step_comp);
PipelineCompute eevee_outline_resolve(eevee::outline::resolve_comp);
