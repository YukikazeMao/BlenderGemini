/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * DDGI Probe State Classification (Active/Inactive) and Wall Relocation Compute Shader.
 */

#pragma once

#include "eevee_ddgi_lib.bsl.hh"

namespace eevee::ddgi {

struct Classify {
  [[uniform(DDGI_BUF_SLOT)]] const DDGIVolumeData &ddgi_data;
  [[sampler(0)]] const sampler2D ddgi_ray_hit_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2D ddgi_probe_data_img;
};

[[compute, local_size(64, 1, 1)]]
void classify_main([[global_invocation_id]] const uint3 global_id,
                   [[resource_table]] Classify &srt)
{
  int probe_idx = int(global_id.x);
  int3 counts = srt.ddgi_data.probe_counts_and_rays.xyz;
  int total_probes = counts.x * counts.y * counts.z;
  if (probe_idx >= total_probes) {
    return;
  }

  int3 probe_coord = probe_index_to_coord(probe_idx, counts);
  int2 meta_texel = probe_coord_to_atlas_grid(probe_coord, counts);
  float4 probe_meta = imageLoad(srt.ddgi_probe_data_img, meta_texel);
  float3 offset_local = probe_meta.xyz;

  int flags = srt.ddgi_data.flags_and_frame.x;
  bool use_relocation = (flags & DDGI_FLAG_RELOCATION) != 0;
  bool use_classification = (flags & DDGI_FLAG_CLASSIFICATION) != 0;

  int rays_per_probe = max(srt.ddgi_data.probe_counts_and_rays.w, 1);
  int check_rays = (probe_meta.w > 0.5f) ? min(rays_per_probe, 32) : rays_per_probe;
  float backface_threshold = srt.ddgi_data.params.w;

  int backface_count = 0;
  int near_backface_count = 0;
  float closest_backface_dist = 1e6f;
  float3 closest_backface_dir = float3(0.0f);
  float closest_frontface_dist = 1e6f;
  float3 closest_frontface_dir = float3(0.0f);
  float min_spacing_world = max(srt.ddgi_data.intensity_and_bounce.w, 0.05f);
  float trap_dist_threshold = min_spacing_world * 0.6f;

  for (int r = 0; r < check_rays; r++) {
    float hit_t = texelFetch(srt.ddgi_ray_hit_tx, int2(r, probe_idx), 0).w;
    if (hit_t < 0.0f) {
      backface_count++;
      float actual_dist = -hit_t;
      if (actual_dist < trap_dist_threshold) {
        near_backface_count++;
      }
      if (actual_dist < closest_backface_dist) {
        closest_backface_dist = actual_dist;
        closest_backface_dir = ray_direction(r, rays_per_probe, srt.ddgi_data.random_rotation_quat);
      }
    }
    else if (hit_t < closest_frontface_dist) {
      closest_frontface_dist = hit_t;
      closest_frontface_dir = ray_direction(r, rays_per_probe, srt.ddgi_data.random_rotation_quat);
    }
  }

  /* Treat a probe as trapped inside solid geometry when surrounded by close backfaces,
   * or when backface ratio exceeds backface_threshold with close proximity. */
  float backface_ratio = float(backface_count) / float(max(check_rays, 1));
  float near_backface_ratio = float(near_backface_count) / float(max(check_rays, 1));
  bool trapped_inside_solid = (near_backface_ratio > 0.85f) ||
                              (backface_ratio > backface_threshold &&
                               closest_backface_dist < trap_dist_threshold &&
                               near_backface_ratio > backface_threshold);

  if (use_relocation) {
    float3 spacing_local = float3(srt.ddgi_data.origin_and_spacing_x.w,
                                  srt.ddgi_data.spacing_yz_and_bias.xy);
    float3 max_offset = spacing_local * 0.45f;
    float min_front_dist = min(0.15f, min_spacing_world * 0.25f);

    float3 push_world = float3(0.0f);
    if (trapped_inside_solid && closest_backface_dist < trap_dist_threshold) {
      /* Inside solid geometry: push toward closest backface exit. */
      push_world = closest_backface_dir * (closest_backface_dist + 0.05f);
    }
    else if (closest_frontface_dist < min_front_dist) {
      /* Too close to wall surface: gently nudge away. */
      push_world = -closest_frontface_dir * (min_front_dist - closest_frontface_dist) * 0.25f;
    }

    if (dot(push_world, push_world) > 1e-8f) {
      float3 push_local = (srt.ddgi_data.world_to_volume * float4(push_world, 0.0f)).xyz;
      float3 candidate = offset_local + push_local * 0.2f;
      offset_local = clamp(candidate, -max_offset, max_offset);
    }
  }
  else {
    offset_local = float3(0.0f);
  }

  float inactive = 0.0f;
  if (use_classification) {
    inactive = trapped_inside_solid ? 1.0f : 0.0f;
  }

  imageStore(srt.ddgi_probe_data_img, meta_texel, float4(offset_local, inactive));
}

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_classify(eevee::ddgi::classify_main);
