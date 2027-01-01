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
  bool was_inactive = probe_meta.w > 0.5f;
  int check_rays = was_inactive ? min(rays_per_probe, 32) : rays_per_probe;
  float min_spacing_world = max(srt.ddgi_data.intensity_and_bounce.w, 0.05f);
  float trap_distance = min_spacing_world * 0.6f;
  float clearance = min(0.15f, min_spacing_world * 0.25f);
  int near_backfaces = 0;
  float exit_distance = trap_distance;
  float3 exit_direction = float3(0.0f);
  float3 separation = float3(0.0f);
  float front_weight = 0.0f;

  /* A closest front hit changes identity on every rotation of the Fibonacci
   * sphere. Accumulating that displacement performs an unbounded random walk
   * across an animated surface. Use the vector moment of the whole clearance
   * cone, so opposing surfaces cancel and grazing outliers have little weight. */
  for (int r = 0; r < check_rays; r++) {
    float hit_t = texelFetch(srt.ddgi_ray_hit_tx, int2(r, probe_idx), 0).w;
    if (hit_t < 0.0f && -hit_t < trap_distance) {
      near_backfaces++;
      if (-hit_t < exit_distance) {
        exit_distance = -hit_t;
        exit_direction = ray_direction(r, check_rays, srt.ddgi_data.random_rotation_quat);
      }
    }
    else if (use_relocation && hit_t >= 0.0f && hit_t < clearance) {
      float penetration = 1.0f - hit_t / clearance;
      float w = penetration * penetration;
      separation -= ray_direction(r, check_rays, srt.ddgi_data.random_rotation_quat) * w;
      front_weight += w;
    }
  }

  float ratio = float(near_backfaces) / float(check_rays);
  float threshold = srt.ddgi_data.params.w;
  /* Do not chatter at the classification threshold as the sample set rotates. */
  float band = min(0.0625f, threshold * 0.25f);
  bool trapped = ratio > (was_inactive ? threshold - band : threshold + band);
  if (use_relocation) {
    float3 spacing = float3(srt.ddgi_data.origin_and_spacing_x.w,
                            srt.ddgi_data.spacing_yz_and_bias.xy);
    float3 limit = spacing * 0.45f;
    float3 push = float3(0.0f);
    if (trapped && ratio > 0.5f) {
      /* Require a majority before following an exit through a back face.
       * A nearby thin, two-sided sheet alone is not a reliable solid. */
      push = exit_direction * min((exit_distance + 0.05f) * 0.2f, clearance);
    }
    else if (!trapped) {
      float coverage = front_weight / float(check_rays);
      float support = smoothstep(0.015625f, 0.125f, coverage);
      push = separation * (0.05f * clearance * support / max(front_weight, 1e-6f));
    }
    if (dot(push, push) > 1e-8f) {
      float3 step_local = (srt.ddgi_data.world_to_volume * float4(push, 0.0f)).xyz;
      offset_local = clamp(offset_local + step_local, -limit, limit);
    }
  }
  else {
    offset_local = float3(0.0f);
  }
  float inactive = (use_classification && trapped) ? 1.0f : 0.0f;
  imageStore(srt.ddgi_probe_data_img, meta_texel, float4(offset_local, inactive));
}

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_classify(eevee::ddgi::classify_main);
