/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * DDGI Irradiance (6x6 + 1px border = 8x8) and Distance Moments (14x14 + 1px border = 16x16)
 * octahedral atlas EMA blending with seamless octahedral 1px border copy.
 */

#pragma once

#include "eevee_ddgi_lib.bsl.hh"

namespace eevee::ddgi {

/* Map border texel coordinate in [0, tile_res-1] to its mirrored octahedral interior coordinate. */
int2 oct_border_source_coord(int2 local_coord, int tile_res)
{
  int last = tile_res - 1;
  bool is_left = (local_coord.x == 0);
  bool is_right = (local_coord.x == last);
  bool is_bottom = (local_coord.y == 0);
  bool is_top = (local_coord.y == last);

  /* Four corners copy diagonally opposite interior corner. */
  if ((is_left || is_right) && (is_bottom || is_top)) {
    return int2(is_left ? (last - 1) : 1, is_bottom ? (last - 1) : 1);
  }
  /* Left / right edges mirror vertically along the seam. */
  if (is_left) {
    return int2(1, last - local_coord.y);
  }
  if (is_right) {
    return int2(last - 1, last - local_coord.y);
  }
  /* Bottom / top edges mirror horizontally along the seam. */
  if (is_bottom) {
    return int2(last - local_coord.x, 1);
  }
  return int2(last - local_coord.x, last - 1);
}

/* -------------------------------------------------------------------- */
/** \name Irradiance Blend (8x8 per probe)
 * \{ */

struct BlendIrradiance {
  [[uniform(DDGI_BUF_SLOT)]] const DDGIVolumeData &ddgi_data;
  [[sampler(0)]] const sampler2D ddgi_ray_hit_tx;
  [[sampler(DDGI_PROBE_DATA_TEX_SLOT)]] const sampler2D ddgi_probe_data_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2D ddgi_irradiance_img;
  [[shared]] float4 shared_tile[8][8];
};

[[compute, local_size(8, 8, 1)]]
void blend_irradiance_main([[work_group_id]] const uint3 group_id,
                           [[local_invocation_id]] const uint3 local_id,
                           [[resource_table]] BlendIrradiance &srt)
{
  int3 counts = srt.ddgi_data.probe_counts_and_rays.xyz;
  int grid_x = int(group_id.x);
  int grid_y = int(group_id.y);
  int probe_x = grid_x % counts.x;
  int probe_z = grid_x / counts.x;
  int probe_y = grid_y;
  int3 probe_coord = int3(probe_x, probe_y, probe_z);
  int probe_idx = probe_coord_to_index(probe_coord, counts);

  int2 local_coord = int2(local_id.xy);
  int2 atlas_texel = int2(grid_x * DDGI_IRRADIANCE_TILE_RES + local_coord.x,
                          grid_y * DDGI_IRRADIANCE_TILE_RES + local_coord.y);

  bool is_interior = (local_coord.x >= 1 && local_coord.x <= DDGI_IRRADIANCE_PROBE_RES &&
                      local_coord.y >= 1 && local_coord.y <= DDGI_IRRADIANCE_PROBE_RES);

  float4 prev_val = imageLoad(srt.ddgi_irradiance_img, atlas_texel);

  if (is_interior) {
    float2 oct_uv = ((float2(local_coord - 1) + 0.5f) / float(DDGI_IRRADIANCE_PROBE_RES)) * 2.0f -
                    1.0f;
    float3 texel_dir = oct_decode(oct_uv);

    int rays_per_probe = max(srt.ddgi_data.probe_counts_and_rays.w, 1);
    float probe_inactive = texelFetch(srt.ddgi_probe_data_tx, int2(grid_x, grid_y), 0).w;

    float3 sum_rad = float3(0.0f);
    float sum_weight = 0.0f;

    if (probe_inactive < 0.5f) {
      for (int r = 0; r < rays_per_probe; r++) {
        float4 hit = texelFetch(srt.ddgi_ray_hit_tx, int2(r, probe_idx), 0);
        float3 r_dir = ray_direction(r, rays_per_probe, srt.ddgi_data.random_rotation_quat);
        float w = max(0.0f, dot(texel_dir, r_dir));
        if (w > 1e-4f) {
          sum_rad += hit.rgb * w;
          sum_weight += w;
        }
      }
    }

    float3 out_val = prev_val.rgb;

    if (probe_inactive < 0.5f && sum_weight > 1e-5f) {
      float3 new_irr = sum_rad / sum_weight;
      float gamma = max(srt.ddgi_data.params.y, 1.0f);
      float3 new_encoded = pow(max(new_irr, float3(0.0f)), float3(1.0f / gamma));

      float hysteresis = srt.ddgi_data.params.x;
      if (srt.ddgi_data.flags_and_frame.y == 0) {
        hysteresis = 0.0f;
      }
      else {
        /* Only drop hysteresis on genuine large linear luminance changes to avoid gamma-amplified flicker. */
        float3 prev_linear = pow(max(prev_val.rgb, float3(0.0f)), float3(gamma));
        float prev_luma = max(dot(prev_linear, float3(0.2126f, 0.7152f, 0.0722f)), 1e-3f);
        float new_luma = dot(new_irr, float3(0.2126f, 0.7152f, 0.0722f));
        float rel_change = abs(new_luma - prev_luma) / max(prev_luma, 0.1f);
        if (rel_change > 1.5f) {
          hysteresis = min(hysteresis, 0.85f);
        }
      }
      out_val = mix(new_encoded, prev_val.rgb, hysteresis);
    }

    if (any(isnan(out_val)) || any(isinf(out_val))) {
      out_val = float3(0.0f);
    }
    srt.shared_tile[local_coord.y][local_coord.x] = float4(out_val, 1.0f);
  }

  barrier();

  float4 final_val;
  if (is_interior) {
    final_val = srt.shared_tile[local_coord.y][local_coord.x];
  }
  else {
    int2 src = oct_border_source_coord(local_coord, DDGI_IRRADIANCE_TILE_RES);
    final_val = srt.shared_tile[src.y][src.x];
  }

  imageStore(srt.ddgi_irradiance_img, atlas_texel, final_val);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Distance Moments Blend (16x16 per probe)
 * \{ */

struct BlendDistance {
  [[uniform(DDGI_BUF_SLOT)]] const DDGIVolumeData &ddgi_data;
  [[sampler(0)]] const sampler2D ddgi_ray_hit_tx;
  [[sampler(DDGI_PROBE_DATA_TEX_SLOT)]] const sampler2D ddgi_probe_data_tx;
  [[image(0, read_write, SFLOAT_16_16)]] image2D ddgi_distance_img;
  [[shared]] float2 shared_tile[16][16];
};

[[compute, local_size(16, 16, 1)]]
void blend_distance_main([[work_group_id]] const uint3 group_id,
                         [[local_invocation_id]] const uint3 local_id,
                         [[resource_table]] BlendDistance &srt)
{
  int3 counts = srt.ddgi_data.probe_counts_and_rays.xyz;
  int grid_x = int(group_id.x);
  int grid_y = int(group_id.y);
  int probe_x = grid_x % counts.x;
  int probe_z = grid_x / counts.x;
  int probe_y = grid_y;
  int3 probe_coord = int3(probe_x, probe_y, probe_z);
  int probe_idx = probe_coord_to_index(probe_coord, counts);

  int2 local_coord = int2(local_id.xy);
  int2 atlas_texel = int2(grid_x * DDGI_DISTANCE_TILE_RES + local_coord.x,
                          grid_y * DDGI_DISTANCE_TILE_RES + local_coord.y);

  bool is_interior = (local_coord.x >= 1 && local_coord.x <= DDGI_DISTANCE_PROBE_RES &&
                      local_coord.y >= 1 && local_coord.y <= DDGI_DISTANCE_PROBE_RES);

  float2 prev_val = imageLoad(srt.ddgi_distance_img, atlas_texel).rg;

  if (is_interior) {
    float2 oct_uv = ((float2(local_coord - 1) + 0.5f) / float(DDGI_DISTANCE_PROBE_RES)) * 2.0f -
                    1.0f;
    float3 texel_dir = oct_decode(oct_uv);

    int rays_per_probe = max(srt.ddgi_data.probe_counts_and_rays.w, 1);
    /* Clamp distance moments to max_probe_dist so distant misses do not break Chebyshev visibility. */
    float max_probe_dist = max(srt.ddgi_data.intensity_and_bounce.z, 0.25f);

    float2 sum_moments = float2(0.0f);
    float sum_weight = 0.0f;

    for (int r = 0; r < rays_per_probe; r++) {
      float hit_t = texelFetch(srt.ddgi_ray_hit_tx, int2(r, probe_idx), 0).w;
      float d = min(abs(hit_t), max_probe_dist);
      float3 r_dir = ray_direction(r, rays_per_probe, srt.ddgi_data.random_rotation_quat);
      float w = pow(max(0.0f, dot(texel_dir, r_dir)), 64.0f);
      if (w > 1e-6f) {
        sum_moments += float2(d, d * d) * w;
        sum_weight += w;
      }
    }

    float2 out_val = prev_val;
    if (sum_weight > 1e-6f) {
      float2 new_moments = sum_moments / sum_weight;
      float hysteresis = (srt.ddgi_data.flags_and_frame.y == 0) ? 0.0f : srt.ddgi_data.params.x;
      out_val = mix(new_moments, prev_val, hysteresis);
    }

    if (any(isnan(out_val)) || any(isinf(out_val))) {
      out_val = float2(max_probe_dist, max_probe_dist * max_probe_dist);
    }
    srt.shared_tile[local_coord.y][local_coord.x] = out_val;
  }

  barrier();

  float2 final_val;
  if (is_interior) {
    final_val = srt.shared_tile[local_coord.y][local_coord.x];
  }
  else {
    int2 src = oct_border_source_coord(local_coord, DDGI_DISTANCE_TILE_RES);
    final_val = srt.shared_tile[src.y][src.x];
  }

  imageStore(srt.ddgi_distance_img, atlas_texel, float4(final_val, 0.0f, 0.0f));
}

/** \} */

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_blend_irradiance(eevee::ddgi::blend_irradiance_main);
PipelineCompute eevee_ddgi_blend_distance(eevee::ddgi::blend_distance_main);
