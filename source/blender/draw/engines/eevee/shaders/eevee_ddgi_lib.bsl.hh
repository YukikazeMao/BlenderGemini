/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Clean-Room DDGI octahedral encoding, probe addressing, Chebyshev visibility sampling,
 * and optional viewport debug probe sphere visualizer.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_ddgi_shared.hh"
#include "eevee_defines.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"

namespace eevee::ddgi {

float2 sign_not_zero(float2 v)
{
  return float2((v.x >= 0.0f) ? 1.0f : -1.0f, (v.y >= 0.0f) ? 1.0f : -1.0f);
}

float2 oct_encode(float3 n)
{
  float l1norm = abs(n.x) + abs(n.y) + abs(n.z);
  float2 p = n.xy * (1.0f / max(l1norm, 1e-6f));
  if (n.z < 0.0f) {
    p = (1.0f - abs(p.yx)) * sign_not_zero(p);
  }
  return p;
}

float3 oct_decode(float2 p)
{
  float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
  if (n.z < 0.0f) {
    n.xy = (1.0f - abs(n.yx)) * sign_not_zero(n.xy);
  }
  return normalize(n);
}

/* Rotate vector v by unit quaternion q (xyzw). */
float3 quat_rotate(float4 q, float3 v)
{
  float3 t = 2.0f * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

/* Spherical Fibonacci ray direction rotated by per-frame random quaternion. */
float3 ray_direction(int ray_idx, int rays_per_probe, float4 random_quat)
{
  constexpr float golden_ratio_inv = 0.61803398875f;
  float phi = 2.0f * M_PI * fract(float(ray_idx) * golden_ratio_inv);
  float cos_theta = 1.0f - (2.0f * float(ray_idx) + 1.0f) / float(max(rays_per_probe, 1));
  float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
  float3 dir = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
  return normalize(quat_rotate(random_quat, dir));
}

int3 probe_index_to_coord(int probe_idx, int3 counts)
{
  int x = probe_idx % counts.x;
  int z = (probe_idx / counts.x) % counts.z;
  int y = probe_idx / (counts.x * counts.z);
  return int3(x, y, z);
}

int probe_coord_to_index(int3 coord, int3 counts)
{
  return coord.x + coord.z * counts.x + coord.y * (counts.x * counts.z);
}

int2 probe_coord_to_atlas_grid(int3 coord, int3 counts)
{
  return int2(coord.x + coord.z * counts.x, coord.y);
}

float3 probe_local_pos_raw(const DDGIVolumeData &data, int3 coord)
{
  float3 spacing = float3(data.origin_and_spacing_x.w, data.spacing_yz_and_bias.xy);
  return data.origin_and_spacing_x.xyz + float3(coord) * spacing;
}

float2 probe_oct_uv(int3 probe_coord, int3 counts, float3 dir, int probe_res, int tile_res)
{
  float2 oct = oct_encode(normalize(dir)) * 0.5f + 0.5f;
  int2 grid = probe_coord_to_atlas_grid(probe_coord, counts);
  float2 atlas_size = float2(counts.x * counts.z * tile_res, counts.y * tile_res);
  float2 tile_origin = float2(grid * tile_res) + 1.0f;
  float2 pixel = tile_origin + oct * float(probe_res);
  return pixel / atlas_size;
}

struct ProbeRadiance {
  float3 diffuse;
  float3 glossy;
};

/** No linked volume, sampler or uniform. The compiler eliminates the probe code
 * for the independent engine while preserving the original shader interfaces. */
struct NoVolume {
  bool unused;

  float3 diffuse_receiver(int2 /*pixel*/, float3 previous) const
  {
    return previous;
  }

  bool allow_hardware_gather() const
  {
    return true;
  }

  bool is_enabled() const
  {
    return false;
  }
  float intensity() const
  {
    return 0.0f;
  }
  ProbeRadiance sample_radiance(float3 unused_P,
                                float3 unused_N,
                                float3 unused_V,
                                float3 unused_direction,
                                bool unused_diffuse,
                                bool unused_glossy) const
  {
    ProbeRadiance empty = {float3(0.0f), float3(0.0f)};
    return empty;
  }
};

struct DDGIResources {
  [[uniform(DDGI_BUF_SLOT)]] const DDGIVolumeData &ddgi_data;
  [[sampler(DDGI_IRRADIANCE_TEX_SLOT)]] const sampler2D ddgi_irradiance_tx;
  [[sampler(DDGI_DISTANCE_TEX_SLOT)]] const sampler2D ddgi_distance_tx;
  [[sampler(DDGI_PROBE_DATA_TEX_SLOT)]] const sampler2D ddgi_probe_data_tx;

  float3 diffuse_receiver(int2 /*pixel*/, float3 previous) const
  {
    return previous;
  }

  bool allow_hardware_gather() const
  {
    return false;
  }

  bool is_enabled() const
  {
    return (ddgi_data.flags_and_frame.x & DDGI_FLAG_ENABLED) != 0;
  }

  float intensity() const
  {
    return ddgi_data.intensity_and_bounce.x;
  }

  int3 probe_counts() const
  {
    return ddgi_data.probe_counts_and_rays.xyz;
  }

  float3 spacing() const
  {
    return float3(ddgi_data.origin_and_spacing_x.w, ddgi_data.spacing_yz_and_bias.xy);
  }

  float4 load_probe_data(int3 coord) const
  {
    int2 texel = probe_coord_to_atlas_grid(coord, probe_counts());
    return texelFetch(ddgi_probe_data_tx, texel, 0);
  }

  float3 sample_irradiance_atlas(int3 coord, float3 dir) const
  {
    float2 uv = probe_oct_uv(
        coord, probe_counts(), dir, DDGI_IRRADIANCE_PROBE_RES, DDGI_IRRADIANCE_TILE_RES);
    return textureLod(ddgi_irradiance_tx, uv, 0.0f).rgb;
  }

  float2 sample_distance_atlas(int3 coord, float3 dir) const
  {
    float2 uv = probe_oct_uv(
        coord, probe_counts(), dir, DDGI_DISTANCE_PROBE_RES, DDGI_DISTANCE_TILE_RES);
    return textureLod(ddgi_distance_tx, uv, 0.0f).rg;
  }

  float volume_edge_fade(float3 P_local) const
  {
    /* Local volume spans [-1, 1]^3; fade smoothly over outer 10% margin. */
    float3 d = 1.0f - abs(P_local);
    float m = min(d.x, min(d.y, d.z));
    return saturate(m / 0.1f);
  }

  /**
   * Sample cosine-filtered radiance in up to two directions with shared visibility.
   * Use the receiver normal for probe bias and visibility, independent of the reflection lobe.
   */
  ProbeRadiance sample_radiance(float3 P_world,
                                float3 N_world,
                                float3 V_world,
                                float3 glossy_direction,
                                bool use_diffuse,
                                bool use_glossy) const
  {
    ProbeRadiance sum = {float3(0.0f), float3(0.0f)};
    if (!is_enabled()) {
      return sum;
    }

    float3 P = (ddgi_data.world_to_volume * float4(P_world, 1.0f)).xyz;
    float volume_fade = volume_edge_fade(P);
    if (volume_fade <= 0.0f) {
      return sum;
    }

    float min_spacing_world = max(ddgi_data.intensity_and_bounce.w, 0.05f);
    float normal_bias = max(ddgi_data.spacing_yz_and_bias.z, 0.0f);
    float view_bias = ddgi_data.spacing_yz_and_bias.w;
    float3 P_biased_world = P_world +
                            (N_world * normal_bias + V_world * view_bias) * min_spacing_world;
    float3 P_biased = (ddgi_data.world_to_volume * float4(P_biased_world, 1.0f)).xyz;

    float3 sp = spacing();
    int3 counts = probe_counts();
    float3 rel = (P_biased - ddgi_data.origin_and_spacing_x.xyz) / max(sp, float3(1e-5f));
    int3 base_coord = clamp(int3(floor(rel)), int3(0), counts - 2);
    float3 alpha = saturate((P_biased - probe_local_pos_raw(ddgi_data, base_coord)) /
                            max(sp, float3(1e-5f)));
    /* Fade each plane of probes in and out with zero slope at cell boundaries. */
    alpha = alpha * alpha * (3.0f - 2.0f * alpha);

    float sum_weight = 0.0f;
    float gamma = max(ddgi_data.params.y, 1.0f);

    for (int i = 0; i < 8; i++) {
      int3 offset = int3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
      int3 probe_coord = clamp(base_coord + offset, int3(0), counts - 1);
      float4 probe_meta = load_probe_data(probe_coord);
      if (probe_meta.w > 0.5f) {
        continue;
      }

      float3 probe_pos_local = probe_local_pos_raw(ddgi_data, probe_coord) + probe_meta.xyz;
      float3 probe_pos_world = (ddgi_data.volume_to_world * float4(probe_pos_local, 1.0f)).xyz;

      float3 to_probe = probe_pos_world - P_world;
      float dist_to_probe = length(to_probe);
      float3 dir_to_probe = to_probe / max(dist_to_probe, 1e-6f);

      /* A probe direction denotes a sample location, not an incident light direction.
       * A narrow cutoff at the tangent plane turns probe contrast into contours on
       * smoothly varying normals. Use a continuous wrap lobe with zero rear weight. */
      float facing = dot(dir_to_probe, N_world);
      float direction_weight = square(saturate(0.5f * facing + 0.5f));

      /* Chebyshev visibility test in world-space distance (moments clamped to max_probe_dist). */
      float3 biased_to_probe = probe_pos_world - P_biased_world;
      float biased_dist = length(biased_to_probe);
      float3 probe_to_biased_dir = -biased_to_probe / max(biased_dist, 1e-6f);

      float2 moments = sample_distance_atlas(probe_coord, probe_to_biased_dir);
      float mean = moments.x;
      float variance = abs(moments.y - mean * mean);
      float chebyshev = 1.0f;
      if (biased_dist > mean) {
        float diff = biased_dist - mean;
        chebyshev = variance / max(variance + diff * diff, 1e-6f);
        /* Reduce the influence of probes whose distance footprint straddles an occluder. */
        chebyshev = square(square(chebyshev));
      }
      /* Crush only uncertain visibility. Applying this nonlinearity to the
       * combined weight also rejects fully visible probes at grazing angles. */
      constexpr float crush_threshold = 0.23f;
      float visibility = chebyshev * square(smoothstep(0.0f, crush_threshold, chebyshev));
      float weight = direction_weight * visibility;
      float3 trilinear = mix(1.0f - alpha, alpha, float3(offset));
      weight *= trilinear.x * trilinear.y * trilinear.z;
      if (weight <= 0.0f) {
        continue;
      }

      if (use_diffuse) {
        float3 encoded = sample_irradiance_atlas(probe_coord, N_world);
        sum.diffuse += pow(max(encoded, float3(0.0f)), float3(gamma)) * weight;
      }
      if (use_glossy) {
        float3 encoded = sample_irradiance_atlas(probe_coord, glossy_direction);
        sum.glossy += pow(max(encoded, float3(0.0f)), float3(gamma)) * weight;
      }
      sum_weight += weight;
    }

    /* Avoid abruptly normalizing a barely visible probe to full intensity. */
    const float support = smoothstep(0.0f, 0.015f, sum_weight);
    const float normalization = (volume_fade * support) / max(sum_weight, 1e-6f);
    sum.diffuse *= normalization;
    sum.glossy *= normalization;
    return sum;
  }
};

/* -------------------------------------------------------------------- */
/** \name Debug Probe Sphere Visualizer
 * \{ */

struct DebugVertOut {
  [[smooth]] float2 quad_uv;
  [[flat]] int3 probe_coord;
  [[flat]] float probe_inactive;
};

struct DebugFragOut {
  [[frag_color(0)]] float4 out_color;
};

[[vertex]]
void debug_probes_vert([[vertex_id]] const int vert_id,
                       [[instance_id]] const int inst_id,
                       [[resource_table]] const DDGIResources &ddgi,
                       [[resource_table]] const draw::View &views,
                       [[position]] float4 &out_position,
                       [[out]] DebugVertOut &v_out)
{
  const float2 quad_corners[6] = {
      float2(-1.0f, -1.0f),
      float2(1.0f, -1.0f),
      float2(1.0f, 1.0f),
      float2(-1.0f, -1.0f),
      float2(1.0f, 1.0f),
      float2(-1.0f, 1.0f),
  };

  int3 counts = ddgi.probe_counts();
  int3 coord = probe_index_to_coord(inst_id, counts);
  float4 meta = ddgi.load_probe_data(coord);
  float3 local_pos = probe_local_pos_raw(ddgi.ddgi_data, coord) + meta.xyz;
  float3 world_pos = (ddgi.ddgi_data.volume_to_world * float4(local_pos, 1.0f)).xyz;

  const ViewMatrices view = views.get(0);
  float3 cam_right = view.viewinv[0].xyz;
  float3 cam_up = view.viewinv[1].xyz;

  float2 corner = quad_corners[vert_id % 6];
  float radius = 0.08f;
  float3 billboard_world = world_pos + (cam_right * corner.x + cam_up * corner.y) * radius;

  out_position = reverse_z::transform(view.winmat * (view.viewmat * float4(billboard_world, 1.0f)));
  v_out.quad_uv = corner;
  v_out.probe_coord = coord;
  v_out.probe_inactive = meta.w;
}

[[fragment]]
void debug_probes_frag([[resource_table]] const DDGIResources &ddgi,
                       [[resource_table]] const draw::View &views,
                       [[in]] const DebugVertOut &v_out,
                       [[out]] DebugFragOut &frag_out)
{
  float r2 = dot(v_out.quad_uv, v_out.quad_uv);
  if (r2 > 1.0f) {
    gpu_discard_fragment();
    return;
  }

  if (v_out.probe_inactive > 0.5f) {
    frag_out.out_color = float4(0.8f, 0.1f, 0.1f, 1.0f);
    return;
  }

  float z = sqrt(max(1.0f - r2, 0.0f));
  const ViewMatrices view = views.get(0);
  float3 view_n = normalize(float3(v_out.quad_uv, z));
  float3 world_n = normalize(to_float3x3(view.viewinv) * view_n);

  float3 irr = ddgi.sample_irradiance_atlas(v_out.probe_coord, world_n);
  float gamma = max(ddgi.ddgi_data.params.y, 1.0f);
  irr = pow(max(irr, float3(0.0f)), float3(gamma)) * ddgi.ddgi_data.intensity_and_bounce.x;
  frag_out.out_color = float4(irr, 1.0f);
}

/** \} */

}  // namespace eevee::ddgi

PipelineGraphic eevee_ddgi_debug_probes(eevee::ddgi::debug_probes_vert,
                                        eevee::ddgi::debug_probes_frag);
