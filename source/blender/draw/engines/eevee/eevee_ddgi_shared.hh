/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared structures between C++ and BSL shaders for Clean-Room EEVEE DDGI
 * (Dynamic Diffuse Global Illumination).
 * All UBO / SSBO members are strictly 16-byte aligned (float4 / int4 / float4x4).
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#ifndef GPU_SHADER
namespace blender::eevee {
#endif

static constexpr int DDGI_IRRADIANCE_PROBE_RES = 6;
static constexpr int DDGI_IRRADIANCE_TILE_RES = 8; /* 6x6 inner + 1px border */
static constexpr int DDGI_DISTANCE_PROBE_RES = 14;
static constexpr int DDGI_DISTANCE_TILE_RES = 16; /* 14x14 inner + 1px border */

static constexpr int DDGI_FLAG_ENABLED = (1 << 0);
static constexpr int DDGI_FLAG_RELOCATION = (1 << 1);
static constexpr int DDGI_FLAG_CLASSIFICATION = (1 << 2);
static constexpr int DDGI_FLAG_DEBUG_PROBES = (1 << 3);

static constexpr int DDGI_LIGHT_TYPE_POINT = 0;
static constexpr int DDGI_LIGHT_TYPE_SUN = 1;
static constexpr int DDGI_LIGHT_TYPE_SPOT = 2;
static constexpr int DDGI_LIGHT_TYPE_AREA = 3;

struct [[host_shared]] DDGIVolumeData {
  /** World space to DDGI volume local space [-1, 1] or [0, size]. */
  float4x4 world_to_volume;
  /** DDGI volume local space to world space. */
  float4x4 volume_to_world;
  /** xyz: volume local origin (min corner), w: spacing.x */
  float4 origin_and_spacing_x;
  /** xy: spacing.yz, z: normal_bias, w: view_bias */
  float4 spacing_yz_and_bias;
  /** xyz: probe counts (e.g. 16, 8, 16), w: rays_per_probe (32..256) */
  int4 probe_counts_and_rays;
  /** x: DDGI_FLAG_*, y: frame_index, z: light_count, w: instance_count */
  int4 flags_and_frame;
  /** x: hysteresis (0.97), y: irradiance_gamma (5.0), z: max_ray_dist, w: backface_threshold (0.25) */
  float4 params;
  /** x: global_intensity * volume_scale, y: bounce_energy (0.9), z: volume_half_extent_min, w: 0 */
  float4 intensity_and_bounce;
  /** Unit random rotation quaternion per frame (xyzw). */
  float4 random_rotation_quat;
};

struct [[host_shared]] DDGIMaterial {
  /** xyz: diffuse albedo after the metallic and transmission split, w: perceptual roughness. */
  float4 diffuse_and_roughness;
  /** xyz: normal-incidence reflectance, w: grazing reflectance. */
  float4 specular_f0_and_f90;
  /** xyz: emitted radiance. */
  float4 emissive;
};

struct [[host_shared]] DDGILight {
  /** xyz: world position (or direction for Sun), w: light_type (DDGI_LIGHT_TYPE_*) */
  float4 position_and_type;
  /** xyz: light color times intensity, w: diffuse factor. */
  float4 color_and_diffuse;
  /** xyz: world forward direction (Spot / Area / Sun), w: spot_cos_outer */
  float4 direction_and_spot_outer;
  /** x: spot cosine inner, y: squared minimum distance, z: specular factor, w: shadow enabled. */
  float4 extra;
};

#ifndef GPU_SHADER
BLI_STATIC_ASSERT_ALIGN(DDGIVolumeData, 16)
BLI_STATIC_ASSERT_ALIGN(DDGIMaterial, 16)
BLI_STATIC_ASSERT_ALIGN(DDGILight, 16)
}  // namespace blender::eevee
#endif
