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
static constexpr int DDGI_FLAG_FIRST_FRAME = (1 << 4);

static constexpr int DDGI_LIGHT_TYPE_POINT = 0;
static constexpr int DDGI_LIGHT_TYPE_SUN = 1;
static constexpr int DDGI_LIGHT_TYPE_SPOT = 2;
static constexpr int DDGI_LIGHT_TYPE_AREA = 3;

static constexpr int DDGI_PROC_COOKIE_RES = 256;
static constexpr int DDGI_PROC_COOKIE_MAX_LAYERS = 16;
/** Layer indices [0..15] sample EEVEE cookie_atlas_tx_; [16..31] sample DDGI proc_cookie_tx_. */
static constexpr int DDGI_PROC_COOKIE_LAYER_OFFSET = 16;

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
  /** x: hysteresis, y: irradiance encoding gamma, z: max ray distance, w: backface threshold. */
  float4 params;
  /** x: global_intensity * volume_scale, y: bounce_energy (0.9), z: max_probe_dist, w: min_spacing_world */
  float4 intensity_and_bounce;
  /** Unit random rotation quaternion per frame (xyzw). */
  float4 random_rotation_quat;
};

struct [[host_shared]] DDGIMaterial {
  /** xyz: diffuse albedo after the metallic and transmission split, w: perceptual roughness. */
  float4 diffuse_and_roughness;
  /** xyz: normal-incidence reflectance, w: grazing reflectance. */
  float4 specular_f0_and_f90;
  /** xyz: emitted radiance. w: verified clear exit IOR, zero for other surfaces. */
  float4 emissive;
};

struct [[host_shared]] DDGILight {
  /** xyz: local light world position, w: light type (DDGI_LIGHT_TYPE_*). */
  float4 position_and_type;
  /** xyz: light color times intensity, w: diffuse factor. */
  float4 color_and_diffuse;
  /** xyz: world forward direction (Spot / Area / Sun), w: spot_cos_outer */
  float4 direction_and_spot_outer;
  /** x: spot inner or Sun half-angle cosine, y: squared minimum distance,
   * z: specular factor, w: shadow enabled. */
  float4 extra;
  /** xyz: normalized light world X axis,
   * w: spot_tan (Spot) / area.size.x (Area) / sun_half_extent (Sun proc). */
  float4 x_axis_and_param;
  /** xyz: normalized light world Y axis, w: area.size.y (Area). */
  float4 y_axis_and_param;
  /** x: scale, y: blend_strength, z: softness,
   * w: cookie_layer (-1=none, 0..15=cookie_tx, 16..31=proc_cookie_tx). */
  float4 gobo_params0;
  /** xyz: mapping offset (or xy: sun_origin_xy for Sun proc), w: uintBitsToFloat(style_flag). */
  float4 gobo_tex_offset;
  /** xyz: mapping rotation, w: secondary shadow link code (zero for all blockers). */
  float4 gobo_tex_rot;
  /** xyz: mapping scale, w: tc_mode (0=default, 1=Gen, 2=Normal, 3=UV, 4=Object, 7=Refl). */
  float4 gobo_tex_scale;
  /** x: blocker_offset, y: blocker_count, z: override_offset, w: override_count. */
  uint4 blocker_and_override;
};

struct [[host_shared]] DDGIProcGoboParams {
  /** xyz: normalized light world X axis, w: light_type (DDGI_LIGHT_TYPE_*). */
  float4 x_axis_and_type;
  /** xyz: normalized light world Y axis, w: spot_tan (Spot) / sun_half_extent (Sun). */
  float4 y_axis_and_param;
  /** xyz: normalized light world Z axis (= -forward), w: style_mode (LIGHT_STYLE_*). */
  float4 z_axis_and_mode;
  /** x: scale, y: blend_strength, z: softness, w: coverage. */
  float4 style_params0;
  /** x: phase, y: dispersion, z: uintBitsToFloat(style_flag), w: unused. */
  float4 style_params1;
  /** xyz: mapping offset, w: tc_mode. */
  float4 tex_offset_and_tc;
  /** xyz: mapping rotation, w: sun_origin.x. */
  float4 tex_rot_and_sun_x;
  /** xyz: mapping scale, w: sun_origin.y. */
  float4 tex_scale_and_sun_y;
  /** x: sun_origin.z, yzw: unused. */
  float4 extra;
};

#ifndef GPU_SHADER
BLI_STATIC_ASSERT_ALIGN(DDGIVolumeData, 16)
BLI_STATIC_ASSERT_ALIGN(DDGIMaterial, 16)
BLI_STATIC_ASSERT_ALIGN(DDGILight, 16)
BLI_STATIC_ASSERT_ALIGN(DDGIProcGoboParams, 16)
}  // namespace blender::eevee
#endif
