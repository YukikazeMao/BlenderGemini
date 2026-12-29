/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Bake procedural light projection presets (LEAVES, CLOUDS, CAUSTICS, IES, DISCO, BLINDS,
 * WINDOW, STARBURST, AURORA, FIRE, PRISM, RAIN) into a lightweight 256x256 2D array texture
 * for DDGI probe ray tracing. Keeping procedural noise/Voronoi evaluation out of
 * eevee_ddgi_ray_trace avoids VGPR bloat and preserves rayQuery occupancy.
 */

#pragma once

#include "gpu_shader_compat.hh"

#include "eevee_ddgi_shared.hh"
#include "eevee_defines.hh"
#include "eevee_light_shared.hh"
#include "gpu_shader_material_light_projection_lib.bsl.hh"
#include "gpu_shader_math_constants.bsl.hh"

namespace eevee::ddgi {

struct GoboBake {
  [[storage(0, read)]] const DDGIProcGoboParams (&proc_gobo_buf)[];
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray dst_tx;
};

float3 gobo_bake_apply_mapping(float3 v, float3 loc, float3 rot, float3 scl)
{
  float3 p = v * scl;
  if (any(notEqual(rot, float3(0.0f)))) {
    float cx = cos(rot.x);
    float sx = sin(rot.x);
    float cy = cos(rot.y);
    float sy = sin(rot.y);
    float cz = cos(rot.z);
    float sz = sin(rot.z);
    p = float3(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
    p = float3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    p = float3(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
  }
  return p + loc;
}

[[compute, local_size(DDGI_PROC_COOKIE_GROUP_SIZE, DDGI_PROC_COOKIE_GROUP_SIZE, 1)]]
void gobo_bake_main([[resource_table]] GoboBake &srt,
                    [[global_invocation_id]] const uint3 global_id)
{
  int3 dst_size = imageSize(srt.dst_tx);
  int2 texel = int2(global_id.xy);
  int layer = int(global_id.z);
  if (texel.x >= dst_size.x || texel.y >= dst_size.y || layer >= dst_size.z) {
    return;
  }

  DDGIProcGoboParams p = srt.proc_gobo_buf[layer];
  float2 uv_base = (float2(texel) + 0.5f) / float2(dst_size.xy);

  int light_type = int(round(p.x_axis_and_type.w));
  int style_mode = int(round(p.z_axis_and_mode.w));
  float3 x_axis = p.x_axis_and_type.xyz;
  float3 y_axis = p.y_axis_and_param.xyz;
  float3 z_axis = p.z_axis_and_mode.xyz;

  float scale = max(p.style_params0.x, 1e-3f);
  float blend_strength = clamp(p.style_params0.y, 0.0f, 2.0f);
  float softness = clamp(p.style_params0.z, 0.0f, 1.0f);
  float coverage = clamp(p.style_params0.w, 0.0f, 1.0f);

  float phase = p.style_params1.x;
  float dispersion = clamp(p.style_params1.y, 0.0f, 1.0f);
  uint style_flag = floatBitsToUint(p.style_params1.z);
  bool world_space = (style_flag & LIGHT_STYLE_FLAG_WORLD_SPACE) != 0u;

  float3 tex_loc = p.tex_offset_and_tc.xyz;
  int tc_mode = int(round(p.tex_offset_and_tc.w));
  float3 tex_rot = p.tex_rot_and_sun_x.xyz;
  float3 tex_scl = p.tex_scale_and_sun_y.xyz;
  bool use_dir_tc = (tc_mode == 2 || tc_mode == 7);

  float3 coord_3d = float3(0.0f);
  float2 uv = uv_base;
  bool is_spherical = false;
  float uv_radius = 0.0f;
  float3 local_dir = float3(0.0f, 0.0f, -1.0f);
  float3 proj_dir = local_dir;
  float3 ies_dir = local_dir;
  float max_theta = float(M_PI * 0.5f);

  if (light_type == DDGI_LIGHT_TYPE_SPOT) {
    float spot_tan = max(p.y_axis_and_param.w, 1e-4f);
    float2 proj = uv_base * 2.0f - 1.0f;
    local_dir = normalize(float3(proj * spot_tan, -1.0f));
    float3 ldir = world_space ? (x_axis * local_dir.x + y_axis * local_dir.y + z_axis * local_dir.z) :
                                local_dir;
    if (world_space) {
      float z = max(-ldir.z, 1e-4f);
      proj = (ldir.xy / z) / spot_tan;
    }
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, 0.0f);
    float3 mapped = gobo_bake_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv_radius = length(mapped.xy);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
    coord_3d = float3(mapped.xy * scale * 2.0f, mapped.z * scale * 2.0f);
    float3 dir_src = use_dir_tc ? mapped :
                                  gobo_bake_apply_mapping(normalize(ldir), tex_loc, tex_rot, tex_scl);
    float len_d = length(dir_src);
    proj_dir = (len_d > 1e-5f) ? (dir_src / len_d) : local_dir;
    ies_dir = local_dir;
    max_theta = atan(spot_tan);
  }
  else if (light_type == DDGI_LIGHT_TYPE_AREA) {
    /* Bake covers proj in [-2, +2] so grazing area hits stay inside texture bounds. */
    float2 proj = (uv_base - 0.5f) * 4.0f;
    local_dir = normalize(float3(proj, -1.0f));
    float3 ldir = world_space ? (x_axis * local_dir.x + y_axis * local_dir.y + z_axis * local_dir.z) :
                                local_dir;
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, 0.0f);
    float3 mapped = gobo_bake_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv_radius = length(mapped.xy);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
    coord_3d = float3(mapped.xy * scale * 0.5f, mapped.z * 2.0f);
    float3 dir_src = use_dir_tc ? mapped :
                                  gobo_bake_apply_mapping(normalize(ldir), tex_loc, tex_rot, tex_scl);
    float len_d = length(dir_src);
    proj_dir = (len_d > 1e-5f) ? (dir_src / len_d) : local_dir;
    ies_dir = local_dir;
  }
  else if (light_type == DDGI_LIGHT_TYPE_SUN) {
    float sun_half_extent = max(p.y_axis_and_param.w, 1.0f);
    float3 sun_origin = float3(p.tex_rot_and_sun_x.w, p.tex_scale_and_sun_y.w, p.extra.x);
    float3 ortho = float3(sun_origin.xy + (uv_base * 2.0f - 1.0f) * sun_half_extent, sun_origin.z);
    float3 ldir = world_space ? -z_axis : float3(0.0f, 0.0f, -1.0f);
    float3 base_v = use_dir_tc ? normalize(ldir) : (ortho * 0.24f);
    float3 mapped = gobo_bake_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
    coord_3d = mapped * (1.5f * scale);
    proj_dir = normalize(float3(coord_3d.xy, -1.0f));
    ies_dir = float3(0.0f, 0.0f, -1.0f);
  }
  else {
    /* Point light: inverse of spherical u = atan(y, x)/(2*pi)+0.5, v = acos(z)/pi. */
    is_spherical = true;
    float phi = (uv_base.x - 0.5f) * (2.0f * float(M_PI));
    float theta = uv_base.y * float(M_PI);
    float sin_t = sin(theta);
    local_dir = float3(sin_t * cos(phi), sin_t * sin(phi), cos(theta));
    float3 ldir = world_space ? (x_axis * local_dir.x + y_axis * local_dir.y + z_axis * local_dir.z) :
                                local_dir;
    float3 d = normalize(ldir);
    float3 mapped = gobo_bake_apply_mapping(d, tex_loc, tex_rot, tex_scl);
    float len_m = length(mapped);
    float3 dir_n = (len_m > 1e-5f) ? (mapped / len_m) : d;
    coord_3d = mapped * (2.5f * scale);
    proj_dir = dir_n;
    ies_dir = local_dir;
  }

  float2 grid_uv = (light_type == DDGI_LIGHT_TYPE_SPOT || light_type == DDGI_LIGHT_TYPE_AREA) ?
                       uv :
                       (coord_3d.xy * 0.35f + 0.5f);

  float3 pattern = light_projection_eval_procedural(style_mode,
                                                    coord_3d,
                                                    grid_uv,
                                                    proj_dir,
                                                    ies_dir,
                                                    max_theta,
                                                    uv_radius,
                                                    is_spherical,
                                                    scale,
                                                    coverage,
                                                    softness,
                                                    phase,
                                                    dispersion);

  if ((style_flag & LIGHT_STYLE_FLAG_INVERT) != 0u) {
    pattern = max(float3(0.0f), float3(1.0f) - pattern);
  }

  float3 res = max(float3(0.0f), mix(float3(1.0f), pattern, blend_strength));
  imageStore(srt.dst_tx, int3(texel, layer), float4(res, 1.0f));
}

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_gobo_bake(eevee::ddgi::gobo_bake_main);
