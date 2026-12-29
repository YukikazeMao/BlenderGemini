/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Stylized light cookie image projection and procedural presets for EEVEE.
 * Uses Blender's built-in GPU procedural noise & Voronoi implementations.
 */

#pragma once

#include "eevee_defines.hh"
#include "eevee_light_lib.bsl.hh"
#include "gpu_shader_material_light_projection_lib.bsl.hh"
#include "gpu_shader_math_constants.bsl.hh"

namespace eevee::light {

float3 style_apply_mapping(float3 v, float3 loc, float3 rot, float3 scl)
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

void style_compute_coords(LightData light,
                          float3 P,
                          LightVector lv,
                          uint style_flag,
                          float scale,
                          float3 &out_coord_3d,
                          float2 &out_uv,
                          bool &out_is_spherical,
                          float &out_uv_radius,
                          float3 &out_proj_dir,
                          float3 &out_ies_dir)
{
  bool world_space = (style_flag & LIGHT_STYLE_FLAG_WORLD_SPACE) != 0u;
  float3 lP = world_space ? (P - light.position()) : light_world_to_local_point(light, P);
  float3 ldir = world_space ? -lv.L : -light_world_to_local_direction(light, lv.L);
  if (is_sun_light(light.type)) {
    ldir = world_space ? -light.sun.direction : float3(0.0f, 0.0f, -1.0f);
  }

  float3 tex_loc = light.style_tex_offset.xyz;
  float3 tex_rot = light.style_tex_rot.xyz;
  float3 tex_scl = light.style_tex_scale.xyz;
  int tc_mode = int(round(light.style_tex_scale.w));

  out_is_spherical = false;
  out_uv_radius = 0.0f;
  float3 local_dir = normalize(-light_world_to_local_direction(light, lv.L));
  float3 mapped_dir = local_dir;
  bool use_dir_tc = (tc_mode == 2 || tc_mode == 7);

  if (tc_mode == 4) {
    /* Texture Coordinate -> Object */
    float3 mapped = style_apply_mapping(lP, tex_loc, tex_rot, tex_scl);
    out_uv_radius = length(mapped.xy);
    out_uv = mapped.xy * (0.5f * scale) + 0.5f;
    out_coord_3d = mapped * (2.0f * scale);
    float len_m = length(mapped);
    mapped_dir = (len_m > 1e-5f) ? (mapped / len_m) : local_dir;
  }
  else if (is_spot_light(light.type)) {
    float z = max(-ldir.z, 1e-4f);
    float tan_half = max(light.spot.spot_tan, 1e-4f);
    float2 proj = (ldir.xy / z) / tan_half;
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, 0.0f);
    float3 mapped = style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    out_uv_radius = length(mapped.xy);
    out_uv = mapped.xy * (0.5f * scale) + 0.5f;
    out_coord_3d = float3(mapped.xy * scale * 2.0f, mapped.z * scale * 2.0f);
    float3 dir_src = use_dir_tc ? mapped : style_apply_mapping(normalize(ldir), tex_loc, tex_rot, tex_scl);
    float len_d = length(dir_src);
    mapped_dir = (len_d > 1e-5f) ? (dir_src / len_d) : local_dir;
  }
  else if (is_area_light(light.type)) {
    float2 area_size = max(light.area.size, float2(0.05f));
    float2 proj = lP.xy / (area_size * max(1.0f, lv.dist * 0.5f) + 1.0f);
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, lP.z * 0.125f);
    float3 mapped = style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    out_uv_radius = length(mapped.xy);
    out_uv = mapped.xy * (0.5f * scale) + 0.5f;
    out_coord_3d = float3(mapped.xy * scale * 0.5f, mapped.z * 2.0f);
    float3 dir_src = use_dir_tc ? mapped : style_apply_mapping(normalize(ldir), tex_loc, tex_rot, tex_scl);
    float len_d = length(dir_src);
    mapped_dir = (len_d > 1e-5f) ? (dir_src / len_d) : local_dir;
  }
  else if (is_sun_light(light.type)) {
    float3 ortho = world_space ? P : light_world_to_local_direction(light, P);
    float3 base_v = use_dir_tc ? normalize(ldir) : (ortho * 0.24f);
    float3 mapped = style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    out_uv = mapped.xy * (0.5f * scale) + 0.5f;
    out_coord_3d = mapped * (1.5f * scale);
    mapped_dir = normalize(float3(out_coord_3d.xy, -1.0f));
  }
  else {
    /* Omnidirectional point light: spherical mapping without cone seam. */
    out_is_spherical = true;
    float3 d = normalize(ldir);
    float3 mapped = style_apply_mapping(d, tex_loc, tex_rot, tex_scl);
    float len_m = length(mapped);
    float3 dir_n = (len_m > 1e-5f) ? (mapped / len_m) : d;
    float u = atan(dir_n.y, dir_n.x) * (0.5f / EEVEE_PI) + 0.5f;
    float v = acos(clamp(dir_n.z, -1.0f, 1.0f)) / EEVEE_PI;
    out_uv = float2(u * scale, v * scale);
    out_coord_3d = mapped * (2.5f * scale);
    mapped_dir = dir_n;
  }

  out_ies_dir = is_sun_light(light.type) ? float3(0.0f, 0.0f, -1.0f) : local_dir;
  out_proj_dir = mapped_dir;
}

float3 light_style_color(LightData light, float3 P, LightVector lv, sampler2DArray cookie_tx)
{
  if (light.style_mode == LIGHT_STYLE_NONE) {
    return float3(1.0f);
  }

  float scale = max(light.style_params0.x, 1e-3f);
  float blend_strength = clamp(light.style_params0.y, 0.0f, 2.0f);
  float softness = clamp(light.style_params0.z, 0.0f, 1.0f);
  float coverage = clamp(light.style_params0.w, 0.0f, 1.0f);

  float phase = light.style_params1.x;
  float dispersion = clamp(light.style_params1.y, 0.0f, 1.0f);
  uint style_flag = floatBitsToUint(light.style_params1.z);

  float3 coord_3d;
  float2 uv;
  bool is_spherical;
  float uv_radius;
  float3 proj_dir;
  float3 ies_dir;
  style_compute_coords(light,
                       P,
                       lv,
                       style_flag,
                       scale,
                       coord_3d,
                       uv,
                       is_spherical,
                       uv_radius,
                       proj_dir,
                       ies_dir);

  float3 pattern = float3(1.0f);

  if (light.style_mode == LIGHT_STYLE_IMAGE) {
    if (light.style_cookie_layer >= 0) {
      float2 sample_uv = is_spherical ? fract(uv) : uv;
      float layer_f = float(light.style_cookie_layer);

      /* Resolution-independent UV-space softness driven directly by user Softness:
       * - softness == 0.0 (and baked light node trees): exact full-resolution mip 0
       * - softness > 0.0: smooth optical defocus sampled from a sharper mip via a 9-tap
       *   concentric rotated disk filter to avoid coarse bilinear mipmap blockiness. */
      float cookie_res = float(max(textureSize(cookie_tx, 0).x, 1));
      float max_lod = max(log2(cookie_res) - 2.0f, 0.0f);
      float blur_uv = softness * softness * softness * 0.025f;
      float cookie_lod = clamp(log2(1.0f + blur_uv * cookie_res), 0.0f, max_lod);

      float3 tex_col;
      if (cookie_lod > 0.15f) {
        float sample_lod = max(cookie_lod - 1.25f, 0.0f);
        float2 d_in0 = float2(0.4619f, 0.1913f) * blur_uv;
        float2 d_in1 = float2(-0.1913f, 0.4619f) * blur_uv;
        float2 d_out0 = float2(0.3827f, 0.9239f) * blur_uv;
        float2 d_out1 = float2(-0.9239f, 0.3827f) * blur_uv;

        float2 uv_i0 = is_spherical ? fract(sample_uv + d_in0) : (sample_uv + d_in0);
        float2 uv_i1 = is_spherical ? fract(sample_uv - d_in0) : (sample_uv - d_in0);
        float2 uv_i2 = is_spherical ? fract(sample_uv + d_in1) : (sample_uv + d_in1);
        float2 uv_i3 = is_spherical ? fract(sample_uv - d_in1) : (sample_uv - d_in1);
        float2 uv_o0 = is_spherical ? fract(sample_uv + d_out0) : (sample_uv + d_out0);
        float2 uv_o1 = is_spherical ? fract(sample_uv - d_out0) : (sample_uv - d_out0);
        float2 uv_o2 = is_spherical ? fract(sample_uv + d_out1) : (sample_uv + d_out1);
        float2 uv_o3 = is_spherical ? fract(sample_uv - d_out1) : (sample_uv - d_out1);

        float3 c_center = textureLod(cookie_tx, float3(sample_uv, layer_f), sample_lod).rgb;
        float3 c_in = textureLod(cookie_tx, float3(uv_i0, layer_f), sample_lod).rgb +
                      textureLod(cookie_tx, float3(uv_i1, layer_f), sample_lod).rgb +
                      textureLod(cookie_tx, float3(uv_i2, layer_f), sample_lod).rgb +
                      textureLod(cookie_tx, float3(uv_i3, layer_f), sample_lod).rgb;
        float3 c_out = textureLod(cookie_tx, float3(uv_o0, layer_f), sample_lod).rgb +
                       textureLod(cookie_tx, float3(uv_o1, layer_f), sample_lod).rgb +
                       textureLod(cookie_tx, float3(uv_o2, layer_f), sample_lod).rgb +
                       textureLod(cookie_tx, float3(uv_o3, layer_f), sample_lod).rgb;
        tex_col = c_center * 0.20f + c_in * 0.12f + c_out * 0.08f;
      }
      else {
        tex_col = textureLod(cookie_tx, float3(sample_uv, layer_f), 0.0f).rgb;
      }

      if (!is_spherical && !is_sun_light(light.type) &&
          (style_flag & LIGHT_STYLE_FLAG_NO_BORDER_FADE) == 0u)
      {
        /* Fade smoothly outside [0, 1] cookie projection bounds. */
        float2 edge_dist = abs(sample_uv - 0.5f) * 2.0f;
        float feather = max(softness * 0.25f, 1e-3f);
        float border_fade = 1.0f - smoothstep(1.0f - feather, 1.0f, max(edge_dist.x, edge_dist.y));
        tex_col *= border_fade;
      }
      pattern = tex_col;
    }
  }
  else {
    float2 grid_uv = (is_spot_light(light.type) || is_area_light(light.type)) ?
                         uv :
                         (coord_3d.xy * 0.35f + 0.5f);
    float max_theta = is_spot_light(light.type) ? atan(light.spot.spot_tan) :
                                                  float(EEVEE_PI * 0.5f);
    pattern = light_projection_eval_procedural(light.style_mode,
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
  }

  if ((style_flag & LIGHT_STYLE_FLAG_INVERT) != 0u) {
    pattern = max(float3(0.0f), float3(1.0f) - pattern);
  }

  return max(float3(0.0f), mix(float3(1.0f), pattern, blend_strength));
}

}  // namespace eevee::light
