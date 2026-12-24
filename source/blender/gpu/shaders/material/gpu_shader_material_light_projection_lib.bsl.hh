/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared procedural light projection presets (used by both EEVEE light cookies
 * and ShaderNodeLightProjection surface/light shaders).
 */

#pragma once

#include "gpu_shader_material_fractal_noise.bsl.hh"
#include "gpu_shader_material_voronoi.bsl.hh"
#include "gpu_shader_math_constants.bsl.hh"

#define LIGHT_PROJ_NONE 0
#define LIGHT_PROJ_IMAGE 1
#define LIGHT_PROJ_LEAVES 2
#define LIGHT_PROJ_CLOUDS 3
#define LIGHT_PROJ_CAUSTICS 4
#define LIGHT_PROJ_IES 5
#define LIGHT_PROJ_DISCO 6
#define LIGHT_PROJ_BLINDS 7
#define LIGHT_PROJ_WINDOW 8
#define LIGHT_PROJ_STARBURST 9
#define LIGHT_PROJ_AURORA 10
#define LIGHT_PROJ_FIRE 11
#define LIGHT_PROJ_PRISM 12
#define LIGHT_PROJ_RAIN 13

float3 light_proj_hsv_to_rgb(float h, float s, float v)
{
  float3 k = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
  float3 p = abs(fract(float3(h) + k) * 6.0f - 3.0f);
  return v * mix(float3(1.0f), clamp(p - 1.0f, 0.0f, 1.0f), s);
}

VoronoiParams light_proj_voronoi_params(float randomness)
{
  VoronoiParams vp;
  vp.scale = 1.0f;
  vp.detail = 0.0f;
  vp.roughness = 0.5f;
  vp.lacunarity = 2.0f;
  vp.smoothness = 0.1f;
  vp.exponent = 2.0f;
  vp.randomness = clamp(randomness, 0.0f, 1.0f);
  vp.max_distance = 0.0f;
  vp.normalize = false;
  vp.feature = SHD_VORONOI_F1;
  vp.metric = SHD_VORONOI_EUCLIDEAN;
  return vp;
}

float light_proj_caustics_layer(float3 coord, float phase, float softness, float coverage)
{
  VoronoiParams vp = light_proj_voronoi_params(0.9f);
  float3 drift_a = float3(phase * 0.45f, -phase * 0.31f, phase * 0.18f);
  float3 drift_b = float3(-phase * 0.37f, phase * 0.41f, -phase * 0.23f);

  float warp = noise_fbm(coord * 0.7f + float3(0.0f, 0.0f, phase * 0.25f),
                         2.0f,
                         0.5f,
                         2.0f,
                         0.0f,
                         0.0f,
                         true);
  float3 warped = coord + float3(warp - 0.5f) * 0.45f;

  float edge_a = voronoi_distance_to_edge(vp, warped * 2.4f + drift_a);
  float edge_b = voronoi_distance_to_edge(
      vp, warped * 2.85f + drift_b + float3(11.3f, 5.7f, 2.1f));

  float edge_dist = min(edge_a, edge_b);
  float sharpness = mix(9.0f, 2.2f, softness);
  float intensity = pow(clamp(1.0f - edge_dist * (1.8f + (1.0f - coverage) * 1.4f), 0.0f, 1.0f),
                        sharpness);
  float caustic_base = mix(0.05f, 0.22f, coverage);
  return clamp(caustic_base + intensity * (1.25f + coverage * 1.15f), 0.0f, 1.0f);
}

float3 light_projection_eval_procedural(int mode,
                                        float3 coord_3d,
                                        float2 grid_uv,
                                        float3 proj_dir,
                                        float3 ies_dir,
                                        float max_theta,
                                        float uv_radius,
                                        bool is_spherical,
                                        float scale,
                                        float coverage,
                                        float softness,
                                        float phase,
                                        float dispersion)
{
  if (mode == LIGHT_PROJ_LEAVES) {
    float3 sway = float3(sin(phase * 1.1f) * 0.12f, cos(phase * 0.85f) * 0.12f, phase * 0.04f);
    float canopy_macro = noise_fbm(
        coord_3d * 1.1f + sway * 0.5f, 4.0f, 0.55f, 2.05f, 0.0f, 0.0f, true);
    VoronoiParams vp = light_proj_voronoi_params(0.95f);
    VoronoiOutput leaf_cells = voronoi_f1(vp, coord_3d * 3.4f + sway);
    VoronoiOutput twig_cells = voronoi_f1(vp, coord_3d * 6.8f - sway * 1.3f);

    float leaf_shape = smoothstep(0.22f, 0.62f, leaf_cells.Distance) * 0.65f +
                       smoothstep(0.25f, 0.72f, twig_cells.Distance) * 0.35f;
    float sunlight_mask = mix(canopy_macro, leaf_shape, 0.62f);
    float threshold = mix(0.25f, 0.78f, 1.0f - coverage);
    float feather = mix(0.03f, 0.32f, softness);
    float shaft = smoothstep(threshold - feather, threshold + feather, sunlight_mask);
    return float3(mix(0.04f, 1.0f, shaft));
  }
  if (mode == LIGHT_PROJ_CLOUDS) {
    float3 drift = float3(phase * 0.22f, phase * 0.11f, phase * 0.03f);
    float warp = noise_fbm(coord_3d * 0.45f - drift * 0.5f, 3.0f, 0.5f, 2.0f, 0.0f, 0.0f, true);
    float clouds = noise_fbm(coord_3d * 0.8f + drift + float3(warp - 0.5f) * 0.65f,
                             5.0f,
                             0.56f,
                             2.05f,
                             0.0f,
                             0.0f,
                             true);
    float threshold = mix(0.25f, 0.78f, coverage);
    float feather = mix(0.04f, 0.38f, softness);
    float clear_sky = 1.0f - smoothstep(threshold - feather, threshold + feather, clouds);
    float3 shadow_tint = mix(float3(0.08f), float3(0.12f, 0.16f, 0.24f), dispersion);
    return mix(shadow_tint, float3(1.0f), clear_sky);
  }
  if (mode == LIGHT_PROJ_CAUSTICS) {
    if (dispersion > 0.01f) {
      float shift = dispersion * 0.055f;
      float r = light_proj_caustics_layer(
          coord_3d + float3(shift, 0.0f, 0.0f), phase, softness, coverage);
      float g = light_proj_caustics_layer(coord_3d, phase, softness, coverage);
      float b = light_proj_caustics_layer(
          coord_3d - float3(shift, 0.0f, 0.0f), phase, softness, coverage);
      return float3(r, g, b);
    }
    return float3(light_proj_caustics_layer(coord_3d, phase, softness, coverage));
  }
  if (mode == LIGHT_PROJ_IES) {
    float cos_theta = clamp(-ies_dir.z, -1.0f, 1.0f);
    float theta = acos(cos_theta);
    float norm_r = clamp(theta / max(max_theta, 1e-4f), 0.0f, 1.0f);

    float lobes = mix(2.0f, 8.0f, coverage);
    float concentric = 0.5f + 0.5f * cos(norm_r * float(M_PI) * lobes);
    float azimuth = atan(ies_dir.y, ies_dir.x);
    float radial_ribs = 0.5f + 0.5f * cos(azimuth * round(mix(4.0f, 16.0f, coverage)) + phase);
    float core_arg = norm_r * (1.2f + (1.0f - coverage) * 2.0f);
    float core = exp(-(core_arg * core_arg));
    float ies_profile = mix(core, core * concentric, mix(0.85f, 0.35f, softness));
    ies_profile *= mix(1.0f, mix(0.6f, 1.25f, radial_ribs), dispersion);
    return float3(clamp(ies_profile * 1.4f, 0.0f, 1.0f));
  }
  if (mode == LIGHT_PROJ_DISCO) {
    float s = sin(phase);
    float c = cos(phase);
    float3 rot_d = float3(proj_dir.x * c - proj_dir.y * s,
                          proj_dir.x * s + proj_dir.y * c,
                          proj_dir.z);
    float3 mirror_coord = rot_d * mix(4.0f, 18.0f, scale * 0.25f);

    VoronoiParams vp = light_proj_voronoi_params(0.35f);
    VoronoiOutput facets = voronoi_f1(vp, mirror_coord);
    float spot_size = mix(0.18f, 0.58f, coverage);
    float edge_soft = mix(0.015f, 0.22f, softness);
    float glint = 1.0f -
                  smoothstep(spot_size - edge_soft, spot_size + edge_soft, facets.Distance);
    float hue = fract(facets.Color.x * 1.37f + facets.Color.y * 0.73f + phase * 0.05f);
    float3 spot_color = mix(float3(1.0f), light_proj_hsv_to_rgb(hue, 0.9f, 1.0f), dispersion);
    return spot_color * (glint * 2.2f);
  }
  if (mode == LIGHT_PROJ_BLINDS) {
    float2 p = coord_3d.xy;
    float s = sin(phase * 0.25f);
    float c = cos(phase * 0.25f);
    float stripe_coord = p.x * s + p.y * c;
    float wave = fract(stripe_coord * 2.5f);
    float slat_open = mix(0.2f, 0.85f, coverage);
    float feather = mix(0.01f, 0.22f, softness);
    float slit = smoothstep(0.0f, feather, wave) *
                 (1.0f - smoothstep(slat_open - feather, slat_open, wave));
    float dust = mix(0.88f, 1.08f, noise_fbm(coord_3d * 1.6f, 3.0f, 0.5f, 2.0f, 0.0f, 0.0f, true));
    return float3(mix(0.02f, 1.0f, slit) * dust);
  }
  if (mode == LIGHT_PROJ_WINDOW) {
    float2 pan = abs(fract(grid_uv * 2.0f) - 0.5f) * 2.0f;
    float frame_bar = mix(0.65f, 0.92f, coverage);
    float feather = mix(0.01f, 0.16f, softness);
    float pane_x = 1.0f - smoothstep(frame_bar - feather, frame_bar, pan.x);
    float pane_y = 1.0f - smoothstep(frame_bar - feather, frame_bar, pan.y);
    float pane = pane_x * pane_y;
    float2 outer = abs(grid_uv - 0.5f) * 2.0f;
    float vignette = 1.0f - smoothstep(0.88f - feather, 1.0f, max(outer.x, outer.y));
    float glass_tint = mix(
        0.95f, 1.05f, noise_fbm(coord_3d * 2.0f, 2.0f, 0.5f, 2.0f, 0.0f, 0.0f, true));
    return float3(mix(0.02f, 1.0f, pane * vignette) * glass_tint);
  }
  if (mode == LIGHT_PROJ_STARBURST) {
    float ang = atan(proj_dir.y, proj_dir.x) + phase * 0.5f;
    float rays_count = round(mix(4.0f, 16.0f, coverage));
    float ray = pow(0.5f + 0.5f * cos(ang * rays_count), mix(8.0f, 1.5f, softness));
    float ray2 = pow(0.5f + 0.5f * cos(ang * rays_count * 2.0f + 0.7f), mix(12.0f, 2.0f, softness));
    float radial = is_spherical ? 1.0f : exp(-uv_radius * mix(3.2f, 0.8f, coverage));
    float core = exp(-uv_radius * mix(6.0f, 1.8f, softness));
    float star = clamp(core * 0.85f + (ray * 0.8f + ray2 * 0.4f) * radial * 1.4f, 0.0f, 1.0f);
    float hue = fract(ang * (0.5f / float(M_PI)) + radial * 0.3f);
    float3 col = mix(float3(1.0f), light_proj_hsv_to_rgb(hue, 0.65f, 1.0f), dispersion);
    return col * (star * 1.8f);
  }
  if (mode == LIGHT_PROJ_AURORA) {
    float3 p = coord_3d * 0.7f;
    float warp = noise_fbm(p + float3(phase * 0.18f, -phase * 0.12f, 0.0f),
                           4.0f,
                           0.55f,
                           2.0f,
                           0.0f,
                           0.0f,
                           true);
    float curtain = sin((p.x * 2.2f + warp * 5.0f) + phase * 0.4f);
    float band = 1.0f - smoothstep(mix(0.05f, 0.45f, softness),
                                   mix(0.45f, 0.95f, coverage),
                                   abs(curtain));
    float vertical_streaks = noise_fbm(
        float3(p.x * 6.0f + warp * 2.0f, p.y * 0.6f, phase * 0.25f),
        3.0f,
        0.5f,
        2.0f,
        0.0f,
        0.0f,
        true);
    float lum = band * mix(0.45f, 1.35f, vertical_streaks);
    float3 aurora_col = mix(float3(0.1f, 0.95f, 0.55f),
                            float3(0.55f, 0.25f, 0.95f),
                            clamp(warp * 1.4f - 0.2f, 0.0f, 1.0f));
    return mix(float3(lum), aurora_col * lum * 1.4f, max(dispersion, 0.35f));
  }
  if (mode == LIGHT_PROJ_FIRE) {
    float3 p = coord_3d * 1.3f;
    float rise = phase * 1.2f;
    float flame_a = noise_fbm(float3(p.x * 1.6f, p.y * 0.9f - rise, p.z + phase * 0.2f),
                              5.0f,
                              0.6f,
                              2.05f,
                              0.0f,
                              0.0f,
                              true);
    float flame_b = noise_fbm(float3(p.x * 3.1f + 3.7f, p.y * 1.7f - rise * 1.4f, p.z),
                              3.0f,
                              0.55f,
                              2.0f,
                              0.0f,
                              0.0f,
                              true);
    float heat = clamp(mix(flame_a, flame_b, 0.4f) * mix(0.7f, 1.6f, coverage), 0.0f, 1.0f);
    float flicker = 0.78f + 0.32f * sin(phase * 4.3f + sin(phase * 7.1f));
    float intensity = pow(heat, mix(2.4f, 0.8f, softness)) * flicker * 1.6f;
    float3 ember_col = mix(float3(1.0f, 0.22f, 0.02f), float3(1.0f, 0.88f, 0.45f), heat);
    return mix(float3(intensity), ember_col * intensity, max(dispersion, 0.45f));
  }
  if (mode == LIGHT_PROJ_PRISM) {
    VoronoiParams vp = light_proj_voronoi_params(0.85f);
    float3 p = coord_3d * 2.2f + float3(phase * 0.2f, -phase * 0.15f, 0.0f);
    VoronoiOutput cells = voronoi_f1(vp, p);
    float edge = voronoi_distance_to_edge(vp, p * 1.15f);
    float caustic = pow(clamp(1.0f - edge * mix(2.5f, 1.0f, coverage), 0.0f, 1.0f),
                        mix(5.0f, 1.5f, softness));
    float hue = fract(cells.Color.x * 1.5f + cells.Color.y * 0.8f + edge * 1.8f + phase * 0.08f);
    float3 spec = light_proj_hsv_to_rgb(hue, mix(0.35f, 1.0f, dispersion), 1.0f);
    return spec * (mix(0.25f, 1.0f, cells.Distance) + caustic * 1.3f);
  }
  if (mode == LIGHT_PROJ_RAIN) {
    float3 p = float3(coord_3d.x * 5.0f + coord_3d.y * 1.2f,
                      coord_3d.y * 0.45f + phase * 1.8f,
                      coord_3d.z * 0.5f);
    float streak = noise_fbm(p, 4.0f, 0.6f, 2.0f, 0.0f, 0.0f, true);
    float thr = mix(0.75f, 0.35f, coverage);
    float feather = mix(0.02f, 0.22f, softness);
    float rain = smoothstep(thr - feather, thr + feather, streak);
    VoronoiParams vp = light_proj_voronoi_params(0.95f);
    VoronoiOutput drops = voronoi_f1(vp, coord_3d * 3.5f + float3(0.0f, phase * 0.8f, 0.0f));
    float glint = pow(clamp(1.0f - drops.Distance * 2.2f, 0.0f, 1.0f), 5.0f) * 0.7f;
    float3 cool = mix(float3(1.0f), float3(0.65f, 0.82f, 1.0f), dispersion);
    return cool * mix(0.18f, 1.35f, clamp(rain + glint, 0.0f, 1.0f));
  }

  return float3(1.0f);
}
