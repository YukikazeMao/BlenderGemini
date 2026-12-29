/* SPDX-FileCopyrightText: 2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Depth of Field utils.
 */

#include "draw_view.bsl.hh"
#include "eevee_depth_of_field_shared.hh"
#include "gpu_shader_math_base.bsl.hh"

/* -------------------------------------------------------------------- */
/** \name Constants.
 * \{ */

#ifndef DOF_SLIGHT_FOCUS_DENSITY
#  define DOF_SLIGHT_FOCUS_DENSITY 2
#endif

/* Debug options */
#define debug_gather_perf false
#define debug_scatter_perf false
#define debug_resolve_perf false

#define no_smooth_intersection false
#define no_gather_occlusion false
#define no_gather_mipmaps false
#define no_gather_random false
#define no_gather_filtering false
#define no_scatter_occlusion false
#define no_scatter_pass false
#define no_foreground_pass false
#define no_background_pass false
#define no_slight_focus_pass false
#define no_focus_pass false
#define no_hole_fill_pass false

/* Distribute weights between near/slight-focus/far fields (slide 117). */
#define dof_layer_threshold (4.0f)
/* Make sure it overlaps. */
#define dof_layer_offset_fg (0.5f + 1.0f)
/* Extra offset for convolution layers to avoid light leaking from background. */
#define dof_layer_offset (0.5f + 0.5f)

#define dof_max_slight_focus_radius DOF_MAX_SLIGHT_FOCUS_RADIUS

const uint2 quad_offsets_u[4] = {uint2(0, 1), uint2(1, 1), uint2(1, 0), uint2(0, 0)};
const float2 quad_offsets[4] = {
    float2(-0.5f, 0.5f), float2(0.5f, 0.5f), float2(0.5f, -0.5f), float2(-0.5f, -0.5f)};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Weighting and downsampling utils.
 * \{ */

float dof_hdr_color_weight(float4 color)
{
  /* Very fast "luma" weighting. */
  float luma = (color.g * 2.0f) + (color.r + color.b);
  /* TODO(fclem) Pass correct exposure. */
  constexpr float exposure = 1.0f;
  return 1.0f / (luma * exposure + 4.0f);
}

float dof_coc_select(float4 cocs)
{
  /* Select biggest coc. */
  float selected_coc = cocs.x;
  if (abs(cocs.y) > abs(selected_coc)) {
    selected_coc = cocs.y;
  }
  if (abs(cocs.z) > abs(selected_coc)) {
    selected_coc = cocs.z;
  }
  if (abs(cocs.w) > abs(selected_coc)) {
    selected_coc = cocs.w;
  }
  return selected_coc;
}

/* NOTE: Do not forget to normalize weights afterwards. */
float4 dof_bilateral_coc_weights(float4 cocs)
{
  float chosen_coc = dof_coc_select(cocs);

  constexpr float scale = 4.0f; /* TODO(fclem) revisit. */
  /* NOTE: The difference between the cocs should be inside a abs() function,
   * but we follow UE4 implementation to improve how dithered transparency looks (see slide 19). */
  return saturate(1.0f - (chosen_coc - cocs) * scale);
}

/* NOTE: Do not forget to normalize weights afterwards. */
float4 dof_bilateral_color_weights(float4 colors[4])
{
  float4 weights;
  for (int i = 0; i < 4; i++) {
    weights[i] = dof_hdr_color_weight(colors[i]);
  }
  return weights;
}

/* Returns signed Circle of confusion radius (in pixel) based on depth buffer value [0..1]. */
float dof_coc_from_depth([[resource_table]] const draw::View &views,
                         DepthOfFieldData dof_data,
                         float2 uv,
                         float depth)
{
  const ViewMatrices view = views.get(0);

  if (is_panoramic(dof_data.camera_type)) {
    /* Use radial depth. */
    depth = -length(view.point_screen_to_view(float3(uv, depth)));
  }
  else {
    depth = view.depth_screen_to_view(depth);
  }
  if (dof_data.bokeh_field_curvature != 0.0f && dof_data.camera_type != CAMERA_ORTHO) {
    float2 ndc = uv * 2.0f - 1.0f;
    float r2 = min(dot(ndc, ndc), 2.0f);
    /* Petzval field curvature bends the focal surface relative to view-space Z (depth < 0). */
    depth -= dof_data.bokeh_field_curvature * dof_data.focus_distance * 0.35f * r2;
    depth = min(depth, -1e-4f);
  }
  if (dof_data.focus_half_range >= 0.0f) {
    /* A few screen-depth ULPs can span many view-space ULPs, especially
     * with a small near clip. Estimate the uncertainty at the boundary,
     * not at the pixel, so distant background cannot enter the band. */
    float offset = -depth - dof_data.focus_distance;
    float boundary = dof_data.focus_distance + sign(offset) * dof_data.focus_half_range;
    float scale = view.is_perspective() ?
                      square(max(boundary, 0.0f)) / abs(view.winmat[3][2]) :
                      1.0f / abs(view.winmat[2][2]);
    if (abs(offset) <= dof_data.focus_half_range + 4.8e-7f * scale) {
      return 0.0f;
    }
  }
  return coc_radius_from_camera_depth(dof_data, depth);
}

bool dof_has_stylized_bokeh(DepthOfFieldData dof_data)
{
  return (dof_data.bokeh_bubble != 0.0f) || (dof_data.bokeh_cats_eye > 0.0f) ||
         (dof_data.bokeh_hood_cut > 0.0f) || (dof_data.bokeh_donut_radius > 0.0f) ||
         (dof_data.bokeh_swirl > 0.0f) || (dof_data.bokeh_astigmatism != 0.0f) ||
         (dof_data.bokeh_coma != 0.0f) || (dof_data.bokeh_anamorphic_flip_fg != 0) ||
         (dof_data.bokeh_dirt_strength > 0.0f) || (dof_data.bokeh_outline_strength > 0.0f) ||
         (dof_data.bokeh_dispersion_mode != 0 && dof_data.bokeh_dispersion_strength > 0.0f) ||
         (dof_data.use_custom_bokeh != 0);
}

float dof_hash21(float2 p)
{
  p = fract(p * float2(123.34f, 456.21f));
  p += dot(p, p + 45.32f);
  return fract(p.x * p.y);
}

float2 dof_hash22(float2 p)
{
  float3 p3 = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.xx + p3.yz) * p3.zy);
}

float dof_value_noise(float2 p)
{
  float2 i = floor(p);
  float2 f = fract(p);
  float2 u = f * f * (3.0f - 2.0f * f);
  float a = dof_hash21(i);
  float b = dof_hash21(i + float2(1.0f, 0.0f));
  float c = dof_hash21(i + float2(0.0f, 1.0f));
  float d = dof_hash21(i + float2(1.0f, 1.0f));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/* Smoothly fade high-frequency stylized bokeh features in near-focus zones to avoid speckle. */
float dof_stylized_coc_fade(float signed_coc_px)
{
  float t = saturate((abs(signed_coc_px) - 2.0f) / 3.5f);
  return t * t * (3.0f - 2.0f * t);
}

/* Estimate energy compensation scale so lens dirt, bright rims, and donut obstruction keep
 * overall exposure stable. */
float dof_stylized_energy_compensation(int dirt_shape,
                                       float dirt_strength,
                                       float outline_strength,
                                       float rim_width,
                                       float cats_eye,
                                       int rim_mode,
                                       float donut_radius,
                                       int preserve_energy)
{
  if (preserve_energy == 0) {
    return 1.0f;
  }
  float scale = 1.0f;
  if (outline_strength > 0.0f) {
    /* Area mean of the quadratic rim on a unit disk. */
    float rim_mean = rim_width * (4.0f - rim_width) / 6.0f;
    float side_mul = (cats_eye > 0.0f && rim_mode != 0) ? 0.55f : 1.0f;
    scale += outline_strength * 2.5f * rim_mean * side_mul;
  }
  if (dirt_strength > 0.0f) {
    float avg_trans = (dirt_shape == 0) ? 0.82f :
                      ((dirt_shape == 1) ? 0.68f :
                      ((dirt_shape == 2) ? 0.65f :
                      ((dirt_shape == 3) ? 0.64f : 0.90f)));
    scale *= mix(1.0f, avg_trans, saturate(dirt_strength));
  }
  if (donut_radius > 0.0f) {
    float r_h = clamp(donut_radius, 0.0f, 0.85f);
    scale *= max(1.0f - r_h * r_h, 0.25f);
  }
  return max(scale, 0.25f);
}

/* Procedural lens imperfections in normalized entrance-pupil coordinates [-1..1]^2.
 * Shapes: 0 = Dust, 1 = Streaks, 2 = Mottled smudges, 3 = Onion rings, 4 = Lens scratches. */
float dof_bokeh_dirt(float2 k_uv,
                     float2 screen_ndc,
                     int shape,
                     int seed,
                     float rotation,
                     float strength,
                     float diffraction)
{
  if (strength <= 0.0f) {
    return 1.0f;
  }
  if (rotation != 0.0f) {
    float c_rot = cos(rotation);
    float s_rot = sin(rotation);
    k_uv = float2(k_uv.x * c_rot - k_uv.y * s_rot, k_uv.x * s_rot + k_uv.y * c_rot);
  }
  /* Subtle off-axis pupil perspective foreshortening near frame corners. */
  float r_scr = length(screen_ndc);
  if (r_scr > 1e-4f) {
    float2 dir_r = screen_ndc / r_scr;
    float proj = dot(k_uv, dir_r);
    float corner_stretch = 0.18f * min(r_scr, 1.2f);
    k_uv += dir_r * (proj * corner_stretch);
  }

  float2 seed_ofs = float2(fract(float(seed) * 0.1031f), fract(float(seed) * 0.1733f)) * 47.0f;
  float mask = 1.0f;
  float diff_glow = 0.0f;

  if (shape == 0) {
    /* Multi-scale dust particles and specks with strong contrast and diffraction micro-halos. */
    float2 g1 = (k_uv + seed_ofs) * 4.5f;
    float2 cell1 = floor(g1);
    float2 rnd1 = dof_hash22(cell1);
    float d1 = length(fract(g1) - (0.25f + 0.5f * rnd1));
    float rad1 = 0.09f + 0.15f * rnd1.x;
    float spot1 = smoothstep(rad1, rad1 + 0.045f, d1);
    float active1 = (rnd1.y > 0.52f) ? 1.0f : 0.0f;
    spot1 = mix(0.03f, 1.0f, mix(1.0f, spot1, active1));

    float2 g2 = (k_uv + seed_ofs * 1.7f) * 9.0f;
    float2 cell2 = floor(g2);
    float2 rnd2 = dof_hash22(cell2 + 19.3f);
    float d2 = length(fract(g2) - (0.25f + 0.5f * rnd2));
    float rad2 = 0.07f + 0.13f * rnd2.x;
    float spot2 = smoothstep(rad2, rad2 + 0.04f, d2);
    float active2 = (rnd2.y > 0.60f) ? 1.0f : 0.0f;
    spot2 = mix(0.06f, 1.0f, mix(1.0f, spot2, active2));

    if (diffraction > 0.0f) {
      float ring1 = exp(-square((d1 - (rad1 + 0.045f)) / 0.04f)) * active1;
      float ring2 = exp(-square((d2 - (rad2 + 0.035f)) / 0.035f)) * active2;
      diff_glow = (ring1 * 0.85f + ring2 * 0.45f) * diffraction;
    }

    mask = spot1 * spot2;
  }
  else if (shape == 1) {
    /* High-contrast directional wiping streaks and micro-scratches. */
    float ang1 = fract(float(seed) * 0.371f) * 3.14159265f;
    float2 d1 = float2(cos(ang1), sin(ang1));
    float2 p1 = float2(dot(k_uv, d1), dot(k_uv, float2(-d1.y, d1.x)));
    float n1 = dof_value_noise(float2(p1.x * 1.8f, p1.y * 18.0f) + seed_ofs);

    float ang2 = ang1 + 0.85f;
    float2 d2 = float2(cos(ang2), sin(ang2));
    float2 p2 = float2(dot(k_uv, d2), dot(k_uv, float2(-d2.y, d2.x)));
    float n2 = dof_value_noise(float2(p2.x * 2.2f, p2.y * 24.0f) + seed_ofs * 1.3f);

    float raw_streak = n1 * 0.65f + n2 * 0.35f;
    float streak = smoothstep(0.24f, 0.72f, raw_streak);
    mask = mix(0.04f, 1.0f, streak);
    if (diffraction > 0.0f) {
      float edge = exp(-square((raw_streak - 0.36f) / 0.08f));
      diff_glow = edge * 0.55f * diffraction;
    }
  }
  else if (shape == 2) {
    /* High-contrast mottled water spots and coating smudges. */
    float2 p = k_uv * 2.8f + seed_ofs;
    float f = dof_value_noise(p) * 0.55f + dof_value_noise(p * 2.3f + 7.1f) * 0.30f +
              dof_value_noise(p * 5.1f + 13.7f) * 0.15f;
    float ring_edge = smoothstep(0.0f, 0.16f, abs(f - 0.50f));
    float smudge = smoothstep(0.25f, 0.78f, f) * mix(0.12f, 1.0f, ring_edge);
    mask = mix(0.03f, 1.0f, smudge);
  }
  else if (shape == 3) {
    /* High-contrast concentric aspherical lens onion-ring grinding pattern. */
    float r = length(k_uv);
    float wobble = (dof_value_noise(k_uv * 3.5f + seed_ofs) - 0.5f) * 0.08f;
    float rings = 0.5f + 0.5f * cos((r + wobble) * 34.0f + float(seed) * 0.73f);
    rings = smoothstep(0.12f, 0.88f, rings);
    float micro = dof_value_noise(k_uv * 11.0f + seed_ofs);
    mask = mix(0.06f, 1.0f, rings * 0.84f + micro * 0.16f);
  }
  else {
    /* Lens scratches (shape == 4): bright specular/diffraction flare streaks with dark grooves. */
    float scratch_dark = 1.0f;
    float scratch_bright = 0.0f;
    for (int s = 0; s < 5; s++) {
      float fs = float(s);
      float2 rnd = dof_hash22(float2(float(seed) * 0.37f + fs * 13.7f, fs * 7.13f + 2.5f));
      float ang = rnd.x * 3.14159265f;
      float2 dir = float2(cos(ang), sin(ang));
      float2 nrm = float2(-dir.y, dir.x);
      float2 center = (dof_hash22(rnd * 31.7f + fs) - 0.5f) * 1.15f;
      float2 rel = k_uv - center;
      float along = dot(rel, dir);
      float perp = dot(rel, nrm);
      /* Subtle curvature along the scratch. */
      float curve = (rnd.y - 0.5f) * 0.25f * along * along;
      float d_line = abs(perp - curve);
      float half_len = 0.35f + 0.55f * rnd.y;
      float end_fade = 1.0f - smoothstep(half_len * 0.65f, half_len, abs(along));
      float micro_mod = 0.65f + 0.35f * dof_value_noise(float2(along * 14.0f + fs * 5.0f, fs));

      float groove = exp(-square(d_line / 0.016f)) * end_fade;
      float flare_core = exp(-square(d_line / 0.042f)) * end_fade * micro_mod;
      float flare_halo = exp(-square(d_line / 0.11f)) * end_fade * 0.45f;

      scratch_dark *= mix(1.0f, 0.12f, groove);
      scratch_bright += (flare_core * 1.45f + flare_halo * 0.65f);
    }
    mask = scratch_dark;
    diff_glow = scratch_bright * (0.65f + 0.85f * diffraction);
  }

  /* Boost perceptual contrast across the 0..1 range while preserving bright scratch highlights. */
  float eff_strength = pow(saturate(strength), 0.78f);
  float dark_contrast = pow(saturate(mask), mix(1.0f, 1.55f, eff_strength));
  return mix(1.0f, dark_contrast + diff_glow, eff_strength);
}

/* Compute aspect-corrected radial unit vector and normalized physical distance from optical center. */
void dof_screen_polar(float2 screen_ndc,
                      float2 texel_size,
                      float2 &out_dir_r,
                      float &out_r_norm)
{
  float aspect = (texel_size.x > 1e-6f && texel_size.y > 1e-6f) ? (texel_size.y / texel_size.x) :
                                                                   1.0f;
  float2 screen_pos = float2(screen_ndc.x * aspect, screen_ndc.y);
  float r_phys = length(screen_pos);
  if (r_phys <= 1e-4f) {
    out_dir_r = float2(1.0f, 0.0f);
    out_r_norm = 0.0f;
    return;
  }
  out_dir_r = screen_pos / r_phys;
  out_r_norm = r_phys / max(aspect, 1.0f);
}

/* Aspect-aware full-diameter Vesica Piscis optical vignetting (Optical Vignetting 2.0):
 * Supports asymmetric front/rear lens barrel radii, foreground polarity inversion, and
 * horizontal lens-hood / mirror-box flat cutoff.
 * `out_sdf_outer` bounds the +dir_r arc (away from screen center) and `out_sdf_inner` bounds -dir_r. */
float dof_cats_eye_sdf(float2 k_uv,
                       float2 screen_ndc,
                       float2 texel_size,
                       float cats_eye,
                       float asymmetry,
                       float hood_cut,
                       bool is_fg,
                       int invert_fg,
                       float &out_sdf_outer,
                       float &out_sdf_inner)
{
  float sdf_vig = -1.0f;
  out_sdf_outer = -1.0f;
  out_sdf_inner = -1.0f;

  if (cats_eye > 0.0f) {
    float2 dir_r;
    float r_norm;
    dof_screen_polar(screen_ndc, texel_size, dir_r, r_norm);
    if (r_norm <= 1e-4f) {
      out_sdf_outer = length(k_uv) - 1.0f;
      out_sdf_inner = out_sdf_outer;
      sdf_vig = out_sdf_outer;
    }
    else {
      float vig_t = saturate(r_norm * 0.68f * cats_eye);
      float a = clamp(1.0f - vig_t, 0.30f, 1.0f);
      float asym_eff = (is_fg && invert_fg != 0) ? -asymmetry : asymmetry;
      float a_outer = clamp(a * (1.0f + 0.45f * asym_eff), 0.22f, 1.0f);
      float a_inner = clamp(a * (1.0f - 0.45f * asym_eff), 0.22f, 1.0f);
      float c_out = (1.0f - a_outer * a_outer) / (2.0f * a_outer);
      float R_out = (1.0f + a_outer * a_outer) / (2.0f * a_outer);
      float c_in = (1.0f - a_inner * a_inner) / (2.0f * a_inner);
      float R_in = (1.0f + a_inner * a_inner) / (2.0f * a_inner);
      /* Circle centered at -c_out*dir_r bounds the +dir_r (outer, away from center) arc;
       * circle centered at +c_in*dir_r bounds the -dir_r (inner, toward center) arc. */
      out_sdf_outer = length(k_uv + dir_r * c_out) - R_out;
      out_sdf_inner = length(k_uv - dir_r * c_in) - R_in;
      sdf_vig = max(out_sdf_outer, out_sdf_inner);
    }
  }

  if (hood_cut > 0.0f) {
    /* Flat horizontal matte-box / mirror-box cutoff (flips top/bottom optically in foreground). */
    float y_cut = mix(1.0f, -0.15f, saturate(hood_cut));
    float y_eff = is_fg ? -k_uv.y : k_uv.y;
    float sdf_hood = -y_eff - y_cut;
    sdf_vig = (cats_eye > 0.0f) ? max(sdf_vig, sdf_hood) : sdf_hood;
  }

  return sdf_vig;
}

/* Catadioptric / mirror-lens central obstruction donut + off-axis crescent shift + spider vanes.
 * Returns positive SDF inside blocked regions (hole / spider struts), negative inside bokeh ring. */
float dof_donut_sdf(float2 k_uv,
                    float2 screen_ndc,
                    float2 texel_size,
                    float donut_radius,
                    float eccentricity,
                    float spider,
                    float rotation,
                    bool is_fg)
{
  if (donut_radius <= 0.0f) {
    return -1.0f;
  }
  float r_hole = clamp(donut_radius, 0.0f, 0.85f);
  float2 dir_r;
  float r_norm;
  dof_screen_polar(screen_ndc, texel_size, dir_r, r_norm);
  float fg_sign = is_fg ? -1.0f : 1.0f;
  float2 hole_center = dir_r * (fg_sign * r_norm * 0.42f * eccentricity * (1.0f - r_hole * 0.4f));
  float2 rel = k_uv - hole_center;
  float sdf_hole = r_hole - length(rel);
  if (spider > 0.0f) {
    /* 4 orthogonal secondary-mirror spider support vanes rotated by bokeh_rotation + 45 deg. */
    float ang = rotation + 0.78539816f;
    float cs = cos(ang);
    float sn = sin(ang);
    float2 pr = float2(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);
    float vane_w = mix(0.03f, 0.13f, saturate(spider));
    float sdf_spider = vane_w - min(abs(pr.x), abs(pr.y));
    return max(sdf_hole, sdf_spider);
  }
  return sdf_hole;
}

/* Bright outer rim highlight (supports single-side rim and foreground inversion for Cat's Eye). */
float dof_outline_rim_weight(float sdf_comb_norm,
                             float sdf_outer_norm,
                             float sdf_inner_norm,
                             float cats_eye,
                             int rim_mode,
                             bool is_fg,
                             int invert_fg,
                             float rim_width,
                             float strength)
{
  if (strength <= 0.0f) {
    return 1.0f;
  }
  float rim_t = saturate(1.0f + min(sdf_comb_norm, 0.0f) / max(rim_width, 1e-4f));
  rim_t = rim_t * rim_t;
  if (cats_eye > 0.0f && rim_mode != 0) {
    float side_outer = saturate((sdf_outer_norm - sdf_inner_norm) * 8.0f + 0.5f);
    if (is_fg && invert_fg != 0) {
      side_outer = 1.0f - side_outer;
    }
    float side_mask = (rim_mode == 1) ? side_outer : (1.0f - side_outer);
    rim_t *= side_mask;
  }
  return 1.0f + strength * 2.5f * rim_t;
}

/* Per-channel UV displacement & radial scaling for chromatic dispersion.
 * Modes: 1=Red/Blue, 2=Red/Green, 3=Yellow/Green, 4=Yellow/Blue, 5=Blue/Green, 6=RGB.
 * Axial LoCA polarity flips between foreground (signed_coc < 0) and background when invert_fg != 0. */
float2 dof_dispersion_channel_uv(float2 k_uv,
                                 float2 screen_ndc,
                                 int mode,
                                 float strength,
                                 int channel,
                                 float signed_coc,
                                 int invert_fg)
{
  if (mode == 0 || strength <= 0.0f) {
    return k_uv;
  }
  float r_scr = length(screen_ndc);
  float2 dir_r = (r_scr > 1e-4f) ? (screen_ndc / r_scr) : float2(0.70710678f, 0.70710678f);
  float2 dir_t = float2(-dir_r.y, dir_r.x);
  float lat_fac = 0.35f + 0.65f * min(r_scr, 1.2f);
  float d = 0.16f * strength;
  float loca_sign = (invert_fg != 0 && signed_coc < 0.0f) ? -1.0f : 1.0f;

  float2 shift = float2(0.0f);
  float scale = 1.0f;

  if (mode == 1) {
    /* Red / Blue */
    if (channel == 0) {
      shift = dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
    else if (channel == 1) {
      scale = 1.0f + 0.55f * d * loca_sign;
    }
    else {
      shift = -dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
  }
  else if (mode == 2) {
    /* Red / Green */
    if (channel == 0) {
      shift = dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
    else if (channel == 1) {
      shift = -dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
    else {
      scale = 1.0f + 0.55f * d * loca_sign;
    }
  }
  else if (mode == 3) {
    /* Yellow / Green */
    if (channel == 0) {
      shift = dir_r * (d * lat_fac);
    }
    else if (channel == 1) {
      scale = 1.0f - 0.45f * d * loca_sign;
    }
    else {
      scale = 1.0f + 0.65f * d * loca_sign;
    }
  }
  else if (mode == 4) {
    /* Yellow / Blue */
    if (channel == 0 || channel == 1) {
      shift = dir_r * (d * lat_fac);
      scale = 1.0f - 0.25f * d * loca_sign;
    }
    else {
      shift = -dir_r * (d * lat_fac);
      scale = 1.0f - 0.25f * d * loca_sign;
    }
  }
  else if (mode == 5) {
    /* Blue / Green */
    if (channel == 0) {
      scale = 1.0f + 0.55f * d * loca_sign;
    }
    else if (channel == 1) {
      shift = -dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
    else {
      shift = dir_r * (d * lat_fac);
      scale = 1.0f - 0.35f * d * loca_sign;
    }
  }
  else {
    /* Full RGB Spectrum */
    if (channel == 0) {
      shift = dir_r * (d * lat_fac);
      scale = 1.0f - 0.45f * d * loca_sign;
    }
    else if (channel == 1) {
      shift = dir_t * (0.65f * d * lat_fac);
    }
    else {
      shift = -dir_r * (d * lat_fac);
      scale = 1.0f + 0.35f * d * loca_sign;
    }
  }

  return (k_uv - shift * loca_sign) * scale;
}

/* The signed aperture distance follows blade curvature as well as round pupils.
 * Normalize the quadratic ring and its complement by their disk area means. */
float dof_bubble_weight(float sdf, float bubble, float width, bool is_fg, int invert_fg)
{
  float b = (is_fg && invert_fg != 0) ? -bubble : bubble;
  float t = saturate(1.0f + sdf / width);
  float mean = width * (4.0f - width) / 6.0f;
  float profile = (b > 0.0f) ? (0.12f + 0.88f * t * t / mean) :
                               ((1.0f - t * t) / (1.0f - mean));
  return mix(1.0f, profile, abs(b));
}

/* Transform normalized bokeh coordinates by Petzval radial compression (forward for scatter,
 * inverse for gather sampling offset). */
float2 dof_swirl_warp(float2 k_uv, float2 screen_ndc, float swirl, bool inverse_warp)
{
  if (swirl <= 0.0f) {
    return k_uv;
  }
  float r2 = dot(screen_ndc, screen_ndc);
  if (r2 <= 1e-6f) {
    return k_uv;
  }
  float2 dir_r = screen_ndc / sqrt(r2);
  float2 dir_t = float2(-dir_r.y, dir_r.x);
  float proj_r = dot(k_uv, dir_r);
  float proj_t = dot(k_uv, dir_t);
  float radial_compress = 1.0f + 1.6f * swirl * min(r2, 1.8f);
  float scale_r = inverse_warp ? (1.0f / radial_compress) : radial_compress;
  return dir_r * (proj_r * scale_r) + dir_t * proj_t;
}

/* Optical astigmatism: sagittal vs tangential focal plane separation that naturally flips 90 deg
 * between foreground and background (compresses minor axis so bokeh stays within unit disk). */
float2 dof_astigmatism_warp(float2 k_uv,
                            float2 screen_ndc,
                            float2 texel_size,
                            float astigmatism,
                            bool is_fg,
                            bool inverse_warp)
{
  if (astigmatism == 0.0f) {
    return k_uv;
  }
  float2 dir_r;
  float r_norm;
  dof_screen_polar(screen_ndc, texel_size, dir_r, r_norm);
  if (r_norm <= 1e-4f) {
    return k_uv;
  }
  float2 dir_t = float2(-dir_r.y, dir_r.x);
  float proj_r = dot(k_uv, dir_r);
  float proj_t = dot(k_uv, dir_t);
  float signed_astig = is_fg ? -astigmatism : astigmatism;
  float compress = 1.0f + abs(signed_astig) * min(r_norm * r_norm, 1.4f) * 1.45f;
  float scale = inverse_warp ? (1.0f / compress) : compress;
  if (signed_astig > 0.0f) {
    /* Tangential elongation (compress radial axis). */
    return dir_r * (proj_r * scale) + dir_t * proj_t;
  }
  /* Radial elongation (compress tangential axis). */
  return dir_r * proj_r + dir_t * (proj_t * scale);
}

/* Optical off-axis Coma (seagull / comet flare) mapped inside the unit bokeh disk so Gather and
 * Scatter match identically without quad clipping. */
void dof_coma_eval(float2 k_uv,
                   float2 screen_ndc,
                   float2 texel_size,
                   float coma,
                   bool is_fg,
                   float2 &out_k_warped,
                   float &out_coma_weight)
{
  if (coma == 0.0f) {
    out_k_warped = k_uv;
    out_coma_weight = 1.0f;
    return;
  }
  float2 dir_r;
  float r_norm;
  dof_screen_polar(screen_ndc, texel_size, dir_r, r_norm);
  if (r_norm <= 1e-4f) {
    out_k_warped = k_uv;
    out_coma_weight = 1.0f;
    return;
  }
  float2 dir_t = float2(-dir_r.y, dir_r.x);
  float coma_dir = ((coma >= 0.0f) ? 1.0f : -1.0f) * (is_fg ? -1.0f : 1.0f);
  float c_amt = abs(coma) * min(r_norm, 1.25f);
  float u = dot(k_uv, dir_r) * coma_dir;
  float v = dot(k_uv, dir_t);

  float head_ofs = 0.34f * c_amt;
  float u_rel = u + head_ofs;
  float u_w = (u_rel >= 0.0f) ? (u_rel / (1.0f + head_ofs)) :
                                (u_rel * (1.0f + 0.85f * c_amt));
  /* Classic fast-lens seagull wing curvature bending outer tangential wings toward tail. */
  u_w -= 0.72f * c_amt * (v * v);
  float v_w = v * (1.0f + 0.65f * c_amt * saturate(u_rel));

  out_k_warped = dir_r * (u_w * coma_dir) + dir_t * v_w;
  /* Concentrate luminance in the comet head and feather softly along the tail. */
  float tail_t = saturate(u_rel / (1.0f + head_ofs));
  out_coma_weight = mix(1.0f, mix(2.2f, 0.12f, pow(tail_t, 0.75f)), saturate(c_amt));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Gather & Scatter Weighting
 * \{ */

float dof_layer_weight(float coc, const bool is_foreground, const bool is_resolve)
{
  /* NOTE: These are full-resolution pixel CoC value. */
  if (is_resolve) {
    return saturate(-abs(coc) + dof_layer_threshold + dof_layer_offset) *
           float(is_foreground ? (coc <= 0.5f) : (coc > -0.5f));
  }

  coc *= 2.0f; /* Account for half pixel gather. */
  float threshold = dof_layer_threshold -
                    ((is_foreground) ? dof_layer_offset_fg : dof_layer_offset);
  return saturate(((is_foreground) ? -coc : coc) - threshold);
}

float4 dof_layer_weight(float4 coc)
{
  /* NOTE: Used for scatter pass which already flipped the sign correctly. */
  coc *= 2.0f; /* Account for half pixel gather. */
  return saturate(coc - dof_layer_threshold + dof_layer_offset);
}

/* NOTE: This is half-resolution CoC radius. */
float dof_sample_weight(float coc)
{
#if 1 /* Optimized */
  return min(1.0f, 1.0f / square(coc));
#else
  /* Full intensity if CoC radius is below the pixel footprint. */
  constexpr float min_coc = 1.0f;
  coc = max(min_coc, abs(coc));
  return (M_PI * min_coc * min_coc) / (M_PI * coc * coc);
#endif
}
float4 dof_sample_weight(float4 coc)
{
#if 1 /* Optimized */
  return min(float4(1.0f), 1.0f / square(coc));
#else
  /* Full intensity if CoC radius is below the pixel footprint. */
  constexpr float min_coc = 1.0f;
  coc = max(float4(min_coc), abs(coc));
  return (M_PI * min_coc * min_coc) / (M_PI * coc * coc);
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Circle of Confusion tiles
 * \{ */

struct CocTile {
  float fg_min_coc;
  float fg_max_coc;
  float fg_max_intersectable_coc;
  float bg_min_coc;
  float bg_max_coc;
  float bg_min_intersectable_coc;
};

/* WATCH: Might have to change depending on the texture format. */
static constexpr float dof_tile_large_coc = 1024.0f;

/* Init a CoC tile for reduction algorithms. */
CocTile dof_coc_tile_init()
{
  CocTile tile;
  tile.fg_min_coc = 0.0f;
  tile.fg_max_coc = -dof_tile_large_coc;
  tile.fg_max_intersectable_coc = dof_tile_large_coc;
  tile.bg_min_coc = dof_tile_large_coc;
  tile.bg_max_coc = 0.0f;
  tile.bg_min_intersectable_coc = dof_tile_large_coc;
  return tile;
}

CocTile dof_coc_tile_unpack(float3 fg, float3 bg)
{
  CocTile tile;
  tile.fg_min_coc = -fg.x;
  tile.fg_max_coc = -fg.y;
  tile.fg_max_intersectable_coc = -fg.z;
  tile.bg_min_coc = bg.x;
  tile.bg_max_coc = bg.y;
  tile.bg_min_intersectable_coc = bg.z;
  return tile;
}

void dof_coc_tile_pack(CocTile tile, float3 &out_fg, float3 &out_bg)
{
  out_fg.x = -tile.fg_min_coc;
  out_fg.y = -tile.fg_max_coc;
  out_fg.z = -tile.fg_max_intersectable_coc;
  out_bg.x = tile.bg_min_coc;
  out_bg.y = tile.bg_max_coc;
  out_bg.z = tile.bg_min_intersectable_coc;
}

[[force_inline]] CocTile dof_coc_tile_load(image2D tiles_fg_img, image2D tiles_bg_img, int2 texel)
{
  return dof_coc_tile_unpack(
      imageLoad(tiles_fg_img, clamp(texel, int2(0), imageSize(tiles_fg_img) - 1)).xyz,
      imageLoad(tiles_bg_img, clamp(texel, int2(0), imageSize(tiles_bg_img) - 1)).xyz);
}

[[force_inline]] void dof_coc_tile_store(image2D tiles_fg_img,
                                         image2D tiles_bg_img,
                                         int2 texel_out,
                                         CocTile tile_data)
{
  float3 out_fg;
  float3 out_bg;
  dof_coc_tile_pack(tile_data, out_fg, out_bg);
  imageStore(tiles_fg_img, texel_out, out_fg.xyzz);
  imageStore(tiles_bg_img, texel_out, out_bg.xyzz);
}

bool dof_do_fast_gather(float max_absolute_coc,
                        float min_absolute_coc,
                        const bool is_foreground,
                        const bool is_resolve)
{
  float min_weight = dof_layer_weight(
      (is_foreground) ? -min_absolute_coc : min_absolute_coc, is_foreground, is_resolve);
  if (min_weight < 1.0f) {
    return false;
  }
  /* FIXME(fclem): This is a workaround to fast gather triggering too early. Since we use custom
   * opacity mask, the opacity is not given to be 100% even for after normal threshold. */
  if (is_foreground && min_absolute_coc < dof_layer_threshold) {
    return false;
  }
  return (max_absolute_coc - min_absolute_coc) < (DOF_FAST_GATHER_COC_ERROR * max_absolute_coc);
}

struct CocTilePrediction {
  bool do_foreground;
  bool do_slight_focus;
  bool do_focus;
  bool do_background;
  bool do_hole_fill;
};

/**
 * Using the tile CoC infos, predict which convolutions are required and the ones that can be
 * skipped.
 */
CocTilePrediction dof_coc_tile_prediction_get(CocTile tile, const bool is_resolve)
{
  /* Based on tile value, predict what pass we need to load. */
  CocTilePrediction predict;

  predict.do_foreground = (-tile.fg_min_coc > dof_layer_threshold - dof_layer_offset_fg);
  bool fg_fully_opaque = predict.do_foreground &&
                         dof_do_fast_gather(-tile.fg_min_coc, -tile.fg_max_coc, true, is_resolve);
  predict.do_background = !fg_fully_opaque &&
                          (tile.bg_max_coc > dof_layer_threshold - dof_layer_offset);
#if 0 /* Unused. */
  bool bg_fully_opaque = predict.do_background &&
                         dof_do_fast_gather(-tile.bg_max_coc, tile.bg_min_coc, false, is_resolve);
#endif
  predict.do_hole_fill = !fg_fully_opaque && -tile.fg_min_coc > 0.0f;
  predict.do_focus = !fg_fully_opaque;
  predict.do_slight_focus = !fg_fully_opaque;

#if 0 /* Debug */
  predict.do_foreground = predict.do_background = predict.do_hole_fill = true;
#endif
  return predict;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Gathering
 * \{ */

/**
 * Generate samples in a square pattern with the ring radius. X is the center tile.
 *
 *    Dist1          Dist2
 *                 6 5 4 3 2
 *    3 2 1        7       1
 *    . X 0        .   X   0
 *    . . .        .       .
 *                 . . . . .
 *
 * Samples are expected to be mirrored to complete the pattern.
 */
int2 dof_square_ring_sample_offset(int ring_distance, int sample_id)
{
  int2 offset;
  if (sample_id < ring_distance) {
    offset.x = ring_distance;
    offset.y = sample_id;
  }
  else if (sample_id < ring_distance * 3) {
    offset.x = ring_distance - sample_id + ring_distance;
    offset.y = ring_distance;
  }
  else {
    offset.x = -ring_distance;
    offset.y = ring_distance - sample_id + 3 * ring_distance;
  }
  return offset;
}

/** \} */
