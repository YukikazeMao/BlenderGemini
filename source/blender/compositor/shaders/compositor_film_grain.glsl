/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_film_grain_infos.hh"

#ifdef OUTPUT_GRAIN_PASS
COMPUTE_SHADER_CREATE_INFO(compositor_film_grain_with_pass)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_film_grain)
#endif

#include "gpu_shader_compositor_texture_utilities.glsl"

float fg_hash12(float2 p, float seed_val)
{
  float2 pw = mod(p, float2(4096.0f));
  float3 p3 = fract(float3(pw.x, pw.y, pw.x) * 0.1031f + seed_val * 0.0173f);
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.x + p3.y) * p3.z);
}

/* Smooth [-1, 1] value noise matching ComfyUI-Hajimi-FilmGrade gl_renderer.js. */
float fg_value_noise(float2 p, float seed_val)
{
  float2 i = floor(p);
  float2 f = fract(p);
  float2 u = f * f * (float2(3.0f) - 2.0f * f);
  float a = fg_hash12(i + float2(0.0f, 0.0f), seed_val);
  float b = fg_hash12(i + float2(1.0f, 0.0f), seed_val);
  float c = fg_hash12(i + float2(0.0f, 1.0f), seed_val);
  float d = fg_hash12(i + float2(1.0f, 1.0f), seed_val);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0f - 1.0f;
}

float3 fg_linear_to_srgb(float3 c)
{
  float3 cl = clamp(c, float3(0.0f), float3(1.0f));
  float3 low = cl * 12.92f;
  float3 high = 1.055f * pow(cl, float3(1.0f / 2.4f)) - 0.055f;
  return mix(low, high, step(float3(0.0031308f), cl));
}

float3 fg_srgb_to_linear(float3 c)
{
  float3 cl = clamp(c, float3(0.0f), float3(1.0f));
  float3 low = cl / 12.92f;
  float3 high = pow((cl + 0.055f) / 1.055f, float3(2.4f));
  return mix(low, high, step(float3(0.04045f), cl));
}

float fg_perceptual_luma(float3 lin_rgb)
{
  float3 disp = fg_linear_to_srgb(lin_rgb);
  return dot(disp, float3(0.2126f, 0.7152f, 0.0722f));
}

float4 fg_sample_bilinear(sampler2D tx, float2 fcoord, int2 size)
{
  float2 clamped = clamp(fcoord, float2(0.0f), float2(size - int2(1)));
  int2 p0 = int2(floor(clamped));
  int2 p1 = min(p0 + int2(1), size - int2(1));
  float2 f = clamped - float2(p0);

  float4 c00 = texture_load(tx, p0);
  float4 c10 = texture_load(tx, int2(p1.x, p0.y));
  float4 c01 = texture_load(tx, int2(p0.x, p1.y));
  float4 c11 = texture_load(tx, p1);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float strength = params0.x;
  float grain_size = max(0.5f, params0.y);
  float clumpiness = params0.z;
  float chroma = params0.w;

  float shadows = params1.x;
  float midtones = params1.y;
  float highlights = params1.z;
  float seed_val = params1.w;

  float edge_tear = params2.x;
  float scan_tear = params2.y;
  float tear_angle = params2.z;
  float rgb_split = params2.w;

  float4 orig_color = texture_load(input_tx, texel);
  float fac = clamp(texture_load(factor_tx, texel).x, 0.0f, 1.0f);

  if (fac <= 0.0f ||
      (strength <= 1e-4f && edge_tear <= 1e-4f && scan_tear <= 1e-4f && rgb_split <= 1e-4f))
  {
    imageStore(output_img, texel, orig_color);
#ifdef OUTPUT_GRAIN_PASS
    imageStore(grain_img, texel, float4(0.5f, 0.5f, 0.5f, 1.0f));
#endif
    return;
  }

  /* Match ComfyUI-Hajimi-FilmGrade resolution calibration: min(w, h) / 1080. */
  float res_scale = float(min(size.x, size.y)) / 1080.0f;
  float px_scale = max(0.5f, res_scale);
  float2 px = float2(texel) + 0.5f;

  /* --------------------------------------------------------------------
   * Dual Physical Micro-Tearing (Ported from ComfyUI-Hajimi-FilmGrade):
   *  1) Edge Tear (边缘银盐咬蚀): Sobel/gradient-weighted grain-scale displacement
   *  2) Scan Tear (定向走片撕裂): Anisotropic elongated directional micro-slip
   *  3) RGB Split (乳剂RGB色散): Directional R/G/B emulsion channel misregistration
   * -------------------------------------------------------------------- */
  float2 disp_px = float2(0.0f);
  if (edge_tear > 1e-4f || scan_tear > 1e-4f) {
    if (edge_tear > 1e-4f) {
      float l_l = fg_perceptual_luma(texture_load(input_tx, texel + int2(-1, 0)).rgb);
      float l_r = fg_perceptual_luma(texture_load(input_tx, texel + int2(1, 0)).rgb);
      float l_d = fg_perceptual_luma(texture_load(input_tx, texel + int2(0, -1)).rgb);
      float l_u = fg_perceptual_luma(texture_load(input_tx, texel + int2(0, 1)).rgb);
      float edge_mag = sqrt((l_r - l_l) * (l_r - l_l) + (l_u - l_d) * (l_u - l_d));
      float ew = 0.22f + 0.78f * clamp(edge_mag * 2.5f, 0.0f, 1.0f);
      float edge_div = max(0.45f, grain_size * 0.9f * px_scale);
      float2 n_edge = float2(
          fg_value_noise(px / edge_div + float2(17.1f, 3.7f), seed_val),
          fg_value_noise(px / edge_div + float2(53.4f, 91.2f), seed_val));
      disp_px += n_edge * ew * (edge_tear * 1.9f * px_scale);
    }

    if (scan_tear > 1e-4f) {
      float ca = cos(tear_angle);
      float sa = sin(tear_angle);
      float2 rot_px = float2(px.x * ca + px.y * sa, -px.x * sa + px.y * ca);
      float along_div = max(1.0f, grain_size * 4.2f * px_scale);
      float perp_div = max(0.45f, grain_size * 0.85f * px_scale);
      float mid_div = max(0.8f, grain_size * 2.2f * px_scale);
      float n_along = fg_value_noise(
          float2(rot_px.x / along_div, rot_px.y / perp_div) + float2(12.3f, 45.6f), seed_val);
      float n_perp = fg_value_noise(
          float2(rot_px.x / mid_div, rot_px.y / perp_div) + float2(78.9f, 11.4f), seed_val);
      float2 scan_local = float2(n_along * scan_tear * 2.4f * px_scale,
                                 n_perp * scan_tear * 0.75f * px_scale);
      disp_px += float2(scan_local.x * ca - scan_local.y * sa,
                        scan_local.x * sa + scan_local.y * ca);
    }
  }

  float4 torn_color = orig_color;
  float2 fcoord = float2(texel);
  if (edge_tear > 1e-4f || scan_tear > 1e-4f || rgb_split > 1e-4f) {
    float2 base_pos = fcoord + disp_px;
    if (rgb_split > 1e-4f) {
      float ca = cos(tear_angle);
      float sa = sin(tear_angle);
      float2 sp = float2(rgb_split * 1.4f * px_scale, rgb_split * 0.6f * px_scale);
      float2 sp_px = float2(sp.x * ca - sp.y * sa, sp.x * sa + sp.y * ca);
      float4 c_r = fg_sample_bilinear(input_tx, base_pos + sp_px, size);
      float4 c_g = fg_sample_bilinear(input_tx, base_pos, size);
      float4 c_b = fg_sample_bilinear(input_tx, base_pos - sp_px, size);
      torn_color = float4(c_r.r, c_g.g, c_b.b, c_g.a);
    }
    else {
      torn_color = fg_sample_bilinear(input_tx, base_pos, size);
    }
  }

  /* --------------------------------------------------------------------
   * Silver-Halide Film Grain (Perceptual sRGB curve with HDR headroom preservation)
   * -------------------------------------------------------------------- */
  float3 lin_rgb = max(torn_color.rgb, float3(0.0f));
  float3 grain_delta_vis = float3(0.0f);

  if (strength > 1e-4f) {
    float fine_div = max(0.45f, grain_size * 0.65f * px_scale);
    float clump_div = max(0.80f, grain_size * 1.95f * px_scale);
    float fine = fg_value_noise(px / fine_div + float2(3.1f, 7.9f), seed_val);
    float clump = fg_value_noise(px / clump_div + float2(41.2f, 19.8f), seed_val);
    float luma_g = fine * (1.0f - 0.5f * clumpiness) + clump * (0.5f * clumpiness + 0.15f);

    float3 grain_vec = float3(luma_g);
    if (chroma > 1e-4f) {
      float dye_div = max(0.60f, grain_size * 1.4f * px_scale);
      float3 c_noise = float3(fg_value_noise(px / dye_div + float2(11.0f, 23.0f), seed_val),
                              fg_value_noise(px / dye_div + float2(67.0f, 89.0f), seed_val),
                              fg_value_noise(px / dye_div + float2(101.0f, 37.0f), seed_val));
      grain_vec = mix(grain_vec, c_noise, chroma * 0.65f);
    }

    /* Evaluate grain in perceptual display space while preserving scene-linear HDR > 1.0. */
    float3 hdr_excess = max(lin_rgb - float3(1.0f), float3(0.0f));
    float3 c_disp = fg_linear_to_srgb(min(lin_rgb, float3(1.0f)));

    float lum = clamp(dot(c_disp, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f, 1.0f);
    float resp = (1.0f - lum) * (1.0f - lum) * shadows + 4.0f * lum * (1.0f - lum) * midtones +
                 (lum * lum) * highlights;
    float3 soft_mask = float3(1.0f) - (2.0f * c_disp - 1.0f) * (2.0f * c_disp - 1.0f);
    float3 grain_delta = grain_vec * resp * (strength * 0.095f) *
                         (float3(0.35f) + 0.65f * soft_mask);
    grain_delta_vis = grain_delta;

    float3 c_grained_disp = clamp(c_disp + grain_delta, float3(0.0f), float3(1.0f));
    float3 hdr_mod = max(float3(0.0f), float3(1.0f) + grain_vec * (highlights * strength * 0.045f));
    lin_rgb = fg_srgb_to_linear(c_grained_disp) + hdr_excess * hdr_mod;
  }

  float3 out_rgb = mix(orig_color.rgb, lin_rgb, fac);
  imageStore(output_img, texel, float4(out_rgb, orig_color.a));

#ifdef OUTPUT_GRAIN_PASS
  float3 grain_vis = clamp(float3(0.5f) + grain_delta_vis * 2.5f * fac, float3(0.0f), float3(1.0f));
  imageStore(grain_img, texel, float4(grain_vis, 1.0f));
#endif
}
