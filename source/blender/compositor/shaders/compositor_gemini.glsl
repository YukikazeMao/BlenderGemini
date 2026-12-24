/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_gemini_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_gemini_uber)

#include "gpu_shader_compositor_texture_utilities.glsl"

#define GEMINI_PI 3.14159265358979323846f

float gemini_luma(float3 c)
{
  return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

float gemini_hash12(float2 p)
{
  float3 p3 = fract(float3(p.xyx) * 0.1031f);
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.x + p3.y) * p3.z);
}

float gemini_noise2d(float2 p)
{
  float2 i = floor(p);
  float2 f = fract(p);
  float2 u = f * f * (3.0f - 2.0f * f);
  float a = gemini_hash12(i + float2(0.0f, 0.0f));
  float b = gemini_hash12(i + float2(1.0f, 0.0f));
  float c = gemini_hash12(i + float2(0.0f, 1.0f));
  float d = gemini_hash12(i + float2(1.0f, 1.0f));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float4 gemini_sample_bicubic(sampler2D tx, float2 uv, int2 size)
{
  float2 fsize = float2(size);
  float2 coord = uv * fsize - 0.5f;
  float2 base = floor(coord);
  float2 f = coord - base;

  float2 f2 = f * f;
  float2 f3 = f2 * f;

  /* Catmull-Rom bicubic weights. */
  float2 w0 = -0.5f * f3 + f2 - 0.5f * f;
  float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
  float2 w2 = -1.5f * f3 + 2.0f * f2 + 0.5f * f;
  float2 w3 = 0.5f * f3 - 0.5f * f2;

  float4 sum = float4(0.0f);
  float wx[4] = {w0.x, w1.x, w2.x, w3.x};
  float wy[4] = {w0.y, w1.y, w2.y, w3.y};
  for (int jy = -1; jy <= 2; jy++) {
    for (int ix = -1; ix <= 2; ix++) {
      int2 p = int2(base) + int2(ix, jy);
      sum += texture_load(tx, p) * (wx[ix + 1] * wy[jy + 1]);
    }
  }
  return max(sum, float4(0.0f));
}

float3 gemini_procedural_lens_dirt(float2 uv, float scale, int dirt_type)
{
  float2 p = (uv - 0.5f) * scale;
  float r = length(uv - 0.5f) * 1.4142f;

  /* Fine micro-dust + hexagonal bokeh specks. */
  float dust = pow(gemini_noise2d(p * 42.0f), 4.0f) * 0.85f +
               pow(gemini_noise2d(p * 115.0f), 6.0f) * 1.25f;
  /* Soft out-of-focus bokeh circles. */
  float2 grid1 = fract(p * 9.5f) - 0.5f;
  float2 id1 = floor(p * 9.5f);
  float rnd = gemini_hash12(id1);
  float bokeh_spot = smoothstep(0.32f * rnd, 0.18f * rnd, length(grid1)) * step(0.55f, rnd);

  float pattern = dust + bokeh_spot * 0.75f;
  if (dirt_type == 1) {
    /* Fingerprints & Oily Smudges: concentric whorl ridges modulated by soft blotches. */
    float2 fp_c = p * 3.2f + float2(0.35f, -0.2f);
    float whorl = 0.5f + 0.5f * sin(length(fp_c) * 95.0f + gemini_noise2d(fp_c * 4.0f) * 6.0f);
    float mask = smoothstep(0.65f, 0.15f, length(fp_c)) * gemini_noise2d(p * 6.0f);
    pattern = dust * 0.5f + whorl * mask * 1.35f;
  }
  else if (dirt_type == 2) {
    /* Raindrops & Water Spots: bright refracted droplet rings. */
    float2 drop_uv = fract(p * 7.0f) - 0.5f;
    float2 drop_id = floor(p * 7.0f);
    float drnd = gemini_hash12(drop_id + 17.0f);
    float d_len = length(drop_uv);
    float ring = smoothstep(0.36f * drnd, 0.28f * drnd, d_len) *
                 smoothstep(0.14f * drnd, 0.26f * drnd, d_len);
    pattern = dust * 0.35f + ring * step(0.35f, drnd) * 1.6f;
  }
  else if (dirt_type == 3) {
    /* Vintage Scratched Coating: directional micro-scratches. */
    float scr1 = pow(gemini_noise2d(float2(p.x * 95.0f + p.y * 12.0f, p.y * 3.5f)), 8.0f);
    float scr2 = pow(gemini_noise2d(float2(p.x * 4.0f, p.y * 85.0f - p.x * 15.0f)), 8.0f);
    pattern = dust * 0.6f + (scr1 + scr2) * 1.45f;
  }

  return float3(clamp(pattern, 0.0f, 2.0f)) * (0.7f + 0.3f * r);
}

/* 1. Gemini Sharpen (RCAS + Multi-Scale DoG + Deconvolution Crisp) */
float4 eval_gemini_sharpen(int2 texel, int2 size)
{
  float strength = params0.x;
  float radius = max(params0.y, 0.5f);
  float clamp_halo = clamp(params0.z, 0.0f, 1.0f);
  float noise_thr = max(params0.w, 0.0f);
  int algo_mode = int(round(params1.x));

  float4 center = texture_load(input_tx, texel);
  int step1 = max(1, int(round(radius)));
  int step2 = max(2, int(round(radius * 2.0f)));

  float3 n = texture_load(input_tx, texel + int2(0, step1)).rgb;
  float3 s = texture_load(input_tx, texel + int2(0, -step1)).rgb;
  float3 e = texture_load(input_tx, texel + int2(step1, 0)).rgb;
  float3 w = texture_load(input_tx, texel + int2(-step1, 0)).rgb;

  float3 ne = texture_load(input_tx, texel + int2(step1, step1)).rgb;
  float3 nw = texture_load(input_tx, texel + int2(-step1, step1)).rgb;
  float3 se = texture_load(input_tx, texel + int2(step1, -step1)).rgb;
  float3 sw = texture_load(input_tx, texel + int2(-step1, -step1)).rgb;

  float3 min_ring = min(min(n, s), min(e, w));
  float3 max_ring = max(max(n, s), max(e, w));
  float3 min_all = min(min_ring, center.rgb);
  float3 max_all = max(max_ring, center.rgb);

  float local_contrast = gemini_luma(max_all - min_all);
  float noise_gate = smoothstep(noise_thr * 0.5f, noise_thr + 1e-4f, local_contrast);

  float3 blur_fine = (n + s + e + w) * 0.15f + (ne + nw + se + sw) * 0.10f;
  float3 detail_fine = center.rgb - blur_fine;

  float3 out_rgb = center.rgb;
  if (algo_mode == 0) {
    /* RCAS contrast-adaptive sharpening. */
    float luma_c = gemini_luma(center.rgb);
    float luma_min = gemini_luma(min_ring);
    float luma_max = gemini_luma(max_ring);
    float adaptive = 1.0f - clamp((luma_max - luma_min) / max(luma_max + 0.05f, 1e-4f), 0.0f, 0.9f);
    float highlight_protect = 1.0f / (1.0f + max(luma_c - 1.0f, 0.0f) * 2.0f);
    out_rgb = center.rgb + detail_fine * (strength * 1.65f * adaptive * highlight_protect * noise_gate);
  }
  else if (algo_mode == 1) {
    /* Multi-Scale Detail (Fine High-Freq + Medium Local Clarity). */
    float3 n2 = texture_load(input_tx, texel + int2(0, step2)).rgb;
    float3 s2 = texture_load(input_tx, texel + int2(0, -step2)).rgb;
    float3 e2 = texture_load(input_tx, texel + int2(step2, 0)).rgb;
    float3 w2 = texture_load(input_tx, texel + int2(-step2, 0)).rgb;
    float3 blur_med = (n2 + s2 + e2 + w2) * 0.25f;
    float3 detail_med = blur_fine - blur_med;
    out_rgb = center.rgb + (detail_fine * 1.35f + detail_med * 0.85f) * (strength * noise_gate);
  }
  else if (algo_mode == 2) {
    /* Optical Deconvolution Crisp. */
    float3 ratio1 = center.rgb / max(blur_fine, float3(1e-4f));
    float3 deconv = center.rgb * mix(float3(1.0f), clamp(ratio1, float3(0.4f), float3(2.5f)), 0.75f);
    out_rgb = mix(center.rgb, deconv + detail_fine * 0.55f, strength * noise_gate);
  }
  else {
    /* Film Luminance Edge Crisp (chrominance-preserving). */
    float luma_c = gemini_luma(center.rgb);
    float luma_blur = gemini_luma(blur_fine);
    float luma_diff = (luma_c - luma_blur) * strength * 1.5f * noise_gate;
    float new_luma = max(0.0f, luma_c + luma_diff);
    out_rgb = center.rgb * (new_luma / max(luma_c, 1e-4f));
  }

  /* Anti-ringing halo limiter. */
  float3 expand = (max_all - min_all) * (1.0f - clamp_halo * 0.85f) + float3(0.02f);
  out_rgb = clamp(out_rgb, min_all - expand, max_all + expand);
  return float4(max(out_rgb, float3(0.0f)), center.a);
}

/* 2. Gemini Soften (Multi-Scale Silky Surface Soften + Tiffen Black Pro-Mist + Orton Glow) */
float4 eval_gemini_soften(int2 texel, int2 size)
{
  float strength = clamp(params0.x, 0.0f, 1.0f);
  float edge_preserve = clamp(params0.z, 0.0f, 1.0f);
  float highlight_spread = max(params0.w, 0.0f);
  float shadow_lift = clamp(params1.x, 0.0f, 0.5f);
  int soften_mode = int(round(params1.y));
  float highlight_thr = max(params1.z, 0.0f);

  float4 center = texture_load(input_tx, texel);
  float3 fine_blur = texture_load(aux1_tx, texel).rgb;
  float3 wide_blur = texture_load(aux2_tx, texel).rgb;

  /* Luminance & structure edge detector in perceptual gamma space so skin/surface tones
   * melt smoothly while eyelashes, hair, and high-contrast silhouettes remain crisp. */
  float3 c_perc = pow(max(center.rgb, float3(0.0f)), float3(0.45f));
  float3 f_perc = pow(max(fine_blur, float3(0.0f)), float3(0.45f));
  float3 gx = pow(max(texture_load(input_tx, texel + int2(1, 0)).rgb, float3(0.0f)), float3(0.45f)) -
              pow(max(texture_load(input_tx, texel + int2(-1, 0)).rgb, float3(0.0f)), float3(0.45f));
  float3 gy = pow(max(texture_load(input_tx, texel + int2(0, 1)).rgb, float3(0.0f)), float3(0.45f)) -
              pow(max(texture_load(input_tx, texel + int2(0, -1)).rgb, float3(0.0f)), float3(0.45f));
  float grad = sqrt(dot(gx, gx) + dot(gy, gy));
  float diff_fine = length(c_perc - f_perc);
  float edge_energy = max(grad * 0.65f, diff_fine);
  float edge_thr = mix(1.2f, 0.08f, edge_preserve);
  float keep_sharp = smoothstep(edge_thr * 0.35f, edge_thr, edge_energy) * edge_preserve;

  /* Smooth silky surface base blending multi-scale Gaussian while protecting strong edges. */
  float3 silky_base = mix(mix(fine_blur, wide_blur, 0.25f * (1.0f - edge_preserve)),
                          center.rgb,
                          keep_sharp);

  float3 out_rgb = center.rgb;
  if (soften_mode == 0) {
    /* Tiffen Black Pro-Mist Optical Diffusion:
     * Combines silky micro-contrast softening, creamy multi-scale highlight halation,
     * and subtle shadow-black lift. */
    float3 base_soft = mix(center.rgb, silky_base, 0.65f);
    float3 multi_bloom = fine_blur * 0.38f + wide_blur * 0.62f;
    float3 hi_bloom = max(multi_bloom - float3(highlight_thr), float3(0.0f)) *
                      (highlight_spread * 0.95f);
    hi_bloom *= float3(1.04f, 0.99f, 0.94f);
    float3 lifted = base_soft + float3(shadow_lift) * (1.0f - clamp(base_soft, 0.0f, 1.0f));
    out_rgb = mix(center.rgb, lifted + hi_bloom, strength);
  }
  else if (soften_mode == 1) {
    /* Silky Edge-Preserving Surface & Skin Soften. */
    float3 multi_soft = mix(silky_base, wide_blur, (1.0f - edge_preserve) * 0.35f);
    float3 hi_sheen = max(wide_blur - float3(highlight_thr + 0.15f), float3(0.0f)) *
                      (highlight_spread * 0.25f);
    out_rgb = mix(center.rgb, multi_soft + hi_sheen, strength);
  }
  else {
    /* Orton Dream Glow (Photographic Slide Sandwich). */
    float3 bright_sharp = silky_base * 1.12f;
    float3 soft_lush = wide_blur * (1.0f + highlight_spread * 0.55f);
    float3 orton = 1.0f - (1.0f - clamp(bright_sharp, 0.0f, 1.0f)) *
                              (1.0f - clamp(soft_lush, 0.0f, 1.0f) * 0.70f);
    orton += max(soft_lush - float3(0.75f), float3(0.0f)) * 0.55f;
    out_rgb = mix(center.rgb, orton, strength);
  }

  return float4(max(out_rgb, float3(0.0f)), center.a);
}

/* 3. Gemini DLSS 5 Filter (Neural Detail + Relight + Contact Shadow + 3D-Guided Reconstruction) */
float4 eval_gemini_dlss_filter(int2 texel, int2 size)
{
  float strength = clamp(params0.x, 0.0f, 1.0f);
  float detail_hallucination = max(params0.y, 0.0f);
  float denoise_strength = clamp(params0.z, 0.0f, 1.0f);
  float anti_ghost = clamp(params0.w, 0.0f, 1.0f);
  bool has_albedo = params1.x > 0.5f;
  bool has_normal = params1.y > 0.5f;
  bool has_depth = params1.z > 0.5f;
  bool has_local_blur = params1.w > 0.5f;
  float relight_strength = max(params2.x, 0.0f);
  float clarity_sss = max(params2.y, 0.0f);

  float4 center = texture_load(input_tx, texel);
  float3 c_albedo = has_albedo ? texture_load(aux1_tx, texel).rgb : float3(1.0f);
  float3 c_normal = has_normal ? texture_load(aux2_tx, texel).rgb : float3(0.0f, 0.0f, 1.0f);
  float c_depth = has_depth ? texture_load(aux3_tx, texel).r : 0.0f;
  float3 local_blur = has_local_blur ? texture_load(aux4_tx, texel).rgb : center.rgb;

  float3 s_r = texture_load(input_tx, texel + int2(1, 0)).rgb;
  float3 s_l = texture_load(input_tx, texel + int2(-1, 0)).rgb;
  float3 s_u = texture_load(input_tx, texel + int2(0, 1)).rgb;
  float3 s_d = texture_load(input_tx, texel + int2(0, -1)).rgb;

  float3 gx = (s_r - s_l) * 0.5f;
  float3 gy = (s_u - s_d) * 0.5f;
  float jxx = dot(gx, gx);
  float jyy = dot(gy, gy);
  float jxy = dot(gx, gy);

  /* Stage 1: 3D-Guided edge-preserving denoising & firefly suppression. */
  float3 recon_sum = float3(0.0f);
  float w_sum = 0.0f;
  float3 m1 = float3(0.0f);
  float3 m2 = float3(0.0f);
  float sigma_col = mix(0.32f, 0.08f, 1.0f - denoise_strength * 0.65f);

  for (int jy = -2; jy <= 2; jy++) {
    for (int ix = -2; ix <= 2; ix++) {
      int2 p = texel + int2(ix, jy);
      float3 s_col = texture_load(input_tx, p).rgb;
      m1 += s_col;
      m2 += s_col * s_col;

      float dist2 = float(ix * ix + jy * jy);
      float w_spatial = exp(-dist2 / 3.8f);

      float3 d_col = s_col - center.rgb;
      float w_col = exp(-dot(d_col, d_col) / max(2.0f * sigma_col * sigma_col, 1e-5f));

      float w_aux = 1.0f;
      if (has_albedo) {
        float3 d_alb = texture_load(aux1_tx, p).rgb - c_albedo;
        w_aux *= exp(-dot(d_alb, d_alb) / 0.025f);
      }
      if (has_normal) {
        float3 d_nrm = texture_load(aux2_tx, p).rgb - c_normal;
        w_aux *= exp(-dot(d_nrm, d_nrm) / 0.04f);
      }
      if (has_depth) {
        float d_dep = (texture_load(aux3_tx, p).r - c_depth) / max(abs(c_depth) + 0.1f, 1e-3f);
        w_aux *= exp(-(d_dep * d_dep) / 0.005f);
      }

      float w = w_spatial * mix(1.0f, w_col * w_aux, denoise_strength);
      recon_sum += s_col * w;
      w_sum += w;
    }
  }

  float3 clean_rgb = recon_sum / max(w_sum, 1e-5f);
  clean_rgb = mix(center.rgb, clean_rgb, denoise_strength * 0.85f);

  float3 mean = m1 / 25.0f;
  float3 stddev = sqrt(max(m2 / 25.0f - mean * mean, float3(1e-6f)));
  float gamma_box = mix(3.5f, 1.35f, anti_ghost);
  clean_rgb = clamp(clean_rgb, mean - stddev * gamma_box, mean + stddev * gamma_box);

  /* Stage 2: Multi-scale Neural Micro-Detail & Local Texture Reconstruction. */
  float3 blur3 = (s_r + s_l + s_u + s_d) * 0.25f;
  float3 fine_detail = clean_rgb - blur3;
  float3 mid_detail = clean_rgb - local_blur;
  float coherence = clamp((abs(jxx - jyy) + 2.0f * abs(jxy)) / (jxx + jyy + 0.0015f), 0.25f, 1.0f);

  float3 detail_boost = fine_detail * (1.15f * detail_hallucination * (0.45f + 0.55f * coherence)) +
                        mid_detail * (0.42f * detail_hallucination);
  if (has_albedo) {
    float3 alb_lap = c_albedo * 4.0f -
                     (texture_load(aux1_tx, texel + int2(1, 0)).rgb +
                      texture_load(aux1_tx, texel + int2(-1, 0)).rgb +
                      texture_load(aux1_tx, texel + int2(0, 1)).rgb +
                      texture_load(aux1_tx, texel + int2(0, -1)).rgb);
    detail_boost += alb_lap * max(gemini_luma(clean_rgb), 0.08f) * (0.35f * detail_hallucination);
  }
  /* Soft-clip detail boost to prevent harsh halo ringing while staying clearly visible. */
  float detail_limit = mix(0.65f, 0.28f, anti_ghost);
  detail_boost = detail_limit * tanh(detail_boost / max(detail_limit, 1e-4f));

  /* Stage 3: Neural Relight & Micro Contact Shadow (inspired by DLSS 5 NR / Visual Enhancer). */
  float luma_c = max(gemini_luma(clean_rgb), 1e-4f);
  float luma_loc = max(gemini_luma(local_blur), 0.02f);
  float local_ratio = clamp(luma_c / luma_loc, 0.25f, 3.0f);

  /* Darken crevices (contact AO) and lift local convex highlights for 3D sculptural depth. */
  float contact_ao = mix(1.0f, pow(clamp(local_ratio, 0.35f, 1.0f), 0.55f), clamp(relight_strength * 0.65f, 0.0f, 0.95f));
  float spec_lift = 1.0f + clamp(local_ratio - 1.0f, 0.0f, 1.2f) * (0.28f * relight_strength);
  float relight_gain = contact_ao * spec_lift;

  if (has_normal) {
    float3 n_avg = (texture_load(aux2_tx, texel + int2(1, 0)).rgb +
                    texture_load(aux2_tx, texel + int2(-1, 0)).rgb +
                    texture_load(aux2_tx, texel + int2(0, 1)).rgb +
                    texture_load(aux2_tx, texel + int2(0, -1)).rgb) *
                   0.25f;
    float norm_curv = clamp(length(c_normal - n_avg) * 2.5f, 0.0f, 1.0f);
    relight_gain *= 1.0f + norm_curv * (0.18f * relight_strength) * (local_ratio >= 1.0f ? 1.0f : -0.7f);
  }

  float3 relit_rgb = max(clean_rgb * relight_gain + detail_boost, float3(0.0f));

  /* Stage 4: Material Subsurface Warmth & HDR-Safe Film Clarity. */
  float3 hdr_excess = max(relit_rgb - float3(1.0f), float3(0.0f));
  float3 base_ldr = clamp(relit_rgb, float3(0.0f), float3(1.0f));
  float3 perc = pow(base_ldr, float3(1.0f / 2.2f));

  /* Gentle S-curve micro-contrast in perceptual space. */
  float s_amt = clamp(clarity_sss * 0.28f, 0.0f, 0.45f);
  float3 s_curve = perc - s_amt * perc * (1.0f - perc) * (1.0f - 2.0f * perc);

  /* Warm midtone subsurface scattering response (skin / fabric / hair translucency). */
  float p_luma = gemini_luma(perc);
  float mid_mask = smoothstep(0.08f, 0.42f, p_luma) * (1.0f - smoothstep(0.65f, 0.95f, p_luma));
  float warmth = clamp((perc.r - perc.b) * 1.6f, 0.0f, 1.0f);
  float3 sss_tint = float3(1.06f, 1.015f, 0.965f);
  float3 graded_perc = mix(s_curve, s_curve * sss_tint, mid_mask * (0.25f + 0.55f * warmth) * clamp(clarity_sss * 0.55f, 0.0f, 0.85f));

  /* Subtle local vibrancy recovery. */
  float g_luma = gemini_luma(graded_perc);
  graded_perc = mix(float3(g_luma), graded_perc, 1.0f + clamp(clarity_sss * 0.14f, 0.0f, 0.28f));

  float3 dlss_out = pow(clamp(graded_perc, float3(0.0f), float3(1.0f)), float3(2.2f)) + hdr_excess * (1.0f + 0.08f * relight_strength);
  float3 final_rgb = mix(center.rgb, max(dlss_out, float3(0.0f)), strength);
  return float4(final_rgb, center.a);
}

float4 gemini_sample_linear(sampler2D tx, float2 uv, int2 size);

/* 4. Gemini Glow - Step A: Soft-Knee Highlight Extraction (mode 40) */
float4 eval_gemini_glow_extract(int2 texel)
{
  float threshold = max(params0.x, 0.0f);
  float knee = max(params0.y * threshold + 1e-4f, 1e-4f);
  float4 col = texture_load(input_tx, texel);
  float br = max(max(col.r, col.g), col.b);
  float soft = clamp(br - threshold + knee, 0.0f, 2.0f * knee);
  soft = (soft * soft) / (4.0f * knee + 1e-5f);
  float contrib = max(soft, br - threshold) / max(br, 1e-4f);
  return float4(max(col.rgb * contrib, float3(0.0f)), col.a);
}

/* 4. Gemini Glow - Step A2: Anti-Aliased Quarter-Res Highlight Downsample (mode 42) */
float4 eval_gemini_glow_extract_quarter(int2 texel)
{
  float threshold = max(params0.x, 0.0f);
  float knee = max(params0.y * threshold + 1e-4f, 1e-4f);
  int2 in_size = texture_size(input_tx);
  int2 out_size = imageSize(output_img);
  float2 uv = (float2(texel) + 0.5f) / float2(out_size);
  float2 step_uv = 1.0f / float2(in_size);

  float3 c0 = gemini_sample_linear(input_tx, uv + float2(-step_uv.x, -step_uv.y), in_size).rgb;
  float3 c1 = gemini_sample_linear(input_tx, uv + float2(step_uv.x, -step_uv.y), in_size).rgb;
  float3 c2 = gemini_sample_linear(input_tx, uv + float2(-step_uv.x, step_uv.y), in_size).rgb;
  float3 c3 = gemini_sample_linear(input_tx, uv + float2(step_uv.x, step_uv.y), in_size).rgb;
  float3 rgb = (c0 + c1 + c2 + c3) * 0.25f;

  float br = max(max(rgb.r, rgb.g), rgb.b);
  float soft = clamp(br - threshold + knee, 0.0f, 2.0f * knee);
  soft = (soft * soft) / (4.0f * knee + 1e-5f);
  float contrib = max(soft, br - threshold) / max(br, 1e-4f);
  return float4(max(rgb * contrib, float3(0.0f)), 1.0f);
}

/* 4. Gemini Glow - Step A3: Fast GPU Directional Starburst & Anamorphic Streak (mode 43) */
float4 eval_gemini_glow_starburst(int2 texel)
{
  int star_shape = int(round(params0.x));
  float angle_deg = params0.y;
  float anamorphic_ratio = max(params0.z, 1.0f);
  float radius = clamp(params0.w, 1.0f, 200.0f);

  int2 qsize = texture_size(input_tx);
  float2 fqsize = float2(qsize);
  float2 uv = (float2(texel) + 0.5f) / fqsize;
  float angle_rad = angle_deg * (3.14159265f / 180.0f);

  int pairs = 3;
  if (star_shape == 0) {
    pairs = 1;
  }
  else if (star_shape == 1) {
    pairs = 2;
  }
  else if (star_shape == 3) {
    pairs = 4;
  }

  float3 accum = texture_load(input_tx, texel).rgb * 0.25f;
  float weight_sum = 0.25f;
  float base_step = max(radius, 8.0f) * 0.25f / 12.0f;

  for (int b = 0; b < pairs; b++) {
    float theta = angle_rad + float(b) * (3.14159265f / float(pairs));
    if (star_shape == 0) {
      theta = 0.0f;
    }
    else if (star_shape == 4 && b == 0) {
      theta = angle_rad + 1.57079633f;
    }
    float2 dir = float2(cos(theta), sin(theta)) / fqsize;
    float stretch = (star_shape == 0) ? anamorphic_ratio : 1.0f;
    float decay = (star_shape == 0) ? (0.14f / max(anamorphic_ratio * 0.35f, 1.0f)) : 0.24f;

    for (int k = 1; k <= 12; k++) {
      float fk = float(k);
      float2 off = dir * (fk * base_step * stretch);
      float w = exp(-fk * decay);
      float3 chroma = float3(1.0f + 0.14f * sin(fk * 0.7f), 1.0f, 1.0f + 0.14f * cos(fk * 0.7f));
      float3 s_pos = gemini_sample_linear(input_tx, uv + off, qsize).rgb;
      float3 s_neg = gemini_sample_linear(input_tx, uv - off, qsize).rgb;
      accum += (s_pos + s_neg) * chroma * w;
      weight_sum += 2.0f * w;
    }
  }

  if (star_shape == 4) {
    float2 dir_h = float2(1.0f / fqsize.x, 0.0f);
    for (int k = 1; k <= 8; k++) {
      float fk = float(k);
      float2 off = dir_h * (fk * base_step * 1.15f);
      float w = 0.55f * exp(-fk * 0.28f);
      float3 s_pos = gemini_sample_linear(input_tx, uv + off, qsize).rgb;
      float3 s_neg = gemini_sample_linear(input_tx, uv - off, qsize).rgb;
      accum += (s_pos + s_neg) * w;
      weight_sum += 2.0f * w;
    }
  }

  return float4(accum / max(weight_sum, 1e-4f), 1.0f);
}

/* 4. Gemini Glow - Step B: Multi-Layer Physical Combine with Dispersion & Lens Dirt (mode 41) */
float4 eval_gemini_glow_combine(int2 texel, int2 size)
{
  float intensity = max(params0.x, 0.0f);
  float star_strength = max(params0.y, 0.0f);
  float halation_strength = max(params0.z, 0.0f);
  int output_selector = int(round(params0.w)); /* 0 = Image, 1 = GlowLayer */
  float3 tint = params1.xyz;

  float dispersion = clamp(params2.x, 0.0f, 2.0f);
  float dirt_strength = max(params2.y, 0.0f);
  float dirt_scale = max(params2.z, 0.1f);
  int dirt_type = int(round(params2.w));
  bool has_dirt_tex = params3.x > 0.5f;

  float2 fsize = float2(size);
  float2 uv = (float2(texel) + 0.5f) / fsize;
  float2 radial = uv - 0.5f;

  int2 aux1_size = texture_size(aux1_tx);
  int2 aux2_size = texture_size(aux2_tx);
  int2 aux3_size = texture_size(aux3_tx);

  float4 base_col = texture_load(input_tx, texel);
  float3 wide_bloom = gemini_sample_linear(aux1_tx, uv, aux1_size).rgb;
  float3 halation_blur = gemini_sample_linear(aux2_tx, uv, aux2_size).rgb;
  float3 starburst_col = gemini_sample_linear(aux3_tx, uv, aux3_size).rgb;

  /* Chromatic / Spectral Dispersion on Bloom & Starburst. */
  if (dispersion > 1e-4f) {
    float disp_shift = dispersion * 0.032f;
    float2 uv_r = clamp(uv + radial * disp_shift, float2(0.001f), float2(0.999f));
    float2 uv_b = clamp(uv - radial * (disp_shift * 1.15f), float2(0.001f), float2(0.999f));
    float3 bloom_r = gemini_sample_linear(aux1_tx, uv_r, aux1_size).rgb;
    float3 bloom_b = gemini_sample_linear(aux1_tx, uv_b, aux1_size).rgb;
    wide_bloom = float3(bloom_r.r, wide_bloom.g, bloom_b.b);

    if (star_strength > 1e-4f) {
      float3 star_r = gemini_sample_linear(aux3_tx, uv_r, aux3_size).rgb;
      float3 star_b = gemini_sample_linear(aux3_tx, uv_b, aux3_size).rgb;
      starburst_col = float3(star_r.r, starburst_col.g, star_b.b);
    }
  }

  /* Optical Lens Dirt driven by bloom energy. */
  float3 dirt_rgb = float3(0.0f);
  if (dirt_strength > 1e-4f) {
    float3 dirt_tex = gemini_procedural_lens_dirt(uv, dirt_scale, dirt_type);
    if (has_dirt_tex) {
      float3 ext_dirt = gemini_sample_bicubic(aux4_tx, uv, texture_size(aux4_tx)).rgb;
      dirt_tex = (dirt_type == 4) ? ext_dirt : mix(dirt_tex, ext_dirt, 0.75f);
    }
    dirt_rgb = wide_bloom * dirt_tex * (dirt_strength * 1.35f);
  }

  float3 halation_rgb = halation_blur * float3(1.0f, 0.22f, 0.05f) * (halation_strength * 1.15f);
  float3 bloom_rgb = wide_bloom * tint * intensity;
  float3 star_rgb = starburst_col * mix(tint, float3(1.0f), 0.35f) * star_strength;

  float3 total_glow = max(bloom_rgb + halation_rgb + star_rgb + dirt_rgb, float3(0.0f));
  if (output_selector == 1) {
    return float4(total_glow, 1.0f);
  }
  return float4(base_col.rgb + total_glow, base_col.a);
}

/* 5. Gemini Spectral Dispersion (Cauchy Optical Equation + CIE 1931 12-Band Integration) */
float3 gemini_spectrum_weight(float t)
{
  float r = smoothstep(0.35f, 0.72f, t) + 0.28f * exp(-((t - 0.08f) * (t - 0.08f)) / 0.012f);
  float g = exp(-((t - 0.45f) * (t - 0.45f)) / 0.045f);
  float b = exp(-((t - 0.16f) * (t - 0.16f)) / 0.032f);
  return float3(r, g, b);
}

float4 eval_gemini_spectral_dispersion(int2 texel, int2 size)
{
  float dispersion = params0.x;
  float angle_rad = params0.y;
  float radial_mix = clamp(params0.z, 0.0f, 1.0f);
  float spec_gamma = max(params0.w, 0.2f);
  bool has_disp_map = params1.x > 0.5f;
  float cauchy_scale = max(params1.y, 0.1f);
  float anamorphic_horiz = clamp(params1.z, 0.0f, 1.0f);

  float2 fsize = float2(size);
  float2 uv = (float2(texel) + 0.5f) / fsize;
  float2 centered = uv - 0.5f;

  float2 radial_dir = mix(centered, float2(centered.x * 1.6f, centered.y * 0.25f), anamorphic_horiz);
  float2 prism_dir = float2(cos(angle_rad), sin(angle_rad)) * 0.35f;
  float2 disp_vec = mix(prism_dir, radial_dir, radial_mix);

  if (has_disp_map) {
    float3 dmap = texture_load(aux1_tx, texel).rgb;
    disp_vec += (dmap.xy - 0.5f) * 0.8f;
  }

  float3 accum_rgb = float3(0.0f);
  float3 weight_sum = float3(0.0f);
  float alpha_sum = 0.0f;

  const int NUM_BANDS = 12;
  for (int i = 0; i < NUM_BANDS; i++) {
    float t = (float(i) + 0.5f) / float(NUM_BANDS);
    float lambda_um = mix(0.38f, 0.72f, t);
    float cauchy_delta = (1.0f / (lambda_um * lambda_um) - 1.0f / (0.55f * 0.55f)) * 0.018f * cauchy_scale;
    float2 sample_uv = clamp(uv + disp_vec * (dispersion * cauchy_delta), float2(0.001f), float2(0.999f));

    float4 s_col = gemini_sample_bicubic(input_tx, sample_uv, size);
    float3 w_spec = pow(max(gemini_spectrum_weight(t), float3(1e-4f)), float3(spec_gamma));

    accum_rgb += s_col.rgb * w_spec;
    weight_sum += w_spec;
    alpha_sum += s_col.a;
  }

  float3 final_rgb = accum_rgb / max(weight_sum, float3(1e-5f));
  return float4(max(final_rgb, float3(0.0f)), alpha_sum / float(NUM_BANDS));
}

/* 6. Gemini Camera Chromatic Aberration (Red/Blue, Red/Green, Yellow/Blue, Magenta/Green + Axial Fringe) */
float4 eval_gemini_chromatic_aberration(int2 texel, int2 size)
{
  float lateral_ca = params0.x;
  float axial_ca = max(params0.y, 0.0f);
  float axial_thr = max(params0.z, 0.0f);
  float edge_falloff = max(params0.w, 0.5f);

  float shift_r = params1.x;
  float shift_g = params1.y;
  float shift_b = params1.z;
  float anamorphic_mix = clamp(params1.w, 0.0f, 1.0f);
  float3 fringe_tint = params2.xyz;

  float2 fsize = float2(size);
  float2 uv = (float2(texel) + 0.5f) / fsize;
  float2 centered = uv - 0.5f;
  float r = length(centered) * 1.41421356f;
  float falloff = pow(max(r, 1e-4f), edge_falloff);

  float lat_scale = 0.035f * lateral_ca * falloff;
  float2 dir = mix(centered, float2(centered.x * 1.55f, centered.y * 0.22f), anamorphic_mix);

  float2 uv_r = clamp(uv + dir * (lat_scale * shift_r), float2(0.0f), float2(1.0f));
  float2 uv_g = clamp(uv + dir * (lat_scale * shift_g), float2(0.0f), float2(1.0f));
  float2 uv_b = clamp(uv + dir * (lat_scale * shift_b), float2(0.0f), float2(1.0f));

  float4 col_r = (abs(shift_r) > 1e-4f) ? gemini_sample_bicubic(input_tx, uv_r, size) :
                                           texture_load(input_tx, texel);
  float4 col_g = (abs(shift_g) > 1e-4f) ? gemini_sample_bicubic(input_tx, uv_g, size) :
                                           texture_load(input_tx, texel);
  float4 col_b = (abs(shift_b) > 1e-4f) ? gemini_sample_bicubic(input_tx, uv_b, size) :
                                           texture_load(input_tx, texel);

  float3 out_rgb = float3(col_r.r, col_g.g, col_b.b);

  if (axial_ca > 1e-4f) {
    float3 defocus_hi = texture_load(aux1_tx, texel).rgb;
    float3 edge_diff = max(defocus_hi - out_rgb, float3(0.0f));
    float hi_mask = smoothstep(axial_thr * 0.4f, axial_thr + 0.2f, gemini_luma(defocus_hi));
    out_rgb += edge_diff * fringe_tint * (axial_ca * 1.4f * hi_mask);
  }

  return float4(max(out_rgb, float3(0.0f)), col_g.a);
}

/* 7. Gemini DaVinci Resolve Color Grade */
float4 eval_gemini_color_grade(int2 texel)
{
  float exposure = params0.y;
  float temp = params0.z * 0.0035f;
  float tint = params0.w * 0.0035f;

  float contrast = max(params1.x, 0.0f);
  float pivot = clamp(params1.y, 0.05f, 0.95f);
  float shadow_max = clamp(params1.z, 0.05f, 0.85f);
  float highlight_min = clamp(params1.w, 0.15f, 0.95f);

  float3 lift = (params2.xyz - 0.5f) * 0.8f;
  float midtone_detail = params2.w;

  float3 gamma_wh = max(float3(1.0f) + (params3.xyz - 0.5f) * 1.4f, float3(0.1f));
  float color_boost = params3.w;

  float3 gain = max(params4.xyz * 2.0f, float3(0.0f));
  float saturation = max(params4.w, 0.0f);

  float3 offset = (params5.xyz - 0.5f) * 0.5f;

  float4 center = texture_load(input_tx, texel);
  float3 rgb = center.rgb;

  rgb *= exp2(exposure);
  rgb *= float3(1.0f + temp, 1.0f - tint * 0.5f, 1.0f - temp);
  rgb = max(rgb, float3(0.0f));

  if (abs(midtone_detail) > 1e-4f) {
    float3 n = texture_load(input_tx, texel + int2(0, 2)).rgb * exp2(exposure);
    float3 s = texture_load(input_tx, texel + int2(0, -2)).rgb * exp2(exposure);
    float3 e = texture_load(input_tx, texel + int2(2, 0)).rgb * exp2(exposure);
    float3 w = texture_load(input_tx, texel + int2(-2, 0)).rgb * exp2(exposure);
    float3 detail = rgb - (n + s + e + w) * 0.25f;
    float luma = gemini_luma(rgb);
    float mid_mask = 4.0f * clamp(luma, 0.0f, 1.0f) * (1.0f - clamp(luma, 0.0f, 1.0f));
    rgb = max(rgb + detail * (midtone_detail * 1.4f * mid_mask), float3(0.0f));
  }

  rgb = rgb * gain + lift * (1.0f - clamp(rgb, 0.0f, 1.0f)) + offset;
  rgb = pow(max(rgb, float3(0.0f)), 1.0f / gamma_wh);

  if (abs(contrast - 1.0f) > 1e-4f) {
    rgb = pivot * pow(max(rgb / pivot, float3(1e-5f)), float3(contrast));
  }

  float cur_luma = gemini_luma(rgb);
  float max_c = max(max(rgb.r, rgb.g), rgb.b);
  float min_c = min(min(rgb.r, rgb.g), rgb.b);
  float cur_sat = (max_c - min_c) / max(max_c, 1e-4f);
  float skin_prox = clamp((rgb.r - rgb.g) * 2.5f, 0.0f, 1.0f) *
                    clamp((rgb.g - rgb.b) * 2.5f, 0.0f, 1.0f);
  float boost_factor = 1.0f + color_boost * (1.0f - cur_sat) * (1.0f - 0.55f * skin_prox);
  float total_sat = max(0.0f, saturation * boost_factor);
  rgb = mix(float3(cur_luma), rgb, total_sat);

  return float4(max(rgb, float3(0.0f)), center.a);
}

/* 8. Gemini Lens Dirt */
float4 eval_gemini_lens_dirt(int2 texel, int2 size, bool mask_only)
{
  float intensity = max(params0.x, 0.0f);
  float threshold = max(params0.y, 0.0f);
  float dirt_scale = max(params0.z, 0.1f);
  float edge_bias = clamp(params0.w, 0.0f, 1.0f);
  float3 tint = params1.xyz;
  bool has_custom_tex = params1.w > 0.5f;
  int dirt_type = int(round(params2.x));

  float2 fsize = float2(size);
  float2 uv = (float2(texel) + 0.5f) / fsize;
  float r = length(uv - 0.5f) * 1.41421356f;
  float edge_weight = mix(1.0f, smoothstep(0.1f, 0.95f, r), edge_bias);

  float3 dirt_tex = gemini_procedural_lens_dirt(uv, dirt_scale, dirt_type);
  if (has_custom_tex) {
    float3 ext_dirt = gemini_sample_bicubic(aux2_tx, uv, texture_size(aux2_tx)).rgb;
    dirt_tex = (dirt_type == 4) ? ext_dirt : mix(dirt_tex, ext_dirt, 0.7f);
  }
  dirt_tex *= tint * edge_weight;

  if (mask_only) {
    return float4(clamp(dirt_tex, float3(0.0f), float3(1.0f)), 1.0f);
  }

  float4 base_col = texture_load(input_tx, texel);
  float3 blurred_light = texture_load(aux1_tx, texel).rgb;
  float3 active_light = max(blurred_light - float3(threshold * 0.5f), float3(0.0f));
  float3 dirt_bloom = active_light * dirt_tex * (intensity * 1.5f);

  return float4(base_col.rgb + dirt_bloom, base_col.a);
}

/* 9. Gemini Camera Vignette */
float4 eval_gemini_vignette(int2 texel, int2 size, bool mask_only)
{
  float amount = max(params0.x, 0.0f);
  float focal_mm = max(params0.y, 8.0f);
  float cat_eye = clamp(params0.z, 0.0f, 1.0f);
  float anamorphic = max(params0.w, 0.25f);
  float roundness = max(params1.x, 0.2f);
  float shadow_sat = params1.y;

  float2 fsize = float2(size);
  float aspect = fsize.x / max(fsize.y, 1.0f);
  float2 uv = (float2(texel) + 0.5f) / fsize - 0.5f;
  float2 p = float2(uv.x * aspect / anamorphic, uv.y);

  float r = pow(pow(abs(p.x), 2.0f * roundness) + pow(abs(p.y), 2.0f * roundness),
                0.5f / roundness);

  float r_mm = r * 24.0f;
  float cos_theta = 1.0f / sqrt(1.0f + (r_mm / focal_mm) * (r_mm / focal_mm));
  float cos4_falloff = (cos_theta * cos_theta) * (cos_theta * cos_theta);

  float cat_clip = 1.0f - cat_eye * smoothstep(0.35f, 1.05f, r) * 0.65f;
  float vig_mask = clamp(mix(1.0f, cos4_falloff * cat_clip, amount), 0.0f, 1.0f);

  if (mask_only) {
    return float4(float3(vig_mask), 1.0f);
  }

  float4 col = texture_load(input_tx, texel);
  float3 dark_rgb = col.rgb * vig_mask;

  float luma = gemini_luma(dark_rgb);
  float sat_boost = 1.0f + shadow_sat * (1.0f - vig_mask);
  dark_rgb = mix(float3(luma), dark_rgb, max(sat_boost, 0.0f));

  return float4(max(dark_rgb, float3(0.0f)), col.a);
}

/* 10. Gemini Camera Lens Distortion */
float4 eval_gemini_lens_distortion(int2 texel, int2 size, bool uv_only)
{
  float strength = params0.x;
  float k1 = params0.y * strength;
  float k2 = params0.z * strength;
  float k3 = params0.w * strength;
  float p1 = params1.x * strength;
  float p2 = params1.y * strength;
  float squeeze = max(params1.z, 0.25f);
  float fit_scale = params1.w;

  float2 fsize = float2(size);
  float aspect = fsize.x / max(fsize.y, 1.0f);
  float2 norm_uv = (float2(texel) + 0.5f) / fsize;
  float2 p = (norm_uv - 0.5f) * 2.0f * fit_scale;

  float x = p.x * aspect / squeeze;
  float y = p.y;
  float r2 = x * x + y * y;
  float r4 = r2 * r2;
  float r6 = r4 * r2;

  float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
  float xd = x * radial + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
  float yd = y * radial + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;

  float2 sample_uv = float2((xd * squeeze / aspect) * 0.5f + 0.5f, yd * 0.5f + 0.5f);

  if (uv_only) {
    return float4(sample_uv.x, sample_uv.y, 0.0f, 1.0f);
  }

  if (sample_uv.x < 0.0f || sample_uv.x > 1.0f || sample_uv.y < 0.0f || sample_uv.y > 1.0f) {
    return float4(0.0f);
  }

  return gemini_sample_bicubic(input_tx, sample_uv, size);
}

float4 gemini_sample_linear(sampler2D tx, float2 uv, int2 size)
{
  if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) {
    return float4(0.0f);
  }
  float2 f = uv * float2(size) - 0.5f;
  int2 i = int2(floor(f));
  float2 t = fract(f);
  int2 max_i = size - int2(1);
  float4 c00 = texture_load(tx, clamp(i, int2(0), max_i));
  float4 c10 = texture_load(tx, clamp(i + int2(1, 0), int2(0), max_i));
  float4 c01 = texture_load(tx, clamp(i + int2(0, 1), int2(0), max_i));
  float4 c11 = texture_load(tx, clamp(i + int2(1, 1), int2(0), max_i));
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

/* ============================================================================
 * 11. Gemini Film Halation & Grain (gemini_mode == 11 / 110)
 * ============================================================================ */
float4 eval_gemini_film_halation(int2 texel, int2 size, bool halation_only)
{
  float4 base_col = texture_load(input_tx, texel);
  float3 hal_blur = texture_load(aux1_tx, texel).rgb;

  float hal_strength = params0.x;
  float film_contrast = params0.y;
  float shoulder = params0.z;
  float shadow_lift = params0.w;

  float grain_amount = params1.x;
  float grain_size = max(1.0f, params1.y);
  float grain_seed = params1.z;

  float3 hal_tint = params2.rgb;

  /* Physical emulsion back-scatter: red layer receives dominant scattered light,
   * green receives minor bleed, blue receives minimal bleed. */
  float hal_luma = dot(hal_blur, float3(0.2126f, 0.7152f, 0.0722f));
  float3 hal_scatter = hal_blur * float3(1.0f, 0.22f, 0.04f) +
                       float3(hal_luma * 0.65f, hal_luma * 0.14f, hal_luma * 0.015f);
  hal_scatter *= hal_tint * hal_strength;

  if (halation_only) {
    return float4(max(hal_scatter, float3(0.0f)), 1.0f);
  }

  float3 rgb = max(base_col.rgb, float3(0.0f));

  /* Soft-screen halation addition to prevent harsh clipping. */
  rgb = rgb + hal_scatter * (1.0f - min(rgb, float3(0.85f)) * 0.35f);

  /* Film Toe (shadow lift) & Shoulder (highlight roll-off) + Midtone Contrast. */
  if (abs(shadow_lift) > 1e-4f) {
    rgb = max(rgb + shadow_lift * exp(-rgb * 5.5f), float3(0.0f));
  }
  if (shoulder > 1e-4f) {
    float3 over = max(rgb - float3(0.55f), float3(0.0f));
    rgb = min(rgb, float3(0.55f)) + over / (1.0f + shoulder * over * 1.4f);
  }
  if (abs(film_contrast - 1.0f) > 1e-4f) {
    rgb = 0.18f * pow(max(rgb / 0.18f, float3(1e-4f)), float3(film_contrast));
  }

  /* Luminance-adaptive RGB silver-halide grain. */
  if (grain_amount > 1e-4f) {
    float2 g_coord = floor(float2(texel) / grain_size) + float2(grain_seed * 13.37f, grain_seed * 7.91f);
    float n_r = gemini_hash12(g_coord + float2(17.1f, 3.7f)) - 0.5f;
    float n_g = gemini_hash12(g_coord + float2(43.3f, 29.1f)) - 0.5f;
    float n_b = gemini_hash12(g_coord + float2(71.9f, 53.3f)) - 0.5f;
    /* Correlate slightly with luma noise for organic film dye clouds. */
    float n_l = gemini_hash12(g_coord * 0.75f + float2(5.2f, 11.4f)) - 0.5f;
    float3 grain = mix(float3(n_l), float3(n_r, n_g, n_b), 0.65f);

    float luma = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    float env = (1.0f - smoothstep(0.25f, 1.15f, luma) * 0.65f) * (0.35f + 0.65f * smoothstep(0.0f, 0.12f, luma));
    rgb = max(rgb + grain * (grain_amount * 0.16f * env), float3(0.0f));
  }

  return float4(rgb, base_col.a);
}

/* ============================================================================
 * 12. Gemini Optical Lens Flare & Ghosts (gemini_mode == 12 / 120)
 * ============================================================================ */
float4 eval_gemini_lens_flare(int2 texel, int2 size, bool flare_only)
{
  float4 base_col = texture_load(input_tx, texel);
  float2 uv = (float2(texel) + 0.5f) / float2(size);
  float2 center = float2(0.5f, 0.5f);
  float2 delta = uv - center;

  float intensity = params0.x;
  float ghost_strength = params0.y;
  float ghost_spread = params0.z;
  float chroma_shift = params0.w;

  float halo_strength = params1.x;
  float streak_strength = params1.y;
  float3 tint = params2.rgb;

  float3 flare_sum = float3(0.0f);

  /* Multi-element optical axis-mirrored lens ghosts with coating chromatic shift. */
  if (ghost_strength > 1e-4f) {
    float scales[6];
    scales[0] = -0.45f * ghost_spread;
    scales[1] = -0.88f * ghost_spread;
    scales[2] = -1.42f * ghost_spread;
    scales[3] = 0.62f * ghost_spread;
    scales[4] = -2.05f * ghost_spread;
    scales[5] = 1.38f * ghost_spread;

    float3 tints[6];
    tints[0] = float3(0.55f, 0.78f, 1.25f);
    tints[1] = float3(1.15f, 0.85f, 0.55f);
    tints[2] = float3(0.70f, 0.55f, 1.30f);
    tints[3] = float3(0.65f, 1.10f, 0.90f);
    tints[4] = float3(1.20f, 0.70f, 0.85f);
    tints[5] = float3(0.80f, 0.95f, 1.20f);

    float weights[6];
    weights[0] = 0.28f;
    weights[1] = 0.24f;
    weights[2] = 0.18f;
    weights[3] = 0.16f;
    weights[4] = 0.14f;
    weights[5] = 0.12f;

    for (int i = 0; i < 6; i++) {
      float2 g_uv = center + delta * scales[i];
      float vig = smoothstep(0.85f, 0.15f, length(g_uv - center));
      if (vig > 1e-4f) {
        float2 ca_vec = normalize(delta + float2(1e-5f)) * (chroma_shift * 0.012f * abs(scales[i]));
        float r = gemini_sample_linear(aux1_tx, g_uv + ca_vec, size).r;
        float g = gemini_sample_linear(aux1_tx, g_uv, size).g;
        float b = gemini_sample_linear(aux1_tx, g_uv - ca_vec, size).b;
        flare_sum += float3(r, g, b) * tints[i] * (weights[i] * vig * ghost_strength);
      }
    }
  }

  /* Outer diffraction halo ring. */
  if (halo_strength > 1e-4f) {
    float2 h_uv = center - delta * 1.15f;
    float r_dist = length(delta);
    float ring = exp(-pow((r_dist - 0.34f) * 6.5f, 2.0f));
    float2 ca_h = normalize(delta + float2(1e-5f)) * (chroma_shift * 0.018f);
    float hr = gemini_sample_linear(aux2_tx, h_uv + ca_h, size).r;
    float hg = gemini_sample_linear(aux2_tx, h_uv, size).g;
    float hb = gemini_sample_linear(aux2_tx, h_uv - ca_h, size).b;
    flare_sum += float3(hr, hg, hb) * (ring * 0.45f * halo_strength);
  }

  /* Anamorphic horizontal coating streak. */
  if (streak_strength > 1e-4f) {
    float3 st = float3(0.0f);
    for (int s = -4; s <= 4; s++) {
      float off = float(s) * 0.032f;
      float w = exp(-abs(float(s)) * 0.38f);
      st += gemini_sample_linear(aux1_tx, float2(uv.x + off, uv.y), size).rgb * w;
    }
    flare_sum += st * (0.14f * streak_strength);
  }

  flare_sum *= tint * intensity;

  if (flare_only) {
    return float4(max(flare_sum, float3(0.0f)), 1.0f);
  }
  return float4(base_col.rgb + flare_sum, base_col.a);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (texel.x >= out_size.x || texel.y >= out_size.y) {
    return;
  }
  int2 size = texture_size(input_tx);

  float4 out_col = float4(0.0f);
  if (gemini_mode == 1) {
    out_col = eval_gemini_sharpen(texel, size);
  }
  else if (gemini_mode == 2) {
    out_col = eval_gemini_soften(texel, size);
  }
  else if (gemini_mode == 3) {
    out_col = eval_gemini_dlss_filter(texel, size);
  }
  else if (gemini_mode == 40) {
    out_col = eval_gemini_glow_extract(texel);
  }
  else if (gemini_mode == 41) {
    out_col = eval_gemini_glow_combine(texel, size);
  }
  else if (gemini_mode == 42) {
    out_col = eval_gemini_glow_extract_quarter(texel);
  }
  else if (gemini_mode == 43) {
    out_col = eval_gemini_glow_starburst(texel);
  }
  else if (gemini_mode == 5) {
    out_col = eval_gemini_spectral_dispersion(texel, size);
  }
  else if (gemini_mode == 6) {
    out_col = eval_gemini_chromatic_aberration(texel, size);
  }
  else if (gemini_mode == 7) {
    out_col = eval_gemini_color_grade(texel);
  }
  else if (gemini_mode == 8) {
    out_col = eval_gemini_lens_dirt(texel, size, false);
  }
  else if (gemini_mode == 80) {
    out_col = eval_gemini_lens_dirt(texel, size, true);
  }
  else if (gemini_mode == 9) {
    out_col = eval_gemini_vignette(texel, size, false);
  }
  else if (gemini_mode == 90) {
    out_col = eval_gemini_vignette(texel, size, true);
  }
  else if (gemini_mode == 10) {
    out_col = eval_gemini_lens_distortion(texel, size, false);
  }
  else if (gemini_mode == 100) {
    out_col = eval_gemini_lens_distortion(texel, size, true);
  }
  else if (gemini_mode == 11) {
    out_col = eval_gemini_film_halation(texel, size, false);
  }
  else if (gemini_mode == 110) {
    out_col = eval_gemini_film_halation(texel, size, true);
  }
  else if (gemini_mode == 12) {
    out_col = eval_gemini_lens_flare(texel, size, false);
  }
  else if (gemini_mode == 120) {
    out_col = eval_gemini_lens_flare(texel, size, true);
  }
  else {
    out_col = texture_load(input_tx, texel);
  }

  imageStore(output_img, texel, out_col);
}
