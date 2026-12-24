/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"

/* Flag bitmasks matching DNA_node_types.h (NodeShaderGLSLNPRFlag). */
#define NPR_SPEC_MASK 3
#define NPR_FLAG_MULTI_LIGHT_FLATTEN (1 << 2)
#define NPR_FLAG_RECEIVE_SHADOWS (1 << 3)
#define NPR_FLAG_USE_FACE_SDF (1 << 4)
#define NPR_FLAG_WET_CLOTH_MODE (1 << 5)
#define NPR_FLAG_SDF_INVERT_X (1 << 6)

struct GLSLNPRPrep {
  float3 N;
  float3 T;
  float3 B;
  float2 base_uv;
  float2 lookup_uv;
  float2 parallax_uv;
  float3 V;
  float3 view_N;
  float3 key_L;
  float3 key_color;
  float key_shadow;
  float has_key;
  float3 multi_diff;
  float3 multi_spec;
  float3 ambient_gi;
  float3 env_refl;
  float raw_ndotl;
  float raw_sdf_angle;
  float iris_mask;
};

void glsl_npr_tangent_frame(float3 P, float3 N, float2 uv, float3 &out_T, float3 &out_B)
{
  float3 fallback_ref = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 fallback_T = safe_normalize(cross(fallback_ref, N));
  float3 fallback_B = safe_normalize(cross(N, fallback_T));

  float3 dp1 = gpu_dfdx(P);
  float3 dp2 = gpu_dfdy(P);
  float2 duv1 = gpu_dfdx(uv);
  float2 duv2 = gpu_dfdy(uv);

  float det = duv1.x * duv2.y - duv2.x * duv1.y;
  if (abs(det) > 1e-8f) {
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T_raw = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B_raw = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = max(dot(T_raw, T_raw), dot(B_raw, B_raw));
    if (invmax > 1e-10f) {
      float scale = inversesqrt(invmax);
      out_T = safe_normalize(T_raw * scale);
      out_B = safe_normalize(B_raw * scale);
      /* Re-orthogonalize against shading normal N. */
      out_T = safe_normalize(out_T - N * dot(out_T, N));
      out_B = safe_normalize(cross(N, out_T)) * ((dot(cross(N, out_T), out_B) < 0.0f) ? -1.0f : 1.0f);
      return;
    }
  }

  out_T = fallback_T;
  out_B = fallback_B;
}

float glsl_npr_sigmoid_sharp(float x, float center, float sharp)
{
  return 1.0f / (1.0f + exp(-clamp(sharp * (x - center), -30.0f, 30.0f)));
}

float3 glsl_npr_desaturate(float3 col, float amount)
{
  float luma = dot(col, float3(0.2127f, 0.7152f, 0.0722f));
  return mix(col, float3(luma), saturate(amount));
}

float glsl_npr_rim_endfield(float3 N, float3 V, float3 L, float rim_width, float rim_strength)
{
  float NdotV = saturate(dot(N, V));
  float fresnel_atten = pow(max(1.0f - NdotV, 1e-5f), mix(3.4f, 1.3f, saturate(rim_width)));
  float dir_atten = mix(0.12f, 1.0f, saturate(dot(N, L)));
  float vert_atten = saturate(N.z * 0.5f + 0.5f);
  return fresnel_atten * dir_atten * vert_atten * max(rim_strength, 0.0f);
}

float glsl_npr_spec_eval(float3 N,
                         float3 V,
                         float3 L,
                         float3 T,
                         float3 B,
                         float roughness,
                         float anisotropy,
                         int spec_style)
{
  float3 H = safe_normalize(L + V);
  float NdotL = saturate(dot(N, L));
  float NdotV = max(saturate(dot(N, V)), 1e-4f);
  float NdotH = saturate(dot(N, H));
  if (NdotL <= 0.0f) {
    return 0.0f;
  }

  float r = clamp(roughness, 0.03f, 1.0f);
  float aniso = clamp(anisotropy, -0.95f, 0.95f);

  if (spec_style == 1) {
    float a2 = square(r);
    float aspect = sqrt(1.0f - abs(aniso) * 0.9f);
    float ax = max((aniso >= 0.0f) ? (a2 / aspect) : (a2 * aspect), 1e-4f);
    float ay = max((aniso >= 0.0f) ? (a2 * aspect) : (a2 / aspect), 1e-4f);
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float d = square(TdotH) / square(ax) + square(BdotH) / square(ay) + square(NdotH);
    float D = 1.0f / (M_PI * ax * ay * max(square(d), 1e-6f));
    float TdotV = dot(T, V);
    float BdotV = dot(B, V);
    float TdotL = dot(T, L);
    float BdotL = dot(B, L);
    float lambdaV = NdotL * length(float3(ax * TdotV, ay * BdotV, NdotV));
    float lambdaL = NdotV * length(float3(ax * TdotL, ay * BdotL, NdotL));
    float Vis = 0.5f / max(lambdaV + lambdaL, 1e-4f);
    return min(D * Vis * NdotL, 32.0f);
  }

  if (spec_style == 2) {
    float shininess = mix(180.0f, 12.0f, r);
    float spec = pow(max(NdotH, 1e-5f), shininess);
    return smoothstep(0.35f, 0.42f, spec) * NdotL;
  }

  if (spec_style == 3) {
    float fresnel = pow(max(1.0f - NdotV, 1e-5f), mix(3.0f, 1.2f, r));
    float HdotB = dot(H, B);
    float aniso_band = pow(max(1.0f - abs(HdotB) * abs(aniso), 1e-5f), 8.0f);
    return (0.45f * fresnel + 0.55f * pow(max(NdotH, 1e-5f), mix(40.0f, 6.0f, r)) * aniso_band) *
           NdotL;
  }

  float HdotT = dot(H, T);
  float HdotB = dot(H, B);
  float stretch_t = (aniso > 0.0f) ? (1.0f - aniso * 0.75f) : (1.0f + abs(aniso) * 1.5f);
  float stretch_b = (aniso > 0.0f) ? (1.0f + aniso * 1.5f) : (1.0f - abs(aniso) * 0.75f);
  float warped = saturate(NdotH - (square(HdotT) * stretch_t + square(HdotB) * stretch_b) * 0.18f);
  float thr = mix(0.985f, 0.65f, square(r));
  float fw = mix(0.015f, 0.16f, r);
  return smoothstep(thr - fw, thr + fw, warped) * smoothstep(0.0f, 0.15f, NdotL);
}

float glsl_npr_kajiya_kay(
    float3 T, float3 B, float3 N, float3 V, float3 L, float shift, float roughness)
{
  float3 H = safe_normalize(L + V);
  float3 t1 = safe_normalize(B + N * shift);
  float3 t2 = safe_normalize(B + N * (shift - 0.18f));
  float tdoth1 = dot(t1, H);
  float tdoth2 = dot(t2, H);
  float sint1 = sqrt(max(1.0f - tdoth1 * tdoth1, 0.0f));
  float sint2 = sqrt(max(1.0f - tdoth2 * tdoth2, 0.0f));

  float exp1 = mix(140.0f, 18.0f, saturate(roughness));
  float exp2 = mix(48.0f, 8.0f, saturate(roughness));
  float s1 = pow(max(sint1, 1e-5f), exp1);
  float s2 = pow(max(sint2, 1e-5f), exp2) * 0.45f;

  float halo = smoothstep(0.32f, 0.48f, s1 + s2);
  float ndl = smoothstep(-0.25f, 0.35f, dot(N, L));
  return halo * ndl;
}

float3 glsl_npr_skin_wet_lobe(float3 P, float3 N, float3 V, float3 L, float3 lcol, float wetness)
{
  float w = saturate(wetness);
  if (w <= 1e-4f) {
    return float3(0.0f);
  }
  /* Procedural fine droplet ripple normal perturbation. */
  float rx = sin(P.x * 58.0f + sin(P.z * 43.0f)) * cos(P.y * 52.0f);
  float ry = cos(P.y * 61.0f + sin(P.x * 47.0f)) * sin(P.z * 55.0f);
  float rz = sin(P.z * 54.0f + cos(P.y * 49.0f));
  float3 N_wet = safe_normalize(N + float3(rx, ry, rz) * (0.045f * w));

  float3 H = safe_normalize(L + V);
  float NdotH = saturate(dot(N_wet, H));
  float NdotL = saturate(dot(N_wet, L));
  float NdotV = saturate(dot(N_wet, V));
  float clearcoat = pow(max(NdotH, 1e-5f), mix(90.0f, 220.0f, w)) * NdotL * (0.55f + 0.65f * w);
  float fresnel = pow(max(1.0f - NdotV, 1e-5f), 4.0f) * (0.18f * w);
  return lcol * (clearcoat + fresnel);
}

GLSLNPRPrep glsl_npr_prepare(KernelGlobals &kg,
                             const ShadingData &sd,
                             float3 N_in,
                             float normal_blend,
                             float3 uv_in,
                             float shadow_threshold,
                             float shadow_feather,
                             float multi_flatten_thr,
                             float multi_flatten_max,
                             float roughness,
                             float anisotropy,
                             float parallax_depth,
                             float cornea_ior,
                             float iris_radius,
                             float3 head_forward,
                             float3 head_right,
                             int preset,
                             int flags)
{
  GLSLNPRPrep p;
  p.N = safe_normalize(mix(sd.N, safe_normalize(N_in), saturate(normal_blend)));
  p.base_uv = uv_in.xy;
  glsl_npr_tangent_frame(sd.P, p.N, p.base_uv, p.T, p.B);

  int spec_style = flags & NPR_SPEC_MASK;
  bool receive_shadows = (flags & NPR_FLAG_RECEIVE_SHADOWS) != 0;
  bool multi_flatten = (flags & NPR_FLAG_MULTI_LIGHT_FLATTEN) != 0;
  bool sdf_invert_x = (flags & NPR_FLAG_SDF_INVERT_X) != 0;

  eevee_glsl_npr_scene_eval(kg,
                            sd,
                            p.N,
                            p.T,
                            p.B,
                            roughness,
                            anisotropy,
                            shadow_threshold,
                            shadow_feather,
                            multi_flatten_thr,
                            multi_flatten_max,
                            spec_style,
                            receive_shadows,
                            multi_flatten,
                            p.V,
                            p.view_N,
                            p.key_L,
                            p.key_color,
                            p.key_shadow,
                            p.has_key,
                            p.multi_diff,
                            p.multi_spec,
                            p.ambient_gi,
                            p.env_refl);

  p.raw_ndotl = dot(p.N, p.key_L) * 0.5f + 0.5f;

  /* Precompute tangent-space Eye Cornea Refraction Parallax UV. */
  float3 V_ts = float3(dot(p.V, p.T), dot(p.V, p.B), max(abs(dot(p.V, p.N)), 0.25f));
  float2 center_delta = p.base_uv - float2(0.5f);
  float r_uv = length(center_delta);
  p.iris_mask = 1.0f - smoothstep(max(iris_radius * 0.72f, 0.0f), max(iris_radius, 0.01f), r_uv);
  float2 parallax_off = (V_ts.xy / V_ts.z) * (parallax_depth / max(cornea_ior, 1.0f)) * p.iris_mask;
  p.parallax_uv = p.base_uv - parallax_off;

  /* Precompute Face SDF horizontal light projection + auto-mirrored lookup UV. */
  float3 fwd = safe_normalize(head_forward);
  float3 right = safe_normalize(head_right - fwd * dot(head_right, fwd));
  float lr = dot(p.key_L, right);
  float fb = dot(p.key_L, fwd);
  float2 l_proj = float2(lr, fb);
  float l_len = length(l_proj);
  float2 l_dir = (l_len > 1e-4f) ? (l_proj / l_len) : float2(0.0f, 1.0f);
  p.raw_sdf_angle = l_dir.y * 0.5f + 0.5f;

  float safe_f = max(shadow_feather, 1e-4f);
  float key_cel = smoothstep(shadow_threshold - safe_f, shadow_threshold + safe_f, p.raw_ndotl) *
                  p.key_shadow;

  p.lookup_uv = p.base_uv;
  if (preset == 0) {
    /* Universal Cel Ramp LUT coordinate along X. */
    p.lookup_uv = float2(clamp(key_cel, 0.015f, 0.985f), 0.5f);
  }
  else if (preset == 1) {
    bool flip_x = (lr < 0.0f) != sdf_invert_x;
    p.lookup_uv = float2(flip_x ? (1.0f - p.base_uv.x) : p.base_uv.x, p.base_uv.y);
  }
  else if (preset == 2) {
    /* Metal MatCap coordinate in view space. */
    p.lookup_uv = clamp(p.view_N.xy * 0.48f + 0.5f, float2(0.01f), float2(0.99f));
  }
  else if (preset == 3) {
    p.lookup_uv = p.parallax_uv;
  }
  else {
    p.lookup_uv = p.base_uv;
  }

  return p;
}

void glsl_npr_finish(KernelGlobals &kg,
                     ShadingData &sd,
                     const GLSLNPRPrep &p,
                     float4 base_color,
                     float alpha,
                     float4 lit_tint,
                     float4 shadow_color,
                     float shadow_strength,
                     float shadow_threshold,
                     float shadow_feather,
                     float shadow_ao,
                     float multi_light_strength,
                     float4 sss_color,
                     float sss_strength,
                     float sss_width,
                     float backlight_sss,
                     float sdf_feather,
                     float metallic,
                     float roughness,
                     float4 specular_color,
                     float specular_strength,
                     float anisotropy,
                     float env_reflection,
                     float caustic_strength,
                     float hair_shift,
                     float wetness,
                     float ambient_strength,
                     float4 rim_color,
                     float rim_strength,
                     float rim_width,
                     float closure_weight,
                     int preset,
                     int flags,
                     bool has_tex,
                     float4 tex_sample,
                     Closure &out_shader,
                     float4 &out_color,
                     float &out_shadow_mask,
                     float4 &out_specular,
                     float3 &out_parallax_uv)
{
  int spec_style = flags & NPR_SPEC_MASK;
  bool use_face_sdf = (flags & NPR_FLAG_USE_FACE_SDF) != 0;
  bool wet_cloth_mode = (flags & NPR_FLAG_WET_CLOTH_MODE) != 0;

  float3 base_rgb = max(base_color.rgb, float3(0.0f));
  float3 key_col = (p.has_key > 0.5f) ? p.key_color : float3(1.0f);
  float3 multi_d = p.multi_diff * max(multi_light_strength, 0.0f);
  float3 multi_s = p.multi_spec * max(multi_light_strength, 0.0f);
  float ao = saturate(shadow_ao);

  float safe_f = max(shadow_feather, 1e-4f);
  float cel_mask = (preset == 1 || preset == 2 || preset == 4) ?
                       (glsl_npr_sigmoid_sharp(
                            p.raw_ndotl, shadow_threshold, 1.0f / max(safe_f * 0.12f, 0.015f)) *
                        p.key_shadow * ao) :
                       (smoothstep(shadow_threshold - safe_f, shadow_threshold + safe_f, p.raw_ndotl) *
                        p.key_shadow * ao);
  float3 cel_ramp_tint = float3(1.0f);
  float3 spec_accum = float3(0.0f);
  float3 sss_accum = float3(0.0f);
  float3 env_accum = float3(0.0f);

  float NdotV = saturate(dot(p.N, p.V));
  float fresnel_rim = (preset == 1 || preset == 2 || preset == 4) ?
                          glsl_npr_rim_endfield(p.N, p.V, p.key_L, rim_width, rim_strength) :
                          (smoothstep(1.0f - clamp(rim_width, 0.02f, 0.98f),
                                      1.0f,
                                      1.0f - NdotV) *
                           max(rim_strength, 0.0f));
  float3 rim_term = rim_color.rgb * fresnel_rim * mix(float3(0.35f), key_col, cel_mask);

  if (preset == 0) {
    /* Preset 0: Universal Cel Shading */
    if (has_tex) {
      cel_ramp_tint = tex_sample.rgb;
      float ramp_luma = dot(cel_ramp_tint, float3(0.2126f, 0.7152f, 0.0722f));
      cel_mask = saturate(ramp_luma) * p.key_shadow * ao;
    }
    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    spec_accum = key_col * specular_color.rgb * sp * specular_strength + multi_s * specular_color.rgb;
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 1) {
    /* Preset 1: Endfield Skin & Face SDF (SigmoidSharp + Front Transparent Red) */
    float diff_to_boundary = p.raw_ndotl - shadow_threshold;
    if (use_face_sdf && has_tex) {
      float sdf_val = tex_sample.r;
      float safe_sdf_f = max(sdf_feather, 1e-4f);
      cel_mask = glsl_npr_sigmoid_sharp(
                     p.raw_sdf_angle, sdf_val, 1.0f / max(safe_sdf_f * 0.1f, 0.015f)) *
                 p.key_shadow * ao;
      diff_to_boundary = p.raw_sdf_angle - sdf_val;
    }
    float sss_band = exp(-square(diff_to_boundary / max(sss_width, 0.02f))) * max(sss_strength, 0.0f) *
                     ao;
    float front_red = pow(saturate(1.0f - abs(dot(p.N, p.key_L))), 1.9f) * max(sss_strength, 0.0f) *
                      0.55f * ao;
    float back_sss = pow(max(saturate(dot(-p.V, p.key_L)), 1e-5f), 3.0f) * max(backlight_sss, 0.0f);
    sss_accum = sss_color.rgb * (sss_band + front_red + back_sss) * key_col *
                (base_rgb * 0.65f + 0.35f);

    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    spec_accum = key_col * specular_color.rgb * sp * specular_strength + multi_s * specular_color.rgb;
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 2) {
    /* Preset 2: Endfield PBR-Toon Hybrid (ComputeDiffuseColor + SmithJoint GGX Aniso + F_Schlick) */
    float met = saturate(metallic);
    float3 metal_tint = mix(specular_color.rgb, base_rgb, met);
    float diffuse_scale = 1.0f - met;
    base_rgb *= diffuse_scale;

    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    float3 H = safe_normalize(p.key_L + p.V);
    float LdotH = saturate(dot(p.key_L, H));
    float3 F0 = mix(float3(0.04f), max(base_color.rgb, float3(0.04f)), met);
    float3 F = F0 + (float3(1.0f) - F0) * pow(max(1.0f - LdotH, 1e-5f), 5.0f);
    spec_accum = (key_col * sp * F * metal_tint * max(specular_strength, 0.0f)) +
                 multi_s * metal_tint;

    float3 probe_refl = p.env_refl;
    if (has_tex) {
      probe_refl = mix(probe_refl, tex_sample.rgb * max(key_col, float3(0.35f)), 0.65f);
    }
    env_accum = probe_refl * F * metal_tint * max(env_reflection, 0.0f) * mix(0.25f, 1.0f, cel_mask * 0.65f + 0.35f);
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 3) {
    /* Preset 3: Anime Eye Parallax & Cornea Wetness */
    if (has_tex) {
      base_rgb *= tex_sample.rgb;
    }
    /* Upper-lid subtle anime occlusion & lower-crescent iris caustic glow. */
    float lid_ao = smoothstep(0.95f, 0.55f, p.parallax_uv.y);
    cel_mask = saturate(mix(0.65f, 1.0f, cel_mask) * mix(0.75f, 1.0f, lid_ao));

    float lower_crescent = saturate((0.52f - p.parallax_uv.y) * 3.5f) * p.iris_mask;
    float caustic = pow(lower_crescent, 1.8f) * max(caustic_strength, 0.0f);
    sss_accum = base_rgb * key_col * caustic;

    float tear_spec = glsl_npr_spec_eval(
                          p.N, p.V, p.key_L, p.T, p.B, mix(0.08f, roughness, 0.35f), 0.0f, 2) *
                      p.key_shadow;
    float wet_spec = glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, max(wetness, 0.65f)).r;
    spec_accum = (key_col * (tear_spec * 1.4f + wet_spec) * specular_color.rgb *
                  max(specular_strength, 0.0f)) +
                 multi_s * specular_color.rgb;
    env_accum = p.env_refl * pow(max(1.0f - NdotV, 1e-5f), 3.0f) * max(env_reflection, 0.0f) * 0.35f;
  }
  else {
    /* Preset 4: Hair Anisotropic Angel Ring & Wet Cloth */
    if (wet_cloth_mode) {
      float wet = saturate(wetness);
      /* Wet cloth darkens diffuse reflectance, saturates chroma, and adds grazing sheen. */
      float3 darkened = base_rgb * mix(1.0f, 0.44f, wet);
      float luma = dot(darkened, float3(0.2126f, 0.7152f, 0.0722f));
      base_rgb = max(mix(float3(luma), darkened, 1.0f + 0.35f * wet), float3(0.0f));
      cel_mask = mix(cel_mask, smoothstep(0.15f, 0.85f, p.raw_ndotl) * p.key_shadow * ao, wet * 0.4f);

      float cloth_glaze = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, mix(0.6f, 0.14f, wet),
                                             anisotropy, 3) *
                          p.key_shadow * wet;
      float drop_glaze = glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wet * 0.8f).r;
      spec_accum = key_col * specular_color.rgb * (cloth_glaze + drop_glaze) *
                   max(specular_strength, 0.0f) +
                   multi_s * specular_color.rgb;
    }
    else {
      float shift_val = hair_shift + (has_tex ? (tex_sample.r - 0.5f) * 0.45f : 0.0f);
      float kk_primary = glsl_npr_kajiya_kay(p.T, p.B, p.N, p.V, p.key_L, shift_val, roughness) *
                         p.key_shadow * ao;
      float kk_secondary = glsl_npr_kajiya_kay(
                               p.T, p.B, p.N, p.V, p.key_L, shift_val - 0.16f, roughness * 1.4f) *
                           p.key_shadow * ao * 0.42f;
      float3 cool_secondary = specular_color.rgb * float3(0.55f, 0.65f, 0.95f);
      spec_accum = key_col * (specular_color.rgb * kk_primary + cool_secondary * kk_secondary) *
                       max(specular_strength, 0.0f) +
                   multi_s * specular_color.rgb;
      if (wetness > 0.001f) {
        spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) *
                      p.key_shadow;
      }
    }
  }

  float sh_str = saturate(shadow_strength);
  float3 dark_tint = mix(float3(1.0f), shadow_color.rgb, sh_str);
  float3 lit_color = base_rgb * lit_tint.rgb * key_col;
  if (preset == 0 && has_tex) {
    lit_color *= cel_ramp_tint;
  }
  float3 shd_color = base_rgb * dark_tint * key_col;
  if (preset == 2 || preset == 4) {
    shd_color = glsl_npr_desaturate(shd_color, 0.25f * sh_str);
  }
  float3 diffuse_key = mix(shd_color, lit_color, cel_mask);
  float3 diffuse_multi = base_rgb * multi_d;
  float3 ambient_term = base_rgb * p.ambient_gi * max(ambient_strength, 0.0f);

  float3 final_rgb = max(
      diffuse_key + diffuse_multi + ambient_term + sss_accum + spec_accum + env_accum + rim_term,
      float3(0.0f));

  float a = saturate(alpha);
  float cw = max(closure_weight, 0.0f);
  out_color = float4(final_rgb, a);
  out_shadow_mask = cel_mask;
  out_specular = float4(max(spec_accum, float3(0.0f)), 1.0f);
  out_parallax_uv = float3(p.parallax_uv, 0.0f);

  out_shader = CLOSURE_DEFAULT;
  if (cw > 1e-5f) {
    ClosureEmission em;
    em.emission = final_rgb * (a * cw);
    out_shader = closure_eval(kg, sd, em);
    if (a < 0.999f) {
      ClosureTransparency tr;
      tr.transmittance = float3(1.0f - a) * cw;
      tr.holdout = 0.0f;
      closure_eval(kg, sd, tr);
    }
  }
}

[[node]]
void node_glsl_npr(float4 base_color,
                   float3 N_in,
                   float normal_blend,
                   float3 uv_in,
                   float alpha,
                   float4 lit_tint,
                   float4 shadow_color,
                   float shadow_strength,
                   float shadow_threshold,
                   float shadow_feather,
                   float shadow_ao,
                   float multi_light_strength,
                   float multi_flatten_thr,
                   float multi_flatten_max,
                   float4 sss_color,
                   float sss_strength,
                   float sss_width,
                   float backlight_sss,
                   float3 head_forward,
                   float3 head_right,
                   float sdf_feather,
                   float metallic,
                   float roughness,
                   float4 specular_color,
                   float specular_strength,
                   float anisotropy,
                   float env_reflection,
                   float parallax_depth,
                   float cornea_ior,
                   float iris_radius,
                   float caustic_strength,
                   float hair_shift,
                   float wetness,
                   float ambient_strength,
                   float4 rim_color,
                   float rim_strength,
                   float rim_width,
                   float closure_weight,
                   float f_preset,
                   float f_flags,
                   [[resource_table]] KernelGlobals &kg,
                   ShadingData &sd,
                   Closure &out_shader,
                   float4 &out_color,
                   float &out_shadow_mask,
                   float4 &out_specular,
                   float3 &out_parallax_uv)
{
  int preset = int(round(f_preset));
  int flags = int(round(f_flags));

  GLSLNPRPrep p = glsl_npr_prepare(kg,
                                   sd,
                                   N_in,
                                   normal_blend,
                                   uv_in,
                                   shadow_threshold,
                                   shadow_feather,
                                   multi_flatten_thr,
                                   multi_flatten_max,
                                   roughness,
                                   anisotropy,
                                   parallax_depth,
                                   cornea_ior,
                                   iris_radius,
                                   head_forward,
                                   head_right,
                                   preset,
                                   flags);

  glsl_npr_finish(kg,
                  sd,
                  p,
                  base_color,
                  alpha,
                  lit_tint,
                  shadow_color,
                  shadow_strength,
                  shadow_threshold,
                  shadow_feather,
                  shadow_ao,
                  multi_light_strength,
                  sss_color,
                  sss_strength,
                  sss_width,
                  backlight_sss,
                  sdf_feather,
                  metallic,
                  roughness,
                  specular_color,
                  specular_strength,
                  anisotropy,
                  env_reflection,
                  caustic_strength,
                  hair_shift,
                  wetness,
                  ambient_strength,
                  rim_color,
                  rim_strength,
                  rim_width,
                  closure_weight,
                  preset,
                  flags,
                  false,
                  float4(0.0f),
                  out_shader,
                  out_color,
                  out_shadow_mask,
                  out_specular,
                  out_parallax_uv);
}

[[node]]
void node_glsl_npr_image(float4 base_color,
                         float3 N_in,
                         float normal_blend,
                         float3 uv_in,
                         float alpha,
                         float4 lit_tint,
                         float4 shadow_color,
                         float shadow_strength,
                         float shadow_threshold,
                         float shadow_feather,
                         float shadow_ao,
                         float multi_light_strength,
                         float multi_flatten_thr,
                         float multi_flatten_max,
                         float4 sss_color,
                         float sss_strength,
                         float sss_width,
                         float backlight_sss,
                         float3 head_forward,
                         float3 head_right,
                         float sdf_feather,
                         float metallic,
                         float roughness,
                         float4 specular_color,
                         float specular_strength,
                         float anisotropy,
                         float env_reflection,
                         float parallax_depth,
                         float cornea_ior,
                         float iris_radius,
                         float caustic_strength,
                         float hair_shift,
                         float wetness,
                         float ambient_strength,
                         float4 rim_color,
                         float rim_strength,
                         float rim_width,
                         float closure_weight,
                         float f_preset,
                         float f_flags,
                         sampler2D preset_tex,
                         [[resource_table]] KernelGlobals &kg,
                         ShadingData &sd,
                         Closure &out_shader,
                         float4 &out_color,
                         float &out_shadow_mask,
                         float4 &out_specular,
                         float3 &out_parallax_uv)
{
  int preset = int(round(f_preset));
  int flags = int(round(f_flags));

  GLSLNPRPrep p = glsl_npr_prepare(kg,
                                   sd,
                                   N_in,
                                   normal_blend,
                                   uv_in,
                                   shadow_threshold,
                                   shadow_feather,
                                   multi_flatten_thr,
                                   multi_flatten_max,
                                   roughness,
                                   anisotropy,
                                   parallax_depth,
                                   cornea_ior,
                                   iris_radius,
                                   head_forward,
                                   head_right,
                                   preset,
                                   flags);

  float4 tex_sample = texture(preset_tex, p.lookup_uv);

  glsl_npr_finish(kg,
                  sd,
                  p,
                  base_color,
                  alpha,
                  lit_tint,
                  shadow_color,
                  shadow_strength,
                  shadow_threshold,
                  shadow_feather,
                  shadow_ao,
                  multi_light_strength,
                  sss_color,
                  sss_strength,
                  sss_width,
                  backlight_sss,
                  sdf_feather,
                  metallic,
                  roughness,
                  specular_color,
                  specular_strength,
                  anisotropy,
                  env_reflection,
                  caustic_strength,
                  hair_shift,
                  wetness,
                  ambient_strength,
                  rim_color,
                  rim_strength,
                  rim_width,
                  closure_weight,
                  preset,
                  flags,
                  true,
                  tex_sample,
                  out_shader,
                  out_color,
                  out_shadow_mask,
                  out_specular,
                  out_parallax_uv);
}
