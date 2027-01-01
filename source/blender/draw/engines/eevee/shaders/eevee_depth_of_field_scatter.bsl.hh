/* SPDX-FileCopyrightText: 2022-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Scatter pass: Use sprites to scatter the color of very bright pixel to have higher quality blur.
 *
 * We only scatter one quad per sprite and one sprite per 4 pixels to reduce vertex shader
 * invocations and overdraw.
 */
#pragma once

#include "eevee_depth_of_field_lib.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"

float4 linearstep(float p0, float p1, float4 v)
{
  return saturate((v - p0) / abs(p1 - p0));
}

namespace eevee::dof::scatter {

struct VertOut {
  /** Colors, weights, and Circle of confusion radii for the 4 pixels to scatter. */
  [[flat]] float4 color_and_coc1;
  [[flat]] float4 color_and_coc2;
  [[flat]] float4 color_and_coc3;
  [[flat]] float4 color_and_coc4;
  /** Scaling factor for the bokeh distance. */
  [[flat]] float distance_scale;
  /** Screen NDC of sprite center and foreground optical inversion sign. */
  [[flat]] float2 sprite_center_ndc;
  [[flat]] float fg_flip;
  /** Sprite pixel position with origin at sprite center. In pixels. */
  [[no_perspective]] float2 pixel_uv;
  [[no_perspective]] float2 rect_uv1;
  [[no_perspective]] float2 rect_uv2;
  [[no_perspective]] float2 rect_uv3;
  [[no_perspective]] float2 rect_uv4;
};

struct Resources {
  [[storage(0, read)]] const ScatterRect (&scatter_list_buf)[];

  [[push_constant]] const bool use_bokeh_lut;

  [[uniform(0)]] const DepthOfFieldData &dof_buf;

  [[sampler(0)]] sampler2D occlusion_tx;
  [[sampler(1)]] sampler2D bokeh_lut_tx;
  [[sampler(2)]] sampler2D custom_bokeh_tx;
};

[[vertex]]
void vert_main([[resource_table]] Resources &srt,
               [[instance_id]] const int inst_id,
               [[vertex_id]] const int vert_id,
               [[out]] VertOut &v_out,
               [[position]] float4 &out_position)
{
  if (uint(inst_id) >= srt.dof_buf.scatter_max_rect) {
    /* Very unlikely to happen but better avoid out of bound access. */
    out_position = float4(0.0f);
    return;
  }

  ScatterRect rect = srt.scatter_list_buf[inst_id];

  v_out.color_and_coc1 = rect.color_and_coc[0];
  v_out.color_and_coc2 = rect.color_and_coc[1];
  v_out.color_and_coc3 = rect.color_and_coc[2];
  v_out.color_and_coc4 = rect.color_and_coc[3];

  float2 uv = float2(vert_id & 1, vert_id >> 1) * 2.0f - 1.0f;
  uv = uv * rect.half_extent;

  out_position = float4(uv + rect.offset, 0.0f, 1.0f);
  /* NDC range [-1..1]. */
  out_position.xy = (out_position.xy / float2(textureSize(srt.occlusion_tx, 0).xy)) * 2.0f - 1.0f;

  v_out.sprite_center_ndc = (rect.offset * srt.dof_buf.texel_size) * 2.0f - 1.0f;
  v_out.fg_flip = (rect.half_extent.x < 0.0f) ? -1.0f : 1.0f;
  v_out.pixel_uv = uv;

  /* Sample-to-fragment displacement in half-resolution coordinates. */
  float tap_scale = (srt.dof_buf.use_bokeh_full_resolution != 0) ? -0.5f : 1.0f;

  if (srt.use_bokeh_lut) {
    /* Bias scale to avoid sampling at the texture's border. */
    v_out.distance_scale = (float(DOF_BOKEH_LUT_SIZE) / float(DOF_BOKEH_LUT_SIZE - 1));
    float2 uv_div = 1.0f / (v_out.distance_scale * abs(rect.half_extent));
    v_out.rect_uv1 = ((uv + quad_offsets[0] * tap_scale) * uv_div) * 0.5f + 0.5f;
    v_out.rect_uv2 = ((uv + quad_offsets[1] * tap_scale) * uv_div) * 0.5f + 0.5f;
    v_out.rect_uv3 = ((uv + quad_offsets[2] * tap_scale) * uv_div) * 0.5f + 0.5f;
    v_out.rect_uv4 = ((uv + quad_offsets[3] * tap_scale) * uv_div) * 0.5f + 0.5f;
    /* Only for sampling. */
    v_out.distance_scale *= reduce_max(abs(rect.half_extent));
  }
  else {
    v_out.distance_scale = 1.0f;
    v_out.rect_uv1 = uv + quad_offsets[0] * tap_scale;
    v_out.rect_uv2 = uv + quad_offsets[1] * tap_scale;
    v_out.rect_uv3 = uv + quad_offsets[2] * tap_scale;
    v_out.rect_uv4 = uv + quad_offsets[3] * tap_scale;
  }
}

struct FragOut {
  [[frag_color(0)]] float4 color;
};

float scatter_main_sdf_norm(Resources &srt, float2 k_uv)
{
  float r = length(k_uv);
  if (srt.dof_buf.bokeh_blades >= 3.0f) {
    float theta = atan(k_uv.y, k_uv.x) + M_TAU;
    r /= circle_to_curved_polygon_radius(srt.dof_buf.bokeh_blades,
                                         theta - srt.dof_buf.bokeh_rotation,
                                         srt.dof_buf.bokeh_blade_curvature);
  }
  return r - 1.0f;
}

void scatter_eval_channel(Resources &srt,
                          const VertOut &v_out,
                          float2 k_c,
                          float coc,
                          float sdf_main_override,
                          bool use_override,
                          int channel,
                          float &out_shape,
                          float &out_bloom,
                          float &out_intensity)
{
  const bool is_fg = (v_out.fg_flip < 0.0f);
  float2 k_eval = k_c;
  float coma_weight = 1.0f;
  if (srt.dof_buf.bokeh_coma != 0.0f) {
    dof_coma_eval(k_c,
                  v_out.sprite_center_ndc,
                  srt.dof_buf.texel_size,
                  srt.dof_buf.bokeh_coma,
                  is_fg,
                  k_eval,
                  coma_weight);
  }

  float sdf_main_norm = (use_override && srt.dof_buf.bokeh_coma == 0.0f) ?
                            sdf_main_override :
                            scatter_main_sdf_norm(srt, k_eval);
  float sdf_vig_outer = -1.0f;
  float sdf_vig_inner = -1.0f;
  float sdf_vig_norm = dof_cats_eye_sdf(k_eval,
                                        v_out.sprite_center_ndc,
                                        srt.dof_buf.texel_size,
                                        srt.dof_buf.bokeh_cats_eye,
                                        srt.dof_buf.bokeh_cats_eye_asymmetry,
                                        srt.dof_buf.bokeh_hood_cut,
                                        is_fg,
                                        srt.dof_buf.bokeh_cats_eye_invert_fg,
                                        sdf_vig_outer,
                                        sdf_vig_inner);
  float sdf_donut_norm = dof_donut_sdf(k_eval,
                                       v_out.sprite_center_ndc,
                                       srt.dof_buf.texel_size,
                                       srt.dof_buf.bokeh_donut_radius,
                                       srt.dof_buf.bokeh_donut_eccentricity,
                                       srt.dof_buf.bokeh_donut_spider,
                                       srt.dof_buf.bokeh_rotation,
                                       is_fg);
  float sdf_comb_norm = sdf_main_norm;
  if (srt.dof_buf.bokeh_cats_eye > 0.0f || srt.dof_buf.bokeh_hood_cut > 0.0f) {
    sdf_comb_norm = max(sdf_comb_norm, sdf_vig_norm);
  }
  if (srt.dof_buf.bokeh_donut_radius > 0.0f) {
    sdf_comb_norm = max(sdf_comb_norm, sdf_donut_norm);
  }

  float sdf_px = sdf_comb_norm * coc;
  /* Distances are measured in half-resolution pixels, even on the full-size target. */
  float pixel_size = (srt.dof_buf.use_bokeh_full_resolution != 0) ? 0.5f : 1.0f;
  float edge = mix(1.6f, 0.5f, srt.dof_buf.bokeh_edge_sharpness) * pixel_size;
  out_shape = saturate(0.5f - sdf_px / edge);

  out_bloom = 0.0f;
  if (srt.dof_buf.bokeh_bloom > 0.0f && coc > 0.0f) {
    float bloom_r = max(srt.dof_buf.bokeh_bloom_radius, 0.1f);
    float d_out = max(0.0f, sdf_comb_norm);
    float win = saturate((bloom_r - d_out) / (0.45f * bloom_r));
    win = win * win * (3.0f - 2.0f * win);
    float glow = exp(-3.0f * (d_out / bloom_r)) * win;
    out_bloom = glow * srt.dof_buf.bokeh_bloom * 0.35f;
  }

  float stylize_fade = dof_stylized_coc_fade(coc * 2.0f * v_out.fg_flip);
  float outline_eff = srt.dof_buf.bokeh_outline_strength * stylize_fade;
  float bubble_eff = srt.dof_buf.bokeh_bubble * stylize_fade;
  float dirt_eff = srt.dof_buf.bokeh_dirt_strength * stylize_fade;
  float min_width = pixel_size / max(coc, 1.0f);
  float rim_w = max(srt.dof_buf.bokeh_rim_width, min_width);
  float energy_comp = dof_stylized_energy_compensation(srt.dof_buf.bokeh_dirt_shape,
                                                       dirt_eff,
                                                       outline_eff,
                                                       rim_w,
                                                       srt.dof_buf.bokeh_cats_eye,
                                                       srt.dof_buf.bokeh_cats_eye_rim_mode,
                                                       srt.dof_buf.bokeh_donut_radius,
                                                       srt.dof_buf.bokeh_preserve_energy);

  float intensity = 1.0f;
  if (outline_eff > 0.0f) {
    intensity *= dof_outline_rim_weight(sdf_comb_norm,
                                        sdf_vig_outer,
                                        sdf_vig_inner,
                                        srt.dof_buf.bokeh_cats_eye,
                                        srt.dof_buf.bokeh_cats_eye_rim_mode,
                                        is_fg,
                                        srt.dof_buf.bokeh_cats_eye_invert_fg,
                                        rim_w,
                                        outline_eff);
  }
  if (bubble_eff != 0.0f) {
    intensity += dof_bubble_weight(sdf_main_norm,
                                   bubble_eff,
                                   max(srt.dof_buf.bokeh_bubble_width, min_width),
                                   is_fg,
                                   srt.dof_buf.bokeh_bubble_invert_fg) - 1.0f;
  }
  if (dirt_eff > 0.0f) {
    intensity *= dof_bokeh_dirt(k_eval * v_out.fg_flip,
                                v_out.sprite_center_ndc,
                                srt.dof_buf.bokeh_dirt_shape,
                                srt.dof_buf.bokeh_dirt_seed,
                                srt.dof_buf.bokeh_dirt_rotation,
                                dirt_eff,
                                srt.dof_buf.bokeh_dirt_diffraction);
  }
  out_intensity = coma_weight * intensity / energy_comp;
}

[[fragment]]
void frag_main([[resource_table]] Resources &srt,
               [[frag_coord]] const float4 frag_co,
               [[in]] const VertOut &v_out,
               [[out]] FragOut &frag_out)
{
  float4 coc4 = float4(v_out.color_and_coc1.w,
                       v_out.color_and_coc2.w,
                       v_out.color_and_coc3.w,
                       v_out.color_and_coc4.w);

  const bool has_dispersion = (srt.dof_buf.bokeh_dispersion_mode != 0) &&
                              (srt.dof_buf.bokeh_dispersion_strength > 0.0f);

  /* A scatter rect packs four independent taps. Black RGB contributes
   * neither glow nor shape. Keep every nonzero HDR value, including negatives. */
  bool4 active_tap = bool4(any(notEqual(v_out.color_and_coc1.rgb, float3(0.0f))),
                          any(notEqual(v_out.color_and_coc2.rgb, float3(0.0f))),
                          any(notEqual(v_out.color_and_coc3.rgb, float3(0.0f))),
                          any(notEqual(v_out.color_and_coc4.rgb, float3(0.0f))));
  float3 ch_shapes[4];
  float3 ch_bloom[4];
  float3 ch_bokeh_rgb[4];
  float3 ch_bloom_rgb[4];

  float tap_scale = (srt.dof_buf.use_bokeh_full_resolution != 0) ? -0.5f : 1.0f;
  const bool is_fg_sprite = (v_out.fg_flip < 0.0f);
  const bool flip_aniso_fg = is_fg_sprite && (srt.dof_buf.bokeh_anamorphic_flip_fg != 0);
  const float2 aniso_inv = flip_aniso_fg ? srt.dof_buf.bokeh_anisotropic_scale_inv.yx :
                                           srt.dof_buf.bokeh_anisotropic_scale_inv;

  if (!has_dispersion && srt.use_bokeh_lut && srt.dof_buf.bokeh_swirl <= 0.0f &&
      srt.dof_buf.bokeh_bloom <= 0.0f && srt.dof_buf.bokeh_astigmatism == 0.0f &&
      srt.dof_buf.bokeh_coma == 0.0f && !flip_aniso_fg)
  {
    /* Fast path: reuse precomputed LUT when no swirl/astigmatism/coma/bloom/dispersion/fg-flip. */
    float4 shapes_lut = float4(texture(srt.bokeh_lut_tx, v_out.rect_uv1).r,
                               texture(srt.bokeh_lut_tx, v_out.rect_uv2).r,
                               texture(srt.bokeh_lut_tx, v_out.rect_uv3).r,
                               texture(srt.bokeh_lut_tx, v_out.rect_uv4).r);
    shapes_lut *= v_out.distance_scale;

    for (int i = 0; i < 4; i++) {
      float sdf_main_norm = shapes_lut[i] * safe_rcp(coc4[i]) - 1.0f;
      float2 k_uv = (v_out.pixel_uv + quad_offsets[i] * tap_scale) * safe_rcp(coc4[i]);
      k_uv *= aniso_inv;

      float s, b, inten;
      scatter_eval_channel(srt, v_out, k_uv, coc4[i], sdf_main_norm, true, 0, s, b, inten);
      ch_shapes[i] = float3(s);
      ch_bloom[i] = float3(b);
      ch_bokeh_rgb[i] = float3(inten);
      ch_bloom_rgb[i] = float3(1.0f);

      if (srt.dof_buf.use_custom_bokeh != 0) {
        float2 tex_uv = (k_uv * v_out.fg_flip) * 0.5f + 0.5f;
        ch_bokeh_rgb[i] *= textureLod(srt.custom_bokeh_tx, saturate(tex_uv), 0.0f).rgb;
      }
    }
  }
  else {
    for (int i = 0; i < 4; i++) {
      if (!active_tap[i]) {
        ch_shapes[i] = float3(0.0f);
        ch_bloom[i] = float3(0.0f);
        ch_bokeh_rgb[i] = float3(0.0f);
        ch_bloom_rgb[i] = float3(0.0f);
        continue;
      }
      float2 k_uv = (v_out.pixel_uv + quad_offsets[i] * tap_scale) * safe_rcp(coc4[i]);
      if (srt.use_bokeh_lut) {
        k_uv *= aniso_inv;
      }
      if (srt.dof_buf.bokeh_swirl > 0.0f) {
        k_uv = dof_swirl_warp(k_uv, v_out.sprite_center_ndc, srt.dof_buf.bokeh_swirl, false);
      }
      if (srt.dof_buf.bokeh_astigmatism != 0.0f) {
        k_uv = dof_astigmatism_warp(k_uv,
                                    v_out.sprite_center_ndc,
                                    srt.dof_buf.texel_size,
                                    srt.dof_buf.bokeh_astigmatism,
                                    is_fg_sprite,
                                    false);
      }

      if (has_dispersion) {
        float signed_coc_px = coc4[i] * 2.0f * v_out.fg_flip;
        float disp_eff = srt.dof_buf.bokeh_dispersion_strength * dof_stylized_coc_fade(signed_coc_px);
        for (int c = 0; c < 3; c++) {
          float2 k_c = dof_dispersion_channel_uv(k_uv,
                                                 v_out.sprite_center_ndc,
                                                 srt.dof_buf.bokeh_dispersion_mode,
                                                 disp_eff,
                                                 c,
                                                 signed_coc_px,
                                                 srt.dof_buf.bokeh_dispersion_invert_fg);
          float s, b, inten;
          scatter_eval_channel(srt, v_out, k_c, coc4[i], 0.0f, false, c, s, b, inten);
          ch_shapes[i][c] = s;
          ch_bloom[i][c] = b;
          ch_bokeh_rgb[i][c] = inten;
          ch_bloom_rgb[i][c] = 1.0f;

          if (srt.dof_buf.use_custom_bokeh != 0) {
            float2 tex_uv = (k_c * v_out.fg_flip) * 0.5f + 0.5f;
            float3 tex_col = textureLod(srt.custom_bokeh_tx, saturate(tex_uv), 0.0f).rgb;
            ch_bokeh_rgb[i][c] *= tex_col[c];
            if (srt.dof_buf.bokeh_bloom > 0.0f) {
              float3 blm_col = textureLod(srt.custom_bokeh_tx, saturate(tex_uv), 2.5f).rgb;
              ch_bloom_rgb[i][c] = blm_col[c];
            }
          }
        }
      }
      else {
        float s, b, inten;
        scatter_eval_channel(srt, v_out, k_uv, coc4[i], 0.0f, false, 0, s, b, inten);
        ch_shapes[i] = float3(s);
        ch_bloom[i] = float3(b);
        ch_bokeh_rgb[i] = float3(inten);
        ch_bloom_rgb[i] = float3(1.0f);

        if (srt.dof_buf.use_custom_bokeh != 0) {
          float2 tex_uv = (k_uv * v_out.fg_flip) * 0.5f + 0.5f;
          ch_bokeh_rgb[i] *= textureLod(srt.custom_bokeh_tx, saturate(tex_uv), 0.0f).rgb;
          if (srt.dof_buf.bokeh_bloom > 0.0f) {
            ch_bloom_rgb[i] = textureLod(srt.custom_bokeh_tx, saturate(tex_uv), 2.5f).rgb;
          }
        }
      }
    }
  }

  float max_contrib = 0.0f;
  for (int i = 0; i < 4; i++) {
    max_contrib = max(max_contrib, reduce_max(ch_shapes[i] + ch_bloom[i]));
  }
  /* Outside of bokeh shape. Try to avoid overloading ROPs. */
  if (max_contrib == 0.0f) {
    gpu_discard_fragment();
    return;
  }

  if (!no_scatter_occlusion) {
    /* Occlusion moments remain at gather resolution. */
    float scale = (srt.dof_buf.use_bokeh_full_resolution != 0) ? 0.5f : 1.0f;
    float2 uv = (frag_co.xy * scale) / float2(textureSize(srt.occlusion_tx, 0).xy);
    float2 occlusion_data = texture(srt.occlusion_tx, uv).rg;
    /* Fix tilling artifacts. (Slide 90) */
    constexpr float correction_fac = 1.0f - DOF_FAST_GATHER_COC_ERROR;
    /* Occlude the sprite with geometry from the same field using a chebychev test (slide 85). */
    float mean = occlusion_data.x;
    float variance = occlusion_data.y;
    float4 occ = variance * safe_rcp(variance + square(max(coc4 * correction_fac - mean, 0.0f)));
    /* No foreground moments means no foreground occluder. Subpixel sources
     * may not have survived the half-resolution CoC selection. */
    if (is_fg_sprite && srt.dof_buf.use_bokeh_full_resolution != 0 && mean == 0.0f) {
      occ = float4(1.0f);
    }
    for (int i = 0; i < 4; i++) {
      ch_shapes[i] *= occ[i];
      ch_bloom[i] *= occ[i];
    }
  }

  frag_out.color = float4(
      v_out.color_and_coc1.rgb *
              (ch_bokeh_rgb[0] * ch_shapes[0] + ch_bloom_rgb[0] * ch_bloom[0]) +
          v_out.color_and_coc2.rgb *
              (ch_bokeh_rgb[1] * ch_shapes[1] + ch_bloom_rgb[1] * ch_bloom[1]) +
          v_out.color_and_coc3.rgb *
              (ch_bokeh_rgb[2] * ch_shapes[2] + ch_bloom_rgb[2] * ch_bloom[2]) +
          v_out.color_and_coc4.rgb *
              (ch_bokeh_rgb[3] * ch_shapes[3] + ch_bloom_rgb[3] * ch_bloom[3]),
      0.0f);

  if (debug_scatter_perf) {
    frag_out.color.rgb = average(frag_out.color.rgb) * float3(1.0f, 0.0f, 0.0f);
  }
}

}  // namespace eevee::dof::scatter

PipelineGraphic eevee_depth_of_field_scatter(eevee::dof::scatter::vert_main,
                                             eevee::dof::scatter::frag_main);
