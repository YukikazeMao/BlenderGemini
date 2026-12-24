/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_light_projection_lib.bsl.hh"

[[node]]
void node_light_projection(float4 tint,
                           float3 vector,
                           float scale,
                           float blend_fac,
                           float coverage,
                           float softness,
                           float phase,
                           float dispersion,
                           float f_mode,
                           float f_invert,
                           float4 &out_color)
{
  int mode = int(round(f_mode));
  if (mode == LIGHT_PROJ_IMAGE) {
    float3 pattern = tint.rgb;
    if (f_invert > 0.5f) {
      pattern = max(float3(0.0f), float3(1.0f) - pattern);
    }
    float3 res = max(float3(0.0f), mix(float3(1.0f), pattern, clamp(blend_fac, 0.0f, 2.0f)));
    out_color = float4(res, tint.a);
    return;
  }
  float safe_scale = max(scale, 1e-4f);
  float2 uv = (vector.xy - 0.5f) * safe_scale + 0.5f;
  float3 centered = float3(uv * 2.0f - 1.0f, vector.z);
  float3 coord_3d = centered * (2.0f * safe_scale);
  float uv_radius = length(centered.xy);
  float3 dir = normalize(
      (centered.x == 0.0f && centered.y == 0.0f && centered.z == 0.0f) ?
          float3(0.0f, 0.0f, -1.0f) :
          float3(centered.xy, -1.0f));

  float3 pattern = light_projection_eval_procedural(mode,
                                                    coord_3d,
                                                    uv,
                                                    dir,
                                                    dir,
                                                    float(M_PI * 0.5f),
                                                    uv_radius,
                                                    false,
                                                    safe_scale,
                                                    clamp(coverage, 0.0f, 1.0f),
                                                    clamp(softness, 0.0f, 1.0f),
                                                    phase,
                                                    clamp(dispersion, 0.0f, 1.0f));
  if (f_invert > 0.5f) {
    pattern = max(float3(0.0f), float3(1.0f) - pattern);
  }
  float3 res = max(float3(0.0f), mix(float3(1.0f), pattern, clamp(blend_fac, 0.0f, 2.0f)));
  out_color = float4(tint.rgb * res, tint.a);
}

[[node]]
void node_light_projection_image(float4 tint,
                                 float3 vector,
                                 float scale,
                                 float blend_fac,
                                 float /*coverage*/,
                                 float softness,
                                 float /*phase*/,
                                 float /*dispersion*/,
                                 float /*f_mode*/,
                                 float f_invert,
                                 sampler2D ima,
                                 float4 &out_color)
{
  float safe_scale = max(scale, 1e-4f);
  float2 uv = (vector.xy - 0.5f) * safe_scale + 0.5f;
  float3 tex_col = texture(ima, uv).rgb;
  float2 edge_dist = abs(uv - 0.5f) * 2.0f;
  float border_fade = 1.0f - smoothstep(1.0f - clamp(softness, 0.0f, 1.0f) * 0.25f,
                                        1.0f,
                                        max(edge_dist.x, edge_dist.y));
  float3 pattern = tex_col * border_fade;
  if (f_invert > 0.5f) {
    pattern = max(float3(0.0f), float3(1.0f) - pattern);
  }
  float3 res = max(float3(0.0f), mix(float3(1.0f), pattern, clamp(blend_fac, 0.0f, 2.0f)));
  out_color = float4(tint.rgb * res, tint.a);
}
