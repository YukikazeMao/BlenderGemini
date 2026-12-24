/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_custom_lut_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_custom_lut)

#include "gpu_shader_compositor_texture_utilities.glsl"

float3 linear_to_srgb_lut(float3 c)
{
  float3 cl = max(c, float3(0.0f));
  float3 low = cl * 12.92f;
  float3 high = 1.055f * pow(cl, float3(1.0f / 2.4f)) - 0.055f;
  return mix(low, high, step(float3(0.0031308f), cl));
}

float3 srgb_to_linear_lut(float3 c)
{
  float3 cl = max(c, float3(0.0f));
  float3 low = cl / 12.92f;
  float3 high = pow((cl + 0.055f) / 1.055f, float3(2.4f));
  return mix(low, high, step(float3(0.04045f), cl));
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float4 color = texture_load(input_tx, texel);
  float fac = clamp(texture_load(factor_tx, texel).x, 0.0f, 1.0f);

  if (fac > 0.0f && lut_size >= 2) {
    float3 lut_in = (input_mode == 0) ? linear_to_srgb_lut(color.rgb) : color.rgb;
    float n = float(lut_size);
    float3 scale = float3((n - 1.0f) / n);
    float3 offset = float3(0.5f / n);
    float3 coord = clamp(lut_in, float3(0.0f), float3(1.0f)) * scale + offset;
    float3 graded = texture(lut_tx, coord).rgb;
    float3 out_rgb = (input_mode == 0) ? srgb_to_linear_lut(graded) : graded;
    color.rgb = mix(color.rgb, out_rgb, fac);
  }

  imageStore(output_img, texel, color);
}
