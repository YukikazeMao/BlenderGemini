/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_compat.hh"

#include "eevee_defines.hh"

namespace eevee::light {

struct CookiePack {
  [[sampler(0)]] sampler2D src_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray dst_tx;
  [[push_constant]] const int dst_layer;
};

[[compute, local_size(LIGHT_COOKIE_PACK_GROUP_SIZE, LIGHT_COOKIE_PACK_GROUP_SIZE)]]
void cookie_pack_main([[resource_table]] CookiePack &srt,
                      [[global_invocation_id]] const uint3 global_id)
{
  int2 dst_size = imageSize(srt.dst_tx).xy;
  int2 texel = int2(global_id.xy);
  if (texel.x >= dst_size.x || texel.y >= dst_size.y) {
    return;
  }

  int2 src_size = textureSize(srt.src_tx, 0);
  float2 uv = (float2(texel) + 0.5f) / float2(dst_size);
  float4 color;
  if (src_size.x > dst_size.x || src_size.y > dst_size.y) {
    float2 d = 0.25f / float2(dst_size);
    color = 0.25f * (textureLod(srt.src_tx, uv + float2(-d.x, -d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(d.x, -d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(-d.x, d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(d.x, d.y), 0.0f));
  }
  else {
    color = textureLod(srt.src_tx, uv, 0.0f);
  }
  imageStore(srt.dst_tx, int3(texel, srt.dst_layer), color);
}

struct AlphaPack {
  [[sampler(0)]] sampler2D src_tx;
  [[image(0, write, UNORM_8)]] image2DArray alpha_output;
  [[push_constant]] const int dst_layer;
  [[push_constant]] const int alpha_channel;
};

[[compute, local_size(LIGHT_COOKIE_PACK_GROUP_SIZE, LIGHT_COOKIE_PACK_GROUP_SIZE)]]
void alpha_pack_main([[resource_table]] AlphaPack &srt,
                      [[global_invocation_id]] const uint3 global_id)
{
  int2 dst_size = imageSize(srt.alpha_output).xy;
  int2 texel = int2(global_id.xy);
  if (texel.x >= dst_size.x || texel.y >= dst_size.y) {
    return;
  }

  int2 src_size = textureSize(srt.src_tx, 0);
  float2 uv = (float2(texel) + 0.5f) / float2(dst_size);
  float4 color;
  if (src_size.x > dst_size.x || src_size.y > dst_size.y) {
    float2 d = 0.25f / float2(dst_size);
    color = 0.25f * (textureLod(srt.src_tx, uv + float2(-d.x, -d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(d.x, -d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(-d.x, d.y), 0.0f) +
                     textureLod(srt.src_tx, uv + float2(d.x, d.y), 0.0f));
  }
  else {
    color = textureLod(srt.src_tx, uv, 0.0f);
  }
  float alpha = srt.alpha_channel == 0 ? dot(color.rgb, float3(0.2126f, 0.7152f, 0.0722f)) :
                                         color[clamp(srt.alpha_channel - 1, 0, 3)];
  imageStore(srt.alpha_output, int3(texel, srt.dst_layer), float4(clamp(alpha, 0.0f, 1.0f)));
}

PipelineCompute hwrt_alpha_pack(alpha_pack_main);
PipelineCompute cookie_pack(cookie_pack_main);

}  // namespace eevee::light
