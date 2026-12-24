/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_model.bsl.hh"
#include "draw_view.bsl.hh"
#include "eevee_outline_lib.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"

namespace eevee::outline {

struct FreestyleResources {
  [[sampler(0)]] const sampler2DDepth depth_tx;
  [[sampler(1)]] const sampler2D outline_color_tx;
  [[sampler(2)]] const usampler2D outline_info_tx;
};

struct FreestyleVertIn {
  [[attribute(0)]] const float3 pos;
};

[[vertex]]
void freestyle_vert([[resource_table]] const draw::View &views,
                    [[resource_table]] const draw::Model &models,
                    [[resource_table]] const draw::Resource &res_id,
                    [[instance_index]] const int inst_index,
                    [[in]] const FreestyleVertIn &v_in,
                    [[position]] float4 &out_position)
{
  uint resource_id = res_id.get(inst_index).resource_id<1>();
  float3 world_pos = models.get(resource_id).point_object_to_world(v_in.pos);
  out_position = reverse_z::transform(views.get(0).point_world_to_homogenous(world_pos));
}

struct FreestyleFragOut {
  [[frag_color(0)]] float4 out_outline_seed;
};

[[fragment]]
void freestyle_frag([[resource_table]] FreestyleResources &srt,
                    [[frag_coord]] const float4 frag_coord,
                    [[out]] FreestyleFragOut &f_out)
{
  const int2 texel = int2(frag_coord.xy);
  const int2 extent = textureSize(srt.depth_tx, 0);
  if (any(lessThan(texel, int2(0))) || any(greaterThanEqual(texel, extent))) {
    gpu_discard_fragment();
  }

  const float line_depth = reverse_z::read(frag_coord.z);
  const float scene_depth = reverse_z::read(texelFetch(srt.depth_tx, texel, 0).r);
  if (line_depth > scene_depth + 1.0e-5f) {
    gpu_discard_fragment();
  }

  const float4 outline_color = texelFetch(srt.outline_color_tx, texel, 0);
  const uint4 outline_info = texelFetch(srt.outline_info_tx, texel, 0);
  const float line_width = outline_width_unpack(outline_info.r);
  if (line_width <= 0.0f || outline_color.a <= 0.0f ||
      !outline_freestyle_edge_unpack(outline_info.b))
  {
    gpu_discard_fragment();
  }

  f_out.out_outline_seed = float4(1.0f, 0.0f, 0.0f, line_width);
}

}  // namespace eevee::outline

PipelineGraphic eevee_outline_freestyle(eevee::outline::freestyle_vert,
                                        eevee::outline::freestyle_frag);
