/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Debug heatmap overlay for RT Thickness visualization.
 */

#pragma once

#include "eevee_defines.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_rt_thickness_shared.hh"
#include "gpu_shader_fullscreen.bsl.hh"
#include "gpu_shader_math_base.bsl.hh"

namespace eevee::rt_thickness {

struct DebugResources {
  [[uniform(RT_THICKNESS_BUF_SLOT)]] const RTThicknessData &rt_data;
};

struct DebugVertOut {
  [[smooth]] float2 uv;
};

struct DebugFragOut {
  [[frag_color(0)]] float4 out_color;
};

[[vertex]]
void debug_vert([[vertex_id]] const int vert_id,
                [[out]] DebugVertOut &v_out,
                [[position]] float4 &out_position)
{
  fullscreen_vertex(vert_id, out_position, v_out.uv);
}

/* Turbo-like thermal ramp: blue (very thin) -> cyan -> green -> yellow -> red (thick). */
float3 thickness_heatmap(float t)
{
  t = saturate(t);
  float3 c0 = float3(0.10f, 0.25f, 0.95f);
  float3 c1 = float3(0.05f, 0.85f, 0.85f);
  float3 c2 = float3(0.25f, 0.90f, 0.20f);
  float3 c3 = float3(0.98f, 0.85f, 0.10f);
  float3 c4 = float3(0.95f, 0.15f, 0.10f);
  if (t < 0.25f) {
    return mix(c0, c1, t * 4.0f);
  }
  if (t < 0.50f) {
    return mix(c1, c2, (t - 0.25f) * 4.0f);
  }
  if (t < 0.75f) {
    return mix(c2, c3, (t - 0.50f) * 4.0f);
  }
  return mix(c3, c4, (t - 0.75f) * 4.0f);
}

[[fragment]]
void debug_frag([[resource_table]] DebugResources &srt,
                [[resource_table]] const gbuffer::Reader &reader,
                [[in]] const DebugVertOut & /*v_out*/,
                [[frag_coord]] const float4 frag_co,
                [[out]] DebugFragOut &frag_out)
{
  int2 texel = int2(frag_co.xy);
  const gbuffer::Header header = reader.read_header(texel);
  if (!header.has_subsurface()) {
    gpu_discard_fragment();
    return;
  }
  const float encoded = reader.fetch_additional_data(texel).y;
  if (encoded <= 0.0f) {
    gpu_discard_fragment();
    return;
  }
  const float thickness = gbuffer::thickness_unpack(encoded).value();

  float norm = saturate(thickness / max(srt.rt_data.params1.x, 1e-4f));
  /* Sqrt compression makes thin features (ears, fingers, eyelids) clearly distinguishable. */
  float3 color = thickness_heatmap(sqrt(norm));
  /* In EEVEE combined_tx, alpha encodes holdout (0.0 = opaque, 1.0 = holdout/transparent). */
  frag_out.out_color = float4(color, 0.0f);
}

}  // namespace eevee::rt_thickness

PipelineGraphic eevee_rt_thickness_debug(eevee::rt_thickness::debug_vert,
                                         eevee::rt_thickness::debug_frag);
