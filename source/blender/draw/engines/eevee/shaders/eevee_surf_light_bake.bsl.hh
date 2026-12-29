/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Bake a Light's shader node tree into a 2D cookie texture layer.
 */
#pragma once

#include "eevee_attributes_world_lib.bsl.hh" /* IWYU pragma: export */
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_nodetree_frag_lib.bsl.hh"
#include "eevee_pipeline.bsl.hh"
#include "eevee_surf_common.bsl.hh"
#include "gpu_shader_math_constants.bsl.hh"

float4 closure_to_rgba_light_bake(KernelGlobals &kg, ShadingData &sd, Closure /*cl*/)
{
  float3 transmittance = sd.transmittance;
  closure_weights_reset(kg, sd, 0.0f);
  return float4(0.0f, 0.0f, 0.0f, saturate(1.0f - average(transmittance)));
}

namespace eevee {

struct SurfLightBake {
  [[push_constant]] int light_bake_type;
  [[push_constant]] float light_bake_spot_tan;
  [[push_constant]] int light_bake_res;
};

struct SurfLightBakeFragOut {
  [[frag_color(0)]] float4 cookie;
};

[[fragment]]
void surf_light_bake([[resource_table]] KernelGlobals &kg,
                     [[resource_table]] PipelineConstants &pipe,
                     [[resource_table]] SurfLightBake &srt,
                     [[resource_table]] const Uniform &uni,
                     [[resource_table]] const draw::View &views,
                     [[frag_coord]] const float4 frag_co,
                     [[in]] const VertOutCommon &interp,
                     [[out]] SurfLightBakeFragOut &frag_out,
                     [[front_facing]] const bool front_face)
{
  const ViewMatrices view = views.get(0);

  ShadingData sd = init_globals(pipe, uni, interp, view, front_face, frag_co);

  float2 uv = clamp(frag_co.xy / float(max(srt.light_bake_res, 1)), 0.0f, 1.0f);
  float3 local_dir = float3(0.0f, 0.0f, -1.0f);

  if (srt.light_bake_type == 0) {
    /* Spot light: inverse of proj = (ldir.xy / -ldir.z) / spot_tan; uv = proj * 0.5 + 0.5 */
    float2 proj = (uv * 2.0f - 1.0f) * max(srt.light_bake_spot_tan, 1e-4f);
    local_dir = normalize(float3(proj.x, proj.y, -1.0f));
  }
  else if (srt.light_bake_type == 1) {
    /* Point light: inverse of spherical u = atan(y,x)/(2*pi)+0.5, v = acos(z)/pi */
    float phi = (uv.x - 0.5f) * (2.0f * EEVEE_PI);
    float theta = uv.y * EEVEE_PI;
    float sin_t = sin(theta);
    local_dir = float3(sin_t * cos(phi), sin_t * sin(phi), cos(theta));
  }
  else {
    /* Area / Sun light */
    float2 proj = uv * 2.0f - 1.0f;
    local_dir = normalize(float3(proj.x, proj.y, -1.0f));
  }

  /* Match Cycles light texture coordinate conventions:
   * TexCoord -> Reflection = coords.reflect = sd.N (pipe.is_world == true)
   * TexCoord -> Normal / Generated / Object = local_dir
   */
  sd.N = local_dir;
  sd.Ng = local_dir;
  sd.P = float3(uv, 0.0f);
  attrib_load(WorldPoint{float3(uv, 0.0f), float3(uv, 0.0f)});
  sd.P = local_dir;
  sd.ray_type = RAY_TYPE_CAMERA;

  nodetree_surface(kg, sd, 0.0f);

  float3 col = colorspace::safe_color(sd.emission);
  col = colorspace::brightness_clamp_max(max(col, float3(0.0f)), 65504.0f);
  frag_out.cookie = float4(col, 1.0f);
}
}  // namespace eevee
