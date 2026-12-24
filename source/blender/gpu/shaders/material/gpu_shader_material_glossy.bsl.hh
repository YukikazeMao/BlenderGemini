/* SPDX-FileCopyrightText: 2019-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"
#include "gpu_shader_material_open_pbr_util.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"

[[node]]
void node_bsdf_glossy(float4 color,
                      float roughness,
                      float anisotropy,
                      float rotation,
                      float3 N,
                      float3 T,
                      float weight,
                      const float do_multiscatter,
                      [[resource_table]] KernelGlobals &kg,
                      ShadingData &sd,
                      Closure &result)
{
  color = max(color, float4(0.0f));
  roughness = saturate(roughness);
  N = safe_normalize(N);
  const float clamped_aniso = clamp(anisotropy, -0.99f, 0.99f);

  float3 V = coordinate_impl(kg, sd, sd.P, sd.N).incoming;
  float NV = dot(N, V);

  float3 brdf = brdf_lut(kg, color.rgb, color.rgb, NV, roughness, do_multiscatter != 0.0f);

  ClosureReflection reflection_data;
  reflection_data.color = weight * brdf;
  reflection_data.N = N;
  reflection_data.roughness = roughness;
  reflection_data.anisotropy = abs(clamped_aniso);
  reflection_data.tangent_angle = 0.0f;
  if (reflection_data.anisotropy > 1e-4f) {
    const float effective_rot = rotation + ((clamped_aniso < 0.0f) ? 0.25f : 0.0f);
    reflection_data.tangent_angle = openpbr_encode_tangent_angle(N, T, effective_rot);
  }

  result = closure_eval(kg, sd, reflection_data);
}
