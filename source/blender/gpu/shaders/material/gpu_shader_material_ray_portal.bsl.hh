/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"

[[node]]
void node_bsdf_ray_portal(float4 color,
                          float3 position,
                          float3 direction,
                          float weight,
                          [[resource_table]] KernelGlobals &kg,
                          ShadingData &sd,
                          Closure &result)
{
  ClosureEmission emission_data;
  emission_data.emission = node_ray_portal_sample_impl(kg, sd, position, direction) *
                           color.rgb * weight;

  result = closure_eval(kg, sd, emission_data);
}
