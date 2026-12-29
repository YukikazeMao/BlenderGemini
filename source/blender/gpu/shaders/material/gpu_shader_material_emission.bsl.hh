/* SPDX-FileCopyrightText: 2019-2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"

[[node]]
void node_emission(float4 color,
                   float strength,
                   float indirect_strength,
                   float weight,
                   KernelGlobals &kg,
                   ShadingData &sd,
                   Closure &result)
{
  color = max(color, float4(0.0f));
  strength = max(strength, 0.0f);
  float env_scale = (sd.ray_type == RAY_TYPE_CAMERA) ? 1.0f : clamp(indirect_strength, 0.0f, 10.0f);

  ClosureEmission emission_data;
  emission_data.emission = color.rgb * (strength * env_scale * weight);

  result = closure_eval(kg, sd, emission_data);
}
