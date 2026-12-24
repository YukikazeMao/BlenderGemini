/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_material_interface.bsl.hh"

[[node]]
void node_output_outline(float4 line_color,
                         float line_alpha,
                         float line_width,
                         float depth_threshold,
                         float depth_threshold_range,
                         float depth_edge_width,
                         float normal_threshold,
                         float normal_threshold_range,
                         float normal_edge_width,
                         float outline_id,
                         float id_edge,
                         float id_edge_width,
                         float freestyle_edge,
                         [[resource_table]] KernelGlobals &kg,
                         ShadingData &sd,
                         Closure &dummy)
{
  dummy = CLOSURE_DEFAULT;
  line_color.a = saturate(line_color.a) * saturate(line_alpha);
  output_outline(kg,
                 sd,
                 line_color,
                 line_width,
                 depth_threshold,
                 depth_threshold_range,
                 depth_edge_width,
                 normal_threshold,
                 normal_threshold_range,
                 normal_edge_width,
                 outline_id,
                 id_edge > 0.5f,
                 id_edge_width,
                 freestyle_edge > 0.5f);
}
