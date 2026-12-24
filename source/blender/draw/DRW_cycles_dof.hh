/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"

namespace blender {

struct Depsgraph;
struct Object;
struct Scene;

namespace gpu {
class Texture;
}

struct CyclesEEVEEDOFHandle;

/**
 * Pure native EEVEE DepthOfField takeover parameters for Cycles.
 * Reads all bokeh/stylized DOF settings directly from `scene->eevee` and `camera_object->data`.
 */
struct CyclesEEVEEDOFParams {
  Scene *scene = nullptr;
  Object *camera_object = nullptr;
  Depsgraph *depsgraph = nullptr;

  /* Full viewport size and Cycles rendered tile rectangle inside the viewport (in pixels). */
  int2 viewport_size = int2(0);
  int2 tile_offset = int2(0);
  int2 tile_size = int2(0);

  /* Input/output GPU textures (all matching `tex_extent`). */
  gpu::Texture *input_color_tx = nullptr;
  gpu::Texture *linear_depth_tx = nullptr;
  gpu::Texture *output_color_tx = nullptr;
};

CyclesEEVEEDOFHandle *DRW_eevee_cycles_dof_create();
bool DRW_eevee_cycles_dof_apply(CyclesEEVEEDOFHandle *handle, const CyclesEEVEEDOFParams &params);
void DRW_eevee_cycles_dof_free(CyclesEEVEEDOFHandle *handle);

}  // namespace blender
