/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_set.hh"
#include "engines/eevee/eevee_film.hh"

namespace blender::eevee {

/* Owned by the animation job and destroyed in the engine's GPU context.
 * No Instance, dependency graph, external texture pool or evaluated ID is kept. */
struct FilmSequence {
  struct Frame {
    uint64_t objects = 0;
    uint64_t config = 0;
    int64_t image_changeset = -1;
    uint scene = 0;
    uint camera = 0;
    uint layer = 0;
    uint eye = 0;
    int frame = 0;
    int2 extent = int2(0);
    int2 offset = int2(0);
    int border = 0;
    int samples = 0;
    float exposure = 0;
    float4x4 camera_vp = float4x4::identity();
    float4x4 window = float4x4::identity();
    float4 z = float4(0.0f);
    float3 origin = float3(0.0f);
  } previous, pending;
  draw::Texture color[2], geometry[2], foreground, counters;
  Set<uint> checked_materials;
  Set<uint> checked_images;
  int bank = 0;
  int last_commit = 0;
  bool valid = false;
  bool captured = false;
  bool written = false;
  bool foreground_active = false;
  uint reject = 0;
  uint reset = 0;
  uint accepted = 0;
  uint candidates = 0;
  size_t bytes = 0;
};

}  // namespace blender::eevee
