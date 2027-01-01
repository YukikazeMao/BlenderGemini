/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "hwrt_options.hh"

namespace blender::eevee::hwrt {

/* Immutable overrides only for the experimental build. Keep the U transport and
 * Film switches independent so it is possible to measure either layer alone. */
struct FilmOptions {
  /* Old stage 0/1/2 no longer select the EEVEE integrator. */
  int stage = Options::integer("BLENDER_HWRT_FILM", 3, 3, 6);
  bool trace = Options::flag("BLENDER_HWRT_FILM_TRACE", false);
  bool camera = Options::flag("BLENDER_HWRT_FILM_CAMERA", true);
  bool domains = Options::flag("BLENDER_HWRT_FILM_DOMAINS", true);
  bool receivers = Options::flag("BLENDER_HWRT_FILM_RECEIVERS", true);
  bool response = Options::flag("BLENDER_HWRT_FILM_RESPONSE", true);
  int quality = Options::integer("BLENDER_HWRT_FILM_QUALITY", 1, 0, 4);
  int target = Options::integer("BLENDER_HWRT_FILM_FPS", 45, 15, 240);
  int reflected = Options::integer("BLENDER_HWRT_FILM_MIRROR", -1, -1, 4);
  int group = Options::integer("BLENDER_HWRT_FILM_GROUP", 0, 0, 4);
  bool full_surface = Options::flag("BLENDER_HWRT_FILM_FULL_SURFACE", false);
  bool sequence_render = Options::flag("BLENDER_HWRT_FILM_ANIMATION", false);
  bool frame_seed = Options::flag("BLENDER_HWRT_FILM_ROTATE", false);
  bool light_history = Options::flag("BLENDER_HWRT_FILM_LIGHT_HISTORY", true);
  bool sequence_log = Options::flag("BLENDER_HWRT_FILM_ANIM_LOG", false);
  bool sequence_audit = Options::flag("BLENDER_HWRT_FILM_ANIM_STATS", false);
  int history = Options::integer("BLENDER_HWRT_FILM_AGE", 12, 1, 32);
  int handoff = Options::integer("BLENDER_HWRT_FILM_HANDOFF", 2, 0, 2);
  bool reactive = Options::flag("BLENDER_HWRT_FILM_REACTIVE", true);
  bool detail = Options::flag("BLENDER_HWRT_FILM_DETAIL", true);
  bool dilate = Options::flag("BLENDER_HWRT_FILM_DILATE", true);
  bool clip = Options::flag("BLENDER_HWRT_FILM_CLIP", true);
  bool neighbor = Options::flag("BLENDER_HWRT_FILM_NEIGHBOR", true);
  bool visibility = Options::flag("BLENDER_HWRT_FILM_VISIBILITY", true);
  bool modern_gather = Options::flag("BLENDER_HWRT_GATHER", true);
  bool independent = Options::flag("BLENDER_HWRT_INDEPENDENT_CAPTURE", true);
  bool diagnostics = Options::flag("BLENDER_HWRT_FILM_SIGNALS", false);
  bool audit = Options::flag("BLENDER_HWRT_FILM_AUDIT", false);
  bool cross = Options::flag("BLENDER_HWRT_FILM_CROSS", false);
  int dump = Options::integer("BLENDER_HWRT_FILM_DUMP", 0, 0, 1024);
  int budget = Options::integer("BLENDER_HWRT_FILM_MIB", 256, 0, 4096);
  bool guided = Options::flag("BLENDER_HWRT_FILM_REFLECT", true);
  bool shadow = Options::flag("BLENDER_HWRT_FILM_SHADOW", true);
  int sequence = Options::integer("BLENDER_HWRT_FILM_SEQUENCE", 0, 0, 2);
  int phase = Options::integer("BLENDER_HWRT_FILM_PHASE", 0, 0, 32);
  int scale = Options::integer("BLENDER_HWRT_FILM_PERCENT", 100, 50, 100);
  bool scale_test = Options::flag("BLENDER_HWRT_FILM_SCALE_PROBE", false);
};
inline const FilmOptions &film_options()
{
  static const FilmOptions value;
  return value;
}

}  // namespace blender::eevee::hwrt
