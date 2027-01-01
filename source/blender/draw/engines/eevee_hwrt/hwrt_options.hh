/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <charconv>
#include <string_view>
#include "BLI_path_utils.hh"

namespace blender::eevee::hwrt {

/* Read the settings once, before creating any render passes. Never retain pointers to
 * the Windows BLI_getenv buffer. Unsupported overrides fail towards the existing path. */
struct Options {
  enum Maps { Legacy, Audit, Eligible };
  enum Filter { Combined, Off, PerLight };
  enum GI { Classic, Reblur, Relax };
  enum Direct { Current, Exact, Resample, Auto, VSM };
  static std::string_view read(const char *name)
  {
    const char *value = BLI_getenv(name);
    return value ? std::string_view(value) : std::string_view{};
  }
  static int integer(const char *name, int fallback, int low, int high)
  {
    auto v = read(name);
    if (v.empty()) {
      return fallback;
    }
    int result = 0;
    auto end = v.data() + v.size();
    const auto parsed = std::from_chars(v.data(), end, result);
    return parsed.ec == std::errc() && parsed.ptr == end && result >= low && result <= high ?
               result : fallback;
  }
  static bool flag(const char *name, bool fallback)
  {
    return integer(name, int(fallback), 0, 1) != 0;
  }
  int stage = integer("BLENDER_HWRT_U", 0, 0, 3);
  /* Rotate transport samples only. The Film sequence and saved scene stay unchanged. */
  int seed = integer("BLENDER_HWRT_TEST_SEED", 0, 0, 65535);
  bool spatial = flag("BLENDER_HWRT_DENOISE_SPATIAL", true);
  bool temporal = flag("BLENDER_HWRT_DENOISE_HISTORY", true);
  bool outliers = flag("BLENDER_HWRT_DENOISE_OUTLIERS", true);
  Maps maps = Legacy;
  /** Resolve from the evaluated scene, never cache a scene's choice in process-global options.
   * Explicit test overrides remain usable for controlled comparisons. */
  bool maps_override = false;
  Maps map_policy(int scene_policy) const
  {
    if (maps_override || scene_policy == 0) {
      return maps;
    }
    return scene_policy == 1 ? Eligible : scene_policy == 2 ? Audit : Legacy;
  }
  /** Activate shadow consumers as a group, without enabling U-stage GI, DI,
   * reconstruction or Film experiments. Never inherit another scene's policy. */
  bool extended_shadows(int scene_policy) const
  {
    return stage >= 2 || ((scene_policy == 1 || scene_policy == 2) &&
                          map_policy(scene_policy) != Legacy);
  }
  Filter filter = Combined;
  GI gi = Classic;
  Direct direct = Current;
  bool fast = flag("BLENDER_HWRT_DENOISE_FAST", true);
  bool fix = flag("BLENDER_HWRT_DENOISE_FIX", true);
  bool strict = flag("BLENDER_HWRT_DENOISE_STRICT_RESET", false);
  int directional = integer("BLENDER_HWRT_DENOISE_SH", 0, 0, 2);
  int normal_filter = integer("BLENDER_HWRT_DENOISE_NORMAL", 0, 0, 3);
  int budget = integer("BLENDER_HWRT_TEST_BUDGET_MIB", 1024, 0, 65536);
  bool stats = flag("BLENDER_EEVEE_RT_STATS", false);
  Options()
  {
    auto v = read("BLENDER_HWRT_VSM_POLICY");
    maps_override = !v.empty();
    maps = v == "audit" ? Audit : (v == "eligible" || (stage && v.empty())) ? Eligible : Legacy;
    v = read("BLENDER_HWRT_SHADOW_FILTER");
    filter = v == "off" ? Off : (v == "per_light" || (stage && v.empty())) ? PerLight : Combined;
    v = read("BLENDER_HWRT_DENOISE");
    gi = stage >= 3 && v == "relax" ? Relax : (v == "reblur" || (stage && v.empty())) ? Reblur : Classic;
    v = read("BLENDER_HWRT_SHADOW_ROUTE");
    direct = v == "exact" ? Exact : v == "di" ? Resample : v == "auto" ? Auto :
             v == "vsm" ? VSM : Current;
  }
};
inline const Options &options()
{
  static const Options value;
  return value;
}
}  // namespace blender::eevee::hwrt
