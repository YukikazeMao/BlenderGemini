/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_defines.hh"
#include "eevee_portal_shared.hh"

namespace eevee {

struct PortalRenderData {
  [[storage(PORTAL_BUF_SLOT, read)]] const PortalData (&portal_buf)[];
  [[sampler(PORTAL_RADIANCE_TEX_SLOT)]] sampler2DArray portal_tx;

  int select_portal(uint resource_id, float3 query_origin) const
  {
    int fallback_index = -1;
    float best_dist_sqr = 1e30f;

    for (int i = 0; i < PORTAL_MAX; i++) {
      PortalData pd = portal_buf[i];
      if (pd.layer_id < 0) {
        break;
      }
      if (resource_id != 0u && pd.source_resource_id == resource_id) {
        return i;
      }
      float3 diff = float3(pd.origin) - query_origin;
      float d_sqr = dot(diff, diff);
      if (d_sqr < best_dist_sqr) {
        best_dist_sqr = d_sqr;
        fallback_index = i;
      }
    }
    return fallback_index;
  }
};

}  // namespace eevee
