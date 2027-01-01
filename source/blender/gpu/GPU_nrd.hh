/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
#include <cstdint>

/* The optional backend receives borrowed Vulkan handles, no Blender objects.
 * Submit synchronously through the host to respect the shared queue lock. */
struct EEVEE_NRDFRAME {
  uint32_t abi, width, height, reset, trace;
  float distance, view[16], projection[16], jitter[2];
  void *device, *physical, *raw, *guide, *links;
  uint32_t queue_family;
  uint32_t kind, layer, layers, enhanced;
  float light[3];
  int (*submit)(void *cmd, void *fence);
};


/* Optional v3 dispatch controls. The v2 frame and exported symbols retain
 * their exact layout for earlier runtime packages. */
struct EEVEE_NRD_JOB {
  uint32_t abi;
  uint32_t independent;
  int32_t frame;
  uint32_t sample;
  uint64_t ticket;
};
#ifndef NRD_EXTERNAL_MODULE
#  include <memory>
namespace blender::gpu {
class Texture;
bool nrd_filter(std::shared_ptr<void> &session,
                 EEVEE_NRDFRAME &frame,
                 Texture *raw, Texture *guide, Texture *links,
                 const EEVEE_NRD_JOB &job);
/** Drain only the session's own fences, release borrowed image views and
 * reset temporal state. A v2-only module cannot be cached across frames. */
bool nrd_retire(std::shared_ptr<void> &session);
}
#endif
