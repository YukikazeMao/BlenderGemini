/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
#include <stdint.h>

/* Win64. The v1 ABI holds the queue mutex for the external call. */
struct EeveeOptixFrame {
  uint32_t abi, width, height, family;
  void *physical, *device, *queue;
  void *images[6]; /* HDR, world normal, diffuse, specular, velocity, linear depth */
  void *output;
  float jitter_x, jitter_y;
  uint32_t temporal, reset;
};

/* v2 keeps the v1 frame binary compatible. Called synchronously, only
 * during the run. A null submit_info requests exceptional queue drainage. */
struct EeveeOptixQueue {
  uint32_t abi;
  void *context;
  int (*submit)(void *context, const void *submit_info, void *fence);
};
