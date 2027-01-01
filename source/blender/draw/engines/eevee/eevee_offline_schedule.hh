/* SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_pass.hh"
#include "GPU_debug.hh"

namespace blender::eevee {
class Instance;

/* Per animation and GPU context. No camera data or samples are shared by instances. */
struct OfflineSchedule {
  Instance *owner = nullptr;
  gpu::Shader *gate = nullptr, *classify = nullptr, *light[3] = {};
  gpu::StorageBuf *ledger = nullptr, *lists = nullptr;
  draw::DispatchIndirectBuf work[6];
  draw::DrawIndirectBuf draws[6];
  int3 sizes[6] = {};
  int last_frame = 0, age = 0, slots = 2;
  int width = 0, height = 0;
  const void *camera = nullptr;
  const void *scene_id = nullptr;
  bool committed = false, history = false, shadows = false, film = false;
  bool extent_error = false;
  bool tiled = false, reuse = false, initialized = false, audit = false;
  int classifications = 0;
  gpu::StorageBuf *fullscreen = nullptr;
  bool choose_tiles = false, prefer_tiles = false;
  int phase = 0, period = 32, stable_choices = 0;
  uint32_t tile_classes = 63, next_classes = 63;
  double probes[4] = {};
  uint32_t compact = 0, next_compact = 0;
  gpu::Shader *cull = nullptr;
  gpu::StorageBuf *page_map = nullptr;
  bool prune = false;
  gpu::Shader *resume = nullptr;
  bool compact_shadow = false;
  void resume_batch(gpu::StorageBuf *views, gpu::StorageBuf *tiles);
  uint64_t ticket = 0;
  int sample = 0, packet = 0;
  bool trace = false, measure = false;
  void mark(const char *label, bool lighting = false)
  {
    if (trace || (lighting && measure)) {
      GPU_offline_mark(label, ticket, last_frame, sample, trace);
    }
  }
  ~OfflineSchedule();
  void begin(Instance &inst, const void *cam, int w, int h);
  bool finish(Instance &inst);
  void dispatch(draw::PassSimple::Sub &sub, int kind, int3 size);
  void generate(gpu::StorageBuf *stats, gpu::StorageBuf *clear, int batch, int count, int capacity);
  bool lighting(int count);
  void build_lists(gpu::Texture *header);
};

/* Independent of the raster movie scheduler. A ticket identifies one recorded
 * RT projection, even when multiple views share a frame or a queue submission.
 * Recording uses the existing delayed timestamp pools, never a fence per pass. */
class RTProjectionTrace {
  Instance *owner_ = nullptr;
  RTProjectionTrace *previous_ = nullptr;
  uint64_t ticket_ = 0;
  int frame_ = 0, sample_ = 0;
  const char *label_ = nullptr;
  double last_ = 0.0;
  void finish_host_span();
 public:
  explicit RTProjectionTrace(Instance &inst);
  ~RTProjectionTrace();
  void record(const char *label);
  bool owns(const Instance &inst) const { return owner_ == &inst; }
  uint64_t ticket() const { return ticket_; }
};

extern thread_local RTProjectionTrace *active_rt_projection;
inline void rt_mark(Instance &inst, const char *label)
{
  if (active_rt_projection && active_rt_projection->owns(inst)) {
    active_rt_projection->record(label);
  }
}

extern thread_local OfflineSchedule *active_offline;
inline OfflineSchedule *offline_schedule(Instance &inst)
{
  return active_offline && active_offline->owner == &inst ? active_offline : nullptr;
}
inline void offline_mark(Instance &inst, const char *label)
{
  if (auto *s = offline_schedule(inst)) {
    s->mark(label);
  }
  else {
    rt_mark(inst, label);
  }
}
}  // namespace blender::eevee
