/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cstdio>

#include "BLI_path_utils.hh"
#include "GPU_capabilities.hh"
#include "GPU_debug.hh"
#include "GPU_state.hh"
#include "engines/eevee/eevee_instance.hh"

namespace blender::eevee {

void RayTraceBuffer::ReflectionCache::release()
{
  if (table && (flags & 2)) {
    std::fprintf(stderr, "HWRTCacheFree slots=%d bytes=%llu\n", slots, (unsigned long long)bytes);
  }
  table.reset();
  report.reset();
  slots = 0;
  mode = 0;
  flags = 0;
  sequence = 0;
  bytes = 0;
  camera = nullptr;
}

bool RayTraceBuffer::ReflectionCache::prepare(Instance &inst,
                                              View &view,
                                              int2 tracing_res,
                                              int2 full_res,
                                              int trace_options)
{
  const SceneHWRT &cfg = inst.scene->hwrt;
  const int requested = cfg.cache_mode;
  if (requested < 1 || requested > 4) {
    release();
    return false;
  }
  const int capacity = ELEM(requested, 2, 4) ? 1 << 20 : 1 << 18;
  const size_t pixels = size_t(tracing_res.x) * tracing_res.y;
  /* 8 words of read-only history, one winner index per slot, 7 words per
   * traced pixel, 16 event counters and a separate small host-readable report. */
  constexpr size_t report_bytes = 32 * sizeof(uint);
  constexpr size_t limit = 64 * 1024 * 1024;
  const size_t words = 16 + 9 * size_t(capacity) + 7 * pixels;
  const size_t storage = ((words + 3) / 4) * sizeof(uint4);
  const size_t total = storage + report_bytes;
  static const bool diagnostic = BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS") != nullptr;
  static const bool simulate = diagnostic && BLI_getenv("BLENDER_HWRT_TEST_CACHE_UNAVAILABLE");
  auto unavailable = [&](int why) {
    release();
    if (fallback != why) {
      std::fprintf(stderr, "HWRTCacheFallback reason=%d bytes=%llu budget=%llu uncached=1\n",
                   why, (unsigned long long)total, (unsigned long long)limit);
    }
    fallback = why;
    inst.info_append_i18n("Reflection cache unavailable. Using uncached ray traced GI");
    return false;
  };
  if (simulate || !GPU_ray_query_support() || GPU_max_shader_storage_buffer_bindings() < 16 ||
      GPU_max_compute_shader_storage_blocks() < 16 || GPU_max_work_group_count(0) < capacity / 64)
  {
    return unavailable(1);
  }
  if (pixels < 1 || pixels > (1u << 22) || total > limit || storage > GPU_max_storage_buffer_size()) {
    return unavailable(2);
  }
  if (!inst.shaders.static_shader_get(HWRT_REFLECTION_CACHED) ||
      !inst.shaders.static_shader_get(HWRT_CACHE_RESOLVE))
  {
    return unavailable(3);
  }
  const bool resized = !table || capacity != slots || size != tracing_res;
  if (resized) {
    release();
    if (GPU_mem_stats_supported()) {
      int device = 0, available = 0;
      GPU_mem_stats_get(&device, &available);
      if (device > 0 && (available <= 0 || size_t(available) * 1024 < total + limit)) {
        return unavailable(4);
      }
    }
    table.reset(GPU_storagebuf_create_ex(storage, nullptr, GPU_USAGE_DEVICE_ONLY, "HWRTRadiance"));
    report.reset(GPU_storagebuf_create_ex(report_bytes, nullptr, GPU_USAGE_DYNAMIC, "HWRTReport"));
    if (!table || !report) {
      return unavailable(4);
    }
    slots = capacity;
    size = tracing_res;
    bytes = total;
  }
  fallback = 0;
  const int current = inst.scene->r.cfra;
  const Object *view_camera = inst.camera_orig_object ? inst.camera_orig_object : inst.scene->camera;
  const float grid = std::clamp(cfg.cache_spacing, 0.03125f, 1.0f);
  const uint64_t layout = inst.rt_scene.surface_version();
  const uint64_t radiance = inst.rt_scene.radiance_version();
  const uint64_t world = inst.world.environment_version();
  const float4x4 &pose = view.viewinv();
  /* Reject reordered indices, transforms, deformation, topology or material
   * replacement before any readers. Full keys are compared inside this epoch. */
  int reason = 0;
  if (resized || extent != full_res) {
    reason |= 1;
  }
  if (geometry != layout) {
    reason |= 2;
  }
  if (lighting != radiance || environment != world) {
    reason |= 4;
  }
  if (camera != view_camera || (current != frame && current != frame + 1) ||
      math::distance(previous.location(), pose.location()) > 0.75f ||
      math::dot(previous.z_axis(), pose.z_axis()) < 0.94f || inst.is_transforming)
  {
    reason |= 8;
  }
  if (mode != requested || spacing != grid || samples != cfg.gi_samples ||
      distance != cfg.gi_distance || clamp != cfg.gi_clamp || options != trace_options)
  {
    reason |= 16;
  }
  /* Both generation stamps are eight bits. Never interpret an old stamp after wrap. */
  if (sequence >= 255 || (!inst.is_viewport() && inst.sampling.sample_index() <= 1)) {
    reason |= 32;
  }
  if (reason) {
    GPU_storagebuf_clear_to_zero(table.get());
    sequence = 0;
  }
  sequence++;
  extent = full_res;
  flags = (requested > 2 ? 1 : 0) | (diagnostic ? 2 : 0);
  mode = requested;
  options = trace_options;
  samples = cfg.gi_samples;
  spacing = grid;
  distance = cfg.gi_distance;
  clamp = cfg.gi_clamp;
  lighting = radiance;
  geometry = layout;
  environment = world;
  frame = current;
  camera = view_camera;
  previous = pose;
  if (diagnostic) {
    GPU_storagebuf_clear_to_zero(report.get());
    std::fprintf(stderr,
                 "HWRTCache mode=%d slots=%d bytes=%llu frame=%d sequence=%d reset=%d "
                 "geometry=%llu lighting=%llu environment=%llu\n",
                 mode, slots, (unsigned long long)bytes, frame, sequence, reason,
                 (unsigned long long)geometry, (unsigned long long)lighting,
                 (unsigned long long)environment);
  }
  return true;
}

void RayTraceBuffer::ReflectionCache::bind(PassSimple &pass)
{
  pass.bind_ssbo("cache_words", table.get());
  pass.push_constant("cache_sequence", sequence);
  pass.push_constant("cache_slots", slots);
  pass.push_constant("cache_flags", flags);
}

void RayTraceBuffer::ReflectionCache::resolve(Instance &inst)
{
  GPU_debug_group_begin("HWRT Reflection Cache");
  PassSimple pass("HWRT.Cache.Resolve");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(inst.shaders.static_shader_get(HWRT_CACHE_RESOLVE));
  bind(pass);
  pass.bind_ssbo("cache_report", report.get());
  pass.push_constant("cache_pixels", size.x * size.y);
  pass.dispatch(int3(slots / 64, 1, 1));
  pass.barrier(GPU_BARRIER_SHADER_STORAGE);
  inst.manager->submit(pass);
  if (flags & 2) {
    uint v[32] = {};
    GPU_storagebuf_read(report.get(), v);
    std::fprintf(stderr,
                 "HWRTCacheStats other=%u sharp=%u short_ray=%u outside=%u cold=%u conflict=%u "
                 "old=%u normal=%u cone=%u uncertain=%u refresh=%u reused=%u fresh=%u "
                 "observed=%u duplicate=%u updated=%u merged=%u age=%u confidence=%u "
                 "ready=%u corrupt=%u\n",
                 v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
                 v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21]);
  }
  GPU_debug_group_end();
}

}  // namespace blender::eevee
