/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "BLI_rect.hh"
#include "BLI_path_utils.hh"
#include "BLI_time.hh"
#include <cstdio>

#include "BKE_report.hh"
#include "DNA_windowmanager_types.h"

#include "GPU_capabilities.hh"
#include "GPU_context.hh"
#include "GPU_nrd.hh"
#include "GPU_framebuffer.hh"
#include "GPU_state.hh"

#include "ED_screen.hh"
#include "ED_view3d.hh"

#include "DRW_render.hh"

#include "RE_pipeline.h"

#include "eevee_engine.h" /* Own include. */

#include "draw_view_data.hh"

#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include "GPU_compute.hh"
#include "BKE_global.hh"
#include <mutex>
#include <atomic>
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"
#include "gpu_shader_create_info.hh"
#include "engines/eevee_hwrt/hwrt_engine.hh"
#include "engines/eevee_hwrt/hwrt_film.hh"
#include "engines/eevee_hwrt/hwrt_film_sequence.hh"

namespace blender {

namespace eevee {

DrawEngine *Engine::create_instance()
{
  return new Instance();
}

/* The offline variants have the same device lifetime as the static EEVEE shaders.
 * Keep compiled programs across still and animation renders, never scene buffers. */
static gpu::Shader *offline_light[3] = {};
static std::mutex offline_mutex;

void Engine::free_static()
{
  for (auto &sh : offline_light) {
    if (sh) {
      GPU_shader_free(sh);
      sh = nullptr;
    }
  }
  Film::free_oidn_cache();
  ShaderModule::module_free();
}

}  // namespace eevee

using namespace blender::eevee;

namespace eevee {
thread_local OfflineSchedule *active_offline = nullptr;

OfflineSchedule::~OfflineSchedule()
{
  for (auto *sh : {gate, classify, resume, cull}) {
    if (sh) {
      GPU_shader_free(sh);
    }
  }
  if (fullscreen) {
    GPU_storagebuf_free(fullscreen);
  }
  if (lists) {
    GPU_storagebuf_free(lists);
  }
  if (ledger) {
    GPU_storagebuf_free(ledger);
  }
}

static gpu::Shader *shadow_scheduler()
{
  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(1, 1, 1);
  info.storage_buf(0, Qualifier::read, "uint", "vsm_stats[]");
  info.storage_buf(1, Qualifier::read_write, "uint", "ledger[]");
  info.storage_buf(2, Qualifier::write, "uint4", "active_maps[]");
  info.storage_buf(3, Qualifier::write, "uint4", "retired_maps[]");
  info.storage_buf(4, Qualifier::write, "uint4", "single_cmd[]");
  info.storage_buf(5, Qualifier::write, "uint4", "views_cmd[]");
  info.storage_buf(6, Qualifier::write, "uint4", "clips_cmd[]");
  info.storage_buf(7, Qualifier::write, "uint4", "bounds_cmd[]");
  info.storage_buf(8, Qualifier::write, "uint4", "clear_cmd[]");
  for (auto name : {"trace_sample", "batch_id", "packet_count", "capacity", "page_limit", "maps_len",
                    "retired_len", "clips_len", "bounds_len"})
  {
    info.push_constant(gpu::shader::Type::int_t, name);
  }
  info.compute_source_generated = R"GLSL(
void main()
{
  uint demand = vsm_stats[4];
  bool enabled = batch_id == 0 || demand > uint(capacity);
  if (batch_id != 0) {
    if (trace_sample >= 0 && trace_sample < 16 && batch_id <= 2) {
      uint slot = 24u + uint(trace_sample) * 6u + uint(batch_id - 1) * 3u;
      ledger[slot] += demand;
      ledger[slot + 1u] += vsm_stats[0];
      ledger[slot + 2u] += vsm_stats[1];
      ledger[120u + uint(trace_sample) * 2u + uint(batch_id - 1)] += vsm_stats[3];
    }
    ledger[0] = max(ledger[0], demand);
    ledger[1] = max(ledger[1], max(vsm_stats[0], vsm_stats[5]));
    if (vsm_stats[0] > uint(page_limit)) { ledger[2] = 1u; }
  }
  if (batch_id == packet_count) {
    if (enabled) { ledger[3] = 1u; }
    return;
  }
  ledger[4] += uint(enabled);
  ledger[5] += 1u;
  uint run = uint(enabled);
  active_maps[0] = uvec4(run, 1, maps_len, 0);
  retired_maps[0] = uvec4(run, 1, retired_len, 0);
  single_cmd[0] = uvec4(run, 1, 1, 0);
  views_cmd[0] = uvec4(run, 1, capacity, 0);
  clips_cmd[0] = uvec4(run * uint(clips_len), 1, 1, 0);
  bounds_cmd[0] = uvec4(run * uint(bounds_len), 1, 1, 0);
  clear_cmd[0] = uvec4(0, 1, 1, 0);
}
)GLSL";
  return GPU_shader_create_from_info_python(reinterpret_cast<GPUShaderCreateInfo *>(&info));
}

/* Conservative occupancy cull after native linking and frustum tests. Each
 * workgroup owns a view. A 32-bit row is enough for a 32x32 page viewport. */
static gpu::Shader *page_culler()
{
  static_assert(sizeof(ObjectBounds) == 5 * sizeof(float4));
  static_assert(offsetof(ObjectBounds, bounding_sphere) == 4 * sizeof(float4));
  static_assert(offsetof(ViewMatrices, viewmat) == 0);
  static_assert(SHADOW_TILEMAP_LOD0_LEN == 1024);
  static_assert(sizeof(ViewMatrices) == 16 * sizeof(float4));
  static_assert(offsetof(ViewMatrices, winmat) == 8 * sizeof(float4));
  static_assert(offsetof(ShadowRenderView, viewport_index) == sizeof(uint));
  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(128, 1, 1);
  info.storage_buf(0, Qualifier::read, "float4", "corners[]");
  info.storage_buf(1, Qualifier::read_write, "uint", "seen[]");
  info.storage_buf(2, Qualifier::read, "uint", "views[]");
  info.storage_buf(3, Qualifier::read, "uint", "page_map[]");
  info.storage_buf(4, Qualifier::read, "float4", "matrices[]");
  info.storage_buf(5, Qualifier::read_write, "uint", "totals[]");
  info.push_constant(gpu::shader::Type::int_t, "object_count");
  info.push_constant(gpu::shader::Type::int_t, "audit_cull");
  info.typedef_source_generated = "shared uint rows[32]; shared uint live_count;";
  info.compute_source_generated = R"GLSL(
void main()
{
  uint v = gl_WorkGroupID.x;
  uint lane = gl_LocalInvocationIndex;
  uint base = v * 16u;
  /* Decode aliases exactly as in shadow_viewport_level. */
  uint slot = views[v * 12u + 1u];
  uint level = (slot == 10u || slot == 11u) ? 3u : (slot <= 5u ? slot : 5u);
  if (slot >= 15u || level < 2u || matrices[base+8u].x == 0.0) { return; }
  uint n = 1u << level;
  if (lane < 32u) { rows[lane] = 0u; }
  if (lane == 0u) { live_count = 0u; }
  barrier();
  for (uint tile = lane; tile < n*n; tile += 128u) {
    uint x = tile & (n - 1u), y = tile >> level;
    if (page_map[v*1024u+y*32u+x] != 0xffffffffu) {
      atomicOr(rows[y], 1u << x);
      atomicAdd(live_count, 1u);
    }
  }
  barrier();
  if (live_count == 0u || live_count == n*n) { return; }
  mat4 vp = mat4(matrices[base+8u], matrices[base+9u], matrices[base+10u], matrices[base+11u]) *
            mat4(matrices[base], matrices[base+1u], matrices[base+2u], matrices[base+3u]);
  uint bit = 1u << (v & 31u);
  for (uint ob = lane; ob < uint(object_count); ob += 128u) {
    uint index = ob * 2u + v / 32u;
    if ((atomicOr(seen[index], 0u) & bit) == 0u) { continue; }
    uint b = ob*5u;
    if (!(corners[b+4u].w >= 0.0)) { continue; }
    vec4 origin = vp * vec4(corners[b].xyz, 1.0);
    vec4 dx = vp * vec4(corners[b+1u].xyz, 0.0);
    vec4 dy = vp * vec4(corners[b+2u].xyz, 0.0);
    vec4 dz = vp * vec4(corners[b+3u].xyz, 0.0);
    vec2 lo = vec2(1.0), hi = vec2(-1.0);
    bool uncertain = false;
    for (uint k = 0u; k < 8u; ++k) {
      vec4 p = origin + float(k&1u)*dx + float((k>>1u)&1u)*dy + float(k>>2u)*dz;
      if (!(p.w > 0.0001) || any(isnan(p)) || any(isinf(p))) {
        uncertain = true;
        break;
      }
      vec2 xy = p.xy / p.w;
      lo = min(lo, xy);
      hi = max(hi, xy);
    }
    /* Keep extreme projections on the normal path. */
    if (uncertain || any(greaterThan(abs(lo), vec2(64.0))) ||
        any(greaterThan(abs(hi), vec2(64.0)))) { continue; }
    /* Keep a two-texel guard and both possible framebuffer Y conventions.
     * Intersections of the eye plane and invalid bounds remain untouched. */
    float guard_px = 2.0 / 256.0;
    vec2 sz = vec2(float(n));
    uvec2 a = uvec2(clamp((lo*0.5+0.5)*sz-guard_px, vec2(0.0), sz-1.0));
    uvec2 z = uvec2(clamp((hi*0.5+0.5)*sz+guard_px, vec2(0.0), sz-1.0));
    uint range_x = (0xffffffffu << a.x) & (0xffffffffu >> (31u-z.x));
    uint hit = 0u;
    for (uint y = a.y; y <= z.y; y++) {
      hit |= (rows[y] | rows[n-1u-y]) & range_x;
      if (hit != 0u) { break; }
    }
    if (audit_cull != 0) { atomicAdd(totals[22], 1u); }
    if (hit == 0u) {
      atomicAnd(seen[index], ~bit);
      if (audit_cull != 0) { atomicAdd(totals[23], 1u); }
    }
  }
}
)GLSL";
  return GPU_shader_create_from_info_python(reinterpret_cast<GPUShaderCreateInfo *>(&info));
}


void OfflineSchedule::begin(Instance &inst, const void *cam, int w, int h)
{
  owner = &inst;
  static std::atomic<uint64_t> next_ticket{1};
  ticket = next_ticket++;
  trace = BLI_getenv("EEVEE_PASS_TRACE") != nullptr;
  sample = 0;
  audit = BLI_getenv("EEVEE_SCHEDULE_AUDIT") != nullptr;
  history = committed && last_frame + 1 == inst.scene->r.cfra && camera == cam &&
            scene_id == inst.scene && w == width && h == height && !BLI_getenv("EEVEE_NO_HISTORY");
  committed = false;
  if (width != w || height != h) {
    if (lists) {
      GPU_storagebuf_free(lists);
      lists = nullptr;
    }
    width = w;
    height = h;
  }
  camera = cam;
  scene_id = inst.scene;
  last_frame = inst.scene->r.cfra;
  classifications = 0;
  tiled = false;
  /* Native stencil lighting owns the fullscreen path. Diagnostic tiling
   * rebuilds its lists from the current frame only. */
  measure = false;
  choose_tiles = inst.film.enabled_passes_get() == EEVEE_RENDER_PASS_COMBINED &&
                 BLI_getenv("EEVEE_FORCE_TILES") && !BLI_getenv("EEVEE_FORCE_FULL");
  initialized = false;
  reuse = false;
  compact = 0;
  tile_classes = 63;
  if (!history) {
    slots = 2;
  }
  if (BLI_getenv("EEVEE_FORCE_ONE_PACKET")) {
    slots = 1;
  }
  if (!ledger) {
    ledger = GPU_storagebuf_create_ex(152 * sizeof(uint), nullptr, GPU_USAGE_DEVICE_ONLY, "Offline.Ledger");
  }
  GPU_storagebuf_clear_to_zero(ledger);
  extent_error = false;
  film = false;
  shadows = !BLI_getenv("EEVEE_NO_GPU_SHADOW") && !BLI_getenv("EEVEE_SERIAL_VSM");
  if (shadows && !gate) {
    gate = shadow_scheduler();
  }
  shadows &= gate != nullptr;
  compact_shadow = shadows && !BLI_getenv("EEVEE_VSM_REPEAT_SETUP") &&
                   SHADOW_TILEMAP_RES == 32 && SHADOW_VIEW_MAX == 64;
  if (compact_shadow && !resume) {
    using namespace gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(128, 1, 1);
    info.storage_buf(0, Qualifier::read, "uint", "prior_views[]");
    info.storage_buf(1, Qualifier::read_write, "uint", "page_flags[]");
    /* No receiver tagging, caster changes or clip shifts between packets.
     * Each completed view owns exactly one disjoint map/LOD range. */
    info.compute_source_generated = R"GLSL(
void main()
{
  uint v = gl_WorkGroupID.z * 12u;
  uint lod = prior_views[v + 5u];
  uint len = 1024u >> (2u * lod);
  uint first = prior_views[v + 4u] + (4096u - 4u*len) / 3u;
  for (uint i = gl_LocalInvocationIndex; i < len; i += 128u) {
    uint flags = page_flags[first + i];
    if ((flags & 0x40000000u) != 0u) {
      page_flags[first + i] = flags & ~0x60000000u;
    }
  }
}
)GLSL";
    resume = GPU_shader_create_from_info_python(reinterpret_cast<GPUShaderCreateInfo *>(&info));
  }
  compact_shadow &= resume != nullptr;
  /* Only use the mask with the offline Vulkan page layout. The actual atlas
   * fan-out is known after sync and gates dispatch in ShadowModule. */
  prune = shadows && !inst.is_hwrt_engine && !inst.ddgi_active() &&
          GPU_multi_viewport_support() && SHADOW_VIEW_MAX == 64 &&
          SHADOW_TILEMAP_RES == 32 && SHADOW_PAGE_LOD == 8 && !BLI_getenv("EEVEE_NO_PAGE_CULL");
  if (prune && !cull) {
    cull = page_culler();
  }
  prune &= cull != nullptr;
}

void OfflineSchedule::resume_batch(gpu::StorageBuf *views, gpu::StorageBuf *tiles)
{
  static_assert(sizeof(ShadowRenderView) == 12 * sizeof(uint));
  static_assert(offsetof(ShadowRenderView, tilemap_tiles_index) == 4 * sizeof(uint));
  static_assert(offsetof(ShadowRenderView, tilemap_lod) == 5 * sizeof(uint));
  static_assert((SHADOW_IS_RENDERED | SHADOW_DO_UPDATE) == 0x60000000u);
  /* work[3] dispatches zero groups unless all prior views were issued. */
  GPU_shader_bind(resume);
  GPU_storagebuf_bind(views, 0);
  GPU_storagebuf_bind(tiles, 1);
  GPU_compute_dispatch_indirect(resume, work[3]);
  GPU_storagebuf_unbind(tiles);
  GPU_storagebuf_unbind(views);
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
}

void OfflineSchedule::dispatch(draw::PassSimple::Sub &sub, int kind, int3 size)
{
  sizes[kind] = size;
  sub.dispatch(work[kind]);
}

void OfflineSchedule::generate(gpu::StorageBuf *stats,
                               gpu::StorageBuf *clear,
                               int batch,
                               int count,
                               int capacity)
{
  static_assert(offsetof(ShadowStatistics, view_needed_count) == 4 * sizeof(uint));
  static_assert(offsetof(ShadowStatistics, peak_page_used_count) == 5 * sizeof(uint));
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  GPU_shader_bind(gate);
  GPU_shader_uniform_1i(gate, "trace_sample", trace ? sample - 1 : -1);
  GPU_shader_uniform_1i(gate, "batch_id", batch);
  GPU_shader_uniform_1i(gate, "packet_count", count);
  GPU_shader_uniform_1i(gate, "capacity", SHADOW_VIEW_MAX);
  GPU_shader_uniform_1i(gate, "page_limit", capacity);
  GPU_shader_uniform_1i(gate, "maps_len", sizes[0].z);
  GPU_shader_uniform_1i(gate, "retired_len", sizes[1].z);
  GPU_shader_uniform_1i(gate, "clips_len", sizes[4].x);
  GPU_shader_uniform_1i(gate, "bounds_len", sizes[5].x);
  gpu::StorageBuf *bufs[] = {stats, ledger, work[0], work[1], work[2], work[3], work[4], work[5], clear};
  for (int i = 0; i < 9; i++) {
    GPU_storagebuf_bind(bufs[i], i);
  }
  GPU_compute_dispatch(gate, 1, 1, 1);
  GPU_shader_unbind();
  for (auto *buf : bufs) {
    GPU_storagebuf_unbind(buf);
  }
  GPU_memory_barrier(GPU_BARRIER_COMMAND | GPU_BARRIER_SHADER_STORAGE);
}

bool OfflineSchedule::finish(Instance &inst)
{
  uint result[152] = {};
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  GPU_storagebuf_sync_to_host(ledger);
  GPU_storagebuf_read(ledger, result);
  if (trace) {
    for (int s = 0; s < std::min(sample, 16); s++) {
      const uint *v = result + 24 + s * 6;
      std::fprintf(stderr, "P8Pages ticket=%llu sample=%d rendered1=%u rendered2=%u\n",
                   (unsigned long long)ticket, s + 1, result[120 + 2 * s], result[121 + 2 * s]);
      std::fprintf(stderr, "PageTrace ticket=%llu sample=%d first=%u used=%u dirty=%u second=%u used2=%u dirty2=%u\n",
                   (unsigned long long)ticket, s + 1, v[0], v[1], v[2], v[3], v[4], v[5]);
    }
  }
  if (audit) {
    std::fprintf(stderr, "Sparse ticket=%llu enabled=%d resume=%d tested=%u rejected=%u\n",
                 (unsigned long long)ticket, int(prune), int(compact_shadow), result[22], result[23]);
  }
  if (audit || result[2] || result[3]) {
    std::fprintf(stderr, "Schedule frame=%d history=%d shadows=%d slots=%d peak=%u pages=%u "
                 "pressure=%u overflow=%u active=%u recorded=%u tiled=%d passes=%d reuse=%d "
                 "added=%u retained=%u total=%u\n",
                 inst.scene->r.cfra, int(history), int(shadows), slots, result[0], result[1],
                 result[2], result[3], result[4], result[5], int(tiled), classifications,
                 int(reuse), result[6], result[7], result[8]);
  }
  slots = std::max(2, int((result[0] + SHADOW_VIEW_MAX - 1) / SHADOW_VIEW_MAX));
  return !extent_error && !result[2] && !result[3];
}

/* The fragment shader, specialization constants, stencil and G-buffer are unchanged.
 * Each list is a conservative union for a short window. A newly visible class is
 * inserted in the same sample. An obsolete entry only fails the stencil test. */
static gpu::Shader *tile_vertex(int index)
{
  using namespace gpu::shader;
  const char *names[] = {"eevee_deferred_light_single", "eevee_deferred_light_double",
                         "eevee_deferred_light_triple"};
  auto *base = GPU_shader_create_info_get(names[index]);
  if (!base) {
    return nullptr;
  }
  ShaderCreateInfo ci = *reinterpret_cast<const ShaderCreateInfo *>(base);
  for (const auto &res : ci.resources_get_all_()) {
    if (res.bind_type == ShaderCreateInfo::Resource::STORAGE_BUFFER && res.slot == 7) {
      return nullptr;
    }
  }
  ci.storage_buf(7, Qualifier::read, "uint", "work_tiles[]");
  ci.pass_resources_.last().info_name = "OfflineTiles";
  ci.vertex_source_ = "gpu_shader_python_vert.glsl";
  ci.vertex_entry_fn_ = "main";
  ci.generated_sources.append({"gpu_shader_python_vert.glsl", {}, R"GLSL(
CREATE_INFO_RES_PASS_OfflineTiles
void main()
{
  uint vertex = uint(gl_VertexID);
  if (work_tiles[0] == 0u) {
    vec2 uv = vec2((vertex & 1u) << 1u, vertex & 2u);
    eevee_deferred_VertOut_screen_uv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, -1.0, 1.0);
    return;
  }
  uint tile = work_tiles[4u + vertex / 6u];
  uvec2 origin = uvec2(tile % work_tiles[2], tile / work_tiles[2]) * 16u;
  uint k = vertex % 6u;
  uint corner = k < 3u ? k : (k == 3u ? 2u : k == 4u ? 1u : 3u);
  uvec2 p = origin + uvec2(corner & 1u, corner >> 1u) * 16u;
  vec2 uv = vec2(p) / vec2(work_tiles[0], work_tiles[1]);
  eevee_deferred_VertOut_screen_uv = uv;
  gl_Position = vec4(uv * 2.0 - 1.0, -1.0, 1.0);
}
)GLSL"});
  return GPU_shader_create_from_info(reinterpret_cast<GPUShaderCreateInfo *>(&ci));
}

bool OfflineSchedule::lighting(int count)
{
  tiled = false;
  if (!choose_tiles || count <= 0 || width < 1 || height < 1 || width > 16384 ||
      height > 16384 ||
      BLI_getenv("EEVEE_NO_LIGHT_TILES"))
  {
    return false;
  }
  for (int i = 0; i < count; i++) {
    if (!light[i]) {
      std::lock_guard lock(offline_mutex);
      if (!offline_light[i]) {
        offline_light[i] = tile_vertex(i);
      }
      light[i] = offline_light[i];
      if (!light[i]) {
        return false;
      }
    }
  }
  if (!classify) {
    using namespace gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16, 1);
    info.sampler(0, ImageType::Uint2DArray, "tile_header");
    info.storage_buf(0, Qualifier::read_write, "uint", "work_tiles[]");
    info.storage_buf(1, Qualifier::read_write, "uint", "ledger[]");
    const char *cmds[] = {"cmd0[]", "cmd1[]", "cmd2[]", "cmd3[]", "cmd4[]", "cmd5[]"};
    for (int i = 0; i < 6; i++) {
      info.storage_buf(2 + i, Qualifier::read_write, "uint", cmds[i]);
    }
    info.push_constant(gpu::shader::Type::int_t, "audit_tiles");
    info.push_constant(gpu::shader::Type::int_t, "rebuild");
    info.typedef_source_generated = "shared uint mask_bits;";
    info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  ivec2 extent = textureSize(tile_header, 0).xy;
  uint lane = gl_LocalInvocationIndex;
  uint nx = uint((extent.x + 15) / 16);
  uint n = nx * uint((extent.y + 15) / 16);
  uint id = gl_WorkGroupID.y * nx + gl_WorkGroupID.x;
  if (lane == 0u) { mask_bits = 0u; }
  barrier();
  if (all(lessThan(p, extent))) {
    uint h = texelFetch(tile_header, ivec3(p, 0), 0).x;
    uint count = uint((h & 15u) != 0u) + uint((h & 240u) != 0u) + uint((h & 3840u) != 0u);
    if (count > 0u) {
      uint key = count - 1u + (((h & 0x888u) != 0u) ? 3u : 0u);
      atomicOr(mask_bits, 1u << key);
    }
  }
  barrier();
  if (lane != 0u) { return; }
  uint prev = work_tiles[4u + 6u*n + id] & ~uint(rebuild);
  if (rebuild != 0) {
    work_tiles[4u + 6u*n + id] = prev;
  }
  uint add_bits = mask_bits & ~prev;
  if (id == 0u) {
    work_tiles[0] = uint(extent.x);
    work_tiles[1] = uint(extent.y);
    work_tiles[2] = nx;
    cmd0[1]=1u; cmd1[1]=1u; cmd2[1]=1u; cmd3[1]=1u; cmd4[1]=1u; cmd5[1]=1u;
    cmd0[2]=0u; cmd1[2]=6u*n; cmd2[2]=12u*n; cmd3[2]=18u*n; cmd4[2]=24u*n; cmd5[2]=30u*n;
  }
  /* Sample the current support once per frame. There is no per-sample readback. */
  if (audit_tiles >= 2) {
    uint obsolete = prev & ~mask_bits;
    for (uint k = 0u; k < 6u; ++k) {
      if ((obsolete & (1u << k)) != 0u) { atomicAdd(ledger[10u+k], 1u); }
      if ((mask_bits & (1u << k)) != 0u) { atomicAdd(ledger[16u+k], 1u); }
    }
  }
  if ((audit_tiles & 1) != 0) {
    atomicAdd(ledger[6], uint(bitCount(add_bits)));
    atomicAdd(ledger[7], uint(bitCount(mask_bits & prev)));
    atomicAdd(ledger[8], uint(bitCount(prev | mask_bits)));
  }
  if (add_bits == 0u) { return; }
  work_tiles[4u + 6u*n + id] = prev | mask_bits;
  for (uint k = 0u; k < 6u; ++k) {
    if ((add_bits & (1u << k)) == 0u) { continue; }
    uint slot = 0u;
    switch (k) {
      case 0u: slot = atomicAdd(cmd0[0], 6u); break;
      case 1u: slot = atomicAdd(cmd1[0], 6u); break;
      case 2u: slot = atomicAdd(cmd2[0], 6u); break;
      case 3u: slot = atomicAdd(cmd3[0], 6u); break;
      case 4u: slot = atomicAdd(cmd4[0], 6u); break;
      case 5u: slot = atomicAdd(cmd5[0], 6u); break;
    }
    work_tiles[4u + n*k + slot/6u] = id;
  }
}
)GLSL";
    classify = GPU_shader_create_from_info_python(reinterpret_cast<GPUShaderCreateInfo *>(&info));
  }
  if (!classify) {
    return false;
  }
  if (!lists) {
    const size_t n = ((width + 15) / 16) * ((height + 15) / 16);
    lists = GPU_storagebuf_create_ex((4 + 7 * ((n + 3) & ~size_t(3))) * sizeof(uint),
                                     nullptr, GPU_USAGE_DEVICE_ONLY, "Offline.LightTiles");
  }
  if (!fullscreen) {
    fullscreen = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DEVICE_ONLY, "Offline.Full");
    if (fullscreen) {
      GPU_storagebuf_clear_to_zero(fullscreen);
    }
  }
  const bool ready = fullscreen && lists;
  tiled = ready && choose_tiles;
  return ready;
}

void OfflineSchedule::build_lists(gpu::Texture *header)
{
  if (!header || width != GPU_texture_width(header) || height != GPU_texture_height(header)) {
    /* An auxiliary view at a different resolution cannot index these lists. */
    extent_error = true;
    for (auto &cmd : draws) {
      GPU_storagebuf_clear_to_zero(cmd);
    }
    GPU_memory_barrier(GPU_BARRIER_COMMAND);
    return;
  }
  if (!initialized) {
    GPU_storagebuf_clear_to_zero(lists);
    for (auto &cmd : draws) {
      GPU_storagebuf_clear_to_zero(cmd);
    }
    initialized = true;
  }
  else if (classifications == 0 && compact) {
    for (int k = 0; k < 6; ++k) {
      if (compact & (1u << k)) {
        GPU_storagebuf_clear_to_zero(draws[k]);
      }
    }
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
  GPU_shader_bind(classify);
  GPU_shader_uniform_1i(classify, "audit_tiles", int(audit) + (classifications == 7 ? 2 : 0));
  GPU_shader_uniform_1i(classify, "rebuild", classifications == 0 ? int(compact) : 0);
  GPU_texture_bind(header, 0);
  GPU_storagebuf_bind(lists, 0);
  GPU_storagebuf_bind(ledger, 1);
  for (int i = 0; i < 6; i++) {
    GPU_storagebuf_bind(draws[i], i + 2);
  }
  GPU_compute_dispatch(classify, (width + 15) / 16, (height + 15) / 16, 1);
  GPU_shader_unbind();
  GPU_texture_unbind(header);
  GPU_storagebuf_unbind(lists);
  GPU_storagebuf_unbind(ledger);
  for (auto &cmd : draws) {
    GPU_storagebuf_unbind(cmd);
  }
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND);
  classifications++;
}



class FilmReadback;
std::shared_ptr<FilmReadback> &film_readback_cache(RenderEngine &engine);
}  // namespace eevee

struct EEVEEFrameCache final : RenderEngineFrameCache {
  std::unique_ptr<OfflineSchedule> schedule;
  std::shared_ptr<FilmReadback> film_readback;
  draw::Texture shadow_atlas{"shadow_atlas_tx_"};
  GPUContext *context = nullptr;
  bool hwrt = false;
  std::unique_ptr<FilmSequence> sequence;
  std::shared_ptr<RTSceneModule::FilmGeometry> film_geometry;
  std::array<std::shared_ptr<void>, 2> nrd_workspace;
  int2 nrd_extent = int2(0);
};

std::shared_ptr<FilmReadback> &eevee::film_readback_cache(RenderEngine &engine)
{
  return static_cast<EEVEEFrameCache *>(engine.frame_cache)->film_readback;
}

void eevee::render_to_image(RenderEngine *engine, Depsgraph *depsgraph, const bool hwrt)
{
  Instance *instance = nullptr;
  const bool trace = hwrt ? eevee::hwrt::film_options().trace :
                            BLI_getenv("BLENDER_EEVEE_FILM_LOG") != nullptr;
  const double start = trace ? BLI_time_now_seconds() : 0.0;
  double setup = start, drawn = start;

  auto render_view = [&](RenderEngine *engine, RenderLayer *layer, bool retry) {
    if (hwrt && !eevee_hwrt::supported()) {
      RE_engine_report(engine, RPT_ERROR, eevee_hwrt::unsupported_message);
      RE_engine_set_error_message(engine, eevee_hwrt::unsupported_message);
      return;
    }
    Render *render = engine->re;
    Object *camera_original_ob = RE_GetCamera(engine->re);
    const char *viewname = RE_GetActiveRenderView(engine->re);
    int size[2] = {engine->resolution_x, engine->resolution_y};

    /* Avoid leaking in the case of multiview. (see #145743) */
    delete instance;
    /* WORKAROUND: Fails if created in the parent scope. Must be because of lack of active
     * `DRWContext`. To be revisited. */
    instance = new Instance(hwrt);
    instance->light_retry = retry;
    instance->track_invalid_light = !hwrt && !(engine->flag & RE_ENGINE_PREVIEW) &&
                                    GPU_backend_get_type() == GPU_BACKEND_VULKAN;

    /* Only reuse backing storage. Page mappings, visibility and sampling history stay
     * local to each new instance. The shadow module checks size and format on init. */
    EEVEEFrameCache *cache = nullptr;
    if ((engine->flag & RE_ENGINE_ANIMATION) && GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
        engine->depsgraph && GPU_mem_stats_supported())
    {
      if (!engine->frame_cache) {
        engine->frame_cache = new EEVEEFrameCache();
      }
      cache = static_cast<EEVEEFrameCache *>(engine->frame_cache);
      if (cache->hwrt == hwrt && cache->context == GPU_context_active_get()) {
        instance->shadows.swap_atlas(cache->shadow_atlas);
      }
      else {
        cache->schedule.reset();
        cache->film_readback.reset();
        cache->shadow_atlas.free();
        cache->sequence.reset();
        cache->film_geometry.reset();
        cache->context = GPU_context_active_get();
        cache->nrd_workspace = {};
        cache->nrd_extent = int2(0);
        cache->hwrt = hwrt;
      }
    }

    rctf view_rect;
    rcti rect;
    RE_GetViewPlane(render, &view_rect, &rect);
    rcti visible_rect = rect;

    instance->init(size, &rect, &visible_rect, engine, depsgraph, camera_original_ob, layer);
    if (hwrt && cache && eevee::hwrt::film_options().stage >= 6 &&
        eevee::hwrt::film_options().sequence_render)
    {
      if (!cache->sequence) {
        cache->sequence = std::make_unique<FilmSequence>();
      }
      instance->film.sequence_attach(cache->sequence.get(), viewname);
    }
    if (hwrt && cache &&
        !(engine->flag & RE_ENGINE_PREVIEW) && !instance->camera.is_panoramic() &&
        !(instance->scene->r.scemode & R_MULTIVIEW) && !(instance->scene->r.mode & R_MBLUR) &&
        eevee::hwrt::Options::flag("BLENDER_HWRT_FILM_RESIDENT", true))
    {
      instance->rt_scene.film_begin(cache->film_geometry);
    }
    else if (cache) {
      cache->film_geometry.reset();
    }
    if (cache) {
      const int2 size = instance->film.render_extent_get();
      const bool reusable = hwrt && instance->film.quality_output() &&
                            !instance->camera.is_panoramic() &&
                            !(instance->scene->r.scemode & R_MULTIVIEW) &&
                            !(instance->scene->r.mode & R_MBLUR) &&
                            eevee::hwrt::Options::flag("BLENDER_HWRT_NRD_RESIDENT", true);
      if (!reusable || size != cache->nrd_extent) {
        cache->nrd_workspace = {};
      }
      cache->nrd_extent = size;
      if (reusable) {
        instance->film_nrd = cache->nrd_workspace.data();
      }
    }
    setup = trace ? BLI_time_now_seconds() : start;
    OfflineSchedule *previous = active_offline;
    active_offline = nullptr;
    /* A background still must warm the exact variants used by animation. */
    std::unique_ptr<OfflineSchedule> local;
    if ((cache || G.background) && GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
        !hwrt && !retry && !(engine->flag & RE_ENGINE_PREVIEW) &&
        !instance->ddgi_active() && !instance->camera.is_panoramic() &&
        !instance->film.raster_active() && !(instance->scene->r.scemode & R_MULTIVIEW) &&
        /* Only shadow scheduling and light feedback are shared. Film readback
         * keeps its own stricter eligibility test for the Combined fast path. */
        (instance->film.enabled_passes_get() & EEVEE_RENDER_PASS_COMBINED) &&
        !(uint(instance->film.enabled_passes_get()) &
          ~uint(EEVEE_RENDER_PASS_COMBINED | EEVEE_RENDER_PASS_DEPTH |
                EEVEE_RENDER_PASS_VOLUME_LIGHT)) &&
        instance->view_layer->aovs.is_empty() && !BLI_getenv("EEVEE_NO_OFFLINE_SCHEDULE"))
    {
      auto &schedule = cache ? cache->schedule : local;
      if (!schedule) {
        schedule = std::make_unique<OfflineSchedule>();
      }
      const int2 extent = instance->film.render_extent_get();
      active_offline = schedule.get();
      active_offline->begin(*instance, camera_original_ob, extent.x, extent.y);
    }
    else if (cache && cache->schedule) {
      cache->schedule->committed = false;
    }
    instance->render_frame(engine, layer, viewname);
    active_offline = previous;
    drawn = trace ? BLI_time_now_seconds() : start;
    /* Any early return, including a cancelled frame, leaves an open transaction.
     * Never present that generation as the preceding output frame. */
    instance->film.raster_finish(false);
    if (instance->film.sequence_requested()) {
      instance->film.sequence_finish(false);
    }

    if (cache) {
      /* Leave room for compositing on memory-constrained devices. */
      int total_kib, free_kib;
      GPU_mem_stats_get(&total_kib, &free_kib);
      if (instance->film_nrd) {
        /* Return only an empty allocation. A failed, interrupted or
         * unsupported session follows the normal per-view release path. */
        instance->film_nrd = nullptr;
        const bool commit = instance->sampling.finished() && !instance->retry_invalid_light &&
                            total_kib > 0 && free_kib > total_kib / 8 &&
                            !RE_engine_test_break(engine);
        int kept = 0;
        for (auto &workspace : cache->nrd_workspace) {
          if (commit && gpu::nrd_retire(workspace)) {
            ++kept;
          }
          else {
            workspace.reset();
          }
        }
        if (trace) {
          std::fprintf(stderr, "FilmNRD frame=%d retained=%d commit=%d\n",
                       instance->scene->r.cfra, kept, int(commit));
        }
      }
      if (!instance->retry_invalid_light && total_kib > 0 && free_kib > total_kib / 8) {
        instance->shadows.swap_atlas(cache->shadow_atlas);
        if (cache->film_geometry && instance->sampling.finished() &&
            !RE_engine_test_break(engine))
        {
          instance->rt_scene.film_publish();
        }
        else {
          cache->film_geometry.reset();
        }
      }
      else {
        cache->film_geometry.reset();
        cache->schedule.reset();
        cache->film_readback.reset();
      }
    }
  };

  auto eevee_render_to_image = [&](RenderEngine *engine, RenderLayer *layer, const rcti /*rect*/) {
    render_view(engine, layer, false);
    /* Rebuild the affected view before the compositor and file output. Do not advance
     * the scene or run animation callbacks twice. */
    if (!hwrt && instance && instance->retry_invalid_light && !RE_engine_test_break(engine)) {
      render_view(engine, layer, true);
    }
  };

  auto eevee_store_metadata = [&](RenderResult *render_result) {
    if (instance) {
      instance->store_metadata(render_result);
    }
  };

  DRW_render_to_image(engine, depsgraph, eevee_render_to_image, eevee_store_metadata);

  delete instance;

  /* The instance owns large atlases that outlive DRW_render_to_image's last submission.
   * Hand their released references to the submission thread before the next frame. */
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    GPU_flush();
  }
  if (trace) {
    std::fprintf(stderr, hwrt ? "FilmHost setup=%.4f draw=%.4f teardown=%.4f\n" :
                               "RasterHost setup=%.4f draw=%.4f teardown=%.4f\n",
                 1e3 * (setup - start), 1e3 * (drawn - setup),
                 1e3 * (BLI_time_now_seconds() - drawn));
  }
}

static void eevee_render(RenderEngine *engine, Depsgraph *depsgraph)
{
  eevee::render_to_image(engine, depsgraph, false);
}

static void eevee_render_update_passes(RenderEngine *engine, Scene *scene, ViewLayer *view_layer)
{
  Instance::update_passes(engine, scene, view_layer);
}

RenderEngineType DRW_engine_viewport_eevee_type = {
    /*next*/ nullptr,
    /*prev*/ nullptr,
    /*idname*/ "BLENDER_EEVEE",
    /*name*/ N_("EEVEE"),
    /*flag*/ RE_INTERNAL | RE_USE_PREVIEW | RE_USE_STEREO_VIEWPORT | RE_USE_GPU_CONTEXT,
    /*update*/ nullptr,
    /*render*/ &eevee_render,
    /*render_frame_finish*/ nullptr,
    /*draw*/ nullptr,
    /*bake*/ nullptr,
    /*view_update*/ nullptr,
    /*view_draw*/ nullptr,
    /*view_pause*/ nullptr,
    /*view_resume*/ nullptr,
    /*update_script_node*/ nullptr,
    /*update_render_passes*/ &eevee_render_update_passes,
    /*update_custom_camera*/ nullptr,
    /*rna_ext*/
    {
        /*data*/ nullptr,
        /*srna*/ nullptr,
        /*call*/ nullptr,
    },
};

}  // namespace blender
