/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "BLI_fileops.hh"

#include "GPU_debug.hh"
#include "GPU_state.hh"
#include "GPU_nrd.hh"
#include "engines/eevee/eevee_instance.hh"
#include "engines/eevee/eevee_offline_schedule.hh"
#include "hwrt_film.hh"
#include "hwrt_options.hh"

namespace blender::eevee {

using Format = gpu::TextureFormat;
static constexpr auto u_usage = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

static void dispatch_u(Instance &inst, View &view, PassSimple &pass, int2 extent, int layers = 1)
{
  pass.dispatch(int3(math::divide_ceil(extent, int2(8)), layers));
  inst.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
}

static int gi_sampler_key(const SceneHWRT &cfg)
{
  return cfg.gi_features | (cfg.gi_light_samples << 8) | (cfg.debug_mode << 12);
}

void RayTraceBuffer::Reconstruction::release()
{
  for (int i : {0, 1}) {
    geometry[i].free();
    virtual_hit[i].free();
    radiance[i].free();
    moments[i].free();
    direct[i].free();
    visibility[i].free();
  }
  spec_session.reset();
  shadow_sessions = {};
  spec_input.free();
  nrd_full = spec_written = false;
  virtual_stamp = virtual_bytes = 0;
  virtual_record = virtual_pair = false;
  virtual_scale = 0;
  sigma_history = 0;
  nrd_session.reset();
  nrd_active = nrd_failed = false;
  links.free();
  phase_tile.free();
  direct_active = direct_written = direct_ready = false;
  active = published = temporal = reuse = gi_ready = gi_written = shadow_written = false;
  directional = mode = bank = pending_slots = shadow_slots = layout = 0;
  size = int2(0);
}

void RayTraceBuffer::Reconstruction::begin(
    Instance &inst, View &view, int2 extent, bool use_gi, int slots, bool use_direct)
{
  using O = hwrt::Options;
  const auto &opt = hwrt::options();
  const SceneHWRT &cfg = inst.scene->hwrt;
  if (inst.film.ray_reconstruction()) {
    /* Never run the experimental reconstruction bank or NRD in front of RR. */
    release();
    return;
  }
  const bool unified = inst.use_rt_reconstruction();
  const auto requested_gi = unified ? (cfg.viewport_reconstruction >= 2 ? O::Relax : O::Reblur) :
                                      opt.gi;
  const bool gi = use_gi && requested_gi != O::Classic && !ELEM(cfg.gi_reconstruction, 1, 2) &&
                  cfg.debug_mode < 10 && !(cfg.raster.ray_tracing_options.denoise_stages &
                                            RAYTRACE_EEVEE_SKIP_DIFFUSE_FILTER);
  direct_active = use_direct && opt.stage >= 2 &&
                  hwrt::Options::flag("BLENDER_HWRT_DI_FILTER", true) &&
                  inst.shaders.static_shader_get(HWRT_U_DIRECT);
  direct_written = false;
  virtual_record = virtual_pair = false;
  if (!direct_active) {
    direct_ready = false;
    direct[0].free();
    direct[1].free();
  }
  const bool film_guide = (inst.film.temporal_geometry_requested() &&
                           inst.sampling.interactive_mode()) ||
                          (inst.film.sequence_requested() && inst.sampling.finished());
  /* Keep the geometry and RELAX history alive through the transition after
   * the third viewport sample. Rebuilding the entire NRD session on every
   * pause causes stalls and a discontinuity in flat regions. */
  const bool progressive_nrd = gi && unified && cfg.viewport_reconstruction >= 3 &&
                               cfg.gi_reconstruction == 0 && opt.temporal &&
                               hwrt::film_options().light_history;
  const bool specular = unified && inst.raytracing.wants_hwrt() &&
                        (inst.sampling.interactive_mode() || progressive_nrd);
  if ((!gi && !slots && !direct_active && !film_guide && !specular) ||
      !inst.lights.has_receiver_tokens()) {
    release();
    return;
  }
  const bool interactive = progressive_nrd || (inst.is_viewport() &&
                           !inst.is_viewport_image_render && inst.sampling.interactive_mode());
  const uint64_t px = uint64_t(extent.x) * uint64_t(extent.y);
  const uint64_t cap = (opt.stage || unified) ? inst.lights.filter_budget() : uint64_t(opt.budget) << 20;
  const int requested_slots = slots;
  /* Conservatively include both generations plus transient display, raw and
   * scratch signals. This is the reconstruction budget, not total device use. */
  int quality = gi ? int(requested_gi) : 0;
  directional = (quality && opt.stage >= 3) ? opt.directional : 0;
  auto bytes = [&]() -> uint64_t {
    return px * ((specular ? 24 : 0) + (interactive ? 40 : 16) + (directional ? 8 : 0) +
                 (quality ? (interactive ? 96 : 72) + (quality == O::Relax ? 16 : 0) : 0) +
                 (use_direct ? (interactive ? 88 : 48) : 0) +
                 slots * (interactive ? 32 : 24));
  };
  if (bytes() > cap && directional) {
    directional = 0;
    inst.info_append("硬件光追显存预算不足，已切换到 RGB 间接光");
  }
  if (bytes() > cap && quality == O::Relax) {
    quality = O::Reblur;
  }
  while (bytes() > cap && slots > 1) {
    --slots;
  }
  if (bytes() > cap && slots == 1 && quality != 0) {
    slots = 0;
  }
  if (bytes() > cap) {
    inst.info_append("硬件光追显存预算不足，已切换到兼容滤波并保留阴影");
    if (opt.stats) {
      std::fprintf(stderr, "HWRTGeom budget=0 required=%llu limit=%llu fallback=legacy\n",
                   (unsigned long long)bytes(), (unsigned long long)cap);
    }
    release();
    return;
  }
  if (quality != (gi ? int(requested_gi) : 0) || slots != requested_slots) {
    inst.info_append("已按显存预算降低滤波开销，其余灯光保留精确阴影");
    if (opt.stats) {
      std::fprintf(stderr, "HWRTDegrade gi=%d slots=%d requested=%d bytes=%llu cap=%llu\n",
                   quality, slots, requested_slots,
                   (unsigned long long)bytes(), (unsigned long long)cap);
    }
  }
  if (!quality) {
    for (int i : {0, 1}) {
      radiance[i].free();
      moments[i].free();
    }
    gi_ready = false;
  }
  const auto *camera_id = inst.camera_orig_object ? inst.camera_orig_object : inst.scene->camera;
  const int now = inst.scene->r.cfra;
  const float focal = std::abs(view.winmat()[1][1]);
  const bool request_nrd = progressive_nrd && quality == O::Relax;
  /* Per-pixel upper bound including private NRD Vulkan pools, guides and staging.
   * Downgrade the whole extension together if the per-view budget runs out. */
  const bool full = request_nrd && cfg.viewport_reconstruction == 4 &&
                    bytes() + px * (208ull + 48ull * slots) <= cap;
  if (request_nrd && cfg.viewport_reconstruction == 4 && !full) {
    inst.info_append("NRD 显存预算不足，镜面与阴影回退原生");
  }
  if (!request_nrd || size != extent || full != nrd_full) {
    shadow_sessions = {};
    sigma_history = 0;
    spec_session.reset();
    spec_input.free();
    nrd_session.reset();
    nrd_active = nrd_failed = false;
  }
  nrd_full = full;
  spec_written = false;
  for (int i = slots; i < 5; ++i) {
    shadow_sessions[i].reset();
  }
  const int new_layout = (int(full) << 29) | (int(request_nrd) << 26) | (int(unified) << 27) | quality | (directional << 4) | (cfg.gi_reconstruction << 8) |
                         (cfg.cache_mode << 12) | (cfg.shadow_samples << 20) |
                         (int(film_guide) << 28);
  local_change = !opt.strict && interactive && published &&
                 inst.rt_scene.changed_bounds(geometry_id, dirty_min, dirty_max);
  reset = uint(!published || !interactive || active) |
          (uint(size != extent || camera != camera_id || owner != &view) << 1u) |
          (uint(now != frame && now != frame + 1) << 2u) |
          /* Camera dirty flags describe a transition between frames. During a
           * still render they remain set even for subsequent jitter samples. */
          (uint((inst.is_viewport() || !request_nrd) &&
                (inst.camera.camera_changed() || inst.camera.overscan_changed() ||
                 inst.velocity.camera_changed_projection())) << 3u) |
          (uint(inst.is_transforming || (!local_change && geometry_id != inst.rt_scene.surface_version())) << 4u) |
          (uint(lights_id != inst.rt_scene.radiance_version()) << 5u) |
          (uint(sky_id != inst.world.environment_version()) << 6u) |
          (uint(new_layout != layout || gi_sampler != gi_sampler_key(cfg) || gi_samples != cfg.gi_samples ||
                distance != cfg.gi_distance || clamp != cfg.gi_clamp) << 7u) |
          (uint(focal < projection_scale * 0.75f || focal > projection_scale * 1.33334f ||
                math::dot(view.viewinv().z_axis(), -prev_depth.xyz()) < 0.90f ||
                math::distance(view.viewinv().location(), origin) > 2.0f) << 8u) |
          (uint(opt.strict && !inst.film.get_data().use_history) << 9u);
  if (!inst.is_viewport() && request_nrd && (now != frame || inst.sampling.sample_index() <= 1)) {
    reset |= 1u;
  }
  if (inst.is_viewport() && request_nrd && published && (reset & ((1u << 1u) | (1u << 2u) |
                                            (1u << 3u) | (1u << 7u) | (1u << 8u)))) {
    /* Do not reintroduce pre-cut colors in Film after RELAX restarted. */
    inst.film.invalidate_history();
    inst.uniform_data.data.push_update();
    if (opt.stats) {
      std::fprintf(stderr, "NRD_FILM_RESET frame=%d reason=%u\n", now, reset);
    }
  }
  active = true;
  temporal = interactive;
  published = false;
  mode = quality;
  pending_slots = slots;
  gi_written = shadow_written = false;
  size = extent;
  layout = new_layout;
  if (!interactive) {
    bank = 1;
  }
  const int2 old_extent = interactive ? size : int2(1);
  bool change = geometry[bank].ensure_2d(Format::UINT_32_32_32_32, old_extent, u_usage);
  change |= geometry[1 - bank].ensure_2d(Format::UINT_32_32_32_32, size, u_usage);
  change |= links.ensure_2d(Format::UINT_32_32, old_extent, u_usage);
  if (change) {
    reset |= 1024u;
  }
  reuse = reset == 0u;
  if (!geometry[bank].is_valid() || !geometry[1 - bank].is_valid() || !links.is_valid()) {
    inst.info_append("硬件光追历史缓冲分配失败，已恢复兼容滤波");
    release();
    return;
  }
  if (!inst.shaders.static_shader_get(HWRT_U_GEOM) ||
      (mode && (!inst.shaders.static_shader_get(HWRT_U_TEMPORAL) ||
                !inst.shaders.static_shader_get(mode == O::Relax && opt.spatial ? HWRT_U_RELAX : HWRT_U_BLUR))))
  {
    release();
    return;
  }
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_SHADER_IMAGE_ACCESS);
  PassSimple pass("HWRT.Geometry");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(inst.shaders.static_shader_get(HWRT_U_GEOM));
  pass.bind_resources(inst.gbuffer);
  inst.lights.bind_receiver_tokens(pass);
  pass.bind_texture("u_depth_tx", &inst.render_buffers.depth_tx);
  pass.bind_texture("u_motion_tx", &inst.render_buffers.vector_tx);
  pass.bind_texture("u_old_tx", &geometry[bank]);
  pass.bind_image("u_geom_img", &geometry[1 - bank]);
  pass.bind_image("u_links_img", &links);
  pass.push_constant("u_prev_vp", vp);
  pass.push_constant("u_prev_inverse", inverse);
  pass.push_constant("u_prev_depth", prev_depth);
  pass.push_constant("u_prev_z", prev_z);
  pass.push_constant("u_reuse", reuse);
  pass.push_constant("u_dirty", local_change);
  pass.push_constant("u_frame_motion", inst.is_viewport() || !request_nrd);
  pass.push_constant("u_covector", unified || film_guide);
  pass.push_constant("u_bbox_min", dirty_min);
  pass.push_constant("u_bbox_max", dirty_max);
  dispatch_u(inst, view, pass, size);
  if (opt.stats) {
    std::fprintf(stderr,
                 "HWRTGeom clock=%llu frame=%d sample=%llu viewport=%d temporal=%d "
                 "size=%dx%d mask=%u valid=%d gi=%d slots=%d local=%d bytes=%llu\n",
                 (unsigned long long)(last_draw + 1), now,
                 (unsigned long long)inst.sampling.sample_index(), int(inst.is_viewport()),
                 int(interactive), size.x, size.y, reset, int(reuse), mode, slots, int(local_change),
                 (unsigned long long)bytes());
  }
}

void RayTraceBuffer::Reconstruction::finish(Instance &inst, View &view)
{
  if (!active) {
    return;
  }
  active = false;
  ++last_draw;
  const auto &cfg = inst.scene->hwrt;
  camera = inst.camera_orig_object ? inst.camera_orig_object : inst.scene->camera;
  owner = &view;
  frame = inst.scene->r.cfra;
  geometry_id = inst.rt_scene.surface_version();
  lights_id = inst.rt_scene.radiance_version();
  sky_id = inst.world.environment_version();
  gi_sampler = gi_sampler_key(cfg);
  gi_samples = cfg.gi_samples;
  clamp = cfg.gi_clamp;
  distance = cfg.gi_distance;
  vp = view.persmat();
  inverse = view.viewinv() * view.wininv();
  const auto &m = view.viewmat();
  const auto &w = view.winmat();
  prev_depth = -float4(m[0][2], m[1][2], m[2][2], m[3][2]);
  prev_z = float4(-w[2][2], -w[2][3], w[3][2], w[3][3]);
  origin = view.viewinv().location();
  projection_scale = std::abs(w[1][1]);
  slot_keys = inst.lights.soft_keys();
  bank = 1 - bank;
  published = temporal;
  direct_ready = direct_written && temporal;
  gi_ready = gi_written && temporal;
  shadow_slots = shadow_written && temporal ? pending_slots : 0;
}

static void film_signal_probe(const Instance &inst, Texture &tex, const char *which);

bool RayTraceBuffer::Reconstruction::filter_nrd(
    Instance &inst, View &view, Texture &raw, std::shared_ptr<void> &session,
    int kind, int slot, bool restart)
{
  EEVEE_NRD_JOB job{};
  job.abi = sizeof(job);
  job.independent = kind < 2 && nrd_full && inst.film.quality_output() &&
                    hwrt::Options::flag("BLENDER_HWRT_NRD_OUTPUT", true);
  job.frame = inst.scene->r.cfra;
  job.sample = uint(inst.sampling.sample_index());
  if (active_rt_projection && active_rt_projection->owns(inst)) {
    job.ticket = active_rt_projection->ticket();
  }
  const bool resident = job.independent && inst.film_nrd != nullptr;
  if (resident && !session && inst.film_nrd[kind]) {
    session = std::move(inst.film_nrd[kind]);
    restart = true;
    if (hwrt::film_options().trace) {
      std::fprintf(stderr, "FilmNRDReuse frame=%d kind=%d sample=%u\n",
                   job.frame, kind, job.sample);
    }
  }
  EEVEE_NRDFRAME f{};
  f.width = size.x;
  f.height = size.y;
  f.distance = kind == 0 ? inst.scene->hwrt.gi_distance : 1.0f;
  f.reset = restart || !reuse;
  f.trace = hwrt::options().stats;
  f.enhanced = nrd_full;
  f.kind = kind;
  f.layer = slot;
  f.layers = kind == 2 ? pending_slots : 2;
  if (kind == 2) {
    const float3 dir = inst.lights.soft_direction(slot);
    for (int k = 0; k < 3; ++k) {
      f.light[k] = dir[k];
    }
  }
  /* The current raster projection includes sampling jitter. NRD takes
   * unjittered column-major matrices, [0,1] clip Z and top-down pixels. */
  const auto &projection = inst.camera.data_get().winmat;
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      f.view[4 * c + r] = view.viewmat()[c][r];
      f.projection[4 * c + r] = projection[c][r];
    }
    f.projection[4 * c + 2] = 0.5f * (projection[c][2] + projection[c][3]);
  }
  const int axis = view.is_persp() ? 2 : 3;
  for (int k = 0; k < 2; ++k) {
    float offset = (projection[axis][k] - view.winmat()[axis][k]) / projection[axis][3];
    f.jitter[k] = std::clamp(offset * size[k] * (k == 0 ? 0.5f : -0.5f), -0.5f, 0.5f);
  }
  const bool observe = kind == 1 && hwrt::film_options().trace &&
                       hwrt::Options::flag("BLENDER_HWRT_FILM_PROBE", false);
  if (observe) {
    film_signal_probe(inst, raw, "glossy");
  }
  /* This measures host bridge work. NRD records its own command buffer. */
  rt_mark(inst, kind == 0 ? "RT.NRD.DiffuseSubmit" : kind == 1 ?
                            "RT.NRD.SpecularSubmit" : "RT.NRD.ShadowSubmit");
  if (!gpu::nrd_filter(session, f, raw.gpu_texture(),
                       geometry[1 - bank].gpu_texture(), links.gpu_texture(), job)) {
    if (resident) {
      inst.film_nrd[kind].reset();
    }
    rt_mark(inst, "RT.NRD.Fallback");
    if (inst.rt_output.enabled) {
      ++inst.rt_output.failed;
    }
    session.reset();
    return false;
  }
  if (resident) {
    inst.film_nrd[kind] = session;
  }
  rt_mark(inst, "RT.NRD.Return");
  if (inst.rt_output.enabled && kind >= 0 && kind < 3) {
    auto &r = inst.rt_output;
    ++r.sdk[kind];
    if (kind < 2) {
      (kind == 0 ? r.diffuse : r.specular) |= r.bit;
      if (f.reset) {
        (kind == 0 ? r.diffuse_reset : r.specular_reset) |= r.bit;
      }
    }
  }
  if (kind != 2) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  if (observe) {
    film_signal_probe(inst, raw, "smooth");
  }
  return true;
}

static void film_signal_probe(const Instance &inst, Texture &tex, const char *which)
{
  const char *dir = BLI_getenv("BLENDER_HWRT_FILM_PATH");
  if (!dir || !dir[0] || !tex.is_valid() || !hwrt::film_options().trace) {
    return;
  }
  const int2 size = tex.size().xy();
  const size_t layer = size_t(size.x) * size.y * 4;
  if (layer > (64U << 20) || GPU_texture_layer_count(tex) != 2 ||
      GPU_texture_format(tex) != Format::SFLOAT_16_16_16_16)
  {
    return;
  }
  char leaf[112], path[FILE_MAX];
  std::snprintf(leaf, sizeof(leaf), "signal_%d_%03u_%s.bin", inst.scene->r.cfra,
                unsigned(inst.sampling.sample_index()), which);
  BLI_path_join(path, sizeof(path), dir, leaf);
  std::vector<uint16_t> data(layer * 2);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  GPU_texture_read(tex, GPU_DATA_HALF_FLOAT, 0, data.data());
  FILE *file = BLI_fopen(path, "wb");
  if (file && std::fwrite(data.data(), sizeof(uint16_t), layer, file) == layer) {
    std::fprintf(stderr, "FilmProbe stage=%s file=%s size=%dx%d\n", which, leaf, size.x, size.y);
  }
  else {
    std::fprintf(stderr, "FilmReadbackError %s\n", which);
  }
  if (file) {
    std::fclose(file);
  }
}

void RayTraceBuffer::Reconstruction::filter(Instance &inst, View &view, Texture &raw, int scale)
{
  const auto &opt = hwrt::options();
  constexpr auto format = Format::SFLOAT_16_16_16_16;
  const auto &film = hwrt::film_options();
  const bool progressive = inst.is_hwrt_engine && !inst.is_viewport() && !inst.is_baking() &&
                           inst.scene->hwrt.debug_mode == 0 && !inst.film.dlss_enabled() &&
                           inst.scene->hwrt.viewport_reconstruction == 4 &&
                           inst.sampling.sample_count() > 1;
  static const int mode_override = hwrt::Options::integer("BLENDER_HWRT_FILM_SIGNAL", 0, 0, 5);
  /* With a high SNR diffuse estimate per projection, avoid accumulating
   * every RELAX prefix twice. Keep specular, signals and Film independent. */
  const int strategy = !progressive ? 0 : mode_override != 0 ? mode_override :
                                             inst.film.quality_output() ? 2 : 0;
  const bool signal_probe = film.trace &&
                            hwrt::Options::flag("BLENDER_HWRT_FILM_PROBE", false);
  if (signal_probe) {
    film_signal_probe(inst, raw, "raw");
  }
  const bool interactive = strategy != 1 && temporal && opt.temporal && film.light_history &&
                           inst.scene->hwrt.gi_reconstruction == 0;
  const bool request_nrd = inst.use_rt_reconstruction() &&
                           inst.scene->hwrt.viewport_reconstruction >= 3 &&
                           mode == hwrt::Options::Relax;
  const bool resume_nrd = nrd_active && nrd_session != nullptr;
  nrd_active = false;
  const bool use_native = strategy == 3;
  if (request_nrd && interactive && !use_native && !nrd_failed) {
    const bool reset = !resume_nrd || strategy == 2 ||
                       (strategy == 4 && inst.sampling.sample_index() % 2 == 1) ||
                       (strategy == 5 && inst.sampling.sample_index() % 4 == 1);
    if (filter_nrd(inst, view, raw, nrd_session, 0, 0, reset)) {
      if (film.trace) {
        std::fprintf(stderr, "FilmSignal mode=%d nrd=1 reset=%d sample=%u\n",
                     strategy, int(reset || !reuse), unsigned(inst.sampling.sample_index()));
      }
      if (signal_probe) {
        film_signal_probe(inst, raw, "filtered");
      }
      if (!resume_nrd) {
        for (int i = 0; i < 2; ++i) {
          radiance[i].free();
          moments[i].free();
        }
      }
      nrd_active = true;
      gi_written = false;
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
      return;
    }
    nrd_session.reset();
    nrd_failed = true;
    std::fprintf(stderr, "EEVEE_RT NRD unavailable, falling back to native diffuse GI\n");
  }
  if (request_nrd && nrd_failed) {
    inst.info_append("NVIDIA NRD 不可用，间接光已回退原生方差引导");
  }
  if (!interactive && nrd_session) {
    nrd_session.reset();
  }
  if (film.trace) {
    std::fprintf(stderr, "FilmSignal mode=%d nrd=0 history=%d sample=%u\n",
                 strategy, int(interactive), unsigned(inst.sampling.sample_index()));
  }
  const int read = interactive ? bank : 1;
  const int write = 1 - read;
  bool change = radiance[read].ensure_2d_array(format, interactive ? size : int2(1), 3, u_usage);
  change |= radiance[write].ensure_2d_array(format, size, 3, u_usage);
  const bool relax = mode == hwrt::Options::Relax;
  change |= moments[read].ensure_2d(
      Format::SFLOAT_32_32, relax && interactive ? size : int2(1), u_usage);
  change |= moments[write].ensure_2d(Format::SFLOAT_32_32, relax ? size : int2(1), u_usage);
  if (!radiance[read].is_valid() || !radiance[write].is_valid() ||
      !moments[read].is_valid() || !moments[write].is_valid())
  {
    inst.info_append("间接光历史分配失败，已保留当前采样");
    radiance[0].free();
    radiance[1].free();
    moments[0].free();
    moments[1].free();
    gi_written = false;
    return;
  }
  const bool previous = interactive && gi_ready && !change && reuse;
  {
    PassSimple pass("HWRT.Irradiance.Temporal");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_U_TEMPORAL));
    pass.bind_texture("u_raw_tx", &raw);
    pass.bind_texture("u_guide_tx", &geometry[1 - bank]);
    pass.bind_texture("u_links_tx", &links);
    pass.bind_texture("u_history_tx", &radiance[read]);
    pass.bind_image("u_current_img", &radiance[write]);
    pass.bind_texture("u_prev_moments_tx", &moments[read]);
    pass.bind_image("u_moments_img", &moments[write]);
    pass.push_constant("u_moments", relax);
    pass.push_constant("u_reuse_gi", previous);
    pass.push_constant("u_fast", opt.fast);
    pass.push_constant("u_outliers", opt.outliers);
    pass.push_constant("u_local_change", local_change);
    pass.push_constant("u_response", inst.use_rt_reconstruction() ? 5 :
                           hwrt::Options::integer("BLENDER_HWRT_GI_RESPONSE", 1, 0, 4));
    pass.push_constant("u_swept_min", dirty_min);
    pass.push_constant("u_swept_max", dirty_max);
    pass.push_constant("u_fix", opt.fix);
    dispatch_u(inst, view, pass, size);
  }
  gi_written = interactive;
  TextureFromPool scratch("HWRT.Irradiance.Display");
  if (opt.spatial) {
    scratch.acquire_2d_array(size, 2, format, u_usage);
  }
  const bool variance = relax && opt.spatial;
  const int spatial_mode = opt.stage >= 3 && !variance && opt.spatial ?
                               hwrt::Options::integer("BLENDER_HWRT_GI_SPATIAL_MODE", 0, 0, 3) : 0;
  const int count = !opt.spatial ? 1 : (variance || spatial_mode == 3) ? 4 : 2;
  const uint rot = uint(interactive ? last_draw : inst.sampling.sample_index());
  for (int i = 0; i < count; ++i) {
    PassSimple pass(variance ? "HWRT.Irradiance.Variance" : "HWRT.Irradiance.Spatial");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(variance ? HWRT_U_RELAX : HWRT_U_BLUR));
    pass.bind_texture("u_guide_tx", &geometry[1 - bank]);
    if (!opt.spatial) {
      pass.bind_texture("u_input_tx", &radiance[write]);
      pass.bind_image("u_output_img", &raw);
    }
    else if (i & 1) {
      pass.bind_texture("u_input_tx", &scratch);
      pass.bind_image("u_output_img", &raw);
    }
    else {
      pass.bind_texture("u_input_tx", i == 0 ? &radiance[write] : &raw);
      pass.bind_image("u_output_img", &scratch);
    }
    const int stride = spatial_mode == 3 ? scale << (i & 1) : (variance ? 1 : scale) << i;
    pass.push_constant("u_stride", opt.spatial ? stride : 0);
    if (variance) {
      pass.bind_texture("u_current_moments_tx", &moments[write]);
      pass.push_constant("u_last", i == count - 1);
    }
    else {
      pass.push_constant("u_normal_mode", opt.stage >= 3 ? opt.normal_filter : 0);
      pass.push_constant("u_spatial_mode", inst.use_rt_reconstruction() ? 2 : spatial_mode);
      /* Avoid animating a second sampling pattern on top of the ray jitter. */
      const float phase = inst.use_rt_reconstruction() ? 0.0f : float(rot % 16u) * 0.2999954f;
      pass.push_constant("u_angle", phase + float(i) * 0.39269908f);
    }
    pass.push_constant("u_repair", opt.fix);
    dispatch_u(inst, view, pass, size);
  }
  if (opt.spatial) {
    scratch.release();
  }
  if (signal_probe) {
    film_signal_probe(inst, raw, "filtered");
  }
  if (opt.stats) {
    std::fprintf(stderr, "HWRTDenoise mode=%d temporal=%d valid=%d fast=%d fix=%d stages=%d normal=%d\n",
                 mode, int(interactive), int(previous), int(opt.fast), int(opt.fix),
                 opt.spatial ? count : 0, !variance && opt.stage >= 3 ? opt.normal_filter : 0);
    if (variance) {
      std::fprintf(stderr, "HWRTRelax moments=RG32F steps=1,2,4,8 reuse=%d\n", int(previous));
    }
  }
}

void RayTraceBuffer::Reconstruction::filter_direct(Instance &inst,
                                                   View &view,
                                                   TextureFromPool &lighting)
{
  if (!active || !direct_active) {
    return;
  }
  constexpr auto format = Format::SFLOAT_16_16_16_16;
  const int write = 1 - bank;
  bool changed = direct[bank].ensure_2d(format, temporal ? size : int2(1), u_usage);
  changed |= direct[write].ensure_2d(format, size, u_usage);
  if (!direct[bank].is_valid() || !direct[write].is_valid()) {
    inst.info_append("直接光历史分配失败，已保留未滤波的直接光");
    direct[0].free();
    direct[1].free();
    return;
  }
  const bool previous = temporal && hwrt::film_options().light_history && reuse && !changed &&
                        direct_ready && !local_change;
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  PassSimple pass("HWRT.Direct.Diffuse");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(inst.shaders.static_shader_get(HWRT_U_DIRECT));
  pass.bind_texture("u_guide_tx", &geometry[write]);
  pass.bind_texture("u_links_tx", &links);
  pass.bind_texture("u_direct_prev", &direct[bank]);
  pass.bind_image("u_lighting", &lighting);
  pass.bind_image("u_direct_next", &direct[write]);
  pass.push_constant("u_direct_reuse", previous);
  dispatch_u(inst, view, pass, size);
  direct_written = temporal;
  if (hwrt::options().stats) {
    std::fprintf(stderr, "HWRTDirectFilter temporal=%d reuse=%d local_reset=%d\n",
                 int(temporal), int(previous), int(local_change));
  }
}

gpu::Texture *RayTraceBuffer::Reconstruction::shadows(Instance &inst, View &view)
{
  if (!active || pending_slots == 0 || !inst.shaders.static_shader_get(HWRT_U_TRACE) ||
      !inst.shaders.static_shader_get(HWRT_U_PENUMBRA))
  {
    if (pending_slots == 0) {
      visibility[0].free();
      visibility[1].free();
    }
    return nullptr;
  }
  constexpr auto format = Format::SFLOAT_16_16_16_16;
  const int write = 1 - bank;
  bool change = visibility[bank].ensure_2d_array(
      format, temporal ? size : int2(1), temporal ? pending_slots : 1, u_usage);
  change |= visibility[write].ensure_2d_array(format, size, pending_slots, u_usage);
  if (!visibility[bank].is_valid() || !visibility[write].is_valid()) {
    inst.info_append("逐灯历史分配失败，已恢复逐灯精确阴影");
    visibility[0].free();
    visibility[1].free();
    return nullptr;
  }
  int mask = 0;
  if (temporal && hwrt::film_options().light_history && reuse && !change && shadow_slots == pending_slots) {
    for (int i = 0; i < pending_slots; ++i) {
      if (slot_keys[i] != 0 && slot_keys[i] == inst.lights.soft_keys()[i]) {
        mask |= 1 << i;
      }
    }
  }
  TextureFromPool raw("HWRT.Shadow.Nearest");
  raw.acquire_2d_array(size, pending_slots, format, u_usage);
  {
    PassSimple pass("HWRT.Shadow.Blockers");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_U_TRACE));
    inst.rt_scene.bind_shadow_inputs(pass);
    inst.lights.bind_soft(pass);
    pass.bind_resources(inst.hiz_buffer.front);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst.pipelines.utility_tx);
    pass.bind_texture("u_guide_tx", &geometry[write]);
    const auto &film = hwrt::film_options();
    bool tile = film.stage >= 3 && film.sequence == 2 && temporal &&
                inst.film.temporal_geometry_requested();
    if (tile) {
      static constexpr uint8_t phase_data[32 * 32 * 32] = {
#  include "hwrt_film_noise.inc"
      };
      if (phase_tile.ensure_2d(Format::UINT_8, int2(32, 1024), GPU_TEXTURE_USAGE_SHADER_READ)) {
        if (phase_tile.is_valid()) {
          GPU_texture_update(phase_tile, GPU_DATA_UBYTE, phase_data);
        }
      }
      tile = phase_tile.is_valid();
    }
    const int phase = tile ? int(last_draw & 31u) : -1;
    pass.bind_texture("u_phase_tx", tile ? &phase_tile : &geometry[write]);
    pass.push_constant("u_phase", phase);
    if (film.trace && tile) {
      std::fprintf(stderr, "FilmShadow phase=%d slots=%d seed=%d\n", phase, pending_slots,
                   int(hwrt::options().seed));
    }
    pass.bind_image("u_shadow_img", &raw);
    pass.push_constant("u_count", std::clamp(int(inst.scene->hwrt.shadow_samples), 1, 64));
    /* Preserve spatial and temporal ordering. Rotate the torus once per
     * independent run, never by a different random number on every frame. */
    float3 shift = inst.sampling.rng_3d_get(SAMPLING_SHADOW_U);
    if (tile) {
      const uint seed = uint(hwrt::options().seed);
      shift.x = float((seed * 747796405u) >> 8u) * (1.0f / 16777216.0f);
      shift.y = float((seed * 2891336453u) >> 8u) * (1.0f / 16777216.0f);
    }
    pass.push_constant("u_shift", shift);
    pass.push_constant("u_perspective", view.is_persp());
    pass.push_constant("u_shadow_dirty", local_change);
    pass.push_constant("u_box_lo", dirty_min);
    pass.push_constant("u_box_hi", dirty_max);
    pass.push_constant("u_pixel", 2.0f * std::abs(view.wininv()[1][1]) / float(size.y));
    dispatch_u(inst, view, pass, size, pending_slots);
  }
  int sigma = 0;
  /* SIGMA_SHADOW takes binary visibility. A multi-ray mean must never be thresholded. */
  if (nrd_full && inst.scene->hwrt.shadow_samples == 1 && !nrd_failed) {
    for (int i = 0; i < pending_slots; ++i) {
      const int bit = 1 << i;
      if (filter_nrd(inst, view, raw, shadow_sessions[i], 2, i, !(sigma_history & mask & bit))) {
        sigma |= bit;
      }
    }
  }
  else {
    shadow_sessions = {};
  }
  if (sigma) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  mask &= ~(sigma_history ^ sigma);
  sigma_history = sigma;
  {
    PassSimple pass("HWRT.Shadow.Penumbra");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_U_PENUMBRA));
    pass.bind_texture("u_noisy_tx", &raw);
    pass.bind_texture("u_guide_tx", &geometry[write]);
    pass.bind_texture("u_links_tx", &links);
    pass.bind_texture("u_last_tx", &visibility[bank]);
    pass.bind_image("u_filtered_img", &visibility[write]);
    pass.push_constant("u_valid_lights", mask);
    pass.push_constant("u_sigma", sigma);
    pass.push_constant("u_dual_rate", temporal &&
                           (inst.use_rt_reconstruction() ||
                            (hwrt::film_options().shadow &&
                             inst.film.temporal_geometry_requested())));
    pass.push_constant("u_rotation", float((temporal ? last_draw : inst.sampling.sample_index()) % 32u) *
                                        2.3999632f);
    dispatch_u(inst, view, pass, size, pending_slots);
  }
  raw.release();
  shadow_written = true;
  if (hwrt::options().stats) {
    std::fprintf(stderr, "HWRTPenumbra slots=%d history=%d rays=%d viewport=%d\n",
                 pending_slots, mask, inst.scene->hwrt.shadow_samples, int(inst.is_viewport()));
  }
  return visibility[write].gpu_texture();
}

}  // namespace blender::eevee
