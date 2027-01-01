/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

#include "BLI_fileops.hh"
#include "DEG_depsgraph_query.hh"
#include "BLI_time.hh"
#include "GPU_debug.hh"
#include "GPU_context.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "DRW_render.hh"
#include "engines/eevee/eevee_instance.hh"
#include "DNA_camera_types.h"
#include "RE_engine.h"
#include "RE_pipeline.h"
#include "RNA_access.hh"
#include "hwrt_film.hh"

namespace blender::eevee {

/* The frame-facing contract stays in Film so RenderEngine, compositor
 * and view-layer clients can keep their pass IDs. All R3 color ownership
 * and storage are private to one EEVEE_RT instance, eye and layer. */
struct Film::Integrator {
  Texture sum;
  Texture measure;
  struct Budget {
    uint64_t queries[8] = {};
    uint64_t ticket = 0;
    int cursor = 0;
    int frame = 0;
    int stable = 0;
    int cooldown = 0;
    int observations = 0;
    int gpu_observations = 0;
    int missing_queries = 0;
    int tail_cursor = 0;
    double gpu_window[12] = {};
    double recent[2] = {};
    int consecutive_late = 0;
    int2 extent = int2(0);
    const Object *camera = nullptr;
    double previous = 0.0;
    double gpu_ms = 0.0;
    double host_ms = 0.0;
    double late_ms = 0.0;
    float extra = -1.0f;
    int reflected = 1;
  } playback;
  float nearest_score = -1.0f;
  bool uniform_kernel = false;
  int count = 0;
  uint64_t bytes = 0;
  bool full = false;
  int frame = 0;
  int2 size = int2(0);
};

/* Quality is controlled by completed queue work, never by delaying a draw,
 * changing the project FPS or reducing the raster resolution. The wall clock
 * only adds pressure if the scene itself is not pacing below the target. */
void Film::playback_begin()
{
  if (!integrator_) {
    return;
  }
  auto &b = integrator_->playback;
  const auto &opt = hwrt::film_options();
  const auto &cfg = inst_.scene->hwrt;
  if (!opt.quality || (cfg.gi_features & 32) || !(cfg.gi_features & 1) ||
      cfg.gi_samples != 1 || !inst_.is_playback || inst_.is_viewport_image_render ||
      !inst_.sampling.interactive_mode() || !inst_.wants_hwrt_gi() || !inst_.use_rt_reconstruction() ||
      cfg.gi_reconstruction != 0 || cfg.debug_mode || ELEM(cfg.cache_mode, 10, 15, 17) ||
      inst_.materials.queued_shaders_count || inst_.materials.queued_textures_count)
  {
    b = {};
    return;
  }
  const int frame = inst_.scene->r.cfra;
  const double now = BLI_time_now_seconds();
  const double target = 1000.0 / opt.target;
  const Object *camera = inst_.camera_orig_object;
  if (b.camera != camera || b.extent != data_.render_extent || b.extra < 0.0f ||
      (frame != b.frame && frame != b.frame + 1) || now - b.previous > 0.75 ||
      inst_.velocity.camera_changed_projection())
  {
    b = {};
    b.extent = data_.render_extent;
    b.camera = camera;
    /* Conservative first draw at higher resolutions. Only increase quality
     * once useful feedback has arrived. */
    const double pixels = double(b.extent.x) * b.extent.y;
    b.extra = float(std::clamp(2.0 * (2073600.0 / pixels) * target / 22.222222, 0.0, 2.0));
    b.reflected = cfg.gi_secondary && b.extra >= 2.0f ? 2 : 1;
  }
  double dt = b.previous > 0.0 ? (now - b.previous) * 1000.0 : 0.0;
  double retired = 0.0;
  if (opt.quality == 1) {
    static const bool responsive = hwrt::Options::flag("BLENDER_HWRT_FILM_FEEDBACK", true);
    for (int i = 0; i < 8; i++) {
      uint64_t &q = b.queries[(b.cursor + i) & 7];
      if (q) {
        const double elapsed = GPU_view_interval_ms(q);
        if (elapsed > 0.0) {
          q = 0;
          if (elapsed < 250.0) {
            retired = elapsed;
            /* GPU results can complete in batches. Track every interval
             * in the tail window, including those behind the latest one. */
            if (responsive) {
              b.gpu_window[b.tail_cursor] = elapsed;
              b.tail_cursor = (b.tail_cursor + 1) % 12;
            }
          }
        }
      }
    }
    if (retired > 0.0) {
      /* The first view after a cut may include pipeline and residency work.
       * Never turn one such interval into seconds of reduced sampling. Use
       * the second interval for bootstrap, then a rolling median. Two slow
       * intervals in three still turn down quality even on a fast host. */
      double robust = retired;
      if (b.gpu_observations >= 2) {
        robust = std::clamp(retired, std::min(b.recent[0], b.recent[1]),
                            std::max(b.recent[0], b.recent[1]));
      }
      b.recent[1] = b.recent[0];
      b.recent[0] = retired;
      const double k = robust > b.gpu_ms ? 0.5 : 0.25;
      b.gpu_ms = b.gpu_observations >= 2 ? b.gpu_ms + (robust - b.gpu_ms) * k : robust;
      b.gpu_observations = std::min(b.gpu_observations + 1, 32);
    }
    const double rate = double(inst_.scene->r.frs_sec) / inst_.scene->r.frs_sec_base;
    const bool measured = dt >= 1.0 && dt < 150.0 && frame != b.frame && rate >= opt.target - 0.1;
    if (measured) {
      b.host_ms += b.host_ms > 0.0 ? (dt - b.host_ms) * 0.2 : std::min(dt, target);
      b.observations = std::min(16, b.observations + 1);
      b.consecutive_late = dt > target * 1.10 ? std::min(8, b.consecutive_late + 1) : 0;
      /* A late wake-up is often followed by a shorter frame. Only charge
       * unrecovered time. Bound the contribution of one exceptional stall. */
      b.late_ms = std::clamp(
          0.875 * b.late_ms + std::min(dt - target, 0.30 * target), 0.0, 1.5 * target);
    }
    const bool late = measured &&
                      ((b.observations >= 6 && b.host_ms > target * 1.05 &&
                        b.late_ms > target * 0.36) ||
                       b.consecutive_late >= 3);
    const bool measured_gpu = b.gpu_observations >= 2;
    b.missing_queries = retired > 0.0 ? 0 : std::min(16, b.missing_queries + 1);
    int near_limit = 0;
    for (const double ms : b.gpu_window) {
      near_limit += int(ms > target * 0.97);
    }
    /* A short run of missed deadlines affects the control loop, but one
     * late CPU callback must not erase an otherwise useful direction.
     * Never repeat an old GPU decision while waiting for its successor. */
    const bool host_only = !measured_gpu || b.missing_queries >= 8;
    const bool tail_pressure = near_limit >= 3 && retired > target * 0.90;
    const bool saturated = measured_gpu && (b.gpu_ms > target * 0.94 ||
                                             (retired > target * 1.12 && b.gpu_ms > target * 0.84));
    const bool high = (!responsive || retired > 0.0) &&
                      ((measured_gpu && b.gpu_ms > target * 0.875) || saturated ||
                       (responsive && measured_gpu && tail_pressure));
    const bool lower = high || (late && (!responsive || host_only ||
                                        (retired > 0.0 && b.gpu_ms > target * 0.815)));
    const bool may_raise = !responsive || (near_limit < 2 && measured_gpu);

    if (b.cooldown > 0) {
      --b.cooldown;
    }
    if (lower && b.cooldown == 0) {
      const bool critical = saturated && late && (!responsive || retired > 0.0);
      /* Keep the second reflection direction through isolated host jitter.
       * Avoid an abrupt variance change at a mirror while the GPU is idle. */
      if (opt.reflected < 0 &&
          (b.reflected > 2 ||
           (b.reflected == 2 && (critical || b.extra < 0.5f))))
      {
        b.reflected = critical ? 1 : b.reflected - 1;
      }
      else {
        b.extra = std::max(0.0f, b.extra - (critical ? 1.0f : high ? 0.5f : 0.25f));
      }
      b.cooldown = critical ? 2 : 4;
      b.stable = 0;
    }
    else if (retired > 0.0 && retired < target && b.gpu_ms < target * 0.815 &&
             !late && !b.cooldown && may_raise)
    {
      if (++b.stable >= 3) {
        /* In a light view, fund the third reflected direction early.
         * Otherwise prioritize primary irradiance. A fourth reflected
         * direction requires sustained headroom. Cached hits stay shared. */
        const bool reserve = (b.reflected == 1 && b.extra >= 0.5f) ||
                             (b.extra >= 2.0f && b.reflected < 3 && b.gpu_ms < target * 0.665);
        const bool funded = b.extra >= 3.0f && (b.reflected == 1 || b.gpu_observations >= 12);
        if ((funded || reserve) && cfg.gi_secondary && opt.reflected < 0 &&
            b.reflected < 4 && b.gpu_ms < target * (b.reflected > 1 ? 0.70 : 0.785))
        {
          b.reflected = std::min(4, b.reflected + 1);
        }
        else {
          b.extra = std::min(3.0f, b.extra + 0.5f);
        }
        b.stable = 0;
        b.cooldown = 3;
      }
    }
    else if (high || late || !may_raise) {
      b.stable = 0;
    }
  }
  else {
    b.extra = float(opt.quality - 1);
  }
  b.previous = now;
  b.frame = frame;
  if (opt.reflected >= 0) {
    b.reflected = std::max(1, opt.reflected);
  }
  if (opt.quality == 1 || opt.trace) {
    b.ticket = GPU_view_interval_begin(frame);
  }
  if (opt.trace) {
    std::fprintf(stderr,
                 "FilmBudget frame=%d fps=%d interval=%.4f gpu=%.4f ema=%.4f host=%.4f "
                 "extra=%.3f reflected=%d ticket=%llu\n",
                 frame, opt.target, dt, retired, b.gpu_ms, b.host_ms, double(b.extra), b.reflected,
                 static_cast<unsigned long long>(b.ticket));
  }
}

void Film::playback_end()
{
  if (!integrator_) {
    return;
  }
  auto &b = integrator_->playback;
  if (b.ticket) {
    GPU_view_interval_end(b.ticket, b.frame);
    b.queries[b.cursor] = b.ticket;
    b.cursor = (b.cursor + 1) & 7;
    b.ticket = 0;
  }
}

float Film::extra_gi_samples() const
{
  return integrator_ ? integrator_->playback.extra : -1.0f;
}

int Film::reflected_gi_samples() const
{
  return integrator_ ? integrator_->playback.reflected : 1;
}

/* An explicit offline option. Each of the eight projections still owns
 * its GGX, visibility, coverage and material evaluation. Only the diffuse
 * quadrature, including indirect illumination in a reflection, is extended.
 * Never reinterpret a custom GI sample count, a debug pass or a preview. */
bool Film::quality_output() const
{
  if (!inst_.is_hwrt_engine || inst_.is_viewport() || !inst_.render || inst_.is_baking() ||
      (inst_.render->flag & RE_ENGINE_PREVIEW) || inst_.sampling.sample_count() != 8 ||
      lighting_group_ != 1 || sequence_ || dlss_enabled() || inst_.settings().time_limit > 0)
  {
    return false;
  }
  const auto &cfg = inst_.scene->hwrt;
  return (cfg.gi_features & 64) && cfg.gi_samples == 1 && cfg.debug_mode == 0 &&
         cfg.gi_reconstruction == 0 && cfg.viewport_reconstruction == 4 &&
         inst_.wants_hwrt_gi() && inst_.use_rt_reconstruction() &&
         !(inst_.settings().ray_tracing_options.denoise_stages &
           RAYTRACE_EEVEE_SKIP_DIFFUSE_FILTER) &&
         !ELEM(cfg.cache_mode, 10, 15, 17);
}

/* Film phase is shared by camera jitter, reconstruction and typed passes.
 * Keep custom jitter in sensor units. Small filters use antithetic samples
 * in a concentric disk so a narrow support cannot miss the input entirely. */
float2 Film::rt_pixel_phase() const
{
  const float2 uv = inst_.sampling.rng_2d_get(SAMPLING_FILTER_U);
  float2 phase = uv - 0.5f;
  if (data_.filter_radius < 0.70710678f && !inst_.camera.is_panoramic() &&
      !inst_.sampling.use_custom_pixel_jitter_sample())
  {
    const float2 v = phase * 2.0f;
    const bool x = std::abs(v.x) > std::abs(v.y);
    const float axis = x ? v.x : v.y;
    if (axis != 0.0f) {
      const float phi = 0.78539816f * (x ? v.y / axis : 2.0f - v.x / axis);
      phase = float2(std::cos(phi), std::sin(phi)) * (axis * 0.5f * data_.filter_radius);
    }
  }
  if (data_.scaling_factor > 1) {
    const uint32_t n = uint32_t(data_.scaling_factor);
    /* A coprime stride traverses all assignments, including odd scales. */
    const uint32_t i = (inst_.sampling.film_index() * (n * n - n + 1)) % (n * n);
    phase = (phase + float2(i % n, i / n) + 0.5f) / float(n) - 0.5f;
  }
  return phase;
}

void Film::rt_sample_table()
{
  data_.subpixel_offset = rt_pixel_phase();
  const float radius = data_.filter_radius;
  FilmSample *sites = data_.samples;
  const auto set_center = [&]() {
    sites[0].texel = int2(0);
    sites[0].weight = 1.0f;
    data_.samples_len = 1;
    data_.samples_weight_total = 1.0f;
  };
  set_center();
  /* The undistorted, native sensor has the same spatial weights everywhere.
   * Compact the taps once per projection, retaining per-pixel clipping at
   * the image border. Other views keep the general sensor transform. */
  const bool compact = integrator_ && !needs_auxiliary_ && film_percent_ == 100 &&
                       data_.scaling_factor == 1 && radius <= 1.5f &&
                       data_.render_extent == data_.extent + data_.overscan * 2 &&
                       !inst_.camera.is_panoramic() &&
                       inst_.camera.data_get().brown_conrady_k.w <= 0.5f &&
                       !inst_.sampling.use_custom_pixel_jitter_sample() && quality_output() &&
                       !(inst_.scene->r.mode & R_MBLUR) &&
                       hwrt::Options::flag("BLENDER_HWRT_FILM_UNIFORM", true);
  if (integrator_) {
    integrator_->uniform_kernel = compact;
  }
  if (!compact && !needs_auxiliary_ && radius < 2.0f) {
    return;
  }
  if (inst_.camera.is_panoramic()) {
    data_.samples_len = FILM_PANORAMIC_SAMPLE_LEN;
    return;
  }
  if (film_percent_ != 100 || data_.scaling_factor > 1) {
    const bool fractional = film_percent_ != 100;
    data_.samples_len = fractional ? 9 : 4;
    for (int k = 0; k < data_.samples_len; k++) {
      const int i = k == 0 ? 4 : (k == 4 ? 0 : k);
      sites[k].texel = fractional ? int2(i % 3 - 1, i / 3 - 1) : int2(k & 1, k >> 1);
      sites[k].weight = -1.0f;
    }
    data_.samples_weight_total = -1.0f;
    return;
  }
  if (radius <= 0.7f) {
    return;
  }
  const float2 jitter = data_.subpixel_offset;
  auto weight = [&](int x, int y) {
    float r2 = math::length_squared(float2(x, y) - jitter) / (radius * radius);
    return r2 < 1.0f ? std::exp2(-8.94f * r2) : 0.0f;
  };
  const int n = std::min(100, int(std::ceil(radius)));
  const int capacity = FILM_PRECOMP_SAMPLE_MAX;
  sites[0].weight = weight(0, 0);
  for (int k = 1; k < capacity; k++) {
    sites[k].texel = int2(0);
    sites[k].weight = 0.0f;
  }
  if (radius < 2.0f) {
    float mass = sites[0].weight;
    int count = 1;
    for (int y = -n; y <= n; ++y) {
      for (int x = -n; x <= n; ++x) {
        float w = weight(x, y);
        if ((x || y) && w > 0.0f && count < capacity) {
          sites[count].texel = int2(x, y);
          sites[count++].weight = w;
          mass += w;
        }
      }
    }
    if (mass > 0.0f) {
      data_.samples_len = compact ? count : (count <= 9 ? 9 : capacity);
      data_.samples_weight_total = mass;
    }
    else {
      set_center();
    }
    return;
  }

  /* Integrate the center exactly. Draw a shifted, stratified grid in the
   * discrete CDF of all remaining texels. Repeated sites merge. The weights
   * already include the sampling PDF; neither shader reweights them again.
   * This also avoids a dependency on the subsurface scattering sequence. */
  double mass = 0.0;
  for (int y = -n; y <= n; ++y) {
    for (int x = -n; x <= n; ++x) {
      if (x || y) {
        mass += weight(x, y);
      }
    }
  }
  if (mass <= 0.0) {
    set_center();
    return;
  }
  const double step = mass / (capacity - 1);
  const double phase = std::clamp(double(inst_.sampling.rng_get(SAMPLING_FILM_U)), 0.0, 0.99999994);
  double cumulative = 0.0;
  int selected = 0;
  int count = 1;
  for (int y = -n; y <= n; ++y) {
    for (int x = -n; x <= n; ++x) {
      if (x == 0 && y == 0) {
        continue;
      }
      cumulative += weight(x, y);
      const int start = selected;
      while (selected < capacity - 1 && (phase + selected) * step < cumulative) {
        ++selected;
      }
      if (selected > start) {
        sites[count].texel = int2(x, y);
        sites[count++].weight = float((selected - start) * step);
      }
    }
  }
  data_.samples_len = capacity;
  data_.samples_weight_total = float(mass) + sites[0].weight;
}

void Film::integrator_sync()
{
  rt_present_ = inst_.is_hwrt_engine && inst_.is_viewport();
  const bool active = inst_.is_hwrt_engine && data_.combined_id >= 0 && !dlss_direct_;
  if (rt_beauty_ != active) {
    invalidate_history();
    rt_beauty_ = active;
  }
  if (inst_.is_hwrt_engine) {
    accumulate_combined_ = -1;
  }
  /* AOVs and data passes are accumulated independently. Neither a depth-only
   * request nor overlays require an auxiliary dispatch. */
  needs_auxiliary_ = !dlss_direct_ &&
                     (!active || oidn_enabled() || data_.aov_color_len || data_.aov_value_len ||
                      (uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_COMBINED |
                                                      EEVEE_RENDER_PASS_DEPTH)) != 0u);
  if (!active) {
    integrator_.reset();
    return;
  }
  if (!integrator_) {
    integrator_ = std::make_shared<Integrator>();
  }
}

void Film::rt_passes_sync()
{
  BLI_assert(inst_.is_hwrt_engine);
  rt_passes_ps_.init();
  if (!needs_auxiliary_) {
    return;
  }
  const eShaderType kernel = inst_.camera.is_panoramic() ? HWRT_FILM_PASSES_PANORAMA :
                                                          HWRT_FILM_PASSES;
  init_pass(rt_passes_ps_, inst_.shaders.static_shader_get(kernel));
  rt_passes_ps_.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  rt_passes_ps_.dispatch(int3(math::divide_ceil(data_.extent, int2(FILM_GROUP_SIZE)), 1));
}

void Film::rt_submit(View &view)
{
  BLI_assert(inst_.is_hwrt_engine && !raster_);
  writer_ = 0;
  if (dlss_direct_) {
    writer_ = 4;
    return;
  }
  if (rt_beauty_) {
    if (temporal_candidate_ && film_temporal_resolve(view)) {
      writer_ = 2;
    }
    else if (integrate_sample(view, use_reprojection_)) {
      writer_ = use_reprojection_ ? 5 : 3;
    }
  }
  if (needs_auxiliary_) {
    inst_.manager->submit(rt_passes_ps_, view);
    weight_tx_.swap();
  }
  if (writer_ != 0) {
    combined_tx_.swap();
  }
}

bool Film::integrate_sample(View &view, bool temporal)
{
  if (!rt_beauty_) {
    return false;
  }
  Integrator &s = *integrator_;
  const auto &opt = hwrt::film_options();
  /* A first draw without valid receiver guides gets current-frame AA only.
   * It never samples either the static sum or a stale motion history. */
  const bool reset = temporal || !data_.use_history || s.size != data_.extent ||
                     (inst_.is_viewport() && inst_.sampling.is_reset());
  const uint64_t pixels = uint64_t(data_.extent.x) * data_.extent.y;
  const uint64_t cap = uint64_t(opt.budget) << 20;
  const bool panoramic = inst_.camera.is_panoramic();
  const bool full = !temporal && (inst_.sampling.sample_count() > 1 || panoramic) &&
                    24 * pixels <= cap;
  using F = gpu::TextureFormat;
  const int2 size = full ? data_.extent : int2(1);
  bool changed = s.sum.ensure_2d(F::SFLOAT_32_32_32_32, size);
  const bool uniform_kernel = s.uniform_kernel && full && !panoramic;
  changed |= s.measure.ensure_2d(F::SFLOAT_32_32,
                                 uniform_kernel ? int2(1) : panoramic ? data_.extent : size);
  s.full = full && s.sum.is_valid() && s.measure.is_valid();
  if (!s.full && full) {
    s.sum.ensure_2d(F::SFLOAT_32_32_32_32, int2(1));
    s.measure.ensure_2d(F::SFLOAT_32_32, panoramic ? data_.extent : int2(1));
    changed = true;
  }
  if (reset || changed) {
    s.count = 0;
  }
  s.size = data_.extent;
  s.frame = inst_.scene->r.cfra;
  const bool compact = uniform_kernel && s.full;
  s.bytes = s.full ? (compact ? 16 * pixels + 8 : 24 * pixels) :
                     (panoramic ? 8 * pixels + 16 : 24);
  int policy = 0;
  if (compact) {
    const float score = 1.0f / (1.0f + math::length_squared(data_.subpixel_offset));
    const bool nearest = s.count == 0 || score > s.nearest_score;
    if (nearest) {
      s.nearest_score = score;
    }
    const bool publish = inst_.sampling.finished() ||
                         (opt.dump && !hwrt::Options::flag("BLENDER_HWRT_FILM_RESULT_ONLY", false));
    policy = 1 | (int(nearest) << 1) | (int(publish) << 2);
  }
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_FRAMEBUFFER);
  PassSimple pass("EEVEE_RT.Film.Integrate");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(inst_.shaders.static_shader_get(panoramic ? HWRT_FILM_PANORAMA :
                                                               HWRT_FILM_INTEGRATE));
  if (panoramic) {
    pass.bind_resources(inst_.sampling);
  }
  pass.bind_resources(inst_.uniform_data);
  pass.bind_texture("fi_source", combined_final_tx_);
  pass.bind_texture("fi_depth", &inst_.render_buffers.depth_tx);
  pass.bind_texture("fi_last", &combined_tx_.current());
  pass.bind_image("fi_result", &combined_tx_.next());
  pass.bind_image("fi_z", &depth_tx_);
  pass.bind_image("fi_sum", &s.sum);
  pass.bind_image("fi_measure", &s.measure);
  pass.push_constant("fi_full", s.full);
  pass.push_constant("fi_count", s.count);
  pass.push_constant("fi_policy", policy);
  pass.dispatch(int3(math::divide_ceil(data_.extent, int2(8)), 1));
  inst_.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  s.count = temporal ? 0 : s.count + 1;
  return true;
}

bool Film::present_combined(View &view)
{
  if (!rt_present_) {
    return false;
  }
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  PassSimple pass("EEVEE_RT.Film.Present");
  pass.init();
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_WRITE_DEPTH | DRW_STATE_DEPTH_ALWAYS);
  pass.shader_set(inst_.shaders.static_shader_get(HWRT_FILM_PRESENT));
  pass.bind_resources(inst_.uniform_data);
  pass.bind_texture("fp_color", display_combined_tx_);
  pass.bind_texture("fp_depth", &depth_tx_);
  pass.bind_texture("fp_values", &value_accum_tx_);
  pass.bind_texture("fp_colors", &color_accum_tx_);
  pass.bind_texture("fp_hash", &cryptomatte_tx_);
  pass.bind_texture("fp_guide", &denoising_depth_tx_);
  pass.bind_texture("fp_snapshot", handoff_tx_ ? handoff_tx_ : display_combined_tx_);
  pass.push_constant("fp_mix", temporal_mix_);
  pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  inst_.manager->submit(pass, view);
  return true;
}

struct Film::TemporalState {
  uint64_t draw = 0;
  uint64_t copies = 0;
  uint64_t key = 0;
  int mode = 0;
  uint reset = 0;
  bool reused = false;
  bool ready = false;
  bool written = false;
  bool coverage = false;
  int upstream = 0;
  bool unchanged = false;
  bool pending = false;
  int bank = 0;
  int handoff = 0;
  int length = 0;
  int frame = 0;
  uint64_t bytes = 0;
  uint64_t stamp = 0;
  int2 extent = int2(0);
  int2 origin = int2(0);
  int2 raster = int2(0);
  float2 jitter = float2(0.0f);
  float4 k = float4(0.0f), p = float4(0.0f);
  float exposure = 0.0f;
  float focal = 0.0f;
  const Object *camera = nullptr;
  uint32_t scene_uid = 0;
  const ViewLayer *layer = nullptr;
  const GPUContext *context = nullptr;
  Texture meta[2];
  Texture snapshot, before, diagnostic, audit;
  /* Diagnostics only. Queue a bounded, pre-display HDR burst on the GPU.
   * Reading a frame or writing PNGs during playback changes NRD's clock. */
  struct Burst {
    Texture frames[12];
    uint64_t draw[12] = {};
    int frame[12] = {};
    int used = 0;
    int seen = 0;
    int last = 0;
  };
  std::unique_ptr<Burst> burst;
  gpu::Texture *surface = nullptr;
  gpu::Texture *old = nullptr;
  gpu::Texture *links = nullptr;
  gpu::Texture *reflection[2] = {nullptr, nullptr};
  int4 reflection_phase = int4(0);
  int reflection_scale = 0;
};

int Film::film_exclusion() const
{
  if (!inst_.is_viewport()) {
    return 1;
  }
  /* Camera-specific paths and consumers that require a consistent set of
   * render passes use their original combined, depth and motion contract. */
  return (int(inst_.is_viewport_image_render || inst_.draw_ctx->is_viewport_xr()) << 1) |
         (int(inst_.is_viewport_compositor_used) << 2) |
         (int(inst_.camera.is_panoramic()) << 3) |
         (int(film_lens_motion_) << 4) |
         (int((inst_.settings().flag & SCE_EEVEE_DLAA_ENABLED) != 0) << 5) |
         (int(inst_.v3d->shading.render_pass != EEVEE_RENDER_PASS_COMBINED) << 6) |
         (int((inst_.scene->r.scemode & R_MULTIVIEW) != 0) << 7);
}

/* The existing FilmData layout already carries both integer extents. Derive
 * the exact xy ratio, including rounding, from them in C++ and BSL. Avoid a
 * uniform ABI change, and never overload preview_pixel_size. */
void Film::init_temporal_scale()
{
  film_percent_ = 100;
  film_scale_reason_ = 0;
  film_weights_ = 0;
  film_lens_motion_ = false;
  if (!inst_.is_hwrt_engine || !inst_.is_viewport() ||
      (inst_.scene->hwrt.viewport_reconstruction >= 5 &&
       inst_.scene->hwrt.viewport_reconstruction <= 12)) {
    return;
  }
  const auto &opt = hwrt::film_options();
  const Object *object = inst_.camera_eval_object;
  const auto *camera = (object && object->type == OB_CAMERA) ?
                           reinterpret_cast<const blender::Camera *>(object->data) : nullptr;
  /* Film is initialized before DoF::init. Never rely on last frame's postfx flags. */
  film_lens_motion_ = (camera && (camera->dof.flag & CAM_DOF_ENABLED) != 0) ||
                      (inst_.scene->r.mode & R_MBLUR) != 0;
  int percent = opt.scale;
  if (opt.scale_test) {
    PointerRNA ptr = RNA_id_pointer_create(&inst_.scene->id);
    PropertyRNA *prop = RNA_struct_find_property(&ptr, "[\"hwrt_test_scale\"]");
    if (prop && RNA_property_type(prop) == PROP_INT && !RNA_property_array_check(prop)) {
      percent = std::clamp(RNA_property_int_get(&ptr, prop), 50, 100);
    }
  }
  if (opt.stage < 4 || percent == 100) {
    return;
  }
  if (data_.scaling_factor != 1) {
    film_scale_reason_ = 1;
    return;
  }
  if (film_exclusion() != 0) {
    film_scale_reason_ = 2;
    return;
  }
  const int2 d = data_.extent;
  const int maximum = GPU_max_texture_size();
  if (d.x < 2 || d.y < 2 || math::reduce_max(d) > maximum) {
    film_scale_reason_ = 3;
    return;
  }
  const int2 inner = math::max(int2(1), (d * percent + 50) / 100);
  const int border = overscan_pixels_get(inst_.camera.overscan(), inner);
  const int2 padded = inner + 2 * border;
  if (math::reduce_max(padded) > maximum || inner == d) {
    film_scale_reason_ = 3;
    return;
  }
  const uint64_t output = uint64_t(d.x) * d.y;
  const uint64_t raster = uint64_t(padded.x) * padded.y;
  /* Two ping-pong R32F arrays with weight and distance layers. Native Brown
   * distortion already needs the full arrays. Account for the extra storage. */
  const uint64_t extra = inst_.camera.has_brown_conrady() ? 0 : 16 * (output - 1);
  const uint64_t peak = extra + output * (8 + (opt.diagnostics ? 8 : 0) + (opt.audit ? 8 : 0)) +
                        4 * raster + 32;
  if (peak > (uint64_t(opt.budget) << 20)) {
    film_scale_reason_ = 4;
    return;
  }
  film_weights_ = extra;
  film_percent_ = percent;
  data_.render_extent = inner;
  const float2 ratio = float2(inner) / float2(d);
  data_.texture_lod_bias = std::sqrt(ratio.x * ratio.y) / 1.5f;
}

bool Film::temporal_geometry_requested() const
{
  return inst_.is_hwrt_engine &&
         hwrt::film_options().budget > 0 && !use_dlaa_ && is_valid_render_extent_ &&
         data_.combined_id >= 0 && film_exclusion() == 0;
}

void Film::film_temporal_init()
{
  accumulate_combined_ = data_.combined_id;
  temporal_border_ = -1;
  temporal_candidate_ = false;
  temporal_mix_ = 0.0f;
  handoff_tx_ = nullptr;
  if (!inst_.is_hwrt_engine) {
    temporal_.reset();
    temporal_route_ = false;
    return;
  }
  const auto &opt = hwrt::film_options();
  temporal_exclusion_ = film_exclusion();
  const bool candidate = !temporal_exclusion_ && !use_dlaa_ &&
                         is_valid_render_extent_ && data_.combined_id >= 0;
  if (temporal_route_ != candidate) {
    invalidate_history();
    temporal_route_ = candidate;
  }
  if (!candidate && !opt.trace && !opt.dump) {
    if (temporal_ && (temporal_->ready || temporal_->handoff)) {
      invalidate_history();
    }
    temporal_.reset();
    return;
  }
  if (!temporal_) {
    static std::atomic<uint64_t> serial{0};
    temporal_ = std::make_shared<TemporalState>();
    temporal_->key = ++serial;
  }
  temporal_->mode = int(candidate);
  if (candidate) {
    temporal_border_ = overscan_pixels_get(inst_.camera.overscan(), data_.extent);
    temporal_candidate_ = temporal_geometry_requested() &&
                          !inst_.depth_of_field.postfx_enabled() &&
                          !inst_.motion_blur.postfx_enabled();
    if (temporal_candidate_) {
      handoff_tx_ = combined_tx_.current();
    }
  }
}

void Film::film_temporal_sync()
{
  TemporalState &s = *temporal_;
  const auto &opt = hwrt::film_options();
  s.reset = 0;
  s.reused = false;
  s.upstream = 0;
  s.written = false;
  s.coverage = false;
  s.surface = s.old = s.links = nullptr;
  s.reflection[0] = s.reflection[1] = nullptr;
  s.reflection_scale = 0;
  if (!temporal_candidate_) {
    if (s.ready || s.handoff) {
      invalidate_history();
    }
    s.ready = false;
    s.handoff = 0;
    s.meta[0].free();
    s.meta[1].free();
    s.snapshot.free();
    s.diagnostic.free();
    s.audit.free();
    s.before.free();
    s.bytes = 0;
    return;
  }
  const auto &cam = inst_.camera.data_get();
  /* Evaluated ViewLayer and Scene storage can be replaced every time the
   * depsgraph advances. The input layer and original scene identify the view,
   * even while an animated camera or an object is being re-evaluated. */
  const Scene *original = DEG_get_input_scene(inst_.depsgraph);
  const ViewLayer *layer = DEG_get_input_view_layer(inst_.depsgraph);
  const Object *camera = inst_.camera_orig_object ? inst_.camera_orig_object : original->camera;
  const int frame = inst_.scene->r.cfra;
  const float focal = std::abs(cam.winmat[1][1]);
  const bool layout = s.extent == data_.extent && s.origin == data_.offset &&
                      s.raster == data_.render_extent;
  s.reset = uint(!s.ready || !data_.use_history) |
            (uint(!layout) << 1u) |
            (uint(s.layer != layer || !layer) << 13u) |
            (uint(s.context != GPU_context_active_get()) << 14u) |
            (uint(s.scene_uid != original->id.session_uid) << 15u) |
            (uint(s.camera != camera || inst_.velocity.camera_changed_projection() ||
                  cam.brown_conrady_k != s.k || cam.brown_conrady_p != s.p ||
                  focal < s.focal * 0.8f || focal > s.focal * 1.25f) << 2u) |
            (uint(frame != s.frame && frame != s.frame + 1) << 3u) |
            (uint(s.exposure != inst_.scene->view_settings.exposure) << 4u);
  const bool pending = inst_.materials.queued_shaders_count > 0 ||
                       inst_.materials.queued_textures_count > 0;
  if (pending || s.pending) {
    s.reset |= 2048u;
  }
  s.pending = pending;
  if (use_reprojection_) {
    s.handoff = 0;
    if (integrator_) {
      integrator_->sum.free();
      integrator_->measure.free();
      integrator_->bytes = 0;
      integrator_->full = false;
      integrator_->count = 0;
    }
    s.length = 0;
    s.snapshot.free();
    s.mode = 1;
  }
  else {
    if (s.ready) {
      /* Discard the interactive weight and distance before the first progressive
       * draw. The optional frozen picture is only ever read by the display shader. */
      if (s.reset == 0u && !inst_.sampling.is_reset() && opt.handoff > 0) {
        s.handoff = opt.handoff;
        s.length = 0;
      }
      invalidate_history();
    }
    if (!layout || inst_.sampling.is_reset() || (s.reset & ~1u)) {
      s.handoff = 0;
    }
    s.mode = 1;
    s.ready = false;
    if (rt_beauty_) {
      s.meta[0].free();
      s.meta[1].free();
      s.before.free();
      s.audit.free();
      s.diagnostic.free();
      s.bytes = 0;
    }
  }
  s.extent = data_.extent;
  s.origin = data_.offset;
  s.raster = data_.render_extent;
  s.frame = frame;
  s.camera = camera;
  s.scene_uid = original->id.session_uid;
  s.layer = layer;
  s.context = GPU_context_active_get();
  s.k = cam.brown_conrady_k;
  s.p = cam.brown_conrady_p;
  s.exposure = inst_.scene->view_settings.exposure;
  s.focal = focal;
  /* Do not specialize the original combined kernel for a pass that won't run. */
}

void Film::temporal_capture(View &view,
                            RayTraceBuffer &buffer,
                            uint64_t before,
                            gpu::Texture *combined)
{
  if (sequence_) {
    sequence_capture(view, buffer, before, combined);
    return;
  }
  if (!temporal_candidate_ || !use_reprojection_) {
    return;
  }
  TemporalState &s = *temporal_;
  const auto &opt = hwrt::film_options();
  auto &u = buffer.reconstruction;
  if (!u.published || u.owner != &view || u.last_draw == before || u.size != data_.render_extent ||
      !u.geometry[u.bank].is_valid() || !u.geometry[1 - u.bank].is_valid() || !u.links.is_valid())
  {
    s.reset |= 32u;
    return;
  }
  const uint64_t d = uint64_t(data_.extent.x) * data_.extent.y;
  const uint64_t r = uint64_t(u.size.x) * u.size.y;
  const uint64_t cap = uint64_t(opt.budget) << 20;
  const bool reactive = opt.reactive && inst_.pipelines.forward.has_receivers();
  const uint64_t cost = film_weights_ + u.virtual_bytes + 8 * d + (opt.diagnostics ? 8 * d : 8) +
                        (opt.audit ? 8 * d : 8) + (reactive ? 8 * r : 8);
  if (cost > cap) {
    s.reset |= 64u;
    s.before.free();
    s.diagnostic.free();
    s.audit.free();
    s.meta[0].free();
    s.meta[1].free();
    s.bytes = 0;
    return;
  }
  s.bytes = cost;
  if (!u.reuse || u.last_draw != s.stamp + 1) {
    s.reset |= 128u;
  }
  s.stamp = u.last_draw;
  /* Reconstruction rejects changes to light, environment, geometry, guide
   * layout and projection. Local object edits can preserve its validity,
   * but must not enter the unchanged-footprint mode. */
  s.unchanged = u.reuse && !u.local_change && !inst_.is_transforming;
  if (opt.light_history) {
    /* Independent upstream histories. Never inherit an estimator's age as a
     * number of independent display samples. */
    s.upstream = int(u.gi_ready) | (int(u.direct_ready) << 1) | (int(u.shadow_slots > 0) << 2) |
                 (int(u.nrd_active) << 3) | (int(u.nrd_full && u.spec_written) << 4);
  }
  using F = gpu::TextureFormat;
  for (Texture &tex : s.meta) {
    if (tex.ensure_2d(F::SFLOAT_16_16, data_.extent)) {
      s.reset |= 256u;
    }
  }
  s.before.ensure_2d(F::SFLOAT_16_16_16_16, reactive ? u.size : int2(1));
  s.diagnostic.ensure_2d(F::SFLOAT_16_16_16_16, opt.diagnostics ? data_.extent : int2(1));
  s.audit.ensure_2d(F::UINT_32_32, opt.audit ? data_.extent : int2(1));
  if (!s.meta[0].is_valid() || !s.meta[1].is_valid() || !s.diagnostic.is_valid() ||
      !s.audit.is_valid() || !s.before.is_valid())
  {
    s.reset |= 512u;
    return;
  }
  if (reactive) {
    gpu::Shader *sh = inst_.shaders.static_shader_get(HWRT_FILM_COVERAGE);
    if (!sh) {
      s.reset |= 1024u;
      return;
    }
    GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
    PassSimple pass("Film.ForwardBaseline");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(sh);
    pass.bind_texture("ft_base_tx", combined);
    pass.bind_image("ft_base_img", &s.before);
    pass.dispatch(int3(math::divide_ceil(u.size, int2(8)), 1));
    inst_.manager->submit(pass, view);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    s.coverage = true;
  }
  /* Borrow the already validated opaque surface pair until the end of this
   * drawing call. Both are independent of the transient G-buffer and refraction. */
  s.surface = u.geometry[u.bank];
  s.old = u.geometry[1 - u.bank];
  s.links = u.links;
  /* The velocity correction is defined in the undistorted raster. Keep
   * scaled and distorted views on their calibrated primary velocity path. */
  s.reflection_scale = 0;
  /* Object identity at a shifted ray site is not a disocclusion test on a
   * stationary scene. The receiver already has subpixel coverage history. */
  const bool fixed_view = s.unchanged && inst_.is_playback && !inst_.velocity.camera_has_motion();
  if (!fixed_view && u.virtual_pair && u.virtual_stamp == u.last_draw && u.virtual_scale > 0 &&
      data_.scaling_factor == 1 && film_percent_ == 100 && !inst_.camera.has_brown_conrady())
  {
    s.reflection[0] = u.virtual_hit[u.bank];
    s.reflection[1] = u.virtual_hit[1 - u.bank];
    s.reflection_phase = int4(u.virtual_phase[u.bank], u.virtual_phase[1 - u.bank]);
    s.reflection_scale = u.virtual_scale;
  }
}

bool Film::film_temporal_resolve(View &view)
{
  TemporalState &s = *temporal_;
  const auto &opt = hwrt::film_options();
  if (!use_reprojection_) {
    if (s.handoff > 0 && !s.length) {
      const uint64_t bytes = 8 * uint64_t(data_.extent.x) * data_.extent.y;
      if (s.bytes + bytes <= (uint64_t(opt.budget) << 20)) {
        s.snapshot.ensure_2d(gpu::TextureFormat::SFLOAT_16_16_16_16, data_.extent);
        if (s.snapshot.is_valid()) {
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
          GPU_texture_copy(s.snapshot, combined_tx_.current());
          GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
        }
      }
      if (!s.snapshot.is_valid()) {
        s.handoff = 0;
      }
    }
    return false;
  }
  gpu::Shader *sh = s.surface ? inst_.shaders.static_shader_get(HWRT_FILM_RESOLVE) : nullptr;
  if (!sh) {
    /* No guide: use the current spatial sample and invalidate display history.
     * A warped lens must also restart its progressive sample counter. */
    if (s.ready || inst_.camera.has_brown_conrady() || (s.reset & ~1u)) {
      invalidate_history();
      inst_.uniform_data.push_update();
    }
    if (inst_.camera.has_brown_conrady()) {
      use_reprojection_ = false;
    }
    s.reset |= 4096u;
    s.ready = false;
    return false;
  }
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_FRAMEBUFFER);
  PassSimple pass("Film.Reconstruct");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(sh);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_ubo("camera_prev", &(*inst_.velocity.camera_steps[STEP_PREVIOUS]));
  pass.bind_ubo("camera_curr", &(*inst_.velocity.camera_steps[STEP_CURRENT]));
  pass.bind_ubo("camera_next", &(*inst_.velocity.camera_steps[STEP_PREVIOUS]));
  pass.bind_texture("ft_color_tx", combined_final_tx_);
  pass.bind_texture("ft_depth_tx", &inst_.render_buffers.depth_tx);
  pass.bind_texture("ft_velocity_tx", &inst_.render_buffers.vector_tx);
  pass.bind_texture("ft_surface_tx", s.surface);
  pass.bind_texture("ft_previous_tx", s.old);
  pass.bind_texture("ft_links_tx", s.links);
  pass.bind_texture("ft_virtual_tx", s.reflection_scale ? s.reflection[0] : s.links);
  pass.bind_texture("ft_virtual_old_tx", s.reflection_scale ? s.reflection[1] : s.links);
  pass.push_constant("ft_virtual_phase", s.reflection_phase);
  pass.push_constant("ft_virtual_scale", s.reflection_scale);
  pass.bind_texture("ft_history_tx", &combined_tx_.current());
  pass.bind_texture("ft_meta_tx", &s.meta[s.bank]);
  pass.bind_texture("ft_base_tx", &s.before);
  pass.bind_image("ft_color_img", &combined_tx_.next());
  pass.bind_image("ft_meta_img", &s.meta[1 - s.bank]);
  pass.bind_image("ft_signal_img", &s.diagnostic);
  pass.bind_image("ft_check_img", &s.audit);
  pass.bind_image("ft_view_depth", &depth_tx_);
  pass.push_constant("ft_response", opt.response);
  pass.push_constant("ft_cross", opt.cross);
  pass.push_constant("ft_old_jitter", s.jitter);
  pass.push_constant("ft_border", temporal_border_);
  pass.push_constant("ft_scale", data_.scaling_factor);
  pass.push_constant("ft_valid", s.reset == 0u);
  pass.push_constant("ft_coverage", s.coverage);
  pass.push_constant("ft_dilate", opt.dilate);
  pass.push_constant("ft_clip", opt.clip);
  pass.push_constant("ft_neighbor",
                     opt.neighbor && opt.clip && data_.scaling_factor == 1 && film_percent_ == 100 &&
                         !inst_.camera.has_brown_conrady());
  const bool still = s.reset == 0 && inst_.is_playback && !inst_.velocity.camera_has_motion();
  /* Keep the normal response during motion. Only a verified stationary
   * opaque footprint may spend the extra display history, never new GI. */
  pass.push_constant("ft_age", float(opt.history));
  /* Upstream filter, fixed sensor, unchanged scene and visibility response. */
  pass.push_constant("ft_policy", int(s.upstream != 0) | (int(still) << 1) |
                                      (int(still && s.unchanged) << 2) |
                                      (int(opt.visibility) << 3) | (int(opt.detail) << 4));
  pass.dispatch(int3(math::divide_ceil(data_.extent, int2(8)), 1));
  inst_.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  s.bank = 1 - s.bank;
  s.mode = 2;
  s.reused = s.reset == 0u;
  s.ready = s.written = true;
  s.jitter = data_.subpixel_offset;
  s.surface = s.old = s.links = nullptr;
  s.reflection[0] = s.reflection[1] = nullptr;
  s.reflection_scale = 0;
  return true;
}

void Film::film_temporal_present()
{
  TemporalState &s = *temporal_;
  handoff_tx_ = combined_tx_.current();
  temporal_mix_ = 0.0f;
  if (s.handoff > 0 && !inst_.sampling.finished_viewport() && s.snapshot.is_valid()) {
    handoff_tx_ = s.snapshot;
    temporal_mix_ = float(s.handoff) / float(1 + s.handoff + s.length);
    --s.handoff;
    ++s.length;
    s.mode = 3;
  }
  else {
    s.snapshot.free();
    s.handoff = 0;
  }
}

static void trace_matrix(const char *name, const float4x4 &m)
{
  std::fprintf(stderr, " %s=", name);
  for (int i = 0; i < 16; ++i) {
    std::fprintf(stderr, "%s%.9g", i == 0 ? "" : ",", double(m[i / 4][i % 4]));
  }
}

/* Opt-in test readback. Use an explicit destination, never the user's current file. */
static void film_dump(uint64_t key, uint64_t draw, const char *name, gpu::Texture *tex, int channels,
                      bool integer = false)
{
  const char *dir = BLI_getenv("BLENDER_HWRT_FILM_PATH");
  if (!dir || !dir[0] || !tex) {
    return;
  }
  char leaf[96], path[FILE_MAX];
  std::snprintf(leaf, sizeof(leaf), "film_%llu_%04llu_%s.bin",
                (unsigned long long)key, (unsigned long long)draw, name);
  BLI_path_join(path, sizeof(path), dir, leaf);
  const size_t len = size_t(GPU_texture_width(tex)) * size_t(GPU_texture_height(tex)) * channels;
  std::vector<uint16_t> raw(integer ? len * 2 : len);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
  GPU_texture_read(tex, integer ? GPU_DATA_UINT : GPU_DATA_HALF_FLOAT, 0, raw.data());
  FILE *file = BLI_fopen(path, "wb");
  if (!file || std::fwrite(raw.data(), sizeof(uint16_t), raw.size(), file) != raw.size()) {
    std::fprintf(stderr, "FilmReadbackError %s\n", name);
  }
  if (file) {
    std::fclose(file);
  }
}

void Film::film_trace(const View *view)
{
  const auto &opt = hwrt::film_options();
  TemporalState &state = *temporal_;
  if (!view) {
    ++state.copies;
    if (opt.trace) {
      std::fprintf(stderr, "FilmCopy id=%llu draw=%llu copies=%llu\n",
                   (unsigned long long)state.key, (unsigned long long)state.draw,
                   (unsigned long long)state.copies);
    }
    return;
  }
  ++state.draw;
  if (!(opt.trace || opt.dump)) {
    return;
  }
  const auto &cam = inst_.camera.data_get();
  const int border = overscan_pixels_get(inst_.camera.overscan(), data_.extent);
  std::fprintf(stderr,
               "FilmDraw id=%llu draw=%llu frame=%d sample=%llu viewport=%d step=%lld "
               "stage=%d mode=%d reset=%u reuse=%d reproj=%d history=%d compute=%d "
               "output=%dx%d offset=%d,%d render=%dx%d border=%d,%d factor=%d "
               "jitter=%.9g,%.9g exposure=%.9g length=%d oidn=%d dlaa=%d "
               "lens=%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g",
               (unsigned long long)state.key, (unsigned long long)state.draw,
               inst_.scene->r.cfra, (unsigned long long)inst_.sampling.sample_index(),
               int(inst_.is_viewport()), (long long)inst_.sampling.viewport_sample_index(),
               opt.stage, state.mode, state.reset, int(state.reused), int(use_reprojection_),
               int(data_.use_history), int(use_compute_), data_.extent.x, data_.extent.y,
               data_.offset.x, data_.offset.y, data_.render_extent.x, data_.render_extent.y,
               border, data_.overscan, data_.scaling_factor, double(data_.subpixel_offset.x),
               double(data_.subpixel_offset.y), double(data_.exposure_scale), data_.samples_len,
               int(oidn_output_valid_), int(dlaa_output_valid_), double(cam.brown_conrady_k.x),
               double(cam.brown_conrady_k.y), double(cam.brown_conrady_k.z),
               double(cam.brown_conrady_k.w), double(cam.brown_conrady_p.x),
               double(cam.brown_conrady_p.y), double(cam.brown_conrady_p.z),
               double(cam.brown_conrady_p.w));
  std::fprintf(stderr, " mix=%.6f bytes=%llu coverage=%d generation=%llu",
               double(temporal_mix_), (unsigned long long)(state.bytes +
                  (state.snapshot.is_valid() ? uint64_t(8) * data_.extent.x * data_.extent.y : 0)),
               int(state.coverage), (unsigned long long)state.stamp);
  const float2 scale = film_scale();
  std::fprintf(stderr, " pct=%d scale=%.9g,%.9g reason=%d weights=%llu lens_motion=%d",
               film_percent_, double(scale.x), double(scale.y), film_scale_reason_,
               (unsigned long long)film_weights_, int(film_lens_motion_));
  std::fprintf(stderr, " upstream=%d exclude=%d display=%d cats=%u writer=%d",
               state.upstream, temporal_exclusion_, data_.display_id, uint(enabled_categories_),
               writer_);
  std::fprintf(stderr, " core=%d present=%d aux=%d sample_clock=%u paid=%d sum_bytes=%llu fp32=%d",
               int(rt_beauty_), int(rt_present_), int(needs_auxiliary_),
               inst_.sampling.film_index(), integrator_ ? integrator_->count : 0,
               static_cast<unsigned long long>(integrator_ ? integrator_->bytes : 0),
               int(integrator_ && integrator_->full));
  trace_matrix("camera", cam.persmat);
  trace_matrix("view", view->persmat());
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
  if (opt.dump && inst_.is_viewport() && BLI_getenv("BLENDER_HWRT_FILM_PATH")) {
    const int burst = hwrt::Options::integer("BLENDER_HWRT_FILM_BURST", 0, 0, 12);
    if (burst > 0 && inst_.is_playback && data_.combined_id >= 0 && display_combined_tx_) {
      if (!state.burst) {
        state.burst = std::make_unique<TemporalState::Burst>();
      }
      auto &b = *state.burst;
      const int frame = inst_.scene->r.cfra;
      const int delay = hwrt::Options::integer("BLENDER_HWRT_FILM_DELAY", 4, 0, 1024);
      if (b.seen == 0 || b.last != frame) {
        b.seen++;
        b.last = frame;
        const uint64_t bytes = uint64_t(data_.extent.x) * data_.extent.y * 8;
        if (b.seen > delay && b.used < burst && bytes * (b.used + 1) <= (256ULL << 20) &&
            GPU_texture_width(display_combined_tx_) == data_.extent.x &&
            GPU_texture_height(display_combined_tx_) == data_.extent.y &&
            GPU_texture_format(display_combined_tx_) == gpu::TextureFormat::SFLOAT_16_16_16_16)
        {
          Texture &snapshot = b.frames[b.used];
          snapshot.ensure_2d(gpu::TextureFormat::SFLOAT_16_16_16_16, data_.extent);
          if (snapshot.is_valid()) {
            GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                               GPU_BARRIER_FRAMEBUFFER);
            GPU_texture_copy(snapshot, display_combined_tx_);
            b.draw[b.used] = state.draw;
            b.frame[b.used++] = frame;
          }
        }
      }
    }
    if (state.burst && !inst_.is_playback) {
      auto &b = *state.burst;
      for (int i = 0; i < b.used; ++i) {
        film_dump(state.key, b.draw[i], "burst", b.frames[i], 4);
        std::fprintf(stderr, "FilmBurst id=%llu draw=%llu frame=%d\n",
                     (unsigned long long)state.key, (unsigned long long)b.draw[i], b.frame[i]);
      }
      state.burst.reset();
    }
    if (burst > 0) {
      return;
    }
  }
  if (opt.dump && state.draw <= uint64_t(opt.dump) && data_.combined_id >= 0 &&
      !inst_.camera.is_panoramic() && !dlss_direct_ &&
      inst_.scene->r.cfra >= hwrt::Options::integer("BLENDER_HWRT_FILM_FROM", 0, -1048574, 1048574) &&
      inst_.scene->r.cfra <= hwrt::Options::integer("BLENDER_HWRT_FILM_TO", 1048574, -1048574, 1048574))
  {
    const bool masks_only = hwrt::Options::flag("BLENDER_HWRT_FILM_MASKS_ONLY", false);
    if (!masks_only) {
      const bool result_only = hwrt::Options::flag("BLENDER_HWRT_FILM_RESULT_ONLY", false);
      if (!result_only) {
        film_dump(state.key, state.draw, "input", combined_final_tx_, 4);
      }
      if (!result_only || (inst_.is_viewport() ? (inst_.is_playback && use_reprojection_) :
                                                 inst_.sampling.finished()))
      {
        film_dump(state.key, state.draw, "color", display_combined_tx_, 4);
      }
    }
    if (state.written) {
      if (!masks_only) {
        film_dump(state.key, state.draw, "meta", state.meta[state.bank], 2);
      }
      if (opt.diagnostics) {
        film_dump(state.key, state.draw, "signal", state.diagnostic, 4);
      }
      if (opt.audit) {
        film_dump(state.key, state.draw, "audit", state.audit, 2, true);
      }
    }
    if (temporal_mix_ > 0.0f) {
      film_dump(state.key, state.draw, "hold", handoff_tx_, 4);
    }
  }
}
}  // namespace blender::eevee
