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
#include "engines/eevee/eevee_offline_schedule.hh"
#include "engines/eevee/eevee_raytrace_shared.hh"
#include "hwrt_options.hh"
#include "hwrt_film.hh"

namespace blender::eevee {

gpu::Texture *RayTraceBuffer::DiffuseHistory::render(Instance &inst, View &view, int2 extent,
                                                     Reconstruction &reconstruction,
                                                     FunctionRef<void()> trace_reflections)
{
  const SceneHWRT &settings = inst.scene->hwrt;
  const int policy_key = settings.gi_features | (settings.gi_light_samples << 8) |
                         (settings.debug_mode << 12) | (settings.gi_reconstruction << 20);
  if (gi_policy != policy_key) {
    gi_bank_valid = false;
    reusable = false;
    grid_epoch = 0;
    reconstruction.reuse = false;
    gi_policy = policy_key;
  }
  const int mode = settings.gi_reconstruction;
  const int scale = ELEM(mode, 1, 4) ? 1 : 2;
  const int group = inst.film.lighting_group();
  const int count = inst.film.quality_output() ? 3 :
                                                 std::clamp(settings.gi_samples, 1, 64) * group;
  const float max_length = std::max(settings.gi_distance, 0.01f);
  const int current = inst.scene->r.cfra;
  const int2 low = math::divide_ceil(extent, int2(scale));
  const bool temporal = settings.debug_mode < 10 && mode == 0 && inst.is_viewport() &&
                        !inst.is_viewport_image_render && inst.sampling.interactive_mode();
  const bool sources = settings.debug_mode >= 12;
  const bool visualize = settings.debug_mode >= 10;
  /* Sparse irradiance must be reconstructed before albedo modulation. Its
   * variance cannot be distinguished from real HDR detail in the beauty buffer. */
  const bool filter = !visualize && !ELEM(mode, 1, 2) &&
                      !(settings.raster.ray_tracing_options.denoise_stages &
                        RAYTRACE_EEVEE_SKIP_DIFFUSE_FILTER);
  const bool adaptive = filter && (settings.gi_features & 1) != 0 &&
                        !ELEM(settings.cache_mode, 10, 15, 17);
  /* The extra directions are independent samples. Do not write them into a
   * single-candidate reservoir or change its proposal mass. */
  const float bonus = temporal && adaptive && count == 1 && reconstruction.active &&
                              reconstruction.mode != 0 ?
                          inst.film.extra_gi_samples() : -1.0f;
  const bool augmented = bonus >= 0.0f;
  const bool resample = !augmented && filter && count == 1 && (settings.gi_features & 4) != 0 &&
                        !(settings.gi_features & 2);
  guarded = (settings.gi_features & 8) != 0;
  const Object *camera_id = inst.camera_orig_object ? inst.camera_orig_object : inst.scene->camera;
  const uint64_t version = inst.rt_scene.radiance_version();
  const uint64_t sky = inst.world.environment_version();
  constexpr auto format = gpu::TextureFormat::SFLOAT_16_16_16_16;
  constexpr eGPUTextureUsage use = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
  const bool resized = frames[0].ensure_2d_array(format, extent, 2, use);
  bool valid = false;
  const bool reconstruct = filter && reconstruction.active && reconstruction.mode != 0;
  const int directional = reconstruct ? reconstruction.directional : 0;
  if (temporal && !reconstruct) {
    const bool changed = frames[1].ensure_2d_array(format, extent, 2, use);
    valid = reusable && filtered == filter && !resized && !changed && samples == count && distance == max_length &&
            clamp == settings.gi_clamp && camera_id == camera && version == lighting &&
            environment == sky && (frame == current || frame == current - 1) &&
            !inst.camera.camera_changed() && !inst.camera.overscan_changed() &&
            !inst.velocity.camera_changed_projection() && !inst.is_transforming &&
            inst.film.get_data().use_history;
  }
  else {
    /* Keep the binding valid without a second full-size history in reference renders. */
    frames[1].ensure_2d_array(format, int2(1), 2, use);
    index = 1;
    valid = reconstruct && temporal && reusable && reconstruction.reuse;
  }
  /* One cache per view. Reflective updates alias the exhausted primary links.
   * Cap both tables, the larger scratch queue, alignment and counters together. */
  const bool diagnostic = BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS") != nullptr;
  const int requested = !sources && ELEM(settings.cache_mode, 5, 6, 7, 8, 9, 11, 12, 13, 14, 16) && !ELEM(mode, 1, 2) ?
                            settings.cache_mode : 0;
  const bool paths = requested >= 9;
  const bool reference = !sources && ELEM(settings.cache_mode, 10, 15, 17) && !ELEM(mode, 1, 2);
  const bool compact = requested >= 13;
  const int depth_flag = (paths || reference) && settings.cache_mode >= 14 ?
                             (settings.cache_mode >= 16 ? HWRT_PATH_FOUR : HWRT_PATH_THREE) :
                             0;
  /* Shared layout with GridStorage::primary_words. In compact mode the
   * previous primary snapshot is never read, only the active slot indices
   * and alternate-candidate array survive. Keep both at full capacity. */
  const size_t prefix = compact ? HWRT_COMPACT_HEADER_WORDS : 0u;
  const size_t words = (compact ? HWRT_COMPACT_SLOT_WORDS : HWRT_GRID_SLOT_WORDS) +
                       (paths ? HWRT_PATH_WORDS : 0u);
  const size_t pixels = size_t(low.x) * low.y;
  constexpr size_t budget = 64 * 1024 * 1024;
  int slots = pixels > (1u << 20) ? (1 << 20) : (1 << 18);
  if (paths) {
    slots = std::min(slots, 1 << 18);
  }
  constexpr size_t report_size = HWRT_GRID_REPORT_WORDS * sizeof(uint);
  const int refl_scale = std::max(
      1, power_of_2_max_i(settings.raster.ray_tracing_options.resolution_scale));
  const int2 refl = math::divide_ceil(extent, int2(refl_scale));
  const size_t refl_pixels = size_t(refl.x) * refl.y;
  int secondary = 0;
  int stride_log = 0;
  const int2 tiles = math::divide_ceil(low, int2(4));
  const size_t transient = paths ? std::max(pixels, size_t(tiles.x) * tiles.y * 12) : pixels;
  size_t scratch_words = transient;
  const RaytraceEEVEE &options = settings.raster.ray_tracing_options;
  const bool sharing = (options.flag & RAYTRACE_EEVEE_HWRT_SHARED_IRRADIANCE) &&
                       !(options.flag & RAYTRACE_EEVEE_HWRT_DEBUG);
  if (requested && sharing && settings.gi_secondary && inst.raytracing.wants_hwrt() &&
      GPU_max_compute_shader_storage_blocks() >= 19 &&
      GPU_max_shader_storage_buffer_bindings() >= 19 &&
      inst.shaders.static_shader_get(HWRT_REFLECTION_GRID) &&
      inst.shaders.static_shader_get(HWRT_MIRROR_MERGE))
  {
    /* Reuse dead primary links for the three closure lists. Each selected
     * reflection contributes exactly nine words. Never truncate a live list. */
    const int primary = std::min(slots, 1 << 19);
    const size_t main_words = prefix + words * primary;
    /* At full tracing resolution the receiver links may dominate. Reduce the
     * secondary snapshot first to preserve primary coverage at the same cap. */
    for (int reflected = primary / 2; reflected >= (1 << 16) && !secondary; reflected >>= 1) {
      const size_t permanent = main_words + size_t(HWRT_MIRROR_SLOT_WORDS) * reflected;
      for (int shift = 3; shift <= 7; shift++) {
        const size_t group = size_t(1) << shift;
        const size_t candidates = ((refl_pixels + group - 1) / group) * 3 *
                                  HWRT_MIRROR_RECORD_WORDS;
        const size_t work = std::max(transient, candidates);
        const size_t need = ((permanent + work + 3) / 4) * sizeof(uint4);
        if (need + report_size <= budget && need <= GPU_max_storage_buffer_size() &&
            GPU_max_work_group_count(0) >= primary / 64) {
          slots = primary;
          secondary = reflected;
          stride_log = shift;
          scratch_words = work;
          break;
        }
      }
    }
  }
  auto bytes_for = [&](int n) {
    return ((prefix + words * n + scratch_words + size_t(HWRT_MIRROR_SLOT_WORDS) * secondary + 3) / 4) * sizeof(uint4);
  };
  while (slots >= (1 << 16) &&
         (bytes_for(slots) + report_size > budget ||
          bytes_for(slots) > GPU_max_storage_buffer_size() ||
          GPU_max_work_group_count(0) < slots / 64))
  {
    slots >>= 1;
  }
  bool enabled = requested && slots >= (1 << 16) && pixels > 0 &&
                 bytes_for(slots) <= GPU_max_storage_buffer_size() &&
                 GPU_max_work_group_count(0) >= slots / 64 &&
                 GPU_max_compute_shader_storage_blocks() >= 8 &&
                 GPU_max_shader_storage_buffer_bindings() >= 8 &&
                 !(diagnostic && BLI_getenv("BLENDER_HWRT_TEST_CACHE_UNAVAILABLE"));
  if (enabled && (!inst.shaders.static_shader_get(HWRT_GRID_MERGE) ||
                  !inst.shaders.static_shader_get(HWRT_GRID_QUERY) ||
                  (requested == 8 && !inst.shaders.static_shader_get(HWRT_GRID_CLASSIFY)))) {
    enabled = false;
  }
  if (enabled && grid_bytes != bytes_for(slots) && GPU_mem_stats_supported()) {
    int device = 0, available = 0;
    GPU_mem_stats_get(&device, &available);
    if (device > 0 && (available <= 0 || size_t(available) * 1024 < bytes_for(slots) + budget)) {
      enabled = false;
    }
  }
  const size_t size = enabled ? bytes_for(slots) : 16;
  if (!counters) {
    counters.reset(GPU_storagebuf_create_ex(report_size, nullptr, GPU_USAGE_DYNAMIC, "SHaRCReport"));
  }
  if (!grid || size != grid_bytes) {
    grid.reset();
    grid_epoch = 0;
    grid.reset(GPU_storagebuf_create_ex(size, nullptr, GPU_USAGE_DEVICE_ONLY, "SHaRCGrid"));
    if (!grid && enabled) {
      enabled = false;
      grid.reset(GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DEVICE_ONLY, "SHaRCEmpty"));
    }
    grid_bytes = enabled ? size : 16;
  }
  if (requested && !enabled) {
    inst.info_append_i18n("辐射缓存不可用，已回退到漫反射追踪");
  }
  const int sample = int(inst.sampling.sample_index());
  /* Treat the user spacing as an upper bound at high sample densities. */
  const float precision_scale = compact && count > 8 ? 8.0f / float(count) : 1.0f;
  const float spacing = std::clamp(settings.cache_spacing * precision_scale,
                                   0.03125f, 1.0f);
  const uint64_t geometry = inst.rt_scene.surface_version();
  const int active = enabled ? requested : 0;
  const bool changed_mirror = mirror_slots != secondary || mirror_log != stride_log ||
                              (secondary && mirror_size != refl);
  /* Replacing the old per-pixel denoiser must not disable independent SHaRC
   * snapshots. Require matching provenance even for a fresh G5 geometry bank. */
  const bool continuous_view = reconstruct ?
                                   reconstruction.reuse && reusable && filtered == filter &&
                                       !reconstruction.local_change :
                                   valid;
  float3 dirty_low(0.0f), dirty_high(0.0f);
  const bool local_grid = guarded && enabled && compact && temporal && reusable &&
                          !inst.camera.camera_changed() && !inst.camera.overscan_changed() &&
                          !inst.velocity.camera_changed_projection() &&
                          inst.film.get_data().use_history &&
                          inst.rt_scene.changed_bounds(grid_geometry, dirty_low, dirty_high) &&
                          inst.shaders.static_shader_get(HWRT_GRID_INVALIDATE);
  const bool same_frame = frame == current ||
                          (temporal && (local_grid || ((reconstruct || resample || guarded) && continuous_view)) &&
                           frame == current - 1);
  const bool consecutive = (temporal ? continuous_view : sample > 0 && sample == grid_sample + 1) &&
                           !resized && grid_scale == scale && grid_mode == active &&
                           grid_geometry == geometry && same_frame && camera == camera_id &&
                           lighting == version && environment == sky && samples == count &&
                           distance == max_length && clamp == settings.gi_clamp &&
                           !inst.is_transforming && temporal == grid_temporal;
  const bool reset_grid = changed_mirror || !grid_epoch || grid_epoch >= 65534 || resized ||
                          grid_mode != active || grid_scale != scale || grid_spacing != spacing ||
                          (!local_grid && grid_geometry != geometry) || grid_temporal != temporal || filtered != filter ||
                          camera != camera_id || !same_frame || lighting != version ||
                          environment != sky || samples != count || distance != max_length ||
                          clamp != settings.gi_clamp || inst.is_transforming ||
                          (temporal ? (!continuous_view && !local_grid) : sample != grid_sample + 1);
  if (reference || local_grid || grid_mode != active || (enabled && reset_grid)) {
    valid = false;
  }
  if (enabled && reset_grid) {
    GPU_storagebuf_clear_to_zero(grid.get());
    grid_epoch = 0;
  }
  grid_epoch = enabled ? grid_epoch + 1 : 0;
  grid_sample = sample;
  grid_mode = active;
  grid_slots = enabled ? slots : 0;
  mirror_slots = enabled ? secondary : 0;
  mirror_log = enabled ? stride_log : 0;
  mirror_base = mirror_slots ? int(prefix + words * slots + scratch_words) : 0;
  mirror_size = mirror_slots ? refl : int2(0);
  grid_geometry = geometry;
  grid_spacing = spacing;
  grid_scale = scale;
  grid_temporal = temporal;
  const bool classify = active == 8 && grid_epoch > 1 && count >= 2 && count <= 4;
  if (diagnostic || classify) {
    GPU_storagebuf_clear_to_zero(counters.get());
  }
  const bool guided = !reconstruct && active == 8 && filter && !temporal && count >= 2 && count <= 4;
  const int path_flags = depth_flag | (enabled && compact ? HWRT_PATH_COMPACT : 0) |
                         (enabled && paths ? HWRT_PATH : 0) |
                         (reference || (!enabled && paths) ? HWRT_PATH_REFERENCE : 0) |
                         (active == 11 ? HWRT_PATH_DIRECTION : 0) |
                         (active == 12 ? HWRT_PATH_RESPONSIVE : 0) |
                         (settings.debug_mode == 10 ? HWRT_PATH_SUPPORT : 0) |
                         (settings.debug_mode == 11 ? HWRT_PATH_DEPTH : 0);
  const bool filtered_fast = active == 7 && filter;
  const bool recursive = compact && enabled && BLI_getenv("BLENDER_HWRT_RECURSIVE");
  /* A guarded cache consumes committed slots for both primary and mirror
   * reads. Publish updates only after the shared reflection scratch is dead. */
  const bool defer_update = recursive || ((guarded || group > 1) && enabled && compact);
  const bool screen_audit = diagnostic && BLI_getenv("BLENDER_HWRT_SCREEN_AUDIT");
  const size_t segment_size = pixels * 8;
  const bool segment_sites_enabled = sharing && settings.gi_secondary && defer_update &&
      active == 13 && !recursive && guarded && !resample && group == 1 && !visualize &&
      !reference && !screen_audit && reconstruct && scale == 2 && mode == 0 &&
      inst.is_hwrt_engine && inst.lights.has_receiver_tokens() && !inst.film.dlss_enabled() &&
      settings.gi_samples == 1 && (inst.film.quality_output() || temporal) &&
      size + segment_size + report_size + 1024 * 1024 <= budget &&
      hwrt::Options::flag("BLENDER_HWRT_SEGMENT_SHARE", true);
  /* Independent one-ray primary and environment dimensions. Leave the
   * adaptive multi-ray and exact reference sequences untouched. */
  const int requested_net = hwrt::Options::integer("BLENDER_HWRT_GI_NET", 0, 0, 5);
  /* Reproject sparse RR irradiance only once it has spatial support.
   * Never change reference, grid or multi-ray sampling. */
  const bool rr_sparse = inst.film.ray_reconstruction() && filter && !reconstruct &&
                         mode == 0 && !requested && !reference && count == 1;
  const int net = reconstruct && count == group && hwrt::options().stage >= 3 &&
                          requested_net != 0 ?
                      requested_net : 0;
  const int guide = reconstruct && hwrt::options().stage >= 3 ?
                        hwrt::Options::integer("BLENDER_HWRT_GI_GUIDE", 0, 0, 2) : 0;
  if (hwrt::options().stats) {
    std::fprintf(stderr, "HWRTStrata net=%d guide=%d\n", net, guide);
  }
  int reuse_flags = 0;
  const int features = (segment_sites_enabled ? HWRT_GI_SEGMENT : 0) |
                       (guarded ? HWRT_GI_GEOMETRY_GUARD : 0) |
                       (net << HWRT_GI_NET_SHIFT) | (directional == 2 ? HWRT_GI_L1 : 0) |
                       (recursive ? HWRT_PATH_RECURSIVE : 0) |
                       (screen_audit ? HWRT_SCREEN_AUDIT : 0) | path_flags | (diagnostic ? HWRT_GRID_COUNTS : 0) |
                       (temporal ? HWRT_GRID_TEMPORAL : 0) |
                       (guided ? HWRT_GRID_VARIANCE : 0) |
                       ((ELEM(active, 6, 8) || filtered_fast) && count <= 4 ? HWRT_GRID_INTERLEAVED : 0);
  auto bind_grid = [&](PassSimple &pass, bool use, bool updating = false) {
    pass.bind_ssbo("grid_words", grid.get());
    pass.bind_ssbo("grid_counts", counters.get());
    pass.push_constant("grid_slots", use ? slots : 0);
    pass.push_constant("grid_epoch", grid_epoch);
    pass.push_constant("grid_spacing", spacing);
    const int cache_policy = (use || active == 8) ? std::min(active, 9) - 4 : 0;
    pass.push_constant("grid_flags", cache_policy | features | reuse_flags | (updating ? HWRT_PATH_UPDATE : 0));
  };
  if (enabled || diagnostic) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }

  if (local_grid && !reset_grid) {
    PassSimple pass("SHaRC.InvalidateMovedBounds");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GRID_INVALIDATE));
    pass.bind_ssbo("grid_words", grid.get());
    pass.push_constant("grid_slots", slots);
    pass.push_constant("grid_spacing", spacing);
    pass.push_constant("grid_flags", int(HWRT_PATH | HWRT_PATH_COMPACT));
    pass.push_constant("grid_epoch", grid_epoch);
    pass.push_constant("gi_dirty_low", dirty_low);
    pass.push_constant("gi_dirty_high", dirty_high);
    pass.push_constant("dirty_mirror_base", mirror_base);
    pass.push_constant("dirty_mirror_slots", mirror_slots);
    pass.dispatch(int3(slots / 64, 1, 1));
    ScopedDispatchLabel profile("gi.invalidate");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass, view);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }

  /* Still RR has no previous-frame observations. Stratify four directions
   * per sparse receiver within the same camera sample, including repairs. */
  const int trace_count = rr_sparse && !inst.is_viewport() ? 4 : count;
  const bool reveal_budget = (rr_sparse || (adaptive && !reconstruct && !requested &&
                                           !reference && !resample && count == 1)) &&
                             temporal && valid;
  /* Sample rotation is independent of the G5 write bank. */
  const bool rotate = !inst.is_viewport() && hwrt::film_options().stage >= 6 &&
                      hwrt::film_options().frame_seed;
  const uint rotation = (uint(hwrt::options().seed) + (rotate ? uint(current) : 0u)) * 25173u;
  sequence = (valid || (reconstruct && temporal && continuous_view)) ?
                 (sequence + 1) & 65535 :
                 int((inst.sampling.sample_index() + (net ? rotation & ~15u : rotation)) & 65535);
  /* Only the low 16 bits feed transport. The high tag selects a common
   * receiver permutation for queue compaction, classification and tracing. */
  const bool permute = hwrt::film_options().receivers && scale == 2 && !inst.film.dlss_enabled();
  const int receiver_sequence = permute ?
      ((int(inst.sampling.film_index() & 16383u)) | 65536) : sequence;
  if (hwrt::film_options().trace) {
    std::fprintf(stderr, "FilmWork frame=%d clock=%u sample=%llu sequence=%d receiver=%d "
                         "scale=%d count=%d group=%d reconstruct=%d\n",
                 current, inst.sampling.draw_sequence(),
                 static_cast<unsigned long long>(inst.sampling.sample_index()), sequence,
                 receiver_sequence, scale, trace_count, group, int(reconstruct));
  }
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTGIHistory valid=%d temporal=%d frame=%d sequence=%d lighting=%llu "
                 "environment=%llu view=%d consecutive=%d size=%d\n",
                 int(valid), int(temporal), current, sequence,
                 static_cast<unsigned long long>(version), static_cast<unsigned long long>(sky),
                 int(camera_id == camera), int(frame == current || frame == current - 1),
                 int(!resized));
    if (rr_sparse) {
      std::fprintf(stderr, "HWRTSparseRR base=%d reveal=%d grazing_max=%d\n",
                   trace_count, reveal_budget ? 4 : trace_count, reveal_budget ? 4 : trace_count);
    }
    std::fprintf(stderr,
                 "HWRTGI width=%d height=%d trace_x=%d trace_y=%d mode=%d rays=%d "
                 "lights=%d textures=%d cache=%d ddgi=0 secondary=%d\n",
                 extent.x, extent.y, low.x, low.y, mode, trace_count, inst.rt_scene.light_count(),
                 int(inst.rt_scene.textures_ready()), active,
                 int(settings.gi_secondary && inst.raytracing.wants_hwrt()));
  }

  GPU_debug_group_begin("HWRT Diffuse");
  TextureFromPool raw;
  raw.acquire_2d_array(low, (directional ? 3 : 2) + int(segment_sites_enabled), format, use);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  /* With the scene MIS control, always evaluate the extracted disk as a
   * directional light. Preserve the explicit legacy raw-cube experiment. */
  const bool raw_sky = inst.full_gi_environment() && !(settings.gi_features & 16);
  const float sun_limit = (raw_sky || inst.world.has_volume_absorption()) ?
                              0.0f : inst.world.sun_threshold();
  const char *mis = BLI_getenv("BLENDER_HWRT_SKY_MIS");
  const uint64_t generation = inst.sphere_probes.hwrt_capture();
  const int sky_default = (settings.gi_features & 16) != 0 && !ELEM(mode, 1, 2) && !reference ?
                              ((settings.gi_features & 6) != 0 ? 2 : 1) : 0;
  const int requested_mis = mis ? (STREQ(mis, "2") ? 2 : STREQ(mis, "1") ? 1 : 0) :
                                  sky_default;
  int strategy = generation && requested_mis && inst.shaders.static_shader_get(HWRT_SKY_BUILD) ?
                     requested_mis : 0;
  static const bool quantiles = hwrt::Options::flag("BLENDER_HWRT_SKY_INDEX", true);
  constexpr int sky_intervals = 64 * 129;
  /* Reserve 128 row maxima and one peak-to-mean ratio even without the
   * inverse index. No ray reads an inactive distribution. */
  /* Round to a complete 16-byte storage-buffer block. */
  const size_t table_bytes = (256 * 128 + 128 + 132 + (quantiles ? sky_intervals : 0)) *
                             sizeof(float);
  static const bool adapt_sky = hwrt::Options::flag("BLENDER_HWRT_SKY_BALANCE", false);
  if (strategy && table_bytes + size + report_size + 32 > budget) {
    strategy = 0;
  }
  if (!strategy && !sky_table) {
    sky_table.reset(GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DEVICE_ONLY, "HWRTEmptyCDF"));
  }
  if (strategy && generation != capture) {
    if (!capture) {
      sky_table.reset(GPU_storagebuf_create_ex(table_bytes, nullptr,
                                               GPU_USAGE_DEVICE_ONLY, "HWRTEnvCDF"));
    }
    if (!sky_table) {
      strategy = 0;
      sky_table.reset(GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DEVICE_ONLY, "HWRTEmptyCDF"));
    }
    else {
      for (int stage = 0; stage < (quantiles ? 3 : 2); ++stage) {
        PassSimple pass("HWRT.Sky.Build");
        pass.init();
        pass.shader_set(inst.shaders.static_shader_get(HWRT_SKY_BUILD));
        inst.sphere_probes.bind_hwrt_world(pass);
        pass.bind_ssbo("sky_cdf", sky_table.get());
        pass.push_constant("sky_sun_limit", sun_limit);
        pass.push_constant("sky_step", stage);
        pass.dispatch(int3(stage == 2 ? sky_intervals / 32 : stage == 1 ? 1 : 4, 1, 1));
        pass.barrier(GPU_BARRIER_SHADER_STORAGE);
        ScopedDispatchLabel profile("gi.sky");
        rt_mark(inst, gpu_dispatch_label);
        inst.manager->submit(pass, view);
      }
      capture = generation;
    }
  }
  const size_t needed = ((pixels + 3) / 4) * sizeof(uint4);
  /* Optional receiver storage may borrow a larger per-view allowance only by
   * explicit request. Never change grid size, transport or enable an estimator. */
  const bool want_queue = hwrt::Options::flag("BLENDER_HWRT_GI_QUEUE", resample && count == 1);
  const bool want_spatial = !augmented && !(settings.gi_features & 2) &&
                            hwrt::Options::flag("BLENDER_HWRT_GI_SPATIAL", resample);
  const size_t receiver_limit = want_queue && want_spatial ?
                                    size_t(hwrt::Options::integer(
                                        "BLENDER_HWRT_GI_BUFFER_MIB", 64, 64, 512)) << 20 :
                                    budget;
  const int2 repair_tiles = math::divide_ceil(extent, int2(8));
  const size_t full_pixels = size_t(extent.x) * size_t(extent.y);
  const size_t strip = size_t(repair_tiles.x) * 64;
  const size_t mask_words = size_t(repair_tiles.x) * size_t(repair_tiles.y) * 2;
  const size_t repair_size = ((strip + mask_words + 3) / 4) * sizeof(uint4);
  static const int local_weight = hwrt::Options::integer("BLENDER_HWRT_GI_TILE_PRIORITY", 54, 0, 100);
  const bool local_feedback = local_weight && augmented && temporal && reconstruct &&
                              !reference && !visualize && scale == 2 && mode == 0 &&
                              !inst.film.dlss_enabled() && hwrt::film_options().quality == 1;
  const size_t feedback_bytes = size_t(repair_tiles.x) * size_t(repair_tiles.y) * 2 * 8;
  const size_t fixed_base = size + report_size + table_bytes + 32 +
                            (segment_sites_enabled ? segment_size : 0);
  /* Reserve repair coverage before optional demand maps. Local feedback
   * and single-proposal resampling are mutually exclusive. */
  const bool reserve_feedback = local_feedback &&
      fixed_base + feedback_bytes + (adaptive ? repair_size : 0) + 16 <= receiver_limit;
  const size_t fixed = fixed_base + (reserve_feedback ? feedback_bytes : 16);
  const bool tile_repair = adaptive && scale == 2 && full_pixels > 0 &&
                           full_pixels <= (size_t(1) << 30) &&
                           repair_tiles.x <= GPU_max_work_group_count(0) &&
                           repair_tiles.y + 1 <= GPU_max_work_group_count(1) &&
                           repair_size <= GPU_max_storage_buffer_size() &&
                           fixed + 16 + repair_size <= receiver_limit;
  /* Price every candidate configuration with the repair pool attached. */
  const size_t overhead = fixed + (tile_repair ? repair_size : 0);
  bool compact_receivers = want_queue && pixels > 0 &&
                           pixels <= (size_t(1) << 30) &&
                           needed + overhead <= receiver_limit &&
                           needed <= GPU_max_storage_buffer_size() &&
                           (pixels + 63) / 64 <= size_t(GPU_max_work_group_count(0)) &&
                           inst.shaders.static_shader_get(HWRT_RECEIVERS);
  /* Persistent, fresh-only one-sample reservoirs follow the compact queue.
   * Keep both banks within the per-view storage budget or bypass reuse. */
  const size_t bank = pixels * HWRT_GI_RECORD * sizeof(uint);
  /* Prefer one fresh spatial bank over disabling all reuse when history
   * would exceed the view cap. Never address a second bank in that case. */
  const bool history = hwrt::Options::flag("BLENDER_HWRT_GI_TEMPORAL", resample) &&
                       (!reconstruct || temporal) &&
                       needed + 2 * bank + overhead <= receiver_limit &&
                       needed + 2 * bank <= GPU_max_storage_buffer_size();
  const size_t capacity = needed + bank * (history ? 2 : 1);
  bool spatial_gi = compact_receivers && !visualize && trace_count == 1 && strategy != 1 &&
                    (settings.cache_mode == 0 || (compact && enabled)) &&
                    want_spatial &&
                    capacity + overhead <= receiver_limit &&
                    capacity <= GPU_max_storage_buffer_size();
  bool pressure = false;
  if (spatial_gi && capacity > budget && receiver_bytes != capacity) {
    /* A larger request must have confirmed headroom for the new allocation.
     * Previous buffers can still be in flight on a different submission. */
    int device = 0, available = 0;
    if (GPU_mem_stats_supported()) {
      GPU_mem_stats_get(&device, &available);
    }
    pressure = device <= 0 || available <= 0 || size_t(available) * 1024 < capacity + budget;
    spatial_gi &= !pressure;
  }
  if (resample && !spatial_gi && !BLI_getenv("BLENDER_HWRT_GI_QUEUE")) {
    compact_receivers = false;
  }
  const size_t allocation = spatial_gi ? capacity : compact_receivers ? needed : 16;
  bool previous = spatial_gi && history && consecutive && receivers &&
                        receiver_bytes == allocation && gi_bank_valid;
  gi_bank_valid = false;
  if (!receivers || receiver_bytes != allocation) {
    receivers.reset(GPU_storagebuf_create_ex(allocation, nullptr, GPU_USAGE_DEVICE_ONLY,
                                             "HWRTReceivers"));
    receiver_bytes = allocation;
    if (!receivers) {
      spatial_gi = false;
      compact_receivers = false;
      receiver_bytes = 16;
      receivers.reset(GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DEVICE_ONLY, "HWRTEmptyQueue"));
    }
  }
  if (hwrt::options().stats && want_spatial) {
    const size_t required = capacity + overhead;
    const char *reason = spatial_gi ? "ok" :
                         !want_queue ? "queue_disabled" :
                         visualize || trace_count != 1 || strategy == 1 ? "incompatible_mode" :
                         !(settings.cache_mode == 0 || (compact && enabled)) ? "cache_mode" :
                         required > receiver_limit ? "budget" :
                         pressure ? "memory_headroom" :
                         capacity > GPU_max_storage_buffer_size() ? "device_limit" :
                         !compact_receivers && allocation > 16 ? "allocation" : "queue_unavailable";
    std::fprintf(stderr,
                 "EEVEE_RT_BUDGET feature=G5 frame=%d requested=1 active=%d reused=%d banks=%d "
                 "bytes=%llu limit=%llu reason=%s fallback=%s allocated_queue=%llu\n",
                 inst.scene->r.cfra, int(spatial_gi), int(previous), spatial_gi ? 1 + int(history) : 0,
                 (unsigned long long)required, (unsigned long long)receiver_limit, reason,
                 spatial_gi ? "none" : compact_receivers ? "queue_only" : "direct",
                 (unsigned long long)receiver_bytes);
  }
  bool sparse = tile_repair && fixed + receiver_bytes + repair_size <= receiver_limit;
  if (!sparse || repair_size != repair_bytes) {
    repairs.reset();
    repair_bytes = 0;
    if (sparse) {
      repairs.reset(GPU_storagebuf_create_ex(
          repair_size, nullptr, GPU_USAGE_DEVICE_ONLY, "HWRTUnsupportedPixels"));
      repair_bytes = repairs ? repair_size : 0;
    }
  }
  sparse &= bool(repairs);
  if (sparse) {
    GPU_storagebuf_clear_to_zero(repairs.get());
    repair_cmd.clear_to_zero();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  previous &= spatial_gi;
  const bool write_odd = previous && !gi_bank_odd;
  const int write_base = spatial_gi ?
                             int((needed + (write_odd ? bank : 0)) / sizeof(uint)) : 0;
  /* Do not change the proposal PDF of a stored cosine reservoir, a raw
   * reference, or an adaptive path used for training. */
  const int emitters = (settings.gi_features & 2) && (filter || sources) && !reference &&
                       !spatial_gi && strategy != 1 &&
                       settings.gi_clamp <= 0.0f ? inst.rt_scene.gi_emitter_count() : 0;
  const int ris = (filter || sources) && !reference && inst.rt_scene.light_count() >= 8 ?
                      std::clamp(settings.gi_light_samples, 0, 2) : 0;
  for (int i = 0; i < 4; i++) {
    gi_inputs[i] = projection[i];
  }
  gi_inputs[4] = depth_row;
  gi_inputs[5] = float4(float(emitters), float(ris), float(adaptive), float(resample));
  const bool receiver_keys = spatial_gi && resample && inst.lights.has_receiver_tokens();
  gi_inputs[6] = float4(float(settings.debug_mode), float(receiver_keys), 0.0f, 0.0f);
  const bool links_ready = augmented && reconstruction.reuse && reconstruction.links.is_valid() &&
                           reconstruction.links.size().xy() == extent;
  /* Evaluate the immutable previous importance map. One record per 8x8
   * display tile, one writer per tile. A cold frame gets the original budget.
   * Changes to camera, light, material, scale or mode invalidate both ages. */
  bool prioritize = reserve_feedback && !spatial_gi;
  const int2 demand_size = prioritize ? repair_tiles : int2(1);
  const bool new_a = demand[0].ensure_2d_array(format, demand_size, 1, use);
  const bool new_b = demand[1].ensure_2d_array(format, demand_size, 1, use);
  if (!demand[0].is_valid() || !demand[1].is_valid()) {
    prioritize = false;
    for (auto &map : demand) {
      map.ensure_2d_array(format, int2(1), 1, use);
    }
  }
  if (hwrt::options().stats || hwrt::film_options().trace) {
    std::fprintf(stderr,
                 "RTGIStorage frame=%d grid=%llu queue=%llu repair=%llu feedback=%llu "
                 "site=%llu cdf=%llu planned=%llu limit=%llu active=%d\n",
                 current, (unsigned long long)grid_bytes, (unsigned long long)receiver_bytes,
                 (unsigned long long)repair_bytes, (unsigned long long)(prioritize ? feedback_bytes : 16),
                 (unsigned long long)(segment_sites_enabled ? segment_size : 0),
                 (unsigned long long)(capture ? table_bytes : 16),
                 (unsigned long long)(fixed + receiver_bytes + repair_bytes),
                 (unsigned long long)receiver_limit, int(prioritize));
  }
  const bool demand_ready = prioritize && demand_valid && consecutive && links_ready &&
                            !new_a && !new_b && (!enabled || !reset_grid) && !local_grid;
  gi_inputs[6].z = demand_ready ? float(local_weight) * 0.01f : 0.0f;
  /* An explicit sequence seed. Do not reseed independent output by time
   * unless the user enabled the Film per-frame seed. */
  gi_inputs[6].w = float(rotation & 65535u);
  demand_valid = false;
  if (!links_ready) {
    fallback_links.ensure_2d(gpu::TextureFormat::UINT_32_32, int2(1));
  }
  const auto &film_opt = hwrt::film_options();
  const bool play_net = inst.is_playback && temporal;
  const bool use_net = !spatial_gi && filter && !reference && !visualize &&
                       !inst.film.dlss_enabled();
  static const bool lattice = hwrt::Options::flag("BLENDER_HWRT_GI_LATTICE", false);
  const bool exposure = lattice && use_net && inst.film.quality_output() && trace_count == 3;
  const int direction_net = exposure ? 3 : use_net && play_net ? (lattice ? 2 : 1) : 0;
  const int film_phase = direction_net ? int(inst.sampling.film_index() & 65535u) : -1;
  gi_inputs[7] = float4(bonus, float(links_ready), float(direction_net), float(film_phase));
  if (film_opt.trace) {
    std::fprintf(stderr,
                 "FilmGI frame=%d sample=%llu scheme=%d phase=%d spatial=%d links=%d "
                 "extra=%.3f base=%d scale=%d sparse=%d priority=%d feedback=%d\n",
                 current, (unsigned long long)inst.sampling.sample_index(),
                 direction_net, film_phase, int(spatial_gi), int(links_ready),
                 double(bonus), trace_count, scale, int(sparse), int(prioritize), int(demand_ready));
  }
  gi_inputs.push_update();
  if (hwrt::options().stats) {
    std::fprintf(stderr, "HWRTGIPlan emitters=%d ris=%d sparse=%d reuse=%d repair_bytes=%llu\n",
                 emitters, ris, int(sparse), int(spatial_gi),
                 static_cast<unsigned long long>(repair_bytes));
  }
  auto trace = [&](bool repair, bool updating = false, bool reuse = false) {
    const bool queued = repair ? sparse : compact_receivers && !updating;
    if (queued && !repair && !reuse) {
      receiver_cmd.clear_to_zero();
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
      PassSimple queue("HWRT.Diffuse.Compact");
      queue.init();
      queue.shader_set(inst.shaders.static_shader_get(HWRT_RECEIVERS));
      queue.bind_resources(inst.gbuffer);
      queue.bind_ssbo("receiver_cmd", &receiver_cmd);
      queue.bind_ssbo("receivers", receivers.get());
      queue.bind_image("gi_raw_img", &raw);
      queue.push_constant("gi_extent", extent);
      queue.push_constant("gi_scale", scale);
      queue.push_constant("gi_sequence", receiver_sequence);
      queue.push_constant("gi_bank", write_base);
      queue.dispatch(int3(math::divide_ceil(low, int2(8)), 1));
      queue.barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND | GPU_BARRIER_SHADER_IMAGE_ACCESS);
      ScopedDispatchLabel profile("gi.compact");
      rt_mark(inst, gpu_dispatch_label);
      inst.manager->submit(queue, view);
    }
    PassSimple pass(reuse ? "HWRT.GI.Resample" : updating ? "SHaRC.Path.Update" : repair ? "HWRT.Diffuse.Repair" : "HWRT.Diffuse.Trace");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    gpu::Shader *shader = inst.shaders.static_shader_get(HWRT_GI_TRACE);
    static const bool variants = hwrt::Options::flag("BLENDER_HWRT_SPECIALIZE", true);
    const bool simple = variants && active == 13 && enabled && !spatial_gi && !recursive &&
                        emitters == 0 && !screen_audit && settings.debug_mode == 0 &&
                        !reference && depth_flag == 0;
    pass.specialize_constant(shader, "gi_simple_paths", simple);
    pass.specialize_constant(shader, "gi_object_lights",
                             !variants || inst.rt_scene.light_count() != 0);
    pass.shader_set(shader);
    bind_grid(pass, enabled && (!repair || paths), updating);
    inst.rt_scene.bind_resources(pass);
    inst.rt_scene.bind_textures(pass);
    inst.sphere_probes.bind_hwrt_world(pass);
    pass.bind_ubo("hit_sun_buf", &inst.world.sunlight);
    pass.push_constant("hit_sun_limit", sun_limit);
    pass.bind_resources(inst.gbuffer);
    pass.bind_resources(inst.sphere_probes);
    pass.bind_texture("gi_depth_tx", &inst.render_buffers.depth_tx);
    if (repair) {
      pass.bind_image("gi_raw_img", &frames[1 - index]);
    }
    else {
      pass.bind_image("gi_raw_img", &raw);
    }
    inst.rt_scene.bind_gi_emitters(pass);
    if (receiver_keys) {
      inst.lights.bind_receiver_tokens(pass);
    }
    else {
      pass.bind_ssbo("u_receivers", &gi_inputs);
    }
    pass.bind_ssbo("gi_inputs", &gi_inputs);
    pass.bind_texture("gi_motion_tx", &inst.render_buffers.vector_tx);
    pass.bind_texture("gi_noise_tx", inst.pipelines.utility_tx);
    pass.bind_texture("gi_links_tx", links_ready ? &reconstruction.links : &fallback_links);
    pass.push_constant("queued", queued);
    const bool split_sky = adapt_sky && strategy == 2 && simple && !updating &&
                           !repair && !reuse && (exposure || (augmented && play_net)) &&
                           group == 1 && !guided && !mis;
    pass.push_constant("sky_mode", strategy | (strategy && quantiles ? 4 : 0) |
                                      (split_sky ? 8 : 0));
    pass.bind_ssbo("sky_cdf", sky_table.get());
    pass.bind_ssbo("receiver_cmd", repair && sparse ? &repair_cmd : &receiver_cmd);
    pass.bind_ssbo("receivers", repair && sparse ? repairs.get() : receivers.get());
    pass.push_constant("gi_repair", repair);
    pass.bind_texture("gi_support_tx",
                      demand_ready && !repair && !updating ? &demand[demand_bank] : &frames[index]);
    pass.push_constant("gi_adaptive",
                       (reveal_budget && (!spatial_gi || repair)) ||
                           (filter && group == 1 && count >= 2 && count < 4));
    pass.push_constant("gi_group", group);
    pass.push_constant("gi_extent", extent);
    pass.push_constant("gi_scale", repair ? 1 : scale);
    pass.push_constant("gi_count", trace_count);
    pass.push_constant("gi_lights", inst.rt_scene.light_count());
    pass.push_constant("gi_sequence", permute ?
                           (sequence | ((receiver_sequence & 16383) << 16) | (1 << 30)) :
                           sequence);
    const int offset = (group - 1) * (int(inst.sampling.sample_index()) - 1);
    pass.push_constant("gi_subsequence", offset);
    pass.push_constant("gi_distance", max_length);
    pass.push_constant("gi_clamp", settings.gi_clamp);
    pass.push_constant("gi_textured", inst.rt_scene.textures_ready());
    if (queued) {
      pass.dispatch(repair ? repair_cmd : receiver_cmd);
    }
    else {
      pass.dispatch(int3(math::divide_ceil(updating ? tiles : repair ? extent : low, int2(8)), 1));
    }
    ScopedDispatchLabel profile(reuse ? "gi.reconnect" : updating ? "gi.tail" : repair ? "gi.repair" : "gi.primary");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass, view);
  };
  if (classify) {
    PassSimple pass("SHaRC.Classify");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GRID_CLASSIFY));
    bind_grid(pass, true);
    pass.bind_resources(inst.gbuffer);
    pass.bind_texture("budget_depth_tx", &inst.render_buffers.depth_tx);
    pass.push_constant("budget_scale", scale);
    pass.push_constant("budget_sequence", receiver_sequence);
    pass.dispatch(int3(math::divide_ceil(low, int2(8)), 1));
    ScopedDispatchLabel profile("gi.classify");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass, view);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  auto update_paths = [&]() {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    trace(false, true);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    PassSimple pass("SHaRC.Path.Resolve");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GRID_MERGE));
    bind_grid(pass, true, true);
    pass.bind_image("grid_raw_img", &raw);
    pass.bind_texture("grid_depth_tx", &inst.render_buffers.depth_tx);
    pass.bind_texture("grid_header_tx", &inst.gbuffer.header_tx);
    pass.push_constant("grid_scale", scale);
    const int limit = compact ? std::min(slots, tiles.x * tiles.y) : slots;
    pass.dispatch(int3((limit + 63) / 64, 1, 1));
    ScopedDispatchLabel profile("gi.path_merge");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass, view);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  };
  if (enabled && paths && !defer_update) {
    update_paths();
  }
  reuse_flags = spatial_gi ? HWRT_GI_STORE |
                                 (write_odd ? HWRT_GI_ODD : 0) : 0;
  trace(false);
  if (inst.rt_output.enabled) {
    auto &receipt = inst.rt_output;
    ++receipt.gi;
    receipt.directions += trace_count;
    if (trace_count == 3 && inst.film.quality_output()) {
      receipt.quality |= receipt.bit;
    }
  }
  if (spatial_gi) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    reuse_flags |= HWRT_GI_RESAMPLE | (previous ? HWRT_GI_PREVIOUS : 0);
    trace(false, false, true);
    reuse_flags = 0;
    gi_bank_odd = write_odd;
    gi_bank_valid = history;
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  if (enabled && !compact) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    for (const bool query : {false, true}) {
      PassSimple pass(query ? "SHaRC.Query" : "SHaRC.Merge");
      pass.init();
      pass.state_set(DRW_STATE_NO_DRAW);
      pass.shader_set(inst.shaders.static_shader_get(query ? HWRT_GRID_QUERY : HWRT_GRID_MERGE));
      bind_grid(pass, true);
      pass.bind_image("grid_raw_img", &raw);
      pass.bind_texture("grid_depth_tx", &inst.render_buffers.depth_tx);
      pass.bind_texture("grid_header_tx", &inst.gbuffer.header_tx);
      pass.push_constant("grid_scale", scale);
      pass.dispatch(query ? int3(math::divide_ceil(low, int2(8)), 1) : int3(slots / 64, 1, 1));
      ScopedDispatchLabel profile(query ? "gi.query" : "gi.merge");
      rt_mark(inst, gpu_dispatch_label);
      inst.manager->submit(pass, view);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                         GPU_BARRIER_TEXTURE_FETCH);
    }
  }

  {
    PassSimple pass("HWRT.Diffuse.Resolve");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GI_RESOLVE));
    pass.bind_resources(inst.gbuffer);
    pass.bind_texture("gi_raw_tx", &raw);
    pass.bind_texture("gi_depth_tx", &inst.render_buffers.depth_tx);
    pass.bind_texture("gi_velocity_tx", &inst.render_buffers.vector_tx);
    pass.bind_texture("gi_previous_tx", demand_ready ? &demand[demand_bank] : &frames[index]);
    pass.bind_image("gi_demand_img", &demand[1 - demand_bank]);
    if (guide) {
      pass.bind_texture("gi_surface_tx", &reconstruction.geometry[1 - reconstruction.bank]);
    }
    else {
      pass.bind_texture("gi_surface_tx", &inst.render_buffers.object_id_tx);
    }
    pass.bind_image("gi_resolved_img", &frames[1 - index]);
    pass.push_constant("gi_scale", scale);
    pass.push_constant("gi_mode", mode);
    pass.bind_ssbo("repair_cmd", &repair_cmd);
    pass.bind_ssbo("repair_pixels", sparse ? repairs.get() : receivers.get());
    pass.push_constant("queue_holes", sparse);
    pass.bind_ssbo("resolve_counts", counters.get());
    pass.push_constant("count_holes", classify && scale == 2);
    pass.push_constant("gi_history", valid && !reconstruct && !rr_sparse);
    pass.push_constant("gi_guided", guided);
    static const bool local_resolve = hwrt::Options::flag("BLENDER_HWRT_GI_SHARED", true);
    const bool cooperative = local_resolve && scale == 2 && !ELEM(mode, 1, 2);
    pass.push_constant("gi_directional", directional | (diagnostic ? 4 : 0) | (guide << 3) |
                                              (adaptive && !reconstruct ? 32 : 0) |
                                              (prioritize ? 64 : 0) | (demand_ready ? 128 : 0) |
                                              (cooperative ? 256 : 0));
    pass.push_constant("gi_prev_projection", projection);
    pass.push_constant("gi_prev_depth_row", depth_row);
    pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
    ScopedDispatchLabel profile("gi.resolve");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass, view);
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  if (scale == 2 && mode != 2) {
    /* A sparse exact repair avoids dark pixels on wires, bevels and depth discontinuities. */
    if (classify) {
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    }
    if (sparse) {
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND);
    }
    trace(true);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  if (defer_update) {
    /* Mirror merge consumes the shared scratch before path records overwrite it.
     * Primary, repair, mirror and update all see the same committed path slots. */
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    segment_sites = segment_sites_enabled ? raw.gpu_texture() : nullptr;
    trace_reflections();
    segment_sites = nullptr;
    update_paths();
  }
  if (diagnostic) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    uint4 command(0u);
    if (compact_receivers) {
      GPU_storagebuf_read(receiver_cmd, &command);
    }
    std::fprintf(stderr,
                 "HWRTTransport mis=%d capture=%llu queued=%d receivers=%u groups=%u extra_bytes=%llu\n",
                 strategy, static_cast<unsigned long long>(capture), int(compact_receivers),
                 command.w, command.x,
                 static_cast<unsigned long long>(receiver_bytes + repair_bytes + 32 + (capture ? table_bytes : 16)));
    uint v[HWRT_GRID_REPORT_WORDS] = {};
    GPU_storagebuf_read(counters.get(), v);

    std::fprintf(stderr, "HWRTSegmentShare sample=%d used=%u\n", grid_sample, v[88]);
    if (directional) {
      std::fprintf(stderr,
                   "HWRTDirectional mode=%d examined=%u applied=%u clamped=%u dc=%u\n",
                   directional, v[64], v[65], v[66], v[67]);
    }
    std::fprintf(stderr, "HWRTRayBudget proposals=%u repair=%u traced=%u sky=%u escaped=%u updates=%u\n",
                 v[1], v[2], v[70], v[68], v[69], v[71]);
    std::fprintf(stderr, "HWRTGISources emissive_hits=%u env_hits=%u candidates=%u visible=%u "
                         "reverse=%u reconnect=%u rejected=%u extra=%u\n",
                 v[72], v[73], v[74], v[75], v[76], v[77], v[78], v[79]);
    std::fprintf(stderr, "HWRTGIResolve inactive=%u holes=%u outside=%u empty=%u "
                         "normal=%u depth=%u brightness_limited=%u accepted=%u\n",
                 v[80], v[81], v[82], v[83], v[84], v[85], v[86], v[87]);
    std::fprintf(stderr, "RTSkyBudget frame=%d sample=%llu original=%u allocated=%u "
                         "visibility=%u open=%u reduced=%u\n",
                 current, (unsigned long long)inst.sampling.sample_index(), v[89], v[90],
                 v[68], v[69], v[91]);
    std::fprintf(stderr, "HWRTG5 requested=%d active=%d previous=%d compact=%d rays=%d strategy=%d\n",
                 int(want_spatial), int(spatial_gi),
                 int(previous), int(compact), count, strategy);
    std::fprintf(stderr, "HWRTGIBank enabled=%d previous=%d stored=%u temporal_pairs=%u temporal_hits=%u bytes=%llu\n",
                 int(spatial_gi), int(previous), v[60], v[61], v[62],
                 static_cast<unsigned long long>(spatial_gi ? capacity - needed : 0));
    std::fprintf(stderr, "HWRTGIReuse pairs=%u reconnected=%u chosen=%u\n", v[57], v[58], v[59]);
    std::fprintf(stderr,
                 "HWRTPath screen=%u candidate=%u near=%u recursive=%d trained1=%u trained2=%u "
                 "tail_hits=%u tail_rays=%u primary_hits=%u\n",
                 v[48], v[49], v[50], int(recursive), v[51], v[52], v[53], v[54], v[55]);
    std::fprintf(stderr,
                 "SHaRC mode=%d sample=%d epoch=%d reset=%d slots=%d bytes=%llu "
                 "primary=%u rays=%u repair=%u skipped=%u saved=%u cells=%u "
                 "merged=%u rejected=%u limited=%u hits=%u used=%u history=%u bonus=%u full=%u "
                 "low=%u mid=%u high=%u sparse=%u holes=%u "
                 "update=%u terminal=%u writes=%u resolved=%u overflow=%u stopped=%u "
                 "occupied=%u faded=%u firefly=%u continued=%u\n",
                 active, sample, grid_epoch, int(reset_grid), enabled ? slots : 0,
                 static_cast<unsigned long long>(grid_bytes + report_size),
                 v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13],
                 v[16], v[17], v[18], v[19], v[20], v[38], v[39], v[40], v[41], v[42], v[43],
                 v[44], v[45], v[46], v[47]);
  }

  raw.release();
  if (reconstruct) {
    ScopedDispatchLabel profile("gi.reconstruction");
    rt_mark(inst, gpu_dispatch_label);
    reconstruction.filter(inst, view, frames[1 - index], scale);
  }
  else if (filter) {
    /* Leave the raw reference modes unchanged. Reconstruct irradiance before material
     * modulation, including exact repair pixels. Never filter into our own source. */
    TextureFromPool scratch;
    scratch.acquire_2d_array(extent, 2, format, use);
    /* Alternating destinations require an even pass count. Guide bits are
     * scratch data only and are removed on the final pass. */
    static constexpr int variance_stride[] = {1, 2, 4, 8, 3, 1};
    /* An odd final stride breaks the even lattice. The previous frame is
     * read only on the last pass, so history never recirculates through the blur. */
    static constexpr int spatial_stride[] = {2, 5, 11, 7, 17, 9};
    const bool short_rr = adaptive && rr_sparse && valid && temporal;
    const int passes = short_rr ? 4 : (guided || rr_sparse) ? 6 : 2;
    for (int iteration = 0; iteration < passes; iteration++) {
      PassSimple pass("HWRT.Diffuse.Wavelet");
      pass.init();
      pass.state_set(DRW_STATE_NO_DRAW);
      pass.shader_set(inst.shaders.static_shader_get(HWRT_GI_WAVELET));
      pass.bind_texture("gi_depth_tx", &inst.render_buffers.depth_tx);
      if (iteration % 2 == 0) {
        pass.bind_texture("gi_source_tx", &frames[1 - index]);
        pass.bind_image("gi_dest_img", &scratch);
      }
      else {
        pass.bind_texture("gi_source_tx", &scratch);
        pass.bind_image("gi_dest_img", &frames[1 - index]);
      }
      const int stride = guided ? variance_stride[iteration] :
                         rr_sparse ? spatial_stride[short_rr && iteration == 3 ? 5 : iteration] :
                                     scale << iteration;
      const int policy = !guided ? 0 : iteration < 2 ? 1 : iteration == passes - 1 ? 3 : 2;
      /* Negative policy selects outlier control after spatial support exists. */
      const bool robust = rr_sparse && iteration == (temporal ? 2 : 3);
      pass.push_constant("gi_policy", robust ? -1 :
                         adaptive && !guided && !rr_sparse && iteration == 1 ? 4 : policy);
      pass.push_constant("gi_stride", stride);
      pass.bind_texture("gi_velocity_tx", &inst.render_buffers.vector_tx);
      pass.bind_texture("gi_previous_tx", &frames[index]);
      pass.push_constant("gi_history", rr_sparse && valid && iteration == passes - 1);
      pass.push_constant("gi_prev_projection", projection);
      pass.push_constant("gi_prev_depth_row", depth_row);
      pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
      ScopedDispatchLabel profile("gi.wavelet");
      rt_mark(inst, gpu_dispatch_label);
      inst.manager->submit(pass, view);
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    }
    scratch.release();
  }
  filtered = filter;
  GPU_debug_group_end();

  if (prioritize) {
    demand_bank = 1 - demand_bank;
    demand_valid = true;
  }
  index = 1 - index;
  frame = current;
  samples = count;
  distance = max_length;
  clamp = settings.gi_clamp;
  lighting = version;
  environment = sky;
  camera = camera_id;
  reusable = temporal;
  projection = view.persmat();
  const float4x4 &m = view.viewmat();
  depth_row = -float4(m[0][2], m[1][2], m[2][2], m[3][2]);
  if (!defer_update) {
    trace_reflections();
  }
  return frames[index].gpu_texture();
}

void RayTraceBuffer::DiffuseHistory::bind_shared(PassSimple &pass,
                                                  const int closure,
                                                  const bool diagnostic) const
{
  pass.bind_ssbo("grid_words", grid.get());
  pass.bind_ssbo("mirror_counts", counters.get());
  pass.push_constant("grid_slots", grid_slots);
  pass.push_constant("grid_epoch", grid_epoch);
  pass.push_constant("grid_spacing", grid_spacing);
  pass.push_constant("grid_flags",
                     (guarded ? HWRT_GI_GEOMETRY_GUARD : 0) |
                     (std::min(grid_mode, 9) - 4) | (grid_mode >= 9 ? HWRT_PATH : 0) |
                         (grid_mode >= 13 ? HWRT_PATH_COMPACT : 0) |
                         (grid_mode >= 13 && BLI_getenv("BLENDER_HWRT_DEEP_MIRROR") ?
                              HWRT_PATH_RECURSIVE : 0) |
                         (grid_mode == 11 ? HWRT_PATH_DIRECTION : 0) |
                         (grid_mode == 12 ? HWRT_PATH_RESPONSIVE : 0) | (diagnostic ? HWRT_GRID_COUNTS : 0) | HWRT_GRID_MIRROR);
  pass.push_constant("mirror_base", mirror_base);
  pass.push_constant("mirror_slots", mirror_slots);
  pass.push_constant("mirror_log", mirror_log);
  pass.push_constant("mirror_bin", closure);
}

void RayTraceBuffer::DiffuseHistory::merge_shared(Instance &inst, const bool diagnostic) const
{
  if (mirror_slots) {
    PassSimple pass("SHaRC.Mirror.Merge");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_MIRROR_MERGE));
    bind_shared(pass, 0, diagnostic);
    pass.dispatch(int3(mirror_slots / 64, 1, 1));
    ScopedDispatchLabel profile("gi.mirror_merge");
    rt_mark(inst, gpu_dispatch_label);
    inst.manager->submit(pass);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  if (diagnostic) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    uint v[HWRT_GRID_REPORT_WORDS] = {};
    GPU_storagebuf_read(counters.get(), v);
    std::fprintf(stderr,
                 "SHaRCMirror mode=%d sample=%d slots=%d shift=%d eligible=%u rough=%u visible=%u "
                 "bounded=%u found=%u accepted=%u reused=%u blended=%u candidates=%u prior=%u "
                 "outside=%u writes=%u resolved=%u combined=%u full=%u limited=%u offscreen=%u deep_hits=%u\n",
                 grid_mode, grid_sample, mirror_slots, mirror_log, v[21], v[22], v[23], v[24],
                 v[25], v[26], v[27], v[28], v[29], v[30], v[31], v[32], v[33], v[34], v[35], v[36], v[37], v[56]);
  }
}

}  // namespace blender::eevee
