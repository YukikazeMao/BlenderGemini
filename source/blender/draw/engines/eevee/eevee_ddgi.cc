/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_ddgi.hh"
#include "eevee_instance.hh"

#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "DNA_lightprobe_types.h"
#include "DNA_object_types.h"

#include "GPU_capabilities.hh"

namespace blender::eevee {

void DDGIModule::ensure_dummy_textures()
{
  const eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_READ;
  if (!dummy_black_tx_.is_valid()) {
    dummy_black_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), usage);
    dummy_black_tx_.clear(float4(0.0f));
  }
  if (!dummy_dist_tx_.is_valid()) {
    dummy_dist_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_32_32, int2(1), usage);
    dummy_dist_tx_.clear(float4(100.0f, 10000.0f, 0.0f, 0.0f));
  }
  if (!dummy_probe_data_tx_.is_valid()) {
    dummy_probe_data_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), usage);
    dummy_probe_data_tx_.clear(float4(0.0f));
  }
}

float4 DDGIModule::random_unit_quaternion(int frame_index)
{
  /* Low-discrepancy Shoemake uniform random unit quaternion using R3 sequence. */
  const float n = float((frame_index & 0xFFFF) + 1);
  const float u1 = math::fract(n * 0.7548776662466927f);
  const float u2 = math::fract(n * 0.5698402909980532f);
  const float u3 = math::fract(n * 0.4301597090019468f);

  const float a = sqrtf(std::max(1.0f - u1, 0.0f));
  const float b = sqrtf(std::max(u1, 0.0f));
  const float theta1 = 2.0f * M_PI * u2;
  const float theta2 = 2.0f * M_PI * u3;

  return math::normalize(
      float4(a * sinf(theta1), a * cosf(theta1), b * sinf(theta2), b * cosf(theta2)));
}

void DDGIModule::init()
{
  ensure_dummy_textures();
  const SceneEEVEE &sce_eevee = inst_.settings();

  /* Respect panoramic camera raytracing disablement & hardware ray query capability. */
  const bool is_panoramic = inst_.camera.is_panoramic();
  enabled_ = !inst_.is_hwrt_engine && (sce_eevee.ddgi_flags & SCE_EEVEE_DDGI_ENABLED) != 0 &&
             RTSceneModule::is_supported() && !is_panoramic;
  debug_probes_ = !inst_.is_hwrt_engine && (sce_eevee.ddgi_flags & SCE_EEVEE_DDGI_DEBUG_PROBES) != 0;

  rays_per_probe_ = std::clamp(sce_eevee.ddgi_rays_per_probe, 32, 256);
}

bool DDGIModule::is_active() const
{
  return enabled_ && has_active_volume_ && inst_.rt_scene.is_valid() && atlas_ready_;
}

void DDGIModule::begin_sync()
{
  has_active_volume_ = false;
  atlas_ready_ = false;
  volume_candidates_.clear();

}

void DDGIModule::sync_object(const ObjectRef &ob_ref)
{
  if (!enabled_ || ob_ref.object == nullptr) {
    return;
  }

  const Object *ob = ob_ref.object;
  if (ob->type == OB_LIGHTPROBE && ob->data != nullptr) {
    const blender::LightProbe &prb = DRW_object_get_data_for_drawing<const blender::LightProbe>(
        *ob);
    if (prb.type == LIGHTPROBE_TYPE_DDGI) {
      const float4x4 &obmat = ob_ref.object_to_world();
      /* Skip degenerate / zero-scale volumes whose inverse matrix would produce NaN/Inf. */
      if (std::abs(math::determinant(float3x3(obmat))) <= 1e-8f) {
        return;
      }
      VolumeCandidate candidate{};
      candidate.volume_to_world = obmat;
      candidate.world_to_volume = math::invert(obmat);
      candidate.probe_counts = int3(std::clamp(prb.ddgi_resolution[0], 2, 64),
                                    std::clamp(prb.ddgi_resolution[1], 2, 64),
                                    std::clamp(prb.ddgi_resolution[2], 2, 64));
      candidate.intensity_scale = std::max(prb.ddgi_intensity_scale, 0.0f);
      candidate.use_relocation = (prb.ddgi_flag & LIGHTPROBE_DDGI_USE_RELOCATION) != 0;
      candidate.use_classification = (prb.ddgi_flag & LIGHTPROBE_DDGI_USE_CLASSIFICATION) != 0;
      volume_candidates_.append(candidate);
    }
  }
}

bool DDGIModule::select_closest_volume()
{
  if (volume_candidates_.is_empty()) {
    has_active_volume_ = false;
    return false;
  }

  const float3 cam_pos = inst_.camera.data_get().viewinv.location();
  int best_idx = 0;
  float best_dist_sq = math::distance_squared(cam_pos,
                                              volume_candidates_[0].volume_to_world.location());
  for (int i = 1; i < int(volume_candidates_.size()); i++) {
    const float dist_sq = math::distance_squared(cam_pos,
                                                 volume_candidates_[i].volume_to_world.location());
    if (dist_sq < best_dist_sq) {
      best_dist_sq = dist_sq;
      best_idx = i;
    }
  }

  const VolumeCandidate &chosen = volume_candidates_[best_idx];
  const bool changed = !has_active_volume_ || volume_to_world_ != chosen.volume_to_world ||
                       probe_counts_ != chosen.probe_counts ||
                       use_relocation_ != chosen.use_relocation ||
                       use_classification_ != chosen.use_classification ||
                       volume_intensity_scale_ != chosen.intensity_scale;
  has_active_volume_ = true;
  volume_to_world_ = chosen.volume_to_world;
  world_to_volume_ = chosen.world_to_volume;
  probe_counts_ = chosen.probe_counts;
  volume_intensity_scale_ = chosen.intensity_scale;
  use_relocation_ = chosen.use_relocation;
  use_classification_ = chosen.use_classification;
  return changed;
}

void DDGIModule::reset_history_textures(const DDGIVolumeData &data)
{
  const float init_dist = std::min(data.params.z, data.intensity_and_bounce.z);
  irradiance_tx_.clear(float4(0.0f));
  distance_tx_.clear(float4(init_dist, init_dist * init_dist, 0.0f, 0.0f));
  probe_data_tx_.clear(float4(0.0f));
  frame_index_ = 0;
  is_first_frame_ = true;
}

void DDGIModule::end_sync(const RTSceneModule::Changes &changes)
{
  const bool lights_changed = changes.lights;
  const bool irradiance_reset_needed = changes.irradiance_reset;
  if (has_active_volume_ && inst_.rt_scene.is_valid()) {
    atlas_ready_ = ensure_atlas_textures();
  }

  const bool active = is_active();
  const DDGIVolumeData &previous = volume_buf_;
  const bool was_active = (previous.flags_and_frame.x & DDGI_FLAG_ENABLED) != 0;
  if (!active && !was_active) {
    return;
  }

  const DDGIVolumeData data = active ? volume_data() : DDGIVolumeData{};
  const int changed_flags = (previous.flags_and_frame.x ^ data.flags_and_frame.x) &
                            ~DDGI_FLAG_FIRST_FRAME;
  const bool history_changed =
      active && (!was_active || previous.volume_to_world != data.volume_to_world ||
                 previous.probe_counts_and_rays != data.probe_counts_and_rays ||
                 (changed_flags & (DDGI_FLAG_RELOCATION | DDGI_FLAG_CLASSIFICATION)) != 0 ||
                 previous.params.z != data.params.z ||
                 previous.intensity_and_bounce.y != data.intensity_and_bounce.y);

  const float current_scene_time = float(inst_.scene->r.cfra) + inst_.scene->r.subframe;
  const bool frame_changed = has_last_scene_time_ && (current_scene_time != last_scene_time_);
  last_scene_time_ = current_scene_time;
  has_last_scene_time_ = true;
  const bool is_time_stepping = inst_.is_playback || frame_changed;
  const bool do_irradiance_reset = active && irradiance_reset_needed && !is_time_stepping;

  if (history_changed) {
    reset_history_textures(data);
    irradiance_warmup_needed_ = false;
    light_adapt_frames_ = 0;
  }
  else if (do_irradiance_reset) {
    /* When paused on a frame and editing material Emission or Light shader nodes, clear only
     * irradiance history (keeping distance moments & probe relocation intact) and run a fast
     * warmup so editing emission up or down converges monotonically instead of creeping brighter
     * on unconverged viewport history. */
    irradiance_tx_.clear(float4(0.0f));
    irradiance_warmup_needed_ = true;
    light_adapt_frames_ = 0;
  }
  else if (active && lights_changed) {
    /* Keep irradiance history intact during timeline playback / scrubbing or rotating lights
     * (e.g. animated light cookies or Sun) so temporal hysteresis prevents flickering. */
    if (!is_time_stepping) {
      light_adapt_frames_ = 6;
    }
  }

  /* The viewport may already have completed its sample budget. Start fresh when the
   * effective probe settings change so that the next redraw uses the new settings. */
  const bool appearance_changed =
      history_changed || changed_flags != 0 ||
      previous.spacing_yz_and_bias.zw() != data.spacing_yz_and_bias.zw() ||
      previous.intensity_and_bounce.x != data.intensity_and_bounce.x;
  if (inst_.is_viewport() &&
      (appearance_changed || lights_changed || do_irradiance_reset ||
       previous.params.x != data.params.x))
  {
    inst_.sampling.reset();
    if (appearance_changed || do_irradiance_reset) {
      inst_.film.invalidate_history();
    }
  }

  volume_buf_ = data;
  if (!active) {
    volume_buf_.push_update();
  }
}

bool DDGIModule::ensure_atlas_textures()
{
  const eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

  const int probes_xz = probe_counts_.x * probe_counts_.z;
  const int probes_y = probe_counts_.y;
  const int total_probes = probes_xz * probes_y;

  const int max_groups_x = std::max({int(divide_ceil_u(uint(rays_per_probe_), 32u)),
                                     int(divide_ceil_u(uint(total_probes), 64u)),
                                     probes_xz});
  if (max_groups_x > GPU_max_work_group_count(0) ||
      total_probes > GPU_max_work_group_count(1))
  {
    inst_.info_append_i18n("DDGI probe grid exceeds the GPU compute dispatch limits");
    return false;
  }

  using gpu::TextureFormat;
  struct TextureLayout {
    Texture &texture;
    int2 extent;
    TextureFormat format;
    int bytes_per_texel;
  };
  const TextureLayout layouts[] = {
      {irradiance_tx_,
       int2(probes_xz, probes_y) * DDGI_IRRADIANCE_TILE_RES,
       TextureFormat::SFLOAT_16_16_16_16,
       8},
      {distance_tx_,
       int2(probes_xz, probes_y) * DDGI_DISTANCE_TILE_RES,
       TextureFormat::SFLOAT_32_32,
       8},
      {ray_hit_tx_, int2(rays_per_probe_, total_probes), TextureFormat::SFLOAT_16_16_16_16, 8},
      {probe_data_tx_, int2(probes_xz, probes_y), TextureFormat::SFLOAT_16_16_16_16, 8},
  };

  const int max_texture_size = GPU_max_texture_size();
  int64_t allocation_bytes = 0;
  for (const TextureLayout &layout : layouts) {
    if (math::reduce_max(layout.extent) > max_texture_size) {
      inst_.info_append_i18n("DDGI probe grid exceeds the GPU texture size limit");
      return false;
    }
    if (!layout.texture.is_valid() || layout.texture.size().xy() != layout.extent) {
      allocation_bytes += int64_t(layout.extent.x) * layout.extent.y * layout.bytes_per_texel;
    }
  }
  if (allocation_bytes > 0 && GPU_mem_stats_supported()) {
    int total_kib, free_kib;
    GPU_mem_stats_get(&total_kib, &free_kib);
    if (total_kib > 0 && allocation_bytes > int64_t(free_kib) * 1024) {
      inst_.info_append_i18n("Insufficient GPU memory for the DDGI probe grid");
      return false;
    }
  }

  for (const TextureLayout &layout : layouts) {
    layout.texture.ensure_2d(layout.format, layout.extent, usage_rw);
    if (!layout.texture.is_valid()) {
      for (const TextureLayout &allocated : layouts) {
        allocated.texture.free();
      }
      inst_.info_append_i18n("Could not allocate the DDGI probe textures");
      return false;
    }
  }

  return true;
}

DDGIVolumeData DDGIModule::volume_data() const
{
  const SceneEEVEE &sce_eevee = inst_.settings();

  /* Volume local space spans [-1, 1]^3 matching Blender LightProbe box transform. */
  const float3 local_origin(-1.0f, -1.0f, -1.0f);
  const float3 local_extent(2.0f, 2.0f, 2.0f);
  const float3 spacing(local_extent.x / float(std::max(probe_counts_.x - 1, 1)),
                       local_extent.y / float(std::max(probe_counts_.y - 1, 1)),
                       local_extent.z / float(std::max(probe_counts_.z - 1, 1)));
  const float3 volume_scale = math::to_scale(volume_to_world_);
  const float3 spacing_world = spacing * volume_scale;
  const float max_probe_dist = std::max(math::length(spacing_world) * 1.5f, 0.25f);
  const float min_spacing_world = std::max(math::reduce_min(spacing_world), 0.05f);

  int flags = DDGI_FLAG_ENABLED;
  if (use_relocation_) {
    flags |= DDGI_FLAG_RELOCATION;
  }
  if (use_classification_) {
    flags |= DDGI_FLAG_CLASSIFICATION;
  }
  if (debug_probes_) {
    flags |= DDGI_FLAG_DEBUG_PROBES;
  }

  const float hysteresis = (sce_eevee.ddgi_hysteresis > 0.01f) ?
                               std::clamp(sce_eevee.ddgi_hysteresis, 0.50f, 0.99f) :
                               0.97f;
  const float max_ray_dist = (sce_eevee.ddgi_max_ray_distance > 0.1f) ?
                                 std::clamp(sce_eevee.ddgi_max_ray_distance, 1.0f, 500.0f) :
                                 50.0f;
  const float bounce_energy = std::clamp(sce_eevee.ddgi_bounce_energy, 0.0f, 1.0f);
  const float normal_bias = std::clamp(sce_eevee.ddgi_normal_bias, 0.0f, 1.0f);
  const float view_bias = std::clamp(sce_eevee.ddgi_view_bias, 0.0f, 1.0f);
  const float total_intensity = std::max(sce_eevee.ddgi_intensity, 0.0f) * volume_intensity_scale_;

  DDGIVolumeData data{};
  data.world_to_volume = world_to_volume_;
  data.volume_to_world = volume_to_world_;
  data.origin_and_spacing_x = float4(local_origin, spacing.x);
  data.spacing_yz_and_bias = float4(spacing.y, spacing.z, normal_bias, view_bias);
  data.probe_counts_and_rays = int4(
      probe_counts_.x, probe_counts_.y, probe_counts_.z, rays_per_probe_);
  data.flags_and_frame = int4(flags, 0, inst_.rt_scene.light_count(), inst_.rt_scene.instance_count());
  data.params = float4(hysteresis, 5.0f, max_ray_dist, 0.25f);
  data.intensity_and_bounce = float4(
      total_intensity, bounce_energy, max_probe_dist, min_spacing_world);
  return data;
}

void DDGIModule::dispatch_update_iteration(View &view,
                                           bool first_frame,
                                           float hysteresis_override)
{
  const float saved_hysteresis = volume_buf_.params.x;
  const int saved_flags = volume_buf_.flags_and_frame.x;

  volume_buf_.params.x = hysteresis_override;
  if (first_frame) {
    volume_buf_.flags_and_frame.x |= DDGI_FLAG_FIRST_FRAME;
  }
  else {
    volume_buf_.flags_and_frame.x &= ~DDGI_FLAG_FIRST_FRAME;
  }
  volume_buf_.flags_and_frame.y = frame_index_;
  volume_buf_.random_rotation_quat = random_unit_quaternion(frame_index_);
  volume_buf_.push_update();

  const int total_probes = probe_counts_.x * probe_counts_.y * probe_counts_.z;

  /* Pass 1: Ray trace all probes against scene TLAS (pure lights + emissive + raw bounce, Miss=0). */
  {
    PassSimple &pass = ray_trace_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(DDGI_RAY_TRACE));
    pass.bind_ubo(DDGI_BUF_SLOT, &volume_buf_);
    inst_.rt_scene.bind_resources(pass);
    pass.bind_texture(DDGI_IRRADIANCE_TEX_SLOT, &irradiance_tx_);
    pass.bind_texture(DDGI_DISTANCE_TEX_SLOT, &distance_tx_);
    pass.bind_texture(DDGI_PROBE_DATA_TEX_SLOT, &probe_data_tx_);
    pass.bind_image("ddgi_ray_hit_img", &ray_hit_tx_);
    pass.dispatch(int3(int(divide_ceil_u(uint(rays_per_probe_), 32u)), total_probes, 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2A: Blend Irradiance octahedral atlas BEFORE classify updates probe active flags,
   * so reactivated probes are never blended with Pass 1's dummy zero rays. */
  {
    PassSimple &pass = blend_irradiance_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(DDGI_BLEND_IRRADIANCE));
    pass.bind_ubo(DDGI_BUF_SLOT, &volume_buf_);
    pass.bind_texture("ddgi_ray_hit_tx", &ray_hit_tx_);
    pass.bind_texture(DDGI_PROBE_DATA_TEX_SLOT, &probe_data_tx_);
    pass.bind_image("ddgi_irradiance_img", &irradiance_tx_);
    pass.dispatch(int3(probe_counts_.x * probe_counts_.z, probe_counts_.y, 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2B: Blend Distance moments octahedral atlas + 1px border copy (1 workgroup per probe: 16x16). */
  {
    PassSimple &pass = blend_distance_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(DDGI_BLEND_DISTANCE));
    pass.bind_ubo(DDGI_BUF_SLOT, &volume_buf_);
    pass.bind_texture("ddgi_ray_hit_tx", &ray_hit_tx_);
    pass.bind_texture(DDGI_PROBE_DATA_TEX_SLOT, &probe_data_tx_);
    pass.bind_image("ddgi_distance_img", &distance_tx_);
    pass.dispatch(int3(probe_counts_.x * probe_counts_.z, probe_counts_.y, 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 3: Probe classification (active/inactive) & wall relocation for next update. */
  if (use_relocation_ || use_classification_) {
    PassSimple &pass = classify_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(DDGI_CLASSIFY));
    pass.bind_ubo(DDGI_BUF_SLOT, &volume_buf_);
    pass.bind_texture("ddgi_ray_hit_tx", &ray_hit_tx_);
    pass.bind_image("ddgi_probe_data_img", &probe_data_tx_);
    pass.dispatch(int3(int(divide_ceil_u(uint(total_probes), 64u)), 1, 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  volume_buf_.params.x = saved_hysteresis;
  volume_buf_.flags_and_frame.x = saved_flags;
  frame_index_ = (frame_index_ + 1) & 0xFFFF;
}

void DDGIModule::update(View &view)
{
  if (!enabled_ || !inst_.rt_scene.is_valid()) {
    return;
  }

  /* Re-check closest volume on camera movement (e.g. viewport orbit across multiple volumes). */
  if (volume_candidates_.size() > 1 && select_closest_volume()) {
    atlas_ready_ = ensure_atlas_textures();
    if (atlas_ready_) {
      const DDGIVolumeData data = volume_data();
      reset_history_textures(data);
      volume_buf_ = data;
    }
  }

  if (!is_active()) {
    return;
  }

  const float base_hysteresis = volume_buf_.params.x;
  if (is_first_frame_ || irradiance_warmup_needed_) {
    /* Fast multi-bounce warmup on cold start (both viewport & offline F12) and after emissive or
     * light-shader edits so probes immediately converge to steady state instead of drifting
     * brighter across subsequent low-sample viewport edits. */
    constexpr int kWarmupIterations = 4;
    for (int i = 0; i < kWarmupIterations; i++) {
      const bool first = (i == 0);
      const float warm_hyst = first ? 0.0f : std::min(base_hysteresis, 0.50f);
      dispatch_update_iteration(view, first, warm_hyst);
    }
    is_first_frame_ = false;
    irradiance_warmup_needed_ = false;
    light_adapt_frames_ = 0;
    return;
  }

  float effective_hysteresis = base_hysteresis;
  if (light_adapt_frames_ > 0 && !inst_.is_playback) {
    /* Smoothly lower hysteresis when interactively moving lights (paused) without introducing
     * Monte Carlo shimmer during continuous timeline playback. */
    effective_hysteresis = std::min(base_hysteresis, 0.84f);
    light_adapt_frames_--;
  }

  dispatch_update_iteration(view, is_first_frame_, effective_hysteresis);
  is_first_frame_ = false;
}

void DDGIModule::draw_debug(View &view, Framebuffer &fb)
{
  if (!inst_.is_viewport() || inst_.is_image_render || !debug_enabled()) {
    return;
  }

  const int total_probes = probe_counts_.x * probe_counts_.y * probe_counts_.z;
  if (total_probes <= 0) {
    return;
  }

  PassSimple &pass = debug_probes_ps_;
  pass.init();
  /* EEVEE 5.3 uses Reverse-Z depth buffer (near=1, far=0). */
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_WRITE_DEPTH | DRW_STATE_DEPTH_GREATER_EQUAL);
  pass.shader_set(inst_.shaders.static_shader_get(DDGI_DEBUG_PROBES));
  bind_resources(pass);
  /* Procedural billboard / sphere proxy per probe (6 vertices per probe quad). */
  pass.draw_procedural(GPU_PRIM_TRIS, total_probes, 6);

  GPU_framebuffer_bind(fb);
  inst_.manager->submit(pass, view);
}

}  // namespace blender::eevee
