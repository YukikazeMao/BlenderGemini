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
    dummy_dist_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16_16, int2(1), usage);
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
  const SceneEEVEE &sce_eevee = inst_.scene->eevee;

  /* Respect panoramic camera raytracing disablement & hardware ray query capability. */
  const bool is_panoramic = inst_.camera.is_panoramic();
  enabled_ = (sce_eevee.ddgi_flags & SCE_EEVEE_DDGI_ENABLED) != 0 &&
             DDGIRayTraceBackend::is_supported() && !is_panoramic;
  debug_probes_ = (sce_eevee.ddgi_flags & SCE_EEVEE_DDGI_DEBUG_PROBES) != 0;

  rays_per_probe_ = std::clamp(sce_eevee.ddgi_rays_per_probe, 32, 256);
}

void DDGIModule::begin_sync()
{
  has_active_volume_ = false;
  atlas_ready_ = false;
  best_volume_dist_sq_ = FLT_MAX;

  if (!enabled_) {
    return;
  }
  accel_.begin_sync();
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
      const float3 cam_pos = inst_.camera.data_get().viewinv.location();
      const float3 vol_pos = ob_ref.object_to_world().location();
      const float dist_sq = math::distance_squared(cam_pos, vol_pos);
      if (!has_active_volume_ || dist_sq < best_volume_dist_sq_) {
        has_active_volume_ = true;
        best_volume_dist_sq_ = dist_sq;
        volume_to_world_ = ob_ref.object_to_world();
        world_to_volume_ = math::invert(volume_to_world_);
        probe_counts_ = int3(std::clamp(prb.ddgi_resolution[0], 2, 64),
                             std::clamp(prb.ddgi_resolution[1], 2, 64),
                             std::clamp(prb.ddgi_resolution[2], 2, 64));
        volume_intensity_scale_ = std::max(prb.ddgi_intensity_scale, 0.0f);
        use_relocation_ = (prb.ddgi_flag & LIGHTPROBE_DDGI_USE_RELOCATION) != 0;
        use_classification_ = (prb.ddgi_flag & LIGHTPROBE_DDGI_USE_CLASSIFICATION) != 0;
      }
    }
    return;
  }

  if (ob->type == OB_MESH) {
    accel_.sync_mesh_object(ob, ob_ref.object_to_world());
  }
  else if (ob->type == OB_LAMP) {
    accel_.sync_light_object(ob, ob_ref.object_to_world());
  }
}

void DDGIModule::end_sync()
{
  if (enabled_) {
    accel_.end_sync();
    if (has_active_volume_ && accel_.is_valid()) {
      atlas_ready_ = ensure_atlas_textures();
    }
  }

  const bool active = is_active();
  const DDGIVolumeData &previous = volume_buf_;
  const bool was_active = (previous.flags_and_frame.x & DDGI_FLAG_ENABLED) != 0;
  if (!active && !was_active) {
    return;
  }

  const DDGIVolumeData data = active ? volume_data() : DDGIVolumeData{};
  const int changed_flags = previous.flags_and_frame.x ^ data.flags_and_frame.x;
  const bool history_changed =
      active && (!was_active || previous.volume_to_world != data.volume_to_world ||
                 previous.probe_counts_and_rays != data.probe_counts_and_rays ||
                 (changed_flags & (DDGI_FLAG_RELOCATION | DDGI_FLAG_CLASSIFICATION)) != 0 ||
                 previous.params.z != data.params.z ||
                 previous.intensity_and_bounce.y != data.intensity_and_bounce.y);

  if (history_changed) {
    /* Use the distance atlas' visibility range and keep the second moment finite in FP16. */
    const float init_dist = std::min({data.params.z, data.intensity_and_bounce.z, 255.0f});
    irradiance_tx_.clear(float4(0.0f));
    distance_tx_.clear(float4(init_dist, init_dist * init_dist, 0.0f, 0.0f));
    probe_data_tx_.clear(float4(0.0f));
    frame_index_ = 0;
  }

  /* The viewport may already have completed its sample budget. Start fresh when the
   * effective probe settings change so that the next redraw uses the new settings. */
  const bool appearance_changed =
      history_changed || changed_flags != 0 ||
      previous.spacing_yz_and_bias.zw() != data.spacing_yz_and_bias.zw() ||
      previous.intensity_and_bounce.x != data.intensity_and_bounce.x;
  if (inst_.is_viewport() && (appearance_changed || previous.params.x != data.params.x)) {
    inst_.sampling.reset();
    if (appearance_changed) {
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
       TextureFormat::SFLOAT_16_16,
       4},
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
  const SceneEEVEE &sce_eevee = inst_.scene->eevee;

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
  data.flags_and_frame = int4(flags, 0, accel_.light_count(), accel_.instance_count());
  data.params = float4(hysteresis, 5.0f, max_ray_dist, 0.25f);
  data.intensity_and_bounce = float4(
      total_intensity, bounce_energy, max_probe_dist, min_spacing_world);
  return data;
}

void DDGIModule::update(View &view)
{
  if (!is_active()) {
    return;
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
    pass.bind_tlas(0, accel_.tlas());
    pass.bind_ssbo(0, &accel_.instance_buf());
    pass.bind_ssbo(1, &accel_.tri_normal_buf());
    pass.bind_ssbo(2, &accel_.light_buf());
    pass.bind_ssbo(3, &accel_.material_buf());
    pass.bind_texture(DDGI_IRRADIANCE_TEX_SLOT, &irradiance_tx_);
    pass.bind_texture(DDGI_DISTANCE_TEX_SLOT, &distance_tx_);
    pass.bind_texture(DDGI_PROBE_DATA_TEX_SLOT, &probe_data_tx_);
    pass.bind_image("ddgi_ray_hit_img", &ray_hit_tx_);
    pass.dispatch(int3(int(divide_ceil_u(uint(rays_per_probe_), 32u)), total_probes, 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2: Probe classification (active/inactive) & wall relocation. */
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

  /* Pass 3A: Blend Irradiance octahedral atlas + 1px border copy (1 workgroup per probe: 8x8). */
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

  /* Pass 3B: Blend Distance moments octahedral atlas + 1px border copy (1 workgroup per probe: 16x16). */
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

  frame_index_ = (frame_index_ + 1) & 0xFFFF;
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
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_DEPTH_GREATER_EQUAL);
  pass.shader_set(inst_.shaders.static_shader_get(DDGI_DEBUG_PROBES));
  bind_resources(pass);
  /* Procedural billboard / sphere proxy per probe (6 vertices per probe quad). */
  pass.draw_procedural(GPU_PRIM_TRIS, total_probes, 6);

  GPU_framebuffer_bind(fb);
  inst_.manager->submit(pass, view);
}

}  // namespace blender::eevee
