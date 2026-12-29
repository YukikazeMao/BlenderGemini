/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Clean-Room Dynamic Diffuse Global Illumination (DDGI) probe volume module.
 * - Independent LIGHTPROBE_TYPE_DDGI object lifecycle & selection.
 * - Pure direct-light + emissive + recursive multi-bounce tracing (Miss = 0, no World light).
 * - Automatic probe classification & relocation.
 * - Octahedral irradiance & distance atlas EMA updates with 1px border copy.
 * - Optional viewport debug probe sphere overlay.
 */

#pragma once

#include "DRW_gpu_wrapper.hh"
#include "draw_pass.hh"

#include "eevee_ddgi_accel.hh"
#include "eevee_ddgi_shared.hh"
#include "eevee_defines.hh"

namespace blender {
struct Object;
}  // namespace blender

namespace blender::eevee {

using namespace draw;

class Instance;

using DDGIVolumeDataBuf = draw::UniformBuffer<DDGIVolumeData>;

class DDGIModule {
 private:
  struct VolumeCandidate {
    float4x4 volume_to_world = float4x4::identity();
    float4x4 world_to_volume = float4x4::identity();
    int3 probe_counts = int3(16, 8, 16);
    float intensity_scale = 1.0f;
    bool use_relocation = true;
    bool use_classification = true;
  };

  Instance &inst_;

  DDGIVolumeDataBuf volume_buf_ = {"DDGIVolumeDataBuf"};
  Vector<VolumeCandidate> volume_candidates_;

  bool enabled_ = false;
  bool has_active_volume_ = false;
  bool atlas_ready_ = false;
  bool debug_probes_ = false;
  bool use_relocation_ = true;
  bool use_classification_ = true;
  bool is_first_frame_ = true;
  bool irradiance_warmup_needed_ = false;
  bool has_last_scene_time_ = false;
  float last_scene_time_ = 0.0f;
  int light_adapt_frames_ = 0;

  int3 probe_counts_ = int3(16, 8, 16);
  int rays_per_probe_ = 128;
  float volume_intensity_scale_ = 1.0f;
  float4x4 volume_to_world_ = float4x4::identity();
  float4x4 world_to_volume_ = float4x4::identity();

  int frame_index_ = 0;

  Texture irradiance_tx_ = {"ddgi_irradiance_tx"};
  Texture distance_tx_ = {"ddgi_distance_tx"};
  Texture ray_hit_tx_ = {"ddgi_ray_hit_tx"};
  Texture probe_data_tx_ = {"ddgi_probe_data_tx"};

  Texture dummy_black_tx_ = {"ddgi_dummy_black_tx"};
  Texture dummy_dist_tx_ = {"ddgi_dummy_dist_tx"};
  Texture dummy_probe_data_tx_ = {"ddgi_dummy_probe_data_tx"};

  PassSimple ray_trace_ps_ = {"DDGI.RayTrace"};
  PassSimple classify_ps_ = {"DDGI.Classify"};
  PassSimple blend_irradiance_ps_ = {"DDGI.BlendIrradiance"};
  PassSimple blend_distance_ps_ = {"DDGI.BlendDistance"};
  PassSimple debug_probes_ps_ = {"DDGI.DebugProbes"};

  void ensure_dummy_textures();
  bool ensure_atlas_textures();
  void reset_history_textures(const DDGIVolumeData &data);
  void dispatch_update_iteration(View &view, bool first_frame, float hysteresis_override);
  DDGIVolumeData volume_data() const;
  static float4 random_unit_quaternion(int frame_index);

 public:
  DDGIModule(Instance &inst) : inst_(inst) {}

  void init();
  void begin_sync();
  void sync_object(const ObjectRef &ob_ref);
  bool select_closest_volume();
  void end_sync(const RTSceneModule::Changes &changes);

  bool wants_rt_scene() const
  {
    return enabled_;
  }

  const float4x4 *active_volume_transform() const
  {
    return has_active_volume_ ? &volume_to_world_ : nullptr;
  }

  void update(View &view);
  void draw_debug(View &view, Framebuffer &fb);

  bool is_active() const;

  bool debug_enabled() const
  {
    return is_active() && debug_probes_;
  }

  template<typename PassType> void bind_resources(PassType &pass)
  {
    ensure_dummy_textures();
    pass.bind_ubo(DDGI_BUF_SLOT, &volume_buf_);
    const bool valid = is_active();
    pass.bind_texture(DDGI_IRRADIANCE_TEX_SLOT, valid ? &irradiance_tx_ : &dummy_black_tx_);
    pass.bind_texture(DDGI_DISTANCE_TEX_SLOT, valid ? &distance_tx_ : &dummy_dist_tx_);
    pass.bind_texture(DDGI_PROBE_DATA_TEX_SLOT, valid ? &probe_data_tx_ : &dummy_probe_data_tx_);
  }
};

}  // namespace blender::eevee
