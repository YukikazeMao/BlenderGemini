/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Hardware ray-traced geometric thickness estimation for Subsurface Scattering (Vulkan).
 */

#pragma once

#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DRW_gpu_wrapper.hh"
#include "GPU_index_buffer.hh"
#include "GPU_ray_tracing.hh"
#include "GPU_vertex_buffer.hh"
#include "draw_pass.hh"

#include "eevee_defines.hh"
#include "eevee_rt_thickness_shared.hh"
#include "eevee_sync.hh"

namespace blender {
struct Mesh;
struct Object;
}  // namespace blender

namespace blender::eevee {

using namespace draw;

class Instance;

using RTThicknessDataBuf = draw::UniformBuffer<RTThicknessData>;

class RTThicknessModule {
 private:
  struct MeshBLASCache {
    gpu::VertBufPtr vert_buf;
    gpu::IndexBufPtr index_buf;
    gpu::BottomLevelASPtr blas;
    int vert_count = 0;
    int tri_count = 0;
    uint64_t pos_hash = 0;
    bool used_this_frame = false;
  };

  Instance &inst_;

  Map<const Mesh *, std::unique_ptr<MeshBLASCache>> blas_cache_;
  gpu::TopLevelASPtr tlas_;
  int instance_count_ = 0;
  bool tlas_valid_ = false;

  bool global_enabled_ = false;
  bool has_rt_thickness_materials_ = false;
  bool use_denoise_ = true;
  bool use_debug_ = false;
  bool force_override_ = false;
  int samples_ = 1;
  int resolution_scale_ = 2;
  float max_distance_ = 0.5f;

  int frame_index_ = 0;
  bool history_valid_ = false;
  int history_index_ = 0;
  int2 last_full_extent_ = int2(0);
  float4x4 prev_persmat_ = float4x4::identity();

  RTThicknessDataBuf data_buf_ = {"RTThicknessDataBuf"};

  Texture raw_thickness_tx_ = {"rt_thickness_raw_tx"};
  /* RG16F: .r = filtered thickness (or -1.0 sentinel), .g = NDC depth. */
  Texture history_tx_[2] = {{"rt_thickness_history_tx_0"}, {"rt_thickness_history_tx_1"}};

  PassSimple eval_ps_ = {"RTThickness.Eval"};
  PassSimple filter_ps_ = {"RTThickness.Filter"};
  PassSimple debug_ps_ = {"RTThickness.Debug"};

  static uint64_t compute_position_fingerprint(Span<float3> positions);
  MeshBLASCache *get_or_build_blas(const Mesh *mesh);

 public:
  RTThicknessModule(Instance &inst) : inst_(inst) {}

  static bool is_supported();

  void init();
  void begin_sync();
  void sync_mesh_object(const ObjectHandle &ob_handle, bool has_rt_thickness_material);
  void end_sync();

  /**
   * Evaluate RT thickness after G-Buffer pass and write filtered Slab thickness directly into
   * G-Buffer additional data layer before Deferred Lighting evaluates transmission.
   */
  void render(View &view, int2 extent);

  /** Optional heatmap visualization overlay onto the combined radiance buffer. */
  void draw_debug(View &view, Framebuffer &combined_fb, int2 extent);

  bool is_active() const
  {
    return is_supported() && (global_enabled_ || has_rt_thickness_materials_) && tlas_valid_ &&
           tlas_ != nullptr && instance_count_ > 0;
  }

  bool debug_enabled() const
  {
    return is_active() && use_debug_;
  }
};

}  // namespace blender::eevee
