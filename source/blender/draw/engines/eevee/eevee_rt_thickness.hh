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
    uint64_t version = 0;
  };

  struct InstanceRecord {
    const Mesh *mesh = nullptr;
    uint64_t blas_version = 0;
    float4x4 transform = float4x4::identity();
    uint32_t custom_index = 0;

    bool operator==(const InstanceRecord &other) const
    {
      return mesh == other.mesh && blas_version == other.blas_version &&
             transform == other.transform && custom_index == other.custom_index;
    }
  };

  Instance &inst_;

  Map<const Mesh *, std::unique_ptr<MeshBLASCache>> blas_cache_;
  Map<const Mesh *, bool> pending_meshes_;
  gpu::TopLevelASPtr tlas_;
  uint64_t next_blas_version_ = 1;
  Vector<InstanceRecord> pending_instances_;
  Vector<InstanceRecord> prev_instances_;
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
  struct History {
    /* RG32UI: packed half-float thickness and log2 depth, plus drawing resource ID. */
    Texture textures[2] = {{"RTThickness.History0"}, {"RTThickness.History1"}};
    float4x4 viewmat = float4x4::identity();
    float4x4 persmat = float4x4::identity();
    int2 extent = int2(0);
    int index = 0;
    bool valid = false;
  };
  History histories_[2];

  RTThicknessDataBuf data_buf_ = {"RTThicknessDataBuf"};

  Texture raw_thickness_tx_ = {"rt_thickness_raw_tx"};

  PassSimple eval_ps_ = {"RTThickness.Eval"};
  PassSimple filter_ps_ = {"RTThickness.Filter"};
  PassSimple debug_ps_ = {"RTThickness.Debug"};

  void invalidate_history();
  MeshBLASCache *get_or_build_blas(const Mesh &mesh, bool geometry_dirty);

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
  void render(View &view, int2 extent, bool refraction_layer);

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
