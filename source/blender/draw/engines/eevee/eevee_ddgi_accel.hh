/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Hardware ray-tracing acceleration structure backend (BLAS/TLAS) and simplified
 * material / triangle-normal / light table synchronization for DDGI.
 */

#pragma once

#include <string>

#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DRW_gpu_wrapper.hh"
#include "GPU_index_buffer.hh"
#include "GPU_ray_tracing.hh"
#include "GPU_vertex_buffer.hh"
#include "draw_pass.hh"

#include "eevee_ddgi_shared.hh"
#include "eevee_sync.hh"

namespace blender {
struct Mesh;
struct Object;
struct Material;
}  // namespace blender

namespace blender::eevee {

class LightModule;
class Instance;

using namespace draw;

using DDGIInstanceBuf = draw::StorageVectorBuffer<uint4, 64>;
using DDGIMaterialBuf = draw::StorageVectorBuffer<DDGIMaterial, 64>;
using DDGITriNormalBuf = draw::StorageVectorBuffer<uint4, 1024>;
using DDGILightBuf = draw::StorageVectorBuffer<DDGILight, 32>;
using DDGIProcGoboBuf = draw::StorageVectorBuffer<DDGIProcGoboParams, 16>;
using DDGIInstOverrideMaskBuf = draw::StorageVectorBuffer<uint2, 64>;

class RTSceneModule {
 public:
  struct Consumers {
    bool probes = false;
    bool reflections = false;
    bool shadows = false;
    bool diffuse = false;

    bool surface_inputs() const
    {
      return reflections || shadows || diffuse;
    }

    bool geometry() const
    {
      return probes || surface_inputs();
    }
  };

 private:
  struct TextureCache;
  std::unique_ptr<TextureCache> textures_;
  void sync_textures(bool mesh_dirty, bool incremental, Span<int2> ranges);
  bool plan_payload_update(Vector<int2> &ranges);
  void prepare_textures();
  Instance &inst_;
  Consumers consumers_{};
  bool enabled_ = false;
  bool proc_gobo_dirty_ = false;
  uint64_t radiance_version_ = 0;
  /** Compare persistent object/dupli identities before reusing any slot keyed by
   * transient intersection IDs. Empty unless the experiment has a consumer. */
  Vector<ObjectKey> surface_ids_;
  Vector<ObjectKey> previous_surface_ids_;
  uint64_t surface_version_ = 0;
  bool track_surfaces_ = false;
  Texture proc_cookie_tx_ = {"rt_scene_proc_cookie_tx"};
  Texture dummy_white_cookie_tx_ = {"rt_scene_dummy_white_cookie_tx"};
  PassSimple gobo_bake_ps_ = {"RTScene.GoboBake"};

  /* Object-linked material slots may filter different faces of the same evaluated mesh.
   * Empty masks share the ordinary unfiltered BLAS. Compare the complete mask on hash ties. */
  struct MeshKey {
    const Mesh *mesh;
    uint session_uid;
    std::string volume_slots;

    uint64_t hash() const
    {
      return get_default_hash(mesh, session_uid, volume_slots);
    }

    bool operator==(const MeshKey &other) const = default;
  };

  struct MeshBLASCache {
    gpu::VertBufPtr vert_buf;
    gpu::IndexBufPtr index_buf;
    gpu::BottomLevelASPtr blas;
    Vector<uint> geometric_normals;
    Vector<int> source_tri_indices;
    int vert_count = 0;
    int raw_tri_count = 0;
    int tri_count = 0;
    uint64_t pos_hash = 0;
    uint64_t version = 0;
    int tri_offset = -1;
    bool payload_dirty = false;
    bool uv_complete = false;
  };

  struct PendingMeshInfo {
    bool recalc_geom = false;
  };

  struct InstanceRecord {
    const Object *ob = nullptr;
    MeshKey key = {};
    const MeshBLASCache *blas_cache = nullptr;
    uint64_t blas_version = 0;
    float4x4 transform = float4x4::identity();
    uint32_t material_offset = 0;
    uint32_t material_count = 1;
    uint32_t neg_scale = 0;
    /* All bits for camera/secondary visibility. Bit 1 specifically for shadow rays. */
    uint8_t ray_mask = 0xff;

    bool geometry_matches(const InstanceRecord &other) const
    {
      return blas_version == other.blas_version && transform == other.transform &&
             neg_scale == other.neg_scale && ray_mask == other.ray_mask;
    }
  };

  struct PendingLight {
    const Object *ob = nullptr;
    ObjectKey key = {};
    float4x4 object_to_world = float4x4::identity();
  };

  Map<MeshKey, std::unique_ptr<MeshBLASCache>> blas_cache_;
  gpu::TopLevelASPtr tlas_;
  uint64_t next_blas_version_ = 1;

  Vector<InstanceRecord> pending_instances_;
  Vector<InstanceRecord> prev_instances_;
  Map<MeshKey, PendingMeshInfo> pending_meshes_;
  Vector<PendingLight> pending_lights_;

  DDGIInstanceBuf instance_buf_ = {"DDGIInstanceBuf"};
  DDGIMaterialBuf material_buf_ = {"DDGIMaterialBuf"};
  Map<const blender::Material *, DDGIMaterial> material_cache_;
  Map<const blender::Material *, bool> volume_material_cache_;
  DDGITriNormalBuf tri_normal_buf_ = {"DDGITriNormalBuf"};
  DDGILightBuf light_buf_ = {"DDGILightBuf"};
  DDGIProcGoboBuf proc_gobo_buf_ = {"DDGIProcGoboBuf"};
  DDGIInstOverrideMaskBuf inst_override_mask_buf_ = {"DDGIInstOverrideMaskBuf"};
  Vector<DDGILight> previous_lights_;
  /* The storage buffers outlive a sync. Compare only initialized entries. */
  Vector<uint4> last_instance_data_;
  Vector<uint2> last_override_data_;
  Vector<DDGIMaterial> last_material_data_;
  Vector<DDGIProcGoboParams> previous_proc_gobos_;
  uint64_t previous_cookie_signature_ = 0;
  uint64_t previous_emissive_signature_ = 0;

  int instance_count_ = 0;
  int light_count_ = 0;
  int proc_gobo_count_ = 0;
  bool tlas_valid_ = false;

  static uint64_t compute_position_fingerprint(Span<float3> positions);
  static bool is_volume_only_material(const blender::Material *material);
  static DDGIMaterial extract_simple_material(const blender::Material *material,
                                              float4 *raw = nullptr);
  MeshBLASCache *get_or_build_blas(const MeshKey &key, const PendingMeshInfo &info);

  void sync_mesh_object(const Object *ob, const float4x4 &object_to_world);
  void sync_light_object(const Object *ob, const ObjectKey &key, const float4x4 &object_to_world);

 public:
  struct Changes {
    bool lights = false;
    bool irradiance_reset = false;
  };

  explicit RTSceneModule(Instance &inst);
  ~RTSceneModule();
  bool textures_ready() const;
  uint64_t surface_version() const
  {
    return surface_version_;
  }
  uint64_t radiance_version() const
  {
    return radiance_version_;
  }
  void bind_textures(PassSimple &pass);
  void bind_shadow_inputs(PassSimple::Sub &pass);
  bool shadow_coverage_complete() const;
  static bool is_supported();
  void begin_sync(Consumers consumers);
  void sync_object(const ObjectRef &ob_ref);
  Changes end_sync(const float4x4 *volume_transform);
  /** Submit at most once before consumers read the procedural light cookies. */
  void prepare(View &view);
  void bind_resources(PassSimple &pass);

  bool is_valid() const
  {
    return tlas_valid_ && tlas_ != nullptr && instance_count_ > 0;
  }

  gpu::TopLevelAS *tlas() const
  {
    return tlas_.get();
  }

  int instance_count() const
  {
    return instance_count_;
  }

  int light_count() const
  {
    return light_count_;
  }

  int proc_gobo_count() const
  {
    return proc_gobo_count_;
  }

  DDGIInstanceBuf &instance_buf()
  {
    return instance_buf_;
  }

  DDGIMaterialBuf &material_buf()
  {
    return material_buf_;
  }

  DDGITriNormalBuf &tri_normal_buf()
  {
    return tri_normal_buf_;
  }

  DDGILightBuf &light_buf()
  {
    return light_buf_;
  }

  DDGIProcGoboBuf &proc_gobo_buf()
  {
    return proc_gobo_buf_;
  }

  DDGIInstOverrideMaskBuf &inst_override_mask_buf()
  {
    return inst_override_mask_buf_;
  }
};

}  // namespace blender::eevee
