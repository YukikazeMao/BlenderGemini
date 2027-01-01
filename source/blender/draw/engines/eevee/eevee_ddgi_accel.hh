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
  uint64_t changed_version_ = 0;
  float3 changed_min_ = float3(0);
  float3 changed_max_ = float3(0);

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
    /* Object-space center and radius occupy one payload record per point. */
    Vector<float4> spheres;
    Vector<int> source_tri_indices;
    int vert_count = 0;
    int raw_tri_count = 0;
    int tri_count = 0;
    /** For re-evaluated meshes only. Never use a former Mesh pointer as data. */
    std::string evaluated_input;
    uint64_t pos_hash = 0;
    uint64_t version = 0;
    int tri_offset = -1;
    bool payload_dirty = false;
    bool uv_complete = false;
  };

  struct PendingMeshInfo {
    bool recalc_geom = false;
    Vector<float4> spheres;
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
    uint32_t draw_id = 0;
    uint32_t blocker_set = 0;
    float3 bounds_lo = float3(0);
    float3 bounds_hi = float3(0);
    bool bounded = false;
    uint32_t material_signature = 0;
    /** All slots must be opaque to bypass hit confirmation. Never reorder BLAS triangles. */
    bool shadow_candidate = false;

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

  struct ShadowProxy {
    /* Owning a transient mesh keeps it outside Main and the dependency graph. */
    std::shared_ptr<Mesh> mesh;
    Vector<float4> samples;
    bool points = false;
    bool procedural = false;
    bool active = false;
  };
  Map<ObjectKey, ShadowProxy> shadow_proxies_;
  int proxy_triangles_ = 0;
  Map<MeshKey, std::unique_ptr<MeshBLASCache>> blas_cache_;
  struct FilmTransfer;
  std::unique_ptr<FilmTransfer> film_transfer_;
  void film_restore_geometry();
  gpu::TopLevelASPtr tlas_;
  std::unique_ptr<MeshBLASCache> null_mesh_;
  gpu::TopLevelASPtr null_scene_;
  Vector<PassMain::Sub *> fragment_pending_;
  bool fragment_missing_ = false;
  template<typename PassType> void bind_shadow_resources(PassType &pass);

  uint64_t next_blas_version_ = 1;
  int64_t comparison_bytes_left_ = 0;
  int verified_meshes_ = 0;

  Vector<InstanceRecord> pending_instances_;
  Vector<InstanceRecord> prev_instances_;
  Map<MeshKey, PendingMeshInfo> pending_meshes_;
  Vector<PendingLight> pending_lights_;

  DDGIInstanceBuf instance_buf_ = {"DDGIInstanceBuf"};
  DDGIMaterialBuf material_buf_ = {"DDGIMaterialBuf"};
  Map<const blender::Material *, DDGIMaterial> material_cache_;
  Map<const blender::Material *, bool> volume_material_cache_;
  DDGITriNormalBuf tri_normal_buf_ = {"DDGITriNormalBuf"};
  /* Three float4s per world-space emitter, sorted by instance and primitive. */
  draw::StorageVectorBuffer<float4, 4> gi_emitters_ = {"GIEmitters"};
  int gi_emitter_count_ = 0;
  bool gi_emitters_ready_ = false;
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
  DDGIMaterial extract_simple_material(const blender::Material *material, float4 *raw = nullptr);
  MeshBLASCache *get_or_build_blas(const MeshKey &key, const PendingMeshInfo &info);

  void sync_mesh_object(const Object *ob,
                        const float4x4 &object_to_world,
                        const Mesh *proxy = nullptr,
                        int slot = 1);
  void sync_light_object(const Object *ob, const ObjectKey &key, const float4x4 &object_to_world);

 public:
  struct Changes {
    bool lights = false;
    bool irradiance_reset = false;
  };

  explicit RTSceneModule(Instance &inst);
  /** Geometry only. Film never imports a previous frame's lighting or camera. */
  struct FilmGeometry;
  void film_begin(std::shared_ptr<FilmGeometry> &storage);
  void film_publish();
  ~RTSceneModule();
  bool textures_ready() const;
  void report_hit_materials(Span<uint4> rays, int bin, int bounce, int2 size, int scale,
                            int2 phase) const;
  bool changed_bounds(uint64_t previous, float3 &lo, float3 &hi) const
  {
    if (previous + 1 != surface_version_ || changed_version_ != surface_version_) {
      return false;
    }
    lo = changed_min_;
    hi = changed_max_;
    return true;
  }
  uint64_t surface_version() const
  {
    return surface_version_;
  }
  uint64_t radiance_version() const
  {
    return radiance_version_;
  }
  void bind_textures(PassSimple &pass);
  bool fragment_variant();
  void register_fragment(PassMain::Sub &pass, GPUMaterial *material);
  void finish_fragments();
  bool fragment_complete() const
  {
    return !fragment_missing_ && !fragment_pending_.is_empty() && shadow_coverage_complete();
  }

  void bind_shadow_inputs(PassSimple::Sub &pass);
  gpu::Texture *shadow_fallback()
  {
    return dummy_white_cookie_tx_.gpu_texture();
  }

  bool shadow_queries_ready() const;
  bool shadow_coverage_complete() const;
  bool subsurface_ready() const;
  static bool is_supported();
  void begin_sync(Consumers consumers);
  bool sync_shadow_proxy(const ObjectHandle &object,
                         const HairParticleInfo *particles,
                         int slot);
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

  void bind_gi_emitters(PassSimple &pass)
  {
    pass.bind_ssbo("gi_emitters", &gi_emitters_);
  }

  int gi_emitter_count() const
  {
    return gi_emitter_count_;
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
