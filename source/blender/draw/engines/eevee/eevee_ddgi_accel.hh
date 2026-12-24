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

#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DRW_gpu_wrapper.hh"
#include "GPU_index_buffer.hh"
#include "GPU_ray_tracing.hh"
#include "GPU_vertex_buffer.hh"

#include "eevee_ddgi_shared.hh"

namespace blender {
struct Mesh;
struct Object;
struct Material;
}  // namespace blender

namespace blender::eevee {

using namespace draw;

using DDGIInstanceBuf = draw::StorageVectorBuffer<uint4, 64>;
using DDGIMaterialBuf = draw::StorageVectorBuffer<DDGIMaterial, 64>;
using DDGITriNormalBuf = draw::StorageVectorBuffer<float4, 1024>;
using DDGILightBuf = draw::StorageVectorBuffer<DDGILight, 32>;

class DDGIRayTraceBackend {
 private:
  struct MeshBLASCache {
    gpu::VertBufPtr vert_buf;
    gpu::IndexBufPtr index_buf;
    gpu::BottomLevelASPtr blas;
    Vector<float4> tri_normals;
    int vert_count = 0;
    int tri_count = 0;
    int tri_offset = -1;
  };

  Map<const Mesh *, std::unique_ptr<MeshBLASCache>> blas_cache_;
  gpu::TopLevelASPtr tlas_;

  DDGIInstanceBuf instance_buf_ = {"DDGIInstanceBuf"};
  DDGIMaterialBuf material_buf_ = {"DDGIMaterialBuf"};
  Map<const Material *, DDGIMaterial> material_cache_;
  DDGITriNormalBuf tri_normal_buf_ = {"DDGITriNormalBuf"};
  DDGILightBuf light_buf_ = {"DDGILightBuf"};

  int instance_count_ = 0;
  int light_count_ = 0;
  bool tlas_valid_ = false;

  static DDGIMaterial extract_simple_material(const Material *material);
  MeshBLASCache *get_or_build_blas(const Mesh *mesh);

 public:
  DDGIRayTraceBackend() = default;
  ~DDGIRayTraceBackend() = default;

  static bool is_supported();

  void begin_sync();
  void sync_mesh_object(const Object *ob, const float4x4 &object_to_world);
  void sync_light_object(const Object *ob, const float4x4 &object_to_world);
  void end_sync();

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
};

}  // namespace blender::eevee
