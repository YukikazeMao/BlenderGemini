/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_ddgi_accel.hh"

#include "BLI_listbase.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "MEM_guardedalloc.h"

#include "BKE_attribute.hh"
#include "BKE_light.h"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "DNA_light_types.h"
#include "DNA_material_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"

#include "GPU_capabilities.hh"

namespace blender::eevee {

bool DDGIRayTraceBackend::is_supported()
{
  return GPU_ray_query_support();
}

DDGIMaterial DDGIRayTraceBackend::extract_simple_material(const Material *material)
{
  float3 base_color = material ? float3(material->r, material->g, material->b) : float3(0.8f);
  float metallic = material ? material->metallic : 0.0f;
  float roughness = material ? material->roughness : 0.5f;
  float specular_level = material ? material->spec : 0.5f;
  float ior = 1.5f;
  float transmission = 0.0f;
  float3 specular_tint(1.0f);
  float3 emission(0.0f);
  float emission_strength = 0.0f;

  const bNode *shader = nullptr;
  if (material && material->nodetree) {
    /* The ray query can evaluate constant surface inputs. Prefer the shader connected
     * directly to the output over an unrelated node in the tree. */
    const bNodeTree &tree = *material->nodetree;
    tree.ensure_topology_cache();
    for (const bNode *node : tree.all_nodes()) {
      if (node->type_legacy == SH_NODE_OUTPUT_MATERIAL && (node->flag & NODE_DO_OUTPUT) &&
          !node->input_sockets().is_empty())
      {
        const bNodeSocket &surface = node->input_socket(0);
        if (!surface.directly_linked_sockets().is_empty()) {
          const bNode &source = surface.directly_linked_sockets().first()->owner_node();
          if (ELEM(source.type_legacy,
                   SH_NODE_BSDF_PRINCIPLED,
                   SH_NODE_BSDF_DIFFUSE,
                   SH_NODE_EMISSION))
          {
            shader = &source;
          }
        }
        break;
      }
    }
    if (shader == nullptr) {
      for (const bNode *node : tree.all_nodes()) {
        if (node->type_legacy == SH_NODE_BSDF_PRINCIPLED) {
          shader = node;
          break;
        }
        if (shader == nullptr && ELEM(node->type_legacy, SH_NODE_BSDF_DIFFUSE, SH_NODE_EMISSION)) {
          shader = node;
        }
      }
    }
  }

  if (shader) {
    auto constant_input = [&](const char *identifier,
                              int constant_node_type) -> const bNodeSocket * {
      const bNodeSocket *socket = shader->input_by_identifier(UString(identifier));
      if (socket && !socket->directly_linked_sockets().is_empty()) {
        const bNodeSocket *source = socket->directly_linked_sockets().first();
        if (source->owner_node().type_legacy == constant_node_type && source->type == socket->type)
        {
          return source;
        }
      }
      return socket;
    };
    auto color_input = [&](const char *identifier, float3 fallback) {
      if (const bNodeSocket *sock = constant_input(identifier, SH_NODE_RGB);
          sock && sock->default_value)
      {
        return float3(static_cast<const bNodeSocketValueRGBA *>(sock->default_value)->value);
      }
      return fallback;
    };
    auto float_input = [&](const char *identifier, float fallback) {
      if (const bNodeSocket *sock = constant_input(identifier, SH_NODE_VALUE);
          sock && sock->default_value)
      {
        return static_cast<const bNodeSocketValueFloat *>(sock->default_value)->value;
      }
      return fallback;
    };
    switch (shader->type_legacy) {
      case SH_NODE_BSDF_PRINCIPLED:
        base_color = color_input("Base Color", base_color);
        roughness = float_input("Roughness", roughness);
        metallic = float_input("Metallic", metallic);
        ior = float_input("IOR", ior);
        specular_level = float_input("Specular IOR Level", specular_level);
        specular_tint = color_input("Specular Tint", specular_tint);
        transmission = float_input("Transmission Weight", transmission);
        emission = color_input("Emission Color", emission);
        emission_strength = float_input("Emission Strength", emission_strength);
        break;
      case SH_NODE_BSDF_DIFFUSE:
        base_color = color_input("Color", base_color);
        metallic = specular_level = 0.0f;
        break;
      case SH_NODE_EMISSION:
        base_color = float3(0.0f);
        metallic = specular_level = 0.0f;
        emission = color_input("Color", float3(1.0f));
        emission_strength = float_input("Strength", 1.0f);
        break;
    }
  }

  base_color = math::clamp(base_color, float3(0.0f), float3(1.0f));
  metallic = std::clamp(metallic, 0.0f, 1.0f);
  ior = std::max(ior, 1e-5f);
  const float dielectric_f0 = math::square((ior - 1.0f) / (ior + 1.0f)) *
                              (2.0f * std::max(specular_level, 0.0f));
  const float3 f0 = math::clamp(
      math::interpolate(specular_tint * dielectric_f0, base_color, metallic),
      float3(0.0f),
      float3(1.0f));
  const float f90 = std::clamp(std::max(50.0f * math::reduce_max(f0), metallic), 0.0f, 1.0f);
  const float3 diffuse = base_color * (1.0f - metallic) *
                         (1.0f - std::clamp(transmission, 0.0f, 1.0f));
  return {float4(diffuse, std::clamp(roughness, 0.0f, 1.0f)),
          float4(f0, f90),
          float4(emission * std::max(emission_strength, 0.0f), 0.0f)};
}

DDGIRayTraceBackend::MeshBLASCache *DDGIRayTraceBackend::get_or_build_blas(const Mesh *mesh)
{
  if (mesh == nullptr) {
    return nullptr;
  }

  const Span<float3> positions = mesh->vert_positions();
  const Span<int> corner_verts = mesh->corner_verts();
  const Span<int3> corner_tris = mesh->corner_tris();
  if (positions.is_empty() || corner_tris.is_empty()) {
    return nullptr;
  }

  const int vert_count = int(positions.size());
  const int tri_count = int(corner_tris.size());

  auto &entry = blas_cache_.lookup_or_add_default(mesh);
  if (entry && entry->blas && entry->vert_count == vert_count && entry->tri_count == tri_count) {
    return entry.get();
  }

  auto cache = std::make_unique<MeshBLASCache>();
  cache->vert_count = vert_count;
  cache->tri_count = tri_count;

  static const GPUVertFormat pos_format = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  cache->vert_buf.reset(GPU_vertbuf_create_with_format(pos_format));
  GPU_vertbuf_data_alloc(*cache->vert_buf, vert_count);
  MutableSpan<float3> dst_verts = cache->vert_buf->data<float3>();
  dst_verts.copy_from(positions);
  GPU_vertbuf_use(cache->vert_buf.get());

  const size_t index_count = size_t(tri_count) * 3;
  uint32_t *indices = MEM_new_array<uint32_t>(index_count, __func__);
  cache->tri_normals.resize(tri_count);

  for (int t = 0; t < tri_count; t++) {
    const int3 &tri = corner_tris[t];
    const uint32_t i0 = uint32_t(corner_verts[tri[0]]);
    const uint32_t i1 = uint32_t(corner_verts[tri[1]]);
    const uint32_t i2 = uint32_t(corner_verts[tri[2]]);
    indices[t * 3 + 0] = i0;
    indices[t * 3 + 1] = i1;
    indices[t * 3 + 2] = i2;

    const float3 &p0 = positions[i0];
    const float3 &p1 = positions[i1];
    const float3 &p2 = positions[i2];
    const float3 face_n = math::normalize(math::cross(p1 - p0, p2 - p0));
    cache->tri_normals[t] = float4(face_n, 0.0f);
  }

  cache->index_buf.reset(GPU_indexbuf_calloc());
  cache->index_buf->init(index_count, indices, 0, uint32_t(vert_count - 1), GPU_PRIM_TRIS, false);
  GPU_indexbuf_use(cache->index_buf.get());

  cache->blas.reset(GPU_ray_tracing_blas_alloc("DDGI_Mesh_BLAS"));
  if (!cache->blas) {
    return nullptr;
  }
  cache->blas->add_geometry(*cache->index_buf, *cache->vert_buf);
  cache->blas->build();

  MeshBLASCache *result = cache.get();
  entry = std::move(cache);
  return result;
}

void DDGIRayTraceBackend::begin_sync()
{
  tlas_valid_ = false;
  instance_count_ = 0;
  light_count_ = 0;

  instance_buf_.clear();
  material_buf_.clear();
  material_cache_.clear();
  tri_normal_buf_.clear();
  light_buf_.clear();

  for (auto item : blas_cache_.items()) {
    if (item.value) {
      item.value->tri_offset = -1;
    }
  }

  if (is_supported()) {
    tlas_.reset(GPU_ray_tracing_tlas_alloc("DDGI_Scene_TLAS"));
  }
  else {
    tlas_.reset();
  }
}

void DDGIRayTraceBackend::sync_mesh_object(const Object *ob, const float4x4 &object_to_world)
{
  if (!tlas_ || ob == nullptr || ob->type != OB_MESH || ob->data == nullptr) {
    return;
  }

  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  MeshBLASCache *cache = get_or_build_blas(mesh);
  if (cache == nullptr || !cache->blas) {
    return;
  }

  if (cache->tri_offset < 0) {
    cache->tri_offset = int(tri_normal_buf_.size());
    const Span<int> tri_faces = mesh->corner_tri_faces();
    const VArray<int> material_indices = *mesh->attributes().lookup_or_default<int>(
        "material_index", bke::AttrDomain::Face, 0);
    for (int i : IndexRange(cache->tri_count)) {
      const float4 &normal = cache->tri_normals[i];
      tri_normal_buf_.append(
          float4(normal.xyz(), float(std::max(material_indices[tri_faces[i]], 0))));
    }
  }

  const int material_count = std::max(BKE_object_material_count_eval(*ob, mesh->id), 1);
  const uint material_offset = uint(material_buf_.size());
  for (int i : IndexRange(material_count)) {
    const Material *material = BKE_object_material_get_eval(*ob, mesh->id, short(i + 1));
    material_buf_.append(material_cache_.lookup_or_add_cb(
        material, [&]() { return extract_simple_material(material); }));
  }
  instance_buf_.append(uint4(uint(cache->tri_offset), material_offset, uint(material_count), 0u));

  tlas_->add_instance(*cache->blas, object_to_world, 0xFF);
  instance_count_++;
}

void DDGIRayTraceBackend::sync_light_object(const Object *ob, const float4x4 &object_to_world)
{
  if (ob == nullptr || ob->type != OB_LAMP || ob->data == nullptr) {
    return;
  }

  const Light *la = id_cast<const Light *>(ob->data);
  if (la->energy <= 0.0f) {
    return;
  }

  DDGILight dl{};
  const float3 pos = object_to_world.location();
  const float3 dir = math::normalize(-object_to_world.z_axis());
  float power = BKE_light_power(*la);
  if (la->mode & LA_UNNORMALIZED) {
    power *= BKE_light_area(*la, object_to_world);
  }
  const float3 color = BKE_light_color(*la) * (power * std::max(la->indirect_fac, 0.0f));
  const float shadow_flag = (la->mode & LA_SHADOW) ? 1.0f : 0.0f;

  switch (la->type) {
    case LA_LOCAL: {
      /* Point light: Blender Watt -> radiant intensity I = P / (4 * pi). */
      dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_POINT));
      dl.color_and_diffuse = float4(color * (1.0f / (4.0f * M_PI)), la->diff_fac);
      dl.direction_and_spot_outer = float4(dir, 0.0f);
      dl.extra = float4(0.0f, math::square(la->radius), la->spec_fac, shadow_flag);
      break;
    }
    case LA_SUN: {
      dl.position_and_type = float4(dir, float(DDGI_LIGHT_TYPE_SUN));
      dl.color_and_diffuse = float4(color, la->diff_fac);
      dl.direction_and_spot_outer = float4(dir, 0.0f);
      dl.extra = float4(0.0f, 0.0f, la->spec_fac, shadow_flag);
      break;
    }
    case LA_SPOT: {
      const float half_angle = la->spotsize * 0.5f;
      const float cos_outer = cosf(half_angle);
      const float cos_inner = cosf(half_angle * (1.0f - std::clamp(la->spotblend, 0.0f, 1.0f)));
      dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_SPOT));
      dl.color_and_diffuse = float4(color * (1.0f / (4.0f * M_PI)), la->diff_fac);
      dl.direction_and_spot_outer = float4(dir, cos_outer);
      dl.extra = float4(cos_inner, math::square(la->radius), la->spec_fac, shadow_flag);
      break;
    }
    case LA_AREA: {
      /* One-sided Lambertian emitter: radiant intensity on axis is flux / pi.
       * Bound the representative point's near-field falloff by the emitter size. */
      const float radius_squared = BKE_light_area(*la, object_to_world) * M_1_PI;
      dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_AREA));
      dl.color_and_diffuse = float4(color * M_1_PI, la->diff_fac);
      dl.direction_and_spot_outer = float4(dir, 0.0f);
      dl.extra = float4(0.0f, radius_squared, la->spec_fac, shadow_flag);
      break;
    }
    default:
      return;
  }

  light_buf_.append(dl);
  light_count_++;
}

void DDGIRayTraceBackend::end_sync()
{
  /* Prune unused BLAS entries from deleted meshes. */
  blas_cache_.remove_if([](const auto &item) { return !item.value || item.value->tri_offset < 0; });

  if (instance_buf_.is_empty()) {
    instance_buf_.append(uint4(0u, 0u, 1u, 0u));
    material_buf_.append(DDGIMaterial{});
  }
  if (tri_normal_buf_.is_empty()) {
    tri_normal_buf_.append(float4(0.0f, 0.0f, 1.0f, 0.0f));
  }
  if (light_buf_.is_empty()) {
    light_buf_.append(DDGILight{});
  }

  instance_buf_.push_update();
  material_buf_.push_update();
  tri_normal_buf_.push_update();
  light_buf_.push_update();

  if (tlas_ && instance_count_ > 0) {
    tlas_->build();
    tlas_valid_ = true;
  }
  else {
    tlas_valid_ = false;
  }
}

}  // namespace blender::eevee
