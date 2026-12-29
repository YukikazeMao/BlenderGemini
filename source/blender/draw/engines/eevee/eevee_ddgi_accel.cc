/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_ddgi_accel.hh"
#include "BLI_math_base.hh"
#include "draw_pass.hh"
#include "eevee_instance.hh"
#include "eevee_light.hh"

#include "BLI_path_utils.hh"
#include <atomic>
#include "BLI_hash_c.hh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "BLI_listbase.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "MEM_guardedalloc.h"

#include "BLI_bit_vector.hh"
#include "BLI_math_half.hh"
#include "BKE_image.hh"
#include "BKE_image_gpu.hh"
#include "IMB_imbuf_types.hh"
#include "IMB_partial_update.hh"
#include "DNA_image_types.h"
#include "BKE_attribute.hh"
#include "BKE_light.h"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_types.hh"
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

/* The layout is shared with hwrt::sample_material. Each channel owns its mapping.
 * Per-image scene-linear RGBA16F layers allow reuse across color, PBR and HDR inputs. */
struct RTSceneModule::TextureCache {
  struct Layer {
    blender::Image *image = nullptr;
    ImageUser user = {};
    uint uid = 0;
    int64_t changeset = -1;
    gpu::Texture *source = nullptr;
    bool dirty = false;
  };
  struct Slot {
    const blender::Material *material;
    const Mesh *mesh;
  };
  static constexpr int max_layers = 88; /* 58.67 MiB with mips, < 128 MiB even during resize. */
  static constexpr int resolution = 256;
  Vector<Slot> slots;
  Vector<Layer> layers;
  Vector<Layer> previous;
  Vector<float4> previous_params;
  /* x = alpha multiplier, y = atlas layer, z = cull backface, w = use VSM for
   * this candidate. The following two vectors describe the UV transform. */
  draw::StorageArrayBuffer<float4, 1> coverage_buf = {"HWRT.Coverage"};
  Vector<float4> previous_coverage;
  bool shading = false;
  int coverage_mode = 0;
  bool coverage_complete = false;
  Texture atlas = {"HWRT.HitAtlas"};
  draw::StorageArrayBuffer<uint4, 1> uv_buf = {"HWRT.HitUV"};
  draw::StorageArrayBuffer<float4, 1> param_buf = {"HWRT.HitMaterial"};
  PassSimple pack = {"HWRT.Pack"};
  bool enabled = false;
  bool ready = false;
  bool has_uv = false;
  int rejected = 0;
  int overflow = 0;
  int unavailable = 0;
  int capacity = 0;

  void release()
  {
    for (Layer &l : layers) {
      if (l.source) {
        GPU_texture_free(l.source);
        l.source = nullptr;
      }
    }
  }
  ~TextureCache()
  {
    release();
  }

  int acquire(blender::Image *image, ImageUser user, int frame)
  {
    if (!image || !ELEM(image->source, IMA_SRC_FILE, IMA_SRC_GENERATED, IMA_SRC_SEQUENCE,
                        IMA_SRC_MOVIE) || image->type == IMA_TYPE_MULTILAYER)
    {
      return -1;
    }
    if (ELEM(image->source, IMA_SRC_SEQUENCE, IMA_SRC_MOVIE)) {
      BKE_image_user_frame_calc(image, &user, frame);
    }
    for (int i : layers.index_range()) {
      const Layer &l = layers[i];
      if (l.image == image && l.user.framenr == user.framenr && l.user.view == user.view) {
        return i;
      }
    }
    if (layers.size() >= max_layers) {
      overflow++;
      return -1;
    }
    const int i = int(layers.size());
    Layer l;
    l.image = image;
    l.uid = image->id.session_uid;
    l.user = user;
    l.source = BKE_image_acquire_gpu_texture(image, &l.user);
    if (!l.source) {
      return -1;
    }
    void *lock = nullptr;
    ImBuf *ibuf = BKE_image_acquire_ibuf(image, &l.user, &lock);
    if (!ibuf) {
      BKE_image_release_ibuf(image, ibuf, lock);
      GPU_texture_free(l.source);
      return -1;
    }
    const Layer *old = i < previous.size() ? &previous[i] : nullptr;
    l.changeset = IMB_partial_update_changeset_id_current();
    l.dirty = !old || old->uid != l.uid || old->image != image ||
              old->user.framenr != user.framenr || old->user.view != user.view ||
              IMB_partial_update_collect(ibuf, old->changeset).kind !=
                  imbuf::partial_update::Changes::Kind::None;
    BKE_image_release_ibuf(image, ibuf, lock);
    layers.append(l);
    return i;
  }

  static const bNodeSocket *source(const bNodeSocket *input)
  {
    return input && !input->logically_linked_sockets().is_empty() ?
               input->logically_linked_sockets().first() : nullptr;
  }

  bool channel(const bNodeSocket *out, const char *uv_name, int frame, int c, float4 *params)
  {
    float factor = 1.0f;
    int component = 0;
    /* A bounded walk also rejects cycles without recursing into node groups. */
    for (int depth = 0; out && depth < 8; depth++) {
      const bNode &node = out->owner_node();
      if (node.type_legacy == SH_NODE_MATH && node.custom1 == NODE_MATH_MULTIPLY &&
          node.custom2 == 0)
      {
        const bNodeSocket *a = node.input_sockets()[0];
        const bNodeSocket *b = node.input_sockets()[1];
        if (!source(a)) {
          std::swap(a, b);
        }
        if (source(b) || !b->default_value) {
          return false;
        }
        factor *= static_cast<const bNodeSocketValueFloat *>(b->default_value)->value;
        out = source(a);
        continue;
      }
      if (node.type_legacy == SH_NODE_SEPARATE_COLOR && node.storage && component == 0 &&
          static_cast<const NodeCombSepColor *>(node.storage)->mode == NODE_COMBSEP_COLOR_RGB)
      {
        component = out->index() + 1;
        out = source(node.input_sockets()[0]);
        continue;
      }
      if (node.type_legacy != SH_NODE_TEX_IMAGE || !node.storage) {
        return false;
      }
      const auto &tex = *static_cast<const NodeTexImage *>(node.storage);
      if (tex.projection != SHD_PROJ_FLAT || !ELEM(tex.interpolation, SHD_INTERP_LINEAR,
                                                  SHD_INTERP_CLOSEST))
      {
        return false;
      }
      if (out->index() == 1) {
        component = 4;
      }
      float4 u(1, 0, 0, 0), v(0, 1, 0, 0);
      const bNodeSocket *coord = source(node.input_by_identifier(UString("Vector")));
      if (coord && coord->owner_node().type_legacy == SH_NODE_MAPPING) {
        const bNode &mapping = coord->owner_node();
        if (!ELEM(mapping.custom1, NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_VECTOR,
                  NODE_MAPPING_TYPE_TEXTURE))
        {
          return false;
        }
        float3 values[3];
        for (int j = 0; j < 3; j++) {
          const bNodeSocket *s = mapping.input_sockets()[j + 1];
          if (source(s) || !s->default_value) {
            return false;
          }
          values[j] = float3(static_cast<const bNodeSocketValueVector *>(s->default_value)->value);
        }
        const float3 t = mapping.custom1 == NODE_MAPPING_TYPE_VECTOR ? float3(0) : values[0];
        const float3 r = values[1], scale = values[2];
        if (r.x != 0 || r.y != 0 || scale.x == 0 || scale.y == 0) {
          return false;
        }
        const float cs = std::cos(r.z), sn = std::sin(r.z);
        if (mapping.custom1 == NODE_MAPPING_TYPE_TEXTURE) {
          u = float4(cs, sn, -cs * t.x - sn * t.y, 0) / scale.x;
          v = float4(-sn, cs, sn * t.x - cs * t.y, 0) / scale.y;
        }
        else {
          u = float4(cs * scale.x, -sn * scale.y, t.x, 0);
          v = float4(sn * scale.x, cs * scale.y, t.y, 0);
        }
        coord = source(mapping.input_sockets()[0]);
        if (!coord) {
          return false;
        }
      }
      if (coord) {
        const bNode &input = coord->owner_node();
        if (input.type_legacy == SH_NODE_UVMAP && input.storage) {
          const char *name = static_cast<const NodeShaderUVMap *>(input.storage)->uv_map;
          if (name[0] && !STREQ(name, uv_name)) {
            return false;
          }
        }
        else if (input.type_legacy != SH_NODE_TEX_COORD || !STREQ(coord->identifier, "UV")) {
          return false;
        }
      }
      const float det = std::abs(u.x * v.y - u.y * v.x);
      if (!(det > 1e-12f) || !std::isfinite(det + u.z + v.z + factor)) {
        return false;
      }
      const int prev_overflow = overflow;
      int layer = acquire(reinterpret_cast<blender::Image *>(node.id), tex.iuser, frame);
      if (layer < 0) {
        unavailable += int(overflow == prev_overflow);
        return false;
      }
      u.w = float(tex.extension + 4 * component + (tex.interpolation == SHD_INTERP_CLOSEST ? 32 : 0));
      v.w = 0.5f * std::log2(det);
      params[2][c] *= factor;
      params[3][c] = float(layer);
      params[4 + c * 2] = u;
      params[5 + c * 2] = v;
      return true;
    }
    return false;
  }
};

RTSceneModule::RTSceneModule(Instance &inst) : inst_(inst) {}
RTSceneModule::~RTSceneModule() = default;


/* Match the octahedral encoding used by the probe shader. */
static uint pack_triangle_normal(const float3 &normal, const int bits)
{
  const float3 abs_normal = math::abs(normal);
  const float sum = abs_normal.x + abs_normal.y + abs_normal.z;
  float2 oct = sum > 0.0f ? float2(normal.x, normal.y) / sum : float2(0.0f);
  if (normal.z < 0.0f) {
    oct = float2(1.0f - std::abs(oct.y), 1.0f - std::abs(oct.x)) *
          float2(oct.x >= 0.0f ? 1.0f : -1.0f, oct.y >= 0.0f ? 1.0f : -1.0f);
  }
  const uint mask = (1u << bits) - 1u;
  const float2 encoded = math::clamp(oct, float2(-1.0f), float2(1.0f)) * float(mask >> 1u);
  return (uint(std::lround(encoded.x)) & mask) | ((uint(std::lround(encoded.y)) & mask) << bits);
}

bool RTSceneModule::is_supported()
{
  return GPU_ray_query_support();
}

uint64_t RTSceneModule::compute_position_fingerprint(Span<float3> positions)
{
  const int count = int(positions.size());
  if (count <= 0) {
    return 0;
  }

  uint64_t hash = uint64_t(count) * 0x9e3779b97f4a7c15ULL;
  constexpr int kSampleCount = 64;
  const int step = std::max(count / kSampleCount, 1);
  for (int i = 0; i < count; i += step) {
    const float3 &p = positions[i];
    uint32_t bx = 0, by = 0, bz = 0;
    std::memcpy(&bx, &p.x, sizeof(uint32_t));
    std::memcpy(&by, &p.y, sizeof(uint32_t));
    std::memcpy(&bz, &p.z, sizeof(uint32_t));
    uint64_t packed = (uint64_t(bx) << 32) ^ (uint64_t(by) << 16) ^ uint64_t(bz);
    hash ^= packed + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  }
  const float3 &last_p = positions[count - 1];
  uint32_t lx = 0, ly = 0, lz = 0;
  std::memcpy(&lx, &last_p.x, sizeof(uint32_t));
  std::memcpy(&ly, &last_p.y, sizeof(uint32_t));
  std::memcpy(&lz, &last_p.z, sizeof(uint32_t));
  hash ^= (uint64_t(lx) << 32) ^ (uint64_t(ly) << 16) ^ uint64_t(lz);
  return hash;
}

static const bNode *find_eevee_material_output(const bNodeTree &tree)
{
  const bNode *active_eevee = nullptr;
  const bNode *active_all = nullptr;
  const bNode *fallback_eevee = nullptr;
  const bNode *fallback_all = nullptr;

  for (const bNode *node : tree.all_nodes()) {
    if (node->type_legacy != SH_NODE_OUTPUT_MATERIAL) {
      continue;
    }
    const bool is_active = (node->flag & NODE_DO_OUTPUT) != 0;
    if (node->custom1 == SHD_OUTPUT_EEVEE) {
      if (is_active && active_eevee == nullptr) {
        active_eevee = node;
      }
      else if (fallback_eevee == nullptr) {
        fallback_eevee = node;
      }
    }
    else if (node->custom1 == SHD_OUTPUT_ALL) {
      if (is_active && active_all == nullptr) {
        active_all = node;
      }
      else if (fallback_all == nullptr) {
        fallback_all = node;
      }
    }
  }

  if (active_eevee != nullptr) {
    return active_eevee;
  }
  if (active_all != nullptr) {
    return active_all;
  }
  if (fallback_eevee != nullptr) {
    return fallback_eevee;
  }
  return fallback_all;
}

bool RTSceneModule::is_volume_only_material(const blender::Material *material)
{
  if (material == nullptr || material->nodetree == nullptr) {
    return false;
  }

  const bNodeTree &tree = *material->nodetree;
  tree.ensure_topology_cache();
  const bNode *output = find_eevee_material_output(tree);
  if (output == nullptr) {
    return false;
  }

  const bNodeSocket *volume_sock = output->input_by_identifier(UString("Volume"));
  const bool has_volume = (volume_sock != nullptr &&
                           !volume_sock->logically_linked_sockets().is_empty());
  if (!has_volume) {
    return false;
  }

  const bNodeSocket *surface_sock = output->input_by_identifier(UString("Surface"));
  if (surface_sock == nullptr || surface_sock->logically_linked_sockets().is_empty()) {
    /* Pure volume material (Volume output linked, no Surface closure). */
    return true;
  }

  /* Also ignore volume domains whose surface shell is purely Transparent BSDF or zero-alpha. */
  const bNode &surface_src = surface_sock->logically_linked_sockets().first()->owner_node();
  if (surface_src.type_legacy == SH_NODE_BSDF_TRANSPARENT) {
    return true;
  }
  if (surface_src.type_legacy == SH_NODE_BSDF_PRINCIPLED) {
    const bNodeSocket *alpha_sock = surface_src.input_by_identifier(UString("Alpha"));
    if (alpha_sock != nullptr && alpha_sock->logically_linked_sockets().is_empty() &&
        alpha_sock->default_value != nullptr)
    {
      const float alpha =
          static_cast<const bNodeSocketValueFloat *>(alpha_sock->default_value)->value;
      if (alpha <= 1e-3f) {
        return true;
      }
    }
  }

  return false;
}

DDGIMaterial RTSceneModule::extract_simple_material(const blender::Material *material, float4 *raw)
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
  float emission_indirect_strength = 1.0f;

  const bNode *shader = nullptr;
  if (material && material->nodetree) {
    /* The ray query can evaluate constant surface inputs. Prefer the shader connected
     * directly to the active EEVEE output over an unrelated node in the tree. */
    const bNodeTree &tree = *material->nodetree;
    tree.ensure_topology_cache();
    if (const bNode *output = find_eevee_material_output(tree)) {
      const bNodeSocket *surface = output->input_by_identifier(UString("Surface"));
      if (surface != nullptr && !surface->logically_linked_sockets().is_empty()) {
        const bNode &source = surface->logically_linked_sockets().first()->owner_node();
        if (ELEM(source.type_legacy,
                 SH_NODE_BSDF_PRINCIPLED,
                 SH_NODE_BSDF_DIFFUSE,
                 SH_NODE_EMISSION))
        {
          shader = &source;
        }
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
        emission_indirect_strength = float_input("Emission Indirect Strength", 1.0f);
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
        emission_indirect_strength = float_input("Indirect Strength", 1.0f);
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
  const float env_emission_scale = std::clamp(emission_indirect_strength, 0.0f, 10.0f);
  if (raw) {
    raw[0] = float4(base_color, metallic);
    raw[1] = float4(specular_tint * dielectric_f0, 1.0f - std::clamp(transmission, 0.0f, 1.0f));
    raw[2] = float4(1, 1, 1, std::max(emission_strength, 0.0f) * env_emission_scale);
  }
  return {float4(diffuse, std::clamp(roughness, 0.0f, 1.0f)),
          float4(f0, f90),
          float4(emission * (std::max(emission_strength, 0.0f) * env_emission_scale), 0.0f)};
}

RTSceneModule::MeshBLASCache *RTSceneModule::get_or_build_blas(const MeshKey &key,
                                                               const PendingMeshInfo &info)
{
  const Mesh *mesh = key.mesh;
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
  const int raw_tri_count = int(corner_tris.size());
  const uint64_t pos_hash = compute_position_fingerprint(positions);

  auto &entry = blas_cache_.lookup_or_add_default(key);
  if (entry && !info.recalc_geom && entry->vert_count == vert_count &&
      entry->raw_tri_count == raw_tri_count && entry->pos_hash == pos_hash)
  {
    return entry.get();
  }

  auto cache = std::make_unique<MeshBLASCache>();
  cache->vert_count = vert_count;
  cache->raw_tri_count = raw_tri_count;
  cache->pos_hash = pos_hash;
  cache->version = next_blas_version_++;

  if (!key.volume_slots.empty()) {
    const Span<int> tri_faces = mesh->corner_tri_faces();
    const VArray<int> material_indices = *mesh->attributes().lookup_or_default<int>(
        "material_index", bke::AttrDomain::Face, 0);
    const int slot_count = int(key.volume_slots.size());
    cache->source_tri_indices.reserve(raw_tri_count);
    for (int t = 0; t < raw_tri_count; t++) {
      const int face = tri_faces[t];
      const int mat_idx = (slot_count > 0) ?
                              std::clamp(material_indices[face], 0, slot_count - 1) :
                              0;
      if (mat_idx < slot_count && key.volume_slots[mat_idx]) {
        continue;
      }
      cache->source_tri_indices.append(t);
    }
    if (cache->source_tri_indices.is_empty()) {
      /* Valid empty variant: all used faces are volumes despite an unused surface slot. */
      entry = std::move(cache);
      return entry.get();
    }
  }

  const bool use_filtered = !cache->source_tri_indices.is_empty();
  const int tri_count = use_filtered ? int(cache->source_tri_indices.size()) : raw_tri_count;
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
  cache->geometric_normals.resize(tri_count);

  threading::parallel_for(IndexRange(tri_count), 4096, [&](const IndexRange range) {
    for (const int t : range) {
      const int orig_t = use_filtered ? cache->source_tri_indices[t] : t;
      const int3 &tri = corner_tris[orig_t];
      const uint32_t i0 = uint32_t(corner_verts[tri[0]]);
      const uint32_t i1 = uint32_t(corner_verts[tri[1]]);
      const uint32_t i2 = uint32_t(corner_verts[tri[2]]);
      indices[t * 3 + 0] = i0;
      indices[t * 3 + 1] = i1;
      indices[t * 3 + 2] = i2;

      const float3 &p0 = positions[i0];
      const float3 &p1 = positions[i1];
      const float3 &p2 = positions[i2];
      cache->geometric_normals[t] = pack_triangle_normal(math::cross(p1 - p0, p2 - p0), 8);
    }
  });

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

/** Return bytes submitted (including allocated padding), not VRAM residency.
 * Only copy the active range into the host mirror. This also detects changed slot
 * offsets when a rigid instance is removed without changing any vertex data. */
template<typename Buffer, typename T>
static int64_t upload_table(Buffer &buffer, Vector<T> &mirror, const bool reuse)
{
  const Span<T> active = buffer.as_span().take_front(buffer.size());
  if (reuse) {
    if (active.size() == mirror.size() &&
        (active.is_empty() ||
         std::memcmp(active.data(), mirror.data(), active.size() * sizeof(T)) == 0))
    {
      return 0;
    }
    mirror = Vector<T>(active);
  }
  buffer.push_update();
  return int64_t(sizeof(T)) * buffer.as_span().size();
}

void RTSceneModule::begin_sync(const Consumers consumers)
{
  consumers_ = consumers;
  track_surfaces_ = inst_.is_hwrt_engine && consumers.diffuse && consumers.reflections &&
                    inst_.scene->hwrt.cache_mode != 0 && inst_.scene->hwrt.gi_secondary;
  surface_ids_.clear();
  if (!track_surfaces_ && !previous_surface_ids_.is_empty()) {
    previous_surface_ids_.clear_and_shrink();
    surface_ids_.clear_and_shrink();
    surface_version_++;
  }
  const bool requested = consumers.geometry();
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTConsumers reflection=%d shadows=%d diffuse=%d ddgi=%d requested=%d\n",
                 int(consumers.reflections),
                 int(consumers.shadows),
                 int(consumers.diffuse),
                 int(inst_.ddgi != nullptr),
                 int(requested));
  }
  if (!requested && !enabled_) {
    return;
  }
  enabled_ = requested && is_supported();
  instance_count_ = 0;
  light_count_ = 0;
  proc_gobo_count_ = 0;

  pending_instances_.clear();
  pending_meshes_.clear();
  pending_lights_.clear();
  if (enabled_ && consumers_.surface_inputs()) {
    const bool surface_images = consumers_.diffuse ||
                                (consumers_.reflections &&
                                 (inst_.settings().ray_tracing_options.flag &
                                  RAYTRACE_EEVEE_HWRT_TEXTURES) != 0);
    const bool use_images = surface_images || consumers_.shadows;
    if (textures_ && textures_->enabled != use_images) {
      textures_.reset();
    }
    if (!textures_) {
      textures_ = std::make_unique<TextureCache>();
      textures_->enabled = use_images;
      textures_->uv_buf[0] = uint4(0u);
      textures_->param_buf[0] = float4(0.0f);
      textures_->uv_buf.push_update();
      textures_->param_buf.push_update();
      if (consumers_.shadows) {
        textures_->coverage_buf[0] = float4(0.0f);
        textures_->coverage_buf.push_update();
      }
    }
    textures_->release();
    textures_->layers.clear();
    textures_->shading = surface_images;
    textures_->coverage_mode = 0;
    textures_->coverage_complete = false;
    textures_->slots.clear();
    textures_->ready = false;
  }
  else {
    textures_.reset();
  }
  material_buf_.clear();
  material_cache_.clear();
  volume_material_cache_.clear();
  light_buf_.clear();
  proc_gobo_buf_.clear();

  if (!enabled_) {
    tlas_.reset();
    last_instance_data_.clear_and_shrink();
    last_material_data_.clear_and_shrink();
    last_override_data_.clear_and_shrink();
    blas_cache_.clear();
    tlas_valid_ = false;
    prev_instances_.clear();
  }
}

void RTSceneModule::sync_object(const ObjectRef &ob_ref)
{
  if (!enabled_ || !ob_ref.object) {
    return;
  }
  const Object *ob = ob_ref.object;
  if (ob->type == OB_MESH) {
    sync_mesh_object(ob, ob_ref.object_to_world());
    if (track_surfaces_) {
      surface_ids_.append(ObjectKey(ob_ref, 0));
    }
  }
  else if (ob->type == OB_LAMP && inst_.use_scene_lights()) {
    sync_light_object(ob, ObjectKey(ob_ref), ob_ref.object_to_world());
  }
}

void RTSceneModule::sync_mesh_object(const Object *ob, const float4x4 &object_to_world)
{
  if (ob == nullptr || ob->type != OB_MESH || ob->data == nullptr) {
    return;
  }

  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  if (mesh->vert_positions().is_empty() || mesh->corner_tris().is_empty()) {
    return;
  }

  const float det = math::determinant(float3x3(object_to_world));
  if (!std::isfinite(det) || det == 0.0f) {
    return;
  }

  const int material_count = std::max(BKE_object_material_count_eval(*ob, mesh->id), 1);
  Vector<const blender::Material *, 8> slot_materials;
  Vector<bool, 8> slot_is_volume;
  slot_materials.reserve(material_count);
  slot_is_volume.reserve(material_count);

  bool any_surface_slot = false;
  bool any_volume_slot = false;
  for (int i : IndexRange(material_count)) {
    const blender::Material *material = BKE_object_material_get_eval(*ob, mesh->id, short(i + 1));
    const bool is_vol = volume_material_cache_.lookup_or_add_cb(
        material, [&]() { return is_volume_only_material(material); });
    slot_materials.append(material);
    slot_is_volume.append(is_vol);
    any_surface_slot |= !is_vol;
    any_volume_slot |= is_vol;
  }

  /* Ignore pure volume-material meshes (e.g. fog / atmosphere boxes) so they never enter the
   * DDGI TLAS as opaque blockers or cause probes inside the volume to register backface hits. */
  if (!any_surface_slot) {
    return;
  }

  const bool recalc_geom = ((ob->id.recalc & ID_RECALC_GEOMETRY) != 0 ||
                            (mesh->id.recalc & ID_RECALC_GEOMETRY) != 0);
  MeshKey key{mesh, mesh->id.session_uid, {}};
  if (any_volume_slot) {
    key.volume_slots.assign(slot_is_volume.begin(), slot_is_volume.end());
  }
  pending_meshes_.lookup_or_add_default(key).recalc_geom |= recalc_geom;

  const uint material_offset = uint(material_buf_.size());
  for (const blender::Material *material : slot_materials) {
    if (textures_ && textures_->enabled) {
      textures_->slots.append({material, mesh});
    }
    material_buf_.append(material_cache_.lookup_or_add_cb(
        material, [&]() { return extract_simple_material(material); }));
  }

  const uint32_t neg_scale = (det < 0.0f) ? 1u : 0u;
  pending_instances_.append({ob,
                             std::move(key),
                             nullptr,
                             0,
                             object_to_world,
                             material_offset,
                             uint32_t(material_count),
                             neg_scale,
                             uint8_t(inst_.is_hwrt_engine &&
                                             (ob->visibility_flag & OB_HIDE_SHADOW) ?
                                         0xfd :
                                         0xff)});
}

void RTSceneModule::sync_light_object(const Object *ob,
                                      const ObjectKey &key,
                                      const float4x4 &object_to_world)
{
  if (ob == nullptr || ob->type != OB_LAMP || ob->data == nullptr) {
    return;
  }
  pending_lights_.append({ob, key, object_to_world});
}

/** Reuse addresses for all surviving meshes. Only new/replaced BLAS entries
 * need ranges. Empty holes become available on the next sync. Compact if the
 * payload would be too sparse, would grow its storage, or has many new pieces. */
bool RTSceneModule::plan_payload_update(Vector<int2> &ranges)
{
  const int64_t previous_size = tri_normal_buf_.size();
  if (!inst_.is_hwrt_engine || previous_size <= 1 ||
      tri_normal_buf_.as_span().size() > int64_t(UINT32_MAX) / int64_t(sizeof(uint4)))
  {
    return false;
  }
  Vector<int2> occupied;
  int64_t dirty = 0;
  int64_t active = 0;
  int parts = 0;
  for (const auto &ptr : blas_cache_.values()) {
    if (!ptr) {
      continue;
    }
    MeshBLASCache &cache = *ptr;
    cache.payload_dirty = cache.tri_offset < 0;
    active += cache.tri_count;
    if (cache.payload_dirty) {
      dirty += cache.tri_count;
      parts++;
    }
    else {
      occupied.append(int2(cache.tri_offset, cache.tri_count));
    }
  }
  if (occupied.is_empty() || dirty * 2 > active || parts > 128 ||
      active > tri_normal_buf_.as_span().size() || previous_size > active + active / 3 + 4096)
  {
    return false;
  }
  std::sort(occupied.begin(), occupied.end(), [](int2 a, int2 b) { return a.x < b.x; });
  Vector<int2> gaps;
  int end = 0;
  for (const int2 block : occupied) {
    if (block.x < end || block.x + block.y > previous_size) {
      return false;
    }
    if (block.x > end) {
      gaps.append(int2(end, block.x - end));
    }
    end = block.x + block.y;
  }
  gaps.append(int2(end, int(tri_normal_buf_.as_span().size()) - end));
  for (const auto &ptr : blas_cache_.values()) {
    if (!ptr || !ptr->payload_dirty) {
      continue;
    }
    int2 *best = nullptr;
    for (int2 &gap : gaps) {
      if (gap.y >= ptr->tri_count && (!best || gap.y < best->y)) {
        best = &gap;
      }
    }
    if (!best) {
      return false;
    }
    ptr->tri_offset = best->x;
    ranges.append(int2(best->x, ptr->tri_count));
    best->x += ptr->tri_count;
    best->y -= ptr->tri_count;
    end = std::max(end, best->x);
  }
  if (end > active + active / 3 + 4096) {
    return false;
  }
  while (tri_normal_buf_.size() < end) {
    tri_normal_buf_.append(uint4(0u));
  }
  return true;
}

/** Stage one compact upload. Copy into the live SSBO through the public GPU API.
 * The Vulkan graph tracks the copy and subsequent shader reads of the same resource. */
static int64_t patch_triangle_table(gpu::StorageBuf *dst,
                                    Span<uint4> table,
                                    Span<int2> ranges)
{
  int count = 0;
  for (const int2 range : ranges) {
    count += range.y;
  }
  if (count == 0) {
    return 0;
  }
  static const GPUVertFormat format = GPU_vertformat_from_attribute(
      "payload", gpu::VertAttrType::UINT_32_32_32_32);
  gpu::VertBufPtr staging(GPU_vertbuf_create_with_format(format));
  GPU_vertbuf_data_alloc(*staging, count);
  MutableSpan<uint4> payload = staging->data<uint4>();
  int src = 0;
  for (const int2 range : ranges) {
    payload.slice(src, range.y).copy_from(table.slice(range.x, range.y));
    src += range.y;
  }
  GPU_vertbuf_use(staging.get());
  uint start = 0;
  for (const int2 range : ranges) {
    const uint bytes = uint(range.y) * uint(sizeof(uint4));
    GPU_storagebuf_copy_sub_from_vertbuf(
        dst, staging.get(), uint(range.x) * uint(sizeof(uint4)), start, bytes);
    start += bytes;
  }
  return start;
}

RTSceneModule::Changes RTSceneModule::end_sync(const float4x4 *volume_transform)
{
  if (!enabled_) {
    return {};
  }
  /* Offline rendering resynchronizes after deferred shader/texture creation.
   * Do not build and immediately replace a transient scene before its first draw. */
  if (!inst_.is_viewport() && consumers_.surface_inputs() &&
      (inst_.materials.queued_shaders_count > 0 || inst_.materials.queued_textures_count > 0))
  {
    return {};
  }
  const LightModule &lights = inst_.lights;
  const bool has_volume = volume_transform != nullptr;
  const float4x4 volume_to_world = has_volume ? *volume_transform : float4x4::identity();
  /* Resolve lights after LightModule::end_sync() so cookie layers & Gobo params are finalized. */
  light_buf_.clear();
  proc_gobo_buf_.clear();
  light_count_ = 0;
  proc_gobo_count_ = 0;
  uint64_t cookie_signature = 0x9e3779b97f4a7c15ULL ^ lights.blocker_override_signature() ^
                              (lights.cookie_bake_revision() * 0x100000001b3ULL);

  const SceneHWRT &hwrt = inst_.scene->hwrt;
  const float3 vol_center = inst_.is_hwrt_engine ? float3(hwrt.sun_origin) :
                            has_volume          ? volume_to_world.location() :
                                                   float3(0.0f);
  const float3 vol_scale = has_volume ? float3(math::length(float3(volume_to_world.x_axis())),
                                               math::length(float3(volume_to_world.y_axis())),
                                               math::length(float3(volume_to_world.z_axis()))) :
                                        float3(4.0f);
  const float sun_half_extent = inst_.is_hwrt_engine ?
                                    std::max(hwrt.sun_size, 0.001f) :
                                    std::max(math::length(vol_scale) * 1.5f, 4.0f);
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTSun origin=%.5f,%.5f,%.5f half_extent=%.5f\n",
                 vol_center.x, vol_center.y, vol_center.z, sun_half_extent);
  }

  for (const PendingLight &pending : pending_lights_) {
    const Object *ob = pending.ob;
    const float4x4 &object_to_world = pending.object_to_world;
    const blender::Light *la = id_cast<const blender::Light *>(ob->data);
    const float indirect = std::max(la->indirect_fac, 0.0f);
    if (la->energy <= 0.0f || indirect == 0.0f) {
      continue;
    }

    const Light *eevee_light = lights.lookup_light(pending.key);

    DDGILight dl{};
    const float3 pos = object_to_world.location();
    float3 x_axis;
    float3 y_axis;
    float3 z_axis;
    if (eevee_light != nullptr) {
      x_axis = float3(eevee_light->object_to_world.x_axis());
      y_axis = float3(eevee_light->object_to_world.y_axis());
      z_axis = float3(eevee_light->object_to_world.z_axis());
    }
    else {
      float3 scale_unused;
      float3x3 rot = math::normalize_and_get_size(object_to_world.view<3, 3>(), scale_unused);
      if (math::dot(math::cross(rot[0], rot[1]), rot[2]) < 0.0f) {
        rot[1] = -rot[1];
      }
      x_axis = rot[0];
      y_axis = rot[1];
      z_axis = rot[2];
    }
    float dir_len = 0.0f;
    float3 dir = math::normalize_and_get_length(-z_axis, dir_len);
    if (dir_len <= 1e-6f) {
      dir = float3(0.0f, 0.0f, -1.0f);
      x_axis = float3(1.0f, 0.0f, 0.0f);
      y_axis = float3(0.0f, 1.0f, 0.0f);
      z_axis = float3(0.0f, 0.0f, 1.0f);
    }

    float power = BKE_light_power(*la);
    if (la->mode & LA_UNNORMALIZED) {
      power *= BKE_light_area(*la, object_to_world);
    }
    const float3 base_color = (eevee_light != nullptr) ? eevee_light->color : BKE_light_color(*la);
    const float3 color = base_color * (power * indirect);
    const float shadow_flag = (la->mode & LA_SHADOW) ? 1.0f : 0.0f;

    int ddgi_type = DDGI_LIGHT_TYPE_POINT;
    float x_param = 0.0f;
    float y_param = 0.0f;

    switch (la->type) {
      case LA_LOCAL: {
        ddgi_type = DDGI_LIGHT_TYPE_POINT;
        dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_POINT));
        dl.color_and_diffuse = float4(color * (1.0f / (4.0f * M_PI)), la->diff_fac);
        dl.direction_and_spot_outer = float4(dir, 0.0f);
        dl.extra = float4(0.0f, math::square(la->radius), la->spec_fac, shadow_flag);
        break;
      }
      case LA_SUN: {
        ddgi_type = DDGI_LIGHT_TYPE_SUN;
        const float half_angle = std::clamp(la->sun_angle * 0.5f, 0.0f, DEG2RADF(89.95f));
        dl.position_and_type = float4(0.0f, 0.0f, 0.0f, float(DDGI_LIGHT_TYPE_SUN));
        dl.color_and_diffuse = float4(color, la->diff_fac);
        dl.direction_and_spot_outer = float4(dir, 0.0f);
        dl.extra = float4(cosf(half_angle), 0.0f, la->spec_fac, shadow_flag);
        x_param = sun_half_extent;
        break;
      }
      case LA_SPOT: {
        ddgi_type = DDGI_LIGHT_TYPE_SPOT;
        const float half_angle = la->spotsize * 0.5f;
        const float cos_outer = cosf(half_angle);
        const float cos_inner = cosf(half_angle * (1.0f - std::clamp(la->spotblend, 0.0f, 1.0f)));
        dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_SPOT));
        dl.color_and_diffuse = float4(color * (1.0f / (4.0f * M_PI)), la->diff_fac);
        dl.direction_and_spot_outer = float4(dir, cos_outer);
        dl.extra = float4(cos_inner, math::square(la->radius), la->spec_fac, shadow_flag);
        x_param = (eevee_light != nullptr) ? eevee_light->spot.spot_tan :
                                             tanf(std::min(half_angle, float(M_PI_2 - 0.0001f)));
        break;
      }
      case LA_AREA: {
        ddgi_type = DDGI_LIGHT_TYPE_AREA;
        const float radius_squared = BKE_light_area(*la, object_to_world) * M_1_PI;
        dl.position_and_type = float4(pos, float(DDGI_LIGHT_TYPE_AREA));
        dl.color_and_diffuse = float4(color * M_1_PI, la->diff_fac);
        dl.direction_and_spot_outer = float4(dir, 0.0f);
        dl.extra = float4(0.0f, radius_squared, la->spec_fac, shadow_flag);
        if (eevee_light != nullptr) {
          x_param = eevee_light->area.size.x;
          y_param = eevee_light->area.size.y;
        }
        else {
          const bool is_irregular = ELEM(la->area_shape, LA_AREA_RECT, LA_AREA_ELLIPSE);
          x_param = std::max(la->area_size * 0.5f, 0.003f);
          y_param = std::max((is_irregular ? la->area_sizey : la->area_size) * 0.5f, 0.003f);
        }
        break;
      }
      default:
        continue;
    }

    dl.x_axis_and_param = float4(x_axis, x_param);
    dl.y_axis_and_param = float4(y_axis, y_param);
    dl.gobo_params0 = float4(1.0f, 1.0f, 0.0f, -1.0f);
    dl.gobo_tex_offset = float4(0.0f);
    dl.gobo_tex_rot = float4(0.0f);
    dl.gobo_tex_scale = float4(1.0f, 1.0f, 1.0f, 0.0f);
    dl.blocker_and_override = (eevee_light != nullptr) ? eevee_light->blocker_and_override :
                                                         uint4(0u);

    if (eevee_light != nullptr && eevee_light->style_mode != LA_STYLE_NONE) {
      if (eevee_light->style_mode == LA_STYLE_IMAGE && eevee_light->style_cookie_layer >= 0) {
        dl.gobo_params0 = float4(eevee_light->style_params0.x,
                                 eevee_light->style_params0.y,
                                 eevee_light->style_params0.z,
                                 float(eevee_light->style_cookie_layer));
        dl.gobo_tex_offset = float4(eevee_light->style_tex_offset.xyz(),
                                    eevee_light->style_params1.z);
        dl.gobo_tex_rot = eevee_light->style_tex_rot;
        dl.gobo_tex_scale = eevee_light->style_tex_scale;

        const uint64_t src_ptr = uint64_t(uintptr_t(eevee_light->style_image)) ^
                                 (uint64_t(uintptr_t(eevee_light->style_nodetree)) << 1u);
        cookie_signature = (cookie_signature * 0x100000001b3ULL) ^ src_ptr;
      }
      else if (eevee_light->style_mode >= LA_STYLE_LEAVES &&
               proc_gobo_count_ < DDGI_PROC_COOKIE_MAX_LAYERS)
      {
        const int proc_layer = proc_gobo_count_++;
        const uint style_flag = float_as_uint(eevee_light->style_params1.z);
        const bool world_space = (style_flag & LIGHT_STYLE_FLAG_WORLD_SPACE) != 0u;
        const float3 sun_origin = world_space ? vol_center :
                                                float3(math::dot(vol_center, x_axis),
                                                       math::dot(vol_center, y_axis),
                                                       math::dot(vol_center, z_axis));

        dl.gobo_params0 = float4(eevee_light->style_params0.x,
                                 eevee_light->style_params0.y,
                                 eevee_light->style_params0.z,
                                 float(DDGI_PROC_COOKIE_LAYER_OFFSET + proc_layer));
        dl.gobo_tex_offset = float4((ddgi_type == DDGI_LIGHT_TYPE_SUN) ? sun_origin.x : 0.0f,
                                    (ddgi_type == DDGI_LIGHT_TYPE_SUN) ? sun_origin.y : 0.0f,
                                    0.0f,
                                    eevee_light->style_params1.z);

        DDGIProcGoboParams gp{};
        gp.x_axis_and_type = float4(x_axis, float(ddgi_type));
        gp.y_axis_and_param = float4(
            y_axis, (ddgi_type == DDGI_LIGHT_TYPE_SUN) ? sun_half_extent : x_param);
        gp.z_axis_and_mode = float4(z_axis, float(eevee_light->style_mode));
        gp.style_params0 = eevee_light->style_params0;
        gp.style_params1 = eevee_light->style_params1;
        gp.tex_offset_and_tc = float4(eevee_light->style_tex_offset.xyz(),
                                      eevee_light->style_tex_scale.w);
        gp.tex_rot_and_sun_x = float4(eevee_light->style_tex_rot.xyz(), sun_origin.x);
        gp.tex_scale_and_sun_y = float4(eevee_light->style_tex_scale.xyz(), sun_origin.y);
        gp.extra = float4(sun_origin.z, 0.0f, 0.0f, 0.0f);
        proc_gobo_buf_.append(gp);
      }
    }

    light_buf_.append(dl);
    light_count_++;
  }
  /* Finish all unique mesh BLAS updates before resolving instance records. Linked duplicates and
   * instanced objects sharing a dirty mesh must reference the same BLAS for this sync instead of
   * replacing and freeing an earlier instance's MeshBLASCache mid-sync. */
  const uint64_t first_new_version = next_blas_version_;
  const int64_t previous_mesh_count = blas_cache_.size();
  for (const auto item : pending_meshes_.items()) {
    if (get_or_build_blas(item.key, item.value) == nullptr) {
      /* Never expose a partial scene. Retry the complete table on the next sync. */
      tlas_.reset();
      tlas_valid_ = false;
      prev_instances_.clear();
      blas_cache_.clear();
      return {};
    }
  }
  blas_cache_.remove_if([&](const auto &item) { return !pending_meshes_.contains(item.key); });
  const bool mesh_data_dirty = first_new_version != next_blas_version_ ||
                               previous_mesh_count != blas_cache_.size();

  for (InstanceRecord &rec : pending_instances_) {
    auto *cache_ptr = blas_cache_.lookup_ptr(rec.key);
    if (cache_ptr != nullptr && *cache_ptr && (*cache_ptr)->blas) {
      rec.blas_cache = cache_ptr->get();
      rec.blas_version = rec.blas_cache->version;
    }
  }
  pending_instances_.remove_if([](const InstanceRecord &rec) {
    return rec.blas_cache == nullptr || !rec.blas_cache->blas;
  });
  instance_count_ = int(pending_instances_.size());

  bool tlas_dirty = !tlas_valid_ || !tlas_ || pending_instances_.size() != prev_instances_.size();
  if (!tlas_dirty) {
    for (int64_t i : pending_instances_.index_range()) {
      if (!pending_instances_[i].geometry_matches(prev_instances_[i])) {
        tlas_dirty = true;
        break;
      }
    }
  }

  /* Instance transforms and ordering only affect TLAS and the instance table. */
  Vector<int2> dirty_ranges;
  const bool incremental = mesh_data_dirty && plan_payload_update(dirty_ranges);
  int64_t normal_bytes = 0;
  if (mesh_data_dirty) {
    if (!incremental) {
      tri_normal_buf_.clear();
      /* Reserve once before packing. Incremental growth copies the entire buffer and
       * recreates a GPU storage buffer for each power of two. */
      int64_t triangle_count = 0;
      for (const auto &entry : blas_cache_.values()) {
        if (entry) {
          triangle_count += entry->tri_count;
        }
      }
      if (triangle_count > 0) {
        tri_normal_buf_.get_or_resize(triangle_count - 1);
      }
      for (auto item : blas_cache_.items()) {
        if (item.value) {
          item.value->tri_offset = -1;
        }
      }
    }
    for (const MeshKey &key : pending_meshes_.keys()) {
      const Mesh *mesh = key.mesh;
      auto *cache_ptr = blas_cache_.lookup_ptr(key);
      if (cache_ptr == nullptr || !(*cache_ptr)) {
        continue;
      }
      MeshBLASCache &cache = *(*cache_ptr);
      if (incremental) {
        if (!cache.payload_dirty) {
          continue;
        }
      }
      else {
        if (cache.tri_offset >= 0) {
          continue;
        }
        cache.tri_offset = int(tri_normal_buf_.size());
      }
      const Span<int> tri_faces = mesh->corner_tri_faces();
      const VArray<int> material_indices = *mesh->attributes().lookup_or_default<int>(
          "material_index", bke::AttrDomain::Face, 0);
      const Span<int3> corner_tris = mesh->corner_tris();
      const Span<int> corner_verts = mesh->corner_verts();
      const bke::MeshNormalDomain normal_domain = mesh->normals_domain();
      Span<float3> normals;
      switch (normal_domain) {
        case bke::MeshNormalDomain::Face:
          normals = mesh->face_normals();
          break;
        case bke::MeshNormalDomain::Point:
          normals = mesh->vert_normals();
          break;
        case bke::MeshNormalDomain::Corner:
          normals = mesh->corner_normals();
          break;
      }
      Vector<uint> packed_normals;
      packed_normals.resize(normals.size());
      threading::parallel_for(normals.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          packed_normals[i] = pack_triangle_normal(normals[i], 16);
        }
      });
      static_assert(MAXMAT <= 0xffff);
      const bool use_filtered = !cache.source_tri_indices.is_empty();
      for (int i : IndexRange(cache.tri_count)) {
        const int orig_t = use_filtered ? cache.source_tri_indices[i] : i;
        const int face = tri_faces[orig_t];
        int3 normal_indices = corner_tris[orig_t];
        if (normal_domain == bke::MeshNormalDomain::Face) {
          normal_indices = int3(face);
        }
        else if (normal_domain == bke::MeshNormalDomain::Point) {
          normal_indices = int3(corner_verts[normal_indices.x],
                                corner_verts[normal_indices.y],
                                corner_verts[normal_indices.z]);
        }
        const uint material = uint(std::clamp(material_indices[face], 0, MAXMAT));
        const uint4 packed(packed_normals[normal_indices.x],
                           packed_normals[normal_indices.y],
                           packed_normals[normal_indices.z],
                           (cache.geometric_normals[i] << 16u) | material);
        if (incremental) {
          tri_normal_buf_[cache.tri_offset + i] = packed;
        }
        else {
          tri_normal_buf_.append(packed);
        }
      }
    }

    if (tri_normal_buf_.is_empty()) {
      tri_normal_buf_.append(uint4(0u));
    }
    if (incremental) {
      normal_bytes = patch_triangle_table(
          tri_normal_buf_, tri_normal_buf_.as_span(), dirty_ranges);
    }
    else {
      tri_normal_buf_.push_update();
      normal_bytes = int64_t(sizeof(uint4)) * tri_normal_buf_.as_span().size();
    }
  }

  if (tlas_dirty) {
    tlas_valid_ = false;
    tlas_.reset();
    prev_instances_.clear();
    if (instance_count_ > 0) {
      tlas_.reset(GPU_ray_tracing_tlas_alloc("EEVEE_Scene_TLAS"));
      if (tlas_) {
        for (const InstanceRecord &rec : pending_instances_) {
          if (tlas_->add_instance(*rec.blas_cache->blas, rec.transform, rec.ray_mask).id < 0) {
            tlas_.reset();
            break;
          }
        }
        if (tlas_) {
          tlas_->build();
          tlas_valid_ = true;
          prev_instances_ = pending_instances_;
        }
      }
      if (!tlas_valid_) {
        instance_count_ = 0;
      }
    }
  }

  static const bool trace_sync = BLI_getenv("BLENDER_EEVEE_RT_STATS") != nullptr;
  if (trace_sync) {
    int64_t active_triangles = 0;
    for (const auto &ptr : blas_cache_.values()) {
      if (ptr) {
        active_triangles += ptr->tri_count;
      }
    }
    std::fprintf(
        stderr,
        "RTScene instances=%d variants=%lld rebuilt=%llu tlas=%d triangles=%lld "
        "normal_payload=%lld lights=%d gobos=%d valid=%d\n",
        instance_count_,
        static_cast<long long>(blas_cache_.size()),
        static_cast<unsigned long long>(next_blas_version_ - first_new_version),
        int(tlas_dirty && tlas_valid_),
        static_cast<long long>(active_triangles),
        static_cast<long long>(normal_bytes),
        light_count_,
        proc_gobo_count_,
        int(is_valid()));
  }

  if (trace_sync && inst_.is_hwrt_engine) {
    std::fprintf(stderr,
                 "HWRTRanges incremental=%d patches=%lld length=%lld\n",
                 int(incremental),
                 static_cast<long long>(incremental ? dirty_ranges.size() : 0),
                 static_cast<long long>(tri_normal_buf_.size()));
  }

  instance_buf_.clear();
  inst_override_mask_buf_.clear();
  for (const InstanceRecord &rec : pending_instances_) {
    instance_buf_.append(uint4(
        uint(rec.blas_cache->tri_offset), rec.material_offset, rec.material_count, rec.neg_scale));
    const uint64_t ov_mask = lights.get_object_override_mask(rec.ob);
    inst_override_mask_buf_.append(uint2(uint(ov_mask), uint(ov_mask >> 32u)));
  }
  if (instance_buf_.is_empty()) {
    instance_buf_.append(uint4(0u, 0u, 1u, 0u));
    inst_override_mask_buf_.append(uint2(0u));
    material_buf_.append(DDGIMaterial{});
  }
  const Span<DDGILight> resolved_lights = light_buf_.as_span().take_front(light_count_);
  const Span<DDGIProcGoboParams> resolved_procs = proc_gobo_buf_.as_span().take_front(
      proc_gobo_count_);

  const bool proc_changed = resolved_procs.size() != previous_proc_gobos_.size() ||
                            (!resolved_procs.is_empty() &&
                             std::memcmp(resolved_procs.data(),
                                         previous_proc_gobos_.data(),
                                         sizeof(DDGIProcGoboParams) * resolved_procs.size()) != 0);
  if (proc_changed) {
    previous_proc_gobos_ = Vector<DDGIProcGoboParams>(resolved_procs);
  }
  proc_gobo_dirty_ |= proc_changed || !proc_cookie_tx_.is_valid();

  const bool light_data_changed = resolved_lights.size() != previous_lights_.size() ||
                                  (!resolved_lights.is_empty() &&
                                   std::memcmp(resolved_lights.data(),
                                               previous_lights_.data(),
                                               sizeof(DDGILight) * resolved_lights.size()) != 0);
  uint64_t emissive_signature = 0xcbf29ce484222325ULL;
  for (const DDGIMaterial &mat : material_buf_.as_span().take_front(material_buf_.size())) {
    uint32_t ex = 0, ey = 0, ez = 0;
    std::memcpy(&ex, &mat.emissive.x, sizeof(uint32_t));
    std::memcpy(&ey, &mat.emissive.y, sizeof(uint32_t));
    std::memcpy(&ez, &mat.emissive.z, sizeof(uint32_t));
    const uint64_t packed = (uint64_t(ex) << 32) ^ (uint64_t(ey) << 16) ^ uint64_t(ez);
    emissive_signature = (emissive_signature ^ packed) * 0x100000001b3ULL;
  }
  const bool emissive_changed = (emissive_signature != previous_emissive_signature_);

  const bool cookie_sig_changed = (cookie_signature != previous_cookie_signature_);
  const bool lights_changed = light_data_changed || proc_changed || cookie_sig_changed ||
                              emissive_changed;
  if (lights_changed) {
    previous_lights_ = Vector<DDGILight>(resolved_lights);
    previous_cookie_signature_ = cookie_signature;
    previous_emissive_signature_ = emissive_signature;
  }
  if (light_buf_.is_empty()) {
    light_buf_.append(DDGILight{});
  }
  if (proc_gobo_buf_.is_empty()) {
    proc_gobo_buf_.append(DDGIProcGoboParams{});
  }

  const bool reuse = inst_.is_hwrt_engine;
  const int64_t instance_bytes = upload_table(instance_buf_, last_instance_data_, reuse);
  const int64_t override_bytes = upload_table(inst_override_mask_buf_, last_override_data_, reuse);
  sync_textures(mesh_data_dirty, incremental, dirty_ranges);
  const int64_t material_bytes = upload_table(material_buf_, last_material_data_, reuse);
  if (track_surfaces_) {
    if (tlas_dirty || mesh_data_dirty || instance_bytes ||
        !(surface_ids_.as_span() == previous_surface_ids_.as_span()))
    {
      surface_version_++;
    }
    std::swap(surface_ids_, previous_surface_ids_);
  }
  if (reuse && (lights_changed || override_bytes || material_bytes)) {
    radiance_version_++;
  }
  if (trace_sync && reuse) {
    std::fprintf(stderr,
                 "HWRTUpload instances=%lld overrides=%lld materials=%lld lights=%lld\n",
                 static_cast<long long>(instance_bytes),
                 static_cast<long long>(override_bytes),
                 static_cast<long long>(material_bytes),
                 static_cast<long long>((light_data_changed || previous_lights_.is_empty()) ?
                                            sizeof(DDGILight) * light_buf_.as_span().size() :
                                            0));
  }
  /* Keep the GPU contents when the resolved light tables are unchanged. */
  if (light_data_changed || previous_lights_.is_empty()) {
    light_buf_.push_update();
  }
  if (proc_changed && proc_gobo_count_ > 0) {
    proc_gobo_buf_.push_update();
  }

  return {lights_changed, emissive_changed || cookie_sig_changed};
}

static uint4 pack_hit_uv(float2 a, float2 b, float2 c, float3 p, float3 q, float3 r)
{
  const float2 e = b - a, f = c - a;
  const float uv_area = std::abs(e.x * f.y - e.y * f.x);
  const float area = math::length(math::cross(q - p, r - p));
  const uint4 invalid(0, 0, 0, 0xffffffffu);
  if (!(area > 1e-20f && uv_area > 1e-20f)) {
    return invalid;
  }
  float log_area = std::log2(uv_area / area);
  if (!std::isfinite(log_area)) {
    return invalid;
  }
  uint4 packed;
  const float2 coords[] = {a, b, c};
  for (int i = 0; i < 3; i++) {
    const float2 uv = coords[i];
    if (!std::isfinite(uv.x + uv.y) || std::max(std::abs(uv.x), std::abs(uv.y)) > 65504) {
      return invalid;
    }
    const uint x = math::float_to_half(uv.x), y = math::float_to_half(uv.y);
    if (std::abs(math::half_to_float(uint16_t(x)) - uv.x) > 0.5f / 256 ||
        std::abs(math::half_to_float(uint16_t(y)) - uv.y) > 0.5f / 256)
    {
      return invalid;
    }
    packed[i] = x | (y << 16u);
  }
  std::memcpy(&packed.w, &log_area, sizeof(float));
  return packed;
}

void RTSceneModule::sync_textures(bool mesh_dirty,
                                  bool incremental,
                                  Span<int2> ranges)
{
  if (!textures_ || !textures_->enabled) {
    return;
  }
  TextureCache &t = *textures_;
  t.ready = false;
  t.rejected = 0;
  t.overflow = 0;
  t.unavailable = 0;
  int no_uv = 0, unsupported_surface = 0;
  const int64_t count = tri_normal_buf_.size();
  Vector<const Mesh *, 8> coverage_meshes;
  const int64_t param_count = 12 * t.slots.size();
  const int64_t limit = int64_t(GPU_max_storage_buffer_size()) / 16;
  /* No candidate may read a partial table. A size failure selects native visibility. */
  t.coverage_mode = consumers_.shadows ? 2 : 0;
  if (count == 0 || param_count == 0 || count > limit || param_count > limit) {
    t.has_uv = false;
    return;
  }
  if (consumers_.shadows) {
    int cutouts = 0, culled = 0, mapped = 0, unsupported = 0;
    /* A compact instance directory shares a buffer with per-slot coverage. This
     * leaves draw-manager object-info and resource-ID bindings intact. */
    const int64_t directory = instance_buf_.size();
    const int64_t elements = directory + 3 * t.slots.size();
    if (t.coverage_buf.size() != elements) {
      t.previous_coverage.clear();
    }
    t.coverage_buf.resize(elements);
    for (int i : IndexRange(directory)) {
      uint4 inst = instance_buf_[i];
      inst.y = uint(directory) + inst.y * 3u;
      /* The shadow directory owns .w. Do not overwrite the shared normal orientation. */
      inst.w = i < pending_instances_.size() ?
                   BLI_hash_string(pending_instances_[i].ob->id.name + 2) & 255u :
                   0u;
      std::memcpy(&t.coverage_buf[i], &inst, sizeof(uint4));
    }
    for (int i : t.slots.index_range()) {
      const auto &slot = t.slots[i];
      float4 *args = &t.coverage_buf[directory + 3 * i];
      args[0] = float4(1.0f, -1.0f, 0.0f, 0.0f);
      args[1] = args[2] = float4(0.0f);
      const blender::Material *ma = slot.material;
      if (!ma) {
        continue;
      }
      if (ma->blend_flag & MA_BL_CULL_BACKFACE_SHADOW) {
        args[0].z = 1.0f;
        culled++;
      }
      if (!ma->nodetree || !(ma->blend_flag & MA_BL_TRANSPARENT_SHADOW)) {
        continue;
      }
      const bNodeTree &tree = *ma->nodetree;
      tree.ensure_topology_cache();
      const bNode *output = find_eevee_material_output(tree);
      const bNodeSocket *surf = output ? TextureCache::source(
          output->input_by_identifier(UString("Surface"))) : nullptr;
      if (surf == nullptr) {
        continue;
      }
      const bNode &shader = surf->owner_node();
      if (shader.type_legacy == SH_NODE_BSDF_TRANSPARENT) {
        args[0].x = 0.0f;
        cutouts++;
        continue;
      }
      if (shader.type_legacy != SH_NODE_BSDF_PRINCIPLED) {
        /* A mixed closure or a group can hide arbitrary transparent branches. */
        if (ELEM(shader.type_legacy, SH_NODE_MIX_SHADER, SH_NODE_ADD_SHADER, NODE_GROUP)) {
          args[0].w = 1.0f;
          unsupported++;
        }
        continue;
      }
      const bNodeSocket *alpha = shader.input_by_identifier(UString("Alpha"));
      if (!alpha) {
        continue;
      }
      const bNodeSocket *src = TextureCache::source(alpha);
      if (src && src->owner_node().type_legacy != SH_NODE_VALUE) {
        const char *uv_name = slot.mesh->default_uv_map_name().c_str();
        float4 mapping[12] = {};
        mapping[2] = float4(1.0f);
        if (uv_name[0] && t.channel(src, uv_name, inst_.scene->r.cfra, 0, mapping)) {
          args[0].x = mapping[2].x;
          args[0].y = mapping[3].x;
          args[1] = mapping[4];
          args[2] = mapping[5];
          coverage_meshes.append_non_duplicates(slot.mesh);
          mapped++;
        }
        else {
          args[0].w = 1.0f;
          t.rejected++;
          unsupported++;
        }
      }
      else {
        const bNodeSocket *value = src ? src : alpha;
        if (value->default_value) {
          args[0].x = static_cast<const bNodeSocketValueFloat *>(value->default_value)->value;
          cutouts += int(args[0].x < 1.0f);
        }
      }
    }
    t.coverage_mode = int(cutouts + culled + mapped + unsupported > 0);
    t.coverage_complete = (unsupported == 0);
    /* Vulkan still needs a bound buffer for the fully opaque branch. */
    const int64_t bytes = upload_table(t.coverage_buf, t.previous_coverage, true);
    radiance_version_ += uint64_t(bytes != 0);
    if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
      std::fprintf(stderr,
                   "HWRTCoverage mode=%d constant=%d cull=%d mapped=%d fallback=%d bytes=%lld\n",
                   t.coverage_mode, cutouts, culled, mapped, unsupported,
                   static_cast<long long>(bytes));
    }
  }
  if (t.param_buf.size() != param_count) {
    t.previous_params.clear();
  }
  t.param_buf.resize(param_count);
  for (int i : t.slots.index_range()) {
    const auto &slot = t.slots[i];
    float4 *params = &t.param_buf[12 * i];
    std::fill_n(params, 12, float4(0.0f));
    params[3] = float4(-1.0f);
    if (!t.shading) {
      continue;
    }
    const char *uv_name = slot.mesh->default_uv_map_name().c_str();
    if (!slot.material || !slot.material->nodetree || !uv_name[0]) {
      no_uv += int(!uv_name[0]);
      continue;
    }
    const bNodeTree &tree = *slot.material->nodetree;
    tree.ensure_topology_cache();
    const bNode *output = find_eevee_material_output(tree);
    const bNodeSocket *surf = output ? TextureCache::source(
        output->input_by_identifier(UString("Surface"))) : nullptr;
    if (!surf) {
      continue;
    }
    const bNode &bsdf = surf->owner_node();
    if (!ELEM(bsdf.type_legacy, SH_NODE_BSDF_PRINCIPLED, SH_NODE_BSDF_DIFFUSE, SH_NODE_EMISSION)) {
      unsupported_surface++;
      continue;
    }
    extract_simple_material(slot.material, params);
    const char *inputs[] = {"Base Color", "Roughness", "Metallic", "Emission Color"};
    if (bsdf.type_legacy == SH_NODE_BSDF_DIFFUSE) {
      inputs[0] = "Color";
    }
    if (bsdf.type_legacy == SH_NODE_EMISSION) {
      inputs[3] = "Color";
    }
    for (int c = 0; c < 4; c++) {
      const bNodeSocket *out = TextureCache::source(bsdf.input_by_identifier(UString(inputs[c])));
      if (out && !ELEM(out->owner_node().type_legacy, SH_NODE_RGB, SH_NODE_VALUE) &&
          !t.channel(out, uv_name, inst_.scene->r.cfra, c, params))
      {
        t.rejected++;
      }
    }
  }
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTInputs slots=%lld layers=%lld rejected=%d geometry=%d\n",
                 static_cast<long long>(t.slots.size()), static_cast<long long>(t.layers.size()),
                 t.rejected, int(mesh_dirty));
    if (inst_.is_hwrt_engine) {
      std::fprintf(stderr,
                   "HWRTFallback no_uv_slots=%d surface=%d channel=%d overflow=%d unavailable=%d "
                   "uv_payload=%lld material_payload=%lld\n",
                   no_uv, unsupported_surface, t.rejected - t.overflow - t.unavailable,
                   t.overflow, t.unavailable,
                   static_cast<long long>((mesh_dirty || !t.has_uv) && !t.layers.is_empty() ?
                                              count * sizeof(uint4) : 0),
                   static_cast<long long>(material_buf_.size() * sizeof(DDGIMaterial)));
    }
  }
  if (t.layers.is_empty()) {
    t.has_uv = false;
    t.previous.clear();
    t.atlas.free();
    t.capacity = 0;
    return;
  }
  const int64_t bytes = upload_table(t.param_buf, t.previous_params, inst_.is_hwrt_engine);
  radiance_version_ += uint64_t(bytes != 0);
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTParams bytes=%lld\n", static_cast<long long>(bytes));
  }
  if (mesh_dirty || !t.has_uv) {
    const bool patch = incremental && t.has_uv && t.uv_buf.size() >= count;
    if (!patch) {
      const int64_t allocation = inst_.is_hwrt_engine ?
                                     std::min(limit, ((count + 16383) / 16384) * 16384) :
                                     count;
      t.uv_buf.resize(allocation);
      t.uv_buf.as_span().fill(uint4(0u));
    }
    for (const MeshKey &key : pending_meshes_.keys()) {
      const auto *entry = blas_cache_.lookup_ptr(key);
      if (!entry || !*entry || (*entry)->tri_offset < 0) {
        continue;
      }
      MeshBLASCache &cache = **entry;
      const Mesh &mesh = *key.mesh;
      if (patch && !cache.payload_dirty) {
        continue;
      }
      std::atomic<bool> uv_complete{true};
      const char *name = mesh.default_uv_map_name().c_str();
      const Span<int3> tris = mesh.corner_tris();
      const Span<int> verts = mesh.corner_verts();
      const Span<float3> pos = mesh.vert_positions();
      const VArray<float2> uv = name[0] ? *mesh.attributes().lookup<float2>(
          name, bke::AttrDomain::Corner) : VArray<float2>();
      threading::parallel_for(IndexRange(cache.tri_count), 4096, [&](IndexRange range) {
        for (int i : range) {
          int3 tri = tris[cache.source_tri_indices.is_empty() ? i : cache.source_tri_indices[i]];
          t.uv_buf[cache.tri_offset + i] = uv ?
              pack_hit_uv(uv[tri.x], uv[tri.y], uv[tri.z],
                          pos[verts[tri.x]], pos[verts[tri.y]], pos[verts[tri.z]]) :
              uint4(0, 0, 0, 0xffffffffu);
          if (t.uv_buf[cache.tri_offset + i].w == 0xffffffffu &&
              uv_complete.load(std::memory_order_relaxed)) {
            uv_complete.store(false, std::memory_order_relaxed);
          }
        }
      });
      cache.uv_complete = uv_complete.load(std::memory_order_relaxed);
    }
    int64_t uv_bytes = 0;
    if (patch) {
      uv_bytes = patch_triangle_table(t.uv_buf, t.uv_buf.as_span(), ranges);
    }
    else {
      t.uv_buf.push_update();
      uv_bytes = t.uv_buf.size() * int64_t(sizeof(uint4));
    }
    if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
      std::fprintf(stderr,
                   "HWRTUV patch=%d bytes=%lld\n",
                   int(patch),
                   static_cast<long long>(uv_bytes));
    }
    t.has_uv = true;
  }
  if (t.coverage_complete && !coverage_meshes.is_empty()) {
    /* Degenerate UVs make the per-triangle opacity path fall back to VSM. */
    for (const InstanceRecord &rec : pending_instances_) {
      if (!rec.blas_cache->uv_complete && coverage_meshes.contains(rec.key.mesh)) {
        t.coverage_complete = false;
        break;
      }
    }
  }
  const int size = TextureCache::resolution;
  const int layers = int(t.layers.size());
  if (layers > t.capacity || layers * 4 < t.capacity) {
    t.previous.clear();
    t.capacity = std::min(TextureCache::max_layers, int(power_of_2_max_u(layers)));
    t.atlas.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16,
                            int2(size), t.capacity,
                            GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE,
                            nullptr, 9);
    for (auto &l : t.layers) {
      l.dirty = true;
    }
  }
}

void RTSceneModule::prepare_textures()
{
  if (!textures_ || textures_->ready || textures_->layers.is_empty()) {
    return;
  }
  TextureCache &t = *textures_;
  gpu::Shader *shader = inst_.shaders.static_shader_get(LIGHT_COOKIE_PACK);
  if (!shader || !t.atlas.is_valid()) {
    return;
  }
  t.pack.init();
  int updates = 0;
  constexpr int groups = TextureCache::resolution / LIGHT_COOKIE_PACK_GROUP_SIZE;
  static_assert(TextureCache::resolution % LIGHT_COOKIE_PACK_GROUP_SIZE == 0);
  for (int i : t.layers.index_range()) {
    if (!t.layers[i].dirty) {
      continue;
    }
    auto &sub = t.pack.sub("HitTexture");
    sub.shader_set(shader);
    sub.bind_texture("src_tx", t.layers[i].source, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
    sub.bind_image("dst_tx", &t.atlas);
    sub.push_constant("dst_layer", i);
    sub.dispatch(int3(groups, groups, 1));
    updates++;
  }
  if (updates) {
    radiance_version_++;
    t.pack.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(t.pack);
    static_assert(TextureCache::resolution == GPU_TEXTURE_MIPMAP_UPDATE_CHUNK_SIZE);
    BitVector<> changed(1, true);
    for (int i : t.layers.index_range()) {
      if (t.layers[i].dirty) {
        GPU_texture_update_mipmap_chain_partial(t.atlas.gpu_texture(), i, changed);
      }
    }
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  t.release();
  t.previous = t.layers;
  t.ready = true;
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTAtlas layers=%d capacity=%d updates=%d unsupported=%d\n",
                 int(t.layers.size()), t.capacity, updates, t.rejected);
  }
}

bool RTSceneModule::textures_ready() const
{
  return textures_ && textures_->shading && textures_->ready;
}

bool RTSceneModule::shadow_coverage_complete() const
{
  return is_valid() && consumers_.shadows && textures_ && textures_->coverage_complete;
}

void RTSceneModule::bind_shadow_inputs(PassSimple::Sub &pass)
{
  BLI_assert(textures_ && consumers_.shadows);
  TextureCache &t = *textures_;
  if (!dummy_white_cookie_tx_.is_valid()) {
    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    dummy_white_cookie_tx_.ensure_2d_array(
        gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ, white);
  }
  pass.bind_tlas(0, tlas());
  pass.bind_ssbo(5, &tri_normal_buf());
  pass.bind_ssbo(7, &t.coverage_buf);
  pass.bind_ssbo(12, &t.uv_buf);
  GPUSamplerState repeat{GPU_SAMPLER_FILTERING_LINEAR};
  repeat.extend_x = repeat.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
  gpu::Texture **atlas = t.atlas.is_valid() ? &t.atlas : &dummy_white_cookie_tx_;
  pass.bind_texture(8, atlas, repeat);
  pass.bind_texture(9, atlas, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
  pass.push_constant("hwrt_coverage_mode", t.coverage_mode);
}

void RTSceneModule::bind_textures(PassSimple &pass)
{
  if (textures_ready()) {
    pass.bind_ssbo(11, &textures_->uv_buf);
    pass.bind_ssbo(12, &textures_->param_buf);
    GPUSamplerState repeat{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP};
    repeat.extend_x = repeat.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
    pass.bind_texture(2, &textures_->atlas, repeat);
    pass.bind_texture(3, &textures_->atlas,
                      GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP});
  }
  else {
    pass.bind_ssbo(11, &textures_->uv_buf);
    pass.bind_ssbo(12, &textures_->param_buf);
    pass.bind_texture(2, &dummy_white_cookie_tx_);
    pass.bind_texture(3, &dummy_white_cookie_tx_);
  }
}


void RTSceneModule::prepare(View &view)
{
  if (!is_valid()) {
    return;
  }
  prepare_textures();
  if (proc_gobo_dirty_ && proc_gobo_count() > 0) {
    proc_cookie_tx_.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16,
                                    int2(DDGI_PROC_COOKIE_RES),
                                    proc_gobo_count(),
                                    GPU_TEXTURE_USAGE_SHADER_READ |
                                        GPU_TEXTURE_USAGE_SHADER_WRITE);
    PassSimple &pass = gobo_bake_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(DDGI_GOBO_BAKE));
    pass.bind_ssbo(0, &proc_gobo_buf());
    pass.bind_image("dst_tx", &proc_cookie_tx_);
    pass.dispatch(int3(int(divide_ceil_u(uint(DDGI_PROC_COOKIE_RES), DDGI_PROC_COOKIE_GROUP_SIZE)),
                       int(divide_ceil_u(uint(DDGI_PROC_COOKIE_RES), DDGI_PROC_COOKIE_GROUP_SIZE)),
                       proc_gobo_count()));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
    proc_gobo_dirty_ = false;
  }
}

void RTSceneModule::bind_resources(PassSimple &pass)
{
  if (!dummy_white_cookie_tx_.is_valid()) {
    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    dummy_white_cookie_tx_.ensure_2d_array(
        gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ, white);
  }
  pass.bind_tlas(0, tlas());
  pass.bind_ssbo(0, &instance_buf());
  pass.bind_ssbo(1, &tri_normal_buf());
  pass.bind_ssbo(2, &light_buf());
  pass.bind_ssbo(3, &material_buf());
  pass.bind_ssbo(LIGHT_BLOCKER_BUF_SLOT, &inst_.lights.blocker_buf());
  pass.bind_ssbo(LIGHT_OVERRIDE_BUF_SLOT, &inst_.lights.override_buf());
  pass.bind_ssbo(LIGHT_OBJ_OVERRIDE_MASK_BUF_SLOT, &inst_override_mask_buf());
  pass.bind_texture(LIGHT_COOKIE_TEX_SLOT,
                    inst_.lights.cookie_atlas_texture_ptr(),
                    GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP});
  pass.bind_texture(LIGHT_BLOCKER_SDF_TEX_SLOT,
                    inst_.lights.blocker_sdf_texture_ptr(),
                    GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
  pass.bind_texture(0,
                    (proc_gobo_count() > 0 && proc_cookie_tx_.is_valid()) ?
                        &proc_cookie_tx_ :
                        &dummy_white_cookie_tx_,
                    GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
}

}  // namespace blender::eevee
