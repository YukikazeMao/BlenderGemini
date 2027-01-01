/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_ddgi_accel.hh"
#include "BLI_math_base.hh"
#include "GPU_capabilities.hh"
#include "GPU_context.hh"
#include "GPU_debug.hh"
#include "GPU_material.hh"
#include "GPU_shader.hh"
#include "draw_pass.hh"
#include "eevee_instance.hh"
#include "eevee_light.hh"
#include "engines/eevee_hwrt/hwrt_options.hh"

#include "BLI_path_utils.hh"
#include "BLI_fileops.hh"
#include <atomic>
#ifdef WITH_TBB
#  include <tbb/task_group.h>
#endif
#include <array>
#include "BLI_hash_c.hh"
#include "BLI_time.hh"
#include "engines/eevee_hwrt/hwrt_film.hh"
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
#include "DNA_colorband_types.h"
#include "BKE_attribute.hh"
#include "BKE_light.h"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_types.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "DNA_light_types.h"
#include "DNA_material_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"

#include "GPU_capabilities.hh"

namespace blender {
bool GPU_upload_triangle_runs(gpu::StorageBuf *, const uint4 *, const int2 *, int, int);
}
namespace blender::eevee {

/* The layout is shared with hwrt::sample_material. Each channel owns its mapping.
 * Per-image scene-linear RGBA16F layers allow reuse across color, PBR and HDR inputs. */
struct RTSceneModule::TextureCache {
#ifdef WITH_TBB
  /* Per-sync, never cross-frame. Workers read evaluated mesh attributes only.
   * The render thread joins all work before consuming triangle tables, uploading
   * geometry or touching acceleration structures. */
  struct Prepared {
    Vector<uint4> normals, uv;
    Vector<uint> geometric;
    uint32_t *indices = nullptr;
    bool complete = false;
    ~Prepared()
    {
      if (indices)
        MEM_delete(indices);
    }
  };
  struct MeshTasks {
    Map<const Mesh *, std::unique_ptr<Prepared>> pending;
    tbb::task_group group;
    int64_t triangles = 0;
    bool done = false;
    ~MeshTasks()
    {
      if (!done)
        group.wait();
    }
    void add(const Mesh &mesh);
    Prepared *get(const Mesh *mesh, int count) const
    {
      const auto *entry = pending.lookup_ptr(mesh);
      return done && entry && (*entry)->normals.size() == count ? entry->get() : nullptr;
    }
  };
  std::unique_ptr<MeshTasks> tasks;
#endif
  struct Layer {
    /* Never carry Blender datablocks, frame users or borrowed views across
     * instances. An address by itself is never enough to accept a layer. */
    uintptr_t image_key = 0;
    uintptr_t source_key = 0;
    int frame = 0, view = 0, tile = 0, eye = 0, pass_index = 0, layer = 0;
    int width = 0, height = 0, format = 0;
    int alpha = 0;
    std::string colorspace;
    bool animated = false;
    uint uid = 0;
    int64_t changeset = -1;
    gpu::Texture *source = nullptr;
    int component = -1;
    bool dirty = false;
    bool placeholder = false;
  };
  struct Slot {
    const blender::Material *material;
    const Mesh *mesh;
    bool point_shell = false;
  };
  static constexpr int max_layers = 88; /* 58.67 MiB with mips, < 128 MiB even during resize. */
  static constexpr int resolution = 256;
  Vector<Slot> slots;
  /* Host-only, retained only for the explicit hit-contribution diagnostic. */
  Vector<uint32_t> missing;
  Vector<Layer> layers;
  Vector<Layer> previous;
  Vector<Layer> opacity_layers;
  Vector<Layer> previous_opacity;
  bool restored_atlas = false;
  Texture opacity_atlas = {"HWRT.ShadowOpacity"};
  int opacity_capacity = 0;
  bool separate_opacity = false;
  int opacity_overflow = 0;
  bool opacity_valid = false;

  Vector<float4> previous_params;
  /* x = alpha multiplier, y = atlas layer, z = facing for shadows.
   * w flags: 1 unsupported, 2 ignore alpha on shadows, 4 cull reverse
   * surface hits. The next two vectors describe the UV transform. */
  bool ray_alpha = false;
  Vector<uint2, 8> ray_links;
  draw::StorageArrayBuffer<float4, 1> coverage_buf = {"HWRT.Coverage"};
  Vector<float4> previous_coverage;
  bool shading = false;
  /* First twelve vectors retain the legacy image transforms. The detail
   * block is per material slot, never duplicated per triangle. */
  static constexpr int hit_stride = 19;
  bool procedural = false;
  int coverage_mode = 0;
  bool coverage_complete = false;
  bool partial_shadows = false;
  /* The instance/slot directory can be valid even if an unrelated shader
   * cannot be represented in the shadow opacity atlas. */
  bool sss_directory_ready = false;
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
    for (Layer &l : opacity_layers) {
      if (l.source) {
        GPU_texture_free(l.source);
        l.source = nullptr;
      }
    }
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

  int acquire(blender::Image *image, ImageUser user, int frame, int component)
  {
    if (!image || !ELEM(image->source, IMA_SRC_FILE, IMA_SRC_GENERATED, IMA_SRC_SEQUENCE,
                        IMA_SRC_MOVIE) || image->type == IMA_TYPE_MULTILAYER)
    {
      return -1;
    }
    if (ELEM(image->source, IMA_SRC_SEQUENCE, IMA_SRC_MOVIE)) {
      BKE_image_user_frame_calc(image, &user, frame);
    }
    auto &pool = component >= 0 ? opacity_layers : layers;
    const auto &prev = component >= 0 ? previous_opacity : previous;
    for (int i : pool.index_range()) {
      const Layer &l = pool[i];
      if (l.component == component && l.image_key == uintptr_t(image) &&
          l.frame == user.framenr && l.view == user.view && l.tile == user.tile &&
          l.eye == user.multiview_eye && l.pass_index == user.pass && l.layer == user.layer)
      {
        return i;
      }
    }
    const int limit = component < 0 ? max_layers :
        std::min(GPU_max_texture_layers(), hwrt::Options::integer("BLENDER_HWRT_ALPHA_LAYERS", 512, 1, 512));
    if (pool.size() >= limit) {
      opacity_overflow += int(component >= 0);
      overflow++;
      return -1;
    }
    const int i = int(pool.size());
    Layer l;
    l.image_key = uintptr_t(image);
    l.frame = user.framenr;
    l.view = user.view;
    l.tile = user.tile;
    l.eye = user.multiview_eye;
    l.pass_index = user.pass;
    l.layer = user.layer;
    l.alpha = int(image->alpha_mode);
    l.colorspace = image->colorspace_settings.name;
    l.animated = ELEM(image->source, IMA_SRC_SEQUENCE, IMA_SRC_MOVIE);
    l.component = component;
    l.uid = image->id.session_uid;
    l.source = BKE_image_acquire_gpu_texture(image, &user);
    if (!l.source) {
      return -1;
    }
    void *lock = nullptr;
    l.source_key = uintptr_t(l.source);
    l.width = GPU_texture_width(l.source);
    l.height = GPU_texture_height(l.source);
    l.format = int(GPU_texture_format(l.source));
    ImBuf *ibuf = BKE_image_acquire_ibuf(image, &user, &lock);
    const Layer *old = i < prev.size() ? &prev[i] : nullptr;
    if (!ibuf) {
      BKE_image_release_ibuf(image, ibuf, lock);
      /* For a missing still image BKE hands rasterization a real 1x1 error
       * texture. Pack that exact GPU source into the opacity atlas as well.
       * This preserves Clip/wrap, channel selection and the material transform.
       * Other failures must keep the unknown-slot fallback and VSM pages. */
      if (component >= 0 && image->source == IMA_SRC_FILE &&
          GPU_texture_width(l.source) == 1 && GPU_texture_height(l.source) == 1 &&
          hwrt::Options::flag("BLENDER_HWRT_GPU_OPACITY_FALLBACK", true))
      {
        l.placeholder = true;
        l.dirty = !old || !old->placeholder || old->component != component ||
                  old->uid != l.uid || old->image_key != l.image_key ||
                  old->source_key != l.source_key;
        pool.append(l);
        if (hwrt::options().stats && l.dirty) {
          std::fprintf(stderr, "EEVEE_RT_OPACITY gpu_placeholder=%s component=%d\n",
                       image->id.name + 2, component);
        }
        return i;
      }
      GPU_texture_free(l.source);
      return -1;
    }
    l.changeset = IMB_partial_update_changeset_id_current();
    l.dirty = !old || old->placeholder || old->component != component || old->uid != l.uid ||
              old->image_key != l.image_key || old->source_key != l.source_key ||
              old->width != l.width || old->height != l.height || old->format != l.format ||
              old->alpha != l.alpha || old->colorspace != l.colorspace ||
              old->frame != l.frame || old->view != l.view || old->tile != l.tile ||
              old->eye != l.eye || old->pass_index != l.pass_index || old->layer != l.layer ||
              (restored_atlas && (l.animated || old->animated || !l.uid)) ||
              IMB_partial_update_collect(ibuf, old->changeset).kind !=
                  imbuf::partial_update::Changes::Kind::None;
    BKE_image_release_ibuf(image, ibuf, lock);
    pool.append(l);
    return i;
  }

  static const bNodeSocket *source(const bNodeSocket *input)
  {
    return input && !input->logically_linked_sockets().is_empty() ?
               input->logically_linked_sockets().first() : nullptr;
  }

  /* Follow interface identifiers, never node names or display order. A path
   * owns its group stack by value so two instances of a shared group can have
   * different Alpha defaults. The node walk is bounded, even in invalid graphs. */
  struct GroupPath {
    std::array<const bNode *, 8> instances{};
    int level = 0;

    const bNodeSocket *resolve(const bNodeSocket *socket)
    {
      for (int i = 0; socket && i < 24; i++) {
        if (socket->is_input()) {
          const bNodeSocket *linked = TextureCache::source(socket);
          if (!linked) {
            return socket;
          }
          socket = linked;
        }
        const bNode &node = socket->owner_node();
        if (node.type_legacy == NODE_GROUP) {
          if (!node.id || level >= int(instances.size())) {
            return nullptr;
          }
          const auto *tree = reinterpret_cast<const bNodeTree *>(node.id);
          tree->ensure_topology_cache();
          const bNode *output = tree->group_output_node();
          if (!output) {
            return nullptr;
          }
          instances[level++] = &node;
          socket = output->input_by_identifier(socket->identifier_ustr());
        }
        else if (node.type_legacy == NODE_GROUP_INPUT) {
          if (level == 0) {
            return nullptr;
          }
          socket = instances[--level]->input_by_identifier(socket->identifier_ustr());
        }
        else {
          return socket;
        }
      }
      return nullptr;
    }
  };

  /* Only reduce direct-light extinction for explicitly smooth, constant
   * dielectrics. A mapped Alpha uses the spare lanes for UV transforms.
   * Respect transparent-shadow opt-out and leave arbitrary graphs alone. */
  static float clear_transmission(const bNodeSocket *surface)
  {
    GroupPath path;
    const bNodeSocket *s = path.resolve(surface);
    if (!s || s->is_input()) {
      return 0.0f;
    }
    const bNode &n = s->owner_node();
    const bool principled = n.type_legacy == SH_NODE_BSDF_PRINCIPLED;
    if (!principled && n.type_legacy != SH_NODE_BSDF_GLASS) {
      return 0.0f;
    }
    auto constant = [&](const char *name) -> const bNodeSocket * {
      GroupPath branch = path;
      const bNodeSocket *input = branch.resolve(n.input_by_identifier(UString(name)));
      return input && input->is_input() && input->default_value ? input : nullptr;
    };
    auto scalar = [&](const char *name, float fallback) {
      const bNodeSocket *v = constant(name);
      return v && v->type == SOCK_FLOAT ?
                 static_cast<const bNodeSocketValueFloat *>(v->default_value)->value :
                 fallback;
    };
    const float rough = scalar("Roughness", 1.0f);
    const float ior = scalar("IOR", 0.0f);
    const float weight = principled ? scalar("Transmission Weight", 0.0f) : 1.0f;
    if (!(rough >= 0.0f && rough < 0.15f && ior >= 1.0f && weight > 0.0f) ||
        (principled && scalar("Metallic", 1.0f) > 0.0f))
    {
      return 0.0f;
    }
    const bNodeSocket *color = constant(principled ? "Base Color" : "Color");
    if (!color || color->type != SOCK_RGBA) {
      return 0.0f;
    }
    const auto *rgb = static_cast<const bNodeSocketValueRGBA *>(color->default_value);
    const float tint = math::dot(float3(rgb->value), float3(0.2126f, 0.7152f, 0.0722f));
    const float f0 = math::square((ior - 1.0f) / (ior + 1.0f));
    const float through = weight * tint * (1.0f - f0) * (1.0f - rough / 0.15f);
    return std::isfinite(through) ? std::clamp(through, 0.0f, 1.0f) : 0.0f;
  }

  struct Opacity {
    GroupPath path;
    const bNodeSocket *map = nullptr;
    float scale = 1.0f;
    float bias = 0.0f;
    bool supported = false;

    bool opaque() const
    {
      return supported && !map && scale >= 1.0f;
    }

    /* Two-stop linear monochrome ramps from black to white (or the reverse)
     * are exactly a saturated affine transform. Apply it AFTER texture lookup.
     * Multi-stop, HSV, nonlinear or non-monochrome cases retain native VSM. */
    bool ramp(const bNodeSocket &output)
    {
      const bNode &node = output.owner_node();
      const auto *curve = static_cast<const ColorBand *>(node.storage);
      if (!curve || output.index() != 0 || curve->tot != 2 ||
          curve->color_mode != COLBAND_BLEND_RGB || curve->ipotype != COLBAND_INTERP_LINEAR)
      {
        return false;
      }
      const CBData &lo = curve->data[0];
      const CBData &hi = curve->data[1];
      if (lo.r != lo.g || lo.r != lo.b || hi.r != hi.g || hi.r != hi.b ||
          !((lo.r == 0.0f && hi.r == 1.0f) || (lo.r == 1.0f && hi.r == 0.0f)) ||
          !(hi.pos - lo.pos > 1.0e-6f) || !std::isfinite(hi.pos - lo.pos))
      {
        return false;
      }
      const float slope = (hi.r - lo.r) / (hi.pos - lo.pos);
      bias += scale * (lo.r - slope * lo.pos);
      scale *= slope;
      return true;
    }

    bool evaluate(const bNodeSocket *surface, int &budget)
    {
      if (--budget < 0) {
        return false;
      }
      surface = path.resolve(surface);
      if (!surface || surface->is_input() || surface->type != SOCK_SHADER) {
        return false;
      }
      const bNode &node = surface->owner_node();
      switch (node.type_legacy) {
        case SH_NODE_BSDF_DIFFUSE:
        case SH_NODE_BSDF_GLOSSY:
        case SH_NODE_BSDF_GLASS:
        case SH_NODE_BSDF_REFRACTION:
        case SH_NODE_SUBSURFACE_SCATTERING:
        case SH_NODE_EMISSION:
          return true;
        case SH_NODE_BSDF_TRANSPARENT: {
          const bNodeSocket *color = path.resolve(node.input_by_identifier(UString("Color")));
          if (!color || !color->is_input() || color->type != SOCK_RGBA || !color->default_value) {
            return false;
          }
          const auto &v = *static_cast<const bNodeSocketValueRGBA *>(color->default_value);
          scale = 0.0f;
          return v.value[0] == 1.0f && v.value[1] == 1.0f && v.value[2] == 1.0f;
        }
        case SH_NODE_MIX_SHADER:
        case SH_NODE_ADD_SHADER: {
          /* A mix of two opaque lobes stays opaque for any mix factor.
           * Never assume this when either lobe can transmit alpha. */
          int branches = 0;
          for (const bNodeSocket *input : node.input_sockets()) {
            if (input->type == SOCK_SHADER) {
              Opacity child;
              child.path = path;
              child.supported = child.evaluate(input, budget);
              if (!child.opaque()) {
                return false;
              }
              ++branches;
            }
          }
          return branches == 2;
        }
        case SH_NODE_EEVEE_SPECULAR:
          scale = -1.0f;
          bias = 1.0f;
          break;
        case SH_NODE_BSDF_PRINCIPLED:
          break;
        default:
          return false;
      }
      const auto input = node.type_legacy == SH_NODE_EEVEE_SPECULAR ? UString("Transparency") :
                                                                       UString("Alpha");
      const bNodeSocket *value = path.resolve(node.input_by_identifier(input));
      if (value && value->is_output() && value->owner_node().type_legacy == SH_NODE_VALTORGB) {
        if (!ramp(*value)) {
          return false;
        }
        value = path.resolve(value->owner_node().input_sockets()[0]);
      }
      if (!value) {
        return false;
      }
      if (value->is_input() || value->owner_node().type_legacy == SH_NODE_VALUE) {
        if (!value->default_value || value->type != SOCK_FLOAT) {
          return false;
        }
        scale = scale * static_cast<const bNodeSocketValueFloat *>(value->default_value)->value + bias;
        bias = 0.0f;
        return std::isfinite(scale);
      }
      map = value;
      return true;
    }
  };

  /* Compile only recognized subgraphs. No fallback to display names,
   * active nodes, a guessed UV set, or a scene-specific material list. */
  static float scalar(const bNode &node, const char *name, float fallback)
  {
    const bNodeSocket *s = node.input_by_identifier(UString(name));
    if (!s || s->type != SOCK_FLOAT || !s->default_value || source(s)) {
      return fallback;
    }
    const float v = static_cast<const bNodeSocketValueFloat *>(s->default_value)->value;
    return std::isfinite(v) ? v : fallback;
  }

  static bool object_noise(const bNodeSocket *out, float4 &spectrum)
  {
    if (!out || out->index() != 0) {
      return false;
    }
    const bNode &n = out->owner_node();
    if (n.type_legacy != SH_NODE_TEX_NOISE || !n.storage) {
      return false;
    }
    const auto &noise = *static_cast<const NodeTexNoise *>(n.storage);
    const bNodeSocket *coord = source(n.input_by_identifier(UString("Vector")));
    if (!coord || coord->owner_node().type_legacy != SH_NODE_TEX_COORD ||
        coord->owner_node().id || !STREQ(coord->identifier, "Object") ||
        noise.dimensions != 3 || noise.type != SHD_NOISE_FBM || !noise.normalize ||
        scalar(n, "Distortion", -1.0f) != 0.0f)
    {
      return false;
    }
    const float4 f(scalar(n, "Scale", 0.0f), scalar(n, "Detail", -1.0f),
                   scalar(n, "Roughness", -1.0f), scalar(n, "Lacunarity", 0.0f));
    if (f.x <= 0.0f || f.y < 0.0f || f.y > 15.0f || f.z < 0.0f || f.z > 1.0f ||
        f.w < 1.0f || f.w > 8.0f)
    {
      return false;
    }
    spectrum = f;
    return true;
  }

  static bool noise_color(const bNodeSocket *out, float4 *params)
  {
    if (!out || out->index() != 0) {
      return false;
    }
    const bNode &ramp = out->owner_node();
    if (ramp.type_legacy != SH_NODE_VALTORGB || !ramp.storage) {
      return false;
    }
    const ColorBand &r = *static_cast<const ColorBand *>(ramp.storage);
    if (r.tot != 2 || r.color_mode != COLBAND_BLEND_RGB || r.ipotype != COLBAND_INTERP_LINEAR ||
        r.data[1].pos <= r.data[0].pos || !object_noise(source(ramp.input_sockets()[0]), params[15]))
    {
      return false;
    }
    for (int k = 0; k < 2; k++) {
      const CBData &e = r.data[k];
      params[17 + k] = float4(e.r, e.g, e.b, e.pos);
    }
    params[16].y = 1.0f;
    return true;
  }

  /* Texture color/height, or an additive mixture with object-space fBM.
   * A constant offset in a Multiply Add cancels in a height derivative. */
  static bool height_term(const bNodeSocket *out,
                          const bNodeSocket *&image,
                          float4 &spectrum,
                          float &weight)
  {
    if (!out) {
      return false;
    }
    const bNode &n = out->owner_node();
    if (n.type_legacy == SH_NODE_MATH && n.custom2 == 0 &&
        ELEM(n.custom1, NODE_MATH_MULTIPLY_ADD, NODE_MATH_MULTIPLY))
    {
      const bNodeSocket *s = n.input_sockets()[1];
      if (source(s) || !s->default_value ||
          (n.custom1 == NODE_MATH_MULTIPLY_ADD && source(n.input_sockets()[2])))
      {
        return false;
      }
      weight = static_cast<const bNodeSocketValueFloat *>(s->default_value)->value;
      return std::isfinite(weight) && spectrum.x == 0.0f &&
             object_noise(source(n.input_sockets()[0]), spectrum);
    }
    if (n.type_legacy == SH_NODE_TEX_NOISE) {
      return spectrum.x == 0.0f && object_noise(out, spectrum);
    }
    if (image) {
      return false;
    }
    image = n.type_legacy == SH_NODE_RGBTOBW ? source(n.input_sockets()[0]) : out;
    return image && ELEM(image->owner_node().type_legacy, SH_NODE_TEX_IMAGE, SH_NODE_SEPARATE_COLOR);
  }

  bool detail(const bNodeSocket *out, const char *uv_name, int frame, float4 *params)
  {
    if (!out) {
      return false;
    }
    const bNode *node = &out->owner_node();
    const bNodeSocket *image = nullptr;
    float4 spectrum(0.0f);
    float weight = 1.0f;
    float amount = 0.0f;
    int kind = 0;
    if (node->type_legacy == SH_NODE_BUMP) {
      const bNodeSocket *inner = source(node->input_by_identifier(UString("Normal")));
      if (inner && inner->owner_node().type_legacy == SH_NODE_NORMAL_MAP) {
        /* Nested tangent detail wins over a view-dependent relief graph. */
        node = &inner->owner_node();
      }
      else if (inner) {
        return false;
      }
    }
    if (node->type_legacy == SH_NODE_NORMAL_MAP && node->storage) {
      const auto &map = *static_cast<const NodeShaderNormalMap *>(node->storage);
      if (map.space != SHD_SPACE_TANGENT || (map.uv_map[0] && !STREQ(map.uv_map, uv_name))) {
        return false;
      }
      amount = scalar(*node, "Strength", 0.0f);
      image = source(node->input_by_identifier(UString("Color")));
      if (!image || amount <= 0.0f || image->owner_node().type_legacy != SH_NODE_TEX_IMAGE ||
          image->index() != 0)
      {
        return false;
      }
      kind = map.convention == SHD_NORMAL_MAP_CONVENTION_DIRECTX ? 2 : 1;
    }
    else if (node->type_legacy == SH_NODE_BUMP) {
      const bNodeSocket *h = source(node->input_by_identifier(UString("Height")));
      amount = std::clamp(scalar(*node, "Strength", 0.0f), 0.0f, 1.0f) *
               scalar(*node, "Distance", 0.0f) * (node->custom1 ? -1.0f : 1.0f);
      if (!h || !std::isfinite(amount) || amount == 0.0f) {
        return false;
      }
      const bNode &sum = h->owner_node();
      if (sum.type_legacy == SH_NODE_MATH && sum.custom1 == NODE_MATH_ADD && sum.custom2 == 0) {
        if (!height_term(source(sum.input_sockets()[0]), image, spectrum, weight) ||
            !height_term(source(sum.input_sockets()[1]), image, spectrum, weight))
        {
          return false;
        }
      }
      else if (!height_term(h, image, spectrum, weight)) {
        return false;
      }
      if (spectrum.x > 0.0f && params[16].y != 0.0f && spectrum != params[15]) {
        return false;
      }
      kind = 3;
    }
    else {
      return false;
    }
    float layer = -1.0f;
    if (image) {
      float4 mapping[12] = {};
      mapping[2] = float4(1.0f);
      if (!uv_name[0] || !channel(image, uv_name, frame, 0, mapping)) {
        return false;
      }
      layer = mapping[3].x;
      params[13] = mapping[4];
      params[14] = mapping[5];
    }
    params[12] = float4(float(kind), layer, amount, 0.0f);
    if (spectrum.x > 0.0f) {
      params[15] = spectrum;
      params[16].x = amount * weight;
      procedural = true;
    }
    return true;
  }

  bool channel(const bNodeSocket *out,
               const char *uv_name,
               int frame,
               int c,
               float4 *params,
               bool opacity = false,
               GroupPath *context = nullptr)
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
      if (context && coord) {
        coord = context->resolve(coord);
        if (!coord || coord->is_input()) {
          return false;
        }
      }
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
        if (context && coord) {
          coord = context->resolve(coord);
          if (!coord || coord->is_input()) {
            return false;
          }
        }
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
      const bool single = opacity && separate_opacity;
      int layer = acquire(reinterpret_cast<blender::Image *>(node.id), tex.iuser, frame,
                          single ? component : -1);
      if (layer < 0) {
        unavailable += int(overflow == prev_overflow);
        return false;
      }
      u.w = float(tex.extension + 4 * (single ? 1 : component) + (tex.interpolation == SHD_INTERP_CLOSEST ? 32 : 0));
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

/* Scope the resident inputs to one Vulkan RenderEngine animation context.
 * No TLAS, source image, node, transform, instance, visibility or history crosses
 * the frame boundary. A key locates a candidate, it is never evidence that
 * geometry is unchanged. All evaluated input bytes are checked below. */
struct RTSceneModule::FilmGeometry {
  Map<MeshKey, std::unique_ptr<MeshBLASCache>> meshes;
  Vector<MeshKey> order;
  DDGITriNormalBuf normals{"EEVEE_RT.Film.Normals"};
  draw::StorageArrayBuffer<uint4, 1> uv{"EEVEE_RT.Film.HitUV"};
  Texture hit{"EEVEE_RT.Film.HitAtlas"};
  Texture opacity{"EEVEE_RT.Film.Opacity"};
  Vector<TextureCache::Layer> packed, packed_opacity;
  int capacity = 0, opacity_capacity = 0;
  uint64_t version = 1;
  bool has_uv = false;
};

struct RTSceneModule::FilmTransfer {
  std::shared_ptr<FilmGeometry> storage;
  int64_t cap = 0;
  bool restored = false;
};

void RTSceneModule::film_begin(std::shared_ptr<FilmGeometry> &storage)
{
  if (!storage) {
    storage = std::make_shared<FilmGeometry>();
  }
  film_transfer_ = std::make_unique<FilmTransfer>();
  film_transfer_->storage = storage;
  film_transfer_->cap = int64_t(hwrt::Options::integer(
      "BLENDER_HWRT_FILM_INPUT_MIB", 192, 1, 512)) << 20;
}

void RTSceneModule::film_restore_geometry()
{
  if (!film_transfer_ || film_transfer_->restored || !blas_cache_.is_empty()) {
    return;
  }
  film_transfer_->restored = true;
  FilmGeometry &s = *film_transfer_->storage;
  if (s.meshes.is_empty()) {
    return;
  }
  blas_cache_ = std::move(s.meshes);
  next_blas_version_ = s.version;
  DDGITriNormalBuf::swap(tri_normal_buf_, s.normals);
  if (textures_ && textures_->enabled) {
    auto &t = *textures_;
    if (s.hit.is_valid() && !t.atlas.is_valid() && s.capacity > 0) {
      Texture::swap(t.atlas, s.hit);
      t.previous = std::move(s.packed);
      t.capacity = s.capacity;
      t.restored_atlas = true;
    }
    if (s.opacity.is_valid() && !t.opacity_atlas.is_valid() && s.opacity_capacity > 0 &&
        t.separate_opacity)
    {
      Texture::swap(t.opacity_atlas, s.opacity);
      t.previous_opacity = std::move(s.packed_opacity);
      t.opacity_capacity = s.opacity_capacity;
      t.restored_atlas = true;
    }
  }
  s.hit.free();
  s.opacity.free();
  s.packed.clear();
  s.packed_opacity.clear();
  s.capacity = s.opacity_capacity = 0;
  if (s.has_uv && textures_ && textures_->enabled) {
    decltype(s.uv)::swap(textures_->uv_buf, s.uv);
    textures_->has_uv = true;
  }
  s.has_uv = false;
  /* For transient evaluated mesh handles, try the same instance position.
   * A mismatch will always go through the byte comparison or rebuild. */
  if (pending_instances_.size() == s.order.size()) {
    for (const int64_t i : pending_instances_.index_range()) {
      const MeshKey &key = pending_instances_[i].key;
      const MeshKey &old = s.order[i];
      if (key == old || pending_meshes_.contains(old) || blas_cache_.contains(key) ||
          !blas_cache_.contains(old) || !old.volume_slots.empty() || !key.volume_slots.empty())
      {
        continue;
      }
      auto candidate = blas_cache_.pop(old);
      blas_cache_.add_new(key, std::move(candidate));
    }
  }
  s.order.clear();
}

void RTSceneModule::film_publish()
{
  if (!film_transfer_ || !film_transfer_->restored || !is_valid() ||
      blas_cache_.is_empty() || tri_normal_buf_.is_empty())
  {
    return;
  }
  FilmGeometry &s = *film_transfer_->storage;
  s.order.clear();
  for (const InstanceRecord &rec : pending_instances_) {
    s.order.append(rec.key);
  }
  if (hwrt::film_options().trace) {
    std::fprintf(stderr,
                 "FilmResident frame=%d verified=%d total=%lld host=%lld triangles=%lld uv=%d\n",
                 inst_.scene->r.cfra, int(verified_meshes_), (long long)blas_cache_.size(),
                 (long long)(film_transfer_->cap - comparison_bytes_left_),
                 (long long)tri_normal_buf_.size(), int(textures_ && textures_->has_uv));
  }
  s.meshes = std::move(blas_cache_);
  s.version = next_blas_version_;
  DDGITriNormalBuf::swap(tri_normal_buf_, s.normals);
  s.has_uv = textures_ && textures_->enabled && textures_->has_uv;
  /* Only transfer validated, complete atlas allocations. The engine has
   * checked same device, successful completion and remaining VRAM. All
   * source textures have been released by prepare_textures(). */
  if (textures_ && textures_->enabled && textures_->ready &&
      hwrt::Options::flag("BLENDER_HWRT_FILM_ATLAS", true))
  {
    auto &t = *textures_;
    if (t.atlas.is_valid() && !t.previous.is_empty()) {
      Texture::swap(s.hit, t.atlas);
      s.packed = std::move(t.previous);
      s.capacity = t.capacity;
    }
    if (t.opacity_valid && t.opacity_atlas.is_valid() && !t.previous_opacity.is_empty()) {
      Texture::swap(s.opacity, t.opacity_atlas);
      s.packed_opacity = std::move(t.previous_opacity);
      s.opacity_capacity = t.opacity_capacity;
    }
  }
  if (s.has_uv) {
    decltype(s.uv)::swap(textures_->uv_buf, s.uv);
  }
}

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

static uint4 pack_hit_uv(
    float2 a, float2 b, float2 c, float3 p, float3 q, float3 r, bool opacity, bool detail_frame);
#ifdef WITH_TBB
void RTSceneModule::TextureCache::MeshTasks::add(const Mesh &input)
{
  const int64_t size = input.corner_tris().size();
  if (size > 800000 || input.corners_num > 2400000 || input.verts_num > 1600000)
    return;
  const int count = int(size);
  if (count < 512 || count + triangles > 800000 || pending.contains(&input))
    return;
  auto entry = std::make_unique<Prepared>();
  Prepared *out = entry.get();
  const Mesh *mesh = &input;
  pending.add_new(mesh, std::move(entry));
  triangles += count;
  group.run([mesh, out, count]() {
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

    const Span<float3> positions = mesh->vert_positions();
    const Span<int> materials = material_indices.is_span() ? material_indices.get_internal_span() :
                                                             Span<int>();
    const auto uv_name = mesh->default_uv_map_name();
    const VArray<float2> uv = uv_name.is_empty() ? VArray<float2>() :
                                                   *mesh->attributes().lookup<float2>(
                                                       uv_name, bke::AttrDomain::Corner);
    const Span<float2> direct = uv && uv.is_span() ? uv.get_internal_span() : Span<float2>();
    auto coord = [&](int i) { return direct.is_empty() ? uv[i] : direct[i]; };
    out->normals.resize(count);
    out->geometric.resize(count);
    out->uv.resize(count);
    out->indices = MEM_new_array<uint32_t>(size_t(count) * 3, __func__);
    std::atomic<bool> complete{true};
    threading::parallel_for(IndexRange(count), 2048, [&](IndexRange range) {
      bool valid = true;
      for (int i : range) {
        const int orig_t = i;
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

        const int3 tri = corner_tris[i];
        const int3 ids(corner_verts[tri.x], corner_verts[tri.y], corner_verts[tri.z]);
        for (int k = 0; k < 3; k++)
          out->indices[i * 3 + k] = uint32_t(ids[k]);
        const float3 &p0 = positions[ids.x], &p1 = positions[ids.y], &p2 = positions[ids.z];
        const uint geometric = pack_triangle_normal(math::cross(p1 - p0, p2 - p0), 8);
        out->geometric[i] = geometric;
        const int slot = materials.is_empty() ? material_indices[face] : materials[face];
        const uint material = uint(std::clamp(slot, 0, MAXMAT));
        const uint4 packed(packed_normals[normal_indices.x],
                           packed_normals[normal_indices.y],
                           packed_normals[normal_indices.z],
                           (geometric << 16u) | material);

        out->normals[i] = packed;
        const uint4 value =
            uv ? pack_hit_uv(coord(tri.x), coord(tri.y), coord(tri.z), p0, p1, p2, false, false) :
                 uint4(0, 0, 0, 0xffffffffu);
        out->uv[i] = value;
        valid &= value.w != 0xffffffffu;
      }
      if (!valid)
        complete.store(false, std::memory_order_relaxed);
    });
    out->complete = complete.load(std::memory_order_relaxed);
  });
}
#endif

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
  float exit_ior = 0.0f;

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
        const bool dielectric = inst_.is_hwrt_engine &&
                                ELEM(source.type_legacy, SH_NODE_BSDF_GLASS, SH_NODE_BSDF_REFRACTION);
        if (dielectric || ELEM(source.type_legacy,
                               SH_NODE_BSDF_PRINCIPLED,
                               SH_NODE_BSDF_DIFFUSE,
                               SH_NODE_EMISSION))
        {
          shader = &source;
          /* An arbitrary node used for shading fallback must not turn a solid
           * occluder into an exit. Restrict this to the actual surface link. */
          if (inst_.is_hwrt_engine && TextureCache::clear_transmission(surface) > 0.0f) {
            exit_ior = 1.0f;
          }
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
      case SH_NODE_BSDF_GLASS:
      case SH_NODE_BSDF_REFRACTION:
        base_color = color_input("Color", base_color);
        roughness = float_input("Roughness", roughness);
        ior = float_input("IOR", ior);
        transmission = 1.0f;
        specular_level = shader->type_legacy == SH_NODE_BSDF_GLASS ? 0.5f : 0.0f;
        metallic = 0.0f;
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
          float4(emission * (std::max(emission_strength, 0.0f) * env_emission_scale),
                 (exit_ior > 0.0f && transmission >= 0.99f && ior <= 4.0f) ? ior : 0.0f)};
}

/* The dependency graph can allocate a new evaluated Mesh at every frame even when
 * a shape key has not moved. For these meshes compare the complete BLAS and hit-table
 * inputs. The sampled position fingerprint alone cannot prove equivalent geometry.
 * Each record is length-delimited. A missing/oversized record always rebuilds. */
static std::string evaluated_blas_inputs(const Mesh &mesh, int64_t &remaining)
{
  const int64_t triangles = mesh.corner_tris().size();
  const int64_t upper = 256 + int64_t(mesh.verts_num) * 24 +
                        int64_t(mesh.corners_num) * 24 + triangles * 24 +
                        int64_t(mesh.faces_num) * 16;
  if (upper > remaining || upper > (4LL << 20)) {
    return {};
  }
  std::string bytes;
  bytes.reserve(size_t(upper));
  auto append = [&](const auto &value) {
    bytes.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  auto span = [&](const auto values) {
    append(int64_t(values.size()));
    if (!values.is_empty()) {
      bytes.append(reinterpret_cast<const char *>(values.data()),
                   size_t(values.size()) * sizeof(*values.data()));
    }
  };
  span(mesh.vert_positions());
  span(mesh.corner_verts());
  span(mesh.corner_tris());
  span(mesh.corner_tri_faces());
  const bke::MeshNormalDomain domain = mesh.normals_domain();
  append(domain);
  switch (domain) {
    case bke::MeshNormalDomain::Face:
      span(mesh.face_normals());
      break;
    case bke::MeshNormalDomain::Point:
      span(mesh.vert_normals());
      break;
    case bke::MeshNormalDomain::Corner:
      span(mesh.corner_normals());
      break;
    default:
      return {};
  }
  const VArray<int> slots = *mesh.attributes().lookup_or_default<int>(
      "material_index", bke::AttrDomain::Face, 0);
  append(int64_t(slots.size()));
  for (const int face : slots.index_range()) {
    append(int(slots[face]));
  }
  const auto name = mesh.default_uv_map_name();
  append(int64_t(name.size()));
  if (!name.is_empty()) {
    bytes.append(name.data(), size_t(name.size()));
    const VArray<float2> uv = *mesh.attributes().lookup<float2>(name, bke::AttrDomain::Corner);
    if (!uv) {
      return {};
    }
    append(int64_t(uv.size()));
    for (const int corner : uv.index_range()) {
      append(float2(uv[corner]));
    }
  }
  if (int64_t(bytes.capacity()) > remaining) {
    return {};
  }
  remaining -= int64_t(bytes.capacity());
  return bytes;
}

/* Compare the complete source streams. Fast path reads them in place and
 * allocates nothing, including for corner UVs. An oversized, invalid or
 * unsupported stream is an explicit miss, never a sampled-hash hit. */
static bool film_match_geometry(const Mesh &mesh,
                                const std::string *previous,
                                int64_t &remaining,
                                std::string &out,
                                bool compare_only = false)
{
  using namespace blender;
  const int64_t upper = 512 + int64_t(mesh.verts_num) * 24 + int64_t(mesh.corners_num) * 24 +
                        int64_t(mesh.corner_tris().size()) * 16 + int64_t(mesh.faces_num) * 16;
  if (upper > remaining) {
    return false;
  }
  const auto domain = mesh.normals_domain();
  Span<float3> normals;
  switch (domain) {
    case bke::MeshNormalDomain::Point:
      normals = mesh.vert_normals();
      break;
    case bke::MeshNormalDomain::Corner:
      normals = mesh.corner_normals();
      break;
    case bke::MeshNormalDomain::Face:
      normals = mesh.face_normals();
      break;
    default:
      return false;
  }
  const auto slots = *mesh.attributes().lookup_or_default<int>(
      "material_index", bke::AttrDomain::Face, 0);
  const auto name = mesh.default_uv_map_name();
  VArray<float2> texcoords;
  if (!name.is_empty()) {
    texcoords = *mesh.attributes().lookup<float2>(name, bke::AttrDomain::Corner);
    if (!texcoords || !texcoords.is_span()) {
      return false;
    }
  }
  if (!slots.is_span() && !slots.is_single()) {
    return false;
  }
  const int slot = slots.is_single() ? slots.get_internal_single() : 0;
  const int64_t layout[] = {int64_t(domain), int64_t(slots.is_single()), slots.size()};
  struct Block {
    const void *ptr;
    size_t bytes;
  };
  auto block = [](const auto span) {
    return Block{span.data(), size_t(span.size()) * sizeof(*span.data())};
  };
  const Block parts[] = {Block{layout, sizeof(layout)},
                         block(mesh.vert_positions()),
                         block(mesh.corner_verts()),
                         block(mesh.corner_tris()),
                         block(mesh.corner_tri_faces()),
                         block(normals),
                         slots.is_single() ? Block{&slot, sizeof(slot)} :
                                             block(slots.get_internal_span()),
                         Block{name.data(), size_t(name.size())},
                         texcoords ? block(texcoords.get_internal_span()) : Block{nullptr, 0}};
  size_t length = 0;
  for (const Block &b : parts) {
    length += sizeof(size_t) + b.bytes;
  }
  if (length > size_t(remaining)) {
    return false;
  }
  if (previous && previous->size() == length && previous->capacity() <= size_t(remaining)) {
    size_t pos = 0;
    for (const Block &b : parts) {
      if (std::memcmp(previous->data() + pos, &b.bytes, sizeof(b.bytes)) != 0 ||
          (b.bytes && std::memcmp(previous->data() + pos + sizeof(size_t), b.ptr, b.bytes) != 0))
      {
        break;
      }
      pos += sizeof(size_t) + b.bytes;
    }
    if (pos == length) {
      remaining -= int64_t(previous->capacity());
      return true;
    }
  }
  if (compare_only) {
    return false;
  }
  out.reserve(length);
  if (out.capacity() > size_t(remaining)) {
    out = std::string();
    return false;
  }
  for (const Block &b : parts) {
    out.append(reinterpret_cast<const char *>(&b.bytes), sizeof(b.bytes));
    if (b.bytes) {
      out.append(static_cast<const char *>(b.ptr), b.bytes);
    }
  }
  remaining -= int64_t(out.capacity());
  return false;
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
  std::string evaluated;
  /* Only retain a host snapshot on the transient path. Re-evaluate a tracked mesh
   * even if the allocator recycles its address and no recalc bit survives. */
  const bool tracked = entry && !entry->evaluated_input.empty();
  if (film_transfer_) {
    if (key.volume_slots.empty() && info.spheres.is_empty() &&
        film_match_geometry(*mesh, tracked ? &entry->evaluated_input : nullptr,
                            comparison_bytes_left_, evaluated))
    {
      verified_meshes_++;
      return entry.get();
    }
  }
  else if ((tracked || info.recalc_geom) && comparison_bytes_left_ > 0 &&
      key.volume_slots.empty() && info.spheres.is_empty())
  {
    evaluated = evaluated_blas_inputs(*mesh, comparison_bytes_left_);
    if (tracked && !evaluated.empty() && entry->evaluated_input == evaluated) {
      verified_meshes_++;
      return entry.get();
    }
  }
  if (!film_transfer_ && entry && !tracked && !info.recalc_geom && entry->vert_count == vert_count &&
      entry->raw_tri_count == raw_tri_count && entry->pos_hash == pos_hash &&
      entry->spheres.as_span() == info.spheres.as_span())
  {
    return entry.get();
  }

  if (inst_.is_hwrt_engine && hwrt::options().stats &&
      hwrt::Options::flag("BLENDER_HWRT_BLAS_TRACE", false)) {
    std::fprintf(stderr,
                 "EEVEE_RT_BLAS mesh=%s cached=%d recalc=%d vertices=%d triangles=%d "
                 "positions_changed=%d topology_size_changed=%d\n",
                 mesh->id.name + 2, int(bool(entry)), int(info.recalc_geom), vert_count,
                 raw_tri_count, int(entry && entry->pos_hash != pos_hash),
                 int(entry && (entry->vert_count != vert_count ||
                               entry->raw_tri_count != raw_tri_count)));
  }
  auto cache = std::make_unique<MeshBLASCache>();
  cache->vert_count = vert_count;
  cache->raw_tri_count = raw_tri_count;
  cache->pos_hash = pos_hash;
  cache->evaluated_input = std::move(evaluated);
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
  if (!info.spheres.is_empty()) {
    if (info.spheres.size() != tri_count || tri_count > INT_MAX / 2) {
      return nullptr;
    }
    GPU_vertbuf_data_alloc(*cache->vert_buf, tri_count * 2);
    MutableSpan<float3> bounds = cache->vert_buf->data<float3>();
    for (const int i : info.spheres.index_range()) {
      const float4 &p = info.spheres[i];
      const float3 scale(p.w);
      const float3 lo = p.xyz() - scale;
      const float3 hi = p.xyz() + scale;
      if (!(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z) ||
          !std::isfinite(math::reduce_min(lo)) || !std::isfinite(math::reduce_max(hi))) {
        return nullptr;
      }
      bounds[2 * i] = lo;
      bounds[2 * i + 1] = hi;
    }
    GPU_vertbuf_use(cache->vert_buf.get());
    cache->blas.reset(GPU_ray_tracing_blas_alloc("HWRT_Point_BLAS"));
    if (!cache->blas || !cache->blas->add_aabbs(*cache->vert_buf)) {
      /* The caller discards a partial AS and restores complete shadow maps. */
      return nullptr;
    }
    cache->spheres = info.spheres;
    cache->blas->build();
    entry = std::move(cache);
    return entry.get();
  }
  GPU_vertbuf_data_alloc(*cache->vert_buf, vert_count);
  MutableSpan<float3> dst_verts = cache->vert_buf->data<float3>();
  dst_verts.copy_from(positions);
  GPU_vertbuf_use(cache->vert_buf.get());

  const size_t index_count = size_t(tri_count) * 3;
  uint32_t *indices = nullptr;
#ifdef WITH_TBB
  if (textures_ && textures_->tasks && key.volume_slots.empty()) {
    if (auto *data = textures_->tasks->get(mesh, tri_count)) {
      indices = std::exchange(data->indices, nullptr);
      if (indices)
        cache->geometric_normals = std::move(data->geometric);
    }
  }
#endif
  if (!indices) {
    indices = MEM_new_array<uint32_t>(index_count, __func__);
    const bool defer_normals = inst_.is_viewport() && !inst_.is_image_render &&
                               !inst_.is_hwrt_engine && !inst_.is_baking();
    if (!defer_normals) {
      cache->geometric_normals.resize(tri_count);
    }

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

        if (defer_normals) {
          continue;
        }
        const float3 &p0 = positions[i0];
        const float3 &p1 = positions[i1];
        const float3 &p2 = positions[i2];
        cache->geometric_normals[t] = pack_triangle_normal(math::cross(p1 - p0, p2 - p0), 8);
      }
    });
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
  fragment_pending_.clear();
  fragment_missing_ = false;
  if (!consumers_.shadows) {
    null_scene_.reset();
    null_mesh_.reset();
  }
  track_surfaces_ = inst_.is_hwrt_engine &&
                    (inst_.use_rt_reconstruction() ||
                     (consumers.shadows && hwrt::options().filter == hwrt::Options::PerLight) ||
                     (consumers.diffuse && (hwrt::options().gi != hwrt::Options::Classic ||
                     (inst_.scene->hwrt.gi_features & 31) != 0 || inst_.scene->hwrt.cache_mode >= 5 ||
                     (consumers.reflections && inst_.scene->hwrt.cache_mode != 0 &&
                      inst_.scene->hwrt.gi_secondary))));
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
  proxy_triangles_ = 0;
  for (ShadowProxy &entry : shadow_proxies_.values()) {
    entry.active = false;
  }
#ifdef WITH_TBB
  if (textures_)
    textures_->tasks.reset();
#endif
  pending_meshes_.clear();
  pending_lights_.clear();
  if (enabled_ && consumers_.surface_inputs()) {
    const bool surface_images = consumers_.diffuse ||
                                (consumers_.reflections &&
                                 (inst_.settings().ray_tracing_options.flag &
                                  RAYTRACE_EEVEE_HWRT_TEXTURES) != 0);
    const bool ray_alpha = inst_.is_hwrt_engine && (consumers_.reflections || consumers_.diffuse) &&
                           hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                           hwrt::Options::flag("BLENDER_HWRT_RAY_ALPHA", true);
    const bool use_images = surface_images || consumers_.shadows || ray_alpha;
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
      textures_->coverage_buf[0] = float4(0.0f);
      textures_->coverage_buf.push_update();
    }
    textures_->release();
    textures_->layers.clear();
    textures_->opacity_layers.clear();
    textures_->opacity_overflow = 0;
    textures_->ray_alpha = ray_alpha;
    textures_->ray_links.clear();
    textures_->separate_opacity = (consumers_.shadows || ray_alpha) && inst_.is_hwrt_engine &&
                                  hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                                  hwrt::Options::flag("BLENDER_HWRT_ALPHA_R8", true);
    textures_->opacity_valid = false;
    textures_->shading = surface_images;
    textures_->procedural = false;
    textures_->coverage_mode = 0;
    textures_->coverage_complete = false;
    textures_->partial_shadows = false;
    textures_->sss_directory_ready = false;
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
    const int64_t begin = pending_instances_.size();
    sync_mesh_object(ob, ob_ref.object_to_world());
    if (pending_instances_.size() > begin && inst_.is_hwrt_engine &&
        (consumers_.shadows || track_surfaces_ || (textures_ && textures_->ray_alpha))) {
      InstanceRecord &rec = pending_instances_.last();
      const ObjectKey key(ob_ref, 0);
      rec.draw_id = inst_.lights.receiver_draw_id(key);
      if (consumers_.shadows || (textures_ && textures_->ray_alpha)) {
        rec.blocker_set = ob_ref.get_blocker_shadow_set();
      }
      if (track_surfaces_) {
        surface_ids_.append(key);
        if ((inst_.use_rt_reconstruction() || hwrt::options().stage >= 3)) {
          inst_.lights.receiver_material_signature(rec.draw_id, rec.material_signature);
        }
      }
    }
    else if (track_surfaces_ && !inst_.use_rt_reconstruction() && hwrt::options().stage < 3) {
      surface_ids_.append(ObjectKey(ob_ref, 0));
    }
  }
  else if (ob->type == OB_LAMP && inst_.use_scene_lights()) {
    sync_light_object(ob, ObjectKey(ob_ref), ob_ref.object_to_world());
  }
}

void RTSceneModule::sync_mesh_object(const Object *ob,
                                     const float4x4 &object_to_world,
                                     const Mesh *proxy,
                                     int slot)
{
  if (ob == nullptr || (!proxy && ob->type != OB_MESH) || ob->data == nullptr) {
    return;
  }

  /* Draw may defer the last Catmull-Clark modifier. Tracing its control cage
   * instead produces false self-shadowing and invalid diffusion positions. */
  const Mesh *base_mesh = proxy ? proxy : id_cast<const Mesh *>(ob->data);
  const Mesh *mesh = inst_.is_hwrt_engine && !proxy ?
                         BKE_mesh_wrapper_ensure_subdivision(base_mesh) :
                         base_mesh;
  if (mesh->vert_positions().is_empty() || mesh->corner_tris().is_empty()) {
    return;
  }

  const float det = math::determinant(float3x3(object_to_world));
  if (!std::isfinite(det) || det == 0.0f) {
    return;
  }

  const int material_count = proxy ? 1 : std::max(BKE_object_material_count_eval(*ob, mesh->id), 1);
  Vector<const blender::Material *, 8> slot_materials;
  Vector<bool, 8> slot_is_volume;
  slot_materials.reserve(material_count);
  slot_is_volume.reserve(material_count);

  bool any_surface_slot = false;
  bool any_volume_slot = false;
  for (int i : IndexRange(material_count)) {
    const blender::Material *material = proxy ?
        BKE_object_material_get_eval(*ob, *static_cast<const ID *>(ob->data), short(slot)) :
        BKE_object_material_get_eval(*ob, mesh->id, short(i + 1));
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

  const bool recalc_geom = !proxy && ((ob->id.recalc & ID_RECALC_GEOMETRY) != 0 ||
                            (base_mesh->id.recalc & ID_RECALC_GEOMETRY) != 0);
  MeshKey key{mesh, mesh->id.session_uid, {}};
  if (any_volume_slot) {
    key.volume_slots.assign(slot_is_volume.begin(), slot_is_volume.end());
  }
  pending_meshes_.lookup_or_add_default(key).recalc_geom |= recalc_geom;
#ifdef WITH_TBB
  if (!proxy && !any_volume_slot && textures_ && textures_->enabled && inst_.is_viewport() &&
      inst_.is_playback && !inst_.is_image_render && !inst_.is_hwrt_engine && !inst_.is_baking() &&
      GPU_backend_get_type() == GPU_BACKEND_VULKAN && !BLI_getenv("EEVEE_SERIAL_VIEW_RT") &&
      (recalc_geom || !blas_cache_.contains(key)))
  {
    if (!textures_->tasks)
      textures_->tasks = std::make_unique<TextureCache::MeshTasks>();
    textures_->tasks->add(*mesh);
  }
#endif

  const uint material_offset = uint(material_buf_.size());
  for (const blender::Material *material : slot_materials) {
    if (textures_ && textures_->enabled) {
      textures_->slots.append({material, mesh, proxy && ob->type == OB_POINTCLOUD});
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
                             uint8_t(proxy ? 0x02 :
                                     inst_.is_hwrt_engine && (ob->visibility_flag & OB_HIDE_SHADOW) ?
                                         0xfd :
                                         0xff)});
  if (track_surfaces_ && !proxy && (inst_.use_rt_reconstruction() || hwrt::options().stage >= 3) && inst_.lights.has_receiver_tokens()) {
    /* Stable slot assignment, independent of the compact material table.
     * Edits to radiance still invalidate lighting through radiance_version. */
    uint signature = uint(material_count);
    for (const blender::Material *material : slot_materials) {
      signature = signature * 16777619u ^ (material ? uint(material->id.session_uid) : 0u);
    }
    pending_instances_.last().material_signature = signature;
  }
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
  const bool viewport = inst_.is_viewport() && !inst_.is_image_render && !inst_.is_hwrt_engine &&
                        GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
                        !BLI_getenv("EEVEE_FULL_PAYLOAD");
  if ((!inst_.is_hwrt_engine && !viewport) || previous_size <= 1 ||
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
  if (occupied.is_empty() || dirty * 4 > active * (viewport ? 3 : 2) || parts > 128 ||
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
  /* Preserve clean ranges and coalesce nearby copies. The CPU table still
   * contains the valid data in any intervening gap. */
  if (viewport && !ranges.is_empty()) {
    std::sort(ranges.begin(), ranges.end(), [](int2 a, int2 b) { return a.x < b.x; });
    Vector<int2> merged;
    for (const int2 r : ranges) {
      if (!merged.is_empty() && r.x <= merged.last().x + merged.last().y + 128) {
        merged.last().y = r.x + r.y - merged.last().x;
      }
      else {
        merged.append(r);
      }
    }
    ranges = std::move(merged);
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
                                    Span<int2> ranges,
                                    bool direct)
{
  int count = 0;
  for (const int2 range : ranges) {
    count += range.y;
  }
  if (count == 0) {
    return 0;
  }
  if (direct &&
      GPU_upload_triangle_runs(dst, table.data(), ranges.data(), int(ranges.size()), count))
  {
    return int64_t(count) * sizeof(uint4);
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
#ifdef WITH_TBB
  if (textures_ && textures_->tasks) {
    textures_->tasks->group.wait();
    textures_->tasks->done = true;
    if (BLI_getenv("EEVEE_VIEW_TRACE")) {
      fprintf(stderr, "ViewPrepared triangles=%lld\n", (long long)textures_->tasks->triangles);
    }
  }
#endif
  shadow_proxies_.remove_if([](const auto &item) { return !item.value.active; });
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

  /* Preserve the primary shadow codes. Append secondary-only masks even when
   * the primary light was outside the raster receiver or the shadow budget. */
  if (textures_ && textures_->ray_alpha) {
    textures_->ray_links.extend(inst_.lights.shadow_links());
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
        const float glossy = inst_.is_hwrt_engine && eevee_light ?
                                 eevee_light->power_factor[LIGHT_SPECULAR] : la->spec_fac;
        dl.extra = float4(0.0f, radius_squared, glossy, shadow_flag);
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

    dl.gobo_tex_rot.w = 0.0f;
    if (textures_ && textures_->ray_alpha && eevee_light && ob->light_linking &&
        ob->light_linking->blocker_collection)
    {
      const uint2 mask = eevee_light->shadow_set_membership;
      textures_->ray_links.append_non_duplicates(mask);
      dl.gobo_tex_rot.w = float(textures_->ray_links.first_index_of(mask) + 1);
    }
    light_buf_.append(dl);
    light_count_++;
  }
  /* Finish all unique mesh BLAS updates before resolving instance records. Linked duplicates and
   * instanced objects sharing a dirty mesh must reference the same BLAS for this sync instead of
   * replacing and freeing an earlier instance's MeshBLASCache mid-sync. */
  const bool view_trace = inst_.is_viewport() && !inst_.is_image_render && !inst_.is_hwrt_engine &&
                          BLI_getenv("EEVEE_VIEW_TRACE") && BLI_getenv("EEVEE_PASS_TRACE");
  auto phase = [&](const char *label) {
    if (view_trace) {
      GPU_offline_mark(label, 0, inst_.scene->r.cfra, 0, true);
    }
  };
  phase("Geometry.BLAS");
  const bool film_profile = view_trace || (inst_.is_hwrt_engine && !inst_.is_viewport() &&
                                           hwrt::film_options().trace);
  const double start_geometry = film_profile ? BLI_time_now_seconds() : 0.0;
  film_restore_geometry();
  const uint64_t first_new_version = next_blas_version_;
  const int64_t previous_mesh_count = blas_cache_.size();
  verified_meshes_ = 0;
  int rekeyed = 0;
  const bool match_evaluated = inst_.is_hwrt_engine &&
                               hwrt::Options::flag("BLENDER_HWRT_MATCH_EVALUATED", true);
  comparison_bytes_left_ = film_transfer_ ? film_transfer_->cap :
                           match_evaluated ? (32LL << 20) : 0;
  if (match_evaluated && tlas_valid_ && pending_instances_.size() == prev_instances_.size()) {
    for (const int64_t i : pending_instances_.index_range()) {
      const InstanceRecord &now = pending_instances_[i];
      const InstanceRecord &old = prev_instances_[i];
      if (now.key == old.key || now.ob != old.ob || now.ray_mask == 0x02 ||
          old.ray_mask == 0x02 || !now.key.volume_slots.empty() ||
          !old.key.volume_slots.empty() || pending_meshes_.contains(old.key) ||
          blas_cache_.contains(now.key) || !blas_cache_.contains(old.key))
      {
        continue;
      }
      /* Transfer the owner, not the old evaluation. A different key MUST take
       * the full comparison or rebuild. Never evict a key still in use. */
      pending_meshes_.lookup(now.key).recalc_geom = true;
      auto old_entry = blas_cache_.pop(old.key);
      blas_cache_.add_new(now.key, std::move(old_entry));
      rekeyed++;
    }
  }
  /* Only immutable CPU inputs participate. Keep the allocation budget and all GPU
   * resource changes on the submitting thread, in pending order. */
  struct Verification {
    const Mesh *mesh;
    const MeshBLASCache *entry;
    int64_t required;
    int64_t charged;
  };
  Vector<Verification> checks;
  if (film_transfer_ && pending_meshes_.size() >= 8 &&
      hwrt::Options::flag("BLENDER_HWRT_PARALLEL_VERIFY", true))
  {
    checks.reserve(pending_meshes_.size());
    for (const auto item : pending_meshes_.items()) {
      const auto *ptr = blas_cache_.lookup_ptr(item.key);
      const MeshBLASCache *entry = ptr && *ptr ? ptr->get() : nullptr;
      const bool candidate = entry && entry->blas && !entry->evaluated_input.empty() &&
                             item.key.volume_slots.empty() && item.value.spheres.is_empty();
      checks.append(Verification{item.key.mesh, candidate ? entry : nullptr, 0, 0});
    }
    threading::parallel_for(checks.index_range(), 4, [&](const IndexRange range) {
      for (const int64_t i : range) {
        Verification &v = checks[i];
        if (!v.entry || !v.mesh) {
          continue;
        }
        int64_t limit = comparison_bytes_left_;
        std::string scratch;
        if (film_match_geometry(*v.mesh, &v.entry->evaluated_input, limit, scratch, true)) {
          v.charged = comparison_bytes_left_ - limit;
          v.required = 512 + int64_t(v.mesh->verts_num) * 24 +
                       int64_t(v.mesh->corners_num) * 24 +
                       int64_t(v.mesh->corner_tris().size()) * 16 +
                       int64_t(v.mesh->faces_num) * 16;
        }
      }
    });
  }
  int64_t pending_index = 0;
  for (const auto item : pending_meshes_.items()) {
    if (!checks.is_empty()) {
      const Verification &v = checks[pending_index++];
      if (v.charged && comparison_bytes_left_ >= std::max(v.required, v.charged) &&
          v.mesh == item.key.mesh && blas_cache_.lookup(item.key).get() == v.entry)
      {
        comparison_bytes_left_ -= v.charged;
        verified_meshes_++;
        continue;
      }
    }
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

  /* Preserve both bounds across a deforming BLAS replacement. The old Mesh
   * pointer might no longer be alive; only use the saved world-space bounds. */
  bool local_change = track_surfaces_ && tlas_valid_ && !prev_instances_.is_empty() &&
                      pending_instances_.size() == prev_instances_.size() &&
                      surface_ids_.as_span() == previous_surface_ids_.as_span();
  float3 lo(1.0e30f), hi(-1.0e30f);
  struct RigidReceiver {
    uint id;
    float4x4 delta;
  };
  Vector<RigidReceiver, 2> motions;
  const bool track_motion = local_change && inst_.is_viewport() && !inst_.is_viewport_image_render &&
                            (inst_.use_rt_reconstruction() || hwrt::options().stage >= 3) &&
                            hwrt::Options::flag("BLENDER_HWRT_RIGID_MOTION", true);
  int changed_instances = 0;
  if (track_surfaces_) {
    for (const int64_t i : pending_instances_.index_range()) {
      InstanceRecord &rec = pending_instances_[i];
      const InstanceRecord *old = i < prev_instances_.size() ? &prev_instances_[i] : nullptr;
      if (old && old->bounded && rec.geometry_matches(*old)) {
        rec.bounds_lo = old->bounds_lo;
        rec.bounds_hi = old->bounds_hi;
        rec.bounded = true;
        continue;
      }
      if (auto bounds = rec.key.mesh->bounds_min_max()) {
        rec.bounds_lo = float3(1.0e30f);
        rec.bounds_hi = float3(-1.0e30f);
        for (int j = 0; j < 8; ++j) {
          const float3 corner(j & 1 ? bounds->max.x : bounds->min.x,
                              j & 2 ? bounds->max.y : bounds->min.y,
                              j & 4 ? bounds->max.z : bounds->min.z);
          const float3 point = math::transform_point(rec.transform, corner);
          rec.bounds_lo = math::min(rec.bounds_lo, point);
          rec.bounds_hi = math::max(rec.bounds_hi, point);
        }
        rec.bounded = true;
      }
      ++changed_instances;
      if (local_change && rec.bounded && old && old->bounded) {
        if (track_motion && rec.draw_id != 0) {
          /* A changed mesh or an unsupported transform cannot be assumed
           * stationary. A proven rigid delta below supersedes this veto. */
          inst_.lights.receiver_discontinuous(rec.draw_id);
        }
        if (track_motion && changed_instances <= 32 && rec.draw_id != 0 &&
            rec.key == old->key && rec.blas_version == old->blas_version &&
            rec.neg_scale == old->neg_scale && rec.transform != old->transform &&
            rec.material_signature == old->material_signature && rec.ray_mask == old->ray_mask)
        {
          const float4x4 delta = old->transform * math::invert(rec.transform);
          /* A scale or shear needs an inverse-transpose normal transform and
           * different footprint validation. Refuse those, and all BLAS edits. */
          if (math::is_orthonormal(float3x3(delta)) &&
              math::determinant(float3x3(delta)) > 0.0f &&
              std::isfinite(math::length_squared(delta.location())))
          {
            motions.append({rec.draw_id, delta});
          }
        }
        lo = math::min(lo, math::min(rec.bounds_lo, old->bounds_lo));
        hi = math::max(hi, math::max(rec.bounds_hi, old->bounds_hi));
      }
      else {
        local_change = false;
      }
    }
  }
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
  phase("Geometry.Normals");
  const double start_payload = film_profile ? BLI_time_now_seconds() : 0.0;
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
    /* Allocate offsets in the original order. Workers may only fill disjoint
     * ranges after all vector growth has finished. Keep backend calls on the
     * draw thread and keep incremental updates on their usual path. */
    const bool parallel = inst_.is_viewport() && !inst_.is_hwrt_engine &&
                          !inst_.is_image_render &&
                          pending_meshes_.size() >= 8 && !BLI_getenv("EEVEE_SERIAL_VIEW_RT");
    struct PayloadJob {
      const Mesh *mesh;
      MeshBLASCache *cache;
    };
    Vector<PayloadJob> jobs;
    auto pack = [&](const Mesh *mesh, MeshBLASCache &cache, const bool indexed) {
#ifdef WITH_TBB
      if (indexed && textures_ && textures_->tasks && cache.source_tri_indices.is_empty()) {
        if (auto *data = textures_->tasks->get(mesh, cache.tri_count)) {
          tri_normal_buf_.as_span()
              .slice(cache.tri_offset, cache.tri_count)
              .copy_from(data->normals);
          return;
        }
      }
#endif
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
      /* The viewport can finish a new BLAS's geometric normals in this
       * parallel pass. Preserve the exact normals with the BLAS on later
       * table compaction, even for meshes with a filtered triangle list. */
      const bool deferred = cache.geometric_normals.is_empty();
      if (deferred) {
        cache.geometric_normals.resize(cache.tri_count);
      }
      const Span<float3> positions = mesh->vert_positions();
      const Span<int> materials = material_indices.is_span() ?
                                      material_indices.get_internal_span() :
                                      Span<int>();
      auto fill = [&](const IndexRange range) {
        for (int i : range) {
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
          if (deferred) {
            const int3 tri = corner_tris[orig_t];
            const float3 &p0 = positions[corner_verts[tri.x]];
            const float3 &p1 = positions[corner_verts[tri.y]];
            const float3 &p2 = positions[corner_verts[tri.z]];
            cache.geometric_normals[i] = pack_triangle_normal(math::cross(p1 - p0, p2 - p0), 8);
          }
          const uint geometric = cache.geometric_normals[i];
          const int slot = materials.is_empty() ? material_indices[face] : materials[face];
          const uint material = uint(std::clamp(slot, 0, MAXMAT));
          const uint4 packed(packed_normals[normal_indices.x],
                             packed_normals[normal_indices.y],
                             packed_normals[normal_indices.z],
                             (geometric << 16u) | material);
          if (indexed) {
            tri_normal_buf_[cache.tri_offset + i] = packed;
          }
          else {
            tri_normal_buf_.append(packed);
          }
        }
      };
      if (indexed && parallel) {
        threading::parallel_for(IndexRange(cache.tri_count), 4096, fill);
      }
      else {
        fill(IndexRange(cache.tri_count));
      }
    };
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
      if (!cache.spheres.is_empty()) {
        /* Shadow-only TLAS mask. No regular material or triangle fetches. */
        for (const int i : cache.spheres.index_range()) {
          uint4 packed;
          std::memcpy(&packed, &cache.spheres[i], sizeof(packed));
          if (incremental) {
            tri_normal_buf_[cache.tri_offset + i] = packed;
          }
          else {
            tri_normal_buf_.append(packed);
          }
        }
        continue;
      }
      if (parallel) {
        jobs.append({mesh, &cache});
        if (!incremental) {
          for (int i = 0; i < cache.tri_count; i++) {
            tri_normal_buf_.append(uint4(0u));
          }
        }
      }
      else {
        pack(mesh, cache, incremental);
      }
    }
    if (!jobs.is_empty()) {
      threading::parallel_for(jobs.index_range(), 1, [&](IndexRange range) {
        for (const int i : range) {
          pack(jobs[i].mesh, *jobs[i].cache, true);
        }
      });
    }

    if (tri_normal_buf_.is_empty()) {
      tri_normal_buf_.append(uint4(0u));
    }
    if (incremental) {
      normal_bytes = patch_triangle_table(tri_normal_buf_,
                                          tri_normal_buf_.as_span(),
                                          dirty_ranges,
                                          inst_.is_viewport() && !inst_.is_hwrt_engine &&
                                              !inst_.is_image_render);
    }
    else {
      tri_normal_buf_.push_update();
      normal_bytes = int64_t(sizeof(uint4)) * tri_normal_buf_.as_span().size();
    }
  }

  instance_buf_.clear();
  inst_override_mask_buf_.clear();
  for (const InstanceRecord &rec : pending_instances_) {
    instance_buf_.append(uint4(
        uint(rec.blas_cache->tri_offset),
        rec.material_offset,
        rec.material_count,
        rec.neg_scale | ((inst_.is_hwrt_engine ? rec.draw_id : 0u) << 1u)));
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
  phase("Geometry.Textures");
  const double start_atlas = film_profile ? BLI_time_now_seconds() : 0.0;
  sync_textures(mesh_data_dirty, incremental, dirty_ranges);
  phase("Geometry.TLAS");
#ifdef WITH_TBB
  if (textures_)
    textures_->tasks.reset();
#endif
  const double start_tlas = film_profile ? BLI_time_now_seconds() : 0.0;

  /* Decide opacity after resolving object material overrides and UV support. Keep
   * one geometry per mesh so hit IDs, original triangles and UV rows stay aligned.
   * Unknown, mixed and culled instances keep candidate testing on all triangles. */
  int opaque_instances = 0;
  int candidate_instances = 0;
  const bool mixed_path = inst_.is_hwrt_engine && textures_ &&
                          (consumers_.shadows || textures_->ray_alpha) &&
                          textures_->coverage_mode == 1 &&
                          (textures_->coverage_complete || textures_->partial_shadows) &&
                          hwrt::Options::flag("BLENDER_HWRT_OPAQUE_FAST", true);
  if (mixed_path) {
    const Span<float4> coverage = textures_->previous_coverage;
    const int64_t table = 2 * instance_buf_.size();
    for (InstanceRecord &rec : pending_instances_) {
      if ((rec.ray_mask & (textures_->ray_alpha ? 3u : 2u)) == 0u) {
        continue;
      }
      const int64_t first = table + 3 * int64_t(rec.material_offset);
      const int64_t end = first + 3 * int64_t(rec.material_count);
      bool opaque = rec.material_count != 0 && end <= coverage.size();
      for (int64_t i = first; opaque && i < end; i += 3) {
        const float4 &v = coverage[i];
        opaque = v.x == 1.0f && v.y < 0.0f && v.z == 0.0f && v.w == 0.0f;
      }
      rec.shadow_candidate = !opaque;
      opaque_instances += int(opaque);
      candidate_instances += int(!opaque);
    }
    if (opaque_instances > 0) {
      textures_->coverage_mode = 3;
    }
    else {
      /* No gain. Preserve the old all-candidate path. */
      for (InstanceRecord &rec : pending_instances_) {
        rec.shadow_candidate = false;
      }
    }
  }
  if (!tlas_dirty) {
    for (const int64_t i : pending_instances_.index_range()) {
      if (pending_instances_[i].shadow_candidate != prev_instances_[i].shadow_candidate) {
        tlas_dirty = true;
        local_change = false;
        break;
      }
    }
  }

  /* In-place edits to instance transforms are safe only for an unchanged
   * array of live BLAS references. Never dereference a previous Mesh/BLAS here.
   * A cache replacement, mask change or alpha change takes the full build. */
  bool transform_update = tlas_dirty && tlas_valid_ && tlas_ && instance_count_ > 0 &&
                          inst_.is_hwrt_engine && !mesh_data_dirty &&
                          prev_instances_.size() == pending_instances_.size();
  /* The motion corpus still has unequal closest-hit IDs for otherwise identical
   * rays. Keep tracking transform changes, but gate the refit independently. */
  const bool permit_update = transform_update &&
                             hwrt::Options::flag("BLENDER_HWRT_TLAS_UPDATE", false);
  int transforms = 0;
  if (transform_update) {
    for (const int64_t i : pending_instances_.index_range()) {
      const InstanceRecord &now = pending_instances_[i];
      const InstanceRecord &old = prev_instances_[i];
      if (now.blas_version != old.blas_version || now.blas_cache != old.blas_cache ||
          now.ray_mask != old.ray_mask || now.neg_scale != old.neg_scale ||
          now.shadow_candidate != old.shadow_candidate || now.ob != old.ob)
      {
        transform_update = false;
        break;
      }
      transforms += int(now.transform != old.transform);
    }
    transform_update &= permit_update && transforms > 0;
  }
  if (transform_update) {
    for (const int64_t i : pending_instances_.index_range()) {
      const InstanceRecord &now = pending_instances_[i];
      if (now.transform != prev_instances_[i].transform) {
        tlas_->update_instance(gpu::InstanceID{i}, now.transform, now.ray_mask);
      }
    }
    tlas_->build();
    transform_update = tlas_->build_succeeded();
    if (transform_update) {
      prev_instances_ = pending_instances_;
    }
  }
  if (tlas_dirty && !transform_update) {
    tlas_valid_ = false;
    tlas_.reset();
    prev_instances_.clear();
    if (instance_count_ > 0) {
      tlas_.reset(GPU_ray_tracing_tlas_alloc("EEVEE_Scene_TLAS"));
      if (tlas_) {
        for (const InstanceRecord &rec : pending_instances_) {
          const gpu::InstanceID id = tlas_->add_instance(
              *rec.blas_cache->blas, rec.transform, rec.ray_mask);
          if (id.id < 0 ||
              (rec.shadow_candidate && !tlas_->set_instance_non_opaque(id)))
          {
            tlas_.reset();
            break;
          }
        }
        if (tlas_) {
          tlas_->build();
          tlas_valid_ = tlas_->build_succeeded();
          if (tlas_valid_) {
            prev_instances_ = pending_instances_;
          }
        }
      }
      if (!tlas_valid_) {
        instance_count_ = 0;
      }
    }
  }

  phase("Geometry.Tail");
  if (film_profile) {
    std::fprintf(stderr, "FilmAccel frame=%d meshes=%lld built=%llu normals=%lld "
                         "blas=%.4f pack=%.4f atlas=%.4f tlas=%.4f\n",
                 inst_.scene->r.cfra, static_cast<long long>(blas_cache_.size()),
                 static_cast<unsigned long long>(next_blas_version_ - first_new_version),
                 static_cast<long long>(normal_bytes), 1e3 * (start_payload - start_geometry),
                 1e3 * (start_atlas - start_payload), 1e3 * (start_tlas - start_atlas),
                 1e3 * (BLI_time_now_seconds() - start_tlas));
  }
  if (!tlas_dirty && tlas_valid_ && rekeyed > 0) {
    /* Keep the live keys, including when no command needed to touch the TLAS. */
    prev_instances_ = pending_instances_;
  }
  static const bool trace_sync = BLI_getenv("BLENDER_EEVEE_RT_STATS") != nullptr;
  if (trace_sync) {
    if (inst_.is_hwrt_engine) {
      std::fprintf(stderr,
                   "EEVEE_RT_AS mode=%s instances=%d transforms=%d mesh_changed=%d valid=%d "
                   "rekeyed=%d verified=%d compare_bytes=%lld\n",
                   !tlas_valid_ ? "unavailable" :
                   transform_update ? "update" : tlas_dirty ? "build" : "reuse",
                   instance_count_, transforms, int(mesh_data_dirty), int(tlas_valid_),
                   rekeyed, verified_meshes_,
                   static_cast<long long>(match_evaluated ? (32LL << 20) - comparison_bytes_left_ : 0));
    }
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
                 "EEVEE_RT coverage=%d opaque=%d candidate=%d mixed_path=%d\n",
                 textures_ ? textures_->coverage_mode : -1,
                 opaque_instances, candidate_instances, int(mixed_path));
    std::fprintf(stderr,
                 "HWRTRanges incremental=%d patches=%lld length=%lld\n",
                 int(incremental),
                 static_cast<long long>(incremental ? dirty_ranges.size() : 0),
                 static_cast<long long>(tri_normal_buf_.size()));
  }
  const int64_t material_bytes = upload_table(material_buf_, last_material_data_, reuse);
  if (track_surfaces_) {
    if (tlas_dirty || mesh_data_dirty || instance_bytes ||
        !(surface_ids_.as_span() == previous_surface_ids_.as_span()))
    {
      surface_version_++;
      if (local_change && changed_instances > 0 && changed_instances <= 32 &&
          tlas_valid_ && !instance_bytes) {
        changed_version_ = surface_version_;
        changed_min_ = lo - float3(0.002f);
        changed_max_ = hi + float3(0.002f);
        for (const RigidReceiver &motion : motions) {
          inst_.lights.receiver_motion(motion.id, motion.delta);
        }
        if (hwrt::options().stats) {
          std::fprintf(stderr, "HWRTRigid changed=%d transforms=%lld\n",
                       changed_instances, (long long)motions.size());
        }
      }
    }
    std::swap(surface_ids_, previous_surface_ids_);
  }
  /* Build only after the final TLAS order, material offsets and filtered primitive
   * indices are known. The actual emission is evaluated at the sampled UV on GPU.
   * Omitted triangles retain full cosine support. */
  const bool sample_emitters = consumers_.diffuse && (hwrt.gi_features & 2) != 0 &&
                               hwrt.gi_clamp <= 0.0f && !ELEM(hwrt.cache_mode, 10, 15, 17);
  if (!sample_emitters) {
    if (gi_emitters_ready_) {
      gi_emitters_.clear();
      gi_emitters_.clear_and_trim();
    }
    gi_emitter_count_ = 0;
    gi_emitters_ready_ = false;
  }
  else if (!gi_emitters_ready_ || tlas_dirty || mesh_data_dirty || instance_bytes ||
           material_bytes || emissive_changed || !reuse)
  {
    gi_emitters_.clear();
    constexpr int max_emitters = 65536;
    double sum = 0.0;
    for (const int id : pending_instances_.index_range()) {
      const InstanceRecord &rec = pending_instances_[id];
      const MeshBLASCache &cache = *rec.blas_cache;
      if (!(rec.ray_mask & 1u) || !rec.key.mesh || !cache.spheres.is_empty() ||
          !rec.material_count || cache.tri_offset < 0 || id >= (1 << 24))
      {
        continue;
      }
      if (gi_emitters_.size() >= 3 * max_emitters) {
        break;
      }
      auto energy = [&](uint slot) {
        const float3 rgb = material_buf_[rec.material_offset + slot].emissive.xyz();
        return math::dot(rgb, float3(0.2722f, 0.6741f, 0.0537f));
      };
      bool emissive = false;
      for (uint slot = 0; slot < rec.material_count; ++slot) {
        emissive |= energy(slot) > 0.0f;
      }
      if (!emissive) {
        continue;
      }
      const Mesh &mesh = *rec.key.mesh;
      const Span<int3> tris = mesh.corner_tris();
      const Span<int> verts = mesh.corner_verts();
      const Span<float3> positions = mesh.vert_positions();
      for (int i = 0; i < cache.tri_count && i < (1 << 24); ++i) {
        const uint slot = std::min(tri_normal_buf_[cache.tri_offset + i].w & 65535u,
                                   rec.material_count - 1u);
        const float power = energy(slot);
        if (!(power > 0.0f)) {
          continue;
        }
        const int3 tri = tris[cache.source_tri_indices.is_empty() ? i : cache.source_tri_indices[i]];
        const float3 p = math::transform_point(rec.transform, positions[verts[tri.x]]);
        const float3 e = math::transform_point(rec.transform, positions[verts[tri.y]]) - p;
        const float3 f = math::transform_point(rec.transform, positions[verts[tri.z]]) - p;
        const double mass = 0.5 * math::length(math::cross(e, f)) * double(power);
        if (!(mass > 1.0e-15) || !std::isfinite(mass) || sum + mass > 1.0e30) {
          continue;
        }
        sum += mass;
        gi_emitters_.append(float4(p, float(sum)));
        gi_emitters_.append(float4(e, float(id)));
        gi_emitters_.append(float4(f, float(i)));
        if (gi_emitters_.size() >= 3 * max_emitters) {
          break;
        }
      }
    }
    gi_emitter_count_ = int(gi_emitters_.size() / 3);
    if (gi_emitter_count_) {
      for (int i = 0; i < gi_emitter_count_; ++i) {
        gi_emitters_[3 * i].w = float(double(gi_emitters_[3 * i].w) / sum);
      }
      gi_emitters_[3 * (gi_emitter_count_ - 1)].w = 1.0f;
      gi_emitters_.push_update();
    }
    gi_emitters_ready_ = true;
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

static uint4 pack_hit_uv(float2 a,
                         float2 b,
                         float2 c,
                         float3 p,
                         float3 q,
                         float3 r,
                         bool opacity,
                         bool detail_frame)
{
  const float2 e = b - a, f = c - a;
  const float uv_area = std::abs(e.x * f.y - e.y * f.x);
  const float area = math::length(math::cross(q - p, r - p));
  const uint4 invalid(0, 0, 0, 0xffffffffu);
  /* A collapsed UV triangle has no area Jacobian for ray-cone texture
   * filtering, but its explicit barycentric UV is still defined at LOD 0.
   * Reserve a separate non-finite sentinel for this case. Invalid/unpackable
   * coordinates must still reject the alpha path, including on animated data. */
  const bool area_valid = area > 1e-20f && uv_area > 1e-20f;
  const float log_area = area_valid ? std::log2(uv_area / area) : 0.0f;
  const bool lod_valid = area_valid && std::isfinite(log_area);
  if (!lod_valid && !opacity) {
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
  if (lod_valid) {
    if (detail_frame) {
      /* Low half: log2 Jacobian. High half: octahedral signed 7+7 tangent,
       * UV handedness and validity. Neither reserved invalid value has a
       * finite low half. The first three words stay bit exact for opacity. */
      const bool flip = e.x * f.y < e.y * f.x;
      const float3 tangent = ((q - p) * f.y - (r - p) * e.y) * (flip ? -1.0f : 1.0f);
      packed.w = uint(math::float_to_half(log_area));
      if (math::length_squared(tangent) > 1.0e-30f &&
          std::isfinite(math::length_squared(tangent)))
      {
        packed.w |= (pack_triangle_normal(tangent, 7) << 16u) | (uint(flip) << 30u) | 0x80000000u;
      }
    }
    else {
      std::memcpy(&packed.w, &log_area, sizeof(float));
    }
  }
  else {
    packed.w = 0xfffffffeu;
  }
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
  const bool detail = inst_.is_hwrt_engine && t.shading &&
                      hwrt::Options::flag("BLENDER_HWRT_HIT_DETAIL", true);
  Vector<const bNodeSocket *> normals;
  int ramps = 0, tangent_count = 0, bump_count = 0, detail_miss = 0;
  const int64_t param_count = TextureCache::hit_stride * t.slots.size();
  const int64_t limit = int64_t(GPU_max_storage_buffer_size()) / 16;
  /* No candidate may read a partial table. A size failure selects native visibility. */
  const bool want_coverage = consumers_.shadows || t.ray_alpha;
  t.sss_directory_ready = false;
  t.partial_shadows = false;
  t.coverage_mode = want_coverage ? 2 : 0;
  if (count == 0 || param_count == 0 || count > limit || param_count > limit) {
    t.has_uv = false;
    return;
  }
  if (want_coverage) {
    int cutouts = 0, culled = 0, mapped = 0, unsupported = 0;
    /* Scope this to one sync. Animated group inputs are not persistent identities. */
    const bool groups = inst_.is_hwrt_engine && hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                        hwrt::Options::flag("BLENDER_HWRT_GROUP_ALPHA", true);
    Map<const blender::Material *, TextureCache::Opacity> opacity_models;
    int expanded = 0, remapped = 0, transmitting = 0;
    const bool clear_shadows = groups && hwrt::Options::flag("BLENDER_HWRT_CLEAR_SHADOWS", true);
    /* A compact instance directory shares a buffer with per-slot coverage. This
     * leaves draw-manager object-info and resource-ID bindings intact. */
    const int64_t directory = instance_buf_.size();
    const auto links = t.ray_alpha ? t.ray_links.as_span() : inst_.lights.shadow_links();
    const int64_t link_base = 2 * directory + 3 * t.slots.size();
    const int64_t elements = link_base + links.size();
    if (elements > limit) {
      t.has_uv = false;
      return;
    }
    if (t.coverage_buf.size() != elements) {
      t.previous_coverage.clear();
    }
    t.coverage_buf.resize(elements);
    for (int i : IndexRange(directory)) {
      uint4 inst = instance_buf_[i];
      inst.y = uint(2 * directory) + inst.y * 3u;
      /* The shadow directory owns .w. Do not overwrite the shared normal orientation. */
      inst.w = i < pending_instances_.size() ?
                   BLI_hash_string(pending_instances_[i].ob->id.name + 2) & 255u :
                   0u;
      std::memcpy(&t.coverage_buf[2 * i], &inst, sizeof(uint4));
      uint4 extra(0u, 0u, 0u, uint(link_base));
      if (i < pending_instances_.size()) {
        const auto &rec = pending_instances_[i];
        extra.x = rec.draw_id;
        extra.y = rec.blocker_set;
        extra.z = rec.neg_scale;
      }
      std::memcpy(&t.coverage_buf[2 * i + 1], &extra, sizeof(uint4));
    }
    for (int i : links.index_range()) {
      uint4 mask(links[i].x, links[i].y, 0u, 0u);
      std::memcpy(&t.coverage_buf[link_base + i], &mask, sizeof(uint4));
    }
    for (int i : t.slots.index_range()) {
      const auto &slot = t.slots[i];
      float4 *args = &t.coverage_buf[2 * directory + 3 * i];
      args[0] = float4(1.0f, -1.0f, 0.0f, 0.0f);
      /* For constant coverage the spare UV transform lanes carry the
       * forward ray's compact hit material. A mapped opacity replaces both. */
      args[1] = material_buf_[i].diffuse_and_roughness;
      args[2] = float4(material_buf_[i].emissive.xyz(), 0.0f);
      /* Billboard fragments can begin just inside the ideal sphere. Its exit
       * must not shadow its own primary receiver. Follow the entry surface in
       * both the procedural and triangle paths. Other casters are unaffected. */
      if (slot.point_shell) {
        args[0].z = 1.0f;
        culled++;
      }
      const blender::Material *ma = slot.material;
      if (!ma) {
        continue;
      }
      if (!slot.point_shell && (ma->blend_flag & MA_BL_CULL_BACKFACE_SHADOW)) {
        /* Shadow maps see the surface from the light. The query travels in
         * reverse. Keep shell-entry protection separate from material culling. */
        args[0].z = hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) ? -1.0f : 1.0f;
        culled++;
      }
      if (!ma->nodetree || (!t.ray_alpha && !(ma->blend_flag & MA_BL_TRANSPARENT_SHADOW))) {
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
      if (groups) {
        TextureCache::Opacity model = opacity_models.lookup_or_add_cb(ma, [&]() {
          TextureCache::Opacity result;
          int budget = 48;
          result.supported = result.evaluate(surf, budget);
          return result;
        });
        if (model.supported && !model.map) {
          args[0].x = model.scale;
          if (clear_shadows && model.scale == 1.0f && !slot.point_shell &&
              (ma->blend_flag & MA_BL_TRANSPARENT_SHADOW))
          {
            const float through = TextureCache::clear_transmission(surf);
            if (through > 0.0f) {
              /* Bit 3 affects shadow rays only. Surface queries still hit the glass. */
              args[0].w = 8.0f;
              args[2].w = through;
              transmitting++;
            }
          }
          cutouts += int(model.scale < 1.0f);
          expanded += int(surf->owner_node().type_legacy == NODE_GROUP);
          continue;
        }
        if (model.supported && model.map) {
          const char *uv = slot.mesh->default_uv_map_name().c_str();
          float4 mapping[12] = {};
          mapping[2] = float4(1.0f);
          if (uv[0] && t.channel(model.map, uv, inst_.scene->r.cfra, 0, mapping, true, &model.path)) {
            args[0].x = model.scale * mapping[2].x;
            args[0].y = mapping[3].x;
            args[1] = mapping[4];
            args[2] = mapping[5];
            args[2].w = model.bias;
            coverage_meshes.append_non_duplicates(slot.mesh);
            expanded += int(surf->owner_node().type_legacy == NODE_GROUP);
            remapped += int(model.scale != 1.0f || model.bias != 0.0f);
            mapped++;
            continue;
          }
          t.rejected++;
        }
        args[0].w = 1.0f;
        unsupported++;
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
        if (uv_name[0] && t.channel(src, uv_name, inst_.scene->r.cfra, 0, mapping, true)) {
          args[0].x = mapping[2].x;
          args[0].y = mapping[3].x;
          args[1] = mapping[4];
          args[2] = mapping[5];
          args[2].w = 0.0f;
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
    int ray_culls = 0, ray_only = 0, ray_unknown = 0;
    if (t.ray_alpha) {
      for (int i : t.slots.index_range()) {
        const auto &slot = t.slots[i];
        const blender::Material *ma = slot.material;
        if (!ma || slot.point_shell) {
          continue;
        }
        float4 &info = t.coverage_buf[2 * directory + 3 * i];
        const bool unknown = (int(info.w) & 1) != 0;
        ray_unknown += int(unknown);
        if (unknown && hwrt::options().stats) {
          std::fprintf(stderr,
                       "EEVEE_RT_OPACITY unsupported_slot=%d material=%s shadow=%d\n",
                       i, ma->id.name + 2, int(bool(ma->blend_flag & MA_BL_TRANSPARENT_SHADOW)));
        }
        if (!(ma->blend_flag & MA_BL_TRANSPARENT_SHADOW) &&
            (unknown || info.x != 1.0f || info.y >= 0.0f))
        {
          info.w += 2.0f;
          unsupported -= int(unknown);
          ray_only++;
        }
        if (ma->blend_flag & MA_BL_CULL_BACKFACE) {
          info.w += 4.0f;
          ray_culls++;
        }
      }
    }
    t.coverage_mode = int(cutouts + culled + mapped + transmitting + unsupported + ray_culls + ray_only > 0);
    if (inst_.is_hwrt_engine && hwrt::options().stats) {
      std::fprintf(stderr,
                   "EEVEE_RT_ALPHA enabled=%d cull=%d surface_only=%d unknown=%d links=%lld\n",
                   int(t.ray_alpha), ray_culls, ray_only, ray_unknown,
                   static_cast<long long>(links.size()));
    }
    t.coverage_complete = (unsupported == 0);
    t.partial_shadows = groups && unsupported > 0 &&
                        hwrt::Options::flag("BLENDER_HWRT_SLOT_SHADOWS", true);
    if (inst_.is_hwrt_engine && hwrt::options().stats) {
      std::fprintf(stderr, "EEVEE_RT_SLOTS glass=%d unknown=%d partial=%d\n",
                   transmitting, unsupported, int(t.partial_shadows));
    }
    /* Vulkan still needs a bound buffer for the fully opaque branch. */
    const int64_t bytes = upload_table(t.coverage_buf, t.previous_coverage, true);
    t.sss_directory_ready = directory > 0 && directory >= pending_instances_.size();
    radiance_version_ += uint64_t(bytes != 0);
    if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
      std::fprintf(stderr, "HWRTGroupAlpha enabled=%d expanded=%d remapped=%d unique=%lld\n",
                   int(groups), expanded, remapped, static_cast<long long>(opacity_models.size()));
      std::fprintf(stderr,
                   "HWRTCoverage mode=%d constant=%d cull=%d mapped=%d fallback=%d bytes=%lld\n",
                   t.coverage_mode, cutouts, culled, mapped, unsupported,
                   static_cast<long long>(bytes));
    }
  }
  const bool capture = inst_.is_hwrt_engine && hwrt::options().stats &&
                       hwrt::Options::flag("BLENDER_HWRT_MATERIAL_AUDIT", false);
  t.missing.clear();
  if (capture) {
    t.missing.resize(t.slots.size(), 0u);
  }
  /* Only repeated node graphs with the exact same requested UV name share
   * extraction. Animated sockets, evaluated trees, image users, atlas order
   * and rejection state are all scoped to this sync. Mesh packing is not. */
  const bool reuse = inst_.is_hwrt_engine && t.shading &&
                     hwrt::Options::flag("BLENDER_HWRT_MATERIAL_BATCH", true);
  Map<std::pair<const blender::Material *, StringRef>, int> compiled;
  Vector<int> sources;
  if (reuse) {
    sources.resize(t.slots.size(), -1);
  }
  int reused = 0;
  if (t.param_buf.size() != param_count) {
    t.previous_params.clear();
  }
  t.param_buf.resize(param_count);
  if (detail) {
    normals.resize(t.slots.size(), nullptr);
  }
  for (int i : t.slots.index_range()) {
    const auto &slot = t.slots[i];
    float4 *params = &t.param_buf[TextureCache::hit_stride * i];
    std::fill_n(params, TextureCache::hit_stride, float4(0.0f));
    params[16].z = inst_.is_hwrt_engine ? 1.0f : 0.0f;
    static const bool analytic = hwrt::Options::flag("BLENDER_HWRT_HIT_GRADIENT", true);
    params[16].w = detail && analytic ? 1.0f : 0.0f;
    params[3] = float4(-1.0f);
    if (!t.shading) {
      continue;
    }
    const char *uv_name = slot.mesh->default_uv_map_name().c_str();
    if (!slot.material || !slot.material->nodetree || (!uv_name[0] && !detail)) {
      no_uv += int(!uv_name[0]);
      if (capture && slot.material && slot.material->nodetree) {
        t.missing[i] |= 64u;
      }
      continue;
    }
    if (reuse) {
      const auto key = std::make_pair(slot.material, StringRef(uv_name));
      const int source = compiled.lookup_or_add(key, i);
      if (source != i) {
        /* Copy after auxiliary maps have claimed their atlas layers. */
        sources[i] = source;
        reused++;
        continue;
      }
    }
    const bNodeTree &tree = *slot.material->nodetree;
    tree.ensure_topology_cache();
    const bNode *output = find_eevee_material_output(tree);
    const bNodeSocket *surf = output ? TextureCache::source(
        output->input_by_identifier(UString("Surface"))) : nullptr;
    if (!surf) {
      if (capture) {
        t.missing[i] |= 1u;
      }
      continue;
    }
    const bNode &bsdf = surf->owner_node();
    const bool glass = detail &&
                       ELEM(bsdf.type_legacy, SH_NODE_BSDF_GLASS, SH_NODE_BSDF_REFRACTION);
    if (!glass &&
        !ELEM(bsdf.type_legacy, SH_NODE_BSDF_PRINCIPLED, SH_NODE_BSDF_DIFFUSE, SH_NODE_EMISSION))
    {
      unsupported_surface++;
      if (capture) {
        t.missing[i] |= 1u;
      }
      continue;
    }
    extract_simple_material(slot.material, params);
    const char *inputs[] = {"Base Color", "Roughness", "Metallic", "Emission Color"};
    if (glass || bsdf.type_legacy == SH_NODE_BSDF_DIFFUSE) {
      inputs[0] = "Color";
    }
    if (bsdf.type_legacy == SH_NODE_EMISSION) {
      inputs[3] = "Color";
    }
    for (int c = 0; c < 4; c++) {
      const bNodeSocket *out = TextureCache::source(bsdf.input_by_identifier(UString(inputs[c])));
      if (detail && c == 0 && TextureCache::noise_color(out, params)) {
        t.procedural = true;
        ramps++;
        continue;
      }
      if (out && !ELEM(out->owner_node().type_legacy, SH_NODE_RGB, SH_NODE_VALUE) &&
          (!uv_name[0] || !t.channel(out, uv_name, inst_.scene->r.cfra, c, params)))
      {
        t.rejected++;
        if (capture) {
          t.missing[i] |= (2u << c) | (uv_name[0] ? 0u : 64u);
        }
      }
    }
    if (detail) {
      normals[i] = TextureCache::source(bsdf.input_by_identifier(UString("Normal")));
    }
  }
  /* Assign auxiliary layers last. Atlas pressure cannot evict opacity,
   * color or emission in favor of a normal map. */
  for (int i : normals.index_range()) {
    if (!normals[i]) {
      continue;
    }
    float4 *params = &t.param_buf[TextureCache::hit_stride * i];
    const char *uv = t.slots[i].mesh->default_uv_map_name().c_str();
    if (t.detail(normals[i], uv, inst_.scene->r.cfra, params)) {
      bump_count += int(params[12].x == 3.0f);
      tangent_count += int(params[12].x != 3.0f);
    }
    else {
      detail_miss++;
      if (capture) {
        t.missing[i] |= 32u;
      }
      t.rejected++;
    }
  }
  if (reused) {
    for (const int i : sources.index_range()) {
      int source = sources[i];
      if (source >= 0) {
        std::copy_n(&t.param_buf[TextureCache::hit_stride * source], TextureCache::hit_stride,
                    &t.param_buf[TextureCache::hit_stride * i]);
        if (capture) {
          t.missing[i] = t.missing[source];
        }
      }
    }
  }
  if (inst_.is_hwrt_engine && hwrt::options().stats) {
    std::fprintf(stderr, "HWRTMaterialBatch unique=%d reused=%d slots=%d\n",
                 int(compiled.size()), reused, int(t.slots.size()));
  }
  if (detail && hwrt::options().stats) {
    std::fprintf(stderr, "HWRTDetail ramps=%d tangent=%d bump=%d fallback=%d stride=%d\n",
                 ramps, tangent_count, bump_count, detail_miss, TextureCache::hit_stride);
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
  if (t.opacity_layers.is_empty()) {
    t.previous_opacity.clear();
    t.opacity_atlas.free();
    t.opacity_capacity = 0;
  }
  if (t.layers.is_empty()) {
    t.previous.clear();
    t.atlas.free();
    t.capacity = 0;
    if (t.opacity_layers.is_empty() && !t.procedural) {
      t.has_uv = false;
      return;
    }
  }
  const int64_t bytes = upload_table(t.param_buf, t.previous_params, inst_.is_hwrt_engine);
  radiance_version_ += uint64_t(bytes != 0);
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTParams bytes=%lld\n", static_cast<long long>(bytes));
  }
  const bool allow_collapsed = inst_.is_hwrt_engine && hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                               hwrt::Options::flag("BLENDER_HWRT_FLAT_UV", true);
  if (mesh_dirty || !t.has_uv) {
    const bool patch = incremental && t.has_uv && t.uv_buf.size() >= count;
    if (!patch) {
      const int64_t allocation = inst_.is_hwrt_engine ?
                                     std::min(limit, ((count + 16383) / 16384) * 16384) :
                                     count;
      t.uv_buf.resize(allocation);
      t.uv_buf.as_span().fill(uint4(0u));
    }
    /* One entry per mesh key. Each job owns one complete UV range. */
    const bool parallel = inst_.is_viewport() && !inst_.is_hwrt_engine &&
                          !inst_.is_image_render &&
                          pending_meshes_.size() >= 8 && !BLI_getenv("EEVEE_SERIAL_VIEW_RT");
    struct UVJob {
      const Mesh *mesh;
      MeshBLASCache *cache;
    };
    Vector<UVJob> jobs;
    auto pack = [&](const Mesh &mesh, MeshBLASCache &cache) {
#ifdef WITH_TBB
      if (t.tasks && cache.source_tri_indices.is_empty()) {
        if (auto *data = t.tasks->get(&mesh, cache.tri_count)) {
          t.uv_buf.as_span().slice(cache.tri_offset, cache.tri_count).copy_from(data->uv);
          cache.uv_complete = data->complete;
          return;
        }
      }
#endif
      std::atomic<bool> uv_complete{true};
      const char *name = mesh.default_uv_map_name().c_str();
      const Span<int3> tris = mesh.corner_tris();
      const Span<int> verts = mesh.corner_verts();
      const Span<float3> pos = mesh.vert_positions();
      const VArray<float2> uv = name[0] ? *mesh.attributes().lookup<float2>(
          name, bke::AttrDomain::Corner) : VArray<float2>();
      const Span<float2> uv_span = uv && uv.is_span() ? uv.get_internal_span() : Span<float2>();
      auto uv_at = [&](const int i) { return uv_span.is_empty() ? uv[i] : uv_span[i]; };
      threading::parallel_for(IndexRange(cache.tri_count), 4096, [&](IndexRange range) {
        for (int i : range) {
          int3 tri = tris[cache.source_tri_indices.is_empty() ? i : cache.source_tri_indices[i]];
          t.uv_buf[cache.tri_offset + i] = uv ? pack_hit_uv(uv_at(tri.x),
                                                            uv_at(tri.y),
                                                            uv_at(tri.z),
                                                            pos[verts[tri.x]],
                                                            pos[verts[tri.y]],
                                                            pos[verts[tri.z]],
                                                            allow_collapsed,
                                                            inst_.is_hwrt_engine) :
                                                uint4(0, 0, 0, 0xffffffffu);
          if (t.uv_buf[cache.tri_offset + i].w == 0xffffffffu &&
              uv_complete.load(std::memory_order_relaxed)) {
            uv_complete.store(false, std::memory_order_relaxed);
          }
        }
      });
      cache.uv_complete = uv_complete.load(std::memory_order_relaxed);
    };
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
      if (parallel) {
        jobs.append({&mesh, &cache});
      }
      else {
        pack(mesh, cache);
      }
    }
    if (!jobs.is_empty()) {
      threading::parallel_for(jobs.index_range(), 1, [&](IndexRange range) {
        for (const int i : range) {
          pack(*jobs[i].mesh, *jobs[i].cache);
        }
      });
    }
    int64_t uv_bytes = 0;
    if (patch) {
      uv_bytes = patch_triangle_table(t.uv_buf,
                                      t.uv_buf.as_span(),
                                      ranges,
                                      inst_.is_viewport() && !inst_.is_hwrt_engine &&
                                          !inst_.is_image_render);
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
  if ((t.coverage_complete || t.partial_shadows) && !coverage_meshes.is_empty()) {
    /* A UV error in an unrelated material slot cannot invalidate an opaque
     * triangle. The lookup mirrors the shader's per-instance slot clamping. */
    int unavailable = 0;
    for (const InstanceRecord &rec : pending_instances_) {
      const MeshBLASCache &cache = *rec.blas_cache;
      if (cache.uv_complete || !coverage_meshes.contains(rec.key.mesh)) {
        continue;
      }
      if (cache.tri_offset < 0 || rec.material_count == 0u || !allow_collapsed) {
        unavailable++;
        continue;
      }
      for (const int i : IndexRange(cache.tri_count)) {
        const int tri = cache.tri_offset + i;
        if (t.uv_buf[tri].w == 0xffffffffu) {
          const uint slot = std::min(tri_normal_buf_[tri].w & 65535u, rec.material_count - 1u);
          const uint64_t offset = uint64_t(instance_buf_.size()) * 2 +
                                  uint64_t(rec.material_offset + slot) * 3;
          if (offset >= uint64_t(t.coverage_buf.size()) ||
              (t.coverage_buf[int64_t(offset)].y >= 0.0f &&
               (int(t.coverage_buf[int64_t(offset)].w) & 2) == 0))
          {
            unavailable++;
            break;
          }
        }
      }
    }
    t.coverage_complete &= unavailable == 0;
    t.partial_shadows &= unavailable == 0;
    if (hwrt::options().stats) {
      std::fprintf(stderr, "HWRTAlphaUV missing_instances=%d mapped_meshes=%lld lod0=%d\n",
                   unavailable, (long long)coverage_meshes.size(), int(allow_collapsed));
    }
  }
  const int size = TextureCache::resolution;
  const int opacity_count = int(t.opacity_layers.size());
  if (opacity_count > 0) {
    if (opacity_count > t.opacity_capacity || opacity_count * 4 < t.opacity_capacity) {
      t.previous_opacity.clear();
      t.opacity_capacity = std::min(GPU_max_texture_layers(), int(power_of_2_max_u(opacity_count)));
      t.opacity_atlas.ensure_2d_array(gpu::TextureFormat::UNORM_8, int2(size), t.opacity_capacity,
                                      GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE,
                                      nullptr, 9);
      for (auto &l : t.opacity_layers) {
        l.dirty = true;
      }
    }
    t.opacity_valid = t.opacity_atlas.is_valid() && inst_.shaders.static_shader_get(HWRT_ALPHA_PACK);
    if (!t.opacity_valid) {
      t.coverage_mode = 2;
      t.coverage_complete = false;
      t.previous_opacity.clear();
    }
  }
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
  if (!textures_ || textures_->ready ||
      (textures_->layers.is_empty() && textures_->opacity_layers.is_empty() &&
       !textures_->procedural)) {
    return;
  }
  TextureCache &t = *textures_;
  gpu::Shader *shader = t.layers.is_empty() ? nullptr : inst_.shaders.static_shader_get(LIGHT_COOKIE_PACK);
  if (!t.layers.is_empty() && (!shader || !t.atlas.is_valid())) {
    t.coverage_complete = false;
    t.partial_shadows = false;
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
  int opacity_updates = 0;
  if (t.opacity_valid) {
    auto *alpha_shader = inst_.shaders.static_shader_get(HWRT_ALPHA_PACK);
    for (int i : t.opacity_layers.index_range()) {
      const auto &layer = t.opacity_layers[i];
      if (!layer.dirty) {
        continue;
      }
      auto &sub = t.pack.sub("Opacity");
      sub.shader_set(alpha_shader);
      sub.bind_texture("src_tx", layer.source, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
      sub.bind_image("alpha_output", &t.opacity_atlas);
      sub.push_constant("dst_layer", i);
      sub.push_constant("alpha_channel", layer.component);
      sub.dispatch(int3(groups, groups, 1));
      ++opacity_updates;
    }
  }
  if (updates || opacity_updates) {
    radiance_version_++;
    t.pack.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(t.pack);
    static_assert(TextureCache::resolution == GPU_TEXTURE_MIPMAP_UPDATE_CHUNK_SIZE);
    BitVector<> changed(1, true);
    if (t.opacity_valid) {
      for (int i : t.opacity_layers.index_range()) {
        if (t.opacity_layers[i].dirty) {
          GPU_texture_update_mipmap_chain_partial(t.opacity_atlas.gpu_texture(), i, changed);
        }
      }
    }
    for (int i : t.layers.index_range()) {
      if (t.layers[i].dirty) {
        GPU_texture_update_mipmap_chain_partial(t.atlas.gpu_texture(), i, changed);
      }
    }
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  t.release();
  t.previous = t.layers;
  if (t.opacity_valid) {
    t.previous_opacity = t.opacity_layers;
  }
  if (t.separate_opacity && hwrt::options().stats) {
    std::fprintf(stderr,
                 "HWRTAlpha layers=%d capacity=%d updates=%d overflow=%d complete=%d bytes=%llu\n",
                 int(t.opacity_layers.size()), t.opacity_capacity, opacity_updates,
                 t.opacity_overflow, int(t.coverage_complete),
                 (unsigned long long)t.opacity_capacity * 87381ull);
  }

  if (film_transfer_ && hwrt::film_options().trace) {
    std::fprintf(stderr,
                 "FilmAtlas frame=%d restored=%d layers=%d updates=%d alpha=%d alpha_updates=%d\n",
                 inst_.scene->r.cfra, int(t.restored_atlas), int(t.layers.size()), updates,
                 int(t.opacity_layers.size()), opacity_updates);
  }
  t.ready = true;
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTAtlas layers=%d capacity=%d updates=%d unsupported=%d\n",
                 int(t.layers.size()), t.capacity, updates, t.rejected);
  }
}

bool RTSceneModule::textures_ready() const
{
  return textures_ && textures_->shading && textures_->ready &&
         (!textures_->layers.is_empty() || textures_->procedural);
}

/* Estimated incoming luminance weighted by primary closure colour and the
 * traced throughput, before spatial reconstruction and Film. A ranking, not
 * a final-pixel attribution. The records are never read in ordinary draws. */
void RTSceneModule::report_hit_materials(Span<uint4> rays, int bin, int bounce, int2 size,
                                         int scale, int2 phase) const
{
  if (!textures_ || textures_->missing.size() != textures_->slots.size()) {
    return;
  }
  const TextureCache &t = *textures_;
  struct Entry {
    const blender::Material *material;
    uint flags;
    int hits;
    double energy;
  };
  Map<std::pair<const blender::Material *, uint>, int> lut;
  Vector<Entry> rows;
  int hits = 0, missing = 0, invalid = 0;
  double total = 0.0, affected = 0.0;
  for (const uint4 &ray : rays) {
    if (!ray.x) {
      continue;
    }
    const uint slot = (ray.z & 0x00ffffffu) - 1u;
    float weight;
    std::memcpy(&weight, &ray.w, sizeof(weight));
    if (slot >= t.slots.size() || !std::isfinite(weight) || weight < 0.0f) {
      invalid++;
      continue;
    }
    const uint flags = t.missing[slot] | ((ray.z >> 24u) & 192u);
    const blender::Material *mat = t.slots[slot].material;
    const int index = lut.lookup_or_add(std::make_pair(mat, flags), int(rows.size()));
    if (index == rows.size()) {
      rows.append(Entry{mat, flags, 0, 0.0});
    }
    rows[index].hits++;
    rows[index].energy += weight;
    hits++;
    total += weight;
    missing += int(flags != 0u);
    affected += flags ? weight : 0.0;
  }
  std::fprintf(stderr, "HWRTMaterialCoverage frame=%d bin=%d bounce=%d hits=%d invalid=%d "
                       "missing=%d total=%.9g affected=%.9g\n",
               inst_.scene->r.cfra, bin, bounce, hits, invalid, missing, total, affected);
  /* On Windows a later BLI_getenv call reuses the returned storage. */
  const char *capture_path = BLI_getenv("BLENDER_HWRT_FILM_PATH");
  const std::string dir = capture_path ? capture_path : "";
  const int frame = inst_.scene->r.cfra;
  if (!dir.empty() && hwrt::Options::flag("BLENDER_HWRT_MATERIAL_MAP", false) &&
      int(inst_.sampling.sample_index()) ==
          hwrt::Options::integer("BLENDER_HWRT_MATERIAL_SAMPLE", 1, 1, 65536) &&
      frame >= hwrt::Options::integer("BLENDER_HWRT_FILM_FROM", 0, -1048574, 1048574) &&
      frame <= hwrt::Options::integer("BLENDER_HWRT_FILM_TO", 1048574, -1048574, 1048574))
  {
    /* Binary RTM1. Grid coordinates are bottom-up tracing pixels. The same
     * display pixel may have multiple independent bins, samples and bounces.
     * Keep untraced pixels distinct from black hits and environment misses. */
    static std::atomic<uint> sequence{0};
    const uint serial = sequence.fetch_add(1, std::memory_order_relaxed);
    char name[112], path[FILE_MAX];
    std::snprintf(name, sizeof(name), "material_%d_%d_%d_%u.rtm", frame, bin, bounce, serial);
    BLI_path_join(path, sizeof(path), dir.c_str(), name);
    FILE *fp = BLI_fopen(path, "wb");
    bool wrote = false;
    if (fp) {
      const int32_t header[12] = {0x314d5452, size.x, size.y, scale, phase.x, phase.y,
                                  frame, int(inst_.sampling.sample_index()), bin, bounce, 4, 0};
      wrote = std::fwrite(header, sizeof(header), 1, fp) == 1;
      /* Buffer small batches instead of keeping another full-size CPU map. */
      uint4 batch[512];
      BitVector<> seen(t.slots.size(), false);
      int n = 0;
      for (const uint4 &ray : rays) {
        const uint id = ray.z & 0x00ffffffu;
        const uint status = ray.z >> 24u;
        const uint flags = id == 0 ? 0u : id > t.slots.size() ? 255u :
                                                  t.missing[id - 1u] | (status & 192u);
        if (id > 0 && id <= t.slots.size() && !seen[id - 1u]) {
          seen[id - 1u].set();
          const blender::Material *m = t.slots[id - 1u].material;
          std::fprintf(stderr, "RTMaterialSlot file=%s slot=%u name=%s\n", name, id,
                       m ? m->id.name + 2 : "<default>");
        }
        batch[n++] = uint4(id, (status & 63u) | (flags << 8u), ray.w, ray.x);
        if (n == 512) {
          wrote = wrote && std::fwrite(batch, sizeof(batch), 1, fp) == 1;
          n = 0;
        }
      }
      wrote = wrote && std::fwrite(batch, sizeof(uint4), n, fp) == size_t(n);
      wrote = std::fclose(fp) == 0 && wrote;
    }
    std::fprintf(stderr, "%s file=%s ticket=%llu\n",
                 wrote ? "RTMaterialMap" : "FilmReadbackError", name,
                 (unsigned long long)inst_.rt_ticket);
  }
  std::sort(rows.begin(), rows.end(), [](const Entry &a, const Entry &b) {
    return a.energy > b.energy;
  });
  for (const Entry &row : rows) {
    std::fprintf(stderr, "HWRTMaterialContribution frame=%d bin=%d bounce=%d flags=%u hits=%d "
                         "energy=%.9g material=%s\n",
                 inst_.scene->r.cfra, bin, bounce, row.flags, row.hits, row.energy,
                 row.material ? row.material->id.name + 2 : "<default>");
  }
}

bool RTSceneModule::subsurface_ready() const
{
  if (!is_valid() || !textures_ || !textures_->sss_directory_ready ||
      textures_->coverage_mode == 2)
  {
    return false;
  }
  /* Only the per-ray path can reject unknown receiver slots. Shadow passes
   * still need complete coverage and retain their own fallback decision. */
  return textures_->ray_alpha || shadow_coverage_complete();
}

bool RTSceneModule::shadow_queries_ready() const
{
  /* Incomplete coverage still requires live VSM pages. Only the affected
   * visibility query may return the negative fallback sentinel. */
  return is_valid() && consumers_.shadows && textures_ && textures_->sss_directory_ready &&
         textures_->coverage_mode != 2 &&
         (textures_->coverage_complete || textures_->partial_shadows);
}

bool RTSceneModule::shadow_coverage_complete() const
{
  return is_valid() && consumers_.shadows && textures_ && textures_->coverage_complete;
}

template<typename PassType> void RTSceneModule::bind_shadow_resources(PassType &pass)
{
  BLI_assert(textures_ && consumers_.shadows);
  TextureCache &t = *textures_;
  if (!dummy_white_cookie_tx_.is_valid()) {
    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    dummy_white_cookie_tx_.ensure_2d_array(
        gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ, white);
  }
  const bool ready = is_valid();
  pass.bind_tlas(0, ready ? tlas() : null_scene_.get());
  if (ready) {
    pass.bind_ssbo(5, &tri_normal_buf());
  }
  else {
    pass.bind_ssbo(5, &t.coverage_buf);
  }
  pass.bind_ssbo(16, &t.coverage_buf);
  pass.bind_ssbo(17, &t.uv_buf);
  GPUSamplerState repeat{GPU_SAMPLER_FILTERING_LINEAR};
  repeat.extend_x = repeat.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
  gpu::Texture **atlas = t.opacity_valid ? &t.opacity_atlas :
                         (!t.separate_opacity && t.atlas.is_valid()) ? &t.atlas :
                                                                       &dummy_white_cookie_tx_;
  pass.bind_texture(28, atlas, repeat);
  pass.bind_texture(29, atlas, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
  pass.push_constant("hwrt_coverage_mode", ready ? t.coverage_mode : 2);
}

void RTSceneModule::bind_shadow_inputs(PassSimple::Sub &pass)
{
  bind_shadow_resources(pass);
}

/* Material shaders are chosen before the final TLAS is ready. Always have a
 * valid zero-mask descriptor for an empty scene or a failed TLAS; mode 2 then
 * selects the original VSM at every fragment. No dummy is built for EEVEE. */
bool RTSceneModule::fragment_variant()
{
  if (!enabled_ || !consumers_.shadows || !inst_.is_hwrt_engine ||
      !hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) || !hwrt::Options::flag("BLENDER_HWRT_FRAGMENT", true) ||
      GPU_max_shader_storage_buffer_bindings() < 18)
  {
    return false;
  }
  if (null_scene_) {
    return true;
  }
  auto mesh = std::make_unique<MeshBLASCache>();
  static const GPUVertFormat format = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  mesh->vert_buf.reset(GPU_vertbuf_create_with_format(format));
  GPU_vertbuf_data_alloc(*mesh->vert_buf, 3);
  auto positions = mesh->vert_buf->data<float3>();
  positions[0] = float3(0, 0, 0);
  positions[1] = float3(1, 0, 0);
  positions[2] = float3(0, 1, 0);
  GPU_vertbuf_use(mesh->vert_buf.get());
  auto *indices = MEM_new_array<uint32_t>(3, __func__);
  indices[0] = 0;
  indices[1] = 1;
  indices[2] = 2;
  mesh->index_buf.reset(GPU_indexbuf_calloc());
  mesh->index_buf->init(3, indices, 0, 2, GPU_PRIM_TRIS, false);
  GPU_indexbuf_use(mesh->index_buf.get());
  mesh->blas.reset(GPU_ray_tracing_blas_alloc("HWRT.EmptyMesh"));
  if (!mesh->blas) {
    return false;
  }
  mesh->blas->add_geometry(*mesh->index_buf, *mesh->vert_buf);
  mesh->blas->build();
  gpu::TopLevelASPtr scene(GPU_ray_tracing_tlas_alloc("HWRT.EmptyScene"));
  if (!scene || scene->add_instance(*mesh->blas, float4x4::identity(), 0).id < 0) {
    return false;
  }
  scene->build();
  if (!scene->build_succeeded()) {
    return false;
  }
  null_mesh_ = std::move(mesh);
  null_scene_ = std::move(scene);
  return true;
}

void RTSceneModule::register_fragment(PassMain::Sub &pass, GPUMaterial *material)
{
  if (!inst_.is_hwrt_engine || !consumers_.shadows || !hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy)) {
    return;
  }
  auto *shader = GPU_material_get_shader(material);
  if (!shader || GPU_shader_get_tlas_binding(shader, "shadow_as") < 0) {
    fragment_missing_ = true;
    return;
  }
  /* sub() preserves the shader inherited from material_set. The stream executes
   * this slot before the draw although the contents are filled in end_sync. */
  fragment_pending_.append(&pass.sub("HWRT.Material.Bind"));
}

void RTSceneModule::finish_fragments()
{
  if (fragment_pending_.is_empty()) {
    return;
  }
  for (PassMain::Sub *pass : fragment_pending_) {
    bind_shadow_resources(*pass);
    /* Negative counts keep shadow sampling, but disable forward indirect
     * tracing for shadow-only sessions or an unavailable coverage table. */
    const int samples = std::max(int(inst_.scene->hwrt.shadow_samples), 1);
    const bool forward_gi = inst_.wants_hwrt_gi() && inst_.scene->hwrt.gi_secondary &&
                            textures_ && textures_->enabled && textures_->coverage_complete;
    pass->push_constant("hwrt_frag_samples", forward_gi ? samples : -samples);
  }
  if (hwrt::options().stats) {
    std::fprintf(stderr, "HWRTFragment count=%d missing=%d active=%d complete=%d\n",
                 int(fragment_pending_.size()), int(fragment_missing_),
                 int(is_valid()), int(fragment_complete()));
  }
}

void RTSceneModule::bind_textures(PassSimple &pass)
{
  if (textures_ready() && !textures_->layers.is_empty()) {
    pass.bind_ssbo(12, &textures_->param_buf);
    GPUSamplerState repeat{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP};
    repeat.extend_x = repeat.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
    pass.bind_texture(2, &textures_->atlas, repeat);
    pass.bind_texture(3, &textures_->atlas,
                      GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP});
  }
  else {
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
  /* Ray visibility shares the UV stream and the very same slot directory as
   * primary shadows. Ordinary DDGI has neither an opacity table nor a UV stream. */
  const bool active = textures_ && textures_->ray_alpha && textures_->coverage_mode != 2 &&
                      (textures_->coverage_mode != 0 || !textures_->ray_links.is_empty());
  const int ray_mode = !active ? 0 : textures_->coverage_mode == 3 ? 3 :
                       textures_->coverage_mode == 0 ? 2 : 1;
  if (textures_) {
    pass.bind_ssbo(11, &textures_->uv_buf);
    pass.bind_ssbo(17, &textures_->coverage_buf);
  }
  else {
    pass.bind_ssbo(11, &tri_normal_buf());
    pass.bind_ssbo(17, &tri_normal_buf());
  }
  pass.push_constant("rt_alpha_mode", ray_mode);
  gpu::Texture **opacity = &dummy_white_cookie_tx_;
  if (active) {
    if (textures_->opacity_valid) {
      opacity = &textures_->opacity_atlas;
    }
    else if (!textures_->separate_opacity && textures_->atlas.is_valid()) {
      opacity = &textures_->atlas;
    }
  }
  GPUSamplerState repeat{GPU_SAMPLER_FILTERING_LINEAR};
  repeat.extend_x = repeat.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
  pass.bind_texture(28, opacity, repeat);
  pass.bind_texture(29, opacity, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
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
