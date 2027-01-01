/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cstdio>

#include "BKE_anim_data.hh"
#include "BKE_attribute.hh"
#include "BKE_image.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "DNA_colorband_types.h"
#include "DNA_image_types.h"
#include "IMB_partial_update.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BLI_hash_c.hh"
#include "BLI_hash_mm2a.hh"
#include "BLI_listbase.hh"
#include "DNA_camera_types.h"
#include "DNA_light_types.h"
#include "DNA_material_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_world_types.h"
#include "GPU_state.hh"
#include "RE_engine.h"
#include "engines/eevee/eevee_instance.hh"
#include "hwrt_film.hh"
#include "hwrt_film_sequence.hh"

namespace blender::eevee {

static void sequence_add(uint64_t &key, const void *data, size_t len)
{
  if (len) {
    const auto *bytes = static_cast<const uchar *>(data);
    key = (uint64_t(BLI_hash_mm2(bytes, len, uint(key >> 32) ^ 3479u)) << 32) |
          BLI_hash_mm2(bytes, len, uint(key) ^ 12539u);
  }
}

template<typename T> static void sequence_add(uint64_t &key, const T &v)
{
  sequence_add(key, &v, sizeof(T));
}

/* This is only used by the optional cross-output-frame cache. A stable ID is
 * not a content version: a frame handler can edit socket defaults in place. */
static void sequence_socket(uint64_t &key, const bNodeSocket &socket)
{
  sequence_add(key, socket.identifier);
  sequence_add(key, socket.type);
  if (!socket.default_value) {
    return;
  }
  switch (socket.type) {
    case SOCK_FLOAT:
      sequence_add(key, static_cast<const bNodeSocketValueFloat *>(socket.default_value)->value);
      break;
    case SOCK_INT:
      sequence_add(key, static_cast<const bNodeSocketValueInt *>(socket.default_value)->value);
      break;
    case SOCK_BOOLEAN:
      sequence_add(key, static_cast<const bNodeSocketValueBoolean *>(socket.default_value)->value);
      break;
    case SOCK_VECTOR:
      sequence_add(key, static_cast<const bNodeSocketValueVector *>(socket.default_value)->value);
      break;
    case SOCK_RGBA:
      sequence_add(key, static_cast<const bNodeSocketValueRGBA *>(socket.default_value)->value);
      break;
    case SOCK_ROTATION:
      sequence_add(key, static_cast<const bNodeSocketValueRotation *>(socket.default_value)->value_euler);
      break;
    default:
      break;
  }
}

static void sequence_image(FilmSequence &s, uint64_t &key, blender::Image &image)
{
  sequence_add(key, image.id.session_uid);
  sequence_add(key, image.source);
  sequence_add(key, image.alpha_mode);
  sequence_add(key, image.colorspace_settings.name);
  sequence_add(key, image.filepath);
  if (!s.checked_images.add(image.id.session_uid)) {
    return;
  }
  /* Do not load files or decode movie frames just to qualify for history. */
  if (!ELEM(image.source, IMA_SRC_FILE, IMA_SRC_GENERATED) ||
      image.type == IMA_TYPE_MULTILAYER || !BKE_image_has_loaded_ibuf(&image))
  {
    s.reset |= 1024u;
    return;
  }
  void *lock = nullptr;
  ImBuf *ibuf = BKE_image_acquire_ibuf(&image, nullptr, &lock);
  if (ibuf) {
    IMB_partial_update_flush(ibuf);
    if (s.valid && IMB_partial_update_collect(ibuf, s.previous.image_changeset).kind !=
                       imbuf::partial_update::Changes::Kind::None)
    {
      s.reset |= 1024u;
    }
  }
  else {
    s.reset |= 1024u;
  }
  BKE_image_release_ibuf(&image, ibuf, lock);
}

/* Ramps, image interpolation and normal-map conventions are stored outside
 * socket values. Hash their authored fields, never raw runtime pointers or UI state. */
static void sequence_ramp(uint64_t &key, const ColorBand &ramp)
{
  sequence_add(key, ramp.tot);
  sequence_add(key, ramp.ipotype);
  sequence_add(key, ramp.ipotype_hue);
  sequence_add(key, ramp.color_mode);
  for (int i = 0; i < ramp.tot && i < ARRAY_SIZE(ramp.data); i++) {
    const CBData &stop = ramp.data[i];
    for (float v : {stop.pos, stop.r, stop.g, stop.b, stop.a}) {
      sequence_add(key, v);
    }
  }
}

static void sequence_mapping(FilmSequence &s, uint64_t &key, const NodeTexBase &base)
{
  const TexMapping &m = base.tex_mapping;
  if (m.ob) {
    s.reset |= 1024u;
  }
  sequence_add(key, m.loc);
  sequence_add(key, m.rot);
  sequence_add(key, m.size);
  sequence_add(key, m.min);
  sequence_add(key, m.max);
  sequence_add(key, m.flag);
  sequence_add(key, m.projx);
  sequence_add(key, m.projy);
  sequence_add(key, m.projz);
  sequence_add(key, m.mapping);
  sequence_add(key, m.type);
  const ColorMapping &c = base.color_mapping;
  sequence_add(key, c.bright);
  sequence_add(key, c.contrast);
  sequence_add(key, c.saturation);
  sequence_add(key, c.flag);
  sequence_add(key, c.blend_color);
  sequence_add(key, c.blend_factor);
  sequence_add(key, c.blend_type);
  sequence_ramp(key, c.coba);
}

static void sequence_storage(FilmSequence &s, uint64_t &key, const bNode &node)
{
  if (!node.storage) {
    return;
  }
  switch (node.type_legacy) {
    case SH_NODE_VALTORGB:
      sequence_ramp(key, *static_cast<const ColorBand *>(node.storage));
      break;
    case SH_NODE_TEX_IMAGE: {
      const auto &v = *static_cast<const NodeTexImage *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.projection);
      sequence_add(key, v.projection_blend);
      sequence_add(key, v.interpolation);
      sequence_add(key, v.extension);
      sequence_add(key, v.iuser.layer);
      sequence_add(key, v.iuser.pass);
      sequence_add(key, v.iuser.view);
      sequence_add(key, v.iuser.tile);
      break;
    }
    case SH_NODE_TEX_ENVIRONMENT: {
      const auto &v = *static_cast<const NodeTexEnvironment *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.projection);
      sequence_add(key, v.interpolation);
      break;
    }
    case SH_NODE_TEX_CHECKER:
      sequence_mapping(s, key, static_cast<const NodeTexChecker *>(node.storage)->base);
      break;
    case SH_NODE_TEX_NOISE: {
      const auto &v = *static_cast<const NodeTexNoise *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.dimensions);
      sequence_add(key, v.type);
      sequence_add(key, v.normalize);
      break;
    }
    case SH_NODE_TEX_GRADIENT: {
      const auto &v = *static_cast<const NodeTexGradient *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.gradient_type);
      break;
    }
    case SH_NODE_TEX_VORONOI: {
      const auto &v = *static_cast<const NodeTexVoronoi *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.dimensions);
      sequence_add(key, v.feature);
      sequence_add(key, v.distance);
      sequence_add(key, v.normalize);
      break;
    }
    case SH_NODE_TEX_WAVE: {
      const auto &v = *static_cast<const NodeTexWave *>(node.storage);
      sequence_mapping(s, key, v.base);
      sequence_add(key, v.wave_type);
      sequence_add(key, v.bands_direction);
      sequence_add(key, v.rings_direction);
      sequence_add(key, v.wave_profile);
      break;
    }
    case SH_NODE_BSDF_PRINCIPLED:
      sequence_add(key, static_cast<const NodeShaderPrincipled *>(node.storage)->use_subsurface_auto_radius);
      break;
    case SH_NODE_UVMAP:
      sequence_add(key, static_cast<const NodeShaderUVMap *>(node.storage)->uv_map);
      break;
    case SH_NODE_NORMAL_MAP: {
      const auto &v = *static_cast<const NodeShaderNormalMap *>(node.storage);
      sequence_add(key, v.space);
      sequence_add(key, v.uv_map);
      sequence_add(key, v.convention);
      sequence_add(key, v.base);
      break;
    }
    case SH_NODE_MIX: {
      const auto &v = *static_cast<const NodeShaderMix *>(node.storage);
      sequence_add(key, v.data_type);
      sequence_add(key, v.factor_mode);
      sequence_add(key, v.clamp_factor);
      sequence_add(key, v.clamp_result);
      sequence_add(key, v.blend_type);
      break;
    }
    default:
      /* Unsupported mutable storage cannot certify cross-output continuity. */
      if (!(s.reset & 1024u) && hwrt::options().stats) {
        std::fprintf(stderr, "EEVEE_RT_FILM unreliable_storage=%s\n", node.idname);
      }
      s.reset |= 1024u;
      break;
  }
}

static void sequence_tree(FilmSequence &s, uint64_t &key, const bNodeTree *tree, int depth = 0)
{
  if (!tree) {
    return;
  }
  if (depth >= 8 || BKE_animdata_from_id(&tree->id)) {
    s.reset |= 256u;
    return;
  }
  tree->ensure_topology_cache();
  for (const bNode *node : tree->all_nodes()) {
    sequence_add(key, node->identifier);
    sequence_add(key, node->idname);
    sequence_storage(s, key, *node);
    sequence_add(key, node->custom1);
    sequence_add(key, node->custom2);
    sequence_add(key, node->custom3);
    sequence_add(key, node->custom4);
    sequence_add(key, int(node->flag & (NODE_MUTED | NODE_DO_OUTPUT)));
    for (const bNodeSocket *socket : node->input_sockets()) {
      sequence_socket(key, *socket);
    }
    if (ELEM(node->type_legacy, SH_NODE_VALUE, SH_NODE_RGB)) {
      for (const bNodeSocket *socket : node->output_sockets()) {
        sequence_socket(key, *socket);
      }
    }
    if (node->id) {
      sequence_add(key, node->id->session_uid);
      if (node->is_group() && GS(node->id->name) == ID_NT) {
        sequence_tree(s, key, reinterpret_cast<const bNodeTree *>(node->id), depth + 1);
      }
      else if (GS(node->id->name) == ID_IM) {
        sequence_image(s, key, *reinterpret_cast<blender::Image *>(node->id));
      }
      else {
        s.reset |= 1024u;
      }
    }
  }
  for (const bNodeLink *link : tree->all_links()) {
    if (!link->fromnode || !link->tonode || !link->fromsock || !link->tosock) {
      s.reset |= 1024u;
      continue;
    }
    sequence_add(key, link->fromnode->identifier);
    sequence_add(key, link->tonode->identifier);
    sequence_add(key, link->fromsock->identifier);
    sequence_add(key, link->tosock->identifier);
    sequence_add(key, int(link->flag & NODE_LINK_MUTED));
  }
}

void Film::sequence_attach(FilmSequence *cache, const char *viewname)
{
  sequence_ = cache;
  sequence_output_ = nullptr;
  cache->pending = {};
  cache->pending.eye = BLI_hash_string(viewname ? viewname : "");
  cache->captured = cache->written = false;
  cache->accepted = cache->candidates = 0;
  cache->bytes = 0;
  cache->reset = cache->reject = 0;
}

void Film::sequence_sync()
{
  sequence_->reject = 0;
  sequence_->pending.objects = 0;
  sequence_->checked_materials.clear();
  sequence_->checked_images.clear();
}

void Film::sequence_object(const Object &ob, bool duplicated)
{
  auto &s = *sequence_;
  if (duplicated || !ob.data || !BLI_listbase_is_empty(&ob.particlesystem) ||
      !ELEM(ob.type, OB_MESH, OB_LAMP, OB_LIGHTPROBE))
  {
    s.reject |= 1u;
    return;
  }
  /* This first version deliberately treats changed geometry as a cut. Include
   * evaluated positions and topology, not just the number of faces. */
  uint64_t &key = s.pending.objects;
  sequence_add(key, ob.id.session_uid);
  sequence_add(key, ob.object_to_world());
  if (ob.type == OB_LAMP) {
    const auto *la = reinterpret_cast<const blender::Light *>(ob.data);
    for (const float f : {la->energy, la->r, la->g, la->b, la->radius, la->spotsize}) {
      sequence_add(key, f);
    }
    sequence_add(key, la->type);
    sequence_add(key, la->mode);
    sequence_add(key, la->sun_angle);
    sequence_add(key, la->area_size);
    sequence_add(key, la->area_sizey);
    sequence_tree(s, key, la->nodetree);
    return;
  }
  if (ob.type != OB_MESH) {
    return;
  }
  const auto *mesh = reinterpret_cast<const Mesh *>(ob.data);
  const Span<float3> positions = mesh->vert_positions();
  const Span<int> corners = mesh->corner_verts();
  const Span<int> faces = mesh->face_offsets();
  sequence_add(key, positions.data(), positions.size_in_bytes());
  sequence_add(key, corners.data(), corners.size_in_bytes());
  sequence_add(key, faces.data(), faces.size_in_bytes());
  sequence_add(key, mesh->default_uv_map_name().data(), mesh->default_uv_map_name().size());
  for (const StringRefNull name : mesh->uv_map_names()) {
    sequence_add(key, name.data(), name.size());
    const VArray<float2> uv = *mesh->attributes().lookup<float2>(name, bke::AttrDomain::Corner);
    if (uv && uv.is_span()) {
      const Span<float2> values = uv.get_internal_span();
      sequence_add(key, values.data(), values.size_in_bytes());
    }
    else {
      s.reset |= 1024u;
    }
  }
  const VArray<int> indices = *mesh->attributes().lookup<int>("material_index", bke::AttrDomain::Face);
  if (indices && indices.is_span()) {
    const Span<int> values = indices.get_internal_span();
    sequence_add(key, values.data(), values.size_in_bytes());
  }
  else if (indices) {
    s.reset |= 1024u;
  }
  const int n = BKE_object_material_count_eval(ob, *ob.data);
  sequence_add(key, n);
  for (int i = 0; i < n; ++i) {
    auto *ma = BKE_object_material_get_eval(ob, *ob.data, short(i + 1));
    if (ma) {
      sequence_add(key, i);
      sequence_add(key, ma->id.session_uid);
      if (!s.checked_materials.add(ma->id.session_uid)) {
        continue;
      }
      for (const float value : {ma->r, ma->g, ma->b, ma->a, ma->roughness, ma->metallic}) {
        sequence_add(key, value);
      }
      sequence_add(key, ma->blend_flag);
      sequence_add(key, ma->surface_render_method);
      sequence_tree(s, key, ma->nodetree);
      if (BKE_animdata_from_id(&ma->id) ||
          (ma->nodetree && BKE_animdata_from_id(&ma->nodetree->id)))
      {
        s.reset |= 256u;
      }
    }
  }
}

void Film::sequence_prepare()
{
  auto &s = *sequence_;
  auto &n = s.pending;
  const auto &p = s.previous;
  const auto &opt = hwrt::film_options();
  const auto &scn = *inst_.scene;
  const auto &c = inst_.camera.data_get();
  const Object *ob = inst_.camera_eval_object;
  const auto *cam = ob && ob->type == OB_CAMERA ?
                        reinterpret_cast<const blender::Camera *>(ob->data) : nullptr;
  if (!cam || !inst_.camera_orig_object || (cam->dof.flag & CAM_DOF_ENABLED) ||
      inst_.camera.has_brown_conrady() || inst_.camera.is_panoramic() ||
      (scn.r.mode & R_MBLUR) || (scn.r.scemode & R_MULTIVIEW) || scn.r.subframe != 0.0f ||
      inst_.volume.enabled() || inst_.settings().time_limit > 0 || opt.group != 0 ||
      inst_.sampling.use_custom_pixel_jitter_sample() ||
      (inst_.render->flag & RE_ENGINE_PREVIEW))
  {
    s.reject |= 2u;
  }
  /* No silently inconsistent animation passes. Keep independent frames whenever
   * a second layer, eye or auxiliary consumer would require different history. */
  if (use_dlaa_ || oidn_enabled() || data_.combined_id < 0 ||
      uint(enabled_passes_) != uint(EEVEE_RENDER_PASS_COMBINED) ||
      data_.aov_color_len || data_.aov_value_len ||
      !scn.view_layers.is_single())
  {
    s.reject |= 4u;
  }
  if (s.reject) {
    return;
  }

  n.scene = scn.id.session_uid;
  n.camera = inst_.camera_orig_object->id.session_uid;
  n.layer = BLI_hash_string(inst_.view_layer->name);
  n.frame = scn.r.cfra;
  n.exposure = scn.view_settings.exposure;
  n.extent = data_.extent;
  n.offset = data_.offset;
  n.border = data_.overscan;
  n.samples = int(inst_.sampling.sample_count());
  n.camera_vp = c.persmat;
  n.window = c.winmat;
  n.origin = c.viewinv.location();
  n.z = -float4(c.viewmat[0][2], c.viewmat[1][2], c.viewmat[2][2], c.viewmat[3][2]);
  const auto &cfg = scn.hwrt;
  sequence_add(n.config, cfg.gi_samples);
  sequence_add(n.config, cfg.gi_clamp);
  sequence_add(n.config, cfg.gi_distance);
  sequence_add(n.config, cfg.cache_mode);
  sequence_add(n.config, cfg.gi_reconstruction);
  sequence_add(n.config, cfg.shadow_samples);
  sequence_add(n.config, cfg.shadow_policy);
  sequence_add(n.config, cfg.shadow_mode);
  sequence_add(n.config, cfg.shadow_limit);
  sequence_add(n.config, cfg.gi_mode);
  sequence_add(n.config, cfg.gi_secondary);
  sequence_add(n.config, data_.filter_radius);
  sequence_add(n.config, c.clip_near);
  sequence_add(n.config, c.clip_far);
  sequence_add(n.config, opt.frame_seed);
  if (scn.world) {
    sequence_add(n.config, scn.world->id.session_uid);
    sequence_add(n.config, scn.world->horr);
    sequence_add(n.config, scn.world->horg);
    sequence_add(n.config, scn.world->horb);
    sequence_tree(s, n.config, scn.world->nodetree);
    if (BKE_animdata_from_id(&scn.world->id) ||
        (scn.world->nodetree && BKE_animdata_from_id(&scn.world->nodetree->id)))
    {
      s.reset |= 256u;
    }
  }
  n.image_changeset = IMB_partial_update_changeset_id_current();
  s.reset |= uint(!s.valid) |
             (uint(n.frame != p.frame + 1 || scn.r.frame_step != 1) << 1u) |
             (uint(n.scene != p.scene || n.layer != p.layer || n.eye != p.eye) << 2u) |
             (uint(n.camera != p.camera || n.window != p.window) << 3u) |
             (uint(n.extent != p.extent || n.offset != p.offset || n.border != p.border ||
                   n.samples != p.samples) << 4u) |
             (uint(n.objects != p.objects) << 5u) |
             (uint(n.config != p.config || n.exposure != p.exposure) << 6u) |
             (uint(math::distance(n.origin, p.origin) > 2.0f ||
                   math::dot(n.z.xyz(), p.z.xyz()) < 0.90f) << 7u);
  for (const TimeMarker &marker : scn.markers) {
    if (marker.frame == n.frame && marker.camera) {
      s.reset |= 512u;
    }
  }
  s.foreground_active = inst_.pipelines.forward.has_receivers();
  const uint64_t pixels = uint64_t(data_.extent.x) * data_.extent.y;
  const uint64_t raster = uint64_t(data_.render_extent.x) * data_.render_extent.y;
  s.bytes = (opt.sequence_audit ? 52 : 48) * pixels +
            (s.foreground_active ? 4 * raster : 4) + 4;
  if (s.bytes > (uint64_t(opt.budget) << 20)) {
    s.reject |= 8u;
  }
}

void Film::sequence_capture(View &view,
                            RayTraceBuffer &buffer,
                            uint64_t before,
                            gpu::Texture *combined)
{
  FilmSequence &s = *sequence_;
  if (s.reject || s.captured || !inst_.sampling.finished()) {
    return;
  }
  auto &u = buffer.reconstruction;
  if (u.owner != &view || before == u.last_draw || !u.geometry[u.bank].is_valid() ||
      u.size != data_.render_extent || !inst_.shaders.static_shader_get(HWRT_FILM_SEQUENCE))
  {
    s.reject |= 16u;
    return;
  }
  using F = gpu::TextureFormat;
  bool change = false;
  for (int bank : {0, 1}) {
    change |= s.color[bank].ensure_2d(F::SFLOAT_16_16_16_16, data_.extent);
    change |= s.geometry[bank].ensure_2d(F::UINT_32_32_32_32, data_.extent);
  }
  if (change) {
    s.reset |= 1024u;
  }
  s.foreground.ensure_2d(F::SFLOAT_16_16, s.foreground_active ? u.size : int2(1));
  s.counters.ensure_2d(F::UINT_32, hwrt::film_options().sequence_audit ? data_.extent : int2(1));
  if (!s.color[0].is_valid() || !s.color[1].is_valid() || !s.geometry[0].is_valid() ||
      !s.geometry[1].is_valid() || !s.foreground.is_valid() || !s.counters.is_valid())
  {
    s.reject |= 32u;
    return;
  }
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
  sequence_guide_ = u.geometry[u.bank];
  if (s.foreground_active) {
    auto *sh = inst_.shaders.static_shader_get(HWRT_FILM_COVERAGE);
    if (!sh) {
      s.reject |= 16u;
      return;
    }
    PassSimple pass("Film.Animation.Foreground");
    pass.init();
    pass.shader_set(sh);
    pass.bind_texture("ft_base_tx", combined);
    pass.bind_image("ft_base_img", &s.foreground);
    pass.dispatch(int3(math::divide_ceil(u.size, int2(8)), 1));
    inst_.manager->submit(pass, view);
  }
  s.captured = true;
}

void Film::sequence_resolve(View &view)
{
  FilmSequence &s = *sequence_;
  if (s.reject || !s.captured || s.written || inst_.sampling.sample_index() !=
                                          inst_.sampling.sample_count())
  {
    return;
  }
  auto *sh = inst_.shaders.static_shader_get(HWRT_FILM_SEQUENCE);
  if (!sh) {
    s.reject |= 16u;
    return;
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  const int k = 1 - s.bank;
  PassSimple pass("Film.Animation.Resolve");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(sh);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_texture("sq_cur", &combined_tx_.current());
  pass.bind_texture("sq_raw", combined_final_tx_);
  pass.bind_texture("sq_prior", &s.color[s.bank]);
  pass.bind_texture("sq_geometry", sequence_guide_);
  pass.bind_image("sq_save", &s.geometry[k]);
  pass.bind_texture("sq_old", &s.geometry[s.bank]);
  pass.bind_texture("sq_front", &s.foreground);
  pass.bind_image("sq_out", &s.color[k]);
  pass.bind_image("sq_check", &s.counters);
  pass.push_constant("sq_reuse", s.valid && s.reset == 0u);
  pass.push_constant("sq_coverage", s.foreground_active);
  pass.push_constant("sq_prev_vp", s.previous.camera_vp);
  pass.push_constant("sq_prev_z", s.previous.z);
  pass.dispatch(int3(math::divide_ceil(data_.extent, int2(8)), 1));
  inst_.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
  sequence_guide_ = nullptr;
  sequence_output_ = s.color[k];
  s.written = true;
  if (hwrt::film_options().sequence_audit) {
    std::vector<uint32_t> flags(size_t(data_.extent.x) * data_.extent.y);
    GPU_texture_read(s.counters, GPU_DATA_UINT, 0, flags.data());
    for (uint v : flags) {
      s.candidates += uint(v != 0u);
      s.accepted += uint(v == 2u);
    }
  }
}

void Film::sequence_finish(bool completed)
{
  FilmSequence &s = *sequence_;
  const bool commit = completed && s.written && !s.reject;
  if (hwrt::options().stats || hwrt::film_options().sequence_log) {
    const auto &opt = hwrt::film_options();
    const char *reason = (s.reject & 1u) ? "object" :
                         (s.reject & 2u) ? "camera_or_effect" :
                         (s.reject & 4u) ? "passes_or_filter" :
                         (s.reject & 8u) ? "budget" :
                         (s.reject & 16u) ? "missing_guide_or_shader" :
                         (s.reject & 32u) ? "allocation" :
                         !completed ? "incomplete" : !s.written ? "not_written" :
                         !s.valid ? "first_frame" : s.reset ? "history_changed" : "ok";
    std::fprintf(stderr,
                 "EEVEE_RT_BUDGET feature=Film frame=%d requested=%d active=%d reused=%d "
                 "bytes=%llu limit=%llu reason=%s fallback=%s\n",
                 inst_.scene->r.cfra, int(opt.sequence_render), int(commit),
                 int(commit && s.valid && !s.reset), (unsigned long long)s.bytes,
                 (unsigned long long)(uint64_t(opt.budget) << 20), reason,
                 commit ? "none" : "independent_frame");
  }
  if (hwrt::film_options().trace || hwrt::film_options().sequence_log) {
    if (commit && hwrt::film_options().sequence_log) {
      /* A render_write handler sees original IDs, which can still carry a
       * previous playback matrix. Record the actual unjittered render matrix
       * for independent CPU trajectory checks. There is no GPU readback. */
      const float4x4 &vp = s.pending.camera_vp;
      std::fprintf(stderr, "FilmSequenceCamera frame=%d vp=", s.pending.frame);
      for (int i = 0; i < 16; ++i) {
        std::fprintf(stderr, "%s%.9g", i ? "," : "", double(vp[i / 4][i % 4]));
      }
      std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "FilmSequence frame=%d previous=%d reset=%u reject=%u captured=%d "
                         "commit=%d success=%d reuse=%d candidates=%u accepted=%u "
                         "bytes=%llu samples=%llu camera=%u objects=%llu\n",
                 inst_.scene->r.cfra, s.last_commit, s.reset, s.reject, int(s.captured),
                 int(commit), int(completed), int(commit && s.valid && s.reset == 0u),
                 s.candidates, s.accepted, (unsigned long long)s.bytes,
                 (unsigned long long)inst_.sampling.sample_index(), s.pending.camera,
                 (unsigned long long)s.pending.objects);
  }
  if (commit) {
    s.previous = s.pending;
    s.last_commit = s.pending.frame;
    s.bank = 1 - s.bank;
  }
  else {
    for (int i : {0, 1}) {
      s.color[i].free();
      s.geometry[i].free();
    }
    s.foreground.free();
    s.counters.free();
  }
  s.valid = commit;
  sequence_guide_ = nullptr;
  sequence_ = nullptr;
  sequence_output_ = nullptr;
}

}  // namespace blender::eevee
