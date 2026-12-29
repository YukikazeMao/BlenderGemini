/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_rt_thickness.hh"

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_path_utils.hh"
#include <cstdio>
#include "MEM_guardedalloc.h"

#include "BKE_mesh.hh"
#include "BKE_subdiv_modifier.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "GPU_capabilities.hh"
#include "GPU_context.hh"

#include "eevee_instance.hh"

#include <cmath>

namespace blender::eevee {

bool RTThicknessModule::is_supported()
{
  return GPU_backend_get_type() == GPU_BACKEND_VULKAN && GPU_ray_query_support();
}

void RTThicknessModule::invalidate_history()
{
  for (History &history : histories_) {
    history.valid = false;
  }
}

RTThicknessModule::MeshBLASCache *RTThicknessModule::get_or_build_blas(const Mesh &mesh,
                                                                     bool geometry_dirty)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (positions.is_empty() || corner_tris.is_empty()) {
    return nullptr;
  }

  const int vert_count = int(positions.size());
  const int tri_count = int(corner_tris.size());
  auto &entry = blas_cache_.lookup_or_add_default(&mesh);
  if (entry && !geometry_dirty && entry->vert_count == vert_count &&
      entry->tri_count == tri_count) {
    return entry.get();
  }

  const Span<int> corner_verts = mesh.corner_verts();
  auto cache = std::make_unique<MeshBLASCache>();
  cache->vert_count = vert_count;
  cache->tri_count = tri_count;
  cache->version = next_blas_version_++;

  static const GPUVertFormat pos_format = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  cache->vert_buf.reset(GPU_vertbuf_create_with_format(pos_format));
  GPU_vertbuf_data_alloc(*cache->vert_buf, vert_count);
  MutableSpan<float3> dst_verts = cache->vert_buf->data<float3>();
  dst_verts.copy_from(positions);
  GPU_vertbuf_use(cache->vert_buf.get());

  const size_t index_count = size_t(tri_count) * 3;
  uint32_t *indices = MEM_new_array<uint32_t>(index_count, __func__);
  for (int t = 0; t < tri_count; t++) {
    const int3 &tri = corner_tris[t];
    indices[t * 3 + 0] = uint32_t(corner_verts[tri[0]]);
    indices[t * 3 + 1] = uint32_t(corner_verts[tri[1]]);
    indices[t * 3 + 2] = uint32_t(corner_verts[tri[2]]);
  }

  cache->index_buf.reset(GPU_indexbuf_calloc());
  cache->index_buf->init(index_count, indices, 0, uint32_t(vert_count - 1), GPU_PRIM_TRIS, false);
  GPU_indexbuf_use(cache->index_buf.get());

  cache->blas.reset(GPU_ray_tracing_blas_alloc("EEVEE_RTThickness_BLAS"));
  if (!cache->blas) {
    return nullptr;
  }
  cache->blas->add_geometry(*cache->index_buf, *cache->vert_buf);
  cache->blas->build();

  MeshBLASCache *result = cache.get();
  entry = std::move(cache);
  return result;
}

void RTThicknessModule::init()
{
  const SceneEEVEE &sce_eevee = inst_.settings();
  const bool new_global = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_ENABLED) != 0;
  const bool new_denoise = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_DENOISE) != 0;
  const bool new_debug = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_DEBUG) != 0;
  const bool new_force = (sce_eevee.rt_thickness_override_mode ==
                          SCE_EEVEE_RT_THICKNESS_OVERRIDE_FORCE);
  const int new_samples = std::clamp(sce_eevee.rt_thickness_samples, 1, 4);
  const int new_res = (sce_eevee.rt_thickness_resolution == SCE_EEVEE_RT_THICKNESS_RES_FULL) ? 1 :
                                                                                               2;
  const float new_max_dist = std::clamp(sce_eevee.rt_thickness_max_distance, 0.01f, 10.0f);

  const bool appearance_changed = global_enabled_ != new_global || use_denoise_ != new_denoise ||
                                  force_override_ != new_force || samples_ != new_samples ||
                                  resolution_scale_ != new_res || max_distance_ != new_max_dist;
  if (appearance_changed) {
    invalidate_history();
  }
  if (inst_.is_viewport() && (appearance_changed || use_debug_ != new_debug))
  {
    inst_.sampling.reset();
    inst_.film.invalidate_history();
  }

  global_enabled_ = new_global;
  use_denoise_ = new_denoise;
  use_debug_ = new_debug;
  force_override_ = new_force;
  samples_ = new_samples;
  resolution_scale_ = new_res;
  max_distance_ = new_max_dist;
}

void RTThicknessModule::begin_sync()
{
  init();

  has_rt_thickness_materials_ = false;
  pending_instances_.clear();
  pending_meshes_.clear();

  if (!is_supported()) {
    tlas_.reset();
    tlas_valid_ = false;
    prev_instances_.clear();
  }
}

void RTThicknessModule::sync_mesh_object(const ObjectHandle &ob_handle,
                                         bool has_rt_thickness_material)
{
  if (has_rt_thickness_material) {
    has_rt_thickness_materials_ = true;
  }

  if (!is_supported()) {
    return;
  }

  /* Only build BLAS/TLAS entries when either global RT thickness is enabled or the object uses
   * a material with Principled BSDF 'RT厚度估计' selected. */
  if (!global_enabled_ && !has_rt_thickness_material) {
    return;
  }

  const Object *ob = ob_handle.object;
  if (ob == nullptr || ob->type != OB_MESH || ob->data == nullptr) {
    return;
  }

  const Mesh &mesh = DRW_object_get_data_for_drawing<Mesh>(*ob);
  /* Rays cannot see subdivisions generated only by the raster pipeline on the GPU. */
  if (BKE_subsurf_modifier_has_gpu_subdiv(&mesh)) {
    return;
  }

  pending_meshes_.lookup_or_add_default(&mesh) |= (ob_handle.recalc & ID_RECALC_GEOMETRY) != 0;
  int instance_index = 0;
  for (ResourceID resource_id : ob_handle.res_handle.id_range()) {
    const float4x4 transform = ob_handle.object_to_world(instance_index++);
    const float determinant = math::determinant(float3x3(transform));
    if (resource_id.index() <= RT_THICKNESS_MAX_OBJECT_ID && std::isfinite(determinant) &&
        determinant != 0.0f)
    {
      pending_instances_.append({&mesh, 0, transform, resource_id.index()});
    }
  }
}

void RTThicknessModule::end_sync()
{
  const uint64_t first_new_version = next_blas_version_;
  bool tlas_built = false;
  /* Finish all mesh updates before resolving instance records. Linked duplicates of a dirty
   * mesh must use the same BLAS for this sync. */
  for (const auto item : pending_meshes_.items()) {
    if (get_or_build_blas(*item.key, item.value) == nullptr) {
      blas_cache_.remove_as(item.key);
    }
  }
  for (InstanceRecord &rec : pending_instances_) {
    const auto *entry = blas_cache_.lookup_ptr(rec.mesh);
    if (entry && *entry) {
      rec.blas_version = (*entry)->version;
    }
  }
  pending_instances_.remove_if([](const InstanceRecord &rec) {
    return rec.blas_version == 0;
  });

  if (!is_supported() || (!global_enabled_ && !has_rt_thickness_materials_) ||
      pending_instances_.is_empty())
  {
    tlas_.reset();
    tlas_valid_ = false;
    instance_count_ = 0;
    prev_instances_.clear();
    invalidate_history();
    raw_thickness_tx_.free();
    for (History &history : histories_) {
      for (Texture &texture : history.textures) {
        texture.free();
      }
    }
  }
  else if (!tlas_valid_ || pending_instances_ != prev_instances_) {
    invalidate_history();
    instance_count_ = 0;
    tlas_.reset(GPU_ray_tracing_tlas_alloc("EEVEE_RTThickness_TLAS"));
    if (tlas_) {
      for (const InstanceRecord &rec : pending_instances_) {
        const MeshBLASCache &cache = *blas_cache_.lookup(rec.mesh);
        if (tlas_->add_instance(*cache.blas, rec.transform, 0xff, rec.custom_index).id >= 0) {
          instance_count_++;
        }
      }
      if (instance_count_ > 0) {
        tlas_->build();
        tlas_built = true;
      }
    }
    tlas_valid_ = instance_count_ > 0;
    prev_instances_ = pending_instances_;
  }
  blas_cache_.remove_if(
      [&](const auto &item) { return !pending_meshes_.contains(item.key); });
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "RTThickness instances=%d rebuilt=%llu tlas=%d enabled=%d\n",
                 instance_count_,
                 static_cast<unsigned long long>(next_blas_version_ - first_new_version),
                 int(tlas_built),
                 int(global_enabled_ || has_rt_thickness_materials_));
  }
}

void RTThicknessModule::render(View &view, int2 extent, bool refraction_layer)
{
  History &history = histories_[refraction_layer ? 1 : 0];
  if (!is_active()) {
    history.valid = false;
    for (Texture &texture : history.textures) {
      texture.free();
    }
    return;
  }

  const int scale = std::clamp(resolution_scale_, 1, 2);
  const int2 trace_extent = math::max(int2(1), math::divide_ceil(extent, int2(scale)));

  constexpr eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ |
                                        GPU_TEXTURE_USAGE_SHADER_WRITE;

  const bool use_history = use_denoise_ && !inst_.camera.is_panoramic();
  raw_thickness_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16, trace_extent, usage_rw);
  const int2 history_extent = use_history ? extent : int2(1);
  if (history.extent != history_extent) {
    history.valid = false;
    history.extent = history_extent;
  }
  for (Texture &texture : history.textures) {
    if (texture.ensure_2d(gpu::TextureFormat::UINT_32_32, history_extent, usage_rw)) {
      history.valid = false;
    }
  }
  if (!raw_thickness_tx_.is_valid() || !history.textures[0].is_valid() ||
      !history.textures[1].is_valid())
  {
    history.valid = false;
    inst_.info_append_i18n("Could not allocate RT thickness textures");
    return;
  }
  const int prev_hist = history.index;
  const int curr_hist = 1 - history.index;

  int flags = 0;
  if (global_enabled_) {
    flags |= RT_THICKNESS_FLAG_GLOBAL_ENABLED;
  }
  if (force_override_) {
    flags |= RT_THICKNESS_FLAG_FORCE_OVERRIDE;
  }
  if (use_denoise_) {
    flags |= RT_THICKNESS_FLAG_DENOISE;
  }
  if (use_history && history.valid) {
    flags |= RT_THICKNESS_FLAG_HISTORY_VALID;
  }
  if (use_history) {
    flags |= RT_THICKNESS_FLAG_WRITE_HISTORY;
  }

  RTThicknessData &data = data_buf_;
  data.extents = int4(trace_extent.x, trace_extent.y, extent.x, extent.y);
  data.params0 = int4(samples_, scale, flags, frame_index_);
  data.params1 = float4(max_distance_, 0.0f, 0.2f, 0.0f);
  data.prev_persmat = history.persmat;
  data.prev_viewmat = history.viewmat;
  data_buf_.push_update();

  gpu::Shader *eval_sh = inst_.shaders.static_shader_get(RT_THICKNESS_EVAL);
  gpu::Shader *filter_sh = inst_.shaders.static_shader_get(RT_THICKNESS_FILTER);
  if (eval_sh == nullptr || filter_sh == nullptr) {
    history.valid = false;
    return;
  }

  /* Pass 1: Hardware rayQuery thickness evaluation (same-object backface distance). */
  {
    PassSimple &pass = eval_ps_;
    pass.init();
    pass.shader_set(eval_sh);
    pass.bind_ubo(RT_THICKNESS_BUF_SLOT, &data_buf_);
    pass.bind_tlas(0, tlas_.get());
    pass.bind_texture("rt_depth_tx", &inst_.render_buffers.depth_tx);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_image("rt_thickness_raw_img", &raw_thickness_tx_);
    pass.dispatch(int3(math::divide_ceil(trace_extent, int2(RT_THICKNESS_GROUP_SIZE)), 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2: 3x3 Joint Bilateral filter/upsample + optional temporal EMA + write back to G-Buffer.
   * Bind only gbuf_header_tx (not full inst_.gbuffer) so gbuffer.normal_tx is never bound
   * simultaneously as a sampled texture and a read-write storage image. */
  {
    PassSimple &pass = filter_ps_;
    pass.init();
    pass.shader_set(filter_sh);
    pass.bind_ubo(RT_THICKNESS_BUF_SLOT, &data_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_texture("rt_thickness_raw_tx", &raw_thickness_tx_);
    pass.bind_texture("rt_thickness_history_prev_tx", &history.textures[prev_hist]);
    pass.bind_texture("gbuf_header_tx", &inst_.gbuffer.header_tx);
    pass.bind_image("rt_thickness_history_curr_img", &history.textures[curr_hist]);
    pass.bind_image("gbuf_normal_img", &inst_.gbuffer.normal_tx);
    pass.dispatch(int3(math::divide_ceil(extent, int2(RT_THICKNESS_GROUP_SIZE)), 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  if (use_history) {
    history.persmat = view.persmat();
    history.viewmat = view.viewmat();
    history.index = curr_hist;
    history.valid = true;
  }
  frame_index_ = (frame_index_ + 1) & 0xffff;
}

void RTThicknessModule::draw_debug(View &view, Framebuffer &combined_fb, int2 extent)
{
  if (!inst_.is_viewport() || inst_.is_image_render || !debug_enabled()) {
    return;
  }

  gpu::Shader *debug_sh = inst_.shaders.static_shader_get(RT_THICKNESS_DEBUG);
  if (debug_sh == nullptr) {
    return;
  }

  GPU_framebuffer_bind(combined_fb);
  PassSimple &pass = debug_ps_;
  pass.init();
  pass.state_set(DRW_STATE_WRITE_COLOR);
  pass.shader_set(debug_sh);
  pass.bind_ubo(RT_THICKNESS_BUF_SLOT, &data_buf_);
  pass.bind_resources(inst_.gbuffer);
  pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  inst_.manager->submit(pass, view);
  UNUSED_VARS(extent);
}

}  // namespace blender::eevee
