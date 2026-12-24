/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_rt_thickness.hh"

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "MEM_guardedalloc.h"

#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "GPU_capabilities.hh"

#include "eevee_instance.hh"

#include <cstring>

namespace blender::eevee {

bool RTThicknessModule::is_supported()
{
  return GPU_ray_query_support();
}

uint64_t RTThicknessModule::compute_position_fingerprint(Span<float3> positions)
{
  const int count = int(positions.size());
  if (count <= 0) {
    return 0;
  }

  /* Fast O(1) sampled fingerprint across vertices to detect skinning/shape-key deformations
   * without scanning the entire mesh every frame. */
  uint64_t hash = uint64_t(count) * 0x9e3779b97f4a7c15ULL;
  hash ^= reinterpret_cast<uintptr_t>(positions.data());

  constexpr int kSampleCount = 16;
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
  /* Always include the last vertex as well. */
  const float3 &last_p = positions[count - 1];
  uint32_t lx = 0, ly = 0, lz = 0;
  std::memcpy(&lx, &last_p.x, sizeof(uint32_t));
  std::memcpy(&ly, &last_p.y, sizeof(uint32_t));
  std::memcpy(&lz, &last_p.z, sizeof(uint32_t));
  hash ^= (uint64_t(lx) << 32) ^ (uint64_t(ly) << 16) ^ uint64_t(lz);
  return hash;
}

RTThicknessModule::MeshBLASCache *RTThicknessModule::get_or_build_blas(const Mesh *mesh)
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
  const uint64_t pos_hash = compute_position_fingerprint(positions);

  auto &entry = blas_cache_.lookup_or_add_default(mesh);
  if (entry && entry->blas && entry->vert_count == vert_count && entry->tri_count == tri_count &&
      entry->pos_hash == pos_hash)
  {
    entry->used_this_frame = true;
    return entry.get();
  }

  auto cache = std::make_unique<MeshBLASCache>();
  cache->vert_count = vert_count;
  cache->tri_count = tri_count;
  cache->pos_hash = pos_hash;
  cache->used_this_frame = true;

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
  const SceneEEVEE &sce_eevee = inst_.scene->eevee;
  global_enabled_ = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_ENABLED) != 0;
  use_denoise_ = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_DENOISE) != 0;
  use_debug_ = (sce_eevee.rt_thickness_flags & SCE_EEVEE_RT_THICKNESS_DEBUG) != 0;
  force_override_ = (sce_eevee.rt_thickness_override_mode ==
                     SCE_EEVEE_RT_THICKNESS_OVERRIDE_FORCE);
  samples_ = std::clamp(sce_eevee.rt_thickness_samples, 1, 4);
  resolution_scale_ = (sce_eevee.rt_thickness_resolution == SCE_EEVEE_RT_THICKNESS_RES_FULL) ? 1 :
                                                                                               2;
  max_distance_ = std::clamp(sce_eevee.rt_thickness_max_distance, 0.01f, 10.0f);
}

void RTThicknessModule::begin_sync()
{
  init();

  tlas_valid_ = false;
  instance_count_ = 0;
  has_rt_thickness_materials_ = false;

  for (auto item : blas_cache_.items()) {
    if (item.value) {
      item.value->used_this_frame = false;
    }
  }

  if (is_supported()) {
    tlas_.reset(GPU_ray_tracing_tlas_alloc("EEVEE_RTThickness_TLAS"));
  }
  else {
    tlas_.reset();
  }
}

void RTThicknessModule::sync_mesh_object(const ObjectHandle &ob_handle,
                                         bool has_rt_thickness_material)
{
  if (has_rt_thickness_material) {
    has_rt_thickness_materials_ = true;
  }

  if (!is_supported() || !tlas_) {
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

  const Mesh *mesh = id_cast<const Mesh *>(ob->data);
  MeshBLASCache *cache = get_or_build_blas(mesh);
  if (cache == nullptr || !cache->blas) {
    return;
  }

  const float4x4 &obmat = ob->object_to_world();
  for (ResourceID resource_id : ob_handle.res_handle.id_range()) {
    const uint32_t obj_id = resource_id.index();
    tlas_->add_instance(*cache->blas, obmat, 0xFF, obj_id);
    instance_count_++;
  }
}

void RTThicknessModule::end_sync()
{
  blas_cache_.remove_if([](const auto &item) { return !item.value || !item.value->used_this_frame; });

  if (is_supported() && (global_enabled_ || has_rt_thickness_materials_) && tlas_ &&
      instance_count_ > 0)
  {
    tlas_->build();
    tlas_valid_ = true;
  }
  else {
    tlas_valid_ = false;
  }
}

void RTThicknessModule::render(View &view, int2 extent)
{
  if (!is_active()) {
    history_valid_ = false;
    return;
  }

  const int scale = std::clamp(resolution_scale_, 1, 2);
  const int2 trace_extent = math::max(int2(1), math::divide_ceil(extent, int2(scale)));

  constexpr eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ |
                                        GPU_TEXTURE_USAGE_SHADER_WRITE;

  raw_thickness_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16, trace_extent, usage_rw);

  if (last_full_extent_ != extent) {
    history_valid_ = false;
    last_full_extent_ = extent;
  }
  for (int i = 0; i < 2; i++) {
    history_tx_[i].ensure_2d(gpu::TextureFormat::SFLOAT_16_16, extent, usage_rw);
  }

  const int prev_hist = history_index_;
  const int curr_hist = 1 - history_index_;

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
  if (history_valid_ && use_denoise_) {
    flags |= RT_THICKNESS_FLAG_HISTORY_VALID;
  }
  if (use_debug_) {
    flags |= RT_THICKNESS_FLAG_DEBUG_HEATMAP;
  }

  RTThicknessData &data = data_buf_;
  data.extents = int4(trace_extent.x, trace_extent.y, extent.x, extent.y);
  data.params0 = int4(samples_, scale, flags, frame_index_);
  data.params1 = float4(max_distance_, 6.0f, 0.2f, 0.0f);
  data.prev_persmat = prev_persmat_;
  data_buf_.push_update();

  gpu::Shader *eval_sh = inst_.shaders.static_shader_get(RT_THICKNESS_EVAL);
  gpu::Shader *filter_sh = inst_.shaders.static_shader_get(RT_THICKNESS_FILTER);
  if (eval_sh == nullptr || filter_sh == nullptr) {
    history_valid_ = false;
    return;
  }

  /* Pass 1: Hardware rayQuery thickness evaluation (same-object backface distance). */
  {
    PassSimple &pass = eval_ps_;
    pass.init();
    pass.shader_set(eval_sh);
    pass.bind_ubo(RT_THICKNESS_BUF_SLOT, &data_buf_);
    pass.bind_tlas(0, tlas_.get());
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_image("rt_thickness_raw_img", &raw_thickness_tx_);
    pass.dispatch(int3(math::divide_ceil(trace_extent, int2(RT_THICKNESS_GROUP_SIZE)), 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2: 3x3 Joint Bilateral filter/upsample + optional temporal EMA + write back to G-Buffer. */
  {
    PassSimple &pass = filter_ps_;
    pass.init();
    pass.shader_set(filter_sh);
    pass.bind_ubo(RT_THICKNESS_BUF_SLOT, &data_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture("rt_thickness_raw_tx", &raw_thickness_tx_);
    pass.bind_texture("rt_thickness_history_prev_tx", &history_tx_[prev_hist]);
    pass.bind_image("rt_thickness_history_curr_img", &history_tx_[curr_hist]);
    pass.bind_image("gbuf_normal_img", &inst_.gbuffer.normal_tx);
    pass.dispatch(int3(math::divide_ceil(extent, int2(RT_THICKNESS_GROUP_SIZE)), 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  prev_persmat_ = view.persmat();
  history_index_ = curr_hist;
  history_valid_ = true;
  frame_index_++;
}

void RTThicknessModule::draw_debug(View &view, Framebuffer &combined_fb, int2 extent)
{
  if (!debug_enabled()) {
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
  pass.bind_texture("rt_thickness_history_tx", &history_tx_[history_index_]);
  pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  inst_.manager->submit(pass, view);
  UNUSED_VARS(extent);
}

}  // namespace blender::eevee
