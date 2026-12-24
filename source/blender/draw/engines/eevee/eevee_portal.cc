/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "BKE_camera.h"
#include "BKE_material.hh"
#include "BKE_object.hh"

#include "BLI_math_matrix.hh"
#include "BLI_string.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_camera_types.h"
#include "DNA_material_types.h"
#include "DNA_node_types.h"

#include "draw_common.hh"

#include "eevee_instance.hh"
#include "eevee_material.hh"
#include "eevee_portal.hh"

namespace blender::eevee {

using namespace blender::math;

static bool material_has_ray_portal_node(const blender::Material *ma)
{
  if (ma == nullptr || ma->nodetree == nullptr) {
    return false;
  }
  for (const bNode &node : ma->nodetree->nodes) {
    if (STREQ(node.idname, "ShaderNodeBsdfRayPortal")) {
      return true;
    }
  }
  return false;
}

static bool extract_portal_sockets(const blender::Material *ma, float3 &r_pos, float3 &r_dir)
{
  if (ma == nullptr || ma->nodetree == nullptr) {
    return false;
  }
  for (const bNode &node : ma->nodetree->nodes) {
    if (!STREQ(node.idname, "ShaderNodeBsdfRayPortal")) {
      continue;
    }
    for (const bNodeSocket &sock : node.inputs) {
      if (sock.default_value == nullptr) {
        continue;
      }
      if (STREQ(sock.name, "Position") && sock.type == SOCK_VECTOR) {
        const auto *val = static_cast<const bNodeSocketValueVector *>(sock.default_value);
        r_pos = float3(val->value);
      }
      else if (STREQ(sock.name, "Direction") && sock.type == SOCK_VECTOR) {
        const auto *val = static_cast<const bNodeSocketValueVector *>(sock.default_value);
        r_dir = float3(val->value);
      }
    }
    return true;
  }
  return false;
}

static float4x4 look_at_viewmat(const float3 &origin, const float3 &forward_dir)
{
  float3 fwd = math::length_squared(forward_dir) > 1e-6f ? math::normalize(forward_dir) :
                                                           float3(0.0f, 1.0f, 0.0f);
  float3 world_up = (fabsf(fwd.z) > 0.98f) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
  float3 right = math::normalize(math::cross(fwd, world_up));
  float3 up = math::cross(right, fwd);

  float4x4 ob_to_world = float4x4::identity();
  ob_to_world.x_axis() = right;
  ob_to_world.y_axis() = up;
  ob_to_world.z_axis() = -fwd;
  ob_to_world.location() = origin;
  return math::invert(ob_to_world);
}

void PortalModule::init()
{
  enabled_ = false;
  if (inst_.depsgraph != nullptr && !inst_.is_baking()) {
    DEGObjectIterSettings deg_iter_settings = {nullptr};
    deg_iter_settings.depsgraph = inst_.depsgraph;
    deg_iter_settings.flags = DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY |
                              DEG_ITER_OBJECT_FLAG_LINKED_VIA_SET;
    DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, ob) {
      if (ob->portal_target != nullptr) {
        enabled_ = true;
        break;
      }
      for (int i = 0; i < ob->totcol; i++) {
        const blender::Material *ma = BKE_object_material_get_eval(ob, i + 1);
        if (material_has_ray_portal_node(ma)) {
          enabled_ = true;
          break;
        }
      }
      if (enabled_) {
        break;
      }
    }
    DEG_OBJECT_ITER_END;
  }

  for (int i = 0; i < PORTAL_MAX; i++) {
    dummy_resources.dummy_portal_buf_[i].layer_id = -1;
    dummy_resources.dummy_portal_buf_[i].source_resource_id = 0u;
    dummy_resources.dummy_portal_buf_[i].world_to_clip = float4x4::identity();
  }
  dummy_resources.dummy_portal_buf_.push_update();
  dummy_resources.dummy_radiance_tx_.ensure_2d_array(
      gpu::TextureFormat::UFLOAT_11_11_10,
      int2(1),
      PORTAL_MAX,
      GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_ATTACHMENT);
  dummy_resources.dummy_radiance_tx_.clear(float4(0.0f));

  for (int i = 0; i < PORTAL_MAX; i++) {
    portal_buf_[i].layer_id = -1;
    portal_buf_[i].source_resource_id = 0u;
    portal_buf_[i].world_to_clip = float4x4::identity();
  }
  portal_buf_.push_update();
  radiance_tx_[0].ensure_2d_array(
      gpu::TextureFormat::UFLOAT_11_11_10, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ);
  radiance_tx_[1].ensure_2d_array(
      gpu::TextureFormat::UFLOAT_11_11_10, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ);
  depth_tx_.ensure_2d_array(
      gpu::TextureFormat::SFLOAT_32_DEPTH, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ);
  final_read_tx_ = radiance_tx_[0];
  capture_resources.portal_buf_ptr_ = &portal_buf_;
  capture_resources.capture_read_tx_ = dummy_resources.dummy_radiance_tx_;
}

void PortalModule::begin_sync()
{
  portals_.clear();
}

void PortalModule::sync_object(const ObjectHandle &ob_handle, Span<Material *> materials)
{
  if (!enabled_ || portals_.size() >= PORTAL_MAX) {
    return;
  }

  Object *ob = ob_handle.object;
  bool uses_portal_node = false;
  float3 mat_pos(0.0f);
  float3 mat_dir(0.0f);

  for (const Material *mat : materials) {
    if (mat == nullptr || mat->shading.gpumat == nullptr) {
      continue;
    }
    if (GPU_material_flag_get(mat->shading.gpumat, GPU_MATFLAG_RAY_PORTAL)) {
      uses_portal_node = true;
      const blender::Material *bl_mat = GPU_material_get_material(mat->shading.gpumat);
      extract_portal_sockets(bl_mat, mat_pos, mat_dir);
      break;
    }
  }

  if (ob->portal_target == nullptr && !uses_portal_node) {
    return;
  }

  PortalEntry entry{};
  entry.source_resource_id = ob_handle.res_handle.index();

  const int2 extent = math::max(int2(1), math::min(inst_.film.render_extent_get(), int2(1024)));

  if (ob->portal_target != nullptr) {
    Object *target = ob->portal_target;
    entry.viewmat = math::invert(target->object_to_world());
    entry.origin = target->object_to_world().location();
    entry.forward = -float3(target->object_to_world().z_axis());

    CameraParams params;
    BKE_camera_params_init(&params);
    if (target->type == OB_CAMERA) {
      BKE_camera_params_from_object(&params, target);
    }
    if (ob->portal_fov_scale != 1.0f && params.lens > 0.0f) {
      params.lens /= math::max(ob->portal_fov_scale, 0.05f);
    }
    BKE_camera_params_compute_viewplane(&params, extent.x, extent.y, 1.0f, 1.0f);
    BKE_camera_params_compute_matrix(&params);
    entry.winmat = float4x4(params.winmat);
  }
  else {
    float3 fallback_dir = math::length_squared(mat_dir) > 1e-6f ?
                              math::normalize(mat_dir) :
                              float3(ob_handle.object_to_world(0).z_axis());
    entry.origin = mat_pos;
    entry.forward = fallback_dir;
    entry.viewmat = look_at_viewmat(entry.origin, entry.forward);

    CameraParams params;
    BKE_camera_params_init(&params);
    BKE_camera_params_compute_viewplane(&params, extent.x, extent.y, 1.0f, 1.0f);
    BKE_camera_params_compute_matrix(&params);
    entry.winmat = float4x4(params.winmat);
  }

  portals_.append(entry);
}

void PortalModule::end_sync()
{
  if (!enabled_ && !portals_.is_empty()) {
    DRW_viewport_request_redraw();
  }
}

void PortalModule::set_view(const draw::View & /*main_view*/, int2 main_view_extent)
{
  for (int i = 0; i < PORTAL_MAX; i++) {
    portal_buf_[i].layer_id = -1;
    portal_buf_[i].source_resource_id = 0u;
  }

  capture_resources.portal_buf_ptr_ = &portal_buf_;

  if (!enabled_ || portals_.is_empty() || !inst_.do_planar_probe_sync()) {
    portal_buf_.push_update();
    final_read_tx_ = radiance_tx_[0];
    capture_resources.capture_read_tx_ = dummy_resources.dummy_radiance_tx_;
    return;
  }

  const int2 extent = math::max(int2(1), math::min(main_view_extent, int2(1024)));
  const int layer_count = int(portals_.size());
  const int max_bounces = math::clamp(inst_.scene->eevee.portal_max_bounces, 1, 8);
  const gpu::TextureFormat depth_format = gpu::TextureFormat::SFLOAT_32_DEPTH;

  inst_.render_buffers.acquire(extent, depth_format);
  eGPUTextureUsage usage = GPU_TEXTURE_USAGE_ATTACHMENT | GPU_TEXTURE_USAGE_SHADER_READ;
  radiance_tx_[0].ensure_2d_array(
      gpu::TextureFormat::UFLOAT_11_11_10, extent, layer_count, usage);
  if (max_bounces > 1) {
    radiance_tx_[1].ensure_2d_array(
        gpu::TextureFormat::UFLOAT_11_11_10, extent, layer_count, usage);
  }
  depth_tx_.ensure_2d_array(depth_format, extent, layer_count, usage);
  depth_tx_.ensure_layer_views();

  /* Disable world clipping plane used by planar reflections during portal camera capture.
   * Note: `eevee_surf_depth.bsl.hh` discards fragments where `dot(clip_plane, float4(P, 1)) > 0`.
   * Using `(0, 0, 0, -1)` ensures `clip_distance == -1.0 < 0` so no geometry is clipped. */
  inst_.planar_probes.world_clip_buf_.plane = float4(0.0f, 0.0f, 0.0f, -1.0f);
  inst_.planar_probes.world_clip_buf_.push_update();

  /* Populate portal descriptor buffer and sync views once for all nested bounces. */
  for (int layer_id : portals_.index_range()) {
    const PortalEntry &entry = portals_[layer_id];
    PortalResources &res = resources_[layer_id];

    PortalData &pd = portal_buf_[layer_id];
    pd.world_to_clip = entry.winmat * entry.viewmat;
    pd.origin = entry.origin;
    pd.layer_id = layer_id;
    pd.forward = entry.forward;
    pd.source_resource_id = entry.source_resource_id;

    res.view.sync(entry.viewmat, entry.winmat);
    DRW_gsplat_ensure_radiance(*inst_.manager, res.view);
  }
  portal_buf_.push_update();

  GBuffer &gbuf = inst_.gbuffer;
  RenderBuffers &rbufs = inst_.render_buffers;
  const bool with_raycast = inst_.pipelines.has_raycast;

  /* Ping-pong iterative capture: bounce 0 renders the innermost level (portal screens black),
   * each subsequent bounce samples the previous bounce's texture array without read/write hazards. */
  for (int bounce = 0; bounce < max_bounces; bounce++) {
    const int write_idx = bounce & 1;
    const int read_idx = (bounce + 1) & 1;
    Texture &write_radiance_tx = radiance_tx_[write_idx];

    if (bounce == 0) {
      capture_resources.capture_read_tx_ = dummy_resources.dummy_radiance_tx_;
    }
    else {
      GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
      capture_resources.capture_read_tx_ = radiance_tx_[read_idx];
    }

    for (int layer_id : portals_.index_range()) {
      PortalResources &res = resources_[layer_id];

      res.prepass_fb.ensure(
          GPU_ATTACHMENT_TEXTURE_LAYER(depth_tx_, layer_id),
          with_raycast ? GPU_ATTACHMENT_TEXTURE(rbufs.prepass_normal_tx) : GPU_ATTACHMENT_NONE,
          with_raycast ? GPU_ATTACHMENT_TEXTURE(rbufs.object_id_tx) : GPU_ATTACHMENT_NONE,
          GPU_ATTACHMENT_NONE);

      if (with_raycast) {
        rbufs.object_id_tx.clear(uint4(0));
        rbufs.prepass_normal_tx.clear(float4(0.0f));
      }

      gbuf.acquire(extent,
                   inst_.pipelines.deferred.header_layer_count(),
                   inst_.pipelines.deferred.closure_layer_count(),
                   inst_.pipelines.deferred.normal_layer_count());

      res.combined_fb.ensure(GPU_ATTACHMENT_TEXTURE_LAYER(depth_tx_, layer_id),
                             GPU_ATTACHMENT_TEXTURE_LAYER(write_radiance_tx, layer_id));

      res.gbuffer_fb.ensure(GPU_ATTACHMENT_TEXTURE_LAYER(depth_tx_, layer_id),
                            GPU_ATTACHMENT_TEXTURE_LAYER(write_radiance_tx, layer_id),
                            GPU_ATTACHMENT_TEXTURE_LAYER(gbuf.header_tx.layer_view(0), 0),
                            GPU_ATTACHMENT_TEXTURE_LAYER(gbuf.normal_tx.layer_view(0), 0),
                            GPU_ATTACHMENT_TEXTURE_LAYER(gbuf.closure_tx.layer_view(0), 0),
                            GPU_ATTACHMENT_TEXTURE_LAYER(gbuf.closure_tx.layer_view(1), 0));

      GPU_framebuffer_bind(res.combined_fb);
      GPU_framebuffer_clear_color(res.combined_fb, {0.0f, 0.0f, 0.0f, 1.0f});

      inst_.pipelines.planar.render(res.view,
                                    depth_tx_.layer_view(layer_id),
                                    res.prepass_fb,
                                    res.gbuffer_fb,
                                    res.combined_fb,
                                    extent);
      inst_.pipelines.background.render(res.view, res.combined_fb);
    }
  }

  gbuf.release();
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);

  const int final_idx = (max_bounces - 1) & 1;
  final_read_tx_ = radiance_tx_[final_idx];
  /* Expose final bounce to subsequent planar reflection probes. */
  capture_resources.capture_read_tx_ = final_read_tx_;
}

}  // namespace blender::eevee
