/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "DRW_cycles_dof.hh"

#include "BKE_camera.h"
#include "BLI_math_matrix.hh"
#include "DNA_camera_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "GPU_framebuffer.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "draw_context_private.hh"
#include "draw_manager.hh"
#include "draw_view.hh"

#include "eevee_instance.hh"

#include <memory>

namespace blender::eevee {

static float4x4 cycles_dof_crop_matrix(const int2 &tile_offset,
                                       const int2 &tile_size,
                                       const int2 &viewport_size)
{
  if (tile_size.x <= 0 || tile_size.y <= 0 || viewport_size.x <= 0 || viewport_size.y <= 0) {
    return float4x4::identity();
  }
  const float2 scale = float2(viewport_size) / float2(tile_size);
  const float2 center_ndc = ((float2(tile_offset) + 0.5f * float2(tile_size)) /
                             float2(viewport_size)) *
                                2.0f -
                            float2(1.0f);
  float4x4 crop = float4x4::identity();
  crop[0][0] = scale.x;
  crop[1][1] = scale.y;
  crop[3][0] = -center_ndc.x * scale.x;
  crop[3][1] = -center_ndc.y * scale.y;
  return crop;
}

bool Instance::render_cycles_post_dof(const CyclesEEVEEDOFParams &params)
{
  const DRWContext *ctx = DRW_context_get();
  draw::Manager *mgr = DRW_manager_get();
  if (ctx == nullptr || mgr == nullptr || params.scene == nullptr ||
      params.camera_object == nullptr || params.camera_object->type != OB_CAMERA ||
      params.input_color_tx == nullptr || params.linear_depth_tx == nullptr ||
      params.output_color_tx == nullptr)
  {
    return false;
  }

  const int2 color_extent = {GPU_texture_width(params.input_color_tx),
                             GPU_texture_height(params.input_color_tx)};
  const int2 depth_extent = {GPU_texture_width(params.linear_depth_tx),
                             GPU_texture_height(params.linear_depth_tx)};
  const int2 out_extent = {GPU_texture_width(params.output_color_tx),
                           GPU_texture_height(params.output_color_tx)};

  if (color_extent.x <= 1 || color_extent.y <= 1 || color_extent != depth_extent ||
      color_extent != out_extent)
  {
    return false;
  }

  const blender::Camera *b_cam = reinterpret_cast<const blender::Camera *>(
      params.camera_object->data);
  if (b_cam == nullptr || (b_cam->dof.flag & CAM_DOF_ENABLED) == 0 || b_cam->type == CAM_PANO) {
    return false;
  }

  /* Save active GPU state so caller's viewport framebuffer and blend state remain untouched. */
  gpu::FrameBuffer *prev_fb = GPU_framebuffer_active_get();
  const GPUBlend prev_blend = GPU_blend_get();

  this->draw_ctx = ctx;
  this->manager = mgr;
  this->depsgraph = params.depsgraph ? params.depsgraph : ctx->depsgraph;
  this->scene = params.scene;
  this->view_layer = ctx->view_layer;
  this->camera_orig_object = params.camera_object;
  this->camera_eval_object = params.camera_object;
  this->drw_view = nullptr;
  this->v3d = ctx->v3d;
  this->rv3d = ctx->rv3d;
  this->render = nullptr;
  this->render_layer = nullptr;
  this->debug_mode = DEBUG_NONE;
  this->is_viewport_compositor_used = false;
  this->use_surfaces = false;
  this->use_curves = false;
  this->use_volumes = false;
  this->is_light_bake = false;

  /* Deterministic sampling state (prevents playback random-seed jitter). */
  sampling.init(this->scene);
  sampling.reset();

  /* Configure film extent to exact input texture dimensions (zero pixel jitter). */
  rcti tex_rect{0, color_extent.x, 0, color_extent.y};
  film.init(color_extent, &tex_rect);

  /* Must step after `film.init()` so `film.scaling_factor_get()` is initialized (>= 1). */
  sampling.step();

  /* Build exact projection matrix cropped to Cycles' active viewport tile so zooming the 3D
   * viewport keeps bokeh physical size 100% consistent with the scene. */
  draw::View &default_view = draw::View::default_get();
  float4x4 viewmat = default_view.viewmat();
  float4x4 winmat = default_view.winmat();
  if (params.tile_offset != int2(0) || params.tile_size != params.viewport_size) {
    winmat = cycles_dof_crop_matrix(params.tile_offset, params.tile_size, params.viewport_size) *
             winmat;
  }

  /* Populate EEVEE CameraData directly for DepthOfField CoC and projection math. */
  camera.init();
  CameraData &cam_data = uniform_data.data.camera;
  cam_data.type = (b_cam->type == CAM_ORTHO) ? CAMERA_ORTHO : CAMERA_PERSP;
  cam_data.viewmat = viewmat;
  cam_data.viewinv = math::invert(viewmat);
  cam_data.winmat = winmat;
  cam_data.wininv = math::invert(winmat);
  cam_data.persmat = winmat * viewmat;
  cam_data.persinv = math::invert(cam_data.persmat);
  cam_data.shading_viewmat = viewmat;
  cam_data.shading_viewinv = cam_data.viewinv;
  cam_data.clip_near = b_cam->clip_start;
  cam_data.clip_far = b_cam->clip_end;
  cam_data.uv_scale = float2(1.0f);
  cam_data.uv_bias = float2(0.0f);
  cam_data.initialized = true;

  /* Ensure VelocityModule camera UBOs bound by `stabilize_ps_` are valid & updated. */
  *velocity.camera_steps[STEP_CURRENT] = cam_data;
  *velocity.camera_steps[STEP_PREVIOUS] = cam_data;
  velocity.camera_steps[STEP_CURRENT]->push_update();
  velocity.camera_steps[STEP_PREVIOUS]->push_update();

  /* Use native EEVEE `scene->eevee.bokeh_max_size` scaled only by progressive divider. */
  const float res_scale = (params.tile_size.x > 0) ?
                              (float(color_extent.x) / float(params.tile_size.x)) :
                              1.0f;

  depth_of_field.init();
  depth_of_field.set_external_postfx_scale(res_scale);
  depth_of_field.sync();

  bool ok = false;
  if (depth_of_field.postfx_enabled()) {
    draw::View dof_view("CyclesEEVEEDOFView");
    dof_view.sync(viewmat, winmat);
    ok = depth_of_field.render_post_denoise(
        dof_view, params.input_color_tx, params.linear_depth_tx, params.output_color_tx);
  }

  /* Restore caller GPU state. */
  if (prev_fb != nullptr) {
    GPU_framebuffer_bind(prev_fb);
  }
  GPU_blend(prev_blend);
  return ok;
}

}  // namespace blender::eevee

namespace blender {

struct CyclesEEVEEDOFHandle {
  std::unique_ptr<eevee::Instance> inst;
};

CyclesEEVEEDOFHandle *DRW_eevee_cycles_dof_create()
{
  auto *handle = new CyclesEEVEEDOFHandle();
  handle->inst = std::make_unique<eevee::Instance>();
  return handle;
}

bool DRW_eevee_cycles_dof_apply(CyclesEEVEEDOFHandle *handle, const CyclesEEVEEDOFParams &params)
{
  if (handle == nullptr || !handle->inst) {
    return false;
  }
  return handle->inst->render_cycles_post_dof(params);
}

void DRW_eevee_cycles_dof_free(CyclesEEVEEDOFHandle *handle)
{
  delete handle;
}

}  // namespace blender
