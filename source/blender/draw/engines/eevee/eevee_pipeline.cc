/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shading passes contain draw-calls specific to shading pipelines.
 * They are to be shared across views.
 * This file is only for shading passes. Other passes are declared in their own module.
 */

#include "BLI_bounds.hh"
#include "GPU_capabilities.hh"

#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include "engines/eevee_hwrt/hwrt_options.hh"
#include "BLI_path_utils.hh"
#include <cstdio>
#include "eevee_pipeline.hh"

#include "BKE_global.hh"
#include "eevee_shadow.hh"

#include "GPU_context.hh"
#include "GPU_debug.hh"
#include "GPU_pipeline_warmup.hh"

#include "draw_common.hh"

namespace blender::eevee {

/* -------------------------------------------------------------------- */
/** \name World Pipeline
 *
 * Used to draw background.
 * \{ */

void BackgroundPipeline::sync(GPUMaterial *gpumat,
                              const float background_opacity,
                              const float background_blur)
{
  Manager &manager = *inst_.manager;
  RenderBuffers &rbufs = inst_.render_buffers;

  clear_ps_.init();
  clear_ps_.state_set(DRW_STATE_WRITE_COLOR);
  clear_ps_.shader_set(inst_.shaders.static_shader_get(RENDERPASS_CLEAR));
  /* RenderPasses & AOVs. Cleared by background (even if bad practice). */
  clear_ps_.bind_image("rp_color_img", &rbufs.rp_color_tx);
  clear_ps_.bind_image("rp_value_img", &rbufs.rp_value_tx);
  clear_ps_.bind_image("rp_cryptomatte_img", &rbufs.cryptomatte_tx);
  /* Required by validation layers. */
  clear_ps_.bind_resources(inst_.cryptomatte);
  clear_ps_.bind_resources(inst_.uniform_data);
  clear_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  /* To allow opaque pass rendering over it. */
  clear_ps_.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);

  world_ps_.init();
  world_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_CLIP_CONTROL_UNIT_RANGE |
                      DRW_STATE_DEPTH_EQUAL);
  world_ps_.material_set(manager, gpumat, false, inst_.anisotropic_filtering);
  world_ps_.push_constant("world_opacity_fade", background_opacity);
  world_ps_.push_constant("world_background_blur", square_f(background_blur));
  SphereProbeData &world_data = *static_cast<SphereProbeData *>(&inst_.light_probes.world_sphere_);
  world_ps_.push_constant("world_coord_packed", reinterpret_cast<int4 *>(&world_data.atlas_coord));
  world_ps_.bind_texture("utility_tx", inst_.pipelines.utility_tx);
  /* RenderPasses & AOVs. */
  world_ps_.bind_image("rp_color_img", &rbufs.rp_color_tx);
  world_ps_.bind_image("rp_value_img", &rbufs.rp_value_tx);
  world_ps_.bind_image("rp_cryptomatte_img", &rbufs.cryptomatte_tx);
  /* Required by validation layers. */
  world_ps_.bind_resources(inst_.cryptomatte);
  world_ps_.bind_resources(inst_.uniform_data);
  world_ps_.bind_resources(inst_.sampling);
  world_ps_.bind_resources(inst_.sphere_probes);
  world_ps_.bind_resources(inst_.volume_probes);
  world_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  /* To allow opaque pass rendering over it. */
  world_ps_.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
}

void BackgroundPipeline::clear(View &view)
{
  inst_.manager->submit(clear_ps_, view);
}

void BackgroundPipeline::render(View &view, Framebuffer &combined_fb)
{
  GPU_framebuffer_bind(combined_fb);
  inst_.manager->submit(world_ps_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name World Probe Pipeline
 * \{ */

void WorldPipeline::sync(GPUMaterial *gpumat)
{
  const int2 extent(1);
  constexpr eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_WRITE |
                                     GPU_TEXTURE_USAGE_SHADER_READ;
  dummy_cryptomatte_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_32_32_32_32, extent, usage);
  dummy_renderpass_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16_16_16_16, extent, usage);
  dummy_aov_color_tx_.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16, extent, 1, usage);
  dummy_aov_value_tx_.ensure_2d_array(gpu::TextureFormat::SFLOAT_16, extent, 1, usage);

  PassSimple &pass = cubemap_face_ps_;
  pass.init();
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_DEPTH_ALWAYS);

  Manager &manager = *inst_.manager;
  pass.material_set(manager, gpumat, false, inst_.anisotropic_filtering);
  pass.push_constant("world_opacity_fade", 1.0f);
  pass.push_constant("world_background_blur", 0.0f);
  pass.push_constant("world_coord_packed", int4(0.0f));
  pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
  pass.bind_image("rp_normal_img", dummy_renderpass_tx_);
  pass.bind_image("rp_light_img", dummy_renderpass_tx_);
  pass.bind_image("rp_diffuse_color_img", dummy_renderpass_tx_);
  pass.bind_image("rp_specular_color_img", dummy_renderpass_tx_);
  pass.bind_image("rp_emission_img", dummy_renderpass_tx_);
  pass.bind_image("rp_cryptomatte_img", dummy_cryptomatte_tx_);
  pass.bind_image("rp_color_img", dummy_aov_color_tx_);
  pass.bind_image("rp_value_img", dummy_aov_value_tx_);
  pass.bind_image("aov_color_img", dummy_aov_color_tx_);
  pass.bind_image("aov_value_img", dummy_aov_value_tx_);
  pass.bind_ssbo("aov_buf", &inst_.film.aovs_info);
  /* Required by validation layers. */
  pass.bind_resources(inst_.cryptomatte);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_resources(inst_.sampling);
  pass.bind_resources(inst_.sphere_probes);
  pass.bind_resources(inst_.volume_probes);
  pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);

  /* Split the rendering of the world in two passes. */
  use_lightpath_node_ = GPU_material_flag_get(gpumat, GPU_MATFLAG_IS_DIFFUSE_OR_GLOSSY_RAY_FLAG);
}

void WorldPipeline::render(View &view)
{
  inst_.manager->submit(cubemap_face_ps_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name World Volume Pipeline
 *
 * \{ */

void WorldVolumePipeline::sync(GPUMaterial *gpumat)
{
  is_valid_ = (gpumat != nullptr) && (GPU_material_status(gpumat) == GPU_MAT_SUCCESS) &&
              GPU_material_has_volume_output(gpumat);
  if (!is_valid_) {
    /* Skip if the material has not compiled yet. */
    return;
  }

  world_ps_.init();
  world_ps_.state_set(DRW_STATE_WRITE_COLOR);
  world_ps_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
  world_ps_.bind_resources(inst_.uniform_data);
  world_ps_.bind_resources(inst_.volume.properties);
  world_ps_.bind_resources(inst_.sampling);

  world_ps_.material_set(*inst_.manager, gpumat, false, inst_.anisotropic_filtering);
  /* Bind correct dummy texture for attributes defaults. */
  PassSimple::Sub *sub = volume_sub_pass(world_ps_, nullptr, nullptr, gpumat);

  is_valid_ = (sub != nullptr);
  if (is_valid_) {
    world_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
    /* Sync with object property pass. */
    world_ps_.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
}

void WorldVolumePipeline::render(View &view)
{
  if (!is_valid_) {
    /* Clear the properties buffer instead of rendering if there is no valid shader. */
    inst_.volume.prop_scattering_tx_.clear(float4(0.0f));
    inst_.volume.prop_extinction_tx_.clear(float4(0.0f));
    inst_.volume.prop_emission_tx_.clear(float4(0.0f));
    inst_.volume.prop_phase_tx_.clear(float4(0.0f));
    inst_.volume.prop_phase_weight_tx_.clear(float4(0.0f));
    return;
  }

  inst_.manager->submit(world_ps_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Shadow Pipeline
 *
 * \{ */

void ShadowPipeline::sync()
{
  render_ps_.init();

  {
    DRWState state = DRW_STATE_WRITE_DEPTH | DRW_STATE_DEPTH_LESS;

    draw::PassMain::Sub &pass = render_ps_.sub("Shadow.Surface");
    pass.state_set(state);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_ssbo(SHADOW_RENDER_VIEW_BUF_SLOT, &inst_.shadows.render_view_binding_);
    pass.bind_image(SHADOW_ATLAS_IMG_SLOT, &inst_.shadows.atlas_tx_);
    pass.bind_ssbo(SHADOW_RENDER_MAP_BUF_SLOT, &inst_.shadows.render_map_binding_);
    pass.bind_ssbo(SHADOW_PAGE_INFO_SLOT, &inst_.shadows.page_info_binding_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    surface_double_sided_ps_ = &pass.sub("Shadow.Surface.Double-Sided");
    surface_single_sided_ps_ = &pass.sub("Shadow.Surface.Single-Sided");
    surface_single_sided_ps_->state_set(state | DRW_STATE_CULL_BACK);
  }
}

PassMain::Sub *ShadowPipeline::surface_material_add(blender::Material *material,
                                                    GPUMaterial *gpumat)
{
  PassMain::Sub *pass = (material->blend_flag & MA_BL_CULL_BACKFACE_SHADOW) ?
                            surface_single_sided_ps_ :
                            surface_double_sided_ps_;
  return &pass->sub(GPU_material_get_name(gpumat));
}

void ShadowPipeline::render(View &view)
{
  if (auto *meter = offline_schedule(inst_); meter && meter->trace && !render_ps_.is_empty()) {
    inst_.manager->ensure_visibility(view);
    inst_.manager->generate_commands(render_ps_, view);
    meter->mark(meter->packet ? "V2.Surface" : "V1.Surface");
    inst_.manager->submit_only(render_ps_, view);
    return;
  }
  inst_.manager->submit(render_ps_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Prepass
 *
 * Helper class for handling prepasses in Forward and Deferred pipelines.
 * \{ */

void Prepass::init(DRWState extra_state,
                   bool supports_motion_vectors,
                   bool supports_raycast_visibility,
                   FunctionRef<void(PassMain &pass)> pass_setup_cb)
{
  common_state_ = DRW_STATE_WRITE_DEPTH | DRW_STATE_CLIP_CONTROL_UNIT_RANGE |
                  inst_.film.depth.test_state | extra_state;
  supports_motion_vectors_ = supports_motion_vectors;
  supports_raycast_visibility_ = supports_raycast_visibility;

  pass_.init();
  /* Common resources. */
  pass_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
  pass_.bind_resources(inst_.uniform_data);
  pass_.bind_resources(inst_.velocity);
  pass_.bind_resources(inst_.sampling);
  pass_.bind_resources(inst_.portals.dummy_resources);
  if (pass_setup_cb) {
    pass_setup_cb(pass_);
  }

  static constexpr const char
      *subpass_names[2 /*hide from raycast*/][2 /*double sided*/][2 /*moving*/][2 /*write id*/] = {
          {{{"SingleSided.Static", "SingleSided.Static.ID"},
            {"SingleSided.Moving", "SingleSided.Moving.ID"}},
           {{"DoubleSided.Static", "DoubleSided.Static.ID"},
            {"DoubleSided.Moving", "DoubleSided.Moving.ID"}}},
          {{{"HideFromRaycast.SingleSided.Static", ""},
            {"HideFromRaycast.SingleSided.Moving", ""}},
           {{"HideFromRaycast.DoubleSided.Static", ""},
            {"HideFromRaycast.DoubleSided.Moving", ""}}}};

  for (bool hide_from_raycast : {false, true}) {
    for (bool double_sided : {false, true}) {
      for (bool moving : {false, true}) {
        for (bool write_id : {false, true}) {
          PassMain::Sub *&sub = subs_[hide_from_raycast][double_sided][moving][write_id];
          PassMain::Sub *&setup_sub =
              setup_subs_[hide_from_raycast][double_sided][moving][write_id];
          if ((hide_from_raycast && write_id) || (!supports_motion_vectors && moving) ||
              (!supports_raycast_visibility && !hide_from_raycast))
          {
            /* Never needed.
             * Object IDs are only used for checking raycast self-hits.
             * If the pipeline doesn't support motion vectors, Prepass::add should always be called
             * with has_motion == false.
             * If the pipeline doesn't support raycast visibility, Prepass::add should always be
             * called with hide_from_raycast == true. */
            sub = nullptr;
            setup_sub = nullptr;
            continue;
          }
          sub = &pass_.sub(subpass_names[hide_from_raycast][double_sided][moving][write_id]);
          setup_sub = &sub->sub("Setup");
        }
      }
    }
  }

  dummy_raycast_depth_tx_.ensure_2d(RenderBuffers::depth_format, int2(1));
  dummy_raycast_id_tx_.ensure_2d(RenderBuffers::object_id_format, int2(1));
  dummy_raycast_normal_tx_.ensure_2d(RenderBuffers::prepass_normal_format, int2(1));
}

PassMain::Sub *Prepass::add(blender::Material *blender_mat,
                            GPUMaterial *gpumat,
                            bool has_motion,
                            bool hide_from_raycast)
{
  const bool double_sided = !(blender_mat->blend_flag & MA_BL_CULL_BACKFACE);
  const bool has_raycast = GPU_material_flag_get(gpumat, GPU_MATFLAG_RAYCAST);
  const bool write_id = has_raycast && !hide_from_raycast;

  PassMain::Sub &sub = subs_[hide_from_raycast][double_sided][has_motion][write_id]->sub(
      GPU_material_get_name(gpumat));
  if (has_raycast) {
    /* NOTE: Bound per subpass since material textures could override these slots. */
    sub.bind_texture(RAYCAST_DEPTH_TEX_SLOT,
                     hide_from_raycast ? &inst_.render_buffers.raycast_depth_tx :
                                         &dummy_raycast_depth_tx_);
    sub.bind_texture(OBJECT_ID_TEX_SLOT,
                     hide_from_raycast ? &inst_.render_buffers.object_id_tx :
                                         &dummy_raycast_id_tx_);
    sub.bind_texture(PREPASS_NORMAL_TEX_SLOT,
                     hide_from_raycast ? &inst_.render_buffers.prepass_normal_tx :
                                         &dummy_raycast_normal_tx_);
  }
  return &sub;
}

void Prepass::end_sync()
{
  const bool has_raycast = inst_.pipelines.has_raycast;

  for (bool hide_from_raycast : {false, true}) {
    for (bool double_sided : {false, true}) {
      for (bool moving : {false, true}) {
        for (bool write_id : {false, true}) {
          PassMain::Sub *sub = setup_subs_[hide_from_raycast][double_sided][moving][write_id];
          if (!sub) {
            continue;
          }
          const bool write_raycast = has_raycast && !hide_from_raycast;
          const bool read_raycast = has_raycast && hide_from_raycast;
          const bool write_motion = supports_motion_vectors_ && moving;
          DRWState state = common_state_;
          SET_FLAG_FROM_TEST(state, !double_sided, DRW_STATE_CULL_BACK);
          SET_FLAG_FROM_TEST(state, write_raycast || write_motion, DRW_STATE_WRITE_COLOR);
          sub->state_set(state);
          sub->subpass_transition(
              GPU_ATTACHMENT_WRITE,
              {write_raycast ?
                   GPU_ATTACHMENT_WRITE :
                   (read_raycast ? GPU_ATTACHMENT_READ : GPU_ATTACHMENT_IGNORE), /* normal */
               (write_raycast && write_id) ?
                   GPU_ATTACHMENT_WRITE :
                   (read_raycast ? GPU_ATTACHMENT_READ : GPU_ATTACHMENT_IGNORE),
               write_motion ? GPU_ATTACHMENT_WRITE : GPU_ATTACHMENT_IGNORE});
        }
      }
    }
  }

  if (supports_raycast_visibility_) {
    /* First Raycast-visible Subpass. */
    setup_subs_[false][false][false][false]->bind_ubo(PIPELINE_BUF_SLOT, &pipeline_buf_copy_);
  }
  /* First HideFromRaycast Subpass. */
  setup_subs_[true][false][false][false]->bind_ubo(PIPELINE_BUF_SLOT,
                                                   &pipeline_buf_copy_hide_from_raycast_);

  if (has_raycast && supports_raycast_visibility_) {
    setup_subs_[true][false][false][false]->texture_copy(&fb_depth_tx_,
                                                         &inst_.render_buffers.raycast_depth_tx);
  }
}

void Prepass::render(View &view, gpu::Texture *fb_depth_tx, bool can_raycast)
{
  *pipeline_buf_copy_.data() = *inst_.uniform_data.pipeline.data();
  pipeline_buf_copy_.can_raycast = false;
  pipeline_buf_copy_.push_update();

  *pipeline_buf_copy_hide_from_raycast_.data() = *inst_.uniform_data.pipeline.data();
  pipeline_buf_copy_hide_from_raycast_.can_raycast = can_raycast;
  pipeline_buf_copy_hide_from_raycast_.push_update();

  fb_depth_tx_ = fb_depth_tx;

  inst_.manager->submit(pass_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Forward Pass
 *
 * NPR materials (using Closure to RGBA) or material using ALPHA_BLEND.
 * \{ */

void ForwardPipeline::sync()
{
  camera_forward_ = inst_.camera.forward();
  has_opaque_ = false;
  has_transparent_ = false;
  has_colored_transparency_ = false;
  has_holdout_ = false;

  prepass_.init({}, true, false);

  {
    opaque_ps_.init();

    {
      /* Common resources. */
      opaque_ps_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);

      opaque_ps_.bind_resources(inst_.uniform_data);
      opaque_ps_.bind_resources(inst_.lights);
      opaque_ps_.bind_resources(inst_.shadows);
      opaque_ps_.bind_resources(inst_.volume.result);
      opaque_ps_.bind_resources(inst_.sampling);
      opaque_ps_.bind_resources(inst_.hiz_buffer.front);
      opaque_ps_.bind_resources(inst_.volume_probes);
      opaque_ps_.bind_resources(inst_.sphere_probes);
      opaque_ps_.bind_resources(inst_.planar_probes);
      opaque_ps_.bind_resources(inst_.portals);
    }

    const DRWState state = DRW_STATE_WRITE_COLOR | DRW_STATE_CLIP_CONTROL_UNIT_RANGE |
                           DRW_STATE_DEPTH_EQUAL;

    static constexpr const char *subpass_names[2 /*Raycast*/][2 /*DoubleSided*/] = {
        {"NoRaycast.SingleSided", "NoRaycast.DoubleSided"},
        {"Raycast.SingleSided", "Raycast.DoubleSided"}};

    for (bool raycast : {false, true}) {
      for (bool double_sided : {false, true}) {
        PassMain::Sub *&pass = opaque_subpasses_[raycast][double_sided];
        pass = &opaque_ps_.sub(subpass_names[raycast][double_sided]);
        pass->state_set(double_sided ? state : (state | DRW_STATE_CULL_BACK));
        if (raycast) {
          pass->bind_texture(RAYCAST_DEPTH_TEX_SLOT, &inst_.render_buffers.raycast_depth_tx);
          pass->bind_texture(OBJECT_ID_TEX_SLOT, &inst_.render_buffers.object_id_tx);
          pass->bind_texture(PREPASS_NORMAL_TEX_SLOT, &inst_.render_buffers.prepass_normal_tx);
        }
      }
    }
  }
  {
    transparent_ps_.init();
    /* Workaround limitation of PassSortable. Use dummy pass that will be sorted first in all
     * circumstances. */
    PassMain::Sub &sub = transparent_ps_.sub("ResourceBind", -FLT_MAX);

    /* Common resources. */

    /* Textures. */
    sub.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);

    sub.bind_resources(inst_.uniform_data);
    sub.bind_resources(inst_.lights);
    sub.bind_resources(inst_.shadows);
    sub.bind_resources(inst_.volume.result);
    sub.bind_resources(inst_.sampling);
    sub.bind_resources(inst_.hiz_buffer.front);
    sub.bind_resources(inst_.volume_probes);
    sub.bind_resources(inst_.sphere_probes);
    sub.bind_resources(inst_.planar_probes);
    sub.bind_resources(inst_.portals);
  }
  {
    gpu::Shader *sh = inst_.shaders.static_shader_get(TRANSPARENCY_RESOLVE);

    resolve_ps_.init();
    resolve_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_CUSTOM);
    resolve_ps_.shader_set(sh);
    resolve_ps_.bind_texture("transparency_r_tx", &transp_buffer_.r_channel_tx);
    resolve_ps_.bind_texture("transparency_g_tx", &transp_buffer_.g_channel_tx);
    resolve_ps_.bind_texture("transparency_b_tx", &transp_buffer_.b_channel_tx);
    resolve_ps_.bind_texture("transparency_a_tx", &transp_buffer_.a_channel_tx);
    resolve_ps_.bind_image("rp_color_img", &inst_.render_buffers.rp_color_tx);
    resolve_ps_.bind_image("rp_value_img", &inst_.render_buffers.rp_value_tx);
    resolve_ps_.bind_resources(inst_.uniform_data);
    resolve_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }
}

void ForwardPipeline::end_sync()
{
  inst_.pipelines.data.use_monochromatic_transmittance = !use_colored_transparency();
  prepass_.end_sync();
}

PassMain::Sub *ForwardPipeline::prepass_opaque_add(blender::Material *blender_mat,
                                                   GPUMaterial *gpumat,
                                                   bool has_motion)
{
  BLI_assert_msg(GPU_material_flag_get(gpumat, GPU_MATFLAG_TRANSPARENT) == false,
                 "Forward Transparent should be registered directly without calling "
                 "PipelineModule::material_add()");

  /* If material is fully additive or transparent, we can skip the opaque prepass. */
  /* TODO(fclem): To skip it, we need to know if the transparent BSDF is fully white AND if there
   * is no mix shader (could do better constant folding but that's expensive). */

  has_opaque_ = true;
  return prepass_.add(blender_mat, gpumat, has_motion, true);
}

PassMain::Sub *ForwardPipeline::material_opaque_add(const Object *ob,
                                                    blender::Material *blender_mat,
                                                    GPUMaterial *gpumat)
{
  BLI_assert_msg(GPU_material_flag_get(gpumat, GPU_MATFLAG_TRANSPARENT) == false,
                 "Forward Transparent should be registered directly without calling "
                 "PipelineModule::material_add()");
  has_holdout_ |= GPU_material_flag_get(gpumat, GPU_MATFLAG_HOLDOUT) ||
                  (ob->base_flag & BASE_HOLDOUT) || (ob->visibility_flag & OB_HOLDOUT);
  PassMain::Sub *pass = get_opaque_subpass(blender_mat, gpumat);
  has_opaque_ = true;
  return &pass->sub(GPU_material_get_name(gpumat));
}

void ForwardPipeline::transparent_add(const Object *ob,
                                      const float3 &ob_location,
                                      blender::Material *blender_mat,
                                      GPUMaterial *gpumat,
                                      PassMain::Sub *&r_prepass_subpass,
                                      PassMain::Sub *&r_material_subpass)
{
  DRWState prepass_state = DRW_STATE_WRITE_DEPTH | DRW_STATE_CLIP_CONTROL_UNIT_RANGE |
                           inst_.film.depth.test_state;

  DRWState material_state = DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_TRANSPARENCY |
                            DRW_STATE_CLIP_CONTROL_UNIT_RANGE | inst_.film.depth.test_state;

  if (blender_mat->blend_flag & MA_BL_CULL_BACKFACE) {
    prepass_state |= DRW_STATE_CULL_BACK;
    material_state |= DRW_STATE_CULL_BACK;
  }

  has_transparent_ = true;
  has_colored_transparency_ |= GPU_material_flag_get(gpumat,
                                                     GPU_MATFLAG_TRANSPARENT_MAYBE_COLORED);
  has_holdout_ |= GPU_material_flag_get(gpumat, GPU_MATFLAG_HOLDOUT) ||
                  (ob->base_flag & BASE_HOLDOUT) || (ob->visibility_flag & OB_HOLDOUT);
  /* Must be checked here too,
   * since this function is not called from PipelineModule::material_add. */
  inst_.pipelines.has_raycast |= GPU_material_flag_get(gpumat, GPU_MATFLAG_RAYCAST);

  /* Must match the `use_forward_lighting && use_transparency` condition on previous_layer_hiz /
   * previous_layer_radiance. */
  const bool bind_previous_layer = GPU_material_flag_get(gpumat, GPU_MATFLAG_TRANSPARENT);

  /* Transparent needs to use one sub pass per object to support reordering.
   * NOTE: Pre-pass needs to be created first in order to be sorted first. */
  float sorting_value = math::dot(ob_location, camera_forward_);

  const bool has_raycast = GPU_material_flag_get(gpumat, GPU_MATFLAG_RAYCAST);

  /* Prepass */
  if (blender_mat->blend_flag & MA_BL_HIDE_BACKFACE) {
    PassMain::Sub *pass = &transparent_ps_.sub(GPU_material_get_name(gpumat), sorting_value);
    pass->state_set(prepass_state);
    pass->material_set(*inst_.manager, gpumat, true, inst_.anisotropic_filtering);
    inst_.rt_scene.register_fragment(*pass, gpumat);
    if (bind_previous_layer) {
      pass->bind_texture(HIZ_PREVIOUS_LAYER_TEX_SLOT, &inst_.hiz_buffer.back.ref_tx_);
      pass->bind_texture(RADIANCE_PREVIOUS_LAYER_TEX_SLOT, &inst_.render_buffers.combined_tx);
    }
    if (has_raycast) {
      pass->bind_texture(RAYCAST_DEPTH_TEX_SLOT, &inst_.render_buffers.raycast_depth_tx);
      pass->bind_texture(OBJECT_ID_TEX_SLOT, &inst_.render_buffers.object_id_tx);
      pass->bind_texture(PREPASS_NORMAL_TEX_SLOT, &inst_.render_buffers.prepass_normal_tx);
    }
    r_prepass_subpass = pass;
  }

  /* Material */
  {
    PassMain::Sub *pass = &transparent_ps_.sub(GPU_material_get_name(gpumat), sorting_value);
    pass->state_set(material_state);
    pass->material_set(*inst_.manager, gpumat, true, inst_.anisotropic_filtering);
    inst_.rt_scene.register_fragment(*pass, gpumat);
    if (bind_previous_layer) {
      pass->bind_texture(HIZ_PREVIOUS_LAYER_TEX_SLOT, &inst_.hiz_buffer.back.ref_tx_);
      pass->bind_texture(RADIANCE_PREVIOUS_LAYER_TEX_SLOT, &inst_.render_buffers.combined_tx);
    }
    if (has_raycast) {
      pass->bind_texture(RAYCAST_DEPTH_TEX_SLOT, &inst_.render_buffers.raycast_depth_tx);
      pass->bind_texture(OBJECT_ID_TEX_SLOT, &inst_.render_buffers.object_id_tx);
      pass->bind_texture(PREPASS_NORMAL_TEX_SLOT, &inst_.render_buffers.prepass_normal_tx);
    }
    r_material_subpass = pass;
  }
}

void ForwardPipeline::TransparencyBuffer::acquire(int2 extent, bool use_colored_transparency)
{
  eGPUTextureUsage usage = GPU_TEXTURE_USAGE_ATTACHMENT | GPU_TEXTURE_USAGE_SHADER_READ;

  if (!use_colored_transparency) {
    r_channel_tx.acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16_16_16, usage);
    /* Dummy texture for validation. Will not be sampled or attached. */
    g_channel_tx.acquire_2d(int2(1), gpu::TextureFormat::UNORM_8_8_8_8);
    b_channel_tx.acquire_2d(int2(1), gpu::TextureFormat::UNORM_8_8_8_8);
    a_channel_tx.acquire_2d(int2(1), gpu::TextureFormat::UNORM_8_8_8_8);
  }
  else {
    r_channel_tx.acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16, usage);
    g_channel_tx.acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16, usage);
    b_channel_tx.acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16, usage);
    a_channel_tx.acquire_2d(extent, gpu::TextureFormat::UNORM_8_8, usage);
  }
}

void ForwardPipeline::TransparencyBuffer::release()
{
  r_channel_tx.release();
  g_channel_tx.release();
  b_channel_tx.release();
  a_channel_tx.release();
}

bool ForwardPipeline::use_colored_transparency() const
{
  /* Holdout also enables transparency since it uses the 4th target. */
  return has_colored_transparency_ || has_holdout_;
}

void ForwardPipeline::render(View &view,
                             gpu::Texture *depth_tx,
                             Framebuffer &prepass_fb,
                             Framebuffer &transparent_fb,
                             Framebuffer &combined_fb,
                             int2 extent)
{
  /* We need to ensure the pipeline runs if outputting the transparent render-pass (see #154895).
   */
  if (!has_transparent_ && !has_opaque_ && inst_.render_buffers.data.transparent_id == -1) {
    return;
  }

  inst_.hiz_buffer.swap_layer();

  GPU_debug_group_begin("Forward.Opaque");

  prepass_fb.bind();
  prepass_.render(view, nullptr, true);

  inst_.hiz_buffer.set_dirty();
  inst_.hiz_buffer.update();

  /* Transparent geometry has its own conservative bounds pass. Re-tagging the entire
   * underlying opaque layer would reintroduce requests already served by ray queries. */
  const bool covered_by_bounds = inst_.wants_hwrt_shadows() &&
                                 inst_.rt_scene.shadow_coverage_complete() &&
                                 !BLI_getenv("BLENDER_HWRT_REFERENCE_VSM");
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr, "HWRTForward opaque=%d transparent=%d\n",
                 int(has_opaque_), int(has_transparent_));
  }
  const bool omit = covered_by_bounds && inst_.is_hwrt_engine &&
                    hwrt::options().map_policy(inst_.scene->hwrt.shadow_policy) == hwrt::Options::Eligible &&
                    inst_.rt_scene.fragment_complete() && !inst_.lights.hwrt_map_count() &&
                    !inst_.volume.needs_shadow_tagging() && !inst_.shadows.has_offset_requests() &&
                    inst_.debug_mode == eDebugMode::DEBUG_NONE;
  if (inst_.is_hwrt_engine && hwrt::options().stats) {
    std::fprintf(stderr, "EEVEE_RT_FORWARD skip=%d bounds=%d fragments=%d maps=%d volume=%d\n",
                 int(omit), int(covered_by_bounds), int(inst_.rt_scene.fragment_complete()),
                 inst_.lights.hwrt_map_count(), int(inst_.volume.needs_shadow_tagging()));
  }
  /* In a transparent-only forward layer no opaque prepass changed the depth.
   * Native volume requests and transparent bounds were tagged before shading.
   * Volume resolve writes color only. Never carry the
   * decision across views, samples or syncs. */
  const bool same_receivers = !inst_.is_hwrt_engine && inst_.is_image_render &&
      !inst_.is_viewport() && !inst_.is_baking() && !inst_.ddgi_active() &&
      !has_opaque_ && !inst_.pipelines.deferred.is_empty() &&
      inst_.volume.shadow_tag_mode() == 0 && !inst_.pipelines.has_raycast &&
      inst_.debug_mode == eDebugMode::DEBUG_NONE &&
      GPU_backend_get_type() == GPU_BACKEND_VULKAN && !BLI_getenv("EEVEE_NO_REUSE");
  if (BLI_getenv("EEVEE_AUDIT") && inst_.sampling.sample_index() == 1) {
    std::fprintf(stderr, "VSM reuse=%d opaque=%d transp=%d empty=%d vol=%d ray=%d\n",
                 int(same_receivers),int(has_opaque_),int(has_transparent_),
                 int(inst_.pipelines.deferred.is_empty()),int(inst_.volume.needs_shadow_tagging()),
                 int(inst_.pipelines.has_raycast));
  }
  if (!omit && !same_receivers) {
    inst_.shadows.render(view, extent, covered_by_bounds);
  }
  inst_.volume_probes.set_view(view);
  inst_.sphere_probes.set_view(view);

  transp_buffer_.acquire(extent, use_colored_transparency());

  if (!use_colored_transparency()) {
    /* NOTE: When using Vulkan this triggers a (false positive) validation warning about writing to
     * an attachment that isn't filled. The warning could be removed by adding dummy attachments,
     * recompiling the shader, etc. But it is not worth the hassle.
     *
     * VUID: Undefined-Value-ShaderOutputNotConsumed-DynamicRendering
     * MessageId: 0x46877e3e
     */
    transparent_fb.ensure(GPU_ATTACHMENT_TEXTURE(depth_tx),
                          GPU_ATTACHMENT_TEXTURE(transp_buffer_.r_channel_tx));
  }
  else {
    transparent_fb.ensure(GPU_ATTACHMENT_TEXTURE(depth_tx),
                          GPU_ATTACHMENT_TEXTURE(transp_buffer_.r_channel_tx),
                          GPU_ATTACHMENT_TEXTURE(transp_buffer_.g_channel_tx),
                          GPU_ATTACHMENT_TEXTURE(transp_buffer_.b_channel_tx),
                          GPU_ATTACHMENT_TEXTURE(transp_buffer_.a_channel_tx));
  }

  transparent_fb.bind();

  if (use_colored_transparency()) {
    /* Split channel targets. Radiance in 1st channel, transmittance in 2nd channel. */
    transparent_fb.clear_color(float4(0.0f, 1.0f, 0.0f, 0.0f));
  }
  else {
    transparent_fb.clear_color(float4(0.0f, 0.0f, 0.0f, 1.0f));
  }

  if (has_opaque_) {
    inst_.manager->submit(opaque_ps_, view);
  }

  GPU_debug_group_end();

  if (has_transparent_) {
    inst_.manager->submit(transparent_ps_, view);
  }

  combined_fb.bind();
  inst_.manager->submit(resolve_ps_, view);

  transp_buffer_.release();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deferred Layer
 * \{ */

void DeferredLayerBase::gbuffer_pass_sync(Instance &inst)
{
  gbuffer_ps_.init();
  gbuffer_ps_.subpass_transition(GPU_ATTACHMENT_WRITE,
                                 {GPU_ATTACHMENT_WRITE,
                                  GPU_ATTACHMENT_WRITE,
                                  GPU_ATTACHMENT_WRITE,
                                  GPU_ATTACHMENT_WRITE,
                                  GPU_ATTACHMENT_WRITE});
  /* G-buffer. */
  inst.gbuffer.bind_optional_layers(gbuffer_ps_);
  /* RenderPasses & AOVs. */
  gbuffer_ps_.bind_image(RBUFS_COLOR_SLOT, &inst.render_buffers.rp_color_tx);
  gbuffer_ps_.bind_image(RBUFS_VALUE_SLOT, &inst.render_buffers.rp_value_tx);
  gbuffer_ps_.bind_image(OUTLINE_COLOR_SLOT, &inst.render_buffers.outline_color_tx);
  gbuffer_ps_.bind_image(OUTLINE_INFO_SLOT, &inst.render_buffers.outline_info_tx);
  /* Cryptomatte. */
  gbuffer_ps_.bind_image(RBUFS_CRYPTOMATTE_SLOT, &inst.render_buffers.cryptomatte_tx);
  /* Storage Buffer. */
  /* Textures. */
  gbuffer_ps_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst.pipelines.utility_tx);

  gbuffer_ps_.bind_resources(inst.uniform_data);
  gbuffer_ps_.bind_resources(inst.sampling);
  gbuffer_ps_.bind_resources(inst.hiz_buffer.front);
  gbuffer_ps_.bind_resources(inst.cryptomatte);
  if (is_probe_) {
    gbuffer_ps_.bind_resources(inst.portals.capture_resources);
  }
  else {
    gbuffer_ps_.bind_resources(inst.portals);
  }

  DRWState state = DRW_STATE_WRITE_COLOR | DRW_STATE_DEPTH_EQUAL | DRW_STATE_WRITE_STENCIL |
                   DRW_STATE_CLIP_CONTROL_UNIT_RANGE | DRW_STATE_STENCIL_ALWAYS;

  static constexpr const char *subpass_names[2 /*Hybrid*/][2 /*Raycast*/][2 /*DoubleSided*/] = {
      {{"Deferred.NoRaycast.SingleSided", "Deferred.NoRaycast.DoubleSided"},
       {"Deferred.Raycast.SingleSided", "Deferred.Raycast.DoubleSided"}},
      {{"Hybrid.NoRaycast.SingleSided", "Hybrid.NoRaycast.DoubleSided"},
       {"Hybrid.Raycast.SingleSided", "Hybrid.Raycast.DoubleSided"}}};

  for (bool hybrid : {false, true}) {
    for (bool raycast : {false, true}) {
      for (bool double_sided : {false, true}) {
        PassMain::Sub *&pass = gbuffer_subpasses_[hybrid][raycast][double_sided];
        pass = &gbuffer_ps_.sub(subpass_names[hybrid][raycast][double_sided]);
        pass->state_set(double_sided ? state : (state | DRW_STATE_CULL_BACK));
        if (hybrid) {
          pass->bind_resources(inst.lights);
          pass->bind_resources(inst.shadows);
          pass->bind_resources(inst.sphere_probes);
          pass->bind_resources(inst.volume_probes);
          if (is_probe_) {
            pass->bind_resources(inst.planar_probes.dummy_resources);
          }
          else {
            pass->bind_resources(inst.planar_probes);
          }
          pass->bind_texture(HIZ_PREVIOUS_LAYER_TEX_SLOT, &inst.hiz_buffer.back.ref_tx_);
          pass->bind_texture(RADIANCE_PREVIOUS_LAYER_TEX_SLOT, &radiance_behind_tx_);
        }
        if (raycast) {
          pass->bind_texture(RAYCAST_DEPTH_TEX_SLOT, &inst.render_buffers.raycast_depth_tx);
          pass->bind_texture(OBJECT_ID_TEX_SLOT, &inst.render_buffers.object_id_tx);
          pass->bind_texture(PREPASS_NORMAL_TEX_SLOT, &inst.render_buffers.prepass_normal_tx);
        }
      }
    }
  }

  closure_bits_ = CLOSURE_NONE;
  closure_count_ = 0;
  radiance_behind_tx_ = nullptr;
}

void DeferredLayer::begin_sync()
{
  needs_amend_ = false;
  /* Make alpha hash scale sub-pixel so that it converges to a noise free image.
   * If there is motion, use pixel scale for stability. */
  bool alpha_hash_subpixel_scale = !inst_.is_viewport() || !inst_.velocity.camera_has_motion();
  inst_.pipelines.data.alpha_hash_scale = alpha_hash_subpixel_scale ? 0.1f : 1.0f;

  prepass_.init(DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_ALWAYS,
                true,
                true,
                [](PassMain &pass) { pass.state_stencil(0xFFu, 0u, 0xFFu); });

  {
    gpu::Shader *sh = inst_.shaders.static_shader_get(DEFERRED_AOV_CLEAR);
    clear_aovs_ps_.init();
    clear_aovs_ps_.shader_set(sh);
    clear_aovs_ps_.state_set(DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_EQUAL);
    clear_aovs_ps_.bind_image("rp_color_img", &inst_.render_buffers.rp_color_tx);
    clear_aovs_ps_.bind_image("rp_value_img", &inst_.render_buffers.rp_value_tx);
    clear_aovs_ps_.bind_image("rp_cryptomatte_img", &inst_.render_buffers.cryptomatte_tx);
    clear_aovs_ps_.bind_resources(inst_.cryptomatte);
    clear_aovs_ps_.bind_resources(inst_.uniform_data);
    clear_aovs_ps_.state_stencil(0xFFu, 0x0u, 0xFFu);
  }

  this->gbuffer_pass_sync(inst_);
}

bool DeferredLayer::do_merge_direct_indirect_eval(const Instance &inst)
{
  return !inst.raytracing.use_raytracing();
}

bool DeferredLayer::do_modify_radiance(const Instance &inst)
{
  return inst.sampling.use_clamp_direct() || inst.sampling.use_clamp_indirect() ||
         inst.sampling.use_direct_scale() || inst.sampling.use_indirect_scale() ||
         inst.ddgi_active() || inst.wants_hwrt_gi();
}

static int diffuse_shadow_filters(const Instance &inst)
{
  if (!(inst.settings().flag & SCE_EEVEE_SHADOW_ENABLED)) {
    return 0;
  }
  if (inst.film.rr_direct() ||
      (inst.is_hwrt_engine && hwrt::options().filter == hwrt::Options::Off)) {
    return 0;
  }
  const int flags = inst.settings().shadow_filter_flags;
  int filters = flags & (SCE_EEVEE_SHADOW_BILATERAL | SCE_EEVEE_SHADOW_ATROUS);
  /* Film accumulates static and offline samples. Only reuse shadow history in
   * interactive views with a projection that supports reprojection. */
  if (inst.is_viewport() && inst.sampling.interactive_mode() && !inst.camera.is_panoramic()) {
    filters |= flags & SCE_EEVEE_SHADOW_TEMPORAL;
  }
  return filters && inst.lights.has_soft_shadows() ? filters : 0;
}

bool DeferredLayer::do_split_direct_indirect_radiance(const Instance &inst)
{
  return do_merge_direct_indirect_eval(inst) &&
         (do_modify_radiance(inst) || inst.vbao.enabled() || inst.ddgi_active() ||
          inst.film.oidn_enabled() || diffuse_shadow_filters(inst));
}

void DeferredLayer::end_sync(bool is_first_pass,
                             bool is_last_pass,
                             bool next_layer_has_transmission,
                             gpu::PipelineWarmupBatch &warmup)
{
  prepass_.end_sync();

  const bool has_any_closure = closure_bits_ != 0;
  di_neighbors_ = 0;
  di_temporal_ = false;
  di_separate_ = false;
  hwrt_transmit_ = inst_.is_hwrt_engine &&
                   hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                   hwrt::Options::flag("BLENDER_HWRT_TRANSMISSION", true) &&
                   inst_.wants_hwrt_shadows() && inst_.lights.hwrt_shadow_count() > 0 &&
                   inst_.rt_scene.shadow_queries_ready();
  hwrt_amend_ = hwrt_transmit_ && inst_.rt_scene.shadow_coverage_complete() && needs_amend_ && inst_.lights.hwrt_map_count() == 0 &&
                hwrt::Options::flag("BLENDER_HWRT_AMEND", true) &&
                inst_.shaders.static_shader_get(HWRT_THICKNESS_AMEND) != nullptr;

  di_bound_ = false;
  use_hwrt_gi_ = is_first_pass && this == &inst_.pipelines.deferred.opaque_layer_ &&
                 (closure_bits_ & CLOSURE_DIFFUSE) &&
                 inst_.wants_hwrt_gi() && inst_.rt_scene.is_valid();
  /* We need the feedback output in case of refraction in the next pass (see #126455). */
  const bool is_layer_refracted = (next_layer_has_transmission && has_any_closure);
  const bool has_transmit_closure = (closure_bits_ & (CLOSURE_REFRACTION | CLOSURE_TRANSLUCENT));
  const bool has_reflect_closure = (closure_bits_ & (CLOSURE_REFLECTION | CLOSURE_DIFFUSE));
  const bool has_transparent_shader_to_rgba = (closure_bits_ & CLOSURE_TRANSPARENCY) &&
                                              (closure_bits_ & CLOSURE_SHADER_TO_RGBA);
  use_raytracing_ = (has_transmit_closure || has_reflect_closure) &&
                    inst_.raytracing.use_raytracing();
  /* Is the radiance split for the combined pass. Must match what the light evaluation writes:
   * either ray-tracing writes the indirect radiance, or the light-probe evaluation does. */
  use_split_radiance_ = use_raytracing_ || do_split_direct_indirect_radiance(inst_);

  /* The first pass will never have any surfaces behind it. Nothing is refracted except the
   * environment. So in this case, disable tracing and fallback to probe. */
  use_screen_transmission_ = use_raytracing_ &&
                             (has_transmit_closure || has_transparent_shader_to_rgba) &&
                             !is_first_pass;
  use_screen_reflection_ = use_raytracing_ && has_reflect_closure;

  use_feedback_output_ = (use_raytracing_ || is_layer_refracted) &&
                         (!is_last_pass || use_screen_reflection_);

  /* Clear AOVs in case previous layers wrote to them. First pass always get clear buffer because
   * of #BackgroundPipeline::clear(). */
  if (inst_.film.aovs_info.color_len > 0 && !is_first_pass) {
    clear_aovs_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }

  {
    RenderBuffersInfoData &rbuf_data = inst_.render_buffers.data;

    /* Add the stencil classification step at the end of the GBuffer pass. */
    {
      gpu::Shader *sh = inst_.shaders.static_shader_get(
          GPU_stencil_export_support() ? DEFERRED_TILE_CLASSIFY : DEFERRED_TILE_CLASSIFY_FALLBACK);
      PassMain::Sub &sub = gbuffer_ps_.sub("StencilClassify");
      sub.subpass_transition(GPU_ATTACHMENT_WRITE, /* Needed for depth test. */
                             {GPU_ATTACHMENT_IGNORE,
                              GPU_ATTACHMENT_READ, /* Header. */
                              GPU_ATTACHMENT_IGNORE,
                              GPU_ATTACHMENT_IGNORE,
                              GPU_ATTACHMENT_IGNORE});
      sub.shader_set(sh);
      if (GPU_stencil_classify_buffer_workaround()) {
        /* Binding any buffer to satisfy the binding. The buffer is not actually used. */
        sub.bind_ssbo("dummy_workaround_buf", &inst_.film.aovs_info);
      }
      sub.state_set(DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_ALWAYS);
      if (GPU_stencil_export_support()) {
        /* The shader sets the stencil directly in one full-screen pass. */
        sub.state_stencil(uint8_t(StencilBits::HEADER_BITS), /* Set by shader */ 0x0u, 0xFFu);
        sub.draw_procedural(GPU_PRIM_TRIS, 1, 3);
      }
      else {
        /* The shader cannot set the stencil directly. So we do one full-screen pass for each
         * stencil bit we need to set and accumulate the result. */
        auto set_bit = [&](StencilBits bit) {
          sub.push_constant("current_bit", int(bit));
          sub.state_stencil(uint8_t(bit), 0xFFu, 0xFFu);
          sub.draw_procedural(GPU_PRIM_TRIS, 1, 3);
        };

        if (closure_count_ > 0) {
          set_bit(StencilBits::CLOSURE_COUNT_0);
        }
        if (closure_count_ > 1) {
          set_bit(StencilBits::CLOSURE_COUNT_1);
        }
        if (closure_bits_ & CLOSURE_TRANSMISSION) {
          set_bit(StencilBits::TRANSMISSION);
        }
      }
    }

    {
      PassSimple &pass = eval_light_ps_;
      pass.init();

      /* TODO(fclem): Could also skip if no material uses thickness from shadow. */
      if ((closure_bits_ & CLOSURE_TRANSMISSION) && needs_amend_) {
        PassSimple::Sub &sub = pass.sub("Eval.ThicknessFromShadow");
        gpu::Shader *amend_sh = inst_.shaders.static_shader_get(
            hwrt_amend_ ? HWRT_THICKNESS_AMEND : DEFERRED_THICKNESS_AMEND);
        sub.shader_set(amend_sh);
        if (hwrt_amend_) {
          inst_.rt_scene.bind_shadow_inputs(sub);
          sub.bind_texture("u_header_tx", &inst_.gbuffer.header_tx);
        }
        sub.bind_resources(inst_.lights);
        sub.bind_resources(inst_.shadows);
        sub.bind_resources(inst_.hiz_buffer.front);
        sub.bind_resources(inst_.uniform_data);
        sub.bind_resources(inst_.sampling);
        sub.bind_texture("utility_tx", &inst_.pipelines.utility_tx);
        sub.bind_image("gbuf_normal_img", &inst_.gbuffer.normal_tx);
        sub.state_set(DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_EQUAL);
        /* Render where there is transmission and the thickness from shadow bit is set. */
        uint8_t stencil_bits = uint8_t(StencilBits::TRANSMISSION) |
                               uint8_t(StencilBits::THICKNESS_FROM_SHADOW);
        sub.state_stencil(0x0u, stencil_bits, stencil_bits);
        sub.draw_procedural(GPU_PRIM_TRIS, 1, 3);
        sub.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
      }
      {
        const bool use_transmission = (closure_bits_ & CLOSURE_TRANSMISSION) != 0;
        const bool use_split_indirect = do_split_direct_indirect_radiance(inst_);
        const bool use_lightprobe_eval = do_merge_direct_indirect_eval(inst_);
        PassSimple::Sub &sub = pass.sub("Eval.Light");
        /* Use depth test to reject background pixels which have not been stencil cleared. */
        /* WORKAROUND: Avoid rasterizer discard by enabling stencil write, but the shaders actually
         * use no fragment output. */
        const DRWState light_state = DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_EQUAL |
                                     DRW_STATE_DEPTH_LESS;
        sub.state_set(light_state);
        sub.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
        sub.bind_image(RBUFS_COLOR_SLOT, &inst_.render_buffers.rp_color_tx);
        sub.bind_image(RBUFS_VALUE_SLOT, &inst_.render_buffers.rp_value_tx);
        const ShadowSceneData &shadow_scene = inst_.shadows.get_data();
        auto set_specialization_constants =
            [&](PassSimple::Sub &sub, gpu::Shader *sh, bool use_transmission) {
              sub.specialize_constant(sh, "render_pass_shadow_id", rbuf_data.shadow_id);
              sub.specialize_constant(sh, "full_diffuse_world",
                                      use_hwrt_gi_ && inst_.full_gi_environment() &&
                                      !(inst_.scene->hwrt.gi_features & 16));
              sub.specialize_constant(sh, "use_split_indirect", use_split_indirect);
              sub.specialize_constant(sh, "use_lightprobe_eval", use_lightprobe_eval);
              sub.specialize_constant(sh, "use_transmission", use_transmission);
              sub.specialize_constant(sh, "shadow_ray_count", &shadow_scene.ray_count);
              sub.specialize_constant(sh, "shadow_ray_step_count", &shadow_scene.step_count);
            };
        /* Submit the more costly ones first to avoid long tail in occupancy.
         * See page 78 of "SIGGRAPH 2023: Unreal Engine Substrate" by Hillaire & de Rousiers. */

        const bool trace_shadows = (is_first_pass || hwrt_transmit_) && inst_.wants_hwrt_shadows() &&
                                   inst_.lights.hwrt_shadow_count() > 0 &&
                                   inst_.rt_scene.is_valid();
        const eShaderType light_type = trace_shadows ? HWRT_LIGHT_SINGLE : DEFERRED_LIGHT_SINGLE;
        const int count = min_ii(3, closure_count_);
        OfflineSchedule *schedule = offline_schedule(inst_);
        const bool tiles = schedule && this == &inst_.pipelines.deferred.opaque_layer_ &&
                           !trace_shadows && schedule->lighting(count);
        const uint32_t variant = 1u << (count + 4 * int(use_transmission) + 8 * int(trace_shadows));
        /* F12 uses the same static variants as the viewport. Queue them
         * together instead of paying serial driver compilation at first draw. */
        const bool warm = inst_.is_hwrt_engine && count > 1 &&
                          !(warmed_light_variants_ & variant) &&
                          GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
                          !BLI_getenv("BLENDER_HWRT_SERIAL_START");
        for (int i = count - 1; i >= 0; i--) {
          gpu::Shader *sh = tiles ? schedule->light[i] :
                                    inst_.shaders.static_shader_get(eShaderType(light_type + i));
          auto draw_light = [&](int key) {
            if (tiles) {
              if (schedule->tiled && (schedule->tile_classes & (1u << key))) {
                sub.bind_ssbo("work_tiles", schedule->lists);
                sub.draw_procedural_indirect(GPU_PRIM_TRIS, schedule->draws[key]);
              }
              else {
                sub.bind_ssbo("work_tiles", schedule->fullscreen);
                sub.draw_procedural(GPU_PRIM_TRIS, 1, 3);
              }
            }
            else {
              sub.draw_procedural(GPU_PRIM_TRIS, 1, 3);
            }
          };
          int native_mode = 0;
          if (trace_shadows) {
            /* BLI_getenv reuses one static buffer on Windows. Parse before the next call. */
            const char *proposal = BLI_getenv("BLENDER_HWRT_DI_PROPOSAL");
            const int proposal_mode = proposal && STREQ(proposal, "uniform") ? 1 :
                                      proposal && STREQ(proposal, "power") ? 2 : 3;
            const bool modern_di = hwrt::options().stage >= 2;
            /* Transmission has its own stencil draw with DI explicitly disabled.
             * Its mere presence must not disable RIS on all opaque pixels. */
            const bool native = is_first_pass && inst_.is_hwrt_engine && inst_.lights.di_active();
            di_bound_ = true;
            const char *neighbors = BLI_getenv("BLENDER_HWRT_DI_SPATIAL");
            const int spatial = (modern_di && !neighbors) || (neighbors && STREQ(neighbors, "2")) ? 2 :
                                neighbors && STREQ(neighbors, "4") ? 4 : 0;
            const bool temporal = inst_.is_viewport() && !inst_.is_viewport_image_render &&
                                  (modern_di ? hwrt::Options::flag("BLENDER_HWRT_DI_TEMPORAL", true) :
                                               BLI_getenv("BLENDER_HWRT_DI_TEMPORAL") != nullptr) &&
                                  inst_.lights.di_local_count() > 0 && inst_.lights.di_local_count() <= 32;
            const bool bypass = !modern_di && BLI_getenv("BLENDER_HWRT_DI_AUTO") && inst_.lights.di_local_count() <= 4;
            if (native && !bypass && (modern_di || spatial || temporal) &&
                inst_.shaders.static_shader_get(HWRT_DI_INITIAL) &&
                inst_.shaders.static_shader_get(HWRT_DI_SPATIAL)) {
              di_separate_ = true;
              di_neighbors_ = spatial;
              di_temporal_ = temporal;
            }
            const int mode = di_separate_ ? (modern_di ? 5 : 4) :
                             (!native || bypass || modern_di) ? 0 : proposal_mode;
            if (native && BLI_getenv("BLENDER_HWRT_DI_AUDIT")) {
              std::fprintf(stderr, "NativeDIConfig mode=%d neighbors=%d temporal=%d bypass=%d\n",
                           mode, di_neighbors_, int(di_temporal_), int(bypass));
            }
            native_mode = mode;
            sub.specialize_constant(sh, "hwrt_native_di", mode);
          }
          if (warm) {
            for (int t = 0; t <= int(use_transmission); ++t) {
              auto constants = GPU_shader_get_default_constant_state(sh);
              auto set = [&](const char *name, auto value) {
                constants.set_value(GPU_shader_get_constant(sh, name), value);
              };
              set("render_pass_shadow_id", int(rbuf_data.shadow_id));
              set("full_diffuse_world", use_hwrt_gi_ && inst_.full_gi_environment() &&
                                      !(inst_.scene->hwrt.gi_features & 16));
              set("use_split_indirect", use_split_indirect);
              set("use_lightprobe_eval", use_lightprobe_eval);
              set("use_transmission", bool(t));
              set("shadow_ray_count", int(shadow_scene.ray_count));
              set("shadow_ray_step_count", int(shadow_scene.step_count));
              if (trace_shadows) {
                set("hwrt_native_di", t ? 0 : native_mode);
              }
              gpu::shader::PipelineState state{};
              state.primitive(GPU_PRIM_TRIS)
                  .state(draw::to_write_mask(light_state),
                         draw::to_blend(light_state),
                         draw::to_face_cull_test(light_state),
                         draw::to_depth_test(light_state),
                         draw::to_stencil_test(light_state),
                         draw::to_stencil_op(light_state),
                         draw::to_provoking_vertex(light_state))
                  .viewports(1)
                  .depth_format(gpu::TextureTargetFormat::SFLOAT_32_DEPTH_UINT_8)
                  .stencil_format(gpu::TextureTargetFormat::SFLOAT_32_DEPTH_UINT_8)
                  .color_format(gpu::TextureTargetFormat::SFLOAT_16_16_16_16);
              state.specialization_constants_.extend(constants.values);
              warmup.jobs.append({sh, std::move(state)});
            }
          }
          set_specialization_constants(sub, sh, false);
          sub.shader_set(sh);
          sub.bind_image("direct_radiance_imgs", &direct_radiance_txs_);
          sub.bind_image("indirect_radiance_1_img", &indirect_result_.closures[0]);
          sub.bind_image("indirect_radiance_2_img", &indirect_result_.closures[1]);
          sub.bind_image("indirect_radiance_3_img", &indirect_result_.closures[2]);
          sub.bind_resources(inst_.uniform_data);
          sub.bind_resources(inst_.gbuffer);
          sub.bind_resources(inst_.lights);
          sub.bind_resources(inst_.shadows);
          sub.bind_resources(inst_.sampling);
          sub.bind_resources(inst_.hiz_buffer.front);
          sub.bind_resources(inst_.sphere_probes);
          sub.bind_resources(inst_.volume_probes);
          if (trace_shadows) {
            inst_.rt_scene.bind_shadow_inputs(sub);
            sub.bind_texture("di_result_tx", &di_result_);
            sub.bind_texture("u_shadow_tx", &penumbra_tx_);
            sub.push_constant("hwrt_di_seed", inst_.sampling.rng_pointer(SAMPLING_RAYTRACE_X));
            sub.push_constant("hwrt_shadow_samples", inst_.scene->hwrt.shadow_samples);
            sub.push_constant("u_transmit", hwrt_transmit_);
          }
          uint8_t compare_mask = uint8_t(StencilBits::CLOSURE_COUNT_0) |
                                 uint8_t(StencilBits::CLOSURE_COUNT_1) |
                                 uint8_t(StencilBits::TRANSMISSION);
          sub.state_stencil(0x0u, i + 1, compare_mask);
          draw_light(i);
          if (use_transmission) {
            /* Separate pass for transmission BSDF as their evaluation is quite costly. */
            if (trace_shadows) {
              sub.specialize_constant(sh, "hwrt_native_di", 0);
            }
            set_specialization_constants(sub, sh, true);
            sub.shader_set(sh);
            sub.state_stencil(0x0u, (i + 1) | uint8_t(StencilBits::TRANSMISSION), compare_mask);
            draw_light(i + 3);
          }
        }
        if (warm) {
          warmed_light_variants_ |= variant;
        }
      }
    }
    {
      PassSimple &pass = combine_ps_;
      pass.init();
      gpu::Shader *sh = inst_.shaders.static_shader_get(
          use_hwrt_gi_ ? HWRT_GI_COMBINE :
          inst_.is_hwrt_engine ? HWRT_DEFERRED_COMBINE : DEFERRED_COMBINE);
      /* TODO(fclem): Could specialize directly with the pass index but this would break it for
       * OpenGL and Vulkan implementation which aren't fully supporting the specialize
       * constant. */
      pass.specialize_constant(sh,
                               "render_pass_diffuse_light_enabled",
                               (rbuf_data.diffuse_light_id != -1) ||
                                   (rbuf_data.diffuse_color_id != -1));
      pass.specialize_constant(sh,
                               "render_pass_specular_light_enabled",
                               (rbuf_data.specular_light_id != -1) ||
                                   (rbuf_data.specular_color_id != -1));
      pass.specialize_constant(sh, "use_split_radiance", use_split_radiance_);
      pass.specialize_constant(sh, "track_invalid_light", inst_.track_invalid_light);
      pass.specialize_constant(
          sh, "use_fast_gi", use_raytracing_ && inst_.raytracing.use_fast_gi());
      pass.specialize_constant(sh, "use_raytracing", use_raytracing_);
      pass.specialize_constant(
          sh, "use_radiance_feedback", use_feedback_output_ && do_modify_radiance(inst_));
      pass.specialize_constant(sh, "render_pass_normal_enabled", rbuf_data.normal_id != -1);
      pass.specialize_constant(sh, "render_pass_position_enabled", rbuf_data.position_id != -1);
      pass.specialize_constant(
          sh, "render_passes_denoising_depth_enabled", rbuf_data.denoising_depth_id != -1);
      pass.specialize_constant(
          sh, "render_passes_denoising_normal_enabled", rbuf_data.denoising_normal_id != -1);
      pass.specialize_constant(
          sh, "render_passes_denoising_roughness_enabled", rbuf_data.denoising_roughness_id != -1);
      pass.specialize_constant(sh,
                               "render_passes_denoising_diffuse_albedo_enabled",
                               rbuf_data.denoising_diffuse_albedo_id != -1);
      pass.specialize_constant(sh,
                               "render_passes_denoising_specular_albedo_enabled",
                               rbuf_data.denoising_specular_albedo_id != -1);
      /* Do not change user-requested denoising passes for offline compositing. */
      const bool rr_guides = inst_.film.rr_direct();
      pass.specialize_constant(sh, "rr_guides", rr_guides);
      pass.specialize_constant(sh,
                               "use_albedo_roughness_weighting",
                               !rr_guides && (inst_.view_layer->eevee.denoising_pass_flags &
                                             EEVEE_DENOISING_PASS_USE_ALBEDO_ROUGHNESS_WEIGHTING) != 0);
      pass.shader_set(sh);
      pass.bind_ssbo("invalid_light_buf", inst_.invalid_light_buf);
      /* Use stencil test to reject pixels not written by this layer. */
      DRWState combine_state = DRW_STATE_WRITE_COLOR | DRW_STATE_STENCIL_NEQUAL;
      if (use_hwrt_gi_) {
        pass.bind_texture("gi_resolved_tx", &hwrt_gi_result_);
        pass.push_constant("gi_display", inst_.scene->hwrt.debug_mode);
      }
      if (!use_hwrt_gi_ || inst_.scene->hwrt.debug_mode == 0) {
        combine_state |= DRW_STATE_BLEND_ADD_FULL;
      }
      pass.state_set(combine_state);
      /* Render where stencil is not 0. */
      pass.state_stencil(0x0u, 0x0u, uint8_t(StencilBits::HEADER_BITS));
      pass.bind_texture("direct_radiance_txs", &direct_radiance_txs_);
      pass.bind_texture("indirect_radiance_1_tx", &indirect_result_.closures[0]);
      pass.bind_texture("indirect_radiance_2_tx", &indirect_result_.closures[1]);
      pass.bind_texture("indirect_radiance_3_tx", &indirect_result_.closures[2]);
      pass.bind_image(RBUFS_COLOR_SLOT, &inst_.render_buffers.rp_color_tx);
      pass.bind_image(RBUFS_VALUE_SLOT, &inst_.render_buffers.rp_value_tx);
      pass.bind_image("radiance_feedback_img", &radiance_feedback_tx_);
      pass.bind_resources(inst_.gbuffer);
      pass.bind_resources(inst_.uniform_data);
      pass.bind_resources(inst_.hiz_buffer.front);
      inst_.vbao.bind_resources(pass);
      if (inst_.ddgi) {
        inst_.ddgi->bind_resources(pass);
      }
      pass.bind_texture(FAST_GI_VISIBILITY_TEX_SLOT, &inst_.raytracing.fast_gi_visibility_tx());
      pass.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
      pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
    }
  }
}

PassMain::Sub *DeferredLayer::prepass_add(blender::Material *blender_mat,
                                          GPUMaterial *gpumat,
                                          bool has_motion,
                                          bool hide_from_raycast)
{
  return prepass_.add(blender_mat, gpumat, has_motion, hide_from_raycast);
}

PassMain::Sub *DeferredLayer::material_add(blender::Material *blender_mat, GPUMaterial *gpumat)
{
  eClosureBits closure_bits = shader_closure_bits_from_flag(gpumat);
  if (closure_bits == eClosureBits(0)) {
    /* Fix the case where there is no active closure in the shader.
     * In this case we force the evaluation of emission to avoid disabling the entire layer by
     * accident, see #126459. */
    closure_bits |= CLOSURE_EMISSION;
  }
  closure_bits_ |= closure_bits;
  closure_count_ = max_ii(closure_count_, count_bits_i(closure_bits));

  PassMain::Sub *pass = get_gbuffer_subpass(blender_mat, gpumat);
  PassMain::Sub *material_pass = &pass->sub(GPU_material_get_name(gpumat));
  /* Set stencil for some deferred specialized shaders. */
  uint8_t material_stencil_bits = 0u;
  if (blender_mat->blend_flag & MA_BL_THICKNESS_FROM_SHADOW) {
    needs_amend_ = true;
    material_stencil_bits |= uint8_t(StencilBits::THICKNESS_FROM_SHADOW);
  }
  /* We use this opportunity to clear the stencil bits. The undefined areas are discarded using the
   * gbuf header value. */
  material_pass->state_stencil(0xFFu, material_stencil_bits, 0xFFu);

  return material_pass;
}

/* Reconstruct only the diffuse shadow term, before subsurface and material combine.
 * Scratch textures are pooled. The temporal signal and rejection data survive
 * across draws only for the owning view. */
static void filter_diffuse_shadows(Instance &inst,
                                   View &view,
                                   int2 extent,
                                   TextureFromPool &lighting,
                                   RayTraceBuffer::ShadowHistory &history,
                                   int flags)
{
  gpu::Shader *shader = inst.shaders.static_shader_get(DEFERRED_SHADOW_FILTER);
  if (shader == nullptr) {
    history.release();
    return;
  }
  const bool bilateral = flags & SCE_EEVEE_SHADOW_BILATERAL;
  const bool temporal = flags & SCE_EEVEE_SHADOW_TEMPORAL;
  const bool atrous = flags & SCE_EEVEE_SHADOW_ATROUS;
  const bool base_pass = bilateral || temporal;
  const int pass_count = int(base_pass) + (atrous ? 2 : 0);
  constexpr auto format = gpu::TextureFormat::SFLOAT_16_16_16_16;
  constexpr eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
  int settings = flags | (inst.settings().shadow_ray_count << 8) |
                 (inst.settings().shadow_step_count << 12);
  if (inst.is_hwrt_engine && inst.wants_hwrt_shadows()) {
    settings ^= (inst.scene->hwrt.shadow_mode << 18) |
                (inst.scene->hwrt.shadow_samples << 20);
    settings ^= int(uint(inst.scene->hwrt.shadow_limit) * 0x9e3779b9u);
  }
  bool valid = false;
  if (temporal) {
    bool resized = history.frames[0].ensure_2d_array(format, extent, 2, usage);
    resized |= history.frames[1].ensure_2d_array(format, extent, 2, usage);
    valid = !resized && history.settings == settings && inst.film.get_data().use_history &&
            !inst.camera.camera_changed() && !inst.camera.overscan_changed() &&
            !inst.velocity.camera_changed_projection() && !inst.is_transforming;
    if (inst.is_hwrt_engine) {
      const int frame = inst.scene->r.cfra;
      valid &= (frame == history.frame || frame - 1 == history.frame) &&
               history.camera == inst.camera_orig_object &&
               history.illumination_version == inst.rt_scene.radiance_version();
    }
  }
  if (inst.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTShadowFilter temporal=%d valid=%d bilateral=%d atrous=%d frame=%d "
                 "lighting=%llu\n",
                 int(temporal),
                 int(valid),
                 int(bilateral),
                 int(atrous),
                 inst.scene->r.cfra,
                 static_cast<unsigned long long>(inst.rt_scene.radiance_version()));
  }
  if (temporal && (G.debug & G_DEBUG)) {
    printf("EEVEE shadow history %s %dx%d\n", valid ? "reuse" : "reset", extent.x, extent.y);
  }
  TextureFromPool scratch[2];
  TextureFromPool dummy_in, dummy_out;
  dummy_in.acquire_2d_array(int2(1), 1, format, usage);
  dummy_out.acquire_2d_array(int2(1), 1, format, usage);
  gpu::Texture *input = temporal ? static_cast<gpu::Texture *>(history.frames[history.index]) :
                                   static_cast<gpu::Texture *>(dummy_in);
  for (int i = 0; i < pass_count; i++) {
    const bool first = i == 0;
    const bool last = i == pass_count - 1;
    const bool wavelet = i >= int(base_pass);
    gpu::Texture *output = dummy_out;
    if (first && temporal) {
      output = history.frames[1 - history.index];
    }
    else if (!last) {
      scratch[i].acquire_2d_array(extent, 1, format, usage);
      output = scratch[i];
    }

    PassSimple pass("Shadow.Visibility");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(shader);
    pass.bind_image("lighting_img", &lighting);
    pass.bind_image("filtered_img", output);
    pass.bind_texture("previous_tx", input);
    pass.bind_texture("depth_tx", &inst.render_buffers.depth_tx);
    pass.bind_texture("velocity_tx", &inst.render_buffers.vector_tx);
    pass.push_constant("mode", wavelet ? 2 : int(bilateral));
    pass.push_constant("step_size", wavelet ? 1 << (i - int(base_pass)) : 1);
    pass.push_constant("first_pass", first);
    pass.push_constant("last_pass", last);
    pass.push_constant("write_history", first && temporal);
    pass.push_constant("use_history", first && valid);
    pass.push_constant("prev_projection", history.projection);
    pass.push_constant("prev_depth_row", history.depth_row);
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
    inst.manager->submit(pass, view);
    input = output;
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  if (temporal) {
    history.index = 1 - history.index;
    history.settings = settings;
    if (inst.is_hwrt_engine) {
      history.frame = inst.scene->r.cfra;
      history.camera = inst.camera_orig_object;
      history.illumination_version = inst.rt_scene.radiance_version();
    }
    history.projection = view.persmat();
    const float4x4 &m = view.viewmat();
    history.depth_row = -float4(m[0][2], m[1][2], m[2][2], m[3][2]);
  }
  dummy_in.release();
  dummy_out.release();
  for (TextureFromPool &tx : scratch) {
    if (tx.is_valid()) {
      tx.release();
    }
  }
}

gpu::Texture *DeferredLayer::render(View &render_view,
                                    Framebuffer &prepass_fb,
                                    Framebuffer &combined_fb,
                                    Framebuffer &gbuffer_fb,
                                    int2 extent,
                                    RayTraceBuffer &rt_buffer,
                                    gpu::Texture *radiance_behind_tx,
                                    bool is_refraction_layer)
{
  if (rt_buffer.reflected_cache.table &&
      (!use_hwrt_gi_ || !use_raytracing_ || closure_count_ == 0 || is_refraction_layer)) {
    rt_buffer.reflected_cache.release();
  }
  if (!use_hwrt_gi_) {
    hwrt_gi_result_ = nullptr;
    if (rt_buffer.diffuse_history.frames[0].is_valid() ||
        rt_buffer.diffuse_history.frames[1].is_valid())
    {
      rt_buffer.diffuse_history.release();
    }
  }
  const bool diffuse = !is_refraction_layer && closure_count_ > 0 &&
                       (closure_bits_ & CLOSURE_DIFFUSE);
  int filters = diffuse ? diffuse_shadow_filters(inst_) : 0;
  if (!(filters & SCE_EEVEE_SHADOW_TEMPORAL)) {
    rt_buffer.shadow_history.release();
  }
  if (closure_count_ == 0) {
    rt_buffer.reconstruction.release();
    return radiance_behind_tx;
  }

  radiance_behind_tx_ = radiance_behind_tx ? radiance_behind_tx : dummy_black;

  RenderBuffers &rb = inst_.render_buffers;

  constexpr eGPUTextureUsage usage_read = GPU_TEXTURE_USAGE_SHADER_READ;
  constexpr eGPUTextureUsage usage_write = GPU_TEXTURE_USAGE_SHADER_WRITE;
  constexpr eGPUTextureUsage usage_rw = usage_read | usage_write;

  if (use_screen_transmission_) {
    /* Update for refraction. */
    inst_.hiz_buffer.update();
  }

  GPU_framebuffer_bind(prepass_fb);
  /* Clear stencil buffer so that prepass can tag it. Then draw a full-screen triangle that will
   * clear AOVs for all the pixels touched by this layer. */
  const bool restored = !is_refraction_layer && inst_.film.raster_repeat();
  if (restored) {
    inst_.film.raster_surface(true);
  }
  else {
    GPU_framebuffer_clear_stencil(prepass_fb, 0xFFu);
    offline_mark(inst_, "Prepass");
    prepass_.render(render_view, rb.depth_tx, true);
  }
  inst_.film.raster_clock("prepass");
  if (!clear_aovs_ps_.is_empty()) {
    inst_.manager->submit(clear_aovs_ps_);
  }

  inst_.hiz_buffer.swap_layer();
  /* Update for lighting pass or AO node. */
  inst_.hiz_buffer.update();

  inst_.volume_probes.set_view(render_view);
  inst_.sphere_probes.set_view(render_view);
  /* Keep VSM for thickness, transmission, node light queries, linked lights and
   * candidate-level opacity fallback. Transparent bounds and volume tagging stay live. */
  const bool fragments = inst_.is_hwrt_engine && inst_.rt_scene.fragment_complete();
  const bool ray_layer = hwrt_transmit_ && (!needs_amend_ || hwrt_amend_ ||
                                            !(closure_bits_ & CLOSURE_TRANSMISSION));
  const bool skip_primary = (!is_refraction_layer || ray_layer) && inst_.wants_hwrt_shadows() &&
                            !BLI_getenv("BLENDER_HWRT_REFERENCE_VSM") &&
                            inst_.lights.hwrt_shadow_count() > 0 &&
                            (fragments || !(closure_bits_ & CLOSURE_SHADER_TO_RGBA)) &&
                            inst_.rt_scene.shadow_coverage_complete();
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTReceiver refract=%d transmit=%d node=%d complete=%d skip_primary=%d\n",
                 int(is_refraction_layer), int(bool(closure_bits_ & CLOSURE_TRANSMISSION)),
                 int(bool(closure_bits_ & CLOSURE_SHADER_TO_RGBA)),
                 int(inst_.rt_scene.shadow_coverage_complete()), int(skip_primary));
  }
  const bool map_refraction = is_refraction_layer && inst_.wants_hwrt_shadows() &&
                              inst_.lights.hwrt_shadow_count() > 0 &&
                              (fragments || !(closure_bits_ & CLOSURE_SHADER_TO_RGBA)) &&
                              inst_.rt_scene.shadow_coverage_complete() &&
                              !BLI_getenv("BLENDER_HWRT_REFERENCE_VSM");
  const bool map_transmission = map_refraction ||
                                (skip_primary && (closure_bits_ & CLOSURE_TRANSMISSION));
  bool no_maps = false;
  const auto policy = inst_.is_hwrt_engine ?
                          hwrt::options().map_policy(inst_.scene->hwrt.shadow_policy) :
                          hwrt::Options::Legacy;
  if (inst_.is_hwrt_engine && (policy != hwrt::Options::Legacy || hwrt::options().stats)) {
    const bool empty = hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) &&
                       inst_.lights.no_light_sources() &&
                       !inst_.is_baking() && inst_.debug_mode == eDebugMode::DEBUG_NONE &&
                       hwrt::options().direct != hwrt::Options::VSM &&
                       !BLI_getenv("BLENDER_HWRT_REFERENCE_VSM");
    const uint reasons = empty ? 0u : uint(!skip_primary || !inst_.rt_scene.is_valid()) |
                         (uint(inst_.lights.hwrt_map_count() > 0) << 1u) |
                         (uint((map_transmission || is_refraction_layer) && !ray_layer) << 2u) |
                         (uint(!fragments && inst_.pipelines.forward.has_receivers()) << 3u) |
                         (uint(inst_.shadows.has_offset_requests() || (!fragments && inst_.shadows.has_box_requests())) << 4u) |
                         (uint(inst_.volume.needs_shadow_tagging()) << 5u) |
                         (uint(inst_.debug_mode != eDebugMode::DEBUG_NONE || inst_.is_baking()) << 6u) |
                         (uint(!fragments && bool(closure_bits_ & CLOSURE_SHADER_TO_RGBA)) << 7u);
    no_maps = reasons == 0 && policy == hwrt::Options::Eligible;
    if (hwrt::options().stats) {
      std::fprintf(stderr,
                   "HWRTRoute layer=%d traced=%d maps=%d demand=%u skip=%d sample=%d\n",
                   int(is_refraction_layer), inst_.lights.hwrt_shadow_count(),
                   inst_.lights.hwrt_map_count(), reasons, int(no_maps),
                   int(inst_.sampling.sample_index()));
      std::fprintf(stderr,
                   "EEVEE_RT_ROUTE requested=%d policy=%d override=%d extended=%d "
                   "skip_primary_maps=%d tlas=%d coverage=%d fragments=%d transmission=%d "
                   "query_ready=%d volume=%d offset=%d boxes=%d node=%d debug=%d decision=%s\n",
                   inst_.scene->hwrt.shadow_policy, int(policy), int(hwrt::options().maps_override),
                   int(hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy)),
                   int(skip_primary), int(inst_.rt_scene.is_valid()),
                   int(inst_.rt_scene.shadow_coverage_complete()), int(fragments),
                   int(hwrt_transmit_), int(inst_.rt_scene.shadow_queries_ready()),
                   int(inst_.volume.needs_shadow_tagging()),
                   int(inst_.shadows.has_offset_requests()), int(inst_.shadows.has_box_requests()),
                   int(bool(closure_bits_ & CLOSURE_SHADER_TO_RGBA)),
                   int(inst_.debug_mode != eDebugMode::DEBUG_NONE || inst_.is_baking()),
                   no_maps ? "skip" : map_transmission ? "defer" : "render");
    }
  }
  if (no_maps) {
    inst_.shadows.skip_hwrt_view();
  }
  else if (!map_transmission) {
    inst_.shadows.render(render_view, extent, skip_primary);
  }

  inst_.film.raster_clock("hiz_shadow");
  if (!restored) {
    inst_.gbuffer.bind(gbuffer_fb);
    offline_mark(inst_, "GBuffer");
    inst_.manager->submit(gbuffer_ps_, render_view);
    if (!is_refraction_layer && inst_.film.raster_active()) {
      inst_.film.raster_surface(false);
    }
  }
  inst_.film.raster_clock("gbuffer");

  if (map_transmission && !no_maps) {
    /* Plain deferred materials produce their G-buffer without consulting VSM. Wait for
     * the header, then service only those pixels that actually need transmission. */
    GPU_framebuffer_bind(prepass_fb);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_FRAMEBUFFER);
    inst_.shadows.render(render_view, extent, skip_primary, inst_.gbuffer.header_tx);
  }

  const bool di_reservoir = !is_refraction_layer && hwrt::options().stage >= 2 && di_separate_;
  if (di_reservoir) {
    filters = 0;
    rt_buffer.shadow_history.release();
  }
  auto &reconstruction = rt_buffer.reconstruction;
  if (di_bound_) {
    penumbra_tx_ = inst_.rt_scene.shadow_fallback();
  }
  if (!is_refraction_layer && inst_.is_hwrt_engine) {
    const bool can_filter = inst_.wants_hwrt_shadows() && inst_.rt_scene.shadow_coverage_complete() &&
                            inst_.lights.hwrt_shadow_count() > 0 && !inst_.camera.is_panoramic();
    rt_mark(inst_, "RT.Guides");
    reconstruction.begin(inst_, render_view, extent, use_hwrt_gi_,
                         can_filter ? inst_.lights.soft_count() : 0, di_reservoir);
    if (di_bound_) {
      rt_mark(inst_, "RT.Penumbra");
      penumbra_tx_ = reconstruction.shadows(inst_, render_view);
      if (penumbra_tx_) {
        /* Keep hard boundaries and specular highlights unfiltered. Never
         * denoise the same direct-light signal again after the BRDF. */
        filters = 0;
        rt_buffer.shadow_history.release();
      }
      else {
        penumbra_tx_ = inst_.rt_scene.shadow_fallback();
      }
    }
  }

  /* Update hardware RT SSS thickness and VBAO after G-Buffer & Hi-Z are ready. */
  if (inst_.rt_thickness && (closure_bits_ & CLOSURE_SSS)) {
    inst_.rt_thickness->render(render_view, extent, is_refraction_layer);
  }
  offline_mark(inst_, "VBAO");
  inst_.vbao.render(
      render_view, extent, use_raytracing_ && inst_.raytracing.use_fast_gi(), inst_.ddgi_active());

  const bool direct_display = di_reservoir && reconstruction.direct_active;
  direct_radiance_txs_.acquire_2d_array(extent,
                                        direct_display ? 5 : filters ? 6 : min_ii(closure_count_, 3),
                                        gpu::TextureFormat::DEFERRED_RADIANCE_FORMAT,
                                        usage_rw);
  if (filters || direct_display) {
    /* Light evaluation overwrites the active lobes. Both shadow and DI filters
     * reject a zero owner before reading the payload, including neighbor taps.
     * Leave inactive radiance alone, just invalidate the last (owner) layer. */
    if (inst_.is_hwrt_engine && GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
        hwrt::Options::flag("BLENDER_HWRT_OWNER_CLEAR", true))
    {
      direct_radiance_txs_.ensure_layer_views();
      const uint4 zero(0u);
      GPU_texture_clear(
          direct_radiance_txs_.layer_view(direct_display ? 4 : 5), GPU_DATA_UINT, &zero[0]);
    }
    else {
      direct_radiance_txs_.clear(uint4(0u));
    }
  }

  auto trace_reflections = [&]() {
    if (inst_.is_hwrt_engine) { inst_.film.raster_clock("gi"); }
    if (use_raytracing_) {
      if (raster_held_) {
        return;
      }
      if (!is_refraction_layer && inst_.film.raster_active()) {
        inst_.film.raster_trace_count();
      }
      if (!is_refraction_layer && (inst_.film.raster_fast() || inst_.film.raster_group_rays())) {
        inst_.film.raster_seed(render_view, rt_buffer, extent);
      }
      offline_mark(inst_, "Raytrace");
      indirect_result_ = inst_.raytracing.render(
          rt_buffer, radiance_behind_tx, closure_bits_, render_view, use_hwrt_gi_);
    }
  };
  if (use_hwrt_gi_) {
    hwrt_gi_result_ = rt_buffer.diffuse_history.render(
        inst_, render_view, extent, reconstruction, trace_reflections);
  }
  else {
    trace_reflections();
  }
  if (inst_.is_hwrt_engine) { inst_.film.raster_clock("indirect"); }
  if (inst_.is_hwrt_engine && hwrt::options().stats) {
    const bool tracing = use_raytracing_ && !raster_held_;
    const bool wanted = inst_.wants_hwrt_gi();
    const char *gi = use_hwrt_gi_ ? (hwrt_gi_result_ ? "rt" : "no_result") :
                     !wanted ? "disabled" : is_refraction_layer ? "layer" :
                     !(closure_bits_ & CLOSURE_DIFFUSE) ? "no_diffuse" :
                     !inst_.rt_scene.is_valid() ? "no_scene" : "not_primary";
    std::fprintf(stderr,
                 "EEVEE_RT_LAYER layer=%d sample=%d closures=%d trace=%d held=%d "
                 "reflection=%d refraction=%d diffuse=%d gi=%s fast_gi=%d "
                 "transmission_shadow=%d thickness_rt=%d\n",
                 int(is_refraction_layer), int(inst_.sampling.sample_index()), closure_count_,
                 int(tracing), int(raster_held_), int(bool(closure_bits_ & CLOSURE_REFLECTION)),
                 int(bool(closure_bits_ & CLOSURE_REFRACTION)), int(bool(closure_bits_ & CLOSURE_DIFFUSE)),
                 gi, int(tracing && inst_.raytracing.use_fast_gi()), int(hwrt_transmit_),
                 int(hwrt_amend_));
  }
  if (!use_raytracing_ && use_split_radiance_) {
    indirect_result_ = inst_.raytracing.alloc_only(rt_buffer);
  }
  else if (!use_raytracing_) {
    indirect_result_ = inst_.raytracing.alloc_dummy(rt_buffer);
  }

  /* The subsurface pass writes back into closure zero. Restore the raw
   * indirect input, never filter a previous sample's diffusion twice. */
  if (!is_refraction_layer && use_raytracing_ && inst_.film.raster_group_rays() &&
      (closure_bits_ & CLOSURE_SSS))
  {
    gpu::Texture *input = indirect_result_.closures[0];
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    if (raster_held_) {
      GPU_texture_copy(input, raster_sss_input_);
    }
    else {
      raster_sss_input_.ensure_2d(GPU_texture_format(input),
                                  int2(GPU_texture_width(input), GPU_texture_height(input)));
      GPU_texture_copy(raster_sss_input_, input);
    }
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  auto &history = rt_buffer.direct_history;
  if (!is_refraction_layer && !di_temporal_ && history.valid) {
    history.valid = false;
    history.frames[0].free();
    history.frames[1].free();
  }
  if (di_bound_) {
    constexpr auto format = gpu::TextureFormat::UINT_32_32_32_32;
    constexpr auto usage = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
    const bool separate = di_separate_;
    di_result_.acquire_2d(separate ? extent : int2(1), format, usage);
    if (separate) {
      const int index = history.index;
      const int2 dims = di_temporal_ ? extent : int2(1);
      const bool resized = history.frames[index].ensure_2d(format, dims, usage);
      const bool changed = history.frames[1 - index].ensure_2d(format, dims, usage);
      const int frame = inst_.scene->r.cfra;
      const Object *camera = inst_.camera_orig_object ? inst_.camera_orig_object : inst_.scene->camera;
      const bool reuse = di_temporal_ && history.valid && !resized && !changed &&
                         (hwrt::options().stage < 2 || (reconstruction.active && reconstruction.reuse)) &&
                         history.camera == camera && history.ids == inst_.lights.di_ids() &&
                         history.geometry == inst_.rt_scene.surface_version() &&
                         history.lighting == inst_.rt_scene.radiance_version() &&
                         (frame == history.frame || frame == history.frame + 1) &&
                         !inst_.camera.camera_changed() && !inst_.camera.overscan_changed() &&
                         !inst_.velocity.camera_changed_projection() && !inst_.is_transforming &&
                         inst_.film.get_data().use_history;
      TextureFromPool initial("HWRT.DI.Initial");
      initial.acquire_2d(extent, format, usage);
      GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
      for (bool spatial : {false, true}) {
        PassSimple pass(spatial ? "HWRT.DI.Spatial" : "HWRT.DI.Initial");
        pass.init();
        pass.state_set(DRW_STATE_NO_DRAW);
        pass.shader_set(inst_.shaders.static_shader_get(spatial ? HWRT_DI_SPATIAL : HWRT_DI_INITIAL));
        pass.bind_resources(inst_.lights);
        pass.bind_resources(inst_.hiz_buffer.front);
        pass.push_constant("di_seed", inst_.sampling.rng_get(SAMPLING_RAYTRACE_X));
        if (spatial) {
          pass.bind_resources(inst_.gbuffer);
          pass.bind_texture("di_init_tx", &initial);
          inst_.rt_scene.bind_shadow_inputs(pass);
          pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
          pass.push_constant("di_shift", inst_.sampling.rng_3d_get(SAMPLING_SHADOW_U));
          pass.push_constant("di_rays", std::clamp(int(inst_.scene->hwrt.shadow_samples), 1, 64));
          pass.bind_image("di_spatial_img", &di_result_);
          pass.push_constant("neighbors", di_neighbors_);
        }
        else {
          pass.bind_resources(inst_.gbuffer);
          inst_.lights.bind_di_keys(pass);
          pass.bind_texture("di_prev_tx", &history.frames[index]);
          pass.bind_image("di_next_img", &history.frames[1 - index]);
          pass.push_constant("prev_vp", history.vp);
          pass.push_constant("prev_depth", history.depth);
          pass.push_constant("di_auto", hwrt::options().stage < 2 && BLI_getenv("BLENDER_HWRT_DI_AUTO") != nullptr);
          pass.push_constant("history_mode", !di_temporal_ ? 0 : reuse ? 2 : 1);
          pass.bind_image("di_init_img", &initial);
        }
        pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
        pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
        inst_.manager->submit(pass, render_view);
      }
      if (BLI_getenv("BLENDER_HWRT_DI_AUDIT")) {
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
        const int n = extent.x * extent.y;
        Array<uint4> records(n);
        GPU_texture_read(di_result_, GPU_DATA_UINT, 0, records.data());
        int invalid = 0;
        int lit = 0;
        for (const uint4 &result : records) {
          if (hwrt::options().stage >= 2) {
            invalid += result.w == 0u && (result.x || result.y || result.z);
            lit += result.x || result.y || result.z;
          }
          else if (result.y) {
            const float w = int_as_float(result.y);
            invalid += result.x >= uint(inst_.lights.di_local_count()) || !std::isfinite(w) ||
                       w <= 0.0f;
          }
        }
        std::fprintf(stderr, "HWRTDIResult invalid=%d lit=%d size=%d\n", invalid, lit, n);
        GPU_texture_read(initial, GPU_DATA_UINT, 0, records.data());
        int accepted = 0;
        int selected = 0;
        for (const uint4 &entry : records) {
          accepted += int(entry.x >> 31);
          selected += int(entry.y != 0u);
        }
        std::fprintf(stderr, "NativeDILoad selected=%d total=%d\n", selected, n);
        std::fprintf(stderr, "NativeDIHistory frame=%d enabled=%d reuse=%d accepted=%d neighbors=%d\n",
                     frame, int(di_temporal_), int(reuse), accepted, di_neighbors_);
      }
      history.valid = di_temporal_;
      history.frame = frame;
      history.camera = camera;
      history.ids = inst_.lights.di_ids();
      history.geometry = inst_.rt_scene.surface_version();
      history.lighting = inst_.rt_scene.radiance_version();
      history.vp = render_view.persmat();
      const float4x4 &m = render_view.viewmat();
      history.depth = -float4(m[0][2], m[1][2], m[2][2], m[3][2]);
      history.index = 1 - index;
      initial.release();
    }
  }
  GPU_framebuffer_bind(combined_fb);
  if (inst_.is_hwrt_engine) { inst_.film.raster_clock("before_light"); }
  if (auto *schedule = offline_schedule(inst_);
      schedule && schedule->tiled && this == &inst_.pipelines.deferred.opaque_layer_)
  {
    schedule->mark("Light.Classify", true);
    schedule->build_lists(inst_.gbuffer.header_tx);
    GPU_framebuffer_bind(combined_fb);
  }
  auto *timer = offline_schedule(inst_);
  const bool measured = timer && this == &inst_.pipelines.deferred.opaque_layer_;
  if (timer) {
    timer->mark(measured ? (timer->tiled ? "Light.Tile" : "Light.Full") : "Refraction", measured);
  }
  rt_mark(inst_, is_refraction_layer ? "RT.RefractedLight" : "RT.DirectLight");
  inst_.manager->submit(eval_light_ps_, render_view);
  if (timer) {
    timer->mark("AfterLight", measured);
  }
  inst_.film.raster_clock("light");
  if (di_reservoir && BLI_getenv("BLENDER_HWRT_TEST_FENCES")) {
    GPU_finish();
    std::fprintf(stderr, "HWRTFence opaque=1\n");
  }
  if (di_bound_) {
    di_result_.release();
  }
  if (direct_display) {
    rt_mark(inst_, "RT.FilterDirect");
    reconstruction.filter_direct(inst_, render_view, direct_radiance_txs_);
    if (BLI_getenv("BLENDER_HWRT_TEST_FENCES")) {
      GPU_finish();
      std::fprintf(stderr, "HWRTFence direct=1\n");
    }
  }
  if (filters) {
    rt_mark(inst_, "RT.FilterShadow");
    filter_diffuse_shadows(inst_, render_view, extent, direct_radiance_txs_,
                           rt_buffer.shadow_history, filters);
  }

  if (inst_.is_hwrt_engine) {
    inst_.film.raster_clock("shadow_filter");
  }
  offline_mark(inst_, "SSS");
  inst_.subsurface.render(
      direct_radiance_txs_, indirect_result_.closures[0], closure_bits_, render_view);
  if (inst_.is_hwrt_engine && (closure_bits_ & CLOSURE_SSS)) {
    inst_.film.raster_clock("subsurface");
  }

  radiance_feedback_tx_ = rt_buffer.feedback_ensure(!use_feedback_output_, extent);

  const bool modify_radiance = do_modify_radiance(inst_);

  if (use_feedback_output_ && modify_radiance) {
    /* We need to do a copy before the combine pass (otherwise we have a dependency issue) to save
     * the emission and the previous layer's radiance. */
    GPU_texture_copy(radiance_feedback_tx_, rb.combined_tx);
  }

  GPU_framebuffer_bind(combined_fb);
  offline_mark(inst_, "Combine");
  inst_.manager->submit(combine_ps_, render_view);

  if (use_feedback_output_ && !modify_radiance) {
    /* We skip writing the radiance during the combine pass. Do a simple fast copy. */
    GPU_texture_copy(radiance_feedback_tx_, rb.combined_tx);
  }

  raster_held_ = !is_refraction_layer && use_raytracing_ && inst_.film.raster_group_rays() &&
                 inst_.film.raster_hold();
  if (!raster_held_) {
    indirect_result_.release();
  }
  direct_radiance_txs_.release();

  reconstruction.finish(inst_, render_view);
  if (!is_refraction_layer && inst_.is_hwrt_engine && inst_.rt_scene.is_valid()) {
    inst_.lights.publish_direct_view();
  }

  inst_.pipelines.deferred.debug_draw(render_view, combined_fb);

  inst_.film.raster_clock("combine");
  return use_feedback_output_ ? radiance_feedback_tx_ : nullptr;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deferred Pipeline
 *
 * Closure data are written to intermediate buffer allowing screen space processing.
 * \{ */

void DeferredPipeline::begin_sync()
{
  opaque_layer_.begin_sync();
  refraction_layer_.begin_sync();
}

void DeferredPipeline::end_sync()
{
  Instance &inst = opaque_layer_.inst_;

  gpu::PipelineWarmupBatch batch;
  opaque_layer_.end_sync(
      true, refraction_layer_.is_empty(), refraction_layer_.has_transmission(), batch);
  refraction_layer_.end_sync(opaque_layer_.is_empty(), true, false, batch);
  if (!batch.jobs.is_empty()) {
    gpu::warm_graphics_pipelines(batch.jobs);
  }

  inst.pipelines.data.gbuffer_additional_data_layer_id = this->normal_layer_count() - 1;

  debug_pass_sync();
}

void DeferredPipeline::debug_pass_sync()
{
  Instance &inst = opaque_layer_.inst_;
  if (!ELEM(inst.debug_mode,
            eDebugMode::DEBUG_GBUFFER_EVALUATION,
            eDebugMode::DEBUG_GBUFFER_STORAGE))
  {
    return;
  }

  PassSimple &pass = debug_draw_ps_;
  pass.init();
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_CUSTOM);
  pass.shader_set(inst.shaders.static_shader_get(DEBUG_GBUFFER));
  pass.push_constant("debug_mode", int(inst.debug_mode));
  pass.bind_resources(inst.gbuffer);
  pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
}

void DeferredPipeline::debug_draw(draw::View &view, gpu::FrameBuffer *combined_fb)
{
  Instance &inst = opaque_layer_.inst_;
  if (!ELEM(inst.debug_mode,
            eDebugMode::DEBUG_GBUFFER_EVALUATION,
            eDebugMode::DEBUG_GBUFFER_STORAGE))
  {
    return;
  }

  switch (inst.debug_mode) {
    case eDebugMode::DEBUG_GBUFFER_EVALUATION:
      inst.info_append("Debug Mode: Deferred Lighting Cost");
      break;
    case eDebugMode::DEBUG_GBUFFER_STORAGE:
      inst.info_append("Debug Mode: Gbuffer Storage Cost");
      break;
    default:
      /* Nothing to display. */
      return;
  }

  GPU_framebuffer_bind(combined_fb);
  inst.manager->submit(debug_draw_ps_, view);
}

PassMain::Sub *DeferredPipeline::prepass_add(blender::Material *blender_mat,
                                             GPUMaterial *gpumat,
                                             bool has_motion,
                                             bool hide_from_raycast)
{
  if (blender_mat->blend_flag & MA_BL_SS_REFRACTION) {
    return refraction_layer_.prepass_add(blender_mat, gpumat, has_motion, hide_from_raycast);
  }
  return opaque_layer_.prepass_add(blender_mat, gpumat, has_motion, hide_from_raycast);
}

PassMain::Sub *DeferredPipeline::material_add(blender::Material *blender_mat, GPUMaterial *gpumat)
{
  if (blender_mat->blend_flag & MA_BL_SS_REFRACTION) {
    return refraction_layer_.material_add(blender_mat, gpumat);
  }
  return opaque_layer_.material_add(blender_mat, gpumat);
}

void DeferredPipeline::render(View & /*main_view*/,
                              View &render_view,
                              Framebuffer &prepass_fb,
                              Framebuffer &combined_fb,
                              Framebuffer &gbuffer_fb,
                              int2 extent,
                              RayTraceBuffer &rt_buffer_opaque_layer,
                              RayTraceBuffer &rt_buffer_refract_layer)
{
  gpu::Texture *feedback_tx = nullptr;

  /* Update DDGI probes once per sample before deferred layers (independent of G-Buffer/Hi-Z). */
  opaque_layer_.inst_.rt_scene.prepare(render_view);
  if (opaque_layer_.inst_.ddgi) {
    opaque_layer_.inst_.ddgi->update(render_view);
  }

  GPU_debug_group_begin("Deferred.Opaque");
  feedback_tx = opaque_layer_.render(render_view,
                                     prepass_fb,
                                     combined_fb,
                                     gbuffer_fb,
                                     extent,
                                     rt_buffer_opaque_layer,
                                     feedback_tx,
                                     false);
  GPU_debug_group_end();

  GPU_debug_group_begin("Deferred.Refract");
  feedback_tx = refraction_layer_.render(render_view,
                                         prepass_fb,
                                         combined_fb,
                                         gbuffer_fb,
                                         extent,
                                         rt_buffer_refract_layer,
                                         feedback_tx,
                                         true);
  GPU_debug_group_end();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Volume Layer
 *
 * \{ */

void VolumeLayer::sync()
{
  object_bounds_.clear();
  combined_screen_bounds_ = std::nullopt;
  use_hit_list = false;
  is_empty = true;
  finalized = false;
  has_scatter = false;
  has_absorption = false;

  draw::PassMain &layer_pass = volume_layer_ps_;
  layer_pass.init();
  layer_pass.clear_stencil(0x0u);
  {
    PassMain::Sub &pass = layer_pass.sub("occupancy_ps");
    /* Always double sided to let all fragments be invoked. */
    pass.state_set(DRW_STATE_WRITE_DEPTH);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.volume.occupancy);
    pass.bind_resources(inst_.sampling);
    occupancy_ps_ = &pass;
  }
  {
    PassMain::Sub &pass = layer_pass.sub("material_ps");
    /* Double sided with stencil equal to ensure only one fragment is invoked per pixel. */
    pass.state_set(DRW_STATE_WRITE_STENCIL | DRW_STATE_STENCIL_NEQUAL);
    pass.state_stencil(0x1u, 0x1u, 0x1u);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.volume.properties);
    pass.bind_resources(inst_.sampling);
    material_ps_ = &pass;
  }
}

PassMain::Sub *VolumeLayer::occupancy_add(const Object *ob,
                                          const blender::Material *blender_mat,
                                          GPUMaterial *gpumat)
{
  BLI_assert_msg((ob->type == OB_VOLUME) || GPU_material_has_volume_output(gpumat),
                 "Only volume material should be added here");
  bool use_fast_occupancy = (ob->type == OB_VOLUME) ||
                            (blender_mat->volume_intersection_method == MA_VOLUME_ISECT_FAST);
  use_hit_list |= !use_fast_occupancy;
  is_empty = false;

  PassMain::Sub *pass = &occupancy_ps_->sub(GPU_material_get_name(gpumat));
  pass->material_set(*inst_.manager, gpumat, true, inst_.anisotropic_filtering);
  pass->push_constant("use_fast_method", use_fast_occupancy);
  return pass;
}

PassMain::Sub *VolumeLayer::material_add(const Object *ob,
                                         const blender::Material * /*blender_mat*/,
                                         GPUMaterial *gpumat)
{
  BLI_assert_msg((ob->type == OB_VOLUME) || GPU_material_has_volume_output(gpumat),
                 "Only volume material should be added here");
  UNUSED_VARS_NDEBUG(ob);

  PassMain::Sub *pass = &material_ps_->sub(GPU_material_get_name(gpumat));
  pass->material_set(*inst_.manager, gpumat, true, inst_.anisotropic_filtering);
  if (GPU_material_flag_get(gpumat, GPU_MATFLAG_VOLUME_SCATTER)) {
    has_scatter = true;
  }
  if (GPU_material_flag_get(gpumat, GPU_MATFLAG_VOLUME_ABSORPTION)) {
    has_absorption = true;
  }
  return pass;
}

bool VolumeLayer::bounds_overlaps(const VolumeObjectBounds &object_bounds) const
{
  /* First check the biggest area. */
  if (bounds::intersect(object_bounds.screen_bounds, combined_screen_bounds_)) {
    return true;
  }
  /* Check against individual bounds to try to squeeze the new object between them. */
  for (const std::optional<Bounds<float2>> &other_aabb : object_bounds_) {
    if (bounds::intersect(object_bounds.screen_bounds, other_aabb)) {
      return true;
    }
  }
  return false;
}

void VolumeLayer::add_object_bound(const VolumeObjectBounds &object_bounds)
{
  object_bounds_.append(object_bounds.screen_bounds);
  combined_screen_bounds_ = bounds::merge(combined_screen_bounds_, object_bounds.screen_bounds);
}

void VolumeLayer::render(View &view, Texture &occupancy_tx)
{
  if (is_empty) {
    return;
  }
  if (finalized == false) {
    finalized = true;
    if (use_hit_list) {
      /* Add resolve pass only when needed. Insert after occupancy, before material pass. */
      occupancy_ps_->shader_set(inst_.shaders.static_shader_get(VOLUME_OCCUPANCY_CONVERT));
      occupancy_ps_->barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
      occupancy_ps_->draw_procedural(GPU_PRIM_TRIS, 1, 3);
    }
  }
  /* TODO(fclem): Move this clear inside the render pass. */
  occupancy_tx.clear(uint4(0u));
  inst_.manager->submit(volume_layer_ps_, view);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Volume Pipeline
 * \{ */

void VolumePipeline::sync()
{
  object_integration_range_ = std::nullopt;
  has_scatter_ = false;
  has_absorption_ = false;
  for (auto &layer : layers_) {
    layer->sync();
  }
}

void VolumePipeline::render(View &view, Texture &occupancy_tx)
{
  for (auto &layer : layers_) {
    layer->render(view, occupancy_tx);
  }
}

VolumeObjectBounds::VolumeObjectBounds(const Camera &camera,
                                       const ObjectHandle &ob_handle,
                                       int instance_index)
{
  /* TODO(fclem): For panoramic camera, we will have to do this check for each cube-face. */
  const float4x4 &view_matrix = camera.data_get().viewmat;
  /* Note in practice we only care about the projection type since we only care about 2D overlap,
   * and this is independent of FOV. */
  const float4x4 &projection_matrix = camera.data_get().winmat;

  const Bounds<float3> bounds =
      BKE_object_boundbox_get(ob_handle.object).value_or(Bounds(float3(0.0f)));

  const std::array<float3, 8> corners = bounds::corners(bounds);

  screen_bounds = std::nullopt;
  z_range = std::nullopt;

  for (const float3 &l_corner : corners) {
    float3 ws_corner = math::transform_point(ob_handle.object_to_world(instance_index), l_corner);
    /* Split view and projection for precision. */
    float3 vs_corner = math::transform_point(view_matrix, ws_corner);
    float3 ss_corner = math::project_point(projection_matrix, vs_corner);

    z_range = bounds::min_max(z_range, vs_corner.z);
    if (camera.is_perspective() && vs_corner.z >= 1.0e-8f) {
      /* If the object is crossing the z=0 plane, we can't determine its 2D bounds easily.
       * In this case, consider the object covering the whole screen.
       * Still continue the loop for the Z range. */
      screen_bounds = Bounds<float2>(float2(-1.0f), float2(1.0f));
    }
    else {
      screen_bounds = bounds::min_max(screen_bounds, ss_corner.xy());
    }
  }
}

VolumeLayer *VolumePipeline::register_and_get_layer(const VolumeObjectBounds &object_bounds)
{
  if (math::reduce_max(object_bounds.screen_bounds->size()) < 1e-5) {
    /* WORKAROUND(fclem): Fixes an issue with 0 scaled object (see #132889).
     * Is likely to be an issue somewhere else in the pipeline but it is hard to find. */
    return nullptr;
  }

  object_integration_range_ = bounds::merge(object_integration_range_, object_bounds.z_range);

  /* Do linear search in all layers in order. This can be optimized. */
  for (auto &layer : layers_) {
    if (!layer->bounds_overlaps(object_bounds)) {
      layer->add_object_bound(object_bounds);
      return layer.get();
    }
  }
  /* No non-overlapping layer found. Create new one. */
  int64_t index = layers_.append_and_get_index(std::make_unique<VolumeLayer>(inst_));
  (*layers_[index]).add_object_bound(object_bounds);
  return layers_[index].get();
}

std::optional<Bounds<float>> VolumePipeline::object_integration_range() const
{
  return object_integration_range_;
}

bool VolumePipeline::use_hit_list() const
{
  for (const auto &layer : layers_) {
    if (layer->use_hit_list) {
      return true;
    }
  }
  return false;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deferred Probe Pipeline
 *
 * Closure data are written to intermediate buffer allowing screen space processing.
 * \{ */

void DeferredProbePipeline::begin_sync()
{
  opaque_layer_.prepass_.init({}, false);

  opaque_layer_.gbuffer_pass_sync(inst_);
}

void DeferredProbePipeline::end_sync()
{
  opaque_layer_.prepass_.end_sync();
  if (!opaque_layer_.gbuffer_ps_.is_empty()) {
    PassSimple &pass = eval_light_ps_;
    pass.init();
    /* Use depth test to reject background pixels. */
    pass.state_set(DRW_STATE_DEPTH_LESS | DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_ADD_FULL);
    pass.shader_set(inst_.shaders.static_shader_get(DEFERRED_CAPTURE_EVAL));
    pass.bind_image(RBUFS_COLOR_SLOT, &inst_.render_buffers.rp_color_tx);
    pass.bind_image(RBUFS_VALUE_SLOT, &inst_.render_buffers.rp_value_tx);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_resources(inst_.lights);
    pass.bind_resources(inst_.shadows);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.volume_probes);
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }
}

PassMain::Sub *DeferredProbePipeline::prepass_add(blender::Material *blender_mat,
                                                  GPUMaterial *gpumat,
                                                  bool hide_from_raycast)
{
  return opaque_layer_.prepass_.add(blender_mat, gpumat, false, hide_from_raycast);
}

PassMain::Sub *DeferredProbePipeline::material_add(blender::Material *blender_mat,
                                                   GPUMaterial *gpumat)
{
  eClosureBits closure_bits = shader_closure_bits_from_flag(gpumat);
  if (closure_bits == eClosureBits(0)) {
    /* Fix the case where there is no active closure in the shader.
     * In this case we force the evaluation of emission to avoid disabling the entire layer by
     * accident, see #126459. */
    closure_bits |= CLOSURE_EMISSION;
  }
  opaque_layer_.closure_bits_ |= closure_bits;
  opaque_layer_.closure_count_ = max_ii(opaque_layer_.closure_count_, count_bits_i(closure_bits));

  PassMain::Sub *pass = opaque_layer_.get_gbuffer_subpass(blender_mat, gpumat);
  return &pass->sub(GPU_material_get_name(gpumat));
}

void DeferredProbePipeline::render(View &view,
                                   Framebuffer &prepass_fb,
                                   Framebuffer &combined_fb,
                                   Framebuffer &gbuffer_fb,
                                   int2 extent)
{
  GPU_debug_group_begin("Probe.Render");

  opaque_layer_.radiance_behind_tx_ = dummy_black;

  prepass_fb.bind();
  prepass_fb.clear_depth(inst_.film.depth.clear_value);
  prepass_fb.clear_color(float4(0.0f));
  opaque_layer_.prepass_.render(view, inst_.render_buffers.depth_tx, true);

  inst_.hiz_buffer.set_source(&inst_.render_buffers.depth_tx);
  inst_.hiz_buffer.update();

  inst_.lights.set_view(view, extent);
  inst_.shadows.render(view, extent);
  inst_.volume_probes.set_view(view);
  inst_.sphere_probes.set_view(view);

  /* Update for lighting pass. */
  inst_.hiz_buffer.update();

  inst_.gbuffer.bind(gbuffer_fb);
  inst_.manager->submit(opaque_layer_.gbuffer_ps_, view);

  combined_fb.bind();
  inst_.manager->submit(eval_light_ps_, view);

  GPU_debug_group_end();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deferred Planar Probe Pipeline
 *
 * \{ */

void PlanarProbePipeline::begin_sync()
{
  prepass_.init(DRW_STATE_NO_DRAW, false, true, [&](PassMain &pass) {
    pass.bind_ubo(CLIP_PLANE_BUF, inst_.planar_probes.world_clip_buf_);
  });

  this->gbuffer_pass_sync(inst_);

  closure_bits_ = CLOSURE_NONE;
  closure_count_ = 0;
}

void PlanarProbePipeline::end_sync()
{
  prepass_.end_sync();
  if (!gbuffer_ps_.is_empty()) {
    PassSimple &pass = eval_light_ps_;
    pass.init();
    pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_ADD_FULL | DRW_STATE_DEPTH_LESS);
    pass.shader_set(inst_.shaders.static_shader_get(DEFERRED_PLANAR_EVAL));
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_resources(inst_.lights);
    pass.bind_resources(inst_.shadows);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.sphere_probes);
    pass.bind_resources(inst_.volume_probes);
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }
}

PassMain::Sub *PlanarProbePipeline::prepass_add(blender::Material *blender_mat,
                                                GPUMaterial *gpumat,
                                                bool hide_from_raycast)
{
  return prepass_.add(blender_mat, gpumat, false, hide_from_raycast);
}

PassMain::Sub *PlanarProbePipeline::material_add(blender::Material *blender_mat,
                                                 GPUMaterial *gpumat)
{
  eClosureBits closure_bits = shader_closure_bits_from_flag(gpumat);
  if (closure_bits == eClosureBits(0)) {
    /* Fix the case where there is no active closure in the shader.
     * In this case we force the evaluation of emission to avoid disabling the entire layer by
     * accident, see #126459. */
    closure_bits |= CLOSURE_EMISSION;
  }
  closure_bits_ |= closure_bits;
  closure_count_ = max_ii(closure_count_, count_bits_i(closure_bits));

  PassMain::Sub *pass = get_gbuffer_subpass(blender_mat, gpumat);
  return &pass->sub(GPU_material_get_name(gpumat));
}

void PlanarProbePipeline::render(View &view,
                                 gpu::Texture *depth_layer_tx,
                                 Framebuffer &prepass_fb,
                                 Framebuffer &gbuffer_fb,
                                 Framebuffer &combined_fb,
                                 int2 extent)
{
  GPU_debug_group_begin("Planar.Capture");

  radiance_behind_tx_ = dummy_black_;

  inst_.pipelines.data.ray_type = RAY_TYPE_GLOSSY;
  inst_.uniform_data.pipeline.push_update();

  GPU_framebuffer_bind(prepass_fb);
  GPU_framebuffer_clear_depth(prepass_fb, inst_.film.depth.clear_value);
  prepass_.render(view, depth_layer_tx, true);

  /* TODO(fclem): This is the only place where we use the layer source to HiZ.
   * This is because the texture layer view is still a layer texture. */
  inst_.hiz_buffer.set_source(&depth_layer_tx, 0);
  inst_.hiz_buffer.update();

  inst_.lights.set_view(view, extent);
  inst_.shadows.render(view, extent);
  inst_.volume_probes.set_view(view);
  inst_.sphere_probes.set_view(view);

  inst_.gbuffer.bind(gbuffer_fb, true);
  inst_.manager->submit(gbuffer_ps_, view);

  GPU_framebuffer_bind(combined_fb);
  inst_.manager->submit(eval_light_ps_, view);

  inst_.pipelines.data.ray_type = RAY_TYPE_CAMERA;
  inst_.uniform_data.pipeline.push_update();

  GPU_debug_group_end();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Capture Pipeline
 *
 * \{ */

void CapturePipeline::sync()
{
  surface_ps_.init();
  /* Surfel output is done using a SSBO, so no need for a fragment shader output color or depth. */
  /* WORKAROUND: Avoid rasterizer discard, but the shaders actually use no fragment output. */
  surface_ps_.state_set(DRW_STATE_WRITE_STENCIL);
  surface_ps_.framebuffer_set(&inst_.volume_probes.bake.empty_raster_fb_);

  surface_ps_.bind_ssbo(SURFEL_BUF_SLOT, &inst_.volume_probes.bake.surfels_buf_);
  surface_ps_.bind_ssbo(CAPTURE_BUF_SLOT, &inst_.volume_probes.bake.capture_info_buf_);

  surface_ps_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
  /* TODO(fclem): Remove. Bind to get the camera data,
   * but there should be no view dependent behavior during capture. */
  surface_ps_.bind_resources(inst_.uniform_data);
}

PassMain::Sub *CapturePipeline::surface_material_add(Object *ob,
                                                     blender::Material *blender_mat,
                                                     GPUMaterial *gpumat)
{
  if (pointcloud_is_gsplat(ob)) {
    /* GSplat objects are not currently supported by volume probe captures, so we do not sync. */
    return nullptr;
  }

  PassMain::Sub &sub_pass = surface_ps_.sub(GPU_material_get_name(gpumat));
  GPUPass *gpupass = GPU_material_get_pass(gpumat);
  sub_pass.shader_set(GPU_pass_shader_get(gpupass));
  sub_pass.push_constant("is_double_sided",
                         bool(blender_mat->blend_flag & MA_BL_LIGHTPROBE_VOLUME_DOUBLE_SIDED));
  return &sub_pass;
}

void CapturePipeline::render(View &view)
{
  inst_.manager->submit(surface_ps_, view);
}

/** \} */

}  // namespace blender::eevee
