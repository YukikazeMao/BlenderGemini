/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * An instance contains all structures needed to do a complete render.
 */

#include <cstdio>

#include "CLG_log.h"

#include "BKE_camera.h"
#include "BKE_global.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"

#include "BLI_path_utils.hh"
#include "BLI_rect.hh"
#include "BLI_time.hh"
#include "engines/eevee_hwrt/hwrt_film.hh"
#include "GPU_capabilities.hh"
#include "BLI_timecode.hh"

#include "BLT_translation.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_camera_types.h"
#include "DNA_lightprobe_types.h"
#include "DNA_modifier_types.h"

#include "ED_screen.hh"
#include "ED_view3d.hh"
#include "GPU_context.hh"
#include "GPU_pass.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_compute.hh"
#include "GPU_texture.hh"
#include "gpu_shader_create_info.hh"
#include "MEM_guardedalloc.h"
#include "GPU_work_in_flight.hh"
#include "IMB_imbuf_types.hh"

#include "RE_pipeline.h"

#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include <atomic>
#include "engines/eevee_hwrt/hwrt_options.hh"

#include "DNA_particle_types.h"

#include "draw_context_private.hh"
#include "draw_debug.hh"
#include "draw_view_data.hh"

namespace blender::eevee {

CLG_LogRef Instance::log = {"eevee"};

void *Instance::debug_scope_render_frame = nullptr;
void *Instance::debug_scope_render_sample = nullptr;
void *Instance::debug_scope_irradiance_setup = nullptr;
void *Instance::debug_scope_irradiance_sample = nullptr;

/* -------------------------------------------------------------------- */
/** \name Initialization
 *
 * Initialization functions need to be called once at the start of a frame.
 * Active camera, render extent and enabled render passes are immutable until next init.
 * This takes care of resizing output buffers and view in case a parameter changed.
 * IMPORTANT: xxx.init() functions are NOT meant to acquire and allocate DRW resources.
 * Any attempt to do so will likely produce use after free situations.
 * \{ */

const SceneEEVEE &Instance::settings() const
{
  return is_hwrt_engine ? scene->hwrt.raster : scene->eevee;
}

bool Instance::wants_hwrt_shadows() const
{
  return is_hwrt_engine && scene->hwrt.shadow_mode != 0 &&
         (settings().flag & SCE_EEVEE_SHADOW_ENABLED) && use_scene_lights() &&
         !is_baking() && !camera.is_panoramic();
}

bool Instance::use_rt_reconstruction() const
{
  const bool final_nrd = !is_viewport() && !is_baking() &&
                         scene->hwrt.viewport_reconstruction == 4;
  const int oidn = final_nrd ? SCE_EEVEE_OIDN_RENDER : SCE_EEVEE_OIDN_VIEWPORT;
  return is_hwrt_engine && (final_nrd || (is_viewport() && !is_viewport_image_render)) &&
         scene->hwrt.viewport_reconstruction > 0 && scene->hwrt.viewport_reconstruction <= 4 &&
         scene->hwrt.debug_mode == 0 &&
         !camera.is_panoramic() && !(settings().oidn_flags & oidn) &&
         !(settings().flag & SCE_EEVEE_DLAA_ENABLED);
}

bool Instance::full_gi_environment() const
{
  return wants_hwrt_gi() &&
         ((scene->hwrt.gi_features & 16) != 0 || BLI_getenv("BLENDER_HWRT_FULL_ENV"));
}

bool Instance::wants_hwrt_gi() const
{
  return is_hwrt_engine && scene->hwrt.gi_mode == 1 && !is_baking() &&
         !use_studio_light() && !camera.is_panoramic() &&
         GPU_max_compute_shader_storage_blocks() >= 18;
}

static void trace_view_phase(const char *phase);

void Instance::init()
{
  this->draw_ctx = DRW_context_get();

  Depsgraph *depsgraph = draw_ctx->depsgraph;
  Scene *scene = draw_ctx->scene;
  View3D *v3d = draw_ctx->v3d;
  ARegion *region = draw_ctx->region;
  RegionView3D *rv3d = draw_ctx->rv3d;

  DefaultTextureList *dtxl = draw_ctx->viewport_texture_list_get();
  int2 size = int2(GPU_texture_width(dtxl->color), GPU_texture_height(dtxl->color));

  draw::View &default_view = draw::View::default_get();

  Object *camera = nullptr;
  /* Get render borders. */
  rcti rect;
  BLI_rcti_init(&rect, 0, size[0], 0, size[1]);
  rcti visible_rect = rect;
  if (v3d) {
    if (rv3d && (rv3d->persp == RV3D_CAMOB)) {
      camera = v3d->camera;
    }
    /* Panoramic camera need the full film, none of the border resize below apply.
     * TODO: passepartout crop is unsupported for panoramic camera.
     * Could reuse the uv_scale/uv_bias remap already used for camera shift (see Camera::sync). */
    const bool is_panoramic_camera =
        camera && camera->type == OB_CAMERA &&
        reinterpret_cast<const blender::Camera *>(camera->data)->type == CAM_PANO;

    if (draw_ctx->is_viewport_image_render() || draw_ctx->is_viewport_xr()) {
      if (camera) {
        if (!is_panoramic_camera && (scene->r.mode & R_BORDER)) {
          rect.xmin = scene->r.border.xmin * size[0];
          rect.ymin = scene->r.border.ymin * size[1];
          rect.xmax = scene->r.border.xmax * size[0];
          rect.ymax = scene->r.border.ymax * size[1];
        }
      }
      else if (v3d->flag2 & V3D_RENDER_BORDER) {
        rect.xmin = v3d->render_border.xmin * size[0];
        rect.ymin = v3d->render_border.ymin * size[1];
        rect.xmax = v3d->render_border.xmax * size[0];
        rect.ymax = v3d->render_border.ymax * size[1];
      }
    }
    else {
      rctf border;
      if (rv3d && !is_panoramic_camera &&
          BKE_camera_view_render_border(
              scene, depsgraph, v3d, rv3d, size[0], size[1], &border, nullptr))
      {
        BLI_rcti_rctf_copy_floor(&rect, &border);
      }
    }
    /* Clamp it to the viewport area. */
    rect.xmin = max(rect.xmin, 0);
    rect.ymin = max(rect.ymin, 0);
    rect.xmax = min(rect.xmax, size.x);
    rect.ymax = min(rect.ymax, size.y);

    if (draw_ctx->is_viewport_image_render() || draw_ctx->is_viewport_xr()) {
      const float2 vp_size = draw_ctx->viewport_size_get();
      visible_rect.xmax = vp_size[0];
      visible_rect.ymax = vp_size[1];
      visible_rect.xmin = visible_rect.ymin = 0;
    }
    else {
      visible_rect = *ED_region_visible_rect(region);
    }
  }

  init(size, &rect, &visible_rect, nullptr, depsgraph, camera, nullptr, &default_view, v3d, rv3d);
}

void Instance::init(const int2 &output_res,
                    const rcti *output_rect,
                    const rcti *visible_rect,
                    RenderEngine *render_,
                    Depsgraph *depsgraph_,
                    Object *camera_object_,
                    const RenderLayer *render_layer_,
                    View *drw_view_,
                    const View3D *v3d_,
                    const RegionView3D *rv3d_)
{
  this->draw_ctx = DRW_context_get();

  trace_view_phase("init");
  render = render_;
  depsgraph = depsgraph_;
  camera_orig_object = camera_object_;
  render_layer = render_layer_;
  drw_view = drw_view_;
  v3d = v3d_;
  rv3d = rv3d_;
  manager = DRW_manager_get();
  update_eval_members();

  info_ = "";

  if (is_viewport()) {
    is_image_render = draw_ctx->is_image_render();
    is_viewport_image_render = draw_ctx->is_viewport_image_render();
    is_playback = draw_ctx->is_playback();
    is_navigating = draw_ctx->is_navigating();
    is_painting = draw_ctx->is_painting();
    is_transforming = draw_ctx->is_transforming();
    draw_overlays = v3d && (v3d->flag2 & V3D_HIDE_OVERLAYS) == 0;

    /* Note: Do not update the value here as we use it during sync for checking ID updates. */
    if (depsgraph_last_update_ != DEG_get_update_count(depsgraph)) {
      sampling.reset();
    }
    if (assign_if_different(is_viewport_compositor_used, draw_ctx->is_viewport_compositor_used()))
    {
      sampling.reset();
    }
    if (assign_if_different(debug_mode, eDebugMode(G.debug_value))) {
      sampling.reset();
    }
    if (output_res != film.display_extent_get()) {
      sampling.reset();
    }
    if (output_rect) {
      int2 offset = int2(output_rect->xmin, output_rect->ymin);
      int2 extent = int2(BLI_rcti_size_x(output_rect), BLI_rcti_size_y(output_rect));
      if (offset != film.get_data().offset || extent != film.get_data().extent) {
        sampling.reset();
      }
    }
    if (assign_if_different(overlays_enabled_, v3d && !(v3d->flag2 & V3D_HIDE_OVERLAYS))) {
      sampling.reset();
    }
    if (is_painting) {
      sampling.reset();
    }
    if (is_navigating && settings().flag & SCE_EEVEE_SHADOW_JITTERED_VIEWPORT) {
      sampling.reset();
    }
    if (is_playback) {
      sampling.reset();
    }
  }
  else {
    is_image_render = true;
  }

  rcti lookdev_rect = *visible_rect;
  if (is_viewport() && v3d && rv3d && rv3d->persp == RV3D_CAMOB && v3d->camera &&
      !draw_ctx->is_viewport_image_render() && !draw_ctx->is_viewport_xr())
  {
    /* Anchor reference spheres to camera border. */
    const rctf camera_border = BKE_camera_view_border(scene,
                                                      depsgraph,
                                                      v3d,
                                                      rv3d,
                                                      draw_ctx->region->winx,
                                                      draw_ctx->region->winy,
                                                      false,
                                                      false,
                                                      false);
    BLI_rcti_rctf_copy(&lookdev_rect, &camera_border);
  }

  anisotropic_filtering = GPU_anisotropic_filtering_flags(scene->r.anisotropic_filter);

  sampling.init(scene);
  int2 init_film_extent = output_res;
  if (output_rect && !BLI_rcti_is_empty(output_rect)) {
    init_film_extent = int2(BLI_rcti_size_x(output_rect), BLI_rcti_size_y(output_rect));
  }
  camera.init(init_film_extent);
  film.init(output_res, output_rect);
  render_buffers.init();
  ambient_occlusion.init();
  velocity.init();
  raytracing.init();
  if (ddgi) {
    ddgi->init();
  }
  if (rt_thickness) {
    rt_thickness->init();
  }
  vbao.init();
  depth_of_field.init();
  shadows.init();
  motion_blur.init();
  main_view.init();
  light_probes.init();
  planar_probes.init();
  portals.init();
  /* Irradiance Cache needs reflection probes to be initialized. */
  sphere_probes.init();
  volume_probes.init();
  volume.init();
  lookdev.init(&lookdev_rect);

  /* Request static shaders */
  const ShaderGroups output_shaders = is_hwrt_engine ? HWRT_FILM_SHADERS : FILM_SHADERS;
  ShaderGroups shader_request = DEFERRED_LIGHTING_SHADERS | SHADOW_SHADERS | output_shaders |
                                HIZ_SHADERS | SPHERE_PROBE_SHADERS | VOLUME_PROBE_SHADERS |
                                LIGHT_CULLING_SHADERS;
  SET_FLAG_FROM_TEST(shader_request, depth_of_field.enabled(), DEPTH_OF_FIELD_SHADERS);
  SET_FLAG_FROM_TEST(shader_request, needs_planar_probe_passes(), DEFERRED_PLANAR_SHADERS);
  SET_FLAG_FROM_TEST(shader_request, needs_lightprobe_sphere_passes(), DEFERRED_CAPTURE_SHADERS);
  SET_FLAG_FROM_TEST(shader_request, motion_blur.postfx_enabled(), MOTION_BLUR_SHADERS);
  SET_FLAG_FROM_TEST(shader_request, raytracing.use_fast_gi(), FAST_GI_SHADERS);
  SET_FLAG_FROM_TEST(shader_request, raytracing.use_raytracing(), RAYTRACING_SHADERS);

  if (is_hwrt_engine && is_viewport() && !is_viewport_image_render && GPU_ray_query_support() &&
      !BLI_getenv("BLENDER_HWRT_SERIAL_START"))
  {
    /* Opportunistic only. Do not add an extra readiness barrier for unused paths. */
    ShaderGroups warm = ShaderGroups::NONE;
    if (is_hwrt_engine && scene->hwrt.gi_mode == 1 && GPU_max_compute_shader_storage_blocks() < 18) {
      info_append_i18n("Hardware GI requires 18 storage buffers. Using the compatible lighting path");
    }
    SET_FLAG_FROM_TEST(warm, wants_hwrt_gi(), HWRT_VIEW_GI);
    SET_FLAG_FROM_TEST(warm, wants_hwrt_shadows(), HWRT_VIEW_SHADOW);
    SET_FLAG_FROM_TEST(warm, raytracing.wants_hwrt(), HWRT_VIEW_REFLECTION);
    shaders.static_shaders_load_async(warm);
  }

  loaded_shaders = ShaderGroups::NONE;
  loaded_shaders |= shaders.static_shaders_load_async(shader_request);
  loaded_shaders |= materials.default_materials_load_async();

  if (is_image_render) {
    /* Ensure all deferred shaders have been compiled to kick-start asynchronous specialization. */
    loaded_shaders |= shaders.static_shaders_wait_ready(DEFERRED_LIGHTING_SHADERS);
  }

  if (loaded_shaders & DEFERRED_LIGHTING_SHADERS) {
    bool ready = shaders.request_specializations(
        is_image_render,
        render_buffers.data.shadow_id,
        shadows.get_data().ray_count,
        shadows.get_data().step_count,
        DeferredLayer::do_split_direct_indirect_radiance(*this),
        DeferredLayer::do_merge_direct_indirect_eval(*this));
    SET_FLAG_FROM_TEST(loaded_shaders, ready, DEFERRED_LIGHTING_SHADERS);
  }

  if (is_image_render) {
    loaded_shaders |= shaders.static_shaders_wait_ready(shader_request);
    loaded_shaders |= materials.default_materials_wait_ready();
  }

  /* Needed bits to be able to display something to the screen. */
  needed_shaders = shader_request | DEFAULT_MATERIALS;

  skip_render_ = !is_loaded(needed_shaders) || !film.is_valid_render_extent();

  if (!samples_in_flight) {
    /* Let the next shutter sync overlap the last submitted sample. */
    bool deep = is_image_render && !is_viewport() && !is_hwrt_engine && !ddgi_active() &&
                      !is_baking() && motion_blur.postfx_enabled() && G.background &&
                      GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
                      !BLI_getenv("EEVEE_THREE_SLOTS") && GPU_mem_stats_supported() &&
                      render && !(render->flag & RE_ENGINE_PREVIEW) && !camera.is_panoramic() &&
                      !(scene->r.scemode & R_MULTIVIEW);
    if (deep) {
      int total = 0, available = 0;
      GPU_mem_stats_get(&total, &available);
      /* Leave room for attachments and staging at large output sizes. */
      const int64_t pixels = int64_t(render->resolution_x) * render->resolution_y;
      deep = total > 0 && available > std::max<int64_t>(
          std::max(total / 4, 1024 * 1024), pixels * 128 / 1024);
    }
    if (is_hwrt_engine && is_image_render && !is_viewport() && !is_baking() &&
        GPU_backend_get_type() == GPU_BACKEND_VULKAN && render &&
        !(render->flag & RE_ENGINE_PREVIEW) && !(scene->r.scemode & R_MULTIVIEW) &&
        !camera.is_panoramic() && hwrt::Options::flag("BLENDER_HWRT_OUTPUT_QUEUE", true))
    {
      /* Vulkan keeps resources live until the recorded timeline value is
       * retired. Never reuse a slot early and never grow an unbounded queue. */
      rt_in_flight = hwrt::Options::integer("BLENDER_HWRT_OUTPUT_DEPTH", 2, 1, 3);
      if (GPU_mem_stats_supported()) {
        int total = 0, available = 0;
        GPU_mem_stats_get(&total, &available);
        if (total > 0 && available < std::max(total / 8, 512 * 1024)) {
          rt_in_flight = 1;
        }
      }
    }
    samples_in_flight = gpu::WorkInFlight::create(rt_in_flight ? rt_in_flight : deep ? 5 : 3);
  }
}

void Instance::init_light_bake(Depsgraph *depsgraph, draw::Manager *manager)
{
  this->depsgraph = depsgraph;
  this->manager = manager;
  camera_orig_object = nullptr;
  render = nullptr;
  render_layer = nullptr;
  drw_view = nullptr;
  v3d = nullptr;
  rv3d = nullptr;
  update_eval_members();

  is_light_bake = true;
  debug_mode = eDebugMode(G.debug_value);
  info_ = "";

  sampling.init(scene);
  camera.init();
  /* Film isn't used but init to avoid side effects in other module. */
  rcti empty_rect{0, 0, 0, 0};
  film.init(int2(1), &empty_rect);
  render_buffers.init();
  ambient_occlusion.init();
  velocity.init();
  raytracing.init();
  if (ddgi) {
    ddgi->init();
  }
  if (rt_thickness) {
    rt_thickness->init();
  }
  vbao.init();
  depth_of_field.init();
  shadows.init();
  motion_blur.init();
  main_view.init();
  light_probes.init();
  planar_probes.init();
  portals.init();
  /* Irradiance Cache needs reflection probes to be initialized. */
  sphere_probes.init();
  volume_probes.init();
  volume.init();
  lookdev.init(&empty_rect);

  needed_shaders = IRRADIANCE_BAKE_SHADERS | SHADOW_SHADERS | SURFEL_SHADERS;
  shaders.static_shaders_load_async(needed_shaders);
  shaders.static_shaders_wait_ready(needed_shaders);
}

void Instance::set_time(float time)
{
  BLI_assert(render);
  DRW_render_set_time(render, depsgraph, floorf(time), fractf(time));
  update_eval_members();
}

void Instance::update_eval_members()
{
  scene = DEG_get_evaluated_scene(depsgraph);
  view_layer = DEG_get_evaluated_view_layer(depsgraph);
  camera_eval_object = (camera_orig_object) ? DEG_get_evaluated(depsgraph, camera_orig_object) :
                                              nullptr;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sync
 *
 * Sync will gather data from the scene that can change over a time step (i.e: motion steps).
 * IMPORTANT: xxx.sync() functions area responsible for creating DRW resources as
 * well as querying temp texture pool. All DRWPasses should be ready by the end end_sync().
 * \{ */

/* Opt-in viewport host spans. Wall time includes waits for earlier GPU submissions. */
static void trace_view_phase(const char *phase)
{
  static const bool enabled = BLI_getenv("EEVEE_VIEW_TRACE") != nullptr;
  if (enabled) {
    std::fprintf(stderr, "ViewPhase %s %.9f\n", phase, BLI_time_now_seconds());
  }
}

void Instance::begin_sync()
{
  trace_view_phase("begin");
  /* Needs to be first for sun light parameters.
   * Also not skipped to be able to request world shader.
   * If engine shaders are not ready, will skip the pipeline sync. */
  world.sync();

  if (skip_render_) {
    return;
  }

  if (is_hwrt_engine && !is_viewport()) {
    film.offline_begin();
  }
  materials.begin_sync();
  velocity.begin_sync(); /* NOTE: Also syncs camera. */
  lights.begin_sync();
  shadows.begin_sync();
  volume.begin_sync();
  pipelines.begin_sync();
  portals.begin_sync();
  cryptomatte.begin_sync();
  sphere_probes.begin_sync();
  light_probes.begin_sync();
  film.raster_sync_begin();

  depth_of_field.sync();
  raytracing.sync();
  motion_blur.sync();
  hiz_buffer.sync();
  main_view.sync();
  film.sync();
  ambient_occlusion.sync();
  vbao.sync();
  if (ddgi) {
    ddgi->begin_sync();
  }
  hwrt_raster_geometry = false;
  hwrt_map_casters = false;
  RTSceneModule::Consumers consumers{};
  consumers.probes = ddgi && ddgi->wants_rt_scene();
  consumers.reflections = raytracing.wants_hwrt();
  consumers.shadows = wants_hwrt_shadows();
  consumers.diffuse = wants_hwrt_gi();
  rt_scene.begin_sync(consumers);
  if (rt_thickness) {
    rt_thickness->begin_sync();
  }
  outline.begin_sync();
  volume_probes.sync();
  lookdev.sync();

  use_surfaces = (view_layer->layflag & SCE_LAY_SOLID) != 0;
  use_curves = (view_layer->layflag & SCE_LAY_STRAND) != 0;
  use_volumes = (view_layer->layflag & SCE_LAY_VOLUMES) != 0;

  if (is_light_bake) {
    /* Do not use render layer visibility during bake.
     * NOTE: This is arbitrary and could be changed if needed. */
    use_surfaces = use_curves = use_volumes = true;
  }

  if (is_viewport() && velocity.camera_has_motion()) {
    sampling.reset();
  }
}

void Instance::object_sync(ObjectRef &ob_ref, Manager & /*manager*/)
{
  if (skip_render_) {
    return;
  }

  Object *ob = ob_ref.object;
  const bool is_renderable_type = ELEM(ob->type,
                                       OB_CURVES,
                                       OB_GREASE_PENCIL,
                                       OB_MESH,
                                       OB_POINTCLOUD,
                                       OB_VOLUME,
                                       OB_LAMP,
                                       OB_LIGHTPROBE);
  const int ob_visibility = DRW_object_visibility_in_active_context(ob);
  const bool partsys_is_visible = (ob_visibility & OB_VISIBLE_PARTICLES) != 0 &&
                                  (ob->type == OB_MESH);
  const bool object_is_visible = DRW_object_is_renderable(ob) &&
                                 (ob_visibility & OB_VISIBLE_SELF) != 0;

  if (!is_renderable_type || (!partsys_is_visible && !object_is_visible)) {
    return;
  }

  if (is_hwrt_engine && film.offline_inspecting()) {
    film.offline_object(*ob, ob_ref.is_dupli() || ob_ref.instances_count() != 1);
  }

  if (partsys_is_visible && ob != draw_ctx->object_edit) {
    auto sync_hair = [&](const HairParticleInfo &info) { sync.sync_curves(ob_ref, &info); };
    foreach_hair_particle(*this, ob_ref, sync_hair);
  }

  if (film.raster_active()) {
    film.raster_visible_object(ob_ref);
  }

  if (object_is_visible) {
    switch (ob->type) {
      case OB_LAMP:
        lights.sync_light(ob_ref);
        rt_scene.sync_object(ob_ref);
        break;
      case OB_MESH:
        if (!sync.sync_sculpt(ob_ref)) {
          sync.sync_mesh(ob_ref);
        }
        rt_scene.sync_object(ob_ref);
        break;
      case OB_POINTCLOUD:
        sync.sync_pointcloud(ob_ref);
        break;
      case OB_VOLUME:
        sync.sync_volume(ob_ref);
        break;
      case OB_CURVES:
        sync.sync_curves(ob_ref);
        break;
      case OB_LIGHTPROBE:
        light_probes.sync_probe(ob_ref);
        if (ddgi) {
          ddgi->sync_object(ob_ref);
        }
        break;
      default:
        break;
    }
  }
}

void Instance::end_sync()
{
  trace_view_phase("objects");
  if (skip_render_) {
    /* We might run in the case where the next check sets skip_render_ to false after the
     * begin_sync was skipped, which would call `end_sync` function with invalid data. */
    return;
  }

  bool use_sss = pipelines.deferred.closure_bits_get() & CLOSURE_SSS;
  bool use_volume = volume.will_enable();

  ShaderGroups request_bits = NONE;
  SET_FLAG_FROM_TEST(request_bits, use_sss, SUBSURFACE_SHADERS);
  SET_FLAG_FROM_TEST(request_bits, use_volume, VOLUME_EVAL_SHADERS);
  loaded_shaders |= shaders.static_shaders_load_async(request_bits);
  needed_shaders |= request_bits;

  if (is_image_render) {
    loaded_shaders |= shaders.static_shaders_wait_ready(request_bits);
  }

  /* Reset temporal accumulation if new textures will be loaded this frame to avoid ghosting. */
  if (is_viewport() && manager->has_deferred_textures()) {
    sampling.reset();
  }

  velocity.end_sync();
  volume.end_sync();  /* Needs to be before shadows. */
  shadows.end_sync(); /* Needs to be before lights. */
  lights.end_sync();
  if (ddgi) {
    ddgi->select_closest_volume();
  }
  const bool trace_rt = is_hwrt_engine && !is_viewport() && hwrt::film_options().trace;
  const double rt_start = trace_rt ? BLI_time_now_seconds() : 0.0;
  trace_view_phase("rt");
  const RTSceneModule::Changes changes = rt_scene.end_sync(
      ddgi ? ddgi->active_volume_transform() : nullptr);
  const double rt_end = trace_rt ? BLI_time_now_seconds() : 0.0;
  trace_view_phase("finish");
  volume.finish_lighting();
  rt_scene.finish_fragments();
  if (trace_rt) {
    std::fprintf(stderr, "FilmRTScene frame=%d build=%.4f fragments=%.4f\n",
                 scene->r.cfra, 1e3 * (rt_end - rt_start),
                 1e3 * (BLI_time_now_seconds() - rt_end));
  }
  if (is_hwrt_engine && !is_baking() && !use_studio_light()) {
    const bool secondary = raytracing.wants_hwrt() || wants_hwrt_gi();
    const bool requested = secondary || wants_hwrt_shadows();
    if (camera.is_panoramic() && (scene->hwrt.gi_mode || scene->hwrt.shadow_mode)) {
      info_append_i18n("Panoramic view uses raster shadows with ray traced GI disabled");
    }
    if (hwrt_map_casters && wants_hwrt_shadows()) {
      info_append_i18n("Curves, hair or point clouds cast shadows using shadow maps");
    }
    if (secondary && hwrt_raster_geometry) {
      info_append_i18n("Curves, hair and point clouds are visible to rasterization only");
    }
    /* Background sampling resynchronizes queued fallback materials before it
     * renders. An empty first sync is not the final ray scene. Persisting its
     * warning would also invalidate a completed animation frame. */
    const bool retrying = !is_viewport() &&
                          (materials.queued_shaders_count > 0 || materials.queued_textures_count > 0);
    if (requested && !rt_scene.is_valid() && !retrying) {
      info_append_i18n("No traceable mesh geometry. Using raster lighting");
    }
    if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
      std::fprintf(stderr,
                   "HWRTCoverage pano=%d raster_only=%d map_casters=%d requested=%d valid=%d "
                   "lights=%d\n",
                   int(camera.is_panoramic()), int(hwrt_raster_geometry), int(hwrt_map_casters),
                   int(requested), int(rt_scene.is_valid()), lights.hwrt_shadow_count());
    }
  }
  if (ddgi) {
    ddgi->end_sync(changes); /* Can reset accumulation when probe settings change. */
  }
  if (rt_thickness) {
    rt_thickness->end_sync();
  }
  sampling.end_sync();
  subsurface.end_sync();
  film.end_sync();
  cryptomatte.end_sync();
  trace_view_phase("pipeline");
  pipelines.end_sync();
  outline.sync();
  light_probes.end_sync();
  sphere_probes.end_sync();
  planar_probes.end_sync();
  trace_view_phase("synced");
  portals.end_sync();

  depsgraph_last_update_ = DEG_get_update_count(depsgraph);
}

void Instance::render_sync()
{
  const double sync_start = BLI_time_now_seconds();
  manager->begin_sync();

  begin_sync();
  film.raster_clock("sync_begin");
  const bool measure = is_hwrt_engine && hwrt::film_options().trace;
  const double start_objects = measure ? BLI_time_now_seconds() : 0.0;

  DRW_render_object_iter(
      render, depsgraph, [this](draw::ObjectRef &ob_ref, RenderEngine *, Depsgraph *) {
        this->object_sync(ob_ref, *this->manager);
      });

  film.raster_clock("sync_objects");
  const double start_velocity = measure ? BLI_time_now_seconds() : 0.0;
  velocity.geometry_steps_fill();
  const double start_end = measure ? BLI_time_now_seconds() : 0.0;

  end_sync();

  const double start_upload = measure ? BLI_time_now_seconds() : 0.0;
  manager->end_sync();
  if (measure) {
    std::fprintf(stderr,
                 "FilmCPU frame=%d begin=%.4f objects=%.4f velocity=%.4f finalize=%.4f upload=%.4f\n",
                 scene->r.cfra, 1e3 * (start_objects - sync_start),
                 1e3 * (start_velocity - start_objects), 1e3 * (start_end - start_velocity),
                 1e3 * (start_upload - start_end), 1e3 * (BLI_time_now_seconds() - start_upload));
    std::fprintf(stderr, "FilmSync frame=%d sample=%llu ms=%.4f materials=%d textures=%d\n",
                 scene->r.cfra, static_cast<unsigned long long>(sampling.sample_index()),
                 (BLI_time_now_seconds() - sync_start) * 1000.0,
                 int(materials.queued_shaders_count), int(materials.queued_textures_count));
  }
  if (auto *m = offline_schedule(*this); m && m->trace) {
    std::fprintf(stderr, "HostSync ticket=%llu sample=%d ms=%.4f\n",
                 (unsigned long long)m->ticket, m->sample,
                 (BLI_time_now_seconds() - sync_start) * 1e3);
  }
}

bool Instance::needs_lightprobe_sphere_passes() const
{
  return sphere_probes.update_probes_this_sample_;
}

bool Instance::do_lightprobe_sphere_sync() const
{
  return (materials.queued_shaders_count == 0) && (materials.queued_textures_count == 0) &&
         needs_lightprobe_sphere_passes();
}

bool Instance::needs_planar_probe_passes() const
{
  return planar_probes.update_probes_ || portals.enabled();
}

bool Instance::do_planar_probe_sync() const
{
  return (materials.queued_shaders_count == 0) && (materials.queued_textures_count == 0) &&
         needs_planar_probe_passes();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Rendering
 * \{ */

static bool use_shutter_pipeline(const Instance &inst)
{
  return inst.is_image_render && !inst.is_hwrt_engine && !inst.is_viewport() && !inst.is_baking() &&
         GPU_backend_get_type() == GPU_BACKEND_VULKAN && !inst.ddgi_active() &&
         !BLI_getenv("EEVEE_SERIAL_STEPS");
}

thread_local RTProjectionTrace *active_rt_projection = nullptr;

RTProjectionTrace::RTProjectionTrace(Instance &inst)
{
  /* Opt-in viewport telemetry shares the retired Vulkan timestamp pools.
   * Do not activate offline scheduling or RT features in the raster viewport. */
  const bool view_trace = !inst.is_hwrt_engine && inst.is_viewport() &&
                          BLI_getenv("EEVEE_VIEW_TRACE") &&
                          GPU_backend_get_type() == GPU_BACKEND_VULKAN;
  if (!inst.is_hwrt_engine && !view_trace) {
    return;
  }
  static const bool enabled = hwrt::Options::flag("BLENDER_HWRT_PASS_TRACE", false);
  if ((!enabled && !view_trace) || offline_schedule(inst)) {
    return;
  }
  static std::atomic<uint64_t> tickets{1};
  ticket_ = tickets.fetch_add(1, std::memory_order_relaxed);
  if (view_trace) {
    ticket_ |= uint64_t(1) << 62;
  }
  else {
    inst.rt_ticket = ticket_;
  }
  owner_ = &inst;
  previous_ = active_rt_projection;
  active_rt_projection = this;
  frame_ = inst.scene->r.cfra;
  /* Sampling::step advances the index before ray jobs and SDK submission. */
  sample_ = int(inst.sampling.sample_index()) + 1;
  last_ = BLI_time_now_seconds();
  label_ = "RT.Sync";
  std::fprintf(stderr, "RTProjection ticket=%llu frame=%d sample=%d viewport=%d playback=%d "
                       "instance=%p view=%s depth=%d\n",
               (unsigned long long)ticket_, frame_, sample_, int(inst.is_viewport()),
               int(inst.is_playback), static_cast<void *>(&inst),
               inst.rt_render_view && inst.rt_render_view[0] ? inst.rt_render_view : "main",
               inst.rt_in_flight);
}

void RTProjectionTrace::finish_host_span()
{
  const double now = BLI_time_now_seconds();
  std::fprintf(stderr, "RTRecord ticket=%llu pass=%s us=%.3f\n",
               (unsigned long long)ticket_, label_, (now - last_) * 1.0e6);
  last_ = BLI_time_now_seconds();
}

void RTProjectionTrace::record(const char *label)
{
  finish_host_span();
  label_ = label;
  GPU_offline_mark(label, ticket_, frame_, sample_, true);
}

RTProjectionTrace::~RTProjectionTrace()
{
  if (owner_) {
    finish_host_span();
    active_rt_projection = previous_;
  }
}

void Instance::render_sample()
{
  if (sampling.finished_viewport()) {
    DRW_submission_start();
    uniform_data.push_update();
    film.display();
    lookdev.display();
    DRW_submission_end();
    return;
  }

  RTProjectionTrace trace_projection(*this);
  film.raster_clock(nullptr);
  /* Motion blur may need to do re-sync after a certain number of sample. */
  if (!is_viewport() && sampling.do_render_sync()) {
    render_sync();
    while (materials.queued_shaders_count > 0 || materials.queued_textures_count > 0) {
      GPU_pass_cache_wait_for_all();
      /** WORKAROUND: Re-sync now that all shaders are compiled. */
      /* This may need to happen more than once, since actual materials may require more passes
       * (eg. volume ones) than the fallback material used for queued passes. */
      /* TODO(@pragma37): There seems to be an issue where multiple `step_object_sync` calls on the
       * same step can cause mismatching `has_motion` values between sync. */
      render_sync();
    }
  }

  if (is_hwrt_engine && film.offline_inspecting() && sampling.sample_index() == 0) {
    film.offline_prepare();
  }

  film.raster_schedule();
  film.raster_clock("sync");
  DebugScope debug_scope(debug_scope_render_sample, "EEVEE.render_sample");

  {
    /* Critical section. Potential gpu::Shader concurrent usage. */
    DRW_submission_start();

    if (is_hwrt_engine && is_viewport()) {
      film.playback_begin();
    }
    sampling.step();
    film.update_sample_table();
    uniform_data.push_update();

    offline_mark(*this, "Probes");
    capture_view.render_world();
    film.raster_clock("world");
    lookdev.rotate_world();
    capture_view.render_probes();

    film.raster_clock("capture");
    offline_mark(*this, "ViewSetup");
    main_view.render();

    lookdev_view.render();

    DRW_submission_end();
    if (is_hwrt_engine) {
      sampling.film_commit();
    }
  }
  if (rt_in_flight || use_shutter_pipeline(*this)) {
    /* render_frame submits the current sample before advancing the shutter. */
    return;
  }
  /* Let Vulkan consume this sample while the depsgraph evaluates the next
   * shutter time. Flush submits work without a device idle wait. */
  if (is_image_render && !is_hwrt_engine && !is_viewport() && !is_baking() &&
      motion_blur.postfx_enabled() && (sampling.finished() || sampling.do_render_sync()) &&
      GPU_backend_get_type() == GPU_BACKEND_VULKAN && !BLI_getenv("EEVEE_NO_OVERLAP"))
  {
    GPU_flush();
  }
  motion_blur.step();
}

void Instance::render_read_result(RenderLayer *render_layer, const char *view_name)
{
  eViewLayerEEVEEPassType pass_bits = film.enabled_passes_get();

  for (auto i : IndexRange(EEVEE_RENDER_PASS_MAX_BIT + 1)) {
    eViewLayerEEVEEPassType pass_type = eViewLayerEEVEEPassType(pass_bits & (1 << i));
    if (pass_type == 0) {
      continue;
    }

    Vector<std::string> pass_names = Film::pass_to_render_pass_names(pass_type, view_layer);
    for (int64_t pass_offset : IndexRange(pass_names.size())) {
      RenderPass *rp = RE_pass_find_by_name(
          render_layer, pass_names[pass_offset].c_str(), view_name);
      if (!rp) {
        continue;
      }
      float *result = film.read_pass(pass_type, pass_offset);

      if (result) {
        BLI_mutex_lock(&render->update_render_passes_mutex);
        /* WORKAROUND: We use texture read to avoid using a frame-buffer to get the render result.
         * However, on some implementation, we need a buffer with a few extra bytes for the read to
         * happen correctly (see #GLTexture::read()). So we need a custom memory allocation. */
        /* Avoid `memcpy()`, replace the pointer directly. */
        RE_pass_set_buffer_data(rp, result);
        BLI_mutex_unlock(&render->update_render_passes_mutex);
      }
    }
  }

  /* AOVs. */
  for (ViewLayerAOV &aov : view_layer->aovs) {
    if ((aov.flag & AOV_CONFLICT) != 0) {
      continue;
    }
    RenderPass *rp = RE_pass_find_by_name(render_layer, aov.name, view_name);
    if (!rp) {
      continue;
    }
    float *result = film.read_aov(&aov);

    if (result) {
      BLI_mutex_lock(&render->update_render_passes_mutex);
      /* WORKAROUND: We use texture read to avoid using a frame-buffer to get the render result.
       * However, on some implementation, we need a buffer with a few extra bytes for the read to
       * happen correctly (see #GLTexture::read()). So we need a custom memory allocation. */
      /* Avoid #memcpy(), replace the pointer directly. */
      RE_pass_set_buffer_data(rp, result);
      BLI_mutex_unlock(&render->update_render_passes_mutex);
    }
  }

  /* The vector pass is initialized to weird values. Set it to neutral value if not rendered. */
  if ((pass_bits & EEVEE_RENDER_PASS_VECTOR) == 0) {
    for (const std::string &vector_pass_name :
         Film::pass_to_render_pass_names(EEVEE_RENDER_PASS_VECTOR, view_layer))
    {
      RenderPass *vector_rp = RE_pass_find_by_name(
          render_layer, vector_pass_name.c_str(), view_name);
      if (vector_rp) {
        memset(vector_rp->ibuf->float_data_for_write(),
               0,
               sizeof(float) * 4 * vector_rp->rectx * vector_rp->recty);
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Interface
 * \{ */

class FilmReadback;
std::shared_ptr<FilmReadback> &film_readback_cache(RenderEngine &engine);

/* Only the allocation survives a frame. Every pixel is written unconditionally.
 * Keep the full float RenderPass representation and the existing readback fence. */
class FilmReadback {
  gpu::Shader *shader_ = nullptr;
  gpu::StorageBuf *rgba_ = nullptr;
  size_t bytes_ = 0;
  int width_ = 0, height_ = 0;
  bool staged_ = false;

 public:
  ~FilmReadback()
  {
    if (shader_) {
      GPU_shader_free(shader_);
    }
    if (rgba_) {
      GPU_storagebuf_free(rgba_);
    }
  }

  void reset()
  {
    staged_ = false;
  }

  void stage(gpu::Texture *tx)
  {
    if (!tx) {
      return;
    }
    const int w = GPU_texture_width(tx), h = GPU_texture_height(tx);
    const size_t bytes = size_t(w) * size_t(h) * sizeof(float4);
    if (w < 1 || h < 1 || bytes > size_t(GPU_max_storage_buffer_size()) ||
        bytes > (size_t(160) << 20))
    {
      return;
    }
    if (rgba_ && bytes != bytes_) {
      GPU_storagebuf_free(rgba_);
      rgba_ = nullptr;
    }
    if (!rgba_ && GPU_mem_stats_supported()) {
      int total = 0, available = 0;
      GPU_mem_stats_get(&total, &available);
      if (total <= 0 || int64_t(available) < total / 8 + int64_t(bytes / 512)) {
        return;
      }
    }
    if (!shader_) {
      using namespace gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16, 1);
      info.sampler(0, ImageType::Float2D, "film_input");
      info.storage_buf(0, Qualifier::write, "float4", "film_pixels[]");
      info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  ivec2 extent = textureSize(film_input, 0);
  if (all(lessThan(p, extent))) {
    film_pixels[p.y * extent.x + p.x] = texelFetch(film_input, p, 0);
  }
}
)GLSL";
      shader_ = GPU_shader_create_from_info_python(reinterpret_cast<GPUShaderCreateInfo *>(&info));
    }
    if (shader_ && !rgba_) {
      rgba_ = GPU_storagebuf_create_ex(bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "Film.Stage");
      bytes_ = bytes;
    }
    if (!shader_ || !rgba_) {
      return;
    }
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
    GPU_shader_bind(shader_);
    GPU_texture_bind(tx, 0);
    GPU_storagebuf_bind(rgba_, 0);
    GPU_compute_dispatch(shader_, (w + 15) / 16, (h + 15) / 16, 1);
    GPU_shader_unbind();
    GPU_texture_unbind(tx);
    GPU_storagebuf_unbind(rgba_);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    GPU_storagebuf_sync_to_host(rgba_);
    width_ = w;
    height_ = h;
    staged_ = true;
  }

  bool publish(RenderEngine *engine, RenderPass *rp)
  {
    if (!staged_ || !rp || rp->channels != 4 || rp->rectx != width_ || rp->recty != height_) {
      return false;
    }
    auto *data = static_cast<float *>(MEM_new_uninitialized(bytes_, __func__));
    GPU_storagebuf_read(rgba_, data);
    BLI_mutex_lock(&engine->update_render_passes_mutex);
    RE_pass_set_buffer_data(rp, data);
    BLI_mutex_unlock(&engine->update_render_passes_mutex);
    staged_ = false;
    return true;
  }
};

void Instance::render_frame(RenderEngine *engine, RenderLayer *render_layer, const char *view_name)
{
  skip_render_ = skip_render_ || !is_loaded(needed_shaders);

  if (skip_render_) {
    if (!info_.empty()) {
      RE_engine_set_error_message(engine, info_.c_str());
      info_ = "";
    }
    return;
  }

  DebugScope debug_scope(debug_scope_render_frame, "EEVEE.render_frame");
  if (track_invalid_light) {
    invalid_light_buf.clear_to_zero();
  }

  const bool raster_trace = is_hwrt_engine ? hwrt::film_options().trace :
                                             BLI_getenv("BLENDER_EEVEE_FILM_LOG") != nullptr;
  rt_render_view = view_name;
  rt_output = {};
  rt_output.enabled = is_hwrt_engine && !(engine->flag & RE_ENGINE_PREVIEW) &&
                      hwrt::Options::flag("BLENDER_HWRT_FILM_RECEIPT", true);
  const bool staged_steps = rt_in_flight || use_shutter_pipeline(*this);
  const bool rt_stage = is_hwrt_engine && rt_in_flight && film.quality_output() &&
                        hwrt::Options::flag("BLENDER_HWRT_OUTPUT_STAGE", true);
  const bool monitor = (!is_hwrt_engine || rt_stage) && staged_steps &&
                       (engine->flag & RE_ENGINE_ANIMATION) &&
                       !camera.is_panoramic() && !film.raster_active() && !film.oidn_enabled() &&
                       !film.dlss_enabled() && !(settings().flag & SCE_EEVEE_DLAA_ENABLED) &&
                       film.enabled_passes_get() == EEVEE_RENDER_PASS_COMBINED &&
                       view_layer->aovs.is_empty() &&
                       !RE_pass_find_by_name(render_layer, RE_PASSNAME_VECTOR, view_name) &&
                       !(scene->r.scemode & R_MULTIVIEW) &&
                       !BLI_getenv("EEVEE_SERIAL_READ");
  const bool rt_trace = is_hwrt_engine && hwrt::Options::flag("BLENDER_HWRT_PASS_TRACE", false);
  const bool trace_steps = rt_trace || (is_hwrt_engine && raster_trace) ||
                           BLI_getenv("EEVEE_QUEUE_TRACE") != nullptr;
  OfflineSchedule *schedule = offline_schedule(*this);
  const bool use_cache = monitor && engine->frame_cache && engine->depsgraph &&
                         GPU_mem_stats_supported();
  std::shared_ptr<FilmReadback> local_monitor;
  auto &observer = use_cache ? film_readback_cache(*engine) : local_monitor;
  if (monitor) {
    if (!observer) {
      observer = std::make_shared<FilmReadback>();
    }
    observer->reset();
  }
  const bool receipt = !is_hwrt_engine && BLI_getenv("EEVEE_P8_AUDIT");
  int projections = 0;
  double first_done = 0.0;
  double start_time = BLI_time_now_seconds();
  while (!sampling.finished()) {
    /* The stop button sets the job-local flag. Esc also sets the global flag.
     * The still-render pipeline uses the latter for its cancel callback. Never
     * signal a global cancellation from a material preview. Finish all submitted
     * GPU work normally, but do not transfer a partial image to the result. */
    if (RE_engine_test_break(engine)) {
      if ((engine->flag & RE_ENGINE_PREVIEW) == 0) {
        G.is_break = true;
      }
      return;
    }
    const double before = trace_steps ? BLI_time_now_seconds() : 0;
    samples_in_flight->begin_work();
    const double ready = trace_steps ? BLI_time_now_seconds() : 0;
    if (schedule) {
      schedule->sample = int(sampling.sample_index()) + 1;
      schedule->mark("Sync");
    }
    if (rt_output.enabled) {
      rt_output.bit = rt_output.projections < 32 ? 1u << rt_output.projections : 0u;
      rt_output.projections++;
    }
    this->render_sample();

    if (receipt) {
      projections++;
    }
    if (monitor && sampling.finished()) {
      DRW_submission_start();
      offline_mark(*this, "Film.Stage");
      observer->stage(film.get_pass_texture(EEVEE_RENDER_PASS_COMBINED, 0));
      DRW_submission_end();
    }
    if (staged_steps) {
      /* end_work queues the commands and registers their lifetime in the existing
       * GPU ring. No empty submission after the scene time change. */
      samples_in_flight->end_work();
      const double enqueued = trace_steps ? BLI_time_now_seconds() : 0;
      motion_blur.step();
      if (rt_trace) {
        std::fprintf(stderr, "RTQueue ticket=%llu depth=%d wait_us=%.2f record_us=%.2f "
                             "shutter_us=%.2f\n", (unsigned long long)rt_ticket, rt_in_flight,
                     1.0e6 * (ready - before), 1.0e6 * (enqueued - ready),
                     1.0e6 * (BLI_time_now_seconds() - enqueued));
      }
      if (trace_steps) {
        std::fprintf(stderr, "QueueStep sample=%d wait=%.3f submit=%.3f motion=%.3f\n",
                     int(sampling.sample_index()), (ready - before) * 1e3,
                     (enqueued - ready) * 1e3, (BLI_time_now_seconds() - enqueued) * 1e3);
      }
    }

    if ((sampling.sample_index() == 1) || ((sampling.sample_index() % 25) == 0) ||
        sampling.finished())
    {
      /* TODO: Use `fmt`. */
      std::string re_info = "Rendering " + std::to_string(sampling.sample_index()) + " / " +
                            std::to_string(sampling.sample_count()) + " samples";
      RE_engine_update_stats(engine, nullptr, re_info.c_str());
      RE_engine_update_progress(engine,
                                float(sampling.sample_index()) /
                                    float(sampling.sample_count()));
    }

    if (!staged_steps) {
      samples_in_flight->end_work();
    }
    if (is_hwrt_engine && trace_steps) {
      std::fprintf(stderr, "FilmStep frame=%d sample=%llu wait=%.4f submit=%.4f\n",
                   scene->r.cfra, static_cast<unsigned long long>(sampling.sample_index()),
                   (ready - before) * 1000.0, (BLI_time_now_seconds() - ready) * 1000.0);
    }
    GPU_render_step();
    sampling.update_time();
    if (raster_trace && sampling.sample_index() == 1) {
      first_done = BLI_time_now_seconds();
    }

#if 0
    /* TODO(fclem): Does not currently work. But would be better to just display to 2D view like
     * cycles does. */
    if (G.background == false && first_read) {
      /* Allow to preview the first sample. */
      /* TODO(fclem): Might want to not do this during animation render to avoid too much stall. */
      this->render_read_result(render_layer, view_name);
      first_read = false;
      DRW_render_context_disable(render->re);
      /* Allow the 2D viewport to grab the ticket mutex to display the render. */
      DRW_render_context_enable(render->re);
    }
#endif
  }

  const double submitted = (raster_trace || rt_trace) ? BLI_time_now_seconds() : 0.0;
  this->film.cryptomatte_sort();
  const double sorted = rt_trace ? BLI_time_now_seconds() : 0.0;

  if (track_invalid_light) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    GPU_storagebuf_sync_to_host(invalid_light_buf);
  }
  if (schedule && !schedule->finish(*this)) {
    /* Re-enter the existing full render retry with the stock VSM loop, before
     * any render pass or JPEG can consume a partial set of shadow views. */
    retry_invalid_light = true;
    return;
  }
  bool valid_light = true;
  if (track_invalid_light) {
    uint4 counts(0u);
    GPU_storagebuf_read(invalid_light_buf, &counts);
    /* Ignore isolated invalid samples. At 1/64 sampling this threshold represents
     * roughly 0.1% of the output in one sample. Only retry once per view. */
    const uint threshold = uint(std::max<int64_t>(
        2, (int64_t(engine->resolution_x) * engine->resolution_y) / 64000));
    if (counts.x + counts.y + counts.z >= threshold) {
      std::fprintf(stderr,
                   "EEVEE: non-finite lighting frame=%d view=%s closure=%u direct=%u "
                   "indirect=%u action=%s\n",
                   scene->r.cfra, view_name ? view_name : "", counts.x, counts.y, counts.z,
                   light_retry ? "finite-fallback" : "retry");
      retry_invalid_light = !light_retry;
      if (light_retry) {
        RE_engine_report(engine,
                         RPT_WARNING,
                         "EEVEE detected invalid lighting after retry. Invalid contributions "
                         "were discarded");
      }
      valid_light = false;
      if (retry_invalid_light) {
        return;
      }
    }
  }
  if (!is_hwrt_engine && RE_engine_test_break(engine)) {
    return;
  }
  const bool staged = monitor && observer->publish(
      engine, RE_pass_find_by_name(render_layer, RE_PASSNAME_COMBINED, view_name));
  if (!staged)
  {
    this->render_read_result(render_layer, view_name);
  }
  if (rt_trace) {
    std::fprintf(stderr, "RTOutputStage frame=%d eligible=%d staged=%d\n",
                 scene->r.cfra, int(rt_stage && monitor), int(staged));
    std::fprintf(stderr, "RTFrameRead frame=%d ticket=%llu samples=%llu sort_us=%.2f "
                         "wait_and_read_us=%.2f\n", scene->r.cfra, (unsigned long long)rt_ticket,
                 (unsigned long long)sampling.sample_index(), 1.0e6 * (sorted - submitted),
                 1.0e6 * (BLI_time_now_seconds() - sorted));
  }
  if (schedule) {
    schedule->committed = valid_light && sampling.finished() && info_.empty() &&
                          !RE_engine_test_break(engine);
  }
  if (receipt) {
    std::fprintf(stderr,
                 "P8Output frame=%d projections=%d accepted=%d target=%d stage=%d "
                 "retry=%d valid=%d done=%d\n",
                 scene->r.cfra, projections, int(sampling.sample_index()),
                 int(sampling.sample_count()), int(staged), int(light_retry), int(valid_light),
                 int(sampling.finished() && info_.empty()));
  }
  if (rt_output.enabled) {
    const auto &r = rt_output;
    std::fprintf(stderr, "RTOutput frame=%d view=%s projections=%d gi=%d directions=%d "
                         "quality=%u diffuse=%u specular=%u diffuse_reset=%u specular_reset=%u "
                         "relax_d=%d relax_s=%d sigma=%d failed=%d done=%d\n",
                 scene->r.cfra, view_name && view_name[0] ? view_name : "main", r.projections,
                 r.gi, r.directions, r.quality, r.diffuse, r.specular, r.diffuse_reset,
                 r.specular_reset, r.sdk[0], r.sdk[1], r.sdk[2], r.failed,
                 int(sampling.finished() && info_.empty() && !RE_engine_test_break(engine)));
  }
  if (raster_trace) {
    std::fprintf(stderr, is_hwrt_engine ? "FilmDrawTime first=%.4f rest=%.4f read=%.4f\n" :
                                           "RasterDraw first=%.4f rest=%.4f read=%.4f\n",
                 1e3 * (first_done - start_time), 1e3 * (submitted - first_done),
                 1e3 * (BLI_time_now_seconds() - submitted));
  }
  if (!is_hwrt_engine) {
    film.raster_finish(info_.empty() && !RE_engine_test_break(engine));
  }
  if (film.sequence_requested()) {
    film.sequence_finish(info_.empty() && !RE_engine_test_break(engine));
  }

  if (!is_viewport()) {
    shadows.report_page_usage();
    double time_elapsed = BLI_time_now_seconds() - start_time;
    std::string message = fmt::format(
        "Rendered {} samples in {:.6f} seconds", sampling.sample_index(), time_elapsed);
    CLOG_INFO(&Instance::log, "%s", message.c_str());
  }

  if (!info_.empty()) {
    RE_engine_set_error_message(
        engine, RPT_("Errors during render. See the System Console for more info."));
    printf("%s", info_.c_str());
    info_ = "";
  }
}

void Instance::draw_viewport()
{
  trace_view_phase("draw");
  if (skip_render_ || !is_loaded(needed_shaders)) {
    DefaultFramebufferList *dfbl = draw_ctx->viewport_framebuffer_list_get();
    GPU_framebuffer_clear_color_depth(dfbl->default_fb, double4(0.0), 1.0f);
    if (!is_loaded(needed_shaders & ~WORLD_SHADERS)) {
      info_append_i18n("Compiling EEVEE engine shaders");
      DRW_viewport_request_redraw();
    }
    /* Do not swap if the velocity module didn't go through a full sync cycle. */
    if (!is_loaded(needed_shaders)) {
      /* The velocity module can reference some gpu::Batch. Calling this function
       * make sure we release these references and don't de-reference them later as
       * they might have been freed. */
      velocity.step_swap();
    }
    return;
  }

  if (!is_hwrt_engine && BLI_getenv("EEVEE_VIEW_TRACE")) {
    std::fprintf(stderr, "ViewReady frame=%d shaders=%d textures=%d composite=%d playback=%d\n",
                 scene->r.cfra, int(materials.queued_shaders_count),
                 int(materials.queued_textures_count), int(is_viewport_compositor_used),
                 int(is_playback));
  }
  trace_view_phase("render");
  render_sample();
  trace_view_phase("end");
  velocity.step_swap();

  if (is_viewport_compositor_used) {
    this->film.write_viewport_compositor_passes();
  }

  /* Do not request redraw during viewport animation to lock the frame-rate to the animation
   * playback rate. This is in order to preserve motion blur aspect and also to avoid TAA reset
   * that can show flickering. */
  if (!sampling.finished_viewport() && !is_playback) {
    DRW_viewport_request_redraw();
  }

  if (materials.queued_shaders_count > 0 || materials.queued_textures_count > 0) {
    if (materials.queued_textures_count > 0) {
      info_append_i18n("Loading textures ({} remaining)", materials.queued_textures_count);
    }
    if (materials.queued_shaders_count > 0) {
      info_append_i18n("Compiling shaders ({} remaining)", materials.queued_shaders_count);
      if (GPU_backend_get_type() == GPU_BACKEND_OPENGL && !GPU_use_subprocess_compilation() &&
          /* Only recommend subprocesses when there is known gain. */
          (GPU_type_matches(GPU_DEVICE_NVIDIA, GPU_OS_ANY, GPU_DRIVER_ANY) ||
           GPU_type_matches(GPU_DEVICE_INTEL, GPU_OS_WIN, GPU_DRIVER_ANY) ||
           GPU_type_matches(GPU_DEVICE_ATI, GPU_OS_ANY, GPU_DRIVER_OFFICIAL)))
      {
        info_append_i18n(
            "Setting Preferences > System > Shader Compilation Method to Subprocess might improve "
            "compilation time.");
      }
    }
    DRW_viewport_request_redraw();
  }
  else if (materials.queued_optimize_shaders_count > 0) {
    info_append_i18n("Optimizing shaders ({} remaining)", materials.queued_optimize_shaders_count);
  }
}

void Instance::draw_viewport_image_render()
{
  if (skip_render_) {
    return;
  }

  do {
    /* Render at least once to blit the finished image. */
    samples_in_flight->begin_work();
    this->render_sample();
    samples_in_flight->end_work();
    sampling.update_time();
  } while (!sampling.finished_viewport());
  velocity.step_swap();

  if (is_viewport_compositor_used) {
    this->film.write_viewport_compositor_passes();
  }
}

void Instance::draw(Manager & /*manager*/)
{
  if (is_viewport_image_render) {
    draw_viewport_image_render();
  }
  else {
    draw_viewport();
  }
  STRNCPY(info, info_get());
  DefaultFramebufferList *dfbl = draw_ctx->viewport_framebuffer_list_get();
  GPU_framebuffer_viewport_reset(dfbl->default_fb);
}

void Instance::store_metadata(RenderResult *render_result)
{
  if (skip_render_) {
    return;
  }
  cryptomatte.store_metadata(render_result);
}

void Instance::update_passes(RenderEngine *engine, Scene *scene, ViewLayer *view_layer)
{
  RE_engine_register_pass(engine, scene, view_layer, RE_PASSNAME_COMBINED, 4, "RGBA", SOCK_RGBA);

#define CHECK_PASS_LEGACY(name, type, channels, chanid) \
  if (view_layer->passflag & (SCE_PASS_##name)) { \
    RE_engine_register_pass( \
        engine, scene, view_layer, RE_PASSNAME_##name, channels, chanid, type); \
  } \
  ((void)0)
#define CHECK_PASS_EEVEE(name, type, channels, chanid) \
  if (view_layer->eevee.render_passes & (EEVEE_RENDER_PASS_##name)) { \
    RE_engine_register_pass( \
        engine, scene, view_layer, RE_PASSNAME_##name, channels, chanid, type); \
  } \
  ((void)0)
#define CHECK_PASS_DENOISING(name, type, channels, chanid) \
  if (view_layer->eevee.denoising_pass_flags & (EEVEE_DENOISING_PASS_STORE)) { \
    RE_engine_register_pass( \
        engine, scene, view_layer, RE_PASSNAME_##name, channels, chanid, type); \
  } \
  ((void)0)

  CHECK_PASS_LEGACY(DEPTH, SOCK_FLOAT, 1, "Z");
  CHECK_PASS_LEGACY(MIST, SOCK_FLOAT, 1, "Z");
  CHECK_PASS_LEGACY(NORMAL, SOCK_VECTOR, 3, "XYZ");
  CHECK_PASS_LEGACY(POSITION, SOCK_VECTOR, 3, "XYZ");
  CHECK_PASS_LEGACY(VECTOR, SOCK_VECTOR, 4, "XYZW");
  CHECK_PASS_LEGACY(DIFFUSE_DIRECT, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(DIFFUSE_COLOR, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(GLOSSY_DIRECT, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(GLOSSY_COLOR, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_EEVEE(VOLUME_LIGHT, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(EMIT, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(ENVIRONMENT, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(SHADOW, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_LEGACY(AO, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_EEVEE(TRANSPARENT, SOCK_RGBA, 4, "RGBA");
  CHECK_PASS_DENOISING(DENOISING_DEPTH, SOCK_FLOAT, 1, "X");
  CHECK_PASS_DENOISING(DENOISING_NORMAL, SOCK_VECTOR, 3, "XYZ");
  CHECK_PASS_DENOISING(DENOISING_ROUGHNESS, SOCK_FLOAT, 1, "X");
  CHECK_PASS_DENOISING(DENOISING_DIFFUSE_ALBEDO, SOCK_RGBA, 3, "RGB");
  CHECK_PASS_DENOISING(DENOISING_SPECULAR_ALBEDO, SOCK_RGBA, 3, "RGB");

  for (ViewLayerAOV &aov : view_layer->aovs) {
    if ((aov.flag & AOV_CONFLICT) != 0) {
      continue;
    }
    switch (aov.type) {
      case AOV_TYPE_COLOR:
        RE_engine_register_pass(engine, scene, view_layer, aov.name, 4, "RGBA", SOCK_RGBA);
        break;
      case AOV_TYPE_VALUE:
        RE_engine_register_pass(engine, scene, view_layer, aov.name, 1, "X", SOCK_FLOAT);
        break;
      default:
        break;
    }
  }

  /* NOTE: Name channels lowercase `rgba` so that compression rules check in OpenEXR DWA code uses
   * lossless compression. Reportedly this naming is the only one which works good from the
   * interoperability point of view. Using `xyzw` naming is not portable. */
  auto register_cryptomatte_passes = [&](eViewLayerCryptomatteFlags cryptomatte_layer,
                                         eViewLayerEEVEEPassType eevee_pass) {
    if (view_layer->cryptomatte_flag & cryptomatte_layer) {
      for (const std::string &pass_name : Film::pass_to_render_pass_names(eevee_pass, view_layer))
      {
        RE_engine_register_pass(
            engine, scene, view_layer, pass_name.c_str(), 4, "rgba", SOCK_RGBA);
      }
    }
  };
  register_cryptomatte_passes(VIEW_LAYER_CRYPTOMATTE_OBJECT, EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT);
  register_cryptomatte_passes(VIEW_LAYER_CRYPTOMATTE_ASSET, EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET);
  register_cryptomatte_passes(VIEW_LAYER_CRYPTOMATTE_MATERIAL,
                              EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL);
}

void Instance::light_bake_irradiance(
    Object &probe,
    FunctionRef<void()> context_enable,
    FunctionRef<void()> context_disable,
    FunctionRef<bool()> stop,
    FunctionRef<void(LightProbeGridCacheFrame *, float progress)> result_update)
{
  BLI_assert(is_baking());

  DRWContext draw_ctx(DRWContext::CUSTOM, depsgraph);
  this->draw_ctx = &draw_ctx;

  auto custom_pipeline_wrapper = [&](FunctionRef<void()> callback) {
    context_enable();
    DRW_custom_pipeline_begin(draw_ctx, depsgraph);
    callback();
    DRW_custom_pipeline_end(draw_ctx);
    context_disable();
  };

  auto context_wrapper = [&](FunctionRef<void()> callback) {
    context_enable();
    callback();
    context_disable();
  };

  volume_probes.bake.init(probe);

  custom_pipeline_wrapper([&]() {
    drw_debug_clear();
    this->render_sync();
    while ((materials.queued_shaders_count > 0) || (materials.queued_textures_count > 0)) {
      GPU_pass_cache_wait_for_all();
      /** WORKAROUND: Re-sync now that all shaders are compiled. */
      /* This may need to happen more than once, since actual materials may require more passes
       * (eg. volume ones) than the fallback material used for queued passes. */
      /* TODO(@pragma37): There seems to be an issue where multiple `step_object_sync` calls on the
       * same step can cause mismatching `has_motion` values between sync. */
      render_sync();
    }
    /* Sampling module needs to be initialized to computing lighting. */
    sampling.init(probe);
    sampling.step();
    uniform_data.push_update();

    {
      /* Critical section. Potential gpu::Shader concurrent usage. */
      DRW_submission_start();

      DebugScope debug_scope(debug_scope_irradiance_setup, "EEVEE.irradiance_setup");

      offline_mark(*this, "Probes");
    capture_view.render_world();

      volume_probes.bake.surfels_create(probe);

      if (volume_probes.bake.should_break()) {
        DRW_submission_end();
        return;
      }

      volume_probes.bake.surfels_lights_eval();

      volume_probes.bake.clusters_build();
      volume_probes.bake.irradiance_offset();

      DRW_submission_end();
    }

    /* Avoid big setup job to be queued with the sampling commands. */
    GPU_flush();
  });

  if (volume_probes.bake.should_break()) {
    return;
  }

  sampling.init(probe);

  /* Start with 1 sample and progressively ramp up. */
  float time_per_sample_ms_smooth = 16.0f;
  double last_update_timestamp = BLI_time_now_seconds();
  while (!sampling.finished()) {
    context_wrapper([&]() {
      DebugScope debug_scope(debug_scope_irradiance_sample, "EEVEE.irradiance_sample");

      int remaining_samples = sampling.sample_count() - sampling.sample_index();
      /* In background mode, assume we don't need as much interactivity. */
      int time_budget_ms = G.background ? 32 : 16;
      /* Batch ray cast. Avoids too much overhead of the context switch. */
      int sample_count_in_batch = ceilf(time_budget_ms / max(0.1f, time_per_sample_ms_smooth));
      /* Avoid batching too many rays, keep system responsive in case of bad values. */
      sample_count_in_batch = std::min({32, sample_count_in_batch, remaining_samples});

      CLOG_INFO(&Instance::log, "IrradianceBake: Casting %d rays.", sample_count_in_batch);

      double time_it_begin_ms = BLI_time_now_seconds() * 1000.0;
      for (int i = 0; i < sample_count_in_batch && !sampling.finished(); i++) {
        sampling.step();
        {
          /* Critical section. Potential gpu::Shader concurrent usage. */
          DRW_submission_start();

          volume_probes.bake.raylists_build();
          volume_probes.bake.propagate_light();
          volume_probes.bake.irradiance_capture();

          DRW_submission_end();
        }
      };
      /* We use GPU_finish to take into account the GPU processing time. */
      /* TODO(fclem): Could use timer queries to keep pipelining of GPU commands if that become a
       * real bottleneck. */
      GPU_finish();
      double time_it_end_ms = BLI_time_now_seconds() * 1000.0;

      float time_per_sample_ms = float(time_it_end_ms - time_it_begin_ms) / sample_count_in_batch;
      /* Exponential average. */
      time_per_sample_ms_smooth = interpolate(time_per_sample_ms_smooth, time_per_sample_ms, 0.7f);

      if (sampling.finished()) {
        result_update(volume_probes.bake.read_result_packed(), 1.0f);
      }
      else {
        double time_since_last_update_ms = BLI_time_now_seconds() - last_update_timestamp;
        /* Only readback every 1 second. This readback is relatively expensive. */
        if (time_since_last_update_ms > 1.0) {
          float progress = sampling.sample_index() / float(sampling.sample_count());
          result_update(volume_probes.bake.read_result_unpacked(), progress);
          last_update_timestamp = BLI_time_now_seconds();
        }
      }
    });

    if (stop()) {
      return;
    }
  }
}

/** \} */

}  // namespace blender::eevee
