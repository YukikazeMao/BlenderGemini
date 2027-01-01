/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * A film is a buffer (usually at display extent)
 * that will be able to accumulate sample in any distorted camera_type
 * using a pixel filter.
 *
 * Input needs to be jittered so that the filter converges to the right result.
 */

#include "BLI_hash_c.hh"
#include "BLI_time.hh"
#include "BLI_path_utils.hh"
#include "DNA_camera_types.h"
#include "GPU_state.hh"
#include "RE_engine.h"
#include <cstdio>
#include "BLI_rect.hh"
#include "BLI_set.hh"

#include "BKE_compositor.hh"
#include "BKE_scene.hh"

#include "GPU_dlaa.hh"
#include "GPU_framebuffer.hh"
#include "GPU_texture.hh"

#include "DRW_render.hh"
#include "RE_pipeline.h"

#include "draw_view_data.hh"

#include "MEM_guardedalloc.h"
#include "eevee_film.hh"
#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include "engines/eevee_hwrt/hwrt_film.hh"

namespace blender::eevee {

/* -------------------------------------------------------------------- */
/** \name Arbitrary Output Variables
 * \{ */

void Film::init_aovs(const Set<std::string> &passes_used_by_viewport_compositor)
{
  Vector<ViewLayerAOV *> aovs;

  aovs_info.display_id = -1;
  aovs_info.display_is_value = false;
  aovs_info.value_len = aovs_info.color_len = 0;

  if (inst_.is_viewport()) {
    /* Viewport case. */
    if (inst_.v3d->shading.render_pass == EEVEE_RENDER_PASS_AOV) {
      /* AOV display, request only a single AOV. */
      ViewLayerAOV *aov = static_cast<ViewLayerAOV *>(BLI_findstring(
          &inst_.view_layer->aovs, inst_.v3d->shading.aov_name, offsetof(ViewLayerAOV, name)));

      /* AOV found in view layer. */
      if (aov) {
        aovs.append(aov);
        aovs_info.display_id = 0;
        aovs_info.display_is_value = (aov->type == AOV_TYPE_VALUE);
      }
    }

    if (inst_.is_viewport_compositor_used) {
      for (ViewLayerAOV &aov : inst_.view_layer->aovs) {
        /* Already added as a display pass. No need to add again. */
        if (!aovs.is_empty() && aovs.last() == &aov) {
          continue;
        }

        if (passes_used_by_viewport_compositor.contains(aov.name)) {
          aovs.append(&aov);
        }
      }
    }
  }
  else {
    /* Render case. */
    for (ViewLayerAOV &aov : inst_.view_layer->aovs) {
      aovs.append(&aov);
    }
  }

  if (aovs.size() > AOV_MAX) {
    inst_.info_append_i18n("Error: Too many AOVs");
    return;
  }

  /* Pack color AOV hashes first, then value AOV hashes. Value hashes are placed after
   * color hashes using the final color count as base, so the two must be packed in
   * separate passes to avoid collisions when a value AOV precedes a color AOV. */
  for (ViewLayerAOV *aov : aovs) {
    if (aov->type == AOV_TYPE_VALUE) {
      continue;
    }
    int &index = aovs_info.color_len;
    aovs_info.hash[index / 4][index % 4] = BLI_hash_string(aov->name);
    index++;
  }
  for (ViewLayerAOV *aov : aovs) {
    if (aov->type == AOV_TYPE_COLOR) {
      continue;
    }
    int &index = aovs_info.value_len;
    int combined_index = aovs_info.color_len + index;
    aovs_info.hash[combined_index / 4][combined_index % 4] = BLI_hash_string(aov->name);
    index++;
  }

  if (!aovs.is_empty()) {
    enabled_categories_ |= PASS_CATEGORY_AOV;
  }
}

float *Film::read_aov(ViewLayerAOV *aov)
{
  gpu::Texture *pass_tx = this->get_aov_texture(aov);

  if (pass_tx == nullptr) {
    return nullptr;
  }

  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);

  return static_cast<float *>(GPU_texture_read(pass_tx, GPU_DATA_FLOAT, 0));
}

gpu::Texture *Film::get_aov_texture(ViewLayerAOV *aov)
{
  bool is_value = (aov->type == AOV_TYPE_VALUE);
  Texture &accum_tx = is_value ? value_accum_tx_ : color_accum_tx_;

  /* Find AOV index next, by searching for the matching hash. */
  uint hash = BLI_hash_string(aov->name);
  int aov_index = -1;

  /* Hashes are packed in tuples of 4, and value hashes are placed after color hashes,
   * so we iterate only the relevant range. */
  IndexRange color_range(0, aovs_info.color_len);
  IndexRange value_range(aovs_info.color_len, aovs_info.value_len);
  for (int i : (is_value ? value_range : color_range)) {
    uint candidate_hash = aovs_info.hash[i / 4][i % 4];
    if (candidate_hash == hash) {
      aov_index = i - (is_value ? aovs_info.color_len : 0);
      break;
    }
  }

  if (aov_index == -1) {
    return nullptr;
  }

  accum_tx.ensure_layer_views();

  int index = aov_index + (is_value ? data_.aov_value_id : data_.aov_color_id);
  return accum_tx.layer_view(index);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mist Pass
 * \{ */

void Film::sync_mist()
{
  const CameraData &cam = inst_.camera.data_get();
  const blender::World *world = inst_.scene->world;
  float mist_start = world ? world->miststa : cam.clip_near;
  float mist_distance = world ? world->mistdist : fabsf(cam.clip_far - cam.clip_near);
  int mist_type = world ? world->mistype : int(WO_MIST_LINEAR);

  switch (mist_type) {
    case WO_MIST_QUADRATIC:
      data_.mist_exponent = 2.0f;
      break;
    case WO_MIST_LINEAR:
      data_.mist_exponent = 1.0f;
      break;
    case WO_MIST_INVERSE_QUADRATIC:
      data_.mist_exponent = 0.5f;
      break;
  }

  data_.mist_scale = 1.0 / mist_distance;
  data_.mist_bias = -mist_start / mist_distance;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name FilmData
 * \{ */

inline bool operator==(const FilmData &a, const FilmData &b)
{
  return (a.extent == b.extent) && (a.offset == b.offset) &&
         (a.render_extent == b.render_extent) && (a.overscan == b.overscan) &&
         (a.filter_radius == b.filter_radius) && (a.scaling_factor == b.scaling_factor) &&
         (a.background_opacity == b.background_opacity);
}

inline bool operator!=(const FilmData &a, const FilmData &b)
{
  return !(a == b);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Film
 * \{ */

Film::~Film()
{
  if (dlaa_handle_ != nullptr) {
    GPU_dlaa_destroy(dlaa_handle_);
    dlaa_handle_ = nullptr;
  }
}

static eViewLayerEEVEEPassType enabled_passes(const ViewLayer *view_layer)
{
  eViewLayerEEVEEPassType result = eViewLayerEEVEEPassType(view_layer->eevee.render_passes);

  /* We enforce the use of combined pass to be compliant with Cycles and EEVEE-Legacy (#122188). */
  result |= EEVEE_RENDER_PASS_COMBINED;

#define ENABLE_FROM_LEGACY(name_legacy, name_eevee) \
  SET_FLAG_FROM_TEST(result, \
                     (view_layer->passflag & SCE_PASS_##name_legacy) != 0, \
                     EEVEE_RENDER_PASS_##name_eevee);

  ENABLE_FROM_LEGACY(DEPTH, DEPTH)
  ENABLE_FROM_LEGACY(MIST, MIST)
  ENABLE_FROM_LEGACY(NORMAL, NORMAL)
  ENABLE_FROM_LEGACY(POSITION, POSITION)
  ENABLE_FROM_LEGACY(SHADOW, SHADOW)
  ENABLE_FROM_LEGACY(AO, AO)
  ENABLE_FROM_LEGACY(EMIT, EMIT)
  ENABLE_FROM_LEGACY(ENVIRONMENT, ENVIRONMENT)
  ENABLE_FROM_LEGACY(DIFFUSE_COLOR, DIFFUSE_COLOR)
  ENABLE_FROM_LEGACY(GLOSSY_COLOR, SPECULAR_COLOR)
  ENABLE_FROM_LEGACY(DIFFUSE_DIRECT, DIFFUSE_LIGHT)
  ENABLE_FROM_LEGACY(GLOSSY_DIRECT, SPECULAR_LIGHT)
  ENABLE_FROM_LEGACY(ENVIRONMENT, ENVIRONMENT)
  ENABLE_FROM_LEGACY(VECTOR, VECTOR)

#undef ENABLE_FROM_LEGACY

  SET_FLAG_FROM_TEST(result,
                     view_layer->cryptomatte_flag & VIEW_LAYER_CRYPTOMATTE_OBJECT,
                     EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT);
  SET_FLAG_FROM_TEST(result,
                     view_layer->cryptomatte_flag & VIEW_LAYER_CRYPTOMATTE_ASSET,
                     EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET);
  SET_FLAG_FROM_TEST(result,
                     view_layer->cryptomatte_flag & VIEW_LAYER_CRYPTOMATTE_MATERIAL,
                     EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL);

  SET_FLAG_FROM_TEST(result,
                     view_layer->eevee.denoising_pass_flags & EEVEE_DENOISING_PASS_STORE,
                     EEVEE_RENDER_PASS_DENOISING_DEPTH | EEVEE_RENDER_PASS_DENOISING_NORMAL |
                         EEVEE_RENDER_PASS_DENOISING_ROUGHNESS |
                         EEVEE_RENDER_PASS_DENOISING_DIFFUSE_ALBEDO |
                         EEVEE_RENDER_PASS_DENOISING_SPECULAR_ALBEDO);

  return result;
}

/* Get all pass types used by the viewport compositor from the set of all needed passes. */
static eViewLayerEEVEEPassType get_viewport_compositor_enabled_passes(
    const Set<std::string> &viewport_compositor_needed_passes, const ViewLayer *view_layer)
{
  const eViewLayerEEVEEPassType scene_enabled_passes = enabled_passes(view_layer);

  /* Go over all possible pass types, check if their possible pass names exist in the viewport
   * compositor needed passes, and if true, mark them as needed. */
  eViewLayerEEVEEPassType viewport_compositor_enabled_passes = eViewLayerEEVEEPassType(0);
  for (const int i : IndexRange(EEVEE_RENDER_PASS_MAX_BIT + 1)) {
    /* Mask by the scene enabled passes, because some pass types like EEVEE_RENDER_PASS_UNUSED_8
     * have no corresponding pass names, so they will assert later. */
    eViewLayerEEVEEPassType pass_type = eViewLayerEEVEEPassType(scene_enabled_passes & (1 << i));
    if (pass_type == 0) {
      continue;
    }

    for (const std::string &pass_name : Film::pass_to_render_pass_names(pass_type, view_layer)) {
      if (viewport_compositor_needed_passes.contains(pass_name)) {
        viewport_compositor_enabled_passes |= pass_type;
      }
    }
  }

  return viewport_compositor_enabled_passes;
}

/* Light passes are stored pre-divided by their matching Color pass, so Color must be enabled
 * whenever Light is (#161352). */
static eViewLayerEEVEEPassType with_light_pass_color_dependencies(eViewLayerEEVEEPassType passes)
{
  if (passes & EEVEE_RENDER_PASS_DIFFUSE_LIGHT) {
    passes |= EEVEE_RENDER_PASS_DIFFUSE_COLOR;
  }
  if (passes & EEVEE_RENDER_PASS_SPECULAR_LIGHT) {
    passes |= EEVEE_RENDER_PASS_SPECULAR_COLOR;
  }
  return passes;
}

/* Animation-only raster history. The view, scene and shaders are borrowed for one
 * frame. Only texture storage and value snapshots survive in RenderEngineFrameCache. */
int Film::raster_mode()
{
  static const int mode = []() {
    const char *s = BLI_getenv("BLENDER_EEVEE_FILM");
    return s && s[0] >= '1' && s[0] <= '6' && !s[1] ? s[0] - '0' : 0;
  }();
  return mode;
}

/* Grouping trades distinct camera positions for additional lighting samples.
 * Keep the original schedule unless the user explicitly requests it. */
void Film::raster_schedule()
{
  if (!raster_ || raster_mode_ != 1 || inst_.sampling.sample_index() != 0) {
    return;
  }
  const char *value = BLI_getenv("BLENDER_EEVEE_SURFACE_GROUP");
  const std::string requested = value ? value : "";
  const char *group = requested.empty() ? nullptr : requested.c_str();
  if (group && BLI_getenv("BLENDER_EEVEE_FILM_LOG")) {
    std::fprintf(stderr, "RasterGroup requested=%s eligible=%d bits=%u raycast=%d outline=%d "
                         "volume=%d ddgi=%d planar=%d debug=%d\n",
                 group, int(inst_.pipelines.deferred.can_group_surfaces()),
                 uint(inst_.pipelines.deferred.closure_bits_get()), int(inst_.pipelines.has_raycast),
                 int(inst_.outline.enabled()), int(inst_.volume.enabled()), int(inst_.ddgi_active()),
                 int(inst_.light_probes.has_planars() || inst_.portals.enabled()), int(inst_.debug_mode));
  }
  if (!group || !ELEM(group[0], '2', '4') || group[1] || raster_budget_ % (group[0] - '0') ||
      !inst_.pipelines.deferred.can_group_surfaces() || inst_.pipelines.has_raycast ||
      inst_.outline.enabled() || inst_.volume.enabled() || inst_.ddgi_active() ||
      inst_.light_probes.has_planars() || inst_.portals.enabled() || inst_.debug_mode != eDebugMode::DEBUG_NONE)
  {
    return;
  }
  auto &s = *raster_;
  const int2 extent = render_extent_get();
  s.surface_color.ensure_2d(RenderBuffers::color_format, extent);
  s.surface_depth.ensure_2d(RenderBuffers::depth_format, extent,
                            GPU_TEXTURE_USAGE_ATTACHMENT | GPU_TEXTURE_USAGE_SHADER_READ);
  s.surface_velocity.ensure_2d(inst_.render_buffers.vector_tx_format(), extent);
  if (s.surface_depth.is_valid() && s.surface_color.is_valid() && s.surface_velocity.is_valid()) {
    surface_group_ = group[0] - '0';
    grouped_rays_ = !BLI_getenv("BLENDER_EEVEE_FULL_RAYS");
  }
}

bool Film::raster_repeat() const
{
  return surface_group_ > 1 && (inst_.sampling.sample_index() - 1) % surface_group_ != 0;
}

bool Film::raster_hold() const
{
  return surface_group_ > 1 && inst_.sampling.sample_index() % surface_group_ != 0 &&
         !inst_.sampling.finished();
}

void Film::raster_surface(bool restore)
{
  if (!restore) {
    surface_builds_++;
  }
  if (surface_group_ == 1) {
    return;
  }
  auto &s = *raster_;
  auto &rb = inst_.render_buffers;
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_UPDATE |
                     GPU_BARRIER_SHADER_IMAGE_ACCESS);
  auto transfer = [restore](gpu::Texture *cache, gpu::Texture *current) {
    GPU_texture_copy(restore ? current : cache, restore ? cache : current);
  };
  transfer(s.surface_depth, rb.depth_tx);
  transfer(s.surface_velocity, rb.vector_tx);
  transfer(s.surface_color, rb.combined_tx);
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
}

bool Film::raster_probes() const
{
  return raster_ && (raster_fast() ||
                     (raster_mode_ == 1 && BLI_getenv("BLENDER_EEVEE_REUSE_PROBES"))) &&
         !BLI_getenv("BLENDER_EEVEE_SKIP_PROBE");
}

void Film::raster_swap()
{
  Texture::swap(combined_tx_.current(), raster_->combined[0]);
  Texture::swap(combined_tx_.next(), raster_->combined[1]);
  Texture::swap(weight_tx_.current(), raster_->weights[0]);
  Texture::swap(weight_tx_.next(), raster_->weights[1]);
  Texture::swap(depth_tx_, raster_->depth);
  if (raster_probes()) {
    Texture::swap(inst_.sphere_probes.octahedral_probes_texture(), raster_->sphere_atlas);
  }
}

void Film::raster_init()
{
  if (inst_.is_hwrt_engine) {
    return;
  }
  const bool viewport = inst_.is_viewport();
  const int mode = raster_mode();
  if (!mode || (!raster_ && !viewport)) {
    return;
  }
  const auto &scene = *inst_.scene;
  const auto &cfg = inst_.settings();
  const auto *ob = inst_.camera_eval_object;
  const auto *cam = ob && ob->type == OB_CAMERA ?
                        reinterpret_cast<const blender::Camera *>(ob->data) : nullptr;
  const int2 d = data_.extent;
  const bool unsupported_view = viewport &&
      (inst_.is_viewport_image_render || inst_.is_viewport_compositor_used ||
       !cfg.taa_samples || !(cfg.flag & SCE_EEVEE_TAA_REPROJECTION) ||
       inst_.v3d->shading.render_pass != EEVEE_RENDER_PASS_COMBINED ||
       (uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_DEPTH | EEVEE_RENDER_PASS_COMBINED)));
  const bool unsupported_output = !viewport &&
      (!cam || !inst_.camera_orig_object || (scene.r.scemode & R_MULTIVIEW) ||
       (inst_.render->flag & RE_ENGINE_PREVIEW) || !scene.view_layers.is_single() ||
       scene.r.subframe != 0.0f || scene.r.frame_step != 1 || cfg.time_limit > 0 ||
       inst_.sampling.sample_count() < 2 || uint(enabled_passes_) != uint(EEVEE_RENDER_PASS_COMBINED));
  if (unsupported_view || unsupported_output || (cam && ((cam->dof.flag & CAM_DOF_ENABLED) ||
      cam->type != CAM_PERSP)) || inst_.camera.has_brown_conrady() || inst_.camera.is_panoramic() ||
      (scene.r.mode & (R_MBLUR | R_BORDER)) || (cfg.flag & SCE_EEVEE_DLAA_ENABLED) ||
      (cfg.oidn_flags & (viewport ? SCE_EEVEE_OIDN_VIEWPORT : SCE_EEVEE_OIDN_RENDER)) ||
      inst_.sampling.use_custom_pixel_jitter_sample() || aovs_info.value_len || aovs_info.color_len ||
      data_.scaling_factor != 1 || math::reduce_min(d) < 8 ||
      math::reduce_max(d) > GPU_max_texture_size() || int64_t(d.x) * d.y > 9000000)
  {
    if (raster_) {
      raster_->valid = false;
      raster_ = nullptr;
    }
    return;
  }
  raster_mode_ = mode;
  const int percent = mode == 3 || mode == 6 ? 75 : mode == 4 ? 67 : mode == 5 ? 50 : 100;
  if (percent != 100) {
    const int2 inner = (d * percent + 50) / 100;
    if (viewport && BLI_getenv("BLENDER_EEVEE_FILM_LOG")) {
      std::fprintf(stderr, "RasterView w=%d h=%d iw=%d ih=%d scale=%d\n",
                   d.x, d.y, inner.x, inner.y, percent);
    }
    data_.render_extent = inner;
    film_percent_ = percent;
    const float2 ratio = float2(inner) / float2(d);
    data_.texture_lod_bias = std::sqrt(ratio.x * ratio.y) / 1.5f;
  }
  if (viewport) {
    return;
  }
  raster_budget_ = int(inst_.sampling.sample_count());
  raster_->valid &= raster_->frame + 1 == scene.r.cfra && raster_->size == d &&
                    raster_->camera == inst_.camera_orig_object->id.session_uid &&
                    raster_->scene == scene.id.session_uid && raster_->samples == raster_budget_;
}

uint64_t Film::raster_phase() const
{
  if (!raster_ || !raster_->valid) {
    return 0;
  }
  /* Preserve the well-stratified native prefix for final quality. Rotate
   * short prefixes only, with a bounded eight-sample cycle. */
  if (raster_budget_ >= 8 && !raster_fast() && film_percent_ == 100) {
    return 0;
  }
  const uint64_t stride = raster_fast() ? (raster_mode_ >= 4 ? 1 : 2) :
                                          std::min(raster_budget_, 4);
  return (uint64_t(inst_.scene->r.cfra - 1) * stride) & 7u;
}

bool Film::raster_continuous() const
{
  const auto &s = *raster_;
  const auto &camera = inst_.camera.data_get();
  const auto &scene = *inst_.scene;
  const uint32_t lighting = uint32_t(inst_.ddgi && inst_.ddgi->is_active()) |
                            (uint32_t((inst_.settings().flag & SCE_EEVEE_SSR_ENABLED) != 0) << 1u);
  const float3 z = -float3(camera.viewmat[0][2], camera.viewmat[1][2], camera.viewmat[2][2]);
  for (const TimeMarker &marker : scene.markers) {
    if (marker.frame == scene.r.cfra && marker.camera) {
      return false;
    }
  }
  return s.window == camera.winmat && s.layer == BLI_hash_string(inst_.view_layer->name) &&
         s.lighting == lighting && s.exposure == scene.view_settings.exposure &&
         s.border == temporal_border_ && math::distance(s.origin, camera.viewinv.location()) < 2.0f &&
         math::dot(s.view_z.xyz(), z) > 0.90f;
}

void Film::raster_clock(const char *stage)
{
  static const bool enabled = BLI_getenv("BLENDER_EEVEE_FILM_PROFILE") != nullptr;
  /* Opt-in stall isolation only. These fences change scheduling, so the native
   * viewport benchmark explicitly rejects runs with this switch enabled. */
  static const bool rt_fences = BLI_getenv("BLENDER_HWRT_STAGE_FENCES") != nullptr;
  if (inst_.is_hwrt_engine ? !rt_fences : (!enabled || inst_.is_viewport())) {
    return;
  }
  static thread_local double previous = 0;
  GPU_finish();
  const double now = BLI_time_now_seconds();
  if (stage) {
    std::fprintf(stderr, "%s frame=%d sample=%d stage=%s ms=%.5f\n",
                 inst_.is_hwrt_engine ? "EEVEE_RT_CLOCK" : "RasterStage",
                 inst_.scene->r.cfra, int(inst_.sampling.sample_index()), stage,
                 1000.0 * (now - previous));
  }
  previous = now;
}

void Film::raster_seed(View &view, RayTraceBuffer &buffer, int2 extent)
{
  if (!(raster_fast() || grouped_rays_) || inst_.sampling.sample_index() != 1 || !raster_->valid ||
      BLI_getenv("BLENDER_EEVEE_NO_SEED") || !raster_->radiance.is_valid() ||
      raster_->radiance.size().xy() != extent || !raster_->guide[raster_->bank].is_valid() ||
      inst_.settings().ray_tracing_method != RAYTRACE_EEVEE_METHOD_SCREEN ||
      !raster_continuous())
  {
    return;
  }
  auto *shader = inst_.shaders.static_shader_get(FILM_RASTER_SEED);
  if (!shader) {
    return;
  }
  auto *out = buffer.feedback_ensure(false, extent);
  if (!out) {
    return;
  }
  GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  PassSimple pass("Film.Raster.Radiance");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(shader);
  pass.bind_texture("rs_z", &inst_.render_buffers.depth_tx);
  pass.bind_texture("rs_light", &raster_->radiance);
  pass.bind_texture("rs_guide", &raster_->guide[raster_->bank]);
  pass.bind_texture("rs_motion", &inst_.render_buffers.vector_tx);
  pass.push_constant("rs_moving", inst_.velocity.raster_motion);
  pass.push_constant("rs_current_jitter", data_.subpixel_offset);
  pass.bind_image("rs_out", out);
  pass.push_constant("rs_matrix", raster_->light_vp);
  pass.push_constant("rs_row", raster_->view_z);
  pass.push_constant("rs_jitter", raster_->light_jitter);
  pass.push_constant("rs_border", data_.overscan);
  pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
  inst_.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  buffer.history_persmat = view.persmat();
  raster_seeded_ = true;
}

void Film::raster_retain(RayTraceBuffer &buffer)
{
  if (!(raster_fast() || grouped_rays_) || !raster_written_ || BLI_getenv("BLENDER_EEVEE_NO_SEED")) {
    return;
  }
  Texture::swap(buffer.radiance_feedback_tx, raster_->radiance);
  raster_->light_vp = buffer.history_persmat;
  raster_->light_jitter = data_.subpixel_offset;
}

void Film::raster_resolve(View &view)
{
  auto &s = *raster_;
  const auto &camera = inst_.camera.data_get();
  const auto &scene = *inst_.scene;
  const int2 size = data_.extent;
  const int border = temporal_border_;
  const int sample = int(inst_.sampling.sample_index());
  const int first = raster_mode_ >= 4 ? 1 : 2;
  const bool probe = raster_fast() && sample == first && raster_budget_ > first;
  if (!probe && !inst_.sampling.finished()) {
    return;
  }
  auto *shader = inst_.shaders.static_shader_get(FILM_RASTER_RESOLVE);
  if (!shader || !is_valid_render_extent_) {
    return;
  }
  const bool ddgi = inst_.ddgi && inst_.ddgi->is_active();
  const bool ssr = (inst_.settings().flag & SCE_EEVEE_SSR_ENABLED) != 0;
  const uint32_t lighting = uint32_t(ddgi) | (uint32_t(ssr) << 1u);
  const float4 z = -float4(camera.viewmat[0][2], camera.viewmat[1][2],
                          camera.viewmat[2][2], camera.viewmat[3][2]);
  if (!raster_ready_) {
    using F = gpu::TextureFormat;
    bool changed = false;
    for (int k : {0, 1}) {
      changed |= s.history[k].ensure_2d(F::SFLOAT_16_16_16_16, size);
      changed |= s.guide[k].ensure_2d(F::SFLOAT_32_32, size);
      if (!s.history[k].is_valid() || !s.guide[k].is_valid()) {
        s.valid = false;
        return;
      }
    }
    s.stats.ensure_2d(F::UINT_32, int2(1), GPU_TEXTURE_USAGE_SHADER_READ |
                     GPU_TEXTURE_USAGE_SHADER_WRITE | GPU_TEXTURE_USAGE_ATOMIC);
    if (!s.stats.is_valid()) {
      s.valid = false;
      return;
    }
    raster_reuse_ = s.valid && !changed && raster_continuous();
    raster_ready_ = true;
  }
  if (probe && !raster_reuse_) {
    return; /* A cut always gets the full user budget. */
  }
  if (probe) {
    s.stats.clear(uint4(0));
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                     GPU_BARRIER_TEXTURE_UPDATE);
  const int k = 1 - s.bank;
  PassSimple pass("Film.Raster.Resolve");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(shader);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_texture("rf_color", &combined_tx_.current());
  pass.bind_texture("rf_depth", &depth_tx_);
  pass.bind_texture("rf_previous", &s.history[s.bank]);
  pass.bind_texture("rf_guide", &s.guide[s.bank]);
  pass.bind_texture("rf_motion", &inst_.render_buffers.vector_tx);
  pass.push_constant("rf_moving", inst_.velocity.raster_motion);
  pass.push_constant("rf_jitter", data_.subpixel_offset);
  const int pixels = size.x * size.y;
  const bool stage = BLI_getenv("BLENDER_EEVEE_STAGE_READ") &&
                     size_t(pixels) * sizeof(float4) <= GPU_max_storage_buffer_size();
  if (stage) {
    s.output.resize(pixels);
  }
  pass.bind_ssbo("rf_packed", s.output);
  pass.push_constant("rf_stage", stage);
  pass.bind_image("rf_out", &s.history[k]);
  pass.bind_image("rf_save", &s.guide[k]);
  pass.bind_image("rf_stats", &s.stats);
  pass.push_constant("rf_reuse", raster_reuse_);
  pass.push_constant("rf_probe", probe);
  pass.push_constant("rf_border", border);
  /* A full native exposure already integrates spatially and, with SSR,
   * temporally. Avoid accumulating an interpolated edge a second time. */
  const bool native = film_percent_ == 100 && !raster_fast() && raster_budget_ >= 8 &&
                      surface_group_ == 1;
  const float cap = native ? (ddgi ? 0.08f : ssr ? 0.12f : 0.16f) :
                            (ddgi ? 0.42f : ssr && !raster_fast() ? 0.55f : 0.76f);
  pass.push_constant("rf_cap", cap);
  pass.push_constant("rf_prev_vp", s.vp);
  pass.push_constant("rf_prev_z", s.view_z);
  pass.dispatch(int3(math::divide_ceil(size, int2(8)), 1));
  inst_.manager->submit(pass, view);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_SHADER_IMAGE_ACCESS);
  if (probe) {
    /* One uint, sampled at a fixed 4x4 stride. The decision applies to this frame.
     * Geometry/shading are full-screen, so a high rejection ratio raises the whole budget. */
    uint32_t changed = 0;
    GPU_texture_read(s.stats, GPU_DATA_UINT, 0, &changed);
    const int2 count = math::divide_ceil(size, int2(4));
    raster_change_ = float(changed) / float(count.x * count.y);
    /* Short exposures have a higher noise floor. A widespread change
     * always gets the full budget regardless of the reconstruction scale. */
    const float stable = first == 1 ? 0.31f : 0.16f;
    const int target = raster_change_ < stable ? first :
                       raster_change_ < stable + 0.18f ? 2 * first : raster_budget_;
    /* DDGI needs subsequent updates after its initial probe warm-up. */
    inst_.sampling.finish_raster_prefix(uint64_t(ddgi ? std::max(4, target) : target));
  }
  if (!inst_.sampling.finished()) {
    return;
  }
  if (stage) {
    /* Queue DMA before the engine finishes the sample. Join only when Blender
     * asks for Combined. The CPU allocation and pass ownership stay unchanged. */
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    GPU_storagebuf_sync_to_host(s.output);
    staged_ = true;
  }
  s.vp = camera.persmat;
  s.window = camera.winmat;
  s.origin = camera.viewinv.location();
  s.view_z = z;
  s.frame = scene.r.cfra;
  s.layer = BLI_hash_string(inst_.view_layer->name);
  s.camera = inst_.camera_orig_object->id.session_uid;
  s.scene = scene.id.session_uid;
  s.exposure = scene.view_settings.exposure;
  s.lighting = lighting;
  s.size = size;
  s.border = border;
  s.samples = raster_budget_;
  raster_written_ = true;
}

void Film::raster_finish(bool complete)
{
  if (!raster_) {
    return;
  }
  if (surface_group_ > 1) {
    inst_.pipelines.deferred.release_raster_rays();
    inst_.gbuffer.release();
  }
  auto &s = *raster_;
  s.valid = complete && raster_written_;
  if (s.valid) {
    s.bank = 1 - s.bank;
    if (raster_probes() && !probe_cached_) {
      s.probe_frame = probe_animated_ ? s.frame - 16 : s.frame;
      s.probe_key = probe_key_;
    }
  }
  if (BLI_getenv("BLENDER_EEVEE_FILM_LOG")) {
    std::fprintf(stderr, "RasterFilm frame=%d mode=%d commit=%d reuse=%d scale=%d samples=%d "
                         "budget=%d change=%.6f light=%u seeded=%d cached=%d group=%d surfaces=%d traces=%d motion=%d local=%d dma=%d\n",
                 inst_.scene->r.cfra, raster_mode_, int(s.valid), int(raster_reuse_),
                 film_percent_, int(inst_.sampling.sample_index()), raster_budget_,
                 double(raster_change_), s.lighting, int(raster_seeded_), int(probe_cached_),
                 surface_group_, surface_builds_, ray_builds_, int(inst_.velocity.raster_motion),
                 int(raster_fast() && BLI_getenv("BLENDER_EEVEE_LOCAL")),
                 int(raster_written_ && BLI_getenv("BLENDER_EEVEE_STAGE_READ") &&
                     s.output.size() == int64_t(s.size.x) * s.size.y));
  }
  raster_swap();
  raster_ = nullptr;
}

void Film::init(const int2 &extent, const rcti *output_rect)
{
  using namespace math;

  Sampling &sampling = inst_.sampling;
  Scene &scene = *inst_.scene;

  if (inst_.is_viewport()) {
    /* Update detection of viewport setting. */
    const View3DShading &shading = inst_.v3d->shading;
    int update = 0;
    update += assign_if_different(ui_render_pass_, eViewLayerEEVEEPassType(shading.render_pass));
    update += assign_if_different(ui_aov_name_, std::string(shading.aov_name));
    if (update) {
      inst_.sampling.reset();
    }
  }

  this->depth = DepthState{0.0f, DRW_STATE_DEPTH_GREATER_EQUAL};

  /* Compute the passes needed by the viewport compositor. */
  Set<std::string> passes_used_by_viewport_compositor;
  if (inst_.is_viewport_compositor_used) {
    passes_used_by_viewport_compositor = bke::compositor::get_used_passes(
        scene, inst_.view_layer, bke::compositor::ExecutionMode::Preview);
    viewport_compositor_enabled_passes_ = get_viewport_compositor_enabled_passes(
        passes_used_by_viewport_compositor, inst_.view_layer);
  }
  else {
    viewport_compositor_enabled_passes_ = eViewLayerEEVEEPassType(0);
  }

  enabled_categories_ = PassCategory(0);
  init_aovs(passes_used_by_viewport_compositor);

  {
    /* Enable passes that need to be rendered. */
    if (inst_.is_viewport()) {
      /* Viewport Case. */
      eViewLayerEEVEEPassType enabled_passes = eViewLayerEEVEEPassType(
                                                   inst_.v3d->shading.render_pass) |
                                               viewport_compositor_enabled_passes_;

      if (inst_.overlays_enabled() || inst_.gpencil_engine_enabled()) {
        /* Overlays and Grease Pencil needs the depth for correct compositing.
         * Using the render pass ensure we store the center depth. */
        enabled_passes |= EEVEE_RENDER_PASS_DEPTH;
      }

      enabled_passes = with_light_pass_color_dependencies(enabled_passes);

      if (assign_if_different(enabled_passes_, enabled_passes)) {
        inst_.sampling.reset();
      }
    }
    else {
      /* Render Case. */
      enabled_passes_ = enabled_passes(inst_.view_layer);
    }

    enabled_passes_ = with_light_pass_color_dependencies(enabled_passes_);

    /* Filter obsolete passes. */
    enabled_passes_ &= ~(EEVEE_RENDER_PASS_UNUSED_8 | EEVEE_RENDER_PASS_UNUSED_14);

    if (scene.r.mode & R_MBLUR) {
      /* Disable motion vector pass if motion blur is enabled. */
      enabled_passes_ &= ~EEVEE_RENDER_PASS_VECTOR;
    }
  }
  {
    data_.scaling_factor = 1;
    if (inst_.is_viewport()) {
      data_.scaling_factor = BKE_render_preview_pixel_size(&inst_.scene->r);
    }
    /* Sharpen the LODs (1.5x) to avoid TAA filtering causing over-blur (see #122941). */
    data_.texture_lod_bias = 1.0f / (data_.scaling_factor * 1.5f);
  }
  int dlss_mode = 0;
  const int request = inst_.is_hwrt_engine ? inst_.scene->hwrt.viewport_reconstruction : 0;
  /* OptiX consumes the same linear HDR, material guides and motion as RR, at native resolution. */
  const bool optix = request == 12;
  const bool select_dlss = request >= 5 && request <= 12;
  {
    rcti fallback_rect;
    if (BLI_rcti_is_empty(output_rect)) {
      BLI_rcti_init(&fallback_rect, 0, extent[0], 0, extent[1]);
      output_rect = &fallback_rect;
    }

    display_extent = extent;

    data_.extent = int2(BLI_rcti_size_x(output_rect), BLI_rcti_size_y(output_rect));
    data_.offset = int2(output_rect->xmin, output_rect->ymin);
    data_.extent_inv = 1.0f / float2(data_.extent);
    data_.render_extent = divide_ceil(data_.extent, int2(data_.scaling_factor));
    init_temporal_scale();
    raster_init();
    /* A failed evaluation may still present the current Film. Subsequent frames
     * must go back to native rendering, until the user changes mode or size. */
    if (request != dlss_failed_mode_ || data_.extent != dlss_failed_extent_) {
      dlss_failed_mode_ = 0;
    }
    if (dlss_failed_mode_) {
      inst_.info_append("GPU reconstruction unavailable. Using RT Film. Change preset to retry.");
    }
    else if (select_dlss && !raster_ && film_percent_ == 100 &&
        !inst_.is_baking() && inst_.scene->hwrt.debug_mode == 0 &&
        inst_.camera.is_perspective() && !inst_.camera.has_brown_conrady() &&
        inst_.camera.overscan() == 0.0f && data_.scaling_factor == 1 &&
        (enabled_passes_ & EEVEE_RENDER_PASS_COMBINED) && data_.extent == display_extent &&
        data_.extent.x <= GPU_max_texture_size() && data_.extent.y <= GPU_max_texture_size())
    {
      const bool rr = request <= 8;
      int2 inner = data_.extent;
      if (optix || GPU_dlss_input_size(rr, request - (rr ? 5 : 8), data_.extent.x, data_.extent.y,
                              inner.x, inner.y))
      {
        dlss_mode = request;
        data_.render_extent = inner;
        if (inner != data_.extent) {
          const float2 ratio = float2(inner) / float2(data_.extent);
          film_percent_ = std::min(99, int(100.0f * ratio.x + 0.5f));
          data_.texture_lod_bias = std::sqrt(ratio.x * ratio.y) / 1.5f;
        }
      }
      else {
        inst_.info_append("NVIDIA NGX unavailable. Using RT Film.");
      }
    }
    else if (select_dlss && !inst_.is_baking()) {
      inst_.info_append("GPU reconstruction inactive: check projection, border, overscan, pixel size and render pass.");
    }
    data_.overscan = overscan_pixels_get(inst_.camera.overscan(), data_.render_extent);
    data_.render_extent += data_.overscan * 2;

    is_valid_render_extent_ = data_.render_extent.x <= GPU_max_texture_size() &&
                              data_.render_extent.y <= GPU_max_texture_size();
    if (!is_valid_render_extent_) {
      inst_.info_append_i18n(
          "Required render size ({}px) is larger than reported texture size limit ({}px).",
          max_ii(data_.render_extent.x, data_.render_extent.y),
          GPU_max_texture_size());

      data_.extent = int2(4, 4);
      data_.render_extent = int2(4, 4);
      data_.extent_inv = 1.0f / float2(data_.extent);
      data_.offset = int2(0, 0);
      data_.overscan = 0;
    }

    if (inst_.camera.is_panoramic()) {
      /* Reshape into a square so each face's pixel density stays close to the final film.
       * TODO: Remove once per projection face clipping is implemented. */
      int64_t render_pixel_count = data_.render_extent.x * int64_t(data_.render_extent.y);
      render_extent_shading_view_ = int2(ceilf(sqrtf(float(render_pixel_count))));
    }
    else {
      render_extent_shading_view_ = data_.render_extent;
    }

    data_.filter_radius = clamp_f(scene.r.gauss, 0.0f, 100.0f);
    if (sampling.sample_count() == 1) {
      /* Disable filtering if sample count is 1. */
      data_.filter_radius = 0.0f;
    }
    if (data_.scaling_factor > 1) {
      /* Fixes issue when using scaling factor and no filtering.
       * Without this, the filter becomes a dirac and samples gets only the fallback weight.
       * This results in a box blur instead of no filtering. */
      data_.filter_radius = math::max(data_.filter_radius, 0.0001f);
    }
    if (inst_.camera.is_panoramic()) {
      /* Avoid div by zero in the panoramic filter weights. */
      data_.filter_radius = math::max(data_.filter_radius, 0.0001f);
    }

    data_.cryptomatte_samples_len = inst_.view_layer->cryptomatte_levels;

    data_.background_opacity = (scene.r.alphamode == R_ALPHAPREMUL) ? 0.0f : 1.0f;
    if (inst_.is_viewport() && false /* TODO(fclem): StudioLight */) {
      data_.background_opacity = inst_.v3d->shading.studiolight_background;
    }

    const eViewLayerEEVEEPassType data_passes = EEVEE_RENDER_PASS_DEPTH |
                                                EEVEE_RENDER_PASS_NORMAL |
                                                EEVEE_RENDER_PASS_POSITION |
                                                EEVEE_RENDER_PASS_VECTOR;
    const eViewLayerEEVEEPassType color_passes_1 = EEVEE_RENDER_PASS_DIFFUSE_LIGHT |
                                                   EEVEE_RENDER_PASS_DIFFUSE_COLOR |
                                                   EEVEE_RENDER_PASS_SPECULAR_LIGHT |
                                                   EEVEE_RENDER_PASS_SPECULAR_COLOR;
    const eViewLayerEEVEEPassType color_passes_2 = EEVEE_RENDER_PASS_VOLUME_LIGHT |
                                                   EEVEE_RENDER_PASS_EMIT |
                                                   EEVEE_RENDER_PASS_ENVIRONMENT |
                                                   EEVEE_RENDER_PASS_MIST |
                                                   EEVEE_RENDER_PASS_SHADOW | EEVEE_RENDER_PASS_AO;
    const eViewLayerEEVEEPassType color_passes_3 = EEVEE_RENDER_PASS_TRANSPARENT;
    const eViewLayerEEVEEPassType denoising_passes = EEVEE_RENDER_PASS_DENOISING_DEPTH |
                                                     EEVEE_RENDER_PASS_DENOISING_NORMAL |
                                                     EEVEE_RENDER_PASS_DENOISING_ROUGHNESS |
                                                     EEVEE_RENDER_PASS_DENOISING_DIFFUSE_ALBEDO |
                                                     EEVEE_RENDER_PASS_DENOISING_SPECULAR_ALBEDO;
    const eViewLayerEEVEEPassType cryptomatte_passes = EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET |
                                                       EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL |
                                                       EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT;

    data_.exposure_scale = pow2f(scene.view_settings.exposure);
    if (enabled_passes_ & data_passes) {
      enabled_categories_ |= PASS_CATEGORY_DATA;
    }
    if (enabled_passes_ & color_passes_1) {
      enabled_categories_ |= PASS_CATEGORY_COLOR_1;
    }
    if (enabled_passes_ & color_passes_2) {
      enabled_categories_ |= PASS_CATEGORY_COLOR_2;
    }
    if (enabled_passes_ & color_passes_3) {
      enabled_categories_ |= PASS_CATEGORY_COLOR_3;
    }
    if (enabled_passes_ & cryptomatte_passes) {
      enabled_categories_ |= PASS_CATEGORY_CRYPTOMATTE;
    }
    if (enabled_passes_ & denoising_passes) {
      enabled_categories_ |= PASS_CATEGORY_DENOISE;
    }
  }
  {
    /* Set pass offsets. */

    data_.display_id = aovs_info.display_id;
    data_.display_storage_type = aovs_info.display_is_value ? PASS_STORAGE_VALUE :
                                                              PASS_STORAGE_COLOR;

    /* Combined is in a separate buffer. */
    data_.combined_id = (enabled_passes_ & EEVEE_RENDER_PASS_COMBINED) ? 0 : -1;
    /* Depth is in a separate buffer. */
    data_.depth_id = (enabled_passes_ & EEVEE_RENDER_PASS_DEPTH) ? 0 : -1;

    data_.color_len = 0;
    data_.value_len = 0;

    int cryptomatte_id = 0;
    auto pass_index_get = [&](eViewLayerEEVEEPassType pass_type) {
      ePassStorageType storage_type = pass_storage_type(pass_type);
      int index = -1;
      if (enabled_passes_ & pass_type) {
        if (storage_type == PASS_STORAGE_COLOR) {
          index = data_.color_len++;
        }
        else if (storage_type == PASS_STORAGE_VALUE) {
          index = data_.value_len++;
        }
        else if (storage_type == PASS_STORAGE_CRYPTOMATTE) {
          index = cryptomatte_id;
          cryptomatte_id += divide_ceil_u(data_.cryptomatte_samples_len, 2u);
        }
        else if (storage_type == PASS_STORAGE_DENOISING_DEPTH) {
          index = 0;
        }

        if (inst_.is_viewport() && inst_.v3d->shading.render_pass == pass_type) {
          data_.display_id = index;
          data_.display_storage_type = storage_type;
        }
      }
      return index;
    };

    data_.mist_id = pass_index_get(EEVEE_RENDER_PASS_MIST);
    data_.normal_id = pass_index_get(EEVEE_RENDER_PASS_NORMAL);
    data_.position_id = pass_index_get(EEVEE_RENDER_PASS_POSITION);
    data_.vector_id = pass_index_get(EEVEE_RENDER_PASS_VECTOR);
    data_.diffuse_light_id = pass_index_get(EEVEE_RENDER_PASS_DIFFUSE_LIGHT);
    data_.diffuse_color_id = pass_index_get(EEVEE_RENDER_PASS_DIFFUSE_COLOR);
    data_.specular_light_id = pass_index_get(EEVEE_RENDER_PASS_SPECULAR_LIGHT);
    data_.specular_color_id = pass_index_get(EEVEE_RENDER_PASS_SPECULAR_COLOR);
    data_.volume_light_id = pass_index_get(EEVEE_RENDER_PASS_VOLUME_LIGHT);
    data_.emission_id = pass_index_get(EEVEE_RENDER_PASS_EMIT);
    data_.environment_id = pass_index_get(EEVEE_RENDER_PASS_ENVIRONMENT);
    data_.shadow_id = pass_index_get(EEVEE_RENDER_PASS_SHADOW);
    data_.ambient_occlusion_id = pass_index_get(EEVEE_RENDER_PASS_AO);
    data_.transparent_id = pass_index_get(EEVEE_RENDER_PASS_TRANSPARENT);

    data_.denoising_depth_id = pass_index_get(EEVEE_RENDER_PASS_DENOISING_DEPTH);
    data_.denoising_normal_id = pass_index_get(EEVEE_RENDER_PASS_DENOISING_NORMAL);
    data_.denoising_roughness_id = pass_index_get(EEVEE_RENDER_PASS_DENOISING_ROUGHNESS);
    data_.denoising_diffuse_albedo_id = pass_index_get(EEVEE_RENDER_PASS_DENOISING_DIFFUSE_ALBEDO);
    data_.denoising_specular_albedo_id = pass_index_get(
        EEVEE_RENDER_PASS_DENOISING_SPECULAR_ALBEDO);

    data_.oidn_id = -1;
#ifdef WITH_OPENIMAGEDENOISE
    const int oidn_flag = inst_.is_viewport() ? SCE_EEVEE_OIDN_VIEWPORT : SCE_EEVEE_OIDN_RENDER;
    /* Skip the split and the extra buffers entirely for converged offline renders. */
    const bool live_view = inst_.is_viewport() && !inst_.is_viewport_image_render;
    if (!select_dlss && (inst_.settings().oidn_flags & oidn_flag) && data_.combined_id >= 0 &&
        is_valid_render_extent_ && (live_view || inst_.sampling.sample_count() < 64))
    {
      data_.oidn_id = data_.color_len;
      data_.color_len += 4;
    }
#endif
    if (!oidn_enabled()) {
      oidn_.reset();
      oidn_output_valid_ = false;
      oidn_filtered_tx_.free();
      oidn_combined_tx_.free();
    }
    data_.aov_color_id = data_.color_len;
    data_.aov_value_id = data_.value_len;

    data_.aov_color_len = aovs_info.color_len;
    data_.aov_value_len = aovs_info.value_len;

    data_.color_len += data_.aov_color_len;
    data_.value_len += data_.aov_value_len;

    data_.cryptomatte_object_id = pass_index_get(EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT);
    data_.cryptomatte_asset_id = pass_index_get(EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET);
    data_.cryptomatte_material_id = pass_index_get(EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL);
  }
  {
    int2 weight_extent = (inst_.camera.is_panoramic() || inst_.camera.has_brown_conrady() ||
                          (data_.scaling_factor > 1 || film_percent_ != 100)) ?
                             data_.extent :
                             int2(1);

    gpu::TextureFormat color_format = gpu::TextureFormat::SFLOAT_16_16_16_16;
    gpu::TextureFormat float_format = gpu::TextureFormat::SFLOAT_16;
    gpu::TextureFormat weight_format = gpu::TextureFormat::SFLOAT_32;
    gpu::TextureFormat depth_format = gpu::TextureFormat::SFLOAT_32;
    gpu::TextureFormat cryptomatte_format = gpu::TextureFormat::SFLOAT_32_32_32_32;

    int reset = 0;
    if (raster_) {
      raster_swap();
      enabled_categories_ |= PASS_CATEGORY_DATA;
      data_.depth_id = 0;
    }
    reset += depth_tx_.ensure_2d(depth_format, data_.extent);
    reset += color_accum_tx_.ensure_2d_array(color_format,
                                             (data_.color_len > 0) ? data_.extent : int2(1),
                                             (data_.color_len > 0) ? data_.color_len : 1);
    reset += value_accum_tx_.ensure_2d_array(float_format,
                                             (data_.value_len > 0) ? data_.extent : int2(1),
                                             (data_.value_len > 0) ? data_.value_len : 1);
    /* Divided by two as two cryptomatte samples fit in pixel (RG, BA). */
    int cryptomatte_array_len = cryptomatte_layer_len_get() *
                                divide_ceil_u(data_.cryptomatte_samples_len, 2u);
    reset += cryptomatte_tx_.ensure_2d_array(cryptomatte_format,
                                             (cryptomatte_array_len > 0) ? data_.extent : int2(1),
                                             (cryptomatte_array_len > 0) ? cryptomatte_array_len :
                                                                           1);
    reset += denoising_depth_tx_.ensure_2d(
        depth_format,
        (enabled_passes_ & EEVEE_RENDER_PASS_DENOISING_DEPTH) ? data_.extent : int2(1));

    if (dlaa_handle_ && (dlss_mode_ == 12) != (dlss_mode == 12)) {
      GPU_dlaa_destroy(dlaa_handle_);
      dlaa_handle_ = nullptr;
    }
    if (assign_if_different(dlss_mode_, dlss_mode)) {
      dlaa_history_valid_ = false;
      inst_.sampling.reset();
      reset++;
    }
    const bool request_rr = (dlss_mode > 0 && dlss_mode <= 8) || dlss_mode == 12;
    const bool want_dlaa = dlss_mode != 0 ||
                           (!select_dlss && (inst_.settings().flag & SCE_EEVEE_DLAA_ENABLED) &&
                            !inst_.camera.is_panoramic() && is_valid_render_extent_ &&
                            data_.combined_id != -1 && GPU_dlaa_is_supported());
    if (want_dlaa) {
      if (dlaa_handle_ == nullptr) {
        dlaa_handle_ = GPU_dlaa_create(dlss_mode == 12);
      }
    }
    else if (dlaa_handle_ != nullptr) {
      GPU_dlaa_destroy(dlaa_handle_);
      dlaa_handle_ = nullptr;
    }
    const bool enable_dlaa = want_dlaa && (dlaa_handle_ != nullptr);
    if (assign_if_different(use_rr_, enable_dlaa && request_rr)) {
      dlaa_history_valid_ = false;
      reset++;
    }
    /* Bypass Film TAA only for the live beauty view. Coverage, render passes and
     * offline sampling still need their separate full resolution accumulators. */
    const bool direct = enable_dlaa && dlss_mode && inst_.is_viewport() &&
                        !inst_.is_viewport_image_render && data_.display_id == -1 &&
                        data_.background_opacity == 1.0f && !data_.aov_color_len &&
                        !data_.aov_value_len &&
                        !(uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_COMBINED |
                                                        EEVEE_RENDER_PASS_DEPTH));
    if (assign_if_different(dlss_direct_, direct)) {
      inst_.sampling.reset();
      reset++;
    }
    /* A direct view never samples Film history. Leave valid descriptors for the
     * shared copy shader but do not allocate or clear a second full-size TAA bank. */
    const int2 accum_extent = direct ? int2(1) : data_.extent;
    if (direct) {
      weight_extent = int2(1);
    }
    if (inst_.is_hwrt_engine && is_valid_render_extent_ &&
        data_.combined_id >= 0 && !oidn_enabled() && !data_.aov_color_len && !data_.aov_value_len &&
        !(uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_COMBINED | EEVEE_RENDER_PASS_DEPTH)))
    {
      weight_extent = int2(1);
    }
    reset += combined_tx_.current().ensure_2d(color_format, accum_extent);
    reset += combined_tx_.next().ensure_2d(color_format, accum_extent);
    reset += weight_tx_.current().ensure_2d_array(weight_format, weight_extent, 2);
    reset += weight_tx_.next().ensure_2d_array(weight_format, weight_extent, 2);
    const int2 input_size = dlss_mode ? data_.render_extent : data_.extent;
    const int2 history_size = use_rr_ && dlss_mode != 12 && inst_.is_viewport() ? data_.extent : int2(1);
    reset += rr_history_.current().ensure_2d(color_format, history_size);
    reset += rr_history_.next().ensure_2d(color_format, history_size);
    rr_hit.ensure_2d(gpu::TextureFormat::SFLOAT_32, use_rr_ ? input_size : int2(1),
                     GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE);
    if (assign_if_different(use_dlaa_, enable_dlaa)) {
      inst_.sampling.reset();
      reset++;
    }
    if (use_dlaa_) {
      /* Static DLAA needs the depth of the sample closest to the pixel center. */
      enabled_categories_ |= PASS_CATEGORY_DATA;
      data_.depth_id = 0;
      const eGPUTextureUsage dlaa_usage = GPU_TEXTURE_USAGE_SHADER_READ |
                                         GPU_TEXTURE_USAGE_SHADER_WRITE;
      reset += dlaa_color_tx_.ensure_2d(color_format, input_size, dlaa_usage);
      reset += dlaa_depth_tx_.ensure_2d(depth_format, input_size, dlaa_usage);
      reset += dlaa_mv_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16_16, input_size, dlaa_usage);
      reset += dlaa_output_tx_.ensure_2d(color_format, data_.extent, dlaa_usage);
      for (Texture *t : {rr_normal_.ptr(), rr_diffuse_.ptr(), rr_specular_.ptr()}) {
        reset += t->ensure_2d(color_format, use_rr_ ? input_size : int2(1), dlaa_usage);
      }
    }
    else {
      dlaa_color_tx_.free();
      dlaa_depth_tx_.free();
      dlaa_mv_tx_.free();
      dlaa_output_tx_.free();
      rr_normal_.free();
      rr_diffuse_.free();
      rr_specular_.free();
    }

    if (reset > 0) {
      invalidate_history();
      use_reprojection_ = false;

      /* Avoid NaN in uninitialized texture memory making history blending dangerous. */
      color_accum_tx_.clear(float4(0.0f));
      value_accum_tx_.clear(float4(0.0f));
      combined_tx_.current().clear(float4(0.0f));
      weight_tx_.current().clear(float4(0.0f));
      depth_tx_.clear(float4(0.0f));
      cryptomatte_tx_.clear(float4(0.0f));
      denoising_depth_tx_.clear(float4(0.0f));
    }
  }
}

void Film::sync()
{
  film_temporal_init();
  integrator_sync();
  if (raster_ || film_percent_ != 100) {
    temporal_border_ = overscan_pixels_get(inst_.camera.overscan(), data_.extent);
  }
  /* We use a fragment shader for viewport because we need to output the depth.
   *
   * Compute shader is also used to work around Metal/Intel iGPU issues concerning
   * read write support for array textures. In this case the copy_ps_ is used to
   * copy the right color/value to the framebuffer.
   *
   * It is also disabled for Windows on ARM as certain GPU/Driver combinations will cause a driver
   * compiler crash. There is no way to detect up front when this is the case.
   *
   * See #153463
   */
  /* The fragment shader path below is only safe to call once per frame, so force the
   * compute path for panoramic to avoid a race between accumulate calls. */
  use_compute_ = inst_.is_hwrt_engine || !inst_.is_viewport() || inst_.camera.is_panoramic() ||
                 use_dlaa_ || oidn_enabled() ||
                 GPU_type_matches(GPU_DEVICE_INTEL, GPU_OS_MAC, GPU_DRIVER_ANY) ||
                 GPU_type_matches_ex(
                     GPU_DEVICE_QUALCOMM, GPU_OS_WIN, GPU_DRIVER_ANY, GPU_BACKEND_VULKAN);

  if (inst_.is_hwrt_engine) {
    rt_passes_sync();
  }
  else {
    accumulate_ps_.init();
    eShaderType shader = inst_.camera.is_panoramic() ? FILM_COMP_PANORAMIC :
                                                       (use_compute_ ? FILM_COMP : FILM_FRAG);
    /* TODO(fclem): Shader variation for scaled resolution. */

    gpu::Shader *sh = inst_.shaders.static_shader_get(shader);
    init_pass(accumulate_ps_, sh);
    /* Sync with rendering passes. */
    accumulate_ps_.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    if (use_compute_) {
      accumulate_ps_.dispatch(int3(math::divide_ceil(data_.extent, int2(FILM_GROUP_SIZE)), 1));
    }
    else {
      accumulate_ps_.push_constant("display_only", &display_only_);
      accumulate_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
    }
  }

  if (!inst_.is_hwrt_engine && use_compute_ && inst_.is_viewport()) {
    copy_ps_.init();
    init_pass(copy_ps_, inst_.shaders.static_shader_get(FILM_COPY));
    copy_ps_.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    copy_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }

  dlaa_prep_ps_.init();
  dlaa_resolve_ps_.init();
  if (use_dlaa_) {
    gpu::Shader *prep_sh = inst_.shaders.static_shader_get(FILM_DLAA_PREP);
    RenderBuffers &rbuffers = inst_.render_buffers;
    VelocityModule &velocity = inst_.velocity;
    eVelocityStep step_next = inst_.is_viewport() ? STEP_PREVIOUS : STEP_NEXT;

    dlaa_prep_ps_.specialize_constant(prep_sh, "scaling_factor", data_.scaling_factor);
    dlaa_prep_ps_.specialize_constant(prep_sh, "use_reprojection", &use_reprojection_);
    dlaa_prep_ps_.state_set(DRW_STATE_NO_DRAW);
    dlaa_prep_ps_.shader_set(prep_sh);
    dlaa_prep_ps_.bind_resources(inst_.uniform_data);
    dlaa_prep_ps_.bind_ubo("camera_prev", &(*velocity.camera_steps[STEP_PREVIOUS]));
    dlaa_prep_ps_.bind_ubo("camera_curr", &(*velocity.camera_steps[STEP_CURRENT]));
    dlaa_prep_ps_.bind_ubo("camera_next", &(*velocity.camera_steps[step_next]));
    dlaa_prep_ps_.bind_texture("depth_tx", &rbuffers.depth_tx);
    dlaa_prep_ps_.bind_texture("combined_tx", &combined_final_tx_);
    dlaa_prep_ps_.bind_texture("film_color_tx", &pre_dlaa_tx_,
                               GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
    dlaa_prep_ps_.bind_texture("native_tx", &combined_tx_.current());
    dlaa_prep_ps_.push_constant("use_oidn", &oidn_output_valid_);
    dlaa_prep_ps_.bind_texture("film_depth_tx", &depth_tx_);
    dlaa_prep_ps_.bind_texture("vector_tx", &rbuffers.vector_tx);
    dlaa_prep_ps_.bind_texture("rr_color_tx", &rbuffers.rp_color_tx);
    dlaa_prep_ps_.bind_texture("rr_value_tx", &rbuffers.rp_value_tx);
    dlaa_prep_ps_.bind_image("rr_normal_img", &rr_normal_);
    dlaa_prep_ps_.bind_image("rr_diffuse_img", &rr_diffuse_);
    dlaa_prep_ps_.bind_image("rr_specular_img", &rr_specular_);
    dlaa_prep_ps_.push_constant("rr_active", use_rr_);
    dlaa_prep_ps_.bind_image("dlaa_color_img", &dlaa_color_tx_);
    dlaa_prep_ps_.bind_image("dlaa_depth_img", &dlaa_depth_tx_);
    dlaa_prep_ps_.bind_image("dlaa_mv_img", &dlaa_mv_tx_);
    dlaa_prep_ps_.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    const int2 input_size = dlss_mode_ ? data_.render_extent : data_.extent;
    dlaa_prep_ps_.dispatch(int3(math::divide_ceil(input_size, int2(FILM_GROUP_SIZE)), 1));

    gpu::Shader *resolve_sh = inst_.shaders.static_shader_get(FILM_DLAA_RESOLVE);
    dlaa_resolve_ps_.state_set(DRW_STATE_NO_DRAW);
    dlaa_resolve_ps_.shader_set(resolve_sh);
    dlaa_resolve_ps_.bind_ubo("camera_prev", &(*velocity.camera_steps[STEP_PREVIOUS]));
    dlaa_resolve_ps_.bind_texture("film_color_tx", &pre_dlaa_tx_);
    dlaa_resolve_ps_.bind_texture("rr_history_tx", &rr_history_.current(),
                                  GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
    dlaa_resolve_ps_.bind_texture("rr_motion_tx", &dlaa_mv_tx_);
    dlaa_resolve_ps_.bind_texture("dlss_input_tx", &dlaa_color_tx_,
                                  GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
    dlaa_resolve_ps_.bind_image("dlss_view_depth_img", &depth_tx_);
    dlaa_resolve_ps_.push_constant("direct_view", dlss_direct_);
    dlaa_resolve_ps_.push_constant("ngx_valid", &dlaa_output_valid_);
    dlaa_resolve_ps_.bind_texture("rr_hit_tx", &rr_hit);
    dlaa_resolve_ps_.bind_texture("rr_surface_tx", &rr_normal_);
    dlaa_resolve_ps_.push_constant("linear_depth", use_rr_);
    dlaa_resolve_ps_.bind_texture("rr_depth_tx", &dlaa_depth_tx_);
    dlaa_resolve_ps_.bind_image("rr_next_img", &rr_history_.next());
    dlaa_resolve_ps_.push_constant("rr_reuse", &rr_reuse_);
    dlaa_resolve_ps_.push_constant("rr_jitter", &data_.subpixel_offset);
    dlaa_resolve_ps_.push_constant("rr_store", use_rr_ && dlss_mode_ != 12 && inst_.is_viewport() &&
                                               !BLI_getenv("BLENDER_HWRT_RR_RAW"));
    dlaa_resolve_ps_.bind_image("out_combined_img", &dlaa_output_tx_);
    dlaa_resolve_ps_.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
    dlaa_resolve_ps_.dispatch(int3(math::divide_ceil(data_.extent, int2(FILM_GROUP_SIZE)), 1));
  }

  const int cryptomatte_layer_count = cryptomatte_layer_len_get();
  const bool is_cryptomatte_pass_enabled = cryptomatte_layer_count > 0;
  const bool do_cryptomatte_sorting = !inst_.is_viewport() || inst_.is_viewport_compositor_used;
  cryptomatte_post_ps_.init();
  if (is_cryptomatte_pass_enabled && do_cryptomatte_sorting) {
    cryptomatte_post_ps_.state_set(DRW_STATE_NO_DRAW);
    cryptomatte_post_ps_.shader_set(inst_.shaders.static_shader_get(FILM_CRYPTOMATTE_POST));
    cryptomatte_post_ps_.bind_image("cryptomatte_img", &cryptomatte_tx_);
    cryptomatte_post_ps_.bind_resources(inst_.uniform_data);
    cryptomatte_post_ps_.push_constant("cryptomatte_layer_len", cryptomatte_layer_count);
    cryptomatte_post_ps_.push_constant("cryptomatte_samples_per_layer",
                                       inst_.view_layer->cryptomatte_levels);
    int2 dispatch_size = math::divide_ceil(int2(cryptomatte_tx_.size()), int2(FILM_GROUP_SIZE));
    cryptomatte_post_ps_.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
    cryptomatte_post_ps_.dispatch(int3(UNPACK2(dispatch_size), 1));
  }
}

void Film::init_pass(PassSimple &pass, gpu::Shader *sh)
{
  GPUSamplerState filter = {GPU_SAMPLER_FILTERING_LINEAR};
  RenderBuffers &rbuffers = inst_.render_buffers;
  VelocityModule &velocity = inst_.velocity;

  pass.specialize_constant(sh, "correct_grid", temporal_border_ >= 0);
  pass.specialize_constant(sh, "enabled_categories", uint(enabled_categories_));
  pass.specialize_constant(sh, "samples_len", &data_.samples_len);
  pass.specialize_constant(sh, "use_reprojection", &use_reprojection_);
  pass.specialize_constant(sh, "scaling_factor", data_.scaling_factor);
  pass.specialize_constant(sh, "combined_id",
                           &pass == &rt_passes_ps_ ? &accumulate_combined_ : &data_.combined_id);
  pass.specialize_constant(sh, "display_id", &data_.display_id);
  pass.specialize_constant(sh, "normal_id", &data_.normal_id);
  pass.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_WRITE_DEPTH | DRW_STATE_DEPTH_ALWAYS);
  pass.shader_set(sh);
  pass.push_constant("film_border", temporal_border_);
  pass.push_constant("film_handoff", &temporal_mix_);
  /* For viewport, only previous motion is supported.
   * Still bind previous step to avoid undefined behavior. */
  eVelocityStep step_next = inst_.is_viewport() ? STEP_PREVIOUS : STEP_NEXT;

  pass.bind_resources(inst_.uniform_data);
  pass.bind_ubo("camera_prev", &(*velocity.camera_steps[STEP_PREVIOUS]));
  pass.bind_ubo("camera_curr", &(*velocity.camera_steps[STEP_CURRENT]));
  pass.bind_ubo("camera_next", &(*velocity.camera_steps[step_next]));
  pass.bind_texture("depth_tx", &rbuffers.depth_tx);
  if (&pass == &copy_ps_ && temporal_candidate_) {
    pass.bind_texture("combined_tx", &handoff_tx_, filter);
  }
  else {
    pass.bind_texture("combined_tx", &combined_final_tx_, filter);
  }
  pass.bind_texture("vector_tx", &rbuffers.vector_tx);
  pass.bind_texture("rp_color_tx", &rbuffers.rp_color_tx);
  pass.bind_texture("rp_value_tx", &rbuffers.rp_value_tx);
  pass.bind_texture("cryptomatte_tx", &rbuffers.cryptomatte_tx);
  /* NOTE(@fclem): 16 is the max number of sampled texture in many implementations.
   * If we need more, we need to pack more of the similar passes in the same textures as arrays or
   * use image binding instead. */
  pass.bind_image("in_weight_img", &weight_tx_.current());
  pass.bind_image("out_weight_img", &weight_tx_.next());
  if (&pass == &copy_ps_) {
    pass.bind_texture("in_combined_tx", &display_combined_tx_, filter);
  }
  else {
    pass.bind_texture("in_combined_tx", &combined_tx_.current(), filter);
  }
  pass.bind_image("out_combined_img", &combined_tx_.next());
  pass.bind_image("depth_img", &depth_tx_);
  pass.bind_image("color_accum_img", &color_accum_tx_);
  pass.bind_image("value_accum_img", &value_accum_tx_);
  pass.bind_image("cryptomatte_img", &cryptomatte_tx_);
  pass.bind_image("denoising_depth_img", &denoising_depth_tx_);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_resources(inst_.sampling);
}

void Film::end_sync()
{
  use_reprojection_ = dlss_direct_ ||
                      (inst_.sampling.interactive_mode() && !inst_.camera.is_panoramic());
  if (temporal_border_ >= 0) {
    /* A warped view needs the RT sensor mapping for display reprojection. */
    use_reprojection_ &= !inst_.camera.has_brown_conrady() || temporal_candidate_;
    if (inst_.camera.camera_changed() || inst_.camera.overscan_changed() ||
        inst_.velocity.camera_changed_projection())
    {
      invalidate_history();
    }
  }

  /* Just bypass the reprojection and reset the accumulation. */
  if (inst_.is_viewport() && !use_reprojection_ && inst_.sampling.is_reset()) {
    use_reprojection_ = false;
    invalidate_history();
  }

  if (temporal_) {
    film_temporal_sync();
  }

  aovs_info.push_update();

  sync_mist();

  /* Update sample table length for specialization warm up.
   * Otherwise, we will warm a specialization that is not actually used.
   * We still need to update it once per sample afterward. */
  update_sample_table();

  if (inst_.is_hwrt_engine) {
    if (needs_auxiliary_) {
      inst_.manager->warm_shader_specialization(rt_passes_ps_);
    }
  }
  else {
    inst_.manager->warm_shader_specialization(accumulate_ps_);
    if (inst_.is_viewport() && use_compute_) {
      inst_.manager->warm_shader_specialization(copy_ps_);
    }
  }
  inst_.manager->warm_shader_specialization(cryptomatte_post_ps_);
}

float2 Film::pixel_jitter_get() const
{
  if (inst_.is_hwrt_engine) {
    return rt_pixel_phase();
  }
  float2 jitter = inst_.sampling.rng_2d_get(SAMPLING_FILTER_U);

  if (!use_box_filter && data_.filter_radius < M_SQRT1_2 && !inst_.camera.is_panoramic() &&
      !inst_.sampling.use_custom_pixel_jitter_sample())
  {
    /* For filter size less than a pixel, change sampling strategy and use a uniform disk
     * distribution covering the filter shape. This avoids putting samples in areas without any
     * weights. */
    /* TODO(fclem): Importance sampling could be a better option here. */
    /* NOTE: We bias the disk to encompass most of the energy of the filter to avoid energy issues
     * with motion blur at low sample. */
    const float bias = 0.5f;
    jitter = Sampling::sample_disk(jitter) * bias * data_.filter_radius;
  }
  else {
    /* Jitter the size of a whole pixel. [-0.5..0.5] */
    jitter -= 0.5f;
  }

  if (data_.scaling_factor > 1) {
    /* In this case, the jitter sequence is the same for the number of film pixel a render pixel
     * covers. This allows to add a manual offset to the different film pixels to ensure they get
     * appropriate coverage instead of waiting that random sampling covers all the area. This
     * ensures a much faster convergence. */
    const int scale = data_.scaling_factor;
    const int render_pixel_per_final_pixel = square_i(scale);
    /* TODO(fclem): Random in Z-order curve. */
    /* Works great for the scaling factor we have. */
    int prime = (render_pixel_per_final_pixel / 2) - 1;
    /* For now just randomize in scan-lines using a prime number. */
    uint64_t index = (inst_.sampling.sample_index() * prime) % render_pixel_per_final_pixel;
    int2 pixel_co = int2(index % scale, index / scale);
    /* The jitter is applied on render target pixels. Make it proportional to film pixel. */
    jitter /= float(scale);
    /* Offset from the render pixel center to the center of film pixel. */
    jitter += ((float2(pixel_co) + 0.5f) / scale) - 0.5f;
  }
  return jitter;
}

eViewLayerEEVEEPassType Film::enabled_passes_get() const
{
  if (inst_.is_viewport() && use_reprojection_) {
    /* Enable motion vector rendering but not the accumulation buffer. */
    return enabled_passes_ | EEVEE_RENDER_PASS_VECTOR;
  }
  return enabled_passes_;
}

int Film::cryptomatte_layer_len_get() const
{
  int result = 0;
  result += data_.cryptomatte_object_id == -1 ? 0 : 1;
  result += data_.cryptomatte_asset_id == -1 ? 0 : 1;
  result += data_.cryptomatte_material_id == -1 ? 0 : 1;
  return result;
}

void Film::update_sample_table()
{
  if (inst_.is_hwrt_engine) {
    rt_sample_table();
    return;
  }
  /* Offset in render target pixels. */
  data_.subpixel_offset = pixel_jitter_get();

  int filter_radius_ceil = ceilf(data_.filter_radius);
  float filter_radius_sqr = square_f(data_.filter_radius);

  /* Reset */
  for (FilmSample &sample : data_.samples) {
    sample.texel = int2(0, 0);
    sample.weight = 0.0f;
  }

  data_.samples_len = 0;
  if (inst_.camera.is_panoramic()) {
    /* Samples are jittered and weighted on the GPU (see `panoramic_sample_get`). */
    data_.samples_len = FILM_PANORAMIC_SAMPLE_LEN;
  }
  else if (film_percent_ != 100) {
    /* Center first. Per-pixel fractions, weights and nearest data samples are
     * evaluated in the shader; no scale-specific pipeline permutations. */
    for (int k = 0; k < 9; ++k) {
      const int i = k == 0 ? 4 : (k == 4 ? 0 : k);
      data_.samples[k].texel = int2(i % 3 - 1, i / 3 - 1);
      data_.samples[k].weight = -1.0f;
    }
    data_.samples_len = 9;
    data_.samples_weight_total = -1.0f;
  }
  else if (data_.scaling_factor > 1) {
    /* For this case there might be no valid samples for some pixels.
     * Still visit all four neighbors to have the best weight available.
     * Note that weight is computed on the GPU as it is different for each sample. */
    /* TODO(fclem): Make it work for filters larger than then scaling_factor. */
    for (int y = 0; y <= 1; y++) {
      for (int x = 0; x <= 1; x++) {
        FilmSample &sample = data_.samples[data_.samples_len];
        sample.texel = int2(x, y);
        sample.weight = -1.0f; /* Computed on GPU. */
        data_.samples_len++;
      }
    }
    data_.samples_weight_total = -1.0f; /* Computed on GPU. */
  }
  else if (use_box_filter || data_.filter_radius < 0.01f) {
    /* Disable gather filtering. */
    data_.samples[0].texel = int2(0, 0);
    data_.samples[0].weight = 1.0f;
    data_.samples_weight_total = 1.0f;
    data_.samples_len = 1;
  }
  /* NOTE: Threshold determined by hand until we don't hit the assert below. */
  else if (data_.filter_radius < 2.20f) {
    /* Small filter Size. */
    int closest_index = 0;
    float closest_distance = FLT_MAX;
    data_.samples_weight_total = 0.0f;
    /* TODO(fclem): For optimization, could try Z-tile ordering. */
    for (int y = -filter_radius_ceil; y <= filter_radius_ceil; y++) {
      for (int x = -filter_radius_ceil; x <= filter_radius_ceil; x++) {
        float2 pixel_offset = float2(x, y) - data_.subpixel_offset;
        float distance_sqr = math::length_squared(pixel_offset);
        if (distance_sqr < filter_radius_sqr) {
          if (data_.samples_len >= FILM_PRECOMP_SAMPLE_MAX) {
            BLI_assert_msg(0, "Precomputed sample table is too small.");
            break;
          }
          FilmSample &sample = data_.samples[data_.samples_len];
          sample.texel = int2(x, y);
          sample.weight = film_filter_weight(data_.filter_radius, distance_sqr);
          data_.samples_weight_total += sample.weight;

          if (distance_sqr < closest_distance) {
            closest_distance = distance_sqr;
            closest_index = data_.samples_len;
          }
          data_.samples_len++;
        }
      }
    }
    /* Put the closest one in first position. */
    if (closest_index != 0) {
      std::swap(data_.samples[closest_index], data_.samples[0]);
    }
    /* Avoid querying a different shader specialization for this case.
     * This can happen with the default settings. */
    if (data_.samples_len <= 9) {
      data_.samples_len = 9;
    }
  }
  else {
    /* Large Filter Size. */
    MutableSpan<FilmSample> sample_table(data_.samples, FILM_PRECOMP_SAMPLE_MAX);
    /* To avoid hitting driver TDR and slowing rendering too much we use random sampling. */
    /* TODO(fclem): This case needs more work. We could distribute the samples better to avoid
     * loading the same pixel twice. */
    data_.samples_len = sample_table.size();
    data_.samples_weight_total = 0.0f;

    int i = 0;
    for (FilmSample &sample : sample_table) {
      /* TODO(fclem): Own RNG. */
      float2 random_2d = inst_.sampling.rng_2d_get(SAMPLING_SSS_U);
      /* This randomization makes sure we converge to the right result but also makes nearest
       * neighbor filtering not converging rapidly. */
      random_2d.x = (random_2d.x + i) / float(FILM_PRECOMP_SAMPLE_MAX);

      float2 pixel_offset = math::floor(Sampling::sample_spiral(random_2d) * data_.filter_radius);
      sample.texel = int2(pixel_offset);

      float distance_sqr = math::length_squared(pixel_offset - data_.subpixel_offset);
      sample.weight = film_filter_weight(data_.filter_radius, distance_sqr);
      data_.samples_weight_total += sample.weight;
      i++;
    }
  }

  /* Round to specific amount of sample to avoid variation in sample count to cause stutter on
   * startup because of shader specialization. */
  if (data_.samples_len == 1) {
    data_.samples_len = 1;
  }
  else if (data_.samples_len <= 4) {
    data_.samples_len = 4;
  }
  else if (data_.samples_len <= 9) {
    data_.samples_len = 9;
  }
  else if (data_.samples_len <= 16) {
    data_.samples_len = 16;
  }
  else {
    BLI_assert_unreachable();
  }
}

void Film::accumulate(View &view, gpu::Texture *combined_final_tx)
{
  if (inst_.is_viewport()) {
    DefaultFramebufferList *dfbl = inst_.draw_ctx->viewport_framebuffer_list_get();
    DefaultTextureList *dtxl = inst_.draw_ctx->viewport_texture_list_get();
    GPU_framebuffer_bind(dfbl->default_fb);
    /* Clear when using render borders. */
    if (data_.extent != int2(GPU_texture_width(dtxl->color), GPU_texture_height(dtxl->color))) {
      GPU_framebuffer_clear_color(dfbl->default_fb, double4(0.0));
    }
    GPU_framebuffer_viewport_set(dfbl->default_fb, UNPACK2(data_.offset), UNPACK2(data_.extent));
  }

  combined_final_tx_ = combined_final_tx;

  display_only_ = false;
  const bool direct = dlss_direct_;
  if (inst_.is_hwrt_engine) {
    rt_submit(view);
  }
  else if (!direct) {
    inst_.manager->submit(accumulate_ps_, view);
    weight_tx_.swap();
    combined_tx_.swap();
  }
  if (raster_) {
    raster_resolve(view);
  }
  if (sequence_ && inst_.sampling.finished()) {
    sequence_resolve(view);
  }

  /* Interactive frames are temporal inputs. A static render is one independent
   * image, even when Film takes many samples to produce it. */
  dlaa_output_valid_ = false;
  const bool temporal = inst_.is_viewport() && use_reprojection_;
  const bool complete = inst_.is_viewport() ? inst_.sampling.finished_viewport() :
                                              inst_.sampling.finished();
  /* Film stores only the current lighting during reprojection. In a progressive
   * viewport fade early to avoid running two neural filters on every redraw. */
  const uint64_t samples = temporal ? 1 : inst_.sampling.sample_index();
  const bool visible_sample = complete || (inst_.is_viewport() && !inst_.is_viewport_image_render);
  const bool stable_oidn = temporal_border_ < 0 || (!temporal && complete);
  oidn_output_valid_ = oidn_enabled() && stable_oidn && visible_sample &&
                       denoise_lighting(view, samples);
  pre_dlaa_tx_ = oidn_output_valid_ ? oidn_combined_tx_ : combined_tx_.current();
  if (use_dlaa_ && (temporal || complete)) {
    inst_.manager->submit(dlaa_prep_ps_, view);

    GPUDLAAParams dlaa_params = {};
    if (active_rt_projection && active_rt_projection->owns(inst_)) {
      dlaa_params.sample_ticket = active_rt_projection->ticket();
      rt_mark(inst_, "RT.ExternalSubmit");
    }
    dlaa_params.color_tx = dlaa_color_tx_;
    dlaa_params.depth_tx = dlaa_depth_tx_;
    dlaa_params.motion_tx = dlaa_mv_tx_;
    dlaa_params.output_tx = dlaa_output_tx_;
    dlaa_params.width = dlss_mode_ ? data_.render_extent.x : data_.extent.x;
    dlaa_params.height = dlss_mode_ ? data_.render_extent.y : data_.extent.y;
    dlaa_params.output_width = data_.extent.x;
    dlaa_params.output_height = data_.extent.y;
    dlaa_params.optix = dlss_mode_ == 12;
    dlaa_params.interactive = temporal;
    dlaa_params.quality = dlss_mode_ && !dlaa_params.optix ? dlss_mode_ - (use_rr_ ? 5 : 8) : 0;
    if (temporal) {
      /* window_translate_m4 shifts the projection by +offset in the original
       * Blender texture coordinates. RR uses the unflipped input textures. */
      const float jitter_scale = (dlss_mode_ ? 1.0f : -1.0f) * data_.scaling_factor;
      dlaa_params.jitter_x = data_.subpixel_offset.x * jitter_scale;
      dlaa_params.jitter_y = data_.subpixel_offset.y * jitter_scale;
    }
    /* Lens distortion remaps positions but the velocity buffer is undistorted.
     * Do not reuse that history until both motion endpoints can be remapped. */
    dlaa_params.reset = !temporal || !dlaa_history_valid_ || !data_.use_history ||
                        inst_.camera.camera_changed() || inst_.camera.overscan_changed() ||
                        inst_.velocity.camera_changed_projection() || inst_.camera.has_brown_conrady();

    if (dlss_mode_) {
      const int now = inst_.scene->r.cfra;
      dlaa_params.reset |= now != rr_frame_ && now != rr_frame_ + 1;
      rr_frame_ = now;
    }
    if (use_rr_) {
      dlaa_params.diffuse = rr_diffuse_;
      dlaa_params.specular = rr_specular_;
      dlaa_params.normal_roughness = rr_normal_;
      dlaa_params.hit = rr_hit;
      /* Blender images are bottom-up. Express the Y flip in projection space.
       * NGX uses row vectors. Use forward clip Z with positive linear depth for RR. */
      const auto &p = inst_.camera.data_get().winmat;
      for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
          dlaa_params.world_to_view[c * 4 + r] = view.viewmat()[c][r];
          dlaa_params.view_to_clip[c * 4 + r] = p[c][r];
        }
        dlaa_params.view_to_clip[c * 4 + 1] = -p[c][1];
        dlaa_params.view_to_clip[c * 4 + 2] = 0.5f * (p[c][3] + p[c][2]);
      }
    }
    rt_mark(inst_, dlaa_params.optix ? "RT.OptixSubmit" : use_rr_ ? "RT.RRSubmit" : "RT.SRSubmit");
    dlaa_output_valid_ = !dlss_failed_mode_ && GPU_dlaa_evaluate(dlaa_handle_, dlaa_params);
    rt_mark(inst_, dlaa_output_valid_ ? "RT.ExternalResolve" : "RT.ExternalFallback");
    rt_mark(inst_, "RT.InferenceReturn");
    if (dlss_mode_) {
      if (!dlaa_output_valid_) {
        dlss_failed_mode_ = dlss_mode_;
        dlss_failed_extent_ = data_.extent;
        inst_.info_append(dlaa_params.optix ? "OptiX 不可用，回退到当前帧" : "DLSS 不可用，回退到当前帧");
      }
      if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
        std::fprintf(stderr, "%s frame=%d temporal=%d reset=%d submitted=%d size=%dx%d input=%dx%d quality=%d direct=%d\n",
                     dlaa_params.optix ? "OPTIX" : use_rr_ ? "DLSS_RR" : "DLSS_SR",
                     rr_frame_, int(temporal), int(dlaa_params.reset), int(dlaa_output_valid_),
                     data_.extent.x, data_.extent.y, dlaa_params.width, dlaa_params.height,
                     dlaa_params.quality, int(direct));
      }
    }
    if (dlaa_output_valid_ || direct) {
      /* On a failed inference, present the current input with valid depth. Never
       * read an uninitialized output or seed history from the fallback image. */
      rr_reuse_ = dlaa_output_valid_ && use_rr_ && temporal && !dlaa_params.reset;
      inst_.manager->submit(dlaa_resolve_ps_, view);
      if (dlaa_output_valid_ && use_rr_ && !dlaa_params.optix && inst_.is_viewport()) {
        rr_history_.swap();
      }
      dlaa_output_valid_ = true;
    }
  }

  dlaa_history_valid_ = temporal && dlaa_output_valid_ && !dlss_failed_mode_;
  display_combined_tx_ = dlaa_output_valid_ ? static_cast<gpu::Texture *>(dlaa_output_tx_) :
                                             pre_dlaa_tx_;

  if (temporal_candidate_) {
    film_temporal_present();
  }
  if (rt_beauty_ && inst_.is_viewport()) {
    playback_end();
  }
  /* Present reads the newly published image. Never present on an offline submit. */
  if (inst_.is_viewport()) {
    if (inst_.is_hwrt_engine) {
      present_combined(view);
    }
    else if (use_compute_) {
      inst_.manager->submit(copy_ps_, view);
    }
  }

  if (temporal_) {
    film_trace(&view);
  }

  /* Use history after first sample. */
  if (data_.use_history == 0) {
    data_.use_history = 1;
  }
}

void Film::display()
{
  if (temporal_) {
    film_trace(nullptr);
  }
  BLI_assert(inst_.is_viewport());

  /* Acquire dummy render buffers for correct binding. They will not be used. */
  inst_.render_buffers.acquire(int2(1));

  DefaultFramebufferList *dfbl = inst_.draw_ctx->viewport_framebuffer_list_get();
  GPU_framebuffer_bind(dfbl->default_fb);
  GPU_framebuffer_viewport_set(dfbl->default_fb, UNPACK2(data_.offset), UNPACK2(data_.extent));

  combined_final_tx_ = inst_.render_buffers.combined_tx;

  draw::View &drw_view = draw::View::default_get();

  display_combined_tx_ = dlaa_output_valid_ ? dlaa_output_tx_ :
                         oidn_output_valid_ ? oidn_combined_tx_ : combined_tx_.current();
  display_only_ = true;
  if (inst_.is_hwrt_engine) {
    present_combined(drw_view);
  }
  else {
    DRW_manager_get()->submit(use_compute_ ? copy_ps_ : accumulate_ps_, drw_view);
  }

  inst_.render_buffers.release();

  /* IMPORTANT: Do not swap! No accumulation has happened. */
}

void Film::cryptomatte_sort()
{
  DRW_manager_get()->submit(cryptomatte_post_ps_);
}

float *Film::read_pass(eViewLayerEEVEEPassType pass_type, int layer_offset)
{
  if (staged_ && raster_written_ && raster_ && pass_type == EEVEE_RENDER_PASS_COMBINED &&
      layer_offset == 0)
  {
    auto &s = *raster_;
    const size_t values = size_t(s.size.x) * s.size.y * 4;
    auto *rgba = static_cast<float *>(MEM_new_uninitialized(values * sizeof(float), __func__));
    GPU_storagebuf_read(s.output, rgba);
    staged_ = false;
    return rgba;
  }
  gpu::Texture *pass_tx = this->get_pass_texture(pass_type, layer_offset);

  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);

  float *result = static_cast<float *>(GPU_texture_read(pass_tx, GPU_DATA_FLOAT, 0));

  if (pass_is_float3(pass_type)) {
    /* Convert result in place as we cannot do this conversion on GPU. */
    for (const int px : IndexRange(GPU_texture_width(pass_tx) * GPU_texture_height(pass_tx))) {
      float3 tmp = *(reinterpret_cast<float3 *>(result + px * 4));
      *(reinterpret_cast<float3 *>(result) + px) = tmp;
    }
  }

  return result;
}

gpu::Texture *Film::get_pass_texture(eViewLayerEEVEEPassType pass_type, int layer_offset)
{
  if (raster_written_ && raster_ && pass_type == EEVEE_RENDER_PASS_COMBINED && layer_offset == 0) {
    return raster_->history[1 - raster_->bank];
  }
  if (sequence_output_ && pass_type == EEVEE_RENDER_PASS_COMBINED && layer_offset == 0) {
    return sequence_output_;
  }
  ePassStorageType storage_type = pass_storage_type(pass_type);
  const bool is_value = storage_type == PASS_STORAGE_VALUE;
  const bool is_cryptomatte = storage_type == PASS_STORAGE_CRYPTOMATTE;

  Texture &accum_tx = (pass_type == EEVEE_RENDER_PASS_COMBINED) ?
                          (dlaa_output_valid_ ? dlaa_output_tx_ :
                           oidn_output_valid_ ? oidn_combined_tx_ : combined_tx_.current()) :
                      (pass_type == EEVEE_RENDER_PASS_DEPTH) ?
                          depth_tx_ :
                      (pass_type == EEVEE_RENDER_PASS_DENOISING_DEPTH) ?
                          denoising_depth_tx_ :
                          (is_cryptomatte ? cryptomatte_tx_ :
                                            (is_value ? value_accum_tx_ : color_accum_tx_));

  int index = pass_id_get(pass_type);
  if (index == -1) {
    return nullptr;
  }

  accum_tx.ensure_layer_views();
  return accum_tx.layer_view(index + layer_offset);
}

/* Gets the appropriate shader to write the given pass type. This is because passes of different
 * types are stored in different textures types and formats. */
static eShaderType get_write_pass_shader_type(eViewLayerEEVEEPassType pass_type)
{
  switch (pass_type) {
    case EEVEE_RENDER_PASS_COMBINED:
      return FILM_PASS_CONVERT_COMBINED;
    case EEVEE_RENDER_PASS_DEPTH:
      return FILM_PASS_CONVERT_DEPTH;
    default:
      break;
  }

  switch (Film::pass_storage_type(pass_type)) {
    case PASS_STORAGE_VALUE:
    case PASS_STORAGE_DENOISING_DEPTH:
      return FILM_PASS_CONVERT_VALUE;
    case PASS_STORAGE_COLOR:
      return FILM_PASS_CONVERT_COLOR;
    case PASS_STORAGE_CRYPTOMATTE:
      return FILM_PASS_CONVERT_CRYPTOMATTE;
  }

  return FILM_PASS_CONVERT_VALUE;
}

/* Gets the appropriate shader to write the given AOV pass. */
static eShaderType get_aov_write_pass_shader_type(const ViewLayerAOV *aov)
{
  switch (aov->type) {
    case AOV_TYPE_VALUE:
      return FILM_PASS_CONVERT_VALUE;
    case AOV_TYPE_COLOR:
      return FILM_PASS_CONVERT_COLOR;
  }

  return FILM_PASS_CONVERT_VALUE;
}

void Film::write_viewport_compositor_passes()
{
  this->cryptomatte_sort();

  /* Write standard passes. */
  for (const int i : IndexRange(EEVEE_RENDER_PASS_MAX_BIT + 1)) {
    const eViewLayerEEVEEPassType pass_type = eViewLayerEEVEEPassType(
        viewport_compositor_enabled_passes_ & (1 << i));
    if (pass_type == 0) {
      continue;
    }

    Vector<std::string> pass_names = Film::pass_to_render_pass_names(pass_type, inst_.view_layer);
    for (const int64_t pass_offset : IndexRange(pass_names.size())) {
      gpu::Texture *pass_texture = this->get_pass_texture(pass_type, pass_offset);
      if (!pass_texture) {
        continue;
      }

      /* Allocate passes that spans the entire display extent, even when border rendering, then
       * copy the border region while zeroing the rest. That's because the compositor doesn't have
       * a distinction between display and data windows at the moment, so it expects passes to have
       * the extent of the viewport. Furthermore, we still do not support passes from Cycles and
       * external engines, so the viewport size assumption holds at the compositor side to support
       * all cases for now. */
      const char *pass_name = pass_names[pass_offset].c_str();
      draw::TextureFromPool &output_pass_texture = DRW_viewport_pass_texture_get(pass_name);
      output_pass_texture.acquire_2d(this->display_extent, GPU_texture_format(pass_texture));

      PassSimple write_pass_ps = {"Film.WriteViewportCompositorPass"};
      const eShaderType write_shader_type = get_write_pass_shader_type(pass_type);
      write_pass_ps.shader_set(inst_.shaders.static_shader_get(write_shader_type));
      write_pass_ps.push_constant("offset", data_.offset);
      write_pass_ps.bind_texture("input_tx", pass_texture);
      write_pass_ps.bind_image("output_img", output_pass_texture);
      write_pass_ps.barrier(GPU_BARRIER_TEXTURE_FETCH);
      write_pass_ps.dispatch(math::divide_ceil(this->display_extent, int2(FILM_GROUP_SIZE)));
      inst_.manager->submit(write_pass_ps);
    }
  }

  /* Write AOV passes. */
  for (ViewLayerAOV &aov : inst_.view_layer->aovs) {
    if ((aov.flag & AOV_CONFLICT) != 0) {
      continue;
    }
    gpu::Texture *pass_texture = this->get_aov_texture(&aov);
    if (!pass_texture) {
      continue;
    }

    /* See above comment regarding the allocation extent. */
    draw::TextureFromPool &output_pass_texture = DRW_viewport_pass_texture_get(aov.name);
    output_pass_texture.acquire_2d(this->display_extent, GPU_texture_format(pass_texture));

    PassSimple write_pass_ps = {"Film.WriteViewportCompositorPass"};
    const eShaderType write_shader_type = get_aov_write_pass_shader_type(&aov);
    write_pass_ps.shader_set(inst_.shaders.static_shader_get(write_shader_type));
    write_pass_ps.push_constant("offset", data_.offset);
    write_pass_ps.bind_texture("input_tx", pass_texture);
    write_pass_ps.bind_image("output_img", output_pass_texture);
    write_pass_ps.barrier(GPU_BARRIER_TEXTURE_FETCH);
    write_pass_ps.dispatch(math::divide_ceil(this->display_extent, int2(FILM_GROUP_SIZE)));
    inst_.manager->submit(write_pass_ps);
  }
}

/** \} */

}  // namespace blender::eevee
