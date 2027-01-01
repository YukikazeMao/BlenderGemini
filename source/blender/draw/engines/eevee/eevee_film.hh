/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * The film class handles accumulation of samples with any distorted camera_type
 * using a pixel filter. Inputs needs to be jittered so that the filter converges to the right
 * result.
 *
 * In viewport, we switch between 2 accumulation mode depending on the scene state.
 * - For static scene, we use a classic weighted accumulation.
 * - For dynamic scene (if an update is detected), we use a more temporally stable accumulation
 *   following the Temporal Anti-Aliasing method (a.k.a. Temporal Super-Sampling). This does
 *   history reprojection and rectification to avoid most of the flickering.
 *
 * The Film module uses the following terms to refer to different spaces/extents:
 *
 * - Display: The full output extent (matches the full viewport or the final image resolution).
 *
 * - Film: The same extent as display, or a subset of it when a Render Region is used.
 *
 * - Render: The extent used internally by the engine for rendering the main views.
 *   Equals to the full display extent + overscan (even when a Render Region is used)
 *   and its resolution can be scaled.
 */

#pragma once

#include <memory>
#include <string>

#include "BLI_math_vector.hh"
#include "BLI_set.hh"

#include "DNA_scene_types.h"
#include "DRW_render.hh"

#include "draw_pass.hh"

#include "eevee_film_shared.hh"
#include "eevee_renderbuffers_shared.hh"

#include <sstream>

namespace blender::eevee {

using namespace draw;

struct RayTraceBuffer;
/* Scoped to one animation and GPU context. No scene or instance pointers. */
struct RasterFilmCache {
  Texture history[2], guide[2];
  Texture combined[2], weights[2], depth, stats;
  Texture radiance;
  Texture sphere_atlas;
  Texture surface_color, surface_depth, surface_velocity;
  StorageArrayBuffer<float4, 16, true> output{"Raster readback"};

  uint32_t probe_key = 0;
  int probe_frame = 0;
  float4x4 light_vp = float4x4::identity();
  float2 light_jitter = float2(0);
  float4x4 vp = float4x4::identity(), window = float4x4::identity();
  float4 view_z = float4(0);
  float3 origin = float3(0);
  int2 size = int2(0);
  int frame = 0, bank = 0, samples = 0, border = 0;
  uint32_t scene = 0, camera = 0, layer = 0, lighting = 0;
  float exposure = 0;
  bool valid = false;
};

struct FilmSequence;
class Instance;

/* -------------------------------------------------------------------- */
/** \name Film
 * \{ */

class Film {
 public:
  /** Stores indirection table of AOVs based on their name hash and their type. */
  StorageBuffer<AOVsInfoData> aovs_info;
  /** For debugging purpose but could be a user option in the future. */
  static constexpr bool use_box_filter = false;

  struct DepthState {
    /** Set to 0 if reverse Z is supported, 1 otherwise. */
    float clear_value = 1.0f;
    /**
     * Set to DRW_STATE_DEPTH_GREATER_EQUAL if reverse Z is supported, DRW_STATE_DEPTH_LESS_EQUAL
     * otherwise.
     */
    DRWState test_state = DRW_STATE_DEPTH_LESS_EQUAL;
  } depth;

 private:
  Instance &inst_;

  /* EEVEE_RT owns the color integrator, history and presentation. Blender
   * pass layouts and final RenderEngine read-back remain shared. */
  struct Integrator;
  std::shared_ptr<Integrator> integrator_;
  void integrator_sync();
  float2 rt_pixel_phase() const;
  void rt_sample_table();
  void rt_passes_sync();
  void rt_submit(View &view);
  PassSimple rt_passes_ps_ = {"EEVEE_RT.Film.OutputPasses"};
  bool integrate_sample(View &view, bool temporal);
  bool present_combined(View &view);
  bool rt_beauty_ = false;
  bool rt_present_ = false;
  bool needs_auxiliary_ = true;
  int writer_ = 0;
  struct TemporalState;
  std::shared_ptr<TemporalState> temporal_;
  void film_trace(const View *view);
  void film_temporal_init();
  void film_temporal_sync();
  bool film_temporal_resolve(View &view);
  void film_temporal_present();
  bool temporal_candidate_ = false;
  float temporal_mix_ = 0.0f;
  gpu::Texture *handoff_tx_ = nullptr;
  int temporal_border_ = -1;
  int film_percent_ = 100;
  int film_scale_reason_ = 0;
  uint64_t film_weights_ = 0;
  bool film_lens_motion_ = false;
  int temporal_exclusion_ = 0;
  bool temporal_route_ = false;
  bool offline_inspect_ = false;
  uint offline_reject_ = 0;
  int lighting_group_ = 1;
  RasterFilmCache *raster_ = nullptr;
  int raster_mode_ = 0, raster_budget_ = 0;
  bool raster_ready_ = false, raster_reuse_ = false, raster_written_ = false;
  bool raster_seeded_ = false;
  friend class SphereProbeModule;
  uint32_t probe_key_ = 0;
  bool probe_cached_ = false;
  bool probe_animated_ = false;
  int surface_group_ = 1;
  int surface_builds_ = 0, ray_builds_ = 0;
  bool grouped_rays_ = false;
  bool staged_ = false;
  bool raster_continuous() const;
  float raster_change_ = -1.0f;
  void raster_init();
  void raster_resolve(View &view);
  void raster_swap();

  FilmSequence *sequence_ = nullptr;
  gpu::Texture *sequence_output_ = nullptr;
  gpu::Texture *sequence_guide_ = nullptr;
  void sequence_sync();
  void sequence_object(const Object &ob, bool duplicated);
  void sequence_prepare();
  void sequence_capture(View &view, RayTraceBuffer &buffer, uint64_t before, gpu::Texture *combined);
  void sequence_resolve(View &view);
  uint offline_meshes_ = 0;
  int film_exclusion() const;
  void init_temporal_scale();
  int accumulate_combined_ = -1;

  /** Incoming combined buffer with post FX applied (motion blur + depth of field). */
  gpu::Texture *combined_final_tx_ = nullptr;

  /** Are we using the compute shader/pipeline. */
  bool use_compute_ = false;

  /** Copy of v3d->shading properties used to detect viewport settings update. */
  eViewLayerEEVEEPassType ui_render_pass_ = eViewLayerEEVEEPassType(0);
  std::string ui_aov_name_;

  /**
   * Main accumulation textures containing every render-pass except depth, cryptomatte and
   * combined.
   */
  Texture color_accum_tx_;
  Texture value_accum_tx_;
  /** Depth accumulation texture. Separated because using a different format. */
  Texture depth_tx_;
  /** Cryptomatte texture. Separated because it requires full floats. */
  Texture cryptomatte_tx_;
  /** Combined "Color" buffer. Double buffered to allow re-projection. */
  SwapChain<Texture, 2> combined_tx_;
  /** Weight buffers. Double buffered to allow updating it during accumulation. */
  SwapChain<Texture, 2> weight_tx_;
  /** Denoising depth accumulation texture. Separated because using a different format. */
  Texture denoising_depth_tx_;

  /* OIDN outputs are presentation-only. Never write them back to Film history. */
  struct OIDNState;
  std::shared_ptr<OIDNState> oidn_;
  Texture oidn_filtered_tx_;
  Texture oidn_combined_tx_;
  bool oidn_output_valid_ = false;
  gpu::Texture *pre_dlaa_tx_ = nullptr;
  bool denoise_lighting(View &view, uint64_t samples);

  /** NVIDIA DLAA native-resolution temporal anti-aliasing textures and session handle. */
  Texture dlaa_color_tx_;
  Texture dlaa_depth_tx_;
  Texture dlaa_mv_tx_;
  Texture dlaa_output_tx_;
  Texture rr_normal_, rr_diffuse_, rr_specular_;
  bool use_rr_ = false;
  int rr_frame_ = -1;
  int dlss_mode_ = 0;
  int dlss_failed_mode_ = 0;
  int2 dlss_failed_extent_ = int2(0);
  bool rr_reuse_ = false;
  bool dlss_direct_ = false;
  SwapChain<Texture, 2> rr_history_;
  void *dlaa_handle_ = nullptr;
  bool use_dlaa_ = false;
  bool dlaa_history_valid_ = false;
  bool dlaa_output_valid_ = false;
  gpu::Texture *display_combined_tx_ = nullptr;

  PassSimple accumulate_ps_ = {"Film.Accumulate"};
  PassSimple dlaa_prep_ps_ = {"Film.DLAA.Prep"};
  PassSimple dlaa_resolve_ps_ = {"Film.DLAA.Resolve"};
  PassSimple copy_ps_ = {"Film.Copy"};
  PassSimple cryptomatte_post_ps_ = {"Film.Cryptomatte.Post"};

  FilmData &data_;
  bool32_t display_only_;
  int2 display_extent = int2(-1);

  eViewLayerEEVEEPassType enabled_passes_ = eViewLayerEEVEEPassType(0);
  /* Store the pass types needed by the viewport compositor separately, because some passes might
   * be enabled but not used by the viewport compositor, so they needn't be written. */
  eViewLayerEEVEEPassType viewport_compositor_enabled_passes_ = eViewLayerEEVEEPassType(0);
  PassCategory enabled_categories_ = PassCategory(0);
  bool use_reprojection_ = false;
  bool is_valid_render_extent_ = true;
  /** Cached value for `render_extent_get`, to avoid computing on every call. */
  int2 render_extent_shading_view_ = int2(-1);

 public:
  Film(Instance &inst, FilmData &data) : inst_(inst), data_(data) {};
  ~Film();

  static void free_oidn_cache();
  bool ray_reconstruction() const { return use_rr_; }
  bool dlss_enabled() const { return dlss_mode_ != 0 && use_dlaa_; }
  bool rr_direct() const { return dlss_direct_ && use_rr_; }
  Texture rr_hit;

  bool oidn_enabled() const
  {
    return data_.oidn_id >= 0;
  }

  void init(const int2 &full_extent, const rcti *output_rect);

  void sync();
  void end_sync();

  static int raster_mode();
  void raster_attach(RasterFilmCache *cache) { raster_ = cache; }
  void raster_finish(bool complete);
  bool raster_fast() const { return raster_ && raster_mode_ >= 2 && raster_mode_ <= 5; }
  bool raster_probes() const;
  void raster_schedule();
  int raster_group() const { return surface_group_; }
  bool raster_repeat() const;
  bool raster_hold() const;
  bool raster_group_rays() const { return grouped_rays_; }
  void raster_surface(bool restore);
  void raster_trace_count() { ray_builds_++; }
  bool raster_active() const { return raster_ != nullptr; }
  void raster_clock(const char *stage);
  void raster_visible_object(ObjectRef &ob);
  void raster_sync_begin() { probe_key_ = 0; }
  void raster_seed(View &view, RayTraceBuffer &buffer, int2 extent);
  void raster_retain(RayTraceBuffer &buffer);
  uint64_t raster_phase() const;

  void sequence_attach(FilmSequence *cache, const char *viewname);
  void sequence_finish(bool completed);
  bool sequence_requested() const
  {
    return sequence_ != nullptr;
  }
  void offline_begin();
  void offline_object(const Object &ob, bool duplicated);
  void offline_prepare();
  bool offline_inspecting() const
  {
    return offline_inspect_ || sequence_requested();
  }
  int lighting_group() const
  {
    return lighting_group_;
  }

  bool temporal_geometry_requested() const;
  void playback_begin();
  void playback_end();
  float extra_gi_samples() const;
  int reflected_gi_samples() const;
  bool quality_output() const;
  void temporal_capture(View &view,
                        RayTraceBuffer &buffer,
                        uint64_t before,
                        gpu::Texture *combined);

  void invalidate_history()
  {
    data_.use_history = false;
    oidn_output_valid_ = false;
    dlaa_history_valid_ = false;
    dlaa_output_valid_ = false;
  }

  const FilmData &get_data()
  {
    return data_;
  }

  /** Accumulate the newly rendered sample contained in #RenderBuffers and blit to display. */
  void accumulate(View &view, gpu::Texture *combined_final_tx);

  /** Sort and normalize cryptomatte samples. */
  void cryptomatte_sort();

  /** Blit to display. No rendered sample needed. */
  void display();

  float *read_pass(eViewLayerEEVEEPassType pass_type, int layer_offset);
  float *read_aov(ViewLayerAOV *aov);

  gpu::Texture *get_pass_texture(eViewLayerEEVEEPassType pass_type, int layer_offset);
  gpu::Texture *get_aov_texture(ViewLayerAOV *aov);

  void write_viewport_compositor_passes();

  /**
   * Returns the extent rendered by one shading view, including overscan: a square cubemap face
   * for panoramic cameras and the rectangular render extent for all other cameras.
   */
  int2 render_extent_get() const
  {
    return render_extent_shading_view_;
  }
  /**
   * Returns the film's resolution.
   * Includes overscan pixels.
   */
  int2 render_extent_original_get() const
  {
    return data_.render_extent;
  }
  bool is_valid_render_extent() const
  {
    return is_valid_render_extent_;
  }

  /** Size and offset of the film (taking into account render region). */
  int2 film_extent_get() const
  {
    return data_.extent;
  }
  int2 film_offset_get() const
  {
    return data_.offset;
  }

  /** Size of the whole viewport or the render, disregarding the render region. */
  int2 display_extent_get() const
  {
    return display_extent;
  }

  /** Number of padding pixels around the render target. Included inside `render_extent_get`. */
  int render_overscan_get() const
  {
    return data_.overscan;
  }

  /** Returns number of overscan pixels for the given parameters. */
  static int overscan_pixels_get(float overscan, int2 extent)
  {
    return math::ceil(max_ff(0.0f, overscan) * math::reduce_max(extent));
  }

  int film_percent() const
  {
    return film_percent_;
  }

  uint64_t film_extra_weights() const
  {
    return film_weights_;
  }

  float2 film_scale() const
  {
    if (film_percent_ == 100) {
      return float2(1.0f / float(data_.scaling_factor));
    }
    return float2(data_.render_extent - 2 * data_.overscan) / float2(data_.extent);
  }

  int scaling_factor_get() const
  {
    return data_.scaling_factor;
  }

  float2 pixel_jitter_get() const;

  float background_opacity_get() const
  {
    return data_.background_opacity;
  }

  eViewLayerEEVEEPassType enabled_passes_get() const;
  int cryptomatte_layer_len_get() const;

  /** WARNING: Film and RenderBuffers use different storage types for AO and Shadow. */
  static ePassStorageType pass_storage_type(eViewLayerEEVEEPassType pass_type)
  {
    switch (pass_type) {
      case EEVEE_RENDER_PASS_DEPTH:
      case EEVEE_RENDER_PASS_MIST:
      case EEVEE_RENDER_PASS_DENOISING_ROUGHNESS:
        return PASS_STORAGE_VALUE;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT:
      case EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET:
      case EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL:
        return PASS_STORAGE_CRYPTOMATTE;
      case EEVEE_RENDER_PASS_DENOISING_DEPTH:
        return PASS_STORAGE_DENOISING_DEPTH;
      default:
        return PASS_STORAGE_COLOR;
    }
  }

  static bool pass_is_float3(eViewLayerEEVEEPassType pass_type)
  {
    return pass_storage_type(pass_type) == PASS_STORAGE_COLOR &&
           !ELEM(pass_type,
                 EEVEE_RENDER_PASS_COMBINED,
                 EEVEE_RENDER_PASS_VECTOR,
                 EEVEE_RENDER_PASS_TRANSPARENT);
  }

  /* Returns layer offset in the accumulation texture. -1 if the pass is not enabled. */
  int pass_id_get(eViewLayerEEVEEPassType pass_type) const
  {
    switch (pass_type) {
      case EEVEE_RENDER_PASS_COMBINED:
        return data_.combined_id;
      case EEVEE_RENDER_PASS_DEPTH:
        return data_.depth_id;
      case EEVEE_RENDER_PASS_MIST:
        return data_.mist_id;
      case EEVEE_RENDER_PASS_NORMAL:
        return data_.normal_id;
      case EEVEE_RENDER_PASS_POSITION:
        return data_.position_id;
      case EEVEE_RENDER_PASS_VECTOR:
        return data_.vector_id;
      case EEVEE_RENDER_PASS_DIFFUSE_LIGHT:
        return data_.diffuse_light_id;
      case EEVEE_RENDER_PASS_DIFFUSE_COLOR:
        return data_.diffuse_color_id;
      case EEVEE_RENDER_PASS_SPECULAR_LIGHT:
        return data_.specular_light_id;
      case EEVEE_RENDER_PASS_SPECULAR_COLOR:
        return data_.specular_color_id;
      case EEVEE_RENDER_PASS_VOLUME_LIGHT:
        return data_.volume_light_id;
      case EEVEE_RENDER_PASS_EMIT:
        return data_.emission_id;
      case EEVEE_RENDER_PASS_ENVIRONMENT:
        return data_.environment_id;
      case EEVEE_RENDER_PASS_SHADOW:
        return data_.shadow_id;
      case EEVEE_RENDER_PASS_AO:
        return data_.ambient_occlusion_id;
      case EEVEE_RENDER_PASS_TRANSPARENT:
        return data_.transparent_id;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT:
        return data_.cryptomatte_object_id;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET:
        return data_.cryptomatte_asset_id;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL:
        return data_.cryptomatte_material_id;
      case EEVEE_RENDER_PASS_DENOISING_DEPTH:
        return data_.denoising_depth_id;
      case EEVEE_RENDER_PASS_DENOISING_NORMAL:
        return data_.denoising_normal_id;
      case EEVEE_RENDER_PASS_DENOISING_ROUGHNESS:
        return data_.denoising_roughness_id;
      case EEVEE_RENDER_PASS_DENOISING_DIFFUSE_ALBEDO:
        return data_.denoising_diffuse_albedo_id;
      case EEVEE_RENDER_PASS_DENOISING_SPECULAR_ALBEDO:
        return data_.denoising_specular_albedo_id;
      default:
        return -1;
    }
  }

  static const Vector<std::string> pass_to_render_pass_names(eViewLayerEEVEEPassType pass_type,
                                                             const ViewLayer *view_layer)
  {
    Vector<std::string> result;

    auto build_cryptomatte_passes = [&](const char *pass_name) {
      const int num_cryptomatte_passes = (view_layer->cryptomatte_levels + 1) / 2;
      for (int pass = 0; pass < num_cryptomatte_passes; pass++) {
        std::stringstream ss;
        ss.fill('0');
        ss << pass_name;
        ss.width(2);
        ss << pass;
        result.append(ss.str());
      }
    };

    switch (pass_type) {
      case EEVEE_RENDER_PASS_COMBINED:
        result.append(RE_PASSNAME_COMBINED);
        break;
      case EEVEE_RENDER_PASS_DEPTH:
        result.append(RE_PASSNAME_DEPTH);
        break;
      case EEVEE_RENDER_PASS_MIST:
        result.append(RE_PASSNAME_MIST);
        break;
      case EEVEE_RENDER_PASS_NORMAL:
        result.append(RE_PASSNAME_NORMAL);
        break;
      case EEVEE_RENDER_PASS_POSITION:
        result.append(RE_PASSNAME_POSITION);
        break;
      case EEVEE_RENDER_PASS_VECTOR:
        result.append(RE_PASSNAME_VECTOR);
        break;
      case EEVEE_RENDER_PASS_DIFFUSE_LIGHT:
        result.append(RE_PASSNAME_DIFFUSE_DIRECT);
        break;
      case EEVEE_RENDER_PASS_DIFFUSE_COLOR:
        result.append(RE_PASSNAME_DIFFUSE_COLOR);
        break;
      case EEVEE_RENDER_PASS_SPECULAR_LIGHT:
        result.append(RE_PASSNAME_GLOSSY_DIRECT);
        break;
      case EEVEE_RENDER_PASS_SPECULAR_COLOR:
        result.append(RE_PASSNAME_GLOSSY_COLOR);
        break;
      case EEVEE_RENDER_PASS_VOLUME_LIGHT:
        result.append(RE_PASSNAME_VOLUME_LIGHT);
        break;
      case EEVEE_RENDER_PASS_EMIT:
        result.append(RE_PASSNAME_EMIT);
        break;
      case EEVEE_RENDER_PASS_ENVIRONMENT:
        result.append(RE_PASSNAME_ENVIRONMENT);
        break;
      case EEVEE_RENDER_PASS_SHADOW:
        result.append(RE_PASSNAME_SHADOW);
        break;
      case EEVEE_RENDER_PASS_AO:
        result.append(RE_PASSNAME_AO);
        break;
      case EEVEE_RENDER_PASS_TRANSPARENT:
        result.append(RE_PASSNAME_TRANSPARENT);
        break;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_OBJECT:
        build_cryptomatte_passes(RE_PASSNAME_CRYPTOMATTE_OBJECT);
        break;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_ASSET:
        build_cryptomatte_passes(RE_PASSNAME_CRYPTOMATTE_ASSET);
        break;
      case EEVEE_RENDER_PASS_CRYPTOMATTE_MATERIAL:
        build_cryptomatte_passes(RE_PASSNAME_CRYPTOMATTE_MATERIAL);
        break;
      case EEVEE_RENDER_PASS_DENOISING_DEPTH:
        result.append(RE_PASSNAME_DENOISING_DEPTH);
        break;
      case EEVEE_RENDER_PASS_DENOISING_NORMAL:
        result.append(RE_PASSNAME_DENOISING_NORMAL);
        break;
      case EEVEE_RENDER_PASS_DENOISING_ROUGHNESS:
        result.append(RE_PASSNAME_DENOISING_ROUGHNESS);
        break;
      case EEVEE_RENDER_PASS_DENOISING_DIFFUSE_ALBEDO:
        result.append(RE_PASSNAME_DENOISING_DIFFUSE_ALBEDO);
        break;
      case EEVEE_RENDER_PASS_DENOISING_SPECULAR_ALBEDO:
        result.append(RE_PASSNAME_DENOISING_SPECULAR_ALBEDO);
        break;
      default:
        BLI_assert(0);
        break;
    }
    return result;
  }

  /**
   * Precompute sample weights if they are uniform across the whole film extent.
   */
  void update_sample_table();

 private:
  void init_aovs(const Set<std::string> &passes_used_by_viewport_compositor);
  void sync_mist();

  void init_pass(PassSimple &pass, gpu::Shader *sh);
};

/** \} */

}  // namespace blender::eevee
