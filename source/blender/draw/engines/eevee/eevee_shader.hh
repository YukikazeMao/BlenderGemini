/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shader module that manage shader libraries, deferred compilation,
 * and static shader usage.
 */

#pragma once

#include <array>

#include "BLI_enum_flags.hh"
#include "BLI_map.hh"
#include "BLI_mutex.hh"

#include "DRW_render.hh"
#include "GPU_material.hh"
#include "GPU_shader.hh"

#include "eevee_material_shared.hh"

namespace blender::eevee {

using StaticShader = gpu::StaticShader;

/* Keep alphabetical order and clean prefix. */
enum eShaderType {
  AMBIENT_OCCLUSION_PASS = 0,

  FILM_RASTER_SEED,
  FILM_RASTER_RESOLVE,
  FILM_COPY,
  FILM_COMP,
  FILM_COMP_PANORAMIC,
  FILM_CRYPTOMATTE_POST,
  FILM_OIDN_COMBINE,
  FILM_DLAA_PREP,
  FILM_DLAA_RESOLVE,
  FILM_FRAG,
  FILM_PASS_CONVERT_COMBINED,
  FILM_PASS_CONVERT_DEPTH,
  FILM_PASS_CONVERT_VALUE,
  FILM_PASS_CONVERT_COLOR,
  FILM_PASS_CONVERT_CRYPTOMATTE,

  DEFERRED_AOV_CLEAR,
  DEFERRED_CAPTURE_EVAL,
  DEFERRED_COMBINE,
  HWRT_DEFERRED_COMBINE,
  HWRT_GI_COMBINE,
  HWRT_GI_TRACE,
  HWRT_GI_RESOLVE,
  HWRT_GI_WAVELET,
  HWRT_FILM_COVERAGE,
  HWRT_FILM_RESOLVE,
  HWRT_FILM_INTEGRATE,
  HWRT_FILM_PRESENT,
  HWRT_FILM_PANORAMA,
  HWRT_FILM_PASSES,
  HWRT_FILM_PASSES_PANORAMA,
  HWRT_FILM_REFLECT,
  HWRT_NRD_RESOLVE,
  HWRT_FILM_SEQUENCE,
  HWRT_U_GEOM,
  HWRT_U_TEMPORAL,
  HWRT_U_BLUR,
  HWRT_U_RELAX,
  HWRT_U_TRACE,
  HWRT_U_PENUMBRA,
  HWRT_U_DIRECT,
  HWRT_DI_INITIAL,
  HWRT_DI_SPATIAL,
  HWRT_SKY_BUILD,
  HWRT_RECEIVERS,
  HWRT_GRID_CLASSIFY,
  HWRT_GRID_INVALIDATE,
  HWRT_GRID_MERGE,
  HWRT_GRID_QUERY,
  DEFERRED_LIGHT_SINGLE,
  DEFERRED_LIGHT_DOUBLE,
  DEFERRED_LIGHT_TRIPLE,
  HWRT_LIGHT_SINGLE,
  HWRT_LIGHT_DOUBLE,
  HWRT_LIGHT_TRIPLE,
  DEFERRED_SHADOW_FILTER,
  DEFERRED_PLANAR_EVAL,
  DEFERRED_THICKNESS_AMEND,
  HWRT_THICKNESS_AMEND,
  DEFERRED_TILE_CLASSIFY,
  DEFERRED_TILE_CLASSIFY_FALLBACK,

  DEBUG_GBUFFER,
  DEBUG_SURFELS,
  DEBUG_IRRADIANCE_GRID,

  DISPLAY_PROBE_VOLUME,
  DISPLAY_PROBE_SPHERE,
  DISPLAY_PROBE_PLANAR,

  DOF_BOKEH_LUT,
  DOF_DOWNSAMPLE,
  DOF_FILTER,
  DOF_GATHER_BACKGROUND_LUT,
  DOF_GATHER_BACKGROUND,
  DOF_GATHER_FOREGROUND_LUT,
  DOF_GATHER_FOREGROUND,
  DOF_GATHER_HOLE_FILL,
  DOF_REDUCE,
  DOF_RESOLVE_LUT,
  DOF_RESOLVE,
  DOF_SCATTER,
  DOF_SETUP,
  DOF_STABILIZE,
  DOF_TILES_DILATE_MINABS,
  DOF_TILES_DILATE_MINMAX,
  DOF_TILES_FLATTEN,
  DOF_DEPTH_FROM_LINEAR,

  HIZ_UPDATE,
  HIZ_UPDATE_LAYER,
  HIZ_DEBUG,

  FAST_GI_DENOISE,
  FAST_GI_RESOLVE,
  FAST_GI_SCAN,
  FAST_GI_SETUP,

  LIGHT_COOKIE_PACK,
  HWRT_ALPHA_PACK,
  LIGHT_CULLING_DEBUG,
  LIGHT_CULLING_SELECT,
  LIGHT_CULLING_SORT,
  LIGHT_CULLING_TILE,
  LIGHT_CULLING_ZBIN,
  LIGHT_SHAPE_DISPLAY,
  LIGHT_SHADOW_SETUP,

  LIGHTPROBE_IRRADIANCE_BOUNDS,
  LIGHTPROBE_IRRADIANCE_OFFSET,
  LIGHTPROBE_IRRADIANCE_RAY,
  LIGHTPROBE_IRRADIANCE_LOAD,
  LIGHTPROBE_IRRADIANCE_WORLD,

  LOOKDEV_COPY_WORLD,
  LOOKDEV_DISPLAY,

  MOTION_BLUR_GATHER,
  MOTION_BLUR_TILE_DILATE,
  MOTION_BLUR_TILE_FLATTEN_RGBA,
  MOTION_BLUR_TILE_FLATTEN_RG,

  HWRT_REFLECTION_RESOLVE,
  RAY_DENOISE_BILATERAL,
  RAY_DENOISE_SPATIAL,
  RAY_DENOISE_TEMPORAL,
  RAY_GENERATE,
  RAY_TILE_CLASSIFY,
  RAY_TILE_COMPACT,
  RAY_TRACE_FALLBACK,
  RAY_TRACE_PLANAR,
  RAY_TRACE_SCREEN,
  HWRT_RAY_ROUTE,
  RAY_HWRT_COMPACT,
  RAY_HWRT_TRACE,
  HWRT_REFLECTION,
  HWRT_OBSERVE,
  HWRT_REFLECTION_CACHED,
  HWRT_REFLECTION_GRID,
  HWRT_MIRROR_MERGE,
  HWRT_CACHE_RESOLVE,

  RENDERPASS_CLEAR,

  SPHERE_PROBE_CONVOLVE,
  SPHERE_PROBE_IRRADIANCE,
  SPHERE_PROBE_REMAP,
  SPHERE_PROBE_SELECT,
  SPHERE_PROBE_SUNLIGHT,

  SHADOW_CLIPMAP_CLEAR,
  SHADOW_DEBUG,
  SHADOW_PAGE_ALLOCATE,
  SHADOW_PAGE_CLEAR,
  SHADOW_PAGE_DEFRAG,
  SHADOW_PAGE_FREE,
  SHADOW_PAGE_MASK,
  SHADOW_TILEMAP_AMEND,
  SHADOW_TILEMAP_BOUNDS,
  SHADOW_TILEMAP_FINALIZE,
  SHADOW_TILEMAP_RENDERMAP,
  SHADOW_TILEMAP_INIT,
  SHADOW_TILEMAP_TAG_UPDATE,
  SHADOW_TILEMAP_TAG_UPDATE_PROPAGATE,
  SHADOW_TILEMAP_TAG_USAGE_OPAQUE,
  SHADOW_TILEMAP_TAG_USAGE_HWRT,
  SHADOW_TILEMAP_TAG_USAGE_SURFELS,
  SHADOW_TILEMAP_TAG_USAGE_TRANSPARENT,
  SHADOW_TILEMAP_TAG_USAGE_VOLUME,
  SHADOW_VIEW_VISIBILITY,

  HWRT_SUBSURFACE,
  SUBSURFACE_CONVOLVE,
  SUBSURFACE_SETUP,

  SURFEL_CLUSTER_BUILD,
  SURFEL_LIGHT,
  SURFEL_LIST_BUILD,
  SURFEL_LIST_FLATTEN,
  SURFEL_LIST_PREFIX,
  SURFEL_LIST_PREPARE,
  SURFEL_LIST_SORT,
  SURFEL_RAY,

  OUTLINE_DETECT,
  OUTLINE_FACTOR_BLUR,
  OUTLINE_JFA_INIT,
  OUTLINE_JFA_STEP,
  OUTLINE_RESOLVE,
  OUTLINE_FREESTYLE,

  VBAO_TRACE,
  VBAO_TEMPORAL,
  VBAO_RESOLVE,

  DDGI_GOBO_BAKE,
  DDGI_RAY_TRACE,
  DDGI_CLASSIFY,
  DDGI_BLEND_IRRADIANCE,
  DDGI_BLEND_DISTANCE,
  DDGI_DEBUG_PROBES,

  RT_THICKNESS_EVAL,
  RT_THICKNESS_FILTER,
  RT_THICKNESS_DEBUG,

  TRANSPARENCY_RESOLVE,

  VERTEX_COPY,

  VOLUME_INTEGRATION,
  VOLUME_OCCUPANCY_CONVERT,
  VOLUME_RESOLVE,
  VOLUME_SCATTER,
  VOLUME_SCATTER_WITH_LIGHTS,
  HWRT_VOLUME_SCATTER,

  MAX_SHADER_TYPE,
};

/**
 * Bitmask representing the shader categories.
 * This allows the loading of certain parts of the engine to kick-in as soon as the shaders that
 * depends on it are compiled.
 */
enum ShaderGroups : uint32_t {
  NONE = 0,
  DEFERRED_LIGHTING_SHADERS = 1 << 0,
  DEFERRED_CAPTURE_SHADERS = 1 << 1,
  DEFERRED_PLANAR_SHADERS = 1 << 2,
  DEPTH_OF_FIELD_SHADERS = 1 << 3,
  HIZ_SHADERS = 1 << 4,
  FAST_GI_SHADERS = 1 << 5,
  LIGHT_CULLING_SHADERS = 1 << 6,
  IRRADIANCE_BAKE_SHADERS = 1 << 7,
  SPHERE_PROBE_SHADERS = 1 << 8,
  SHADOW_SHADERS = 1 << 9,
  AMBIENT_OCCLUSION_SHADERS = 1 << 10,
  MOTION_BLUR_SHADERS = 1 << 11,
  RAYTRACING_SHADERS = 1 << 12,
  FILM_SHADERS = 1 << 13,
  SUBSURFACE_SHADERS = 1 << 14,
  SURFEL_SHADERS = 1 << 15,
  VERTEX_COPY_SHADERS = 1 << 16,
  VOLUME_EVAL_SHADERS = 1 << 17,
  DEFAULT_MATERIALS = 1 << 18,
  WORLD_SHADERS = 1 << 19,
  MATERIAL_SHADERS = 1 << 20,
  VOLUME_PROBE_SHADERS = 1 << 21,
  HWRT_VIEW_GI = 1 << 22,
  HWRT_VIEW_REFLECTION = 1 << 23,
  HWRT_VIEW_SHADOW = 1 << 24,
  HWRT_FILM_SHADERS = 1 << 25,
};
ENUM_OPERATORS(ShaderGroups)

/**
 * Shader module. shared between instances.
 */
class ShaderModule {
 private:
  std::array<StaticShader, MAX_SHADER_TYPE> shaders_;

  Mutex mutex_;

  class SpecializationsKey {
   private:
    uint64_t hash_value_;

   public:
    SpecializationsKey(int render_buffers_shadow_id,
                       int shadow_ray_count,
                       int shadow_ray_step_count,
                       bool use_split_indirect,
                       bool use_lightprobe_eval)
    {
      BLI_assert(render_buffers_shadow_id >= -1);
      BLI_assert(shadow_ray_count >= 1 && shadow_ray_count <= 4);
      BLI_assert(shadow_ray_step_count >= 1 && shadow_ray_step_count <= 16);
      BLI_assert(uint64_t(use_split_indirect) >= 0 && uint64_t(use_split_indirect) <= 1);
      hash_value_ = render_buffers_shadow_id + 1;
      hash_value_ = (hash_value_ << 2) | (shadow_ray_count - 1);
      hash_value_ = (hash_value_ << 4) | (shadow_ray_step_count - 1);
      hash_value_ = (hash_value_ << 1) | uint64_t(use_split_indirect);
      hash_value_ = (hash_value_ << 1) | uint64_t(use_lightprobe_eval);
    }

    uint64_t hash() const
    {
      return hash_value_;
    }

    bool operator==(const SpecializationsKey &k) const
    {
      return hash_value_ == k.hash_value_;
    }
  };

  Map<SpecializationsKey, Vector<AsyncSpecializationHandle>> specialization_handles_;

  static gpu::StaticShaderCache<ShaderModule> &get_static_cache()
  {
    /** Shared shader module across all engine instances. */
    static gpu::StaticShaderCache<ShaderModule> static_cache;
    return static_cache;
  }

 public:
  ShaderModule();
  ~ShaderModule();

  /* Trigger async compilation for the given shaders groups. */
  ShaderGroups static_shaders_load_async(ShaderGroups request_bits)
  {
    return static_shaders_load(request_bits, false);
  }
  /* Wait for async compilation to finish for the given shaders groups.
   * If shaders are not scheduled to async compile, this will do blocking compilation. */
  ShaderGroups static_shaders_wait_ready(ShaderGroups request_bits)
  {
    return static_shaders_load(request_bits, true);
  }

  bool request_specializations(bool block_until_ready,
                               int render_buffers_shadow_id,
                               int shadow_ray_count,
                               int shadow_ray_step_count,
                               bool use_split_indirect,
                               bool use_lightprobe_eval);

  gpu::Shader *static_shader_get(eShaderType shader_type);
  GPUMaterial *material_shader_get(blender::Material *blender_mat,
                                   bNodeTree *nodetree,
                                   eMaterialPipeline pipeline_type,
                                   eMaterialGeometry geometry_type,
                                   bool deferred_compilation,
                                   blender::Material *default_mat,
                                   bool fragment_hwrt = false);
  GPUMaterial *world_shader_get(blender::World *blender_world,
                                bNodeTree *nodetree,
                                eMaterialPipeline pipeline_type,
                                bool deferred_compilation);
  GPUMaterial *light_shader_get(const char *name,
                                bNodeTree *nodetree,
                                ListBaseT<LinkData> *gpumaterials,
                                bool deferred_compilation);

  void material_create_info_amend(GPUMaterial *mat, GPUCodegenOutput *codegen);

  /** Only to be used by Instance constructor. */
  static ShaderModule *module_get();
  static void module_free();

 private:
  const char *static_shader_create_info_name_get(eShaderType shader_type);
  ShaderGroups static_shaders_load(ShaderGroups request_bits, bool block_until_ready);
  void material_create_info_pipelines_amend(eMaterialGeometry geometry_type,
                                            eMaterialPipeline pipeline_type,
                                            gpu::shader::ShaderCreateInfo &r_info);
};

}  // namespace blender::eevee
