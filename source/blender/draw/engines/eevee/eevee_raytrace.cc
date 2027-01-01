/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * The ray-tracing module class handles ray generation, scheduling, tracing and denoising.
 */

#include "GPU_debug.hh"
#include "GPU_capabilities.hh"
#include "BLI_path_utils.hh"
#include "BLI_hash_mm2a.hh"
#include <cstdio>
#include <cstdlib>

#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include "../eevee_hwrt/hwrt_options.hh"
#include "../eevee_hwrt/hwrt_film.hh"

#include "eevee_raytrace.hh"

namespace blender::eevee {

/* -------------------------------------------------------------------- */
/** \name Raytracing
 *
 * \{ */

/**
 * From Fabian Giesen's article:
 * https://fgiesen.wordpress.com/2009/12/13/decoding-morton-codes/
 */
static uint compact_bits(uint x)
{
  x &= 0x55555555;
  x = (x ^ (x >> 1)) & 0x33333333;
  x = (x ^ (x >> 2)) & 0x0f0f0f0f;
  x = (x ^ (x >> 4)) & 0x00ff00ff;
  x = (x ^ (x >> 8)) & 0x0000ffff;
  return x;
}

static uint2 morton2d_to_coordinate(uint code)
{
  return uint2(compact_bits(code >> 0), compact_bits(code >> 1));
}

/* Return a pseudo random sequence visiting all pixels in a tile before wrapping.
 * `tile_size` needs to be a power of 2. */
static uint2 random_in_tile(uint sample_id, uint tile_size)
{
  if (tile_size == 1) {
    return uint2(0);
  }

  uint hash = sample_id;
  hash = hash ^ (hash >> 16);
  hash *= 0x85ebca6b;
  hash = hash ^ (hash >> 13);
  hash *= 0xc2b2ae35;
  hash = hash ^ (hash >> 16);

  return morton2d_to_coordinate(hash % square(tile_size));
}

/* A hash modulo area revisits cells before the footprint has been covered.
 * A bijection permutes a power-of-two footprint once per block. Each
 * 2x2 cycle is diagonal first, with a fresh block translation, independent of
 * the primary diffuse receiver and the camera. Never use a new clock here. */
static uint2 reflection_offset(const Instance &inst, uint size)
{
  static const bool use_cycle = hwrt::Options::flag("BLENDER_HWRT_FILM_GLOSSY", false);
  static const bool stratify = hwrt::Options::flag("BLENDER_HWRT_GGX_PHASE", false);
  if (stratify && !use_cycle && inst.is_hwrt_engine && size == 2 && !inst.is_baking() &&
      inst.use_rt_reconstruction() && inst.scene->hwrt.viewport_reconstruction == 4 &&
      hwrt::film_options().receivers && hwrt::film_options().modern_gather &&
      hwrt::film_options().camera && hwrt::film_options().sequence == 0 &&
      !inst.sampling.use_custom_pixel_jitter_sample() && inst.film.scaling_factor_get() == 1)
  {
    const uint index = inst.sampling.film_index() & 7u;
    if (inst.film.quality_output() && !(inst.scene->r.mode & R_MBLUR)) {
      /* film_pixel's consecutive antithetic pair sees the SAME ray grid.
       * Each of four parities therefore gets two centered exposures. The
       * small and large offsets on each axis visit both rows and columns. */
      constexpr uint cells[8] = {0, 0, 2, 2, 1, 1, 3, 3};
      return morton2d_to_coordinate(cells[index]);
    }
    if (inst.is_playback && inst.sampling.interactive_mode()) {
      /* moving_sensor: visit all four cells every four draws. The mean
       * jitter of each column in X and each row in Y is zero per cycle.
       * Match the film clock even when a material stalls convergence. */
      constexpr uint cells[8] = {0, 2, 3, 1, 1, 3, 0, 2};
      return morton2d_to_coordinate(cells[index]);
    }
  }
  if (!use_cycle || !inst.is_hwrt_engine || !hwrt::film_options().receivers || inst.is_baking() ||
      inst.film.ray_reconstruction() || size <= 1 || size > 256)
  {
    return random_in_tile(inst.sampling.sample_index(), size);
  }
  const uint n = size * size;
  const uint index = inst.sampling.film_index();
  const uint block = index / n;
  const uint phase = index & (n - 1);
  /* 0, 3, 1, 2 within the low Morton pair. */
  const uint pair = (phase & 1u) * 3u ^ ((phase >> 1u) & 1u);
  const uint cell = (phase & ~3u) | pair;
  return morton2d_to_coordinate(cell) ^ random_in_tile(uint(3517u + block), size);
}

void RayTraceModule::init()
{
  const SceneEEVEE &sce_eevee = inst_.settings();

  ray_tracing_options_ = sce_eevee.ray_tracing_options;
  if ((sce_eevee.flag & SCE_EEVEE_FAST_GI_ENABLED) == 0) {
    ray_tracing_options_.trace_max_roughness = 1.0f;
  }
  /* Always initialize thickness, for the ray-cast node. */
  data_.thickness = ray_tracing_options_.screen_trace_thickness;

  tracing_method_ = RaytraceEEVEE_Method(sce_eevee.ray_tracing_method);
  if (ELEM(tracing_method_, RAYTRACE_EEVEE_METHOD_HYBRID, RAYTRACE_EEVEE_METHOD_HARDWARE) &&
      (!RTSceneModule::is_supported() || GPU_max_compute_shader_storage_blocks() < 17))
  {
    tracing_method_ = RAYTRACE_EEVEE_METHOD_SCREEN;
    inst_.info_append_i18n("Hardware reflections require ray queries and 17 storage buffers. Using screen tracing");
  }
  fast_gi_ray_count_ = sce_eevee.fast_gi_ray_count;
  fast_gi_step_count_ = sce_eevee.fast_gi_step_count;
  fast_gi_ao_only_ = (sce_eevee.fast_gi_method == FAST_GI_AO_ONLY);

  use_raytracing_ = (sce_eevee.flag & SCE_EEVEE_SSR_ENABLED) != 0;

  /* TODO: Support raytracing for panoramic camera. */
  if (use_raytracing_ && inst_.camera.is_panoramic()) {
    use_raytracing_ = false;
    inst_.info_append_i18n("Raytracing is not supported with panoramic camera yet");
  }

  float4 data(0.0f);
  radiance_dummy_black_tx_.ensure_2d(
      gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, int2(1), GPU_TEXTURE_USAGE_SHADER_READ, data);
}

void RayTraceModule::sync()
{
  Texture &depth_tx = inst_.render_buffers.depth_tx;

  if (!use_raytracing_) {
    /* Do not request raytracing shaders if not needed. */
    return;
  }

#define PASS_VARIATION(_pass_name, _index, _suffix) \
  ((_index == 0) ? _pass_name##reflect##_suffix : \
   (_index == 1) ? _pass_name##refract##_suffix : \
                   _pass_name##diffuse##_suffix)

  /* Setup. */
  {
    PassSimple &pass = tile_classify_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(RAY_TILE_CLASSIFY));
    pass.bind_image("tile_raytrace_denoise_img", &tile_raytrace_denoise_tx_);
    pass.bind_image("tile_raytrace_tracing_img", &tile_raytrace_tracing_tx_);
    pass.bind_image("tile_fast_gi_denoise_img", &tile_fast_gi_denoise_tx_);
    pass.bind_image("tile_fast_gi_tracing_img", &tile_fast_gi_tracing_tx_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(&tile_classify_dispatch_size_);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_STORAGE);
  }
  {
    PassSimple &pass = tile_compact_ps_;
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_TILE_COMPACT);
    pass.init();
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.specialize_constant(sh, "resolution_scale", &data_.trace_pixel_scale);
    pass.shader_set(sh);
    pass.bind_image("tile_raytrace_denoise_img", &tile_raytrace_denoise_tx_);
    pass.bind_image("tile_raytrace_tracing_img", &tile_raytrace_tracing_tx_);
    pass.bind_ssbo("raytrace_tracing_dispatch_buf", &raytrace_tracing_dispatch_buf_);
    pass.bind_ssbo("raytrace_denoise_dispatch_buf", &raytrace_denoise_dispatch_buf_);
    pass.bind_ssbo("raytrace_tracing_tiles_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_ssbo("raytrace_denoise_tiles_buf", &raytrace_denoise_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.dispatch(&tile_compact_dispatch_size_);
    pass.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  {
    PassSimple &pass = generate_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_GENERATE);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_image("out_ray_data_img", &ray_data_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(raytrace_tracing_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_TEXTURE_FETCH |
                 GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  static const bool allow_route = hwrt::Options::flag("BLENDER_HWRT_ROUTE", true);
  route_supported_ = inst_.is_hwrt_engine && allow_route && wants_hwrt() &&
                     tracing_method_ == RAYTRACE_EEVEE_METHOD_HARDWARE &&
                     GPU_max_compute_shader_storage_blocks() >= 7 &&
                     inst_.shaders.static_shader_get(HWRT_RAY_ROUTE);
  if (route_supported_) {
    PassSimple &pass = route_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(HWRT_RAY_ROUTE);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_image("out_ray_data_img", &ray_data_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_image("route_time_img", &ray_time_tx_);
    pass.bind_image("route_color_img", &ray_radiance_tx_);
    pass.bind_ssbo("route_pixels", &hwrt_pixels_);
    pass.bind_ssbo("route_dispatch", &hwrt_dispatch_);
    pass.bind_ssbo("screen_tiles", &residual_tiles_);
    pass.bind_ssbo("screen_dispatch", &residual_dispatch_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(raytrace_tracing_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND | GPU_BARRIER_TEXTURE_FETCH |
                 GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  /* Tracing. */
  {
    PassSimple &pass = trace_planar_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_TRACE_PLANAR);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_image("ray_data_img", &ray_data_tx_);
    pass.bind_image("ray_time_img", &ray_time_tx_);
    pass.bind_image("ray_radiance_img", &ray_radiance_tx_);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.planar_probes);
    pass.bind_resources(inst_.volume_probes);
    pass.bind_resources(inst_.sphere_probes);
    pass.bind_resources(inst_.gbuffer);
    /* TODO(@fclem): Use another dispatch with only tiles that touches planar captures. */
    pass.dispatch(raytrace_tracing_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  for (int variant : IndexRange(route_supported_ ? 2 : 1)) {
    const bool residual = variant != 0;
    PassSimple &pass = residual ? residual_screen_ps_ : trace_screen_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_TRACE_SCREEN);
    pass.specialize_constant(
        sh, "trace_refraction", reinterpret_cast<bool *>(&data_.trace_refraction));
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_ssbo("tiles_coord_buf", residual ? &residual_tiles_ : &raytrace_tracing_tiles_buf_);
    pass.bind_image("ray_data_img", &ray_data_tx_);
    pass.bind_image("ray_time_img", &ray_time_tx_);
    pass.bind_texture("radiance_front_tx", &screen_radiance_front_tx_);
    pass.bind_texture("radiance_back_tx", &screen_radiance_back_tx_);
    pass.bind_texture("hiz_front_tx", &inst_.hiz_buffer.front.ref_tx_);
    pass.bind_texture("hiz_back_tx", &inst_.hiz_buffer.back.ref_tx_);
    /* Still bind front to hiz_tx for validation layers. */
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_image("ray_radiance_img", &ray_radiance_tx_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.volume_probes);
    pass.bind_resources(inst_.sphere_probes);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(residual ? residual_dispatch_ : raytrace_tracing_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  {
    PassSimple &pass = trace_fallback_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_TRACE_FALLBACK);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_image("ray_data_img", &ray_data_tx_);
    pass.bind_image("ray_time_img", &ray_time_tx_);
    pass.bind_image("ray_radiance_img", &ray_radiance_tx_);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.volume_probes);
    pass.bind_resources(inst_.sphere_probes);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(raytrace_tracing_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  /* Denoise. */
  {
    PassSimple &pass = denoise_spatial_ps_;
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_DENOISE_SPATIAL);
    pass.init();
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.specialize_constant(sh, "raytrace_resolution_scale", &data_.trace_pixel_scale);
    pass.specialize_constant(sh, "skip_denoise", reinterpret_cast<bool *>(&data_.skip_denoise));
    pass.shader_set(sh);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_denoise_tiles_buf_);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_image("ray_data_img", &ray_data_tx_);
    pass.bind_texture("spatial_time_tx", &ray_time_tx_);
    pass.bind_image("spatial_spec_img", &spec_capture_tx_);
    pass.push_constant("modern_gather", &modern_gather_);
    pass.bind_image("ray_radiance_img", &ray_radiance_tx_);
    pass.bind_texture("reflected_raw_tx", &reflected_raw_);
    pass.bind_image("reflected_spatial_img", &reflected_spatial_);
    pass.bind_image("out_radiance_img", &denoised_spatial_tx_);
    pass.bind_image("out_variance_img", &hit_variance_tx_);
    pass.bind_image("out_hit_depth_img", &hit_depth_tx_);
    pass.bind_image("rr_distance_img", &inst_.film.rr_hit);
    pass.push_constant("rr_write", inst_.film.ray_reconstruction());
    pass.bind_texture("clear_color_tx", &screen_radiance_back_tx_);
    pass.bind_texture("clear_depth_tx", &inst_.hiz_buffer.back.ref_tx_);
    pass.push_constant("clear_resolve",
                       inst_.is_hwrt_engine &&
                           hwrt::Options::flag("BLENDER_HWRT_CLEAR_RESOLVE", true));
    pass.bind_texture("rr_tiles_tx", &tile_raytrace_denoise_tx_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(raytrace_denoise_dispatch_buf_);
    /* Can either be loaded by next denoise pass as image or by combined pass as texture if this is
     * the lass stage. */
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    PassSimple &pass = denoise_temporal_ps_;
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_DENOISE_TEMPORAL);
    pass.init();
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_texture("radiance_history_tx", &radiance_history_tx_);
    pass.bind_texture("variance_history_tx", &variance_history_tx_);
    pass.bind_texture("tilemask_history_tx", &tilemask_history_tx_);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_image("hit_depth_img", &hit_depth_tx_);
    pass.bind_image("in_radiance_img", &denoised_spatial_tx_);
    pass.bind_image("out_radiance_img", &denoised_temporal_tx_);
    pass.bind_image("in_variance_img", &hit_variance_tx_);
    pass.bind_image("out_variance_img", &denoise_variance_tx_);
    pass.bind_image("tile_mask_img", &tile_raytrace_denoise_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_denoise_tiles_buf_);
    pass.bind_resources(inst_.sampling);
    pass.dispatch(raytrace_denoise_dispatch_buf_);
    /* Can either be loaded by next denoise pass as image or by combined pass as texture if this is
     * the lass stage. */
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    PassSimple &pass = denoise_bilateral_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_DENOISE_BILATERAL);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_image("in_radiance_img", &denoised_temporal_tx_);
    pass.bind_image("out_radiance_img", &denoised_bilateral_tx_);
    pass.bind_image("in_variance_img", &denoise_variance_tx_);
    pass.bind_image("tile_mask_img", &tile_raytrace_denoise_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_denoise_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(raytrace_denoise_dispatch_buf_);
    /* Can either be loaded and written by horizon scan as image or by combined pass as texture. */
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    PassSimple &pass = fast_gi_schedule_ps_;
    /* Reuse tile compaction shader but feed it with horizon scan specific buffers. */
    gpu::Shader *sh = inst_.shaders.static_shader_get(RAY_TILE_COMPACT);
    pass.init();
    pass.specialize_constant(sh, "closure_index", 0);
    pass.specialize_constant(sh, "resolution_scale", &data_.fast_gi_resolution_scale);
    pass.shader_set(sh);
    pass.bind_image("tile_raytrace_denoise_img", &tile_fast_gi_denoise_tx_);
    pass.bind_image("tile_raytrace_tracing_img", &tile_fast_gi_tracing_tx_);
    pass.bind_ssbo("raytrace_tracing_dispatch_buf", &fast_gi_tracing_dispatch_buf_);
    pass.bind_ssbo("raytrace_denoise_dispatch_buf", &fast_gi_denoise_dispatch_buf_);
    pass.bind_ssbo("raytrace_tracing_tiles_buf", &fast_gi_tracing_tiles_buf_);
    pass.bind_ssbo("raytrace_denoise_tiles_buf", &fast_gi_denoise_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.dispatch(&fast_gi_schedule_dispatch_size_);
    pass.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  {
    PassSimple &pass = fast_gi_setup_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(FAST_GI_SETUP));
    pass.bind_resources(inst_.uniform_data);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_texture(
        "in_radiance_tx", &screen_radiance_front_tx_, GPUSamplerState::default_sampler());
    pass.bind_image("out_radiance_mip0", &downsampled_in_radiance_tx_ptr_[0]);
    pass.bind_image("out_radiance_mip1", &downsampled_in_radiance_tx_ptr_[1]);
    pass.bind_image("out_radiance_mip2", &downsampled_in_radiance_tx_ptr_[2]);
    pass.bind_image("out_radiance_mip3", &downsampled_in_radiance_tx_ptr_[3]);
    pass.bind_image("out_normal_mip0", &downsampled_in_normal_tx_ptr_[0]);
    pass.bind_image("out_normal_mip1", &downsampled_in_normal_tx_ptr_[1]);
    pass.bind_image("out_normal_mip2", &downsampled_in_normal_tx_ptr_[2]);
    pass.bind_image("out_normal_mip3", &downsampled_in_normal_tx_ptr_[3]);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(&fast_gi_tracing_dispatch_size_);
    /* Result loaded by the next stage using samplers. */
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    const GPUSamplerState mipmap_linear = {GPU_SAMPLER_FILTERING_MIPMAP |
                                           GPU_SAMPLER_FILTERING_LINEAR};
    PassSimple &pass = fast_gi_scan_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(FAST_GI_SCAN);
    pass.specialize_constant(sh, "slice_count", fast_gi_ray_count_);
    pass.specialize_constant(sh, "step_count", fast_gi_step_count_);
    pass.specialize_constant(sh, "ao_only", fast_gi_ao_only_);
    pass.specialize_constant(sh, "local_budget",
                             inst_.film.raster_fast() && BLI_getenv("BLENDER_EEVEE_LOCAL"));
    pass.shader_set(sh);
    pass.bind_texture("coverage_tx", &screen_radiance_front_tx_);
    pass.bind_texture("screen_radiance_tx", &downsampled_in_radiance_tx_, mipmap_linear);
    pass.bind_texture("screen_normal_tx", &downsampled_in_normal_tx_, mipmap_linear);
    pass.bind_image("sh_0_img", &fast_gi_radiance_tx_[0]);
    pass.bind_image("sh_1_img", &fast_gi_radiance_tx_[1]);
    pass.bind_image("sh_2_img", &fast_gi_radiance_tx_[2]);
    pass.bind_image("sh_3_img", &fast_gi_radiance_tx_[3]);
    pass.bind_ssbo("tiles_coord_buf", &fast_gi_tracing_tiles_buf_);
    pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.dispatch(fast_gi_tracing_dispatch_buf_);
    /* Result loaded by the next stage using samplers. */
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    PassSimple &pass = fast_gi_denoise_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(FAST_GI_DENOISE);
    pass.shader_set(sh);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_texture("fast_gi_radiance_0_tx", &fast_gi_radiance_tx_[0]);
    pass.bind_texture("fast_gi_radiance_1_tx", &fast_gi_radiance_tx_[1]);
    pass.bind_texture("fast_gi_radiance_2_tx", &fast_gi_radiance_tx_[2]);
    pass.bind_texture("fast_gi_radiance_3_tx", &fast_gi_radiance_tx_[3]);
    pass.bind_texture("screen_normal_tx", &downsampled_in_normal_tx_);
    pass.bind_image("sh_0_img", &fast_gi_radiance_denoised_tx_[0]);
    pass.bind_image("sh_1_img", &fast_gi_radiance_denoised_tx_[1]);
    pass.bind_image("sh_2_img", &fast_gi_radiance_denoised_tx_[2]);
    pass.bind_image("sh_3_img", &fast_gi_radiance_denoised_tx_[3]);
    pass.bind_ssbo("tiles_coord_buf", &fast_gi_tracing_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.dispatch(fast_gi_tracing_dispatch_buf_);
    /* Result loaded by the next stage using samplers. */
    pass.barrier(GPU_BARRIER_TEXTURE_FETCH);
  }
  {
    PassSimple &pass = fast_gi_resolve_ps_;
    pass.init();
    gpu::Shader *sh = inst_.shaders.static_shader_get(FAST_GI_RESOLVE);
    pass.shader_set(sh);
    pass.bind_texture("depth_tx", &depth_tx);
    pass.bind_texture("fast_gi_radiance_0_tx", &fast_gi_radiance_denoised_tx_[0]);
    pass.bind_texture("fast_gi_radiance_1_tx", &fast_gi_radiance_denoised_tx_[1]);
    pass.bind_texture("fast_gi_radiance_2_tx", &fast_gi_radiance_denoised_tx_[2]);
    pass.bind_texture("fast_gi_radiance_3_tx", &fast_gi_radiance_denoised_tx_[3]);
    pass.bind_texture("screen_normal_tx", &downsampled_in_normal_tx_);
    pass.bind_image("closure0_img", &fast_gi_scan_output_tx_[0]);
    pass.bind_image("closure1_img", &fast_gi_scan_output_tx_[1]);
    pass.bind_image("closure2_img", &fast_gi_scan_output_tx_[2]);
    pass.bind_image("fast_gi_visibility_img", &fast_gi_visibility_tx_);
    pass.bind_ssbo("tiles_coord_buf", &fast_gi_denoise_tiles_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.sampling);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_resources(inst_.volume_probes);
    pass.bind_resources(inst_.sphere_probes);
    inst_.vbao.bind_resources(pass);
    pass.dispatch(fast_gi_denoise_dispatch_buf_);
    /* Can either be loaded by another denoising stage or by combined pass as texture. */
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }

  for (int i : IndexRange(3)) {
    const bool use_denoise = (ray_tracing_options_.flag & RAYTRACE_EEVEE_USE_DENOISE);
    const bool use_spatial_denoise = inst_.film.ray_reconstruction() ||
                                     ((ray_tracing_options_.denoise_stages &
                                      RAYTRACE_EEVEE_DENOISE_SPATIAL) &&
                                     use_denoise);
    const bool use_temporal_denoise = !inst_.film.ray_reconstruction() &&
                                      (ray_tracing_options_.denoise_stages &
                                       RAYTRACE_EEVEE_DENOISE_TEMPORAL) &&
                                      use_spatial_denoise;
    const bool use_bilateral_denoise = (ray_tracing_options_.denoise_stages &
                                        RAYTRACE_EEVEE_DENOISE_BILATERAL) &&
                                       use_temporal_denoise;

    data_.closure_index = i;
    data_.trace_pixel_scale = max_ii(1, power_of_2_max_i(ray_tracing_options_.resolution_scale));
    data_.skip_denoise = !use_spatial_denoise;
    inst_.manager->warm_shader_specialization(tile_classify_ps_);
    inst_.manager->warm_shader_specialization(tile_compact_ps_);
    inst_.manager->warm_shader_specialization(generate_ps_);
    if (route_supported_) {
      inst_.manager->warm_shader_specialization(route_ps_);
    }
    if (tracing_method_ != RAYTRACE_EEVEE_METHOD_PROBE) {
      if (inst_.planar_probes.enabled()) {
        inst_.manager->warm_shader_specialization(trace_planar_ps_);
      }
      for (int j : IndexRange(2)) {
        data_.trace_refraction = bool(j);
        inst_.manager->warm_shader_specialization(trace_screen_ps_);
      }
    }
    else {
      inst_.manager->warm_shader_specialization(trace_fallback_ps_);
    }
    if (use_spatial_denoise) {
      inst_.manager->warm_shader_specialization(denoise_spatial_ps_);
    }
    if (use_temporal_denoise) {
      inst_.manager->warm_shader_specialization(denoise_temporal_ps_);
    }
    if (use_bilateral_denoise) {
      inst_.manager->warm_shader_specialization(denoise_bilateral_ps_);
    }
    bool use_fast_gi_scan = ray_tracing_options_.trace_max_roughness < 1.0f;
    if (use_fast_gi_scan) {
      inst_.manager->warm_shader_specialization(fast_gi_schedule_ps_);
      inst_.manager->warm_shader_specialization(fast_gi_setup_ps_);
      inst_.manager->warm_shader_specialization(fast_gi_scan_ps_);
      inst_.manager->warm_shader_specialization(fast_gi_denoise_ps_);
      inst_.manager->warm_shader_specialization(fast_gi_resolve_ps_);
    }
  }
}

void RayTraceModule::debug_pass_sync() {}

void RayTraceModule::debug_draw(View & /*view*/, gpu::FrameBuffer * /*view_fb*/) {}

void RayTraceModule::thickness_parameters_setup(const float4x4 &winmat, const int2 extent)
{
  bool is_persp = winmat[3][3] == 0.0f;

  float left, right, bottom, top, near, far;
  projmat_dimensions(winmat.ptr(), &left, &right, &bottom, &top, &near, &far);

  float avg_pixel_radius_far = length(abs(float2(left - right, bottom - top)) / float2(extent));

  /* Average pixel radius at unit Z plane from the camera. */
  const float avg_pixel_radius_unit = is_persp ? avg_pixel_radius_far / near :
                                                 avg_pixel_radius_far;

  data_.ray_thickness = ScreenThicknessParameters::build(
      winmat, avg_pixel_radius_unit, 3.0f, data_.thickness);

  data_.fast_gi_thickness = ScreenThicknessParameters::build(
      winmat,
      avg_pixel_radius_unit,
      /* Eyeballed for 64 samples and scaled for lower step count. */
      4.0f * sqrtf(64.0f / float(fast_gi_step_count_)),
      inst_.uniform_data.data.ao.thickness_near);
}

RayTraceResult RayTraceModule::render(RayTraceBuffer &rt_buffer,
                                      gpu::Texture *screen_radiance_back_tx,
                                      eClosureBits active_closures,
                                      View &render_view,
                                      bool diffuse_gather)
{
  using namespace blender::math;
  BLI_assert(use_raytracing_);

  screen_radiance_front_tx_ = rt_buffer.radiance_feedback_tx.is_valid() ?
                                  rt_buffer.radiance_feedback_tx :
                                  radiance_dummy_black_tx_;
  screen_radiance_back_tx_ = screen_radiance_back_tx ? screen_radiance_back_tx :
                                                       screen_radiance_front_tx_;

  RaytraceEEVEE options = ray_tracing_options_;

  bool use_fast_gi_scan = options.trace_max_roughness < 1.0f;

  const int resolution_scale = max_ii(1, power_of_2_max_i(options.resolution_scale));
  const int fast_gi_resolution_scale = max_ii(
      1, power_of_2_max_i(inst_.settings().fast_gi_resolution));

  const int2 group_size(RAYTRACE_GROUP_SIZE);
  const int2 extent = inst_.film.render_extent_get();
  const int2 tracing_res = math::divide_ceil(extent, int2(resolution_scale));
  const bool ready = wants_hwrt() && inst_.rt_scene.is_valid() &&
                     inst_.shaders.static_shader_get(inst_.is_hwrt_engine ? HWRT_REFLECTION : RAY_HWRT_TRACE) != nullptr;
  const bool interacting = inst_.is_viewport() && !inst_.is_viewport_image_render &&
                           (inst_.is_navigating || inst_.is_transforming);
  const int64_t pixels = int64_t(tracing_res.x) * tracing_res.y;
  const int64_t max_rays = int64_t(GPU_max_work_group_count(0)) * 64;
  const int64_t buffer_limit = int64_t(GPU_max_storage_buffer_size());
  const bool compact = ready && (options.flag & RAYTRACE_EEVEE_HWRT_COMPACT) &&
                       pixels <= max_rays && pixels * 4 <= buffer_limit &&
                       inst_.shaders.static_shader_get(RAY_HWRT_COMPACT) != nullptr;
  int limit = int(std::min({pixels, max_rays, buffer_limit / 32, int64_t(1048576)}));
  /* Diagnostic only. Constrain, never increase, the safe dispatch size. */
  if (inst_.is_hwrt_engine && BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS")) {
    if (const char *value = BLI_getenv("BLENDER_HWRT_TEST_CAPACITY")) {
      const long cap = std::strtol(value, nullptr, 10);
      if (cap > 0 && cap < limit) {
        limit = int(cap);
      }
    }
  }
  const bool two = ready && !interacting && options.hwrt_bounces >= 2 && limit > 0;
  data_.hwrt_mode = ready ? int(tracing_method_) : 0;
  data_.hwrt_max_roughness = options.hwrt_max_roughness;
  data_.hwrt_max_distance = max_ff(options.hwrt_max_distance, 0.01f);
  data_.hwrt_lights = inst_.rt_scene.light_count();
  data_.hwrt_instances = inst_.rt_scene.instance_count();
  data_.hwrt_sample = int(inst_.sampling.sample_index());
  data_.hwrt_shadow_samples = std::clamp(options.hwrt_shadow_samples, 0, 2);
  /* Isolated identity check for the one-bounce path. A negative count means
   * that the otherwise unused bounce buffer is a pixel-indexed hit table. */
  const bool audit_hits = ready && !two && inst_.is_hwrt_engine && hwrt::options().stats &&
                          hwrt::Options::flag("BLENDER_HWRT_HIT_AUDIT", false) &&
                          int64_t(tracing_res.x) * tracing_res.y <= (1 << 22);
  data_.hwrt_queue_limit = two ? limit : audit_hits ? -1 : 0;
  const bool trace_indirect = ready && inst_.wants_hwrt_gi() && inst_.scene->hwrt.gi_secondary;
  data_.hwrt_diffuse_distance = max_ff(inst_.scene->hwrt.gi_distance, 0.01f);
  data_.hwrt_diffuse_clamp = inst_.scene->hwrt.gi_clamp;
  data_.hwrt_diffuse_samples = std::clamp(inst_.scene->hwrt.gi_samples, 1, 64);
  if (trace_indirect && inst_.film.quality_output()) {
    data_.hwrt_diffuse_samples = 3;
  }
  if (trace_indirect && inst_.is_hwrt_engine && inst_.is_playback &&
      data_.hwrt_diffuse_samples == 1)
  {
    data_.hwrt_diffuse_samples = inst_.film.reflected_gi_samples();
  }
  const bool texture_ready = inst_.rt_scene.textures_ready();
  const bool texture_reflections = texture_ready &&
                                   (options.flag & RAYTRACE_EEVEE_HWRT_TEXTURES) != 0;
  data_.split_reflection = 0;
  data_.hwrt_options = ready ? ((compact ? 1 : 0) | (two ? 2 : 0) |
                                 ((options.flag & RAYTRACE_EEVEE_HWRT_DEBUG) ? 4 : 0) |
                                 ((options.flag & RAYTRACE_EEVEE_HWRT_FILTER) ? 8 : 0) |
                                 (texture_reflections ? 16 : 0) | (diffuse_gather ? 32 : 0) |
                                 (trace_indirect ? 64 : 0) |
                                 ((trace_indirect && texture_ready) ? 128 : 0)) : 0;
  if (ready && inst_.is_hwrt_engine && hwrt::Options::flag("BLENDER_HWRT_NORMAL_BIAS", true)) {
    data_.hwrt_options |= 4096;
  }
  /* Diagnostic records live after the bounce queue. Keep the production
   * ABI, sample counts and queue capacity, including two-bounce draws. */
  if (ready && inst_.is_hwrt_engine && hwrt::options().stats &&
      hwrt::Options::flag("BLENDER_HWRT_MATERIAL_AUDIT", false) &&
      pixels <= (1 << 21) &&
      (4 * pixels + 2) * int64_t(sizeof(uint4)) <= int64_t(GPU_max_storage_buffer_size()))
  {
    data_.hwrt_options |= int(0x80000000u);
  }
  const bool hardware_glass = ready && inst_.is_hwrt_engine && screen_radiance_back_tx &&
                              tracing_method_ == RAYTRACE_EEVEE_METHOD_HARDWARE &&
                              hwrt::Options::flag("BLENDER_HWRT_TRANSMISSION", true);
  if (hardware_glass) {
    data_.hwrt_options |= 1 << 29;
  }
  /* Keep all explicit sample counts and the 8 x 3 output path invariant. */
  if (trace_indirect && inst_.is_hwrt_engine && inst_.is_playback &&
      inst_.scene->hwrt.gi_samples == 1 && data_.hwrt_diffuse_samples > 1 &&
      hwrt::Options::flag("BLENDER_HWRT_LOBE_BUDGET", true))
  {
    data_.hwrt_options |= 1 << 30;
  }
  if (inst_.is_hwrt_engine && trace_indirect) {
    /* Keep the real film sample ID intact for queue / SHaRC ownership. Only
     * the reflected direction sampler sees the independent validation shift. */
    data_.hwrt_options |= int((uint(hwrt::options().seed) * 25173u) & 65535u) << 13;
  }
  /* Keep the mirror reference at the same depth even with sharing disabled. */
  if (trace_indirect && (BLI_getenv("BLENDER_HWRT_DEEP_MIRROR") ||
                         ELEM(inst_.scene->hwrt.cache_mode, 15, 17)) &&
      ELEM(inst_.scene->hwrt.cache_mode, 10, 13, 14, 15, 16, 17)) {
    data_.hwrt_options |= 1024;
  }
  auto &cache = rt_buffer.reflected_cache;
  const bool request_cache = trace_indirect && diffuse_gather &&
                             ELEM(inst_.scene->hwrt.cache_mode, 1, 2, 3, 4) && active_closures != CLOSURE_NONE &&
                             screen_radiance_back_tx == nullptr;
  if (request_cache && cache.prepare(inst_, render_view, tracing_res, extent, data_.hwrt_options)) {
    data_.hwrt_options |= 256;
  }
  else if (cache.table) {
    cache.release();
  }
  const auto &grid = rt_buffer.diffuse_history;
  const bool share_grid = trace_indirect && diffuse_gather && active_closures != CLOSURE_NONE &&
                          screen_radiance_back_tx == nullptr && (data_.hwrt_options & 4) == 0 &&
                          grid.grid && grid.counters && grid.grid_mode >= 5 &&
                          grid.grid_mode == inst_.scene->hwrt.cache_mode && grid.grid_epoch > 0 &&
                          grid.grid_sample == data_.hwrt_sample && grid.grid_slots > 0 &&
                          (!grid.mirror_slots || grid.mirror_size == tracing_res) &&
                          GPU_max_compute_shader_storage_blocks() >= 19 &&
                          GPU_max_shader_storage_buffer_bindings() >= 19 &&
                          (options.flag & RAYTRACE_EEVEE_HWRT_SHARED_IRRADIANCE) &&
                          inst_.shaders.static_shader_get(HWRT_REFLECTION_GRID);
  if (share_grid) {
    data_.hwrt_options |= 512;
  }
  const bool changed = rt_buffer.last_trace_mode != data_.hwrt_mode ||
                       rt_buffer.last_trace_options != data_.hwrt_options;
  data_.hwrt_history_valid = !changed && rt_buffer.radiance_feedback_tx.is_valid() &&
                             rt_buffer.radiance_feedback_tx.size().xy() == extent &&
                             inst_.sampling.sample_index() > 1;
  if (changed) {
    for (auto &closure : rt_buffer.closures) {
      closure.valid_history = false;
    }
    rt_buffer.last_trace_mode = data_.hwrt_mode;
    rt_buffer.last_trace_options = data_.hwrt_options;
  }
  static const bool stats = BLI_getenv("BLENDER_EEVEE_RT_STATS") != nullptr;
  if (stats && wants_hwrt() && data_.hwrt_sample <= 1) {
    std::fprintf(stderr, "HWRT mode=%d flags=%d lights=%d instances=%d shadows=%d capacity=%d\n",
                 data_.hwrt_mode, data_.hwrt_options, data_.hwrt_lights, data_.hwrt_instances,
                 data_.hwrt_shadow_samples, data_.hwrt_queue_limit);
  }

  /* Just like HiZ, the FastGI needs a multiple of its dispatch size in order to use MipMaps. */
  const int2 tracing_res_fast_gi = math::ceil_to_multiple(
      math::divide_ceil(extent, int2(fast_gi_resolution_scale)), group_size);

  const int2 denoise_tiles = divide_ceil(extent, group_size);
  const int2 raytrace_tiles = divide_ceil(tracing_res, group_size);
  const int2 raytrace_tiles_fast_gi = divide_ceil(tracing_res_fast_gi, group_size);
  const int denoise_tile_count = denoise_tiles.x * denoise_tiles.y;
  const int raytrace_tile_count = raytrace_tiles.x * raytrace_tiles.y;
  const int raytrace_tile_count_fast_gi = raytrace_tiles_fast_gi.x * raytrace_tiles_fast_gi.y;
  tile_classify_dispatch_size_ = int3(denoise_tiles, 1);
  fast_gi_schedule_dispatch_size_ = int3(divide_ceil(raytrace_tiles_fast_gi, group_size), 1);
  tile_compact_dispatch_size_ = int3(divide_ceil(raytrace_tiles, group_size), 1);
  tracing_dispatch_size_ = int3(raytrace_tiles, 1);
  fast_gi_tracing_dispatch_size_ = int3(raytrace_tiles_fast_gi, 1);

  /* TODO(fclem): Use real max closure count from shader. */
  const int closure_count = 3;
  gpu::TextureFormat format = gpu::TextureFormat::RAYTRACE_TILEMASK_FORMAT;
  eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
  tile_raytrace_denoise_tx_.ensure_2d_array(format, denoise_tiles, closure_count, usage_rw);
  tile_raytrace_tracing_tx_.ensure_2d_array(format, raytrace_tiles, closure_count, usage_rw);
  /* Kept as 2D array for compatibility with the tile compaction shader. */
  tile_fast_gi_denoise_tx_.ensure_2d_array(format, denoise_tiles, 1, usage_rw);
  tile_fast_gi_tracing_tx_.ensure_2d_array(format, raytrace_tiles_fast_gi, 1, usage_rw);

  tile_raytrace_denoise_tx_.clear(uint4(0u));
  tile_raytrace_tracing_tx_.clear(uint4(0u));
  tile_fast_gi_denoise_tx_.clear(uint4(0u));
  tile_fast_gi_tracing_tx_.clear(uint4(0u));

  fast_gi_tracing_tiles_buf_.resize(ceil_to_multiple_u(raytrace_tile_count_fast_gi, 512));
  fast_gi_denoise_tiles_buf_.resize(ceil_to_multiple_u(denoise_tile_count, 512));
  raytrace_tracing_tiles_buf_.resize(ceil_to_multiple_u(raytrace_tile_count, 512));
  raytrace_denoise_tiles_buf_.resize(ceil_to_multiple_u(denoise_tile_count, 512));

  data_.use_backface_hit = (options.flag & RAYTRACE_EEVEE_USE_BACKFACE) != 0;
  data_.backface_hit_scale = data_.use_backface_hit ? options.backface_radiance_scale : 0.0f;

  /* Data for tile classification. */
  float roughness_mask_start = options.trace_max_roughness;
  float roughness_mask_fade = 0.2f;
  data_.roughness_mask_scale = 1.0 / roughness_mask_fade;
  data_.roughness_mask_bias = data_.roughness_mask_scale * roughness_mask_start;

  /* Data for the radiance setup. */
  data_.trace_pixel_scale = resolution_scale;
  data_.trace_pixel_offset = int2(reflection_offset(inst_, resolution_scale));
  data_.history_persmat = rt_buffer.history_persmat;
  /* The first projection in a shot has no radiance feedback. With a zero
   * history matrix even valid, occluded SSR hits become probe misses. This
   * injects sky into rough indoor reflections and then into RELAX. The
   * current color attachment already contains material emission and the
   * background. It can answer visible hits without reading another shot.
   * Specular candidates in the hardware queue retain the material threshold. */
  const auto &film_policy = hwrt::film_options();
  static const int seed_mode = hwrt::Options::integer("BLENDER_HWRT_FILM_FEEDBACK", 3, 0, 3);
  const bool check_feedback = ready && inst_.is_hwrt_engine &&
                              !inst_.film.ray_reconstruction() && !inst_.is_baking() &&
                              (diffuse_gather || screen_radiance_back_tx != nullptr);
  const auto &state = rt_buffer.reconstruction;
  const bool cold = check_feedback &&
                    (!data_.hwrt_history_valid ||
                     (state.active && state.temporal && !state.reuse));
  if (cold && (seed_mode & 2)) {
    data_.hwrt_history_valid = 0;
    data_.history_persmat = render_view.persmat();
    screen_radiance_front_tx_ = inst_.render_buffers.combined_tx;
    if (!screen_radiance_back_tx) {
      screen_radiance_back_tx_ = screen_radiance_front_tx_;
    }
    GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
  }
  data_.full_resolution = extent;
  data_.full_resolution_inv = 1.0f / float2(extent);

  data_.fast_gi_uv_scale = float2(extent) / float2(tracing_res_fast_gi * fast_gi_resolution_scale);
  data_.fast_gi_lod_bias = log2_floor_u(resolution_scale);
  data_.fast_gi_resolution_scale = fast_gi_resolution_scale;
  data_.fast_gi_resolution_bias = int2(
      random_in_tile(inst_.sampling.sample_index(), fast_gi_resolution_scale));

  /* TODO(fclem): Eventually all uniform data is setup here. */

  inst_.uniform_data.raytrace.push_update();

  RayTraceResult result;

  GPU_debug_group_begin("Raytracing");

  static_assert(RAYTRACE_GROUP_SIZE == 8);
  route_active_ = route_supported_ && compact && !inst_.planar_probes.enabled() &&
                  raytrace_tile_count <= GPU_max_work_group_count(0);
  if (route_active_) {
    hwrt_pixels_.resize(pixels);
    residual_tiles_.resize(ceil_to_multiple_u(raytrace_tile_count, 512));
  }

  const bool has_active_closure = active_closures != CLOSURE_NONE;

  if (has_active_closure) {
    rt_mark(inst_, "RT.Classify");
    inst_.manager->submit(tile_classify_ps_);
  }

  data_.trace_refraction = screen_radiance_back_tx != nullptr;
  inst_.film.raster_clock("classify");
  if (inst_.is_hwrt_engine && hwrt::options().stats) {
    const bool screen = tracing_method_ != RAYTRACE_EEVEE_METHOD_PROBE;
    const char *source = !screen ? "probe" : !wants_hwrt() ? "screen" :
                         !inst_.rt_scene.is_valid() ? "no_scene" : !ready ? "no_shader" :
                         tracing_method_ == RAYTRACE_EEVEE_METHOD_HARDWARE ? "hardware" :
                         !data_.hwrt_history_valid ? "hybrid_reset" : "hybrid";
    /* This reports dispatch eligibility, never claims all closures or pixels
     * used hardware. Only eligible lobes enter the RT queue. */
    std::fprintf(stderr,
                 "EEVEE_RT_TRACE sample=%d requested=%d active=%d route=%s "
                 "max_roughness=%.4f screen=%d planar=%d refract=%s textures=%d "
                 "compact=%d second=%d width=%d height=%d routed=%d\n",
                 data_.hwrt_sample, int(tracing_method_), data_.hwrt_mode, source,
                 double(data_.hwrt_max_roughness), int(screen),
                 int(screen && inst_.planar_probes.enabled()),
                 hardware_glass ? "clear_hwrt" :
                 screen && data_.trace_refraction ? "screen_probe" : "probe",
                 int(texture_reflections), int(compact), int(two), tracing_res.x, tracing_res.y,
                 int(route_active_));
  }

  auto &recon = rt_buffer.reconstruction;
  if (ready) {
    virtual_dummy_.ensure_2d(gpu::TextureFormat::UINT_32_32, int2(1), usage_rw);
  }
  const uint64_t guide_cost = 16u * uint64_t(pixels);
  const uint64_t full_area = uint64_t(extent.x) * extent.y;
  const uint64_t reserve = inst_.film.film_extra_weights() + full_area *
                           (48u + (hwrt::film_options().diagnostics ? 8u : 0u) +
                            (hwrt::film_options().audit ? 8u : 0u)) + 64u;
  recon.virtual_record = ready && inst_.is_hwrt_engine && has_active_closure &&
                         tracing_method_ == RAYTRACE_EEVEE_METHOD_HARDWARE &&
                         screen_radiance_back_tx == nullptr && inst_.lights.has_receiver_tokens() &&
                         inst_.film.temporal_geometry_requested() && recon.active && recon.temporal &&
                         inst_.is_viewport() && !inst_.is_viewport_image_render &&
                         resolution_scale <= 4 && tracing_res.x > 1 && tracing_res.y > 1 &&
                         hwrt::Options::flag("BLENDER_HWRT_VIRTUAL_HIT", true) &&
                         hwrt::Options::flag("BLENDER_HWRT_RIGID_MOTION", true) &&
                         guide_cost + reserve <= (uint64_t(hwrt::film_options().budget) << 20);
  recon.virtual_pair = false;
  if (recon.virtual_record) {
    bool changed = recon.virtual_scale != resolution_scale;
    for (Texture &guide : recon.virtual_hit) {
      changed |= guide.ensure_2d(gpu::TextureFormat::UINT_32_32, tracing_res, usage_rw);
      recon.virtual_record &= guide.is_valid();
    }
    if (recon.virtual_record) {
      const int next = 1 - recon.bank;
      recon.virtual_pair = !changed && recon.reuse && recon.last_draw == recon.virtual_stamp;
      recon.virtual_phase[next] = data_.trace_pixel_offset;
      recon.virtual_hit[next].clear(uint4(0u));
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
      recon.virtual_stamp = recon.last_draw + 1;
      recon.virtual_scale = resolution_scale;
      recon.virtual_bytes = guide_cost;
    }
  }
  if (!recon.virtual_record && (recon.virtual_bytes || recon.virtual_hit[0].is_valid() ||
                                recon.virtual_hit[1].is_valid())) {
    for (Texture &guide : recon.virtual_hit) {
      guide.free();
    }
    recon.virtual_scale = 0;
    recon.virtual_bytes = recon.virtual_stamp = 0;
  }
  const bool capture = recon.active && recon.nrd_full && !recon.nrd_failed &&
                       data_.hwrt_mode != 0 && has_active_closure;
  if (recon.active && recon.temporal) {
    recon.spec_input.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16,
                                     capture ? extent : int2(1), 2, usage_rw);
    if (capture && recon.spec_input.is_valid()) {
      recon.spec_input.clear(float4(0.0f));
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
    }
  }
  for (int i = 0; i < 3; i++) {
    result.closures[i] = trace(i, (closure_count > i), options, rt_buffer, render_view);
  }
  /* Capture one GGX lobe per receiver. Never sum independent closures into the same
   * history. The selected bin is the last GGX writer in the ordered trace passes. */
  /* The eight independent sensor positions must not integrate a sequence
   * of prefix estimates. Playback still owns one continuous NRD session. */
  const bool independent = capture && inst_.film.quality_output();
  const bool fresh = independent || recon.spec_stamp != recon.last_draw;
  if (capture && recon.spec_written &&
      recon.filter_nrd(inst_, render_view, recon.spec_input, recon.spec_session, 1, 0,
                       fresh)) {
    /* A provisional estimate belongs to this Film sample only. Do not
     * count it a second time inside RELAX when full feedback arrives. */
    recon.spec_stamp = cold && (seed_mode & 1) && data_.hwrt_max_roughness < 1.0f ?
                           0 : recon.last_draw + 1;
    if (film_policy.trace) {
      std::fprintf(stderr, "FilmFeedback sample=%d viewport=%d cold=%d seed=%d spec_reset=%d next=%llu\n",
                   data_.hwrt_sample, int(inst_.is_viewport()), int(cold), seed_mode, int(fresh || !recon.reuse),
                   static_cast<unsigned long long>(recon.spec_stamp));
    }
    rt_mark(inst_, "RT.SpecularPublish");
    PassSimple pass("NRD.Specular.Publish");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst_.shaders.static_shader_get(HWRT_NRD_RESOLVE));
    pass.bind_texture("ft_spec_tx", &recon.spec_input);
    pass.bind_image("ft_out0", &result.closures[0]);
    pass.bind_image("ft_out1", &result.closures[1]);
    pass.bind_image("ft_out2", &result.closures[2]);
    pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, render_view);
  }
  inst_.film.raster_clock("ssr");
  if (share_grid) {
    grid.merge_shared(inst_, BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS") != nullptr);
  }
  if (cache.table) {
    cache.resolve(inst_);
  }

  if (has_active_closure) {
    if (use_fast_gi_scan) {
      GPU_debug_group_begin("Fast GI");

      downsampled_in_radiance_tx_.ensure_2d(
          gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, tracing_res_fast_gi, usage_rw, nullptr, 4);
      downsampled_in_normal_tx_.ensure_2d(
          gpu::TextureFormat::UNORM_10_10_10_2, tracing_res_fast_gi, usage_rw, nullptr, 4);

      downsampled_in_radiance_tx_.ensure_mip_views();
      downsampled_in_normal_tx_.ensure_mip_views();

      for (int i : IndexRange(4)) {
        downsampled_in_radiance_tx_ptr_[i] = downsampled_in_radiance_tx_.mip_view(i);
        downsampled_in_normal_tx_ptr_[i] = downsampled_in_normal_tx_.mip_view(i);
      }

      fast_gi_radiance_tx_[0].acquire_2d(
          tracing_res_fast_gi, gpu::TextureFormat::SFLOAT_16_16_16_16, usage_rw);
      fast_gi_radiance_denoised_tx_[0].acquire_2d(
          tracing_res_fast_gi, gpu::TextureFormat::SFLOAT_16_16_16_16, usage_rw);
      for (int i : IndexRange(1, 3)) {
        fast_gi_radiance_tx_[i].acquire_2d(
            tracing_res_fast_gi, gpu::TextureFormat::UNORM_8_8_8_8, usage_rw);
        fast_gi_radiance_denoised_tx_[i].acquire_2d(
            tracing_res_fast_gi, gpu::TextureFormat::UNORM_8_8_8_8, usage_rw);
      }
      for (int i : IndexRange(3)) {
        fast_gi_scan_output_tx_[i] = result.closures[i];
      }
      if (fast_gi_visibility_tx_.ensure_2d(
              gpu::TextureFormat::SFLOAT_16, inst_.film.render_extent_get(), usage_rw))
      {
        fast_gi_visibility_tx_.clear(float4(1.0f));
      }

      fast_gi_tracing_dispatch_buf_.clear_to_zero();
      fast_gi_denoise_dispatch_buf_.clear_to_zero();
      inst_.manager->submit(fast_gi_schedule_ps_);

      inst_.manager->submit(fast_gi_setup_ps_, render_view);
      inst_.manager->submit(fast_gi_scan_ps_, render_view);
      inst_.manager->submit(fast_gi_denoise_ps_, render_view);
      inst_.manager->submit(fast_gi_resolve_ps_, render_view);

      for (int i : IndexRange(4)) {
        fast_gi_radiance_tx_[i].release();
        fast_gi_radiance_denoised_tx_[i].release();
      }

      GPU_debug_group_end();
    }
  }

  GPU_debug_group_end();

  inst_.film.raster_clock("fastgi");
  rt_buffer.history_persmat = render_view.persmat();

  return result;
}

/* Record after scene sync. The TLAS can change even when the render extent is unchanged. */
void RayTraceModule::trace_hardware(View &view,
                                    const int2 tracing_res,
                                    RayTraceBuffer &rt_buffer)
{
  auto &cache = rt_buffer.reflected_cache;
  auto &grid = rt_buffer.diffuse_history;
  const bool use_grid = (data_.hwrt_options & 512) != 0;
  const bool diagnostic = BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS") != nullptr;
  const bool compact = (data_.hwrt_options & 1) != 0;
  const bool two = data_.hwrt_queue_limit > 0;
  const auto publish = GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND |
                       GPU_BARRIER_SHADER_IMAGE_ACCESS;
  if (!route_active_) {
    hwrt_pixels_.resize(compact ? int64_t(tracing_res.x) * tracing_res.y : 1);
  }
  const bool audit_hits = data_.hwrt_queue_limit < 0;
  const int64_t audit_size = int64_t(tracing_res.x) * tracing_res.y;
  const bool materials = (uint(data_.hwrt_options) & 0x80000000u) != 0u;
  const int64_t prefix = two ? 2 * data_.hwrt_queue_limit :
                               audit_hits ? std::max<int64_t>(audit_size, 2) : 2;
  hwrt_secondary_.resize(prefix + (materials ? (two ? 2 : 1) * audit_size : 0));
  if (audit_hits || materials) {
    hwrt_secondary_.clear_to_zero();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  if (compact && !route_active_) {
    hwrt_dispatch_.clear_to_zero();
    PassSimple &pass = hwrt_compact_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(RAY_HWRT_COMPACT));
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_ssbo("pixel_buf", &hwrt_pixels_);
    pass.bind_ssbo("out_cmd", &hwrt_dispatch_);
    pass.bind_image("ray_time_img", &ray_time_tx_);
    pass.dispatch(raytrace_tracing_dispatch_buf_);
    pass.barrier(publish);
    rt_mark(inst_, "RT.Queue");
    inst_.manager->submit(pass, view);
  }
  if (inst_.is_hwrt_engine) { inst_.film.raster_clock("reflection_setup"); }
  if (two) {
    hwrt_secondary_dispatch_.clear_to_zero();
  }
  for (int bounce : IndexRange(two ? 2 : 1)) {
    const bool second = bounce == 1;
    rt_mark(inst_, second ? "RT.Second" : data_.closure_index == 0 ? "RT.Hit0" :
                          data_.closure_index == 1 ? "RT.Hit1" : "RT.Hit2");
    PassSimple &pass = second ? hwrt_second_ps_ : hwrt_first_ps_;
    pass.init();
    const bool cached = cache.table && !second;
    const bool query_grid = use_grid && (!second || grid.grid_mode >= 9);
    gpu::Shader *sh = inst_.shaders.static_shader_get(
        query_grid ? HWRT_REFLECTION_GRID :
        cached ? HWRT_REFLECTION_CACHED :
                 (inst_.is_hwrt_engine ? HWRT_REFLECTION : RAY_HWRT_TRACE));
    pass.specialize_constant(sh, "second", second);
    static const bool variants = hwrt::Options::flag("BLENDER_HWRT_SPECIALIZE", true);
    pass.specialize_constant(sh, "rt_object_lights",
                             !inst_.is_hwrt_engine || !variants || data_.hwrt_lights != 0);
    static const bool extra_tail = hwrt::Options::flag("BLENDER_HWRT_MIRROR_TAIL", true);
    pass.specialize_constant(sh, "rt_mirror_tail",
                             inst_.is_hwrt_engine && extra_tail && !second &&
                             (data_.hwrt_options & 64) != 0 &&
                             inst_.scene->hwrt.debug_mode == 0 &&
                             inst_.scene->hwrt.cache_mode == 13);
    pass.shader_set(sh);
    inst_.rt_scene.bind_resources(pass);
    inst_.rt_scene.bind_textures(pass);
    inst_.sphere_probes.bind_hwrt_world(pass);
    pass.bind_ubo("hit_sun_buf", &inst_.world.sunlight);
    const bool raw_sky = inst_.full_gi_environment() && !(inst_.scene->hwrt.gi_features & 16);
    pass.push_constant("hit_sun_limit", (raw_sky || inst_.world.has_volume_absorption()) ?
                                            0.0f : inst_.world.sun_threshold());
    if (inst_.ddgi) {
      pass.bind_resources(*inst_.ddgi);
    }
    pass.bind_resources(inst_.uniform_data);
    if (query_grid) {
      /* The second queue has no unique screen-space candidate index. Query only. */
      grid.bind_shared(pass, second ? -1 : data_.closure_index, diagnostic);
    }
    else if (cached) {
      /* The reflection shader uses its own sequence. Reuse the unused sampling binding. */
      cache.bind(pass);
      pass.push_constant("cache_spacing", cache.spacing);
    }
    pass.push_constant("rt_probe_phase", inst_.sampling.rng_get(SAMPLING_LIGHTPROBE));
    const bool film_transport = inst_.is_hwrt_engine && inst_.scene->hwrt.gi_samples == 1 &&
                                inst_.scene->hwrt.debug_mode == 0 && (data_.hwrt_options & 64) &&
                                !inst_.film.dlss_enabled() &&
                                !ELEM(inst_.scene->hwrt.cache_mode, 10, 15, 17) &&
                                hwrt::Options::flag("BLENDER_HWRT_MIRROR_LATTICE", false);
    const int phase = 1 + int(inst_.sampling.film_index() & 65535u);
    const bool moving = inst_.is_viewport() && inst_.is_playback &&
                        inst_.sampling.interactive_mode();
    pass.push_constant("reflected_phase",
                       film_transport ? (moving ? phase : inst_.film.quality_output() ? -phase : 0) :
                                        0);
    pass.bind_resources(inst_.volume_probes);
    pass.bind_resources(inst_.sphere_probes);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
    pass.bind_image("ray_data_img", &ray_data_tx_);
    pass.bind_texture("first_segment_tx", query_grid && !second && grid.segment_sites ?
                                              grid.segment_sites : spec_capture_dummy_.gpu_texture());
    pass.bind_image("ray_time_img", &ray_time_tx_);
    pass.bind_image("ray_radiance_img", &ray_radiance_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_tracing_tiles_buf_);
    pass.bind_image("reflected_raw_img", &reflected_raw_);
    auto &recon = rt_buffer.reconstruction;
    if (recon.virtual_record) {
      inst_.lights.bind_receiver_tokens(pass);
      pass.bind_image("virtual_hit_img", &recon.virtual_hit[1 - recon.bank]);
    }
    else {
      pass.bind_ssbo("u_receivers", &inst_.rt_scene.instance_buf());
      pass.bind_image("virtual_hit_img", &virtual_dummy_);
    }
    pass.bind_ssbo("pixel_buf", &hwrt_pixels_);
    pass.bind_ssbo("bounce_buf", &hwrt_secondary_);
    pass.bind_ssbo("in_cmd", second ? &hwrt_secondary_dispatch_ : &hwrt_dispatch_);
    pass.bind_ssbo("out_cmd", second ? &hwrt_dispatch_ : &hwrt_secondary_dispatch_);
    pass.dispatch(second ? hwrt_secondary_dispatch_ :
                           (compact ? hwrt_dispatch_ : raytrace_tracing_dispatch_buf_));
    pass.barrier(publish);
    inst_.manager->submit(pass, view);
    if (inst_.is_hwrt_engine) { inst_.film.raster_clock(second ? "reflection_bounce" : "reflection_trace"); }
  }

  if (audit_hits || materials) {
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
    hwrt_secondary_.read();
    if (materials) {
      for (int bounce = 0; bounce <= int(two); ++bounce) {
        inst_.rt_scene.report_hit_materials(
            hwrt_secondary_.as_span().slice(prefix + bounce * audit_size, audit_size),
            data_.closure_index, bounce + 1, tracing_res, data_.trace_pixel_scale,
            data_.trace_pixel_offset);
      }
    }
  }
  if (audit_hits) {
    const Span<uint4> ids = hwrt_secondary_.as_span().take_front(audit_size);
    int rays = 0, hits = 0, invalid = 0;
    Vector<uint> object_ids;
    object_ids.reserve(ids.size());
    for (const uint4 &v : ids) {
      object_ids.append(v.x);
      rays += int(v.w != 0);
      hits += int(v.x != 0);
      invalid += int(v.x > uint(data_.hwrt_instances));
    }
    const size_t bytes = sizeof(uint4) * ids.size();
    const auto *raw = reinterpret_cast<const unsigned char *>(ids.data());
    std::fprintf(stderr,
                 "EEVEE_RT_HITS frame=%d sample=%d bin=%d rays=%d hits=%d invalid=%d "
                 "objects=%08x id=%08x%08x\n",
                 inst_.scene->r.cfra, data_.hwrt_sample, data_.closure_index, rays, hits, invalid,
                 BLI_hash_mm2(reinterpret_cast<const unsigned char *>(object_ids.data()),
                              sizeof(uint) * ids.size(), 91u),
                 BLI_hash_mm2(raw, bytes, 71u), BLI_hash_mm2(raw, bytes, 967u));
  }
  /* Opt-in validation only. Never synchronize or read the queues while benchmarking. */
  static const bool inspect = BLI_getenv("BLENDER_EEVEE_HWRT_COUNTS") != nullptr;
  if (inspect && (compact || two)) {
    uint4 first(0u), secondary(0u);
    if (compact) {
      GPU_storagebuf_read(hwrt_dispatch_, &first);
    }
    if (two) {
      GPU_storagebuf_read(hwrt_secondary_dispatch_, &secondary);
    }
    std::fprintf(stderr,
                 "HWRTQueue sample=%d bin=%d primary=%u groups=%u secondary=%u groups2=%u\n",
                 data_.hwrt_sample, data_.closure_index, first.w, first.x, secondary.w, secondary.x);
    if (inst_.is_hwrt_engine) {
      const uint accepted = std::min(secondary.w, uint(data_.hwrt_queue_limit));
      std::fprintf(stderr,
                   "HWRTSecondary accepted=%u overflow=%u limit=%d\n",
                   accepted,
                   secondary.w - accepted,
                   data_.hwrt_queue_limit);
    }
  }
}

RayTraceResultTexture RayTraceModule::trace(int closure_index,
                                            bool active_layer,
                                            RaytraceEEVEE options,
                                            RayTraceBuffer &rt_buffer,
                                            View &render_view)
{
  RayTraceBuffer::DenoiseBuffer *denoise_buf = &rt_buffer.closures[closure_index];

  if (!active_layer) {
    denoise_buf->release_features();
    /* Early out. Release persistent buffers. Still acquire one dummy resource for validation. */
    denoise_buf->denoised_spatial_tx.acquire_2d(int2(1),
                                                gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT);
    denoise_buf->radiance_history_tx.release();
    denoise_buf->variance_history_tx.release();
    denoise_buf->tilemask_history_tx.free();
    return {denoise_buf->denoised_spatial_tx};
  }

  const int resolution_scale = max_ii(1, power_of_2_max_i(options.resolution_scale));

  const int2 extent = inst_.film.render_extent_get();
  const int2 tracing_res = math::divide_ceil(extent, int2(resolution_scale));

  renderbuf_depth_view_ = inst_.render_buffers.depth_tx;

  const bool use_denoise = (options.flag & RAYTRACE_EEVEE_USE_DENOISE);
  /* RR still needs the sparse-ray gather and specular hit distance. */
  const bool rr = inst_.film.ray_reconstruction();
  const bool use_spatial_denoise = rr || ((options.denoise_stages & RAYTRACE_EEVEE_DENOISE_SPATIAL) &&
                                          use_denoise);
  auto &r = rt_buffer.reconstruction;
  const bool sdk_capture = inst_.is_hwrt_engine && extent.x > 1 && r.active && r.temporal &&
                           r.nrd_full &&
                           !r.nrd_failed && !rr && use_spatial_denoise &&
                           (options.denoise_stages & RAYTRACE_EEVEE_DENOISE_TEMPORAL) &&
                           r.spec_input.is_valid() && r.spec_input.size().xy() == extent &&
                           data_.hwrt_mode != 0 && !(data_.hwrt_options & 4);
  /* Independent sensor positions have no valid radiance history. Capture
   * the last GGX directly in the gather. The normal output is complete
   * even when the external denoiser rejects the submission. */
  const bool direct_capture = sdk_capture && inst_.film.quality_output() &&
                              hwrt::film_options().independent;
  modern_gather_ = sdk_capture && hwrt::film_options().modern_gather;
  spec_capture_dummy_.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), 2,
                                      GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE);
  spec_capture_tx_ = direct_capture ? r.spec_input.gpu_texture() : spec_capture_dummy_.gpu_texture();
  rt_buffer.reconstruction.spec_written |= direct_capture;
  /* With reflected diffuse transport, clamping a running history to the current
   * neighborhood clips rare bright samples twice. Let progressive Film integrate
   * the spatial estimates. Retain temporal rejection for interactive motion. */
  const bool progressive_gather = !(rt_buffer.reconstruction.active &&
                                    rt_buffer.reconstruction.nrd_full) &&
                                  (data_.hwrt_options & 64) != 0 &&
                                  !(inst_.is_viewport() && inst_.sampling.interactive_mode());
  const bool use_temporal_denoise = !rr && !direct_capture &&
                                    (options.denoise_stages & RAYTRACE_EEVEE_DENOISE_TEMPORAL) &&
                                    use_spatial_denoise && !progressive_gather &&
                                    !(inst_.is_hwrt_engine && inst_.is_viewport() &&
                                      !hwrt::film_options().light_history);
  const bool use_bilateral_denoise = (options.denoise_stages & RAYTRACE_EEVEE_DENOISE_BILATERAL) &&
                                     use_temporal_denoise && !inst_.film.raster_fast();

  eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

  GPU_debug_group_begin("Raytracing");

  data_.thickness = options.screen_trace_thickness;
  data_.quality = 1.0f - 0.95f * options.screen_trace_quality;

  float roughness_mask_start = options.trace_max_roughness;
  float roughness_mask_fade = 0.2f;
  data_.roughness_mask_scale = 1.0 / roughness_mask_fade;
  data_.roughness_mask_bias = data_.roughness_mask_scale * roughness_mask_start;

  data_.trace_pixel_scale = resolution_scale;
  data_.trace_pixel_offset = int2(reflection_offset(inst_, resolution_scale));
  data_.denoise_history_persmat = denoise_buf->history_persmat;
  data_.full_resolution = extent;
  data_.full_resolution_inv = 1.0f / float2(extent);
  /* Filter each independent film sample once. Interactive motion keeps its reprojected
   * history. Never feed a filtered film average back into the ray history. */
  const bool split = !rr && inst_.is_hwrt_engine && progressive_gather && use_spatial_denoise &&
                     !(options.denoise_stages & RAYTRACE_EEVEE_SKIP_REFLECTED_FILTER) &&
                     !(data_.hwrt_options & 4);
  data_.split_reflection = int(split);
  /* Split samples carry an independent diffuse sum. With RELAX the
   * signal is unsplit. Preserve near-mirror energy before the SDK filter,
   * never change a ray distribution, RR input or legacy EEVEE closure. */
  const auto &reconstruction = rt_buffer.reconstruction;
  const bool relax = reconstruction.active && reconstruction.nrd_full &&
                     !reconstruction.nrd_failed && !rr && use_spatial_denoise &&
                     (data_.hwrt_options & 4) == 0;
  data_.hwrt_options &= ~2048;
  if (inst_.is_hwrt_engine && (data_.hwrt_options & 64) != 0 &&
      (relax || (split && hwrt::options().stage >= 3)) &&
      hwrt::Options::flag("BLENDER_HWRT_MIRROR_LINEAR", true))
  {
    data_.hwrt_options |= 2048;
  }
  data_.skip_denoise = !use_spatial_denoise;
  data_.closure_index = closure_index;
  inst_.uniform_data.raytrace.push_update();

  /* Ray setup. */
  raytrace_tracing_dispatch_buf_.clear_to_zero();
  raytrace_denoise_dispatch_buf_.clear_to_zero();
  rt_mark(inst_, "RT.Compact");
  inst_.manager->submit(tile_compact_ps_);

  {
    /* Tracing rays. */
    ray_data_tx_.acquire_2d(tracing_res, gpu::TextureFormat::SFLOAT_16_16_16_16);
    ray_time_tx_.acquire_2d(tracing_res, gpu::TextureFormat::RAYTRACE_RAYTIME_FORMAT);
    ray_radiance_tx_.acquire_2d(tracing_res, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT);

    reflected_raw_.acquire_2d(split ? tracing_res : int2(1),
                              gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    reflected_spatial_.acquire_2d(split ? extent : int2(1),
                                  gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    if (split) {
      /* Screen/planar hits and inactive pixels have no hardware indirect signal. */
      reflected_raw_.clear(float4(0.0f));
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    }
    if (route_active_) {
      hwrt_dispatch_.clear_to_zero();
      residual_dispatch_.clear_to_zero();
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
      rt_mark(inst_, "RT.Route");
      inst_.manager->submit(route_ps_, render_view);
    }
    else {
      rt_mark(inst_, "RT.Generate");
      inst_.manager->submit(generate_ps_, render_view);
    }
    if (tracing_method_ != RAYTRACE_EEVEE_METHOD_PROBE) {
      if (inst_.planar_probes.enabled()) {
        inst_.manager->submit(trace_planar_ps_, render_view);
      }
      rt_mark(inst_, "RT.Screen");
      inst_.manager->submit(route_active_ ? residual_screen_ps_ : trace_screen_ps_, render_view);
      if (data_.hwrt_mode != 0) {
        trace_hardware(render_view, tracing_res, rt_buffer);
      }
    }
    else {
      inst_.manager->submit(trace_fallback_ps_, render_view);
    }
  }

  RayTraceResultTexture result;

  /* Spatial denoise pass is required to resolve at least one ray per pixel. */
  {
    denoise_buf->denoised_spatial_tx.acquire_2d(extent,
                                                gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT);
    hit_variance_tx_.acquire_2d((use_temporal_denoise || split) ? extent : int2(1),
                                gpu::TextureFormat::RAYTRACE_VARIANCE_FORMAT);
    hit_depth_tx_.acquire_2d((use_temporal_denoise || split) ? extent : int2(1),
                             gpu::TextureFormat::SFLOAT_32);
    denoised_spatial_tx_ = denoise_buf->denoised_spatial_tx;

    /* The ray distance is now sampled, including on the unsplit path. */
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
    rt_mark(inst_, direct_capture ? "RT.GatherCapture" : "RT.Gather");
    inst_.manager->submit(denoise_spatial_ps_, render_view);
    if (inst_.is_hwrt_engine) { inst_.film.raster_clock("reflection_spatial"); }

    result = {denoise_buf->denoised_spatial_tx};
  }

  ray_data_tx_.release();
  ray_time_tx_.release();
  ray_radiance_tx_.release();
  reflected_raw_.release();
  if (split) {
    denoise_buf->denoised_bilateral_tx.acquire_2d(
        extent, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    PassSimple pass("HWRT.Reflection.Resolve");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    gpu::Shader *sh = inst_.shaders.static_shader_get(HWRT_REFLECTION_RESOLVE);
    pass.specialize_constant(sh, "closure_index", &data_.closure_index);
    pass.shader_set(sh);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
    pass.bind_image("resolved_img", &denoise_buf->denoised_bilateral_tx);
    pass.bind_image("total_img", &denoise_buf->denoised_spatial_tx);
    pass.bind_image("reflected_img", &reflected_spatial_);
    pass.bind_image("variance_img", &hit_variance_tx_);
    pass.bind_image("distance_img", &hit_depth_tx_);
    pass.bind_image("tile_mask_img", &tile_raytrace_denoise_tx_);
    pass.bind_ssbo("tiles_coord_buf", &raytrace_denoise_tiles_buf_);
    pass.dispatch(raytrace_denoise_dispatch_buf_);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, render_view);
    denoise_buf->denoised_spatial_tx.release();
    result = {denoise_buf->denoised_bilateral_tx};
  }
  reflected_spatial_.release();

  auto &u = rt_buffer.reconstruction;
  gpu::Shader *guided = nullptr;
  bool new_features = false;
  const bool unified = inst_.use_rt_reconstruction() && data_.hwrt_mode != 0;
  const bool guided_film = inst_.film.temporal_geometry_requested();
  if (use_temporal_denoise && inst_.is_hwrt_engine && (unified || guided_film) &&
      hwrt::film_options().guided && u.active && u.temporal && u.size == extent)
  {
    const uint64_t d = uint64_t(inst_.film.get_data().extent.x) * inst_.film.get_data().extent.y;
    const uint64_t pixels = uint64_t(extent.x) * extent.y;
    /* Include metadata, optional diagnostic, snapshot, coverage and all earlier
     * closure slots when testing the experiment's budget. */
    const uint64_t maximum = inst_.film.film_extra_weights() + u.virtual_bytes +
                             d * (16 + (hwrt::film_options().diagnostics ? 8 : 0) +
                                  (hwrt::film_options().audit ? 8 : 0)) +
                             pixels * (4 + 8 * (closure_index + 1)) + 32;
    /* Non-Film viewport mode reserved its three hit guides in Reconstruction::begin. */
    if ((unified && !guided_film) || maximum <= (uint64_t(hwrt::film_options().budget) << 20)) {
      guided = inst_.shaders.static_shader_get(HWRT_FILM_REFLECT);
    }
    if (!u.spec_input.is_valid()) {
      guided = nullptr;
    }
    if (guided) {
      for (Texture &tex : denoise_buf->hit_features) {
        new_features |= tex.ensure_2d(gpu::TextureFormat::SFLOAT_16_16, extent, usage_rw);
        if (!tex.is_valid()) {
          guided = nullptr;
          break;
        }
      }
    }
  }
  if (!guided && denoise_buf->guided) {
    denoise_buf->valid_history = false;
  }
  if (!guided && (denoise_buf->guided || new_features)) {
    denoise_buf->release_features();
  }

  if (use_temporal_denoise) {
    denoise_buf->denoised_temporal_tx.acquire_2d(
        extent, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);

    int2 variance_size = use_bilateral_denoise ? extent : int2(1);
    gpu::TextureFormat variance_format = gpu::TextureFormat::RAYTRACE_VARIANCE_FORMAT;

    denoise_variance_tx_.acquire_2d(variance_size, variance_format, usage_rw);
    denoise_buf->variance_history_tx.acquire_2d(variance_size, variance_format, usage_rw);

    denoise_buf->tilemask_history_tx.ensure_2d_array(gpu::TextureFormat::RAYTRACE_TILEMASK_FORMAT,
                                                     tile_raytrace_denoise_tx_.size().xy(),
                                                     tile_raytrace_denoise_tx_.size().z,
                                                     usage_rw);

    if (denoise_buf->radiance_history_tx.acquire_2d(
            extent, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw) ||
        denoise_buf->valid_history == false)
    {
      /* If viewport resolution changes, do not try to use history. */
      denoise_buf->tilemask_history_tx.clear(uint4(0u));
    }

    radiance_history_tx_ = denoise_buf->radiance_history_tx;
    variance_history_tx_ = denoise_buf->variance_history_tx;
    tilemask_history_tx_ = denoise_buf->tilemask_history_tx;
    denoised_temporal_tx_ = denoise_buf->denoised_temporal_tx;

    if (guided) {
      const bool ready = u.reuse && !u.local_change && !new_features &&
                         denoise_buf->valid_history && denoise_buf->guided &&
                         denoise_buf->hit_stamp == u.last_draw;
      PassSimple pass("HWRT.Film.Reflection");
      pass.init();
      pass.specialize_constant(guided, "closure_index", &data_.closure_index);
      pass.shader_set(guided);
      pass.bind_resources(inst_.uniform_data);
      pass.bind_texture("radiance_history_tx", &radiance_history_tx_);
      pass.bind_texture("variance_history_tx", &variance_history_tx_);
      pass.bind_texture("tilemask_history_tx", &tilemask_history_tx_);
      pass.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
      pass.bind_image("hit_depth_img", &hit_depth_tx_);
      pass.bind_image("in_radiance_img", &denoised_spatial_tx_);
      pass.bind_image("out_radiance_img", &denoised_temporal_tx_);
      pass.bind_image("in_variance_img", &hit_variance_tx_);
      pass.bind_image("out_variance_img", &denoise_variance_tx_);
      pass.bind_image("tile_mask_img", &tile_raytrace_denoise_tx_);
      pass.bind_ssbo("tiles_coord_buf", &raytrace_denoise_tiles_buf_);
      pass.bind_resources(inst_.gbuffer);
      pass.bind_texture("ft_ray_links", &u.links);
      pass.bind_texture("ft_ray_geom", &u.geometry[1 - u.bank]);
      pass.bind_texture("ft_ray_old", &u.geometry[u.bank]);
      pass.bind_texture("ft_ray_features", &denoise_buf->hit_features[u.bank]);
      pass.bind_texture("ft_hit_now", u.virtual_pair ? &u.virtual_hit[1 - u.bank] : &u.links);
      pass.bind_texture("ft_hit_old", u.virtual_pair ? &u.virtual_hit[u.bank] : &u.links);
      pass.push_constant("ft_hit_offset", u.virtual_phase[u.bank]);
      const bool fixed_view = u.reuse && !u.local_change && !inst_.is_transforming &&
                              !inst_.velocity.camera_has_motion() && inst_.is_playback;
      pass.push_constant("ft_hit_pair", u.virtual_pair && !fixed_view);
      pass.bind_image("ft_ray_next", &denoise_buf->hit_features[1 - u.bank]);
      const bool capture = u.nrd_full && !u.nrd_failed && unified && u.spec_input.is_valid() &&
                           GPU_texture_width(u.spec_input) == extent.x && GPU_texture_height(u.spec_input) == extent.y;
      pass.bind_image("ft_spec_img", &u.spec_input);
      pass.push_constant("ft_capture", capture);
      static const bool sole_owner = hwrt::Options::flag("BLENDER_HWRT_FILM_SOLE_GGX", true);
      pass.push_constant("ft_direct_spec", capture && sole_owner);
      u.spec_written |= capture;
      pass.push_constant("ft_ray_valid", ready);
      pass.push_constant("ft_ray_variance", use_bilateral_denoise);
      pass.push_constant("ft_ray_perspective", render_view.is_persp());
      pass.push_constant("ft_ray_stabilize", unified && u.nrd_active);
      pass.dispatch(raytrace_denoise_dispatch_buf_);
      pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
      inst_.manager->submit(pass, render_view);
      denoise_buf->hit_stamp = u.last_draw + 1;
      denoise_buf->guided = true;
      if (hwrt::film_options().trace || hwrt::options().stats) {
        std::fprintf(stderr, "FilmReflection clock=%llu bin=%d reuse=%d perspective=%d bytes=%llu\n",
                     (unsigned long long)(u.last_draw + 1), closure_index, int(ready),
                     int(render_view.is_persp()), 8ull * extent.x * extent.y);
      }
    }
    else {
      inst_.manager->submit(denoise_temporal_ps_, render_view);
    }

    /* Save view-projection matrix for next reprojection. */
    denoise_buf->history_persmat = render_view.persmat();
    /* Radiance will be swapped with history in #RayTraceResult::release().
     * Variance is swapped with history after bilateral denoise.
     * It keeps data-flow easier to follow. */
    result = {denoise_buf->denoised_temporal_tx, denoise_buf->radiance_history_tx};
    /* Not referenced by result anymore. */
    denoise_buf->denoised_spatial_tx.release();

    GPU_texture_copy(denoise_buf->tilemask_history_tx, tile_raytrace_denoise_tx_);
  }

  /* Only use history buffer for the next frame if temporal denoise was used by the current one. */
  denoise_buf->valid_history = use_temporal_denoise;

  hit_variance_tx_.release();
  hit_depth_tx_.release();

  if (use_bilateral_denoise) {
    denoise_buf->denoised_bilateral_tx.acquire_2d(
        extent, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    denoised_bilateral_tx_ = denoise_buf->denoised_bilateral_tx;

    rt_mark(inst_, "RT.Bilateral");
    inst_.manager->submit(denoise_bilateral_ps_, render_view);

    /* Swap after last use, retain history buffers until next cycle. */
    TextureFromPool::swap(denoise_buf->denoised_temporal_tx, denoise_buf->radiance_history_tx);
    TextureFromPool::swap(denoise_variance_tx_, denoise_buf->variance_history_tx);
    denoise_buf->radiance_history_tx.retain();
    denoise_buf->variance_history_tx.retain();

    result = {denoise_buf->denoised_bilateral_tx};
    /* Not referenced by result anymore. */
    denoise_buf->denoised_temporal_tx.release();
  }
  else if (use_temporal_denoise) {
    /* Not referenced by result anymore. */
    denoise_buf->variance_history_tx.retain();
  }

  denoise_variance_tx_.release();

  GPU_debug_group_end();

  return result;
}

RayTraceResult RayTraceModule::alloc_only(RayTraceBuffer &rt_buffer)
{
  const int2 extent = inst_.film.render_extent_get();
  eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

  RayTraceResult result;
  for (int i = 0; i < 3; i++) {
    RayTraceBuffer::DenoiseBuffer *denoise_buf = &rt_buffer.closures[i];
    denoise_buf->denoised_bilateral_tx.acquire_2d(
        extent, gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    result.closures[i] = {denoise_buf->denoised_bilateral_tx};
  }
  return result;
}

RayTraceResult RayTraceModule::alloc_dummy(RayTraceBuffer &rt_buffer)
{
  eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

  RayTraceResult result;
  for (int i = 0; i < 3; i++) {
    RayTraceBuffer::DenoiseBuffer *denoise_buf = &rt_buffer.closures[i];
    denoise_buf->denoised_bilateral_tx.acquire_2d(
        int2(1), gpu::TextureFormat::RAYTRACE_RADIANCE_FORMAT, usage_rw);
    result.closures[i] = {denoise_buf->denoised_bilateral_tx};
  }
  return result;
}
/** \} */

}  // namespace blender::eevee
