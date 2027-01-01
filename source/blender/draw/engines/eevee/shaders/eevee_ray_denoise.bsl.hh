/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Ray-tracing denoising pipeline.
 *
 * Following "Stochastic All The Things: Raytracing in Hybrid Real-Time Rendering"
 * by Tomasz Stachowiak
 * https://www.ea.com/seed/news/seed-dd18-presentation-slides-raytracing
 */

#pragma once

#include "draw_math_geom.bsl.hh"
#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_filter.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "gpu_shader_codegen_lib.glsl"
#include "gpu_shader_math_matrix_transform.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"
#include "gpu_shader_utildefines.bsl.hh"

namespace eevee::raytracing::denoise {

float4 bilinear_weights_from_subpixel_coord(float2 co)
{
  /* From top left in clockwise order. */
  float4 weights;
  weights.x = (1.0f - co.x) * co.y;
  weights.y = co.x * co.y;
  weights.z = co.x * (1.0f - co.y);
  weights.w = (1.0f - co.x) * (1.0f - co.y);
  return weights;
}

struct TileBuffer {
  [[storage(4, read)]] uint (&tiles_coord_buf)[];

  uint2 tile_coord(uint tile_id)
  {
    return unpackUvec2x16(tiles_coord_buf[tile_id]);
  }
};

struct DenoiseSpatial {
  [[specialization_constant(2)]] int raytrace_resolution_scale;
  [[specialization_constant(false)]] bool skip_denoise;
  [[specialization_constant(0)]] int closure_index;

  [[sampler(3)]] sampler2DDepth depth_tx;

  [[image(0, read, SFLOAT_16_16_16_16)]] image2D ray_data_img;
  [[sampler(6)]] sampler2D spatial_time_tx;
  [[image(1, write, SFLOAT_16_16_16_16)]] image2DArray spatial_spec_img;
  [[push_constant]] const bool modern_gather;
  [[shared]] uint empty_halo[9];
  [[image(2, read, RAYTRACE_RADIANCE_FORMAT)]] image2D ray_radiance_img;

  [[image(3, write, RAYTRACE_RADIANCE_FORMAT)]] image2D out_radiance_img;
  [[image(4, write, RAYTRACE_VARIANCE_FORMAT)]] image2D out_variance_img;

  [[image(5, write, SFLOAT_32)]] image2D out_hit_depth_img;
  [[image(6, write, SFLOAT_32)]] image2D rr_distance_img;
  [[push_constant]] const bool rr_write;
  [[sampler(4)]] sampler2D reflected_raw_tx;
  [[image(7, write, RAYTRACE_RADIANCE_FORMAT)]] image2D reflected_spatial_img;

  [[sampler(5)]] usampler2DArray rr_tiles_tx;
  [[sampler(1)]] sampler2D clear_depth_tx;
  /* Slot 2 belongs to UtilityTexture (blue noise array). */
  [[sampler(7)]] sampler2D clear_color_tx;
  [[push_constant]] const bool clear_resolve;

  [[resource_table]] TileBuffer tiles;

  void capture(int2 p, ClosureUndetermined cl, float3 value, float distance)
  {
    if (imageSize(spatial_spec_img).x > 1 &&
        cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID)
    {
      float t = (distance > 0.0f && distance < 65000.0f) ? distance : 65000.0f;
      float rough = saturate(to_closure_reflection(cl).roughness);
      imageStore(spatial_spec_img, int3(p, 0), float4(colorspace::safe_color(value), t));
      imageStore(spatial_spec_img, int3(p, 1),
                 float4(ddgi::oct_encode(cl.N), rough, float(closure_index + 1)));
    }
  }

  /* Tag pixel radiance as invalid. */
  void invalid_pixel_write(int2 texel)
  {
    imageStoreFast(out_radiance_img, texel, float4(FLT_11_11_10_MAX, 0.0f));
    if (all(lessThan(texel, imageSize(out_hit_depth_img)))) {
      imageStoreFast(out_variance_img, texel, float4(0.0f));
      imageStoreFast(out_hit_depth_img, texel, float4(0.0f));
    }
  }

  /* Used for bilateral sampling. */
  float sample_weight_get([[resource_table]] const gbuffer::Reader &reader,
                          [[resource_table]] const Uniform &uni,
                          ViewMatrices view,
                          float3 center_N,
                          float3 center_P,
                          int2 sample_texel) const
  {
    int2 sample_texel_fullres = sample_texel * uni.raytrace_buf.trace_pixel_scale +
                                uni.raytrace_buf.trace_pixel_offset;

    if (!in_texture_range(sample_texel_fullres, depth_tx)) {
      return 0.0f;
    }
    float sample_depth = texelFetch(depth_tx, sample_texel_fullres, 0).r;

    float2 sample_uv = float2(sample_texel_fullres) * uni.raytrace_buf.full_resolution_inv;
    float3 sample_N = reader.read_bin(sample_texel_fullres, closure_index).N;
    float3 sample_P = view.point_screen_to_world(float3(sample_uv, sample_depth));

    /* TODO(fclem): Scene parameter. 10000.0f is dependent on scene scale. */
    float depth_weight = filters::planar_weight(center_N, center_P, sample_P, 10000.0f);
    float normal_weight = filters::angle_weight(center_N, sample_N);
    /* Some pixels might have no correct weight (depth & normal weights being very small).
     * To avoid them have invalid energy (because of float precision),
     * we weight all valid samples by a very small amount. */
    float epsilon_weight = 1e-4f;

    return max(epsilon_weight, depth_weight * normal_weight);
  }
};

void transmission_thickness_amend_closure(ClosureUndetermined &cl, float3 &V, Thickness thickness)
{
  switch (cl.type) {
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
      bxdf_ggx_context_amend_transmission(cl, V, thickness);
      break;
    case CLOSURE_NONE_ID:
    case CLOSURE_BSDF_DIFFUSE_ID:
    case CLOSURE_BSDF_TRANSLUCENT_ID:
    case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID:
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID:
      break;
  }
}

/**
 * Spatial ray reuse. Denoise raytrace result using ratio estimator.
 *
 * Input: Ray direction * hit time, Ray radiance, Ray hit depth
 * Output: Ray radiance reconstructed, Mean Ray hit depth, Radiance Variance
 *
 * Shader is specialized depending on the type of ray to denoise.
 */
[[compute,
  local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE),
  /* Metal: Provide compiler with hint to tune per-thread resource allocation. */
  metal_max_total_threads_per_threadgroup(316)]]
void spatial_main([[resource_table]] DenoiseSpatial &srt,
                  [[resource_table]] const gbuffer::Reader &reader,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const draw::View &views,
                  [[resource_table]] const Sampling &sampling,
                  [[resource_table]] const UtilityTexture &util_tx,
                  [[work_group_id]] const uint3 work_group,
                  [[local_invocation_id]] const uint3 local_id)
{
  [[resource_table]] TileBuffer &tiles = srt.tiles;
  uint2 tile_coord = tiles.tile_coord(work_group.x);

  const ViewMatrices view = views.get(0);

  constexpr uint tile_size = uint(RAYTRACE_GROUP_SIZE);
  int2 texel_fullres = int2(local_id.xy + tile_coord * tile_size);

  /* Tracing resolution texel. */
  int2 texel_shifted = max(int2(0), texel_fullres - uni.raytrace_buf.trace_pixel_offset);
  int2 texel_nearest = texel_shifted / srt.raytrace_resolution_scale;
  float2 bilinear_co = fract(float2(texel_shifted) / float2(srt.raytrace_resolution_scale));

  if (srt.skip_denoise) {
    if (!in_texture_range(texel_fullres, reader.gbuf_header_tx)) {
      return;
    }
    if (srt.raytrace_resolution_scale == 1) {
      /* No need for complicated upsampling. */
      imageStore(
          srt.out_radiance_img, texel_fullres, imageLoad(srt.ray_radiance_img, texel_fullres));
      return;
    }

    /* Simple bilateral upsampling without any denoising. */
    float center_depth = texelFetch(srt.depth_tx, texel_fullres, 0).r;
    float2 center_uv = float2(texel_fullres) * uni.raytrace_buf.full_resolution_inv;
    float3 center_N = reader.read_bin(texel_fullres, srt.closure_index).N;
    float3 center_P = view.point_screen_to_world(float3(center_uv, center_depth));

    float4 bilinear_weights = bilinear_weights_from_subpixel_coord(bilinear_co);

    float4 bilateral_weights = float4(
        srt.sample_weight_get(reader, uni, view, center_N, center_P, texel_nearest + int2(0, 1)),
        srt.sample_weight_get(reader, uni, view, center_N, center_P, texel_nearest + int2(1, 1)),
        srt.sample_weight_get(reader, uni, view, center_N, center_P, texel_nearest + int2(1, 0)),
        srt.sample_weight_get(reader, uni, view, center_N, center_P, texel_nearest + int2(0, 0)));

    float4 ray_pdf_inv = float4(imageLoad(srt.ray_data_img, texel_nearest + int2(0, 1)).w,
                                imageLoad(srt.ray_data_img, texel_nearest + int2(1, 1)).w,
                                imageLoad(srt.ray_data_img, texel_nearest + int2(1, 0)).w,
                                imageLoad(srt.ray_data_img, texel_nearest + int2(0, 0)).w);
    float4 ray_validity = float4(not(equal(ray_pdf_inv, float4(0.0f))));

    float4 ray_radiance0 = imageLoad(srt.ray_radiance_img, texel_nearest + int2(0, 1));
    float4 ray_radiance1 = imageLoad(srt.ray_radiance_img, texel_nearest + int2(1, 1));
    float4 ray_radiance2 = imageLoad(srt.ray_radiance_img, texel_nearest + int2(1, 0));
    float4 ray_radiance3 = imageLoad(srt.ray_radiance_img, texel_nearest + int2(0, 0));

    float4 weights = ray_validity * bilinear_weights * bilateral_weights;

    float4 radiance;
    radiance = colorspace::log_from_scene_linear(ray_radiance0) * weights.x;
    radiance += colorspace::log_from_scene_linear(ray_radiance1) * weights.y;
    radiance += colorspace::log_from_scene_linear(ray_radiance2) * weights.z;
    radiance += colorspace::log_from_scene_linear(ray_radiance3) * weights.w;
    radiance *= safe_rcp(radiance.w);
    radiance = colorspace::scene_linear_from_log(radiance);

    imageStore(srt.out_radiance_img, texel_fullres, radiance);
    return;
  }

  /* Each tile mask is uniform over 64 lanes. Cooperatively read the eight
   * neighboring flags once. The skip branch above is a specialization
   * constant, so all lanes reach this barrier, including border lanes. */
  uint lane = local_id.x + tile_size * local_id.y;
  if (lane < 9u) {
    int2 delta = int2(int(lane % 3u), int(lane / 3u)) - 1;
    int2 neighbor = int2(tile_coord) + delta;
    uint clear_tile = 0u;
    if (lane != 4u && all(greaterThanEqual(neighbor, int2(0))) &&
        all(lessThan(neighbor, textureSize(srt.rr_tiles_tx, 0).xy)))
    {
      uint mask = texelFetch(srt.rr_tiles_tx, int3(neighbor, srt.closure_index), 0).r;
      clear_tile = uint(!flag_test(mask, 1u));
    }
    srt.empty_halo[lane] = clear_tile;
  }
  barrier();
  for (int i = 0; i < 9; ++i) {
    if (srt.empty_halo[i] != 0u) {
      int2 neighbor = texel_fullres + (int2(i % 3, i / 3) - 1) * int(tile_size);
      if (in_texture_range(neighbor, reader.gbuf_header_tx)) {
        srt.invalid_pixel_write(neighbor);
      }
    }
  }

  /* Keep boundary lanes alive through the adjacent tile clear above. */
  if (!in_texture_range(texel_fullres, reader.gbuf_header_tx)) {
    return;
  }
  gbuffer::Header gbuf_header = reader.read_header(texel_fullres);

  ClosureUndetermined closure = reader.read_bin(texel_fullres, srt.closure_index);

  if (closure.type == CLOSURE_NONE_ID) {
    srt.invalid_pixel_write(texel_fullres);
    return;
  }

  /* For a polished interface over a nearby visible surface, reconstruct
   * transmission on the actual pixel grid. A half-resolution gather across
   * adjacent normals otherwise smears small highlights behind clear lenses.
   * Leave disocclusion, rough and distant hits to the regular estimator. */
  if (srt.clear_resolve && uni.raytrace_buf.trace_refraction &&
      closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID &&
      to_closure_refraction(closure).roughness < 0.025f) {
    float front = reverse_z::read(texelFetch(srt.depth_tx, texel_fullres, 0).r);
    float behind = texelFetch(srt.clear_depth_tx, texel_fullres, 0).r;
    float z0 = view.depth_screen_to_view(front);
    float gap = z0 - view.depth_screen_to_view(behind);
    if (behind < 1.0f && gap > 0.0f && gap < 0.025f * abs(z0)) {
      float2 uv0 = (float2(texel_fullres) + 0.5f) * uni.raytrace_buf.full_resolution_inv;
      float3 point = view.point_screen_to_world(float3(uv0, front));
      float3 V0 = view.world_incident_vector(point);
      float eta = to_closure_refraction(closure).ior;
      float3 T0 = refract(-V0, closure.N, 1.0f / max(eta, 0.001f));
      float dz = -dot(view.forward(), T0);
      if (dz > 0.2f && dot(V0, closure.N) > 0.15f) {
        float t = gap / dz;
        float slab = reader.read_thickness(gbuf_header, texel_fullres).value();
        if (slab > 0.0f) {
          t = min(t, slab / max(0.15f, abs(dot(T0, closure.N))));
        }
        float2 q = view.point_world_to_screen(point + T0 * t).xy;
        if (all(greaterThan(q, float2(0.0f))) && all(lessThan(q, float2(1.0f)))) {
          float z1 = textureLod(srt.clear_depth_tx, q * uni.uniform_buf.hiz.uv_scale, 0.0f).r;
          float step_z = z0 - view.depth_screen_to_view(z1);
          if (z1 < 1.0f && step_z > 0.0f && abs(step_z - gap) <= 0.35f * gap) {
            float3 value = textureLod(srt.clear_color_tx, q, 0.0f).rgb;
            value = colorspace::brightness_clamp_max(value, uni.uniform_buf.clamp.surface_indirect);
            imageStoreFast(srt.out_radiance_img, texel_fullres, float4(value, 0.0f));
            if (uni.raytrace_buf.split_reflection != 0) {
              imageStoreFast(srt.reflected_spatial_img, texel_fullres, float4(0.0f));
            }
            if (all(lessThan(texel_fullres, imageSize(srt.out_hit_depth_img)))) {
              imageStoreFast(srt.out_variance_img, texel_fullres, float4(0.0f));
              imageStoreFast(srt.out_hit_depth_img, texel_fullres, float4(z1));
            }
            return;
          }
        }
      }
    }
  }


  /* RR needs a deterministic low-variance input for sharp reflections. Reconstruct
   * the four taps on the actual ray grid instead of jittering the nearest tap.
   * Keep the full gather as a hole repair at silhouettes and sparse tiles. */
  if ((srt.rr_write || srt.modern_gather) && srt.raytrace_resolution_scale > 1 &&
      closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID &&
      to_closure_reflection(closure).roughness < 0.085f) {
    float z0 = reverse_z::read(texelFetch(srt.depth_tx, texel_fullres, 0).r);
    float2 uv0 = (float2(texel_fullres) + 0.5f) * uni.raytrace_buf.full_resolution_inv;
    float3 p0 = view.point_screen_to_world(float3(uv0, z0));
    float3 energy = float3(0.0f);
    float total = 0.0f;
    float3 square_energy = float3(0.0f);
    float best = 0.0f;
    float distance_guide = 0.0f;
    for (int i = 0; i < 4; i++) {
      int2 corner = int2(i & 1, i >> 1);
      float2 f = 1.0f - abs(float2(corner) - bilinear_co);
      float w = f.x * f.y;
      int2 tap = texel_nearest + corner;
      int2 pixel = tap * srt.raytrace_resolution_scale + uni.raytrace_buf.trace_pixel_offset;
      if (w <= 0.0f || !in_image_range(tap, srt.ray_data_img) ||
          !in_texture_range(pixel, reader.gbuf_header_tx)) {
        continue;
      }
      ClosureUndetermined other = reader.read_bin(pixel, srt.closure_index);
      if (other.type != closure.type || dot(closure.N, other.N) < 0.985f ||
          imageLoad(srt.ray_data_img, tap).w == 0.0f) {
        continue;
      }
      if (srt.modern_gather &&
          (dot(closure.N, other.N) < 0.998f ||
           abs(to_closure_reflection(other).roughness -
               to_closure_reflection(closure).roughness) > 0.04f))
      {
        continue;
      }
      float z1 = reverse_z::read(texelFetch(srt.depth_tx, pixel, 0).r);
      float2 uv1 = (float2(pixel) + 0.5f) * uni.raytrace_buf.full_resolution_inv;
      float3 p1 = view.point_screen_to_world(float3(uv1, z1));
      w *= filters::planar_weight(closure.N, p0, p1, 10000.0f);
      float t = texelFetch(srt.spatial_time_tx, tap, 0).r;
      if (w > best && t > 0.0f && t < 1.0e6f) {
        distance_guide = t;
        best = w;
      }
      float3 L = imageLoad(srt.ray_radiance_img, tap).rgb;
      float3 sample_color = srt.modern_gather ? L : colorspace::log_from_scene_linear(L);
      energy += sample_color * w;
      square_energy += square(sample_color) * w;
      total += w;
    }
    if (total > 0.125f) {
      float3 result = srt.modern_gather ? energy / total :
                                         colorspace::scene_linear_from_log(energy / total);
      if (srt.modern_gather) {
        srt.capture(texel_fullres, closure, result, distance_guide);
        if (all(lessThan(texel_fullres, imageSize(srt.out_hit_depth_img)))) {
          float3 var = abs(square_energy / total - square(result)) / (result + 0.001f);
          float z = view.depth_view_to_screen(view.depth_screen_to_view(z0) - distance_guide);
          imageStoreFast(srt.out_hit_depth_img, texel_fullres, float4(z));
          imageStoreFast(srt.out_variance_img, texel_fullres, float4(reduce_max(var)));
        }
      }
      imageStoreFast(srt.out_radiance_img, texel_fullres, float4(result, 0.0f));
      if (srt.rr_write && best > 0.0f && all(lessThan(texel_fullres, imageSize(srt.rr_distance_img)))) {
        imageStoreFast(srt.rr_distance_img, texel_fullres, float4(distance_guide));
      }
      return;
    }
  }

  float2 noise = util_tx.fetch(float2(texel_fullres), UTIL_BLUE_NOISE_LAYER).ba;
  noise = fract(noise + sampling.rng_1D_get(SAMPLING_CLOSURE));

  int2 center_sample_texel = texel_nearest;
  if (srt.raytrace_resolution_scale != 1) {
    /* Jitter sample position to recover bilinear interpolation. */
    center_sample_texel += int2(greaterThan(bilinear_co, noise));
    /* The rounded-up final half-resolution row can have no full-res sample
     * for this jitter. Choose the last generated ray, not an uninitialized texel. */
    int2 last = max(int2(0), uni.raytrace_buf.full_resolution - int2(1) -
                                uni.raytrace_buf.trace_pixel_offset);
    center_sample_texel = min(center_sample_texel, last / srt.raytrace_resolution_scale);
  }
  /* Denoise using the tracing pixel context (view vector and position) instead of the full
   * resolution pixel. This allows to have perfect weighting for the center sample of the denoising
   * kernel. If the center sample is always valid (yielding a nearest interpolation upsampling for
   * mirror reflection), we can then use the above jittering to recover the bilinear filtering at
   * lower tracing resolution. */
  float2 uv = (float2(center_sample_texel) + 0.5f) * uni.raytrace_buf.full_resolution_inv *
              float(srt.raytrace_resolution_scale);

  float depth = reverse_z::read(texelFetch(srt.depth_tx, texel_fullres, 0).r);
  float3 vs_P = view.point_screen_to_view(float3(uv, depth));
  float scene_z = vs_P.z;
  float3 P = view.point_view_to_world(vs_P);
  float3 V = view.world_incident_vector(P);

  Thickness thickness = reader.read_thickness(gbuf_header, texel_fullres);
  if (thickness.value() != 0.0f) {
    transmission_thickness_amend_closure(closure, V, thickness);
  }

  /* Compute filter size and needed sample count */
  float apparent_roughness = closure_apparent_roughness_get(closure);
  /* Max filter size at 0.25 roughness. */
  float filter_size_factor = saturate(apparent_roughness * 8.0f);
  uint sample_count = 1u + uint(floor(15.0f * filter_size_factor + 0.5f));
  float filter_radius = 8.0f * sqrt(filter_size_factor);
  /* NOTE: filter_size should never be greater than RAYTRACE_GROUP_SIZE. Otherwise, the
   * reconstruction can becomes ill defined since we don't know if further tiles are valid. */
  float max_filter_radius = float(RAYTRACE_GROUP_SIZE - 1);
  float min_filter_radius = 0.0f;
  if (srt.raytrace_resolution_scale > 1) {
    /* Filter at least 1 trace pixel to fight the undersampling. */
    min_filter_radius = 1.5f;
    sample_count = max(sample_count, 5u);
  }

  /* A lobe that will be independently reconstructed by RELAX should
   * not first go through a wide 16-tap spatial blur. Earlier coat/base
   * lobes and other BSDFs retain their complete local estimator. */
  if (srt.modern_gather && sample_count > 8u &&
      closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID)
  {
    bool owned = true;
    for (int k = 1; k < 3; ++k) {
      if (k > srt.closure_index &&
          gbuffer::mode_to_closure_type(gbuf_header.bin_type(uchar(k))) ==
              CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
        owned = false;
      }
    }
    if (owned) {
      sample_count = 8u;
      filter_radius *= 0.78f;
    }
  }

  const bool linear_gi = (uni.raytrace_buf.hwrt_options & 2048) != 0 &&
                         uni.raytrace_buf.split_reflection != 0;
  const bool linear_mirror = (uni.raytrace_buf.hwrt_options & 2048) != 0 &&
                             uni.raytrace_buf.split_reflection == 0 &&
                             closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID &&
                             apparent_roughness < 0.08f;
  float3 reflected_sum = float3(0.0f);
  float3 rgb_moment = float3(0.0f);
  float3 radiance_accum = float3(0.0f);
  float weight_accum = 0.0f;
  float closest_hit_time = 1.0e10f;
  float rr_distance = 0.0f;
  float rr_weight = 0.0f;
  bool filter_mirror = (uni.raytrace_buf.hwrt_options & 8) != 0 &&
                       closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID &&
                       apparent_roughness < 0.05f;
  float center_t = filter_mirror ? texelFetch(srt.spatial_time_tx, center_sample_texel, 0).r : 0.0f;

  /* In order to avoid costly texture fetches, we assume the neighbors to be on the same plane as
   * the shading point. We compute the fake surface derivatives form the normal. */
  float3 vs_N = view.normal_world_to_view(closure.N);
  float2 pixel_uv_size = uni.raytrace_buf.full_resolution_inv *
                         float(srt.raytrace_resolution_scale);
  float3 vs_Pdx = view.point_screen_to_view(float3(uv + float2(pixel_uv_size.x, 0.0), depth));
  float3 vs_Pdy = view.point_screen_to_view(float3(uv + float2(0.0, pixel_uv_size.y), depth));
  float2x3 dPdxy;
  dPdxy[0] = line_plane_intersect(vs_Pdx, view.view_incident_vector(vs_Pdx), vs_P, vs_N) - vs_P;
  dPdxy[1] = line_plane_intersect(vs_Pdy, view.view_incident_vector(vs_Pdy), vs_P, vs_N) - vs_P;
  dPdxy[0] = view.normal_view_to_world(dPdxy[0]);
  dPdxy[1] = view.normal_view_to_world(dPdxy[1]);
  /* Unfortunately the above heuristic introduces high variance at higher roughness.
   * Contacts are not so important at higher roughness so we can roll off the heuristic. */
  float bias = max(0.2f, saturate((0.75f - apparent_roughness) / (0.75f - 0.3f)));
  dPdxy[0] *= bias;
  dPdxy[1] *= bias;

  /* Orient filter in reflection direction. */
  /* Note: Anisotropic BSDFs will likely need to align rotation with their tangent instead and
   * override the aspect ratio computation. */
  float2 filter_up = safe_normalize(float2(vs_N.xy));
  if (srt.modern_gather && dot(filter_up, filter_up) < 0.5f) {
    filter_up = float2(1.0f, 0.0f);
  }
  float2x2 filter_rotation = float2x2(filter_up, orthogonal(filter_up));
  /* Small roughness GGX lobe is quite stretched. Stretch the filter kernel in that direction.
   * Modulate by quality since this increases variance. */
  float aspect = 1.0f - 0.5f * saturate(min(apparent_roughness * 12.0f,
                                            2.0f - apparent_roughness * 5.0f));

  filter_rotation[0] *= clamp(filter_radius, min_filter_radius, max_filter_radius);
  filter_rotation[1] *= clamp(filter_radius * aspect, min_filter_radius, max_filter_radius);

  for (uint i = 0u; i < sample_count; i++) {
    float2 Xi = random::hammersley_2d(i, sample_count);
    /* Only randomize rotation (Y component of the noise). We want to always sample the center
     * pixel. Scaling the noise instead of rotating preserve cache locality. */
    Xi.y *= 1.0f - (noise.x / float(sample_count));

    float2 offset_f = filter_rotation * sample_disk(Xi);
    int2 offset = int2(floor(offset_f + 0.5f));

    int2 sample_texel = center_sample_texel + offset;
    if (!in_image_range(sample_texel, srt.ray_data_img)) {
      continue;
    }

    float4 ray_data = imageLoad(srt.ray_data_img, sample_texel);
    float3 ray_direction = ray_data.xyz;
    float ray_pdf_inv = abs(ray_data.w);
    if (ray_pdf_inv == 0.0f) {
      continue;
    }
    float ray_time = (filter_mirror && i == 0u) ? center_t :
                         texelFetch(srt.spatial_time_tx, sample_texel, 0).r;

    float edge_weight = 1.0f;
    if (center_t > 0.0f) {
      edge_weight = exp(-abs(ray_time - center_t) / max(0.1f * center_t, 0.05f));
      if (edge_weight < 1e-4f) {
        continue;
      }
    }
    closest_hit_time = min(closest_hit_time, ray_time);

    /* Correct ray hit position.
     * Instead of just reusing the ray direction (leading to screen space blur, loosing contact
     * sharpness), get the neighbor pixel position and reconstruct the actual hit position. */
    ray_direction = safe_normalize(dPdxy * float2(offset) + ray_direction * ray_time);

    /* Slide 54. */
    /* The reference is wrong.
     * The ratio estimator is `pdf_local / pdf_ray` instead of `bsdf_local / pdf_ray`. */
    float pdf = closure_evaluate_pdf(closure, ray_direction, V, thickness);
    /* Avoid the weight exploding and summing to infinity. */
    float weight = min(1e30f, pdf * ray_pdf_inv) * edge_weight;
    /* Use a contributing sample, not a min-depth outlier from another reflector. */
    if ((srt.rr_write || srt.modern_gather || imageSize(srt.spatial_spec_img).x > 1) &&
        weight > rr_weight && ray_time > 0.0f && ray_time < 1.0e6f) {
      rr_weight = weight;
      rr_distance = ray_time;
    }

    /* Delay both radiance reads until geometry and the lobe support this tap.
     * Preserve closest-hit and the unmodified sample multiplicity. */
    if (srt.modern_gather && !(weight > 0.0f)) {
      continue;
    }
    float4 ray_radiance = imageLoad(srt.ray_radiance_img, sample_texel);
    /* Spatial log-domain averaging of sparse indirect energy causes a
     * systematic darkening before Film accumulation. Preserve the existing
     * log estimator for direct highlights, but integrate the split diffuse
     * term in scene linear under the same PDF and geometric weights. */
    float3 direct = ray_radiance.rgb;
    float3 indirect = float3(0.0f);
    if (uni.raytrace_buf.split_reflection != 0) {
      indirect = texelFetch(srt.reflected_raw_tx, sample_texel, 0).rgb;
      if (linear_gi) {
        indirect = clamp(indirect, float3(0.0f), direct);
        direct -= indirect;
        reflected_sum += indirect * weight;
      }
    }
    /* Averaging sparse indirect radiance in log space before RELAX loses
     * energy as the ray budget decreases. Accumulate a linear first moment
     * in the mutually exclusive split slot. Keep second moments compressed
     * to avoid overflow with very small GGX PDFs and bright sources. */
    if (linear_mirror) {
      reflected_sum += direct * weight;
    }
    float3 log_radiance = colorspace::log_from_scene_linear(direct);
    if (uni.raytrace_buf.split_reflection != 0 && !linear_gi) {
      reflected_sum += log_radiance * saturate(indirect * safe_rcp(direct)) * weight;
    }
    radiance_accum += log_radiance * weight;
    weight_accum += weight;

    /* Use scene linear radiance to better estimate noise. */
    rgb_moment += square(log_radiance) * weight;
  }
  float inv_weight = safe_rcp(weight_accum);
  radiance_accum *= inv_weight;

  /* Use radiance sum as signal mean. */
  float3 rgb_mean = radiance_accum;
  rgb_moment *= inv_weight;

  float3 rgb_variance = abs(rgb_moment - square(rgb_mean)) * safe_rcp(rgb_mean);
  float hit_variance = reduce_max(rgb_variance);

  if (srt.rr_write && closure.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID &&
      rr_distance > 0.0f &&
      all(lessThan(texel_fullres, imageSize(srt.rr_distance_img)))) {
    imageStoreFast(srt.rr_distance_img, texel_fullres, float4(rr_distance));
  }
  float guide_time = srt.modern_gather && rr_distance > 0.0f ? rr_distance : closest_hit_time;
  float hit_depth = view.depth_view_to_screen(scene_z - guide_time);

  radiance_accum = colorspace::scene_linear_from_log(radiance_accum);
  if (linear_mirror) {
    float broad = smoothstep(0.04f, 0.08f, apparent_roughness);
    radiance_accum = mix(reflected_sum * inv_weight, radiance_accum, broad);
  }
  if (uni.raytrace_buf.split_reflection != 0) {
    float3 gi = reflected_sum * inv_weight;
    if (linear_gi) {
      radiance_accum += gi;
    }
    else {
      /* Classic weighted log estimator. Keep the total unchanged. */
      gi = radiance_accum * saturate(gi * safe_rcp(rgb_mean));
    }
    imageStoreFast(srt.reflected_spatial_img, texel_fullres, float4(gi, 0.0f));
    hit_depth = min(closest_hit_time, 1.0e6f);
  }
  srt.capture(texel_fullres, closure, radiance_accum,
              rr_distance > 0.0f ? rr_distance : closest_hit_time);
  imageStoreFast(srt.out_radiance_img, texel_fullres, float4(radiance_accum, 0.0f));
  if (all(lessThan(texel_fullres, imageSize(srt.out_hit_depth_img)))) {
    imageStoreFast(srt.out_variance_img, texel_fullres, float4(hit_variance));
    imageStoreFast(srt.out_hit_depth_img, texel_fullres, float4(hit_depth));
  }
}

struct LocalStatistics {
  float3 mean;
  float3 moment;
  float3 variance;
  float3 deviation;
  float3 clamp_min;
  float3 clamp_max;
};

struct DenoiseTemporal {
  [[specialization_constant(0)]] int closure_index;

  [[sampler(0)]] sampler2D radiance_history_tx;
  [[sampler(1)]] sampler2D variance_history_tx;

  [[sampler(2)]] usampler2DArray tilemask_history_tx;

  [[sampler(3)]] sampler2DDepth depth_tx;

  [[image(0, read, SFLOAT_32)]] image2D hit_depth_img;

  [[image(1, read, RAYTRACE_RADIANCE_FORMAT)]] image2D in_radiance_img;
  [[image(3, read, RAYTRACE_VARIANCE_FORMAT)]] image2D in_variance_img;

  [[image(2, write, RAYTRACE_RADIANCE_FORMAT)]] image2D out_radiance_img;
  [[image(4, write, RAYTRACE_VARIANCE_FORMAT)]] image2D out_variance_img;

  [[image(6, read, RAYTRACE_TILEMASK_FORMAT)]] uimage2DArray tile_mask_img;

  [[resource_table]] TileBuffer tiles;

  LocalStatistics local_statistics_get(int2 texel, float3 center_radiance)
  {
    float3 center_radiance_YCoCg = colorspace::YCoCg_from_scene_linear(center_radiance);

    /* Build Local statistics (slide 46). */
    LocalStatistics result;
    result.mean = center_radiance_YCoCg;
    result.moment = square(center_radiance_YCoCg);
    float weight_accum = 1.0f;

    for (int x = -1; x <= 1; x++) {
      for (int y = -1; y <= 1; y++) {
        if (x == 0 && y == 0) {
          continue;
        }

        int2 neighbor_texel = texel + int2(x, y);
        if (!in_image_range(neighbor_texel, in_radiance_img)) {
          continue;
        }
        float3 radiance = imageLoad(in_radiance_img, neighbor_texel).rgb;
        /* Exclude unprocessed pixels. */
        if (all(equal(radiance, FLT_11_11_10_MAX))) {
          continue;
        }

        /* Weight corners less to avoid box artifacts.
         * Same idea as in "High Quality Temporal Supersampling" by Brian Karis at SIGGRAPH 2014
         * (Slide 32) Simple clamp to min/max of 8 neighbors results in 3x3 box artifacts. */
        /* TODO(@fclem): Evaluate if beneficial. Currently not use to soak more noise? Unsure. */
        // float weight = (abs(x) == abs(y)) ? 0.25f : 1.0f;
        /* Use YCoCg for clamping and accumulation to avoid color shift artifacts. */
        float3 radiance_YCoCg = colorspace::YCoCg_from_scene_linear(radiance.rgb);
        result.mean += radiance_YCoCg;
        result.moment += square(radiance_YCoCg);
        weight_accum += 1.0f;
      }
    }
    float inv_weight = safe_rcp(weight_accum);
    result.mean *= inv_weight;
    result.moment *= inv_weight;
    result.variance = abs(result.moment - square(result.mean));
    result.deviation = max(float3(1e-4f), sqrt(result.variance));
    result.clamp_min = result.mean - result.deviation;
    result.clamp_max = result.mean + result.deviation;
    return result;
  }

  float4 history_validate(int2 texel, float bilinear_weight, float3 history_radiance)
  {
    /* Out of history view. Return sample without weight. */
    if (!in_texture_range(texel, radiance_history_tx)) {
      return float4(0.0f);
    }

    int3 history_tile = int3(texel / RAYTRACE_GROUP_SIZE, closure_index);
    /* Fetch previous tilemask to avoid loading invalid data. */
    bool is_valid_history = texelFetch(tilemask_history_tx, history_tile, 0).r != 0;
    /* Exclude unprocessed pixels. */
    if (!is_valid_history) {
      return float4(0.0f);
    }
    /* Exclude unprocessed pixels. */
    if (all(equal(history_radiance, FLT_11_11_10_MAX)) || any(isnan(history_radiance)) ||
        any(isinf(history_radiance))) {
      return float4(0.0f);
    }
    return float4(history_radiance * bilinear_weight, bilinear_weight);
  }

  float4 radiance_history_sample([[resource_table]] const Uniform &uni,
                                 float3 P,
                                 LocalStatistics local)
  {
    float2 uv = project_point(uni.raytrace_buf.denoise_history_persmat, P).xy * 0.5f + 0.5f;

    float2 tex_size = float2(textureSize(radiance_history_tx, 0).xy);
    float2 texel_co = uv * tex_size - 0.5f;
    float2 round_co = floor(texel_co);
    float2 fract_co = texel_co - round_co;
    float4 bilinear_weights = bilinear_weights_from_subpixel_coord(fract_co);
    int2 texel = int2(round_co);

    /* Make sure to sample the same quad with textureGather. */
    float2 safe_uv = (round_co + 0.5f) / tex_size;
    /* Radiance needs to be manually interpolated because any pixel might contain invalid data. */
    float4 r_samples = textureGather(radiance_history_tx, safe_uv, 0);
    float4 g_samples = textureGather(radiance_history_tx, safe_uv, 1);
    float4 b_samples = textureGather(radiance_history_tx, safe_uv, 2);
    float4x3 gather4 = transpose(float3x4(r_samples, g_samples, b_samples));

    float4 history_radiance;
    history_radiance = history_validate(texel + int2(0, 1), bilinear_weights.x, gather4[0]);
    history_radiance += history_validate(texel + int2(1, 1), bilinear_weights.y, gather4[1]);
    history_radiance += history_validate(texel + int2(1, 0), bilinear_weights.z, gather4[2]);
    history_radiance += history_validate(texel + int2(0, 0), bilinear_weights.w, gather4[3]);

    /* Use YCoCg for clamping and accumulation to avoid color shift artifacts. */
    float4 history_radiance_YCoCg;
    history_radiance_YCoCg.rgb = colorspace::YCoCg_from_scene_linear(history_radiance.rgb);
    history_radiance_YCoCg.a = history_radiance.a;

    /* Weighted contribution (slide 46). */
    float3 dist = abs(history_radiance_YCoCg.rgb - local.mean) / local.deviation;
    float weight = exp2(-4.0f * dot(dist, float3(1.0f)));

    return history_radiance_YCoCg * weight;
  }

  float2 variance_history_sample([[resource_table]] const Uniform &uni, float3 P)
  {
    float2 uv = project_point(uni.raytrace_buf.denoise_history_persmat, P).xy * 0.5f + 0.5f;

    if (!in_range_exclusive(uv, float2(0.0f), float2(1.0f))) {
      /* Out of history view. Return sample without weight. */
      return float2(0.0f);
    }

    /* This samples the history with bilinear filter. This can read invalid data that are outside
     * the validity mask. But we make sure to clear the texture to 0 to avoid sampling NaN.
     * The resulting undefined behavior (sampling untouched history form multiple frames ago) is
     * not a huge concern as it will decay into a finite variance value. Moreover, the result is
     * deterministic in render. */
    float history_variance = texture(variance_history_tx, uv).r;

    int2 history_texel = int2(floor(uv * float2(textureSize(variance_history_tx, 0).xy)));
    int3 history_tile = int3(history_texel / RAYTRACE_GROUP_SIZE, closure_index);
    /* Fetch previous tilemask to avoid loading invalid data. */
    bool is_valid_history = texelFetch(tilemask_history_tx, history_tile, 0).r != 0;

    if (is_valid_history && !isnan(history_variance) && !isinf(history_variance)) {
      return float2(history_variance, 1.0f);
    }
    return float2(0.0f);
  }
};

/**
 * Temporal Reprojection and accumulation of denoised ray-traced radiance.
 *
 * Dispatched at full-resolution using a tile list.
 *
 * Input: Spatially denoised radiance, Variance, Hit depth
 * Output: Stabilized Radiance, Stabilized Variance
 */
[[compute,
  local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE),
  /* Metal: Provide compiler with hint to tune per-thread resource allocation. */
  metal_max_total_threads_per_threadgroup(512)]]
void temporal_main([[resource_table]] DenoiseTemporal &srt,
                   [[resource_table]] const draw::View &views,
                   [[resource_table]] const Uniform &uni,
                   [[work_group_id]] const uint3 work_group,
                   [[local_invocation_id]] const uint3 local_id)
{
  [[resource_table]] TileBuffer &tiles = srt.tiles;
  uint2 tile_coord = tiles.tile_coord(work_group.x);

  const ViewMatrices view = views.get(0);

  constexpr uint tile_size = uint(RAYTRACE_GROUP_SIZE);
  int2 texel_fullres = int2(local_id.xy + tile_coord * tile_size);
  float2 uv = (float2(texel_fullres) + 0.5f) * uni.raytrace_buf.full_resolution_inv;

  /* Clear neighbor tiles that will not be processed. */
  /* TODO(fclem): Optimize this. We don't need to clear the whole ring. */
  for (int x = -1; x <= 1; x++) {
    for (int y = -1; y <= 1; y++) {
      if (x == 0 && y == 0) {
        continue;
      }

      int2 tile_coord_neighbor = int2(tile_coord) + int2(x, y);
      if (!in_image_range(tile_coord_neighbor, srt.tile_mask_img)) {
        continue;
      }

      int3 sample_tile = int3(tile_coord_neighbor, srt.closure_index);

      uint tile_mask = imageLoadFast(srt.tile_mask_img, sample_tile).r;
      bool tile_is_unused = !flag_test(tile_mask, 1u << 0u);
      if (tile_is_unused) {
        int2 texel_fullres_neighbor = texel_fullres + int2(x, y) * int(tile_size);
        imageStore(srt.out_variance_img, texel_fullres_neighbor, float4(0.0f));
      }
    }
  }

  /* Check if texel is out of bounds,
   * so we can utilize fast texture functions and early-out if not. */
  if (any(greaterThanEqual(texel_fullres, imageSize(srt.in_radiance_img).xy))) {
    return;
  }

  float in_variance = imageLoadFast(srt.in_variance_img, texel_fullres).r;
  float3 in_radiance = imageLoadFast(srt.in_radiance_img, texel_fullres).rgb;

  if (all(equal(in_radiance, FLT_11_11_10_MAX))) {
    /* Early out on pixels that were marked unprocessed by the previous pass. */
    imageStoreFast(srt.out_radiance_img, texel_fullres, float4(FLT_11_11_10_MAX, 0.0f));
    imageStoreFast(srt.out_variance_img, texel_fullres, float4(0.0f));
    return;
  }

  LocalStatistics local = srt.local_statistics_get(texel_fullres, in_radiance);

  /* Radiance. */

  /* Surface reprojection. */
  /* TODO(fclem): Use per pixel velocity. Is this worth it? */
  float scene_depth = reverse_z::read(texelFetch(srt.depth_tx, texel_fullres, 0).r);
  float3 P = view.point_screen_to_world(float3(uv, scene_depth));
  float4 history_radiance = srt.radiance_history_sample(uni, P, local);
  /* Reflection reprojection. */
  float hit_depth = imageLoadFast(srt.hit_depth_img, texel_fullres).r;
  float3 P_hit = view.point_screen_to_world(float3(uv, hit_depth));
  history_radiance += srt.radiance_history_sample(uni, P_hit, local);
  /* Finalize accumulation. */
  history_radiance *= safe_rcp(history_radiance.w);
  /* Clamp resulting history radiance (slide 47). */
  history_radiance.rgb = clamp(history_radiance.rgb, local.clamp_min, local.clamp_max);
  /* Go back from YCoCg for final blend. */
  history_radiance.rgb = colorspace::scene_linear_from_YCoCg(history_radiance.rgb);
  /* Blend history with new radiance. */
  float mix_fac = (history_radiance.w > 1e-3f) ? 0.97f : 0.0f;
  /* Reduce blend factor to improve low roughness reflections. Use variance instead for speed. */
  mix_fac *= mix(0.75f, 1.0f, saturate(in_variance * 20.0f));
  float3 out_radiance = mix(
      colorspace::safe_color(in_radiance), colorspace::safe_color(history_radiance.rgb), mix_fac);
  /* This is feedback next frame as radiance_history_tx. */
  imageStoreFast(srt.out_radiance_img, texel_fullres, float4(out_radiance, 0.0f));

  /* Variance. */

  /* Reflection reprojection. */
  float2 history_variance = srt.variance_history_sample(uni, P_hit);
  /* Blend history with new variance. */
  float mix_variance_fac = (history_variance.y == 0.0f) ? 0.0f : 0.85f;
  /* Avoid variance exploding. */
  history_variance.x = clamp(history_variance.x, 0.0f, 100.0f);
  /* Do the mix in squared space to make high variance dominate. */
  float out_variance = sqrt(
      mix(square(in_variance), square(history_variance.x), mix_variance_fac));
  /* This is feedback next frame as variance_history_tx. */
  imageStoreFast(srt.out_variance_img, texel_fullres, float4(out_variance));
}

struct DenoiseBilateral {
  [[sampler(1)]] sampler2DDepth depth_tx;

  [[image(6, read, RAYTRACE_TILEMASK_FORMAT)]] uimage2DArray tile_mask_img;

  [[image(1, read, RAYTRACE_RADIANCE_FORMAT)]] image2D in_radiance_img;
  [[image(3, read, RAYTRACE_VARIANCE_FORMAT)]] image2D in_variance_img;

  [[image(2, write, RAYTRACE_RADIANCE_FORMAT)]] image2D out_radiance_img;

  [[specialization_constant(0)]] int closure_index;

  [[resource_table]] TileBuffer tiles;
};

/**
 * Bilateral filtering of denoised ray-traced radiance.
 *
 * Dispatched at full-resolution using a tile list.
 *
 * Input: Temporally Stabilized Radiance, Stabilized Variance
 * Output: Denoised radiance
 */
[[compute, local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE)]]
void bilateral_main([[resource_table]] DenoiseBilateral &srt,
                    [[resource_table]] const Uniform &uni,
                    [[resource_table]] const Sampling &sampling,
                    [[resource_table]] const draw::View &views,
                    [[resource_table]] const gbuffer::Reader &reader,
                    [[work_group_id]] const uint3 work_group,
                    [[local_invocation_id]] const uint3 local_id)
{
  [[resource_table]] TileBuffer &tiles = srt.tiles;
  uint2 tile_coord = tiles.tile_coord(work_group.x);

  const ViewMatrices view = views.get(0);

  constexpr uint tile_size = uint(RAYTRACE_GROUP_SIZE);
  int2 texel_fullres = int2(local_id.xy + tile_coord * tile_size);
  if (!in_texture_range(texel_fullres, reader.gbuf_header_tx)) {
    return;
  }
  float2 center_uv = (float2(texel_fullres) + 0.5f) * uni.raytrace_buf.full_resolution_inv;

  float center_depth = reverse_z::read(texelFetch(srt.depth_tx, texel_fullres, 0).r);
  float3 center_P = view.point_screen_to_world(float3(center_uv, center_depth));

  ClosureUndetermined center_closure = reader.read_bin(texel_fullres, srt.closure_index);

  if (center_closure.type == CLOSURE_NONE_ID) {
    /* Output nothing. This shouldn't even be loaded. */
    return;
  }

  float roughness = closure_apparent_roughness_get(center_closure);
  float variance = imageLoadFast(srt.in_variance_img, texel_fullres).r;
  float3 in_radiance = imageLoadFast(srt.in_radiance_img, texel_fullres).rgb;

  bool is_background = (center_depth == 0.0f);
  bool is_smooth = (roughness < 0.05f);
  bool is_low_variance = (variance < 0.1f);

  /* Width of the box filter in pixels. */
  float filter_size_factor = saturate(roughness * 8.0f) * saturate(variance * 2.0);
  float filter_size = mix(0.0f, 9.0f, filter_size_factor);
  uint sample_count = uint(mix(1.0f, 15.0f, saturate(variance * 2.0)));

  if (is_smooth || is_background || is_low_variance) {
    /* Early out cases. */
    imageStoreFast(srt.out_radiance_img, texel_fullres, float4(in_radiance, 0.0f));
    return;
  }

  float2 noise = random::interleaved_gradient_2d(
      float2(texel_fullres) + 0.5f, float2(3, 5), float2(0.0f));
  noise += sampling.rng_2D_get(SAMPLING_RAYTRACE_W);

  /* In order to remove more fireflies, "tone-map" the color samples during the accumulation. */
  float3 accum_radiance = colorspace::log_from_scene_linear(in_radiance);
  float accum_weight = 1.0f;
  /* We want to resize the blur depending on the roughness and keep the amount of sample low.
   * So we do a random sampling around the center point. */
  for (uint i = 0u; i < sample_count; i++) {
    /* Essentially a box radius overtime. */
    float2 offset_f = (fract(random::hammersley_2d(i, sample_count) + noise) - 0.5f) * filter_size;
    int2 offset = int2(floor(offset_f + 0.5f));

    int2 sample_texel = texel_fullres + offset;
    if (!in_texture_range(sample_texel, srt.depth_tx)) {
      continue;
    }
    int3 sample_tile = int3(sample_texel / RAYTRACE_GROUP_SIZE, srt.closure_index);
    /* Make sure the sample has been processed and do not contain garbage data. */
    if (imageLoad(srt.tile_mask_img, sample_tile).r == 0u) {
      continue;
    }

    float sample_depth = reverse_z::read(texelFetch(srt.depth_tx, sample_texel, 0).r);
    float2 sample_uv = (float2(sample_texel) + 0.5f) * uni.raytrace_buf.full_resolution_inv;
    float3 sample_P = view.point_screen_to_world(float3(sample_uv, sample_depth));

    /* Background case. */
    if (sample_depth == 0.0f) {
      continue;
    }

    float3 radiance = imageLoadFast(srt.in_radiance_img, sample_texel).rgb;

    /* Do not gather unprocessed pixels. */
    if (all(equal(radiance, FLT_11_11_10_MAX))) {
      continue;
    }

    ClosureUndetermined sample_closure = reader.read_bin(sample_texel, srt.closure_index);

    if (sample_closure.type == CLOSURE_NONE_ID) {
      continue;
    }

    float gauss = filters::gaussian_factor(filter_size, 1.5f);

    /* TODO(fclem): Scene parameter. 10000.0f is dependent on scene scale. */
    float depth_weight = filters::planar_weight(center_closure.N, center_P, sample_P, 10000.0f);
    float spatial_weight = filters::gaussian_weight(gauss, length_squared(float2(offset)));
    float normal_weight = filters::angle_weight(center_closure.N, sample_closure.N);
    float weight = depth_weight * spatial_weight * normal_weight;

    accum_radiance += colorspace::log_from_scene_linear(radiance) * weight;
    accum_weight += weight;
  }

  float3 out_radiance = accum_radiance * safe_rcp(accum_weight);
  out_radiance = colorspace::scene_linear_from_log(out_radiance);

  imageStoreFast(srt.out_radiance_img, texel_fullres, float4(out_radiance, 0.0f));
}

struct ReflectedResolve {
  [[sampler(1)]] sampler2DDepth depth_tx;
  [[image(0, read, RAYTRACE_RADIANCE_FORMAT)]] image2D total_img;
  [[image(1, read, RAYTRACE_RADIANCE_FORMAT)]] image2D reflected_img;
  [[image(2, read, SFLOAT_32)]] image2D distance_img;
  [[image(3, read, RAYTRACE_VARIANCE_FORMAT)]] image2D variance_img;
  [[image(4, write, RAYTRACE_RADIANCE_FORMAT)]] image2D resolved_img;
  [[image(6, read, RAYTRACE_TILEMASK_FORMAT)]] uimage2DArray tile_mask_img;
  [[specialization_constant(0)]] int closure_index;
  [[resource_table]] TileBuffer tiles;
};

/* Symmetric pair exchanges in scene-linear space. Every accepted edge contributes
 * equal and opposite flux to its endpoints. Rejected weights stay at the center.
 * No temporal clipping, luminance rejection, or per-pixel weight renormalization. */
[[compute, local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE)]]
void reflected_main([[resource_table]] ReflectedResolve &srt,
                    [[resource_table]] const Uniform &uni,
                    [[resource_table]] const draw::View &views,
                    [[resource_table]] const gbuffer::Reader &reader,
                    [[work_group_id]] const uint3 work_group,
                    [[local_invocation_id]] const uint3 local_id)
{
  [[resource_table]] TileBuffer &tiles = srt.tiles;
  int2 p = int2(local_id.xy + tiles.tile_coord(work_group.x) * uint(RAYTRACE_GROUP_SIZE));
  int2 extent = imageSize(srt.total_img);
  if (any(greaterThanEqual(p, extent))) {
    return;
  }
  float3 base = imageLoadFast(srt.total_img, p).rgb;
  ClosureUndetermined a = reader.read_bin(p, srt.closure_index);
  if (a.type != CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID ||
      all(equal(base, FLT_11_11_10_MAX))) {
    imageStoreFast(srt.resolved_img, p, float4(base, 0.0f));
    return;
  }
  const ViewMatrices view = views.get(0);
  float2 inv = uni.raytrace_buf.full_resolution_inv;
  float depth = reverse_z::read(texelFetch(srt.depth_tx, p, 0).r);
  float3 P = view.point_screen_to_world(float3((float2(p) + 0.5f) * inv, depth));
  float rough = closure_apparent_roughness_get(a);
  float hit = imageLoadFast(srt.distance_img, p).r;
  float var_a = imageLoadFast(srt.variance_img, p).r;
  float3 gi = min(base, imageLoadFast(srt.reflected_img, p).rgb);
  float3 result = base;
  for (int j = -2; j <= 2; j++) {
    for (int i = -2; i <= 2; i++) {
      int2 q = p + int2(i, j);
      if ((i == 0 && j == 0) || any(lessThan(q, int2(0))) || any(greaterThanEqual(q, extent))) {
        continue;
      }
      if (imageLoad(srt.tile_mask_img, int3(q / RAYTRACE_GROUP_SIZE, srt.closure_index)).r == 0u) {
        continue;
      }
      ClosureUndetermined b = reader.read_bin(q, srt.closure_index);
      if (b.type != a.type) {
        continue;
      }
      float3 total = imageLoadFast(srt.total_img, q).rgb;
      if (all(equal(total, FLT_11_11_10_MAX))) {
        continue;
      }
      float r = closure_apparent_roughness_get(b);
      float d = reverse_z::read(texelFetch(srt.depth_tx, q, 0).r);
      float3 Q = view.point_screen_to_world(float3((float2(q) + 0.5f) * inv, d));
      float plane = max(abs(dot(P - Q, a.N)), abs(dot(P - Q, b.N)));
      float t = imageLoadFast(srt.distance_img, q).r;
      float sharp = 1.0f - smoothstep(0.025f, 0.18f, min(rough, r));
      float range = abs(hit - t) / max(0.02f, max(hit, t));
      float v = max(var_a, imageLoadFast(srt.variance_img, q).r);
      float w = exp2(-40.0f * max(0.0f, 1.0f - dot(a.N, b.N)) - square(plane * 160.0f) -
                     square(8.0f * (r - rough)) - sharp * square(6.0f * range)) / 25.0f;
      float3 indirect = min(total, imageLoadFast(srt.reflected_img, q).rgb);
      float direct_w = (1.0f - sharp) * mix(0.8f, 1.0f, saturate(v * 16.0f));
      result += w * ((indirect - gi) + direct_w * ((total - indirect) - (base - gi)));
    }
  }
  imageStoreFast(srt.resolved_img, p, float4(max(result, float3(0.0f)), 0.0f));
}

PipelineCompute reflected(reflected_main);


PipelineCompute spatial(spatial_main);
/* Interactive HWRT variant. U links address the actual previous jittered
 * receiver grid. Virtual projection is a second candidate only for a smooth
 * perspective reflection; it cannot identify independently moving hit objects. */
struct GuidedTemporal {
  [[resource_table]] DenoiseTemporal base;
  [[sampler(4)]] usampler2D ft_ray_links;
  [[sampler(5)]] usampler2D ft_ray_geom;
  [[sampler(6)]] usampler2D ft_ray_old;
  [[sampler(7)]] sampler2D ft_ray_features;
  [[sampler(8)]] usampler2D ft_hit_now;
  [[sampler(9)]] usampler2D ft_hit_old;
  [[push_constant]] const int2 ft_hit_offset;
  [[push_constant]] const bool ft_hit_pair;
  [[image(5, write, SFLOAT_16_16)]] image2D ft_ray_next;
  [[image(7, write, SFLOAT_16_16_16_16)]] image2DArray ft_spec_img;
  [[push_constant]] const bool ft_capture;
  [[push_constant]] const bool ft_direct_spec;
  [[push_constant]] const bool ft_ray_valid;
  [[push_constant]] const bool ft_ray_variance;
  [[push_constant]] const bool ft_ray_perspective;
  [[push_constant]] const bool ft_ray_stabilize;
};

/* Fractional metadata never changes the integer closure bin used to
 * publish RELAX. Let the SDK do its own virtual reprojection, and pass
 * only a disocclusion veto or a confidence reduction, never double motion. */
float specular_history_hint(const GuidedTemporal &srt, const RayTraceData &rt, int2 p)
{
  uint2 link = texelFetch(srt.ft_ray_links, p, 0).xy;
  if (link.y == 0u) {
    return 0.5f;
  }
  int scale = rt.trace_pixel_scale;
  int2 t = (p - rt.trace_pixel_offset + int2(scale / 2)) / scale;
  if (!in_texture_range(t, srt.ft_hit_now)) {
    return 0.5f;
  }
  uint2 tag = texelFetch(srt.ft_hit_now, t, 0).xy;
  if (tag.y == 0u) {
    return tag.x == 0u ? 0.0f : 0.5f;
  }
  int2 anchor = int2(int(link.x & 65535u), int(link.x >> 16u)) - 1;
  float4 weights = unpackUnorm4x8(link.y);
  float support = dot(weights, float4(1.0f));
  float2 d = unpackHalf2x16(tag.x);
  float2 fraction = float2(weights.y + weights.w, weights.z + weights.w) /
                    max(support, 1e-5f);
  float2 pos = (float2(anchor - srt.ft_hit_offset) + fraction + d) / float(scale);
  int2 first = int2(floor(pos));
  float2 sub = fract(pos);
  float mass = 0.0f;
  /* Project into the actual previous lattice, not the nearest shifted cell.
   * A tiny overlap cannot unblock a genuinely disoccluded sample. */
  for (int j = 0; j < 4; j++) {
    int2 offset = int2(j & 1, j >> 1);
    int2 old = first + offset;
    float2 tap = mix(1.0f - sub, sub, float2(offset));
    if (tap.x * tap.y <= 0.0f || !in_texture_range(old, srt.ft_hit_old)) {
      continue;
    }
    uint prior = texelFetch(srt.ft_hit_old, old, 0).y;
    if ((tag.y & 1048575u) == (prior & 1048575u) &&
        abs(int(tag.y >> 20u) - int(prior >> 20u)) <= 25) {
      mass += tap.x * tap.y;
    }
  }
  if (mass < 0.075f) {
    return 0.5f;
  }
  if (mass < 0.48f) {
    return 0.25f;
  }
  return support < 0.65f || dot(d, d) > 9.0f ? 0.25f : 0.0f;
}

[[compute, local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE)]]
void guided_main([[resource_table]] GuidedTemporal &srt,
                 [[resource_table]] const draw::View &views,
                 [[resource_table]] const Uniform &uni,
                 [[resource_table]] const ::gbuffer::Reader &reader,
                 [[work_group_id]] const uint3 group_id,
                 [[local_invocation_id]] const uint3 local_id)
{
  [[resource_table]] DenoiseTemporal &base = srt.base;
  [[resource_table]] TileBuffer &tiles = base.tiles;
  int2 p = int2(tiles.tile_coord(group_id.x) * uint(RAYTRACE_GROUP_SIZE) + local_id.xy);
  int2 size = imageSize(base.in_radiance_img);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  float3 now = imageLoadFast(base.in_radiance_img, p).rgb;
  float variance = srt.ft_ray_variance ? imageLoadFast(base.in_variance_img, p).r : 0.0f;
  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(size);
  float scene_depth = reverse_z::read(texelFetch(base.depth_tx, p, 0).r);
  float hit = imageLoadFast(base.hit_depth_img, p).r;
  float travel = view.depth_screen_to_view(scene_depth) - view.depth_screen_to_view(hit);
  gbuffer::Header header = reader.read_header(p);
  ClosureUndetermined cl = reader.read_bin(header, p, base.closure_index);
  bool surface = cl.type != CLOSURE_NONE_ID && !all(equal(now, FLT_11_11_10_MAX));
  float rough = surface ? closure_apparent_roughness_get(cl) : -1.0f;
  float distance_key = (travel >= 0.0f && travel < 1.0e5f) ? log2(1.0f + travel) : -1.0f;
  bool selected = false;
  if (srt.ft_capture && surface && cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
    float t = (travel > 0.0f && travel < 65000.0f) ? travel : 65000.0f;
    imageStore(srt.ft_spec_img, int3(p, 0), float4(colorspace::safe_color(now), t));
    float hint = 0.0f;
    if (srt.ft_hit_pair && rough < 0.12f && reduce_min(cl.color) > 0.32f) {
      hint = specular_history_hint(srt, uni.raytrace_buf, p);
    }
    imageStore(srt.ft_spec_img, int3(p, 1),
               float4(ddgi::oct_encode(cl.N), saturate(rough), float(base.closure_index + 1) + hint));
    /* The last GGX writer is the only one published by RELAX. Earlier
     * coat/base lobes still need their own guided signal. For the selected
     * lobe keep the current spatial result as a fallback if NRD fails. */
    selected = srt.ft_direct_spec;
    for (int k = 1; k < 3; ++k) {
      if (k > base.closure_index &&
          gbuffer::mode_to_closure_type(header.bin_type(uchar(k))) ==
              CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
        selected = false;
      }
    }
  }
  imageStore(srt.ft_ray_next, p, float4(distance_key, selected ? -1.0f : rough, 0.0f, 0.0f));
  if (selected) {
    /* RELAX is the only temporal and spatial owner. Publish the spatial
     * fallback even on a failed external call and bypass the legacy blur. */
    imageStoreFast(base.out_radiance_img, p, float4(colorspace::safe_color(now), 0.0f));
    if (srt.ft_ray_variance) {
      imageStoreFast(base.out_variance_img, p, float4(0.0f));
    }
    return;
  }
  uint2 link = texelFetch(srt.ft_ray_links, p, 0).xy;
  if (srt.ft_ray_valid && surface && link.y != 0u) {
    uint4 guide = texelFetch(srt.ft_ray_geom, p, 0);
    float3 normal = ddgi::oct_decode(unpackSnorm2x16(guide.y));
    int2 anchor = int2(int(link.x & 65535u), int(link.x >> 16u)) - 1;
    float4 support = unpackUnorm4x8(link.y);
    float virtual_mix = 0.0f;
    float2 virtual_xy = float2(p);
    if (srt.ft_ray_perspective && cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID &&
        distance_key > 0.0f && rough < 0.32f && hit > 0.0f && hit < 1.0f) {
      float3 Q = view.point_screen_to_world(float3(uv, hit));
      if (srt.ft_ray_stabilize) {
        /* The RTX query returns distance along the ray, not an axial Z offset.
         * Unfold a planar reflection along the incident ray. */
        float3 receiver = view.point_screen_to_world(float3(uv, scene_depth));
        Q = receiver - view.world_incident_vector(receiver) * travel;
      }
      float4 clip = uni.raytrace_buf.denoise_history_persmat * float4(Q, 1.0f);
      if (clip.w > 1.0e-6f) {
        float2 old_uv = clip.xy / clip.w * 0.5f + 0.5f;
        if (all(greaterThanEqual(old_uv, float2(0.0f))) && all(lessThan(old_uv, float2(1.0f)))) {
          virtual_xy = old_uv * float2(size) - 0.5f;
          float virtual_weight = srt.ft_ray_stabilize ? 0.98f : 0.82f;
          virtual_mix = virtual_weight * (1.0f - smoothstep(0.04f, 0.32f, rough));
        }
      }
    }
    float3 history = float3(0.0f);
    float prev_variance = 0.0f;
    float weight = 0.0f;
    for (int j = 0; j < 2; ++j) {
      if (j == 1 && virtual_mix == 0.0f) {
        break;
      }
      for (int k = 0; k < 4; ++k) {
        int2 off = int2(k & 1, k >> 1);
        int2 q = anchor + off;
        float tap = support[k] * (1.0f - virtual_mix);
        if (j == 1) {
          q = int2(floor(virtual_xy)) + off;
          float2 w = 1.0f - abs(float2(off) - fract(virtual_xy));
          if (srt.ft_ray_stabilize) {
            /* A bounded interpolation kernel reduces repeated bilinear
             * diffusion without introducing negative ringing lobes. */
            w = mix(w, w * w * (3.0f - 2.0f * w), 0.45f);
          }
          tap = virtual_mix * w.x * w.y;
        }
        if (tap <= 0.0f || !in_texture_range(q, base.radiance_history_tx)) {
          continue;
        }
        int3 tile = int3(q / RAYTRACE_GROUP_SIZE, base.closure_index);
        if (texelFetch(base.tilemask_history_tx, tile, 0).r == 0u) {
          continue;
        }
        uint4 old = texelFetch(srt.ft_ray_old, q, 0);
        if (old.z != guide.z || old.w != guide.w) {
          continue;
        }
        if (j == 1) {
          float3 old_normal = ddgi::oct_decode(unpackSnorm2x16(old.y));
          if (dot(normal, old_normal) < 0.985f ||
              abs(uintBitsToFloat(old.x) - uintBitsToFloat(guide.x)) >
                  0.08f * uintBitsToFloat(guide.x) + 0.01f) {
            continue;
          }
        }
        float2 features = texelFetch(srt.ft_ray_features, q, 0).xy;
        if (features.y < 0.0f || abs(rough - features.y) > 0.08f ||
            (distance_key < 0.0f) != (features.x < 0.0f)) {
          continue;
        }
        float3 old_rgb = texelFetch(base.radiance_history_tx, q, 0).rgb;
        if (all(equal(old_rgb, FLT_11_11_10_MAX)) || any(isnan(old_rgb)) || any(isinf(old_rgb))) {
          continue;
        }
        float delta = abs(distance_key - features.x);
        tap *= exp2(-square(delta / (0.12f + rough)));
        history += tap * old_rgb;
        if (srt.ft_ray_variance) {
          prev_variance += tap * texelFetch(base.variance_history_tx, q, 0).r;
        }
        weight += tap;
      }
    }
    if (weight > 0.12f) {
      LocalStatistics local = base.local_statistics_get(p, now);
      float3 color = colorspace::YCoCg_from_scene_linear(history / weight);
      float3 cur = colorspace::YCoCg_from_scene_linear(now);
      float response = smoothstep(1.0f, 4.0f, abs(color.x - cur.x) /
                                      (local.deviation.x + 0.02f * abs(cur.x) + 0.001f));
      float strength = distance_key < 0.0f ? 0.22f : mix(0.58f, 0.86f, saturate(rough * 4.0f));
      if (srt.ft_ray_stabilize && virtual_mix > 0.5f && distance_key > 0.0f) {
        /* For a smooth mirror the current sample can be a single bright
         * reflected GI path. Require spatial evidence before rejecting a
         * validated virtual hit. Bound the extra history at moving edges. */
        float movement = length(virtual_xy - float2(p));
        float calm = 1.0f - smoothstep(1.0f, 6.0f, movement);
        float level = max(0.001f, abs(local.mean.x) + abs(color.x));
        float residual = abs(local.mean.x - color.x) /
                         (local.deviation.x + 0.06f * level + 0.0005f);
        float change = smoothstep(1.1f, 3.2f, residual);
        response = mix(response, change, 0.65f + 0.35f * calm);
        float detail = smoothstep(0.12f, 0.42f, local.deviation.x / level);
        float3 margin = (0.35f * local.deviation + float3(0.035f * level)) *
                        (1.0f - change) * calm * (1.0f - detail);
        color = clamp(color, local.clamp_min - margin, local.clamp_max + margin);
        strength = mix(mix(0.76f, 0.94f, calm), mix(0.61f, 0.77f, calm), detail);
      }
      else {
        color = clamp(color, local.clamp_min, local.clamp_max);
      }
      float confidence = min(weight, 1.0f) * (1.0f - response);
      now = mix(now, colorspace::scene_linear_from_YCoCg(color), strength * confidence);
      if (srt.ft_ray_variance) {
        variance = sqrt(mix(square(variance), square(clamp(prev_variance / weight, 0.0f, 100.0f)),
                            0.75f * confidence));
      }
    }
  }
  imageStoreFast(base.out_radiance_img, p, float4(surface ? colorspace::safe_color(now) : now, 0.0f));
  if (srt.ft_ray_variance) {
    imageStoreFast(base.out_variance_img, p, float4(surface ? variance : 0.0f));
  }
}

struct NrdResolve {
  [[sampler(0)]] sampler2DArray ft_spec_tx;
  [[image(0, write, RAYTRACE_RADIANCE_FORMAT)]] image2D ft_out0;
  [[image(1, write, RAYTRACE_RADIANCE_FORMAT)]] image2D ft_out1;
  [[image(2, write, RAYTRACE_RADIANCE_FORMAT)]] image2D ft_out2;
};

[[compute, local_size(8, 8)]]
void nrd_resolve_main([[resource_table]] NrdResolve &srt,
                      [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  if (any(greaterThanEqual(p, textureSize(srt.ft_spec_tx, 0).xy))) {
    return;
  }
  int bin = int(texelFetch(srt.ft_spec_tx, int3(p, 1), 0).w);
  float4 v = texelFetch(srt.ft_spec_tx, int3(p, 0), 0);
  if (bin == 1) {
    imageStoreFast(srt.ft_out0, p, v);
  }
  else if (bin == 2) {
    imageStoreFast(srt.ft_out1, p, v);
  }
  else if (bin == 3) {
    imageStoreFast(srt.ft_out2, p, v);
  }
}

PipelineCompute nrd_resolve(nrd_resolve_main);
PipelineCompute guided(guided_main);
PipelineCompute temporal(temporal_main);
PipelineCompute bilateral(bilateral_main);

}  // namespace eevee::raytracing::denoise
