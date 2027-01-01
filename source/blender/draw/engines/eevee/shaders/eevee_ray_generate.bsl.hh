/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_bxdf.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "gpu_shader_codegen_lib.glsl"
#include "gpu_shader_math_matrix_construct.bsl.hh"

namespace eevee {

/* Returns view-space ray. */
BsdfSample ray_generate_direction(float2 noise,
                                  ClosureUndetermined cl,
                                  float3 V,
                                  Thickness thickness)
{
  float3 random_point_on_cylinder = sample_cylinder(noise);
  /* Bias the rays so we never get really high energy rays almost parallel to the surface. */
  constexpr float rng_bias = 0.08f;
  /* When modeling object thickness as a sphere, the outgoing rays are distributed uniformly
   * over the sphere. We don't want the RAY_BIAS in this case. */
  if (cl.type != CLOSURE_BSDF_TRANSLUCENT_ID || thickness.mode() == ThicknessMode::Slab) {
    random_point_on_cylinder.x = 1.0f - random_point_on_cylinder.x * (1.0f - rng_bias);
  }

  switch (cl.type) {
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
      bxdf_ggx_context_amend_transmission(cl, V, thickness);
      break;
    case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID:
    case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID:
    case CLOSURE_BSDF_TRANSLUCENT_ID:
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSDF_DIFFUSE_ID:
      break;
    case CLOSURE_NONE_ID:
      assert(false);
      break;
  }

  float3x3 tangent_to_world = from_up_axis(cl.N);

  BsdfSample samp;
  samp.pdf = 0.0f;
  samp.direction = float3(0.0f);
  switch (cl.type) {
    case CLOSURE_BSDF_TRANSLUCENT_ID:
      samp = bxdf_translucent_sample(random_point_on_cylinder, thickness);
      break;
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSDF_DIFFUSE_ID:
      samp = bxdf_diffuse_sample(random_point_on_cylinder);
      break;
    case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID: {
      samp = bxdf_ggx_sample_reflection(random_point_on_cylinder,
                                        V * tangent_to_world,
                                        square(to_closure_reflection(cl).roughness),
                                        true);
      break;
    }
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID: {
      samp = bxdf_ggx_sample_refraction(random_point_on_cylinder,
                                        V * tangent_to_world,
                                        square(to_closure_refraction(cl).roughness),
                                        to_closure_refraction(cl).ior,
                                        thickness,
                                        true);
      break;
    }
    case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID: {
      samp = bxdf_ggx_sample_reflection(random_point_on_cylinder,
                                        V * tangent_to_world,
                                        square(to_closure_thin_refraction(cl).roughness),
                                        true);
      samp.direction.z = -samp.direction.z;
      break;
    }
    case CLOSURE_NONE_ID:
      assert(false);
      break;
  }
  samp.direction = tangent_to_world * float3(samp.direction);

  return samp;
}

}  // namespace eevee

namespace eevee::raytracing {

struct RayGenerate {
  [[specialization_constant(0)]] int closure_index;

  [[storage(4, read)]] const uint (&tiles_coord_buf)[];
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D out_ray_data_img;
};

/**
 * Generate Ray direction along with other data that are then used
 * by the next pass to trace the rays.
 */
[[compute, local_size(RAYTRACE_GROUP_SIZE, RAYTRACE_GROUP_SIZE)]]
void generate_rays([[resource_table]] RayGenerate &srt,
                   [[resource_table]] const Uniform &uni,
                   [[resource_table]] const Sampling &sampling,
                   [[resource_table]] const UtilityTexture &util_tx,
                   [[resource_table]] const draw::View &views,
                   [[resource_table]] const gbuffer::Reader &reader,
                   [[work_group_id]] const uint3 group_id,
                   [[local_invocation_id]] const uint3 local_id)
{
  constexpr uint tile_size = uint(RAYTRACE_GROUP_SIZE);
  uint2 tile_coord = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
  int2 texel = int2(local_id.xy + tile_coord * tile_size);

  int2 texel_fullres = texel * uni.raytrace_buf.trace_pixel_scale +
                       uni.raytrace_buf.trace_pixel_offset;

  if (any(greaterThanEqual(texel, imageSize(srt.out_ray_data_img).xy))) {
    return;
  }
  if (any(greaterThanEqual(texel_fullres, uni.raytrace_buf.full_resolution))) {
    imageStoreFast(srt.out_ray_data_img, texel, float4(0.0f));
    return;
  }
  gbuffer::Header gbuf_header = reader.read_header(texel_fullres);
  ClosureUndetermined closure = reader.read_bin(texel_fullres, srt.closure_index);

  /* The independent diffuse gather owns its resolution and reconstruction history.
   * Keep the reflection queue available to every glossy or transmissive closure. */
  if (closure.type == CLOSURE_NONE_ID ||
      (closure.type == CLOSURE_BSDF_DIFFUSE_ID && (uni.raytrace_buf.hwrt_options & 32) != 0))
  {
    imageStore(srt.out_ray_data_img, texel, float4(0.0f));
    return;
  }

  const ViewMatrices view = views.get(0);

  float2 uv = (float2(texel_fullres) + 0.5f) / float2(textureSize(reader.gbuf_header_tx, 0).xy);
  float3 P = view.point_screen_to_world(float3(uv, 0.5f));
  float3 V = view.world_incident_vector(P);
  float2 noise = util_tx.fetch(float2(texel), UTIL_BLUE_NOISE_LAYER).rg;
  noise = fract(noise + sampling.rng_2D_get(SAMPLING_RAYTRACE_U));

  Thickness thickness = reader.read_thickness(gbuf_header, texel_fullres);

  BsdfSample samp = ray_generate_direction(noise.xy, closure, V, thickness);

  /* Store inverse pdf to speedup denoising.
   * Limit to the smallest non-0 value that the format can encode.
   * Strangely it does not correspond to the IEEE spec. */
  float inv_pdf = (samp.pdf == 0.0f) ? 0.0f : max(6e-8f, 1.0f / samp.pdf);
  imageStoreFast(srt.out_ray_data_img, texel, float4(samp.direction, inv_pdf));
}

/* The primary RT route consumes the same tile list and sampling dimensions
 * as the compatibility generator. Publish one indirect launch per target:
 * individual hardware rays and only the tiles needing the screen fallback. */
struct RayRoute {
  [[specialization_constant(0)]] int closure_index;
  [[storage(4, read)]] const uint (&tiles_coord_buf)[];
  [[storage(0, write)]] uint (&route_pixels)[];
  [[storage(1, read_write)]] uint (&route_dispatch)[];
  [[storage(2, write)]] uint (&screen_tiles)[];
  [[storage(3, read_write)]] uint (&screen_dispatch)[];
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D out_ray_data_img;
  [[image(1, write, RAYTRACE_RAYTIME_FORMAT)]] image2D route_time_img;
  [[image(2, write, RAYTRACE_RADIANCE_FORMAT)]] image2D route_color_img;
  [[shared]] uint live[2];
  [[shared]] uint fallback_count;
  [[shared]] uint base_index;
};

[[compute, local_size(8, 8)]]
void generate_route([[resource_table]] RayRoute &srt,
                    [[resource_table]] const Uniform &uni,
                    [[resource_table]] const Sampling &sampling,
                    [[resource_table]] const UtilityTexture &util_tx,
                    [[resource_table]] const draw::View &views,
                    [[resource_table]] const gbuffer::Reader &reader,
                    [[work_group_id]] const uint3 group_id,
                    [[local_invocation_id]] const uint3 local_id)
{
  uint lane = local_id.y * 8u + local_id.x;
  if (lane < 2u) {
    srt.live[lane] = 0u;
  }
  if (lane == 0u) {
    srt.fallback_count = 0u;
  }
  barrier();
  uint encoded_tile = srt.tiles_coord_buf[group_id.x];
  int2 t = int2(local_id.xy + unpackUvec2x16(encoded_tile) * 8u);
  int2 size = imageSize(srt.out_ray_data_img).xy;
  bool dispatch_ray = false;
  uint bit = 1u << (lane & 31u);
  if (all(lessThan(t, size))) {
    int2 p = t * uni.raytrace_buf.trace_pixel_scale + uni.raytrace_buf.trace_pixel_offset;
    float4 ray = float4(0.0f);
    if (all(lessThan(p, uni.raytrace_buf.full_resolution))) {
      gbuffer::Header h = reader.read_header(p);
      ClosureUndetermined cl = reader.read_bin(h, p, srt.closure_index);
      bool independent = cl.type == CLOSURE_BSDF_DIFFUSE_ID &&
                         (uni.raytrace_buf.hwrt_options & 32) != 0;
      if (cl.type != CLOSURE_NONE_ID && !independent) {
        const ViewMatrices view = views.get(0);
        float2 uv = (float2(p) + 0.5f) / float2(textureSize(reader.gbuf_header_tx, 0).xy);
        float3 V = view.world_incident_vector(view.point_screen_to_world(float3(uv, 0.5f)));
        float2 xi = fract(util_tx.fetch(float2(t), UTIL_BLUE_NOISE_LAYER).rg +
                          sampling.rng_2D_get(SAMPLING_RAYTRACE_U));
        BsdfSample sample_ray = ray_generate_direction(xi, cl, V, reader.read_thickness(h, p));
        if (sample_ray.pdf > 0.0f) {
          ray = float4(sample_ray.direction, max(6.0e-8f, 1.0f / sample_ray.pdf));
          dispatch_ray = rt_lobe_eligible(cl, closure_apparent_roughness_get(cl),
                                          uni.raytrace_buf.hwrt_max_roughness,
                                          uni.raytrace_buf.hwrt_options);
          if (dispatch_ray) {
            atomicOr(srt.live[lane >> 5u], bit);
          }
          else {
            atomicOr(srt.fallback_count, 1u);
          }
        }
      }
    }
    imageStoreFast(srt.out_ray_data_img, t, ray);
    if (ray.w == 0.0f) {
      imageStoreFast(srt.route_time_img, t, float4(0.0f));
      imageStoreFast(srt.route_color_img, t, float4(0.0f));
    }
  }
  barrier();
  uint n = uint(bitCount(srt.live[0])) + uint(bitCount(srt.live[1]));
  if (lane == 0u) {
    if (n != 0u) {
      uint begin = atomicAdd(srt.route_dispatch[3], n);
      srt.base_index = begin;
      atomicMax(srt.route_dispatch[0], (begin + n + 63u) / 64u);
      if (begin == 0u) {
        atomicExchange(srt.route_dispatch[1], 1u);
        atomicExchange(srt.route_dispatch[2], 1u);
      }
    }
    if (srt.fallback_count != 0u) {
      uint next = atomicAdd(srt.screen_dispatch[0], 1u);
      srt.screen_tiles[next] = encoded_tile;
      if (next == 0u) {
        atomicExchange(srt.screen_dispatch[1], 1u);
        atomicExchange(srt.screen_dispatch[2], 1u);
      }
    }
  }
  barrier();
  if (dispatch_ray) {
    uint offset = uint(bitCount(srt.live[lane >> 5u] & (bit - 1u))) +
                  (lane >= 32u ? uint(bitCount(srt.live[0])) : 0u);
    srt.route_pixels[srt.base_index + offset] = uint(t.y * size.x + t.x);
  }
}

}  // namespace eevee::raytracing

PipelineCompute eevee_ray_generate(eevee::raytracing::generate_rays);
PipelineCompute eevee_hwrt_ray_route(eevee::raytracing::generate_route);
