/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_lightprobe.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_rt_shading_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "eevee_hwrt_surface.bsl.hh"
#include "eevee_hwrt_cache.bsl.hh"

namespace eevee::hwrt {

/* The first three words are a DispatchCommand. Word 3 stores the exact live count.
 * The host clears all four before the producer and checks the single-axis limit. */
struct Compact {
  [[storage(5, read)]] const uint (&tiles_coord_buf)[];
  [[storage(7, write)]] uint (&pixel_buf)[];
  [[storage(9, read_write)]] uint (&out_cmd)[];
  [[image(1, read, RAYTRACE_RAYTIME_FORMAT)]] const image2D ray_time_img;
  [[shared]] uint count;
  [[shared]] uint base_index;
};

[[compute, local_size(64, 1, 1)]]
void compact([[resource_table]] Compact &srt,
             [[work_group_id]] const uint3 group_id,
             [[local_invocation_index]] const uint lane)
{
  uint2 tile = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
  int2 px = int2(tile * 8u + uint2(lane % 8u, lane / 8u));
  int2 size = imageSize(srt.ray_time_img).xy;
  if (lane == 0u) {
    srt.count = 0u;
  }
  barrier();
  bool active_ray = all(lessThan(px, size)) && imageLoad(srt.ray_time_img, px).r < 0.0f;
  uint rank = 0u;
  if (active_ray) {
    rank = atomicAdd(srt.count, 1u);
  }
  barrier();
  if (lane == 0u && srt.count > 0u) {
    srt.base_index = atomicAdd(srt.out_cmd[3], srt.count);
    atomicMax(srt.out_cmd[0], (srt.base_index + srt.count + 63u) / 64u);
    if (srt.base_index == 0u) {
      atomicExchange(srt.out_cmd[1], 1u);
      atomicExchange(srt.out_cmd[2], 1u);
    }
  }
  barrier();
  if (active_ray) {
    srt.pixel_buf[srt.base_index + rank] = uint(px.y * size.x + px.x);
  }
}

struct Trace {
  [[specialization_constant(false)]] bool second;
  [[storage(5, read)]] const uint (&tiles_coord_buf)[];
  [[storage(7, read)]] const uint (&pixel_buf)[];
  [[storage(8, read_write)]] uint4 (&bounce_buf)[];
  [[storage(9, read_write)]] uint (&out_cmd)[];
  [[storage(10, read)]] const uint (&in_cmd)[];
  [[resource_table]] HitMaps maps;
  [[sampler(1)]] sampler2DDepth depth_tx;
  [[image(0, read, SFLOAT_16_16_16_16)]] const image2D ray_data_img;
  [[image(1, read_write, RAYTRACE_RAYTIME_FORMAT)]] image2D ray_time_img;
  [[image(2, read_write, RAYTRACE_RADIANCE_FORMAT)]] image2D ray_radiance_img;
};

/* Only a diagnostic pipeline writes these. Exactly one invocation for each
 * active pixel per dispatch, independent buffers per closure and bounce. */
struct ObservePaths {
  [[storage(6, write)]] uint4 (&path_observations)[];

  void state(uint pixel, uint status)
  {
    path_observations[pixel * 4u] = uint4(status, 0u, 0u, 0u);
  }

  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, uint3 surface, CacheCandidate &item, float3 &value)
  {
    return false;
  }
  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 value, uint events)
  {
    uint base = pixel * 4u;
    path_observations[base] = uint4(3u, surface);
    path_observations[base + 1u] = uint4(floatBitsToUint(P), floatBitsToUint(distance));
    path_observations[base + 2u] = uint4(packSnorm2x16(ddgi::oct_encode(N)),
                                         packSnorm2x16(ddgi::oct_encode(Ng)),
                                         floatBitsToUint(roughness), floatBitsToUint(cone));
    path_observations[base + 3u] = uint4(floatBitsToUint(value), events);
  }
};

struct NoObservation {
  bool unused;
  void state(uint pixel, uint status) {}
  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, uint3 surface, CacheCandidate &item, float3 &value)
  {
    return false;
  }
  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 value, uint events) {}
};

template<typename VolumeT, typename ObserverT>
void trace_impl(Trace &srt,
           ObserverT &observer,
           const ddgi::RayTrace &scene,
           const VolumeT &gi,
           const LightprobeRenderData &probes,
           const Uniform &uni,
           const draw::View &views,
           const gbuffer::Reader &reader,
           const uint3 group_id,
           const uint lane)
{
  const RayTraceData rt = uni.raytrace_buf;
  int2 size = imageSize(srt.ray_time_img).xy;
  uint idx = group_id.x * 64u + lane;
  bool use_queue = (rt.hwrt_options & 1) != 0;
  bool debug_hit = (rt.hwrt_options & 4) != 0;
  float3 origin;
  float3 direction;
  float3 throughput = float3(1.0f);
  float roughness;
  bool glossy = false;
  float cone = 0.0f;
  int2 px;
  if (srt.second) {
    if (idx >= min(srt.in_cmd[3], uint(rt.hwrt_queue_limit))) {
      return;
    }
    uint4 a = srt.bounce_buf[2u * idx];
    uint4 b = srt.bounce_buf[2u * idx + 1u];
    origin = uintBitsToFloat(a.xyz);
    direction = ddgi::oct_decode(unpackSnorm2x16(a.w));
    px = int2(b.x % uint(size.x), b.x / uint(size.x));
    float2 blue_roughness = unpackHalf2x16(b.z);
    throughput = float3(unpackHalf2x16(b.y), blue_roughness.x);
    roughness = blue_roughness.y;
    cone = uintBitsToFloat(b.w);
  }
  else {
    if (use_queue) {
      if (idx >= srt.in_cmd[3]) {
        return;
      }
      uint coord = srt.pixel_buf[idx];
      px = int2(coord % uint(size.x), coord / uint(size.x));
    }
    else {
      uint2 tile = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
      px = int2(tile * 8u + uint2(lane % 8u, lane / 8u));
      if (any(greaterThanEqual(px, size)) || imageLoad(srt.ray_time_img, px).r >= 0.0f) {
        return;
      }
    }
    int2 full_px = px * rt.trace_pixel_scale + rt.trace_pixel_offset;
    float depth = reverse_z::read(texelFetch(srt.depth_tx, full_px, 0).r);
    float2 uv = (float2(full_px) + 0.5f) * rt.full_resolution_inv;
    const ViewMatrices view = views.get(0);
    origin = view.point_screen_to_world(float3(uv, depth));
    direction = safe_normalize(imageLoadFast(srt.ray_data_img, px).xyz);
    ClosureUndetermined cl = reader.read_bin(full_px, rt.closure_index);
    roughness = closure_apparent_roughness_get(cl);
    glossy = cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID;
    float bias = max(0.0005f, 0.00001f * length(origin));
    origin += cl.N * bias;
  }

  uint path_pixel = uint(px.y * size.x + px.x);
  rayQuery q;
  rayQueryInitialize(q, scene.scene_as, gpu_RayFlagsOpaque, 0xFFu, origin, 0.0005f,
                     direction, rt.hwrt_max_distance);
  while (rayQueryProceed(q)) {
  }
  bool hit = rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone;
  float distance_out = 10000.0f;
  float3 radiance = float3(0.0f);
  if (!hit) {
    observer.state(path_pixel, 1u);
    LightProbeSample sky = probes.load(float2(px), origin, direction, -direction);
    radiance = probes.eval_direction(sky, origin, direction, roughness);
  }
  else {
    distance_out = rayQueryGetIntersectionT(q, true);
    uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
    uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
    uint4 instance = scene.instance_buf[min(inst_id, uint(rt.hwrt_instances - 1))];
    uint4 tri = scene.tri_normal_buf[instance.x + prim_id];
    DDGIMaterial mat = scene.material_buf[instance.y + min(tri.w & 65535u, instance.z - 1u)];
    float2 bary = rayQueryGetIntersectionBarycentrics(q, true);
    float3 local_n = ddgi::oct_decode(unpackSnorm2x16(tri.x)) * (1.0f - bary.x - bary.y) +
                     ddgi::oct_decode(unpackSnorm2x16(tri.y)) * bary.x +
                     ddgi::oct_decode(unpackSnorm2x16(tri.z)) * bary.y;
    float4x3 inv = rayQueryGetIntersectionWorldToObject(q, true);
    float3x3 normal_matrix = transpose(float3x3(inv[0], inv[1], inv[2]));
    float3 area_normal = normal_matrix * ddgi::oct_decode(unpackSnorm4x8(tri.w).zw);
    float3 Ng = safe_normalize(area_normal);
    float3 N = safe_normalize(normal_matrix * local_n);
    if (dot(Ng, direction) > 0.0f) {
      Ng = -Ng;
      N = -N;
    }
    float3 V = -direction;
    N = safe_normalize(N + max(1e-4f - dot(N, V), 0.0f) * V);
    float3 P = origin + direction * distance_out;
    if ((rt.hwrt_options & 16) != 0) {
      const ViewMatrices camera = views.get(0);
      float pixel = 2.0f * rt.full_resolution_inv.x * float(rt.trace_pixel_scale) /
                    max(abs(camera.winmat[0][0]), 1e-6f);
      if (camera.is_perspective()) {
        cone += pixel * (distance_out + (srt.second ? 0.0f :
                              abs((camera.viewmat * float4(origin, 1.0f)).z)));
      }
      else if (!srt.second) {
        cone = pixel;
      }
      cone += distance_out * min(roughness * roughness, 0.25f);
      float inv_area = abs(dot(normal_matrix[0], cross(normal_matrix[1], normal_matrix[2]))) /
                       max(length(area_normal), 1e-16f);
      mat = sample_material(srt.maps, mat, instance.y + min(tri.w & 65535u, instance.z - 1u),
                            instance.x + prim_id, bary, inv_area, cone / max(dot(Ng, V), 0.1f));
    }
    float r = mat.diffuse_and_roughness.w;
    float3 F = ddgi::reflection_fresnel(mat.specular_f0_and_f90, dot(N, V));
    float3 diff = mat.diffuse_and_roughness.rgb * (1.0f - F);
    uint seed = uint(rt.hwrt_sample) * 65537u + uint(rt.closure_index) * 131u +
                (srt.second ? 8191u : 0u);
    radiance = ddgi::eval_direct_lights(scene, rt.hwrt_lights, inst_id, P, N, Ng, V, diff,
                                        mat.specular_f0_and_f90, r, uint3(uint2(px), seed),
                                        rt.hwrt_shadow_samples);
    radiance += mat.emissive.rgb;
    LightProbeSample samp = probes.load(float2(px), P, Ng, V);
    if (any(greaterThan(diff, float3(1e-5f)))) {
      float3 indirect = samp.volume_irradiance.evaluate_lambert(N).rgb;
      if (gi.allow_hardware_gather() && (rt.hwrt_options & 64) != 0) {
        /* A reflected point may be off camera. Do not reuse a primary screen-space
         * value or the radiance of a baked irradiance volume for this intersection. */
        indirect = float3(0.0f);
        CacheCandidate item = {uint4(0u), 0u, 0u, 0u, false};
        uint3 surface = uint3(inst_id, prim_id, tri.w & 65535u);
        if (!observer.lookup(path_pixel, glossy, roughness, distance_out, P, N, Ng, cone,
                             surface, item, indirect)) {
          uint events = 0u;
          int count = clamp(rt.hwrt_diffuse_samples, 1, 64);
          uint2 pixel = uint2(px) + uint2(1013u, 991u);
          for (int j = 0; j < count; j++) {
            float2 u = diffuse_sample(pixel, uint(rt.hwrt_sample), j, count);
            float3 L = cosine_direction(N, u);
            if (dot(Ng, L) > 0.0f) {
              uint3 bounce_seed = uint3(pixel, seed + uint(j) * 127u + 31u);
              indirect += gather_diffuse(scene, srt.maps, probes.spheres, rt.hwrt_lights,
                                          (rt.hwrt_options & 128) != 0, P, Ng, L,
                                          rt.hwrt_diffuse_distance, rt.hwrt_diffuse_clamp,
                                          max(cone, 0.001f), bounce_seed, events).rgb;
            }
          }
          indirect /= float(count);
          observer.diffuse_path(item, path_pixel, surface, P,
                                distance_out, N, Ng, roughness, cone, indirect, events);
        }
      }
      else if (gi.is_enabled()) {
        indirect += gi.sample_radiance(P, N, V, N, true, false).diffuse *
                    gi.intensity();
      }
      radiance += diff * indirect;
    }
    else {
      observer.state(path_pixel, 2u);
    }
    float3 R = bxdf_ggx_dominant_direction_reflection(N, V, r);
    bool queued = false;
    if (!srt.second && rt.hwrt_queue_limit > 0 && r < 0.25f &&
        max(F.x, max(F.y, F.z)) > 0.15f && dot(R, Ng) > 0.0f) {
      uint slot = atomicAdd(srt.out_cmd[3], 1u);
      if (slot < uint(rt.hwrt_queue_limit)) {
        float3 start = P + Ng * max(0.0005f, 0.00001f * length(P));
        srt.bounce_buf[2u * slot] = uint4(floatBitsToUint(start), packSnorm2x16(ddgi::oct_encode(R)));
        srt.bounce_buf[2u * slot + 1u] = uint4(uint(px.y * size.x + px.x),
                                                packHalf2x16(F.xy), packHalf2x16(float2(F.z, r)), floatBitsToUint(cone));
        if ((slot & 63u) == 0u) {
          atomicMax(srt.out_cmd[0], slot / 64u + 1u);
          if (slot == 0u) {
            atomicExchange(srt.out_cmd[1], 1u);
            atomicExchange(srt.out_cmd[2], 1u);
          }
        }
        queued = true;
      }
    }
    if (!queued) {
      radiance += F * probes.eval_direction(samp, P, R, r);
    }
  }
  if (srt.second) {
    radiance = imageLoadFast(srt.ray_radiance_img, px).rgb + throughput * radiance;
  }
  else {
    imageStoreFast(srt.ray_time_img, px, float4(distance_out));
  }
  if (any(isnan(radiance)) || any(isinf(radiance))) {
    radiance = float3(0.0f);
  }
  radiance = colorspace::brightness_clamp_max(max(radiance, float3(0.0f)),
                                             uni.uniform_buf.clamp.surface_indirect);
  if (debug_hit) {
    radiance = srt.second ? float3(3.0f, 0.65f, 0.02f) :
                           (hit ? float3(0.02f, 2.0f, 0.1f) : float3(0.05f, 0.25f, 3.0f));
  }
  imageStoreFast(srt.ray_radiance_img, px, float4(radiance, 0.0f));
}

template void trace_impl<eevee::ddgi::DDGIResources, NoObservation>(
    Trace &,
    NoObservation &,
    const ddgi::RayTrace &,
    const eevee::ddgi::DDGIResources &,
    const LightprobeRenderData &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);
template void trace_impl<eevee::ddgi::NoVolume, NoObservation>(
    Trace &,
    NoObservation &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const LightprobeRenderData &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

template void trace_impl<eevee::ddgi::NoVolume, ObservePaths>(
    Trace &,
    ObservePaths &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const LightprobeRenderData &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

template void trace_impl<eevee::ddgi::NoVolume, SurfaceCache>(
    Trace &,
    SurfaceCache &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const LightprobeRenderData &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

[[compute, local_size(64, 1, 1)]]
void trace([[resource_table]] Trace &srt,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const ddgi::DDGIResources &gi,
           [[resource_table]] const LightprobeRenderData &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  NoObservation empty = {false};
  trace_impl(srt, empty, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_surface([[resource_table]] Trace &srt,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const LightprobeRenderData &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  NoObservation empty = {false};
  trace_impl(srt, empty, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_observe([[resource_table]] Trace &srt,
           [[resource_table]] ObservePaths &paths,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const LightprobeRenderData &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  trace_impl(srt, paths, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_cached([[resource_table]] Trace &srt,
           [[resource_table]] SurfaceCache &paths,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const LightprobeRenderData &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  trace_impl(srt, paths, scene, gi, probes, uni, views, reader, group_id, lane);
}

}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_compact(eevee::hwrt::compact);
PipelineCompute eevee_hwrt_trace(eevee::hwrt::trace);

PipelineCompute eevee_hwrt_reflection(eevee::hwrt::trace_surface);
PipelineCompute eevee_hwrt_observe(eevee::hwrt::trace_observe);
PipelineCompute eevee_hwrt_reflection_cached(eevee::hwrt::trace_cached);
