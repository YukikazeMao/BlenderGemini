/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_lightprobe_sphere.bsl.hh"
#include "eevee_rt_shading_lib.bsl.hh"

namespace eevee::hwrt {

struct HitMaps {
  [[storage(11, read)]] const uint4 (&hit_uv)[];
  [[storage(12, read)]] const float4 (&hit_params)[];
  [[sampler(2)]] sampler2DArray hit_repeat_tx;
  [[sampler(3)]] sampler2DArray hit_clamp_tx;
};

/* The two sampler states share the same array. Use the hardware repeat path for
 * seamless interpolation across integer UVs. Extend, Clip and Mirror clamp at edges. */
float3 sample_channel(const HitMaps &srt, uint base, int c, float layer, float2 uv, float lod)
{
  float4 u = srt.hit_params[base + 4u + 2u * uint(c)];
  float4 v = srt.hit_params[base + 5u + 2u * uint(c)];
  float2 st = float2(dot(u.xyz, float3(uv, 1.0f)), dot(v.xyz, float3(uv, 1.0f)));
  int flags = int(u.w);
  int extend = flags & 3;
  int channel = (flags >> 2) & 7;
  if (extend == 2 && (any(lessThan(st, float2(0.0f))) || any(greaterThan(st, float2(1.0f))))) {
    return float3(0.0f);
  }
  if (extend == 3) {
    st = 1.0f - abs(fract(st * 0.5f) * 2.0f - 1.0f);
  }
  float level = clamp(lod + v.w, 0.0f, 8.0f);
  if ((flags & 32) != 0) {
    level = floor(level + 0.5f);
    float dim = exp2(8.0f - level);
    st = (floor(st * dim) + 0.5f) / dim;
  }
  float4 color = extend == 0 ? textureLod(srt.hit_repeat_tx, float3(st, layer), level) :
                               textureLod(srt.hit_clamp_tx, float3(st, layer), level);
  return (channel == 0 ? color.rgb : float3(color[clamp(channel - 1, 0, 3)])) *
         srt.hit_params[base + 2u][c];
}

DDGIMaterial sample_material(const HitMaps &srt,
                             DDGIMaterial mat,
                             uint slot,
                             uint triangle,
                             float2 bary,
                             float area_inv,
                             float footprint)
{
  uint base = slot * 12u;
  float4 layers = srt.hit_params[base + 3u];
  if (all(lessThan(layers, float4(0.0f)))) {
    return mat;
  }
  uint4 packed_uv = srt.hit_uv[triangle];
  if (packed_uv.w == 0xffffffffu || !(area_inv > 1e-18f)) {
    return mat;
  }
  float2 uv = unpackHalf2x16(packed_uv.x) * (1.0f - bary.x - bary.y) +
              unpackHalf2x16(packed_uv.y) * bary.x + unpackHalf2x16(packed_uv.z) * bary.y;
  float lod = log2(max(1e-8f, footprint * 256.0f)) +
              0.5f * (uintBitsToFloat(packed_uv.w) + log2(area_inv));
  if (layers.x >= 0.0f || layers.z >= 0.0f) {
    float4 raw = srt.hit_params[base];
    float4 dielectric = srt.hit_params[base + 1u];
    float3 albedo = raw.rgb;
    float metal = raw.w;
    if (layers.x >= 0.0f) {
      albedo = saturate(sample_channel(srt, base, 0, layers.x, uv, lod));
    }
    if (layers.z >= 0.0f) {
      metal = saturate(dot(sample_channel(srt, base, 2, layers.z, uv, lod),
                           float3(0.2126f, 0.7152f, 0.0722f)));
    }
    float3 f0 = saturate(mix(dielectric.rgb, albedo, metal));
    mat.specular_f0_and_f90 = float4(f0, saturate(max(metal, 50.0f * max(f0.x, max(f0.y, f0.z)))));
    mat.diffuse_and_roughness.rgb = albedo * (1.0f - metal) * dielectric.w;
  }
  if (layers.y >= 0.0f) {
    mat.diffuse_and_roughness.w = saturate(dot(sample_channel(srt, base, 1, layers.y, uv, lod),
                                               float3(0.2126f, 0.7152f, 0.0722f)));
  }
  if (layers.w >= 0.0f) {
    mat.emissive.rgb = max(float3(0.0f), sample_channel(srt, base, 3, layers.w, uv, lod));
  }
  return mat;
}


/* Keep the per-pixel scramble fixed. The low-discrepancy rotation changes at each
 * EEVEE sample, and Hammersley stratifies multiple rays within the same sample. */
float2 diffuse_sample(uint2 pixel, uint sequence, int j, int count)
{
  float2 scramble = float2(hash_uint3_to_float(pixel.x, pixel.y, 0x40ca195du),
                           hash_uint3_to_float(pixel.y, pixel.x, 0xae3e6253u));
  float2 step = float2(0.754877666f, 0.569840296f) * float(sequence & 65535u);
  return fract(scramble + step + random::hammersley_2d(j, count));
}

float3 cosine_direction(float3 N, float2 u)
{
  float2 xy = sample_disk(u);
  float3 tangent, bitangent;
  make_orthonormal_basis(N, tangent, bitangent);
  return float3x3(tangent, bitangent, N) * float3(xy, sqrt(max(0.0f, 1.0f - dot(xy, xy))));
}

/* A miss sees the world, never a blended local probe or a second copy of ambient
 * lighting. score is saturated, so 1.0 selects the terminal, global sphere. */
float3 world_radiance(const LightprobeSphereRenderData &spheres, float3 L)
{
  int world = max(spheres.select_probe(float3(0.0f), 1.0f), 0);
  return spheres.sample_probe(L, 0.0f, spheres.lightprobe_sphere_buf[world].atlas_coord).rgb;
}

/* The cos(theta)/pi PDF cancels the receiver Lambert kernel. Return incident
 * radiance; the primary closure tint is applied once in deferred combine. */
float4 gather_diffuse(const ddgi::RayTrace &scene,
                      const HitMaps &maps,
                      const LightprobeSphereRenderData &spheres,
                      int light_count,
                      bool textured,
                      float3 point,
                      float3 normal,
                      float3 direction,
                      float max_distance,
                      float max_value,
                      float footprint,
                      uint3 seed,
                      uint &events)
{
  /* The diagnostic specialization reads 8 bits each for paths, opaque hits and
   * direct evaluations. At most 64 samples. Other specializations discard it. */
  events += 1u;
  float bias = max(0.00012f, reduce_max(abs(point)) * 1.5e-6f);
  float3 origin = point + normal * bias + direction * (bias * 0.25f);
  rayQuery q;
  rayQueryInitialize(q, scene.scene_as, gpu_RayFlagsOpaque, 0x01u, origin,
                     0.25f * bias, direction, max_distance);
  while (rayQueryProceed(q)) {
  }
  float distance = max_distance;
  float3 result;
  if (rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone) {
    events += 256u;
    distance = rayQueryGetIntersectionT(q, true);
    uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
    uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
    uint4 instance = scene.instance_buf[inst_id];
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
    float3 P = origin + direction * distance;
    if (textured) {
      float inv_area = abs(dot(normal_matrix[0], cross(normal_matrix[1], normal_matrix[2]))) /
                       max(length(area_normal), 1e-16f);
      float cone = max(footprint, distance * 0.001f);
      mat = sample_material(maps, mat, instance.y + min(tri.w & 65535u, instance.z - 1u),
                            instance.x + prim_id, bary, inv_area, cone / max(dot(Ng, V), 0.1f));
    }
    float3 fresnel = ddgi::reflection_fresnel(mat.specular_f0_and_f90, dot(N, V));
    float3 diff = mat.diffuse_and_roughness.rgb * (1.0f - fresnel);
    result = mat.emissive.rgb;
    if (any(greaterThan(diff, float3(1e-6f)))) {
      /* Evaluate every light on this reference path. Shared cookies, blocker and
       * override data are already synchronized by RTScene. */
      events += 65536u;
      result += ddgi::eval_direct_lights_impl(scene, light_count, inst_id, P, N, Ng, V, diff,
                                               float4(0.0f), mat.diffuse_and_roughness.w,
                                               seed, 0, true);
    }
  }
  else {
    result = world_radiance(spheres, direction);
  }
  if (max_value > 0.0f) {
    result *= max_value / max(max_value, reduce_max(abs(result)));
  }
  return float4(result, min(distance, 65000.0f));
}

}  // namespace eevee::hwrt
