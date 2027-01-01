/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once
#include "eevee_rt_shading_lib.bsl.hh"

namespace eevee::ddgi {

struct ProbeOutput {
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D ddgi_ray_hit_img;
};

[[compute, local_size(32, 1, 1)]]
void ray_trace_main([[global_invocation_id]] const uint3 global_id,
                    [[resource_table]] ProbeOutput &out_probe,
                    [[resource_table]] RayTrace &srt,
                    [[resource_table]] const DDGIResources &ddgi)
{
  int ray_idx = int(global_id.x);
  int probe_idx = int(global_id.y);

  int3 counts = ddgi.probe_counts();
  int rays_per_probe = ddgi.ddgi_data.probe_counts_and_rays.w;
  int total_probes = counts.x * counts.y * counts.z;

  if (ray_idx >= rays_per_probe || probe_idx >= total_probes) {
    return;
  }

  int3 probe_coord = probe_index_to_coord(probe_idx, counts);
  float4 probe_meta = ddgi.load_probe_data(probe_coord);
  float max_ray_dist = ddgi.ddgi_data.params.z;

  /* Inactive probes only trace a minimal subset for reactivation checks. */
  if (probe_meta.w > 0.5f && ray_idx >= 32) {
    imageStore(out_probe.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(0.0f, 0.0f, 0.0f, max_ray_dist));
    return;
  }

  float3 local_pos = probe_local_pos_raw(ddgi.ddgi_data, probe_coord) + probe_meta.xyz;
  float3 ray_origin = (ddgi.ddgi_data.volume_to_world * float4(local_pos, 1.0f)).xyz;
  /* The prefix of a larger Fibonacci sphere covers only a spherical cap.
   * Match the classifier's full-sphere sequence for the reactivation budget. */
  int trace_count = probe_meta.w > 0.5f ? min(rays_per_probe, 32) : rays_per_probe;
  float3 ray_dir = ray_direction(ray_idx, trace_count, ddgi.ddgi_data.random_rotation_quat);

  rayQuery q;
  rayQueryInitialize(
      q, srt.scene_as, gpu_RayFlagsOpaque, 0xFFu, ray_origin, 0.005f, ray_dir, max_ray_dist);
  while (rayQueryProceed(q)) {
  }

  if (rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone) {
    /* Miss: NEVER sample World environment lighting; write 0 radiance + max_ray_dist. */
    imageStore(
        out_probe.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(0.0f, 0.0f, 0.0f, max_ray_dist));
    return;
  }

  float hit_t = rayQueryGetIntersectionT(q, true);
  bool front_face = rayQueryGetIntersectionFrontFace(q, true);

  uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
  uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
  uint instance_count = uint(max(ddgi.ddgi_data.flags_and_frame.w, 1));
  inst_id = min(inst_id, instance_count - 1u);

  uint4 instance = srt.instance_buf[inst_id];
  /* Negatively scaled (mirrored) instances flip triangle winding in world space. */
  if ((instance.w & 1u) != 0u) {
    front_face = !front_face;
  }
  uint4 triangle = srt.tri_normal_buf[instance.x + prim_id];
  DDGIMaterial mat = srt.material_buf[instance.y + min(triangle.w & 0xffffu, instance.z - 1u)];
  float roughness = mat.diffuse_and_roughness.w;
  float4 specular = mat.specular_f0_and_f90;

  float3 geometric_normal = oct_decode(unpackSnorm4x8(triangle.w).zw);
  float3 shading_normal = oct_decode(unpackSnorm2x16(triangle.x));
  if (triangle.x != triangle.y || triangle.x != triangle.z) {
    const float2 bary = rayQueryGetIntersectionBarycentrics(q, true);
    const float3 n1 = oct_decode(unpackSnorm2x16(triangle.y));
    const float3 n2 = oct_decode(unpackSnorm2x16(triangle.z));
    shading_normal = (1.0f - bary.x - bary.y) * shading_normal + bary.x * n1 + bary.y * n2;
  }

  /* The inverse transpose preserves both normals under non-uniform instance scale. */
  float4x3 world_to_object = rayQueryGetIntersectionWorldToObject(q, true);
  float3x3 normal_to_world = transpose(
      float3x3(world_to_object[0], world_to_object[1], world_to_object[2]));
  float3 Ng_hit = safe_normalize(normal_to_world * geometric_normal);
  float3 N_hit = safe_normalize(normal_to_world * shading_normal);
  /* Orient both normals to the face side seen by the incoming ray. */
  if (dot(Ng_hit, ray_dir) > 0.0f) {
    Ng_hit = -Ng_hit;
    N_hit = -N_hit;
  }

  float3 P_hit = ray_origin + ray_dir * hit_t;
  float3 V_hit = -ray_dir;
  N_hit = safe_normalize(N_hit + max(1e-4f - dot(N_hit, V_hit), 0.0f) * V_hit);
  int light_count = ddgi.ddgi_data.flags_and_frame.z;
  float3 F = reflection_fresnel(specular, dot(N_hit, V_hit));
  float3 diffuse = mat.diffuse_and_roughness.rgb * (1.0f - F);

  /* 1. Direct lighting from all scene lights (screen-independent) with shadow rayQuery. */
  uint3 sample_seed = uint3(global_id.xy, uint(ddgi.ddgi_data.flags_and_frame.y) * 2u);
  float3 radiance = eval_direct_lights(
      srt, light_count, inst_id, P_hit, N_hit, Ng_hit, V_hit, diffuse, specular, roughness, sample_seed, 0);

  /* 2. Emissive surface contribution. */
  radiance += max(mat.emissive.rgb, float3(0.0f));

  /* 3. Recursive multi-bounce from previous frame DDGI (RAW, never scaled by ddgi_intensity). */
  float bounce_energy = clamp(ddgi.ddgi_data.intensity_and_bounce.y, 0.0f, 1.0f);
  bool bounce_diffuse = any(greaterThan(diffuse, float3(1e-4f)));
  bool bounce_glossy = any(greaterThan(F, float3(1e-4f)));
  if (bounce_energy > 0.0f && (bounce_diffuse || bounce_glossy)) {
    float3 reflection = bxdf_ggx_dominant_direction_reflection(N_hit, V_hit, roughness);
    ProbeRadiance previous = ddgi.sample_radiance(
        P_hit, N_hit, V_hit, reflection, bounce_diffuse, bounce_glossy);
    /* The same probe update propagates both lobes on subsequent updates. */
    radiance += (previous.diffuse * diffuse + previous.glossy * F) * bounce_energy;
  }

  /* NaN / Inf guard and smooth luma soft-knee to suppress glossy sun-ray fireflies. */
  if (any(isnan(radiance)) || any(isinf(radiance))) {
    radiance = float3(0.0f);
  }
  radiance = max(radiance, float3(0.0f));
  float rad_luma = dot(radiance, float3(0.2126f, 0.7152f, 0.0722f));
  constexpr float luma_knee = 16.0f;
  constexpr float luma_max = 32.0f;
  if (rad_luma > luma_knee) {
    float compressed = luma_knee + (luma_max - luma_knee) *
                                       ((rad_luma - luma_knee) /
                                        ((rad_luma - luma_knee) + (luma_max - luma_knee)));
    radiance *= (compressed / rad_luma);
  }

  /* Encode backface hits with negative distance so classify/relocation can detect probes
   * trapped inside closed solid geometry while preserving double-sided bounce radiance. */
  float encoded_t = front_face ? hit_t : -hit_t;
  imageStore(out_probe.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(radiance, encoded_t));
}

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_ray_trace(eevee::ddgi::ray_trace_main);
