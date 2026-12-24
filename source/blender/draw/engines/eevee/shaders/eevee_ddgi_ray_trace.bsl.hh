/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * DDGI Probe Ray Tracing Compute Shader.
 * - Uses hardware rayQuery against scene TLAS.
 * - Miss returns float4(0, 0, 0, max_ray_dist): NEVER samples World environment lighting.
 * - Backface hit writes negative distance (-hit_t) for classification & relocation.
 * - Hit evaluates diffuse and glossy lighting from scene lights (with shadow rayQuery)
 *   plus emission and the previous probe update's lighting.
 */

#pragma once

#include "eevee_bxdf_microfacet.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"

namespace eevee::ddgi {

struct RayTrace {
  [[acceleration_structure(0)]] const accelerationStructure scene_as;
  /* Per instance: triangle offset, material offset, material slot count. */
  [[storage(0, read)]] const uint4 (&instance_buf)[];
  [[storage(1, read)]] const float4 (&tri_normal_buf)[];
  [[storage(2, read)]] const DDGILight (&light_buf)[];
  [[storage(3, read)]] const DDGIMaterial (&material_buf)[];
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D ddgi_ray_hit_img;
};

bool trace_shadow_ray(const accelerationStructure scene_as,
                      float3 origin,
                      float3 dir,
                      float max_dist)
{
  rayQuery q;
  rayQueryInitialize(q,
                     scene_as,
                     gpu_RayFlagsTerminateOnFirstHit | gpu_RayFlagsOpaque,
                     0xFFu,
                     origin,
                     0.01f,
                     dir,
                     max(max_dist - 0.02f, 0.01f));
  while (rayQueryProceed(q)) {
  }
  return rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone;
}

float3 reflection_fresnel(float4 specular, float cos_angle)
{
  float x = 1.0f - saturate(cos_angle);
  float x2 = x * x;
  return mix(specular.rgb, float3(specular.w), x2 * x2 * x);
}

float3 eval_direct_lights(const RayTrace &srt,
                          int light_count,
                          float3 P_hit,
                          float3 N_hit,
                          float3 V_hit,
                          float3 diffuse,
                          float4 specular,
                          float roughness)
{
  const float NV = max(dot(N_hit, V_hit), 1e-4f);
  const float3 diffuse_brdf = diffuse * M_1_PI;
  const bool use_glossy = specular.w > 0.0f;
  float3 direct = float3(0.0f);
  float3 shadow_origin = P_hit + N_hit * 0.015f;

  for (int i = 0; i < light_count; i++) {
    DDGILight l = srt.light_buf[i];
    int light_type = int(l.position_and_type.w + 0.5f);
    float3 L;
    float dist = 1000.0f;
    float attenuation = 1.0f;

    if (light_type == DDGI_LIGHT_TYPE_SUN) {
      L = normalize(-l.direction_and_spot_outer.xyz);
      dist = 1000.0f;
    }
    else {
      float3 to_light = l.position_and_type.xyz - P_hit;
      float dist_sq = dot(to_light, to_light);
      dist = sqrt(max(dist_sq, 1e-6f));
      L = to_light / dist;
      attenuation = 1.0f / max(dist_sq, max(l.extra.y, 0.01f));

      if (light_type == DDGI_LIGHT_TYPE_SPOT) {
        float cos_theta = dot(-L, normalize(l.direction_and_spot_outer.xyz));
        float cos_outer = l.direction_and_spot_outer.w;
        float cos_inner = l.extra.x;
        attenuation *= smoothstep(cos_outer, max(cos_inner, cos_outer + 1e-4f), cos_theta);
      }
      else if (light_type == DDGI_LIGHT_TYPE_AREA) {
        float facing = max(dot(-L, normalize(l.direction_and_spot_outer.xyz)), 0.0f);
        attenuation *= facing;
      }
    }

    float n_dot_l = dot(N_hit, L);
    if (n_dot_l <= 0.0f || attenuation <= 1e-6f) {
      continue;
    }

    if (l.extra.w > 0.5f) {
      if (trace_shadow_ray(srt.scene_as, shadow_origin, L, dist)) {
        continue;
      }
    }

    float3 reflected = diffuse_brdf * (n_dot_l * l.color_and_diffuse.w);
    if (use_glossy && l.extra.z > 0.0f) {
      float3 H = safe_normalize(L + V_hit);
      float NH = saturate(dot(N_hit, H));
      /* Broaden sub-probe highlights and account for the apparent emitter size. */
      const float radius = sqrt(l.extra.y);
      float alpha = max(square(roughness), 0.09f);
      alpha = max(alpha, radius / max(dist + radius, 0.01f));
      float a2 = square(alpha);
      float throughput = bxdf_ggx_D(NH, a2) * bxdf_ggx_smith_G1(NV, a2) *
                         bxdf_ggx_smith_G1(n_dot_l, a2) / (4.0f * NV);
      reflected += reflection_fresnel(specular, dot(V_hit, H)) * (throughput * l.extra.z);
    }
    direct += l.color_and_diffuse.rgb * reflected * attenuation;
  }

  return direct;
}

[[compute, local_size(32, 1, 1)]]
void ray_trace_main([[global_invocation_id]] const uint3 global_id,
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
    imageStore(srt.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(0.0f, 0.0f, 0.0f, max_ray_dist));
    return;
  }

  float3 local_pos = probe_local_pos_raw(ddgi.ddgi_data, probe_coord) + probe_meta.xyz;
  float3 ray_origin = (ddgi.ddgi_data.volume_to_world * float4(local_pos, 1.0f)).xyz;
  float3 ray_dir = ray_direction(ray_idx, rays_per_probe, ddgi.ddgi_data.random_rotation_quat);

  rayQuery q;
  rayQueryInitialize(
      q, srt.scene_as, gpu_RayFlagsOpaque, 0xFFu, ray_origin, 0.005f, ray_dir, max_ray_dist);
  while (rayQueryProceed(q)) {
  }

  if (rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone) {
    /* Miss: NEVER sample World environment lighting; write 0 radiance + max_ray_dist. */
    imageStore(
        srt.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(0.0f, 0.0f, 0.0f, max_ray_dist));
    return;
  }

  float hit_t = rayQueryGetIntersectionT(q, true);
  bool front_face = rayQueryGetIntersectionFrontFace(q, true);

  uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
  uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
  uint instance_count = uint(max(ddgi.ddgi_data.flags_and_frame.w, 1));
  inst_id = min(inst_id, instance_count - 1u);

  uint4 instance = srt.instance_buf[inst_id];
  float4 triangle = srt.tri_normal_buf[instance.x + prim_id];
  DDGIMaterial mat = srt.material_buf[instance.y + min(uint(triangle.w), instance.z - 1u)];
  float roughness = mat.diffuse_and_roughness.w;
  float4 specular = mat.specular_f0_and_f90;

  /* Transform the geometric normal with the inverse transpose for scaled instances. */
  float4x3 world_to_object = rayQueryGetIntersectionWorldToObject(q, true);
  float3 world_normal = safe_normalize(float3(dot(world_to_object[0], triangle.xyz),
                                              dot(world_to_object[1], triangle.xyz),
                                              dot(world_to_object[2], triangle.xyz)));
  /* Blender EEVEE materials are double-sided by default: always shade facing the incoming ray. */
  if (dot(world_normal, ray_dir) > 0.0f) {
    world_normal = -world_normal;
  }

  float3 P_hit = ray_origin + ray_dir * hit_t;
  float3 V_hit = -ray_dir;
  int light_count = ddgi.ddgi_data.flags_and_frame.z;
  float3 F = reflection_fresnel(specular, dot(world_normal, V_hit));
  float3 diffuse = mat.diffuse_and_roughness.rgb * (1.0f - F);

  /* 1. Direct lighting from all scene lights (screen-independent) with shadow rayQuery. */
  float3 radiance = eval_direct_lights(
      srt, light_count, P_hit, world_normal, V_hit, diffuse, specular, roughness);

  /* 2. Emissive surface contribution. */
  radiance += max(mat.emissive.rgb, float3(0.0f));

  /* 3. Recursive multi-bounce from previous frame DDGI (RAW, never scaled by ddgi_intensity). */
  float bounce_energy = clamp(ddgi.ddgi_data.intensity_and_bounce.y, 0.0f, 1.0f);
  bool bounce_diffuse = any(greaterThan(diffuse, float3(1e-4f)));
  bool bounce_glossy = any(greaterThan(F, float3(1e-4f)));
  if (bounce_energy > 0.0f && (bounce_diffuse || bounce_glossy)) {
    float3 reflection = bxdf_ggx_dominant_direction_reflection(world_normal, V_hit, roughness);
    ProbeRadiance previous = ddgi.sample_radiance(
        P_hit, world_normal, V_hit, reflection, bounce_diffuse, bounce_glossy);
    /* The same probe update propagates both lobes on subsequent updates. */
    radiance += (previous.diffuse * diffuse + previous.glossy * F) * bounce_energy;
  }

  /* NaN / Inf guard and soft upper clamp to prevent firefly explosion. */
  if (any(isnan(radiance)) || any(isinf(radiance))) {
    radiance = float3(0.0f);
  }
  radiance = min(max(radiance, float3(0.0f)), float3(64.0f));

  /* Encode backface hits with negative distance so classify/relocation can detect probes
   * trapped inside closed solid geometry while preserving double-sided bounce radiance. */
  float encoded_t = front_face ? hit_t : -hit_t;
  imageStore(srt.ddgi_ray_hit_img, int2(ray_idx, probe_idx), float4(radiance, encoded_t));
}

}  // namespace eevee::ddgi

PipelineCompute eevee_ddgi_ray_trace(eevee::ddgi::ray_trace_main);
