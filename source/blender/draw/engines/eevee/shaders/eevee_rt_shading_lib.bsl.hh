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

#include "draw_math_geom.bsl.hh"
#include "eevee_bxdf_microfacet.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"
#include "eevee_light_blocker_lib.bsl.hh"
#include "eevee_light_shared.hh"
#include "eevee_hwrt_sphere.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "gpu_shader_common_hash.bsl.hh"
#include "gpu_shader_math_constants.bsl.hh"

namespace eevee::ddgi {

struct RayTrace {
  [[acceleration_structure(0)]] const accelerationStructure scene_as;
  /* Per instance: triangle offset, material offset, material slot count,
   * (receiver index << 1) | negative scale. */
  [[storage(0, read)]] const uint4 (&instance_buf)[];
  /* Three octahedral shading normals, then octahedral geometric normal and material slot. */
  [[storage(1, read)]] const uint4 (&tri_normal_buf)[];
  [[storage(2, read)]] const DDGILight (&light_buf)[];
  [[storage(3, read)]] const DDGIMaterial (&material_buf)[];
  [[resource_table]] eevee::light::LightBlockerResources light_blocker_data;
  [[sampler(LIGHT_COOKIE_TEX_SLOT)]] sampler2DArray cookie_tx;
  [[sampler(0)]] sampler2DArray proc_cookie_tx;
  /* 0: compatibility, 1: all candidates, 2: links only, 3: mixed instances.
   * Slot 16 is reserved for the optional reflection grid counters. */
  [[push_constant]] const int rt_alpha_mode;
  [[storage(11, read)]] const uint4 (&hit_uv)[];
  [[storage(17, read)]] const float4 (&ray_coverage)[];
  [[resource_table]] hwrt::OpacityAtlas opacity_atlas;

  uint query_flags(uint link) const
  {
    if (rt_alpha_mode == 0) {
      return gpu_RayFlagsOpaque;
    }
    if (link != 0u || rt_alpha_mode == 1) {
      return gpu_RayFlagsNoOpaque;
    }
    return rt_alpha_mode == 3 ? 0u : gpu_RayFlagsOpaque;
  }

  bool linked(uint object, uint code) const
  {
    if (code == 0u || rt_alpha_mode == 0) {
      return true;
    }
    uint start = floatBitsToUint(ray_coverage[1].w);
    uint2 mask = floatBitsToUint(ray_coverage[start + code - 1u].xy);
    uint set_id = floatBitsToUint(ray_coverage[object * 2u + 1u].y);
    return set_id < 64u && (mask[min(1u, set_id >> 5u)] & (1u << (set_id & 31u))) != 0u;
  }

  bool accept(uint object, uint primitive, float2 bary, bool front, bool shadow) const
  {
    if (rt_alpha_mode == 0 || rt_alpha_mode == 2) {
      return true;
    }
    uint4 inst = floatBitsToUint(ray_coverage[object * 2u]);
    uint tri = inst.x + primitive;
    uint slot = min(tri_normal_buf[tri].w & 65535u, inst.z - 1u);
    uint offset = inst.y + slot * 3u;
    float4 info = ray_coverage[offset];
    int flags = int(info.w);
    if (shadow) {
      /* A ray to the light sees the inverse of a shadow caster's front. */
      if ((info.z < 0.0f && front) || (info.z > 0.0f && !front)) {
        return false;
      }
      if ((flags & 2) != 0) {
        return true;
      }
    }
    else if ((flags & 4) != 0 && !front) {
      return false;
    }
    /* Keep legacy opaque coverage for unsupported networks and invalid UVs.
     * Never leak light through an unclassified triangle. */
    if ((flags & 1) != 0) {
      return true;
    }
    float coverage = saturate(info.x);
    if (shadow && (flags & 8) != 0) {
      /* Secondary visibility is binary. Reuse the stable primitive hash. */
      coverage *= 1.0f - ray_coverage[offset + 2u].w;
    }
    if (info.y >= 0.0f) {
      coverage = opacity_atlas.evaluate(
          info, ray_coverage[offset + 1u], ray_coverage[offset + 2u], hit_uv[tri], bary);
    }
    if (coverage <= 0.0f || coverage >= 1.0f) {
      return coverage != 0.0f;
    }
    /* Stable opacity hashing at the surface. The same primitive and position
     * must give the same answer for the reverse visibility test. */
    float xi = hash_uint3_to_float(inst.w ^ primitive, uint(bary.x * 4096.0f),
                                   uint(bary.y * 4096.0f));
    return coverage > xi;
  }
};

float3 ddgi_style_apply_mapping(float3 v, float3 loc, float3 rot, float3 scl)
{
  float3 p = v * scl;
  if (any(notEqual(rot, float3(0.0f)))) {
    float cx = cos(rot.x);
    float sx = sin(rot.x);
    float cy = cos(rot.y);
    float sy = sin(rot.y);
    float cz = cos(rot.z);
    float sz = sin(rot.z);
    p = float3(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
    p = float3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    p = float3(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
  }
  return p + loc;
}

float3 eval_light_gobo(
    const RayTrace &srt, DDGILight l, int light_type, float3 P_hit, float3 L, float dist)
{
  int cookie_layer = int(round(l.gobo_params0.w));
  if (cookie_layer < 0) {
    return float3(1.0f);
  }

  float3 x_axis = l.x_axis_and_param.xyz;
  float3 y_axis = l.y_axis_and_param.xyz;
  float3 z_axis = -l.direction_and_spot_outer.xyz;
  uint style_flag = floatBitsToUint(l.gobo_tex_offset.w);
  bool world_space = (style_flag & LIGHT_STYLE_FLAG_WORLD_SPACE) != 0u;

  float3 rel_P = P_hit - l.position_and_type.xyz;
  float3 lP_local = float3(dot(rel_P, x_axis), dot(rel_P, y_axis), dot(rel_P, z_axis));
  float3 ldir_local = float3(dot(-L, x_axis), dot(-L, y_axis), dot(-L, z_axis));

  /* Procedural Gobo presets are pre-baked into proc_cookie_tx with mapping/invert/blend applied. */
  if (cookie_layer >= DDGI_PROC_COOKIE_LAYER_OFFSET) {
    float2 uv_base;
    if (light_type == DDGI_LIGHT_TYPE_SPOT) {
      float z = max(-ldir_local.z, 1e-4f);
      float spot_tan = max(l.x_axis_and_param.w, 1e-4f);
      float2 proj = (ldir_local.xy / z) / spot_tan;
      uv_base = proj * 0.5f + 0.5f;
    }
    else if (light_type == DDGI_LIGHT_TYPE_AREA) {
      float2 area_size = max(float2(l.x_axis_and_param.w, l.y_axis_and_param.w), float2(0.05f));
      float2 proj = lP_local.xy / (area_size * max(1.0f, dist * 0.5f) + 1.0f);
      uv_base = proj * 0.25f + 0.5f;
    }
    else if (light_type == DDGI_LIGHT_TYPE_SUN) {
      float2 ortho_xy = world_space ? P_hit.xy : float2(dot(P_hit, x_axis), dot(P_hit, y_axis));
      float2 sun_origin_xy = l.gobo_tex_offset.xy;
      float sun_half_extent = max(l.x_axis_and_param.w, 1.0f);
      uv_base = (ortho_xy - sun_origin_xy) / (2.0f * sun_half_extent) + 0.5f;
    }
    else {
      float3 d = normalize(ldir_local);
      float u = atan(d.y, d.x) * (0.5f / float(M_PI)) + 0.5f;
      float v = acos(clamp(d.z, -1.0f, 1.0f)) / float(M_PI);
      uv_base = float2(fract(u), clamp(v, 0.0f, 1.0f));
    }
    float proc_layer = float(cookie_layer - DDGI_PROC_COOKIE_LAYER_OFFSET);
    return textureLod(srt.proc_cookie_tx, float3(uv_base, proc_layer), 0.0f).rgb;
  }

  /* Image Gobo / baked light node tree: sample EEVEE cookie_tx with a single L2-friendly mip. */
  float scale = max(l.gobo_params0.x, 1e-3f);
  float blend_strength = clamp(l.gobo_params0.y, 0.0f, 2.0f);
  float softness = clamp(l.gobo_params0.z, 0.0f, 1.0f);
  float3 tex_loc = l.gobo_tex_offset.xyz;
  float3 tex_rot = l.gobo_tex_rot.xyz;
  float3 tex_scl = l.gobo_tex_scale.xyz;
  int tc_mode = int(round(l.gobo_tex_scale.w));
  bool use_dir_tc = (tc_mode == 2 || tc_mode == 7);

  float3 lP = world_space ? rel_P : lP_local;
  float3 ldir = world_space ? -L : ldir_local;
  if (light_type == DDGI_LIGHT_TYPE_SUN) {
    ldir = world_space ? -z_axis : float3(0.0f, 0.0f, -1.0f);
  }

  float2 uv;
  bool is_spherical = false;
  if (tc_mode == 4) {
    float3 mapped = ddgi_style_apply_mapping(lP, tex_loc, tex_rot, tex_scl);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
  }
  else if (light_type == DDGI_LIGHT_TYPE_SPOT) {
    float z = max(-ldir.z, 1e-4f);
    float spot_tan = max(l.x_axis_and_param.w, 1e-4f);
    float2 proj = (ldir.xy / z) / spot_tan;
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, 0.0f);
    float3 mapped = ddgi_style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
  }
  else if (light_type == DDGI_LIGHT_TYPE_AREA) {
    float2 area_size = max(float2(l.x_axis_and_param.w, l.y_axis_and_param.w), float2(0.05f));
    float2 proj = lP.xy / (area_size * max(1.0f, dist * 0.5f) + 1.0f);
    float3 base_v = use_dir_tc ? normalize(ldir) : float3(proj, lP.z * 0.125f);
    float3 mapped = ddgi_style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
  }
  else if (light_type == DDGI_LIGHT_TYPE_SUN) {
    float3 ortho = world_space ? P_hit :
                                 float3(dot(P_hit, x_axis), dot(P_hit, y_axis), dot(P_hit, z_axis));
    float3 base_v = use_dir_tc ? normalize(ldir) : (ortho * 0.24f);
    float3 mapped = ddgi_style_apply_mapping(base_v, tex_loc, tex_rot, tex_scl);
    uv = mapped.xy * (0.5f * scale) + 0.5f;
  }
  else {
    is_spherical = true;
    float3 d = normalize(ldir);
    float3 mapped = ddgi_style_apply_mapping(d, tex_loc, tex_rot, tex_scl);
    float len_m = length(mapped);
    float3 dir_n = (len_m > 1e-5f) ? (mapped / len_m) : d;
    float u = atan(dir_n.y, dir_n.x) * (0.5f / float(M_PI)) + 0.5f;
    float v = acos(clamp(dir_n.z, -1.0f, 1.0f)) / float(M_PI);
    uv = float2(u * scale, v * scale);
  }

  float2 sample_uv = is_spherical ? fract(uv) : uv;
  float cookie_res = float(max(textureSize(srt.cookie_tx, 0).x, 1));
  float max_lod = max(log2(cookie_res) - 2.0f, 0.0f);
  float base_mip = max(log2(cookie_res / 256.0f), 0.0f);
  float blur_mip = log2(1.0f + softness * softness * softness * 0.025f * cookie_res);
  float ddgi_lod = clamp(max(base_mip, blur_mip), 0.0f, max_lod);

  float3 pattern = textureLod(srt.cookie_tx, float3(sample_uv, float(cookie_layer)), ddgi_lod).rgb;

  if (!is_spherical && light_type != DDGI_LIGHT_TYPE_SUN &&
      (style_flag & LIGHT_STYLE_FLAG_NO_BORDER_FADE) == 0u)
  {
    float2 edge_dist = abs(sample_uv - 0.5f) * 2.0f;
    float feather = max(softness * 0.25f, 1e-3f);
    float border_fade = 1.0f - smoothstep(1.0f - feather, 1.0f, max(edge_dist.x, edge_dist.y));
    pattern *= border_fade;
  }

  if ((style_flag & LIGHT_STYLE_FLAG_INVERT) != 0u) {
    pattern = max(float3(0.0f), float3(1.0f) - pattern);
  }

  return max(float3(0.0f), mix(float3(1.0f), pattern, blend_strength));
}

bool trace_shadow_segment(const RayTrace &scene,
                      float3 origin,
                      float3 dir,
                      float max_dist, float tmin, float end_margin, uint link)
{
  rayQuery q;
  rayQueryInitialize(q,
                     scene.scene_as,
                     gpu_RayFlagsTerminateOnFirstHit | scene.query_flags(link),
                     0x02u,
                     origin,
                     tmin,
                     dir,
                     max(max_dist - end_margin, tmin));
  while (rayQueryProceed(q)) {
    if (rayQueryGetIntersectionType(q, false) == gpu_RayQueryCandidateIntersectionAABB) {
      uint object = rayQueryGetIntersectionInstanceId(q, false);
      if (!scene.linked(object, link)) {
        continue;
      }
      uint primitive = rayQueryGetIntersectionPrimitiveIndex(q, false);
      float4 data = uintBitsToFloat(scene.tri_normal_buf[scene.instance_buf[object].x + primitive]);
      float t = hwrt::sphere_hit(data, rayQueryGetIntersectionObjectRayOrigin(q, false),
                                 rayQueryGetIntersectionObjectRayDirection(q, false),
                                 tmin, max_dist - end_margin);
      if (t >= tmin) {
        rayQueryGenerateIntersection(q, t);
      }
    }
    else {
      uint object = rayQueryGetIntersectionInstanceId(q, false);
      if (scene.linked(object, link) &&
          scene.accept(object, rayQueryGetIntersectionPrimitiveIndex(q, false),
                       rayQueryGetIntersectionBarycentrics(q, false),
                       rayQueryGetIntersectionFrontFace(q, false), true))
      {
        rayQueryConfirmIntersection(q);
      }
    }
  }
  return rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone;
}

bool trace_shadow_ray(const RayTrace &scene,
                      float3 origin,
                      float3 dir,
                      float max_dist)
{
  return trace_shadow_segment(scene, origin, dir, max_dist, 0.01f, 0.02f, 0u);
}

float3 reflection_fresnel(float4 specular, float cos_angle)
{
  float x = 1.0f - saturate(cos_angle);
  float x2 = x * x;
  return mix(specular.rgb, float3(specular.w), x2 * x2 * x);
}

/* Project float error onto the geometric normal. travel accounts for reconstruction
 * error along the incident segment. The floor is shared with existing GI visibility. */
float surface_bias(float3 point, float3 normal, float travel)
{
  return max(0.00012f, dot(abs(point), abs(normal)) * 7.1525574e-7f + travel * 4.7683716e-7f);
}

float3 eval_direct_lights_impl(const RayTrace &srt,
                          int light_count,
                          uint inst_id,
                          float3 P_hit,
                          float3 N_hit,
                          float3 Ng_hit,
                          float3 V_hit,
                          float3 diffuse,
                          float4 specular,
                          float roughness,
                          uint3 sample_seed,
                          int shadow_samples, bool fine_visibility)
{
  const float NV = max(dot(N_hit, V_hit), 1e-4f);
  const float3 diffuse_brdf = diffuse * M_1_PI;
  const bool use_glossy = specular.w > 0.0f;
  float3 direct = float3(0.0f);
  /* Diffuse transport can originate on the far side of a millimeter-thick surface.
   * Keep the original probe and reflection tolerances on their established paths. */
  float offset = fine_visibility ? surface_bias(P_hit, Ng_hit, 0.0f) : 0.015f;
  float3 shadow_origin = P_hit + Ng_hit * offset;

  /* Sample full unoccluded RGB contributions with replacement. Only shadowed lights
   * enter the reservoirs. Keep DDGI and the zero-sample reference path exhaustive. */
  int samples = light_count > 4 ? clamp(shadow_samples, 0, 2) : 0;
  int selected[2];
  selected[0] = -1;
  selected[1] = -2;
  float total = 0.0f;
  float4 candidates[2];
  uint candidate_links[2];
  float3 normalized_rgb[2];
  for (int i = 0; i < light_count; i++) {
    DDGILight l = srt.light_buf[i];
    int light_type = int(l.position_and_type.w + 0.5f);
    float3 L;
    float dist;
    float attenuation = 1.0f;

    if (light_type == DDGI_LIGHT_TYPE_SUN) {
      L = -l.direction_and_spot_outer.xyz;
      /* A directional light can have casters anywhere in the TLAS. */
      dist = 1e30f;
      const float cos_angle = l.extra.x;
      if (cos_angle < 1.0f) {
        const uint light_seed = sample_seed.z + uint(i) * 2u;
        const float2 random = float2(
            hash_uint3_to_float(sample_seed.x, sample_seed.y, light_seed),
            hash_uint3_to_float(sample_seed.x, sample_seed.y, light_seed + 1u));
        float3 T, B;
        make_orthonormal_basis(L, T, B);
        L = float3x3(T, B, L) * sample_uniform_cone(random, cos_angle);
        /* Preserve the irradiance normal to the disk as its subtended angle changes. */
        attenuation = 2.0f / (1.0f + cos_angle);
      }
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

    float3 gobo_tint = eval_light_gobo(srt, l, light_type, P_hit, L, dist);
    if (max(gobo_tint.r, max(gobo_tint.g, gobo_tint.b)) <= 1e-4f) {
      continue;
    }

    float blocker_fac = srt.light_blocker_data.eval_blocker_and_override_direct(
        l.blocker_and_override, P_hit, inst_id);
    if (blocker_fac <= 1e-6f) {
      continue;
    }
    gobo_tint *= blocker_fac;

    if (samples == 0 && l.extra.w > 0.5f) {
      float3 dir = L;
      float ray_length = dist;
      if (fine_visibility && light_type != DDGI_LIGHT_TYPE_SUN) {
        dir = normalize_and_get_length(l.position_and_type.xyz - shadow_origin, ray_length);
      }
      if (trace_shadow_segment(srt, shadow_origin, dir, ray_length,
                               fine_visibility ? offset * 0.25f : 0.01f,
                               fine_visibility ? offset * 0.5f : 0.02f, uint(l.gobo_tex_rot.w))) {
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
    float3 rgb = l.color_and_diffuse.rgb * gobo_tint * reflected * attenuation;
    if (samples == 0 || l.extra.w <= 0.5f) {
      direct += rgb;
      continue;
    }
    float weight = max(rgb.x, max(rgb.y, rgb.z));
    if (weight <= 0.0f) {
      continue;
    }
    total += weight;
    for (int j = 0; j < samples; j++) {
      float u = hash_uint3_to_float(sample_seed.x, sample_seed.y,
                                    sample_seed.z ^ (uint(i * 2 + j) + 0x8723a4b1u));
      if (total == weight || u * total < weight) {
        selected[j] = i;
        candidates[j] = float4(L, dist);
        candidate_links[j] = uint(l.gobo_tex_rot.w);
        normalized_rgb[j] = rgb / weight;
      }
    }
  }
  if (total > 0.0f) {
    /* One direction per light is drawn above. Two draws of the same index
     * have identical RGB, shadow linkage, origin, direction and extent.
     * Trace it once, with the sum of both Monte Carlo weights. */
    int tests = (samples == 2 && selected[0] == selected[1]) ? 1 : samples;
    for (int j = 0; j < tests; j++) {
      float3 dir = candidates[j].xyz;
      float len = candidates[j].w;
      if (fine_visibility && len < 1.0e29f) {
        dir = normalize_and_get_length(dir * len - Ng_hit * offset, len);
      }
      if (!trace_shadow_segment(srt, shadow_origin, dir, len,
                                fine_visibility ? offset * 0.25f : 0.01f,
                                fine_visibility ? offset * 0.5f : 0.02f, candidate_links[j])) {
        direct += normalized_rgb[j] * (total / float(tests));
      }
    }
  }

  return direct;
}

float3 eval_direct_lights(const RayTrace &srt,
                          int light_count,
                          uint inst_id,
                          float3 P_hit,
                          float3 N_hit,
                          float3 Ng_hit,
                          float3 V_hit,
                          float3 diffuse,
                          float4 specular,
                          float roughness,
                          uint3 sample_seed,
                          int shadow_samples)
{
  return eval_direct_lights_impl(srt, light_count, inst_id, P_hit, N_hit, Ng_hit, V_hit, diffuse,
                                 specular, roughness, sample_seed, shadow_samples, false);
}

}  // namespace eevee::ddgi
