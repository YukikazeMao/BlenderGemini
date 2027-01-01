/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Forward lighting evaluation: Lighting is evaluated during the geometry rasterization.
 *
 * This is used by alpha blended materials and materials using Shader to RGB nodes.
 */

#include "draw_model.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_light_eval.bsl.hh"
#include "eevee_lightprobe.bsl.hh"
#include "eevee_lightprobe_plane.bsl.hh"
#include "eevee_nodetree_closures_lib.bsl.hh"
#include "eevee_nodetree_lib.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_subsurface_lib.bsl.hh"
#include "gpu_shader_codegen_lib.glsl"

namespace eevee {

/* Thin alpha-blended surfaces bypass the deferred HWRT pass. Use the fragment
 * TLAS for a bounded one-hit estimate. Keep the old probe for escaped rays and
 * unsupported coverage. No recursive shading or screen-space dependency. */
float3 forward_world_ray(KernelGlobals &kg, float3 P, float3 Ng, float3 D,
                         float3 fallback, float xi, float2 uv)
{
  if (!kg.pipe.is_occupancy_pipe && kg.pipe.use_hwrt_fragment) [[static_branch]] {
    hwrt::ShadowQuery &scene = kg.hwrt_fragment;
    if (scene.hwrt_coverage_mode == 2) {
      return fallback;
    }
    float b = max(0.00012f, reduce_max(abs(P)) * 0.0000015f);
    float3 origin = P + Ng * (dot(Ng, D) < 0.0f ? -b : b);
    rayQuery q;
    rayQueryInitialize(q, scene.shadow_as, gpu_RayFlagsNoOpaque, 0x01u, origin, b * 0.25f, D, 1.0e16f);
    while (rayQueryProceed(q)) {
      uint object = rayQueryGetIntersectionInstanceId(q, false);
      uint primitive = rayQueryGetIntersectionPrimitiveIndex(q, false);
      float alpha = scene.opacity(object, primitive, rayQueryGetIntersectionBarycentrics(q, false),
                                  rayQueryGetIntersectionFrontFace(q, false));
      if (alpha < 0.0f || alpha > fract(xi + float(primitive & 255u) * 0.75487767f)) {
        rayQueryConfirmIntersection(q);
      }
    }
    if (rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone) {
      return fallback;
    }
    uint object = rayQueryGetIntersectionInstanceId(q, true);
    uint4 inst = floatBitsToUint(scene.shadow_coverage[2u * object]);
    uint tri = inst.x + rayQueryGetIntersectionPrimitiveIndex(q, true);
    uint packed_n = scene.shadow_triangles[tri].w;
    uint offset = inst.y + 3u * min(packed_n & 65535u, inst.z - 1u);
    if (scene.shadow_coverage[offset].y >= 0.0f) {
      /* Textured opacity uses both auxiliary slots for UV transforms. */
      return fallback;
    }
    float3 albedo = scene.shadow_coverage[offset + 1u].rgb;
    float3 lit = scene.shadow_coverage[offset + 2u].rgb;
    float2 oct = unpackSnorm4x8(packed_n).zw;
    float3 n = float3(oct, 1.0f - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0f) {
      n.xy = (1.0f - abs(n.yx)) * float2(n.x < 0.0f ? -1.0f : 1.0f, n.y < 0.0f ? -1.0f : 1.0f);
    }
    float4x3 inv = rayQueryGetIntersectionWorldToObject(q, true);
    float3 N = safe_normalize(transpose(float3x3(inv[0], inv[1], inv[2])) * n);
    N = dot(N, D) > 0.0f ? -N : N;
    float3 Q = origin + D * rayQueryGetIntersectionT(q, true);
    LightEvalIterator &lights = kg.light_eval;
    const LightCullingData &c = lights.light_data.light_cull_buf;
    for (uint j = 0u; j < uint(c.sun_lights_len); j++) {
      LightData sun = lights.light_data.light_buf[uint(c.local_lights_len) + j];
      float3 L = LightVector::get(sun, true, Q).L;
      float cosine = dot(N, L);
      if (cosine > 0.0f && sun.power_factor[LIGHT_DIFFUSE] > 0.0f) {
        float vis = (sun.flags & LIGHT_HWRT_SHADOW) != 0 ?
                        scene.ray_visibility(Q, N, L, 1.0f, true, xi, uint(sun.flags) >> 24u) :
                        1.0f;
        lit += albedo * sun.color.rgb * (sun.power_factor[LIGHT_DIFFUSE] * cosine * max(vis, 0.0f) * M_1_PI);
      }
    }
    /* One cosine-weighted sky sample at the reflected surface. The sphere
     * atlas already excludes the directional term evaluated above. */
    float2 xy = sample_disk(uv);
    float3 H = from_up_axis(N) * float3(xy, sqrt(max(0.0f, 1.0f - dot(xy, xy))));
    if (scene.ray_visibility(Q, N, H, 1.0f, true, fract(xi + 0.5f), 0u) > 0.0f) {
      LightprobeRenderData &probes = kg.lightprobes;
      int world = max(probes.spheres.select_probe(float3(0.0f), 1.0f), 0);
      lit += albedo * probes.spheres.sample_probe(
          H, 0.0f, probes.spheres.lightprobe_sphere_buf[world].atlas_coord).rgb;
    }
    return lit;
  }
  return fallback;
}


void forward_lighting_eval(KernelGlobals &kg,
                           const ShadingData &sd,
                           const ViewMatrices view,
                           uint resource_id,
                           Thickness thickness,
                           float2 frag_co,
                           float3 &radiance,
                           float3 &transmittance)
{
  const eevee::PipelineConstants &pipe = kg.pipe;
  if (!pipe.is_occupancy_pipe && pipe.use_forward_lighting) [[static_branch]] {
    LightEvalIterator &lights = kg.light_eval;
    const Uniform &uni = kg.uniforms;
    LightprobeRenderData &lightprobes = kg.lightprobes;
    LightprobePlaneRenderData &lightprobe_planes = kg.lightprobe_planes;
    LightEvalData &srt = lights.inner;
    draw::Infos &infos = kg.infos;

    float vPz = dot(view.forward(), sd.P) - dot(view.forward(), view.position());
    float3 V = view.world_incident_vector(sd.P);

    light::EvalCtx<false> ctx;
    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (srt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        ClosureUndetermined cl = sd.closure_get(pipe, uchar(i)).data;
        ctx.stack.cl[i] = closure_light_new(kg.util_tx, cl, V);
      }
    }

    ctx.P = sd.P;
    ctx.Ng = sd.Ng;
    ctx.texel = frag_co;
    ctx.thickness = thickness;

    /* TODO(fclem): If transmission (no SSS) is present, we could reduce LIGHT_CLOSURE_EVAL_COUNT
     * by 1 for this evaluation and skip evaluating the transmission closure twice. */
    ObjectInfos object_infos = infos.get(resource_id);
    ctx.receiver_light_set = receiver_light_set_get(object_infos);
    ctx.receiver_object_id = resource_id;
    ctx.terminator_normal_offset = object_infos.shadow_terminator_normal_offset;
    ctx.terminator_geometry_offset = object_infos.shadow_terminator_geometry_offset;
    ctx.ray_count = uni.uniform_buf.shadow.ray_count;
    ctx.ray_step_count = uni.uniform_buf.shadow.step_count;

    ctx.hard_sun_full = float3(0.0f);
    ctx.hard_sun_lit = float3(0.0f);
    ctx.has_soft_shadow = false;
    if (pipe.use_hwrt_fragment) [[static_branch]] {
      light::VisibleLightIterator iter;
      iter.init(lights.light_data, frag_co, vPz, uint(ctx.receiver_light_set));
      while (iter.next(lights.light_data)) {
        LightData lamp = lights.light_data.light_buf[iter.index_get()];
        float vis = hwrt_fragment_visibility(kg, sd, lamp, sd.P, 1.0f, 0.0f);
        ctx.light_eval_single(srt, lamp, iter.is_directional(), vis);
      }
    }
    else {
      lights.eval_reflection(ctx, vPz);
    }

    if (srt.constants.light_closure_eval_count_transmit > 0) [[static_branch]] {
      ClosureUndetermined cl_transmit = sd.closure_get(pipe, 0).data;
      if (closure_has_transmission(cl_transmit.type) ||
          cl_transmit.type == CLOSURE_BSSRDF_BURLEY_ID)
      {
        light::EvalCtx<true> ctx_tr = light::init_from_reflect_ctx(ctx);
        ctx_tr.stack.cl[0] = closure_light_new(kg.util_tx, cl_transmit, V, thickness);

        /* NOTE: Only evaluates `stack.cl[0]`. */
        if (pipe.use_hwrt_fragment) [[static_branch]] {
          light::VisibleLightIterator iter;
          iter.init(lights.light_data, frag_co, vPz, uint(ctx_tr.receiver_light_set));
          while (iter.next(lights.light_data)) {
            LightData lamp = lights.light_data.light_buf[iter.index_get()];
            float vis = hwrt_fragment_visibility(kg, sd, lamp, sd.P, 1.0f, thickness.value());
            ctx_tr.light_eval_single(srt, lamp, iter.is_directional(), vis);
          }
        }
        else {
          lights.eval_transmission(ctx_tr, vPz);
        }

        if (cl_transmit.type == CLOSURE_BSSRDF_BURLEY_ID) {
          if (pipe.use_sss) [[static_branch]] {
            /* Apply transmission profile onto transmitted light and sum with reflected light. */
            float3 sss_profile = subsurface_transmission(
                kg.util_tx, to_closure_subsurface(cl_transmit).sss_radius, thickness.value());
            ctx.stack.cl[0].light_shadowed += ctx_tr.stack.cl[0].light_shadowed * sss_profile;
            ctx.stack.cl[0].light_unshadowed += ctx_tr.stack.cl[0].light_unshadowed * sss_profile;
          }
        }
        else {
          ctx.stack.cl[0].light_shadowed = ctx_tr.stack.cl[0].light_shadowed;
          ctx.stack.cl[0].light_unshadowed = ctx_tr.stack.cl[0].light_unshadowed;
        }
      }
    }

    LightProbeSample samp = lightprobes.load(frag_co, sd.P, sd.N, V);

    float clamp_indirect_sh = uni.uniform_buf.clamp.surface_indirect;
    samp.volume_irradiance = spherical_harmonics::clamp_energy(samp.volume_irradiance,
                                                               clamp_indirect_sh);

    /* Planar reflection. */
    float3 planar_probe_radiance = float3(0.0f);
    float3 average_N = sd.Ng * 0.001f;
    /* Disable if only rough surfaces. */
    if (pipe.use_reflection) [[static_branch]] {
      /* Get average normal.  */
      for (uint i = 0u; i < 3; i++) [[unroll]] {
        if (srt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
          ClosureUndetermined cl = sd.closure_get(pipe, uchar(i)).data;
          average_N += cl.N * cl.weight();
        }
      }
      average_N = safe_normalize(average_N);

      const int planar_id = lightprobe_planes.select_probe(sd.P, average_N);

      if (planar_id == -1) {
        average_N = float3(0.0f);
      }
      else {
        float3 P_reflected = lightprobe::plane::parallax(
            lightprobe_planes.probe_planar_buf[planar_id], sd.P, average_N, V);

        float2 ndc_P_reflected = view.point_world_to_ndc(P_reflected).xy;
        /* Planar probes are rendered upside down. */
        ndc_P_reflected.y = -ndc_P_reflected.y;
        float2 texel = view.ndc_to_screen(ndc_P_reflected);

        planar_probe_radiance =
            textureLod(lightprobe_planes.planar_radiance_tx, float3(texel, planar_id), 0.0).rgb;
        /* Discard background hits. */
        if (textureLod(lightprobe_planes.planar_depth_tx, float3(texel, planar_id), 0.0).r ==
            reverse_z::read(1.0f))
        {
          average_N = float3(0.0f);
        }
      }
    }

    /* Combine all radiance. */
    float3 radiance_direct = float3(0.0f);
    float3 radiance_indirect = float3(0.0f);

    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (srt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        ClosureUndetermined cl = sd.closure_get_resolved(pipe, uchar(i), 1.0f);
        if (cl.weight() > CLOSURE_WEIGHT_CUTOFF) {
          float3 direct_light = ctx.stack.cl[i].light_shadowed;
          float3 indirect_light = lightprobes.eval(samp, cl, sd.P, V, thickness);
          if (pipe.use_hwrt_fragment && pipe.use_transparency) [[static_branch]] {
            if (kg.hwrt_frag_samples > 0 && any(greaterThan(sd.transmittance, float3(0.0f)))) {
              float3 u = fract(kg.util_tx.fetch(frag_co, UTIL_BLUE_NOISE_LAYER).xyz +
                               kg.sampling.rng_3D_get(SAMPLING_SHADOW_U));
              if (cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
                float rough = to_closure_reflection(cl).roughness;
                /* GGX slope sampling for thin, nearly specular glazing. */
                float2 lens = sample_disk(u.xy);
                float slope = square(rough) * inversesqrt(max(1.0f - dot(lens, lens), 1e-5f));
                float3 H = from_up_axis(cl.N) * normalize(float3(lens * slope, 1.0f));
                float3 R = reflect(-V, H);
                if (dot(R, cl.N) <= 0.0f) {
                  R = reflect(-V, cl.N);
                }
                float3 traced = forward_world_ray(kg, sd.P, sd.Ng, R, indirect_light, u.z, fract(u.yz + 0.5f));
                indirect_light = mix(traced, indirect_light, smoothstep(0.15f, 0.5f, rough));
              }
              else if (cl.type == CLOSURE_BSDF_DIFFUSE_ID) {
                float3 sum = float3(0.0f);
                for (int k = 0; k < 4; k++) {
                  float2 xy = sample_disk(fract(u.xy + random::hammersley_2d(k, 4)));
                  float3 D = from_up_axis(cl.N) * float3(xy, sqrt(max(0.0f, 1.0f - dot(xy, xy))));
                  sum += forward_world_ray(kg, sd.P, sd.Ng, D, indirect_light, u.z,
                                           fract(u.yz + float(k) * float2(0.381966f, 0.754878f)));
                }
                indirect_light = sum * 0.25f;
              }
            }
          }


          if (kg.pipe.use_reflection) [[static_branch]] {
            if (cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
              const float blend = saturate(to_closure_reflection(cl).roughness * -10.0f + 1.0f) *
                                  saturate(dot(average_N, cl.N) * 100.0f - 99.0f);
              indirect_light = mix(indirect_light, planar_probe_radiance, blend);
            }
          }

          if ((cl.type == CLOSURE_BSDF_TRANSLUCENT_ID ||
               cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID) &&
              (thickness.value() != 0.0f))
          {
            /* We model two transmission event, so the surface color need to be applied twice. */
            cl.color *= cl.color;
          }

          radiance_direct += direct_light * cl.color;
          radiance_indirect += indirect_light * cl.color;
        }
      }
    }
    /* Light clamping. */
    float clamp_direct = uni.uniform_buf.clamp.surface_direct;
    float clamp_indirect = uni.uniform_buf.clamp.surface_indirect;

    radiance_direct = colorspace::brightness_clamp_max(radiance_direct, clamp_direct);
    radiance_indirect = colorspace::brightness_clamp_max(radiance_indirect, clamp_indirect);

    radiance_direct *= uni.uniform_buf.clamp.direct_scale;
    radiance_indirect *= uni.uniform_buf.clamp.indirect_scale;

    radiance = radiance_direct + radiance_indirect + sd.emission;

    transmittance = sd.transmittance;
  }
  else {
    radiance = float3(0.0f);
    transmittance = float3(0.0f);
  }
}

}  // namespace eevee
