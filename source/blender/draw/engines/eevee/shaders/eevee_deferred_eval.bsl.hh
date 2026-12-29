/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Compute light objects lighting contribution using captured Gbuffer data.
 */

#pragma once

#include "draw_model.bsl.hh"
#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_light_eval.bsl.hh"
#include "eevee_lightprobe.bsl.hh"
#include "eevee_renderpass.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_subsurface_lib.bsl.hh"
#include "eevee_velocity.bsl.hh"
#include "gpu_shader_codegen_lib.glsl"
#include "gpu_shader_fullscreen.bsl.hh"
#include "gpu_shader_shared_exponent.bsl.hh"

namespace eevee::deferred {

struct VertOut {
  [[smooth]] float2 screen_uv;
};

[[vertex]]
void fullscreen_vert([[vertex_id]] const int vert_id,
                     [[position]] float4 &out_position,
                     [[out]] VertOut &v_out)
{
  fullscreen_vertex(vert_id, out_position, v_out.screen_uv);
  out_position = reverse_z::transform(out_position);
}

struct FragOut {
  [[frag_color(0)]] float4 radiance;
};

/* -------------------------------------------------------------------- */
/** \name Deferred Pipeline
 * \{ */

/**
 * Clear AOVs for secondary deferred layers.
 * The first opaque layer will always have AOV buffers cleared.
 * However the subsequent layers (e.g. refraction) have to clear the result of the first layer for
 * all the pixels they touch. Doing it inside the material shader proved to be a bottleneck for
 * shader compilation. To avoid the overhead, we draw a full-screen triangle that will clear the
 * AOVs for the pixel affected by the next layer using stencil test after the pre-pass.
 */
[[fragment, early_fragment_tests]]
void aov_clear_frag([[resource_table]] RenderPassOutput &render_passes,
                    [[resource_table]] Uniform &uni,
                    [[frag_coord]] const float4 frag_co)
{
  render_passes.clear_aovs(uni, int2(frag_co.xy));
}

PipelineGraphic aov_clear(fullscreen_vert,
                          aov_clear_frag,
                          LightEvalConstants{.light_closure_count_reflect = 1,
                                             .light_closure_count_transmit = 1});

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deferred Pipeline
 * \{ */

struct LightEval {
  [[specialization_constant(true)]] bool use_split_indirect;
  [[specialization_constant(true)]] bool use_lightprobe_eval;
  [[specialization_constant(false)]] bool use_transmission;
  [[specialization_constant(-1)]] int render_pass_shadow_id;
  [[specialization_constant(1)]] int shadow_ray_count;
  [[specialization_constant(6)]] int shadow_ray_step_count;

  /* Chaining to next pass. */
  [[image(2, write, DEFERRED_RADIANCE_FORMAT)]] uimage2DArray direct_radiance_imgs;
  /* Optimized out if use_split_indirect is false. */
  [[image(3, write, RAYTRACE_RADIANCE_FORMAT)]] image2D indirect_radiance_1_img;
  [[image(4, write, RAYTRACE_RADIANCE_FORMAT)]] image2D indirect_radiance_2_img;
  [[image(5, write, RAYTRACE_RADIANCE_FORMAT)]] image2D indirect_radiance_3_img;

  void write_radiance_direct(uchar layer_index, int2 texel, float3 radiance)
  {
    uint data = rgb9e5_encode(radiance);
    imageStore(direct_radiance_imgs, int3(texel, layer_index), uint4(data));
  }

  void write_radiance_indirect(uchar layer_index, int2 texel, float3 radiance)
  {
    /* TODO(fclem): Layered texture. */
    if (layer_index == 0u) {
      imageStore(indirect_radiance_1_img, texel, float4(radiance, 1.0f));
    }
    else if (layer_index == 1u) {
      imageStore(indirect_radiance_2_img, texel, float4(radiance, 1.0f));
    }
    else if (layer_index == 2u) {
      imageStore(indirect_radiance_3_img, texel, float4(radiance, 1.0f));
    }
  }
};

/* Deferred direct light evaluation function.
 * Load all BSDFs closures and evaluate LTC for each selected lights. */
/** Native closures, attenuation, linking, cookies and passes. A negative visibility
 * asks the common evaluator to resolve the existing shadow maps. */
struct RayLightIterator {
  [[resource_table]] LightEvalData inner;
  [[resource_table]] LightRenderData light_data;
  [[acceleration_structure(0)]] const accelerationStructure shadow_as;

  [[push_constant]] const int hwrt_shadow_samples;
  [[push_constant]] const int hwrt_coverage_mode;
  [[storage(5, read)]] const uint4 (&shadow_triangles)[];
  [[storage(7, read)]] const float4 (&shadow_coverage)[];
  [[storage(12, read)]] const uint4 (&shadow_uv)[];
  [[sampler(8)]] sampler2DArray opacity_repeat_tx;
  [[sampler(9)]] sampler2DArray opacity_clamp_tx;

  float opacity(uint object, uint primitive, float2 bary, bool front) const
  {
    uint4 inst = floatBitsToUint(shadow_coverage[object]);
    uint tri = inst.x + primitive;
    uint slot = min(shadow_triangles[tri].w & 65535u, inst.z - 1u);
    uint offset = inst.y + slot * 3u;
    float4 info = shadow_coverage[offset];
    /* Vulkan reports object-space faces. Match the raster pipeline that reverses
     * winding on mirrored objects, without inverting the authored face twice. */
    if (info.z != 0.0f && !front) {
      return 0.0f;
    }
    if (info.w != 0.0f) {
      return -1.0f;
    }
    if (info.y < 0.0f) {
      return saturate(info.x);
    }
    uint4 uv_tri = shadow_uv[tri];
    if (uv_tri.w == 0xffffffffu) {
      return -1.0f;
    }
    float2 uv = unpackHalf2x16(uv_tri.x) * (1.0f - bary.x - bary.y) +
                unpackHalf2x16(uv_tri.y) * bary.x + unpackHalf2x16(uv_tri.z) * bary.y;
    float4 u = shadow_coverage[offset + 1u];
    float4 v = shadow_coverage[offset + 2u];
    float2 st = float2(dot(u.xyz, float3(uv, 1.0f)), dot(v.xyz, float3(uv, 1.0f)));
    int flags = int(u.w);
    int extend = flags & 3;
    if (extend == 2 && (any(lessThan(st, float2(0.0f))) || any(greaterThan(st, float2(1.0f))))) {
      return 0.0f;
    }
    if (extend == 3) {
      st = 1.0f - abs(fract(st * 0.5f) * 2.0f - 1.0f);
    }
    if ((flags & 32) != 0) {
      st = (floor(st * 256.0f) + 0.5f) / 256.0f;
    }
    float3 coord = float3(st, info.y);
    float4 texel = extend == 0 ? textureLod(opacity_repeat_tx, coord, 0.0f) :
                                 textureLod(opacity_clamp_tx, coord, 0.0f);
    int component = (flags >> 2) & 7;
    float value = component == 0 ? dot(texel.rgb, float3(0.2126f, 0.7152f, 0.0722f)) :
                                   texel[clamp(component - 1, 0, 3)];
    return saturate(value * info.x);
  }

  float ray_visibility(float3 P, float3 Ng, float3 L, float distance, bool sun, float alpha) const
  {
    float bias = max(0.00012f, reduce_max(abs(P)) * 0.0000015f);
    if (!sun) {
      if (distance <= max(1e-6f, bias * 0.5f)) {
        return 1.0f;
      }
      bias = min(bias, distance * 0.01f);
    }
    const float3 face = dot(Ng, L) >= 0.0f ? Ng : -Ng;
    const float3 offset = face * bias + L * (bias * 0.25f);
    const float3 origin = P + offset;
    float tmax = 1.0e16f;
    if (!sun) {
      /* Point at the same sample after the normal offset. A blocker behind a local
       * source must never cast a shadow onto a receiver in front of the light. */
      L = normalize_and_get_length(L * distance - offset, tmax);
      tmax -= bias * 0.5f;
    }
    if (hwrt_coverage_mode == 2) {
      return -1.0f;
    }
    const bool evaluate = hwrt_coverage_mode == 1;
    rayQuery q;
    rayQueryInitialize(q,
                       shadow_as,
                       gpu_RayFlagsTerminateOnFirstHit |
                           (evaluate ? gpu_RayFlagsNoOpaque : gpu_RayFlagsOpaque),
                       0x02u,
                       origin,
                       bias * 0.25f,
                       L,
                       tmax);
    while (rayQueryProceed(q)) {
      if (evaluate && rayQueryGetIntersectionType(q, false) == gpu_RayQueryCandidateIntersectionTriangle)
      {
        uint object = rayQueryGetIntersectionInstanceId(q, false);
        uint primitive = rayQueryGetIntersectionPrimitiveIndex(q, false);
        float coverage = opacity(object, primitive,
                                 rayQueryGetIntersectionBarycentrics(q, false),
                                 rayQueryGetIntersectionFrontFace(q, false));
        if (coverage < 0.0f) {
          return -1.0f;
        }
        float xi = fract(alpha + float(floatBitsToUint(shadow_coverage[object].w) & 255u) * 0.56984029f +
                         float(primitive & 255u) * 0.75487767f);
        if (coverage > xi) {
          rayQueryConfirmIntersection(q);
        }
      }
    }
    return rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone ?
               1.0f :
               0.0f;
  }

  float visibility_at(LightData lamp, bool sun, float3 P, float3 Ng, float2 texel) const
  {
    LightVector lv = LightVector::get(lamp, sun, P);
    if (!sun && (lv.dist <= 1e-6f ||
                 light_attenuation_surface(lamp, false, lv) < LIGHT_ATTENUATION_THRESHOLD))
    {
      return 1.0f;
    }
    /* Use the original shape, never the jittered VSM projection. The latter already
     * applies spatial jitter and a separate, non-physical overblur scale. */
    bool soft = (lamp.flags & LIGHT_HWRT_SOFT) != 0;
    float3 noise = inner.utility_tx.fetch(texel, UTIL_BLUE_NOISE_LAYER).xyz;
    float3 shift = float3(0.0f);
    if (inner.shadow_data.constants.shadow_random) [[static_branch]] {
      if (!inner.shadow_data.constants.shadow_static_noise) [[static_branch]] {
        shift = inner.shadow_data.sampling.rng_3D_get(SAMPLING_SHADOW_U);
      }
    }
    float3 scramble = fract(noise + shift +
                            float((uint(lamp.flags) >> 16u) & 255u) * float3(0.75487767f, 0.56984029f, 0.41f));
    if (!soft) {
      return ray_visibility(P, Ng, lv.L, lv.dist, sun, scramble.z);
    }
    float sum = 0.0f;
    int count = clamp(hwrt_shadow_samples, 1, 64);
    for (int j = 0; j < count; j++) {
      float2 u = fract(random::hammersley_2d(j, count) + scramble.xy);
      float3 L = lv.L;
      float distance = lv.dist;
      if (sun) {
        float cos_angle = inversesqrt(1.0f + square(lamp.sun.shape_radius));
        L = from_up_axis(lv.L) * sample_uniform_cone(u, cos_angle);
      }
      else if (is_area_light(lamp.type)) {
        float2 unit = lamp.type == LIGHT_RECT ? u * 2.0f - 1.0f : sample_disk(u);
        float2 xy = unit * lamp.area.size;
        float3 delta = lamp.position() - P + lamp.x_axis() * xy.x + lamp.y_axis() * xy.y;
        L = normalize_and_get_length(delta, distance);
      }
      else {
        /* Solid angle of a spherical emitter, clipped at the first intersection with
         * its surface. The shading integral is still evaluated by native EEVEE LTC. */
        float radius = lamp.local.local.shape_radius;
        if (lv.dist <= radius) {
          return 1.0f;
        }
        float cos_angle = sqrt(max(0.0f, 1.0f - square(radius / lv.dist)));
        float3 local_dir = sample_uniform_cone(u, cos_angle);
        L = from_up_axis(lv.L) * local_dir;
        float perp_sq = square(lv.dist) * dot(local_dir.xy, local_dir.xy);
        distance = lv.dist * local_dir.z - sqrt(max(0.0f, square(radius) - perp_sq));
      }
      float sample_value = ray_visibility(
          P, Ng, L, distance, sun, fract(scramble.z + float(j) * 0.618034f));
      if (sample_value < 0.0f) {
        return -1.0f;
      }
      sum += sample_value;
    }
    return sum / float(count);
  }

  void eval_reflection(light::EvalCtx<false> &ctx, float vPz)
  {
    ctx.hard_sun_full = float3(0.0f);
    ctx.hard_sun_lit = float3(0.0f);
    if (inner.constants.light_closure_eval_count_reflect > 0) [[static_branch]] {
      light::VisibleLightIterator it;
      it.init(light_data, ctx.texel, vPz, uint(ctx.receiver_light_set));
      while (it.next(light_data)) {
        LightData emitter = light_data.light_buf[it.index_get()];
        const bool sun = it.is_directional();
        float visibility = -1.0f;
        if ((emitter.flags & LIGHT_HWRT_SHADOW) != 0 &&
            light::light_linking_affects_receiver(emitter.light_set_membership, ctx.receiver_light_set))
        {
          visibility = visibility_at(emitter, sun, ctx.P, ctx.Ng, ctx.texel);
        }
        ctx.light_eval_single(inner, emitter, sun, visibility);
      }
    }
  }

  void eval_transmission(light::EvalCtx<true> &ctx, float vPz)
  {
    if (inner.constants.light_closure_eval_count_transmit > 0) [[static_branch]] {
      light::foreach_visible(light_data, ctx.texel, vPz, ctx, inner);
    }
  }
};

template<typename IteratorT>
void light_eval_impl(LightEval &srt,
                     IteratorT &lights,
                     const draw::View &views,
                     const draw::Infos &infos,
                     const Uniform &uni,
                     const LightprobeRenderData &lightprobes,
                     const HiZ &hiz,
                     const UtilityTexture &util_tx,
                     const gbuffer::Reader &reader,
                     RenderPassOutput &render_passes,
                     const float4 frag_co,
                     const VertOut v_out)
{
  [[resource_table]] LightEvalData &lrt = lights.inner;

  const int2 texel = int2(frag_co.xy);

  /* Bias the shading point position because of depth buffer precision.
   * Constant is taken from https://www.terathon.com/gdc07_lengyel.pdf. */
  constexpr float bias = 2.4e-7f;

  const float depth = texelFetch(hiz.hiz_tx, texel, 0).r - bias;
  const gbuffer::Layers gbuf = reader.read_layers(texel);
  const Thickness thickness = reader.read_thickness(gbuf.header, texel);
  const uchar closure_count = gbuf.header.closure_len();

  const ViewMatrices view = views.get(0);

  const float3 P = view.point_screen_to_world(float3(v_out.screen_uv, depth));
  const float3 Ng = gbuf.header.geometry_normal(gbuf.surface_N());
  const float3 V = view.world_incident_vector(P);
  const float vPz = dot(view.forward(), P) - dot(view.forward(), view.position());

  light::EvalCtx<false> ctx;
  ctx.has_soft_shadow = false;
  /* Unroll light stack array assignments to avoid non-constant indexing. */
  for (uint i = 0u; i < 3; i++) [[unroll]] {
    if (lrt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
      ctx.stack.cl[i] = closure_light_new(util_tx, gbuf.layer[i], V);
    }
  }

  ctx.P = P;
  ctx.Ng = Ng;
  ctx.texel = frag_co.xy;
  ctx.thickness = thickness;
  ctx.receiver_light_set = 0;
  ctx.receiver_object_id = 0u;
  ctx.terminator_normal_offset = 0.0f;
  ctx.terminator_geometry_offset = 0.0f;
  ctx.ray_count = srt.shadow_ray_count;
  ctx.ray_step_count = srt.shadow_ray_step_count;
  if (gbuf.header.use_object_id()) {
    uint object_id = reader.read_object_id(texel);
    ObjectInfos object_infos = infos.get(object_id);
    ctx.receiver_light_set = receiver_light_set_get(object_infos);
    ctx.receiver_object_id = object_id;
    ctx.terminator_normal_offset = object_infos.shadow_terminator_normal_offset;
    ctx.terminator_geometry_offset = object_infos.shadow_terminator_geometry_offset;
  }

  /* TODO(fclem): If transmission (no SSS) is present, we could reduce LIGHT_CLOSURE_EVAL_COUNT
   * by 1 for this evaluation and skip evaluating the transmission closure twice. */
  lights.eval_reflection(ctx, vPz);

  if (srt.use_transmission) {
    light::EvalCtx<true> ctx_tr = light::init_from_reflect_ctx(ctx);

    ClosureUndetermined cl_transmit = gbuf.layer[0];
    const bool is_sss = cl_transmit.type == CLOSURE_BSSRDF_BURLEY_ID;
    const Thickness transmit_thickness = is_sss ? reader.read_sss_thickness(gbuf.header, texel) :
                                                  thickness;
    ctx_tr.thickness = transmit_thickness;
    ctx_tr.stack.cl[0] = closure_light_new(util_tx, cl_transmit, V, transmit_thickness);

    /* NOTE: Only evaluates `stack.cl[0]`. */
    lights.eval_transmission(ctx_tr, vPz);

    if (is_sss) {
      /* Apply transmission profile onto transmitted light and sum with reflected light. */
      float3 sss_profile = subsurface_transmission(
          util_tx, to_closure_subsurface(cl_transmit).sss_radius, transmit_thickness.value());
      ctx.stack.cl[0].light_shadowed += ctx_tr.stack.cl[0].light_shadowed * sss_profile;
      ctx.stack.cl[0].light_unshadowed += ctx_tr.stack.cl[0].light_unshadowed * sss_profile;
    }
    else {
      ctx.stack.cl[0].light_shadowed = ctx_tr.stack.cl[0].light_shadowed;
      ctx.stack.cl[0].light_unshadowed = ctx_tr.stack.cl[0].light_unshadowed;
    }
  }

  /* An extended direct-light array reserves layers 3..5 for diffuse visibility,
   * unoccluded irradiance and normal/bin metadata. Never filter material color
   * or the other closures. Per-channel ratios preserve colored illumination. */
  if (imageSize(srt.direct_radiance_imgs).z > 3 && !srt.use_transmission && ctx.has_soft_shadow) {
    uint3 bins = gbuf.header.bin_index_per_layer();
    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (lrt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        if (i < closure_count && gbuf.layer[i].type == CLOSURE_BSDF_DIFFUSE_ID) {
          float3 full = max(float3(0.0f), ctx.stack.cl[i].light_unshadowed - ctx.hard_sun_full);
          if (reduce_add(full) > 1e-6f) {
            float3 lit = ctx.stack.cl[i].light_shadowed - ctx.hard_sun_lit;
            float3 visibility = saturate(lit * safe_rcp(full));
            /* Bin + 1 uses two bits. Bit 2 requests a correction to the original direct light. */
            uint code = uint(bins[i]) + 1u;
            if (reduce_max(ctx.hard_sun_full) > 0.0f) {
              code |= 4u;
            }
            uint shadow_meta = packSnorm4x8(float4(Ng, float(code) / 127.0f));
            imageStore(srt.direct_radiance_imgs, int3(texel, 3), uint4(rgb9e5_encode(visibility)));
            imageStore(srt.direct_radiance_imgs, int3(texel, 4), uint4(rgb9e5_encode(full)));
            imageStore(srt.direct_radiance_imgs, int3(texel, 5), uint4(shadow_meta));
          }
        }
      }
    }
  }

  if (srt.render_pass_shadow_id != -1) {
    float3 radiance_shadowed = float3(0);
    float3 radiance_unshadowed = float3(0);
    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (lrt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        if (i < closure_count) {
          radiance_shadowed += ctx.stack.cl[i].light_shadowed;
          radiance_unshadowed += ctx.stack.cl[i].light_unshadowed;
        }
      }
    }
    float3 shadows = radiance_shadowed * safe_rcp(radiance_unshadowed);
    render_passes.store_value(texel, srt.render_pass_shadow_id, average(shadows));
  }

  if (srt.use_lightprobe_eval) {
    LightProbeSample samp = lightprobes.load(frag_co.xy, P, Ng, V);

    float clamp_indirect = uni.uniform_buf.clamp.surface_indirect;
    samp.volume_irradiance = spherical_harmonics::clamp_energy(samp.volume_irradiance,
                                                               clamp_indirect);

    uint3 bin_indices = gbuf.header.bin_index_per_layer();

    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (lrt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        if (i < closure_count) {
          float3 indirect_light = lightprobes.eval(samp, gbuf.layer[i], P, V, thickness);
          float3 direct_light = ctx.stack.cl[i].light_shadowed;
          if (srt.use_split_indirect) {
            srt.write_radiance_indirect(bin_indices[i], texel, indirect_light);
            srt.write_radiance_direct(bin_indices[i], texel, direct_light);
          }
          else {
            srt.write_radiance_direct(bin_indices[i], texel, direct_light + indirect_light);
          }
        }
      }
    }
  }
  else {
    uint3 bin_indices = gbuf.header.bin_index_per_layer();

    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if (lrt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
        if (i < closure_count) {
          float3 direct_light = ctx.stack.cl[i].light_shadowed;
          srt.write_radiance_direct(bin_indices[i], texel, direct_light);
        }
      }
    }
  }
}

template void light_eval_impl<LightEvalIterator>(
    LightEval &,
    LightEvalIterator &,
    const draw::View &,
    const draw::Infos &,
    const Uniform &,
    const LightprobeRenderData &,
    const HiZ &,
    const UtilityTexture &,
    const gbuffer::Reader &,
    RenderPassOutput &,
    const float4,
    const VertOut);
template void light_eval_impl<RayLightIterator>(
    LightEval &,
    RayLightIterator &,
    const draw::View &,
    const draw::Infos &,
    const Uniform &,
    const LightprobeRenderData &,
    const HiZ &,
    const UtilityTexture &,
    const gbuffer::Reader &,
    RenderPassOutput &,
    const float4,
    const VertOut);

[[fragment, early_fragment_tests]]
void light_eval_frag([[resource_table]] LightEval &srt,
                     [[resource_table]] LightEvalIterator &lights,
                     [[resource_table]] const draw::View &views,
                     [[resource_table]] const draw::Infos &infos,
                     [[resource_table]] const Uniform &uni,
                     [[resource_table]] const LightprobeRenderData &lightprobes,
                     [[resource_table]] const HiZ &hiz,
                     [[resource_table]] const UtilityTexture &util_tx,
                     [[resource_table]] const gbuffer::Reader &reader,
                     [[resource_table]] RenderPassOutput &render_passes,
                     [[frag_coord]] const float4 frag_co,
                     [[in]] const VertOut v_out)
{
  light_eval_impl(srt, lights, views, infos, uni, lightprobes, hiz, util_tx, reader,
                  render_passes, frag_co, v_out);
}

[[fragment, early_fragment_tests]]
void hwrt_light_eval_frag([[resource_table]] LightEval &srt,
                     [[resource_table]] RayLightIterator &lights,
                     [[resource_table]] const draw::View &views,
                     [[resource_table]] const draw::Infos &infos,
                     [[resource_table]] const Uniform &uni,
                     [[resource_table]] const LightprobeRenderData &lightprobes,
                     [[resource_table]] const HiZ &hiz,
                     [[resource_table]] const UtilityTexture &util_tx,
                     [[resource_table]] const gbuffer::Reader &reader,
                     [[resource_table]] RenderPassOutput &render_passes,
                     [[frag_coord]] const float4 frag_co,
                     [[in]] const VertOut v_out)
{
  light_eval_impl(srt, lights, views, infos, uni, lightprobes, hiz, util_tx, reader,
                  render_passes, frag_co, v_out);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Probe Capture Pipeline
 * \{ */

/* Sphere probe evaluate everything as diffuse since they can only rely on volume light-probes
 * being available. */
[[fragment, early_fragment_tests]]
void sphere_eval_frag([[resource_table]] LightEvalIterator &lights,
                      [[resource_table]] const draw::View &views,
                      [[resource_table]] const draw::Infos &infos,
                      [[resource_table]] const Sampling &sampling,
                      [[resource_table]] const LightprobeVolumeRenderData &lightprobes,
                      [[resource_table]] const Uniform &uni,
                      [[resource_table]] const HiZ &hiz,
                      [[resource_table]] const UtilityTexture &util_tx,
                      [[resource_table]] const gbuffer::Reader &reader,
                      [[frag_coord]] const float4 frag_co,
                      [[in]] const VertOut v_out,
                      [[out]] FragOut &frag_out)
{
  int2 texel = int2(frag_co.xy);

  float depth = texelFetch(hiz.hiz_tx, texel, 0).r;

  const gbuffer::Layers gbuf = reader.read_layers(texel);

  if (gbuf.has_no_closure()) {
    frag_out.radiance = float4(0.0f);
    return;
  }

  const uchar closure_count = gbuf.header.closure_len();
  const Thickness thickness = reader.read_thickness(gbuf.header, texel);

  float3 albedo_front = float3(0.0f);
  float3 albedo_back = float3(0.0f);

  /* Unroll needed for gbuf.layer access. */
  for (int i = 0; i < 3 /* GBUFFER_LAYER_MAX */; i++) [[unroll]] {
    if (i < closure_count) {
      ClosureUndetermined cl = gbuf.layer[i];
      switch (cl.type) {
        case CLOSURE_BSSRDF_BURLEY_ID:
        case CLOSURE_BSDF_DIFFUSE_ID:
        case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID:
          albedo_front += cl.color;
          break;
        case CLOSURE_BSDF_TRANSLUCENT_ID:
        case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
          albedo_back += (thickness.value() != 0.0f) ? square(cl.color) : cl.color;
          break;
        case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID:
          albedo_back += cl.color;
          break;
        case CLOSURE_NONE_ID:
          /* TODO(fclem): Assert. */
          break;
      }
    }
  }

  const ViewMatrices view = views.get(0);

  float3 P = view.point_screen_to_world(float3(v_out.screen_uv, depth));
  float3 Ng = gbuf.header.geometry_normal(gbuf.surface_N());
  float3 V = view.world_incident_vector(P);
  float vPz = dot(view.forward(), P) - dot(view.forward(), view.position());

  ClosureUndetermined cl;
  cl.N = gbuf.surface_N();
  cl.type = CLOSURE_BSDF_DIFFUSE_ID;

  ClosureUndetermined cl_transmit;
  cl_transmit.N = gbuf.surface_N();
  cl_transmit.type = CLOSURE_BSDF_TRANSLUCENT_ID;

  light::EvalCtx<false> ctx;
  ctx.P = P;
  ctx.Ng = Ng;
  ctx.texel = frag_co.xy;
  ctx.thickness = thickness;
  ctx.receiver_light_set = 0;
  ctx.receiver_object_id = 0u;
  ctx.terminator_normal_offset = 0.0f;
  ctx.terminator_geometry_offset = 0.0f;
  ctx.ray_count = uni.uniform_buf.shadow.ray_count;
  ctx.ray_step_count = uni.uniform_buf.shadow.step_count;
  if (gbuf.header.use_object_id()) {
    uint object_id = reader.read_object_id(texel);
    ObjectInfos object_infos = infos.get(object_id);
    ctx.receiver_light_set = receiver_light_set_get(object_infos);
    ctx.receiver_object_id = object_id;
    ctx.terminator_normal_offset = object_infos.shadow_terminator_normal_offset;
    ctx.terminator_geometry_offset = object_infos.shadow_terminator_geometry_offset;
  }

  /* Direct light. */
  ctx.stack.cl[0] = closure_light_new(util_tx, cl, V);
  lights.eval_reflection(ctx, vPz);

  float3 radiance_front = ctx.stack.cl[0].light_shadowed;

  light::EvalCtx<true> ctx_tr = light::init_from_reflect_ctx(ctx);

  ctx_tr.stack.cl[0] = closure_light_new(util_tx, cl_transmit, V, thickness);
  lights.eval_transmission(ctx_tr, vPz);

  float3 radiance_back = ctx_tr.stack.cl[0].light_shadowed;

  /* Indirect light. */
  /* Can only load irradiance to avoid dependency loop with the reflection probe. */
  SphericalHarmonicL1<float4> sh = lightprobes.sample_probe(sampling, P, V, Ng);

  radiance_front += sh.evaluate_lambert(Ng).rgb;
  /* TODO(fclem): Correct transmission eval. */
  radiance_back += sh.evaluate_lambert(-Ng).rgb;

  frag_out.radiance = float4(radiance_front * albedo_front + radiance_back * albedo_back, 0.0f);
}

struct PlanarProbeEval {
  /* TODO(fclem): Workaround waiting for this lib to be ported to BSL.  */
  [[compilation_constant]] bool legacy_sphere_probe_enable;
};

[[fragment, early_fragment_tests]]
void planar_eval_frag([[resource_table]] PlanarProbeEval & /*srt*/,
                      [[resource_table]] LightEvalIterator &lights,
                      [[resource_table]] const draw::View &views,
                      [[resource_table]] const draw::Infos &infos,
                      [[resource_table]] const LightprobeRenderData &lightprobes,
                      [[resource_table]] const Uniform &uni,
                      [[resource_table]] const Sampling &sampling,
                      [[resource_table]] const HiZ &hiz,
                      [[resource_table]] const UtilityTexture &util_tx,
                      [[resource_table]] const gbuffer::Reader &reader,
                      [[frag_coord]] const float4 frag_co,
                      [[in]] const VertOut v_out,
                      [[out]] FragOut &frag_out)
{
  int2 texel = int2(frag_co.xy);

  float depth = texelFetch(hiz.hiz_tx, texel, 0).r;

  const gbuffer::Layers gbuf = reader.read_layers(texel);
  const uchar closure_count = gbuf.header.closure_len();
  const Thickness thickness = reader.read_thickness(gbuf.header, texel);

  float3 albedo_front = float3(0.0f);
  float3 albedo_back = float3(0.0f);

  ClosureUndetermined cl_reflect;
  cl_reflect.type = CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID;
  cl_reflect.color = float3(0.0);
  cl_reflect.N = float3(0.0);
  cl_reflect.data = float4(0.0);
  float reflect_weight = 0.0;

  ClosureUndetermined cl_refract;
  cl_refract.type = CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID;
  cl_refract.color = float3(0.0);
  cl_refract.N = float3(0.0);
  cl_refract.data = float4(0.0);
  float refract_weight = 0.0;

  /* Unroll needed for gbuf.layer access. */
  for (int i = 0; i < 3; i++) [[unroll]] {
    if (i < closure_count) {
      ClosureUndetermined cl = gbuf.layer[i];
      switch (cl.type) {
        case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID: {
          cl_reflect.color += cl.color;
          /* Average roughness and normals. */
          float weight = reduce_add(cl.color);
          cl_reflect.N += cl.N * weight;
          cl_reflect.data += cl.data * weight;
          reflect_weight += weight;
          break;
        }
        case CLOSURE_BSSRDF_BURLEY_ID:
        case CLOSURE_BSDF_DIFFUSE_ID:
          albedo_front += cl.color;
          break;
        case CLOSURE_BSDF_TRANSLUCENT_ID:
          albedo_back += (thickness.value() != 0.0f) ? square(cl.color) : cl.color;
          break;
        case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID: {
          cl_refract.color += (thickness.value() != 0.0f) ? square(cl.color) : cl.color;
          /* Average roughness and normals. */
          float weight = reduce_add(cl.color);
          cl_refract.N += cl.N * weight;
          cl_refract.data += cl.data * weight;
          refract_weight += weight;
          break;
        }
        case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID: {
          cl_refract.color += cl.color;
          /* Average roughness and normals. */
          float weight = reduce_add(cl.color);
          cl_refract.N += cl.N * weight;
          cl_refract.data += cl.data * weight;
          refract_weight += weight;
          break;
        }
        case CLOSURE_NONE_ID:
          /* TODO(fclem): Assert. */
          break;
      }
    }
  }

  {
    if (reflect_weight > 1e-6) {
      float inv_weight = 1.0f / reflect_weight;
      cl_reflect.N *= inv_weight;
      cl_reflect.data *= inv_weight;
    }
    else {
      /* This is needed in order to avoid NaN during the lighting evaluation. */
      cl_reflect.N = gbuf.surface_N();
      cl_reflect.data.xy = float2(1.0f);
    }
  }
  {
    if (refract_weight > 1e-6) {
      float inv_weight = 1.0f / refract_weight;
      cl_refract.N *= inv_weight;
      cl_refract.data *= inv_weight;
    }
    else {
      /* This is needed in order to avoid NaN during the lighting evaluation. */
      cl_refract.N = gbuf.surface_N();
      cl_refract.data.xy = float2(1.0f);
    }
  }

  const ViewMatrices view = views.get(0);

  float3 P = view.point_screen_to_world(float3(v_out.screen_uv, depth));
  float3 Ng = gbuf.header.geometry_normal(gbuf.surface_N());
  float3 V = view.world_incident_vector(P);
  float vPz = dot(view.forward(), P) - dot(view.forward(), view.position());

  ClosureUndetermined cl;
  cl.N = gbuf.surface_N();
  cl.type = CLOSURE_BSDF_DIFFUSE_ID;

  ClosureUndetermined cl_transmit;
  cl_transmit.N = gbuf.surface_N();
  cl_transmit.type = CLOSURE_BSDF_TRANSLUCENT_ID;

  light::EvalCtx<false> ctx;
  ctx.P = P;
  ctx.Ng = Ng;
  ctx.texel = frag_co.xy;
  ctx.thickness = thickness;
  ctx.receiver_light_set = 0;
  ctx.receiver_object_id = 0u;
  ctx.terminator_normal_offset = 0.0f;
  ctx.terminator_geometry_offset = 0.0f;
  ctx.ray_count = uni.uniform_buf.shadow.ray_count;
  ctx.ray_step_count = uni.uniform_buf.shadow.step_count;
  if (gbuf.header.use_object_id()) {
    uint object_id = reader.read_object_id(texel);
    ObjectInfos object_infos = infos.get(object_id);
    ctx.receiver_light_set = receiver_light_set_get(object_infos);
    ctx.receiver_object_id = object_id;
    ctx.terminator_normal_offset = object_infos.shadow_terminator_normal_offset;
    ctx.terminator_geometry_offset = object_infos.shadow_terminator_geometry_offset;
  }

  /* Direct light. */
  ctx.stack.cl[0] = closure_light_new(util_tx, cl, V);
  ctx.stack.cl[1] = closure_light_new(util_tx, cl_reflect, V);
  lights.eval_reflection(ctx, vPz);

  float3 radiance_front = ctx.stack.cl[0].light_shadowed;
  float3 radiance_reflect = ctx.stack.cl[1].light_shadowed;

  light::EvalCtx<true> ctx_tr = light::init_from_reflect_ctx(ctx);
  ctx_tr.stack.cl[0] = closure_light_new(util_tx, cl_transmit, V, thickness);
  ctx_tr.stack.cl[1] = closure_light_new(util_tx, cl_refract, V, thickness);
  lights.eval_transmission(ctx_tr, vPz);

  float3 radiance_back = ctx_tr.stack.cl[0].light_shadowed;
  float3 radiance_refract = ctx_tr.stack.cl[1].light_shadowed;

  /* Indirect light. */
  [[resource_table]] const LightprobeVolumeRenderData &lp_volumes = lightprobes.volumes;
  SphericalHarmonicL1<float4> sh = lp_volumes.sample_probe(sampling, P, V, Ng);
  LightProbeSample samp = lightprobes.load(frag_co.xy, P, Ng, V);

  radiance_front += sh.evaluate_lambert(Ng).rgb;
  radiance_back += sh.evaluate_lambert(-Ng).rgb;
  radiance_reflect += lightprobes.eval(samp, cl_reflect, P, V, thickness);
  radiance_refract += lightprobes.eval(samp, cl_refract, P, V, thickness);

  /* Note: planar probes use transmittance and not alpha for transparency. */
  frag_out.radiance = float4(0.0f);
  frag_out.radiance.xyz += radiance_reflect * cl_reflect.color;
  frag_out.radiance.xyz += radiance_refract * cl_refract.color;
  frag_out.radiance.xyz += radiance_front * albedo_front;
  frag_out.radiance.xyz += radiance_back * albedo_back;
}

/** \} */

struct ShadowFilter {
  [[image(0, read_write, DEFERRED_RADIANCE_FORMAT)]] uimage2DArray lighting_img;
  [[image(1, write, SFLOAT_16_16_16_16)]] image2DArray filtered_img;
  [[sampler(0)]] const sampler2DArray previous_tx;
  [[sampler(1)]] const sampler2DDepth depth_tx;
  [[sampler(2)]] const sampler2D velocity_tx;
  [[push_constant]] const int mode;
  [[push_constant]] const int step_size;
  [[push_constant]] const bool first_pass;
  [[push_constant]] const bool last_pass;
  [[push_constant]] const bool write_history;
  [[push_constant]] const bool use_history;
  [[push_constant]] const float4x4 prev_projection;
  [[push_constant]] const float4 prev_depth_row;

  float4 visibility(int2 p) const
  {
    if (first_pass) {
      return float4(rgb9e5_decode(imageLoad(lighting_img, int3(p, 3)).r), 0.0f);
    }
    return texelFetch(previous_tx, int3(p, 0), 0);
  }
};

[[compute, local_size(8, 8)]]
void shadow_filter_comp([[resource_table]] ShadowFilter &srt,
                        [[resource_table]] const draw::View &views,
                        [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 extent = imageSize(srt.lighting_img).xy;
  if (any(greaterThanEqual(p, extent))) {
    return;
  }
  uint meta = imageLoad(srt.lighting_img, int3(p, 5)).r;
  if (meta == 0u) {
    if (!srt.last_pass || srt.write_history) {
      imageStore(srt.filtered_img, int3(p, 0), float4(0.0f));
    }
    if (srt.write_history) {
      imageStore(srt.filtered_img, int3(p, 1), float4(0.0f));
    }
    return;
  }
  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(extent);
  float depth = reverse_z::read(texelFetch(srt.depth_tx, p, 0).r);
  float3 P = view.point_screen_to_world(float3(uv, depth));
  float z = -view.depth_screen_to_view(depth);
  float3 N = unpackSnorm4x8(meta).xyz;
  float3 full = rgb9e5_decode(imageLoad(srt.lighting_img, int3(p, 4)).r);
  float4 center = srt.visibility(p);
  float3 lo = center.rgb;
  float3 hi = center.rgb;
  float3 sum = center.rgb;
  float weights = 1.0f;
  float moment = dot(center.rgb, center.rgb);
  /* Cross kernel for bilateral and clipping. Dilated separable tent product for wavelets. */
  for (int i = 0; i < 9; i++) {
    int2 d = int2(i % 3 - 1, i / 3 - 1);
    int r = abs(d.x) + abs(d.y);
    if (r == 0 || (r == 2 && srt.mode != 2)) {
      continue;
    }
    int2 q = p + d * srt.step_size;
    if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, extent))) {
      continue;
    }
    uint other = imageLoad(srt.lighting_img, int3(q, 5)).r;
    if (other == 0u) {
      continue;
    }
    float3 n = unpackSnorm4x8(other).xyz;
    float qdepth = reverse_z::read(texelFetch(srt.depth_tx, q, 0).r);
    float3 Q = view.point_screen_to_world(float3((float2(q) + 0.5f) / float2(extent), qdepth));
    float plane = abs(dot(Q - P, N)) / max(1e-5f, abs(z) * 0.001f * float(srt.step_size));
    float3 light = rgb9e5_decode(imageLoad(srt.lighting_img, int3(q, 4)).r);
    float3 delta = (full - light) / (full + light + 1e-5f);
    float w = exp2(-plane - 16.0f * dot(delta, delta) - 24.0f * dot(n - N, n - N));
    if (w < 0.05f) {
      continue;
    }
    float4 tap = srt.visibility(q);
    lo = min(lo, tap.rgb);
    hi = max(hi, tap.rgb);
    if (srt.mode == 2) {
      w *= r == 2 ? 0.25f : 0.5f;
      /* The first scale estimates variance. Guide subsequent scales with it. */
      if (!srt.first_pass) {
        float3 diff = tap.rgb - center.rgb;
        w *= exp2(-dot(diff, diff) / (0.01f + 6.0f * (center.a + tap.a)));
      }
    }
    sum += w * tap.rgb;
    moment += w * dot(tap.rgb, tap.rgb);
    weights += w;
  }
  float3 value = sum / weights;
  float variance = max(0.0f, (moment / weights - dot(value, value)) / 3.0f);
  if (srt.mode == 0) {
    value = center.rgb;
  }
  if (srt.use_history) {
    float4 clip = srt.prev_projection * float4(P, 1.0f);
    float2 prev_uv = clip.xy / max(clip.w, 1e-8f) * 0.5f + 0.5f;
    if (all(equal(textureSize(srt.velocity_tx, 0), extent))) {
      float4 vec = texelFetch(srt.velocity_tx, p, 0);
      if (vec.x != VELOCITY_INVALID) {
        prev_uv = uv + velocity::unpack(vec).xy;
      }
    }
    if (clip.w > 0.0f && all(greaterThanEqual(prev_uv, float2(0.0f))) &&
        all(lessThan(prev_uv, float2(1.0f)))) {
      int2 h = int2(prev_uv * float2(extent));
      float4 geom = texelFetch(srt.previous_tx, int3(h, 1), 0);
      float expected = dot(srt.prev_depth_row, float4(P, 1.0f));
      if (dot(geom.xyz, N) > 0.95f && abs(geom.w - expected) < abs(expected) * 0.01f) {
        float3 old = texelFetch(srt.previous_tx, int3(h, 0), 0).rgb;
        value = mix(value, clamp(old, lo, hi), 0.8f);
      }
    }
  }
  if (srt.write_history) {
    imageStore(srt.filtered_img, int3(p, 1), float4(N, z));
  }
  if (!srt.last_pass || srt.write_history) {
    imageStore(srt.filtered_img, int3(p, 0), float4(value, variance));
  }
  if (srt.last_pass) {
    uint code = meta >> 24u;
    int bin = int(code & 3u) - 1;
    float3 filtered = full * saturate(value);
    if ((code & 4u) != 0u) {
      /* Apply only the soft-light delta. The hard Sun stays in the original radiance. */
      float3 direct = rgb9e5_decode(imageLoad(srt.lighting_img, int3(p, bin)).r);
      float3 raw = rgb9e5_decode(imageLoad(srt.lighting_img, int3(p, 3)).r);
      filtered = max(float3(0.0f), direct + filtered - full * raw);
    }
    imageStore(srt.lighting_img, int3(p, bin), uint4(rgb9e5_encode(filtered)));
  }
}

PipelineCompute shadow_filter(shadow_filter_comp,
                              LightEvalConstants{
                                  .light_closure_eval_count_reflect = 1,
                                  .light_closure_eval_count_transmit = 1,
                                  .light_closure_count_reflect = 1,
                                  .light_closure_count_transmit = 1,
                              },
                              ShadowRenderConstants{
                                  .shadow_random = false,
                                  .shadow_static_noise = false,
                              });

PipelineGraphic light_single(fullscreen_vert,
                             light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 1,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 1,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic light_double(fullscreen_vert,
                             light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 2,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 2,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic light_triple(fullscreen_vert,
                             light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 3,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 3,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic hwrt_light_single(fullscreen_vert,
                             hwrt_light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 1,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 1,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic hwrt_light_double(fullscreen_vert,
                             hwrt_light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 2,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 2,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic hwrt_light_triple(fullscreen_vert,
                             hwrt_light_eval_frag,
                             LightEvalConstants{
                                 .light_closure_eval_count_reflect = 3,
                                 .light_closure_eval_count_transmit = 1,
                                 .light_closure_count_reflect = 3,
                                 .light_closure_count_transmit = 1,
                             },
                             ShadowRenderConstants{
                                 .shadow_random = true,
                                 .shadow_static_noise = false,
                             });
PipelineGraphic sphere_eval(fullscreen_vert,
                            sphere_eval_frag,
                            LightEvalConstants{
                                .light_closure_eval_count_reflect = 1,
                                .light_closure_eval_count_transmit = 1,
                                .light_closure_count_reflect = 1,
                                .light_closure_count_transmit = 1,
                            },
                            ShadowRenderConstants{
                                .shadow_random = true,
                                /* Use static noise pattern to avoid non-deterministic captures. */
                                .shadow_static_noise = true,
                            });
PipelineGraphic planar_eval(fullscreen_vert,
                            planar_eval_frag,
                            PlanarProbeEval{
                                .legacy_sphere_probe_enable = true,
                            },
                            LightEvalConstants{
                                .light_closure_eval_count_reflect = 2,
                                .light_closure_eval_count_transmit = 2,
                                .light_closure_count_reflect = 2,
                                .light_closure_count_transmit = 2,
                            },
                            ShadowRenderConstants{
                                .shadow_random = true,
                                .shadow_static_noise = false,
                            });

}  // namespace eevee::deferred
