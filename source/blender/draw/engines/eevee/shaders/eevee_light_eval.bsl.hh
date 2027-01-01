/* SPDX-FileCopyrightText: 2022-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_bxdf_types.bsl.hh"
#include "eevee_light_blocker_lib.bsl.hh"
#include "eevee_light_iter.bsl.hh"
#include "eevee_light_lib.bsl.hh"
#include "eevee_light_style_lib.bsl.hh"
#include "eevee_ltc_lib.bsl.hh"
#include "eevee_shadow.bsl.hh"
#include "eevee_shadow_tracing.bsl.hh"
#include "eevee_thickness_lib.bsl.hh"

namespace eevee {

struct LightEvalConstants {
  [[compilation_constant]] int light_closure_eval_count_reflect;
  [[compilation_constant]] int light_closure_eval_count_transmit;
  /* Same as above but clamped to a minimum of 1 to avoid zero sized arrays. */
  [[compilation_constant]] int light_closure_count_reflect;
  [[compilation_constant]] int light_closure_count_transmit;
  [[compilation_constant]] bool is_indirect_light = false;
};

struct LightEvalData {
  [[specialization_constant(false)]] bool full_diffuse_world;
  [[resource_table]] LightEvalConstants constants;

  [[resource_table]] ShadowRenderData shadow_data;
  [[resource_table]] UtilityTexture utility_tx;
  [[resource_table]] eevee::light::LightBlockerResources light_blocker_data;
  [[sampler(LIGHT_COOKIE_TEX_SLOT)]] sampler2DArray cookie_tx;
};

namespace light {

template<bool is_transmission> struct ClosureStack {};

template<> struct ClosureStack<false> {
  [[capacity(light_closure_count_reflect)]] ClosureLight cl[3];
};

template<> struct ClosureStack<true> {
  [[capacity(light_closure_count_transmit)]] ClosureLight cl[3];
};

void eval_single_closure(sampler2DArray util_tx,
                         LightData light,
                         LightVector lv,
                         LightShape shape,
                         ClosureLight &cl,
                         float3 style_tint,
                         float attenuation,
                         float shadow)
{
  attenuation *= power_get(light, cl.type);
  if (attenuation < 1e-30f) {
    return;
  }

  LTCData ltc_data = LTCData::unpack_from(cl);
  float ltc_result = ltc::evaluate(util_tx, light, shape, lv, ltc_data);

  float3 out_radiance = light.color * style_tint * ltc_result;
  float visibility = shadow * attenuation;
  cl.light_shadowed += visibility * out_radiance;
  cl.light_unshadowed += attenuation * out_radiance;
}

template<bool is_transmission> struct EvalCtx {
  ClosureStack<is_transmission> stack;

  float3 P;
  float3 Ng;
  float2 texel;
  Thickness thickness;
  uchar receiver_light_set;
  uint receiver_object_id;
  float terminator_normal_offset;
  float terminator_geometry_offset;
  int ray_count;
  int ray_step_count;
  bool has_soft_shadow;
  /* The deferred diffuse filter combines lights. Separate the hard Sun before filtering. */
  float3 hard_sun_full;
  float3 hard_sun_lit;
  /* Only written by the native hardware iterator. Never fed to the reservoir. */
  bool di_valid;
  float3 di_lit;
  ShadowReceiverSample receiver_sample;
  bool shadowed_only;

  void light_eval_single_impl(LightEvalData &srt,
                              LightData light,
                              const bool is_directional,
                              const float ray_visibility,
                              const bool sample_prepared)
  {
    if (!light_linking_affects_receiver(light.light_set_membership, receiver_light_set)) {
      return;
    }

    if (srt.full_diffuse_world && (light.flags & LIGHT_HWRT_WORLD) != 0) {
      light.power_factor[LIGHT_DIFFUSE] = 0.0f;
    }
    LightVector lv = LightVector::get(light, is_directional, P);

    /* TODO(fclem): Get rid of this special case. */
    bool is_translucent_with_thickness = is_transmission &&
                                         (stack.cl[0].type == LIGHT_TRANSLUCENT_WITH_THICKNESS);

    float attenuation = light_attenuation_surface(light, is_directional, lv);
    if (attenuation < LIGHT_ATTENUATION_THRESHOLD) {
      return;
    }

    float blocker_override_fac = srt.light_blocker_data.eval_blocker_and_override(
        light.blocker_and_override, P, receiver_object_id);
    if (blocker_override_fac <= 1e-6f) {
      return;
    }
    attenuation *= blocker_override_fac;

    float shadow = 1.0f;
    if (ray_visibility >= 0.0f) {
      shadow = ray_visibility;
      has_soft_shadow = has_soft_shadow || (light.flags & LIGHT_HWRT_SOFT) != 0;
    }
    else if (light.tilemap_index != LIGHT_NO_SHADOW) {
      /* The world sun can be allocated even when GPU extraction yields no energy. */
      float radius = is_directional ? light.sun.shadow_angle : light.spot.local.shadow_radius;
      if (radius > 0.0f && reduce_max(light.color) > 0.0f &&
          light.power_factor[LIGHT_DIFFUSE] > 0.0f)
      {
        has_soft_shadow = true;
      }
      /* The hardware iterator can fall back to a VSM per light. It does not
       * enter the native iterator and must prepare its own receiver. */
      if (!sample_prepared) {
        receiver_sample = shadow_receiver_sample(srt.shadow_data, texel);
      }
      shadow = shadow_eval_sample(srt.shadow_data,
                                  light,
                                  is_directional,
                                  is_transmission,
                                  is_translucent_with_thickness,
                                  receiver_sample,
                                  thickness,
                                  P,
                                  Ng,
                                  stack.cl[0].N,
                                  terminator_normal_offset,
                                  terminator_geometry_offset,
                                  1.0f,
                                  ray_count,
                                  ray_step_count);
    }

    /* Only native deferred reflection without a visibility/irradiance consumer.
     * Reject exact zero after evaluating visibility, never change a light threshold. */
    if (sample_prepared && shadowed_only && shadow == 0.0f) {
      return;
    }

    LightShape shape = LightShape::get(light, lv);
    if (srt.constants.is_indirect_light) [[static_branch]] {
      attenuation *= max(light.style_params1.w, 0.0f);
    }
    float3 style_tint = eevee::light::light_style_color(light, P, lv, srt.cookie_tx) *
                        light_falloff_compensation(light, lv.dist);

    const UtilityTexture &util = srt.utility_tx;
    const auto &util_tx = util.utility_tx;

    for (uint i = 0u; i < 3; i++) [[unroll]] {
      if constexpr (is_transmission) {
        if (srt.constants.light_closure_eval_count_transmit > i) [[static_branch]] {
          eval_single_closure(
              util_tx, light, lv, shape, stack.cl[i], style_tint, attenuation, shadow);
        }
      }
      else {
        if (srt.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
          float3 prev_full = stack.cl[i].light_unshadowed;
          float3 prev_lit = stack.cl[i].light_shadowed;
          eval_single_closure(
              util_tx, light, lv, shape, stack.cl[i], style_tint, attenuation, shadow);
          /* Preserve every hard HWRT light exactly across shadow-only filtering, including
           * hard local emitters mixed with soft lights at the same pixel. */
          bool hard = ray_visibility >= 0.0f ? (light.flags & LIGHT_HWRT_SOFT) == 0 :
                                              is_directional &&
                                                  (light.flags & LIGHT_HARD_SUN_IN_VOLUME) != 0;
          if (hard && stack.cl[i].type == LIGHT_DIFFUSE)
          {
            hard_sun_full += stack.cl[i].light_unshadowed - prev_full;
            hard_sun_lit += stack.cl[i].light_shadowed - prev_lit;
          }
        }
      }
    }
  }

  void light_eval_single(LightEvalData &srt,
                         LightData light,
                         const bool is_directional,
                         const float ray_visibility)
  {
    light_eval_single_impl(srt, light, is_directional, ray_visibility, false);
  }

  void eval_directional(LightEvalData &srt, uint /*l_idx*/, LightData light)
  {
    light_eval_single_impl(srt, light, true, -1.0f, true);
  }

  void eval_local(LightEvalData &srt, uint /*l_idx*/, LightData light)
  {
    light_eval_single_impl(srt, light, false, -1.0f, true);
  }
};

template struct EvalCtx<true>;
template struct EvalCtx<false>;

template void foreach_visible<EvalCtx<true>, LightEvalData>(
    const LightRenderData &, float2, float, uint, EvalCtx<true> &, LightEvalData &);
template void foreach_visible<EvalCtx<false>, LightEvalData>(
    const LightRenderData &, float2, float, uint, EvalCtx<false> &, LightEvalData &);

/* NOTE: Doesn't init the closure stack. */
EvalCtx<true> init_from_reflect_ctx(EvalCtx<false> ctx)
{
  EvalCtx<true> ctx_tr;
  ctx_tr.shadowed_only = false;
  ctx_tr.P = ctx.P;
  ctx_tr.Ng = ctx.Ng;
  ctx_tr.texel = ctx.texel;
  ctx_tr.thickness = ctx.thickness;
  ctx_tr.receiver_light_set = ctx.receiver_light_set;
  ctx_tr.receiver_object_id = ctx.receiver_object_id;
  ctx_tr.terminator_normal_offset = ctx.terminator_normal_offset;
  ctx_tr.terminator_geometry_offset = ctx.terminator_geometry_offset;
  ctx_tr.ray_count = ctx.ray_count;
  ctx_tr.ray_step_count = ctx.ray_step_count;
  return ctx_tr;
}

}  // namespace light

struct LightEvalIterator {
  [[resource_table]] LightEvalData inner;
  [[resource_table]] LightRenderData light_data;

  void eval_deferred_reflection(light::EvalCtx<false> &ctx, float vPz, bool shadowed_only)
  {
    ctx.shadowed_only = shadowed_only;
    ctx.hard_sun_full = float3(0.0f);
    ctx.hard_sun_lit = float3(0.0f);
    if (inner.constants.light_closure_eval_count_reflect > 0) [[static_branch]] {
      ctx.receiver_sample = shadow_receiver_sample(inner.shadow_data, ctx.texel);
      light::foreach_visible(light_data, ctx.texel, vPz, 0u, ctx, inner);
    }
  }

  void eval_reflection(light::EvalCtx<false> &ctx, float vPz)
  {
    eval_deferred_reflection(ctx, vPz, false);
  }

  void eval_transmission(light::EvalCtx<true> &ctx, float vPz)
  {
    if (inner.constants.light_closure_eval_count_transmit > 0) [[static_branch]] {
      ctx.shadowed_only = false;
      ctx.receiver_sample = shadow_receiver_sample(inner.shadow_data, ctx.texel);
      light::foreach_visible(light_data, ctx.texel, vPz, 0u, ctx, inner);
    }
  }
};

}  // namespace eevee
