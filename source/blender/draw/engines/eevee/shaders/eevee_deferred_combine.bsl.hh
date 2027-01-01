/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_ddgi_lib.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hiz.bsl.hh"
#include "eevee_renderpass.bsl.hh"
#include "eevee_vbao.bsl.hh"
#include "gpu_shader_fullscreen.bsl.hh"
#include "gpu_shader_shared_exponent.bsl.hh"

namespace eevee::deferred {

/** A separate surface-only shader. No volume data or sampler is bound here. */
struct HardwareDiffuse {
  [[sampler(9)]] sampler2DArray gi_resolved_tx;
  [[push_constant]] const int gi_display;

  bool is_enabled() const
  {
    return false;
  }
  float intensity() const
  {
    return 0.0f;
  }
  eevee::ddgi::ProbeRadiance sample_radiance(float3 /*P*/, float3 /*N*/, float3 /*V*/,
                                             float3 /*R*/, bool /*diffuse*/, bool /*glossy*/) const
  {
    eevee::ddgi::ProbeRadiance empty = {float3(0.0f), float3(0.0f)};
    return empty;
  }
  float3 diffuse_receiver(int2 pixel, float3 /*previous*/) const
  {
    return texelFetch(gi_resolved_tx, int3(pixel, 0), 0).rgb;
  }
  float4 diagnostic(int2 pixel) const
  {
    float4 value = texelFetch(gi_resolved_tx, int3(pixel, 0), 0);
    float sample_count = texelFetch(gi_resolved_tx, int3(pixel, 1), 0).w;
    if (sample_count < 0.0f) {
      return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    if (gi_display == 2) {
      return float4(float3(value.a), 1.0f);
    }
    if (gi_display == 3) {
      return float4(float3(sample_count / 12.0f), 1.0f);
    }
    if (gi_display == 4) {
      if (sample_count == 0.5f) {
        return float4(1.0f, 0.5f, 0.0f, 1.0f);
      }
      return sample_count > 0.0f ? float4(0.0f, 1.0f, 0.0f, 1.0f) :
                                   float4(1.0f, 0.0f, 0.0f, 1.0f);
    }
    return float4(value.rgb, 1.0f);
  }
};

struct Combine {
  /* NOTE: Both light IDs have a valid specialized assignment of '-1' so only when default is
   * present will we instead dynamically look-up ID from the uniform buffer. */
  [[specialization_constant(false)]] bool render_pass_diffuse_light_enabled;
  [[specialization_constant(false)]] bool render_pass_specular_light_enabled;
  [[specialization_constant(false)]] bool render_pass_normal_enabled;
  [[specialization_constant(false)]] bool render_pass_position_enabled;
  [[specialization_constant(false)]] bool render_passes_denoising_depth_enabled;
  [[specialization_constant(false)]] bool render_passes_denoising_normal_enabled;
  [[specialization_constant(false)]] bool render_passes_denoising_roughness_enabled;
  [[specialization_constant(false)]] bool render_passes_denoising_diffuse_albedo_enabled;
  [[specialization_constant(false)]] bool render_passes_denoising_specular_albedo_enabled;
  [[specialization_constant(false)]] bool use_albedo_roughness_weighting;
  [[specialization_constant(false)]] bool rr_guides;
  [[specialization_constant(false)]] bool use_radiance_feedback;
  [[specialization_constant(true)]] bool use_split_radiance;
  [[specialization_constant(false)]] bool use_fast_gi;
  [[specialization_constant(false)]] bool use_raytracing;

  /* Sparse, per-render evidence of invalid lighting, independent of scene colors. */
  [[specialization_constant(false)]] bool track_invalid_light;
  [[storage(0, read_write)]] uint (&invalid_light_buf)[];

  /* Inputs. */
  [[sampler(2)]] usampler2DArray direct_radiance_txs;
  [[sampler(4)]] sampler2D indirect_radiance_1_tx;
  [[sampler(5)]] sampler2D indirect_radiance_2_tx;
  [[sampler(6)]] sampler2D indirect_radiance_3_tx;
  [[sampler(FAST_GI_VISIBILITY_TEX_SLOT)]] sampler2D fast_gi_visibility_tx;

  [[image(5, read_write, SFLOAT_16_16_16_16)]] image2D radiance_feedback_img;

  float3 load_radiance_direct(int2 texel, uchar i) const
  {
    uint data = texelFetch(direct_radiance_txs, int3(texel, i), 0).r;
    return rgb9e5_decode(data);
  }

  float3 load_radiance_indirect(int2 texel, uchar i) const
  {
    switch (i) {
      case 0:
        return texelFetch(indirect_radiance_1_tx, texel, 0).rgb;
      case 1:
        return texelFetch(indirect_radiance_2_tx, texel, 0).rgb;
      case 2:
        return texelFetch(indirect_radiance_3_tx, texel, 0).rgb;
      default:
        return float3(0);
    }
    return float3(0);
  }
};

struct CombineVertOut {
  [[smooth]] float2 screen_uv;
};

[[vertex]]
void combine_vert([[vertex_id]] const int vert_id,
                  [[position]] float4 &out_position,
                  [[out]] CombineVertOut &v_out)
{
  fullscreen_vertex(vert_id, out_position, v_out.screen_uv);
}

struct CombineFragOut {
  [[frag_color(0)]] float4 combined;
};

/**
 * Combine light passes to the combined color target and apply surface colors.
 * This also fills the different render passes.
 */
/* Early fragment test is needed to avoid processing fragments background fragments. */
template<typename VolumeT>
void combine_frag_impl(Combine &srt,
                  RenderPassOutput &render_passes,
                  const draw::View &views,
                  const Uniform &uni,
                  const HiZ &hiz,
                  const ::gbuffer::Reader &reader,
                  const eevee::vbao::VBAOResources &vbao,
                  const VolumeT &ddgi,
                  const float4 frag_co,
                  const CombineVertOut &v_out,
                  CombineFragOut &frag_out,
                  int display)
{
  int2 texel = int2(frag_co.xy);

  const gbuffer::Layers gbuf = reader.read_layers(texel);
  const uchar closure_count = gbuf.header.closure_len();
  const uint3 bin_indices = gbuf.header.bin_index_per_layer();

  float sum_weight = 0.0f;
  float3 diffuse_color =
      render_passes.load_color(texel, uni.uniform_buf.render_pass.diffuse_color_id).rgb;
  float3 diffuse_direct =
      render_passes.load_color(texel, uni.uniform_buf.render_pass.diffuse_light_id).rgb;
  float3 diffuse_indirect = float3(0.0f);
  float3 specular_color =
      render_passes.load_color(texel, uni.uniform_buf.render_pass.specular_color_id).rgb;
  float3 specular_direct =
      render_passes.load_color(texel, uni.uniform_buf.render_pass.specular_light_id).rgb;
  float3 specular_indirect = float3(0.0f);
  float3 reflected_indirect = float3(0.0f);
  bool invalid_indirect = false;
  float3 out_direct = diffuse_direct + specular_direct;
  float3 out_indirect = float3(0.0f);
  float3 ddgi_diffuse = float3(0.0f);
  float3 ddgi_glossy = float3(0.0f);
  float3 average_normal = float3(0.0f);

  const bool vbao_enabled = vbao.is_enabled();
  const bool ddgi_enabled = ddgi.is_enabled();
  const float ddgi_scale = ddgi.intensity();
  const float vbao_factor = vbao_enabled ? vbao.sample_resolved(texel) : 1.0f;
  const float fast_gi_unoccluded = srt.use_fast_gi ?
                                       texelFetch(srt.fast_gi_visibility_tx, texel, 0).r :
                                       1.0f;
  float3 P_world = float3(0.0f);
  float3 V_world = float3(0.0f, 0.0f, 1.0f);
  if (ddgi_enabled && ddgi_scale > 0.0f) {
    const ViewMatrices view = views.get(0);
    float depth = texelFetch(hiz.hiz_tx, texel, 0).r;
    P_world = view.point_screen_to_world(float3(v_out.screen_uv, depth));
    V_world = view.world_incident_vector(P_world);
  }
  /* Denoising render pass data. */
  float average_roughness = 0.0f;
  float rr_reflectance = 0.0f;
  float rr_roughness = 0.0f;
  float3 rr_normal = float3(0.0f);
  float3 diffuse_albedo = diffuse_color;
  float3 specular_albedo = specular_color;

  /* Unroll needed for gbuf.layer access. */
  for (int i = 0; i < 3 /* GBUFFER_LAYER_MAX */; i++) [[unroll]] {
    if (i < closure_count) {
      ClosureUndetermined cl = gbuf.layer[i];
      if (cl.type != CLOSURE_NONE_ID) {

        uchar layer_index = bin_indices[i];
        float3 closure_direct_light = srt.load_radiance_direct(texel, layer_index);
        float3 closure_indirect_light = float3(0.0f);

        if (srt.use_split_radiance) {
          closure_indirect_light = srt.load_radiance_indirect(texel, layer_index);
          /* A single NaN, including Inf times zero, must not poison all BSDFs, the
           * light passes, or the screen radiance used by subsequent samples. */
          if (any(isnan(closure_indirect_light)) || any(isinf(closure_indirect_light))) {
            invalid_indirect = true;
            closure_indirect_light = float3(0.0f);
          }
          if (cl.type == CLOSURE_BSDF_DIFFUSE_ID) {
            /* Replace before tint, VBAO, denoising passes, feedback and clamping. */
            closure_indirect_light = ddgi.diffuse_receiver(texel, closure_indirect_light);
          }
        }

        float closure_weight = reduce_add(cl.color);
        sum_weight += closure_weight;

        average_normal += cl.N * closure_weight;

        if (srt.render_passes_denoising_diffuse_albedo_enabled ||
            srt.render_passes_denoising_specular_albedo_enabled ||
            srt.render_passes_denoising_roughness_enabled)
        {
          /* These two values are equivalent between Cycles and EEVEE:
           * - Cycles: sqrtf(bsdf_get_specular_roughness_squared(sc))
           * - EEVEE: square(closure_apparent_roughness_get(cl)) */
          float closure_roughness = closure_apparent_roughness_get(cl);
          average_roughness += closure_roughness * closure_weight;
          /* Diffuse albedo must not make a smooth dielectric look rough to RR. */
          if (srt.rr_guides && cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID) {
            rr_reflectance += closure_weight;
            rr_roughness += to_closure_reflection(cl).roughness * closure_weight;
            rr_normal += cl.N * closure_weight;
          }
          if (srt.use_albedo_roughness_weighting) {
            float roughness_sq = square(closure_roughness);
            float diffuse_weight = smoothstep(0.0f, 0.15f, roughness_sq);
            diffuse_albedo += diffuse_weight * cl.color;
            specular_albedo += (1.0 - diffuse_weight) * cl.color;
          }
        }

        switch (cl.type) {
          case CLOSURE_BSDF_TRANSLUCENT_ID:
          case CLOSURE_BSSRDF_BURLEY_ID:
          case CLOSURE_BSDF_DIFFUSE_ID: {
            /* When Fast GI is off and VBAO is on, modulate world/probe indirect by VBAO
             * (never direct light). When Fast GI is on, VBAO was already applied once in
             * fast_gi::resolve to prevent AO^2 double darkening. */
            if (!srt.use_fast_gi && vbao_enabled) {
              closure_indirect_light *= vbao_factor;
            }
            if (ddgi_enabled && ddgi_scale > 0.0f) {
              float ddgi_blend = srt.use_raytracing ?
                                     (srt.use_fast_gi ? fast_gi_unoccluded : 0.0f) :
                                     1.0f;
              if (ddgi_blend > 0.0f) {
                float3 probe_radiance =
                    ddgi.sample_radiance(P_world, cl.N, V_world, cl.N, true, false).diffuse;
                float ddgi_vbao_mod = mix(1.0f, vbao_factor, vbao.ddgi_weight());
                float3 ddgi_tint = cl.color;
                if (cl.type == CLOSURE_BSDF_TRANSLUCENT_ID &&
                    reader.read_thickness(gbuf.header, texel).value() != 0.0f)
                {
                  ddgi_tint *= ddgi_tint;
                }
                ddgi_diffuse += (probe_radiance * ddgi_scale * ddgi_vbao_mod * ddgi_blend) *
                                ddgi_tint;
              }
            }
            diffuse_color += cl.color;
            diffuse_direct += closure_direct_light * cl.color;
            diffuse_indirect += closure_indirect_light * cl.color;
            if (srt.render_passes_denoising_diffuse_albedo_enabled &&
                !srt.use_albedo_roughness_weighting)
            {
              diffuse_albedo += cl.color;
            }
            break;
          }
          case CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID:
            reflected_indirect += closure_indirect_light * cl.color;
            if (ddgi_enabled && ddgi_scale > 0.0f) {
              ClosureReflection reflection = to_closure_reflection(cl);
              /* The probe atlas supports broad glossy lobes. Leave sharper paths to
               * screen tracing and reflection probes. */
              float blend = smoothstep(0.2f, 0.5f, reflection.roughness);
              if (srt.use_raytracing) {
                float fast_gi_mix = srt.use_fast_gi ?
                                        saturate(closure_apparent_roughness_get(cl) *
                                                     uni.raytrace_buf.roughness_mask_scale -
                                                 uni.raytrace_buf.roughness_mask_bias) :
                                        0.0f;
                blend *= fast_gi_mix * fast_gi_unoccluded;
              }
              if (blend > 0.0f) {
                LightProbeRay ray = bxdf_ggx_lightprobe_reflection(reflection, V_world);
                float3 probe_radiance = ddgi.sample_radiance(
                    P_world, cl.N, V_world, ray.dominant_direction, false, true).glossy;
                /* The evaluated closure color already contains the material's GGX reflectance. */
                ddgi_glossy += (probe_radiance * ddgi_scale * blend) * cl.color;
              }
            }
            [[fallthrough]];
          case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
          case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID:
            specular_color += cl.color;
            specular_direct += closure_direct_light * cl.color;
            specular_indirect += closure_indirect_light * cl.color;
            if (srt.render_passes_denoising_specular_albedo_enabled &&
                !srt.use_albedo_roughness_weighting)
            {
              specular_albedo += cl.color;
            }
            break;
          case CLOSURE_NONE_ID:
            assert(false);
            break;
        }

        if ((cl.type == CLOSURE_BSDF_TRANSLUCENT_ID ||
             cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID) &&
            (reader.read_thickness(gbuf.header, texel).value() != 0.0f))
        {
          /* We model two transmission event, so the surface color need to be applied twice. */
          cl.color *= cl.color;
        }

        out_direct += closure_direct_light * cl.color;
        out_indirect += closure_indirect_light * cl.color;
      }
    }
  }

  if (srt.use_radiance_feedback) {
    /* Output unmodified radiance WITHOUT DDGI to prevent Fast GI + DDGI feedback loop. */
    float3 out_radiance = imageLoad(srt.radiance_feedback_img, texel).rgb;
    out_radiance += out_direct + out_indirect;
    /* Prevent NaNs from propagating. */
    if (any(isnan(out_radiance)) || any(isinf(out_radiance))) {
      out_radiance = float3(0.0f);
    }
    imageStore(srt.radiance_feedback_img, texel, float4(out_radiance, 0.0f));
  }

  /* Add DDGI indirect contribution after radiance_feedback_img has been written. */
  out_indirect += ddgi_diffuse + ddgi_glossy;
  diffuse_indirect += ddgi_diffuse;
  specular_indirect += ddgi_glossy;

  /* Light clamping. */
  float clamp_direct = uni.uniform_buf.clamp.surface_direct;
  float clamp_indirect = uni.uniform_buf.clamp.surface_indirect;
  out_direct = colorspace::brightness_clamp_max(out_direct, clamp_direct);
  out_indirect = colorspace::brightness_clamp_max(out_indirect, clamp_indirect);
  /* Apply contribution scaling after clamping (compositing-equivalent). */
  out_direct *= uni.uniform_buf.clamp.direct_scale;
  out_indirect *= uni.uniform_buf.clamp.indirect_scale;

  /* TODO(@fclem): Shouldn't we clamp these relative the main clamp? */
  diffuse_direct = colorspace::brightness_clamp_max(diffuse_direct, clamp_direct);
  diffuse_indirect = colorspace::brightness_clamp_max(diffuse_indirect, clamp_indirect);
  specular_direct = colorspace::brightness_clamp_max(specular_direct, clamp_direct);
  specular_indirect = colorspace::brightness_clamp_max(specular_indirect, clamp_indirect);

  diffuse_direct *= uni.uniform_buf.clamp.direct_scale;
  diffuse_indirect *= uni.uniform_buf.clamp.indirect_scale;
  specular_direct *= uni.uniform_buf.clamp.direct_scale;
  specular_indirect *= uni.uniform_buf.clamp.indirect_scale;

  /* Keep the two diffuse contributions separate, including the DDGI term.
   * Specular, emission and background remain in the original Combined. */
  int oidn_id = uni.uniform_buf.render_pass.oidn_id;
  if (oidn_id >= 0) {
    float coverage = float(reduce_add(diffuse_color) > 0.0f);
    render_passes.store_color(texel, oidn_id, float4(diffuse_direct, coverage));
    render_passes.store_color(texel, oidn_id + 1, float4(diffuse_indirect, coverage));
  }

  /* Light passes. */
  if (srt.render_pass_diffuse_light_enabled) {
    float3 diffuse_light = diffuse_direct + diffuse_indirect;
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.diffuse_color_id, float4(diffuse_color, 1.0f));
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.diffuse_light_id, float4(diffuse_light, 1.0f));
  }
  if (srt.render_pass_specular_light_enabled) {
    float3 specular_light = specular_direct + specular_indirect;
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.specular_color_id, float4(specular_color, 1.0f));
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.specular_light_id, float4(specular_light, 1.0f));
  }
  if (srt.render_pass_normal_enabled || srt.render_passes_denoising_normal_enabled) {
    float normal_len = length(average_normal);
    /* Normalize or fallback to default normal. */
    average_normal = (normal_len < 1e-5f) ? gbuf.surface_N() : (average_normal / normal_len);
  }
  if (srt.render_pass_normal_enabled) {
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.normal_id, float4(average_normal, 1.0f));
  }
  if (srt.render_pass_position_enabled) {
    const ViewMatrices view = views.get(0);
    float depth = texelFetch(hiz.hiz_tx, texel, 0).r;
    float3 P = view.point_screen_to_world(float3(v_out.screen_uv, depth));
    render_passes.store_color(texel, uni.uniform_buf.render_pass.position_id, float4(P, 1.0f));
  }
  if (srt.render_passes_denoising_normal_enabled) {
    const ViewMatrices view = views.get(0);
    if (srt.rr_guides && dot(rr_normal, rr_normal) > 1.0e-8f) {
      average_normal = normalize(rr_normal);
    }
    average_normal = view.normal_world_to_view(average_normal);
    /* For compatibility with Cycles */
    average_normal.z *= -1.0f;
    render_passes.store_color(
        texel, uni.uniform_buf.render_pass.denoising_normal_id, float4(average_normal, 1.0f));
  }
  if (srt.render_passes_denoising_diffuse_albedo_enabled) {
    render_passes.store_color(texel,
                              uni.uniform_buf.render_pass.denoising_diffuse_albedo_id,
                              float4(diffuse_albedo, 1.0f));
  }
  if (srt.render_passes_denoising_specular_albedo_enabled) {
    render_passes.store_color(texel,
                              uni.uniform_buf.render_pass.denoising_specular_albedo_id,
                              float4(specular_albedo, 1.0f));
  }
  if (srt.render_passes_denoising_roughness_enabled) {
    if (sum_weight > 0.0f) {
      average_roughness /= sum_weight;
    }
    if (srt.rr_guides && rr_reflectance > 1.0e-5f) {
      average_roughness = rr_roughness / rr_reflectance;
    }
    render_passes.store_value(
        texel, uni.uniform_buf.render_pass.denoising_roughness_id, average_roughness);
  }

  /* Only the HWRT diagnostic variant can pass a nonzero display mode. Keep
   * the GGX reflection channel separate from transmission. A black control
   * lets captures subtract background and any later forward contributions. */
  if (display >= 5) {
    float3 value = float3(0.0f);
    if (display == 5) {
      value = diffuse_direct;
    }
    if (display == 6) {
      value = diffuse_indirect;
    }
    if (display == 7) {
      value = specular_direct;
    }
    if (display == 8) {
      value = colorspace::brightness_clamp_max(reflected_indirect, clamp_indirect) *
              uni.uniform_buf.clamp.indirect_scale;
    }
    frag_out.combined = float4(colorspace::safe_color(float4(value, 1.0f)).rgb, 1.0f);
    return;
  }
  /* Keep valid contributions. Magenta belongs to the material error shader only.
   * Sample one pixel per 8x8 block to bound contention during large failures. */
  bool bad_direct = any(isnan(out_direct)) || any(isinf(out_direct));
  bool bad_indirect = any(isnan(out_indirect)) || any(isinf(out_indirect));
  if (srt.track_invalid_light && (invalid_indirect || bad_direct || bad_indirect) &&
      ((texel.x | texel.y) & 7) == 0)
  {
    atomicAdd(srt.invalid_light_buf[invalid_indirect ? 0 : (bad_direct ? 1 : 2)], 1u);
  }
  float3 direct = bad_direct ? float3(0.0f) : out_direct;
  float3 indirect = bad_indirect ? float3(0.0f) : out_indirect;
  frag_out.combined = colorspace::safe_color(float4(direct + indirect, 0.0f));
}

template void combine_frag_impl<eevee::ddgi::DDGIResources>(
    Combine &,
    RenderPassOutput &,
    const draw::View &,
    const Uniform &,
    const HiZ &,
    const ::gbuffer::Reader &,
    const eevee::vbao::VBAOResources &,
    const eevee::ddgi::DDGIResources &,
    const float4,
    const CombineVertOut &,
    CombineFragOut &,
    int);
template void combine_frag_impl<eevee::ddgi::NoVolume>(
    Combine &,
    RenderPassOutput &,
    const draw::View &,
    const Uniform &,
    const HiZ &,
    const ::gbuffer::Reader &,
    const eevee::vbao::VBAOResources &,
    const eevee::ddgi::NoVolume &,
    const float4,
    const CombineVertOut &,
    CombineFragOut &,
    int);

template void combine_frag_impl<HardwareDiffuse>(
    Combine &,
    RenderPassOutput &,
    const draw::View &,
    const Uniform &,
    const HiZ &,
    const ::gbuffer::Reader &,
    const eevee::vbao::VBAOResources &,
    const HardwareDiffuse &,
    const float4,
    const CombineVertOut &,
    CombineFragOut &,
    int);

[[fragment, early_fragment_tests]]
void combine_frag([[resource_table]] Combine &srt,
                  [[resource_table]] RenderPassOutput &render_passes,
                  [[resource_table]] const draw::View &views,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const HiZ &hiz,
                  [[resource_table]] const ::gbuffer::Reader &reader,
                  [[resource_table]] const eevee::vbao::VBAOResources &vbao,
                  [[resource_table]] const eevee::ddgi::DDGIResources &ddgi,
                  [[frag_coord]] const float4 frag_co,
                  [[in]] const CombineVertOut &v_out,
                  [[out]] CombineFragOut &frag_out)
{
  combine_frag_impl(srt, render_passes, views, uni, hiz, reader, vbao, ddgi, frag_co, v_out, frag_out, 0);
}

[[fragment, early_fragment_tests]]
void combine_surface_frag([[resource_table]] Combine &srt,
                  [[resource_table]] RenderPassOutput &render_passes,
                  [[resource_table]] const draw::View &views,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const HiZ &hiz,
                  [[resource_table]] const ::gbuffer::Reader &reader,
                  [[resource_table]] const eevee::vbao::VBAOResources &vbao,
                  [[frag_coord]] const float4 frag_co,
                  [[in]] const CombineVertOut &v_out,
                  [[out]] CombineFragOut &frag_out)
{
  const eevee::ddgi::NoVolume ddgi = {false};
  combine_frag_impl(srt, render_passes, views, uni, hiz, reader, vbao, ddgi, frag_co, v_out, frag_out, 0);
}

[[fragment, early_fragment_tests]]
void combine_gi_frag([[resource_table]] Combine &srt,
                  [[resource_table]] RenderPassOutput &render_passes,
                  [[resource_table]] const draw::View &views,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const HiZ &hiz,
                  [[resource_table]] const ::gbuffer::Reader &reader,
                  [[resource_table]] const eevee::vbao::VBAOResources &vbao,
                  [[resource_table]] const HardwareDiffuse &ddgi,
                  [[frag_coord]] const float4 frag_co,
                  [[in]] const CombineVertOut &v_out,
                  [[out]] CombineFragOut &frag_out)
{
  combine_frag_impl(srt, render_passes, views, uni, hiz, reader, vbao, ddgi, frag_co, v_out, frag_out, ddgi.gi_display);
  if ((ddgi.gi_display > 0 && ddgi.gi_display < 5) || ddgi.gi_display >= 10) {
    frag_out.combined = ddgi.diagnostic(int2(frag_co.xy));
  }
}

}  // namespace eevee::deferred

PipelineGraphic eevee_deferred_combine(eevee::deferred::combine_vert,
                                       eevee::deferred::combine_frag);

PipelineGraphic eevee_hwrt_deferred_combine(eevee::deferred::combine_vert,
                                            eevee::deferred::combine_surface_frag);

PipelineGraphic eevee_hwrt_gi_combine(eevee::deferred::combine_vert,
                                       eevee::deferred::combine_gi_frag);
