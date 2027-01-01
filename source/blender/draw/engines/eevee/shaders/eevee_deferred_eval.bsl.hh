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
#include "eevee_hwrt_shadow_lib.bsl.hh"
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
/* Spatial RIS uses a strictly positive proposal on the entire local HWRT
 * subset of one tile and z-bin. Linking and occlusion are applied at the
 * destination. Never reject a source based on which light it happened to draw. */
bool di_local(LightData lamp)
{
  return light::di_eligible(lamp);
}

float di_target(LightData lamp, float3 P)
{
  LightVector lv = LightVector::get(lamp, false, P);
  float power = reduce_max(lamp.color) * lamp.point_power;
  float t = power * light_attenuation_surface(lamp, false, lv) / max(0.01f, square(lv.dist));
  return t > 1.0e-6f ? min(t, 1.0e12f) : 1.0e-6f;
}

float di_random(uint &state)
{
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8u) * (1.0f / 16777216.0f);
}

struct DIInitial {
  [[storage(5, read)]] const uint (&di_keys)[];
  [[sampler(11)]] usampler2D di_prev_tx;
  [[image(1, write, UINT_32_32_32_32)]] uimage2D di_next_img;
  [[push_constant]] const float4x4 prev_vp;
  [[push_constant]] const float4 prev_depth;
  [[push_constant]] const bool di_auto;
  [[push_constant]] const int history_mode;
  [[push_constant]] const int di_stride;
  [[image(0, write, UINT_32_32_32_32)]] uimage2D di_init_img;
  [[push_constant]] const float di_seed;
};

[[compute, local_size(8, 8)]]
void di_initial_comp([[resource_table]] DIInitial &out_data,
                     [[resource_table]] const gbuffer::Reader &reader,
                     [[resource_table]] const LightRenderData &lights,
                     [[resource_table]] const draw::View &views,
                     [[resource_table]] const HiZ &hiz,
                     [[global_invocation_id]] const uint3 gid)
{
  int2 p = int2(gid.xy);
  int2 size = imageSize(out_data.di_init_img);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  float d = texelFetch(hiz.hiz_tx, p, 0).r - 2.4e-7f;
  const ViewMatrices view = views.get(0);
  float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, p, (float2(p) + 0.5f) / float2(size), d);
  float z = dot(view.forward(), P) - dot(view.forward(), view.position());
  const LightCullingData &c = lights.light_cull_buf;
  int bin = clamp(light::culling_z_to_zbin(c.zbin_scale, c.zbin_bias, z), 0, CULLING_ZBIN_COUNT - 1);
  /* Decide before drawing a light. All receivers with the same tile and
   * z range use the same policy. Zero W selects exact evaluation downstream. */
  bool bypass = reader.read_header(p).closure_len() == 0u;
  /* Reuse the first tile word for both the small-list decision and RIS.
   * Up to 32 local lights need only one word load. */
  uint packed_range = lights.light_zbin_buf[bin];
  uint lo = packed_range & 65535u;
  uint hi = packed_range >> 16u;
  uint2 tile = uint2(float2(p) / c.tile_size);
  uint start = (tile.x + tile.y * c.tile_x_len) * c.tile_word_len;
  uint first = lo >> 5u;
  uint end_word = min((hi >> 5u) + 1u, c.tile_word_len);
  uint initial_bits = 0u;
  if (!bypass && lo <= hi && first < end_word) {
    initial_bits = lights.light_tile_buf[start + first] & light::zbin_mask(first, lo, hi);
  }
  if (out_data.di_auto && !bypass) {
    int population = int(bitCount(initial_bits));
    for (uint k = first + 1u; k < end_word && population <= 4; k++) {
      population += int(bitCount(lights.light_tile_buf[start + k] & light::zbin_mask(k, lo, hi)));
    }
    bypass = population <= 4;
  }
  if (bypass) {
    imageStore(out_data.di_init_img, p, uint4(0u, 0u, lights.light_zbin_buf[bin], 0u));
    if (out_data.history_mode > 0) {
      imageStore(out_data.di_next_img, p, uint4(0u));
    }
    return;
  }
  uint state = gid.x * 2654435761u ^ gid.y * 2246822519u ^ floatBitsToUint(out_data.di_seed);
  float sum = 0.0f;
  float chosen = 0.0f;
  uint id = 0u;
  uint exact_mask = 0u;
  uint mask = 0u;
  uint stride = uint(out_data.di_stride);
  uint offset = stride - c.local_lights_len;
  for (uint k = first; k < end_word && lo <= hi; k++) {
    uint bits = initial_bits;
    if (k != first) {
      bits = lights.light_tile_buf[start + k] & light::zbin_mask(k, lo, hi);
    }
    if (c.di_exact_offset != 0u) {
      bits &= ~lights.light_tile_buf[c.di_exact_offset + start + k];
    }
    while (bits != 0u) {
      uint light_index = k * 32u + uint(findLSB(bits));
      bits &= bits - 1u;
      if (light_index >= c.visible_count || light_index >= c.local_lights_len) {
        continue;
      }
      LightData lamp = lights.light_buf[light_index];
      if (!di_local(lamp)) {
        if (k == 0u) {
          exact_mask |= 1u << (light_index & 31u);
        }
        continue;
      }
      {
        if (out_data.history_mode > 0) {
          uint src = out_data.di_keys[stride + uint(light_index)] - offset;
          if (src < 32u) {
            mask |= 1u << src;
          }
        }
        float t = di_target(lamp, P);
        sum += t;
        if (di_random(state) * sum < t) {
          chosen = t;
          id = uint(light_index);
        }
      }
    }
  }
  float W = chosen > 0.0f ? sum / chosen : 0.0f;
  /* Preserve a fresh draw, never a previously merged or spatial sample.
   * A source-space mask verifies equal support independent of the winner. */
  if (out_data.history_mode > 0) {
    uint4 fresh = uint4(0u);
    if (W > 0.0f && mask != 0u && reader.read_header(p).closure_len() > 0u) {
      gbuffer::Layers primary = reader.read_layers(p);
      float3 N = primary.surface_N();
      uint src = out_data.di_keys[stride + id] - offset;
      uint normal = packSnorm4x8(float4(N, 0.0f)) & 0xffffffu;
      fresh = uint4(normal | (src << 24u), floatBitsToUint(W), mask, floatBitsToUint(abs(z)));
      if (out_data.history_mode == 2) {
        float4 clip = out_data.prev_vp * float4(P, 1.0f);
        float2 uv = (clip.xy / max(clip.w, 1.0e-8f)) * 0.5f + 0.5f;
        if (clip.w > 0.0f && all(greaterThanEqual(uv, float2(0.0f))) &&
            all(lessThan(uv, float2(1.0f)))) {
          int2 q = min(int2(uv * float2(size)), size - 1);
          uint4 old = texelFetch(out_data.di_prev_tx, q, 0);
          float depth = dot(out_data.prev_depth, float4(P, 1.0f));
          uint old_src = old.x >> 24u;
          if (old.z == mask && old_src < c.local_lights_len &&
              dot(unpackSnorm4x8(old.x).xyz, N) > 0.96f &&
              abs(depth - uintBitsToFloat(old.w)) < max(0.001f, abs(depth) * 0.005f)) {
            uint other = out_data.di_keys[2u * stride + offset + old_src];
            if (other < c.visible_count) {
              float t = di_target(lights.light_buf[other], P);
              float w = t * uintBitsToFloat(old.y);
              sum += w;
              if (di_random(state) * sum < w) {
                id = other;
                chosen = t;
              }
              W = 0.5f * sum / chosen;
              id |= 0x80000000u;
            }
          }
        }
      }
    }
    imageStore(out_data.di_next_img, p, fresh);
  }
  W = W > 0.0f && W < 1.0e24f ? W : 0.0f;
  imageStore(out_data.di_init_img, p,
             uint4(id, floatBitsToUint(W), exact_mask, floatBitsToUint(z)));
}

struct DISpatial {
  [[resource_table]] eevee::light::LightBlockerResources di_blockers;
  [[sampler(LIGHT_COOKIE_TEX_SLOT)]] sampler2DArray di_cookie_tx;
  [[resource_table]] hwrt::ShadowQuery query;
  [[resource_table]] UtilityTexture utility;
  [[push_constant]] const int di_rays;
  [[push_constant]] const float3 di_shift;
  [[sampler(10)]] usampler2D di_init_tx;
  [[image(0, write, UINT_32_32_32_32)]] uimage2D di_spatial_img;
  [[push_constant]] const int neighbors;
  [[push_constant]] const float di_seed;
};

[[compute, local_size(8, 8)]]
void di_spatial_comp([[resource_table]] DISpatial &srt,
                     [[resource_table]] const draw::Infos &infos,
                     [[resource_table]] const LightRenderData &lights,
                     [[resource_table]] const draw::View &views,
                     [[resource_table]] const HiZ &hiz,
                     [[resource_table]] const gbuffer::Reader &reader,
                     [[global_invocation_id]] const uint3 gid)
{
  int2 p = int2(gid.xy);
  int2 size = imageSize(srt.di_spatial_img);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  uint4 base = texelFetch(srt.di_init_tx, p, 0);
  if (base.y == 0u) {
    imageStore(srt.di_spatial_img, p, uint4(0u));
    return;
  }
  const ViewMatrices view = views.get(0);
  float d = texelFetch(hiz.hiz_tx, p, 0).r - 2.4e-7f;
  float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, p, (float2(p) + 0.5f) / float2(size), d);
  float z = uintBitsToFloat(base.w);
  const LightCullingData &c = lights.light_cull_buf;
  int bin = clamp(light::culling_z_to_zbin(c.zbin_scale, c.zbin_bias, z), 0, CULLING_ZBIN_COUNT - 1);
  uint range_bits = lights.light_zbin_buf[bin];
  if (reader.read_header(p).closure_len() == 0u) {
    imageStore(srt.di_spatial_img, p, uint4(0u));
    return;
  }
  gbuffer::Layers primary = reader.read_layers(p);
  float3 N = primary.surface_N();
  uint state = gid.x * 2246822519u ^ gid.y * 3266489917u ^ floatBitsToUint(srt.di_seed) ^ 719u;
  uint id = base.x & 0x7fffffffu;
  if (id >= min(c.visible_count, c.local_lights_len)) {
    imageStore(srt.di_spatial_img, p, uint4(0u));
    return;
  }
  float chosen = di_target(lights.light_buf[id], P);
  float sum = chosen * uintBitsToFloat(base.y);
  float count = 1.0f;
  int tile = int(lights.light_cull_buf.tile_size);
  int rotation = int(di_random(state) * 4.0f);
  for (int i = 0; i < srt.neighbors; i++) {
    int k = (i + rotation) & 3;
    int2 q = p + (k == 0 ? int2(1, 0) : k == 1 ? int2(0, 1) :
                  k == 2 ? int2(-1, 0) : int2(0, -1));
    if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, size)) ||
        any(notEqual(q / tile, p / tile))) {
      continue;
    }
    uint4 r = texelFetch(srt.di_init_tx, q, 0);
    if (reader.read_header(q).closure_len() == 0u) {
      continue;
    }
    gbuffer::Layers other = reader.read_layers(q);
    if (r.y == 0u) {
      continue;
    }
    int other_bin = clamp(light::culling_z_to_zbin(c.zbin_scale, c.zbin_bias, uintBitsToFloat(r.w)),
                          0, CULLING_ZBIN_COUNT - 1);
    if (lights.light_zbin_buf[other_bin] != range_bits || r.z != base.z ||
        abs(uintBitsToFloat(r.w) - z) > 0.01f * abs(z) ||
        dot(N, other.surface_N()) < 0.96f) {
      continue;
    }
    r.x &= 0x7fffffffu;
    if (r.x >= min(c.visible_count, c.local_lights_len)) {
      continue;
    }
    float t = di_target(lights.light_buf[r.x], P);
    float w = t * uintBitsToFloat(r.y);
    sum += w;
    count += 1.0f;
    if (di_random(state) * sum < w) {
      id = r.x;
      chosen = t;
    }
  }
  float result = sum / (count * chosen);
  float weight = result > 0.0f && result < 1.0e24f ? result : 0.0f;
  if (c.di_exact_offset == 0u) {
    imageStore(srt.di_spatial_img, p, uint4(id, floatBitsToUint(weight), range_bits, base.z));
    return;
  }
  uint4 sample_out = uint4(0u);
  if (weight > 0.0f) {
    /* Trace only the selected lamp, in compute. Keep stochastic ray traversal
     * outside the divergent fragment light loop. The hit is not cached. */
    LightData lamp = lights.light_buf[id];
    LightVector lv = LightVector::get(lamp, false, P);
    float3 Ng = primary.header.geometry_normal(primary.surface_N());
    float visibility = 1.0f;
    if (!di_local(lamp)) {
      weight = 0.0f;
    }
    else if (lv.dist > 1.0e-6f &&
             light_attenuation_surface(lamp, false, lv) >= LIGHT_ATTENUATION_THRESHOLD) {
      float3 noise = srt.utility.fetch(float2(p), UTIL_BLUE_NOISE_LAYER).xyz;
      float3 xi = fract(noise + srt.di_shift + float((uint(lamp.flags) >> 16u) & 255u) *
                        float3(0.75487767f, 0.56984029f, 0.41f));
      if ((lamp.flags & LIGHT_HWRT_SOFT) == 0) {
        visibility = srt.query.ray_visibility(P, Ng, lv.L, lv.dist, false, xi.z, uint(lamp.flags) >> 24u);
      }
      else {
        float sum_v = 0.0f;
        for (int i = 0; i < srt.di_rays; i++) {
          float2 u = fract(random::hammersley_2d(i, srt.di_rays) + xi.xy);
          float v = srt.query.emitter(lamp, false, P, Ng, lv, u,
                                      fract(xi.z + float(i) * 0.618034f), false).x;
          if (v < 0.0f) {
            weight = 0.0f;
            break;
          }
          sum_v += v;
        }
        visibility = sum_v / float(srt.di_rays);
      }
    }
    if (!(visibility >= 0.0f && visibility <= 1.0f)) {
      weight = 0.0f;
    }
    /* Complete the selected emitter here. The fragment iterator now has a
     * uniform list per tile and depth interval. A zero contribution (unlinked,
     * blocked, cutoff or occluded) is a valid estimate, unlike an empty sample.
     * The Shadow pass and transmission still run the full exact evaluator. */
    if (weight > 0.0f) {
      sample_out.w = range_bits + 1u;
      uint object_id = 0u;
      uchar light_set = 0;
      if (primary.header.use_object_id()) {
        object_id = reader.read_object_id(p);
        light_set = receiver_light_set_get(infos.get(object_id));
      }
      float att = light_attenuation_surface(lamp, false, lv);
      if (visibility > 0.0f && att >= LIGHT_ATTENUATION_THRESHOLD &&
          light::light_linking_affects_receiver(lamp.light_set_membership, light_set))
      {
        float scale = srt.di_blockers.eval_blocker_and_override(lamp.blocker_and_override, P, object_id);
        if (scale > 1.0e-6f) {
          LightShape shape = LightShape::get(lamp, lv);
          float3 style = light::light_style_color(lamp, P, lv, srt.di_cookie_tx) *
                         light_falloff_compensation(lamp, lv.dist);
          float3 V = view.world_incident_vector(P);
          lamp.color *= weight;
          for (uint i = 0u; i < 3u; i++) [[unroll]] {
            if (i < primary.header.closure_len()) {
              ClosureLight cl = closure_light_new(srt.utility, primary.layer[i], V);
              light::eval_single_closure(srt.utility.utility_tx, lamp, lv, shape, cl, style,
                                         att * scale, visibility);
              sample_out[i] = rgb9e5_encode(cl.light_shadowed);
            }
          }
        }
      }
    }
  }
  imageStore(srt.di_spatial_img, p, sample_out);
}

PipelineCompute di_initial(di_initial_comp,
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
PipelineCompute di_spatial(di_spatial_comp,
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

/** Native closures, attenuation, linking, cookies and passes. A negative visibility
 * asks the common evaluator to resolve the existing shadow maps. */
struct RayLightIterator {
  [[resource_table]] LightEvalData inner;
  [[resource_table]] LightRenderData light_data;
  [[resource_table]] hwrt::ShadowQuery query;

  [[sampler(10)]] usampler2D di_result_tx;
  [[sampler(11)]] sampler2DArray u_shadow_tx;
  [[push_constant]] const float hwrt_di_seed;
  [[push_constant]] const int hwrt_shadow_samples;
  [[push_constant]] const bool u_transmit;
  [[specialization_constant(0)]] int hwrt_native_di;
  float visibility_at(LightData lamp, bool sun, float3 P, float3 Ng, float2 texel, bool primary) const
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
    int slot = int((uint(lamp.flags) >> 8u) & 7u) - 1;
    if (primary && slot >= 0) {
      int3 size = textureSize(u_shadow_tx, 0);
      if (slot < size.z && size.x > 1) {
        float4 sample_data = texelFetch(u_shadow_tx, int3(int2(texel), slot), 0);
        if (sample_data.w > 0.0f) {
          return sample_data.x;
        }
      }
    }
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
      return query.ray_visibility(P, Ng, lv.L, lv.dist, sun, scramble.z, uint(lamp.flags) >> 24u);
    }
    float sum = 0.0f;
    int count = clamp(hwrt_shadow_samples, 1, 64);
    for (int j = 0; j < count; j++) {
      float2 u = fract(random::hammersley_2d(j, count) + scramble.xy);
      float sample_value = query.emitter(lamp, sun, P, Ng, lv, u,
                                         fract(scramble.z + float(j) * 0.618034f), false).x;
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
      /* Streaming RIS over the discrete list. Each eligible lamp appears once.
       * A fresh random threshold per item selects one with probability t / sum(t).
       * The existing LTC integral already accounts for the emitter area. */
      float total = 0.0f;
      float selected_weight = 0.0f;
      uint selected = 0u;
      uint state = 0u;
      uint4 spatial = uint4(0u);
      if (hwrt_native_di == 4) {
        spatial = texelFetch(di_result_tx, int2(ctx.texel), 0);
        const LightCullingData &c = light_data.light_cull_buf;
        int bin = clamp(light::culling_z_to_zbin(c.zbin_scale, c.zbin_bias, vPz),
                        0, CULLING_ZBIN_COUNT - 1);
        if (light_data.light_zbin_buf[bin] != spatial.z || spatial.x >= c.visible_count ||
            spatial.x >= c.local_lights_len) {
          spatial.y = 0u;
        }
        if (spatial.y != 0u && c.local_lights_len <= 32u) {
          it.restrict_first_word(spatial.w | (1u << (spatial.x & 31u)));
        }
      }
      if (hwrt_native_di == 5) {
        uint4 contribution = texelFetch(di_result_tx, int2(ctx.texel), 0);
        const LightCullingData &c = light_data.light_cull_buf;
        int bin = clamp(light::culling_z_to_zbin(c.zbin_scale, c.zbin_bias, vPz),
                        0, CULLING_ZBIN_COUNT - 1);
        if (contribution.w != 0u && c.di_exact_offset != 0u &&
            contribution.w - 1u == light_data.light_zbin_buf[bin])
        {
          it.restrict_exact(c.di_exact_offset);
          ctx.di_valid = true;
          for (uint i = 0u; i < 3u; i++) [[unroll]] {
            if (inner.constants.light_closure_eval_count_reflect > i) [[static_branch]] {
              float3 radiance = rgb9e5_decode(contribution[i]);
              ctx.stack.cl[i].light_shadowed += radiance;
              if (ctx.stack.cl[i].type == LIGHT_DIFFUSE) {
                ctx.di_lit += radiance;
              }
            }
          }
        }
      }
      /* Empty or mismatched reservoirs take the full-light fallback. */
      bool resample = hwrt_native_di > 0 && hwrt_native_di < 4;
      if (resample) {
        /* Do not couple the reservoir draw to area-shadow jitter. */
        float seed = hwrt_di_seed;
        state = uint(ctx.texel.x) * 2654435761u ^ uint(ctx.texel.y) * 2246822519u ^
                floatBitsToUint(seed);
      }
      /* Use the same evaluator and ray query for retained lights and the winner. */
      for (uint step = 0u; step <= light_data.light_cull_buf.items_count; step++) {
        bool finish = !it.next(light_data);
        if (finish && selected_weight <= 0.0f) {
          break;
        }
        LightData emitter = light_data.light_buf[finish ? selected : uint(it.index_get())];
        const bool sun = !finish && it.is_directional();
        if (finish) {
          emitter.color *= total / selected_weight;
        }
        float visibility = -1.0f;
        if ((emitter.flags & LIGHT_HWRT_SHADOW) != 0 &&
            light::light_linking_affects_receiver(emitter.light_set_membership, ctx.receiver_light_set))
        {
          if (!finish && spatial.y != 0u && !sun && di_local(emitter)) {
            if (uint(it.index_get()) != spatial.x) {
              continue;
            }
            emitter.color *= uintBitsToFloat(spatial.y);
          }
          if (!finish && resample && !sun && all(greaterThanEqual(emitter.color, float3(0.0f)))) {
            LightVector lv = LightVector::get(emitter, false, ctx.P);
            float attenuation = light_attenuation_surface(emitter, false, lv);
            if (attenuation < LIGHT_ATTENUATION_THRESHOLD) {
              continue;
            }
            /* Shared proposal for all reflective closures. Do not drop lights on the
             * basis of diffuse albedo, or glossy-only lobes would lose support. */
            /* point_power includes flux independently of the LTC shape integral.
             * Keep signed or numerically unsafe emitters in the exact path. */
            float power = reduce_max(emitter.color) * emitter.point_power;
            float t = hwrt_native_di == 1 ? 1.0f : hwrt_native_di == 2 ? power :
                      power * attenuation / max(0.01f, square(lv.dist));
            if (!(power >= 0.0f && t >= 0.0f && t <= 1.0e20f)) {
              visibility = visibility_at(emitter, false, ctx.P, ctx.Ng, ctx.texel, true);
              ctx.light_eval_single(inner, emitter, false, visibility);
              continue;
            }
            t = max(t, 1.0e-8f);
            total += t;
            float xi = di_random(state);
            if (xi * total < t) {
              selected = it.index_get();
              selected_weight = t;
            }
            continue;
          }
          visibility = visibility_at(emitter, sun, ctx.P, ctx.Ng, ctx.texel, true);
        }
        ctx.light_eval_single(inner, emitter, sun, visibility);
        if (finish) {
          break;
        }
      }
    }
  }

  void eval_deferred_reflection(light::EvalCtx<false> &ctx, float vPz, bool /*shadowed_only*/)
  {
    /* Hardware visibility and reservoir metadata always use the complete evaluator. */
    ctx.shadowed_only = false;
    eval_reflection(ctx, vPz);
  }

  void eval_transmission(light::EvalCtx<true> &ctx, float vPz)
  {
    if (inner.constants.light_closure_eval_count_transmit > 0) [[static_branch]] {
      if (!u_transmit) {
        light::foreach_visible(light_data, ctx.texel, vPz, 0u, ctx, inner);
        return;
      }
      light::VisibleLightIterator it;
      it.init(light_data, ctx.texel, vPz, uint(ctx.receiver_light_set));
      while (it.next(light_data)) {
        LightData lamp = light_data.light_buf[it.index_get()];
        bool sun = it.is_directional();
        float visibility = -1.0f;
        if ((lamp.flags & LIGHT_HWRT_SHADOW) != 0 &&
            light::light_linking_affects_receiver(lamp.light_set_membership, ctx.receiver_light_set)) {
          LightVector lv = LightVector::get(lamp, sun, ctx.P);
          float3 P = ctx.P;
          if (dot(ctx.Ng, lv.L) < 0.0f) {
            float step_length = max(0.0f, ctx.thickness.value());
            if (!sun) {
              step_length = min(step_length, max(0.0f, lv.dist - 0.0001f));
            }
            P += lv.L * step_length;
          }
          visibility = visibility_at(lamp, sun, P, ctx.Ng, ctx.texel, false);
        }
        ctx.light_eval_single(inner, lamp, sun, visibility);
      }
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

  const float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, texel, v_out.screen_uv, depth);
  const float3 Ng = gbuf.header.geometry_normal(gbuf.surface_N());
  const float3 V = view.world_incident_vector(P);
  const float vPz = dot(view.forward(), P) - dot(view.forward(), view.position());

  light::EvalCtx<false> ctx;
  ctx.has_soft_shadow = false;
  ctx.di_valid = false;
  ctx.di_lit = float3(0.0f);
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
  const bool shadowed_only = !srt.use_transmission && srt.render_pass_shadow_id == -1 &&
                             imageSize(srt.direct_radiance_imgs).z <= 3;
  lights.eval_deferred_reflection(ctx, vPz, shadowed_only);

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
  /* Five layers identify the disjoint local DI layout. An excluded/occluded
   * winner is a real zero sample. An invalid reservoir leaves metadata clear. */
  if (imageSize(srt.direct_radiance_imgs).z == 5 && !srt.use_transmission && ctx.di_valid) {
    uint3 bins = gbuf.header.bin_index_per_layer();
    uint count = 0u;
    uint owner = 0u;
    for (uint i = 0u; i < 3u; i++) [[unroll]] {
      if (i < closure_count && gbuf.layer[i].type == CLOSURE_BSDF_DIFFUSE_ID) {
        count++;
        owner = bins[i];
      }
    }
    if (count == 1u) {
      imageStore(srt.direct_radiance_imgs, int3(texel, 3), uint4(rgb9e5_encode(ctx.di_lit)));
      imageStore(srt.direct_radiance_imgs, int3(texel, 4), uint4(owner + 1u));
    }
  }
  if (imageSize(srt.direct_radiance_imgs).z == 6 && !srt.use_transmission && ctx.has_soft_shadow) {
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
  /* A stencil test masks stores, but other lanes of the fragment quad can
   * still execute. Never send a padding pixel or another closure variant's
   * receiver through rayQuery. Mirror deferred_tile_classify's exact count. */
  const int2 pixel = int2(frag_co.xy);
  if (!in_texture_range(pixel, reader.gbuf_header_tx) ||
      int(reader.read_header(pixel).closure_len()) !=
          lights.inner.constants.light_closure_eval_count_reflect)
  {
    return;
  }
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

  float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, texel, v_out.screen_uv, depth);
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

  float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, texel, v_out.screen_uv, depth);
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
