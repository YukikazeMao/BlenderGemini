/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_command_shared.hh"
#include "draw_view.bsl.hh"
#include "eevee_defines.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_rt_shading_lib.bsl.hh"
#include "eevee_subsurface_shared.hh"
#include "gpu_shader_codegen_lib.glsl"
#include "gpu_shader_math_angle.bsl.hh"
#include "gpu_shader_math_matrix_construct.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"
#include "gpu_shader_shared_exponent.bsl.hh"

namespace eevee::subsurface {

/* -------------------------------------------------------------------- */
/** \name Setup
 *
 * Select tiles that have visible SSS effect and prepare the intermediate buffers for faster
 * processing.
 * \{ */

struct Setup {
  [[specialization_constant(false)]] const bool use_split_radiance;

  [[shared]] uint &has_visible_sss;

  [[sampler(2)]] sampler2DDepth depth_tx;

  [[image(0, read, DEFERRED_RADIANCE_FORMAT)]] const uimage2DArray direct_light_img;
  [[image(1, read, RAYTRACE_RADIANCE_FORMAT)]] const image2D indirect_light_img;
  [[image(2, write, SUBSURFACE_OBJECT_ID_FORMAT)]] uimage2D object_id_img;
  [[image(3, write, SUBSURFACE_RADIANCE_FORMAT)]] image2DArray radiance_img;

  [[storage(0, write)]] uint (&convolve_tile_buf)[];
  [[storage(1, read_write)]] DispatchCommand &convolve_dispatch_buf;
};

[[compute, local_size(SUBSURFACE_GROUP_SIZE, SUBSURFACE_GROUP_SIZE)]]
void setup_main([[resource_table]] Setup &srt,
                [[resource_table]] const draw::View &views,
                [[resource_table]] const gbuffer::Reader &reader,
                [[work_group_id]] const uint3 group_id,
                [[global_invocation_id]] const uint3 global_thread_id,
                [[local_invocation_index]] const uint local_thread_index)
{
  int2 texel = int2(global_thread_id.xy);

  if (local_thread_index == 0u) {
    srt.has_visible_sss = 0u;
  }

  barrier();

  const ViewMatrices view = views.get(0);
  const gbuffer::Layers gbuf = reader.read_layers(texel);

  ClosureUndetermined cl = gbuf.layer[0];

  if (cl.type == CLOSURE_BSSRDF_BURLEY_ID) {
    float3 direct = rgb9e5_decode(imageLoadFast(srt.direct_light_img, int3(texel, 0)).r);
    float3 indirect = imageLoadFast(srt.indirect_light_img, texel).rgb;

    ClosureSubsurface closure = to_closure_subsurface(cl);
    float max_radius = reduce_max(closure.sss_radius);

    uint object_id = reader.read_object_id(texel);

    if (srt.use_split_radiance) {
      imageStoreFast(srt.radiance_img, int3(texel, 0), float4(direct, 0.0f));
      imageStoreFast(srt.radiance_img, int3(texel, 1), float4(indirect, 0.0f));
    }
    else {
      imageStoreFast(srt.radiance_img, int3(texel, 0), float4(direct + indirect, 0.0f));
    }
    imageStoreFast(srt.object_id_img, texel, uint4(object_id));

    float depth = reverse_z::read(texelFetch(srt.depth_tx, texel, 0).r);
    /* TODO(fclem): Check if this simplifies. */
    float vPz = view.depth_screen_to_view(depth);
    float homogenous_coord = view.winmat[2][3] * vPz + view.winmat[3][3];
    float sample_scale = view.winmat[0][0] * (0.5f * max_radius / homogenous_coord);
    float pixel_footprint = sample_scale * float(textureSize(reader.gbuf_header_tx, 0).x);
    if (pixel_footprint > 1.0f) {
      /* Race condition doesn't matter here. */
      srt.has_visible_sss = 1u;
    }
  }
  else {
    if (srt.use_split_radiance) {
      /* The indirect radiance is not part of the convolve stage shared memory cache. A cache hit
       * and a similar indirect radiance texture fetch can differ slightly and lead to
       * uninitialized reads that are not masked by the object ID. To avoid this, we clear the
       * indirect radiance to 0. */
      imageStoreFast(srt.radiance_img, int3(texel, 1), float4(0));
    }
    /* No need to write radiance_img (except for the case above) since the radiance won't be used
     * at all. */
    imageStore(srt.object_id_img, texel, uint4(0));
  }

  barrier();

  if (local_thread_index == 0u) {
    if (srt.has_visible_sss > 0u) {
      uint tile_id = atomicAdd(srt.convolve_dispatch_buf.num_groups_x, 1u);
      srt.convolve_tile_buf[tile_id] = packUvec2x16(group_id.xy);
      /* Race condition doesn't matter here. */
      srt.convolve_dispatch_buf.num_groups_y = 1;
      srt.convolve_dispatch_buf.num_groups_z = 1;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Convolve
 *
 * Process in screen space the diffuse radiance input to mimic subsurface transmission.
 *
 * This implementation follows the technique described in the SIGGRAPH presentation:
 * "Efficient screen space subsurface scattering SIGGRAPH 2018"
 * by Evgenii Golubev
 *
 * But, instead of having all the precomputed weights for all three color primaries,
 * we precompute a weight profile texture to be able to support per pixel AND per channel radius.
 * \{ */

struct SubSurfaceSample {
  float3 radiance;
  float depth;
  uint sss_id;
};

struct Convolve {
  [[specialization_constant(false)]] const bool use_split_radiance;

  [[sampler(2)]] sampler2DArray radiance_tx;
  [[sampler(3)]] sampler2DDepth depth_tx;
  [[sampler(4)]] usampler2D object_id_tx;

  [[image(0, write, DEFERRED_RADIANCE_FORMAT)]] uimage2DArray out_direct_light_img;
  [[image(1, write, RAYTRACE_RADIANCE_FORMAT)]] image2D out_indirect_light_img;

  [[uniform(SUBSURFACE_BUF_SLOT)]] const SubsurfaceData &subsurface_buf;

  [[storage(0, read)]] const uint (&tiles_coord_buf)[];

  [[shared]] float3 cached_radiance[SUBSURFACE_GROUP_SIZE][SUBSURFACE_GROUP_SIZE];
  [[shared]] uint cached_sss_id[SUBSURFACE_GROUP_SIZE][SUBSURFACE_GROUP_SIZE];
  [[shared]] float cached_depth[SUBSURFACE_GROUP_SIZE][SUBSURFACE_GROUP_SIZE];

  void cache_populate(float2 local_uv, uint2 texel)
  {
    cached_radiance[texel.y][texel.x] = textureLod(radiance_tx, float3(local_uv, 0.0f), 0.0f).rgb;
    cached_sss_id[texel.y][texel.x] = texture(object_id_tx, local_uv).r;
    cached_depth[texel.y][texel.x] = reverse_z::read(texture(depth_tx, local_uv).r);
  }

  bool cache_sample(uint2 texel, uint3 group_id, SubSurfaceSample &samp) const
  {
    uint2 tile_coord = unpackUvec2x16(tiles_coord_buf[group_id.x]);
    /* This can underflow and allow us to only do one upper bound check. */
    texel -= tile_coord * SUBSURFACE_GROUP_SIZE;
    if (any(greaterThanEqual(texel, uint2(SUBSURFACE_GROUP_SIZE)))) {
      return false;
    }
    samp.radiance = cached_radiance[texel.y][texel.x];
    samp.sss_id = cached_sss_id[texel.y][texel.x];
    samp.depth = cached_depth[texel.y][texel.x];
    return true;
  }

  SubSurfaceSample sample_neighborhood(float2 sample_uv, uint3 group_id) const
  {
    SubSurfaceSample samp;
    uint2 sample_texel = uint2(sample_uv * float2(textureSize(depth_tx, 0)));
    if (cache_sample(sample_texel, group_id, samp)) {
      return samp;
    }
    samp.depth = reverse_z::read(texture(depth_tx, sample_uv).r);
    samp.sss_id = texture(object_id_tx, sample_uv).r;
    samp.radiance = textureLod(radiance_tx, float3(sample_uv, 0.0f), 0.0f).rgb;
    return samp;
  }
};

[[compute, local_size(SUBSURFACE_GROUP_SIZE, SUBSURFACE_GROUP_SIZE)]]
void convolve_main([[resource_table]] Convolve &srt,
                   [[resource_table]] const draw::View &views,
                   [[resource_table]] const gbuffer::Reader &reader,
                   [[work_group_id]] const uint3 group_id,
                   [[local_invocation_id]] const uint3 local_thread_id)
{
  constexpr uint tile_size = uint(SUBSURFACE_GROUP_SIZE);
  uint2 tile_coord = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
  int2 texel = int2(local_thread_id.xy + tile_coord * tile_size);

  float2 center_uv = (float2(texel) + 0.5f) / float2(textureSize(reader.gbuf_header_tx, 0).xy);

  srt.cache_populate(center_uv, local_thread_id.xy);
  barrier();

  const ViewMatrices view = views.get(0);

  float depth = reverse_z::read(texelFetch(srt.depth_tx, texel, 0).r);
  float3 vP = view.point_screen_to_view(float3(center_uv, depth));

  const gbuffer::Layers gbuf = reader.read_layers(texel);
  if (gbuf.layer[0].type != CLOSURE_BSSRDF_BURLEY_ID) {
    return;
  }

  const uint object_id = reader.read_object_id(texel);

  const ClosureSubsurface closure = to_closure_subsurface(gbuf.layer[0]);
  float max_radius = reduce_max(closure.sss_radius);

  float homogenous_coord = view.winmat[2][3] * vP.z + view.winmat[3][3];
  float2 sample_scale = float2(view.winmat[0][0], view.winmat[1][1]) *
                        (0.5f * max_radius / homogenous_coord);

  float pixel_footprint = sample_scale.x * textureSize(srt.depth_tx, 0).x;
  if (pixel_footprint <= 1.0f) {
    /* Early out, avoid divisions by zero. */
    return;
  }

  /* Avoid too small radii that have float imprecision. */
  float3 clamped_sss_radius = max(float3(srt.subsurface_buf.min_radius),
                                  closure.sss_radius / max_radius) *
                              max_radius;
  /* Scale albedo because we can have HDR value caused by BSDF sampling. */
  float3 albedo = closure.color / max(1e-6f, reduce_max(closure.color));
  float3 d = burley_setup(clamped_sss_radius, albedo);

  /* Do not rotate too much to avoid too much cache misses. */
  float golden_angle = M_PI * (3.0f - sqrt(5.0f));
  float theta = random::interleaved_gradient(float2(texel), 0, 0.0f) * golden_angle;

  float2x2 sample_space = from_scale(sample_scale) * from_rotation(AngleRadian{theta});

  float3 accum_weight = float3(0.0f);
  float3 accum_radiance = float3(0.0f);
  float3 accum_radiance_indirect = float3(0.0f);

  for (int i = 0; i < srt.subsurface_buf.sample_len; i++) {
    float2 sample_uv = center_uv + sample_space * srt.subsurface_buf.samples[i].xy;
    float pdf_inv = srt.subsurface_buf.samples[i].z;

    SubSurfaceSample samp = srt.sample_neighborhood(sample_uv, group_id);
    /* Reject radiance from other surfaces. Avoids light leak between objects. */
    if (samp.sss_id != object_id) {
      continue;
    }
    /* Slide 34. */
    float3 sample_vP = view.point_screen_to_view(float3(sample_uv, samp.depth));
    float r = distance(sample_vP, vP);
    float3 weight = burley_eval(d, r) * pdf_inv;

    accum_radiance += samp.radiance * weight;
    accum_weight += weight;

    if (srt.use_split_radiance) {
      accum_radiance_indirect += textureLod(srt.radiance_tx, float3(sample_uv, 1.0f), 0.0f).rgb *
                                 weight;
    }
  }
  /* Normalize the sum (slide 34). */
  float3 accum_weight_inv = safe_rcp(accum_weight);
  accum_radiance *= accum_weight_inv;
  accum_radiance_indirect *= accum_weight_inv;

  /* Put result in direct diffuse. */
  imageStoreFast(srt.out_direct_light_img, int3(texel, 0), uint4(rgb9e5_encode(accum_radiance)));
  /* Note that if we don't use split radiance, this clears the indirect pass since its content has
   * been merged and convolved with direct light.*/
  imageStoreFast(srt.out_indirect_light_img, texel, float4(accum_radiance_indirect, 0.0f));
}

/** \} */

/* Burley diffusion on actual receiver geometry. Project a tangent disk along
 * the geometric normal and select the closest same-draw intersection to the
 * disk plane. The G-buffer is only an irradiance cache, never the hit test. */
struct SurfaceRT {
  [[resource_table]] ddgi::RayTrace scene;
  [[uniform(9)]] const LightData (&sss_sun)[2];
  [[push_constant]] const bool sss_world;
  [[push_constant]] const bool sss_chord;
  [[push_constant]] const bool sss_adaptive;
  [[push_constant]] const bool sss_boundary;
  [[push_constant]] const int sss_lights;
  [[storage(8, read)]] const uint (&tiles_coord_buf)[];
  [[uniform(SUBSURFACE_BUF_SLOT)]] const SubsurfaceData &subsurface_buf;
  [[sampler(2)]] sampler2DArray radiance_tx;
  [[sampler(3)]] sampler2DDepth depth_tx;
  [[sampler(4)]] usampler2D object_id_tx;
  [[image(0, write, DEFERRED_RADIANCE_FORMAT)]] uimage2DArray out_direct_light_img;
  [[image(1, write, RAYTRACE_RADIANCE_FORMAT)]] image2D out_indirect_light_img;
};

[[compute, local_size(SUBSURFACE_GROUP_SIZE, SUBSURFACE_GROUP_SIZE)]]
void rt_main([[resource_table]] SurfaceRT &srt,
             [[resource_table]] const draw::View &views,
             [[resource_table]] const gbuffer::Reader &reader,
             [[work_group_id]] const uint3 group_id,
             [[local_invocation_id]] const uint3 thread_id)
{
  uint2 tile = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
  int2 p = int2(tile * uint(SUBSURFACE_GROUP_SIZE) + thread_id.xy);
  int2 size = textureSize(srt.depth_tx, 0);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  const gbuffer::Layers g = reader.read_layers(p);
  if (g.layer[0].type != CLOSURE_BSSRDF_BURLEY_ID) {
    return;
  }
  uint receiver = reader.read_object_id(p);
  const ClosureSubsurface cl = to_closure_subsurface(g.layer[0]);
  float radius = reduce_max(cl.sss_radius);
  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(size);
  float z = reverse_z::read(texelFetch(srt.depth_tx, p, 0).r);
  float3 P = gbuffer::receiver_world(view, reader.gbuf_header_tx, p, uv, z);
  float pixel = 2.0f / (abs(view.winmat[0][0]) * float(size.x));
  if (view.is_perspective()) {
    pixel *= abs(view.depth_screen_to_view(z));
  }
  if (receiver == 0u || radius <= max(pixel, 1e-6f)) {
    return;
  }
  float3 N = g.header.geometry_normal(reader.read_normal(p));
  float3 T, B;
  make_orthonormal_basis(N, T, B);
  float spin = 2.3999632f * random::interleaved_gradient(float2(p), 0, 0.0f);
  float2x2 rotation = from_rotation(AngleRadian{spin});
  float3 tint = cl.color / max(1e-6f, reduce_max(cl.color));
  float3 d = burley_setup(max(cl.sss_radius, float3(srt.subsurface_buf.min_radius * radius)), tint);
  float3 pooled_d = float3(0.0f);
  float pooled_w = 0.0f;
  float3 base_d = texelFetch(srt.radiance_tx, int3(p, 0), 0).rgb;
  float3 base_i = texelFetch(srt.radiance_tx, int3(p, 1), 0).rgb;
  float3 sum_d = float3(0.0f), sum_i = float3(0.0f), weights = float3(0.0f);
  /* The G-buffer identifies a draw but not a material within that draw. Find
   * the entry in a small symmetric interval. Never extrapolate a material
   * from the nearest neighbouring disk tap or from the back of the shell. */
  uint entry_address = 0xffffffffu;
  if (srt.sss_boundary) {
    float band = max(0.6f * pixel, 3.0f * ddgi::surface_bias(P, N, 0.0f));
    float closest = band;
    rayQuery probe_ray;
    rayQueryInitialize(probe_ray, srt.scene.scene_as, gpu_RayFlagsNoOpaque, 0x01u,
                       P + N * band, 0.0f, -N, 2.0f * band);
    while (rayQueryProceed(probe_ray)) {
      if (rayQueryGetIntersectionType(probe_ray, false) !=
          gpu_RayQueryCandidateIntersectionTriangle) {
        continue;
      }
      uint obj = rayQueryGetIntersectionInstanceId(probe_ray, false);
      float delta = abs(rayQueryGetIntersectionT(probe_ray, false) - band);
      if (delta >= closest ||
          floatBitsToUint(srt.scene.ray_coverage[2u * obj + 1u].x) != receiver) {
        continue;
      }
      uint4 face = floatBitsToUint(srt.scene.ray_coverage[2u * obj]);
      if (face.z == 0u) {
        continue;
      }
      uint tri = rayQueryGetIntersectionPrimitiveIndex(probe_ray, false);
      uint field = srt.scene.tri_normal_buf[face.x + tri].w;
      float3 fn = ddgi::oct_decode(unpackSnorm4x8(field).zw);
      float4x3 inv = rayQueryGetIntersectionWorldToObject(probe_ray, false);
      fn = safe_normalize(transpose(float3x3(inv[0], inv[1], inv[2])) * fn);
      if (dot(fn, N) < 0.12f) {
        continue;
      }
      closest = delta;
      entry_address = face.y + 3u * min(field & 65535u, face.z - 1u);
    }
  }
  /* Locations are quantiles ordered by radius. During interaction subsample
   * the whole distribution, never a prefix. Both sums use the same constant
   * inverse inclusion probability, which cancels in the normalization. */
  int stride = (srt.sss_adaptive && srt.subsurface_buf.sample_len >= 16 &&
                radius < 4.0f * pixel && dot(N, view.world_incident_vector(P)) > 0.55f) ? 2 : 1;
  int first = stride == 2 ? ((p.x ^ p.y) & 1) : 0;
  for (int i = first; i < srt.subsurface_buf.sample_len; i += stride) {
    float2 local = rotation * srt.subsurface_buf.samples[i].xy * radius;
    float r = length(local);
    float3 direct = base_d;
    float3 indirect = base_i;
    float jacobian = 1.0f;
    if (r > 0.35f * pixel) {
      float reach = max(r * 1.5f, pixel);
      float3 O = P + T * local.x + B * local.y + N * reach;
      rayQuery ray;
      rayQueryInitialize(ray, srt.scene.scene_as, gpu_RayFlagsNoOpaque, 0x01u, O,
                         0.0f, -N, 2.0f * reach);
      float nearest = reach;
      uint owner = 0u;
      float3 hit_n = N;
      float3 Q = P;
      while (rayQueryProceed(ray)) {
        if (rayQueryGetIntersectionType(ray, false) != gpu_RayQueryCandidateIntersectionTriangle) {
          continue;
        }
        uint id = rayQueryGetIntersectionInstanceId(ray, false);
        float t = rayQueryGetIntersectionT(ray, false);
        if (abs(t - reach) >= nearest ||
            floatBitsToUint(srt.scene.ray_coverage[2u * id + 1u].x) != receiver) {
          continue;
        }
        uint prim = rayQueryGetIntersectionPrimitiveIndex(ray, false);
        /* Unknown opacity stays conservative for shadow rays. Diffusion must
         * never borrow irradiance from that slot, even on the same draw. */
        uint4 entry = floatBitsToUint(srt.scene.ray_coverage[2u * id]);
        if (entry.z == 0u) {
          continue;
        }
        uint slot = min(srt.scene.tri_normal_buf[entry.x + prim].w & 65535u, entry.z - 1u);
        uint address = entry.y + slot * 3u;
        if ((srt.sss_boundary && address != entry_address) ||
            (int(srt.scene.ray_coverage[address].w) & 1) != 0) {
          continue;
        }
        if (!srt.scene.accept(id, prim, rayQueryGetIntersectionBarycentrics(ray, false),
                              rayQueryGetIntersectionFrontFace(ray, false), false)) {
          continue;
        }
        uint idx = srt.scene.instance_buf[id].x + prim;
        float3 n = ddgi::oct_decode(unpackSnorm4x8(srt.scene.tri_normal_buf[idx].w).zw);
        float4x3 m = rayQueryGetIntersectionWorldToObject(ray, false);
        n = safe_normalize(transpose(float3x3(m[0], m[1], m[2])) * n);
        if (dot(n, N) < 0.12f) {
          continue;
        }
        nearest = abs(t - reach);
        Q = O - N * t;
        hit_n = n;
        owner = id;
      }
      if (nearest >= reach) {
        continue;
      }
      float spatial = distance(P, Q);
      jacobian = r / max(spatial * max(dot(hit_n, N), 0.5f), 1e-8f);
      r = spatial;
      float3 ss = view.point_world_to_screen(Q);
      int2 q = int2(floor(ss.xy * float2(size)));
      bool cached = false;
      if (all(greaterThanEqual(q, int2(0))) && all(lessThan(q, size)) &&
          texelFetch(srt.object_id_tx, q, 0).r == receiver) {
        float qz = reverse_z::read(texelFetch(srt.depth_tx, q, 0).r);
        float3 X = view.point_screen_to_world(float3((float2(q) + 0.5f) / float2(size), qz));
        if (abs(dot(X - Q, hit_n)) < 0.8f * pixel && distance(X, Q) < 3.0f * pixel) {
          cached = true;
          direct = texelFetch(srt.radiance_tx, int3(q, 0), 0).rgb;
          indirect = texelFetch(srt.radiance_tx, int3(q, 1), 0).rgb;
        }
      }
      if (!cached) {
        /* Back of the silhouette: evaluate lights with real shadow rays. Keep
         * the local low-frequency indirect estimate, never borrow background. */
        direct = ddgi::eval_direct_lights_impl(srt.scene, srt.sss_lights, owner, Q,
            hit_n, hit_n, hit_n, float3(1.0f), float4(0.0f), 1.0f, uint3(uint2(p), uint(i)), 2, true);
        if (srt.sss_world && reduce_max(srt.sss_sun[0].color.rgb) > 0.0f) {
          float3 L = srt.sss_sun[0].object_to_world.z_axis();
          float b = ddgi::surface_bias(Q, hit_n, 0.0f);
          if (dot(hit_n, L) > 0.0f &&
              !ddgi::trace_shadow_segment(srt.scene, Q + b * hit_n, L, 1e30f, 0.25f*b, 0.5f*b, 0u)) {
            direct += srt.sss_sun[0].color.rgb * (dot(hit_n, L) * M_1_PI);
          }
        }
      }
    }
    float3 w = burley_eval(d, r) * (srt.subsurface_buf.samples[i].z * jacobian);
    float common_w = dot(w, float3(1.0f / 3.0f));
    pooled_d += direct * common_w;
    pooled_w += common_w;
    sum_d += direct * w;
    sum_i += indirect * w;
    weights += w;
  }
  if (reduce_min(weights) <= 1e-10f) {
    return;
  }
  float3 diffuse_d = sum_d / weights;
  if (srt.sss_chord) {
    /* The hidden side of a silhouette is sampled by the tangent disk, but a
     * grazing dielectric exit reflects most of this long-range contribution.
     * Apply the normalized Schlick escape factor only to transported light. */
    float NV = saturate(dot(N, view.world_incident_vector(P)));
    float escape = 1.0f - pow(1.0f - NV, 5.0f);
    /* Blend the independent diffusion profiles with their shared radial
     * estimate where disparate channel radii become unstable at grazing angles.
     * Each estimate integrates the incoming RGB, including colored emitters. */
    float spread = saturate(1.0f - reduce_min(d) / max(reduce_max(d), 1e-6f));
    float share = spread * (0.3f + 0.6f * (1.0f - NV));
    float3 common_d = pooled_d / max(pooled_w, 1e-10f);
    diffuse_d = mix(base_d, mix(diffuse_d, common_d, share), escape);

    /* Find an actual exit, not the next object behind a thin/open surface.
     * A chord longer than twelve diffusion lengths has negligible weight. */
    float bias = max(pixel * 0.15f, ddgi::surface_bias(P, N, 0.0f));
    float bound = 12.0f * reduce_max(d);
    if (bound > 2.0f * bias && NV > 0.02f) {
      rayQuery inside;
      rayQueryInitialize(inside, srt.scene.scene_as, gpu_RayFlagsNoOpaque, 0x01u,
                         P, bias, -N, bound);
      while (rayQueryProceed(inside)) {
        if (rayQueryGetIntersectionType(inside, false) != gpu_RayQueryCandidateIntersectionTriangle) {
          continue;
        }
        uint inst = rayQueryGetIntersectionInstanceId(inside, false);
        if (floatBitsToUint(srt.scene.ray_coverage[2u * inst + 1u].x) != receiver) {
          continue;
        }
        rayQueryConfirmIntersection(inside);
      }
      if (rayQueryGetIntersectionType(inside, true) == gpu_RayQueryCommittedIntersectionTriangle &&
          !rayQueryGetIntersectionFrontFace(inside, true)) {
        uint inst = rayQueryGetIntersectionInstanceId(inside, true);
        uint prim = rayQueryGetIntersectionPrimitiveIndex(inside, true);
        uint4 entry = floatBitsToUint(srt.scene.ray_coverage[2u * inst]);
        uint normal_bits = srt.scene.tri_normal_buf[entry.x + prim].w;
        uint slot = min(normal_bits & 65535u, max(entry.z, 1u) - 1u);
        float4 info = srt.scene.ray_coverage[entry.y + slot * 3u];
        float3 n = ddgi::oct_decode(unpackSnorm4x8(normal_bits).zw);
        float4x3 m = rayQueryGetIntersectionWorldToObject(inside, true);
        n = safe_normalize(transpose(float3x3(m[0], m[1], m[2])) * n);
        /* The closest same-draw blocker must be the exit of this material.
         * Do not skip a mismatched layer to reach a farther exit. */
        if ((!srt.sss_boundary || entry.y + slot * 3u == entry_address) &&
            dot(n, -N) > 0.2f && entry.z > 0u && info.x == 1.0f && info.y < 0.0f &&
            (int(info.w) & 9) == 0) {
          float chord = rayQueryGetIntersectionT(inside, true);
          float3 Q = P - N * chord;
          float3 back = ddgi::eval_direct_lights_impl(srt.scene, srt.sss_lights, inst, Q,
              n, n, n, float3(1.0f), float4(0.0f), 1.0f, uint3(uint2(p), 29u), 2, true);
          float3 tail = exp(-chord / (3.0f * d));
          float3 transmitted = 0.25f * tail * tail * tail + 0.75f * tail;
          /* Bound by the brighter of the two estimates. The deferred cache
           * may already include transmitted lighting from this emitter. */
          float neutral = dot(transmitted, float3(1.0f / 3.0f));
          transmitted = mix(transmitted, float3(neutral), spread * 0.85f);
          float alignment = saturate(dot(n, -N));
          float3 flux = back * transmitted * (escape * alignment);
          diffuse_d = max(diffuse_d, flux);
        }
      }
    }
  }
  imageStoreFast(srt.out_direct_light_img, int3(p, 0), uint4(rgb9e5_encode(diffuse_d)));
  imageStoreFast(srt.out_indirect_light_img, p, float4(sum_i / weights, 0.0f));
}

PipelineCompute rt_convolve(rt_main);


PipelineCompute setup(setup_main);
PipelineCompute convolve(convolve_main);

}  // namespace eevee::subsurface
