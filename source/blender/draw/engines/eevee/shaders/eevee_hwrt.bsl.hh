/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_lightprobe.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_rt_shading_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "eevee_hwrt_surface.bsl.hh"
#include "eevee_hwrt_cache.bsl.hh"

namespace eevee::hwrt {

/* The first three words are a DispatchCommand. Word 3 stores the exact live count.
 * The host clears all four before the producer and checks the single-axis limit. */
struct Compact {
  [[storage(5, read)]] const uint (&tiles_coord_buf)[];
  [[storage(7, write)]] uint (&pixel_buf)[];
  [[storage(9, read_write)]] uint (&out_cmd)[];
  [[image(1, read, RAYTRACE_RAYTIME_FORMAT)]] const image2D ray_time_img;
  [[shared]] uint count;
  [[shared]] uint base_index;
};

[[compute, local_size(64, 1, 1)]]
void compact([[resource_table]] Compact &srt,
             [[work_group_id]] const uint3 group_id,
             [[local_invocation_index]] const uint lane)
{
  uint2 tile = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
  int2 px = int2(tile * 8u + uint2(lane % 8u, lane / 8u));
  int2 size = imageSize(srt.ray_time_img).xy;
  if (lane == 0u) {
    srt.count = 0u;
  }
  barrier();
  bool active_ray = all(lessThan(px, size)) && imageLoad(srt.ray_time_img, px).r < 0.0f;
  uint rank = 0u;
  if (active_ray) {
    rank = atomicAdd(srt.count, 1u);
  }
  barrier();
  if (lane == 0u && srt.count > 0u) {
    srt.base_index = atomicAdd(srt.out_cmd[3], srt.count);
    atomicMax(srt.out_cmd[0], (srt.base_index + srt.count + 63u) / 64u);
    if (srt.base_index == 0u) {
      atomicExchange(srt.out_cmd[1], 1u);
      atomicExchange(srt.out_cmd[2], 1u);
    }
  }
  barrier();
  if (active_ray) {
    srt.pixel_buf[srt.base_index + rank] = uint(px.y * size.x + px.x);
  }
}

/* The reflection grid, cache and path diagnostics each own SSBO 6. A
 * generic LightprobeRenderData would also read SamplingData from that
 * binding. Only a single scalar is required for both probe selectors. */
struct TraceProbes {
  [[resource_table]] LightprobeSphereRenderData spheres;
  [[resource_table]] LightprobeVolumeRenderData volumes;
  [[push_constant]] const float rt_probe_phase;

  LightProbeSample load(float2 screen_texel, float3 P, float3 Ng, float3 V) const
  {
    float xi = fract(random::interleaved_gradient(screen_texel, 0.0f, 0.0f) + rt_probe_phase);
    LightProbeSample value;
    value.volume_irradiance = volumes.sample_probe_rotated(rt_probe_phase, P, V, Ng);
    value.spherical_id = spheres.select_probe(P, xi);
    return value;
  }

  float3 eval_direction(LightProbeSample value, float3 P, float3 L, float r) const
  {
    float lod = lightprobe::sphere::roughness_to_lod(min(0.6f, r));
    return spheres.spherical_sample_normalized_with_parallax(value, P, L, lod);
  }
};

struct Trace {
  [[specialization_constant(false)]] bool second;
  [[specialization_constant(true)]] bool rt_object_lights;
  [[specialization_constant(false)]] bool rt_mirror_tail;
  [[storage(5, read)]] const uint (&tiles_coord_buf)[];
  [[storage(7, read)]] const uint (&pixel_buf)[];
  [[storage(8, read_write)]] uint4 (&bounce_buf)[];
  [[storage(9, read_write)]] uint (&out_cmd)[];
  [[storage(10, read)]] const uint (&in_cmd)[];
  [[resource_table]] HitMaps maps;
  [[sampler(1)]] sampler2DDepth depth_tx;
  [[sampler(5)]] sampler2DArray first_segment_tx;
  [[push_constant]] const int reflected_phase;
  [[image(0, read, SFLOAT_16_16_16_16)]] const image2D ray_data_img;
  [[image(1, read_write, RAYTRACE_RAYTIME_FORMAT)]] image2D ray_time_img;
  [[image(2, read_write, RAYTRACE_RADIANCE_FORMAT)]] image2D ray_radiance_img;
  [[image(3, read_write, RAYTRACE_RADIANCE_FORMAT)]] image2D reflected_raw_img;
  [[image(4, write, UINT_32_32)]] uimage2D virtual_hit_img;
  [[storage(18, read)]] const uint4 (&u_receivers)[];
};

/* The delta tables contain only checked rigid transforms. Reusing a
 * deformation as a rigid movement would attach the old reflection to the
 * mirror. Reject rather than relying on the camera vector for such a hit. */
bool previous_rigid(const Trace &srt, uint id, float3 &P, float3 &N, uint &token)
{
  uint2 limits = srt.u_receivers[0].xy;
  if (id == 0u || id >= limits.x) {
    return false;
  }
  uint4 d = srt.u_receivers[id];
  token = d.x;
  if (d.w != 0u || token == 0u || token > 1048575u) {
    return false;
  }
  if (d.z == 0u) {
    return true;
  }
  if (d.z < limits.x || d.z + 3u > limits.y) {
    return false;
  }
  float4 a = uintBitsToFloat(srt.u_receivers[d.z]);
  float4 b = uintBitsToFloat(srt.u_receivers[d.z + 1u]);
  float4 c = uintBitsToFloat(srt.u_receivers[d.z + 2u]);
  float4 q = float4(P, 1.0f);
  P = float3(dot(a, q), dot(b, q), dot(c, q));
  N = float3(dot(a.xyz, N), dot(b.xyz, N), dot(c.xyz, N));
  return true;
}

uint2 virtual_motion(const Trace &srt,
                     const RayTraceData &rt,
                     uint receiver,
                     uint target,
                     float3 X,
                     float3 N,
                     float3 V,
                     float travel)
{
  /* Remove the random microfacet direction. Reintroducing it as an
   * apparent velocity would make static polished surfaces crawl. */
  float3 Y = X + reflect(-V, N) * travel;
  float3 ignored = N;
  uint key = 0u;
  uint unused_key = 0u;
  if (!previous_rigid(srt, receiver, X, N, unused_key) ||
      !previous_rigid(srt, target, Y, ignored, key))
  {
    return uint2(0xffffffffu, 0u);
  }
  float3 virtual_point = X + reflect(Y - X, N);
  float4 a = rt.history_persmat * float4(X, 1.0f);
  float4 b = rt.history_persmat * float4(virtual_point, 1.0f);
  if (!(a.w > 1e-5f && b.w > 1e-5f)) {
    return uint2(0xffffffffu, 0u);
  }
  /* Both projections use the same previous jitter. This is a correction
   * to the receiver vector, never a second copy of camera motion. */
  float2 delta = 0.5f * (b.xy / b.w - a.xy / a.w) / rt.full_resolution_inv;
  if (!all(lessThan(abs(delta), float2(96.0f)))) {
    return uint2(0xffffffffu, 0u);
  }
  uint depth = uint(clamp(round(log2(1.0f + travel) * 256.0f), 0.0f, 4095.0f));
  return uint2(packHalf2x16(delta), key | (depth << 20u));
}

/* Only a diagnostic pipeline writes these. Exactly one invocation for each
 * active pixel per dispatch, independent buffers per closure and bounce. */
struct ObservePaths {
  [[storage(6, write)]] uint4 (&path_observations)[];

  void state(uint pixel, uint status)
  {
    path_observations[pixel * 4u] = uint4(status, 0u, 0u, 0u);
  }

  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, float footprint, uint3 surface, CacheCandidate &item, float3 &value)
  {
    return false;
  }
  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 value, uint events)
  {
    uint base = pixel * 4u;
    path_observations[base] = uint4(3u, surface);
    path_observations[base + 1u] = uint4(floatBitsToUint(P), floatBitsToUint(distance));
    path_observations[base + 2u] = uint4(packSnorm2x16(ddgi::oct_encode(N)),
                                         packSnorm2x16(ddgi::oct_encode(Ng)),
                                         floatBitsToUint(roughness), floatBitsToUint(cone));
    path_observations[base + 3u] = uint4(floatBitsToUint(value), events);
  }
};

/* A reflection may consult the immutable primary snapshot. Never cache GGX,
 * direct light, transmission, self emission or the result of a cache lookup.
 * A failed geometry or confidence check keeps the entire original integrator. */
struct SharedGrid {
  [[resource_table]] GridStorage cells;
  [[storage(16, read_write)]] uint (&mirror_counts)[];

  void event_add(uint index)
  {
    if ((cells.grid_flags & HWRT_GRID_COUNTS) != 0) {
      atomicAdd(mirror_counts[index], 1u);
    }
  }
  [[push_constant]] const int mirror_base;
  [[push_constant]] const int mirror_slots;
  [[push_constant]] const int mirror_log;
  [[push_constant]] const int mirror_bin;

  /* The primary links are dead now. Reuse the same words for disjoint sparse
   * candidate lists, one record per group of pixels in each closure. */
  uint record(uint index)
  {
    return cells.links() + HWRT_MIRROR_RECORD_WORDS * index;
  }
  uint entry(uint slot)
  {
    return uint(mirror_base) + slot * HWRT_MIRROR_SLOT_WORDS;
  }

  GridSite secondary(float3 P, float3 N, float cone, uint instance, uint material)
  {
    GridSite site;
    /* A static lattice preserves support outside the camera frustum. Retain
     * signed coordinates, instance and material IDs in addition to the hash. */
    site.level = int(clamp(ceil(log2(max(2.0f * cone, 0.0625f))), -3.0f, 1.0f));
    float3 coord = P / (cells.grid_spacing * exp2(float(site.level)));
    site.cell = int3(floor(coord));
    site.offset = fract(coord);
    site.normal = N;
    site = cells.address(site);
    uint h = site.key ^ (instance * 2246822519u) ^ (material * 3266489917u);
    site.slot = h & uint(mirror_slots - 1);
    site.key = h | 0x80000000u;
    return site;
  }

  GridSite unpack_site(uint addr, uint &instance, uint &material, float &cone)
  {
    float3 P = float3(uintBitsToFloat(cells.grid_words[addr]),
                      uintBitsToFloat(cells.grid_words[addr + 1u]),
                      uintBitsToFloat(cells.grid_words[addr + 2u]));
    float3 N = ddgi::oct_decode(unpackSnorm2x16(cells.grid_words[addr + 3u]));
    cone = unpackHalf2x16(cells.grid_words[addr + 5u]).y;
    instance = cells.grid_words[addr + 6u];
    material = cells.grid_words[addr + 7u];
    return secondary(P, N, cone, instance, material);
  }

  bool matches(GridSite s, GridSite t, float cone, float previous)
  {
    float3 delta = s.offset - t.offset;
    if ((cells.grid_flags & HWRT_GI_GEOMETRY_GUARD) != 0) {
      float pitch = cells.grid_spacing * exp2(float(s.level));
      float tolerance = min(0.03f, 0.005f + 0.001f / max(pitch, 1.0e-6f));
      if (dot(s.normal, t.normal) < 0.989f || abs(dot(delta, s.normal)) > tolerance ||
          abs(dot(delta, t.normal)) > tolerance) {
        return false;
      }
    }
    return cells.compatible(s, t) && dot(s.normal, t.normal) > 0.98f &&
           abs(dot(delta, s.normal + t.normal)) < 0.06f &&
           abs(cone - previous) <= 0.50f * max(cone, previous) + 0.001f;
  }

  bool history(uint base, GridSite site, uint instance, uint material, float cone)
  {
    uint stamp = cells.grid_words[base + 9u];
    int age = cells.grid_epoch - int(stamp >> 16u);
    if ((stamp & 65535u) == 0u || age < 1 || age > 4 ||
        cells.grid_words[base + 12u] != instance || cells.grid_words[base + 13u] != material) {
      return false;
    }
    GridSite old;
    old.cell = int3(int(cells.grid_words[base]), int(cells.grid_words[base + 1u]),
                    int(cells.grid_words[base + 2u]));
    old.normal = ddgi::oct_decode(unpackSnorm2x16(cells.grid_words[base + 4u]));
    old.offset = unpackUnorm4x8(cells.grid_words[base + 5u]).xyz;
    old.level = int(cells.grid_words[base + 5u] >> 24u) - 12;
    return matches(site, old, cone, uintBitsToFloat(cells.grid_words[base + 14u]));
  }

  bool find_secondary(GridSite s, uint instance, uint material, float cone,
                      float3 &light, float &trust)
  {
    for (uint probe = 0u; probe < 4u; probe++) {
      uint base = entry((s.slot + probe) & uint(mirror_slots - 1));
      if (!history(base, s, instance, material, cone)) {
        continue;
      }
      float n = float(cells.grid_words[base + 9u] & 65535u);
      float cv2 = uintBitsToFloat(cells.grid_words[base + 8u]);
      trust = n / (n + 1.0f + cv2);
      if (n >= 3.0f && trust >= 0.58f) {
        light = float3(unpackHalf2x16(cells.grid_words[base + 6u]),
                       unpackHalf2x16(cells.grid_words[base + 7u]).x);
        return true;
      }
    }
    return false;
  }

  void publish(uint pixel, uint3 surface, float3 P, float3 N, float cone, float3 value)
  {
    if (any(isnan(value)) || any(isinf(value)) ||
        !(reduce_max(abs(value)) < 65000.0f)) {
      return;
    }
    /* Match the exact quantization used on the merge side, including the
     * dominant-axis test and the power-of-two edge of each footprint level. */
    N = ddgi::oct_decode(unpackSnorm2x16(packSnorm2x16(ddgi::oct_encode(N))));
    cone = unpackHalf2x16(packHalf2x16(float2(0.0f, cone))).y;
    GridSite site = secondary(P, N, cone, surface.x, surface.z);
    uint base = 0u;
    for (uint probe = 0u; probe < 4u; probe++) {
      base = entry((site.slot + probe) & uint(mirror_slots - 1));
      uint owner = atomicCompSwap(cells.grid_words[base + 3u], 0u, site.key);
      if (owner == 0u || owner == site.key) {
        break;
      }
      if (probe == 3u) {
        event_add(35u);
        return;
      }
    }
    uint index = (pixel >> uint(mirror_log)) * 3u + uint(mirror_bin);
    uint addr = record(index);
    cells.grid_words[addr] = floatBitsToUint(P.x);
    cells.grid_words[addr + 1u] = floatBitsToUint(P.y);
    cells.grid_words[addr + 2u] = floatBitsToUint(P.z);
    cells.grid_words[addr + 3u] = packSnorm2x16(ddgi::oct_encode(N));
    cells.grid_words[addr + 4u] = packHalf2x16(value.xy);
    cells.grid_words[addr + 5u] = packHalf2x16(float2(value.z, cone));
    cells.grid_words[addr + 6u] = surface.x;
    cells.grid_words[addr + 7u] = surface.z;
    uint old = atomicExchange(cells.grid_words[base + 10u], index + 1u);
    cells.grid_words[addr + 8u] = old;
    atomicMax(cells.grid_words[base + 11u],
              (index ^ (uint(cells.grid_epoch) * 2654435761u >> 9u)) + 1u);
    event_add(32u);
  }

  void resolve(uint slot)
  {
    uint base = entry(slot);
    uint head = cells.grid_words[base + 10u];
    if (head == 0u) {
      return;
    }
    uint anchor = (cells.grid_words[base + 11u] - 1u) ^
                  (uint(cells.grid_epoch) * 2654435761u >> 9u);
    cells.grid_words[base + 3u] = 0u;
    cells.grid_words[base + 10u] = 0u;
    cells.grid_words[base + 11u] = 0u;
    uint instance, material;
    float cone;
    GridSite a = unpack_site(record(anchor), instance, material, cone);
    float3 sum = float3(0.0f);
    float moment = 0.0f;
    uint valid = 0u;
    float3 y = float3(0.2722f, 0.6741f, 0.0537f);
    for (int i = 0; i < 128 && head != 0u; i++) {
      uint addr = record(head - 1u);
      head = cells.grid_words[addr + 8u];
      uint object, shader;
      float width;
      GridSite b = unpack_site(addr, object, shader, width);
      if (object != instance || shader != material || !matches(a, b, cone, width)) {
        continue;
      }
      float3 sample_light = float3(unpackHalf2x16(cells.grid_words[addr + 4u]),
                                  unpackHalf2x16(cells.grid_words[addr + 5u]).x);
      sum += sample_light;
      moment += square(dot(sample_light, y));
      valid++;
    }
    if (head != 0u || valid == 0u) {
      event_add(36u);
      return;
    }
    if (history(base, a, instance, material, cone)) {
      float3 old = float3(unpackHalf2x16(cells.grid_words[base + 6u]),
                          unpackHalf2x16(cells.grid_words[base + 7u]).x);
      uint count = min(cells.grid_words[base + 9u] & 65535u, min(32u, valid * 7u));
      sum += old * float(count);
      moment += (1.0f + uintBitsToFloat(cells.grid_words[base + 8u])) *
                square(dot(old, y)) * float(count);
      valid += count;
      event_add(34u);
    }
    float3 mean = sum / float(valid);
    float m2 = square(dot(mean, y));
    float cv2 = max(0.0f, moment / float(valid) - m2) / max(m2, 1e-9f);
    cells.grid_words[base] = uint(a.cell.x);
    cells.grid_words[base + 1u] = uint(a.cell.y);
    cells.grid_words[base + 2u] = uint(a.cell.z);
    cells.grid_words[base + 4u] = packSnorm2x16(ddgi::oct_encode(a.normal));
    cells.grid_words[base + 5u] = packUnorm4x8(float4(a.offset, float(a.level + 12) / 255.0f));
    cells.grid_words[base + 6u] = packHalf2x16(mean.xy);
    cells.grid_words[base + 7u] = packHalf2x16(float2(mean.z, 0.0f));
    cells.grid_words[base + 8u] = floatBitsToUint(cv2);
    cells.grid_words[base + 9u] = (uint(cells.grid_epoch) << 16u) | valid;
    cells.grid_words[base + 12u] = instance;
    cells.grid_words[base + 13u] = material;
    cells.grid_words[base + 14u] = floatBitsToUint(cone);
    event_add(33u);
  }

  void state(uint pixel, uint status)
  {
    if (status == 4u) {
      event_add(88u);
    }
  }

  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, float footprint, uint3 surface, CacheCandidate &item, float3 &value)
  {
    event_add(21u);
    if (!glossy || !(r >= 0.08f) || !(distance > 0.0f) || !(dot(N, Ng) > 0.975f) ||
        !(cone >= 0.0f && cone < 65000.0f) || !(reduce_max(abs(P)) < 1.0e5f)) {
      return false;
    }
    event_add(22u);
    float3 estimate = float3(0.0f);
    float confidence = 0.0f;
    bool found = false;
    bool update = false;
    /* A visible surface uses only the primary estimate. Missing support on a
     * visible edge must not fall through to a coarser historical footprint. */
    if ((cells.grid_flags & HWRT_PATH) != 0) {
      /* Preserve exact integration for narrow lobes and undersized footprints. */
      if ((cells.grid_flags & HWRT_PATH_COMPACT) != 0 &&
          (r < 0.11f || distance <= 0.5f * cells.grid_spacing || cells.grid_epoch < 3)) {
        return false;
      }
      /* Match the exact fallback depth. The low 16 bits are the material slot. */
      bool deep = (cells.grid_flags & HWRT_PATH_RECURSIVE) != 0;
      uint tail_material = surface.z | (deep ? 65536u : 0u);
      float support = 0.0f;
      float3 light = float3(0.0f);
      /* A glossy cone determines texture filtering. The training grid instead
       * uses the receiver pixel footprint and a distance term. */
      float grid_cone = deep ? max(0.001f * distance, max(0.001f, footprint)) :
                               max(0.001f, cone);
      if (cells.path_query(P, N, surface.x, tail_material, distance, grid_cone,
                           light, support)) {
        event_add(26u);
        event_add(27u);
        if (deep) {
          event_add(56u);
        }
        value = light;
        return true;
      }
      if (footprint > 0.0f || mirror_bin < 0) {
        return false;
      }
    }
    if (footprint > 0.0f) {
      event_add(23u);
      GridSite s = cells.locate(P, N, footprint, cells.grid_epoch);
      float width = cells.grid_spacing * exp2(float(s.level));
      if (distance > width * 2.0f && cone <= 4.0f * width) {
        event_add(24u);
        float4 irradiance = float4(0.0f);
        float cv2 = 0.0f;
        if (cells.read_statistics(s, cells.grid_epoch, irradiance, confidence, cv2)) {
          event_add(25u);
          found = confidence >= 0.60f && cv2 <= 12.0f;
          estimate = irradiance.rgb;
        }
      }
    }
    else if (mirror_slots > 0) {
      GridSite s = secondary(P, N, cone, surface.x, surface.z);
      float width = cells.grid_spacing * exp2(float(s.level));
      if (distance > width * 2.0f) {
        uint mask = (1u << uint(mirror_log)) - 1u;
        uint phase = uint(cells.grid_epoch) * 5u + uint(mirror_bin);
        update = ((pixel + (pixel >> uint(mirror_log)) * 3u + phase) & mask) == 0u;
        item.usable = update;
        event_add(29u);
        found = cells.grid_epoch > 1 &&
                find_secondary(s, surface.x, surface.z, cone, estimate, confidence);
        if (found) {
          event_add(30u);
          if (footprint <= 0.0f) {
            event_add(31u);
            if (footprint < -1.5f) {
              event_add(37u);
            }
          }
        }
      }
    }
    if (!found) {
      return false;
    }
    event_add(26u);
    int mode = cells.grid_flags & HWRT_GRID_MODE_MASK;
    if ((mode == HWRT_GRID_FAST || (cells.grid_flags & HWRT_PATH) != 0) && !update) {
      value = estimate;
      event_add(27u);
      return true;
    }
    if (mode == HWRT_GRID_QUALITY || mode == HWRT_GRID_ADAPTIVE) {
      item.hint = float4(estimate, confidence * 0.65f);
      event_add(28u);
    }
    return false;
  }

  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 &value, uint events)
  {
    if (item.usable) {
      publish(pixel, surface, P, N, cone, value);
    }
    if (item.hint.w > 0.0f) {
      value = mix(value, item.hint.rgb, item.hint.w);
    }
  }
};

struct NoObservation {
  bool unused;
  void state(uint pixel, uint status) {}
  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, float footprint, uint3 surface, CacheCandidate &item, float3 &value)
  {
    return false;
  }
  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 value, uint events) {}
};

/* Separate the transport clock from the frame-local queue index. A quota
 * change retains the primary direction, including after a viewport reset. */
float2 reflected_sample(uint2 pixel, uint seed, int phase, int j)
{
  uint index = uint(abs(phase) - 1);
  uint domain = seed ^ ((index >> 4u) * 0x9e3779b9u);
  float2 offset = float2(hash_uint3_to_float(pixel.x, pixel.y, domain ^ 0xcf93f1bdu),
                         hash_uint3_to_float(pixel.y, pixel.x, domain ^ 0x1a63b0cbu));
  if (phase < 0) {
    uint k = (5u * (index & 7u) + 8u * uint(j)) % 24u;
    return fract(offset + float2(k, (k * 17u) % 24u) * (1.0f / 24.0f));
  }
  uint rank = ((uint(j) & 1u) << 1u) | (uint(j) >> 1u);
  uint2 bins = uint2(13u, 21u) * (index & 15u) + uint2(48u, 16u) * rank;
  return fract(offset + float2(bins & uint2(63u)) * (1.0f / 64.0f));
}

template<typename VolumeT, typename ObserverT>
void trace_impl(Trace &srt,
           ObserverT &observer,
           const ddgi::RayTrace &scene,
           const VolumeT &gi,
           const TraceProbes &probes,
           const Uniform &uni,
           const draw::View &views,
           const gbuffer::Reader &reader,
           const uint3 group_id,
           const uint lane)
{
  const RayTraceData rt = uni.raytrace_buf;
  int2 size = imageSize(srt.ray_time_img).xy;
  uint idx = group_id.x * 64u + lane;
  bool use_queue = (rt.hwrt_options & 1) != 0;
  int scene_lights = srt.rt_object_lights ? rt.hwrt_lights : 0;
  bool debug_hit = (rt.hwrt_options & 4) != 0;
  const bool normal_bias = (rt.hwrt_options & 4096) != 0;
  float3 origin;
  float3 direction;
  float3 throughput = float3(1.0f);
  float roughness;
  bool glossy = false;
  float exit_ior = 0.0f;
  uint exit_receiver = 0u;
  float traversed = 0.0f;
  float lobe_priority = 1.0f;
  bool mirror_tail = false;
  float cone = 0.0f;
  int2 px;
  if (srt.second) {
    if (idx >= min(srt.in_cmd[3], uint(rt.hwrt_queue_limit))) {
      return;
    }
    uint4 a = srt.bounce_buf[2u * idx];
    uint4 b = srt.bounce_buf[2u * idx + 1u];
    origin = uintBitsToFloat(a.xyz);
    direction = ddgi::oct_decode(unpackSnorm2x16(a.w));
    px = int2(b.x % uint(size.x), b.x / uint(size.x));
    float2 blue_roughness = unpackHalf2x16(b.z);
    throughput = float3(unpackHalf2x16(b.y), blue_roughness.x);
    roughness = blue_roughness.y;
    glossy = (rt.hwrt_options & 512) != 0;
    cone = uintBitsToFloat(b.w);
  }
  else {
    if (use_queue) {
      if (idx >= srt.in_cmd[3]) {
        return;
      }
      uint coord = srt.pixel_buf[idx];
      px = int2(coord % uint(size.x), coord / uint(size.x));
    }
    else {
      uint2 tile = unpackUvec2x16(srt.tiles_coord_buf[group_id.x]);
      px = int2(tile * 8u + uint2(lane % 8u, lane / 8u));
      if (any(greaterThanEqual(px, size)) || imageLoad(srt.ray_time_img, px).r >= 0.0f) {
        return;
      }
    }
    int2 full_px = px * rt.trace_pixel_scale + rt.trace_pixel_offset;
    float depth = reverse_z::read(texelFetch(srt.depth_tx, full_px, 0).r);
    float2 uv = (float2(full_px) + 0.5f) * rt.full_resolution_inv;
    const ViewMatrices view = views.get(0);
    origin = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, full_px, uv, depth);
    direction = safe_normalize(imageLoadFast(srt.ray_data_img, px).xyz);
    ClosureUndetermined cl = reader.read_bin(full_px, rt.closure_index);
    roughness = closure_apparent_roughness_get(cl);
    glossy = cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID;
    mirror_tail = srt.rt_mirror_tail && glossy && roughness < 0.115f &&
                  reduce_max(cl.color) > 0.32f;
    if ((rt.hwrt_options & (1 << 30)) != 0 && glossy && roughness > 0.09f) {
      /* Allocate the optional playback directions to sharp or high-energy
       * lobes. Always retain a complete direction, even for weak dielectrics. */
      float energy = saturate(4.0f * reduce_max(cl.color));
      lobe_priority = mix(1.0f, energy, smoothstep(0.09f, 0.32f, roughness));
    }
    if (cl.type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID &&
        (rt.hwrt_options & (1 << 29)) != 0) {
      Thickness shape = reader.read_thickness(reader.read_header(full_px), full_px);
      if (shape.value() != 0.0f) {
        /* ray_generate_direction already sampled both interfaces. Offset
         * by the exact same shape as the raster GGX closure, just once. */
        Ray ray;
        ray.origin = origin;
        ray.direction = direction;
        ray.max_time = rt.hwrt_max_distance;
        float3 V = view.world_incident_vector(origin);
        ray = bxdf_ggx_ray_amend_transmission(cl, V, ray, shape);
        origin = ray.origin;
      }
      else {
        exit_ior = to_closure_refraction(cl).ior;
        if (reader.read_header(full_px).use_object_id()) {
          exit_receiver = reader.read_object_id(full_px);
        }
      }
    }
    if (normal_bias) {
      /* A translation tangent to a plane must not inflate its normal displacement.
       * The raster receiver already has a linear view depth in the RT GBuffer. */
      float3 Ng = reader.read_header(full_px).geometry_normal(reader.read_normal(full_px));
      Ng = dot(Ng, direction) < 0.0f ? -Ng : Ng;
      float travel = length(origin - view.viewinv[3].xyz);
      origin += Ng * ddgi::surface_bias(origin, Ng, travel);
    }
    else {
      origin += (dot(cl.N, direction) < 0.0f ? -cl.N : cl.N) *
                max(0.0005f, 0.00001f * length(origin));
    }
  }

  uint path_pixel = uint(px.y * size.x + px.x);
  rayQuery q;
  rayQueryInitialize(q, scene.scene_as, scene.query_flags(0u), 0x01u, origin,
                     normal_bias ? 0.00003f : 0.0005f,
                     direction, rt.hwrt_max_distance);
  while (rayQueryProceed(q)) {
    if (scene.accept(rayQueryGetIntersectionInstanceId(q, false),
                     rayQueryGetIntersectionPrimitiveIndex(q, false),
                     rayQueryGetIntersectionBarycentrics(q, false),
                     rayQueryGetIntersectionFrontFace(q, false), false))
    {
      rayQueryConfirmIntersection(q);
    }
  }
  bool hit = rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone;
  /* Without a virtual thickness the sampled direction is still in glass.
   * Permit one exit and at most one internal reflection. Keep unrelated
   * geometry, alpha-tested hits and uncertain interfaces as real hits. */
  if (exit_ior > 1.0f && exit_receiver != 0u) {
    for (int step = 0; step < 2 && hit; step++) {
      if (rayQueryGetIntersectionFrontFace(q, true)) {
        break;
      }
      uint obj = rayQueryGetIntersectionInstanceId(q, true);
      uint4 rec = scene.instance_buf[min(obj, uint(rt.hwrt_instances - 1))];
      if (rec.z == 0u || (rec.w >> 1u) != exit_receiver) {
        break;
      }
      uint key = scene.tri_normal_buf[rec.x + rayQueryGetIntersectionPrimitiveIndex(q, true)].w;
      float eta = scene.material_buf[rec.y + min(key & 65535u, rec.z - 1u)].emissive.w;
      if (eta < 1.0f || abs(eta - exit_ior) > 0.015f * exit_ior) {
        break;
      }
      float4x3 m = rayQueryGetIntersectionWorldToObject(q, true);
      float3 normal = safe_normalize(transpose(float3x3(m[0], m[1], m[2])) *
                                     ddgi::oct_decode(unpackSnorm4x8(key).zw));
      normal = dot(normal, direction) > 0.0f ? -normal : normal;
      float3 outgoing = refract(direction, normal, exit_ior);
      bool tir = dot(outgoing, outgoing) < 0.5f;
      float segment = rayQueryGetIntersectionT(q, true);
      float3 point = origin + direction * segment;
      float delta = ddgi::surface_bias(point, normal, segment);
      if (traversed + segment + 2.0f * delta >= rt.hwrt_max_distance || (tir && step != 0)) {
        break;
      }
      traversed += segment;
      origin = point + normal * (tir ? delta : -delta);
      direction = tir ? reflect(direction, normal) : outgoing;
      rayQueryInitialize(q, scene.scene_as, scene.query_flags(0u), 0x01u, origin,
                         0.25f * delta, direction, rt.hwrt_max_distance - traversed);
      while (rayQueryProceed(q)) {
        if (scene.accept(rayQueryGetIntersectionInstanceId(q, false),
                         rayQueryGetIntersectionPrimitiveIndex(q, false),
                         rayQueryGetIntersectionBarycentrics(q, false),
                         rayQueryGetIntersectionFrontFace(q, false), false))
        {
          rayQueryConfirmIntersection(q);
        }
      }
      hit = rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone;
      if (!tir) {
        break;
      }
    }
  }
  if (rt.hwrt_queue_limit < 0) {
    uint4 identity = uint4(0u, 0u, 0u, 1u);
    if (hit) {
      identity.x = rayQueryGetIntersectionInstanceId(q, true) + 1u;
      identity.y = rayQueryGetIntersectionPrimitiveIndex(q, true) + 1u;
    }
    srt.bounce_buf[path_pixel] = identity;
  }
  float distance_out = 10000.0f;
  uint4 material_record = uint4(0u);
  /* Audit the writer of diffuse lighting independently of the hit material.
   * The high six spare bits are exported on request only. */
  uint energy_source = hit ? 2u : 1u;
  const bool auditing = (uint(rt.hwrt_options) & 0x80000000u) != 0u;
  float3 reflected = float3(0.0f);
  float3 radiance = float3(0.0f);
  if (!hit) {
    observer.state(path_pixel, 1u);
    LightProbeSample sky = probes.load(float2(px), origin, direction, -direction);
    radiance = probes.eval_direction(sky, origin, direction, roughness);
  }
  else {
    float segment_length = rayQueryGetIntersectionT(q, true);
    distance_out = segment_length + traversed;
    uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
    uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
    uint4 instance = scene.instance_buf[min(inst_id, uint(rt.hwrt_instances - 1))];
    uint4 tri = scene.tri_normal_buf[instance.x + prim_id];
    DDGIMaterial mat = scene.material_buf[instance.y + min(tri.w & 65535u, instance.z - 1u)];
    if (auditing) {
      uint material_slot = instance.y + min(tri.w & 65535u, instance.z - 1u);
      uint missing = 0u;
      if ((rt.hwrt_options & 16) != 0) {
        uint base = material_slot * 19u;
        float4 layers = srt.maps.hit_params[base + 3u];
        float4 detail = srt.maps.hit_params[base + 12u];
        if ((any(greaterThanEqual(layers, float4(0.0f))) ||
             (detail.x > 0.0f && detail.y >= 0.0f)) &&
            scene.hit_uv[instance.x + prim_id].w >= 0xfffffffeu) {
          missing |= 64u;
        }
      }
      else {
        missing |= 128u;
      }
      material_record = uint4(inst_id + 1u, prim_id + 1u, (material_slot + 1u) | (missing << 24u), 0u);
    }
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
    float3 P = origin + direction * segment_length;
    if (!srt.second && glossy && roughness < 0.12f && imageSize(srt.virtual_hit_img).x > 1) {
      int2 site = px * rt.trace_pixel_scale + rt.trace_pixel_offset;
      ClosureUndetermined mirror = reader.read_bin(site, rt.closure_index);
      if (reduce_min(mirror.color) > 0.32f && reader.read_header(site).use_object_id()) {
        uint receiver = reader.read_object_id(site);
        float3 incoming = views.get(0).world_incident_vector(origin);
        uint2 record = virtual_motion(srt, rt, receiver, instance.w >> 1u,
                                      origin, mirror.N, incoming, segment_length);
        imageStore(srt.virtual_hit_img, px, uint4(record, 0u, 0u));
      }
    }
    if ((rt.hwrt_options & 16) != 0) {
      const ViewMatrices camera = views.get(0);
      float pixel = 2.0f * rt.full_resolution_inv.x * float(rt.trace_pixel_scale) /
                    max(abs(camera.winmat[0][0]), 1e-6f);
      if (camera.is_perspective()) {
        cone += pixel * (segment_length + (srt.second ? 0.0f :
                              abs((camera.viewmat * float4(origin, 1.0f)).z)));
      }
      else if (!srt.second) {
        cone = pixel;
      }
      cone += distance_out * min(roughness * roughness, 0.25f);
      float inv_area = abs(dot(normal_matrix[0], cross(normal_matrix[1], normal_matrix[2]))) /
                       max(length(area_normal), 1e-16f);
      mat = sample_material(scene, srt.maps, mat, instance.y + min(tri.w & 65535u, instance.z - 1u),
                            instance.x + prim_id, bary, inv_area, cone / max(dot(Ng, V), 0.1f),
                            P, normal_matrix, inv[3], dot(area_normal, direction) > 0.0f ? -1.0f : 1.0f,
                            Ng, V, N);
    }
    float r = mat.diffuse_and_roughness.w;
    float3 F = ddgi::reflection_fresnel(mat.specular_f0_and_f90, dot(N, V));
    float3 diff = mat.diffuse_and_roughness.rgb * (1.0f - F);
    uint seed = uint(rt.hwrt_sample) * 65537u + uint(rt.closure_index) * 131u +
                (srt.second ? 8191u : 0u);
    radiance = ddgi::eval_direct_lights_impl(scene, scene_lights, inst_id, P, N, Ng, V, diff,
                                        mat.specular_f0_and_f90, r, uint3(uint2(px), seed),
                                        rt.hwrt_shadow_samples, normal_bias);
    radiance += mat.emissive.rgb;
    if (any(greaterThan(diff, float3(1e-6f)))) {
      radiance += world_sun_diffuse(scene, srt.maps, P, N, Ng, diff);
    }
    const bool gather = gi.allow_hardware_gather() && (rt.hwrt_options & 64) != 0;
    LightProbeSample samp;
    if (!gather) {
      samp = probes.load(float2(px), P, Ng, V);
    }
    if (any(greaterThan(diff, float3(1e-5f)))) {
      float3 indirect = float3(0.0f);
      if (!gather) {
        indirect = samp.volume_irradiance.evaluate_lambert(N).rgb;
        energy_source = 3u;
      }
      if (gather) {
        /* A reflected point may be off camera. Do not reuse a primary screen-space
         * value or the radiance of a baked irradiance volume for this intersection. */
        indirect = float3(0.0f);
        CacheCandidate item = {uint4(0u), 0u, 0u, 0u, false, float4(0.0f)};
        uint3 surface = uint3(inst_id, prim_id, tri.w & 65535u);
        float footprint = -1.0f;
        bool shared_site = false;
        if (!mirror_tail && (rt.hwrt_options & 512) != 0 && glossy && roughness >= 0.08f) {
          /* The depth test is a visibility veto only. Irradiance always comes from
           * the world-space grid, never a screen-space radiance texture. */
          const ViewMatrices camera = views.get(0);
          float3 uvz = camera.point_world_to_screen(P);
          footprint = -2.0f;
          if (all(greaterThanEqual(uvz, float3(0.0f))) && all(lessThan(uvz, float3(1.0f)))) {
            footprint = -1.0f;
            int2 resolution = textureSize(srt.depth_tx, 0);
            int2 q = int2(uvz.xy * float2(resolution));
            float depth = reverse_z::read(texelFetch(srt.depth_tx, q, 0).r);
            float3 Q = camera.point_screen_to_world(
                float3((float2(q) + 0.5f) / float2(resolution), depth));
            float dx = 2.0f / max(abs(camera.winmat[0][0]) * float(resolution.x), 1.0e-5f);
            if (camera.is_perspective()) {
              dx *= -camera.depth_screen_to_view(depth);
            }
            if (abs(dot(Q - P, Ng)) <= 0.75f * dx && distance_squared(Q, P) <= 16.0f * dx * dx) {
              footprint = dx;
              /* The ray has already intersected the real TLAS triangle.
               * Match a current, pre-NRD receiver, never a screen colour
               * or a previous-frame hypothesis. Reject mirror lobes, thin
               * features, back-facing and sub-footprint correspondences. */
              int layers = textureSize(srt.first_segment_tx, 0).z;
              if (layers >= 3 && !srt.second && roughness >= 0.16f && cone >= 2.0f * dx &&
                  distance_out > 6.0f * dx && (instance.w >> 1u) != 0u &&
                  dot(N, Ng) > 0.96f) {
                int2 cell = q / 2;
                float4 site = texelFetch(srt.first_segment_tx, int3(cell, 1), 0);
                int phase = int(site.w) - 1;
                int2 anchor = cell * 2 + int2(phase & 1, (phase >> 1) & 1);
                if (phase >= 0 && phase < 4 && all(lessThan(anchor, resolution)) &&
                    dot(ddgi::oct_decode(site.xy), N) > 0.991f &&
                    reader.read_header(anchor).use_object_id() &&
                    reader.read_object_id(anchor) == (instance.w >> 1u)) {
                  float2 uv = (float2(anchor) + 0.5f) / float2(resolution);
                  float z = reverse_z::read(texelFetch(srt.depth_tx, anchor, 0).r);
                  float3 A = ::gbuffer::receiver_world(camera, reader.gbuf_header_tx, anchor, uv, z);
                  float4 sample_light = texelFetch(srt.first_segment_tx, int3(cell, layers - 1), 0);
                  if (abs(dot(A - P, Ng)) < 0.25f * dx &&
                      distance_squared(A, P) < 4.0f * dx * dx &&
                      sample_light.w >= min(float(rt.hwrt_diffuse_samples), 2.0f) &&
                      !any(isnan(sample_light)) && !any(isinf(sample_light))) {
                    shared_site = true;
                    indirect = sample_light.rgb;
                    observer.state(path_pixel, 4u);
                  }
                }
              }
            }
          }
        }
        energy_source = shared_site ? 4u : 5u;
        /* Short-depth records do not contain the extra incident segment.
         * Never let a path with different depth read or train that cache. */
        if (mirror_tail || (!shared_site &&
            !observer.lookup(path_pixel, glossy, roughness, distance_out, P, N, Ng, cone,
                             footprint, surface, item, indirect))) {
          /* RTM1 source 7 identifies direct evaluation with the longer path budget. */
          energy_source = mirror_tail ? 7u : 6u;
          uint events = 0u;
          int count = clamp(rt.hwrt_diffuse_samples, 1, 64);
          if (lobe_priority < 1.0f) {
            count = 1 + int(round(float(count - 1) * lobe_priority));
          }
          uint2 pixel = uint2(px) + uint2(1013u, 991u);
          for (int j = 0; j < count; j++) {
            uint sequence = uint(rt.hwrt_sample) + ((uint(rt.hwrt_options) >> 13u) & 65535u);
            float2 u = srt.reflected_phase != 0 && count <= 4 ?
                reflected_sample(pixel, ((uint(rt.hwrt_options) >> 13u) & 65535u) ^
                                    (uint(rt.closure_index) * 73u + (srt.second ? 41u : 0u)),
                                 srt.reflected_phase, j) :
                diffuse_sample(pixel, sequence, j, count);
            float3 L = cosine_direction(N, u);
            if (dot(Ng, L) > 0.0f) {
              uint3 bounce_seed = uint3(pixel, seed + uint(j) * 127u + 31u);
              PathVertex y;
              float4 hit = trace_segment(scene, srt.maps, probes.spheres, scene_lights,
                                         (rt.hwrt_options & 128) != 0, P, Ng, L,
                                         rt.hwrt_diffuse_distance, rt.hwrt_diffuse_clamp,
                                         max(cone, 0.001f), bounce_seed, events, y);
              indirect += hit.rgb;
              if ((mirror_tail || (rt.hwrt_options & 1024) != 0) && reduce_max(y.weight) > 1.0e-6f) {
                float2 uv_tail = diffuse_sample(pixel + uint2(503u, 1429u),
                                                sequence * 3u + 7u, j, count);
                float3 D = cosine_direction(y.normal, uv_tail);
                if (dot(D, y.geometric) > 0.0f) {
                  indirect += y.weight * gather_diffuse(
                      scene, srt.maps, probes.spheres, scene_lights,
                      (rt.hwrt_options & 128) != 0, y.point, y.geometric, D,
                      rt.hwrt_diffuse_distance, rt.hwrt_diffuse_clamp,
                      max(max(cone, 0.001f), hit.a * 0.001f),
                      bounce_seed + uint3(47u, 53u, 61u), events).rgb;
                }
              }
            }
          }
          indirect /= float(count);
          if (!mirror_tail) {
            observer.diffuse_path(item, path_pixel, surface, P,
                                  distance_out, N, Ng, roughness, cone, indirect, events);
          }
        }
      }
      else if (gi.is_enabled()) {
        indirect += gi.sample_radiance(P, N, V, N, true, false).diffuse *
                    gi.intensity();
      }
      reflected = diff * indirect;
      radiance += reflected;
    }
    else {
      observer.state(path_pixel, 2u);
    }
    float3 R = bxdf_ggx_dominant_direction_reflection(N, V, r);
    bool queued = false;
    if (!srt.second && rt.hwrt_queue_limit > 0 && r < 0.25f &&
        max(F.x, max(F.y, F.z)) > 0.15f && dot(R, Ng) > 0.0f) {
      uint slot = atomicAdd(srt.out_cmd[3], 1u);
      if (slot < uint(rt.hwrt_queue_limit)) {
        float offset = normal_bias ? ddgi::surface_bias(P, Ng, distance_out) :
                                     max(0.0005f, 0.00001f * length(P));
        float3 start = P + Ng * offset;
        srt.bounce_buf[2u * slot] = uint4(floatBitsToUint(start), packSnorm2x16(ddgi::oct_encode(R)));
        srt.bounce_buf[2u * slot + 1u] = uint4(uint(px.y * size.x + px.x),
                                                packHalf2x16(F.xy), packHalf2x16(float2(F.z, r)), floatBitsToUint(cone));
        if ((slot & 63u) == 0u) {
          atomicMax(srt.out_cmd[0], slot / 64u + 1u);
          if (slot == 0u) {
            atomicExchange(srt.out_cmd[1], 1u);
            atomicExchange(srt.out_cmd[2], 1u);
          }
        }
        queued = true;
      }
    }
    if (!queued && reduce_max(F) > 0.0f) {
      /* A terminal environment lookup at an interior hit must not see through
       * the ceiling. Limit the extra visibility query to hardware GI. */
      if ((mirror_tail || (rt.hwrt_options & 1024) != 0) && roughness < 0.25f &&
          r < 0.35f && reduce_max(F) > 1e-5f && dot(R, Ng) > 0.0f) {
        /* In deep reference modes retain radiance from the last glossy hit,
         * including a lit surface behind alpha-covered panes. */
        PathVertex tail;
        uint tail_events = 0u;
        float4 terminal = trace_segment(scene, srt.maps, probes.spheres, scene_lights,
                                        (rt.hwrt_options & 128) != 0, P, Ng, R,
                                        rt.hwrt_diffuse_distance, rt.hwrt_diffuse_clamp,
                                        max(cone, 0.001f), uint3(uint2(px), seed), tail_events, tail);
        radiance += F * terminal.rgb;
      }
      else {
        bool visible = true;
        if ((rt.hwrt_options & 64) != 0 && reduce_max(F) > 1e-5f) {
          float b = ddgi::surface_bias(P, Ng, 0.0f);
          visible = dot(R, Ng) > 0.0f &&
                    !ddgi::trace_shadow_segment(scene, P + Ng * b, R, 1.0e30f, b * 0.25f, b * 0.5f, 0u);
        }
        if (visible && reduce_max(F) > 0.0f) {
          /* A queued or blocked terminal ray cannot consume a probe. */
          if (gather) {
            samp = probes.load(float2(px), P, Ng, V);
          }
          radiance += F * probes.eval_direction(samp, P, R, r);
        }
      }
    }
  }
  if (auditing) {
    uint area = uint(size.x * size.y);
    uint prefix = rt.hwrt_queue_limit > 0 ? 2u * uint(rt.hwrt_queue_limit) :
                  rt.hwrt_queue_limit < 0 ? max(2u, area) : 2u;
    int2 first_px = px * rt.trace_pixel_scale + rt.trace_pixel_offset;
    ClosureUndetermined lob = reader.read_bin(first_px, rt.closure_index);
    uint flags = energy_source | (srt.second ? 8u : 0u) |
                 (lob.type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID ? 16u : 0u) |
                 (traversed > 0.0f ? 32u : 0u);
    material_record.z |= flags << 24u;
    float3 weighted = max(lob.color * throughput * radiance, float3(0.0f));
    material_record.w = floatBitsToUint(dot(weighted, float3(0.2126f, 0.7152f, 0.0722f)));
    srt.bounce_buf[prefix + path_pixel + (srt.second ? area : 0u)] = material_record;
  }
  if (srt.second) {
    if (rt.split_reflection != 0) {
      reflected = imageLoadFast(srt.reflected_raw_img, px).rgb + throughput * reflected;
    }
    radiance = imageLoadFast(srt.ray_radiance_img, px).rgb + throughput * radiance;
  }
  else {
    imageStoreFast(srt.ray_time_img, px, float4(distance_out));
  }
  if (any(isnan(radiance)) || any(isinf(radiance))) {
    radiance = float3(0.0f);
  }
  float3 before_clamp = max(radiance, float3(0.0f));
  radiance = colorspace::brightness_clamp_max(max(radiance, float3(0.0f)),
                                             uni.uniform_buf.clamp.surface_indirect);
  if (rt.split_reflection != 0) {
    float3 share = saturate(reflected * safe_rcp(before_clamp));
    if (any(isnan(share)) || any(isinf(share))) {
      share = float3(0.0f);
    }
    imageStoreFast(srt.reflected_raw_img, px, float4(radiance * share, 0.0f));
  }
  if (debug_hit) {
    radiance = srt.second ? float3(3.0f, 0.65f, 0.02f) :
                           (hit ? float3(0.02f, 2.0f, 0.1f) : float3(0.05f, 0.25f, 3.0f));
  }
  imageStoreFast(srt.ray_radiance_img, px, float4(radiance, 0.0f));
}

template void trace_impl<eevee::ddgi::DDGIResources, NoObservation>(
    Trace &,
    NoObservation &,
    const ddgi::RayTrace &,
    const eevee::ddgi::DDGIResources &,
    const TraceProbes &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);
template void trace_impl<eevee::ddgi::NoVolume, NoObservation>(
    Trace &,
    NoObservation &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const TraceProbes &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

template void trace_impl<eevee::ddgi::NoVolume, ObservePaths>(
    Trace &,
    ObservePaths &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const TraceProbes &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

template void trace_impl<eevee::ddgi::NoVolume, SurfaceCache>(
    Trace &,
    SurfaceCache &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const TraceProbes &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

template void trace_impl<eevee::ddgi::NoVolume, SharedGrid>(
    Trace &,
    SharedGrid &,
    const ddgi::RayTrace &,
    const eevee::ddgi::NoVolume &,
    const TraceProbes &,
    const Uniform &,
    const draw::View &,
    const gbuffer::Reader &,
    const uint3,
    const uint);

[[compute, local_size(64, 1, 1)]]
void trace([[resource_table]] Trace &srt,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const ddgi::DDGIResources &gi,
           [[resource_table]] const TraceProbes &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  NoObservation empty = {false};
  trace_impl(srt, empty, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_surface([[resource_table]] Trace &srt,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const TraceProbes &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  NoObservation empty = {false};
  trace_impl(srt, empty, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_observe([[resource_table]] Trace &srt,
           [[resource_table]] ObservePaths &paths,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const TraceProbes &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  trace_impl(srt, paths, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_cached([[resource_table]] Trace &srt,
           [[resource_table]] SurfaceCache &paths,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const TraceProbes &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  trace_impl(srt, paths, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void trace_shared([[resource_table]] Trace &srt,
           [[resource_table]] SharedGrid &paths,
           [[resource_table]] const ddgi::RayTrace &scene,
           [[resource_table]] const TraceProbes &probes,
           [[resource_table]] const Uniform &uni,
           [[resource_table]] const draw::View &views,
           [[resource_table]] const gbuffer::Reader &reader,
           [[work_group_id]] const uint3 group_id,
           [[local_invocation_index]] const uint lane)
{
  const eevee::ddgi::NoVolume gi = {false};
  trace_impl(srt, paths, scene, gi, probes, uni, views, reader, group_id, lane);
}

[[compute, local_size(64, 1, 1)]]
void merge_mirror([[resource_table]] SharedGrid &paths,
                  [[global_invocation_id]] const uint3 gid)
{
  paths.resolve(gid.x);
}

}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_compact(eevee::hwrt::compact);
PipelineCompute eevee_hwrt_trace(eevee::hwrt::trace);

PipelineCompute eevee_hwrt_reflection(eevee::hwrt::trace_surface);
PipelineCompute eevee_hwrt_observe(eevee::hwrt::trace_observe);
PipelineCompute eevee_hwrt_reflection_cached(eevee::hwrt::trace_cached);
PipelineCompute eevee_hwrt_reflection_grid(eevee::hwrt::trace_shared);
PipelineCompute eevee_hwrt_mirror_merge(eevee::hwrt::merge_mirror);
