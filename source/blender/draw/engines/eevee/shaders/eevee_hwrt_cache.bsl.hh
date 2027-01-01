/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_ddgi_lib.bsl.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"

namespace eevee::hwrt {

/* Optional cache for rough, first-surface reflected diffuse irradiance only.
 * A dispatch never writes its own input snapshot. Each entry has eight words,
 * plus a separate atomic winner index. A per-ray sample uses seven words. */
struct CacheCandidate {
  uint4 key;
  uint normal;
  uint cone;
  uint slot;
  bool usable;
  float4 hint;
};

uint cache_slot_hash(uint4 key, uint mask)
{
  uint h = key.x * 73856093u ^ key.y * 19349663u ^ key.z * 83492791u ^ key.w * 2654435761u;
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  return (h ^ (h >> 16u)) & mask;
}

uint cache_scramble(uint sequence)
{
  return (sequence * 2654435761u) >> 10u;
}

bool cache_consistent(uint x, uint y)
{
  float4 a = unpackSnorm4x8(x);
  float4 b = unpackSnorm4x8(y);
  return dot(ddgi::oct_decode(a.xy), ddgi::oct_decode(b.xy)) > 0.995f &&
         dot(ddgi::oct_decode(a.zw), ddgi::oct_decode(b.zw)) > 0.999f;
}

struct SurfaceCache {
  [[storage(6, read_write)]] uint (&cache_words)[];
  [[push_constant]] int cache_slots;
  [[push_constant]] int cache_sequence;
  [[push_constant]] float cache_spacing;
  [[push_constant]] int cache_flags;

  void count_event(uint reason)
  {
    if ((cache_flags & 2) != 0) {
      atomicAdd(cache_words[reason], 1u);
    }
  }

  void state(uint pixel, uint status) {}

  bool lookup(uint pixel, bool glossy, float r, float distance, float3 P, float3 N, float3 Ng,
              float cone, float footprint, uint3 surface, CacheCandidate &item, float3 &value)
  {
    item.usable = false;
    if (!glossy) {
      count_event(1u);
      return false;
    }
    if (!(r >= 0.08f)) {
      count_event(2u);
      return false;
    }
    if (!(distance >= max(0.25f, 2.0f * cache_spacing))) {
      count_event(3u);
      return false;
    }
    float3 cell = floor(P / cache_spacing);
    if (!(dot(N, Ng) >= 0.95f) || !(reduce_max(abs(cell)) < 32767.0f) ||
        !(cone >= 0.0f && cone < 65000.0f)) {
      count_event(4u);
      return false;
    }
    uint3 c = uint3(cell + 32768.0f);
    item.key = uint4(c.x | (c.y << 16u), c.z | (surface.z << 16u), surface.x, surface.y);
    item.normal = packSnorm4x8(float4(ddgi::oct_encode(N), ddgi::oct_encode(Ng)));
    item.cone = uint(clamp(round(128.0f + log2(max(cone, 0.001f)) * 8.0f), 0.0f, 255.0f));
    item.slot = cache_slot_hash(item.key, uint(cache_slots) - 1u);
    item.usable = true;
    uint base = 16u + item.slot * 8u;
    uint metadata = cache_words[base + 7u];
    uint confidence = (metadata >> 8u) & 255u;
    if (confidence == 0u) {
      count_event(5u);
      return false;
    }
    uint4 key = uint4(cache_words[base], cache_words[base + 1u],
                      cache_words[base + 2u], cache_words[base + 3u]);
    if (any(notEqual(key, item.key))) {
      count_event(6u);
      return false;
    }
    uint age = uint(cache_sequence) - (metadata & 255u);
    if (age == 0u || age > 8u) {
      count_event(7u);
      return false;
    }
    if (!cache_consistent(item.normal, cache_words[base + 4u])) {
      count_event(8u);
      return false;
    }
    if (abs(int(item.cone) - int((metadata >> 16u) & 255u)) > 8) {
      count_event(9u);
      return false;
    }
    float2 blue_error = unpackHalf2x16(cache_words[base + 6u]);
    if (confidence < 4u || blue_error.y > 0.4f) {
      count_event(10u);
      return false;
    }
    /* Refresh a portion of valid samples on every draw. */
    if (((pixel * 3u + (pixel >> 3u) + uint(cache_sequence)) & 7u) == 0u) {
      count_event(11u);
      return false;
    }
    if ((cache_flags & 1) == 0) {
      count_event(14u);
      return false;
    }
    value = float3(unpackHalf2x16(cache_words[base + 5u]), blue_error.x);
    count_event(12u);
    return true;
  }

  void diffuse_path(CacheCandidate item, uint pixel, uint3 surface, float3 P, float distance,
                    float3 N, float3 Ng, float roughness, float cone,
                    float3 value, uint events)
  {
    if (!item.usable || !(reduce_max(abs(value)) < 60000.0f) ||
        any(isnan(value)) || any(isinf(value))) {
      return;
    }
    /* Closure dispatches are ordered by a storage barrier. Retain only the first
     * eligible independent estimate for this pixel, never the cached value. */
    uint seq = uint(cache_sequence);
    uint slots = uint(cache_slots);
    uint sample_base = 16u + slots * 9u + pixel * 7u;
    if ((cache_words[sample_base + 6u] >> 24u) == seq) {
      count_event(15u);
      return;
    }
    cache_words[sample_base] = item.key.x;
    cache_words[sample_base + 1u] = item.key.y;
    cache_words[sample_base + 2u] = item.key.z;
    cache_words[sample_base + 3u] = item.key.w;
    cache_words[sample_base + 4u] = item.normal;
    cache_words[sample_base + 5u] = packHalf2x16(value.xy);
    cache_words[sample_base + 6u] = (packHalf2x16(float2(value.z, 0.0f)) & 65535u) |
                                     (item.cone << 16u) | (seq << 24u);
    /* Deterministic single winner. Pixel IDs and scramble fit in 22 bits. */
    atomicMax(cache_words[16u + slots * 8u + item.slot], (pixel ^ cache_scramble(seq)) + 1u);
    count_event(13u);
  }
};


struct CacheResolve {
  [[storage(6, read_write)]] uint (&cache_words)[];
  [[storage(0, read_write)]] uint (&cache_report)[];
  [[push_constant]] int cache_slots;
  [[push_constant]] int cache_sequence;
  [[push_constant]] int cache_pixels;
  [[push_constant]] int cache_flags;
};

[[compute, local_size(64, 1, 1)]]
void cache_resolve([[resource_table]] CacheResolve &srt,
                   [[global_invocation_id]] const uint3 gid)
{
  uint slot = gid.x;
  uint slots = uint(srt.cache_slots);
  if (slot >= slots) {
    return;
  }
  uint seq = uint(srt.cache_sequence);
  bool report = (srt.cache_flags & 2) != 0;
  if (report && slot < 16u) {
    srt.cache_report[slot] = srt.cache_words[slot];
    srt.cache_words[slot] = 0u;
  }
  uint winner = 16u + slots * 8u + slot;
  uint claim = srt.cache_words[winner];
  if (claim == 0u) {
    return;
  }
  srt.cache_words[winner] = 0u;
  uint pixel = (claim - 1u) ^ cache_scramble(seq);
  if (pixel >= uint(srt.cache_pixels)) {
    if (report) {
      atomicAdd(srt.cache_report[21], 1u);
    }
    return;
  }
  uint sample_base = 16u + slots * 9u + pixel * 7u;
  uint4 key = uint4(srt.cache_words[sample_base], srt.cache_words[sample_base + 1u],
                    srt.cache_words[sample_base + 2u], srt.cache_words[sample_base + 3u]);
  uint normal = srt.cache_words[sample_base + 4u];
  uint sample_bits = srt.cache_words[sample_base + 6u];
  uint cone = (sample_bits >> 16u) & 255u;
  if ((sample_bits >> 24u) != seq || cache_slot_hash(key, slots - 1u) != slot) {
    if (report) {
      atomicAdd(srt.cache_report[21], 1u);
    }
    return;
  }
  uint base = 16u + slot * 8u;
  uint metadata = srt.cache_words[base + 7u];
  uint count = (metadata >> 8u) & 255u;
  uint age = seq - (metadata & 255u);
  uint4 old = uint4(srt.cache_words[base], srt.cache_words[base + 1u],
                    srt.cache_words[base + 2u], srt.cache_words[base + 3u]);
  bool compatible = count > 0u && age <= 8u && all(equal(key, old)) &&
                    abs(int(cone) - int((metadata >> 16u) & 255u)) <= 8 &&
                    cache_consistent(normal, srt.cache_words[base + 4u]);
  float3 estimate = float3(unpackHalf2x16(srt.cache_words[sample_base + 5u]),
                           unpackHalf2x16(sample_bits & 65535u).x);
  float error = 0.0f;
  if (compatible) {
    float2 blue_error = unpackHalf2x16(srt.cache_words[base + 6u]);
    float3 previous = float3(unpackHalf2x16(srt.cache_words[base + 5u]), blue_error.x);
    float change = reduce_max(abs(estimate - previous)) /
                   max(0.05f, max(reduce_max(abs(previous)), reduce_max(abs(estimate))));
    count = min(count + 1u, 24u);
    float t = 1.0f / float(count);
    estimate = mix(previous, estimate, t);
    error = mix(blue_error.y, change, 1.0f / float(count - 1u));
  }
  else {
    count = 1u;
  }
  srt.cache_words[base] = key.x;
  srt.cache_words[base + 1u] = key.y;
  srt.cache_words[base + 2u] = key.z;
  srt.cache_words[base + 3u] = key.w;
  srt.cache_words[base + 4u] = normal;
  srt.cache_words[base + 5u] = packHalf2x16(estimate.xy);
  srt.cache_words[base + 6u] = packHalf2x16(float2(estimate.z, error));
  srt.cache_words[base + 7u] = seq | (count << 8u) | (cone << 16u);
  if (report) {
    atomicAdd(srt.cache_report[16], 1u);
    if (compatible) {
      atomicAdd(srt.cache_report[17], 1u);
      atomicMax(srt.cache_report[18], age);
    }
    atomicMax(srt.cache_report[19], count);
    if (count >= 4u && error <= 0.4f) {
      atomicAdd(srt.cache_report[20], 1u);
    }
  }
}

}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_cache_resolve(eevee::hwrt::cache_resolve);
