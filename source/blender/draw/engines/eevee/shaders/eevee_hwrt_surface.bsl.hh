/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_lightprobe_sphere.bsl.hh"
#include "eevee_raytrace_shared.hh"
#include "eevee_rt_shading_lib.bsl.hh"
#include "gpu_shader_material_fractal_noise.bsl.hh"

namespace eevee::hwrt {

/* SHaRC-style primary irradiance cache. World space, before material modulation.
 * A persistent snapshot occupies words 0..2 and 4..9. Each draw reserves its key
 * at word 3, then publishes a linked list at 10 and a stable anchor at 11. A storage barrier separates
 * readers, writers and the in-place query. No cached sample can enter the list. */
struct GridSite {
  int3 cell;
  int level;
  float3 offset;
  float3 normal;
  uint slot;
  uint key;
};

struct GridStorage {
  [[storage(6, read_write)]] uint (&grid_words)[];
  [[push_constant]] const int grid_slots;
  [[push_constant]] const int grid_epoch;
  [[push_constant]] const int grid_flags;
  [[push_constant]] const float grid_spacing;

  /* Permanent primary and path snapshots precede the transient link arena.
   * The path writer, primary tracer and reflected writer use it in disjoint passes. */
  uint primary_words()
  {
    return (grid_flags & HWRT_PATH_COMPACT) != 0 ?
               HWRT_COMPACT_HEADER_WORDS + uint(grid_slots) * HWRT_COMPACT_SLOT_WORDS :
               uint(grid_slots) * HWRT_GRID_SLOT_WORDS;
  }

  uint links()
  {
    return primary_words() + ((grid_flags & HWRT_PATH) != 0 ?
                                  uint(grid_slots) * HWRT_PATH_WORDS : 0u);
  }

  uint path_base(uint index)
  {
    return primary_words() + index * HWRT_PATH_WORDS;
  }

  GridSite path_site(float3 P, float3 N, int level, uint instance, uint material)
  {
    GridSite s;
    s.level = level;
    float3 coord = P / (grid_spacing * exp2(float(level)));
    s.cell = int3(floor(coord));
    s.offset = fract(coord);
    s.normal = N;
    s = address(s);
    uint h = s.key ^ (instance * 2246822519u) ^ (material * 3266489917u);
    /* Mix the remaining-depth tag into the low slot bits as well. */
    h ^= h >> 16u;
    h *= 2246822519u;
    h ^= h >> 13u;
    s.key = h | 0x80000000u;
    s.slot = h & uint(grid_slots - 1);
    return s;
  }

  uint path_probes()
  {
    /* Training and lookup must use the same probe chain. */
    return (grid_flags & HWRT_PATH_COMPACT) != 0 ? 24u : 8u;
  }

  uint path_address(GridSite site, uint i)
  {
    /* Four adjacent stamps per bucket. An odd stride visits distinct buckets
     * for all power-of-two capacities. Rotate the starting lane per key. */
    uint step = (site.key >> 16u) | 1u;
    uint index = (grid_flags & HWRT_PATH_COMPACT) != 0 ?
                     ((site.slot & ~3u) + (i >> 2u) * 4u * step + ((site.slot + i) & 3u)) :
                     site.slot + i * step;
    return path_base(index & uint(grid_slots - 1));
  }

  int path_age(uint base)
  {
    return grid_epoch - int(grid_words[base + 3u] >> 16u);
  }

  bool path_matches(GridSite s, uint base, uint instance, uint material)
  {
    uint cell_meta = grid_words[base + 5u];
    if (grid_words[base + 9u] != instance || grid_words[base + 10u] != material ||
        int(cell_meta >> 24u) != s.level + 12 ||
        any(notEqual(s.cell, int3(int(grid_words[base]), int(grid_words[base + 1u]),
                                  int(grid_words[base + 2u]))))) {
      return false;
    }
    float3 N = ddgi::oct_decode(unpackSnorm2x16(grid_words[base + 4u]));
    float3 delta = unpackUnorm4x8(cell_meta).xyz - s.offset;
    if ((grid_flags & HWRT_GI_GEOMETRY_GUARD) != 0) {
      /* Both centroids are quantized to UNORM8. Reject parallel sheets
       * even at coarse levels, keeping a small quantization allowance. */
      float pitch = grid_spacing * exp2(float(s.level));
      float tolerance = min(0.0275f, 0.005f + 0.001f / max(pitch, 1.0e-6f));
      return dot(N, s.normal) > 0.989f && abs(dot(delta, N)) < tolerance &&
             abs(dot(delta, s.normal)) < tolerance;
    }
    return dot(N, s.normal) > 0.98f && abs(dot(delta, N + s.normal)) < 0.055f;
  }

  /* Each stored value represents exactly one remaining diffuse segment.
   * Probe a second level only when the first cannot establish enough support. */
  bool path_query(float3 P, float3 N, uint instance, uint material, float distance,
                  float footprint, float3 &value, float &support)
  {
    if (grid_epoch < 3 || !(reduce_max(abs(P)) < 1.0e5f)) {
      return false;
    }
    int level = int(clamp(ceil(log2(max(footprint * 48.0f, 0.25f))), -2.0f, 3.0f));
    float3 sum = float3(0.0f);
    float total = 0.0f;
    bool mirror = (grid_flags & (HWRT_GRID_MIRROR | HWRT_PATH_COMPACT)) ==
                  (HWRT_GRID_MIRROR | HWRT_PATH_COMPACT);
    uint limit = mirror ? 4u : path_probes();
    for (int pass_id = 0; pass_id < (mirror ? 1 : 2); pass_id++) {
      int lod = level + (level == 3 ? -pass_id : pass_id);
      if (distance <= 2.0f * grid_spacing * exp2(float(lod))) {
        continue;
      }
      GridSite site = path_site(P, N, lod, instance, material);
      for (uint i = 0u; i < limit; i++) {
        uint base = path_address(site, i);
        uint stamp = grid_words[base + 3u];
        uint n = stamp & 65535u;
        int age = grid_epoch - int(stamp >> 16u);
        /* Never-used slots end this double-hash chain. Compact mode uses
         * lazy expiry so old stamps remain tombstones until overwritten. */
        if (stamp == 0u && (grid_flags & HWRT_PATH_COMPACT) != 0) {
          break;
        }
        if (n == 0u || age > ((grid_flags & HWRT_PATH_RESPONSIVE) != 0 ? 1 : 5) ||
            !path_matches(site, base, instance, material)) {
          continue;
        }
        float3 mean = float3(unpackHalf2x16(grid_words[base + 6u]),
                             unpackHalf2x16(grid_words[base + 7u]).x);
        float y = dot(mean, float3(0.2722f, 0.6741f, 0.0537f));
        float m2 = uintBitsToFloat(grid_words[base + 8u]);
        float cv = max(0.0f, m2 - y * y) / max(1.0e-8f, y * y);
        float w = float(n) / (float(n) + 2.0f + cv) * exp2(-0.25f * float(age));
        support = max(support, w);
        bool guarded = (grid_flags & HWRT_GI_GEOMETRY_GUARD) != 0;
        if (n < 3u || w < (guarded ? (mirror ? 0.66f : 0.56f) : 0.48f)) {
          break;
        }
        if ((grid_flags & HWRT_PATH_DIRECTION) != 0) {
          float3 prev = ddgi::oct_decode(unpackSnorm2x16(grid_words[base + 4u]));
          float3 delta = (N - prev) * 6.25f;
          float3 correction = float3(dot(delta, unpackSnorm4x8(grid_words[base + 13u]).xyz),
                                     dot(delta, unpackSnorm4x8(grid_words[base + 14u]).xyz),
                                     dot(delta, unpackSnorm4x8(grid_words[base + 15u]).xyz));
          mean *= clamp(1.0f + correction, float3(0.8f), float3(1.2f));
        }
        w *= pass_id == 0 ? 1.0f : 0.5f;
        sum += mean * w;
        total += w;
        break;
      }
      if (total > 0.78f) {
        break;
      }
    }
    if (total <= 0.0f) {
      return false;
    }
    value = sum / total;
    return true;
  }

  /* Move boundaries coherently for each film sample. Decode the old anchor
   * with its own generation so plane validation stays in world space. */
  float3 phase_offset(int generation)
  {
    float3 phase = float3(0.754877666f, 0.569840296f, 0.438447187f);
    return (fract(float(generation & 1023) * phase) - 0.5f) * 0.90f;
  }

  GridSite address(GridSite s)
  {
    float3 N = s.normal;
    uint h = uint(s.cell.x) * 73856093u ^ uint(s.cell.y) * 19349663u ^
             uint(s.cell.z) * 83492791u ^ uint(s.level + 12) * 2654435761u;
    /* Separate opposite walls and hard corners before selecting the anchor.
     * The exact normal and tangent-plane checks remain mandatory. */
    float3 a = abs(N);
    uint axis = a.z >= max(a.x, a.y) ? 2u : (a.y >= a.x ? 1u : 0u);
    float facing = axis == 2u ? N.z : (axis == 1u ? N.y : N.x);
    h ^= (axis * 2u + (facing < 0.0f ? 1u : 0u)) * 1597334677u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h ^= h >> 16u;
    s.key = h | 0x80000000u;
    s.slot = h & uint(grid_slots - 1);
    return s;
  }

  GridSite locate(float3 P, float3 N, float footprint, int generation)
  {
    GridSite s;
    /* Stable power-of-two levels, nominally 12..24 pixels across at spacing 0.25. */
    s.level = int(clamp(ceil(log2(max(footprint * 48.0f, 1.0e-8f))), -12.0f, 6.0f));
    float3 grid = P / (grid_spacing * exp2(float(s.level)));
    float3 shift = phase_offset(generation);
    s.cell = int3(floor(grid + shift));
    s.offset = fract(grid + shift) - shift;
    s.normal = N;
    return address(s);
  }

  bool compatible(GridSite a, GridSite b)
  {
    float3 delta = a.offset - b.offset;
    float da = dot(a.normal, delta);
    float db = dot(b.normal, delta);
    /* A smooth curved surface has opposite signed tangent errors. Parallel
     * sheets on the other hand retain their separation in the mean plane. */
    return a.level == b.level && all(equal(a.cell, b.cell)) &&
           dot(a.normal, b.normal) > 0.91f && abs(da + db) < 0.17f &&
           max(abs(da), abs(db)) < 0.18f;
  }

  bool read_slot(GridSite s, int epoch, float4 &light, float &confidence, bool merging, float &relative_variance)
  {
    if ((grid_flags & HWRT_PATH_COMPACT) != 0) {
      return false;
    }
    uint base = HWRT_GRID_SLOT_WORDS * s.slot;
    uint stamp = grid_words[base + 9u];
    int age = epoch - int(stamp >> 16u);
    uint samples = stamp & 65535u;
    if (samples < (merging ? 1u : 2u) || age > 4 || age < 0 ||
        ((grid_flags & HWRT_GRID_MODE_MASK) == HWRT_GRID_ADAPTIVE && !merging && age != 0)) {
      return false;
    }
    GridSite old;
    old.cell = int3(int(grid_words[base]), int(grid_words[base + 1u]), int(grid_words[base + 2u]));
    old.level = int(grid_words[base + 5u] >> 24u) - 12;
    old.normal = ddgi::oct_decode(unpackSnorm2x16(grid_words[base + 4u]));
    old.offset = unpackUnorm4x8(grid_words[base + 5u]).xyz - phase_offset(int(stamp >> 16u));
    old.slot = s.slot;
    if (!compatible(s, old) || dot(s.offset - old.offset, s.offset - old.offset) >
                               2.56f) {
      return false;
    }
    if ((grid_flags & HWRT_GRID_MIRROR) != 0 &&
        (age != 0 || samples < 4u || dot(s.normal, old.normal) < 0.975f ||
         abs(dot(s.offset - old.offset, s.normal + old.normal)) > 0.08f)) {
      return false;
    }
    light = float4(unpackHalf2x16(grid_words[base + 6u]), unpackHalf2x16(grid_words[base + 7u]));
    float cv2 = uintBitsToFloat(grid_words[base + 8u]);
    relative_variance = cv2;
    confidence = float(samples) / (float(samples) + 2.0f + min(cv2, 64.0f)) *
                 exp2(-0.33f * float(age));
    return true;
  }

  bool read_statistics(GridSite s, int epoch, float4 &light, float &confidence, float &cv2)
  {
    uint start = s.slot;
    for (uint probe = 0u; probe < 4u; probe++) {
      s.slot = (start + probe) & uint(grid_slots - 1);
      if (read_slot(s, epoch, light, confidence, false, cv2)) {
        return true;
      }
    }
    return false;
  }

  bool lookup(GridSite s, int epoch, float4 &light, float &confidence)
  {
    float unused = 0.0f;
    return read_statistics(s, epoch, light, confidence, unused);
  }

};

struct HitMaps {
  [[uniform(9)]] const LightData (&hit_sun_buf)[2];
  /* Positive values use the extracted sun plus the residual sky. Zero
   * keeps the unmodified sky when extraction is disabled. */
  [[push_constant]] const float hit_sun_limit;
  /* Slot 6 belongs to the 3D volume probe bound in reflection dispatches.
   * This compute pass uses no raster shadow tilemap, leaving slot 4 free. */
  [[sampler(4)]] samplerCube hit_environment_tx;
  [[storage(12, read)]] const float4 (&hit_params)[];
  [[sampler(2)]] sampler2DArray hit_repeat_tx;
  [[sampler(3)]] sampler2DArray hit_clamp_tx;
};

/* The two sampler states share the same array. Use the hardware repeat path for
 * seamless interpolation across integer UVs. Extend, Clip and Mirror clamp at edges. */
float3 hit_image(const HitMaps &srt, float4 u, float4 v, float layer, float2 uv, float lod)
{
  float2 st = float2(dot(u.xyz, float3(uv, 1.0f)), dot(v.xyz, float3(uv, 1.0f)));
  int flags = int(u.w);
  int extend = flags & 3;
  int channel = (flags >> 2) & 7;
  if (extend == 2 && (any(lessThan(st, float2(0.0f))) || any(greaterThan(st, float2(1.0f))))) {
    return float3(0.0f);
  }
  if (extend == 3) {
    st = 1.0f - abs(fract(st * 0.5f) * 2.0f - 1.0f);
  }
  float level = clamp(lod + v.w, 0.0f, 8.0f);
  if ((flags & 32) != 0) {
    level = floor(level + 0.5f);
    float dim = exp2(8.0f - level);
    st = (floor(st * dim) + 0.5f) / dim;
  }
  float4 color = extend == 0 ? textureLod(srt.hit_repeat_tx, float3(st, layer), level) :
                               textureLod(srt.hit_clamp_tx, float3(st, layer), level);
  return channel == 0 ? color.rgb : float3(color[clamp(channel - 1, 0, 3)]);
}

float3 sample_channel(const HitMaps &srt, uint base, int c, float layer, float2 uv, float lod)
{
  float4 u = srt.hit_params[base + 4u + 2u * uint(c)];
  float4 v = srt.hit_params[base + 5u + 2u * uint(c)];
  return hit_image(srt, u, v, layer, uv, lod) * srt.hit_params[base + 2u][c];
}

/* Tangent projection in the smooth frame. Preserve mirrored instances,
 * reversed UVs and back faces independently. No per-hit matrix inverse. */
float3 hit_detail_image(const HitMaps &srt,
                        uint base,
                        float4 desc,
                        uint code,
                        float2 uv,
                        float lod,
                        float density,
                        float3x3 nm,
                        float3 N,
                        float facing)
{
  float4 u = srt.hit_params[base + 13u];
  float4 v = srt.hit_params[base + 14u];
  float2 q = float2(uint2(code >> 16u, code >> 23u) & uint2(127u));
  q -= 128.0f * step(float2(64.0f), q);
  float3 D = ddgi::oct_decode(q * (1.0f / 63.0f));
  float3 X = cross(nm[1], nm[2]);
  float mirror = dot(X, nm[0]) < 0.0f ? -1.0f : 1.0f;
  float3 T = (X * D.x + cross(nm[2], nm[0]) * D.y + cross(nm[0], nm[1]) * D.z) * mirror;
  T = safe_normalize(T - N * dot(N, T));
  float handedness = (code & 0x40000000u) != 0u ? -1.0f : 1.0f;
  float3 B = cross(N, T) * (mirror * handedness * facing);
  if (desc.x <= 2.0f) {
    float3 tex = hit_image(srt, u, v, desc.y, uv, lod) * 2.0f - 1.0f;
    tex.y *= desc.x == 2.0f ? -1.0f : 1.0f;
    tex.xy *= desc.z;
    tex.z = mix(1.0f, max(tex.z, 0.0f), saturate(desc.z));
    return safe_normalize(T * tex.x + B * tex.y + N * tex.z) - N;
  }
  /* A central derivative in UV, converted to approximate physical slope
   * by the local area Jacobian. The cone controls both stride and LOD. */
  float delta = exp2(clamp(lod + v.w, 0.0f, 8.0f) - v.w - 8.0f);
  float2 dx = float2(delta, 0.0f);
  float2 dy = float2(0.0f, delta);
  float3 lum = float3(0.2126f, 0.7152f, 0.0722f);
  float gx = dot(lum, hit_image(srt, u, v, desc.y, uv + dx, lod) -
                       hit_image(srt, u, v, desc.y, uv - dx, lod));
  float gy = dot(lum, hit_image(srt, u, v, desc.y, uv + dy, lod) -
                       hit_image(srt, u, v, desc.y, uv - dy, lod));
  return -(gx * T + gy * B) * (0.5f * desc.z * density / max(delta, 1e-8f));
}

/* Derivative of the same 3D normalized fBM used by the Blender noise node.
 * Each lattice gradient is hashed once. The two finite differences formerly
 * re-evaluated every corner twice and introduced a directional bias at cuts. */
float4 hit_perlin_gradient(float3 point)
{
  float3 correction = float3(float(abs(point.x) >= 1.0e6f), float(abs(point.y) >= 1.0e6f),
                             float(abs(point.z) >= 1.0e6f)) * 0.5f;
  float3 p = compatible_mod(point, 100000.0f) + correction;
  int3 cell = int3(floor(p));
  float3 q = p - float3(cell);
  float3 f = float3(fade(q.x), fade(q.y), fade(q.z));
  float3 df = 30.0f * square(q * (q - 1.0f));
  float4 value = float4(0.0f);
  for (int k = 0; k < 8; k++) {
    int3 c = int3(k & 1, (k >> 1) & 1, k >> 2);
    int3 b = cell + c;
    uint h = hash_int3(b.x, b.y, b.z) & 15u;
    float a = negate_if(1.0f, h & 1u);
    float d = negate_if(1.0f, h & 2u);
    bool second_x = h == 12u || h == 14u;
    float3 g = float3((h < 8u ? a : 0.0f) + (second_x ? d : 0.0f),
                      (h < 8u ? 0.0f : a) + (h < 4u ? d : 0.0f),
                      h < 4u || second_x ? 0.0f : d);
    float3 side = float3(c) * 2.0f - 1.0f;
    float3 w = 1.0f - float3(c) + side * f;
    float3 dw = side * df * w.yzx * w.zxy;
    float weight = w.x * w.y * w.z;
    float height = dot(g, q - float3(c));
    value += float4(g * weight + height * dw, height * weight);
  }
  return value * noise_scale3(1.0f);
}

float4 hit_fbm_gradient(float3 local_pos, float4 spectrum, float detail)
{
  float3 base_point = local_pos * spectrum.x;
  float4 sum = float4(0.0f);
  float amplitude = 1.0f;
  float frequency = 1.0f;
  float mass = 0.0f;
  int levels = int(ceil(detail));
  for (int i = 0; i <= levels; i++) {
    float4 t = hit_perlin_gradient(base_point * frequency);
    t.xyz *= spectrum.x * frequency;
    if (i > int(detail)) {
      sum = mix(sum / mass, (sum + amplitude * t) / (mass + amplitude), fract(detail));
      mass = 1.0f;
      break;
    }
    sum += amplitude * t;
    mass += amplitude;
    amplitude *= spectrum.z;
    if (amplitude == 0.0f) {
      break;
    }
    frequency *= spectrum.w;
  }
  return sum * (0.5f / mass) + float4(0.0f, 0.0f, 0.0f, 0.5f);
}

float hit_noise(float3 point, float4 spectrum, float detail)
{
  return noise_fbm(point * spectrum.x, detail, spectrum.z, spectrum.w, 0.0f, 0.0f, true);
}


DDGIMaterial sample_material(const ddgi::RayTrace &scene,
                             const HitMaps &srt,
                             DDGIMaterial mat,
                             uint slot,
                             uint triangle,
                             float2 bary,
                             float area_inv,
                             float footprint,
                             float3 point,
                             float3x3 normal_matrix,
                             float3 local_translation,
                             float facing,
                             float3 Ng,
                             float3 V,
                             float3 &N)
{
  /* Keep in sync with TextureCache::hit_stride in eevee_ddgi_accel.cc. */
  uint base = slot * 19u;
  float4 layers = srt.hit_params[base + 3u];
  float4 controls = srt.hit_params[base + 16u];
  float4 desc = srt.hit_params[base + 12u];
  bool procedural = controls.x != 0.0f || controls.y > 0.0f;
  bool image_detail = desc.x > 0.0f && desc.y >= 0.0f;
  if (!procedural && !image_detail && all(lessThan(layers, float4(0.0f)))) {
    return mat;
  }
  uint4 packed_uv = scene.hit_uv[triangle];
  /* 0xfffffffe: valid coordinates for cutouts only, no ray-cone Jacobian. */
  bool mapped = packed_uv.w < 0xfffffffeu && area_inv > 1e-18f;
  float2 uv = float2(0.0f);
  float log_density = 0.0f;
  float lod = 0.0f;
  float3 perturbation = float3(0.0f);
  if (mapped) {
    uv = unpackHalf2x16(packed_uv.x) * (1.0f - bary.x - bary.y) +
         unpackHalf2x16(packed_uv.y) * bary.x + unpackHalf2x16(packed_uv.z) * bary.y;
    float jacobian = controls.z != 0.0f ? unpackHalf2x16(packed_uv.w).x :
                                          uintBitsToFloat(packed_uv.w);
    log_density = 0.5f * (jacobian + log2(area_inv));
    lod = log2(max(1e-8f, footprint * 256.0f)) + log_density;
    if (image_detail && (packed_uv.w & 0x80000000u) != 0u) {
      perturbation += hit_detail_image(srt, base, desc, packed_uv.w, uv, lod,
                                       exp2(log_density), normal_matrix, N, facing);
    }
  }
  else {
    layers = float4(-1.0f);
  }
  float3 color_noise = float3(0.0f);
  if (procedural) {
    float4 spectrum = srt.hit_params[base + 15u];
    float3x3 inv = transpose(normal_matrix);
    float3 local = inv * point + local_translation;
    float local_scale = max(length(inv[0]), max(length(inv[1]), length(inv[2])));
    float diameter = max(1.0e-5f, footprint * local_scale * spectrum.x);
    /* Do not turn sub-pixel detail into moving sparkles or spend ALU
     * evaluating invisible octaves at a distant secondary hit. */
    float visibility = 1.0f - smoothstep(0.18f, 0.75f, diameter);
    float h = 0.5f;
    if (visibility > 0.0f) {
      float octaves = clamp(log2(0.5f / diameter) / max(log2(spectrum.w), 0.01f),
                            0.0f, min(4.0f, spectrum.y));
      if (controls.x != 0.0f && controls.w > 0.0f) {
        float4 height_slope = hit_fbm_gradient(local, spectrum, octaves);
        h = height_slope.w;
        float3 slope = normal_matrix * height_slope.xyz;
        perturbation -= (slope - dot(slope, N) * N) * (controls.x * visibility);
      }
      else {
        h = hit_noise(local, spectrum, octaves);
        if (controls.x != 0.0f) {
          float3 T, B;
          make_orthonormal_basis(N, T, B);
          float stride = max(footprint * 0.5f, 0.0125f / max(local_scale * spectrum.x, 1e-6f));
          float gx = hit_noise(local + (inv * T) * stride, spectrum, octaves) - h;
          float gy = hit_noise(local + (inv * B) * stride, spectrum, octaves) - h;
          perturbation -= (gx * T + gy * B) * (controls.x * visibility / max(stride, 1e-8f));
        }
      }
    }
    if (controls.y > 0.0f) {
      float4 a = srt.hit_params[base + 17u];
      float4 b = srt.hit_params[base + 18u];
      color_noise = mix(a.rgb, b.rgb, saturate((mix(0.5f, h, visibility) - a.w) /
                                               max(1.0e-6f, b.w - a.w)));
    }
  }
  if (image_detail || controls.x != 0.0f) {
    float3 modified = safe_normalize(N + perturbation);
    if (dot(modified, Ng) > 0.01f && dot(modified, V) > 1.0e-4f) {
      N = modified;
    }
  }
  if (layers.x >= 0.0f || layers.z >= 0.0f || controls.y > 0.0f) {
    float4 raw = srt.hit_params[base];
    float4 dielectric = srt.hit_params[base + 1u];
    float3 albedo = controls.y > 0.0f ? saturate(color_noise) : raw.rgb;
    float metal = raw.w;
    if (layers.x >= 0.0f) {
      albedo = saturate(sample_channel(srt, base, 0, layers.x, uv, lod));
    }
    if (layers.z >= 0.0f) {
      metal = saturate(dot(sample_channel(srt, base, 2, layers.z, uv, lod),
                           float3(0.2126f, 0.7152f, 0.0722f)));
    }
    float3 f0 = saturate(mix(dielectric.rgb, albedo, metal));
    mat.specular_f0_and_f90 = float4(f0, saturate(max(metal, 50.0f * max(f0.x, max(f0.y, f0.z)))));
    mat.diffuse_and_roughness.rgb = albedo * (1.0f - metal) * dielectric.w;
  }
  if (layers.y >= 0.0f) {
    mat.diffuse_and_roughness.w = saturate(dot(sample_channel(srt, base, 1, layers.y, uv, lod),
                                               float3(0.2126f, 0.7152f, 0.0722f)));
  }
  if (layers.w >= 0.0f) {
    mat.emissive.rgb = max(float3(0.0f), sample_channel(srt, base, 3, layers.w, uv, lod));
  }
  return mat;
}


/* Keep the per-pixel scramble fixed. The low-discrepancy rotation changes at each
 * EEVEE sample, and Hammersley stratifies multiple rays within the same sample. */
float2 diffuse_sample(uint2 pixel, uint sequence, int j, int count)
{
  float2 scramble = float2(hash_uint3_to_float(pixel.x, pixel.y, 0x40ca195du),
                           hash_uint3_to_float(pixel.y, pixel.x, 0xae3e6253u));
  float2 step = float2(0.754877666f, 0.569840296f) * float(sequence & 65535u);
  return fract(scramble + step + random::hammersley_2d(j, count));
}

float3 cosine_direction(float3 N, float2 u)
{
  float2 xy = sample_disk(u);
  float3 tangent, bitangent;
  make_orthonormal_basis(N, tangent, bitangent);
  return float3x3(tangent, bitangent, N) * float3(xy, sqrt(max(0.0f, 1.0f - dot(xy, xy))));
}

/* A miss sees the world, never a blended local probe or a second copy of ambient
 * lighting. score is saturated, so 1.0 selects the terminal, global sphere. */
float3 world_radiance(const LightprobeSphereRenderData &spheres, float3 L)
{
  int world = max(spheres.select_probe(float3(0.0f), 1.0f), 0);
  return spheres.sample_probe(L, 0.0f, spheres.lightprobe_sphere_buf[world].atlas_coord).rgb;
}

/* The cos(theta)/pi PDF cancels the receiver Lambert kernel. Return incident
 * radiance; the primary closure tint is applied once in deferred combine. */
struct PathVertex {
  float3 emission;
  bool escaped;
  bool local_hit;
  uint primitive;
  float3 point;
  float3 normal;
  float3 geometric;
  float3 weight;
  uint instance;
  uint material;
};

/* Raster lights include the sun extracted from the world probe. The RT light
 * list contains only scene objects. Restore the removed diffuse energy at a
 * secondary vertex using the same GPU extraction and a geometry visibility ray.
 * A raw diffuse cube also includes the disk. Split it with the same
 * threshold as the probe bake before using it for any sky estimate. */
float3 residual_sky(float3 rgb, float sun_limit)
{
  return sun_limit > 0.0f ? colorspace::brightness_clamp_max(rgb, sun_limit) : rgb;
}

float3 world_sun_diffuse(const ddgi::RayTrace &scene,
                         const HitMaps &maps,
                         float3 P, float3 N, float3 Ng, float3 diff)
{
  if (maps.hit_sun_limit <= 0.0f) {
    return float3(0.0f);
  }
  float3 E = maps.hit_sun_buf[0].color.rgb;
  if (!(reduce_max(E) > 0.0f)) {
    return float3(0.0f);
  }
  float3 L = maps.hit_sun_buf[0].object_to_world.z_axis();
  float cosine = dot(N, L);
  if (!(cosine > 0.0f && dot(Ng, L) > 0.0f)) {
    return float3(0.0f);
  }
  float b = ddgi::surface_bias(P, Ng, 0.0f);
  if (ddgi::trace_shadow_segment(scene, P + b * Ng, L, 1.0e30f, 0.25f * b, 0.5f * b, 0u)) {
    return float3(0.0f);
  }
  return diff * E * (cosine * M_1_PI);
}


float4 trace_gi_hit(const ddgi::RayTrace &scene,
                      const HitMaps &maps,
                      const LightprobeSphereRenderData &spheres,
                      int light_count,
                      bool textured,
                      float3 point,
                      float3 normal,
                      float3 direction,
                      float max_distance,
                      float max_value,
                      float footprint,
                      uint3 seed,
                      uint &events, PathVertex &vertex, int shadow_draws, bool emission_only)
{
  /* The diagnostic specialization reads 8 bits each for paths, opaque hits and
   * direct evaluations. At most 64 samples. Other specializations discard it. */
  vertex.emission = float3(0.0f);
  vertex.escaped = false;
  vertex.local_hit = false;
  vertex.weight = float3(0.0f);
  events += 1u;
  float bias = ddgi::surface_bias(point, normal, 0.0f);
  float3 origin = point + normal * bias + direction * (bias * 0.25f);
  /* A finite GI radius limits transport, never sky occlusion. */
  bool full_world = textureSize(maps.hit_environment_tx, 0).x > 1;
  rayQuery q;
  rayQueryInitialize(q, scene.scene_as, scene.query_flags(0u), 0x01u, origin,
                     0.25f * bias, direction, full_world && !emission_only ? 1.0e16f : max_distance);
  while (rayQueryProceed(q)) {
    if (scene.accept(rayQueryGetIntersectionInstanceId(q, false),
                     rayQueryGetIntersectionPrimitiveIndex(q, false),
                     rayQueryGetIntersectionBarycentrics(q, false),
                     rayQueryGetIntersectionFrontFace(q, false), false))
    {
      rayQueryConfirmIntersection(q);
    }
  }
  float distance = max_distance;
  float3 result;
  if (rayQueryGetIntersectionType(q, true) != gpu_RayQueryCommittedIntersectionNone) {
    events += 256u;
    distance = rayQueryGetIntersectionT(q, true);
    if (distance > max_distance) {
      return float4(0.0f, 0.0f, 0.0f, min(max_distance, 65000.0f));
    }
    uint inst_id = rayQueryGetIntersectionInstanceId(q, true);
    uint prim_id = rayQueryGetIntersectionPrimitiveIndex(q, true);
    uint4 instance = scene.instance_buf[inst_id];
    uint4 tri = scene.tri_normal_buf[instance.x + prim_id];
    DDGIMaterial mat = scene.material_buf[instance.y + min(tri.w & 65535u, instance.z - 1u)];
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
    float3 P = origin + direction * distance;
    if (textured) {
      float inv_area = abs(dot(normal_matrix[0], cross(normal_matrix[1], normal_matrix[2]))) /
                       max(length(area_normal), 1e-16f);
      float cone = max(footprint, distance * 0.001f);
      mat = sample_material(scene, maps, mat, instance.y + min(tri.w & 65535u, instance.z - 1u),
                            instance.x + prim_id, bary, inv_area, cone / max(dot(Ng, V), 0.1f),
                            P, normal_matrix, inv[3], dot(area_normal, direction) > 0.0f ? -1.0f : 1.0f,
                            Ng, V, N);
    }
    float3 fresnel = ddgi::reflection_fresnel(mat.specular_f0_and_f90, dot(N, V));
    float3 diff = mat.diffuse_and_roughness.rgb * (1.0f - fresnel);
    vertex.local_hit = true;
    vertex.primitive = prim_id;
    vertex.point = P;
    vertex.normal = N;
    vertex.geometric = Ng;
    vertex.weight = diff;
    vertex.instance = inst_id;
    vertex.material = tri.w & 65535u;
    result = mat.emissive.rgb;
    vertex.emission = result;
    if (emission_only) {
      return float4(result, distance);
    }
    if (any(greaterThan(diff, float3(1e-6f)))) {
      /* The reference path evaluates all lights. Optional shadow sampling
       * reuses the same cookie, blocker and override data from RTScene. */
      events += 65536u;
      result += world_sun_diffuse(scene, maps, P, N, Ng, diff);
      result += ddgi::eval_direct_lights_impl(scene, light_count, inst_id, P, N, Ng, V, diff,
                                               float4(0.0f), mat.diffuse_and_roughness.w,
                                               seed, shadow_draws, true);
    }
  }
  else {
    if (emission_only) {
      return float4(0.0f);
    }
    vertex.escaped = full_world;
    result = full_world ?
                 residual_sky(textureLod(maps.hit_environment_tx, direction, 0.0f).rgb,
                              maps.hit_sun_limit) :
                 world_radiance(spheres, direction);
  }
  if (max_value > 0.0f) {
    float gain = max_value / max(max_value, reduce_max(abs(result)));
    result *= gain;
    vertex.emission *= gain;
  }
  return float4(result, min(distance, 65000.0f));
}

float4 trace_segment(const ddgi::RayTrace &scene,
                      const HitMaps &maps,
                      const LightprobeSphereRenderData &spheres,
                      int light_count,
                      bool textured,
                      float3 point,
                      float3 normal,
                      float3 direction,
                      float max_distance,
                      float max_value,
                      float footprint,
                      uint3 seed,
                      uint &events, PathVertex &vertex)
{
  return trace_gi_hit(scene, maps, spheres, light_count, textured, point, normal, direction,
                      max_distance, max_value, footprint, seed, events, vertex, 0, false);
}

float4 gather_diffuse(const ddgi::RayTrace &scene,
                      const HitMaps &maps,
                      const LightprobeSphereRenderData &spheres,
                      int light_count,
                      bool textured,
                      float3 point,
                      float3 normal,
                      float3 direction,
                      float max_distance,
                      float max_value,
                      float footprint,
                      uint3 seed,
                      uint &events)
{
  PathVertex vertex;
  return trace_segment(scene, maps, spheres, light_count, textured, point, normal, direction,
                       max_distance, max_value, footprint, seed, events, vertex);
}

}  // namespace eevee::hwrt
