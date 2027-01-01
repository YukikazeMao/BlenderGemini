/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_closure.bsl.hh"
#include "eevee_gbuffer_read.bsl.hh"
#include "eevee_hwrt_surface.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_velocity.bsl.hh"

namespace eevee::hwrt {

float3 diffuse_normal(const ::gbuffer::Reader &reader, int2 p)
{
  ::gbuffer::Layers layers = reader.read_layers(p);
  uchar count = layers.header.closure_len();
  float3 normal = float3(0.0f);
  for (int i = 0; i < 3; i++) [[unroll]] {
    if (i < count && layers.layer[i].type == CLOSURE_BSDF_DIFFUSE_ID) {
      normal = layers.layer[i].N;
    }
  }
  return normal;
}

struct PrimaryGrid {
  [[resource_table]] GridStorage cells;
  [[storage(7, read_write)]] uint (&grid_counts)[];

  void event_add(uint event_id, uint amount)
  {
    if ((cells.grid_flags & HWRT_GRID_COUNTS) != 0) {
      atomicAdd(grid_counts[event_id], amount);
    }
  }

  /* One candidate per 16 trace pixels. Only fresh terminal rays can publish.
   * Reserve an empty or stale slot without mutating the previous snapshot. */
  void path_publish(uint index, PathVertex v, float footprint, float3 incoming, float3 L)
  {
    if (any(isnan(incoming)) || any(isinf(incoming)) || reduce_max(abs(incoming)) >= 65000.0f ||
        !(reduce_max(abs(v.point)) < 1.0e5f)) {
      return;
    }
    int level = int(clamp(ceil(log2(max(footprint * 48.0f, 0.25f))), -2.0f, 3.0f));
    GridSite s = cells.path_site(v.point, v.normal, level, v.instance, v.material);
    uint base = 0u;
    bool claimed = false;
    for (uint phase = 0u; phase < 2u && !claimed; phase++) {
      for (uint probe = 0u; probe < cells.path_probes(); probe++) {
        base = cells.path_address(s, probe);
        uint stamp = cells.grid_words[base + 3u];
        if (phase == 0u && stamp == 0u && (cells.grid_flags & HWRT_PATH_COMPACT) != 0) {
          break;
        }
        bool live = (stamp & 65535u) != 0u && cells.path_age(base) <= 5;
        if (phase == 0u ? !live : live) {
          continue;
        }
        if (live && !cells.path_matches(s, base, v.instance, v.material)) {
          continue;
        }
        uint prior = atomicCompSwap(cells.grid_words[base + 12u], 0u, s.key);
        if (prior == 0u || prior == s.key) {
          /* Only the first reservation enqueues the slot. Reuse the unused
           * primary arena for two counters, indices and alternate selections. */
          if (prior == 0u && (cells.grid_flags & HWRT_PATH_COMPACT) != 0) {
            uint pos = atomicAdd(cells.grid_words[uint(cells.grid_epoch) & 1u], 1u);
            cells.grid_words[HWRT_COMPACT_HEADER_WORDS + pos] = (base - cells.path_base(0u)) / HWRT_PATH_WORDS;
          }
          claimed = true;
          break;
        }
      }
    }
    if (!claimed) {
      event_add(42u, 1u);
      return;
    }
    uint addr = cells.links() + index * 12u;
    cells.grid_words[addr] = uint(s.cell.x);
    cells.grid_words[addr + 1u] = uint(s.cell.y);
    cells.grid_words[addr + 2u] = uint(s.cell.z);
    cells.grid_words[addr + 3u] = packSnorm2x16(ddgi::oct_encode(v.normal));
    cells.grid_words[addr + 4u] = packUnorm4x8(float4(s.offset, float(level + 12) / 255.0f));
    cells.grid_words[addr + 5u] = packHalf2x16(incoming.xy);
    cells.grid_words[addr + 6u] = packHalf2x16(float2(incoming.z, 0.0f));
    cells.grid_words[addr + 7u] = v.instance;
    cells.grid_words[addr + 8u] = v.material;
    cells.grid_words[addr + 9u] = packSnorm2x16(ddgi::oct_encode(L));
    uint salt = (uint(cells.grid_epoch) * 2654435761u) >> 9u;
    atomicMax(cells.grid_words[base + 11u], (index ^ salt) + 1u);
    if ((cells.grid_flags & HWRT_PATH_COMPACT) != 0) {
      /* Sample the other end of the same randomized ordering. Never use
       * brightness for selection. Each candidate occurs at most once. */
      uint slot = (base - cells.path_base(0u)) / HWRT_PATH_WORDS;
      atomicMax(cells.grid_words[HWRT_COMPACT_HEADER_WORDS + uint(cells.grid_slots) + slot], ~(index ^ salt));
    }
    event_add(40u, 1u);
  }

  void path_resolve(uint slot)
  {
    uint base = cells.path_base(slot);
    uint winner = cells.grid_words[base + 11u];
    bool responsive = (cells.grid_flags & HWRT_PATH_RESPONSIVE) != 0;
    int age = cells.path_age(base);
    if (winner == 0u) {
      if (age > (responsive ? 1 : 5)) {
        cells.grid_words[base + 3u] = 0u;
      }
      else if (cells.grid_words[base + 3u] != 0u) {
        event_add(44u, 1u);
      }
      return;
    }
    cells.grid_words[base + 11u] = 0u;
    cells.grid_words[base + 12u] = 0u;
    uint salt = (uint(cells.grid_epoch) * 2654435761u) >> 9u;
    uint addr = cells.links() + ((winner - 1u) ^ salt) * 12u;
    uint meta = cells.grid_words[addr + 4u];
    GridSite site;
    site.cell = int3(int(cells.grid_words[addr]), int(cells.grid_words[addr + 1u]),
                     int(cells.grid_words[addr + 2u]));
    site.normal = ddgi::oct_decode(unpackSnorm2x16(cells.grid_words[addr + 3u]));
    site.level = int(meta >> 24u) - 12;
    site.offset = unpackUnorm4x8(meta).xyz;
    site.slot = slot;
    site.key = 0u;
    uint instance = cells.grid_words[addr + 7u];
    uint material = cells.grid_words[addr + 8u];
    float3 rgb = float3(unpackHalf2x16(cells.grid_words[addr + 5u]),
                        unpackHalf2x16(cells.grid_words[addr + 6u]).x);
    float3 luma = float3(0.2722f, 0.6741f, 0.0537f);
    float y = dot(rgb, luma);
    float m2 = y * y;
    if ((cells.grid_flags & HWRT_PATH_COMPACT) != 0) {
      uint other = HWRT_COMPACT_HEADER_WORDS + uint(cells.grid_slots) + slot;
      uint alternative = cells.grid_words[other];
      cells.grid_words[other] = 0u;
      if (alternative != 0u && (~alternative) != winner - 1u) {
        uint b = cells.links() + ((~alternative) ^ salt) * 12u;
        float3 normal_b = ddgi::oct_decode(unpackSnorm2x16(cells.grid_words[b + 3u]));
        uint metadata = cells.grid_words[b + 4u];
        float3 offset_b = unpackUnorm4x8(metadata).xyz;
        if (cells.grid_words[b + 7u] == instance && cells.grid_words[b + 8u] == material &&
            (metadata >> 24u) == (meta >> 24u) &&
            cells.grid_words[b] == cells.grid_words[addr] &&
            cells.grid_words[b + 1u] == cells.grid_words[addr + 1u] &&
            cells.grid_words[b + 2u] == cells.grid_words[addr + 2u] &&
            dot(normal_b, site.normal) > 0.98f &&
            abs(dot(offset_b - site.offset, normal_b + site.normal)) < 0.055f) {
          float3 sample_b = float3(unpackHalf2x16(cells.grid_words[b + 5u]),
                                   unpackHalf2x16(cells.grid_words[b + 6u]).x);
          float y_b = dot(sample_b, luma);
          rgb = (rgb + sample_b) * 0.5f;
          y = (y + y_b) * 0.5f;
          m2 = (m2 + y_b * y_b) * 0.5f;
        }
      }
    }
    float3 L = ddgi::oct_decode(unpackSnorm2x16(cells.grid_words[addr + 9u]));
    /* First-order real SH, Cartesian basis. Divide by the cosine PDF.
     * Limit grazing weights to bound variance. DC stays anchored to the
     * measured RGB irradiance rather than fitting a second DC estimate. */
    /* Three per-channel L1 vectors, normalized to DC. The bounded PDF
     * makes their components fit snorm8. The final byte stores fade. */
    float3 basis = L * (0.08f / max(0.08f, dot(site.normal, L)));
    float3 red = basis * rgb.r;
    float3 green = basis * rgb.g;
    float3 blue = basis * rgb.b;
    bool directional = (cells.grid_flags & HWRT_PATH_DIRECTION) != 0;
    uint count = 0u;
    uint fade = 0u;
    if (age > 0 && age <= (responsive ? 1 : 5) && (cells.grid_words[base + 3u] & 65535u) != 0u &&
        cells.path_matches(site, base, instance, material)) {
      count = min(cells.grid_words[base + 3u] & 65535u, responsive ? 3u : 31u);
      float3 old = float3(unpackHalf2x16(cells.grid_words[base + 6u]),
                          unpackHalf2x16(cells.grid_words[base + 7u]).x);
      float old_y = dot(old, luma);
      float old_m2 = uintBitsToFloat(cells.grid_words[base + 8u]);
      fade = y < old_y * 0.5f ? (cells.grid_words[base + 15u] >> 24u) + 1u : 0u;
      if (fade >= (responsive ? 2u : 8u)) {
        count = 0u;
        fade = 0u;
        event_add(45u, 1u);
      }
      /* Reject only extreme outliers after the estimate has support. */
      float ceiling = old_y + 10.0f * sqrt(max(0.0f, old_m2 - old_y * old_y));
      if (responsive && count >= 2u &&
          abs(y - old_y) > max(0.001f, 3.0f * sqrt(max(0.0f, old_m2 - old_y * old_y))) &&
          abs(y - old_y) > 0.5f * old_y) {
        count = 1u;
      }
      if (count >= 8u && old_y > 0.0001f && y > 8.0f * ceiling) {
        float ratio = 8.0f * ceiling / y;
        rgb *= ratio;
        m2 *= ratio * ratio;
        red *= ratio;
        green *= ratio;
        blue *= ratio;
        event_add(46u, 1u);
      }
      float alpha = float(count) / float(count + 1u);
      rgb = mix(rgb, old, alpha);
      m2 = mix(m2, old_m2, alpha);
      if (directional) {
        red = mix(red, unpackSnorm4x8(cells.grid_words[base + 13u]).xyz * old.r, alpha);
        green = mix(green, unpackSnorm4x8(cells.grid_words[base + 14u]).xyz * old.g, alpha);
        blue = mix(blue, unpackSnorm4x8(cells.grid_words[base + 15u]).xyz * old.b, alpha);
      }
    }
    if (directional) {
      cells.grid_words[base + 13u] = packSnorm4x8(float4(red / max(rgb.r, 1e-7f), 0.0f));
      cells.grid_words[base + 14u] = packSnorm4x8(float4(green / max(rgb.g, 1e-7f), 0.0f));
    }
    cells.grid_words[base] = uint(site.cell.x);
    cells.grid_words[base + 1u] = uint(site.cell.y);
    cells.grid_words[base + 2u] = uint(site.cell.z);
    cells.grid_words[base + 3u] = (uint(cells.grid_epoch) << 16u) | (count + 1u);
    cells.grid_words[base + 4u] = cells.grid_words[addr + 3u];
    cells.grid_words[base + 5u] = meta;
    cells.grid_words[base + 6u] = packHalf2x16(rgb.xy);
    cells.grid_words[base + 7u] = packHalf2x16(float2(rgb.z, 0.0f));
    cells.grid_words[base + 8u] = floatBitsToUint(m2);
    cells.grid_words[base + 9u] = instance;
    cells.grid_words[base + 10u] = material;
    uint encoded = directional ? packSnorm4x8(float4(blue / max(rgb.b, 1e-7f), 0.0f)) : 0u;
    cells.grid_words[base + 15u] = (fade << 24u) | (encoded & 0xffffffu);
    event_add(41u, 1u);
    event_add(44u, 1u);
  }

  void publish(GridSite s, uint pixel)
  {
    uint base = 0u;
    /* The tag only arbitrates the transient list. All reads still compare the
     * complete world-space address and plane. A full run drops the update. */
    for (uint probe = 0u; probe < 4u; probe++) {
      base = HWRT_GRID_SLOT_WORDS * ((s.slot + probe) & uint(cells.grid_slots - 1));
      uint resident = atomicCompSwap(cells.grid_words[base + 3u], 0u, s.key);
      if (resident == 0u || resident == s.key) {
        break;
      }
      if (probe == 3u) {
        event_add(13u, 1u);
        return;
      }
    }
    uint old = atomicExchange(cells.grid_words[base + 10u], pixel + 1u);
    cells.grid_words[cells.links() + pixel] = old;
    atomicMax(cells.grid_words[base + 11u], (pixel ^ (uint(cells.grid_epoch) * 2654435761u >> 9u)) + 1u);
  }
};


/* A 16-draw block receives an independent random translation for each MIS
 * proposal. Every pixel has a uniform marginal. The lattice covers all 16
 * 1D bins in both dimensions. Only the first scheme is a 4x4 digital net.
 * Nearby cells may be integrated together by the receiver filter. For modes
 * 4 and 5 the spatial shifts place their low order harmonics out of phase.
 * No shift depends on the observed flux or changes a proposal's PDF. */
float2 gi_net(uint2 pixel, uint seq, uint domain, int net)
{
  uint block = ((seq - 1u) & 65535u) >> 4u;
  uint key = block * 191u + domain;
  uint2 tile = pixel;
  float2 offset = float2(0.0f);
  if (net >= 4) {
    /* Perturb tile boundaries once per block to avoid locked seams. */
    uint salt = hash_uint(key ^ 0xd1342543u);
    uint2 pos = pixel + (uint2(salt, salt >> 8u) & uint2(7u));
    tile = pos >> uint2(3u);
    uint2 shifts = pos.x * uint2(19u, 121u) + pos.y * uint2(103u, 179u);
    offset = float2(shifts & uint2(255u)) * (1.0f / 256.0f);
    if (net == 5) {
      uint r = hash_uint3(pixel.x, pixel.y, key ^ 0xf4a5803bu);
      offset += float2(uint2(r, r >> 8u) & uint2(255u)) * (1.0f / 4096.0f);
    }
  }
  float2 shift = float2(hash_uint3_to_float(tile.x, tile.y, key ^ 0x31a8d31bu),
                        hash_uint3_to_float(tile.y, tile.x, key ^ 0x4051337du)) + offset;
  uint index = (seq - 1u) & 15u;
  if (net >= 2) {
    uint2 step = net == 3 ? uint2(5u, 3u) : uint2(5u, 7u);
    uint2 lattice = (step * index) & uint2(15u);
    return fract(shift + float2(lattice) * (1.0f / 16.0f));
  }
  uint x = ((index & 1u) << 1u) | ((index >> 2u) & 1u);
  uint y = (index & 2u) | (index >> 3u);
  uint2 bins = uint2(x * 4u + ((y + x * 2u) & 3u), y * 4u + ((3u * x + y) & 3u));
  return fract(shift + float2(bins) * (1.0f / 16.0f));
}

/* Keep all observation and fast-mode directions on the uncached sequence.
 * With a full primary budget, the two transposed interleaved gradients
 * stratify adjacent cells before they are combined in world space. */
float2 grid_sample(uint2 pixel, uint seq, int j, int count, int flags)
{
  if ((flags & HWRT_GRID_VARIANCE) != 0) {
    /* Continue the original two-ray sequence in disjoint chunks, even when
     * the adaptive count changes between film samples (at most six pairs). */
    uint block = seq > 0u ? (seq - 1u) >> 5u : 0u;
    uint index = seq + 32u * (uint(j / 2) + 5u * block);
    return diffuse_sample(pixel, index, j & 1, 2);
  }
  if ((flags & HWRT_GRID_INTERLEAVED) != 0) {
    float2 scramble = float2(random::interleaved_gradient(float2(pixel), 0.0f, 0.0f),
                             random::interleaved_gradient(float2(pixel.yx), 0.0f, 0.0f));
    float2 step = float2(0.754877666f, 0.569840296f);
    return fract(scramble + step * float(seq) + random::hammersley_2d(j, count));
  }
  return diffuse_sample(pixel, seq, j, count);
}

int select_receiver(const ::gbuffer::Reader &reader,
                    int2 cell,
                    int2 extent,
                    int scale,
                    int sequence,
                    int2 &p,
                    float3 &N)
{
  int2 start = cell * scale;
  p = start;
  int code = 0;
  N = float3(0.0f);
  /* Stratify within the 2x2 cell, but do not throw away a thin diffuse receiver
   * when the other three pixels are sky, chrome or transmission. */
  /* First choice is a bijection of the four draws. Scramble both the start
   * and the order of the other three sites, per cell and per four-draw block.
   * The same routine runs in all three passes, including partial border cells. */
  bool permute = scale == 2 && (sequence & 65536) != 0;
  uint key = permute ? hash_uint3(uint(cell.x), uint(cell.y),
                                 (uint(sequence) >> 2u) ^ 0xa0761d65u) : 0u;
  for (int j = 0; j < scale * scale; j++) {
    int phase = (sequence + j) & (scale * scale - 1);
    if (permute) {
      int first = (sequence & 3) ^ int(key & 3u);
      int stride = (key & 4u) != 0u ? 1 : 2;
      phase = j == 0 ? first :
              first ^ (1 + ((j - 1) * stride + int((key >> 3u) % 3u)) % 3);
    }
    p = start + int2(phase & 1, phase >> 1);
    if (all(lessThan(p, extent))) {
      N = diffuse_normal(reader, p);
      if (dot(N, N) > 0.25f) {
        code = phase + 1;
        break;
      }
    }
  }
  return code;
}

struct GridClassify {
  [[sampler(1)]] sampler2DDepth budget_depth_tx;
  [[push_constant]] const int budget_scale;
  [[push_constant]] const int budget_sequence;
  [[shared]] uint histogram[4];
};

/* Bin each primary receiver before consuming any radiance from this sample.
 * Reuse transient link storage until the trace overwrites it. The four bin
 * counts are reduced in shared memory and never read back by the host. */
[[compute, local_size(8, 8)]]
void grid_classify([[resource_table]] PrimaryGrid &grid,
                   [[resource_table]] GridClassify &srt,
                   [[resource_table]] const draw::View &views,
                   [[resource_table]] const ::gbuffer::Reader &reader,
                   [[global_invocation_id]] const uint3 gid,
                   [[local_invocation_id]] const uint3 lid)
{
  int lane = int(lid.y * 8u + lid.x);
  if (lane < 4) {
    srt.histogram[lane] = 0u;
  }
  barrier();
  int scale = srt.budget_scale;
  int2 cell = int2(gid.xy);
  int2 extent = textureSize(srt.budget_depth_tx, 0);
  int2 low = (extent + int2(scale - 1)) / scale;
  int2 p = int2(0);
  float3 N = float3(0.0f);
  if (all(lessThan(cell, low)) &&
      select_receiver(reader, cell, extent, scale, srt.budget_sequence, p, N) > 0) {
    const ViewMatrices view = views.get(0);
    float2 uv = (float2(p) + 0.5f) / float2(extent);
    float depth = reverse_z::read(texelFetch(srt.budget_depth_tx, p, 0).r);
    float3 P = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, p, uv, depth);
    float footprint = 2.0f / max(abs(view.winmat[0][0]) * float(extent.x), 1e-5f);
    if (view.is_perspective()) {
      footprint *= -view.depth_screen_to_view(depth);
    }
    float3 quantized = ddgi::oct_decode(unpackHalf2x16(packHalf2x16(ddgi::oct_encode(N))));
    GridSite site = grid.cells.locate(P, quantized, footprint, grid.cells.grid_epoch - 1);
    float4 estimate = float4(0.0f);
    float support = 0.0f;
    bool known = grid.cells.lookup(site, grid.cells.grid_epoch - 1, estimate, support);
    uint bucket = !known ? 3u : support < 0.45f ? 2u : support < 0.72f ? 1u : 0u;
    uint link = grid.cells.links() + uint(cell.y * low.x + cell.x);
    grid.cells.grid_words[link] = bucket;
    atomicAdd(srt.histogram[bucket], 1u);
  }
  barrier();
  if (lane < 4 && srt.histogram[lane] > 0u) {
    atomicAdd(grid.grid_counts[16u + uint(lane)], srt.histogram[lane]);
  }
}

/* Allocate a deterministic integer budget per support class. One eighth
 * ray per primary is reserved for exact repairs. Both passes use the same
 * histogram, so total traced rays never exceed (2 * base + 1) * receivers. */
int primary_budget([[resource_table]] PrimaryGrid &grid, uint pixel, int base, bool repair)
{
  uint n0 = grid.grid_counts[16u];
  uint n1 = grid.grid_counts[17u];
  uint n2 = grid.grid_counts[18u];
  uint n3 = grid.grid_counts[19u];
  uint total = n0 + n1 + n2 + n3;
  uint cap = uint(2 * base + 1);
  uint b0 = uint(base + 1);
  uint available = (cap - b0) * total - total / 8u;
  uint high = 12u;
  uint b3 = min(high - b0, available / max(1u, n3));
  available -= b3 * n3;
  uint b2 = min(4u, available / max(1u, n2));
  available -= b2 * n2;
  uint b1 = min(2u, available / max(1u, n1));
  available -= b1 * n1;
  if (repair) {
    uint holes = grid.grid_counts[20u];
    return int(min(high, cap + (available + total / 8u) / max(1u, holes)));
  }
  uint bucket = grid.cells.grid_words[grid.cells.links() + pixel];
  return int(b0 + (bucket == 3u ? b3 : bucket == 2u ? b2 : bucket == 1u ? b1 : 0u));
}

/* Equal-area cells in (azimuth, z). Store inclusive row CDFs followed by
 * their marginal. Evaluate the PDF from the same rounded intervals used by
 * inversion, including zero-width cells. The cosine arm always has support. */
struct SkyBuild {
  /* Slot 6 belongs to the 3D volume probe bound in reflection dispatches.
   * This compute pass uses no raster shadow tilemap, leaving slot 4 free. */
  [[sampler(4)]] samplerCube hit_environment_tx;
  [[storage(8, read_write)]] float (&sky_cdf)[];
  [[push_constant]] const float sky_sun_limit;
  [[push_constant]] const int sky_step;

  int quantile_bound(int start, int n, float target) const
  {
    int a = 0, b = n - 1;
    while (a < b) {
      int mid = (a + b) / 2;
      if (sky_cdf[start + mid] <= target) {
        a = mid + 1;
      }
      else {
        b = mid;
      }
    }
    return a;
  }
};

float3 sky_direction(float2 uv)
{
  float z = 2.0f * uv.y - 1.0f;
  float phi = (uv.x - 0.5f) * (2.0f * M_PI);
  return float3(float2(cos(phi), sin(phi)) * sqrt(max(0.0f, 1.0f - z * z)), z);
}

[[compute, local_size(32, 1, 1)]]
void sky_build([[resource_table]] SkyBuild &srt,
               [[global_invocation_id]] const uint3 gid)
{
  int row = int(gid.x);
  float sum = 0.0f;
  if (srt.sky_step == 2) {
    /* Two inclusive integer bounds per equal-probability interval. This
     * narrows the original inverse CDF without changing its probabilities
     * or converting blue-noise samples to a discrete alias distribution. */
    int group = row / 64;
    int start = group * 256;
    int n = group == 128 ? 128 : 256;
    float total = srt.sky_cdf[start + n - 1];
    float left = float(row & 63) * (1.0f / 64.0f);
    int lo = srt.quantile_bound(start, n, left * total);
    int hi = srt.quantile_bound(start, n, (left + 1.0f / 64.0f) * total);
    srt.sky_cdf[33025 + row] = float(lo | (hi << 8));
    return;
  }
  if (srt.sky_step == 1) {
    if (row == 0) {
      float peak = 0.0f;
      for (int j = 0; j < 128; j++) {
        sum += srt.sky_cdf[j * 256 + 255];
        peak = max(peak, srt.sky_cdf[32896 + j]);
        srt.sky_cdf[32768 + j] = sum;
      }
      srt.sky_cdf[33024] = sum > 0.0f ? (peak / sum) * 32768.0f : 32768.0f;
    }
    return;
  }
  float peak = 0.0f;
  for (int x = 0; x < 256; x++) {
    float2 uv = (float2(x, row) + 0.5f) / float2(256.0f, 128.0f);
    float3 rgb = textureLod(srt.hit_environment_tx, sky_direction(uv), 0.0f).rgb;
    rgb = residual_sky(rgb, srt.sky_sun_limit);
    float w = dot(abs(rgb), float3(0.2126f, 0.7152f, 0.0722f));
    float mass = (w > 0.0f && w < 1.0e30f) ? w : 0.0f;
    sum += mass;
    peak = max(peak, mass);
    srt.sky_cdf[row * 256 + x] = sum;
  }
  srt.sky_cdf[32896 + row] = peak;
}

struct SkySampler {
  [[storage(8, read)]] const float (&sky_cdf)[];
  [[push_constant]] const int sky_mode;

  int invert(int start, int n, float &xi, float &probability) const
  {
    float total = sky_cdf[start + n - 1];
    float u = clamp(xi, 0.0f, 0.99999988f);
    float target = u * total;
    int lo = 0;
    int hi = n - 1;
    if ((sky_mode & 4) != 0) {
      int bounds = int(sky_cdf[33025 + (start / 256) * 64 + int(u * 64.0f)]);
      lo = bounds & 255;
      hi = bounds >> 8;
    }
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (sky_cdf[start + mid] <= target) {
        lo = mid + 1;
      }
      else {
        hi = mid;
      }
    }
    float a = lo == 0 ? 0.0f : sky_cdf[start + lo - 1];
    float span = sky_cdf[start + lo] - a;
    probability = total > 0.0f ? span / total : 0.0f;
    xi = clamp((target - a) / max(1.0e-35f, span), 0.0f, 0.99999988f);
    return lo;
  }

  float4 draw(float2 u) const
  {
    float x = u.x, dx = 0.0f;
    float y = u.y, dy = 0.0f;
    int j = invert(32768, 128, y, dy);
    int i = invert(j * 256, 256, x, dx);
    float3 d = sky_direction((float2(i, j) + float2(x, y)) / float2(256.0f, 128.0f));
    return float4(d, dy * dx * (8192.0f / M_PI));
  }

  float pdf(float3 d) const
  {
    float phi = dot(d.xy, d.xy) > 0.0f ? atan(d.y, d.x) : 0.0f;
    int i = clamp(int((phi / (2.0f * M_PI) + 0.5f) * 256.0f), 0, 255);
    int j = clamp(int((d.z + 1.0f) * 64.0f), 0, 127);
    int k = j * 256 + i;
    float row = sky_cdf[j * 256 + 255];
    float dy = sky_cdf[32768 + j] - (j == 0 ? 0.0f : sky_cdf[32767 + j]);
    float dx = sky_cdf[k] - (i == 0 ? 0.0f : sky_cdf[k - 1]);
    return row > 0.0f ? (dy / sky_cdf[32895]) * (dx / row) * (8192.0f / M_PI) : 0.0f;
  }
};

/* A queue entry owns the complete candidate range for one receiver.
 * Cell, global sequence and loop index reconstruct every RNG dimension. */
struct ReceiverQueue {
  [[shared]] uint coverage_bits[2];
  [[shared]] uint tile_base;
  [[push_constant]] const int gi_bank;
  [[storage(9, read_write)]] uint (&receiver_cmd)[];
  [[storage(10, write)]] uint (&receivers)[];
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray gi_raw_img;
  [[push_constant]] const int2 gi_extent;
  [[push_constant]] const int gi_scale;
  [[push_constant]] const int gi_sequence;
};

[[compute, local_size(8, 8)]]
void queue_receivers([[resource_table]] ReceiverQueue &srt,
                     [[resource_table]] const ::gbuffer::Reader &reader,
                     [[global_invocation_id]] const uint3 gid)
{
  int2 cell = int2(gid.xy);
  int2 size = imageSize(srt.gi_raw_img).xy;
  /* All lanes participate in all barriers, even on an odd final tile. */
  uint lane = (gid.y & 7u) * 8u + (gid.x & 7u);
  if (lane < 2u) {
    srt.coverage_bits[lane] = 0u;
  }
  barrier();
  int2 p = int2(0);
  float3 N = float3(0.0f);
  bool inside = all(lessThan(cell, size));
  bool live = false;
  uint bit = 1u << (lane & 31u);
  if (inside) {
    live = select_receiver(reader, cell, srt.gi_extent, srt.gi_scale, srt.gi_sequence, p, N) != 0;
    if (live) {
      atomicOr(srt.coverage_bits[lane >> 5u], bit);
    }
    else {
      if (srt.gi_bank != 0) {
        srt.receivers[uint(srt.gi_bank) + uint(cell.y * size.x + cell.x) * HWRT_GI_RECORD + 11u] = 0u;
      }
      imageStore(srt.gi_raw_img, int3(cell, 0), float4(0.0f));
      imageStore(srt.gi_raw_img, int3(cell, 1), float4(0.0f));
    }
  }
  barrier();
  uint first = uint(bitCount(srt.coverage_bits[0]));
  uint total = first + uint(bitCount(srt.coverage_bits[1]));
  if (lane == 0u && total != 0u) {
    uint start = atomicAdd(srt.receiver_cmd[3], total);
    srt.tile_base = start;
    atomicMax(srt.receiver_cmd[0], (start + total + 63u) / 64u);
    if (start == 0u) {
      atomicExchange(srt.receiver_cmd[1], 1u);
      atomicExchange(srt.receiver_cmd[2], 1u);
    }
  }
  barrier();
  if (!live) {
    return;
  }
  uint rank = lane;
  if (total != 64u) {
    rank = uint(bitCount(srt.coverage_bits[lane >> 5u] & (bit - 1u))) +
           (lane >= 32u ? first : 0u);
  }
  int2 phase = p - cell * srt.gi_scale;
  srt.receivers[srt.tile_base + rank] = (uint(cell.y * size.x + cell.x) << 2u) |
                                        uint(phase.y * 2 + phase.x);
}

/* Area-density ratio p_other(y)/p_source(y). Lambert kernels have a common
 * factor 1/pi. A hidden target has zero support, not half the source weight. */
float cross_ratio(float3 src, float3 Ns, float3 other, float3 No, PathVertex y)
{
  float3 a = y.point - src;
  float3 b = y.point - other;
  float a2 = dot(a, a);
  float b2 = dot(b, b);
  if (min(a2, b2) < 1.0e-10f) {
    return 0.0f;
  }
  float pa = max(0.0f, dot(Ns, a)) * max(0.0f, -dot(y.geometric, a)) / square(a2);
  float pb = max(0.0f, dot(No, b)) * max(0.0f, -dot(y.geometric, b)) / square(b2);
  return pa > 0.0f ? pb / pa : 0.0f;
}

bool reverse_support(const ddgi::RayTrace &scene, float3 P, float3 N,
                     PathVertex y, float limit)
{
  float bias = ddgi::surface_bias(P, N, 0.0f);
  float3 origin = P + N * bias;
  float3 delta = y.point - origin;
  float len = length(delta);
  if (len <= bias || len > limit) {
    return false;
  }
  rayQuery q;
  rayQueryInitialize(q, scene.scene_as, scene.query_flags(0u), 0x01u, origin,
                     bias * 0.5f, delta / len, len + bias * 2.0f);
  while (rayQueryProceed(q)) {
    if (scene.accept(rayQueryGetIntersectionInstanceId(q, false),
                     rayQueryGetIntersectionPrimitiveIndex(q, false),
                     rayQueryGetIntersectionBarycentrics(q, false),
                     rayQueryGetIntersectionFrontFace(q, false), false))
    {
      rayQueryConfirmIntersection(q);
    }
  }
  if (rayQueryGetIntersectionType(q, true) == gpu_RayQueryCommittedIntersectionNone) {
    return false;
  }
  return rayQueryGetIntersectionInstanceId(q, true) == y.instance &&
         rayQueryGetIntersectionPrimitiveIndex(q, true) == y.primitive &&
         abs(rayQueryGetIntersectionT(q, true) - len) <= 2.0f * bias;
}

/* Project on the *sampled* upper hemisphere, zero outside. Input is already
 * weighted by the Lambert kernel, any MIS balance and the sampling density.
 * Mode one stores a contribution moment, mode two uses orthonormal real SH
 * in Cartesian (x,y,z,DC) order. No exposure or albedo enters the projection. */
float4 gi_project(float3 incident, float3 N, float3 L, bool sh)
{
  float y = dot(incident, float3(0.2722f, 0.6741f, 0.0537f));
  if (!sh) {
    return float4(L, 1.0f) * y;
  }
  float cosine_pdf = max(0.0f, dot(N, L)) / M_PI;
  if (!(cosine_pdf > 1.0e-10f)) {
    return float4(0.0f);
  }
  return float4(L * 0.488602512f, 0.282094792f) * (y / cosine_pdf);
}

/* Drop an unrepresentable direction sample rather than clipping individual
 * coefficients and fabricating a normal response. The RGB estimate survives. */
float4 gi_projection_pack(float4 v)
{
  return all(lessThanEqual(abs(v), float4(65000.0f))) && v.w > 0.0f ? v : float4(0.0f);
}

/* Preserve the short prefix when the frame budget changes. Over 16 draws
 * and 4 directions these two generators visit 64 unique 2D cells. Shift
 * independently in the original cosine and environment CDF domains. */
float2 film_stratum(sampler2DArray noise_tx, int2 cell, uint seq, int sample_id, uint domain,
                    int scheme, uint scramble)
{
  uint i = (seq - 1u) & 65535u;
  uint key = hash_uint(domain ^ ((i >> 4u) * 0x9e3779b9u) ^ (scheme > 1 ? scramble : 0u));
  int2 coord = (cell + int2(int(key & 63u), int((key >> 8u) & 63u))) & int2(63);
  float2 u = texelFetch(noise_tx, int3(coord, UTIL_BLUE_NOISE_LAYER), 0).rg;
  if (scheme == 3) {
    /* 8 fixed coverage projections x 3 cosine directions. The 24 indices
     * visit both radial and angular strata exactly once. Keep the optional
     * fourth isolated-surface repair off the primary lattice. */
    uint idx = (5u * (i & 7u) + 8u * uint(sample_id)) % 24u;
    float2 delta = float2(idx, (idx * 7u) % 24u) * (1.0f / 24.0f);
    return fract(u + delta + (sample_id == 3 ? float2(0.4375f, 0.5625f) : float2(0.0f)));
  }
  if (scheme == 2) {
    /* Prefix-preserving: the same primary sample is used for every quota.
     * First two azimuths oppose, four form a cross. Odd strides visit all
     * 64 strata over each 16-draw block with full quota. */
    uint j = uint(sample_id);
    uint rank = ((j & 1u) << 1u) | (j >> 1u);
    uint2 lattice = uint2(21u, 13u) * (i & 15u) + uint2(16u, 48u) * rank;
    return fract(u + float2(lattice & uint2(63u)) * (1.0f / 64.0f));
  }
  float2 r = float2(22.0f, 8.0f) * float(i & 15u) + float2(16.0f, 32.0f) * float(sample_id);
  return fract(u + r * (1.0f / 64.0f));
}

struct DiffuseTrace {
  [[specialization_constant(true)]] bool gi_object_lights;
  [[specialization_constant(false)]] bool gi_simple_paths;
  [[resource_table]] SkySampler sky;
  [[storage(4, read)]] const uint4 (&u_receivers)[];
  [[storage(5, read)]] const float4 (&gi_inputs)[];
  [[storage(16, read)]] const float4 (&gi_emitters)[];
  [[sampler(15)]] sampler2D gi_motion_tx;
  [[sampler(16)]] sampler2DArray gi_noise_tx;
  [[sampler(5)]] usampler2D gi_links_tx;

  float2 previous_uv(int2 p, float3 P, int2 size_px)
  {
    float4 clip = gi_inputs[0] * P.x + gi_inputs[1] * P.y + gi_inputs[2] * P.z + gi_inputs[3];
    if (clip.w <= 1.0e-8f) {
      return float2(-1.0f);
    }
    if (all(equal(textureSize(gi_motion_tx, 0), size_px))) {
      float4 v = texelFetch(gi_motion_tx, p, 0);
      if (v.x != VELOCITY_INVALID) {
        return (float2(p) + 0.5f) / float2(size_px) + velocity::unpack(v).xy;
      }
    }
    return clip.xy * (0.5f / clip.w) + 0.5f;
  }

  /* Invert the quantized CDF. Use its actual increments for both PDFs,
   * including zero-mass bins caused by float precision. */
  int draw_emitter(float xi, int n)
  {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (gi_emitters[3 * mid].w <= xi) {
        lo = mid + 1;
      }
      else {
        hi = mid;
      }
    }
    return min(lo, n - 1);
  }

  int emitter_index(uint instance_id, uint prim, int n)
  {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      uint owner = uint(gi_emitters[3 * mid + 1].w);
      uint face = uint(gi_emitters[3 * mid + 2].w);
      if (owner == instance_id && face == prim) {
        return mid;
      }
      if (owner < instance_id || (owner == instance_id && face < prim)) {
        lo = mid + 1;
      }
      else {
        hi = mid;
      }
    }
    return -1;
  }

  /* Balance in area measure, avoiding division by a grazing cosine.
   * Both techniques use the same biased receiver and triangle support. */
  float cosine_weight(int k, float3 delta, float3 N)
  {
    float3 area = 0.5f * cross(gi_emitters[3*k+1].xyz, gi_emitters[3*k+2].xyz);
    float mass = gi_emitters[3*k].w - (k == 0 ? 0.0f : gi_emitters[3*k-3].w);
    float d2 = dot(delta, delta);
    float a = max(0.0f, dot(N, delta)) * abs(dot(area, delta)) / M_PI;
    return mass <= 0.0f ? 1.0f : a / max(a + mass * d2 * d2, 1.0e-30f);
  }
  [[storage(9, read)]] const uint (&receiver_cmd)[];
  [[storage(10, read_write)]] uint (&receivers)[];

  /* M=1 cosine proposal. Store the receiver, endpoint and only the
   * first-segment term. A miss is a valid draw with zero geometry. */
  void publish(uint b, float3 P, float3 N, PathVertex v, float3 rgb, uint tag)
  {
    receivers[b] = floatBitsToUint(P.x);
    receivers[b + 1u] = floatBitsToUint(P.y);
    receivers[b + 2u] = floatBitsToUint(P.z);
    receivers[b + 3u] = packSnorm2x16(ddgi::oct_encode(N));
    if (v.local_hit) {
      receivers[b + 4u] = floatBitsToUint(v.point.x);
      receivers[b + 5u] = floatBitsToUint(v.point.y);
      receivers[b + 6u] = floatBitsToUint(v.point.z);
      receivers[b + 7u] = packSnorm2x16(ddgi::oct_encode(v.geometric));
      receivers[b + 8u] = v.instance;
      receivers[b + 9u] = v.primitive;
      receivers[b + 10u] = packHalf2x16(rgb.xy);
      receivers[b + 11u] = packHalf2x16(float2(rgb.z, 0.0f)) | 0x20000u | (tag << 18u);
    }
    else {
      receivers[b + 11u] = 0x10000u | (tag << 18u);
    }
  }

  void endpoint(uint b, PathVertex &v)
  {
    v.local_hit = (receivers[b + 11u] & 0x20000u) != 0u;
    if (v.local_hit) {
      v.point = float3(uintBitsToFloat(receivers[b + 4u]), uintBitsToFloat(receivers[b + 5u]),
                       uintBitsToFloat(receivers[b + 6u]));
      v.geometric = ddgi::oct_decode(unpackSnorm2x16(receivers[b + 7u]));
      v.instance = receivers[b + 8u];
      v.primitive = receivers[b + 9u];
    }
  }
  [[push_constant]] const bool queued;
  [[resource_table]] HitMaps maps;
  [[sampler(6)]] sampler2DArray gi_support_tx;
  [[sampler(1)]] sampler2DDepth gi_depth_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2DArray gi_raw_img;
  [[push_constant]] const int2 gi_extent;
  [[push_constant]] const int gi_scale;
  [[push_constant]] const int gi_count;
  [[push_constant]] const int gi_lights;
  [[push_constant]] const int gi_sequence;
  [[push_constant]] const float gi_distance;
  [[push_constant]] const float gi_clamp;
  [[push_constant]] const bool gi_textured;
  [[push_constant]] const bool gi_repair;
  [[push_constant]] const bool gi_adaptive;
  [[push_constant]] const int gi_group;
  [[push_constant]] const int gi_subsequence;
};

[[compute, local_size(8, 8)]]
void gi_trace([[resource_table]] DiffuseTrace &srt,
              [[resource_table]] PrimaryGrid &grid,
              [[resource_table]] const ddgi::RayTrace &scene,
              [[resource_table]] const LightprobeSphereRenderData &spheres,
              [[resource_table]] const draw::View &views,
              [[resource_table]] const ::gbuffer::Reader &reader,
              [[global_invocation_id]] const uint3 global_id)
{
  int2 cell = int2(global_id.xy);
  int2 receiver_pixel = int2(0);
  if (srt.queued) {
    uint lane = (global_id.y & 7u) * 8u + (global_id.x & 7u);
    int width = imageSize(srt.gi_raw_img).x;
    if (srt.gi_repair && global_id.y >= 8u) {
      /* Rows 1..N are a complete, lossless spill mask. Only overflow pixels
       * set a bit. No alias with the compact first row, no second shading. */
      uint columns = (uint(width) + 7u) / 8u;
      uint block = (global_id.y / 8u - 1u) * columns + global_id.x / 8u;
      uint address = columns * 64u + 2u * block + (lane >> 5u);
      if ((srt.receivers[address] & (1u << (lane & 31u))) == 0u) {
        return;
      }
      cell.y -= 8;
      receiver_pixel = cell;
    }
    else {
      uint id = (global_id.x / 8u) * 64u + lane;
      if (id >= srt.receiver_cmd[3]) {
        return;
      }
      uint entry = srt.receivers[id];
      int cell_index = int(entry >> 2u);
      cell = int2(cell_index % width, cell_index / width);
      receiver_pixel = cell * srt.gi_scale + int2(int(entry & 1u), int((entry >> 1u) & 1u));
    }
  }
  int policy = grid.cells.grid_flags;
  /* The compact two-segment variant has no reconnection, emissive-light
   * sampler or deep path. The driver can remove their query state without
   * changing the shared descriptor layout, work queue or ray count. */
  if (srt.gi_simple_paths) {
    policy &= ~(HWRT_GI_RESAMPLE | HWRT_GI_STORE | HWRT_PATH_THREE | HWRT_PATH_FOUR |
                HWRT_PATH_RECURSIVE | HWRT_PATH_SUPPORT | HWRT_PATH_DEPTH | HWRT_SCREEN_AUDIT);
  }
  int scene_lights = srt.gi_object_lights ? srt.gi_lights : 0;
  const bool l1 = (policy & HWRT_GI_L1) != 0;
  const bool segment_site = (policy & HWRT_GI_SEGMENT) != 0 &&
                            (policy & HWRT_PATH_UPDATE) == 0 && !srt.gi_repair;
  const bool project = imageSize(srt.gi_raw_img).z > (segment_site ? 3 : 2) &&
                       (policy & HWRT_PATH_UPDATE) == 0 && !srt.gi_repair;
  bool update_path = (policy & HWRT_PATH_UPDATE) != 0;
  bool extend = (policy & (HWRT_PATH | HWRT_PATH_REFERENCE)) != 0;
  uint record_id = 0u;
  if (update_path) {
    int2 size = imageSize(srt.gi_raw_img).xy;
    int2 tiles = (size + int2(3)) / 4;
    if (any(greaterThanEqual(cell, tiles))) {
      return;
    }
    record_id = uint(cell.y * tiles.x + cell.x);
    uint pick = (record_id * 13u + (record_id >> 5u) + uint(grid.cells.grid_epoch) * 7u) & 15u;
    cell = cell * 4 + int2(int(pick & 3u), int(pick >> 2u));
  }
  if (any(greaterThanEqual(cell, imageSize(srt.gi_raw_img).xy))) {
    return;
  }
  /* Negative values are non-diffuse pixels. The resolve marks only unsupported
   * diffuse receivers with zero, so glossy silhouettes never pay for a ray. */
  if (srt.gi_repair && !srt.queued && imageLoad(srt.gi_raw_img, int3(cell, 1)).w != 0.0f) {
    return;
  }
  int scale = srt.gi_scale;
  int2 p = int2(0);
  float3 N = float3(0.0f);
  int code = 0;
  if (srt.queued) {
    p = receiver_pixel;
    N = diffuse_normal(reader, p);
    int2 phase = p - cell * scale;
    code = 1 + phase.x + phase.y * 2;
  }
  else {
    int receiver_sequence = (srt.gi_sequence & (1 << 30)) != 0 ?
                                (((srt.gi_sequence >> 16) & 16383) | 65536) :
                                srt.gi_sequence;
    code = select_receiver(reader, cell, srt.gi_extent, scale, receiver_sequence, p, N);
  }
  if (code == 0) {
    if (update_path) {
      return;
    }
    imageStore(srt.gi_raw_img, int3(cell, 0), float4(0.0f));
    imageStore(srt.gi_raw_img, int3(cell, 1), float4(0.0f));
    return;
  }

  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(srt.gi_extent);
  float depth = reverse_z::read(texelFetch(srt.gi_depth_tx, p, 0).r);
  float3 P = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, p, uv, depth);
  float z = -view.depth_screen_to_view(depth);
  float footprint = 2.0f / max(abs(view.winmat[0][0]) * float(srt.gi_extent.x), 1e-5f);
  if (view.is_perspective()) {
    footprint *= z;
  }
  float4 light = float4(0.0f);
  uint ignored = 0u;
  int2 dims = imageSize(srt.gi_raw_img).xy;
  uint pixels = uint(dims.x * dims.y);
  uint bank_start = (pixels + 3u) & ~3u;
  bool odd_bank = (policy & HWRT_GI_ODD) != 0;
  uint bank_offset = bank_start + (odd_bank ? pixels * HWRT_GI_RECORD : 0u);
  uint bank_addr = bank_offset + uint(cell.y * dims.x + cell.x) * HWRT_GI_RECORD;
  /* Upper fourteen bits of the record are spare. This is a rejection
   * fingerprint only. Geometry and target visibility remain mandatory. */
  uint receiver_tag = 0u;
  if ((policy & (HWRT_GI_STORE | HWRT_GI_RESAMPLE)) != 0 && srt.gi_inputs[5].w > 0.0f) {
    ::gbuffer::Header hdr = reader.read_header(p);
    uint id = hdr.use_object_id() ? reader.read_object_id(p) : 0u;
    if (srt.gi_inputs[6].y > 0.0f && id > 0u && id < srt.u_receivers[0].x) {
      uint2 key = srt.u_receivers[id].xy;
      if (key.x != 0u) {
        receiver_tag = 1u + hash_uint3(key.x, key.y, hdr.raw() & 4095u) % 16383u;
      }
    }
  }
  if ((policy & HWRT_GI_RESAMPLE) != 0) {
    /* Select the proposal family independently of its endpoint or energy.
     * Never feed selected paths into history or SHaRC training. */
    uint seq = uint(srt.gi_sequence & 65535);
    uint3 seed = uint3(uint2(cell), seq * 65537u);
    bool use_history = (policy & HWRT_GI_PREVIOUS) != 0 &&
                       ((cell.x + cell.y + int(seq)) & 1) == 0;
    int2 neighbor = use_history ? cell :
        cell + int2(((cell.x + int(seq)) & 1) == 0 ? 1 : -1, 0);
    if (srt.gi_inputs[5].w > 0.0f) {
      /* Bound the extra visibility work independently of this sample's
       * brightness. Skipped pairs retain the original cosine estimate. */
      uint phase = (uint(cell.x) + 3u * uint(cell.y) + (seq >> 1u)) & 3u;
      if (phase < 2u) {
        grid.event_add(78u, 1u);
        return;
      }
      if (receiver_tag == 0u && use_history) {
        /* A draw index is not a persistent identity across frames. */
        use_history = false;
      }
      if (use_history) {
        float2 prev_uv = srt.previous_uv(p, P, srt.gi_extent);
        if (!all(greaterThanEqual(prev_uv, float2(0.0f))) ||
            !all(lessThan(prev_uv, float2(1.0f)))) {
          grid.event_add(78u, 1u);
          return;
        }
        neighbor = int2(prev_uv * float2(srt.gi_extent)) / scale;
      }
      else {
        int2 axis = (seq & 2u) == 0u ? int2(1, 0) : int2(0, 1);
        neighbor = cell + axis * (phase == 2u ? -1 : 1);
      }
    }
    if (any(lessThan(neighbor, int2(0))) || any(greaterThanEqual(neighbor, dims))) {
      return;
    }
    uint other_offset = use_history ? bank_start + (odd_bank ? 0u : pixels * HWRT_GI_RECORD) :
                                      bank_offset;
    uint other_addr = other_offset + uint(neighbor.y * dims.x + neighbor.x) * HWRT_GI_RECORD;
    uint stamp = srt.receivers[other_addr + 11u];
    if (stamp == 0u || (stamp >> 18u) != receiver_tag) {
      grid.event_add(78u, 1u);
      return;
    }
    float3 Q = float3(uintBitsToFloat(srt.receivers[other_addr]),
                      uintBitsToFloat(srt.receivers[other_addr + 1u]),
                      uintBitsToFloat(srt.receivers[other_addr + 2u]));
    float3 Nn = ddgi::oct_decode(unpackSnorm2x16(srt.receivers[other_addr + 3u]));
    if (dot(Nn, N) > 0.975f && distance_squared(P, Q) < square(6.0f * footprint) &&
        abs(dot(Q - P, N)) < max(0.0001f, footprint * 0.2f)) {
      if (use_history) {
        grid.event_add(61u, 1u);
      }
      PathVertex v;
      srt.endpoint(bank_addr, v);
      float3 local_rgb = float3(0.0f);
      if (v.local_hit) {
        local_rgb = float3(unpackHalf2x16(srt.receivers[bank_addr + 10u]),
                           unpackHalf2x16(srt.receivers[bank_addr + 11u]).x);
      }
      grid.event_add(57u, 1u);
      float3 center = float3(0.0f);
      if (v.local_hit) {
        float ratio = cross_ratio(P, N, Q, Nn, v);
        grid.event_add(76u, ratio > 0.0f ? 1u : 0u);
        if (ratio > 0.0f && !reverse_support(scene, Q, Nn, v, srt.gi_distance)) {
          ratio = 0.0f;
        }
        center = local_rgb / (1.0f + ratio);
      }
      PathVertex source;
      srt.endpoint(other_addr, source);
      float3 shifted = float3(0.0f);
      float3 shifted_dir = N;
      if (source.local_hit) {
        float ratio = cross_ratio(Q, Nn, P, N, source);
        float bias = ddgi::surface_bias(P, N, 0.0f);
        float3 delta = source.point - (P + N * bias);
        if (ratio > 0.0f && length(delta) > bias && length(delta) <= srt.gi_distance) {
          PathVertex dst;
          grid.event_add(77u, 1u);
          float4 lit = trace_gi_hit(scene, srt.maps, spheres, scene_lights, srt.gi_textured,
              P, N, normalize(delta), srt.gi_distance, srt.gi_clamp, footprint,
              seed + uint3(97u, 193u, 389u), ignored, dst, int(srt.gi_inputs[5].y), false);
          if (dst.local_hit && dst.instance == source.instance &&
              dst.primitive == source.primitive &&
              distance_squared(dst.point, source.point) <= square(2.0f * bias)) {
            shifted = lit.rgb * (ratio / (1.0f + ratio));
            shifted_dir = normalize(delta);
            grid.event_add(58u, 1u);
            if (use_history) {
              grid.event_add(62u, 1u);
            }
          }
        }
      }
      /* Streaming selection over two already balance-weighted contributions.
       * A zero draw contributes zero. Do not divide the balanced sum again. */
      float a = reduce_max(abs(center));
      float b = reduce_max(abs(shifted));
      uint r = uint(cell.x) * 2654435761u ^ uint(cell.y) * 2246822519u ^ seq * 3266489917u;
      r = (r ^ (r >> 16u)) * 2246822519u;
      r = (r ^ (r >> 13u)) * 3266489917u;
      float xi = float(r >> 8u) * (1.0f / 16777216.0f);
      float3 estimate = float3(0.0f);
      bool use_shift = b > 0.0f && (a <= 0.0f || xi * (a + b) < b);
      if (use_shift) {
        estimate = (shifted / b) * (a + b);
        grid.event_add(59u, 1u);
      }
      else if (a > 0.0f) {
        estimate = (center / a) * (a + b);
      }
      /* Leave independent sky MIS and the original SHaRC tail untouched. */
      float4 raw = imageLoad(srt.gi_raw_img, int3(cell, 0));
      if (project) {
        float bias = ddgi::surface_bias(P, N, 0.0f);
        float3 own_dir = N;
        if (v.local_hit) {
          own_dir = normalize(v.point - (P + N * bias));
        }
        float4 coeff = imageLoad(srt.gi_raw_img, int3(cell, 2));
        /* Only the first geometry term is exchanged. Sky MIS and the SHaRC
         * tail retain their original directions just as they retain RGB. */
        coeff -= gi_project(local_rgb, N, own_dir, l1);
        coeff += gi_project(estimate, N, use_shift ? shifted_dir : own_dir, l1);
        imageStore(srt.gi_raw_img, int3(cell, 2), gi_projection_pack(coeff));
      }
      raw.rgb += estimate - local_rgb;
      imageStore(srt.gi_raw_img, int3(cell, 0), clamp(raw, float4(-65000.0f), float4(65000.0f)));
    }
    return;
  }
  int count = clamp(srt.gi_count, 1, 64);
  /* Estimate missing spatial support from geometry alone. Choosing the number of rays
   * before evaluating radiance avoids selecting bright random samples. A flat wall
   * retains its original budget. Exact repairs always lack support by construction. */
  bool redistribute = (policy & HWRT_GRID_MODE_MASK) == HWRT_GRID_ADAPTIVE &&
                      srt.gi_count >= 2 && srt.gi_count <= 4;
  bool redistributing = redistribute && grid.cells.grid_epoch > 1;
  float bonus = srt.gi_inputs[7].x;
  if (bonus >= 0.0f && !update_path && srt.gi_count == 1) {
    /* Decide before evaluating any radiance. Every valid receiver keeps its
     * base ray. Coherent 4x4 cells avoid turning fractional work into a
     * full extra wave at every pixel. Rejected links get first priority. */
    int2 tile = cell >> int2(2);
    uint draw = uint(srt.gi_sequence & 65535);
    /* A coherent quota per wave, with an independently permuted 2x2
     * subcell rank for the fractional part. Do not move a whole flat
     * 8x8 receiver block between quotas on the same frame. */
    uint h = hash_uint(uint(tile.x) * 0x85157af5u ^ uint(tile.y) * 0x945cea4bu ^ 0x4fd35237u);
    uint quad = uint((cell.x >> 1) & 1) | (uint((cell.y >> 1) & 1) << 1u);
    float rank = fract(float((quad ^ h) & 3u) * 0.25f +
                       float((h >> 2u) & 65535u) * (0.25f / 65536.0f) +
                       float(draw & 1023u) * 0.618033989f);
    bool uncovered = srt.gi_repair;
    uint2 link = uint2(0u);
    if (srt.gi_inputs[7].y > 0.5f) {
      link = texelFetch(srt.gi_links_tx, p, 0).xy;
      uncovered = uncovered || link.y == 0u;
    }
    float extra = min(3.0f, bonus + (uncovered ? min(bonus, 1.0f) : 0.0f));
    if (srt.gi_inputs[6].z > 0.0f && !uncovered) {
      /* Use the highest-confidence reprojection tap only to pick a tile.
       * Lighting never comes from this map. The maximum is the global
       * time controller's quota, with a refresh floor for quiet surfaces. */
      float4 taps = unpackUnorm4x8(link.y);
      int best = taps.y > taps.x ? 1 : 0;
      best = taps.z > taps[best] ? 2 : best;
      best = taps.w > taps[best] ? 3 : best;
      int2 hp = int2(int(link.x & 65535u), int(link.x >> 16u)) - 1 +
                int2(best & 1, best >> 1);
      int2 block = clamp(hp / 8, int2(0), textureSize(srt.gi_support_tx, 0).xy - 1);
      float4 prior = texelFetch(srt.gi_support_tx, int3(block, 0), 0);
      float trust = saturate(dot(taps, float4(1.0f)));
      float emerging = 1.0f - smoothstep(0.2f, 0.89f, trust);
      float urgency = max(prior.y, emerging);
      /* An edge can retain a small support even when most of the old
       * footprint was occluded. Fund it from the adaptive headroom. */
      extra = min(3.0f, extra + emerging * min(1.0f, bonus));
      urgency = max(urgency, 1.0f - smoothstep(0.06f, 0.35f, abs(dot(N, view.world_incident_vector(P)))));
      float keep = mix(0.18f, 1.0f, smoothstep(0.12f, 0.76f, urgency));
      if (prior.w > 0.0f) {
        extra *= mix(1.0f, keep, srt.gi_inputs[6].z);
      }
    }
    count = 1 + int(extra) + int(rank < fract(extra));
    grid.event_add(79u, uint(count - 1));
  }
  else if (srt.gi_adaptive && srt.gi_count == 1) {
    /* A moving foreground exposes receivers with no stable GI footprint.
     * Predict demand in screen space using geometry and history age only.
     * No old color is copied, and the budget is set before tracing. */
    bool adaptive_budget = srt.gi_inputs[5].z > 0.0f;
    float2 prev_uv = adaptive_budget ? srt.previous_uv(p, P, srt.gi_extent) : uv;
    bool inside = all(greaterThanEqual(prev_uv, float2(0.0f))) &&
                  all(lessThan(prev_uv, float2(1.0f)));
    int2 hp = inside ? int2(prev_uv * float2(srt.gi_extent)) : p;
    float4 old = texelFetch(srt.gi_support_tx, int3(hp, 1), 0);
    float prev_z = dot(srt.gi_inputs[4], float4(P, 1.0f));
    /* At grazing angles the visible footprint stretches across multiple
     * surface texels. Resolve those rays before the wide spatial stages. */
    float facing = abs(dot(N, view.world_incident_vector(P)));
    if (adaptive_budget) {
      /* Rotate one eligible pixel per 2x2 trace cells. No atomics, no
       * dependence on this frame's radiance or workgroup ordering. */
      int phase = (cell.x & 1) + 2 * (cell.y & 1);
      bool eligible = phase == ((srt.gi_sequence >> 2) & 3);
      bool exposed = !inside || old.w < 1.0f ||
                     abs(old.z - prev_z) > max(0.001f, abs(prev_z) * 0.008f) ||
                     dot(ddgi::oct_decode(old.xy), N) < 0.95f;
      if (srt.gi_repair) {
        count = 2;
      }
      else if (eligible && exposed) {
        count = 4;
      }
      else if (eligible && (old.w < 4.0f || facing < 0.42f)) {
        count = 2;
      }
      else if (eligible) {
        /* Previous resolved variance proxy, from same-surface taps only. */
        float3 luma = float3(0.2722f, 0.6741f, 0.0537f);
        float center = dot(texelFetch(srt.gi_support_tx, int3(hp, 0), 0).rgb, luma);
        float variance = 0.0f;
        for (int k = 0; k < 4; k++) {
          int2 q = hp + (k < 2 ? int2(2, 0) : int2(0, 2)) * ((k & 1) == 0 ? 1 : -1);
          if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, srt.gi_extent))) {
            continue;
          }
          float4 guide = texelFetch(srt.gi_support_tx, int3(q, 1), 0);
          if (guide.w > 0.0f && abs(guide.z - old.z) < max(0.001f, old.z * 0.01f) &&
              dot(ddgi::oct_decode(guide.xy), N) > 0.975f) {
            float tap = dot(texelFetch(srt.gi_support_tx, int3(q, 0), 0).rgb, luma);
            variance += square((tap - center) / (abs(tap) + abs(center) + 0.01f));
          }
        }
        count = variance > 0.2f ? 2 : 1;
      }
      grid.event_add(79u, uint(count - 1));
    }
    else if (srt.gi_repair || old.w < 4.0f || old.z < z * 0.95f ||
        dot(ddgi::oct_decode(old.xy), N) < 0.95f) {
      count = 4;
    }
    else if (facing < 0.42f) {
      count = facing < 0.34f ? 4 : 2;
    }
  }
  else if (srt.gi_adaptive && !update_path && !redistributing) {
    bool isolated = srt.gi_repair;
    for (int axis = 0; axis < 4; axis++) {
      if (isolated) {
        break;
      }
      int2 direction = axis < 2 ? int2(1, 0) : int2(0, 1);
      int2 q = p + direction * ((axis & 1) == 0 ? 3 : -3);
      if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, srt.gi_extent))) {
        isolated = true;
        break;
      }
      float depth_q = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
      float2 uv_q = (float2(q) + 0.5f) / float2(srt.gi_extent);
      float3 Q = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, q, uv_q, depth_q);
      float plane_error = abs(dot(Q - P, N));
      isolated = plane_error > max(0.0001f, footprint * 0.18f) ||
                 dot(N, diffuse_normal(reader, q)) < 0.996f;
    }
    if (isolated) {
      count = 4;
    }
  }
  if (update_path) {
    count = 1;
    grid.event_add(38u, 1u);
  }
  else if (srt.gi_repair) {
    if (redistribute) {
      int limit = grid.cells.grid_epoch > 1 ? primary_budget(grid, 0u, srt.gi_count, true) :
                                       2 * srt.gi_count + 1;
      grid.event_add(12u, uint(limit - count));
      count = limit;
    }
    grid.event_add(2u, uint(count));
  }
  else {
    grid.event_add(0u, 1u);
  }
  if (grid.cells.grid_slots > 0 && !update_path && !srt.gi_repair &&
      (policy & HWRT_PATH_COMPACT) == 0) {
    /* Decisions depend on the previous immutable snapshot, never current radiance. */
    /* Match the packed normal used by merge/query at dominant-axis boundaries. */
    float3 quantized = ddgi::oct_decode(unpackHalf2x16(packHalf2x16(ddgi::oct_encode(N))));
    GridSite site = grid.cells.locate(P, quantized, footprint, grid.cells.grid_epoch);
    /* The read snapshot was built on the previous shifted lattice. Locate the
     * same world point on it instead of looking up the new cell ID. */
    GridSite history_site = grid.cells.locate(P, quantized, footprint, grid.cells.grid_epoch - 1);
    uint pixel = uint(cell.y * imageSize(srt.gi_raw_img).x + cell.x);
    /* After the spatial denoiser, weak history creates correlated blotches.
     * Reserve full refresh for those cells and use a stratified local sequence. */
    bool filtered_fast = (policy & HWRT_GRID_MODE_MASK) == HWRT_GRID_FAST &&
                         ((policy & HWRT_GRID_INTERLEAVED) != 0 || srt.gi_count > 4);
    uint phase = (pixel * 3u + (pixel >> 4u) + uint(grid.cells.grid_epoch)) & 3u;
    bool reuse_fast = (policy & HWRT_GRID_MODE_MASK) == HWRT_GRID_FAST && phase != 0u;
    bool reuse_path = (policy & HWRT_PATH) != 0 && (policy & HWRT_PATH_RESPONSIVE) == 0 &&
                      phase == 0u && (policy & (HWRT_PATH_DEPTH | HWRT_PATH_SUPPORT)) == 0;
    if ((reuse_fast || reuse_path) && grid.cells.grid_epoch > 1) {
      float4 old = float4(0.0f);
      float trust = 0.0f;
      float threshold = (filtered_fast || reuse_path) ? 0.73f : 0.39f;
      if (grid.cells.lookup(history_site, grid.cells.grid_epoch - 1, old, trust) &&
          trust >= threshold) {
        if (filtered_fast) {
          /* Spatial filtering already reuses neighbouring samples. Preserve
           * a fresh local measurement to avoid compounding stale estimates. */
          grid.event_add(4u, uint(count / 2));
          count -= count / 2;
        }
        else {
          imageStore(srt.gi_raw_img, int3(cell, 0), old);
          if (segment_site) {
            imageStore(srt.gi_raw_img, int3(cell, imageSize(srt.gi_raw_img).z - 1), float4(0.0f));
          }
          if (project) {
            imageStore(srt.gi_raw_img, int3(cell, 2), float4(0.0f));
          }
          imageStore(srt.gi_raw_img, int3(cell, 1),
                     float4(ddgi::oct_encode(N), min(z, 65000.0f), float(code)));
          grid.event_add(3u, 1u);
          grid.event_add(4u, uint(count));
          return;
        }
      }
    }
    if (redistributing) {
      int budget = primary_budget(grid, pixel, srt.gi_count, false);
      grid.event_add(12u, uint(max(0, budget - count)));
      grid.event_add(4u, uint(max(0, count - budget)));
      count = budget;
    }
    grid.publish(site, pixel);
  }
  if (!srt.gi_repair && !update_path) {
    grid.event_add(1u, uint(count));
  }
  const bool guided = (grid.cells.grid_flags & HWRT_GRID_VARIANCE) != 0;
  float4 projection_sum = float4(0.0f);
  int strategy = update_path ? 0 : (srt.sky.sky_mode & 3);
  if (strategy != 0 && srt.sky.sky_cdf[32895] <= 0.0f) {
    strategy = 0;
  }
  int sky_count = count;
  if (strategy == 2) {
    /* Multiple-sample balance heuristic. Choose both draw counts before
     * visibility. Only broad residual skies on regular receivers are
     * eligible. The optional isolated-surface fourth direction keeps its
     * paired draw. Single proposals and path training are unchanged. */
    if ((srt.sky.sky_mode & 8) != 0 && count >= 2 && count <= 4 &&
        (srt.gi_count == 1 || count == srt.gi_count) &&
        abs(dot(N, view.world_incident_vector(P))) > 0.24f)
    {
      float concentration = srt.sky.sky_cdf[33024];
      if (concentration >= 0.999f && concentration < 12.0f) {
        sky_count = (count + 1) / 2;
      }
    }
    grid.event_add(89u, uint(count));
    grid.event_add(90u, uint(sky_count));
    if (sky_count != count) {
      grid.event_add(91u, 1u);
    }
  }
  const float sky_ratio = float(sky_count) / float(count);
  float3 first_segment = float3(0.0f);
  float second_moment = 0.0f;
  float3 y = float3(0.2722f, 0.6741f, 0.0537f);
  for (int i = 0; i < count; i++) {
    uint seq = uint(srt.gi_sequence & 65535) + (update_path ? 17371u : 0u);
    /* FM6A only. Each fixed-surface evaluation gets the next independent
     * one-ray index, including the paired sky MIS draw. Never advance a bank. */
    bool grouped = srt.gi_group > 1 && !update_path;
    int stratum = grouped ? 0 : i;
    int strata = grouped ? 1 : count;
    if (grouped) {
      seq = (seq + uint(srt.gi_subsequence + i)) & 65535u;
    }
    int net = (policy & HWRT_GI_NET_MASK) >> HWRT_GI_NET_SHIFT;
    if (update_path || strata != 1) {
      net = 0;
    }
    int scheme = int(srt.gi_inputs[7].z);
    bool film_net = !update_path && strata <= 4 && scheme > 0;
    uint phase = srt.gi_inputs[7].w >= 0.0f ? uint(srt.gi_inputs[7].w) + 1u : seq;
    uint scramble = uint(srt.gi_inputs[6].w);
    float2 u;
    if (film_net) {
      u = film_stratum(srt.gi_noise_tx, cell, phase, stratum, 0x5cc561abu, scheme, scramble);
    }
    else if (srt.gi_inputs[5].z > 0.0f && !update_path && strata == 1 && net == 0 &&
             (policy & (HWRT_GI_STORE | HWRT_PATH_REFERENCE)) == 0) {
      int2 tile = cell & int2(63);
      float2 blue = texelFetch(srt.gi_noise_tx, int3(tile, UTIL_BLUE_NOISE_LAYER), 0).rg;
      u = fract(blue + float(seq & 65535u) * float2(0.754877666f, 0.569840296f));
    }
    else {
      u = net != 0 ? gi_net(uint2(cell), seq, 0u, net) :
                     grid_sample(uint2(cell), seq, stratum, strata, grid.cells.grid_flags);
    }
    float3 L = cosine_direction(N, u);
    float correction = 1.0f;
    if (strategy == 1) {
      float2 xi = float2(fract(2.0f * u.x), u.y);
      float env_density;
      if (u.x < 0.5f) {
        L = cosine_direction(N, xi);
        env_density = srt.sky.pdf(L);
      }
      else {
        float4 env = srt.sky.draw(xi);
        L = env.xyz;
        env_density = env.w;
      }
      float pc = max(dot(N, L), 0.0f) / M_PI;
      if (pc <= 0.0f) {
        light.a += min(srt.gi_distance, 65000.0f);
        continue;
      }
      correction = 2.0f * pc / (pc + env_density);
    }
    uint3 seed = uint3(uint2(cell), seq * 65537u + uint(stratum) * 19u);
    PathVertex v;
    grid.event_add(update_path ? 71u : 70u, 1u);
    int shadow_draws = update_path ? 0 : int(srt.gi_inputs[5].y);
    float4 result = trace_gi_hit(scene, srt.maps, spheres, scene_lights, srt.gi_textured, P, N,
                                 L, srt.gi_distance, srt.gi_clamp, footprint, seed, ignored, v,
                                 shadow_draws, false);
    bool luminous = any(greaterThan(v.emission, float3(0.0f)));
    if (!update_path && luminous) {
      grid.event_add(72u, 1u);
    }
    if (!update_path && v.escaped) {
      grid.event_add(73u, 1u);
    }
    /* Keep first-segment diagnostics free of the multi-bounce tail. */
    float3 hit_direct = v.local_hit ? result.rgb - v.emission : float3(0.0f);
    float3 emitter_term = float3(0.0f);
    int emitter_count = (srt.gi_simple_paths || update_path) ? 0 : int(srt.gi_inputs[5].x);
    if (emitter_count > 0) {
      float ray_bias = ddgi::surface_bias(P, N, 0.0f);
      float3 origin = P + N * ray_bias;
      if (luminous && v.local_hit) {
        int k = srt.emitter_index(v.instance, v.primitive, emitter_count);
        if (k >= 0) {
          result.rgb -= v.emission * (1.0f - srt.cosine_weight(k, v.point - origin, N));
        }
      }
      float xi = hash_uint3_to_float(seed.x, seed.y, seed.z ^ 0xd7415f23u);
      int k = srt.draw_emitter(min(xi, 0.99999988f), emitter_count);
      float r = sqrt(hash_uint3_to_float(seed.x, seed.y, seed.z ^ 0xb15a4e35u));
      float t = hash_uint3_to_float(seed.x, seed.y, seed.z ^ 0x316cc9bdu);
      float4 edge1 = srt.gi_emitters[3*k+1];
      float4 edge2 = srt.gi_emitters[3*k+2];
      float3 delta = srt.gi_emitters[3*k].xyz - origin +
                     r * ((1.0f - t) * edge1.xyz + t * edge2.xyz);
      float len = length(delta);
      if (dot(N, delta) > 0.0f && len > 0.5f * ray_bias &&
          len <= srt.gi_distance + 0.25f * ray_bias) {
        float3 D = delta / len;
        PathVertex lamp;
        grid.event_add(74u, 1u);
        float4 hit = trace_gi_hit(scene, srt.maps, spheres, 0, srt.gi_textured, P, N, D,
                                  min(srt.gi_distance, len + max(ray_bias, len * 1.0e-5f)),
                                  0.0f, footprint, seed, ignored, lamp, 0, true);
        if (lamp.local_hit && lamp.instance == uint(edge1.w) && lamp.primitive == uint(edge2.w)) {
          grid.event_add(75u, 1u);
          emitter_term = hit.rgb * srt.cosine_weight(k, delta, N);
          result.rgb += emitter_term;
          if (project) {
            projection_sum += gi_project(emitter_term, N, D, l1);
          }
        }
      }
    }
    if ((policy & HWRT_GI_STORE) != 0) {
      srt.publish(bank_addr, P, N, v, result.rgb, receiver_tag);
      grid.event_add(60u, 1u);
    }
    /* A sparse depth candidate audit only. Never reuse camera radiance.
     * Compare with the nearest hardware hit of this exact direction. */
    if ((policy & HWRT_SCREEN_AUDIT) != 0 && !srt.gi_repair && !update_path &&
        ((uint(cell.x) * 17u + uint(cell.y) * 7u + seq + uint(i)) & 15u) == 0u) {
      grid.event_add(48u, 1u);
      float limit = min(1.5f, srt.gi_distance);
      for (int step_id = 1; step_id <= 8; step_id++) {
        float t = limit * square(float(step_id) * 0.125f);
        float3 ss = view.point_world_to_screen(P + t * L);
        if (any(lessThanEqual(ss, float3(0.0f))) || any(greaterThanEqual(ss, float3(1.0f)))) {
          break;
        }
        int2 q = int2(ss.xy * float2(srt.gi_extent));
        if (all(equal(q, p)) || any(greaterThanEqual(q, srt.gi_extent))) {
          continue;
        }
        float d = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
        float gap = view.depth_screen_to_view(d) - view.depth_screen_to_view(ss.z);
        float tolerance = max(2.0f * footprint, 0.002f);
        if (d < 1.0f && gap >= 0.0f && gap <= tolerance &&
            dot(diffuse_normal(reader, q), L) < -0.1f) {
          grid.event_add(49u, 1u);
          if (v.local_hit && abs(result.a - t) <= tolerance) {
            grid.event_add(50u, 1u);
          }
          break;
        }
      }
    }
    float3 sky_term = float3(0.0f);
    /* N cosine and M environment proposals, divided by N at the end.
     * For both terms the common denominator is pc + (M/N)*pe. */
    if (strategy == 2 && v.escaped) {
      float pc = max(dot(N, L), 0.0f) / M_PI;
      result.rgb *= pc / max(pc + sky_ratio * srt.sky.pdf(L), 1.0e-30f);
    }
    if (strategy == 2 && i < sky_count) {
      float2 env_u;
      if (film_net) {
        if (sky_count < count && scheme == 3) {
          /* The 16 environment samples form their own lattice. Do not
           * truncate the 24-point lattice or reuse a cosine direction. */
          uint j = ((phase - 1u) * 3u + uint(i) * 8u) & 15u;
          env_u = film_stratum(srt.gi_noise_tx, cell.yx, 1u, 0, 0x7fb433d5u, 3, scramble);
          env_u = fract(env_u + float2(j, (j * 7u) & 15u) * (1.0f / 16.0f));
        }
        else {
          env_u = film_stratum(srt.gi_noise_tx, cell.yx, phase, stratum, 0x7fb433d5u,
                               scheme, scramble);
        }
      }
      else {
        env_u = net != 0 ? gi_net(uint2(cell), seq, 1217u, net) :
                            diffuse_sample(uint2(cell) + uint2(719u, 1877u),
                                           seq * 17u + 43u, stratum, strata);
      }
      float4 env = srt.sky.draw(env_u);
      float3 D = env.xyz;
      float pc = dot(N, D) / M_PI;
      if (pc > 0.0f) {
        float bias = ddgi::surface_bias(P, N, 0.0f);
        rayQuery shadow;
        grid.event_add(68u, 1u);
        /* Binary sky visibility needs no closest triangle. Keep the same
         * non-shadow mask and alpha policy as the paired BSDF ray. */
        rayQueryInitialize(shadow, scene.scene_as,
                           gpu_RayFlagsTerminateOnFirstHit | scene.query_flags(0u), 0x01u,
                           P + N * bias + D * (bias * 0.25f), 0.25f * bias, D, 1.0e16f);
        while (rayQueryProceed(shadow)) {
          if (scene.accept(rayQueryGetIntersectionInstanceId(shadow, false),
                           rayQueryGetIntersectionPrimitiveIndex(shadow, false),
                           rayQueryGetIntersectionBarycentrics(shadow, false),
                           rayQueryGetIntersectionFrontFace(shadow, false), false))
          {
            rayQueryConfirmIntersection(shadow);
          }
        }
        if (rayQueryGetIntersectionType(shadow, true) == gpu_RayQueryCommittedIntersectionNone) {
          grid.event_add(69u, 1u);
          float3 sky_rgb = residual_sky(textureLod(srt.maps.hit_environment_tx, D, 0.0f).rgb,
                                         srt.maps.hit_sun_limit);
          if (srt.gi_clamp > 0.0f) {
            sky_rgb *= srt.gi_clamp / max(srt.gi_clamp, reduce_max(abs(sky_rgb)));
          }
          sky_term = sky_rgb * (pc / (pc + sky_ratio * env.w));
          result.rgb += sky_term;
          if (project) {
            projection_sum += gi_project(sky_term, N, D, l1);
          }
        }
      }
    }
    /* Share the incident first segment after sky/emitter MIS, before
     * adding the world-cache tail. Reusing the full radiance here would
     * give visible objects a different path depth from off-screen ones. */
    if (segment_site) {
      first_segment += result.rgb * correction;
    }
    float support = 0.0f;
    float occupancy = 0.0f;
    float3 depth_color = float3(0.0f, 0.0f, 1.0f);
    if (extend && any(greaterThan(v.weight, float3(1e-6f)))) {
      /* The material slot is 16 bits. Bit 16 tags a two-segment tail.
       * The one-segment table remains compatible with mirror queries. */
      bool recursive = (policy & HWRT_PATH_RECURSIVE) != 0;
      float segment_length = result.a;
      float cone = max(footprint, segment_length * 0.001f);
      float3 throughput = v.weight;
      int extra = (policy & HWRT_PATH_FOUR) != 0 ? 2 : (policy & HWRT_PATH_THREE) != 0 ? 1 : 0;
      for (int bounce = 0; bounce < extra; bounce++) {
        uint step_id = uint(bounce + 1);
        float2 uv_next = diffuse_sample(uint2(cell) + uint2(503u, 1429u) * step_id,
                                        seq * 3u + 7u * step_id, i, count);
        float3 ray_dir = cosine_direction(v.normal, uv_next);
        if (dot(ray_dir, v.geometric) <= 0.0f) {
          throughput = float3(0.0f);
          break;
        }
        PathVertex next_v;
        grid.event_add(update_path ? 39u : 47u, 1u);
        float4 hit = trace_segment(scene, srt.maps, spheres, scene_lights, srt.gi_textured,
                                   v.point, v.geometric, ray_dir, srt.gi_distance, srt.gi_clamp,
                                   cone, seed + uint3(47u, 53u, 61u) * step_id, ignored, next_v);
        result.rgb += throughput * hit.rgb;
        throughput *= next_v.weight;
        if (reduce_max(throughput) <= 1e-6f) {
          break;
        }
        v = next_v;
        segment_length = hit.a;
        cone = max(cone, hit.a * 0.001f);
      }
      if (reduce_max(throughput) > 1e-6f) {
        float3 indirect = float3(0.0f);
        bool known = false;
        if (recursive) {
          v.material |= 65536u;
        }
        if ((policy & HWRT_PATH_SUPPORT) != 0 && (policy & HWRT_PATH) != 0 &&
            reduce_max(abs(v.point)) < 1.0e5f) {
          int level = int(clamp(ceil(log2(max(cone * 48.0f, 0.25f))), -2.0f, 3.0f));
          GridSite site = grid.cells.path_site(v.point, v.normal, level, v.instance, v.material);
          for (uint probe = 0u; probe < 8u; probe++) {
            uint slot = (site.slot + probe * ((site.key >> 16u) | 1u)) & uint(grid.cells.grid_slots - 1);
            if (grid.cells.grid_words[grid.cells.path_base(slot) + 3u] != 0u) {
              occupancy += 0.125f;
            }
          }
        }
        if (!update_path && (policy & HWRT_PATH) != 0 && dot(v.normal, v.geometric) > 0.975f) {
          known = grid.cells.path_query(v.point, v.normal, v.instance, v.material,
                                        segment_length, cone, indirect, support);
        }
        if (known) {
          grid.event_add(43u, 1u);
          if (recursive) {
            grid.event_add(55u, 1u);
          }
          depth_color = float3(0.0f, 1.0f, 0.0f);
        }
        else {
          uint last = uint(extra + 1);
          float2 u2 = diffuse_sample(uint2(cell) + uint2(503u, 1429u) * last,
                                     seq * 3u + 7u * last, i, count);
          float3 direction = cosine_direction(v.normal, u2);
          if (dot(direction, v.geometric) > 0.0f) {
            grid.event_add(update_path ? 39u : 47u, 1u);
            PathVertex z_hit;
            float4 incident = trace_segment(scene, srt.maps, spheres, scene_lights, srt.gi_textured,
                                             v.point, v.geometric, direction, srt.gi_distance,
                                             srt.gi_clamp, cone, seed + uint3(47u, 53u, 61u) * last,
                                             ignored, z_hit);
            indirect = incident.rgb;
            bool published_tail = false;
            if (recursive && reduce_max(z_hit.weight) > 1.0e-6f) {
              float tail_cone = max(cone, incident.a * 0.001f);
              float3 tail = float3(0.0f);
              float confidence = 0.0f;
              bool stable = dot(z_hit.normal, z_hit.geometric) > 0.975f &&
                            reduce_max(abs(z_hit.point)) < 1.0e5f;
              /* One independent publication per tile. Forced fresh training
               * for the shallow level prevents starvation after warmup. */
              bool train = update_path && stable &&
                           ((record_id + uint(grid.cells.grid_epoch)) & 1u) == 0u;
              bool cached = false;
              if (!train && stable) {
                cached = grid.cells.path_query(z_hit.point, z_hit.normal, z_hit.instance,
                                               z_hit.material, incident.a, tail_cone,
                                               tail, confidence);
              }
              if (cached) {
                grid.event_add(53u, 1u);
              }
              else {
                float2 xi = diffuse_sample(uint2(cell) + uint2(503u, 1429u) * (last + 1u),
                                           seq * 3u + 7u * (last + 1u), i, count);
                float3 D = cosine_direction(z_hit.normal, xi);
                if (dot(D, z_hit.geometric) > 0.0f) {
                  grid.event_add(54u, 1u);
                  tail = gather_diffuse(scene, srt.maps, spheres, scene_lights, srt.gi_textured,
                                        z_hit.point, z_hit.geometric, D, srt.gi_distance,
                                        srt.gi_clamp, tail_cone,
                                        seed + uint3(47u, 53u, 61u) * (last + 1u), ignored).rgb;
                  if (train) {
                    grid.path_publish(record_id, z_hit, tail_cone, tail, D);
                    grid.event_add(51u, 1u);
                    published_tail = true;
                  }
                }
              }
              indirect += z_hit.weight * tail;
            }
            depth_color = float3(1.0f, 0.0f, 0.0f);
            if (update_path && !published_tail && dot(v.normal, v.geometric) > 0.975f &&
                reduce_max(abs(v.point)) < 1.0e5f) {
              grid.path_publish(record_id, v, cone, indirect, direction);
              if (recursive) {
                grid.event_add(52u, 1u);
              }
            }
          }
        }
        /* First-hit emission and direct lighting have already been evaluated.
         * Cosine PDF cancels the Lambert kernel. Apply throughput exactly once. */
        result.rgb += throughput * indirect;
      }
    }
    if ((policy & HWRT_PATH_DEPTH) != 0) {
      result.rgb = depth_color;
    }
    if ((policy & HWRT_PATH_SUPPORT) != 0) {
      result.rgb = float3(1.0f - support, support, occupancy);
    }
    int display = int(srt.gi_inputs[6].x);
    if (display == 12) {
      result.rgb = (v.local_hit ? result.rgb - hit_direct : emitter_term) -
                   (v.local_hit ? sky_term : float3(0.0f));
    }
    else if (display == 13) {
      result.rgb = v.local_hit ? sky_term : result.rgb - emitter_term;
    }
    else if (display == 14) {
      result.rgb = hit_direct;
    }
    else if (display == 15) {
      result.rgb = srt.gi_repair ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f);
    }
    result.rgb *= correction;
    light += result;
    if (project) {
      projection_sum += gi_project(result.rgb - sky_term - emitter_term, N, L, l1);
    }
    if (guided) {
      second_moment += square(dot(result.rgb, y));
    }
  }
  if (update_path) {
    return;
  }
  light /= float(count);
  if (segment_site) {
    imageStore(srt.gi_raw_img, int3(cell, imageSize(srt.gi_raw_img).z - 1),
               float4(clamp(first_segment / float(count), float3(0.0f), float3(65000.0f)),
                      float(count)));
  }
  if (project) {
    imageStore(srt.gi_raw_img, int3(cell, 2), gi_projection_pack(projection_sum / float(count)));
  }
  /* Up to 3/8 in the fractional bits leaves the integer 2x2 receiver
   * phase intact in half precision. Only static adaptive filtering uses it. */
  float receiver = srt.gi_repair ? 0.5f : float(code);
  if (guided) {
    second_moment /= float(count);
    float ratio = max(0.0f, second_moment - square(dot(light.rgb, y))) /
                  max(second_moment, 1.0e-10f);
    receiver += 0.375f * saturate(ratio);
  }
  light.a /= max(srt.gi_distance, 0.01f);
  imageStore(srt.gi_raw_img, int3(cell, 0), clamp(light, float4(-65000.0f), float4(65000.0f)));
  imageStore(srt.gi_raw_img, int3(cell, 1),
             float4(ddgi::oct_encode(N), min(z, 65000.0f), receiver));
}

/* Compact snapshots store an absolute cell and UNORM8 offset. Invalidate
 * before any readers or training passes. The compact path table uses open
 * addressing, so an expired record must not end the probe chain. */
struct DirtyGrid {
  [[push_constant]] const float3 gi_dirty_low;
  [[push_constant]] const float3 gi_dirty_high;
  [[push_constant]] const int dirty_mirror_base;
  [[push_constant]] const int dirty_mirror_slots;
};

[[compute, local_size(64, 1, 1)]]
void invalidate_grid([[resource_table]] GridStorage &cells,
                     [[resource_table]] DirtyGrid &dirty,
                     [[global_invocation_id]] const uint3 gid)
{
  if (gid.x >= uint(cells.grid_slots)) {
    return;
  }
  for (int table = 0; table < 2; table++) {
    bool mirror = table == 1;
    if (mirror && gid.x >= uint(dirty.dirty_mirror_slots)) {
      continue;
    }
    uint base = mirror ? uint(dirty.dirty_mirror_base) + gid.x * HWRT_MIRROR_SLOT_WORDS :
                         cells.path_base(gid.x);
    uint stamp = base + (mirror ? 9u : 3u);
    if ((cells.grid_words[stamp] & 65535u) == 0u) {
      continue;
    }
    uint meta = cells.grid_words[base + 5u];
    float pitch = cells.grid_spacing * exp2(float(int(meta >> 24u) - 12));
    int3 cell = int3(int(cells.grid_words[base]), int(cells.grid_words[base + 1u]),
                     int(cells.grid_words[base + 2u]));
    float3 point = (float3(cell) + unpackUnorm4x8(meta).xyz) * pitch;
    float3 margin = float3(max(2.0f * pitch, cells.grid_spacing));
    if (all(greaterThanEqual(point, dirty.gi_dirty_low - margin)) &&
        all(lessThanEqual(point, dirty.gi_dirty_high + margin))) {
      cells.grid_words[stamp] = mirror ? 0u : 65536u;
    }
  }
}

struct GridFrame {
  [[sampler(1)]] sampler2DDepth grid_depth_tx;
  [[sampler(2)]] usampler2DArray grid_header_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2DArray grid_raw_img;
  [[push_constant]] const int grid_scale;

  GridSite site([[resource_table]] PrimaryGrid &grid, const ViewMatrices &view, int2 cell)
  {
    float4 guide = imageLoad(grid_raw_img, int3(cell, 1));
    int phase = int(guide.w) - 1;
    int2 p = cell * grid_scale + int2(phase & 1, phase >> 1);
    int2 size = textureSize(grid_depth_tx, 0);
    float2 uv = (float2(p) + 0.5f) / float2(size);
    float z = reverse_z::read(texelFetch(grid_depth_tx, p, 0).r);
    float3 P = ::gbuffer::receiver_world(view, grid_header_tx, p, uv, z);
    float footprint = 2.0f / max(abs(view.winmat[0][0]) * float(size.x), 1e-5f);
    if (view.is_perspective()) {
      footprint *= -view.depth_screen_to_view(z);
    }
    return grid.cells.locate(P, ddgi::oct_decode(guide.xy), footprint, grid.cells.grid_epoch);
  }
};

[[compute, local_size(64, 1, 1)]]
void grid_merge([[resource_table]] PrimaryGrid &grid,
                [[resource_table]] GridFrame &frame_data,
                [[resource_table]] const draw::View &views,
                [[global_invocation_id]] const uint3 gid)
{
  if ((grid.cells.grid_flags & HWRT_PATH_UPDATE) != 0) {
    uint slot = gid.x;
    if ((grid.cells.grid_flags & HWRT_PATH_COMPACT) != 0) {
      uint counter = uint(grid.cells.grid_epoch) & 1u;
      if (gid.x == 0u) {
        grid.cells.grid_words[counter ^ 1u] = 0u;
      }
      if (gid.x >= grid.cells.grid_words[counter]) {
        return;
      }
      slot = grid.cells.grid_words[HWRT_COMPACT_HEADER_WORDS + gid.x];
    }
    grid.path_resolve(slot);
    return;
  }
  uint base = gid.x * HWRT_GRID_SLOT_WORDS;
  uint head = grid.cells.grid_words[base + 10u];
  if (head == 0u) {
    return;
  }
  uint anchor = (grid.cells.grid_words[base + 11u] - 1u) ^ (uint(grid.cells.grid_epoch) * 2654435761u >> 9u);
  grid.cells.grid_words[base + 3u] = 0u;
  grid.cells.grid_words[base + 10u] = 0u;
  grid.cells.grid_words[base + 11u] = 0u;
  const ViewMatrices view = views.get(0);
  uint width = uint(imageSize(frame_data.grid_raw_img).x);
  GridSite a = frame_data.site(grid, view, int2(anchor % width, anchor / width));
  a.slot = gid.x;
  float4 sum = float4(0.0f);
  float m2 = 0.0f;
  uint valid = 0u;
  uint rejected = 0u;
  float3 luma = float3(0.2722f, 0.6741f, 0.0537f);
  /* Bound work on adversarially dense cells. A truncated bucket bypasses the
   * update rather than choosing a biased hardware scheduling order. */
  for (int i = 0; i < 256 && head != 0u; i++) {
    uint pixel = head - 1u;
    head = grid.cells.grid_words[grid.cells.links() + pixel];
    int2 p = int2(pixel % width, pixel / width);
    GridSite b = frame_data.site(grid, view, p);
    if (!grid.cells.compatible(a, b)) {
      rejected++;
      continue;
    }
    float4 light = imageLoad(frame_data.grid_raw_img, int3(p, 0));
    if (any(isnan(light)) || any(isinf(light))) {
      rejected++;
      continue;
    }
    sum += light;
    m2 += square(dot(light.rgb, luma));
    valid++;
  }
  grid.event_add(7u, rejected);
  if (head != 0u || valid == 0u) {
    grid.event_add(8u, 1u);
    return;
  }
  grid.event_add(5u, 1u);
  grid.event_add(6u, valid);
  float4 mean = sum / float(valid);
  m2 /= float(valid);
  float4 previous = float4(0.0f);
  float confidence = 0.0f;
  float prev_cv = 0.0f;
  if ((grid.cells.grid_flags & HWRT_GRID_TEMPORAL) != 0 && grid.cells.read_slot(a, grid.cells.grid_epoch, previous, confidence, true, prev_cv)) {
    uint old = min(grid.cells.grid_words[base + 9u] & 65535u, min(64u, 2u * valid));
    float t = float(old) / float(old + valid);
    m2 = mix(m2, (prev_cv + 1.0f) * square(dot(previous.rgb, luma)), t);
    mean = mix(mean, previous, t);
    valid += old;
    grid.event_add(11u, 1u);
  }
  float y2 = square(dot(mean.rgb, luma));
  float cv2 = max(0.0f, m2 - y2) / max(1.0e-9f, y2);
  grid.cells.grid_words[base] = uint(a.cell.x);
  grid.cells.grid_words[base + 1u] = uint(a.cell.y);
  grid.cells.grid_words[base + 2u] = uint(a.cell.z);
  grid.cells.grid_words[base + 4u] = packSnorm2x16(ddgi::oct_encode(a.normal));
  grid.cells.grid_words[base + 5u] = packUnorm4x8(float4(a.offset + grid.cells.phase_offset(grid.cells.grid_epoch), float(a.level + 12) / 255.0f));
  grid.cells.grid_words[base + 6u] = packHalf2x16(mean.xy);
  grid.cells.grid_words[base + 7u] = packHalf2x16(mean.zw);
  grid.cells.grid_words[base + 8u] = floatBitsToUint(cv2);
  grid.cells.grid_words[base + 9u] = (uint(grid.cells.grid_epoch) << 16u) | min(valid, 65535u);
}

[[compute, local_size(8, 8)]]
void grid_query([[resource_table]] PrimaryGrid &grid,
                [[resource_table]] GridFrame &frame_data,
                [[resource_table]] const draw::View &views,
                [[global_invocation_id]] const uint3 gid)
{
  int2 p = int2(gid.xy);
  if (any(greaterThanEqual(p, imageSize(frame_data.grid_raw_img).xy)) ||
      imageLoad(frame_data.grid_raw_img, int3(p, 1)).w < 0.5f) {
    return;
  }
  const ViewMatrices view = views.get(0);
  GridSite s = frame_data.site(grid, view, p);
  float4 cached = float4(0.0f);
  float confidence = 0.0f;
  float cv2 = 0.0f;
  bool found = grid.cells.read_statistics(s, grid.cells.grid_epoch, cached, confidence, cv2);
  float variance_sum = min(cv2, 16.0f) * confidence;
  {
    float3 local = s.offset + grid.cells.phase_offset(grid.cells.grid_epoch) - 0.5f;
    float4 sum = cached * confidence;
    float support = confidence;
    for (int tap = 0; tap < 6; tap++) {
      int axis = tap % 3;
      if (abs(s.normal[axis]) > 0.88f) {
        continue;
      }
      int step = local[axis] > 0.0f ? 1 : -1;
      step = tap < 3 ? step : -step;
      GridSite neighbor = s;
      neighbor.cell[axis] += step;
      neighbor.offset[axis] -= float(step);
      neighbor = grid.cells.address(neighbor);
      float4 estimate = float4(0.0f);
      float trust = 0.0f;
      float var = 0.0f;
      if (grid.cells.read_statistics(neighbor, grid.cells.grid_epoch, estimate, trust, var)) {
        float w = trust * (tap < 3 ? 0.36f + 1.28f * abs(local[axis]) : 0.28f);
        variance_sum += min(var, 16.0f) * w;
        sum += estimate * w;
        support += w;
        found = true;
      }
    }
    if (support > 0.0f) {
      cv2 = variance_sum / support;
      cached = sum / support;
      confidence = min(1.0f, support);
    }
  }
  if (found) {
    grid.event_add(9u, 1u);
    if ((grid.cells.grid_flags & HWRT_GRID_MODE_MASK) > HWRT_GRID_OBSERVE &&
        (grid.cells.grid_flags & (HWRT_PATH_DEPTH | HWRT_PATH_SUPPORT)) == 0) {
      float4 sample_light = imageLoad(frame_data.grid_raw_img, int3(p, 0));
      float factor = min(0.985f, confidence * 1.44f) *
                     exp2(-0.16f * abs(cached.a - sample_light.a));
      /* Retain local detail where the cell already has low relative variance.
       * No luminance thresholds tied to display exposure or material tint. */
      factor *= 0.77f * mix(0.30f, 1.0f, smoothstep(0.0f, 3.0f, cv2));
      sample_light.rgb = mix(sample_light.rgb, cached.rgb, factor);
      if (imageSize(frame_data.grid_raw_img).z > 2 && factor > 0.0f) {
        /* Legacy cache supplies RGB only. Do not invent a direction for the
         * mixed value or apply the local direction to a foreign tail. */
        imageStore(frame_data.grid_raw_img, int3(p, 2), float4(0.0f));
      }
      imageStore(frame_data.grid_raw_img, int3(p, 0), sample_light);
      grid.event_add(10u, 1u);
    }
  }
}


struct DiffuseResolve {
  /* 8x8 full-resolution pixels touch a 4x4 half-resolution footprint and
   * two cells of halo on every side. One lane evaluates one of 64 sites. */
  [[shared]] float4 site_position[64];
  [[shared]] float4 site_normal[64];
  [[shared]] float4 site_radiance[64];
  [[shared]] uint4 site_identity[64];
  [[sampler(0)]] sampler2DArray gi_raw_tx;
  [[sampler(1)]] sampler2DDepth gi_depth_tx;
  [[sampler(2)]] sampler2D gi_velocity_tx;
  [[sampler(3)]] sampler2DArray gi_previous_tx;
  [[sampler(4)]] usampler2D gi_surface_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray gi_resolved_img;
  [[image(1, write, SFLOAT_16_16_16_16)]] image2DArray gi_demand_img;
  [[push_constant]] const int gi_scale;
  [[storage(9, read_write)]] uint (&repair_cmd)[];
  [[storage(10, read_write)]] uint (&repair_pixels)[];
  [[push_constant]] const bool queue_holes;
  [[storage(7, read_write)]] uint (&resolve_counts)[];
  [[push_constant]] const bool count_holes;
  [[push_constant]] const int gi_mode;
  [[push_constant]] const bool gi_history;
  [[push_constant]] const bool gi_guided;
  [[push_constant]] const int gi_directional;
  [[push_constant]] const float4x4 gi_prev_projection;
  [[push_constant]] const float4 gi_prev_depth_row;
};

[[compute, local_size(8, 8)]]
void gi_resolve([[resource_table]] DiffuseResolve &srt,
                [[resource_table]] const draw::View &views,
                [[resource_table]] const ::gbuffer::Reader &reader,
                [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 extent = imageSize(srt.gi_resolved_img).xy;
  const bool cooperative = (srt.gi_directional & 256) != 0;
  int2 origin = p / 8 * 4 - 2;
  if (cooperative) {
    int2 local_coord = p & int2(7);
    int lane = local_coord.x + local_coord.y * 8;
    int2 t = origin + local_coord;
    float4 raw_guide = float4(0.0f);
    float4 energy = float4(0.0f);
    float3 position = float3(0.0f);
    float3 normal = float3(0.0f);
    uint4 site = uint4(0u);
    if (all(greaterThanEqual(t, int2(0))) &&
        all(lessThan(t, textureSize(srt.gi_raw_tx, 0).xy)))
    {
      raw_guide = texelFetch(srt.gi_raw_tx, int3(t, 1), 0);
      if (raw_guide.w >= 1.0f) {
        int phase = int(raw_guide.w) - 1;
        int2 q = t * 2 + int2(phase & 1, phase >> 1);
        if (all(lessThan(q, extent))) {
          float raw_depth = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
          float2 uv_q = (float2(q) + 0.5f) / float2(extent);
          position = ::gbuffer::receiver_world(views.get(0), reader.gbuf_header_tx, q, uv_q, raw_depth);
          normal = ddgi::oct_decode(raw_guide.xy);
          energy = texelFetch(srt.gi_raw_tx, int3(t, 0), 0);
          if ((srt.gi_directional & 24) != 0) {
            site = texelFetch(srt.gi_surface_tx, q, 0);
          }
          else if ((srt.gi_directional & 32) != 0) {
            ::gbuffer::Header h = reader.read_header(q);
            site.x = h.use_object_id() ? reader.read_object_id(q) : 0u;
          }
        }
        else {
          raw_guide.w = 0.0f;
        }
      }
    }
    srt.site_position[lane] = float4(position, raw_guide.w);
    srt.site_normal[lane] = float4(normal, 0.0f);
    srt.site_radiance[lane] = energy;
    srt.site_identity[lane] = site;
    /* Includes helper lanes beyond the clipped right and bottom edges. */
    barrier();
  }
  if (any(greaterThanEqual(p, extent))) {
    return;
  }
  const int scale = srt.gi_scale;
  int2 cell = p / scale;
  float3 N = diffuse_normal(reader, p);
  /* One deterministic anchor even in clipped tiles. No lane communication
   * or atomics. A thin object without an anchor keeps the full budget. */
  bool assess = (srt.gi_directional & 64) != 0;
  int2 block = p / 8;
  bool anchor = assess && all(equal(p, min(block * 8 + 3, extent - 1)));
  if (dot(N, N) < 0.25f) {
    if (anchor) {
      imageStore(srt.gi_demand_img, int3(block, 0), float4(0.0f));
    }
    imageStore(srt.gi_resolved_img, int3(p, 0), float4(0.0f));
    imageStore(srt.gi_resolved_img, int3(p, 1), float4(0.0f, 0.0f, 0.0f, -1.0f));
    return;
  }
  const ViewMatrices view = views.get(0);
  float2 uv = (float2(p) + 0.5f) / float2(extent);
  float depth = reverse_z::read(texelFetch(srt.gi_depth_tx, p, 0).r);
  float z = -view.depth_screen_to_view(depth);
  float3 P = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, p, uv, depth);

  if (srt.gi_mode == 1 || srt.gi_mode == 2) {
    /* Unfiltered full-resolution reference and nearest half-resolution ablation. */
    float4 tap = texelFetch(srt.gi_raw_tx, int3(cell, 0), 0);
    imageStore(srt.gi_resolved_img, int3(p, 0), tap);
    imageStore(srt.gi_resolved_img, int3(p, 1), float4(ddgi::oct_encode(N), min(z, 65000.0f), 1.0f));
    return;
  }

  int2 size = textureSize(srt.gi_raw_tx, 0).xy;
  float weight = 0.0f;
  int directional = srt.gi_directional & 3;
  int support = (srt.gi_directional >> 3) & 3;
  bool adaptive = (srt.gi_directional & 32) != 0;
  /* Draw IDs are compared only within one frame. Temporal G5 uses persistent
   * receiver tokens. Keep the native reconstruction guide independent. */
  uint owner = 0u;
  if (adaptive && support == 0) {
    ::gbuffer::Header center_header = reader.read_header(p);
    if (center_header.use_object_id()) {
      owner = reader.read_object_id(p);
    }
  }
  uint4 center = uint4(0u);
  float3 geom_N = N;
  if (support != 0) {
    center = texelFetch(srt.gi_surface_tx, p, 0);
    geom_N = ddgi::oct_decode(unpackSnorm2x16(center.y));
  }
  float3 directed_rgb = float3(0.0f);
  float reference_y = 0.0f;
  float target_y = 0.0f;
  float uncertainty = 0.0f;
  float4 sum = float4(0.0f);
  float energy_square = 0.0f;
  float3 luminance_weights = float3(0.2722f, 0.6741f, 0.0537f);
  float3 lo = float3(65000.0f);
  float3 hi = float3(-65000.0f);
  /* A plane-distance check prevents bleeding between parallel opposing walls even
   * if their depth and view-space normal are similar. */
  float plane_width = max(0.0005f, min(0.01f, abs(z) * 0.001f));
  for (int i = -2; i <= 2; i++) {
    for (int j = -2; j <= 2; j++) {
      int2 t = cell + int2(j, i);
      if (any(lessThan(t, int2(0))) || any(greaterThanEqual(t, size))) {
        continue;
      }
      int lane = cooperative ? (t.y - origin.y) * 8 + t.x - origin.x : 0;
      float4 guide = cooperative ? srt.site_position[lane] :
                                   texelFetch(srt.gi_raw_tx, int3(t, 1), 0);
      if (guide.w < 1.0f) {
        continue;
      }
      int phase = int(guide.w) - 1;
      int2 q = t * scale + int2(phase & 1, phase >> 1);
      if (any(greaterThanEqual(q, extent))) {
        continue;
      }
      if (owner != 0u && any(notEqual(p, q))) {
        if (cooperative) {
          if (srt.site_identity[lane].x != owner) {
            continue;
          }
        }
        else {
          ::gbuffer::Header tap_header = reader.read_header(q);
          if (!tap_header.use_object_id() || reader.read_object_id(q) != owner) {
            continue;
          }
        }
      }
      float3 tap_normal = cooperative ? srt.site_normal[lane].xyz : ddgi::oct_decode(guide.xy);
      float align = dot(tap_normal, N);
      if (align < 0.80f) {
        continue;
      }
      float3 Q = guide.xyz;
      if (!cooperative) {
        float q_depth = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
        float2 q_uv = (float2(q) + 0.5f) / float2(extent);
        Q = ::gbuffer::receiver_world(view, reader.gbuf_header_tx, q, q_uv, q_depth);
      }
      /* In the joint path reject foreign surfaces before mixing the sparse
       * samples. The tangent plane is geometric, never a bump-mapped plane. */
      float plane = abs(dot(Q - P, geom_N)) / plane_width;
      if (support != 0) {
        uint4 other = cooperative ? srt.site_identity[lane] :
                                    texelFetch(srt.gi_surface_tx, q, 0);
        if (other.z != center.z || other.w != center.w) {
          continue;
        }
        float3 M = ddgi::oct_decode(unpackSnorm2x16(other.y));
        if (dot(geom_N, M) < 0.87f) {
          continue;
        }
        plane = max(plane, abs(dot(Q - P, M)) / plane_width);
      }
      float2 d = float2(q - p) / float(scale);
      float spatial = support == 2 ? 1.05f : 0.46f;
      float w = exp2(-spatial * dot(d, d) - 18.0f * (1.0f - align) - plane * plane);
      if (w < 0.002f) {
        continue;
      }
      float4 tap = cooperative ? srt.site_radiance[lane] :
                                 texelFetch(srt.gi_raw_tx, int3(t, 0), 0);
      sum += tap * w;
      if (assess) {
        energy_square += w * square(dot(tap.rgb, luminance_weights));
      }
      if (directional != 0) {
        float4 v = texelFetch(srt.gi_raw_tx, int3(t, 2), 0);
        if (v.w > 1.0e-6f) {
          float3 source_N = tap_normal;
          if (directional == 2) {
            /* Normalized clamped-cosine convolution: k0 = 1, k1 = 2/3.
             * Evaluate each contribution at its own source normal and at the
             * receiving normal, using exactly the same spatial support. */
            float dc = 0.282094792f * v.w;
            float3 l1 = (2.0f / 3.0f) * 0.488602512f * v.xyz;
            reference_y += w * (dc + dot(l1, source_N));
            target_y += w * (dc + dot(l1, N));
          }
          else {
            /* The cosine-sampled constant hemisphere has moment 2N/3. This
             * centered local slope is a heuristic, not a SH coefficient. */
            float3 centered = v.xyz - (2.0f / 3.0f) * source_N * v.w;
            reference_y += w * v.w;
            target_y += w * (v.w + dot(centered, N - source_N));
          }
          directed_rgb += tap.rgb * w;
        }
      }
      weight += w;
      if (srt.gi_guided) {
        uncertainty += fract(guide.w) * w;
      }
      lo = min(lo, tap.rgb);
      hi = max(hi, tap.rgb);
    }
  }
  if (directional != 0) {
    bool usable = reference_y > max(1.0e-6f, weight * 1.0e-5f);
    float ratio = usable ? target_y / reference_y : 1.0f;
    float gain = clamp(ratio, 0.85f, 1.15f);
    sum.rgb += directed_rgb * (gain - 1.0f);
    if ((srt.gi_directional & 4) != 0) {
      atomicAdd(srt.resolve_counts[64u], 1u);
      if (usable) {
        atomicAdd(srt.resolve_counts[65u], 1u);
        if (ratio != gain) {
          atomicAdd(srt.resolve_counts[66u], 1u);
        }
      }
      else {
        atomicAdd(srt.resolve_counts[67u], 1u);
      }
    }
  }
  float4 light = sum / max(weight, 1e-6f);
  if (directional != 0) {
    light.rgb = clamp(light.rgb, float3(-65000.0f), float3(65000.0f));
  }
  if (anchor) {
    float y = max(0.0f, dot(light.rgb, luminance_weights));
    float sigma = sqrt(max(energy_square / max(weight, 1.0e-6f) - square(y), 0.0f));
    float spatial_risk = sigma / (sigma + y + 0.020f);
    float thin = 1.0f - smoothstep(0.65f, 3.0f, weight);
    float demand = max(thin, smoothstep(0.14f, 0.65f, spatial_risk));
    float age = 1.0f;
    if ((srt.gi_directional & 128) != 0) {
      float4 clip = srt.gi_prev_projection * float4(P, 1.0f);
      float2 old_uv = clip.xy / max(clip.w, 1.0e-8f) * 0.5f + 0.5f;
      if (all(equal(textureSize(srt.gi_velocity_tx, 0), extent))) {
        float4 motion = texelFetch(srt.gi_velocity_tx, p, 0);
        if (motion.x != VELOCITY_INVALID) {
          old_uv = uv + velocity::unpack(motion).xy;
        }
      }
      if (clip.w > 0.0f && all(greaterThanEqual(old_uv, float2(0.0f))) &&
          all(lessThan(old_uv, float2(1.0f)))) {
        int2 old_block = clamp(int2(old_uv * float2(extent)) / 8, int2(0),
                               textureSize(srt.gi_previous_tx, 0).xy - 1);
        float4 prior = texelFetch(srt.gi_previous_tx, int3(old_block, 0), 0);
        float expected = dot(srt.gi_prev_depth_row, float4(P, 1.0f));
        if (prior.w > 0.0f && abs(prior.z - expected) < max(0.005f, 0.03f * expected)) {
          float residual = abs(y - prior.x) / (y + prior.x + 0.035f);
          demand = max(demand, smoothstep(0.12f, 0.48f, residual));
          /* Fast attack and slower release temper alternating low and high budgets. */
          demand = mix(prior.y, demand, demand > prior.y ? 0.72f : 0.27f);
          age = min(16.0f, prior.w + 1.0f);
        }
      }
    }
    float4 feedback = float4(min(y, 65000.0f), saturate(demand), min(z, 65000.0f), age);
    if (weight < 0.01f || any(isnan(feedback)) || any(isinf(feedback))) {
      feedback = float4(0.0f);
    }
    imageStore(srt.gi_demand_img, int3(block, 0), feedback);
  }
  float count = weight > 0.0f ? 1.0f : 0.0f;
  if (srt.gi_guided && weight > 0.0f) {
    count += uncertainty / weight;
  }
  if (srt.queue_holes && count == 0.0f) {
    uint dst = atomicAdd(srt.repair_cmd[3], 1u);
    uint columns = (uint(extent.x) + 7u) / 8u;
    uint capacity = columns * 64u;
    if (dst < capacity) {
      srt.repair_pixels[dst] = uint(p.y * extent.x + p.x) << 2u;
      atomicMax(srt.repair_cmd[0], dst / 64u + 1u);
      if (dst == 0u) {
        /* The first lane can retire after the overflow lane. Never shrink Y. */
        atomicMax(srt.repair_cmd[1], 1u);
        atomicExchange(srt.repair_cmd[2], 1u);
      }
    }
    else {
      uint block = (global_id.y / 8u) * columns + global_id.x / 8u;
      uint lane = (global_id.y & 7u) * 8u + (global_id.x & 7u);
      atomicOr(srt.repair_pixels[capacity + block * 2u + (lane >> 5u)], 1u << (lane & 31u));
      if (dst == capacity) {
        atomicMax(srt.repair_cmd[1], 1u + (uint(extent.y) + 7u) / 8u);
      }
    }
  }
  if (srt.count_holes && count == 0.0f) {
    atomicAdd(srt.resolve_counts[20u], 1u);
  }
  /* Exactly one outcome per native diffuse receiver. Keep the external
   * denoisers' histories and their confidence rules independent. */
  uint outcome = weight > 0.0f ? 80u : 81u;
  if (srt.gi_history && weight > 0.0f) {
    outcome = 82u;
    float4 clip = srt.gi_prev_projection * float4(P, 1.0f);
    float2 prev_uv = clip.xy / max(clip.w, 1e-8f) * 0.5f + 0.5f;
    if (all(equal(textureSize(srt.gi_velocity_tx, 0), extent))) {
      float4 v = texelFetch(srt.gi_velocity_tx, p, 0);
      if (v.x != VELOCITY_INVALID) {
        prev_uv = uv + velocity::unpack(v).xy;
      }
    }
    if (clip.w > 0.0f && all(greaterThanEqual(prev_uv, float2(0.0f))) &&
        all(lessThan(prev_uv, float2(1.0f)))) {
      int2 h = int2(prev_uv * float2(extent));
      float4 old = texelFetch(srt.gi_previous_tx, int3(h, 1), 0);
      float z_prev = dot(srt.gi_prev_depth_row, float4(P, 1.0f));
      if (!(old.w > 0.0f)) {
        outcome = 83u;
      }
      else if (!(dot(ddgi::oct_decode(old.xy), N) > 0.95f)) {
        outcome = 84u;
      }
      else if (!(abs(old.z - z_prev) < max(0.001f, abs(z_prev) * 0.007f))) {
        outcome = 85u;
      }
      else {
        float4 history = texelFetch(srt.gi_previous_tx, int3(h, 0), 0);
        float3 bounded = clamp(history.rgb, lo, hi);
        float confidence = exp2(-5.0f * abs(history.a - light.a));
        outcome = 87u;
        if (adaptive) {
          /* Ignore changes within the currently supported range. Measure
           * excursion before clipping so a newly exposed surface cannot
           * inherit an old, mature sample count merely by matching depth. */
          float3 y = float3(0.2722f, 0.6741f, 0.0537f);
          float residual = dot(abs(history.rgb - bounded), y);
          float scale_y = dot(abs(history.rgb) + abs(light.rgb), y) + 0.02f;
          float change = smoothstep(0.20f, 0.72f, residual / scale_y);
          confidence *= 1.0f - change;
          if (change > 0.0f) {
            outcome = 86u;
          }
        }
        count += min(old.w, 11.0f) * confidence;
        light.rgb = mix(bounded, light.rgb, 1.0f / count);
      }
    }
  }
  if ((srt.gi_directional & 4) != 0) {
    atomicAdd(srt.resolve_counts[outcome], 1u);
  }
  imageStore(srt.gi_resolved_img, int3(p, 0), light);
  imageStore(srt.gi_resolved_img, int3(p, 1), float4(ddgi::oct_encode(N), min(z, 65000.0f), count));
}

struct DiffuseWavelet {
  [[sampler(2)]] sampler2D gi_velocity_tx;
  [[sampler(3)]] sampler2DArray gi_previous_tx;
  [[push_constant]] const bool gi_history;
  [[push_constant]] const float4x4 gi_prev_projection;
  [[push_constant]] const float4 gi_prev_depth_row;
  [[sampler(0)]] sampler2DArray gi_source_tx;
  [[sampler(1)]] sampler2DDepth gi_depth_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2DArray gi_dest_img;
  [[push_constant]] const int gi_stride;
  [[push_constant]] const int gi_policy;
};

/* The base two passes are unchanged. Static adaptive rendering adds four
 * variance-controlled levels on irradiance alone, smoothing the variance with
 * the same geometry weights and restoring the count before returning. */
[[compute, local_size(8, 8)]]
void gi_wavelet([[resource_table]] DiffuseWavelet &srt,
                [[resource_table]] const draw::View &views,
                [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 extent = imageSize(srt.gi_dest_img).xy;
  if (any(greaterThanEqual(p, extent))) {
    return;
  }
  float4 g = texelFetch(srt.gi_source_tx, int3(p, 1), 0);
  float4 c = texelFetch(srt.gi_source_tx, int3(p, 0), 0);
  bool guided = srt.gi_policy > 0 && srt.gi_policy < 4;
  bool extra = srt.gi_policy >= 2;
  float base_count = g.w >= 1.0f ? 1.0f : g.w > 0.0f ? 0.5f : g.w;
  float uncertainty = saturate((g.w - base_count) / 0.375f);
  if (srt.gi_policy == 3) {
    g.w = base_count;
  }
  float gate = 1.0f;
  if (guided && extra) {
    gate = smoothstep(0.0f, 0.22f, uncertainty);
  }
  /* A mature native history has already passed reprojection, geometry
   * validation and one spatial pass. Do not widen its support indefinitely. */
  if (srt.gi_policy == 4 && g.w >= 8.0f) {
    gate = 0.0f;
  }
  if (g.w <= 0.0f || gate <= 0.0f) {
    imageStore(srt.gi_dest_img, int3(p, 1), g);
    imageStore(srt.gi_dest_img, int3(p, 0), c);
    return;
  }
  const ViewMatrices view = views.get(0);
  float3 N = ddgi::oct_decode(g.xy);
  float2 inv = 1.0f / float2(extent);
  float z = reverse_z::read(texelFetch(srt.gi_depth_tx, p, 0).r);
  float3 P = view.point_screen_to_world(float3((float2(p) + 0.5f) * inv, z));
  float width = clamp(abs(g.z) * 0.0015f, 0.0005f, 0.015f);
  float3 luma = float3(0.2722f, 0.6741f, 0.0537f);
  float3 lo = c.rgb;
  float3 hi = c.rgb;
  float3 sum = c.rgb;
  float peak = dot(c.rgb, luma);
  float3 peak_rgb = c.rgb;
  float peak_weight = 1.0f;
  float moment = square(dot(c.rgb, luma));
  float weight = 1.0f;
  float noise = uncertainty;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      int2 q = p + int2(i, j) * srt.gi_stride;
      if ((i == 0 && j == 0) || any(lessThan(q, int2(0))) || any(greaterThanEqual(q, extent))) {
        continue;
      }
      float4 h = texelFetch(srt.gi_source_tx, int3(q, 1), 0);
      if (h.w <= 0.0f) {
        continue;
      }
      float3 M = ddgi::oct_decode(h.xy);
      float a = dot(N, M);
      if (a < 0.86f) {
        continue;
      }
      float d = reverse_z::read(texelFetch(srt.gi_depth_tx, q, 0).r);
      float3 Q = view.point_screen_to_world(float3((float2(q) + 0.5f) * inv, d));
      float plane = max(abs(dot(Q - P, N)), abs(dot(Q - P, M))) / width;
      float4 tap = texelFetch(srt.gi_source_tx, int3(q, 0), 0);
      float w = exp2(-0.40f * float(i * i + j * j) - 22.0f * (1.0f - a) -
                     plane * plane - 2.0f * abs(tap.a - c.a));
      if (guided) {
        float base = h.w >= 1.0f ? 1.0f : 0.5f;
        noise += saturate((h.w - base) / 0.375f) * w;
      }
      if (srt.gi_history && w > 0.05f) {
        lo = min(lo, tap.rgb);
        hi = max(hi, tap.rgb);
      }
      if (srt.gi_policy < 0 && w > 0.05f && dot(tap.rgb, luma) > peak) {
        peak = dot(tap.rgb, luma);
        peak_rgb = tap.rgb;
        peak_weight = w;
      }
      sum += w * tap.rgb;
      moment += w * square(dot(tap.rgb, luma));
      weight += w;
    }
  }
  if (guided && srt.gi_policy != 3) {
    g.w = base_count + 0.375f * noise / weight;
  }
  if (srt.gi_policy < 0 && weight - peak_weight > 2.0f && peak > 1.0e-6f) {
    /* Estimate the local scale without the brightest contributor. Limit
     * only isolated excess, in scene-linear units, preserving its hue. */
    float rest = max(0.0f, dot(sum - peak_rgb * peak_weight, luma));
    float limit = 6.0f * rest / (weight - peak_weight);
    float ratio = max(0.0f, 1.0f - limit / peak);
    sum -= peak_weight * peak_rgb * (0.85f * ratio * ratio);
  }
  float3 mean = sum / weight;
  float y2 = square(dot(mean, luma));
  float variance = max(0.0f, moment / weight - y2);
  float strength = mix(0.65f, 1.0f, saturate(variance / max(y2 * 0.05f, 1.0e-10f)));
  float4 light = float4(mix(c.rgb, mean, strength * gate), c.a);
  float count = g.w;
  float2 uv = (float2(p) + 0.5f) * inv;
  if (srt.gi_history) {
    float4 clip = srt.gi_prev_projection * float4(P, 1.0f);
    float2 prev_uv = clip.xy / max(clip.w, 1e-8f) * 0.5f + 0.5f;
    if (all(equal(textureSize(srt.gi_velocity_tx, 0), extent))) {
      float4 v = texelFetch(srt.gi_velocity_tx, p, 0);
      if (v.x != VELOCITY_INVALID) {
        prev_uv = uv + velocity::unpack(v).xy;
      }
    }
    if (clip.w > 0.0f && all(greaterThanEqual(prev_uv, float2(0.0f))) &&
        all(lessThan(prev_uv, float2(1.0f)))) {
      float z_prev = dot(srt.gi_prev_depth_row, float4(P, 1.0f));
      /* Reproject irradiance at subpixel precision. Reject foreign surfaces
       * before interpolation and limit history at disocclusions. */
      float2 pos = prev_uv * float2(extent) - 0.5f;
      int2 origin = int2(floor(pos));
      float2 f = fract(pos);
      float coverage = 0.0f;
      float age = 0.0f;
      float4 history = float4(0.0f);
      for (int k = 0; k < 4; k++) {
        int2 offset = int2(k & 1, k >> 1);
        int2 q = origin + offset;
        if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, extent))) {
          continue;
        }
        float4 old = texelFetch(srt.gi_previous_tx, int3(q, 1), 0);
        if (old.w <= 0.0f || dot(ddgi::oct_decode(old.xy), N) < 0.95f ||
            abs(old.z - z_prev) > max(0.001f, abs(z_prev) * 0.008f)) {
          continue;
        }
        float2 b = 1.0f - abs(f - float2(offset));
        float w = b.x * b.y;
        coverage += w;
        age += old.w * w;
        history += texelFetch(srt.gi_previous_tx, int3(q, 0), 0) * w;
      }
      if (coverage > 0.01f) {
        history /= coverage;
        /* A single random secondary hit is not a visibility change. Keep
         * small distance fluctuations inside a dead band. */
        float confidence = 1.0f - smoothstep(0.16f, 0.45f, abs(history.a - light.a));
        count += min(age, 11.0f * coverage) * confidence;
        /* A rare emitter may be entirely absent from the current footprint.
         * Reduce the history age outside the local envelope instead of
         * overwriting accumulated irradiance with a noisy neighborhood bound. */
        float3 margin = hi - lo + 0.5f * abs(light.rgb);
        float3 bounded = clamp(history.rgb, lo - margin, hi + margin);
        float error = length(history.rgb - bounded) /
                      max(1.0e-6f, length(history.rgb) + length(light.rgb));
        count = mix(count, min(count, 4.0f), smoothstep(0.10f, 0.75f, error));
        light = mix(history, light, 1.0f / count);
      }
    }
  }
  g.w = count;
  imageStore(srt.gi_dest_img, int3(p, 1), g);
  imageStore(srt.gi_dest_img, int3(p, 0), light);
}


}  // namespace eevee::hwrt

PipelineCompute eevee_hwrt_sky_build(eevee::hwrt::sky_build);
PipelineCompute eevee_hwrt_receivers(eevee::hwrt::queue_receivers);
PipelineCompute eevee_hwrt_grid_classify(eevee::hwrt::grid_classify);
PipelineCompute eevee_hwrt_grid_invalidate(eevee::hwrt::invalidate_grid);
PipelineCompute eevee_hwrt_grid_merge(eevee::hwrt::grid_merge);
PipelineCompute eevee_hwrt_grid_query(eevee::hwrt::grid_query);
PipelineCompute eevee_hwrt_gi_trace(eevee::hwrt::gi_trace);
PipelineCompute eevee_hwrt_gi_wavelet(eevee::hwrt::gi_wavelet);
PipelineCompute eevee_hwrt_gi_resolve(eevee::hwrt::gi_resolve);
