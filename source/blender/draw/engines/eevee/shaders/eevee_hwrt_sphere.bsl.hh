/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

namespace eevee::hwrt {

/* The object-space direction must not be normalized: t remains in the original
 * ray's units even on reflected and non-uniformly scaled instances. AABB hits
 * are only candidates. Return the exit when the near root is behind tmin. */
float sphere_hit(float4 sphere, float3 origin, float3 direction, float tmin, float tmax)
{
  float a = dot(direction, direction);
  if (!(a > 1.0e-24f) || !(sphere.w > 0.0f)) {
    return -1.0f;
  }
  float3 oc = origin - sphere.xyz;
  float middle = -dot(oc, direction) / a;
  float3 radial = oc + middle * direction;
  float h2 = (sphere.w * sphere.w - dot(radial, radial)) / a;
  if (!(h2 >= 0.0f)) {
    return -1.0f;
  }
  float h = sqrt(h2);
  float t = middle - h >= tmin ? middle - h : middle + h;
  return t >= tmin && t < tmax ? t : -1.0f;
}

/* Shared candidate tests for primary shadows, mirror and existing GI rays.
 * Always sample the opacity atlas at the exact same UV and base mip. */
struct OpacityAtlas {
  [[sampler(28)]] sampler2DArray opacity_repeat_tx;
  [[sampler(29)]] sampler2DArray opacity_clamp_tx;
  float evaluate(float4 info, float4 u, float4 v, uint4 uv_tri, float2 bary) const
  {
    if (uv_tri.w == 0xffffffffu) {
      return -1.0f;
    }
    float2 uv = unpackHalf2x16(uv_tri.x) * (1.0f - bary.x - bary.y) +
                unpackHalf2x16(uv_tri.y) * bary.x + unpackHalf2x16(uv_tri.z) * bary.y;
    float2 st = float2(dot(u.xyz, float3(uv, 1.0f)), dot(v.xyz, float3(uv, 1.0f)));
    int flags = int(u.w);
    int extend = flags & 3;
    if (extend == 2 && (any(lessThan(st, float2(0.0f))) || any(greaterThan(st, float2(1.0f))))) {
      return saturate(v.w);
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
    return saturate(value * info.x + v.w);
  }
};

}  // namespace eevee::hwrt
