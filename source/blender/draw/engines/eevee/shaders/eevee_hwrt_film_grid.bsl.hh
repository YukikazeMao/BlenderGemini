/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "eevee_camera_shared.hh"
#include "gpu_shader_math_vector_reduce.bsl.hh"

namespace eevee::film_grid {

/* Film sensor to pinhole map. All math inside the polynomial is in the
 * lens domain, before undoing aspect, squeeze and auto-fit. */
float2 polynomial(float2 p, float3 k, float2 t)
{
  float r2 = dot(p, p);
  float radial = 1.0f + r2 * (k.x + r2 * (k.y + r2 * k.z));
  return p * radial + 2.0f * dot(t, p) * p + r2 * t;
}

float2 lens_scale(const CameraData &cam, float2 size)
{
  return float2(size.x / (size.y * max(cam.brown_conrady_p.z, 0.25f)), 1.0f);
}

float2 sensor_to_pinhole(float2 q, const CameraData &cam, float2 size)
{
  if (cam.brown_conrady_k.w <= 0.5f) {
    return q;
  }
  float2 scale = lens_scale(cam, size);
  float2 p = (q / size - 0.5f) * (2.0f * cam.brown_conrady_p.w) * scale;
  float2 uv = polynomial(p, cam.brown_conrady_k.xyz, cam.brown_conrady_p.yx);
  return (uv * (0.5f / scale) + 0.5f) * size;
}

/* The caller has rejected differing lens snapshots. The old UV is in
 * pinhole space, in pixels of the old Film after removing camera overscan. */
bool pinhole_to_sensor(float2 pin, float2 start, const CameraData &cam, float2 size, float2 &q)
{
  q = pin;
  if (cam.brown_conrady_k.w <= 0.5f) {
    return true;
  }
  float2 scale = lens_scale(cam, size);
  float fit = cam.brown_conrady_p.w;
  if (!(fit > 1.0e-5f)) {
    return false;
  }
  float2 target = (pin / size - 0.5f) * 2.0f * scale;
  float2 p = (start / size - 0.5f) * (2.0f * fit) * scale;
  float3 k = cam.brown_conrady_k.xyz;
  float2 t = cam.brown_conrady_p.yx;
  for (int i = 0; i < 5; ++i) {
    float r2 = dot(p, p);
    float radial = 1.0f + r2 * (k.x + r2 * (k.y + r2 * k.z));
    float deriv = 2.0f * (k.x + r2 * (2.0f * k.y + 3.0f * r2 * k.z));
    float2 diagonal = float2(radial + 2.0f * dot(t, p)) + p * p * deriv + 4.0f * t * p;
    float cross_term = p.x * p.y * deriv + 2.0f * dot(t, p.yx);
    float det = diagonal.x * diagonal.y - cross_term * cross_term;
    float norm = max(1.0f, dot(diagonal, diagonal) + 2.0f * cross_term * cross_term);
    if (!(det > norm * 1.0e-4f && diagonal.x > 0.0f)) {
      return false;
    }
    float2 error = polynomial(p, k, t) - target;
    if (reduce_max(abs(error) * size / scale) < 0.02f) {
      break;
    }
    float2 step = (diagonal.yx * error - cross_term * error.yx) / det;
    p -= step * min(1.0f, 0.5f / max(1.0e-6f, length(step)));
  }
  q = (p / (2.0f * fit * scale) + 0.5f) * size;
  float2 residual = abs(sensor_to_pinhole(q, cam, size) - pin);
  return all(lessThanEqual(residual, float2(0.05f)));
}
}  // namespace eevee::film_grid
