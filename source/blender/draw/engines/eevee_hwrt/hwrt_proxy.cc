/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** Shadow-only geometry for raster primitives. No visibility in reflection or GI rays. */
#include "engines/eevee/eevee_instance.hh"
#include "hwrt_options.hh"

#include "BKE_curves.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_particle.h"
#include "GPU_ray_tracing.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_particle_types.h"
#include "DNA_pointcloud_types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace blender::eevee {
namespace {

constexpr int ring_size = 8;
constexpr int latitude = 8;
constexpr int longitude = 12;
constexpr int sphere_triangles = (latitude - 1) * 2 * longitude;
constexpr int segment_triangles = 4 * ring_size;

/* The AS reads only positions and triangles. No need to materialize UV maps or edges. */
struct Triangles {
  Vector<float3> vertices;
  Vector<int3> indices;

  void sphere(const float4 &sphere)
  {
    const int base = int(vertices.size());
    const float3 c = sphere.xyz();
    const float r = sphere.w;
    vertices.append(c + float3(0, 0, r));
    for (int i = 1; i < latitude; i++) {
      const float t = float(M_PI) * i / latitude;
      for (int j = 0; j < longitude; j++) {
        const float phi = float(2.0 * M_PI) * j / longitude;
        vertices.append(c + r * float3(sinf(t) * cosf(phi), sinf(t) * sinf(phi), cosf(t)));
      }
    }
    const int last = int(vertices.size());
    vertices.append(c - float3(0, 0, r));
    for (int j = 0; j < longitude; j++) {
      const int k = (j + 1) % longitude;
      indices.append(int3(base, base + 1 + j, base + 1 + k));
      for (int i = 1; i < latitude - 1; i++) {
        const int v = base + 1 + (i - 1) * longitude;
        indices.append(int3(v + j, v + longitude + j, v + longitude + k));
        indices.append(int3(v + j, v + longitude + k, v + k));
      }
      indices.append(int3(last, last - longitude + k, last - longitude + j));
    }
  }

  void segment(const float4 &a, const float4 &b)
  {
    const int base = int(vertices.size());
    const float3 axis = math::normalize(b.xyz() - a.xyz());
    const float3 x = math::normalize(math::orthogonal(axis));
    const float3 y = math::cross(axis, x);
    vertices.append(a.xyz());
    vertices.append(b.xyz());
    for (int j = 0; j < ring_size; j++) {
      const float angle = float(2.0 * M_PI) * j / ring_size;
      const float3 direction = x * cosf(angle) + y * sinf(angle);
      vertices.append(a.xyz() + direction * a.w);
      vertices.append(b.xyz() + direction * b.w);
      const int v = base + 2 + j * 2;
      const int w = base + 2 + ((j + 1) % ring_size) * 2;
      indices.append(int3(v, w, w + 1));
      indices.append(int3(v, w + 1, v + 1));
      indices.append(int3(base, w, v));
      indices.append(int3(base + 1, v + 1, w + 1));
    }
  }

  std::shared_ptr<Mesh> release_mesh() const
  {
    Mesh *mesh = BKE_mesh_new_nomain(int(vertices.size()), 0, int(indices.size()), int(indices.size() * 3));
    mesh->vert_positions_for_write().copy_from(vertices.as_span());
    MutableSpan<int> offset = mesh->face_offsets_for_write();
    MutableSpan<int> corners = mesh->corner_verts_for_write();
    for (int i : indices.index_range()) {
      offset[i] = i * 3;
      for (int j = 0; j < 3; j++) {
        corners[i * 3 + j] = indices[i][j];
      }
    }
    offset.last() = int(corners.size());
    return std::shared_ptr<Mesh>(mesh, [](Mesh *p) { BKE_id_free(nullptr, p); });
  }
};

bool valid_sample(const float4 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
         std::isfinite(v.w) && v.w >= 0.0f;
}

}  // namespace

bool RTSceneModule::sync_shadow_proxy(const ObjectHandle &object,
                                       const HairParticleInfo *particles,
                                       int slot)
{
  const auto &settings = hwrt::options();
  if (!enabled_ || !consumers_.shadows || object.is_range() ||
      !settings.extended_shadows(inst_.scene->hwrt.shadow_policy) ||
      !hwrt::Options::flag("BLENDER_HWRT_PROXY", true))
  {
    return false;
  }
  const Object *ob = object.object;
  const bool points = !particles && ob->type == OB_POINTCLOUD;
  float4x4 proxy_transform = object.object_to_world();
  const bool procedural = points && settings.stage >= 3 &&
                          GPU_ray_query_aabb_support() &&
                          hwrt::Options::flag("BLENDER_HWRT_POINT_AABB", true);
  const int available = hwrt::Options::integer(
      "BLENDER_HWRT_PROXY_TRIANGLES", 1024 * 1024, 0, 16 * 1024 * 1024) - proxy_triangles_;
  int triangles = 0;
  Vector<float4> samples;
  auto add_segment = [&](float4 a, float4 b) {
    if (!valid_sample(a) || !valid_sample(b)) {
      return false;
    }
    if ((a.w > 0.0f || b.w > 0.0f) && math::distance_squared(a.xyz(), b.xyz()) > 1e-20f) {
      triangles += segment_triangles;
      if (triangles > available) {
        return false;
      }
      samples.append(a);
      samples.append(b);
    }
    return true;
  };
  if (points) {
    const PointCloud &cloud = *id_cast<const PointCloud *>(ob->data);
    if (cloud.type != PointCloudType::Points) {
      return false;
    }
    /* draw::pointcloud::object_to_world uses RMS scale for a circular
     * billboard, not the ellipsoid produced by transforming a local sphere.
     * Bake only the linear part. Translation stays cheap at the TLAS level. */
    const float3x3 linear(proxy_transform);
    const float scale = std::sqrt((math::length_squared(linear[0]) +
                                   math::length_squared(linear[1]) +
                                   math::length_squared(linear[2])) /
                                  3.0f);
    const float3 origin = proxy_transform.location();
    if (!(scale > 0.0f) || !std::isfinite(scale) || !std::isfinite(math::reduce_min(origin)) ||
        !std::isfinite(math::reduce_max(origin))) {
      return false;
    }
    proxy_transform = float4x4::identity();
    proxy_transform.location() = origin;
    const Span<float3> pos = cloud.positions();
    const VArray<float> radii = cloud.radius();
    for (const int i : pos.index_range()) {
      const float4 p(linear * pos[i], radii[i] * scale);
      if (!valid_sample(p)) {
        return false;
      }
      if (p.w > 0.0f) {
        triangles += procedural ? 1 : sphere_triangles;
        if (triangles > available) {
          return false;
        }
        samples.append(p);
      }
    }
  }
  else if (particles) {
    /* Path cache is in emitter world space. Apply the instance transform only once. */
    const ParticleSystem &system = particles->psys;
    const ParticleSettings &part = *system.part;
    auto append_paths = [&](ParticleCacheKey **paths, int count) {
      if (paths == nullptr) {
        return true;
      }
      for (int i = 0; i < count; i++) {
        const ParticleCacheKey *path = paths[i];
        if (!path) {
          return false;
        }
        float4 prev(0);
        for (int j = 0; j <= path->segments; j++) {
          const float t = 1.0f - std::clamp(path[j].time, 0.0f, 1.0f);
          const float power = part.shape < 0.0f ? 1.0f + part.shape :
                                                   1.0f / std::max(1.0f - part.shape, 1.0e-5f);
          const float r = (j == path->segments && (part.shape_flag & PART_SHAPE_CLOSE_TIP)) ?
                              0.0f :
                              (std::pow(t, power) * (part.rad_root - part.rad_tip) + part.rad_tip) *
                                  part.rad_scale * 0.5f;
          const float4 p(math::transform_point(ob->world_to_object(), float3(path[j].co)), r);
          if (j > 0 && !add_segment(prev, p)) {
            return false;
          }
          prev = p;
        }
      }
      return true;
    };
    if ((!system.childcache || (part.draw & PART_DRAW_PARENT)) &&
        !append_paths(system.pathcache, system.totpart)) {
      return false;
    }
    if (!append_paths(system.childcache, system.totchild * part.disp / 100)) {
      return false;
    }
  }
  else if (ob->type == OB_CURVES) {
    const auto &curves = id_cast<const Curves *>(ob->data)->geometry.wrap();
    const Span<float3> pos = curves.evaluated_positions();
    const auto ranges = curves.evaluated_points_by_curve();
    const VArray<bool> cyclic = curves.cyclic();
    const VArraySpan<float> source(curves.radius());
    Array<float> radii(pos.size());
    curves.interpolate_to_evaluated(source, radii.as_mutable_span());
    for (const int i : curves.curves_range()) {
      const IndexRange range = ranges[i];
      if (range.size() < 2) {
        continue;
      }
      for (int j = range.first(); j < range.last() + int(cyclic[i]); j++) {
        const int k = j == range.last() ? int(range.first()) : j + 1;
        if (!add_segment(float4(pos[j], std::max(0.0f, radii[j])),
                         float4(pos[k], std::max(0.0f, radii[k])))) {
          return false;
        }
      }
    }
  }
  if (samples.is_empty()) {
    return false;
  }

  const ObjectKey key(object);
  ShadowProxy &entry = shadow_proxies_.lookup_or_add_default(key);
  const bool rebuild = !entry.mesh || entry.points != points || entry.procedural != procedural ||
                       entry.samples.as_span() != samples.as_span();
  if (rebuild) {
    Triangles output;
    for (int i = 0; i < samples.size(); i += points ? 1 : 2) {
      if (procedural) {
        /* CPU bounds and record indices only. Never sent as triangle geometry. */
        const float3 c = samples[i].xyz();
        const float r = samples[i].w;
        const int base = int(output.vertices.size());
        output.vertices.append(c - float3(r));
        output.vertices.append(c + float3(r));
        output.vertices.append(c + float3(-r, r, r));
        output.indices.append(int3(base, base + 1, base + 2));
      }
      else if (points) {
        output.sphere(samples[i]);
      }
      else {
        output.segment(samples[i], samples[i + 1]);
      }
    }
    entry.mesh = output.release_mesh();
    entry.samples = std::move(samples);
    entry.points = points;
    entry.procedural = procedural;
  }
  entry.active = true;
  const int64_t before = pending_instances_.size();
  sync_mesh_object(ob, proxy_transform, entry.mesh.get(), slot);
  if (before == pending_instances_.size()) {
    return false;
  }
  proxy_triangles_ += triangles;
  InstanceRecord &rec = pending_instances_.last();
  if (procedural) {
    pending_meshes_.lookup(rec.key).spheres = entry.samples;
  }
  rec.blocker_set = object.get_blocker_shadow_set();
  rec.draw_id = inst_.lights.receiver_draw_id(key);
  if (track_surfaces_) {
    surface_ids_.append(key);
  }
  if (settings.stats) {
    std::fprintf(stderr,
                 "HWRTProxy type=%s triangles=%d aabbs=%d rebuild=%d mask=%u draw=%u\n",
                 points ? "point" : particles ? "hair" : "curve",
                 procedural ? 0 : triangles, procedural ? triangles : 0,
                 int(rebuild), uint(rec.ray_mask), rec.draw_id);
  }
  return true;
}

}  // namespace blender::eevee
