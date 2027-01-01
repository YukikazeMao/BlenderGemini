/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Shared code between host and client code-bases.
 */

#pragma once

#include "eevee_defines.hh"
#include "eevee_transform.hh"

#ifndef GPU_SHADER
#  include "BLI_math_bits.hh"

namespace blender::eevee {
#endif

#define LIGHT_NO_SHADOW -1

/**
 * Index inside the world sun buffer.
 * In the case the world uses the light path node, multiple suns can be extracted from the world.
 */
enum [[host_shared]] WorldSunIndex : uint32_t {
  /** When the world node-tree doesn't use the light path node, there is only 1 extracted. */
  WORLD_SUN_COMBINED = 0u,

  /* Index of each components. */
  WORLD_SUN_DIFFUSE = 0u,
  WORLD_SUN_GLOSSY = 1u,

  WORLD_SUN_MAX = 2u,
};

enum [[host_shared]] eLightType : uint32_t {
  LIGHT_SUN = 0u,
  LIGHT_SUN_ORTHO = 1u,
  /* Point light. */
  LIGHT_OMNI_SPHERE = 10u,
  LIGHT_OMNI_DISK = 11u,
  /* Spot light. */
  LIGHT_SPOT_SPHERE = 12u,
  LIGHT_SPOT_DISK = 13u,
  /* Area light. */
  LIGHT_RECT = 20u,
  LIGHT_ELLIPSE = 21u
};

enum [[host_shared]] LightFlag : uint32_t {
  /* True if the light shape should be invisible to camera rays. */
  LIGHT_CAMERA_HIDDEN = 1u << 0u,
  /* True if the light uses jittered soft shadows. */
  LIGHT_USE_SHADOW_JITTER = 1u << 1u,
  LIGHT_PROJECTION_JITTER = 1u << 2u,
  /* Preserve an explicit zero-angle Sun when other lamps need diffuse denoising. */
  LIGHT_HARD_SUN_IN_VOLUME = 1u << 3u,
  /** Only used by the deferred HWRT shader. Keep VSM allocations for all other paths. */
  LIGHT_HWRT_SHADOW = 1u << 4u,
  LIGHT_HWRT_SOFT = 1u << 5u,
  LIGHT_HWRT_WORLD = 1u << 6u,
};

#define LIGHT_STYLE_NONE 0
#define LIGHT_STYLE_IMAGE 1
#define LIGHT_STYLE_LEAVES 2
#define LIGHT_STYLE_CLOUDS 3
#define LIGHT_STYLE_CAUSTICS 4
#define LIGHT_STYLE_IES 5
#define LIGHT_STYLE_DISCO 6
#define LIGHT_STYLE_BLINDS 7
#define LIGHT_STYLE_WINDOW 8
#define LIGHT_STYLE_STARBURST 9
#define LIGHT_STYLE_AURORA 10
#define LIGHT_STYLE_FIRE 11
#define LIGHT_STYLE_PRISM 12
#define LIGHT_STYLE_RAIN 13

#define LIGHT_STYLE_FLAG_INVERT (1u << 0u)
#define LIGHT_STYLE_FLAG_WORLD_SPACE (1u << 1u)
#define LIGHT_STYLE_FLAG_NO_BORDER_FADE (1u << 2u)

#define LIGHT_BLOCKER_SHAPE_GPU_MESH 0
#define LIGHT_BLOCKER_SHAPE_GPU_BOX 1
#define LIGHT_BLOCKER_SHAPE_GPU_SPHERE 2
#define LIGHT_BLOCKER_SHAPE_GPU_CYLINDER 3

#define LIGHT_BLOCKER_FLAG_GPU_ENABLED (1u << 0u)
#define LIGHT_BLOCKER_FLAG_GPU_INVERT (1u << 1u)

struct [[host_shared]] LightBlockerData {
  /** Maps world-space P into blocker local normalized bounds [-1, 1]^3. */
  float4x4 world_to_normalized;
  /** x: intensity [0..100], y: softness [0..1], z: shape (0..3), w: flags. */
  float4 params;
  /** x: sdf_layer (-1 if none), y: sdf_layer_count, z/w: unused. */
  float4 sdf_info;
};

struct [[host_shared]] LightCollectionOverrideData {
  /** x: collection bit [0..63], y: floatBitsToUint(intensity), z/w: unused. */
  uint4 data;
};

static inline bool is_area_light(eLightType type)
{
  return type >= LIGHT_RECT;
}

static inline bool is_point_light(eLightType type)
{
  return type >= LIGHT_OMNI_SPHERE && type <= LIGHT_SPOT_DISK;
}

static inline bool is_spot_light(eLightType type)
{
  return type == LIGHT_SPOT_SPHERE || type == LIGHT_SPOT_DISK;
}

static inline bool is_sphere_light(eLightType type)
{
  return type == LIGHT_SPOT_SPHERE || type == LIGHT_OMNI_SPHERE;
}

static inline bool is_oriented_disk_light(eLightType type)
{
  return type == LIGHT_SPOT_DISK || type == LIGHT_OMNI_DISK;
}

static inline bool is_sun_light(eLightType type)
{
  return type < LIGHT_OMNI_SPHERE;
}

static inline bool is_local_light(eLightType type)
{
  return type >= LIGHT_OMNI_SPHERE;
}

struct [[host_shared]] LightLocalCommon {
  /** Shift to apply to the light origin to get the shadow projection origin. In light space. */
  packed_float3 shadow_position;
  /** Radius of the light for shadow ray casting. Simple scaling factor for rectangle lights. */
  float shadow_radius;
  /** Radius of the light for shading. Bounding radius for rectangle lights. */
  float shape_radius;
  /** Maximum influence radius. Used for culling. Equal to clip far distance. */
  float influence_radius_max;
  /** Influence radius (inverted and squared) adjusted for Surface Volume power. */
  float influence_radius_invsqr_surface;
  float influence_radius_invsqr_volume;
};

/* Untyped local light data. Gets reinterpreted to LightSpotData and LightAreaData.
 * Allow access to local light common data without casting. */
struct [[host_shared]] LightLocalData {
  struct LightLocalCommon local;

  /** Number of allocated tilemap for this local light. */
  int tilemaps_count; /* Leaked from LightLocalCommon because of alignment. */
  float projection_shift_x;
  float projection_shift_y;
  float _pad2;

  float2 _pad3;
  float _pad4;
  float _pad5;
};

/* Despite the name, is also used for omni light. */
struct [[host_shared]] LightSpotData {
  struct LightLocalCommon local;

  /** Number of allocated tilemap for this local light. */
  int tilemaps_count; /* Leaked from LightLocalCommon because of alignment. */
  float _pad0;
  float _pad1;
  /** Scale and bias to spot equation parameter. Used for adjusting the falloff. */
  float spot_mul;

  /** Inverse spot size (in X and Y axes). */
  float2 spot_size_inv;
  /** Spot angle tangent. */
  float spot_tan;
  float spot_bias;
};

struct [[host_shared]] LightAreaData {
  struct LightLocalCommon local;

  /** Number of allocated tilemap for this local light. */
  int tilemaps_count; /* Leaked from LightLocalCommon because of alignment. */
  float _pad0;
  float _pad1;
  float _pad2;

  /** Shape size. */
  float2 size;
  /** Scale to apply on top of `size` to get shadow tracing shape size. */
  float shadow_scale;
  float _pad6;
};

struct [[host_shared]] LightSunData {
  /* Sun direction for shading. Use object_to_world for getting into shadow space. */
  packed_float3 direction;
  /* Radius of the sun disk, one unit away from a shading point. */
  float shape_radius;

  /** --- Shadow Data --- */
  /** Offset of the LOD min in LOD min tile units. Split positive and negative for bit-shift. */
  int2 clipmap_base_offset_neg;
  int2 clipmap_base_offset_pos;

  /** Angle covered by the light shape for shadow ray casting. */
  float shadow_angle;
  float shadow_angle_cos;
  float _pad3;
  float _pad4;

  /** Offset to convert from world units to tile space of the clipmap_lod_max. */
  float2 clipmap_origin;
  /** Clip-map LOD range to avoid sampling outside of valid range. */
  int clipmap_lod_min;
  int clipmap_lod_max;
};

struct [[host_shared]] LightData {
  /**
   * Normalized object to world matrix. Stored transposed for compactness.
   * Used for shading and shadowing local lights, or shadowing sun lights.
   * IMPORTANT: Not used for shading sun lights as this matrix is jittered.
   */
  struct Transform object_to_world;

  /** Power depending on shader type. Referenced by LightingType. */
  float4 power_factor;
  float shape_power;
  float point_power;

  uint resource_id;

  enum LightFlag flags;

  /** Light Color. */
  packed_float3 color;
  /** Light Type. */
  enum eLightType type;

  /** --- Shadow Data --- */
  /** Near clip distances. Float stored as orderedIntBitsToFloat for atomic operations. */
  int clip_near;
  int clip_far;
  /** Index of the first tile-map. Set to LIGHT_NO_SHADOW if light is not casting shadow. */
  int tilemap_index;
  /* Radius in pixels for shadow filtering. */
  float filter_radius;

  /* Shadow Map resolution bias. */
  float lod_bias;
  /* Shadow Map resolution maximum resolution. */
  float lod_min;
  uint2 light_set_membership;

  /** Distance falloff & stylized light projection. */
  float falloff_strength;
  float falloff_ref_distance;
  int style_mode;
  int style_cookie_layer;

  float4 style_params0;
  float4 style_params1;
  /** Mapping node transform (offset.xyz + coord_mode.w, rot.xyz + volume_contrast.w, scale.xyz). */
  float4 style_tex_offset;
  float4 style_tex_rot;
  float4 style_tex_scale;
  /** x: blocker_offset, y: blocker_count, z: override_offset, w: override_count. */
  uint4 blocker_and_override;
  /** Face-space center, half extent (zero disables crop), and cube face index. */
  float4 shadow_focus;

  union {
    LightLocalData local;
    LightSpotData spot;
    LightAreaData area;
    LightSunData sun;
  };

  float3 x_axis() const
  {
    return object_to_world.x_axis();
  }

  float volume_contrast() const
  {
    return style_tex_rot.w;
  }
  float3 y_axis() const
  {
    return object_to_world.y_axis();
  }
  float3 z_axis() const
  {
    return object_to_world.z_axis();
  }
  float3 position() const
  {
    return object_to_world.location();
  }

  int tilemap_max_get() const
  {
    /* This is not something we need in performance critical code. */
    if (is_sun_light(this->type)) {
      return this->tilemap_index + (this->sun.clipmap_lod_max - this->sun.clipmap_lod_min);
    }
    return this->tilemap_index + this->local.tilemaps_count - 1;
  }

  /* Return the number of tilemap needed for a local light. */
  int local_tilemap_count() const
  {
    if (is_spot_light(this->type)) {
      return (this->spot.spot_tan > tanf(EEVEE_PI / 4.0)) ? 5 : 1;
    }
    if (is_area_light(this->type)) {
      return 5;
    }
    return 6;
  }
};

/* -------------------------------------------------------------------- */
/** \name Light Culling
 * \{ */

/* Number of items we can cull. Limited by how we store CullingZBin. */
static constexpr int CULLING_MAX_ITEM = 65536;
/* Fine grained subdivision in the Z direction. Limited by the LDS in z-binning compute shader. */
static constexpr int CULLING_ZBIN_COUNT = 4096;
/* Max tile map resolution per axes. */
static constexpr int CULLING_TILE_RES = 16;

struct [[host_shared]] LightCullingData {
  /** Scale applied to tile pixel coordinates to get target UV coordinate. */
  float2 tile_to_uv_fac;
  /** Scale and bias applied to linear Z to get zbin. */
  float zbin_scale;
  float zbin_bias;
  /** Valid item count in the source data array. */
  uint items_count;
  /** Items that are processed by the 2.5D culling. */
  uint local_lights_len;
  /** Items that are **NOT** processed by the 2.5D culling (i.e: Sun Lights). */
  uint sun_lights_len;
  /** Number of items that passes the first culling test. (local lights only) */
  uint visible_count;
  /** Extent of one square tile in pixels. */
  float tile_size;
  /** Number of tiles on the X/Y axis. */
  uint tile_x_len;
  uint tile_y_len;
  /** Number of word per tile. Depends on the maximum number of lights. */
  uint tile_word_len;
  /** Is the view being processed by light culling flipped (true for light probe planes). */
  bool32_t view_is_flipped;
  /** Offset of exact-only words, zero for the original culling layout. */
  uint di_exact_offset;
  /** Per-tile word offsets. Zero selects the original table. */
  uint volume_offset;
  uint depth_offset;
};

/** \} */

#ifndef GPU_SHADER
}  // namespace blender::eevee
#endif
