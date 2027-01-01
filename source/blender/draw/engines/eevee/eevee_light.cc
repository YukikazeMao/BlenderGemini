/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * The light module manages light data buffers and light culling system.
 */

#include "draw_debug.hh"

#include "BLI_path_utils.hh"
#include "GPU_context.hh"
#include "BLI_hash_c.hh"
#include <algorithm>
#include <cstdio>
#include <cstring>

#include "eevee_instance.hh"
#include "eevee_offline_schedule.hh"
#include "engines/eevee_hwrt/hwrt_options.hh"

#include "eevee_light.hh"

#include "DNA_collection_types.h"
#include "DNA_light_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_sdna_type_ids.hh"

#include "BKE_idprop.hh"
#include "BKE_image.hh"
#include "BKE_image_gpu.hh"
#include "BKE_light.h"
#include "BKE_light_linking.h"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_object.hh"
#include "DEG_depsgraph_query.hh"
#include "GPU_capabilities.hh"
#include "GPU_framebuffer.hh"
#include "GPU_texture.hh"

namespace blender::eevee {

/* Convert by putting the least significant bits in the first component. */
static uint2 uint64_to_uint2(uint64_t data)
{
  return {uint(data), uint(data >> uint64_t(32))};
}

/* -------------------------------------------------------------------- */
/** \name LightData
 * \{ */

static eLightType to_light_type(short blender_light_type,
                                short blender_area_type,
                                bool use_soft_falloff)
{
  switch (blender_light_type) {
    default:
    case LA_LOCAL:
      return use_soft_falloff ? LIGHT_OMNI_DISK : LIGHT_OMNI_SPHERE;
    case LA_SUN:
      return LIGHT_SUN;
    case LA_SPOT:
      return use_soft_falloff ? LIGHT_SPOT_DISK : LIGHT_SPOT_SPHERE;
    case LA_AREA:
      return ELEM(blender_area_type, LA_AREA_DISK, LA_AREA_ELLIPSE) ? LIGHT_ELLIPSE : LIGHT_RECT;
  }
}

/** \} */

static float eval_light_scalar_socket(const bNodeSocket &sock, float fallback, int depth = 0)
{
  if (depth < 8) {
    const Span<const bNodeSocket *> linked = sock.logically_linked_sockets();
    if (!linked.is_empty()) {
      const bNodeSocket *from_sock = linked[0];
      const bNode &from_node = from_sock->owner_node();
      if (from_node.type_legacy == SH_NODE_VALUE) {
        return from_sock->default_value_typed<bNodeSocketValueFloat>()->value;
      }
      if (from_node.type_legacy == SH_NODE_LIGHT_FALLOFF && !from_node.input_sockets().is_empty()) {
        return eval_light_scalar_socket(*from_node.input_sockets()[0], fallback, depth + 1);
      }
    }
  }
  if (sock.type == SOCK_FLOAT) {
    return sock.default_value_typed<bNodeSocketValueFloat>()->value;
  }
  if (sock.type == SOCK_INT) {
    return float(sock.default_value_typed<bNodeSocketValueInt>()->value);
  }
  return fallback;
}

static float3 eval_light_color_socket(const bNodeSocket &sock, float3 fallback, int depth = 0)
{
  if (depth < 8) {
    const Span<const bNodeSocket *> linked = sock.logically_linked_sockets();
    if (!linked.is_empty()) {
      const bNodeSocket *from_sock = linked[0];
      const bNode &from_node = from_sock->owner_node();
      if (from_node.type_legacy == SH_NODE_RGB) {
        const float *rgba = from_sock->default_value_typed<bNodeSocketValueRGBA>()->value;
        return float3(rgba[0], rgba[1], rgba[2]);
      }
      if (from_node.type_legacy == SH_NODE_VALUE) {
        return float3(from_sock->default_value_typed<bNodeSocketValueFloat>()->value);
      }
    }
  }
  if (sock.type == SOCK_RGBA) {
    const float *rgba = sock.default_value_typed<bNodeSocketValueRGBA>()->value;
    return float3(rgba[0], rgba[1], rgba[2]);
  }
  return fallback;
}

static float3 eval_light_vec3_socket(const bNodeSocket &sock, float3 fallback)
{
  if (sock.type == SOCK_VECTOR) {
    const float *v = sock.default_value_typed<bNodeSocketValueVector>()->value;
    return float3(v[0], v[1], v[2]);
  }
  return fallback;
}

static const bNode *find_active_light_output(const bNodeTree &ntree)
{
  const bNode *fallback = nullptr;
  for (const bNode *node : ntree.all_nodes()) {
    if (node->type_legacy != SH_NODE_OUTPUT_LIGHT || node->is_muted()) {
      continue;
    }
    if (!ELEM(node->custom1, SHD_OUTPUT_ALL, SHD_OUTPUT_EEVEE)) {
      continue;
    }
    if ((node->flag & NODE_DO_OUTPUT) != 0) {
      if (node->custom1 == SHD_OUTPUT_EEVEE) {
        return node;
      }
      fallback = node;
    }
    else if (fallback == nullptr) {
      fallback = node;
    }
  }
  return fallback;
}

/* A recalc bit on an animated lamp is not proof of a change in its projection.
 * Only the direct Emission -> Output graph, with both inputs constant, can opt
 * out of redundant invalidations. Node groups, images, socket links and edited
 * values still follow the regular material invalidation path. */
static bool plain_light_emission(const bNodeTree &tree, float4 &color, float &strength)
{
  const bNode *output = find_active_light_output(tree);
  if (!output || tree.all_nodes().size() != 2 || output->input_sockets().is_empty()) {
    return false;
  }
  const Span<const bNodeSocket *> links = output->input_sockets()[0]->logically_linked_sockets();
  if (links.size() != 1) {
    return false;
  }
  const bNode &node = links.first()->owner_node();
  if (node.type_legacy != SH_NODE_EMISSION || node.is_muted() ||
      node.input_sockets().size() < 2)
  {
    return false;
  }
  const bNodeSocket &c = *node.input_sockets()[0];
  const bNodeSocket &v = *node.input_sockets()[1];
  if (c.type != SOCK_RGBA || v.type != SOCK_FLOAT || c.is_logically_linked() ||
      v.is_logically_linked())
  {
    return false;
  }
  color = float4(c.default_value_typed<bNodeSocketValueRGBA>()->value);
  strength = v.default_value_typed<bNodeSocketValueFloat>()->value;
  return true;
}

static const bNode *find_upstream_node(const bNodeSocket &sock,
                                       int16_t target_type,
                                       const bNodeSocket **r_from_socket = nullptr,
                                       int depth = 0)
{
  if (depth >= 8) {
    return nullptr;
  }
  for (const bNodeSocket *from_sock : sock.logically_linked_sockets()) {
    const bNode &from_node = from_sock->owner_node();
    if (from_node.type_legacy == target_type && !from_node.is_muted()) {
      if (r_from_socket != nullptr) {
        *r_from_socket = from_sock;
      }
      return &from_node;
    }
    for (const bNodeSocket *in_sock : from_node.input_sockets()) {
      if (!in_sock->is_available()) {
        continue;
      }
      if (const bNode *found = find_upstream_node(*in_sock, target_type, r_from_socket, depth + 1))
      {
        return found;
      }
    }
  }
  return nullptr;
}

static int light_nodetree_max_image_res(const bNodeTree *ntree)
{
  if (ntree == nullptr) {
    return 0;
  }
  int max_dim = 0;
  for (const bNode *node : ntree->all_nodes()) {
    if (node->is_muted() || node->id == nullptr) {
      continue;
    }
    if (ELEM(node->type_legacy, SH_NODE_TEX_IMAGE, SH_NODE_LIGHT_PROJECTION)) {
      blender::Image *ima = reinterpret_cast<blender::Image *>(node->id);
      int w = 0;
      int h = 0;
      BKE_image_get_size(ima, nullptr, &w, &h);
      max_dim = max_ii(max_dim, max_ii(w, h));
    }
  }
  return max_dim;
}

static void eval_light_nodetree(const blender::Light *la,
                                float3 &inout_color,
                                float &inout_falloff,
                                int &inout_style_mode,
                                float4 &inout_params0,
                                float4 &inout_params1,
                                float4 &inout_tex_offset,
                                float4 &inout_tex_rot,
                                float4 &inout_tex_scale,
                                blender::Image *&inout_style_image)
{
  if (la->nodetree == nullptr) {
    return;
  }
  la->nodetree->ensure_topology_cache();

  const bNode *output = find_active_light_output(*la->nodetree);
  if (output == nullptr || output->input_sockets().is_empty()) {
    return;
  }

  const bNode *emission = find_upstream_node(*output->input_sockets()[0], SH_NODE_EMISSION);
  if (emission == nullptr || emission->input_sockets().size() < 2) {
    return;
  }

  const bNodeSocket &emission_color_sock = *emission->input_sockets()[0];
  const bNodeSocket &emission_strength_sock = *emission->input_sockets()[1];

  /* Connecting ShaderNodeLightFalloff to Emission -> Strength controls EEVEE distance falloff. */
  const bNodeSocket *falloff_out_sock = nullptr;
  if (find_upstream_node(emission_strength_sock, SH_NODE_LIGHT_FALLOFF, &falloff_out_sock) !=
          nullptr &&
      falloff_out_sock != nullptr)
  {
    const int out_index = falloff_out_sock->index();
    if (out_index == 2) {
      /* Constant output: disable inverse-square distance attenuation. */
      inout_falloff = 0.0f;
    }
    else if (out_index == 1) {
      /* Linear output: softer half-attenuation profile. */
      inout_falloff = math::min(inout_falloff, 0.5f);
    }
  }

  /* Connecting ShaderNodeLightProjection to Emission -> Color enables stylized projection. */
  if (const bNode *proj = find_upstream_node(emission_color_sock, SH_NODE_LIGHT_PROJECTION)) {
    const Span<const bNodeSocket *> inputs = proj->input_sockets();
    if (inputs.size() >= 8) {
      const bool has_linked_color = inputs[0]->is_logically_linked() &&
                                    (find_upstream_node(*inputs[0], SH_NODE_RGB) == nullptr);
      if (has_linked_color) {
        /* Color input is driven by upstream shader/texture nodes: bake full light node tree. */
        inout_style_mode = LA_STYLE_NONE;
        inout_style_image = nullptr;
        return;
      }
      inout_color *= eval_light_color_socket(*inputs[0], float3(1.0f));
      inout_style_mode = std::clamp(int(proj->custom1), int(LA_STYLE_IMAGE), int(LA_STYLE_RAIN));
      const float scale = math::max(eval_light_scalar_socket(*inputs[2], 1.0f), 0.01f);
      const float blend = math::clamp(eval_light_scalar_socket(*inputs[3], 1.0f), 0.0f, 1.0f);
      const float coverage = math::clamp(eval_light_scalar_socket(*inputs[4], 0.5f), 0.0f, 1.0f);
      const float softness = math::clamp(eval_light_scalar_socket(*inputs[5], 0.35f), 0.0f, 1.0f);
      const float phase = eval_light_scalar_socket(*inputs[6], 0.0f);
      const float dispersion = math::clamp(
          eval_light_scalar_socket(*inputs[7], 0.25f), 0.0f, 1.0f);
      const uint style_flag = uint(proj->custom2) &
                              uint(LA_STYLE_INVERT | LA_STYLE_WORLD_SPACE);

      inout_params0 = float4(scale, blend, softness, coverage);
      inout_params1 = float4(phase, dispersion, uint_as_float(style_flag), inout_params1.w);
      inout_style_image = (inout_style_mode == LA_STYLE_IMAGE) ?
                              reinterpret_cast<blender::Image *>(proj->id) :
                              nullptr;

      /* Parse upstream ShaderNodeMapping and ShaderNodeTexCoord on Vector input. */
      const bNodeSocket &vec_sock = *inputs[1];
      if (const bNode *mapping = find_upstream_node(vec_sock, SH_NODE_MAPPING)) {
        const Span<const bNodeSocket *> m_in = mapping->input_sockets();
        if (m_in.size() >= 4) {
          const float3 loc = eval_light_vec3_socket(*m_in[1], float3(0.0f));
          const float3 rot = eval_light_vec3_socket(*m_in[2], float3(0.0f));
          const float3 scl = eval_light_vec3_socket(*m_in[3], float3(1.0f));
          inout_tex_offset = float4(loc.x, loc.y, loc.z, float(mapping->custom1));
          inout_tex_rot = float4(rot.x, rot.y, rot.z, inout_tex_rot.w);
          inout_tex_scale = float4(scl.x, scl.y, scl.z, 1.0f);
        }
      }
      const bNodeSocket *tc_out_sock = nullptr;
      if (find_upstream_node(vec_sock, SH_NODE_TEX_COORD, &tc_out_sock) != nullptr &&
          tc_out_sock != nullptr)
      {
        /* Store Texture Coordinate output index + 1 in style_tex_scale.w (0=default, 1=Gen,
         * 2=Normal, 3=UV, 4=Object). */
        inout_tex_scale.w = float(tc_out_sock->index() + 1);
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** \name Light Object
 * \{ */

void Light::sync(ShadowModule &shadows,
                 float4x4 object_to_world,
                 char visibility_flag,
                 const blender::Light *la,
                 uint64_t light_set_membership,
                 uint64_t shadow_set_membership,
                 float threshold,
                 bool hwrt)
{
  using namespace blender::math;

  eLightType new_type = to_light_type(la->type, la->area_shape, la->mode & LA_USE_SOFT_FALLOFF);
  if (assign_if_different(this->type, new_type)) {
    shadow_discard_safe(shadows);
  }

  this->color = BKE_light_color(*la);
  float base_power = BKE_light_power(*la);
  if (la->mode & LA_UNNORMALIZED) {
    base_power *= BKE_light_area(*la, object_to_world);
  }

  float3 scale;
  object_to_world.view<3, 3>() = normalize_and_get_size(object_to_world.view<3, 3>(), scale);

  /* Make sure we have consistent handedness (in case of negatively scaled Z axis). */
  float3 back = cross(float3(object_to_world.x_axis()), float3(object_to_world.y_axis()));
  if (dot(back, float3(object_to_world.z_axis())) < 0.0f) {
    negate_v3(object_to_world.y_axis());
  }

  this->object_to_world = object_to_world;

  const bool allow_proj = (U.gemini_compat_flags & USER_GEMINI_DISABLE_LIGHT_PROJ) == 0;
  this->falloff_strength = (allow_proj && (la->mode & LA_USE_CUSTOM_FALLOFF)) ?
                               math::clamp(la->falloff_strength, 0.0f, 1.0f) :
                               1.0f;
  this->falloff_ref_distance = math::max(la->falloff_ref_distance, 0.01f);
  /* Light projection / cookie styles are driven exclusively by ShaderNodeLightProjection
   * in the light's shader node tree to avoid Light-panel vs. Shader-node conflicts. */
  this->style_mode = LA_STYLE_NONE;
  this->style_cookie_layer = -1;
  this->style_params0 = float4(1.0f, 1.0f, 0.35f, 0.5f);
  this->style_params1 = float4(0.0f, 0.25f, 0.0f, math::max(la->indirect_fac, 0.0f));
  this->style_tex_offset = float4(0.0f);
  this->style_tex_rot = float4(0.0f, 0.0f, 0.0f, math::clamp(la->volume_contrast, 0.0f, 4.0f));
  this->style_tex_scale = float4(1.0f, 1.0f, 1.0f, 0.0f);
  this->style_image = nullptr;
  this->style_nodetree = nullptr;
  this->style_nodetree_name = nullptr;
  this->style_light_uid = 0;

  if (allow_proj) {
    eval_light_nodetree(la,
                        this->color,
                        this->falloff_strength,
                        this->style_mode,
                        this->style_params0,
                        this->style_params1,
                        this->style_tex_offset,
                        this->style_tex_rot,
                        this->style_tex_scale,
                        this->style_image);
    if (this->style_mode == LA_STYLE_NONE && la->nodetree != nullptr) {
      la->nodetree->ensure_topology_cache();
      if (const bNode *output = find_active_light_output(*la->nodetree)) {
        if (!output->input_sockets().is_empty() &&
            output->input_sockets()[0]->is_logically_linked())
        {
          this->style_nodetree = la->nodetree;
          this->style_nodetree_name = la->id.name;
          const blender::Light *orig_la = DEG_get_original(la);
          uint64_t uid = (orig_la != nullptr) ? orig_la->id.session_uid : 0;
          if (uid == 0) {
            uid = uint64_t(uintptr_t(la));
          }
          this->style_light_uid = uid;
        }
      }
    }
  }

  /* For a face-on Lambertian area emitter, the unit diffuse response in the
   * far field is power / (pi^2 * distance^2). Keep the raster and ray
   * estimates in the same units. The legacy power / 100 cutoff attenuates
   * near-field fill long before it reaches the configured threshold. */
  float area_surface_power = 0.0f;
  if (hwrt && is_area_light(this->type) && !(la->mode & LA_CUSTOM_ATTENUATION)) {
    area_surface_power = reduce_max(this->color) * fabsf(base_power) * float(M_1_PI * M_1_PI);
  }
  shape_parameters_set(la,
                       scale,
                       object_to_world.z_axis(),
                       threshold,
                       area_surface_power,
                       shadows.get_data().use_jitter);

  const bool diffuse_visibility = (visibility_flag & OB_HIDE_DIFFUSE) == 0;
  const bool glossy_visibility = (visibility_flag & OB_HIDE_GLOSSY) == 0;
  const bool transmission_visibility = (visibility_flag & OB_HIDE_TRANSMISSION) == 0;
  const bool volume_visibility = (visibility_flag & OB_HIDE_VOLUME_SCATTER) == 0;

  this->shape_power = base_power * shape_radiance_get();
  this->point_power = base_power * point_radiance_get();
  this->power_factor[LIGHT_DIFFUSE] = la->diff_fac * diffuse_visibility;
  this->power_factor[LIGHT_SPECULAR] = la->spec_fac * glossy_visibility;
  this->power_factor[LIGHT_TRANSMISSION] = la->transmission_fac * transmission_visibility;
  this->power_factor[LIGHT_VOLUME] = la->volume_fac * volume_visibility;

  this->lod_bias = shadows.global_lod_bias();
  this->lod_min = shadow_lod_min_get(la);
  this->filter_radius = la->shadow_filter_radius;
  this->shadow_focus = float4(0.0f);
  if (!is_sun_light(this->type)) {
    this->local.projection_shift_x = 0.0f;
    this->local.projection_shift_y = 0.0f;
  }
  this->flags = LightFlag(0u);
  if (!is_sun_light(this->type) && (la->shadow_projection_flags & 1)) {
    this->flags = LightFlag(this->flags | LIGHT_PROJECTION_JITTER);
  }
  if (la->mode & LA_SHADOW_JITTER) {
    this->flags = LightFlag(this->flags | LIGHT_USE_SHADOW_JITTER);
  }
  if (visibility_flag & OB_HIDE_CAMERA) {
    this->flags = LightFlag(this->flags | LIGHT_CAMERA_HIDDEN);
  }

  if (la->mode & LA_SHADOW) {
    shadow_ensure(shadows);
  }
  else {
    shadow_discard_safe(shadows);
  }

  this->light_set_membership = uint64_to_uint2(light_set_membership);
  this->shadow_set_membership = uint64_to_uint2(shadow_set_membership);

  this->initialized = true;
}

float Light::shadow_lod_min_get(const blender::Light *la)
{
  /* Property is in mm. Convert to unit. */
  float max_res_unit = la->shadow_maximum_resolution;
  if (is_sun_light(this->type)) {
    return log2f(max_res_unit * SHADOW_MAP_MAX_RES) - 1.0f;
  }
  /* Store absolute mode as negative. */
  return (la->mode & LA_SHAD_RES_ABSOLUTE) ? -max_res_unit : max_res_unit;
}

void Light::shadow_discard_safe(ShadowModule &shadows)
{
  if (this->directional != nullptr) {
    shadows.directional_pool.destruct(*directional);
    this->directional = nullptr;
  }
  if (this->punctual != nullptr) {
    shadows.punctual_pool.destruct(*punctual);
    this->punctual = nullptr;
  }
}

void Light::shadow_ensure(ShadowModule &shadows)
{
  if (is_sun_light(this->type) && this->directional == nullptr) {
    this->directional = &shadows.directional_pool.construct(shadows);
  }
  else if (this->punctual == nullptr) {
    this->punctual = &shadows.punctual_pool.construct(shadows);
  }
}

float Light::attenuation_radius_get(const blender::Light *la,
                                    float light_threshold,
                                    float light_power)
{
  if (la->mode & LA_CUSTOM_ATTENUATION) {
    return la->att_dist;
  }
  /* Compute the distance (using the inverse square law)
   * at which the light power reaches the light_threshold. */
  /* TODO take area light scale into account. */
  float radius = sqrtf(light_power / light_threshold);
  const float eff_falloff = math::clamp(this->falloff_strength, 0.0f, 1.0f);
  if (eff_falloff < 0.999f && light_power > 0.0f) {
    /* Expand automatic culling radius smoothly when inverse-square falloff is reduced/disabled. */
    radius = (eff_falloff < 0.05f) ? math::max(radius, 500.0f) :
                                     math::min(radius / math::max(eff_falloff, 0.05f), 500.0f);
  }
  return radius;
}

void Light::shape_parameters_set(const blender::Light *la,
                                 const float3 &scale,
                                 const float3 &z_axis,
                                 const float threshold,
                                 const float area_surface_power,
                                 const bool use_jitter)
{
  using namespace blender::math;

  /* Compute influence radius first. Can be amended by shape later. */
  if (is_local_light(this->type)) {
    LightLocalData &l_local = this->local;
    const float max_power = reduce_max(BKE_light_color(*la)) *
                            fabsf(BKE_light_power(*la) / 100.0f);
    const float surface_max_power = max(max(la->diff_fac, la->spec_fac), la->transmission_fac) *
                                    max(max_power, area_surface_power);
    const float volume_max_power = la->volume_fac * max_power;

    float influence_radius_surface = attenuation_radius_get(la, threshold, surface_max_power);
    float influence_radius_volume = attenuation_radius_get(la, threshold, volume_max_power);

    l_local.local.influence_radius_max = max(influence_radius_surface, influence_radius_volume);
    l_local.local.influence_radius_invsqr_surface = safe_rcp(square(influence_radius_surface));
    l_local.local.influence_radius_invsqr_volume = safe_rcp(square(influence_radius_volume));
    /* TODO(fclem): This is just duplicating a member for local lights. */
    this->clip_far = float_as_int(l_local.local.influence_radius_max);
    float near_dist = l_local.local.influence_radius_max / 4000.0f;
    if (((la->mode & LA_CUSTOM_ATTENUATION) == 0) && (this->falloff_strength < 0.999f)) {
      near_dist = min(near_dist, 0.05f);
    }
    this->clip_near = float_as_int(near_dist);
  }

  float trace_scaling_fac = (use_jitter && (la->mode & LA_SHADOW_JITTER)) ?
                                la->shadow_jitter_overblur / 100.0f :
                                1.0f;

  if (is_sun_light(this->type)) {
    LightSunData &l_sun = this->sun;
    float sun_half_angle = min_ff(la->sun_angle, DEG2RADF(179.9f)) / 2.0f;
    /* Use non-clamped radius for soft shadows. Avoid having a minimum blur. */
    l_sun.shadow_angle = sun_half_angle * trace_scaling_fac;
    /* Clamp to a minimum to distinguish between point lights and area light shadow. */
    l_sun.shadow_angle = (sun_half_angle > 0.0f) ? max_ff(1e-8f, l_sun.shadow_angle) : 0.0f;
    /* Precompute this cosine on CPU to avoid differences in shadow tracing between platforms. */
    l_sun.shadow_angle_cos = cosf(l_sun.shadow_angle);
    /* Clamp to minimum value before float imprecision artifacts appear. */
    l_sun.shape_radius = clamp(tanf(sun_half_angle), 0.001f, 20.0f);
    /* Stable shading direction. */
    l_sun.direction = z_axis;
  }
  else if (is_area_light(this->type)) {
    LightAreaData &l_area = this->area;
    const bool is_irregular = ELEM(la->area_shape, LA_AREA_RECT, LA_AREA_ELLIPSE);
    l_area.size = float2(la->area_size, is_irregular ? la->area_sizey : la->area_size);
    /* Scale and clamp to minimum value before float imprecision artifacts appear. */
    l_area.size *= scale.xy() / 2.0f;
    l_area.shadow_scale = trace_scaling_fac;
    l_area.local.shadow_radius = length(l_area.size) * trace_scaling_fac;
    /* Set to default position. */
    l_area.local.shadow_position = float3(0.0f);
    /* Do not render lights that have no area. */
    if (l_area.size.x * l_area.size.y < 0.00001f) {
      /* Forces light to be culled. */
      l_area.local.influence_radius_max = 0.0f;
    }
    /* Clamp to minimum value before float imprecision artifacts appear. */
    l_area.size = max(float2(0.003f), l_area.size);
    /* For volume point lighting. */
    l_area.local.shape_radius = max(0.001f, length(l_area.size) / 2.0f);
  }
  else if (is_point_light(this->type)) {
    LightSpotData &l_spot = this->spot;
    LightLocalData &l_local = this->local;
    /* Spot size & blend */
    if (is_spot_light(this->type)) {
      const float spot_size = cosf(la->spotsize * 0.5f);
      const float spot_blend = (1.0f - spot_size) * la->spotblend;
      l_spot.spot_size_inv = scale.z / max(scale.xy(), float2(1e-8f));
      l_spot.spot_mul = 1.0f / max(1e-8f, spot_blend);
      l_spot.spot_bias = -spot_size * l_spot.spot_mul;
      l_spot.spot_tan = tanf(min(la->spotsize * 0.5f, float(M_PI_2 - 0.0001f)));
    }
    else {
      /* Point light could access it. Make sure to avoid Undefined Behavior.
       * In practice it is only ever used. */
      l_spot.spot_size_inv = float2(1.0f);
      l_spot.spot_mul = 0.0f;
      l_spot.spot_bias = 1.0f;
      l_spot.spot_tan = 0.0f;
    }
    /* Use unclamped radius for soft shadows. Avoid having a minimum blur. */
    l_local.local.shadow_radius = max(0.0f, la->radius) * trace_scaling_fac;
    /* Clamp to a minimum to distinguish between point lights and area light shadow. */
    l_local.local.shadow_radius = (la->radius > 0.0f) ? max_ff(1e-8f, local.local.shadow_radius) :
                                                        0.0f;
    /* Set to default position. */
    l_local.local.shadow_position = float3(0.0f);
    l_local.local.shape_radius = la->radius;
    /* Clamp to minimum value before float imprecision artifacts appear. */
    l_local.local.shape_radius = max(0.001f, l_local.local.shape_radius);
  }
}

float Light::shape_radiance_get()
{
  using namespace blender::math;

  /* Make illumination power constant. */
  switch (this->type) {
    case LIGHT_RECT:
    case LIGHT_ELLIPSE: {
      /* Rectangle area. */
      float area = this->area.size.x * this->area.size.y * 4.0f;
      /* Scale for the lower area of the ellipse compared to the surrounding rectangle. */
      if (this->type == LIGHT_ELLIPSE) {
        area *= M_PI / 4.0f;
      }
      /* Convert radiant flux to radiance. */
      return float(M_1_PI) / area;
    }
    case LIGHT_OMNI_SPHERE:
    case LIGHT_OMNI_DISK:
    case LIGHT_SPOT_SPHERE:
    case LIGHT_SPOT_DISK: {
      /* Sphere area. */
      float area = float(4.0f * M_PI) * square(this->local.local.shape_radius);
      /* Convert radiant flux to radiance. */
      return 1.0f / (area * float(M_PI));
    }
    case LIGHT_SUN_ORTHO:
    case LIGHT_SUN: {
      float inv_sin_sq = 1.0f + 1.0f / square(this->sun.shape_radius);
      /* Convert irradiance to radiance. */
      return float(M_1_PI) * inv_sin_sq;
    }
  }
  BLI_assert_unreachable();
  return 0.0f;
}

float Light::point_radiance_get()
{
  /* Volume light is evaluated as point lights. */
  switch (this->type) {
    case LIGHT_RECT:
    case LIGHT_ELLIPSE: {
      /* This corrects for area light most representative point trick.
       * The fit was found by reducing the average error compared to cycles. */
      float area = this->area.size.x * this->area.size.y * 4.0f;
      float tmp = M_PI_2 / (M_PI_2 + sqrtf(area));
      /* Lerp between 1.0 and the limit (1 / pi). */
      float mrp_scaling = tmp + (1.0f - tmp) * M_1_PI;
      return float(M_1_PI) * mrp_scaling;
    }
    case LIGHT_OMNI_SPHERE:
    case LIGHT_OMNI_DISK:
    case LIGHT_SPOT_SPHERE:
    case LIGHT_SPOT_DISK: {
      /* Convert radiant flux to intensity. */
      /* Inverse of sphere solid angle. */
      return float(1.0 / (4.0 * M_PI));
    }
    case LIGHT_SUN_ORTHO:
    case LIGHT_SUN: {
      return 1.0f;
    }
  }
  BLI_assert_unreachable();
  return 0.0f;
}

void Light::debug_draw()
{
  drw_debug_sphere(this->object_to_world.location(),
                   this->local.local.influence_radius_max,
                   float4(0.8f, 0.3f, 0.0f, 1.0f));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name LightModule
 * \{ */

void shadow_clusters_free(ShadowModule &owner);

LightModule::~LightModule()
{
  shadow_clusters_free(inst_.shadows);
  /* WATCH: Destructor order. Expect shadow module to be destructed later. */
  for (Light &light : light_map_.values()) {
    light.shadow_discard_safe(inst_.shadows);
  }
  for (gpu::Texture *tex : cookie_src_textures_) {
    GPU_texture_free(tex);
  }
  cookie_src_textures_.clear();
  cookie_bake_items_.clear();
  for (LightBakeEntry &entry : node_cookie_gpumats_.values()) {
    GPU_material_free(&entry.gpumaterials);
  }
  node_cookie_gpumats_.clear();
};

void LightModule::add_world_sun_light(const ObjectKey &key, bool use_diffuse, bool use_glossy)
{
  /* Create a placeholder light to be fed by the GPU after sunlight extraction.
   * Sunlight is disabled if power is zero. */
  blender::Light la = {};
  la.type = LA_SUN;
  /* Set on the GPU. */
  la.r = la.g = la.b = -1.0f; /* Tag as world sun light. */
  la.energy = 1.0f;
  la.sun_angle = inst_.world.sun_angle();
  la.shadow_filter_radius = inst_.world.sun_shadow_filter_radius();
  la.shadow_jitter_overblur = inst_.world.sun_shadow_jitter_overblur();
  la.shadow_maximum_resolution = inst_.world.sun_shadow_max_resolution();
  SET_FLAG_FROM_TEST(la.mode, inst_.world.use_sun_shadow(), LA_SHADOW);
  SET_FLAG_FROM_TEST(la.mode, inst_.world.use_sun_shadow_jitter(), LA_SHADOW_JITTER);
  int visibility_flag = 0;
  SET_FLAG_FROM_TEST(visibility_flag, !use_diffuse, OB_HIDE_DIFFUSE);
  SET_FLAG_FROM_TEST(visibility_flag, !use_glossy, OB_HIDE_GLOSSY);
  visibility_flag |= OB_HIDE_CAMERA;

  Light &light = light_map_.lookup_or_add_default(key);
  light.used = true;
  light.resource_id = 0;
  /* Cascade selection tags a Sun as LIGHT_SUN_ORTHO at the end of sync. The
   * World Sun is recreated from a placeholder every redraw. Restore its
   * source type before Light::sync so it doesn't destroy all cached cascades.
   * The regular clip, transform, caster and tile invalidation still applies. */
  if (inst_.is_viewport() && !inst_.is_image_render && !inst_.is_hwrt_engine &&
      light.directional && light.type == LIGHT_SUN_ORTHO && !BLI_getenv("EEVEE_REBUILD_SUN"))
  {
    light.type = LIGHT_SUN;
  }
  light.sync(inst_.shadows,
             float4x4::identity(),
             visibility_flag,
             &la,
             draw::LIGHT_LINK_MASK_ALL,
             draw::LIGHT_LINK_MASK_ALL,
             light_threshold_,
             inst_.is_hwrt_engine);

  sun_lights_len_ += 1;
}

void LightModule::begin_sync()
{
  if (!cookie_dummy_tx_.is_valid()) {
    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    cookie_dummy_tx_.ensure_2d_array(
        gpu::TextureFormat::SFLOAT_16_16_16_16, int2(1), 1, GPU_TEXTURE_USAGE_SHADER_READ, white);
  }
  if (cookie_atlas_bind_ == nullptr) {
    cookie_atlas_bind_ = cookie_dummy_tx_.gpu_texture();
  }
  if (!blocker_sdf_dummy_tx_.is_valid()) {
    const float outside = 1.0f;
    blocker_sdf_dummy_tx_.ensure_3d(
        gpu::TextureFormat::SFLOAT_16, int3(1), GPU_TEXTURE_USAGE_SHADER_READ, &outside);
  }
  if (blocker_sdf_bind_ == nullptr) {
    blocker_sdf_bind_ = blocker_sdf_dummy_tx_.gpu_texture();
  }
  pending_receivers_.clear();
  receiver_draw_ids_.clear();
  hwrt_links_.clear();
  record_ids_ = inst_.is_hwrt_engine &&
                ((inst_.wants_hwrt_gi() && (inst_.scene->hwrt.gi_features & 4) != 0) ||
                 inst_.use_rt_reconstruction() || inst_.film.temporal_geometry_requested() ||
                 inst_.film.sequence_requested() ||
                 (hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) && inst_.wants_hwrt_shadows()) ||
                 (hwrt::options().budget > 0 &&
                ((inst_.wants_hwrt_gi() && hwrt::options().gi != hwrt::Options::Classic) ||
                 (inst_.wants_hwrt_shadows() && hwrt::options().filter == hwrt::Options::PerLight))));
  if (record_ids_) {
    if (!receiver_tokens_) {
      receiver_tokens_ = std::make_unique<ReceiverTokens>("HWRTStableReceivers");
    }
    receiver_bank_ ^= 1u;
    receiver_ids_[receiver_bank_].clear();
    receiver_tokens_->clear_and_trim();
    receiver_tokens_->append(uint4(0));
  }
  else if (receiver_tokens_) {
    receiver_ids_[0].clear();
    receiver_ids_[1].clear();
    receiver_tokens_.reset();
  }


  if (assign_if_different(use_scene_lights_, inst_.use_scene_lights())) {
    if (inst_.is_viewport()) {
      /* Catch lookdev viewport properties updates. */
      inst_.sampling.reset();
    }
  }

  /* In begin_sync so it can be animated. */
  if (assign_if_different(light_threshold_, max_ff(1e-16f, inst_.settings().light_threshold))) {
    /* All local lights need to be re-sync. */
    for (Light &light : light_map_.values()) {
      if (!ELEM(light.type, LIGHT_SUN, LIGHT_SUN_ORTHO)) {
        light.initialized = false;
      }
    }
  }

  sun_lights_len_ = 0;
  local_lights_len_ = 0;

  /* An absorbing world has no distant environment to extract sunlight from. */
  if (!inst_.world.has_volume_absorption() && inst_.world.sun_threshold() > 0.0f) {
    if (inst_.pipelines.world.use_lightpath_node()) {
      add_world_sun_light(world_sunlight_key_[WORLD_SUN_DIFFUSE], true, false);
      add_world_sun_light(world_sunlight_key_[WORLD_SUN_GLOSSY], false, true);
    }
    else {
      add_world_sun_light(world_sunlight_key_[WORLD_SUN_COMBINED], true, true);
    }
  }
}

void LightModule::publish_direct_view()
{
  if (!di_pending_) {
    return;
  }
  di_pending_ = false;
  if (!di_auto_ || !inst_.is_viewport() || inst_.is_viewport_image_render ||
      !inst_.sampling.interactive_mode())
  {
    return;
  }
  const bool changing = di_route_ ? di_demote_ : di_promote_;
  di_hold_ = changing ? di_hold_ + 1 : 0;
  if (di_hold_ >= 8) {
    di_route_ = !di_route_;
    di_hold_ = 0;
    inst_.sampling.reset();
  }
  if (hwrt::options().stats) {
    std::fprintf(stderr,
                 "HWRTSchedule local=%d coverage=%.4f hold=%d next=%d\n",
                 di_count_, di_coverage_, di_hold_, int(di_route_));
  }
}

void LightModule::sync_light(const ObjectRef &ob_ref)
{
  const blender::Light &la = DRW_object_get_data_for_drawing<const blender::Light>(*ob_ref.object);
  if (use_scene_lights_ == false) {
    return;
  }

  /* A scattering world still needs explicit scene Suns for direct light and fog shafts.
   * Keep the infinite absorption-only case dark. */
  if (la.type == LA_SUN && inst_.world.has_volume_absorption() &&
      !inst_.world.has_volume_scatter())
  {
    return;
  }

  Light &light = light_map_.lookup_or_add_default(ObjectKey(ob_ref));
  light.used = true;
  light.emitter_object = ob_ref.object;
  ResourceHandleRange handle = inst_.manager->unique_handle(ob_ref);
  inst_.manager->extract_all_object_attributes(handle, ob_ref);
  light.resource_id = handle.index();
  const float previous_glossy = light.initialized ? light.power_factor[LIGHT_SPECULAR] : -1.0f;
  if (inst_.get_recalc_flags(ob_ref) != 0 || !light.initialized || la.nodetree != nullptr) {
    if (inst_.get_recalc_flags(ob_ref) != 0) {
      light.style_nodetree_dirty = true;
      if (inst_.is_viewport()) {
        inst_.sampling.reset();
      }
    }
    light.initialized = true;
    if (inst_.is_viewport() && !inst_.is_image_render && !inst_.is_hwrt_engine &&
        la.type == LA_SUN && light.directional && light.type == LIGHT_SUN_ORTHO &&
        !BLI_getenv("EEVEE_REBUILD_SUN"))
    {
      light.type = LIGHT_SUN;
    }
    light.sync(inst_.shadows,
               ob_ref.object_to_world(),
               ob_ref.object->visibility_flag,
               &la,
               ob_ref.get_light_set_membership(),
               ob_ref.get_shadow_set_membership(),
               light_threshold_,
               inst_.is_hwrt_engine);
  }
  /* Cycles uses glossy ray visibility for area emitters. Keep the original
   * EEVEE specular multiplier unless the scene explicitly requests parity.
   * Refresh each sync so toggling the scene property never leaves stale lights. */
  if (inst_.is_hwrt_engine && la.type == LA_AREA) {
    const IDProperty *option = IDP_GetPropertyFromGroup_null(
        inst_.scene->id.properties, "EEVEE_RT_Cycles_Area_Glossy");
    const bool parity = option && option->type == IDP_BOOLEAN && IDP_bool_get(option);
    const bool visible = !(ob_ref.object->visibility_flag & OB_HIDE_GLOSSY);
    const float factor = visible ? (parity ? 1.0f : la.spec_fac) : 0.0f;
    light.power_factor[LIGHT_SPECULAR] = factor;
    if (previous_glossy >= 0.0f && previous_glossy != factor && inst_.is_viewport()) {
      inst_.sampling.reset();
    }
    if (hwrt::options().stats) {
      std::fprintf(stderr, "EEVEE_RT_AREA name=%s parity=%d spec=%.3f active=%.3f\n",
                   ob_ref.object->id.name + 2, int(parity), double(la.spec_fac), double(factor));
    }
  }
  sun_lights_len_ += int(is_sun_light(light.type));
  local_lights_len_ += int(!is_sun_light(light.type));
}

void LightModule::sync_receiver_object(const ObjectHandle &ob_handle)
{
  if (ob_handle.object == nullptr || !ob_handle.res_handle.is_valid()) {
    return;
  }
  /* ID ranges retain the handedness bit. Only index() addresses the resource table. */
  const ResourceIDRange handles = ob_handle.res_handle;
  const uint32_t start = handles.first.index();
  const uint32_t count = handles.count;
  if (count == 0) {
    return;
  }
  pending_receivers_.append({ob_handle.object, nullptr, start, count, ob_handle.object_to_world()});
  if (record_ids_) {
    auto &ids = *receiver_tokens_;
    while (ids.size() < start + count) {
      ids.append(uint4(0));
    }
    for (uint i = 0; i < count; i++) {
      if (start + i == 0 || (i && !ob_handle.is_range())) {
        continue;
      }
      ObjectKey key(ob_handle, i);
      receiver_draw_ids_.add_overwrite(key, start + i);
      uint token = receiver_ids_[receiver_bank_ ^ 1u].lookup_default(key, 0u);
      if (token == 0) {
        token = ++next_receiver_id_;
      }
      receiver_ids_[receiver_bank_].add_overwrite(key, token);
      ids[start + i] = uint4(token, uint(ob_handle.object->id.session_uid), 0u, 0u);
    }
  }

}

void LightModule::receiver_material_signature(uint index, uint signature)
{
  if (has_receiver_tokens() && index > 0 && index < receiver_tokens_->size()) {
    uint4 &entry = (*receiver_tokens_)[index];
    entry.y = (entry.y * 16777619u) ^ signature;
  }
}

void LightModule::receiver_discontinuous(uint index)
{
  if (has_receiver_tokens() && index > 0 && index < (*receiver_tokens_)[0].x) {
    (*receiver_tokens_)[index].w = 1u;
    receiver_upload_pending_ = true;
  }
}

void LightModule::receiver_motion(uint index, const float4x4 &delta)
{
  if (!has_receiver_tokens() || index == 0 || index >= (*receiver_tokens_)[0].x) {
    return;
  }
  /* Append matrices after the indexed region, only for proven rigid changes.
   * Prefix length is fixed at end_sync. Rays use the old position for depth
   * validation even when the projected displacement is subpixel. */
  auto &table = *receiver_tokens_;
  table[index].z = uint(table.size());
  table[index].w = 0u;
  for (int i = 0; i < 3; ++i) {
    table.append(uint4(float_as_uint(delta[0][i]),
                       float_as_uint(delta[1][i]),
                       float_as_uint(delta[2][i]),
                       float_as_uint(delta[3][i])));
  }
  table[0].y = uint(table.size());
  receiver_upload_pending_ = true;
}

uint64_t LightModule::get_object_override_mask(const blender::Object *ob) const
{
  if (ob == nullptr || object_override_map_.is_empty()) {
    return 0ULL;
  }
  const blender::Object *orig = DEG_get_original(ob);
  return object_override_map_.lookup_default(orig ? orig : ob, 0ULL);
}

static uint64_t compute_blocker_mesh_hash(const blender::Mesh *mesh)
{
  if (mesh == nullptr) {
    return 0ULL;
  }
  const Span<float3> positions = mesh->vert_positions();
  uint64_t hash = uint64_t(positions.size()) * 0x9e3779b97f4a7c15ULL ^
                  (uint64_t(mesh->faces_num) << 32u);
  const int count = int(positions.size());
  const int step = std::max(count / 64, 1);
  for (int i = 0; i < count; i += step) {
    const float3 &p = positions[i];
    uint32_t ix, iy, iz;
    std::memcpy(&ix, &p.x, sizeof(uint32_t));
    std::memcpy(&iy, &p.y, sizeof(uint32_t));
    std::memcpy(&iz, &p.z, sizeof(uint32_t));
    hash = (hash * 0x100000001b3ULL) ^
           (uint64_t(ix) | (uint64_t(iy) << 21u) ^ (uint64_t(iz) << 42u));
  }
  return hash;
}

static void mark_collection_override_objects_recursive(
    const blender::Collection *collection,
    const uint64_t bit_mask,
    Map<const blender::Object *, uint64_t> &r_map,
    int depth = 0)
{
  if (collection == nullptr || depth > 32) {
    return;
  }
  for (const blender::CollectionObject &cob : collection->gobject) {
    if (cob.ob != nullptr) {
      const blender::Object *orig = DEG_get_original(cob.ob);
      r_map.lookup_or_add(orig ? orig : cob.ob, 0ULL) |= bit_mask;
    }
  }
  for (const blender::CollectionChild &child : collection->children) {
    mark_collection_override_objects_recursive(child.collection, bit_mask, r_map, depth + 1);
  }
}

/* Fit an off-axis frustum to the evaluated receivers. Only the projection is cropped:
 * casters between the light and the target remain eligible regardless of membership. */
void LightModule::sync_shadow_focus(Light &light)
{
  light.shadow_focus = float4(0.0f);
  if (!light.emitter_object) {
    return;
  }
  const auto &la = DRW_object_get_data_for_drawing<const blender::Light>(*light.emitter_object);
  if (!(la.shadow_projection_flags & 2) || !la.shadow_focus_collection) {
    return;
  }
  Map<const blender::Object *, uint64_t> targets;
  mark_collection_override_objects_recursive(la.shadow_focus_collection, 1, targets);
  const float4x4 light_matrix = light.object_to_world;
  const float4x4 world_to_light = math::invert(light_matrix);
  Vector<float3> corners;
  for (const PendingReceiver &receiver : pending_receivers_) {
    if (!targets.contains(DEG_get_original(receiver.ob))) {
      continue;
    }
    const auto bounds = BKE_object_boundbox_get(receiver.ob);
    if (!bounds) {
      continue;
    }
    const float4x4 to_light = world_to_light * receiver.object_to_world;
    for (int i = 0; i < 8; i++) {
      const float3 p((i & 1) ? bounds->max.x : bounds->min.x,
                     (i & 2) ? bounds->max.y : bounds->min.y,
                     (i & 4) ? bounds->max.z : bounds->min.z);
      corners.append(math::transform_point(to_light, p));
    }
  }
  if (corners.is_empty()) {
    return;
  }

  /* A crop is useful only when the entire target fits a single forward-facing cube face. */
  for (int face = 0; face < light.local_tilemap_count(); face++) {
    float2 lo(1.0f), hi(-1.0f);
    bool fits = true;
    for (const float3 &corner : corners) {
      const float3 q = float3x3(shadow_face_mat[face]) * corner;
      if (-q.z <= std::max(std::abs(q.x), std::abs(q.y))) {
        fits = false;
        break;
      }
      const float2 uv = float2(q.x, q.y) / -q.z;
      lo = math::min(lo, uv);
      hi = math::max(hi, uv);
    }
    if (fits) {
      const float2 center = (lo + hi) * 0.5f;
      const float half = math::reduce_max(hi - lo) * 0.5f * (1.0f + la.shadow_focus_margin);
      if (half > 1e-6f && half < 1.0f) {
        light.shadow_focus = float4(center.x, center.y, half, float(face));
      }
      break;
    }
  }
}

void LightModule::end_sync()
{
  /* IMPORTANT: We cannot add new lights here since the shadow module already executed its
   * `end_sync`. Doing so ends up in very bad data access since the shadow data of the new light
   * will not exists on the GPU. */

  /* NOTE: We resize this buffer before removing deleted lights. */
  int lights_allocated = ceil_to_multiple_u(max_ii(light_map_.size(), 1), LIGHT_CHUNK);
  light_buf_.resize(lights_allocated);

  /* Track light deletion. */
  /* Indices inside GPU data array. */
  int sun_lights_idx = 0;
  int local_lights_idx = sun_lights_len_;
  const bool di_audit = inst_.is_hwrt_engine && BLI_getenv("BLENDER_HWRT_DI_AUDIT");
  using O = hwrt::Options;
  const O &options = hwrt::options();
  const bool previous_di = BLI_getenv("BLENDER_HWRT_NATIVE_DI") != nullptr;
  const bool requested_di = inst_.is_hwrt_engine &&
                            (options.direct == O::Resample || options.direct == O::Auto ||
                             (options.direct == O::Current && previous_di));
  const bool di = di_audit || requested_di;
  di_tables_ = di;
  di_auto_ = options.stage >= 2 && requested_di &&
             (options.direct == O::Auto ||
              (options.direct == O::Current && BLI_getenv("BLENDER_HWRT_DI_AUTO")));
  di_count_ = 0;
  di_coverage_ = 0.0f;
  di_pending_ = false;
  if (di) {
    if (di_audit) {
      std::fprintf(stderr, "NativeDI begin enabled=%d\n", int(requested_di));
    }
    di_ids_.fill(0);
    di_previous_to_current_.clear();
    di_previous_to_current_.resize(di_current_to_previous_.size(), -1);
    di_current_to_previous_.clear();
    di_current_to_previous_.resize(lights_allocated, -1);
  }

  /* Fill GPU data with scene data. */
  for (gpu::Texture *tex : cookie_src_textures_) {
    GPU_texture_free(tex);
  }
  cookie_src_textures_.clear();
  cookie_bake_items_.clear();
  cookie_has_layers_ = false;
  cookie_pack_pending_ = false;
  cookie_bake_pending_ = false;
  Vector<blender::Image *> cookie_images;

  int cookie_desired_res = 0;

  /* Prepare Light Blocker & Collection Intensity Override buffers for this sync. */
  blocker_buf_.clear();
  override_buf_.clear();
  object_override_map_.clear();
  for (BlockerSDFCache &cache : blocker_sdf_cache_.values()) {
    cache.used = false;
  }
  Vector<const blender::Mesh *> active_sdf_meshes;
  Vector<const blender::Collection *> active_override_collections;
  uint64_t blocker_sig = 0x517cc1b727220a95ULL;

  hwrt_shadow_count_ = 0;
  hwrt_map_count_ = 0;
  soft_count_ = 0;
  soft_keys_.fill(0);
  soft_slots_.fill(0);

  /* The budget selects emitters, not the visibility value. Overflow, opted-out and
   * shadow-linked lights use their complete existing VSM path. Camera motion cannot
   * change the ordering. Never use transient GPU culling indices as stable IDs. */
  struct Candidate {
    const Light *light;
    int priority;
    float power;
    bool soft;
  };
  /* Geometry absent from the TLAS must still cast shadows. Keep every direct
   * light on its raster route when a raster-only shadow caster is visible. */
  const bool trace = inst_.wants_hwrt_shadows() && !inst_.hwrt_map_casters &&
                     hwrt::options().direct != hwrt::Options::VSM;
  const bool trace_stats = trace && BLI_getenv("BLENDER_EEVEE_RT_STATS");
  const bool primary_only = trace && inst_.scene->hwrt.shadow_mode == 1;
  Vector<Candidate, 8> candidates;
  if (trace) {
    for (const Light &candidate : light_map_.values()) {
      const Object *ob = candidate.emitter_object;
      if (!candidate.used || !ob) {
        continue;
      }
      const auto &lamp = DRW_object_get_data_for_drawing<const blender::Light>(*ob);
      const bool sun = is_sun_light(candidate.type);
      const char *reason = nullptr;
      if (!(lamp.mode & LA_SHADOW)) {
        reason = "disabled";
      }
      else if (lamp.mode & LA_HWRT_USE_SHADOW_MAP) {
        reason = "opt_out";
      }
      else if (primary_only && !sun) {
        reason = "sun_only";
      }
      else if (ob->light_linking && ob->light_linking->blocker_collection &&
               (!hwrt::options().extended_shadows(inst_.scene->hwrt.shadow_policy) || !hwrt::Options::flag("BLENDER_HWRT_LINKS", true)))
      {
        reason = "shadow_link";
      }
      else if (!candidate.directional && !candidate.punctual) {
        reason = "no_projection";
      }
      if (reason) {
        if (trace_stats) {
          std::fprintf(stderr, "HWRTShadow name=%s route=vsm_or_disabled reason=%s\n",
                       ob->id.name + 2, reason);
        }
        continue;
      }
      const int priority = sun ? ((lamp.mode & LA_HWRT_PRIMARY_SUN) ? 2 : 1) : 0;
      const bool soft = !primary_only && (sun ? lamp.sun_angle > 0.0f :
                                               is_area_light(candidate.type) || lamp.radius > 0.0f);
      candidates.append({&candidate, priority, primary_only ? 0.0f : std::abs(lamp.energy), soft});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
      if (a.priority != b.priority) {
        return a.priority > b.priority;
      }
      if (a.power != b.power) {
        return a.power > b.power;
      }
      return std::strcmp(a.light->emitter_object->id.name, b.light->emitter_object->id.name) < 0;
    });
  }
  const int budget = !trace ? 0 : (primary_only ? 1 : inst_.scene->hwrt.shadow_limit);
  Map<const Light *, bool> traced_lights;
  Map<const Light *, int> soft_slots;
  for (const Candidate &cand : candidates) {
    if (budget == 0 || traced_lights.size() < budget) {
      if (cand.light->emitter_object->light_linking &&
          cand.light->emitter_object->light_linking->blocker_collection)
      {
        const uint2 mask = cand.light->shadow_set_membership;
        if (!hwrt_links_.contains(mask)) {
          if (hwrt_links_.size() == 255) {
            if (trace_stats) {
              std::fprintf(stderr, "HWRTShadow route=vsm reason=link_overflow\n");
            }
            continue;
          }
          hwrt_links_.append(mask);
        }
      }
      traced_lights.add_new(cand.light, cand.soft);
      const bool sun = is_sun_light(cand.light->type);
      if (requested_di && !sun && cand.light->point_power >= 0.0f &&
          math::reduce_min(cand.light->color) >= 0.0f &&
          math::reduce_max(cand.light->color) * cand.light->point_power < 1.0e15f)
      {
        /* Conservative screen area of the influence sphere's projected AABB. The
         * shader still tests actual tile/spot and depth coverage per receiver. */
        const auto &camera = inst_.camera.data_get();
        const float radius = cand.light->local.local.influence_radius_max;
        const float3 center = math::transform_point(camera.viewmat,
                                                    cand.light->object_to_world.location());
        float2 lo(1.0f), hi(-1.0f);
        for (int k = 0; k < 8; ++k) {
          const float3 p = center + radius * float3(k & 1 ? 1 : -1, k & 2 ? 1 : -1, k & 4 ? 1 : -1);
          const float4 clip = camera.winmat * float4(p, 1.0f);
          if (clip.w > 0.0f) {
            const float2 point = math::clamp(clip.xy() / clip.w, float2(-1), float2(1));
            lo = math::min(lo, point);
            hi = math::max(hi, point);
          }
        }
        if (radius > 0.0f && center.z - radius < 0.0f && center.z + radius >= 0.0f &&
            math::length_squared(center) <= radius * radius) {
          lo = float2(-1);
          hi = float2(1);
        }
        const float2 span = math::max(hi - lo, float2(0));
        const float area = span.x * span.y * 0.25f;
        di_count_ += int(area > 0.0f);
        di_coverage_ += area;
      }
      const bool extended = hwrt::options().stage >= 2 || inst_.use_rt_reconstruction();
      const int cap = extended ? 5 : 1;
      if (cand.soft && (sun || extended) && soft_count_ < cap &&
          (hwrt::options().filter == hwrt::Options::PerLight ||
           (inst_.use_rt_reconstruction() && hwrt::options().filter != hwrt::Options::Off)) &&
          hwrt::options().budget > 0) {
        soft_slots.add_new(cand.light, soft_count_++);
      }
    }
    else if (trace_stats) {
      std::fprintf(stderr, "HWRTShadow name=%s route=vsm reason=budget\n",
                   cand.light->emitter_object->id.name + 2);
    }
  }
  di_promote_ = di_count_ >= 6 && di_coverage_ >= 1.0f;
  di_demote_ = di_count_ <= 4 || di_coverage_ < 0.5f;
  const bool offline = !inst_.is_viewport() || inst_.is_viewport_image_render;
  if (!di_auto_) {
    di_hold_ = 0;
    di_route_ = false;
  }
  /* Offline decisions are frozen for this render, including subsequent motion steps. */
  if (di_auto_ && offline && !di_offline_frozen_ && trace) {
    di_route_ = di_promote_;
    di_offline_frozen_ = true;
  }
  const bool modern_di = options.stage >= 2;
  const int2 di_extent = inst_.film.render_extent_get();
  const uint64_t pixels = uint64_t(std::max(1, di_extent.x)) * uint64_t(std::max(1, di_extent.y));
  const uint64_t direct_footprint = pixels * (offline ? 72u : 128u);
  /* Sample once per layout. Re-reading the heap after our own allocations
   * would make a stable viewport oscillate between policies. Keep headroom
   * for F12, the scene AS and other engines. This is not an allocation guarantee. */
  if (inst_.is_hwrt_engine && (options.stage > 0 || inst_.use_rt_reconstruction()) &&
      filter_extent_ != di_extent) {
    filter_extent_ = di_extent;
    filter_cap_ = uint64_t(options.budget) << 20;
    int device = 0, free_kib = 0;
    if (GPU_mem_stats_supported()) {
      GPU_mem_stats_get(&device, &free_kib);
    }
    if (device > 0 && free_kib >= 0) {
      const uint64_t free_bytes = uint64_t(free_kib) * 1024u;
      const uint64_t reserve = std::min<uint64_t>(uint64_t(device) * 128u, 1536ull << 20);
      const uint64_t headroom = free_bytes > reserve ? (free_bytes - reserve) / 2u : 0u;
      filter_cap_ = std::min(filter_cap_, headroom);
    }
    else {
      filter_cap_ = std::min<uint64_t>(filter_cap_, 768ull << 20);
    }
    if (di_extent.x > GPU_max_texture_size() || di_extent.y > GPU_max_texture_size() ||
        GPU_max_texture_layers() < 6) {
      filter_cap_ = 0;
    }
    if (options.stats) {
      std::fprintf(stderr, "HWRTBudget size=%dx%d device_kib=%d free_kib=%d cap=%llu\n",
                   di_extent.x, di_extent.y, device, free_kib, (unsigned long long)filter_cap_);
    }
  }
  const uint64_t gi_reserve = inst_.wants_hwrt_gi() ? pixels * (offline ? 72u : 96u) : 0;
  const uint64_t sun_reserve = soft_count_ > 0 ? pixels * (offline ? 24u : 32u) : 0;
  suppress_di_ = modern_di && requested_di &&
                 (direct_footprint + gi_reserve + sun_reserve > filter_cap_);
  if (inst_.is_hwrt_engine && suppress_di_) {
    inst_.info_append("硬件光追显存预算不足，局部灯改用逐灯精确计算");
  }
  const bool permit_di = !modern_di || (trace && inst_.render_buffers.data.shadow_id == -1 &&
                                         !suppress_di_);
  di_active_ = requested_di && permit_di && (!di_auto_ || di_route_) &&
               (!modern_di || di_count_ > 0);
  di_pending_ = di_auto_ && permit_di;
  if (modern_di && di_active_) {
    /* Sun slots survive. Local-light A and B are mutually exclusive. */
    soft_slots.remove_if([](const auto &entry) { return !is_sun_light(entry.key->type); });
    soft_count_ = int(soft_slots.size());
  }
  if (inst_.is_hwrt_engine && modern_di && options.stats) {
    std::fprintf(stderr,
                 "HWRTDirect total=%d eligible=%d coverage=%.5f active=%d auto=%d slots=%d offline=%d\n",
                 local_lights_len_, di_count_, di_coverage_, int(di_active_), int(di_auto_),
                 soft_count_, int(offline));
  }

  auto it_end = light_map_.items().end();
  for (auto it = light_map_.items().begin(); it != it_end; ++it) {
    Light &light = (*it).value;
    /* Do not discard casters in baking mode. See WORKAROUND in `surfels_create`. */
    if (!light.used && !inst_.is_baking()) {
      if (light.style_light_uid != 0) {
        if (LightBakeEntry *entry = node_cookie_gpumats_.lookup_ptr(light.style_light_uid)) {
          GPU_material_free(&entry->gpumaterials);
          node_cookie_gpumats_.remove(light.style_light_uid);
        }
      }
      light_map_.remove(it);
      continue;
    }
  }

  struct LightEntry {
    const ObjectKey *key;
    Light *light;
  };
  Vector<LightEntry> ordered;
  ordered.reserve(light_map_.size());
  for (auto item : light_map_.items()) {
    ordered.append({&item.key, &item.value});
  }
  if (inst_.is_hwrt_engine && modern_di) {
    /* World extraction addresses the first one or two Sun records by source
     * index. Keep their fixed order before sorting named emitters. */
    std::stable_sort(ordered.begin(), ordered.end(), [&](const LightEntry &a, const LightEntry &b) {
      const auto *x = a.light->emitter_object;
      const auto *y = b.light->emitter_object;
      if (!x || !y) {
        if (x || y) {
          return !x;
        }
        return *a.key == world_sunlight_key_[0] && !(*b.key == world_sunlight_key_[0]);
      }
      const int cmp = std::strcmp(x->id.name, y->id.name);
      return cmp == 0 ? a.key->hash() < b.key->hash() : cmp < 0;
    });
  }
  for (const LightEntry &ordered_light : ordered) {
    Light &light = *ordered_light.light;


    light.style_cookie_layer = -1;
    std::unique_ptr<CookieBakeItem> pending_bake;
    if (light.style_mode == LIGHT_STYLE_IMAGE && light.style_image != nullptr) {
      int64_t existing_idx = cookie_images.first_index_of_try(light.style_image);
      if (existing_idx >= 0) {
        light.style_cookie_layer = int(existing_idx);
      }
      else if (cookie_images.size() < LIGHT_COOKIE_MAX_LAYERS) {
        gpu::Texture *src_tex = BKE_image_acquire_gpu_texture(light.style_image, nullptr);
        if (src_tex != nullptr) {
          light.style_cookie_layer = int(cookie_images.size());
          cookie_images.append(light.style_image);
          cookie_src_textures_.append(src_tex);
        }
      }
    }
    else if (light.style_mode == LA_STYLE_NONE && light.style_nodetree != nullptr &&
             light.style_light_uid != 0)
    {
      LightBakeEntry &entry = node_cookie_gpumats_.lookup_or_add_default(light.style_light_uid);
      float4 color(0.0f);
      float strength = 0.0f;
      const bool plain = inst_.is_hwrt_engine &&
                         plain_light_emission(*light.style_nodetree, color, strength);
      const bool same = plain && entry.constant_emission && color == entry.last_color &&
                        strength == entry.last_strength;
      const bool value_edit = plain && !same;
      entry.constant_emission = plain;
      entry.last_color = color;
      entry.last_strength = strength;
      if (value_edit || (light.style_nodetree_dirty && !same) ||
          entry.last_nodetree != light.style_nodetree)
      {
        GPU_material_free(&entry.gpumaterials);
        entry.last_nodetree = light.style_nodetree;
        cookie_bake_revision_++;
      }
      light.style_nodetree_dirty = false;

      GPUMaterial *gpumat = inst_.shaders.light_shader_get(
          light.style_nodetree_name, light.style_nodetree, &entry.gpumaterials, false);
      if (gpumat != nullptr && GPU_material_status(gpumat) == GPU_MAT_SUCCESS) {
        cookie_desired_res = max_ii(
            cookie_desired_res,
            max_ii(LIGHT_COOKIE_ATLAS_RES, light_nodetree_max_image_res(light.style_nodetree)));
        light.style_mode = LA_STYLE_IMAGE;
        light.style_params0 = float4(1.0f, 1.0f, 0.0f, 0.5f);
        light.style_params1 = float4(
            0.0f, 0.25f, uint_as_float(LIGHT_STYLE_FLAG_NO_BORDER_FADE), light.style_params1.w);
        light.style_tex_offset = float4(0.0f);
        light.style_tex_rot = float4(0.0f, 0.0f, 0.0f, light.style_tex_rot.w);
        light.style_tex_scale = float4(1.0f, 1.0f, 1.0f, 0.0f);

        pending_bake = std::make_unique<CookieBakeItem>();
        pending_bake->gpumat = gpumat;
        pending_bake->light_key = *ordered_light.key;
        if (is_spot_light(light.type)) {
          pending_bake->light_bake_type = 0;
          pending_bake->spot_tan = light.spot.spot_tan;
        }
        else if (is_point_light(light.type)) {
          pending_bake->light_bake_type = 1;
        }
        else {
          pending_bake->light_bake_type = 2;
        }
      }
    }

    /* Populate per-light Light Blockers and Collection Intensity Overrides. */
    uint blocker_offset = uint(blocker_buf_.size());
    uint blocker_count = 0u;
    uint override_offset = uint(override_buf_.size());
    uint override_count = 0u;
    if (light.emitter_object != nullptr && light.emitter_object->light_linking != nullptr) {
      const blender::LightLinking &ll = *light.emitter_object->light_linking;
      for (const blender::LightBlocker &b : ll.light_blockers) {
        if ((b.flag & LIGHT_BLOCKER_ENABLED) == 0 || b.object == nullptr ||
            b.object == light.emitter_object)
        {
          continue;
        }
        const blender::Object *b_ob = b.object;
        float bmin[3] = {-1.0f, -1.0f, -1.0f};
        float bmax[3] = {1.0f, 1.0f, 1.0f};
        int sdf_layer = -1;

        if (b.shape == LIGHT_BLOCKER_SHAPE_MESH && b_ob->type == OB_MESH) {
          const blender::Mesh *eval_mesh = BKE_object_get_evaluated_mesh(b_ob);
          if (eval_mesh == nullptr) {
            eval_mesh = id_cast<const blender::Mesh *>(b_ob->data);
          }
          if (eval_mesh != nullptr && eval_mesh->verts_num > 0 && eval_mesh->faces_num > 0) {
            const uint64_t ghash = compute_blocker_mesh_hash(eval_mesh);
            BlockerSDFCache &cache = blocker_sdf_cache_.lookup_or_add_default(eval_mesh);
            cache.used = true;
            if (cache.sdf.is_empty() || cache.geom_hash != ghash) {
              cache.sdf.resize(LIGHT_BLOCKER_SDF_RES * LIGHT_BLOCKER_SDF_RES *
                               LIGHT_BLOCKER_SDF_RES);
              float smin[3], smax[3];
              if (BKE_light_blocker_build_mesh_sdf(
                      b_ob, LIGHT_BLOCKER_SDF_RES, cache.sdf.data(), smin, smax))
              {
                cache.bounds_min = float3(smin);
                cache.bounds_max = float3(smax);
                cache.geom_hash = ghash;
              }
              else {
                cache.sdf.clear();
              }
            }
            if (!cache.sdf.is_empty()) {
              for (int k = 0; k < 3; k++) {
                bmin[k] = cache.bounds_min[k];
                bmax[k] = cache.bounds_max[k];
              }
              int64_t existing = active_sdf_meshes.first_index_of_try(eval_mesh);
              if (existing >= 0) {
                sdf_layer = int(existing);
              }
              else if (active_sdf_meshes.size() < 32) {
                sdf_layer = int(active_sdf_meshes.size());
                active_sdf_meshes.append(eval_mesh);
              }
            }
          }
        }
        else {
          BKE_light_blocker_eval_mesh_bounds(b_ob, bmin, bmax);
        }

        const float3 center = 0.5f * (float3(bmin) + float3(bmax));
        const float3 half_ext = math::max(0.5f * (float3(bmax) - float3(bmin)), float3(1e-4f));
        float4x4 local_to_norm = float4x4::identity();
        local_to_norm[0][0] = 1.0f / half_ext.x;
        local_to_norm[1][1] = 1.0f / half_ext.y;
        local_to_norm[2][2] = 1.0f / half_ext.z;
        local_to_norm[3][0] = -center.x / half_ext.x;
        local_to_norm[3][1] = -center.y / half_ext.y;
        local_to_norm[3][2] = -center.z / half_ext.z;

        const float4x4 w2n = local_to_norm * math::invert(b_ob->object_to_world());

        LightBlockerData gpu_b{};
        gpu_b.world_to_normalized = w2n;
        gpu_b.params = float4(std::clamp(b.intensity, 0.0f, 100.0f),
                              std::clamp(b.softness, 0.0f, 1.0f),
                              float(b.shape),
                              float(uint(b.flag)));
        gpu_b.sdf_info = float4(float(sdf_layer), 1.0f, 0.0f, 0.0f);
        blocker_buf_.append(gpu_b);
        blocker_count++;

        for (int c = 0; c < 4; c++) {
          for (int r = 0; r < 4; r++) {
            uint32_t bits;
            std::memcpy(&bits, &w2n[c][r], sizeof(uint32_t));
            blocker_sig = (blocker_sig * 0x100000001b3ULL) ^ bits;
          }
        }
        uint32_t pbits[4];
        std::memcpy(pbits, &gpu_b.params, sizeof(pbits));
        for (int k = 0; k < 4; k++) {
          blocker_sig = (blocker_sig * 0x100000001b3ULL) ^ pbits[k];
        }
      }

      for (const blender::LightCollectionOverride &ov : ll.collection_overrides) {
        if ((ov.flag & LIGHT_COLLECTION_OVERRIDE_ENABLED) == 0 || ov.collection == nullptr) {
          continue;
        }
        int64_t bit_idx = active_override_collections.first_index_of_try(ov.collection);
        if (bit_idx < 0) {
          if (active_override_collections.size() >= 64) {
            continue;
          }
          bit_idx = active_override_collections.size();
          active_override_collections.append(ov.collection);
          mark_collection_override_objects_recursive(
              ov.collection, uint64_t(1) << uint64_t(bit_idx), object_override_map_);
        }
        const float clamped_int = std::clamp(ov.intensity, 0.0f, 100.0f);
        LightCollectionOverrideData gpu_ov{};
        gpu_ov.data = uint4(uint(bit_idx), float_as_uint(clamped_int), 0u, 0u);
        override_buf_.append(gpu_ov);
        override_count++;
        blocker_sig = (blocker_sig * 0x100000001b3ULL) ^ (uint64_t(gpu_ov.data.x) << 32u) ^
                      uint64_t(gpu_ov.data.y);
      }
    }
    light.blocker_and_override = uint4(
        blocker_offset, blocker_count, override_offset, override_count);

    int dst_idx = is_sun_light(light.type) ? sun_lights_idx++ : local_lights_idx++;
    /* Put all light data into global data SSBO. */
    light_buf_[dst_idx] = light;
    if (inst_.is_hwrt_engine && !light.emitter_object) {
      light_buf_[dst_idx].flags = LightFlag(light.flags | LIGHT_HWRT_WORLD);
      /* GPU sun extraction replaces only color and direction. Its shadow still needs
       * an owner, even if extraction yields zero energy this sample. */
      if (trace && !budget && light.directional &&
          hwrt::options().map_policy(inst_.scene->hwrt.shadow_policy) != hwrt::Options::Legacy)
      {
        LightData &gpu = light_buf_[dst_idx];
        gpu.flags = LightFlag(gpu.flags | LIGHT_HWRT_SHADOW |
                              (inst_.world.sun_angle() > 0.0f ? uint(LIGHT_HWRT_SOFT) : 0u));
        hwrt_shadow_count_++;
      }
    }
    if (di && light.emitter_object) {
      if (light.di_identity == 0) {
        light.di_identity = ++di_serial_;
      }
      const int prev = light.di_slot;
      if (prev >= 0 && prev < di_previous_to_current_.size()) {
        di_previous_to_current_[prev] = dst_idx;
        di_current_to_previous_[dst_idx] = prev;
      }
      light.di_slot = dst_idx;
      const int local_id = dst_idx - sun_lights_len_;
      if (local_id >= 0 && local_id < 32) {
        di_ids_[local_id] = light.di_identity;
      }
      if (di_audit) {
        std::fprintf(stderr, "NativeDI id=%llu prev=%d slot=%d candidate=%d name=%s\n",
                     (unsigned long long)light.di_identity, prev, dst_idx,
                     int(!is_sun_light(light.type) && traced_lights.contains(&light)),
                     light.emitter_object->id.name + 2);
      }
    }
    if (trace) {
      if (const bool *soft = traced_lights.lookup_ptr(&light)) {
        LightData &gpu_light = light_buf_[dst_idx];
        /* This copy lives only on the new engine's light buffer. Linking changes resource
         * handles, so scramble alpha/soft visibility by persistent emitter name instead. */
        const uint scramble = BLI_hash_string(light.emitter_object->id.name + 2) & 255u;
        gpu_light.flags = LightFlag(gpu_light.flags | LIGHT_HWRT_SHADOW | (scramble << 16u));
        if (light.emitter_object->light_linking &&
            light.emitter_object->light_linking->blocker_collection)
        {
          const uint code = uint(hwrt_links_.first_index_of(light.shadow_set_membership)) + 1u;
          gpu_light.flags = LightFlag(uint(gpu_light.flags) | (code << 24u));
        }
        if (*soft) {
          gpu_light.flags = LightFlag(gpu_light.flags | LIGHT_HWRT_SOFT);
          if (const int *slot = soft_slots.lookup_ptr(&light)) {
            gpu_light.flags = LightFlag(gpu_light.flags | (uint(*slot + 1) << 8u));
            soft_slots_[*slot] = dst_idx;
            soft_direction_[*slot] = is_sun_light(gpu_light.type) ?
                                         math::normalize(float3(gpu_light.sun.direction)) :
                                         float3(0.0f);
            soft_keys_[*slot] = ordered_light.key->hash();
          }
        }
        hwrt_shadow_count_++;
        if (trace_stats) {
          std::fprintf(stderr,
                       "HWRTShadow name=%s slot=%d route=%s vsm_other=1 soft=%d type=%d\n",
                       light.emitter_object->id.name + 2,
                       dst_idx,
                       primary_only ? "primary_sun" : "all",
                       int(*soft),
                       int(light.type));
        }
      }
    }
    if (inst_.is_hwrt_engine && light.tilemap_index != LIGHT_NO_SHADOW &&
        !(light_buf_[dst_idx].flags & LIGHT_HWRT_SHADOW))
    {
      hwrt_map_count_++;
    }
    /* Volume state is final only now. Override the GPU copy so removing fog restores the
     * original light immediately, even when the light data itself has not been edited. */
    if (inst_.volume.enabled() && light.directional && light.emitter_object) {
      LightData &gpu_light = light_buf_[dst_idx];
      gpu_light.filter_radius = 0.0f;
      if (light.sun.shadow_angle == 0.0f) {
        gpu_light.flags = LightFlag(gpu_light.flags | LIGHT_HARD_SUN_IN_VOLUME);
      }
      else if ((light.flags & LIGHT_USE_SHADOW_JITTER) && inst_.shadows.get_data().use_jitter) {
        /* The jittered projection already samples the Sun disk. No second overblur cone. */
        gpu_light.sun.shadow_angle_cos = 1.0f;
      }
    }

    if (pending_bake != nullptr &&
        (cookie_src_textures_.size() + cookie_bake_items_.size()) < LIGHT_COOKIE_MAX_LAYERS)
    {
      pending_bake->layer = dst_idx; /* Temporarily store dst_idx; resolved below. */
      cookie_bake_items_.append(std::move(pending_bake));
    }

    /* Untag for next sync. */
    light.used = false;
  }

  for (int i : cookie_bake_items_.index_range()) {
    CookieBakeItem &item = *cookie_bake_items_[i];
    const int dst_idx = item.layer;
    item.layer = int(cookie_src_textures_.size()) + i;
    light_buf_[dst_idx].style_cookie_layer = item.layer;
    if (Light *light = light_map_.lookup_ptr(item.light_key)) {
      light->style_cookie_layer = item.layer;
    }
  }

  /* Finalize Light Blocker SDF 3D atlas, blocker/override SSBOs, and per-object override masks. */
  blocker_sdf_cache_.remove_if([](const auto &item) { return !item.value.used; });
  const int sdf_layer_count = int(active_sdf_meshes.size());
  for (int i = 0; i < int(blocker_buf_.size()); i++) {
    blocker_buf_[i].sdf_info.y = float(std::max(sdf_layer_count, 1));
  }
  if (sdf_layer_count > 0) {
    uint64_t atlas_hash = uint64_t(sdf_layer_count) * 0x9e3779b97f4a7c15ULL;
    for (const blender::Mesh *m : active_sdf_meshes) {
      const BlockerSDFCache &c = blocker_sdf_cache_.lookup(m);
      atlas_hash = (atlas_hash * 0x100000001b3ULL) ^ c.geom_hash ^ uint64_t(uintptr_t(m));
    }
    blocker_sig ^= atlas_hash;
    const int3 atlas_dim(
        LIGHT_BLOCKER_SDF_RES, LIGHT_BLOCKER_SDF_RES, LIGHT_BLOCKER_SDF_RES * sdf_layer_count);
    const bool reallocated = blocker_sdf_tx_.ensure_3d(
        gpu::TextureFormat::SFLOAT_16, atlas_dim, GPU_TEXTURE_USAGE_SHADER_READ);
    if (reallocated || atlas_hash != blocker_sdf_atlas_hash_) {
      const int64_t layer_voxels = int64_t(LIGHT_BLOCKER_SDF_RES) * LIGHT_BLOCKER_SDF_RES *
                                   LIGHT_BLOCKER_SDF_RES;
      Vector<float> stacked_sdf(layer_voxels * sdf_layer_count);
      for (int layer : active_sdf_meshes.index_range()) {
        const BlockerSDFCache &c = blocker_sdf_cache_.lookup(active_sdf_meshes[layer]);
        std::memcpy(stacked_sdf.data() + int64_t(layer) * layer_voxels,
                    c.sdf.data(),
                    sizeof(float) * layer_voxels);
      }
      GPU_texture_update(blocker_sdf_tx_.gpu_texture(), GPU_DATA_FLOAT, stacked_sdf.data());
      blocker_sdf_atlas_hash_ = atlas_hash;
    }
    blocker_sdf_bind_ = blocker_sdf_tx_.gpu_texture();
  }
  else {
    blocker_sdf_bind_ = blocker_sdf_dummy_tx_.gpu_texture();
    blocker_sdf_atlas_hash_ = 0;
  }

  const bool has_overrides = !override_buf_.is_empty();
  inst_.uniform_data.data.scene.light_override_active = has_overrides ? 1u : 0u;
  /* Bit zero requests receiver IDs. Bit one limits secondary history in Film. */
  inst_.uniform_data.data.scene.hwrt_surface_ids = uint(record_ids_) |
      ((record_ids_ && inst_.use_rt_reconstruction()) ? 2u : 0u);
  if (record_ids_) {
    const uint size = uint(receiver_tokens_->size());
    (*receiver_tokens_)[0] = uint4(size, size, 0u, 0u);
    /* The TLAS comparison runs after light sync. Upload once when the final
     * table is bound, after any rigid transforms have been appended. */
    receiver_upload_pending_ = true;
  }

  if (has_overrides) {
    uint32_t max_res_id = 1u;
    for (const PendingReceiver &rec : pending_receivers_) {
      max_res_id = std::max(max_res_id, rec.res_start + rec.res_count);
    }
    obj_override_mask_buf_.resize(max_res_id);
    std::memset(obj_override_mask_buf_.data(), 0, sizeof(uint2) * max_res_id);
    obj_override_mask_buf_[0] = uint2(max_res_id, 0u);
    for (const PendingReceiver &rec : pending_receivers_) {
      uint64_t mask = get_object_override_mask(rec.ob);
      if (rec.parent != nullptr) {
        mask |= get_object_override_mask(rec.parent);
      }
      if (mask != 0ULL) {
        const uint2 m2 = uint64_to_uint2(mask);
        for (uint32_t idx = rec.res_start; idx < rec.res_start + rec.res_count; idx++) {
          if (idx > 0u && idx < max_res_id) {
            obj_override_mask_buf_[idx] = m2;
          }
        }
        blocker_sig = (blocker_sig * 0x100000001b3ULL) ^ mask ^ uint64_t(rec.res_start);
      }
    }
  }
  else {
    obj_override_mask_buf_.resize(1);
    obj_override_mask_buf_[0] = uint2(1u, 0u);
  }
  if (blocker_buf_.is_empty()) {
    blocker_buf_.append(LightBlockerData{});
  }
  if (override_buf_.is_empty()) {
    override_buf_.append(LightCollectionOverrideData{});
  }
  blocker_buf_.push_update();
  override_buf_.push_update();
  obj_override_mask_buf_.push_update();
  inst_.uniform_data.push_update();
  blocker_override_signature_ = blocker_sig;

  /* This scene data buffer is then immutable after this point. */
  light_buf_.push_update();

  const int total_cookie_layers = int(cookie_src_textures_.size() + cookie_bake_items_.size());
  if (total_cookie_layers > 0) {
    for (gpu::Texture *src_tex : cookie_src_textures_) {
      cookie_desired_res = max_ii(
          cookie_desired_res, max_ii(GPU_texture_width(src_tex), GPU_texture_height(src_tex)));
    }
    const int max_layers_res = (total_cookie_layers <= 2) ? LIGHT_COOKIE_ATLAS_MAX_RES :
                               (total_cookie_layers <= 8) ? LIGHT_COOKIE_ATLAS_RES :
                                                            1024;
    const int max_allowed_res = min_ii(max_layers_res, GPU_max_texture_size());
    const int target_res = (cookie_desired_res > 0) ? power_of_2_max_i(cookie_desired_res) :
                                                      LIGHT_COOKIE_ATLAS_RES;
    cookie_atlas_res_ = clamp_i(target_res, 512, max_ii(512, max_allowed_res));

    const int cookie_mip_len = int(std::floor(std::log2(float(cookie_atlas_res_)))) + 1;
    cookie_atlas_tx_.ensure_2d_array(gpu::TextureFormat::SFLOAT_16_16_16_16,
                                     int2(cookie_atlas_res_),
                                     total_cookie_layers,
                                     GPU_TEXTURE_USAGE_SHADER_READ |
                                         GPU_TEXTURE_USAGE_SHADER_WRITE |
                                         GPU_TEXTURE_USAGE_ATTACHMENT,
                                     nullptr,
                                     cookie_mip_len);
    if (!cookie_src_textures_.is_empty()) {
      cookie_pack_ps_.init();
      const int3 dispatch_size(divide_ceil_u(cookie_atlas_res_, LIGHT_COOKIE_PACK_GROUP_SIZE),
                               divide_ceil_u(cookie_atlas_res_, LIGHT_COOKIE_PACK_GROUP_SIZE),
                               1);
      for (int layer : cookie_src_textures_.index_range()) {
        auto &sub = cookie_pack_ps_.sub("PackLayer");
        sub.shader_set(inst_.shaders.static_shader_get(LIGHT_COOKIE_PACK));
        sub.bind_texture(
            "src_tx", cookie_src_textures_[layer], GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
        sub.bind_image("dst_tx", &cookie_atlas_tx_);
        sub.push_constant("dst_layer", layer);
        sub.dispatch(dispatch_size);
      }
      cookie_pack_ps_.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
      cookie_pack_pending_ = true;
    }
    if (!cookie_bake_items_.is_empty()) {
      for (auto &item : cookie_bake_items_) {
        PassSimple &pass = item->pass;
        pass.init();
        pass.state_set(DRW_STATE_WRITE_COLOR);
        pass.material_set(*inst_.manager, item->gpumat, false, inst_.anisotropic_filtering);
        pass.push_constant("light_bake_type", item->light_bake_type);
        pass.push_constant("light_bake_spot_tan", item->spot_tan);
        pass.push_constant("light_bake_res", cookie_atlas_res_);
        pass.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
        pass.bind_resources(inst_.uniform_data);
        pass.bind_resources(inst_.sampling);
        pass.draw_procedural(GPU_PRIM_TRIS, 1, 3);
      }
      cookie_bake_pending_ = true;
    }
    cookie_has_layers_ = true;
  }
  cookie_atlas_bind_ = (cookie_has_layers_ && cookie_atlas_tx_.is_valid()) ?
                           cookie_atlas_tx_.gpu_texture() :
                           cookie_dummy_tx_.gpu_texture();

  /* If exceeding the limit, just trim off the excess to avoid glitchy rendering. */
  if (sun_lights_len_ + local_lights_len_ > CULLING_MAX_ITEM) {
    sun_lights_len_ = min_ii(sun_lights_len_, CULLING_MAX_ITEM);
    local_lights_len_ = min_ii(local_lights_len_, CULLING_MAX_ITEM - sun_lights_len_);
    inst_.info_append_i18n("Error: Too many lights in the scene.");
  }
  lights_len_ = sun_lights_len_ + local_lights_len_;
  if ((inst_.is_viewport() && BLI_getenv("EEVEE_VIEW_TRACE")) || BLI_getenv("EEVEE_SCHEDULE_AUDIT")) {
    std::fprintf(stderr, "ViewLights sun=%d local=%d\n", int(sun_lights_len_), int(local_lights_len_));
  }

  /* Resize to the actual number of lights after pruning. */
  lights_allocated = ceil_to_multiple_u(max_ii(lights_len_, 1), LIGHT_CHUNK);
  /* Original compact keys, sorted -> source, source -> sorted. */
  culling_key_buf_.resize(lights_allocated * (di ? 3 : 1));
  culling_zdist_buf_.resize(lights_allocated);
  culling_light_buf_.resize(lights_allocated);

  {
    int2 render_extent = inst_.film.render_extent_get();
    int2 probe_extent = int2(inst_.sphere_probes.probe_render_extent());
    int2 max_extent = math::max(render_extent, probe_extent);
    /* Compute tile size and total word count. */
    uint word_per_tile = divide_ceil_u(max_ii(lights_len_, 1), 32);
    int2 tiles_extent;
    /* Default to 32 as this is likely to be the maximum
     * tile size used by hardware or compute shading. */
    uint tile_size = 16;
    bool tile_size_valid = false;
    do {
      tile_size *= 2;
      tiles_extent = math::divide_ceil(max_extent, int2(tile_size));
      uint tile_count = tiles_extent.x * tiles_extent.y;
      if (tile_count > max_tile_count_threshold) {
        continue;
      }
      total_word_count_ = tile_count * word_per_tile;
      tile_size_valid = true;

    } while (total_word_count_ > max_word_count_threshold || !tile_size_valid);
    /* Keep aligned with storage buffer requirements. */
    total_word_count_ = ceil_to_multiple_u(total_word_count_, 32);

    culling_data_buf_.tile_word_len = word_per_tile;
    culling_data_buf_.tile_size = tile_size;
    culling_data_buf_.tile_x_len = tiles_extent.x;
    culling_data_buf_.tile_y_len = tiles_extent.y;
    culling_data_buf_.items_count = lights_len_;
    culling_data_buf_.local_lights_len = local_lights_len_;
    culling_data_buf_.sun_lights_len = sun_lights_len_;
  }
  const bool partitioned = di_active_ && modern_di;
  culling_data_buf_.di_exact_offset = partitioned ? total_word_count_ : 0u;
  const bool split = !partitioned && !inst_.is_hwrt_engine && inst_.is_image_render &&
                     !inst_.is_viewport() && !inst_.is_baking() && !inst_.ddgi_active() &&
                     GPU_backend_get_type() == GPU_BACKEND_VULKAN && local_lights_len_ >= 8 &&
                     total_word_count_ <= max_word_count_threshold / 4 &&
                     !BLI_getenv("EEVEE_UNIFIED_LIGHTS");
  culling_data_buf_.volume_offset = split ? total_word_count_ : 0u;
  const uint tile_count = culling_data_buf_.tile_x_len * culling_data_buf_.tile_y_len;
  const bool depth = split && tile_count >= 1024 && !BLI_getenv("EEVEE_NO_DEPTH_MASK");
  culling_data_buf_.depth_offset = depth ? total_word_count_ * 3 : 0u;
  culling_tile_buf_.resize(total_word_count_ * (depth ? 4 : split ? 3 : partitioned ? 2 : 1));

  culling_pass_sync();
  update_pass_sync();
  shape_display_pass_sync();
  debug_pass_sync();
}

void LightModule::shape_display_pass_sync()
{
  shape_display_ps_.init();

  if (lights_len_ == 0) {
    return;
  }

  shape_display_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_ADD |
                              DRW_STATE_CLIP_CONTROL_UNIT_RANGE | inst_.film.depth.test_state);
  shape_display_ps_.shader_set(inst_.shaders.static_shader_get(LIGHT_SHAPE_DISPLAY));
  shape_display_ps_.bind_resources(inst_.uniform_data);
  shape_display_ps_.bind_resources(inst_.volume.result);
  shape_display_ps_.bind_resources(inst_.lights);
  shape_display_ps_.draw_procedural(GPU_PRIM_TRIS, 1, lights_len_ * 6);
}

void LightModule::culling_pass_sync()
{
  uint safe_lights_len = max_ii(lights_len_, 1);
  uint culling_select_dispatch_size = divide_ceil_u(safe_lights_len, CULLING_SELECT_GROUP_SIZE);
  uint culling_sort_dispatch_size = divide_ceil_u(safe_lights_len, CULLING_SORT_GROUP_SIZE);
  uint culling_tile_dispatch_size = divide_ceil_u(total_word_count_, CULLING_TILE_GROUP_SIZE);

  /* NOTE: We reference the buffers that may be resized or updated later. */

  const int di_stride = di_tables_ ? lights_len_ : 0;
  culling_ps_.init();
  {
    auto &sub = culling_ps_.sub("Select");
    sub.shader_set(inst_.shaders.static_shader_get(LIGHT_CULLING_SELECT));
    sub.push_constant("di_stride", di_stride);
    sub.bind_ubo("sunlight_buf", &inst_.world.sunlight);
    sub.bind_ssbo("light_cull_buf", &culling_data_buf_);
    sub.bind_ssbo("in_light_buf", light_buf_);
    sub.bind_ssbo("out_light_buf", culling_light_buf_);
    sub.bind_ssbo("out_zdist_buf", culling_zdist_buf_);
    sub.bind_ssbo("out_key_buf", culling_key_buf_);
    sub.dispatch(int3(culling_select_dispatch_size, 1, 1));
    sub.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  {
    auto &sub = culling_ps_.sub("Sort");
    sub.shader_set(inst_.shaders.static_shader_get(LIGHT_CULLING_SORT));
    sub.push_constant("di_stride", di_stride);
    sub.bind_ssbo("light_cull_buf", &culling_data_buf_);
    sub.bind_ssbo("in_light_buf", light_buf_);
    sub.bind_ssbo("out_light_buf", culling_light_buf_);
    sub.bind_ssbo("in_zdist_buf", culling_zdist_buf_);
    sub.bind_ssbo("in_key_buf", culling_key_buf_);
    sub.dispatch(int3(culling_sort_dispatch_size, 1, 1));
    sub.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  {
    auto &sub = culling_ps_.sub("Zbin");
    sub.shader_set(inst_.shaders.static_shader_get(LIGHT_CULLING_ZBIN));
    sub.bind_ssbo("light_cull_buf", &culling_data_buf_);
    sub.bind_ssbo("light_buf", culling_light_buf_);
    sub.bind_ssbo("out_zbin_buf", culling_zbin_buf_);
    sub.dispatch(int3(1, 1, 1));
    sub.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  {
    auto &sub = culling_ps_.sub("Tiles");
    sub.shader_set(inst_.shaders.static_shader_get(LIGHT_CULLING_TILE));
    sub.bind_ssbo("light_cull_buf", &culling_data_buf_);
    sub.bind_ssbo("light_buf", culling_light_buf_);
    sub.bind_ssbo("out_light_tile_buf", culling_tile_buf_);
    sub.dispatch(int3(culling_tile_dispatch_size, 1, 1));
    sub.barrier(GPU_BARRIER_SHADER_STORAGE);
  }
}

void LightModule::update_pass_sync()
{
  /* TODO(fclem): This dispatch for all light before culling. This could be made better by
   * only running on lights that survive culling using an indirect dispatch. */
  uint safe_lights_len = max_ii(lights_len_, 1);
  uint shadow_setup_dispatch_size = divide_ceil_u(safe_lights_len, CULLING_SELECT_GROUP_SIZE);

  auto &pass = update_ps_;
  pass.init();
  pass.shader_set(inst_.shaders.static_shader_get(LIGHT_SHADOW_SETUP));
  pass.bind_ssbo("light_buf", &culling_light_buf_);
  pass.bind_ssbo("light_cull_buf", &culling_data_buf_);
  pass.bind_ssbo("tilemaps_buf", &inst_.shadows.map_binding_);
  pass.bind_ssbo("tilemaps_clip_buf", &inst_.shadows.clip_binding_);
  pass.bind_resources(inst_.uniform_data);
  pass.bind_resources(inst_.sampling);
  pass.dispatch(int3(shadow_setup_dispatch_size, 1, 1));
  pass.barrier(GPU_BARRIER_SHADER_STORAGE);
}

void LightModule::debug_pass_sync()
{
  if (inst_.debug_mode == eDebugMode::DEBUG_LIGHT_CULLING) {
    debug_draw_ps_.init();
    debug_draw_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_CUSTOM);
    debug_draw_ps_.shader_set(inst_.shaders.static_shader_get(LIGHT_CULLING_DEBUG));
    debug_draw_ps_.bind_resources(inst_.uniform_data);
    debug_draw_ps_.bind_resources(inst_.hiz_buffer.front);
    debug_draw_ps_.bind_ssbo("light_buf", &culling_light_buf_);
    debug_draw_ps_.bind_ssbo("light_cull_buf", &culling_data_buf_);
    debug_draw_ps_.bind_ssbo("light_zbin_buf", &culling_zbin_buf_);
    debug_draw_ps_.bind_ssbo("light_tile_buf", &culling_tile_buf_);
    debug_draw_ps_.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
    debug_draw_ps_.draw_procedural(GPU_PRIM_TRIS, 1, 3);
  }
}

void LightModule::set_view(View &view, const int2 extent)
{
  float far_z = view.far_clip();
  float near_z = view.near_clip();

  culling_data_buf_.zbin_scale = -CULLING_ZBIN_COUNT / fabsf(far_z - near_z);
  culling_data_buf_.zbin_bias = -near_z * culling_data_buf_.zbin_scale;
  culling_data_buf_.tile_to_uv_fac = (culling_data_buf_.tile_size / float2(extent));
  culling_data_buf_.visible_count = 0;
  culling_data_buf_.view_is_flipped = view.is_inverted();
  culling_data_buf_.push_update();

  bool cookie_updated = false;
  if (cookie_pack_pending_) {
    inst_.manager->submit(cookie_pack_ps_);
    cookie_pack_pending_ = false;
    cookie_updated = true;
  }
  if (cookie_bake_pending_) {
    gpu::FrameBuffer *prev_fb = GPU_framebuffer_active_get();
    for (auto &item : cookie_bake_items_) {
      item->fb.ensure(GPU_ATTACHMENT_NONE,
                      GPU_ATTACHMENT_TEXTURE_LAYER(cookie_atlas_tx_, item->layer));
      item->fb.bind();
      GPU_viewport(0, 0, cookie_atlas_res_, cookie_atlas_res_);
      GPU_scissor(0, 0, cookie_atlas_res_, cookie_atlas_res_);
      inst_.manager->submit(item->pass, view);
    }
    if (prev_fb != nullptr) {
      GPU_framebuffer_bind(prev_fb);
    }
    GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                       GPU_BARRIER_TEXTURE_FETCH);
    cookie_bake_pending_ = false;
    cookie_updated = true;
  }
  if (cookie_updated && cookie_atlas_tx_.is_valid()) {
    GPU_texture_update_mipmap_chain(cookie_atlas_tx_.gpu_texture());
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
  }

  offline_mark(inst_, "LightSetup.Cull");
  inst_.manager->submit(culling_ps_, view);
  if (inst_.is_hwrt_engine && lights_len_ > 0 && BLI_getenv("BLENDER_HWRT_DI_AUDIT")) {
    /* Readback is restricted to validation runs. Visibility is per view. */
    GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);
    Array<uint> keys(culling_key_buf_.size());
    GPU_storagebuf_read(culling_key_buf_, keys.data());
    int visible = 0;
    int errors = 0;
    for (int slot = 0; slot < lights_len_; ++slot) {
      const uint sorted = keys[2 * lights_len_ + slot];
      if (sorted != ~0u) {
        ++visible;
        errors += sorted >= uint(lights_len_) || keys[lights_len_ + sorted] != uint(slot);
      }
      const uint src = keys[lights_len_ + slot];
      if (src != ~0u) {
        errors += src >= uint(lights_len_) || keys[2 * lights_len_ + src] != uint(slot);
      }
      const int prev = di_current_to_previous_[slot];
      if (prev >= 0) {
        errors += prev >= di_previous_to_current_.size() || di_previous_to_current_[prev] != slot;
      }
    }
    std::fprintf(stderr, "NativeDIMap total=%d visible=%d errors=%d\n", lights_len_, visible, errors);
  }
  if (!inst_.shadows.pending_pages_) {
    offline_mark(inst_, "LightSetup.Shadow");
    inst_.manager->submit(update_ps_, view);
  }
}

void LightModule::debug_draw(View &view, gpu::FrameBuffer *view_fb)
{
  if (inst_.debug_mode == eDebugMode::DEBUG_LIGHT_CULLING) {
    inst_.info_append("Debug Mode: Light Culling Validation");
    inst_.hiz_buffer.update();
    GPU_framebuffer_bind(view_fb);
    inst_.manager->submit(debug_draw_ps_, view);
  }
}

void LightModule::shape_display_draw(View &view, gpu::FrameBuffer *view_fb)
{
  GPU_framebuffer_bind(view_fb);
  inst_.manager->submit(shape_display_ps_, view);
}

/** \} */

}  // namespace blender::eevee
