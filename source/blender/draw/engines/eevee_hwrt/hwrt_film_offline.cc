/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cstdio>

#include "BKE_anim_data.hh"
#include "BKE_material.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "DNA_camera_types.h"
#include "DNA_material_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "RE_engine.h"
#include "RE_pipeline.h"

#include "engines/eevee/eevee_instance.hh"
#include "hwrt_film.hh"

namespace blender::eevee {

/* FM6A only varies the diffuse estimator. Coverage, closure selection and
 * all other shading terms are still estimated once per raster sample. */
void Film::offline_begin()
{
  if (sequence_) {
    sequence_sync();
    return;
  }
  const auto &opt = hwrt::film_options();
  /* Explicit 4x2 mode. Only the two diffuse directions share a projection.
   * No reprojection or surface equivalence is assumed between separate draws. */
  const bool paired = opt.group == 2 && !opt.full_surface && !quality_output() &&
      inst_.sampling.sample_count() == 8;
  offline_inspect_ = (paired || (opt.stage >= 6 && opt.group > 0)) &&
                     inst_.render && !inst_.is_viewport();
  if (!offline_inspect_) {
    return;
  }
  offline_reject_ = 0;
  offline_meshes_ = 0;
  lighting_group_ = 1;
}

static bool fixed_material(const blender::Material *ma)
{
  if (!ma || !ma->nodetree || BKE_animdata_from_id(&ma->id) ||
      BKE_animdata_from_id(&ma->nodetree->id))
  {
    return false;
  }
  const bNodeTree &tree = *ma->nodetree;
  tree.ensure_topology_cache();
  int outputs = 0, closures = 0;
  for (const bNode *n : tree.all_nodes()) {
    if (n->type_legacy == SH_NODE_OUTPUT_MATERIAL) {
      ++outputs;
      const auto *socket = n->input_by_identifier(UString("Surface"));
      if (!socket || socket->logically_linked_sockets().size() != 1) {
        return false;
      }
    }
    else if (ELEM(n->type_legacy, SH_NODE_BSDF_DIFFUSE, SH_NODE_EMISSION)) {
      ++closures;
    }
    else if (n->type_legacy == SH_NODE_BSDF_PRINCIPLED) {
      ++closures;
      for (const char *id : {"Alpha", "Transmission Weight", "Subsurface Weight", "Coat Weight"}) {
        const auto *socket = n->input_by_identifier(UString(id));
        if (!socket || !socket->default_value || !socket->logically_linked_sockets().is_empty()) {
          return false;
        }
        float value = static_cast<const bNodeSocketValueFloat *>(socket->default_value)->value;
        if (value != (id[0] == 'A' ? 1.0f : 0.0f)) {
          return false;
        }
      }
    }
    else {
      /* No groups, attributes, stochastic nodes, layered or animated inputs. */
      return false;
    }
  }
  return outputs == 1 && closures == 1;
}

void Film::offline_object(const Object &ob, bool duplicated)
{
  if (sequence_) {
    sequence_object(ob, duplicated);
    return;
  }
  const auto &opt = hwrt::film_options();
  if (opt.group == 2 && !opt.full_surface &&
      inst_.sampling.sample_count() == 8) {
    offline_meshes_ += uint(ob.type == OB_MESH);
    return;
  }
  if (offline_reject_) {
    return;
  }
  if (duplicated || !ob.data || BKE_animdata_from_id(&ob.id) ||
      BKE_animdata_from_id(ob.data) || !BLI_listbase_is_empty(&ob.particlesystem))
  {
    offline_reject_ |= 1u;
    return;
  }
  if (ob.type == OB_LAMP) {
    return;
  }
  if (ob.type != OB_MESH) {
    offline_reject_ |= 2u;
    return;
  }
  const int count = BKE_object_material_count_eval(ob, *ob.data);
  if (!count) {
    offline_reject_ |= 4u;
  }
  for (int i = 0; i < count; ++i) {
    if (!fixed_material(BKE_object_material_get_eval(ob, *ob.data, short(i + 1)))) {
      offline_reject_ |= 4u;
      return;
    }
  }
  ++offline_meshes_;
}

void Film::offline_prepare()
{
  if (sequence_) {
    sequence_prepare();
    return;
  }
  const auto &opt = hwrt::film_options();
  const auto &cfg = inst_.scene->hwrt;
  const Object *ob = inst_.camera_eval_object;
  const auto *cam = (ob && ob->type == OB_CAMERA) ?
                        reinterpret_cast<const blender::Camera *>(ob->data) : nullptr;
  if (opt.group == 2 && !opt.full_surface &&
      inst_.sampling.sample_count() == 8) {
    /* One compact cache epoch for all diffuse rays of the same projection.
     * The normal update path must have a consumer after all primary, repair
     * and reflection reads. G5 is a single-candidate strategy, never use it
     * to merge the two independently sampled directions. */
    const bool coherent_grid = cfg.cache_mode == 0 ||
                               (cfg.cache_mode == 13 && (cfg.gi_features & 8));
    const auto &settings = inst_.settings();
    if (!cam || !offline_meshes_ || !rt_beauty_ || !inst_.camera.is_perspective() ||
        (cam->dof.flag & CAM_DOF_ENABLED) || inst_.camera.has_brown_conrady() ||
        (inst_.render->flag & RE_ENGINE_PREVIEW) || (inst_.scene->r.mode & R_MBLUR) ||
        (inst_.scene->r.scemode & R_MULTIVIEW) || (inst_.scene->r.mode & R_BORDER))
    {
      offline_reject_ |= 8u;
    }
    if (quality_output() || !inst_.wants_hwrt_gi() || cfg.gi_samples != 1 || cfg.gi_reconstruction != 0 ||
        !coherent_grid || !inst_.rt_scene.is_valid() || cfg.debug_mode != 0 ||
        BLI_getenv("BLENDER_HWRT_GI_SPATIAL") || BLI_getenv("BLENDER_HWRT_GI_TEMPORAL") ||
        !inst_.use_rt_reconstruction() ||
        (settings.ray_tracing_options.denoise_stages & RAYTRACE_EEVEE_SKIP_DIFFUSE_FILTER))
    {
      offline_reject_ |= 16u;
    }
    if (use_dlaa_ || oidn_enabled() || data_.combined_id < 0 ||
        data_.aov_color_len || data_.aov_value_len ||
        (uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_COMBINED)) != 0)
    {
      offline_reject_ |= 32u;
    }
    if (opt.sequence_render || inst_.sampling.sample_count() != 8 ||
        settings.time_limit > 0.0f)
    {
      offline_reject_ |= 64u;
    }
    if (offline_reject_ == 0) {
      if (inst_.sampling.split_static_samples(2)) {
        lighting_group_ = 2;
      }
      else {
        offline_reject_ |= 128u;
      }
    }
    offline_inspect_ = false;
    if (opt.trace || offline_reject_) {
      std::fprintf(stderr, "FilmPair frame=%d primary=%llu diffuse=%d reject=%u cache=%d "
                           "forward=%d volume=%d\n",
                   inst_.scene->r.cfra, (unsigned long long)inst_.sampling.sample_count(),
                   lighting_group_, offline_reject_, cfg.cache_mode,
                   int(inst_.pipelines.forward.has_receivers()), int(inst_.volume.enabled()));
    }
    return;
  }
  if (!cam || !offline_meshes_ || (cam->dof.flag & CAM_DOF_ENABLED) ||
      inst_.camera.is_panoramic() || inst_.camera.has_brown_conrady() ||
      (inst_.render->flag & (RE_ENGINE_ANIMATION | RE_ENGINE_PREVIEW)) ||
      (inst_.scene->r.mode & R_MBLUR) || (inst_.scene->r.scemode & R_MULTIVIEW) ||
      inst_.volume.enabled() || inst_.pipelines.forward.has_receivers())
  {
    offline_reject_ |= 8u;
  }
  if (!inst_.wants_hwrt_gi() || cfg.gi_samples != 1 || cfg.cache_mode != 0 ||
      BLI_getenv("BLENDER_HWRT_GI_SPATIAL") || BLI_getenv("BLENDER_HWRT_GI_TEMPORAL") ||
      hwrt::Options::integer("BLENDER_HWRT_GI_GUIDE", 0, 0, 2) ||
      cfg.debug_mode >= 10 || !inst_.rt_scene.is_valid())
  {
    offline_reject_ |= 16u;
  }
  if (use_dlaa_ || oidn_enabled() || data_.combined_id < 0 ||
      data_.aov_color_len || data_.aov_value_len ||
      (uint(enabled_passes_) & ~uint(EEVEE_RENDER_PASS_COMBINED)) != 0)
  {
    offline_reject_ |= 32u;
  }
  if (opt.sequence_render || !ELEM(opt.group, 1, 2, 4) ||
      inst_.sampling.sample_count() != 16 || inst_.settings().time_limit > 0.0f)
  {
    offline_reject_ |= 64u;
  }
  if (!offline_reject_) {
    if (opt.group == 1 || opt.full_surface || inst_.sampling.split_static_samples(opt.group)) {
      lighting_group_ = opt.group;
    }
    else {
      offline_reject_ |= 128u;
    }
  }
  offline_inspect_ = false;
  if (opt.trace) {
    std::fprintf(stderr, "FilmBudget request=%d group=%d full=%d surfaces=%llu meshes=%u "
                         "reject=%u base=%d passes=%u\n",
                 opt.group, lighting_group_, int(opt.full_surface),
                 (unsigned long long)inst_.sampling.sample_count(), offline_meshes_,
                 offline_reject_, cfg.gi_samples, uint(enabled_passes_));
  }
}

}  // namespace blender::eevee
