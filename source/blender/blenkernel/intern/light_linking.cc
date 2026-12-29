/* SPDX-FileCopyrightText: 2001-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "BKE_light_linking.h"

#include <string>

#include "MEM_guardedalloc.h"

#include "DNA_ID.h"
#include "DNA_collection_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_assert.hh"
#include "BLI_bounds.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"

#include "BKE_bvhutils.hh"
#include "BKE_collection.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"

#include "BLT_translation.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"

namespace blender {

void BKE_light_linking_ensure(Object *object)
{
  if (object->light_linking == nullptr) {
    object->light_linking = MEM_new<LightLinking>(__func__);
  }
}

void BKE_light_linking_copy(Object *object_dst, const Object *object_src, const int copy_flags)
{
  BLI_assert(ELEM(object_dst->light_linking, nullptr, object_src->light_linking));
  if (object_src->light_linking) {
    object_dst->light_linking = MEM_new<LightLinking>(__func__, *(object_src->light_linking));
    BLI_listbase_clear(&object_dst->light_linking->light_blockers);
    BLI_listbase_clear(&object_dst->light_linking->collection_overrides);
    BLI_duplicatelist(&object_dst->light_linking->light_blockers,
                      &object_src->light_linking->light_blockers);
    BLI_duplicatelist(&object_dst->light_linking->collection_overrides,
                      &object_src->light_linking->collection_overrides);
    if ((copy_flags & LIB_ID_CREATE_NO_USER_REFCOUNT) == 0) {
      id_us_plus(id_cast<ID *>(object_dst->light_linking->receiver_collection));
      id_us_plus(id_cast<ID *>(object_dst->light_linking->blocker_collection));
      for (LightCollectionOverride &ov : object_dst->light_linking->collection_overrides) {
        id_us_plus(id_cast<ID *>(ov.collection));
      }
    }
  }
}

void BKE_light_linking_copy_collection(Main *bmain,
                                       Object &object_dst,
                                       const Object &object_src,
                                       const LightLinkingType link_type)
{
  Collection *receiver_collection = BKE_light_linking_collection_get(&object_src, link_type);
  BKE_light_linking_collection_assign(bmain, &object_dst, receiver_collection, link_type);

  DEG_id_tag_update(&object_dst.id, ID_RECALC_SYNC_TO_EVAL | ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
}

void BKE_light_linking_copy_receiver_collection(Main *bmain,
                                                Object &object_dst,
                                                const Object &object_src)
{
  BKE_light_linking_copy_collection(bmain, object_dst, object_src, LIGHT_LINKING_RECEIVER);
}

void BKE_light_linking_copy_blocker_collection(Main *bmain,
                                               Object &object_dst,
                                               const Object &object_src)
{
  BKE_light_linking_copy_collection(bmain, object_dst, object_src, LIGHT_LINKING_BLOCKER);
}

void BKE_light_linking_delete(Object *object, const int delete_flags)
{
  if (object->light_linking) {
    if ((delete_flags & LIB_ID_CREATE_NO_USER_REFCOUNT) == 0) {
      id_us_min(id_cast<ID *>(object->light_linking->receiver_collection));
      id_us_min(id_cast<ID *>(object->light_linking->blocker_collection));
      for (LightCollectionOverride &ov : object->light_linking->collection_overrides) {
        id_us_min(id_cast<ID *>(ov.collection));
      }
    }
    BLI_freelistN(&object->light_linking->light_blockers);
    BLI_freelistN(&object->light_linking->collection_overrides);
    MEM_SAFE_DELETE(object->light_linking);
  }
}

void BKE_light_linking_free_if_empty(Object *object)
{
  if (object->light_linking == nullptr) {
    return;
  }
  if (object->light_linking->receiver_collection == nullptr &&
      object->light_linking->blocker_collection == nullptr &&
      BLI_listbase_is_empty(&object->light_linking->light_blockers) &&
      BLI_listbase_is_empty(&object->light_linking->collection_overrides))
  {
    BKE_light_linking_delete(object, LIB_ID_CREATE_NO_USER_REFCOUNT);
  }
}

Collection *BKE_light_linking_collection_get(const Object *object,
                                             const LightLinkingType link_type)
{
  if (!object->light_linking) {
    return nullptr;
  }

  switch (link_type) {
    case LIGHT_LINKING_RECEIVER:
      return object->light_linking->receiver_collection;
    case LIGHT_LINKING_BLOCKER:
      return object->light_linking->blocker_collection;
  }

  return nullptr;
}

static std::string get_default_collection_name(const Object *object,
                                               const LightLinkingType link_type)
{
  const char *format;

  switch (link_type) {
    case LIGHT_LINKING_RECEIVER:
      format = DATA_("Light Linking for %s");
      break;
    case LIGHT_LINKING_BLOCKER:
      format = DATA_("Shadow Linking for %s");
      break;
  }

  char name[MAX_ID_NAME - 2];
  SNPRINTF_UTF8(name, format, object->id.name + 2);

  return name;
}

Collection *BKE_light_linking_collection_new(Main *bmain,
                                             Object *object,
                                             const LightLinkingType link_type)
{
  const std::string collection_name = get_default_collection_name(object, link_type);

  Collection *new_collection = BKE_collection_add(bmain, nullptr, collection_name.c_str());

  BKE_light_linking_collection_assign(bmain, object, new_collection, link_type);

  return new_collection;
}

void BKE_light_linking_collection_assign_only(Object *object,
                                              Collection *new_collection,
                                              const LightLinkingType link_type)
{
  /* Remove user from old collection. */
  Collection *old_collection = BKE_light_linking_collection_get(object, link_type);
  if (old_collection) {
    id_us_min(&old_collection->id);
  }

  /* Allocate light linking on demand. */
  if (new_collection) {
    BKE_light_linking_ensure(object);
  }

  if (object->light_linking) {
    /* Assign and increment user of new collection. */
    switch (link_type) {
      case LIGHT_LINKING_RECEIVER:
        object->light_linking->receiver_collection = new_collection;
        break;
      case LIGHT_LINKING_BLOCKER:
        object->light_linking->blocker_collection = new_collection;
        break;
      default:
        BLI_assert_unreachable();
        break;
    }

    if (new_collection) {
      id_us_plus(&new_collection->id);
    }

    BKE_light_linking_free_if_empty(object);
  }
}

void BKE_light_linking_collection_assign(Main *bmain,
                                         Object *object,
                                         Collection *new_collection,
                                         const LightLinkingType link_type)
{
  BKE_light_linking_collection_assign_only(object, new_collection, link_type);

  DEG_id_tag_update(&object->id, ID_RECALC_SYNC_TO_EVAL | ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
}

static CollectionObject *find_collection_object(const Collection *collection, const Object *object)
{
  for (CollectionObject &collection_object : collection->gobject) {
    if (collection_object.ob == object) {
      return &collection_object;
    }
  }

  return nullptr;
}

static CollectionChild *find_collection_child(const Collection *collection,
                                              const Collection *child)
{
  for (CollectionChild &collection_child : collection->children) {
    if (collection_child.collection == child) {
      return &collection_child;
    }
  }

  return nullptr;
}

/* Add object to the light linking collection and return corresponding CollectionLightLinking
 * settings.
 *
 * If the object is already in the collection then the content of the collection is not modified,
 * and the existing light linking settings are returned. */
static CollectionLightLinking *light_linking_collection_add_object(Main *bmain,
                                                                   Collection *collection,
                                                                   Object *object)
{
  BKE_collection_object_add(bmain, collection, object);

  CollectionObject *collection_object = find_collection_object(collection, object);

  if (!collection_object) {
    BLI_assert_msg(0, "Object was not found after added to the light linking collection");
    return nullptr;
  }

  return &collection_object->light_linking;
}

/* Add child collection to the light linking collection and return corresponding
 * CollectionLightLinking settings.
 *
 * If the child collection is already in the collection then the content of the collection is
 * not modified, and the existing light linking settings are returned. */
static CollectionLightLinking *light_linking_collection_add_collection(Main *bmain,
                                                                       Collection *collection,
                                                                       Collection *child)
{
  BKE_collection_child_add(bmain, collection, child);

  CollectionChild *collection_child = find_collection_child(collection, child);

  if (!collection_child) {
    BLI_assert_msg(0, "Collection was not found after added to the light linking collection");
    return nullptr;
  }

  return &collection_child->light_linking;
}

static void light_linking_add_receiver_to_collection(Main *bmain,
                                                     Collection *collection,
                                                     ID *receiver,
                                                     const eCollectionLightLinkingState link_state,
                                                     const bool allow_all_objects)
{
  const ID_Type id_type = GS(receiver->name);

  CollectionLightLinking *collection_light_linking = nullptr;

  if (id_type == ID_OB) {
    Object *object = reinterpret_cast<Object *>(receiver);

    if (!allow_all_objects) {
      if (object->type == OB_EMPTY && object->instance_collection) {
        if (!BKE_collection_contains_geometry_recursive(object->instance_collection) &&
            !DEG_object_has_geometry_component(object))
        {
          return;
        }
      }
      else if (!DEG_object_has_geometry_component(object)) {
        return;
      }
    }

    collection_light_linking = light_linking_collection_add_object(bmain, collection, object);
  }
  else if (id_type == ID_GR) {
    collection_light_linking = light_linking_collection_add_collection(
        bmain, collection, reinterpret_cast<Collection *>(receiver));
  }
  else {
    return;
  }

  if (!collection_light_linking) {
    return;
  }

  collection_light_linking->link_state = link_state;

  DEG_id_tag_update(&collection->id, ID_RECALC_HIERARCHY);
  DEG_id_tag_update(receiver, ID_RECALC_SHADING);

  DEG_relations_tag_update(bmain);
}

void BKE_light_linking_add_receiver_to_collection(Main *bmain,
                                                  Collection *collection,
                                                  ID *receiver,
                                                  const eCollectionLightLinkingState link_state)
{
  light_linking_add_receiver_to_collection(bmain, collection, receiver, link_state, false);
}

static void order_collection_receiver_before(Collection *collection,
                                             Collection *receiver,
                                             const ID *before)
{
  CollectionChild *receiver_collection_child = find_collection_child(collection, receiver);
  if (!receiver_collection_child) {
    BLI_assert_msg(0, "Receiver child was not found after adding collection to light linking");
    return;
  }

  const ID_Type before_id_type = GS(before->name);

  if (before_id_type != ID_GR) {
    /* Adding before object: move the collection to the very bottom.
     * This is as far to the bottom as the receiver can be in the flattened list of the collection.
     */
    BLI_remlink(&collection->children, receiver_collection_child);
    BLI_addtail(&collection->children, receiver_collection_child);
    return;
  }

  CollectionChild *before_collection_child = find_collection_child(
      collection, reinterpret_cast<const Collection *>(before));
  if (!before_collection_child) {
    BLI_assert_msg(0, "Before child was not found");
    return;
  }

  BLI_remlink(&collection->children, receiver_collection_child);
  BLI_insertlinkbefore(&collection->children, before_collection_child, receiver_collection_child);
}

static void order_collection_receiver_after(Collection *collection,
                                            Collection *receiver,
                                            const ID *after)
{
  CollectionChild *receiver_collection_child = find_collection_child(collection, receiver);
  if (!receiver_collection_child) {
    BLI_assert_msg(0, "Receiver child was not found after adding collection to light linking");
    return;
  }

  const ID_Type after_id_type = GS(after->name);

  if (after_id_type != ID_GR) {
    /* Adding before object: move the collection to the very bottom.
     * This is as far to the bottom as the receiver can be in the flattened list of the collection.
     */
    BLI_remlink(&collection->children, receiver_collection_child);
    BLI_addtail(&collection->children, receiver_collection_child);
    return;
  }

  CollectionChild *after_collection_child = find_collection_child(
      collection, reinterpret_cast<const Collection *>(after));
  if (!after_collection_child) {
    BLI_assert_msg(0, "After child was not found");
    return;
  }

  BLI_remlink(&collection->children, receiver_collection_child);
  BLI_insertlinkafter(&collection->children, after_collection_child, receiver_collection_child);
}

static void order_object_receiver_before(Collection *collection,
                                         Object *receiver,
                                         const ID *before)
{
  CollectionObject *receiver_collection_object = find_collection_object(collection, receiver);
  if (!receiver_collection_object) {
    BLI_assert_msg(
        0, "Receiver collection object was not found after adding collection to light linking");
    return;
  }

  const ID_Type before_id_type = GS(before->name);

  if (before_id_type != ID_OB) {
    /* Adding before collection: move the receiver to the very beginning of the child objects list.
     * This is as close to the top of the flattened list of the collection content the object can
     * possibly be. */
    BLI_remlink(&collection->gobject, receiver_collection_object);
    BLI_addhead(&collection->gobject, receiver_collection_object);
    return;
  }

  CollectionObject *before_collection_object = find_collection_object(
      collection, reinterpret_cast<const Object *>(before));
  if (!before_collection_object) {
    BLI_assert_msg(0, "Before collection object was not found");
    return;
  }

  BLI_remlink(&collection->gobject, receiver_collection_object);
  BLI_insertlinkbefore(&collection->gobject, before_collection_object, receiver_collection_object);
}

static void order_object_receiver_after(Collection *collection, Object *receiver, const ID *after)
{
  CollectionObject *receiver_collection_object = find_collection_object(collection, receiver);
  if (!receiver_collection_object) {
    BLI_assert_msg(
        0, "Receiver collection object was not found after adding collection to light linking");
    return;
  }

  const ID_Type after_id_type = GS(after->name);

  if (after_id_type != ID_OB) {
    /* Adding after collection: move the receiver to the very beginning of the child objects list.
     * This is as close to the top of the flattened list of the collection content the object can
     * possibly be. */
    BLI_remlink(&collection->gobject, receiver_collection_object);
    BLI_addhead(&collection->gobject, receiver_collection_object);
    return;
  }

  CollectionObject *after_collection_object = find_collection_object(
      collection, reinterpret_cast<const Object *>(after));
  if (!after_collection_object) {
    BLI_assert_msg(0, "After collection object was not found");
    return;
  }

  BLI_remlink(&collection->gobject, receiver_collection_object);
  BLI_insertlinkafter(&collection->gobject, after_collection_object, receiver_collection_object);
}

void BKE_light_linking_add_receiver_to_collection_before(
    Main *bmain,
    Collection *collection,
    ID *receiver,
    const ID *before,
    const eCollectionLightLinkingState link_state)
{
  BLI_assert(before);

  light_linking_add_receiver_to_collection(bmain, collection, receiver, link_state, true);

  if (!before) {
    return;
  }

  const ID_Type id_type = GS(receiver->name);
  if (id_type == ID_OB) {
    order_object_receiver_before(collection, reinterpret_cast<Object *>(receiver), before);
  }
  else if (id_type == ID_GR) {
    order_collection_receiver_before(collection, reinterpret_cast<Collection *>(receiver), before);
  }
}

void BKE_light_linking_add_receiver_to_collection_after(
    Main *bmain,
    Collection *collection,
    ID *receiver,
    const ID *after,
    const eCollectionLightLinkingState link_state)
{
  BLI_assert(after);

  light_linking_add_receiver_to_collection(bmain, collection, receiver, link_state, true);

  if (!after) {
    return;
  }

  const ID_Type id_type = GS(receiver->name);
  if (id_type == ID_OB) {
    order_object_receiver_after(collection, reinterpret_cast<Object *>(receiver), after);
  }
  else if (id_type == ID_GR) {
    order_collection_receiver_after(collection, reinterpret_cast<Collection *>(receiver), after);
  }
}

bool BKE_light_linking_unlink_id_from_collection(Main *bmain,
                                                 Collection *collection,
                                                 ID *id,
                                                 ReportList *reports)
{
  const ID_Type id_type = GS(id->name);

  if (id_type == ID_OB) {
    BKE_collection_object_remove(bmain, collection, reinterpret_cast<Object *>(id), false);
  }
  else if (id_type == ID_GR) {
    BKE_collection_child_remove(bmain, collection, reinterpret_cast<Collection *>(id));
  }
  else {
    BKE_reportf(reports,
                RPT_ERROR,
                "Cannot unlink unsupported '%s' from light linking collection '%s'",
                id->name + 2,
                collection->id.name + 2);
    return false;
  }

  DEG_id_tag_update(&collection->id, ID_RECALC_HIERARCHY);
  if (id_type == ID_OB) {
    DEG_id_tag_update(&collection->id, ID_RECALC_SYNC_TO_EVAL);
  }

  DEG_relations_tag_update(bmain);

  return true;
}

void BKE_light_linking_link_receiver_to_emitter(Main *bmain,
                                                Object *emitter,
                                                Object *receiver,
                                                const LightLinkingType link_type,
                                                const eCollectionLightLinkingState link_state)
{
  if (receiver->type == OB_EMPTY && receiver->instance_collection) {
    if (!BKE_collection_contains_geometry_recursive(receiver->instance_collection) &&
        !DEG_object_has_geometry_component(receiver))
    {
      return;
    }
  }
  else if (!DEG_object_has_geometry_component(receiver)) {
    return;
  }

  Collection *collection = BKE_light_linking_collection_get(emitter, link_type);

  if (!collection) {
    collection = BKE_light_linking_collection_new(bmain, emitter, link_type);
  }

  BKE_light_linking_add_receiver_to_collection(bmain, collection, &receiver->id, link_state);
}

void BKE_light_linking_select_receivers_of_emitter(const Main &bmain,
                                                   Scene *scene,
                                                   ViewLayer *view_layer,
                                                   Object *emitter,
                                                   const LightLinkingType link_type)
{
  Collection *collection = BKE_light_linking_collection_get(emitter, link_type);
  if (!collection) {
    return;
  }

  BKE_view_layer_synced_ensure(bmain, scene, view_layer);

  /* Deselect all currently selected objects in the view layer, but keep the emitter selected.
   * This is because the operation is called from the emitter being active, and it will be
   * confusing to deselect it but keep active. */
  for (Base &base : *BKE_view_layer_object_bases_get(view_layer)) {
    if (base.object == emitter) {
      continue;
    }
    base.flag &= ~BASE_SELECTED;
  }

  /* Select objects which are reachable via the receiver collection hierarchy. */
  for (CollectionObject &cob : collection->gobject) {
    Base *base = BKE_view_layer_base_find(view_layer, cob.ob);
    if (!base) {
      continue;
    }

    /* TODO(sergey): Check whether the object is configured to receive light. */

    base->flag |= BASE_SELECTED;
  }

  DEG_id_tag_update(&scene->id, ID_RECALC_SELECT);
}

LightBlocker *BKE_light_linking_blocker_add(Object *emitter, Object *blocker_object)
{
  BKE_light_linking_ensure(emitter);
  LightBlocker *blocker = MEM_new<LightBlocker>(__func__);
  blocker->object = (blocker_object != emitter) ? blocker_object : nullptr;
  blocker->intensity = 0.0f;
  blocker->softness = 0.1f;
  blocker->shape = LIGHT_BLOCKER_SHAPE_MESH;
  blocker->flag = LIGHT_BLOCKER_ENABLED;
  BLI_addtail(&emitter->light_linking->light_blockers, blocker);
  emitter->light_linking->active_blocker_index = BLI_listbase_count(
                                                     &emitter->light_linking->light_blockers) -
                                                 1;
  return blocker;
}

void BKE_light_linking_blocker_remove(Object *emitter, LightBlocker *blocker)
{
  if (emitter->light_linking == nullptr || blocker == nullptr) {
    return;
  }
  BLI_remlink(&emitter->light_linking->light_blockers, blocker);
  MEM_delete(blocker);
  const int count = BLI_listbase_count(&emitter->light_linking->light_blockers);
  if (emitter->light_linking->active_blocker_index >= count) {
    emitter->light_linking->active_blocker_index = std::max(count - 1, 0);
  }
  BKE_light_linking_free_if_empty(emitter);
}

LightCollectionOverride *BKE_light_linking_override_add(Object *emitter, Collection *collection)
{
  BKE_light_linking_ensure(emitter);
  LightCollectionOverride *ov = MEM_new<LightCollectionOverride>(__func__);
  ov->collection = collection;
  if (collection != nullptr) {
    id_us_plus(&collection->id);
  }
  ov->intensity = 1.0f;
  ov->flag = LIGHT_COLLECTION_OVERRIDE_ENABLED;
  BLI_addtail(&emitter->light_linking->collection_overrides, ov);
  emitter->light_linking->active_override_index =
      BLI_listbase_count(&emitter->light_linking->collection_overrides) - 1;
  return ov;
}

void BKE_light_linking_override_remove(Object *emitter, LightCollectionOverride *override_item)
{
  if (emitter->light_linking == nullptr || override_item == nullptr) {
    return;
  }
  if (override_item->collection != nullptr) {
    id_us_min(&override_item->collection->id);
  }
  BLI_remlink(&emitter->light_linking->collection_overrides, override_item);
  MEM_delete(override_item);
  const int count = BLI_listbase_count(&emitter->light_linking->collection_overrides);
  if (emitter->light_linking->active_override_index >= count) {
    emitter->light_linking->active_override_index = std::max(count - 1, 0);
  }
  BKE_light_linking_free_if_empty(emitter);
}

bool BKE_light_blocker_eval_mesh_bounds(const Object *blocker_ob,
                                        float r_bounds_min[3],
                                        float r_bounds_max[3])
{
  r_bounds_min[0] = r_bounds_min[1] = r_bounds_min[2] = -1.0f;
  r_bounds_max[0] = r_bounds_max[1] = r_bounds_max[2] = 1.0f;

  if (blocker_ob == nullptr || blocker_ob->type != OB_MESH) {
    return false;
  }
  const Mesh *mesh = BKE_object_get_evaluated_mesh(blocker_ob);
  if (mesh == nullptr) {
    mesh = id_cast<const Mesh *>(blocker_ob->data);
  }
  if (mesh == nullptr || mesh->verts_num == 0) {
    return false;
  }
  const std::optional<Bounds<float3>> bounds = mesh->bounds_min_max();
  if (!bounds.has_value()) {
    return false;
  }
  for (int i = 0; i < 3; i++) {
    const float lo = bounds->min[i];
    const float hi = bounds->max[i];
    if (hi - lo < 1e-4f) {
      const float mid = 0.5f * (lo + hi);
      r_bounds_min[i] = mid - 0.5e-3f;
      r_bounds_max[i] = mid + 0.5e-3f;
    }
    else {
      r_bounds_min[i] = lo;
      r_bounds_max[i] = hi;
    }
  }
  return true;
}

static bool light_blocker_point_inside_bvh(bke::BVHTreeFromMesh &bvh_data,
                                           const float3 &point,
                                           const float max_dist)
{
  /* Slightly tilted cardinal rays avoid hitting shared triangle vertices/edges. */
  const float3 dirs[3] = {
      math::normalize(float3(1.0f, 0.0137f, 0.0173f)),
      math::normalize(float3(0.0113f, 1.0f, 0.0191f)),
      math::normalize(float3(0.0167f, 0.0129f, 1.0f)),
  };
  int inside_votes = 0;
  const float eps = std::max(max_dist * 1e-4f, 1e-5f);
  for (int d = 0; d < 3; d++) {
    int hits = 0;
    float3 origin = point;
    float remaining = max_dist;
    for (int iter = 0; iter < 64; iter++) {
      BVHTreeRayHit hit{};
      hit.index = -1;
      hit.dist = remaining;
      if (BLI_bvhtree_ray_cast(bvh_data.tree,
                               origin,
                               dirs[d],
                               0.0f,
                               &hit,
                               bvh_data.raycast_callback,
                               &bvh_data) == -1)
      {
        break;
      }
      hits++;
      const float step = hit.dist + eps;
      if (step >= remaining) {
        break;
      }
      origin += dirs[d] * step;
      remaining -= step;
    }
    if ((hits & 1) != 0) {
      inside_votes++;
    }
  }
  return inside_votes >= 2;
}

bool BKE_light_blocker_build_mesh_sdf(const Object *blocker_ob,
                                      const int res,
                                      float *r_sdf,
                                      float r_bounds_min[3],
                                      float r_bounds_max[3])
{
  if (blocker_ob == nullptr || blocker_ob->type != OB_MESH || res < 2 || r_sdf == nullptr) {
    return false;
  }
  const Mesh *mesh = BKE_object_get_evaluated_mesh(blocker_ob);
  if (mesh == nullptr) {
    mesh = id_cast<const Mesh *>(blocker_ob->data);
  }
  if (mesh == nullptr || mesh->verts_num == 0 || mesh->faces_num == 0) {
    return false;
  }

  float raw_min[3];
  float raw_max[3];
  if (!BKE_light_blocker_eval_mesh_bounds(blocker_ob, raw_min, raw_max)) {
    return false;
  }

  /* Pad bounds by 1 voxel on each side so trilinear filtering near the surface stays clean. */
  const float3 raw_size(raw_max[0] - raw_min[0], raw_max[1] - raw_min[1], raw_max[2] - raw_min[2]);
  const float pad_fac = 1.5f / float(std::max(res - 2, 1));
  const float3 bmin = float3(raw_min) - raw_size * pad_fac;
  const float3 bmax = float3(raw_max) + raw_size * pad_fac;
  const float3 bsize = bmax - bmin;
  const float half_scale = std::max(
      std::max(raw_size.x, std::max(raw_size.y, raw_size.z)) * 0.5f, 1e-4f);
  const float inv_half_scale = 1.0f / half_scale;
  const float max_ray_dist = math::length(bsize) * 2.0f + 1.0f;

  for (int i = 0; i < 3; i++) {
    r_bounds_min[i] = bmin[i];
    r_bounds_max[i] = bmax[i];
  }

  bke::BVHTreeFromMesh bvh_data = mesh->bvh_corner_tris();
  if (bvh_data.tree == nullptr) {
    return false;
  }

  threading::parallel_for(IndexRange(res), 1, [&](const IndexRange z_range) {
    for (const int z : z_range) {
      const float fz = (float(z) + 0.5f) / float(res);
      const float pz = bmin.z + fz * bsize.z;
      for (int y = 0; y < res; y++) {
        const float fy = (float(y) + 0.5f) / float(res);
        const float py = bmin.y + fy * bsize.y;
        for (int x = 0; x < res; x++) {
          const float fx = (float(x) + 0.5f) / float(res);
          const float px = bmin.x + fx * bsize.x;
          const float3 p(px, py, pz);

          BVHTreeNearest nearest{};
          nearest.index = -1;
          nearest.dist_sq = FLT_MAX;
          BLI_bvhtree_find_nearest(
              bvh_data.tree, p, &nearest, bvh_data.nearest_callback, &bvh_data);

          float dist = (nearest.index != -1) ? std::sqrt(std::max(nearest.dist_sq, 0.0f)) :
                                               half_scale;
          const bool inside = light_blocker_point_inside_bvh(bvh_data, p, max_ray_dist);
          const float signed_norm = (inside ? -dist : dist) * inv_half_scale;
          r_sdf[(z * res + y) * res + x] = signed_norm;
        }
      }
    }
  });

  return true;
}

}  // namespace blender
