/* SPDX-FileCopyrightText: 2001-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edobj
 */

#include "object_intern.hh"

#include "BKE_collection.hh"
#include "BKE_context.hh"
#include "BKE_layer.hh"
#include "BKE_light_linking.h"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"

#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_string_utf8.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"

#include "ED_object.hh"
#include "ED_screen.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "UI_resources.hh"

#include "DNA_collection_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "RNA_access.hh"
#include "RNA_define.hh"
#include "RNA_prototypes.hh"

namespace blender::ed::object {

/* -------------------------------------------------------------------- */
/** \name Create New Light Linking Receiver/Blocker Collection Operators
 * \{ */

template<LightLinkingType link_type>
static wmOperatorStatus light_linking_collection_new_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Object *object = context_active_object(C);

  BKE_light_linking_collection_new(bmain, object, link_type);

  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_linking_receiver_collection_new(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "New Light Linking Collection";
  ot->description = "Create new light linking collection used by the active emitter";
  ot->idname = "OBJECT_OT_light_linking_receiver_collection_new";

  /* API callbacks. */
  ot->exec = light_linking_collection_new_exec<LIGHT_LINKING_RECEIVER>;
  ot->poll = ED_operator_object_active_editable;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

void OBJECT_OT_light_linking_blocker_collection_new(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "New Light Linking Collection";
  ot->description = "Create new light linking collection used by the active emitter";
  ot->idname = "OBJECT_OT_light_linking_blocker_collection_new";

  /* API callbacks. */
  ot->exec = light_linking_collection_new_exec<LIGHT_LINKING_BLOCKER>;
  ot->poll = ED_operator_object_active_editable;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Select Light Linking Receivers/Blockers Operator
 * \{ */

template<LightLinkingType link_type>
static wmOperatorStatus light_linking_select_exec(bContext *C, wmOperator * /*op*/)
{
  const Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  Object *emitter = context_active_object(C);

  BKE_light_linking_select_receivers_of_emitter(*bmain, scene, view_layer, emitter, link_type);

  WM_event_add_notifier(C, NC_SCENE | ND_OB_SELECT, scene);

  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_linking_receivers_select(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "Select Light Linking Receivers";
  ot->description = "Select all objects which receive light from this emitter";
  ot->idname = "OBJECT_OT_light_linking_receivers_select";

  /* API callbacks. */
  ot->exec = light_linking_select_exec<LIGHT_LINKING_RECEIVER>;
  ot->poll = ED_operator_object_active;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

void OBJECT_OT_light_linking_blockers_select(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "Select Light Linking Blockers";
  ot->description = "Select all objects which block light from this emitter";
  ot->idname = "OBJECT_OT_light_linking_blockers_select";

  /* API callbacks. */
  ot->exec = light_linking_select_exec<LIGHT_LINKING_BLOCKER>;
  ot->poll = ED_operator_object_active;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Link Receivers/Blockers to Emitter Operator
 * \{ */

template<LightLinkingType link_type>
static wmOperatorStatus light_linking_link_exec(bContext *C, wmOperator *op)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  Object *emitter = context_active_object(C);

  const eCollectionLightLinkingState link_state = eCollectionLightLinkingState(
      RNA_enum_get(op->ptr, "link_state"));

  Collection *collection = BKE_light_linking_collection_get(emitter, link_type);
  if (Scene *collection_scene = BKE_scene_find_from_collection(bmain, collection);
      collection_scene != nullptr)
  {
    BKE_reportf(op->reports,
                RPT_ERROR,
                "Cannot link to light linking collection '%s' that is used by scene '%s'",
                collection->id.name + 2,
                collection_scene->id.name + 2);
    return OPERATOR_CANCELLED;
  }

  CTX_DATA_BEGIN (C, Object *, receiver, selected_objects) {
    if (receiver == emitter) {
      continue;
    }

    BKE_light_linking_link_receiver_to_emitter(bmain, emitter, receiver, link_type, link_state);
  }
  CTX_DATA_END;

  /* It is possible that the receiver collection is also used by the view layer.
   * For this case send a notifier so that the UI is updated for the changes in the collection
   * content. */
  WM_event_add_notifier(C, NC_SCENE | ND_LAYER_CONTENT, scene);

  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_linking_receivers_link(wmOperatorType *ot)
{
  static const EnumPropertyItem link_state_items[] = {
      {COLLECTION_LIGHT_LINKING_STATE_INCLUDE,
       "INCLUDE",
       ICON_NONE,
       "Include",
       "Include selected receivers to receive light from the active emitter"},
      {COLLECTION_LIGHT_LINKING_STATE_EXCLUDE,
       "EXCLUDE",
       ICON_NONE,
       "Exclude",
       "Exclude selected receivers from receiving light from the active emitter"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  /* identifiers */
  ot->name = "Link Receiver Objects to Emitter";
  ot->description = "Light link selected objects to the active emitter object";
  ot->idname = "OBJECT_OT_light_linking_receivers_link";

  /* API callbacks. */
  ot->exec = light_linking_link_exec<LIGHT_LINKING_RECEIVER>;
  ot->poll = ED_operator_object_active_editable;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  ot->prop = RNA_def_enum(ot->srna,
                          "link_state",
                          link_state_items,
                          COLLECTION_LIGHT_LINKING_STATE_INCLUDE,
                          "Link State",
                          "State of the light linking");
}

void OBJECT_OT_light_linking_blockers_link(wmOperatorType *ot)
{
  static const EnumPropertyItem link_state_items[] = {
      {COLLECTION_LIGHT_LINKING_STATE_INCLUDE,
       "INCLUDE",
       ICON_NONE,
       "Include",
       "Include selected blockers to cast shadows from the active emitter"},
      {COLLECTION_LIGHT_LINKING_STATE_EXCLUDE,
       "EXCLUDE",
       ICON_NONE,
       "Exclude",
       "Exclude selected blockers from casting shadows from the active emitter"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  /* identifiers */
  ot->name = "Link Blockers to Emitter";
  ot->description = "Light link selected blockers to the active emitter object";
  ot->idname = "OBJECT_OT_light_linking_blockers_link";

  /* API callbacks. */
  ot->exec = light_linking_link_exec<LIGHT_LINKING_BLOCKER>;
  ot->poll = ED_operator_object_active_editable;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  ot->prop = RNA_def_enum(ot->srna,
                          "link_state",
                          link_state_items,
                          COLLECTION_LIGHT_LINKING_STATE_INCLUDE,
                          "Link State",
                          "State of the shadow linking");
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Unlink from the Light Linking Collection Operator
 * \{ */

static wmOperatorStatus light_linking_unlink_from_collection_exec(bContext *C, wmOperator *op)
{
  Main *bmain = CTX_data_main(C);

  ID *id = static_cast<ID *>(CTX_data_pointer_get_type(C, "id", RNA_ID).data);
  Collection *collection = static_cast<Collection *>(
      CTX_data_pointer_get_type(C, "collection", RNA_Collection).data);

  if (!id || !collection) {
    return OPERATOR_PASS_THROUGH;
  }

  if (Scene *scene = BKE_scene_find_from_collection(bmain, collection); scene != nullptr) {
    BKE_reportf(op->reports,
                RPT_ERROR,
                "Cannot unlink from light linking collection '%s' that is used by scene '%s'",
                collection->id.name + 2,
                scene->id.name + 2);
    return OPERATOR_CANCELLED;
  }

  if (!BKE_light_linking_unlink_id_from_collection(bmain, collection, id, op->reports)) {
    return OPERATOR_CANCELLED;
  }

  /* Copy notifiers from the Outliner's "Unlink" operation for objects and collections. */
  WM_event_add_notifier(C, NC_SCENE | ND_LAYER, nullptr);
  WM_event_add_notifier(C, NC_ID | NA_EDITED, nullptr);
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_OUTLINER, nullptr);

  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_linking_unlink_from_collection(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "Remove From Light Linking Collection";
  ot->description = "Remove this object or collection from the light linking collection";
  ot->idname = "OBJECT_OT_light_linking_unlink_from_collection";

  /* API callbacks. */
  ot->exec = light_linking_unlink_from_collection_exec;
  ot->poll = ED_operator_object_active_editable;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Light Blocker & Collection Intensity Override Operators
 * \{ */

static wmOperatorStatus light_blocker_add_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Object *emitter = context_active_object(C);
  if (emitter == nullptr) {
    return OPERATOR_CANCELLED;
  }

  Object *picked_mesh = nullptr;
  CTX_DATA_BEGIN (C, Object *, ob, selected_objects) {
    if (ob != emitter && ob->type == OB_MESH) {
      picked_mesh = ob;
      break;
    }
  }
  CTX_DATA_END;

  BKE_light_linking_blocker_add(emitter, picked_mesh);
  DEG_id_tag_update(&emitter->id, ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, emitter);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_blocker_add(wmOperatorType *ot)
{
  ot->name = "Add Light Blocker";
  ot->description = "Add a mesh volume light blocker slot to the active light";
  ot->idname = "OBJECT_OT_light_blocker_add";
  ot->exec = light_blocker_add_exec;
  ot->poll = ED_operator_object_active_editable;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static Mesh *create_unit_cube_mesh(Main *bmain, const char *name)
{
  Mesh *mesh = BKE_mesh_new_nomain(8, 0, 6, 24);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  positions[0] = float3(-1.0f, -1.0f, -1.0f);
  positions[1] = float3(1.0f, -1.0f, -1.0f);
  positions[2] = float3(1.0f, 1.0f, -1.0f);
  positions[3] = float3(-1.0f, 1.0f, -1.0f);
  positions[4] = float3(-1.0f, -1.0f, 1.0f);
  positions[5] = float3(1.0f, -1.0f, 1.0f);
  positions[6] = float3(1.0f, 1.0f, 1.0f);
  positions[7] = float3(-1.0f, 1.0f, 1.0f);

  MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
  for (int i = 0; i <= 6; i++) {
    face_offsets[i] = i * 4;
  }
  const int corners[24] = {
      0, 3, 2, 1, /* -Z */
      4, 5, 6, 7, /* +Z */
      0, 1, 5, 4, /* -Y */
      2, 3, 7, 6, /* +Y */
      0, 4, 7, 3, /* -X */
      1, 2, 6, 5, /* +X */
  };
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  for (int i = 0; i < 24; i++) {
    corner_verts[i] = corners[i];
  }
  bke::mesh_calc_edges(*mesh, false, false);
  Mesh *final_mesh = BKE_mesh_add(bmain, name);
  BKE_mesh_nomain_to_mesh(mesh, final_mesh, nullptr);
  return final_mesh;
}

static wmOperatorStatus light_blocker_new_mesh_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  Object *emitter = context_active_object(C);
  if (emitter == nullptr) {
    return OPERATOR_CANCELLED;
  }

  char name[64];
  SNPRINTF_UTF8(name, "LightBlocker_%s", emitter->id.name + 2);
  Mesh *cube_mesh = create_unit_cube_mesh(bmain, name);
  Object *blocker_ob = BKE_object_add_only_object(bmain, OB_MESH, name);
  blocker_ob->data = id_cast<ID *>(cube_mesh);
  blocker_ob->dt = OB_WIRE;
  blocker_ob->visibility_flag |= (OB_HIDE_CAMERA | OB_HIDE_DIFFUSE | OB_HIDE_GLOSSY |
                                  OB_HIDE_TRANSMISSION | OB_HIDE_VOLUME_SCATTER | OB_HIDE_SHADOW);
  /* Place 1.5m along the emitter's forward -Z direction so it is immediately ready to position. */
  const float3 forward = math::normalize(-emitter->object_to_world().z_axis());
  const float3 loc = float3(emitter->loc) + forward * 1.5f;
  blocker_ob->loc[0] = loc.x;
  blocker_ob->loc[1] = loc.y;
  blocker_ob->loc[2] = loc.z;
  blocker_ob->scale[0] = blocker_ob->scale[1] = blocker_ob->scale[2] = 0.75f;

  LayerCollection *lc = BKE_layer_collection_get_active(view_layer);
  BKE_collection_object_add(bmain, lc ? lc->collection : scene->master_collection, blocker_ob);

  BKE_light_linking_blocker_add(emitter, blocker_ob);
  DEG_id_tag_update(&blocker_ob->id, ID_RECALC_TRANSFORM | ID_RECALC_GEOMETRY);
  DEG_id_tag_update(&emitter->id, ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_SCENE | ND_LAYER_CONTENT, scene);
  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, emitter);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_blocker_new_mesh(wmOperatorType *ot)
{
  ot->name = "New Blocker Mesh";
  ot->description =
      "Create an invisible wireframe cube mesh and assign it as a light blocker for this light";
  ot->idname = "OBJECT_OT_light_blocker_new_mesh";
  ot->exec = light_blocker_new_mesh_exec;
  ot->poll = ED_operator_object_active_editable;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static wmOperatorStatus light_blocker_remove_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Object *emitter = context_active_object(C);
  if (emitter == nullptr || emitter->light_linking == nullptr) {
    return OPERATOR_CANCELLED;
  }
  LightBlocker *blocker = static_cast<LightBlocker *>(BLI_findlink(
      &emitter->light_linking->light_blockers, emitter->light_linking->active_blocker_index));
  if (blocker == nullptr) {
    return OPERATOR_CANCELLED;
  }
  BKE_light_linking_blocker_remove(emitter, blocker);
  DEG_id_tag_update(&emitter->id, ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, emitter);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_blocker_remove(wmOperatorType *ot)
{
  ot->name = "Remove Light Blocker";
  ot->description = "Remove the active light blocker slot from the active light";
  ot->idname = "OBJECT_OT_light_blocker_remove";
  ot->exec = light_blocker_remove_exec;
  ot->poll = ED_operator_object_active_editable;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static wmOperatorStatus light_collection_override_add_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Object *emitter = context_active_object(C);
  if (emitter == nullptr) {
    return OPERATOR_CANCELLED;
  }
  BKE_light_linking_override_add(emitter, nullptr);
  DEG_id_tag_update(&emitter->id, ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, emitter);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_collection_override_add(wmOperatorType *ot)
{
  ot->name = "Add Collection Intensity Override";
  ot->description = "Add a per-collection light intensity override to the active light";
  ot->idname = "OBJECT_OT_light_collection_override_add";
  ot->exec = light_collection_override_add_exec;
  ot->poll = ED_operator_object_active_editable;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static wmOperatorStatus light_collection_override_remove_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  Object *emitter = context_active_object(C);
  if (emitter == nullptr || emitter->light_linking == nullptr) {
    return OPERATOR_CANCELLED;
  }
  LightCollectionOverride *ov = static_cast<LightCollectionOverride *>(BLI_findlink(
      &emitter->light_linking->collection_overrides, emitter->light_linking->active_override_index));
  if (ov == nullptr) {
    return OPERATOR_CANCELLED;
  }
  BKE_light_linking_override_remove(emitter, ov);
  DEG_id_tag_update(&emitter->id, ID_RECALC_SHADING);
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, emitter);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_light_collection_override_remove(wmOperatorType *ot)
{
  ot->name = "Remove Collection Intensity Override";
  ot->description = "Remove the active collection intensity override from the active light";
  ot->idname = "OBJECT_OT_light_collection_override_remove";
  ot->exec = light_collection_override_remove_exec;
  ot->poll = ED_operator_object_active_editable;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

/** \} */

}  // namespace blender::ed::object
