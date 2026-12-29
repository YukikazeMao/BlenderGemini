/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 */

#include <cstdlib>

#include "DNA_camera_types.h"
#include "DNA_text_types.h"

#include "BLI_math_rotation_c.hh"

#include "BLT_translation.hh"

#include "RNA_define.hh"

#include "rna_internal.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#ifdef RNA_RUNTIME

#  include <fmt/format.h>

#  include "BLI_path_utils.hh"
#  include "BLI_string.hh"

#  include "BKE_camera.h"
#  include "BKE_lib_id.hh"
#  include "BKE_main.hh"
#  include "BKE_object.hh"
#  include "BKE_report.hh"

#  include "DEG_depsgraph.hh"
#  include "DEG_depsgraph_build.hh"

#  include "SEQ_relations.hh"

#  include "RE_engine.h"

namespace blender {

static float rna_Camera_angle_get(PointerRNA *ptr)
{
  const Camera *cam = id_cast<const Camera *>(ptr->owner_id);
  float sensor = BKE_camera_sensor_size(cam->sensor_fit, cam->sensor_x, cam->sensor_y);
  return focallength_to_fov(cam->lens, sensor);
}

static void rna_Camera_angle_set(PointerRNA *ptr, float value)
{
  Camera *cam = id_cast<Camera *>(ptr->owner_id);
  float sensor = BKE_camera_sensor_size(cam->sensor_fit, cam->sensor_x, cam->sensor_y);
  cam->lens = fov_to_focallength(value, sensor);
}

static float rna_Camera_angle_x_get(PointerRNA *ptr)
{
  const Camera *cam = id_cast<const Camera *>(ptr->owner_id);
  return focallength_to_fov(cam->lens, cam->sensor_x);
}

static void rna_Camera_angle_x_set(PointerRNA *ptr, float value)
{
  Camera *cam = id_cast<Camera *>(ptr->owner_id);
  cam->lens = fov_to_focallength(value, cam->sensor_x);
}

static float rna_Camera_angle_y_get(PointerRNA *ptr)
{
  const Camera *cam = id_cast<const Camera *>(ptr->owner_id);
  return focallength_to_fov(cam->lens, cam->sensor_y);
}

static void rna_Camera_angle_y_set(PointerRNA *ptr, float value)
{
  Camera *cam = id_cast<Camera *>(ptr->owner_id);
  cam->lens = fov_to_focallength(value, cam->sensor_y);
}

static void rna_Camera_update(Main * /*bmain*/, Scene * /*scene*/, PointerRNA *ptr)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);

  DEG_id_tag_update(&camera->id, 0);
}

struct BrownConradyPresetVals {
  float k1, k2, k3, p1, p2, squeeze;
};

static BrownConradyPresetVals rna_camera_brown_conrady_preset_vals(const int preset)
{
  switch (preset) {
    case 1: /* ARRI Master Anamorphic 40mm */
      return {-0.10f, 0.022f, 0.0f, 0.0f, 0.0f, 1.35f};
    case 2: /* Cooke S4/i 18mm Wide Barrel */
      return {-0.18f, 0.035f, -0.005f, 0.0f, 0.0f, 1.0f};
    case 3: /* GoPro SuperView Action Fisheye */
      return {-0.38f, 0.12f, -0.018f, 0.0f, 0.0f, 1.0f};
    case 4: /* Vintage 85mm Telephoto Pincushion */
      return {0.15f, -0.025f, 0.0f, 0.0f, 0.0f, 1.0f};
    case 5: /* Architectural Tilt-Shift Tangential */
      return {-0.04f, 0.0f, 0.0f, 0.065f, -0.035f, 1.0f};
    default:
      return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  }
}

static void rna_Camera_brown_conrady_preset_update(Main *bmain, Scene *scene, PointerRNA *ptr)
{
  Camera *cam = id_cast<Camera *>(ptr->owner_id);
  if (cam->brown_conrady_preset != 0) {
    const BrownConradyPresetVals v = rna_camera_brown_conrady_preset_vals(cam->brown_conrady_preset);
    cam->brown_conrady_k1 = v.k1;
    cam->brown_conrady_k2 = v.k2;
    cam->brown_conrady_k3 = v.k3;
    cam->brown_conrady_p1 = v.p1;
    cam->brown_conrady_p2 = v.p2;
    cam->brown_conrady_squeeze = v.squeeze;
    cam->brown_conrady_strength = 1.0f;
  }
  rna_Camera_update(bmain, scene, ptr);
}

static void rna_Camera_brown_conrady_param_update(Main *bmain, Scene *scene, PointerRNA *ptr)
{
  Camera *cam = id_cast<Camera *>(ptr->owner_id);
  if (cam->brown_conrady_preset != 0) {
    const BrownConradyPresetVals v = rna_camera_brown_conrady_preset_vals(cam->brown_conrady_preset);
    const bool matches = (std::abs(cam->brown_conrady_k1 - v.k1) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_k2 - v.k2) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_k3 - v.k3) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_p1 - v.p1) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_p2 - v.p2) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_squeeze - v.squeeze) < 1e-4f) &&
                         (std::abs(cam->brown_conrady_strength - 1.0f) < 1e-4f);
    if (!matches) {
      cam->brown_conrady_preset = 0;
    }
  }
  rna_Camera_update(bmain, scene, ptr);
}

static void rna_Camera_dependency_update(Main *bmain, Scene * /*scene*/, PointerRNA *ptr)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);
  DEG_relations_tag_update(bmain);
  DEG_id_tag_update(&camera->id, 0);
}

static void rna_Camera_custom_update(Main * /*bmain*/, Scene *scene, PointerRNA *ptr)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);
  RenderEngineType *engine_type = (scene != nullptr) ? RE_engines_find(scene->r.engine) : nullptr;

  if (engine_type && engine_type->update_custom_camera) {
    /* auto update camera */
    RenderEngine *engine = RE_engine_create(engine_type);
    engine_type->update_custom_camera(engine, camera);
    RE_engine_free(engine);
  }

  DEG_id_tag_update(&camera->id, 0);
}

static void rna_Camera_custom_mode_set(PointerRNA *ptr, int value)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);

  if (camera->custom_mode != eCamera_CustomMode(value)) {
    camera->custom_mode = eCamera_CustomMode(value);
    camera->custom_filepath[0] = '\0';

    /* replace text data-block by filepath */
    if (camera->custom_shader) {
      Text *text = reinterpret_cast<Text *>(camera->custom_shader);

      if (value == CAM_CUSTOM_SHADER_EXTERNAL && text->filepath) {
        STRNCPY(camera->custom_filepath, text->filepath);
        BLI_path_abs(camera->custom_filepath, ID_BLEND_PATH_FROM_GLOBAL(&text->id));
        BLI_path_rel(camera->custom_filepath, ID_BLEND_PATH_FROM_GLOBAL(&camera->id));
      }

      id_us_min(&camera->custom_shader->id);
      camera->custom_shader = nullptr;
    }

    /* remove any bytecode */
    if (camera->custom_bytecode) {
      MEM_delete(camera->custom_bytecode);
      camera->custom_bytecode = nullptr;
    }
    camera->custom_bytecode_hash[0] = '\0';
  }
}

static void rna_Camera_custom_bytecode_get(PointerRNA *ptr, char *value)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);
  strcpy(value, (camera->custom_bytecode) ? camera->custom_bytecode : "");
}

static int rna_Camera_custom_bytecode_length(PointerRNA *ptr)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);
  return (camera->custom_bytecode) ? strlen(camera->custom_bytecode) : 0;
}

static void rna_Camera_custom_bytecode_set(PointerRNA *ptr, const char *value)
{
  Camera *camera = id_cast<Camera *>(ptr->owner_id);
  if (camera->custom_bytecode) {
    MEM_delete(camera->custom_bytecode);
  }

  if (value && value[0]) {
    camera->custom_bytecode = BLI_strdup(value);
  }
  else {
    camera->custom_bytecode = nullptr;
  }
}

static CameraBGImage *rna_Camera_background_images_new(Camera *cam)
{
  CameraBGImage *bgpic = BKE_camera_background_image_new(cam);

  WM_main_add_notifier(NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, cam);

  return bgpic;
}

static void rna_Camera_background_images_remove(Camera *cam,
                                                ReportList *reports,
                                                PointerRNA *bgpic_ptr)
{
  CameraBGImage *bgpic = static_cast<CameraBGImage *>(bgpic_ptr->data);
  if (BLI_findindex(&cam->bg_images, bgpic) == -1) {
    BKE_report(reports, RPT_ERROR, "Background image cannot be removed");
  }

  BKE_camera_background_image_remove(cam, bgpic);
  bgpic_ptr->invalidate();

  WM_main_add_notifier(NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, cam);
}

static void rna_Camera_background_images_clear(Camera *cam)
{
  BKE_camera_background_image_clear(cam);

  WM_main_add_notifier(NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, cam);
}

static std::optional<std::string> rna_Camera_background_image_path(const PointerRNA *ptr)
{
  const CameraBGImage *bgpic = static_cast<const CameraBGImage *>(ptr->data);
  const Camera *camera = id_cast<const Camera *>(ptr->owner_id);

  const int bgpic_index = BLI_findindex(&camera->bg_images, bgpic);

  if (bgpic_index >= 0) {
    return fmt::format("background_images[{}]", bgpic_index);
  }

  return std::nullopt;
}

std::optional<std::string> rna_CameraBackgroundImage_image_or_movieclip_user_path(
    const PointerRNA *ptr)
{
  const char *user = static_cast<const char *>(ptr->data);
  const Camera *camera = id_cast<const Camera *>(ptr->owner_id);

  int bgpic_index = BLI_findindex(&camera->bg_images, user - offsetof(CameraBGImage, iuser));
  if (bgpic_index >= 0) {
    return fmt::format("background_images[{}].image_user", bgpic_index);
  }

  bgpic_index = BLI_findindex(&camera->bg_images, user - offsetof(CameraBGImage, cuser));
  if (bgpic_index >= 0) {
    return fmt::format("background_images[{}].clip_user", bgpic_index);
  }

  return std::nullopt;
}

static bool rna_Camera_background_images_override_apply(
    Main *bmain, RNAPropertyOverrideApplyContext &rnaapply_ctx)
{
  PointerRNA *ptr_dst = &rnaapply_ctx.ptr_dst;
  PointerRNA *ptr_src = &rnaapply_ctx.ptr_src;
  PropertyRNA *prop_dst = rnaapply_ctx.prop_dst;
  IDOverrideLibraryPropertyOperation *opop = rnaapply_ctx.liboverride_operation;

  BLI_assert_msg(opop->operation == LIBOVERRIDE_OP_INSERT_AFTER,
                 "Unsupported RNA override operation on background images collection");

  Camera *cam_dst = id_cast<Camera *>(ptr_dst->owner_id);
  const Camera *cam_src = id_cast<const Camera *>(ptr_src->owner_id);

  /* Remember that insertion operations are defined and stored in correct order, which means that
   * even if we insert several items in a row, we always insert first one, then second one, etc.
   * So we should always find 'anchor' constraint in both _src *and* _dst. */
  CameraBGImage *bgpic_anchor = static_cast<CameraBGImage *>(
      BLI_findlink(&cam_dst->bg_images, opop->subitem_reference_index));

  /* If `bgpic_anchor` is nullptr, `bgpic_src` will be inserted in first position. */
  const CameraBGImage *bgpic_src = static_cast<const CameraBGImage *>(
      BLI_findlink(&cam_src->bg_images, opop->subitem_local_index));

  if (bgpic_src == nullptr) {
    BLI_assert(bgpic_src != nullptr);
    return false;
  }

  CameraBGImage *bgpic_dst = BKE_camera_background_image_copy(bgpic_src, 0);

  /* This handles nullptr anchor as expected by adding at head of list. */
  BLI_insertlinkafter(&cam_dst->bg_images, bgpic_anchor, bgpic_dst);

  RNA_property_update_main(bmain, nullptr, ptr_dst, prop_dst);
  return true;
}

static void rna_Camera_dof_update(Main *bmain, Scene *scene, PointerRNA * /*ptr*/)
{
  seq::relations_invalidate_scene_strips(bmain, scene);
  WM_main_add_notifier(NC_SCENE | ND_SEQUENCER, scene);
}

static void rna_CameraDOF_bokeh_preset_update(Main *bmain, Scene *scene, PointerRNA *ptr)
{
  CameraDOFSettings *dof = static_cast<CameraDOFSettings *>(ptr->data);
  if (dof != nullptr && dof->bokeh_preset != 0) {
    /* Reset stylized bokeh fields to neutral defaults before applying preset. */
    dof->aperture_blades = 0;
    dof->aperture_rotation = 0.0f;
    dof->aperture_ratio = 1.0f;
    dof->bokeh_bubble = 0.0f;
    dof->bokeh_bubble_invert_fg = 0;
    dof->bokeh_cats_eye = 0.0f;
    dof->bokeh_cats_eye_asymmetry = 0.0f;
    dof->bokeh_cats_eye_invert_fg = 0;
    dof->bokeh_cats_eye_rim_mode = 0;
    dof->bokeh_hood_cut = 0.0f;
    dof->bokeh_swirl = 0.0f;
    dof->bokeh_astigmatism = 0.0f;
    dof->bokeh_coma = 0.0f;
    dof->bokeh_field_curvature = 0.0f;
    dof->bokeh_blade_curvature = 0.0f;
    dof->bokeh_donut_radius = 0.0f;
    dof->bokeh_donut_eccentricity = 0.4f;
    dof->bokeh_donut_spider = 0.0f;
    dof->bokeh_outline_strength = 0.0f;
    dof->bokeh_dispersion_mode = 0;
    dof->bokeh_dispersion_strength = 0.0f;
    dof->bokeh_dispersion_invert_fg = 1;
    dof->bokeh_anamorphic_flip_fg = 0;
    dof->bokeh_preserve_energy = 1;
    dof->bokeh_bloom = 0.0f;
    dof->bokeh_bloom_radius = 1.0f;
    dof->bokeh_gamma = 1.0f;

    switch (dof->bokeh_preset) {
      case 1: /* BUBBLE - Trioplan 100mm */
        dof->bokeh_bubble = 0.85f;
        dof->bokeh_bubble_invert_fg = 1;
        dof->bokeh_cats_eye = 0.15f;
        dof->bokeh_outline_strength = 0.30f;
        dof->bokeh_bloom = 0.08f;
        break;
      case 2: /* SWIRL - Helios 44-2 */
        dof->bokeh_swirl = 0.85f;
        dof->bokeh_cats_eye = 0.65f;
        dof->bokeh_cats_eye_asymmetry = 0.25f;
        dof->bokeh_field_curvature = 0.35f;
        dof->bokeh_astigmatism = 0.25f;
        break;
      case 3: /* ANAMORPHIC - 2x Cinema Anamorphic */
        dof->aperture_ratio = 2.0f;
        dof->bokeh_anamorphic_flip_fg = 1;
        dof->bokeh_cats_eye = 0.55f;
        dof->bokeh_cats_eye_asymmetry = 0.20f;
        dof->bokeh_hood_cut = 0.12f;
        dof->bokeh_dispersion_mode = 2; /* LATERAL */
        dof->bokeh_dispersion_strength = 0.35f;
        break;
      case 4: /* DONUT - Reflex Mirror Lens */
        dof->bokeh_donut_radius = 0.52f;
        dof->bokeh_donut_eccentricity = 0.45f;
        dof->bokeh_donut_spider = 0.35f;
        dof->bokeh_cats_eye = 0.20f;
        break;
      case 5: /* CATS_EYE - Fast Prime Optical Vignetting */
        dof->bokeh_cats_eye = 0.80f;
        dof->bokeh_cats_eye_asymmetry = 0.35f;
        dof->bokeh_cats_eye_invert_fg = 1;
        dof->bokeh_hood_cut = 0.15f;
        dof->bokeh_outline_strength = 0.25f;
        break;
      case 6: /* CREAMY - Leica / Cooke Smooth Portrait */
        dof->aperture_blades = 9;
        dof->bokeh_blade_curvature = 0.65f;
        dof->bokeh_bubble = -0.75f;
        dof->bokeh_cats_eye = 0.25f;
        dof->bokeh_bloom = 0.12f;
        break;
      case 7: /* NINJA_STAR - Vintage Contax Planar */
        dof->aperture_blades = 6;
        dof->bokeh_blade_curvature = -0.80f;
        dof->bokeh_cats_eye = 0.35f;
        dof->bokeh_coma = 0.30f;
        break;
      default:
        break;
    }
  }
  if (ptr->owner_id != nullptr) {
    DEG_id_tag_update(ptr->owner_id, ID_RECALC_PARAMETERS);
  }
  rna_Camera_dof_update(bmain, scene, ptr);
}

std::optional<std::string> rna_CameraDOFSettings_path(const PointerRNA *ptr)
{
  /* if there is ID-data, resolve the path using the index instead of by name,
   * since the name used is the name of the texture assigned, but the texture
   * may be used multiple times in the same stack
   */
  if (ptr->owner_id) {
    if (GS(ptr->owner_id->name) == ID_CA) {
      return "dof";
    }
  }

  return "";
}

static void rna_CameraDOFSettings_aperture_blades_set(PointerRNA *ptr, const int value)
{
  CameraDOFSettings *dofsettings = static_cast<CameraDOFSettings *>(ptr->data);

  if (ELEM(value, 1, 2)) {
    if (dofsettings->aperture_blades == 0) {
      dofsettings->aperture_blades = 3;
    }
    else {
      dofsettings->aperture_blades = 0;
    }
  }
  else {
    dofsettings->aperture_blades = value;
  }
}

}  // namespace blender

#else

namespace blender {

static void rna_def_camera_background_image(BlenderRNA *brna)
{
  StructRNA *srna;
  PropertyRNA *prop;

  static const EnumPropertyItem bgpic_source_items[] = {
      {CAM_BGIMG_SOURCE_IMAGE, "IMAGE", 0, "Image", ""},
      {CAM_BGIMG_SOURCE_MOVIE, "MOVIE_CLIP", 0, "Movie Clip", ""},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem bgpic_camera_frame_items[] = {
      {0, "STRETCH", 0, "Stretch", ""},
      {CAM_BGIMG_FLAG_CAMERA_ASPECT, "FIT", 0, "Fit", ""},
      {CAM_BGIMG_FLAG_CAMERA_ASPECT | CAM_BGIMG_FLAG_CAMERA_CROP, "CROP", 0, "Crop", ""},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem bgpic_display_depth_items[] = {
      {0, "BACK", 0, "Back", ""},
      {CAM_BGIMG_FLAG_FOREGROUND, "FRONT", 0, "Front", ""},
      {0, nullptr, 0, nullptr, nullptr},
  };

  srna = RNA_def_struct(brna, "CameraBackgroundImage", nullptr);
  RNA_def_struct_sdna(srna, "CameraBGImage");
  RNA_def_struct_ui_text(
      srna, "Background Image", "Image and settings for display in the 3D View background");
  RNA_def_struct_path_func(srna, "rna_Camera_background_image_path");

  prop = RNA_def_boolean(srna,
                         "is_override_data",
                         false,
                         "Override Background Image",
                         "In a local override camera, whether this background image comes from "
                         "the linked reference camera, or is local to the override");
  RNA_def_property_clear_flag(prop, PROP_EDITABLE);
  RNA_def_property_boolean_negative_sdna(
      prop, nullptr, "flag", CAM_BGIMG_FLAG_OVERRIDE_LIBRARY_LOCAL);

  RNA_define_lib_overridable(true);

  prop = RNA_def_property(srna, "source", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "source");
  RNA_def_property_enum_items(prop, bgpic_source_items);
  RNA_def_property_ui_text(prop, "Background Source", "Data source used for background");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "image", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "ima");
  RNA_def_property_ui_text(prop, "Image", "Image displayed and edited in this space");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "clip", PROP_POINTER, PROP_NONE);
  RNA_def_property_pointer_sdna(prop, nullptr, "clip");
  RNA_def_property_ui_text(prop, "MovieClip", "Movie clip displayed and edited in this space");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "image_user", PROP_POINTER, PROP_NONE);
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_struct_type(prop, "ImageUser");
  RNA_def_property_pointer_sdna(prop, nullptr, "iuser");
  RNA_def_property_ui_text(
      prop,
      "Image User",
      "Parameters defining which layer, pass and frame of the image is displayed");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "clip_user", PROP_POINTER, PROP_NONE);
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_struct_type(prop, "MovieClipUser");
  RNA_def_property_pointer_sdna(prop, nullptr, "cuser");
  RNA_def_property_ui_text(
      prop, "Clip User", "Parameters defining which frame of the movie clip is displayed");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "offset", PROP_FLOAT, PROP_XYZ);
  RNA_def_property_float_sdna(prop, nullptr, "offset");
  RNA_def_property_ui_text(prop, "Offset", "");
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, RNA_TRANSLATION_PREC_DEFAULT);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "scale", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "scale");
  RNA_def_property_ui_text(prop, "Scale", "Scale the background image");
  RNA_def_property_range(prop, 0.0, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.0, 10.0, 0.100, RNA_TRANSLATION_PREC_DEFAULT);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "rotation", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_float_sdna(prop, nullptr, "rotation");
  RNA_def_property_ui_text(
      prop, "Rotation", "Rotation for the background image (ortho view only)");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "use_flip_x", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_FLIP_X);
  RNA_def_property_ui_text(prop, "Flip Horizontally", "Flip the background image horizontally");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "use_flip_y", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_FLIP_Y);
  RNA_def_property_ui_text(prop, "Flip Vertically", "Flip the background image vertically");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "alpha", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_float_sdna(prop, nullptr, "alpha");
  RNA_def_property_ui_text(
      prop, "Opacity", "Image opacity to blend the image against the background color");
  RNA_def_property_range(prop, 0.0, 1.0);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_expanded", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_flag(prop, PROP_NO_DEG_UPDATE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_EXPANDED);
  RNA_def_property_ui_text(prop, "Show Expanded", "Show the details in the user interface");
  RNA_def_property_ui_icon(prop, ICON_RIGHTARROW, 1);

  prop = RNA_def_property(srna, "use_camera_clip", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_CAMERACLIP);
  RNA_def_property_ui_text(prop, "Camera Clip", "Use movie clip from active scene camera");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_background_image", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_negative_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_DISABLED);
  RNA_def_property_ui_text(prop, "Show Background Image", "Show this image as background");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_on_foreground", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_BGIMG_FLAG_FOREGROUND);
  RNA_def_property_ui_text(
      prop, "Show On Foreground", "Show this image in front of objects in viewport");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  /* expose 1 flag as a enum of 2 items */
  prop = RNA_def_property(srna, "display_depth", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_bitflag_sdna(prop, nullptr, "flag");
  RNA_def_property_enum_items(prop, bgpic_display_depth_items);
  RNA_def_property_ui_text(prop, "Depth", "Display under or over everything");
  RNA_def_property_translation_context(prop, BLT_I18NCONTEXT_ID_CAMERA);
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  /* expose 2 flags as a enum of 3 items */
  prop = RNA_def_property(srna, "frame_method", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_bitflag_sdna(prop, nullptr, "flag");
  RNA_def_property_enum_items(prop, bgpic_camera_frame_items);
  RNA_def_property_enum_default(prop, CAM_BGIMG_FLAG_CAMERA_ASPECT);
  RNA_def_property_ui_text(prop, "Frame Method", "How the image fits in the camera frame");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  RNA_define_lib_overridable(false);
}

static void rna_def_camera_background_images(BlenderRNA *brna, PropertyRNA *cprop)
{
  StructRNA *srna;
  FunctionRNA *func;
  PropertyRNA *parm;

  RNA_def_property_srna(cprop, "CameraBackgroundImages");
  srna = RNA_def_struct(brna, "CameraBackgroundImages", nullptr);
  RNA_def_struct_sdna(srna, "Camera");
  RNA_def_struct_ui_text(srna, "Background Images", "Collection of background images");

  func = RNA_def_function(srna, "new", "rna_Camera_background_images_new");
  RNA_def_function_ui_description(func, "Add new background image");
  parm = RNA_def_pointer(
      func, "image", "CameraBackgroundImage", "", "Image displayed as viewport background");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, ParameterFlag(0));
  RNA_def_function_return(func, parm);

  func = RNA_def_function(srna, "remove", "rna_Camera_background_images_remove");
  RNA_def_function_ui_description(func, "Remove background image");
  RNA_def_function_flag(func, FUNC_USE_REPORTS);
  parm = RNA_def_pointer(
      func, "image", "CameraBackgroundImage", "", "Image displayed as viewport background");
  RNA_def_parameter_flags(parm, PROP_NEVER_NULL, PARM_REQUIRED | PARM_RNAPTR);
  RNA_def_parameter_clear_flags(parm, PROP_THICK_WRAP, ParameterFlag(0));

  func = RNA_def_function(srna, "clear", "rna_Camera_background_images_clear");
  RNA_def_function_ui_description(func, "Remove all background images");
}

static void rna_def_camera_stereo_data(BlenderRNA *brna)
{
  StructRNA *srna;
  PropertyRNA *prop;

  static const EnumPropertyItem convergence_mode_items[] = {
      {CAM_S3D_OFFAXIS, "OFFAXIS", 0, "Off-Axis", "Off-axis frustums converging in a plane"},
      {CAM_S3D_PARALLEL, "PARALLEL", 0, "Parallel", "Parallel cameras with no convergence"},
      {CAM_S3D_TOE,
       "TOE",
       0,
       "Toe-in",
       "Rotated cameras, looking at the same point at the convergence distance"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem pivot_items[] = {
      {CAM_S3D_PIVOT_LEFT, "LEFT", 0, "Left", ""},
      {CAM_S3D_PIVOT_RIGHT, "RIGHT", 0, "Right", ""},
      {CAM_S3D_PIVOT_CENTER, "CENTER", 0, "Center", ""},
      {0, nullptr, 0, nullptr, nullptr},
  };

  srna = RNA_def_struct(brna, "CameraStereoData", nullptr);
  RNA_def_struct_sdna(srna, "CameraStereoSettings");
  RNA_def_struct_nested(brna, srna, "Camera");
  RNA_def_struct_ui_text(srna, "Stereo", "Stereoscopy settings for a Camera data-block");

  RNA_define_lib_overridable(true);

  prop = RNA_def_property(srna, "convergence_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, convergence_mode_items);
  RNA_def_property_ui_text(prop, "Mode", "");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "pivot", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, pivot_items);
  RNA_def_property_ui_text(prop, "Pivot", "");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "interocular_distance", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 0.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.0f, 1e4f, 1, 3);
  RNA_def_property_ui_text(
      prop,
      "Interocular Distance",
      "Set the distance between the eyes - the stereo plane distance / 30 should be fine");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "convergence_distance", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 0.00001f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.00001f, 15.0f, 1, 3);
  RNA_def_property_ui_text(prop,
                           "Convergence Plane Distance",
                           "The converge point for the stereo cameras "
                           "(often the distance between a projector and the projection screen)");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "use_spherical_stereo", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_S3D_SPHERICAL);
  RNA_def_property_ui_text(prop,
                           "Spherical Stereo",
                           "Render every pixel rotating the camera around the "
                           "middle of the interocular distance");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "use_pole_merge", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_S3D_POLE_MERGE);
  RNA_def_property_ui_text(
      prop, "Use Pole Merge", "Fade interocular distance to 0 after the given cutoff angle");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "pole_merge_angle_from", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, 0.0f, M_PI_2);
  RNA_def_property_ui_text(
      prop, "Pole Merge Start Angle", "Angle at which interocular distance starts to fade to 0");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "pole_merge_angle_to", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, 0.0f, M_PI_2);
  RNA_def_property_ui_text(
      prop, "Pole Merge End Angle", "Angle at which interocular distance is 0");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  RNA_define_lib_overridable(false);
}

static void rna_def_camera_dof_settings_data(BlenderRNA *brna)
{
  StructRNA *srna;
  PropertyRNA *prop;

  srna = RNA_def_struct(brna, "CameraDOFSettings", nullptr);
  RNA_def_struct_sdna(srna, "CameraDOFSettings");
  RNA_def_struct_path_func(srna, "rna_CameraDOFSettings_path");
  RNA_def_struct_ui_text(srna, "Depth of Field", "Depth of Field settings");

  RNA_define_lib_overridable(true);

  prop = RNA_def_property(srna, "use_dof", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_DOF_ENABLED);
  RNA_def_property_ui_text(prop, "Depth of Field", "Use Depth of Field");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "focus_object", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(prop, "Object");
  RNA_def_property_pointer_sdna(prop, nullptr, "focus_object");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_ui_text(
      prop, "Focus Object", "Use this object to define the depth of field focal point");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dependency_update");

  prop = RNA_def_property(srna, "focus_subtarget", PROP_STRING, PROP_NONE);
  RNA_def_property_string_sdna(prop, nullptr, "focus_subtarget");
  RNA_def_property_ui_text(
      prop, "Focus Bone", "Use this armature bone to define the depth of field focal point");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dependency_update");

  prop = RNA_def_property(srna, "focus_distance", PROP_FLOAT, PROP_DISTANCE);
  // RNA_def_property_pointer_sdna(prop, nullptr, "focus_distance");
  RNA_def_property_range(prop, 0.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.0f, 5000.0f, 1, 4);
  RNA_def_property_ui_text(
      prop, "Focus Distance", "Distance to the focus point for depth of field");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "use_focus_range", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_DOF_USE_FOCUS_RANGE);
  RNA_def_property_ui_text(prop, "手动焦平面范围", "关闭时由光圈和成像分辨率决定清晰范围。开启时使用后处理景深并停用相机景深抖动");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "focus_range", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 0.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.0f, 1000.0f, 1, 4);
  RNA_def_property_ui_text(prop, "焦平面范围", "清晰区域的总厚度，对焦距离前后各一半。零表示只保留对焦面");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "show_focus_range", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_DOF_DEBUG_FOCUS_RANGE);
  RNA_def_property_ui_text(prop, "焦平面调试", "在 EEVEE 渲染视图及最终渲染中以绿色显示清晰区、蓝色显示近景焦外、红色显示远景焦外");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "aperture_fstop", PROP_FLOAT, PROP_NONE);
  RNA_def_property_ui_text(
      prop,
      "F-Stop",
      "F-Stop ratio (lower numbers give more defocus, higher numbers give a sharper image)");
  RNA_def_property_range(prop, 0.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.1f, 128.0f, 10, 1);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "aperture_blades", PROP_INT, PROP_NONE);
  RNA_def_property_ui_text(
      prop, "Blades", "Number of blades in aperture for polygonal bokeh (at least 3)");
  RNA_def_property_range(prop, 0, 16);
  RNA_def_property_int_funcs(prop, nullptr, "rna_CameraDOFSettings_aperture_blades_set", nullptr);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "aperture_rotation", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_text(prop, "Rotation", "Rotation of blades in aperture");
  RNA_def_property_range(prop, -M_PI, M_PI);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "aperture_ratio", PROP_FLOAT, PROP_NONE);
  RNA_def_property_ui_text(prop, "Ratio", "Distortion to simulate anamorphic lens bokeh");
  RNA_def_property_range(prop, 0.01f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.01f, 2.0f, 0.1, 3);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_image", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(prop, "Image");
  RNA_def_property_pointer_sdna(prop, nullptr, "bokeh_image");
  RNA_def_property_flag(prop, PROP_EDITABLE);
  RNA_def_property_override_flag(prop, PROPOVERRIDE_OVERRIDABLE_LIBRARY);
  RNA_def_property_ui_text(
      prop,
      "散景图像 (Bokeh Image)",
      "用于塑造并着色离焦散景光斑的自定义 RGB 图像核（EEVEE）");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dependency_update");

  prop = RNA_def_property(srna, "bokeh_bubble", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "球面像差 (奶油 ↔ 泡泡)",
      "负值为中心柔和羽化的奶油散景（欠校正球差），正值为边缘提亮的肥皂泡散景（过校正球差）");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_cats_eye", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "猫眼散景",
      "向画面边缘裁剪散景光斑的光学暗角效应");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_swirl", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "旋涡散景",
      "模拟 Petzval 镜头像散的切向散景压缩效果");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_field_curvature", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "像场弯曲",
      "焦平面在画面边缘向镜头方向或远离镜头方向的弯曲程度");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_bloom", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop, "散景辉光", "高亮离焦高光周围柔和辉光光晕的强度");
  RNA_def_property_range(prop, 0.0f, 5.0f);
  RNA_def_property_ui_range(prop, 0.0f, 2.0f, 1, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_bloom_radius", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop, "辉光半径", "高亮散景光斑周围光晕的相对扩散半径");
  RNA_def_property_range(prop, 0.1f, 4.0f);
  RNA_def_property_ui_range(prop, 0.25f, 3.0f, 1, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_gamma", PROP_FLOAT, PROP_NONE);
  RNA_def_property_ui_text(
      prop,
      "散景 Gamma",
      "应用于超过散射阈值高光亮度的幂曲线（大于 1 可使亮部散景更突出）");
  RNA_def_property_range(prop, 0.1f, 4.0f);
  RNA_def_property_ui_range(prop, 0.25f, 3.0f, 1, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  static const EnumPropertyItem bokeh_dirt_shape_items[] = {
      {0, "DUST", 0, "灰尘", "分布在镜头光圈上的细小灰尘颗粒与斑点"},
      {1, "STREAK", 0, "擦痕条纹", "方向性的细微划痕与擦拭条纹"},
      {2, "MOTTLED", 0, "水渍斑驳", "自然的水渍与污迹圆环"},
      {3, "ONION", 0, "洋葱圈", "非球面镜片研磨产生的同心圆环纹理"},
      {4,
       "SCRATCHES",
       0,
       "镜面划痕",
       "产生明亮镜面耀斑条纹与暗色凹槽的镜头表面划痕"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem bokeh_cats_eye_rim_items[] = {
      {0, "BOTH", 0, "双侧", "高亮整个散景轮廓的外边缘"},
      {1, "SINGLE_OUTER", 0, "单侧（主光圈弧）", "仅高亮主光圈一侧的弧线"},
      {2, "SINGLE_INNER", 0, "单侧（暗角裁剪弧）", "仅高亮猫眼暗角裁剪一侧的弧线"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem bokeh_dispersion_mode_items[] = {
      {0, "NONE", 0, "无", "不启用散景色散"},
      {1, "RED_BLUE", 0, "红 / 蓝", "红与蓝通道之间的色散分离"},
      {2, "RED_GREEN", 0, "红 / 绿", "红与绿通道之间的色散分离"},
      {3, "YELLOW_GREEN", 0, "黄 / 绿", "黄与绿通道之间的色散分离"},
      {4, "YELLOW_BLUE", 0, "黄 / 蓝", "黄与蓝通道之间的色散分离"},
      {5, "BLUE_GREEN", 0, "蓝 / 绿", "蓝与绿通道之间的色散分离"},
      {6, "RGB", 0, "RGB 全光谱", "完整的红、绿、蓝三通道色散"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  prop = RNA_def_property(srna, "bokeh_dirt_strength", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop, "镜头脏迹", "散景光斑内部程序化灰尘与污迹瑕疵的强度");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dirt_shape", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, bokeh_dirt_shape_items);
  RNA_def_property_ui_text(prop, "脏迹形态", "散景内部镜头瑕疵的纹理样式");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dirt_seed", PROP_INT, PROP_NONE);
  RNA_def_property_ui_text(prop, "脏迹随机种子", "镜头脏迹图案的随机种子");
  RNA_def_property_range(prop, 0, 10000);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_bubble_width", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(prop, "球差亮环宽度", "亮环向内延伸的宽度，占光斑半径的比例");
  RNA_def_property_range(prop, 0.01f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_rim_width", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(prop, "外轮廓亮边宽度", "亮环向内延伸的宽度，占光斑半径的比例");
  RNA_def_property_range(prop, 0.01f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_outline_strength", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop, "外轮廓亮边", "散景光斑外缘亮边的强度");
  RNA_def_property_range(prop, 0.0f, 3.0f);
  RNA_def_property_ui_range(prop, 0.0f, 2.0f, 1, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_cats_eye_rim_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, bokeh_cats_eye_rim_items);
  RNA_def_property_ui_text(
      prop,
      "亮边位置",
      "猫眼散景中哪一侧边缘接收外轮廓亮边高光");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dispersion_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, bokeh_dispersion_mode_items);
  RNA_def_property_ui_text(prop, "色散模式", "色差 / 色散的颜色分离模式");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dispersion_strength", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop, "色散强度", "散景中色差 / 色散的强度");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dirt_rotation", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_text(
      prop, "脏迹旋转", "旋转散景光瞳内部的镜头脏迹与擦拭条纹");
  RNA_def_property_range(prop, -M_PI * 2.0, M_PI * 2.0);
  RNA_def_property_ui_range(prop, -M_PI, M_PI, 10, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dirt_diffraction", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "脏迹衍射",
      "灰尘颗粒周围细微明亮衍射光晕的强度");
  RNA_def_property_range(prop, 0.0f, 2.0f);
  RNA_def_property_ui_range(prop, 0.0f, 1.0f, 1, 2);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_dispersion_invert_fg", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "bokeh_dispersion_invert_fg", 1);
  RNA_def_property_ui_text(
      prop,
      "反转前景轴向色散",
      "翻转前景与背景之间的轴向色散颜色顺序 (LoCA)");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_preserve_energy", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "bokeh_preserve_energy", 1);
  RNA_def_property_ui_text(
      prop,
      "保持能量守恒",
      "当外轮廓亮边、镜头脏迹或折返甜甜圈较强时自动补偿曝光");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_cats_eye_asymmetry", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "口径蚀非对称",
      "前后镜筒半径差异导致的猫眼内外弧非对称曲率");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_hood_cut", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "遮光罩平切口",
      "模拟电影遮光罩或反光镜箱遮挡产生的散景平直切边");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_cats_eye_invert_fg", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "bokeh_cats_eye_invert_fg", 1);
  RNA_def_property_ui_text(
      prop,
      "反转前景口径蚀",
      "在焦前与焦后之间反转口径蚀非对称曲率与单侧亮边方向");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_bubble_invert_fg", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "bokeh_bubble_invert_fg", 1);
  RNA_def_property_ui_text(
      prop,
      "反转前景球面像差",
      "在前景与背景之间翻转奶油/泡泡球差极性（真实镜头常呈焦后奶油、焦前硬边）");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_blade_curvature", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "叶片曲率 (忍者镖 ↔ 弧形)",
      "正值为圆润的弧形光圈叶片，负值为老蔡司风格的凹边忍者镖/手里剑散景（需叶片数 >= 3）");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_donut_radius", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "折返甜甜圈半径",
      "折返/反射镜头副镜造成的散景中央空心遮挡半径");
  RNA_def_property_range(prop, 0.0f, 0.85f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_donut_eccentricity", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "甜甜圈离轴偏心",
      "画面边缘折返甜甜圈内环相对外环的偏心位移程度（形成月牙环）");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_donut_spider", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "副镜十字支架",
      "反射镜头固定副镜的十字支架在散景环上留下的细微暗条阴影");
  RNA_def_property_range(prop, 0.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_astigmatism", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "像散 (Astigmatism)",
      "离轴子午与弧矢焦面分离：焦前与焦后分别呈放射状与切向椭圆拉伸");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_coma", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_ui_text(
      prop,
      "慧差 (Coma)",
      "画面边缘高光点拖出的光学海鸥翼 / 彗星状尾翼（正值向外，负值向内）");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  prop = RNA_def_property(srna, "bokeh_anamorphic_flip_fg", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "bokeh_anamorphic_flip_fg", 1);
  RNA_def_property_ui_text(
      prop,
      "变形前景轴向反转",
      "当光圈比率不为 1 时，自动将前景散景的横竖椭圆轴向与背景反转（真实变形宽银幕特性）");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_dof_update");

  static const EnumPropertyItem dof_bokeh_preset_items[] = {
      {0, "CUSTOM", 0, "自定义", "暴露全部风格化光学散景参数以进行精细微调"},
      {1, "BUBBLE", 0, "泡泡焦 (Trioplan 100mm)", "经典肥皂泡二线性散景预设，仅保留核心调节项"},
      {2, "SWIRL", 0, "旋焦 (Helios 44-2)", "八羽怪螺旋焦外与像场弯曲预设，仅保留核心调节项"},
      {3, "ANAMORPHIC", 0, "变形宽银幕镜头 (Anamorphic 2x)", "2x 变形椭圆散景、前景轴向反转与边缘色散预设"},
      {4, "DONUT", 0, "折返甜甜圈镜头 (Reflex Mirror)", "折返副镜空心圆环、离轴月牙与十字支架预设"},
      {5, "CATS_EYE", 0, "大光圈猫眼口径蚀 (Cat's Eye)", "强非对称口径蚀与遮光罩切口预设"},
      {6, "CREAMY", 0, "奶油人像柔焦 (Leica / Cooke)", "欠校正球差奶油化焦外与圆润光圈预设"},
      {7, "NINJA_STAR", 0, "老蔡司忍者镖 (Contax Ninja Star)", "六叶片凹边手里剑光圈与离轴慧差预设"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  prop = RNA_def_property(srna, "bokeh_preset", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "bokeh_preset");
  RNA_def_property_enum_items(prop, dof_bokeh_preset_items);
  RNA_def_property_ui_text(
      prop,
      "散景预设",
      "选择预设的风格化镜头散景档案（选“自定义”可展开全部完整参数）");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_CameraDOF_bokeh_preset_update");

  RNA_define_lib_overridable(false);
}

void RNA_def_camera(BlenderRNA *brna)
{
  StructRNA *srna;
  PropertyRNA *prop;
  static const EnumPropertyItem prop_type_items[] = {
      {CAM_PERSP, "PERSP", 0, "Perspective", ""},
      {CAM_ORTHO, "ORTHO", 0, "Orthographic", ""},
      {CAM_PANO, "PANO", 0, "Panoramic", ""},
      {CAM_CUSTOM, "CUSTOM", 0, "Custom", ""},
      {0, nullptr, 0, nullptr, nullptr},
  };
  static const EnumPropertyItem prop_lens_unit_items[] = {
      {0, "MILLIMETERS", 0, "Millimeters", "Specify focal length of the lens in millimeters"},
      {CAM_ANGLETOGGLE,
       "FOV",
       0,
       "Field of View",
       "Specify the lens as the field of view's angle"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  static const EnumPropertyItem sensor_fit_items[] = {
      {CAMERA_SENSOR_FIT_AUTO,
       "AUTO",
       0,
       "Auto",
       "Fit to the sensor width or height depending on image resolution"},
      {CAMERA_SENSOR_FIT_HOR, "HORIZONTAL", 0, "Horizontal", "Fit to the sensor width"},
      {CAMERA_SENSOR_FIT_VERT, "VERTICAL", 0, "Vertical", "Fit to the sensor height"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem panorama_type_items[] = {
      {CAM_PANORAMA_EQUIRECTANGULAR,
       "EQUIRECTANGULAR",
       0,
       "Equirectangular",
       "Spherical camera for environment maps, also known as Lat Long panorama"},
      {CAM_PANORAMA_EQUIANGULAR_CUBEMAP_FACE,
       "EQUIANGULAR_CUBEMAP_FACE",
       0,
       "Equiangular Cubemap Face",
       "Single face of an equiangular cubemap"},
      {CAM_PANORAMA_MIRRORBALL,
       "MIRRORBALL",
       0,
       "Mirror Ball",
       "Mirror ball mapping for environment maps"},
      {CAM_PANORAMA_FISHEYE_EQUIDISTANT,
       "FISHEYE_EQUIDISTANT",
       0,
       "Fisheye Equidistant",
       "Ideal for fulldomes, ignore the sensor dimensions"},
      {CAM_PANORAMA_FISHEYE_EQUISOLID,
       "FISHEYE_EQUISOLID",
       0,
       "Fisheye Equisolid",
       "Similar to most fisheye modern lens, takes sensor dimensions into consideration"},
      {CAM_PANORAMA_FISHEYE_LENS_POLYNOMIAL,
       "FISHEYE_LENS_POLYNOMIAL",
       0,
       "Fisheye Lens Polynomial",
       "Defines the lens projection as polynomial to allow real world camera lenses to be "
       "mimicked"},
      {CAM_PANORAMA_CENTRAL_CYLINDRICAL,
       "CENTRAL_CYLINDRICAL",
       0,
       "Central Cylindrical",
       "Projection onto a virtual cylinder from its center, similar as a rotating panoramic "
       "camera"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem custom_mode_items[] = {
      {CAM_CUSTOM_SHADER_INTERNAL, "INTERNAL", 0, "Internal", "Use internal text data-block"},
      {CAM_CUSTOM_SHADER_EXTERNAL, "EXTERNAL", 0, "External", "Use external file"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  static const EnumPropertyItem brown_conrady_preset_items[] = {
      {0, "CUSTOM", 0, "自定义", "手动调节 k1, k2, k3, p1, p2 与变形挤压比参数"},
      {1,
       "ARRI_MASTER_ANAMORPHIC_40",
       0,
       "ARRI Master Anamorphic 40mm",
       "变形宽银幕桶形畸变与水平挤压呼吸感"},
      {2,
       "COOKE_S4_18MM",
       0,
       "Cooke S4/i 18mm 广角桶形",
       "电影广角定焦镜头桶形畸变标定参数"},
      {3,
       "GOPRO_SUPERVIEW_FISHEYE",
       0,
       "GoPro SuperView 运动鱼眼",
       "大曲率超广角运动相机鱼眼桶形畸变"},
      {4,
       "VINTAGE_85MM_PINCUSHION",
       0,
       "复古 85mm 长焦枕形",
       "经典长焦镜头向内枕形畸变"},
      {5,
       "ARCHITECTURAL_TILTSHIFT",
       0,
       "建筑移轴切向畸变",
       "带切向离心系数 p1/p2 的移轴镜透视畸变"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  srna = RNA_def_struct(brna, "Camera", "ID");
  RNA_def_struct_ui_text(srna, "Camera", "Camera data-block for storing camera settings");
  RNA_def_struct_ui_icon(srna, ICON_CAMERA_DATA);

  RNA_define_lib_overridable(true);

  /* Enums */
  prop = RNA_def_property(srna, "type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, prop_type_items);
  RNA_def_property_ui_text(prop, "Type", "Camera types");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "sensor_fit", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "sensor_fit");
  RNA_def_property_enum_items(prop, sensor_fit_items);
  RNA_def_property_ui_text(
      prop, "Sensor Fit", "Method to fit image and field of view angle inside the sensor");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  /* Number values */

  prop = RNA_def_property(srna, "passepartout_alpha", PROP_FLOAT, PROP_FACTOR);
  RNA_def_property_float_sdna(prop, nullptr, "passepartalpha");
  RNA_def_property_ui_text(
      prop, "Passepartout Alpha", "Opacity (alpha) of the darkened overlay in Camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "angle_x", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, DEG2RAD(0.367), DEG2RAD(172.847));
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Horizontal FOV", "Camera lens horizontal field of view");
  RNA_def_property_float_funcs(prop, "rna_Camera_angle_x_get", "rna_Camera_angle_x_set", nullptr);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "angle_y", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, DEG2RAD(0.367), DEG2RAD(172.847));
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Vertical FOV", "Camera lens vertical field of view");
  RNA_def_property_float_funcs(prop, "rna_Camera_angle_y_get", "rna_Camera_angle_y_set", nullptr);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "angle", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, DEG2RAD(0.367), DEG2RAD(172.847));
  RNA_def_property_clear_flag(prop, PROP_ANIMATABLE);
  RNA_def_property_ui_text(prop, "Field of View", "Camera lens field of view");
  RNA_def_property_float_funcs(prop, "rna_Camera_angle_get", "rna_Camera_angle_set", nullptr);
  RNA_def_property_float_default(prop, 0.6911504f);
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "clip_start", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 1e-6f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.001f, FLT_MAX, 10, 3);
  RNA_def_property_ui_text(prop, "Clip Start", "Camera near clipping distance");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "clip_end", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 1e-6f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.001f, FLT_MAX, 10, 3);
  RNA_def_property_ui_text(prop, "Clip End", "Camera far clipping distance");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "lens", PROP_FLOAT, PROP_DISTANCE_CAMERA);
  RNA_def_property_float_sdna(prop, nullptr, "lens");
  RNA_def_property_range(prop, 1.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 1.0f, 5000.0f, 100, 4);
  RNA_def_property_ui_text(
      prop, "Focal Length", "Perspective Camera focal length value in millimeters");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "sensor_width", PROP_FLOAT, PROP_DISTANCE_CAMERA);
  RNA_def_property_float_sdna(prop, nullptr, "sensor_x");
  RNA_def_property_range(prop, 1.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 1.0f, 100.0f, 100, 4);
  RNA_def_property_ui_text(
      prop, "Sensor Width", "Horizontal size of the image sensor area in millimeters");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "sensor_height", PROP_FLOAT, PROP_DISTANCE_CAMERA);
  RNA_def_property_float_sdna(prop, nullptr, "sensor_y");
  RNA_def_property_range(prop, 1.0f, FLT_MAX);
  RNA_def_property_ui_range(prop, 1.0f, 100.0f, 100, 4);
  RNA_def_property_ui_text(
      prop, "Sensor Height", "Vertical size of the image sensor area in millimeters");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "ortho_scale", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "ortho_scale");
  RNA_def_property_range(prop, FLT_MIN, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.001f, 10000.0f, 10, 3);
  RNA_def_property_ui_text(
      prop, "Orthographic Scale", "Orthographic Camera scale (similar to zoom)");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "display_size", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_float_sdna(prop, nullptr, "drawsize");
  RNA_def_property_range(prop, 0.01f, 1000.0f);
  RNA_def_property_ui_range(prop, 0.01, 100, 1, 2);
  RNA_def_property_ui_text(
      prop, "Display Size", "Apparent size of the Camera object in the 3D View");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "shift_x", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "shiftx");
  RNA_def_property_ui_range(prop, -2.0, 2.0, 1, 3);
  RNA_def_property_ui_text(prop, "Shift X", "Camera horizontal shift");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "shift_y", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "shifty");
  RNA_def_property_ui_range(prop, -2.0, 2.0, 1, 3);
  RNA_def_property_ui_text(prop, "Shift Y", "Camera vertical shift");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  /* Stereo Settings */
  prop = RNA_def_property(srna, "stereo", PROP_POINTER, PROP_NONE);
  RNA_def_property_flag(prop, PROP_NEVER_NULL);
  RNA_def_property_pointer_sdna(prop, nullptr, "stereo");
  RNA_def_property_struct_type(prop, "CameraStereoData");
  RNA_def_property_ui_text(prop, "Stereo", "");

  /* flag */
  prop = RNA_def_property(srna, "show_limits", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOWLIMITS);
  RNA_def_property_ui_text(
      prop, "Show Limits", "Display the clipping range and focus point on the camera");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "show_mist", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOWMIST);
  RNA_def_property_ui_text(
      prop, "Show Mist", "Display a line from the Camera to indicate the mist area");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "show_passepartout", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOWPASSEPARTOUT);
  RNA_def_property_ui_text(
      prop, "Show Passepartout", "Show a darkened overlay outside the image area in Camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_safe_areas", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOW_SAFE_MARGINS);
  RNA_def_property_ui_text(
      prop, "Show Safe Areas", "Show TV title safe and action safe areas in Camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_safe_center", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOW_SAFE_CENTER);
  RNA_def_property_ui_text(prop,
                           "Show Center-Cut Safe Areas",
                           "Show safe areas to fit content in a different aspect ratio");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_name", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOWNAME);
  RNA_def_property_ui_text(prop, "Show Name", "Show the active Camera's name in Camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_sensor", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOWSENSOR);
  RNA_def_property_ui_text(
      prop, "Show Sensor Size", "Show sensor size (film gate) in Camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_background_images", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "flag", CAM_SHOW_BG_IMAGE);
  RNA_def_property_ui_text(
      prop, "Display Background Images", "Display reference images behind objects in the 3D View");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "lens_unit", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_bitflag_sdna(prop, nullptr, "flag");
  RNA_def_property_enum_items(prop, prop_lens_unit_items);
  RNA_def_property_ui_text(prop, "Lens Unit", "Unit to edit lens in for the user interface");

  /* Composition Guides */
  prop = RNA_def_property(srna, "composition_guide_color", PROP_FLOAT, PROP_COLOR);
  RNA_def_property_ui_text(
      prop, "Composition Guide Color", "Color and alpha for compositional guide overlays");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_center", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_CENTER);
  RNA_def_property_ui_text(
      prop, "Center", "Display center composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_center_diagonal", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_CENTER_DIAG);
  RNA_def_property_ui_text(
      prop, "Center Diagonal", "Display diagonal center composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_thirds", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_THIRDS);
  RNA_def_property_ui_text(
      prop, "Thirds", "Display rule of thirds composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_golden", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_GOLDEN);
  RNA_def_property_ui_text(
      prop, "Golden Ratio", "Display golden ratio composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_golden_tria_a", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_GOLDEN_TRI_A);
  RNA_def_property_ui_text(prop,
                           "Golden Triangle A",
                           "Display golden triangle A composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_golden_tria_b", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_GOLDEN_TRI_B);
  RNA_def_property_ui_text(prop,
                           "Golden Triangle B",
                           "Display golden triangle B composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_harmony_tri_a", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_HARMONY_TRI_A);
  RNA_def_property_ui_text(
      prop, "Harmonious Triangle A", "Display harmony A composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  prop = RNA_def_property(srna, "show_composition_harmony_tri_b", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(
      prop, nullptr, "composition_guide_flags", COMPOSITION_GUIDES_HARMONY_TRI_B);
  RNA_def_property_ui_text(
      prop, "Harmonious Triangle B", "Display harmony B composition guide inside the camera view");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  /* Panoramic settings. */
  prop = RNA_def_property(srna, "panorama_type", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_items(prop, panorama_type_items);
  RNA_def_property_ui_text(prop, "Panorama Type", "Distortion to use for the calculation");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_fov", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, 0.1745, 10.0 * M_PI);
  RNA_def_property_ui_range(prop, 0.1745, 2.0 * M_PI, 3, 2);
  RNA_def_property_ui_text(prop, "Field of View", "Field of view for the fisheye lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_lens", PROP_FLOAT, PROP_NONE);
  RNA_def_property_range(prop, 0.01, 100.0);
  RNA_def_property_ui_range(prop, 0.01, 15.0, 3, 2);
  RNA_def_property_ui_text(prop, "Fisheye Lens", "Lens focal length (mm)");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "latitude_min", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, -0.5 * M_PI, 0.5 * M_PI);
  RNA_def_property_ui_range(prop, -0.5 * M_PI, 0.5 * M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Min Latitude", "Minimum latitude (vertical angle) for the equirectangular lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "latitude_max", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_range(prop, -0.5 * M_PI, 0.5 * M_PI);
  RNA_def_property_ui_range(prop, -0.5 * M_PI, 0.5 * M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Max Latitude", "Maximum latitude (vertical angle) for the equirectangular lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "longitude_min", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -M_PI, M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Min Longitude", "Minimum longitude (horizontal angle) for the equirectangular lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "longitude_max", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -M_PI, M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Max Longitude", "Maximum longitude (horizontal angle) for the equirectangular lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_polynomial_k0", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, 6);
  RNA_def_property_ui_text(prop, "Fisheye Polynomial K0", "Coefficient K0 of the lens polynomial");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_polynomial_k1", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, 6);
  RNA_def_property_ui_text(prop, "Fisheye Polynomial K1", "Coefficient K1 of the lens polynomial");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_polynomial_k2", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, 6);
  RNA_def_property_ui_text(prop, "Fisheye Polynomial K2", "Coefficient K2 of the lens polynomial");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_polynomial_k3", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, 6);
  RNA_def_property_ui_text(prop, "Fisheye Polynomial K3", "Coefficient K3 of the lens polynomial");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "fisheye_polynomial_k4", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -FLT_MAX, FLT_MAX, 0.1, 6);
  RNA_def_property_ui_text(prop, "Fisheye Polynomial K4", "Coefficient K4 of the lens polynomial");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "central_cylindrical_range_u_min", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -M_PI, M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Min Longitude", "Minimum Longitude value for the central cylindrical lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "central_cylindrical_range_u_max", PROP_FLOAT, PROP_ANGLE);
  RNA_def_property_ui_range(prop, -M_PI, M_PI, 3, 2);
  RNA_def_property_ui_text(
      prop, "Max Longitude", "Maximum Longitude value for the central cylindrical lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "central_cylindrical_range_v_min", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_ui_range(prop, -10.0f, 10.0f, 0.1f, 3);
  RNA_def_property_ui_text(
      prop, "Min Height", "Minimum Height value for the central cylindrical lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "central_cylindrical_range_v_max", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_ui_range(prop, -10.0f, 10.0f, 0.1f, 3);
  RNA_def_property_ui_text(
      prop, "Max Height", "Maximum Height value for the central cylindrical lens");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "central_cylindrical_radius", PROP_FLOAT, PROP_DISTANCE);
  RNA_def_property_range(prop, 0.00001f, FLT_MAX);
  RNA_def_property_ui_range(prop, 0.00001f, 10.0f, 0.1f, 3);
  RNA_def_property_ui_text(prop, "Cylinder Radius", "Radius of the virtual cylinder");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  /* Brown-Conrady 5-parameter real-time lens distortion settings. */
  prop = RNA_def_property(srna, "brown_conrady_enable", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "brown_conrady_enable", 1);
  RNA_def_property_ui_text(
      prop,
      "Brown-Conrady 镜头畸变",
      "在 EEVEE 实时管线中启用 Brown-Conrady 5 参数 (k1, k2, k3, p1, p2) 物理镜头畸变");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "brown_conrady_preset", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_sdna(prop, nullptr, "brown_conrady_preset");
  RNA_def_property_enum_items(prop, brown_conrady_preset_items);
  RNA_def_property_ui_text(prop, "镜头畸变预设", "真实电影相机光学畸变标定预设");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_preset_update");

  prop = RNA_def_property(srna, "brown_conrady_strength", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_strength");
  RNA_def_property_range(prop, -2.0f, 2.0f);
  RNA_def_property_ui_range(prop, -2.0f, 2.0f, 1.0f, 3);
  RNA_def_property_ui_text(prop, "畸变总强度", "Brown-Conrady 畸变系数全局倍率");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_k1", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_k1");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_ui_range(prop, -1.0f, 1.0f, 0.5f, 4);
  RNA_def_property_ui_text(prop, "径向 K1 (r^2)", "二次径向畸变系数 k1");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_k2", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_k2");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_ui_range(prop, -1.0f, 1.0f, 0.5f, 4);
  RNA_def_property_ui_text(prop, "径向 K2 (r^4)", "四次径向畸变系数 k2");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_k3", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_k3");
  RNA_def_property_range(prop, -1.0f, 1.0f);
  RNA_def_property_ui_range(prop, -1.0f, 1.0f, 0.5f, 4);
  RNA_def_property_ui_text(prop, "径向 K3 (r^6)", "六次径向畸变系数 k3");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_p1", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_p1");
  RNA_def_property_range(prop, -0.5f, 0.5f);
  RNA_def_property_ui_range(prop, -0.5f, 0.5f, 0.2f, 4);
  RNA_def_property_ui_text(prop, "切向 P1 (Y)", "第一切向离心畸变系数 p1");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_p2", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_p2");
  RNA_def_property_range(prop, -0.5f, 0.5f);
  RNA_def_property_ui_range(prop, -0.5f, 0.5f, 0.2f, 4);
  RNA_def_property_ui_text(prop, "切向 P2 (X)", "第二切向离心畸变系数 p2");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_squeeze", PROP_FLOAT, PROP_NONE);
  RNA_def_property_float_sdna(prop, nullptr, "brown_conrady_squeeze");
  RNA_def_property_range(prop, 0.5f, 2.5f);
  RNA_def_property_ui_range(prop, 0.5f, 2.5f, 1.0f, 3);
  RNA_def_property_ui_text(prop, "变形挤压比", "水平变形宽银幕呼吸挤压比");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_brown_conrady_param_update");

  prop = RNA_def_property(srna, "brown_conrady_autofit", PROP_BOOLEAN, PROP_NONE);
  RNA_def_property_boolean_sdna(prop, nullptr, "brown_conrady_autofit", 1);
  RNA_def_property_ui_text(
      prop,
      "自动适配画面边界",
      "缩放畸变胶片坐标以适配画幅（关闭时 EEVEE 自动启用 3D 过扫描填充真实边缘几何）");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  /* Custom camera. */
  prop = RNA_def_property(srna, "custom_filepath", PROP_STRING, PROP_FILEPATH);
  RNA_def_property_ui_text(
      prop, "Custom File Path", "Path to the shader defining the custom camera");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_custom_update");

  prop = RNA_def_property(srna, "custom_shader", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(prop, "Text");
  RNA_def_property_flag(prop, PROP_EDITABLE | PROP_ID_REFCOUNT);
  RNA_def_property_ui_text(prop, "Custom Shader", "Shader defining the custom camera");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_custom_update");

  prop = RNA_def_property(srna, "custom_mode", PROP_ENUM, PROP_NONE);
  RNA_def_property_enum_funcs(prop, nullptr, "rna_Camera_custom_mode_set", nullptr);
  RNA_def_property_enum_items(prop, custom_mode_items);
  RNA_def_property_ui_text(prop, "Custom shader source", "");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "custom_bytecode", PROP_STRING, PROP_NONE);
  RNA_def_property_string_funcs(prop,
                                "rna_Camera_custom_bytecode_get",
                                "rna_Camera_custom_bytecode_length",
                                "rna_Camera_custom_bytecode_set");
  RNA_def_property_ui_text(prop, "Custom Bytecode", "Compiled bytecode of the custom shader");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  prop = RNA_def_property(srna, "custom_bytecode_hash", PROP_STRING, PROP_NONE);
  RNA_def_property_ui_text(
      prop,
      "Custom Bytecode Hash",
      "Hash of the compiled bytecode of the custom shader, for quick equality checking");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, "rna_Camera_update");

  /* pointers */
  prop = RNA_def_property(srna, "dof", PROP_POINTER, PROP_NONE);
  RNA_def_property_struct_type(prop, "CameraDOFSettings");
  RNA_def_property_ui_text(prop, "Depth Of Field", "");
  RNA_def_property_update(prop, NC_OBJECT | ND_DRAW, nullptr);

  prop = RNA_def_property(srna, "background_images", PROP_COLLECTION, PROP_NONE);
  RNA_def_property_collection_sdna(prop, nullptr, "bg_images", nullptr);
  RNA_def_property_struct_type(prop, "CameraBackgroundImage");
  RNA_def_property_ui_text(prop, "Background Images", "List of background images");
  RNA_def_property_override_flag(prop, PROPOVERRIDE_LIBRARY_INSERTION | PROPOVERRIDE_NO_PROP_NAME);
  RNA_def_property_override_funcs(
      prop, nullptr, nullptr, "rna_Camera_background_images_override_apply");
  RNA_def_property_update(prop, NC_CAMERA | ND_DRAW_RENDER_VIEWPORT, nullptr);

  RNA_define_lib_overridable(false);

  rna_def_animdata_common(srna);

  rna_def_camera_background_image(brna);
  rna_def_camera_background_images(brna, prop);

  /* Nested Data. */
  RNA_define_animate_sdna(true);

  /* *** Animated *** */
  rna_def_camera_stereo_data(brna);
  rna_def_camera_dof_settings_data(brna);

  /* Camera API */
  RNA_api_camera(srna);
}

}  // namespace blender

#endif
