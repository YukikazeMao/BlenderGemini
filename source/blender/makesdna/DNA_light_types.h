/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup DNA
 */

#pragma once

#include "BLI_enum_flags.hh"
#include "BLI_math_constants.hh"

#include "DNA_ID.h"
#include "DNA_defs.h"

namespace blender {

#ifndef MAX_MTEX
#  define MAX_MTEX 18
#endif

struct AnimData;
struct bNodeTree;
struct Image;
struct Collection;

/** #Light::flag */
enum eLight_Flag : short {
  LA_DS_EXPAND = 1 << 0,
  /**
   * NOTE: this must have the same value as #MA_DS_SHOW_TEXS,
   * otherwise anim-editors will not read correctly.
   */
  LA_DS_SHOW_TEXS = 1 << 2,
};
ENUM_OPERATORS(eLight_Flag)

/** #Light::type */
enum eLightType : short {
  LA_LOCAL = 0,
  LA_SUN = 1,
  LA_SPOT = 2,
  // LA_HEMI = 3, /* Deprecated. */
  LA_AREA = 4,
};

/** #Light::mode */
enum eLight_Mode : int {
  LA_SHADOW = 1 << 0,
  // LA_HALO = 1 << 1, /* Deprecated. */
  // LA_LAYER = 1 << 2, /* Deprecated. */
  // LA_QUAD = 1 << 3, /* Deprecated. */
  // LA_NEG = 1 << 4, /* Deprecated. */
  // LA_ONLYSHADOW = 1 << 5, /* Deprecated. */
  // LA_SPHERE = 1 << 6, /* Deprecated. */
  LA_SQUARE = 1 << 7,
  // LA_TEXTURE = 1 << 8, /* Deprecated. */
  // LA_OSATEX = 1 << 9, /* Deprecated. */
  // LA_DEEP_SHADOW = 1 << 10, /* Deprecated. */
  // LA_NO_DIFF = 1 << 11, /* Deprecated. */
  // LA_NO_SPEC = 1 << 12, /* Deprecated. */
  LA_SHAD_RAY = 1 << 13, /* Deprecated, cleaned. */
  /**
   * YAFRAY: light shadow-buffer flag, soft-light.
   * Since it is used with LOCAL light, can't use LA_SHAD.
   */
  // LA_YF_SOFT = 1 << 14, /* Deprecated. */
  // LA_LAYER_SHADOW = 1 << 15, /* Deprecated. */
  // LA_SHAD_TEX = 1 << 16, /* Deprecated. */
  LA_SHOW_CONE = 1 << 17,
  // LA_SHOW_SHADOW_BOX = 1 << 18,
  // LA_SHAD_CONTACT = 1 << 19, /* Deprecated. */
  LA_CUSTOM_ATTENUATION = 1 << 20,
  LA_USE_SOFT_FALLOFF = 1 << 21,
  /** Use absolute resolution clamping instead of relative. */
  LA_SHAD_RES_ABSOLUTE = 1 << 22,
  LA_SHADOW_JITTER = 1 << 23,
  LA_USE_TEMPERATURE = 1 << 24,
  LA_UNNORMALIZED = 1 << 25,
  LA_USE_CUSTOM_FALLOFF = 1 << 26,
  /** Opt out for this emitter in EEVEE HWRT. Does not alter EEVEE shadow projection. */
  LA_HWRT_USE_SHADOW_MAP = 1 << 27,
  /** Prefer this emitter when tracing a single directional source. */
  LA_HWRT_PRIMARY_SUN = 1 << 28,
};
ENUM_OPERATORS(eLight_Mode)

/** #Light::style_mode */
enum eLightStyleMode : short {
  LA_STYLE_NONE = 0,
  LA_STYLE_IMAGE = 1,
  LA_STYLE_LEAVES = 2,
  LA_STYLE_CLOUDS = 3,
  LA_STYLE_CAUSTICS = 4,
  LA_STYLE_IES = 5,
  LA_STYLE_DISCO = 6,
  LA_STYLE_BLINDS = 7,
  LA_STYLE_WINDOW = 8,
  LA_STYLE_STARBURST = 9,
  LA_STYLE_AURORA = 10,
  LA_STYLE_FIRE = 11,
  LA_STYLE_PRISM = 12,
  LA_STYLE_RAIN = 13,
};

/** #Light::style_flag */
enum eLightStyleFlag : short {
  LA_STYLE_INVERT = 1 << 0,
  LA_STYLE_WORLD_SPACE = 1 << 1,
};
ENUM_OPERATORS(eLightStyleFlag)

/** #Light::falloff_type */
enum eLightFalloffType : short {
  LA_FALLOFF_CONSTANT = 0,
  LA_FALLOFF_INVLINEAR = 1,
  LA_FALLOFF_INVSQUARE = 2,
  LA_FALLOFF_CURVE = 3,
  LA_FALLOFF_SLIDERS = 4,
  LA_FALLOFF_INVCOEFFICIENTS = 5,
};

/** #Light::area_shape */
enum eLightAreaShape : short {
  LA_AREA_SQUARE = 0,
  LA_AREA_RECT = 1,
  // LA_AREA_CUBE = 2, /* Deprecated. */
  // LA_AREA_BOX = 3,  /* Deprecated. */
  LA_AREA_DISK = 4,
  LA_AREA_ELLIPSE = 5,
};

struct Light {
#ifdef __cplusplus
  DNA_DEFINE_CXX_METHODS(Light)
  /** See #ID_Type comment for why this is here. */
  static constexpr ID_Type id_type = ID_LA;
#endif

  ID id;
  /** Animation data (must be immediately after id for utilities to use it). */
  struct AnimData *adt = nullptr;

  /* Type and flags. */
  eLightType type = LA_LOCAL;
  eLight_Flag flag = {};
  eLight_Mode mode = LA_SHADOW | LA_USE_SOFT_FALLOFF;

  /* Color, temperature and energy. */
  float r = 1.0f, g = 1.0f, b = 1.0f;
  float temperature = 6500.0f;
  float energy = 10.0f;
  float exposure = 0;

  /* Point light. */
  float radius = 0;

  /* Spot Light. */
  float spotsize = DEG2RADF(45.0f);
  float spotblend = 0.15f;

  /* Area light. */
  eLightAreaShape area_shape = LA_AREA_SQUARE;
  short _pad1 = {};
  float area_size = 0.25f;
  float area_sizey = 0.25f;
  float area_sizez = 0.25f;
  float area_spread = DEG2RADF(180.0f);

  /* Sun light. */
  float sun_angle = DEG2RADF(0.526f);

  /* Nodes. */
  short pr_texture = 0;
  DNA_DEPRECATED short use_nodes = 0;

  /* Eevee */
  float clipsta = 0.05f;
  float clipend_deprecated = 0;

  float cascade_max_dist = 200.0f;
  float cascade_exponent = 0.8f;
  float cascade_fade = 0.1f;
  int cascade_count = 4;

  float diff_fac = 1.0f;
  float spec_fac = 1.0f;
  float transmission_fac = 1.0f;
  float volume_fac = 1.0f;

  float att_dist = 40.0f;
  float shadow_filter_radius = 1.0f;
  float shadow_maximum_resolution = 0.001f;
  float shadow_jitter_overblur = 10.0f;

  /* Preview */
  struct PreviewImage *preview = nullptr;

  /* Nodes */
  struct bNodeTree *nodetree = nullptr;

  /* Deprecated. */
  DNA_DEPRECATED float energy_deprecated = 10.0f;
  float _pad2 = 0.0f;

  /* EEVEE distance falloff and stylized light projection. */
  /** Optional local-light shadow crop, fitted to evaluated collection bounds. */
  struct Collection *shadow_focus_collection = nullptr;
  int shadow_projection_flags = 0;
  float shadow_focus_margin = 0.15f;

  struct Image *style_image = nullptr;
  float falloff_strength = 1.0f;
  float falloff_ref_distance = 1.0f;
  float style_scale = 1.0f;
  float style_intensity = 1.0f;
  float style_softness = 0.35f;
  float style_coverage = 0.5f;
  float style_phase = 0.0f;
  float style_dispersion = 0.25f;
  short style_mode = LA_STYLE_NONE;
  short style_flag = 0;
  float indirect_fac = 1.0f;
  float volume_contrast = 0.0f;
  float _pad3 = 0.0f;
};

}  // namespace blender
