/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>

#include "DNA_image_types.h"
#include "DNA_material_types.h"
#include "DNA_node_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_text_types.h"

#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_text.h"

#include "BLI_listbase.hh"
#include "BLI_string.hh"
#include "BLI_utildefines.hh"

#include "DEG_depsgraph_query.hh"

#include "MEM_guardedalloc.h"

#include "RNA_access.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_shader_util.hh"
#include "node_util.hh"

namespace blender {

void node_shader_glsl_npr_sync_global(Main *bmain, Scene *scene);

Text *node_shader_glsl_npr_expose_glsl(Main *bmain,
                                       bNodeTree *ntree,
                                       bNode &node,
                                       bool reset_source);
bool node_shader_glsl_npr_preset_save(Main *bmain,
                                      bNodeTree &ntree,
                                      bNode &node,
                                      bool new_text,
                                      std::string &r_error);
bool node_shader_glsl_npr_preset_load(Main *bmain,
                                      bNodeTree &ntree,
                                      bNode &node,
                                      std::string &r_error);

namespace nodes::node_shader_glsl_npr_cc {

NODE_STORAGE_FUNCS(NodeShaderGLSLNPR)

enum SocketIndex {
  SOCK_BASE_COLOR = 0,
  SOCK_NORMAL = 1,
  SOCK_NORMAL_BLEND = 2,
  SOCK_UV = 3,
  SOCK_ALPHA = 4,

  SOCK_LIT_TINT = 5,
  SOCK_SHADOW_COLOR = 6,
  SOCK_SHADOW_STRENGTH = 7,
  SOCK_SHADOW_THRESHOLD = 8,
  SOCK_SHADOW_FEATHER = 9,
  SOCK_SHADOW_AO = 10,

  SOCK_MULTI_LIGHT_STRENGTH = 11,
  SOCK_FLATTEN_THRESHOLD = 12,
  SOCK_FLATTEN_MAX = 13,

  SOCK_SSS_COLOR = 14,
  SOCK_SSS_STRENGTH = 15,
  SOCK_SSS_WIDTH = 16,
  SOCK_BACKLIGHT_SSS = 17,
  SOCK_HEAD_FORWARD = 18,
  SOCK_HEAD_RIGHT = 19,
  SOCK_SDF_FEATHER = 20,

  SOCK_METALLIC = 21,
  SOCK_ROUGHNESS = 22,
  SOCK_SPECULAR_COLOR = 23,
  SOCK_SPECULAR_STRENGTH = 24,
  SOCK_ANISOTROPY = 25,
  SOCK_ENV_REFLECTION = 26,

  SOCK_PARALLAX_DEPTH = 27,
  SOCK_CORNEA_IOR = 28,
  SOCK_IRIS_RADIUS = 29,
  SOCK_CAUSTIC_STRENGTH = 30,

  SOCK_HAIR_SHIFT = 31,
  SOCK_WETNESS = 32,

  SOCK_AMBIENT_STRENGTH = 33,
  SOCK_RIM_COLOR = 34,
  SOCK_RIM_STRENGTH = 35,
  SOCK_RIM_WIDTH = 36,
  SOCK_WEIGHT = 37,
};

static void node_declare(NodeDeclarationBuilder &b)
{
  const bNodeTree *ntree = b.tree_or_null();
  const bool is_gpu_internal = ntree && (ntree->flag & NTREE_IS_GPU_SHADER_INTERNAL);

  b.use_custom_socket_order();

  b.add_output<decl::Shader>("Shader"_ustr);
  b.add_output<decl::Color>("Color"_ustr);
  b.add_output<decl::Float>("Shadow Mask"_ustr);
  b.add_output<decl::Color>("Specular"_ustr);
  b.add_output<decl::Vector>("Parallax UV"_ustr);

  /* Top-level base surface sockets (0..4). */
  b.add_input<decl::Color>("Base Color"_ustr).default_value({0.85f, 0.85f, 0.85f, 1.0f});
  b.add_input<decl::Vector>("Normal"_ustr).hide_value();
  b.add_input<decl::Float>("Normal Blend"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("在原始几何法线与输入法线贴图/平滑法线之间混合");
  b.add_input<decl::Vector>("UV"_ustr).hide_value();
  b.add_input<decl::Float>("Alpha"_ustr).default_value(1.0f).min(0.0f).max(1.0f).subtype(
      PROP_FACTOR);

  /* Panel 1: Sun Cel (5..10). */
  PanelDeclarationBuilder &sun_panel = b.add_panel("日光二分 (Sun Cel)"_ustr).default_closed(false);
  sun_panel.add_input<decl::Color>("Lit Tint"_ustr).default_value({1.0f, 1.0f, 1.0f, 1.0f});
  sun_panel.add_input<decl::Color>("Shadow Color"_ustr)
      .default_value({0.58f, 0.60f, 0.72f, 1.0f});
  sun_panel.add_input<decl::Float>("Shadow Strength"_ustr)
      .default_value(0.85f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  sun_panel.add_input<decl::Float>("Shadow Threshold"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  sun_panel.add_input<decl::Float>("Shadow Feather"_ustr)
      .default_value(0.04f)
      .min(0.0f)
      .max(0.5f)
      .subtype(PROP_FACTOR);
  sun_panel.add_input<decl::Float>("Shadow AO"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);

  /* Panel 2: Multi-Light (11..13). */
  PanelDeclarationBuilder &multi_panel = b.add_panel("多光源 (Multi-Light)"_ustr).default_closed(true);
  multi_panel.add_input<decl::Float>("Multi-Light Strength"_ustr)
      .default_value(0.75f)
      .min(0.0f)
      .max(4.0f);
  multi_panel.add_input<decl::Float>("Flatten Threshold"_ustr)
      .default_value(0.45f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  multi_panel.add_input<decl::Float>("Flatten Max"_ustr).default_value(1.0f).min(0.05f).max(4.0f);

  /* Panel 3: Skin & Face SDF (14..20). */
  PanelDeclarationBuilder &skin_panel =
      b.add_panel("皮肤与 SDF (Skin & SDF)"_ustr).default_closed(false);
  skin_panel.add_input<decl::Color>("SSS Color"_ustr).default_value({0.95f, 0.36f, 0.24f, 1.0f});
  skin_panel.add_input<decl::Float>("SSS Strength"_ustr)
      .default_value(0.60f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR);
  skin_panel.add_input<decl::Float>("SSS Width"_ustr)
      .default_value(0.18f)
      .min(0.01f)
      .max(0.6f)
      .subtype(PROP_FACTOR);
  skin_panel.add_input<decl::Float>("Backlight SSS"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR);
  skin_panel.add_input<decl::Vector>("Head Forward"_ustr).default_value({0.0f, -1.0f, 0.0f});
  skin_panel.add_input<decl::Vector>("Head Right"_ustr).default_value({1.0f, 0.0f, 0.0f});
  skin_panel.add_input<decl::Float>("SDF Feather"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .max(0.4f)
      .subtype(PROP_FACTOR);

  /* Panel 4: Specular & Metal (21..26). */
  PanelDeclarationBuilder &spec_panel =
      b.add_panel("高光与金属 (Specular & Metal)"_ustr).default_closed(false);
  spec_panel.add_input<decl::Float>("Metallic"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  spec_panel.add_input<decl::Float>("Roughness"_ustr)
      .default_value(0.32f)
      .min(0.02f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  spec_panel.add_input<decl::Color>("Specular Color"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f});
  spec_panel.add_input<decl::Float>("Specular Strength"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(4.0f);
  spec_panel.add_input<decl::Float>("Anisotropy"_ustr)
      .default_value(0.0f)
      .min(-0.95f)
      .max(0.95f)
      .subtype(PROP_FACTOR);
  spec_panel.add_input<decl::Float>("Env Reflection"_ustr)
      .default_value(0.50f)
      .min(0.0f)
      .max(3.0f);

  /* Panel 5: Eye Parallax (27..30). */
  PanelDeclarationBuilder &eye_panel =
      b.add_panel("眼球视差 (Eye Parallax)"_ustr).default_closed(false);
  eye_panel.add_input<decl::Float>("Parallax Depth"_ustr)
      .default_value(0.08f)
      .min(0.0f)
      .max(0.5f);
  eye_panel.add_input<decl::Float>("Cornea IOR"_ustr).default_value(1.38f).min(1.0f).max(2.5f);
  eye_panel.add_input<decl::Float>("Iris Radius"_ustr)
      .default_value(0.42f)
      .min(0.05f)
      .max(0.8f)
      .subtype(PROP_FACTOR);
  eye_panel.add_input<decl::Float>("Caustic Strength"_ustr)
      .default_value(0.70f)
      .min(0.0f)
      .max(3.0f);

  /* Panel 6: Hair & Wetness (31..32). */
  PanelDeclarationBuilder &wet_panel =
      b.add_panel("发丝与湿润 (Hair & Wetness)"_ustr).default_closed(false);
  wet_panel.add_input<decl::Float>("Hair Shift"_ustr).default_value(0.18f).min(-1.0f).max(1.0f);
  wet_panel.add_input<decl::Float>("Wetness"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);

  /* Panel 7: Ambient & Rim (33..36). */
  PanelDeclarationBuilder &amb_panel =
      b.add_panel("环境光与边缘光 (Ambient & Rim)"_ustr).default_closed(true);
  amb_panel.add_input<decl::Float>("Ambient Strength"_ustr)
      .default_value(0.45f)
      .min(0.0f)
      .max(2.0f);
  amb_panel.add_input<decl::Color>("Rim Color"_ustr).default_value({0.85f, 0.92f, 1.0f, 1.0f});
  amb_panel.add_input<decl::Float>("Rim Strength"_ustr).default_value(0.35f).min(0.0f).max(4.0f);
  amb_panel.add_input<decl::Float>("Rim Width"_ustr)
      .default_value(0.28f)
      .min(0.02f)
      .max(0.95f)
      .subtype(PROP_FACTOR);

  b.add_input<decl::Float>("Weight"_ustr).default_value(0.0f).available(is_gpu_internal);
}

static std::string default_glsl_npr_shader_source()
{
  std::string src = R"GLSL(// ============================================================================
// Blender EEVEE GLSL_NPR 可编辑着色器脚本 (Exposed in Scripting Workspace)
// 修改本脚本后点击 GLSL_NPR 节点上的 [刷新 GLSL] 按钮即可实时重编译并生效。
// ============================================================================

#define NPR_SPEC_MASK 3
#define NPR_FLAG_MULTI_LIGHT_FLATTEN (1 << 2)
#define NPR_FLAG_RECEIVE_SHADOWS (1 << 3)
#define NPR_FLAG_USE_FACE_SDF (1 << 4)
#define NPR_FLAG_WET_CLOTH_MODE (1 << 5)
#define NPR_FLAG_SDF_INVERT_X (1 << 6)

struct GLSLNPRPrep {
  float3 N;
  float3 T;
  float3 B;
  float2 base_uv;
  float2 lookup_uv;
  float2 parallax_uv;
  float3 V;
  float3 view_N;
  float3 key_L;
  float3 key_color;
  float key_shadow;
  float has_key;
  float3 multi_diff;
  float3 multi_spec;
  float3 ambient_gi;
  float3 env_refl;
  float raw_ndotl;
  float raw_sdf_angle;
  float iris_mask;
};

GLSLNPRPrep GLSLNPRPrep_ctor_()
{
  GLSLNPRPrep r;
  r.N = float3(0.0f);
  r.T = float3(0.0f);
  r.B = float3(0.0f);
  r.base_uv = float2(0.0f);
  r.lookup_uv = float2(0.0f);
  r.parallax_uv = float2(0.0f);
  r.V = float3(0.0f);
  r.view_N = float3(0.0f);
  r.key_L = float3(0.0f);
  r.key_color = float3(0.0f);
  r.key_shadow = 0.0f;
  r.has_key = 0.0f;
  r.multi_diff = float3(0.0f);
  r.multi_spec = float3(0.0f);
  r.ambient_gi = float3(0.0f);
  r.env_refl = float3(0.0f);
  r.raw_ndotl = 0.0f;
  r.raw_sdf_angle = 0.0f;
  r.iris_mask = 0.0f;
  return r;
}

// 切线空间正交基计算 (Tangent Frame Construction)
void glsl_npr_tangent_frame(float3 P, float3 N, float2 uv, _ref(float3, out_T), _ref(float3, out_B))
{
  float3 fallback_ref = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
  float3 fallback_T = safe_normalize(cross(fallback_ref, N));
  float3 fallback_B = safe_normalize(cross(N, fallback_T));

  float3 dp1 = gpu_dfdx(P);
  float3 dp2 = gpu_dfdy(P);
  float2 duv1 = gpu_dfdx(uv);
  float2 duv2 = gpu_dfdy(uv);

  float det = duv1.x * duv2.y - duv2.x * duv1.y;
  if (abs(det) > 1e-8f) {
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T_raw = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B_raw = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = max(dot(T_raw, T_raw), dot(B_raw, B_raw));
    if (invmax > 1e-10f) {
      float scale = inversesqrt(invmax);
      out_T = safe_normalize(T_raw * scale);
      out_B = safe_normalize(B_raw * scale);
      out_T = safe_normalize(out_T - N * dot(out_T, N));
      out_B = safe_normalize(cross(N, out_T)) * ((dot(cross(N, out_T), out_B) < 0.0f) ? -1.0f : 1.0f);
      return;
    }
  }
  out_T = fallback_T;
  out_B = fallback_B;
}

// 4 种 NPR 高光模式 (0: Stylized, 1: GGX Aniso, 2: Blinn Step, 3: Silk)
float glsl_npr_spec_eval(float3 N,
                         float3 V,
                         float3 L,
                         float3 T,
                         float3 B,
                         float roughness,
                         float anisotropy,
                         int spec_style)
{
  float3 H = safe_normalize(L + V);
  float NdotL = saturate(dot(N, L));
  float NdotV = max(saturate(dot(N, V)), 1e-4f);
  float NdotH = saturate(dot(N, H));
  if (NdotL <= 0.0f) {
    return 0.0f;
  }

  float r = clamp(roughness, 0.03f, 1.0f);
  float aniso = clamp(anisotropy, -0.95f, 0.95f);

  if (spec_style == 1) {
    float a2 = square(r);
    float aspect = sqrt(1.0f - abs(aniso) * 0.9f);
    float ax = max((aniso >= 0.0f) ? (a2 / aspect) : (a2 * aspect), 1e-4f);
    float ay = max((aniso >= 0.0f) ? (a2 * aspect) : (a2 / aspect), 1e-4f);
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float d = square(TdotH) / square(ax) + square(BdotH) / square(ay) + square(NdotH);
    float D = 1.0f / (3.14159274f * ax * ay * max(square(d), 1e-6f));
    float Gv = NdotL * (NdotV * (1.0f - a2) + a2);
    float Gl = NdotV * (NdotL * (1.0f - a2) + a2);
    float Vis = 0.5f / max(Gv + Gl, 1e-4f);
    return min(D * Vis * NdotL, 32.0f);
  }

  if (spec_style == 2) {
    float shininess = mix(180.0f, 12.0f, r);
    float spec = pow(max(NdotH, 1e-5f), shininess);
    return smoothstep(0.35f, 0.42f, spec) * NdotL;
  }

  if (spec_style == 3) {
    float fresnel = pow(max(1.0f - NdotV, 1e-5f), mix(3.0f, 1.2f, r));
    float HdotB = dot(H, B);
    float aniso_band = pow(max(1.0f - abs(HdotB) * abs(aniso), 1e-5f), 8.0f);
    return (0.45f * fresnel + 0.55f * pow(max(NdotH, 1e-5f), mix(40.0f, 6.0f, r)) * aniso_band) *
           NdotL;
  }

  float HdotT = dot(H, T);
  float HdotB = dot(H, B);
  float stretch_t = (aniso > 0.0f) ? (1.0f - aniso * 0.75f) : (1.0f + abs(aniso) * 1.5f);
  float stretch_b = (aniso > 0.0f) ? (1.0f + aniso * 1.5f) : (1.0f - abs(aniso) * 0.75f);
  float warped = saturate(NdotH - (square(HdotT) * stretch_t + square(HdotB) * stretch_b) * 0.18f);
  float thr = mix(0.985f, 0.65f, square(r));
  float fw = mix(0.015f, 0.16f, r);
  return smoothstep(thr - fw, thr + fw, warped) * smoothstep(0.0f, 0.15f, NdotL);
}

// Kajiya-Kay 双瓣头发天使环高光 (Hair Anisotropic Angel Ring)
float glsl_npr_kajiya_kay(
    float3 T, float3 B, float3 N, float3 V, float3 L, float shift, float roughness)
{
  float3 H = safe_normalize(L + V);
  float3 t1 = safe_normalize(B + N * shift);
  float3 t2 = safe_normalize(B + N * (shift - 0.18f));
  float tdoth1 = dot(t1, H);
  float tdoth2 = dot(t2, H);
  float sint1 = sqrt(max(1.0f - tdoth1 * tdoth1, 0.0f));
  float sint2 = sqrt(max(1.0f - tdoth2 * tdoth2, 0.0f));

  float exp1 = mix(140.0f, 18.0f, saturate(roughness));
  float exp2 = mix(48.0f, 8.0f, saturate(roughness));
  float s1 = pow(max(sint1, 1e-5f), exp1);
  float s2 = pow(max(sint2, 1e-5f), exp2) * 0.45f;

  float halo = smoothstep(0.32f, 0.48f, s1 + s2);
  float ndl = smoothstep(-0.25f, 0.35f, dot(N, L));
  return halo * ndl;
}

// 皮肤与表面微水滴湿润高光层 (Skin & Surface Wetness Clearcoat)
float3 glsl_npr_skin_wet_lobe(float3 P, float3 N, float3 V, float3 L, float3 lcol, float wetness)
{
  float w = saturate(wetness);
  if (w <= 1e-4f) {
    return float3(0.0f);
  }
  float rx = sin(P.x * 58.0f + sin(P.z * 43.0f)) * cos(P.y * 52.0f);
  float ry = cos(P.y * 61.0f + sin(P.x * 47.0f)) * sin(P.z * 55.0f);
  float rz = sin(P.z * 54.0f + cos(P.y * 49.0f));
  float3 N_wet = safe_normalize(N + float3(rx, ry, rz) * (0.045f * w));

  float3 H = safe_normalize(L + V);
  float NdotH = saturate(dot(N_wet, H));
  float NdotL = saturate(dot(N_wet, L));
  float NdotV = saturate(dot(N_wet, V));
  float clearcoat = pow(max(NdotH, 1e-5f), mix(90.0f, 220.0f, w)) * NdotL * (0.55f + 0.65f * w);
  float fresnel = pow(max(1.0f - NdotV, 1e-5f), 4.0f) * (0.18f * w);
  return lcol * (clearcoat + fresnel);
}

#if defined(CREATE_INFO_KernelGlobals)
// 场景光照、眼球折射视差 UV 与脸部 SDF 镜像坐标准备
GLSLNPRPrep glsl_npr_prepare(KernelGlobals kg,
                             ShadingData sd,
                             float3 N_in,
                             float normal_blend,
                             float3 uv_in,
                             float shadow_threshold,
                             float shadow_feather,
                             float multi_flatten_thr,
                             float multi_flatten_max,
                             float roughness,
                             float anisotropy,
                             float parallax_depth,
                             float cornea_ior,
                             float iris_radius,
                             float3 head_forward,
                             float3 head_right,
                             int preset,
                             int flags)
{
  GLSLNPRPrep p;
  p.N = safe_normalize(mix(sd.N, safe_normalize(N_in), saturate(normal_blend)));
  p.base_uv = uv_in.xy;
  glsl_npr_tangent_frame(sd.P, p.N, p.base_uv, p.T, p.B);

  int spec_style = flags & NPR_SPEC_MASK;
  bool receive_shadows = (flags & NPR_FLAG_RECEIVE_SHADOWS) != 0;
  bool multi_flatten = (flags & NPR_FLAG_MULTI_LIGHT_FLATTEN) != 0;
  bool sdf_invert_x = (flags & NPR_FLAG_SDF_INVERT_X) != 0;

  eevee_glsl_npr_scene_eval(KernelGlobals_ctor_(),
                            sd,
                            p.N,
                            p.T,
                            p.B,
                            roughness,
                            anisotropy,
                            shadow_threshold,
                            shadow_feather,
                            multi_flatten_thr,
                            multi_flatten_max,
                            spec_style,
                            receive_shadows,
                            multi_flatten,
                            p.V,
                            p.view_N,
                            p.key_L,
                            p.key_color,
                            p.key_shadow,
                            p.has_key,
                            p.multi_diff,
                            p.multi_spec,
                            p.ambient_gi,
                            p.env_refl);

  p.raw_ndotl = dot(p.N, p.key_L) * 0.5f + 0.5f;

  float3 V_ts = float3(dot(p.V, p.T), dot(p.V, p.B), max(abs(dot(p.V, p.N)), 0.25f));
  float2 center_delta = p.base_uv - float2(0.5f);
  float r_uv = length(center_delta);
  p.iris_mask = 1.0f - smoothstep(max(iris_radius * 0.72f, 0.0f), max(iris_radius, 0.01f), r_uv);
  float2 parallax_off = (V_ts.xy / V_ts.z) * (parallax_depth / max(cornea_ior, 1.0f)) * p.iris_mask;
  p.parallax_uv = p.base_uv - parallax_off;

  float3 fwd = safe_normalize(head_forward);
  float3 right = safe_normalize(head_right - fwd * dot(head_right, fwd));
  float lr = dot(p.key_L, right);
  float fb = dot(p.key_L, fwd);
  float2 l_proj = float2(lr, fb);
  float l_len = length(l_proj);
  float2 l_dir = (l_len > 1e-4f) ? (l_proj / l_len) : float2(0.0f, 1.0f);
  p.raw_sdf_angle = l_dir.y * 0.5f + 0.5f;

  float safe_f = max(shadow_feather, 1e-4f);
  float key_cel = smoothstep(shadow_threshold - safe_f, shadow_threshold + safe_f, p.raw_ndotl) *
                  p.key_shadow;

  p.lookup_uv = p.base_uv;
  if (preset == 0) {
    p.lookup_uv = float2(clamp(key_cel, 0.015f, 0.985f), 0.5f);
  }
  else if (preset == 1) {
    bool flip_x = (lr < 0.0f) != sdf_invert_x;
    p.lookup_uv = float2(flip_x ? (1.0f - p.base_uv.x) : p.base_uv.x, p.base_uv.y);
  }
  else if (preset == 2) {
    p.lookup_uv = clamp(p.view_N.xy * 0.48f + 0.5f, float2(0.01f), float2(0.99f));
  }
  else if (preset == 3) {
    p.lookup_uv = p.parallax_uv;
  }
  else {
    p.lookup_uv = p.base_uv;
  }

  return p;
}
)GLSL";
  src += R"GLSL(
// 5 大 NPR 预设主评估与 Closure 合成 (0: Universal Cel, 1: Skin/SDF, 2: Endfield Metal, 3: Eye Parallax, 4: Hair/Wet Cloth)
void glsl_npr_finish(KernelGlobals kg,
                     _ref(ShadingData, sd),
                     GLSLNPRPrep p,
                     float4 base_color,
                     float alpha,
                     float4 lit_tint,
                     float4 shadow_color,
                     float shadow_strength,
                     float shadow_threshold,
                     float shadow_feather,
                     float shadow_ao,
                     float multi_light_strength,
                     float4 sss_color,
                     float sss_strength,
                     float sss_width,
                     float backlight_sss,
                     float sdf_feather,
                     float metallic,
                     float roughness,
                     float4 specular_color,
                     float specular_strength,
                     float anisotropy,
                     float env_reflection,
                     float caustic_strength,
                     float hair_shift,
                     float wetness,
                     float ambient_strength,
                     float4 rim_color,
                     float rim_strength,
                     float rim_width,
                     float closure_weight,
                     int preset,
                     int flags,
                     bool has_tex,
                     float4 tex_sample,
                     _ref(Closure, out_shader),
                     _ref(float4, out_color),
                     _ref(float, out_shadow_mask),
                     _ref(float4, out_specular),
                     _ref(float3, out_parallax_uv))
{
  int spec_style = flags & NPR_SPEC_MASK;
  bool use_face_sdf = (flags & NPR_FLAG_USE_FACE_SDF) != 0;
  bool wet_cloth_mode = (flags & NPR_FLAG_WET_CLOTH_MODE) != 0;

  float3 base_rgb = max(base_color.rgb, float3(0.0f));
  float3 key_col = (p.has_key > 0.5f) ? p.key_color : float3(1.0f);
  float3 multi_d = p.multi_diff * max(multi_light_strength, 0.0f);
  float3 multi_s = p.multi_spec * max(multi_light_strength, 0.0f);
  float ao = saturate(shadow_ao);

  float safe_f = max(shadow_feather, 1e-4f);
  float cel_mask = smoothstep(shadow_threshold - safe_f, shadow_threshold + safe_f, p.raw_ndotl) *
                   p.key_shadow * ao;
  float3 cel_ramp_tint = float3(1.0f);
  float3 spec_accum = float3(0.0f);
  float3 sss_accum = float3(0.0f);
  float3 env_accum = float3(0.0f);

  float NdotV = saturate(dot(p.N, p.V));
  float fresnel_rim = smoothstep(1.0f - clamp(rim_width, 0.02f, 0.98f),
                                 1.0f,
                                 1.0f - NdotV) *
                      max(rim_strength, 0.0f);
  float3 rim_term = rim_color.rgb * fresnel_rim * mix(float3(0.35f), key_col, cel_mask);

  if (preset == 0) {
    if (has_tex) {
      cel_ramp_tint = tex_sample.rgb;
      float ramp_luma = dot(cel_ramp_tint, float3(0.2126f, 0.7152f, 0.0722f));
      cel_mask = saturate(ramp_luma) * p.key_shadow * ao;
    }
    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    spec_accum = key_col * specular_color.rgb * sp * specular_strength + multi_s * specular_color.rgb;
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 1) {
    float diff_to_boundary = p.raw_ndotl - shadow_threshold;
    if (use_face_sdf && has_tex) {
      float sdf_val = tex_sample.r;
      float safe_sdf_f = max(sdf_feather, 1e-4f);
      cel_mask = smoothstep(sdf_val - safe_sdf_f, sdf_val + safe_sdf_f, p.raw_sdf_angle) *
                 p.key_shadow * ao;
      diff_to_boundary = p.raw_sdf_angle - sdf_val;
    }
    float sss_band = exp(-square(diff_to_boundary / max(sss_width, 0.02f))) * max(sss_strength, 0.0f) *
                     ao;
    float back_sss = pow(max(saturate(dot(-p.V, p.key_L)), 1e-5f), 3.0f) * max(backlight_sss, 0.0f);
    sss_accum = sss_color.rgb * (sss_band + back_sss) * key_col * (base_rgb * 0.65f + 0.35f);

    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    spec_accum = key_col * specular_color.rgb * sp * specular_strength + multi_s * specular_color.rgb;
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 2) {
    float met = saturate(metallic);
    float3 metal_tint = mix(specular_color.rgb, base_rgb, met);
    float diffuse_scale = mix(1.0f, 0.14f, met);
    base_rgb *= diffuse_scale;

    float sp = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, roughness, anisotropy, spec_style) *
               p.key_shadow * ao;
    float3 F0 = mix(float3(0.04f), max(base_color.rgb, float3(0.04f)), met);
    float3 F = F0 + (float3(1.0f) - F0) * pow(max(1.0f - NdotV, 1e-5f), 4.0f);
    spec_accum = (key_col * sp * metal_tint * max(specular_strength, 0.0f)) +
                 multi_s * metal_tint;

    float3 probe_refl = p.env_refl;
    if (has_tex) {
      probe_refl = mix(probe_refl, tex_sample.rgb * max(key_col, float3(0.35f)), 0.65f);
    }
    env_accum = probe_refl * F * metal_tint * max(env_reflection, 0.0f) * mix(0.25f, 1.0f, cel_mask * 0.65f + 0.35f);
    if (wetness > 0.001f) {
      spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) * p.key_shadow;
    }
  }
  else if (preset == 3) {
    if (has_tex) {
      base_rgb *= tex_sample.rgb;
    }
    float lid_ao = smoothstep(0.95f, 0.55f, p.parallax_uv.y);
    cel_mask = saturate(mix(0.65f, 1.0f, cel_mask) * mix(0.75f, 1.0f, lid_ao));

    float lower_crescent = saturate((0.52f - p.parallax_uv.y) * 3.5f) * p.iris_mask;
    float caustic = pow(lower_crescent, 1.8f) * max(caustic_strength, 0.0f);
    sss_accum = base_rgb * key_col * caustic;

    float tear_spec = glsl_npr_spec_eval(
                          p.N, p.V, p.key_L, p.T, p.B, mix(0.08f, roughness, 0.35f), 0.0f, 2) *
                      p.key_shadow;
    float wet_spec = glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, max(wetness, 0.65f)).r;
    spec_accum = (key_col * (tear_spec * 1.4f + wet_spec) * specular_color.rgb *
                  max(specular_strength, 0.0f)) +
                 multi_s * specular_color.rgb;
    env_accum = p.env_refl * pow(max(1.0f - NdotV, 1e-5f), 3.0f) * max(env_reflection, 0.0f) * 0.35f;
  }
  else {
    if (wet_cloth_mode) {
      float wet = saturate(wetness);
      float3 darkened = base_rgb * mix(1.0f, 0.44f, wet);
      float luma = dot(darkened, float3(0.2126f, 0.7152f, 0.0722f));
      base_rgb = max(mix(float3(luma), darkened, 1.0f + 0.35f * wet), float3(0.0f));
      cel_mask = mix(cel_mask, smoothstep(0.15f, 0.85f, p.raw_ndotl) * p.key_shadow * ao, wet * 0.4f);

      float cloth_glaze = glsl_npr_spec_eval(p.N, p.V, p.key_L, p.T, p.B, mix(0.6f, 0.14f, wet),
                                             anisotropy, 3) *
                          p.key_shadow * wet;
      float drop_glaze = glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wet * 0.8f).r;
      spec_accum = key_col * specular_color.rgb * (cloth_glaze + drop_glaze) *
                   max(specular_strength, 0.0f) +
                   multi_s * specular_color.rgb;
    }
    else {
      float shift_val = hair_shift + (has_tex ? (tex_sample.r - 0.5f) * 0.45f : 0.0f);
      float kk = glsl_npr_kajiya_kay(p.T, p.B, p.N, p.V, p.key_L, shift_val, roughness) *
                 p.key_shadow * ao;
      spec_accum = key_col * specular_color.rgb * kk * max(specular_strength, 0.0f) +
                   multi_s * specular_color.rgb;
      if (wetness > 0.001f) {
        spec_accum += glsl_npr_skin_wet_lobe(sd.P, p.N, p.V, p.key_L, key_col, wetness) *
                      p.key_shadow;
      }
    }
  }

  float sh_str = saturate(shadow_strength);
  float3 dark_tint = mix(float3(1.0f), shadow_color.rgb, sh_str);
  float3 lit_color = base_rgb * lit_tint.rgb * key_col;
  if (preset == 0 && has_tex) {
    lit_color *= cel_ramp_tint;
  }
  float3 shd_color = base_rgb * dark_tint * key_col;
  float3 diffuse_key = mix(shd_color, lit_color, cel_mask);
  float3 diffuse_multi = base_rgb * multi_d;
  float3 ambient_term = base_rgb * p.ambient_gi * max(ambient_strength, 0.0f);

  float3 final_rgb = max(
      diffuse_key + diffuse_multi + ambient_term + sss_accum + spec_accum + env_accum + rim_term,
      float3(0.0f));

  float a = saturate(alpha);
  float cw = max(closure_weight, 0.0f);
  out_color = float4(final_rgb, a);
  out_shadow_mask = cel_mask;
  out_specular = float4(max(spec_accum, float3(0.0f)), 1.0f);
  out_parallax_uv = float3(p.parallax_uv, 0.0f);

  out_shader = CLOSURE_DEFAULT;
  if (cw > 1e-5f) {
    ClosureEmission em;
    em.emission = final_rgb * (a * cw);
    out_shader = closure_eval(KernelGlobals_ctor_(), sd, em);
    if (a < 0.999f) {
      ClosureTransparency tr;
      tr.transmittance = float3(1.0f - a) * cw;
      tr.holdout = 0.0f;
      closure_eval(KernelGlobals_ctor_(), sd, tr);
    }
  }
}

void node_glsl_npr(float4 base_color,
                   float3 N_in,
                   float normal_blend,
                   float3 uv_in,
                   float alpha,
                   float4 lit_tint,
                   float4 shadow_color,
                   float shadow_strength,
                   float shadow_threshold,
                   float shadow_feather,
                   float shadow_ao,
                   float multi_light_strength,
                   float multi_flatten_thr,
                   float multi_flatten_max,
                   float4 sss_color,
                   float sss_strength,
                   float sss_width,
                   float backlight_sss,
                   float3 head_forward,
                   float3 head_right,
                   float sdf_feather,
                   float metallic,
                   float roughness,
                   float4 specular_color,
                   float specular_strength,
                   float anisotropy,
                   float env_reflection,
                   float parallax_depth,
                   float cornea_ior,
                   float iris_radius,
                   float caustic_strength,
                   float hair_shift,
                   float wetness,
                   float ambient_strength,
                   float4 rim_color,
                   float rim_strength,
                   float rim_width,
                   float closure_weight,
                   float f_preset,
                   float f_flags,
                   KernelGlobals kg,
                   _ref(ShadingData, sd),
                   _ref(Closure, out_shader),
                   _ref(float4, out_color),
                   _ref(float, out_shadow_mask),
                   _ref(float4, out_specular),
                   _ref(float3, out_parallax_uv))
{
  int preset = int(round(f_preset));
  int flags = int(round(f_flags));
)GLSL";
  src += R"GLSL(
  GLSLNPRPrep p = glsl_npr_prepare(KernelGlobals_ctor_(),
                                   sd,
                                   N_in,
                                   normal_blend,
                                   uv_in,
                                   shadow_threshold,
                                   shadow_feather,
                                   multi_flatten_thr,
                                   multi_flatten_max,
                                   roughness,
                                   anisotropy,
                                   parallax_depth,
                                   cornea_ior,
                                   iris_radius,
                                   head_forward,
                                   head_right,
                                   preset,
                                   flags);

  glsl_npr_finish(KernelGlobals_ctor_(),
                  sd,
                  p,
                  base_color,
                  alpha,
                  lit_tint,
                  shadow_color,
                  shadow_strength,
                  shadow_threshold,
                  shadow_feather,
                  shadow_ao,
                  multi_light_strength,
                  sss_color,
                  sss_strength,
                  sss_width,
                  backlight_sss,
                  sdf_feather,
                  metallic,
                  roughness,
                  specular_color,
                  specular_strength,
                  anisotropy,
                  env_reflection,
                  caustic_strength,
                  hair_shift,
                  wetness,
                  ambient_strength,
                  rim_color,
                  rim_strength,
                  rim_width,
                  closure_weight,
                  preset,
                  flags,
                  false,
                  float4(0.0f),
                  out_shader,
                  out_color,
                  out_shadow_mask,
                  out_specular,
                  out_parallax_uv);
}

void node_glsl_npr_image(float4 base_color,
                         float3 N_in,
                         float normal_blend,
                         float3 uv_in,
                         float alpha,
                         float4 lit_tint,
                         float4 shadow_color,
                         float shadow_strength,
                         float shadow_threshold,
                         float shadow_feather,
                         float shadow_ao,
                         float multi_light_strength,
                         float multi_flatten_thr,
                         float multi_flatten_max,
                         float4 sss_color,
                         float sss_strength,
                         float sss_width,
                         float backlight_sss,
                         float3 head_forward,
                         float3 head_right,
                         float sdf_feather,
                         float metallic,
                         float roughness,
                         float4 specular_color,
                         float specular_strength,
                         float anisotropy,
                         float env_reflection,
                         float parallax_depth,
                         float cornea_ior,
                         float iris_radius,
                         float caustic_strength,
                         float hair_shift,
                         float wetness,
                         float ambient_strength,
                         float4 rim_color,
                         float rim_strength,
                         float rim_width,
                         float closure_weight,
                         float f_preset,
                         float f_flags,
                         sampler2D preset_tex,
                         KernelGlobals kg,
                         _ref(ShadingData, sd),
                         _ref(Closure, out_shader),
                         _ref(float4, out_color),
                         _ref(float, out_shadow_mask),
                         _ref(float4, out_specular),
                         _ref(float3, out_parallax_uv))
{
  int preset = int(round(f_preset));
  int flags = int(round(f_flags));
)GLSL";
  src += R"GLSL(
  GLSLNPRPrep p = glsl_npr_prepare(KernelGlobals_ctor_(),
                                   sd,
                                   N_in,
                                   normal_blend,
                                   uv_in,
                                   shadow_threshold,
                                   shadow_feather,
                                   multi_flatten_thr,
                                   multi_flatten_max,
                                   roughness,
                                   anisotropy,
                                   parallax_depth,
                                   cornea_ior,
                                   iris_radius,
                                   head_forward,
                                   head_right,
                                   preset,
                                   flags);

  float4 tex_sample = texture(preset_tex, p.lookup_uv);

  glsl_npr_finish(KernelGlobals_ctor_(),
                  sd,
                  p,
                  base_color,
                  alpha,
                  lit_tint,
                  shadow_color,
                  shadow_strength,
                  shadow_threshold,
                  shadow_feather,
                  shadow_ao,
                  multi_light_strength,
                  sss_color,
                  sss_strength,
                  sss_width,
                  backlight_sss,
                  sdf_feather,
                  metallic,
                  roughness,
                  specular_color,
                  specular_strength,
                  anisotropy,
                  env_reflection,
                  caustic_strength,
                  hair_shift,
                  wetness,
                  ambient_strength,
                  rim_color,
                  rim_strength,
                  rim_width,
                  closure_weight,
                  preset,
                  flags,
                  true,
                  tex_sample,
                  out_shader,
                  out_color,
                  out_shadow_mask,
                  out_specular,
                  out_parallax_uv);
}
#endif
)GLSL";
  return src;
}

static std::string strip_custom_glsl_source_for_gpu(StringRef source)
{
  std::string no_comments;
  no_comments.reserve(source.size());

  for (int64_t i = 0; i < source.size();) {
    if ((i + 1) < source.size() && source[i] == '/' && source[i + 1] == '/') {
      i += 2;
      while (i < source.size() && source[i] != '\n') {
        i++;
      }
      continue;
    }
    if ((i + 1) < source.size() && source[i] == '/' && source[i + 1] == '*') {
      i += 2;
      while ((i + 1) < source.size() && !(source[i] == '*' && source[i + 1] == '/')) {
        i++;
      }
      i = std::min<int64_t>(i + 2, source.size());
      continue;
    }
    no_comments.push_back(source[i]);
    i++;
  }

  std::stringstream in_ss(no_comments);
  std::stringstream out_ss;
  std::string line;
  while (std::getline(in_ss, line)) {
    size_t first = 0;
    while (first < line.size() && std::isspace(uchar(line[first]))) {
      first++;
    }
    const std::string trimmed = line.substr(first);
    if (StringRef(trimmed).startswith("#pragma once") ||
        StringRef(trimmed).startswith("#include"))
    {
      continue;
    }
    out_ss << line << "\n";
  }
  return out_ss.str();
}

static void focus_text_in_scripting_workspaces(Main *bmain, Text *text, bool force_override)
{
  if (bmain == nullptr || text == nullptr) {
    return;
  }
  for (bScreen &screen : bmain->screens) {
    for (ScrArea &area : screen.areabase) {
      for (SpaceLink &sl : area.spacedata) {
        if (sl.spacetype == SPACE_TEXT) {
          SpaceText *st = reinterpret_cast<SpaceText *>(&sl);
          if (force_override || st->text == nullptr) {
            st->text = text;
            st->top = 0;
            st->showsyntax = 1;
            st->showlinenrs = 1;
          }
        }
      }
    }
  }
}

static const char *preset_enum_to_string(int preset)
{
  switch (preset) {
    case SHD_GLSL_NPR_UNIVERSAL_CEL:
      return "UNIVERSAL_CEL";
    case SHD_GLSL_NPR_SKIN_FACE_SDF:
      return "SKIN_FACE_SDF";
    case SHD_GLSL_NPR_METAL_ENDFIELD:
      return "METAL_ENDFIELD";
    case SHD_GLSL_NPR_EYE_PARALLAX:
      return "EYE_PARALLAX";
    case SHD_GLSL_NPR_HAIR_WET_CLOTH:
      return "HAIR_WET_CLOTH";
    default:
      return "UNIVERSAL_CEL";
  }
}

static int preset_string_to_enum(const std::string &val)
{
  if (val == "SKIN_FACE_SDF" || val == "1") {
    return SHD_GLSL_NPR_SKIN_FACE_SDF;
  }
  if (val == "METAL_ENDFIELD" || val == "2") {
    return SHD_GLSL_NPR_METAL_ENDFIELD;
  }
  if (val == "EYE_PARALLAX" || val == "3") {
    return SHD_GLSL_NPR_EYE_PARALLAX;
  }
  if (val == "HAIR_WET_CLOTH" || val == "4") {
    return SHD_GLSL_NPR_HAIR_WET_CLOTH;
  }
  return SHD_GLSL_NPR_UNIVERSAL_CEL;
}

static const char *spec_style_to_string(int style)
{
  switch (style & SHD_GLSL_NPR_SPEC_MASK) {
    case SHD_GLSL_NPR_SPEC_GGX:
      return "GGX";
    case SHD_GLSL_NPR_SPEC_BLINN_STEP:
      return "BLINN_STEP";
    case SHD_GLSL_NPR_SPEC_SILK:
      return "SILK";
    default:
      return "STYLIZED";
  }
}

static int spec_style_from_string(const std::string &val)
{
  if (val == "GGX" || val == "1") {
    return SHD_GLSL_NPR_SPEC_GGX;
  }
  if (val == "BLINN_STEP" || val == "2") {
    return SHD_GLSL_NPR_SPEC_BLINN_STEP;
  }
  if (val == "SILK" || val == "3") {
    return SHD_GLSL_NPR_SPEC_SILK;
  }
  return SHD_GLSL_NPR_SPEC_STYLIZED;
}

static std::string trim_whitespace(const std::string &s)
{
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(uchar(s[b]))) {
    b++;
  }
  while (e > b && std::isspace(uchar(s[e - 1]))) {
    e--;
  }
  return s.substr(b, e - b);
}

static thread_local bool g_npr_global_syncing = false;

static bool npr_global_apply_to_node(bNode &node, const Scene &scene)
{
  bool modified = false;
  auto set_col = [&](const int sock_idx, const float src[4]) {
    if (sock_idx < node.input_sockets().size()) {
      bNodeSocket &sock = node.input_socket(sock_idx);
      float *dst = sock.default_value_typed<bNodeSocketValueRGBA>()->value;
      for (int i = 0; i < 4; i++) {
        if (std::abs(dst[i] - src[i]) > 1e-5f) {
          dst[i] = src[i];
          modified = true;
        }
      }
    }
  };
  auto set_flt = [&](const int sock_idx, const float src) {
    if (sock_idx < node.input_sockets().size()) {
      bNodeSocket &sock = node.input_socket(sock_idx);
      float &dst = sock.default_value_typed<bNodeSocketValueFloat>()->value;
      if (std::abs(dst - src) > 1e-5f) {
        dst = src;
        modified = true;
      }
    }
  };

  set_col(SOCK_LIT_TINT, scene.npr_global_lit_tint);
  set_col(SOCK_SHADOW_COLOR, scene.npr_global_shadow_color);
  set_flt(SOCK_SHADOW_STRENGTH, scene.npr_global_shadow_strength);
  set_flt(SOCK_SHADOW_THRESHOLD, scene.npr_global_shadow_threshold);
  set_flt(SOCK_SHADOW_FEATHER, scene.npr_global_shadow_feather);
  return modified;
}

static bool npr_global_pull_from_node(const bNode &node, Scene &scene)
{
  bool changed = false;
  auto pull_col = [&](const int sock_idx, float dst[4]) {
    if (sock_idx < node.input_sockets().size()) {
      const bNodeSocket &sock = node.input_socket(sock_idx);
      const float *src = sock.default_value_typed<bNodeSocketValueRGBA>()->value;
      for (int i = 0; i < 4; i++) {
        if (std::abs(dst[i] - src[i]) > 1e-5f) {
          dst[i] = src[i];
          changed = true;
        }
      }
    }
  };
  auto pull_flt = [&](const int sock_idx, float &dst) {
    if (sock_idx < node.input_sockets().size()) {
      const bNodeSocket &sock = node.input_socket(sock_idx);
      const float src = sock.default_value_typed<bNodeSocketValueFloat>()->value;
      if (std::abs(dst - src) > 1e-5f) {
        dst = src;
        changed = true;
      }
    }
  };

  pull_col(SOCK_LIT_TINT, scene.npr_global_lit_tint);
  pull_col(SOCK_SHADOW_COLOR, scene.npr_global_shadow_color);
  pull_flt(SOCK_SHADOW_STRENGTH, scene.npr_global_shadow_strength);
  pull_flt(SOCK_SHADOW_THRESHOLD, scene.npr_global_shadow_threshold);
  pull_flt(SOCK_SHADOW_FEATHER, scene.npr_global_shadow_feather);
  return changed;
}

static void node_update(bNodeTree *ntree, bNode *node);

static void node_init(bNodeTree *ntree, bNode *node)
{
  NodeShaderGLSLNPR *storage = MEM_new<NodeShaderGLSLNPR>(__func__);
  STRNCPY(storage->preset_name, "NPR_Preset");
  node->storage = storage;
  node->custom1 = SHD_GLSL_NPR_UNIVERSAL_CEL;
  node->custom2 = SHD_GLSL_NPR_SPEC_STYLIZED | SHD_GLSL_NPR_FLAG_RECEIVE_SHADOWS |
                  SHD_GLSL_NPR_FLAG_USE_CUSTOM_GLSL;

  if (G_MAIN != nullptr && ntree != nullptr &&
      (ntree->flag & NTREE_IS_GPU_SHADER_INTERNAL) == 0 &&
      (ntree->id.tag & ID_TAG_NO_MAIN) == 0)
  {
    for (Scene &sc : G_MAIN->scenes) {
      if (sc.npr_global_use) {
        node->custom2 |= (1 << 8); /* Pending global NPR init once sockets are built. */
        break;
      }
    }
    node_shader_glsl_npr_expose_glsl(G_MAIN, ntree, *node, false);
  }
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!g_npr_global_syncing && G_MAIN != nullptr && ntree != nullptr && node != nullptr &&
      (ntree->flag & NTREE_IS_GPU_SHADER_INTERNAL) == 0 &&
      (ntree->id.tag & ID_TAG_NO_MAIN) == 0)
  {
    for (Scene &sc : G_MAIN->scenes) {
      if (sc.npr_global_use) {
        if ((node->custom2 & (1 << 8)) != 0) {
          if (node->input_sockets().size() > SOCK_SHADOW_FEATHER) {
            node->custom2 &= ~(1 << 8);
            npr_global_apply_to_node(*node, sc);
          }
        }
        else if (npr_global_pull_from_node(*node, sc)) {
          node_shader_glsl_npr_sync_global(G_MAIN, &sc);
        }
        break;
      }
    }
  }
  const int preset = node->custom1;
  const bool is_cel = (preset == SHD_GLSL_NPR_UNIVERSAL_CEL);
  const bool is_skin = (preset == SHD_GLSL_NPR_SKIN_FACE_SDF);
  const bool is_metal = (preset == SHD_GLSL_NPR_METAL_ENDFIELD);
  const bool is_eye = (preset == SHD_GLSL_NPR_EYE_PARALLAX);
  const bool is_hair_wet = (preset == SHD_GLSL_NPR_HAIR_WET_CLOTH);
  const bool wet_cloth = (node->custom2 & SHD_GLSL_NPR_FLAG_WET_CLOTH_MODE) != 0;

  auto set_avail = [&](int idx, bool available) {
    bke::node_set_socket_availability(*ntree, node->input_socket(idx), available);
  };

  set_avail(SOCK_SSS_COLOR, is_skin);
  set_avail(SOCK_SSS_STRENGTH, is_skin);
  set_avail(SOCK_SSS_WIDTH, is_skin);
  set_avail(SOCK_BACKLIGHT_SSS, is_skin);
  set_avail(SOCK_HEAD_FORWARD, is_skin);
  set_avail(SOCK_HEAD_RIGHT, is_skin);
  set_avail(SOCK_SDF_FEATHER, is_skin);

  set_avail(SOCK_METALLIC, is_metal);
  set_avail(SOCK_ROUGHNESS, is_cel || is_skin || is_metal || is_eye || is_hair_wet);
  set_avail(SOCK_ANISOTROPY, is_cel || is_metal || (is_hair_wet && wet_cloth));
  set_avail(SOCK_ENV_REFLECTION, is_metal || is_eye);

  set_avail(SOCK_PARALLAX_DEPTH, is_eye);
  set_avail(SOCK_CORNEA_IOR, is_eye);
  set_avail(SOCK_IRIS_RADIUS, is_eye);
  set_avail(SOCK_CAUSTIC_STRENGTH, is_eye);

  set_avail(SOCK_HAIR_SHIFT, is_hair_wet && !wet_cloth);
  set_avail(SOCK_WETNESS, is_cel || is_skin || is_metal || is_eye || is_hair_wet);
}

static void node_draw_buttons(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  const int preset = RNA_enum_get(ptr, "preset");

  layout.prop(ptr, "preset", ui::ITEM_R_SPLIT_EMPTY_NAME, "内置预设", ICON_NONE);

  /* Global Top-Level NPR Lit & Shadow Parameters UI Box. */
  if (C != nullptr) {
    if (Scene *scene = CTX_data_scene(C)) {
      PointerRNA scene_ptr = RNA_id_pointer_create(&scene->id);
      ui::Layout &global_box = layout.box();
      global_box.prop(
          &scene_ptr, "npr_global_use", ui::ITEM_R_SPLIT_EMPTY_NAME, "启用全局日光/阴影顶级参数", ICON_WORLD);
      if (scene->npr_global_use) {
        global_box.prop(
            &scene_ptr, "npr_global_lit_tint", ui::ITEM_R_SPLIT_EMPTY_NAME, "全局日光颜色", ICON_NONE);
        global_box.prop(
            &scene_ptr, "npr_global_shadow_color", ui::ITEM_R_SPLIT_EMPTY_NAME, "全局阴影颜色", ICON_NONE);
        global_box.prop(
            &scene_ptr, "npr_global_shadow_strength", ui::ITEM_R_SPLIT_EMPTY_NAME, "全局阴影强度", ICON_NONE);
        global_box.prop(
            &scene_ptr, "npr_global_shadow_threshold", ui::ITEM_R_SPLIT_EMPTY_NAME, "全局阴影阈值", ICON_NONE);
        global_box.prop(
            &scene_ptr, "npr_global_shadow_feather", ui::ITEM_R_SPLIT_EMPTY_NAME, "全局阴影羽化", ICON_NONE);
      }
    }
  }

  /* Text-based Custom Preset Save / Load UI Box. */
  ui::Layout &preset_box = layout.box();
  ui::Layout &preset_hdr = preset_box.row(true);
  preset_hdr.label("文本预设 (Text Preset)", ICON_PRESET);
  preset_hdr.prop(ptr, "preset_name", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);

  ui::Layout &preset_row = preset_box.row(true);
  if (C != nullptr) {
    ui::template_id(&preset_row, C, ptr, "preset_text", nullptr, nullptr, nullptr);
  }
  else {
    preset_row.prop(ptr, "preset_text", UI_ITEM_NONE, "", ICON_NONE);
  }
  PointerRNA save_new_op = preset_row.op("node.glsl_npr_preset_save", "", ICON_ADD);
  RNA_boolean_set(&save_new_op, "new_text", true);
  PointerRNA save_cur_op = preset_row.op("node.glsl_npr_preset_save", "保存", ICON_FILE_TICK);
  RNA_boolean_set(&save_cur_op, "new_text", false);
  preset_row.op("node.glsl_npr_preset_load", "使用", ICON_IMPORT);

  /* Scripting Workspace GLSL Exposure & Live Compilation UI Box. */
  ui::Layout &glsl_box = layout.box();
  ui::Layout &glsl_hdr = glsl_box.row(true);
  glsl_hdr.label("GLSL 脚本 (Scripting)", ICON_SCRIPT);
  glsl_hdr.prop(ptr, "use_custom_glsl", ui::ITEM_R_SPLIT_EMPTY_NAME, "启用脚本", ICON_NONE);

  ui::Layout &glsl_row = glsl_box.row(true);
  if (C != nullptr) {
    ui::template_id(&glsl_row, C, ptr, "glsl_script", nullptr, nullptr, nullptr);
  }
  else {
    glsl_row.prop(ptr, "glsl_script", UI_ITEM_NONE, "", ICON_NONE);
  }
  PointerRNA expose_op = glsl_row.op("node.glsl_npr_expose_glsl", "暴露代码", ICON_TEXT);
  RNA_boolean_set(&expose_op, "reset_source", true);
  glsl_row.op("node.glsl_npr_refresh_glsl", "", ICON_FILE_REFRESH);

  const char *img_label = "Ramp LUT";
  switch (preset) {
    case SHD_GLSL_NPR_SKIN_FACE_SDF:
      img_label = "Face SDF Map";
      break;
    case SHD_GLSL_NPR_METAL_ENDFIELD:
      img_label = "MatCap / Metal LUT";
      break;
    case SHD_GLSL_NPR_EYE_PARALLAX:
      img_label = "Iris Texture";
      break;
    case SHD_GLSL_NPR_HAIR_WET_CLOTH:
      img_label = "Hair Shift Map";
      break;
    default:
      break;
  }
  ui::Layout &img_col = layout.column(true);
  img_col.label(img_label, ICON_IMAGE_DATA);
  ui::template_id(&img_col, C, ptr, "preset_image", "IMAGE_OT_new", "IMAGE_OT_open", nullptr);

  if (ELEM(preset,
           SHD_GLSL_NPR_UNIVERSAL_CEL,
           SHD_GLSL_NPR_SKIN_FACE_SDF,
           SHD_GLSL_NPR_METAL_ENDFIELD))
  {
    layout.prop(ptr, "specular_style", ui::ITEM_R_SPLIT_EMPTY_NAME, "高光样式", ICON_NONE);
  }

  ui::Layout &flags_row = layout.row(true);
  flags_row.prop(ptr, "use_receive_shadows", ui::ITEM_R_SPLIT_EMPTY_NAME, "实时阴影", ICON_NONE);
  flags_row.prop(
      ptr, "use_multi_light_flatten", ui::ITEM_R_SPLIT_EMPTY_NAME, "多光源扁平化", ICON_NONE);

  if (preset == SHD_GLSL_NPR_SKIN_FACE_SDF) {
    ui::Layout &sdf_row = layout.row(true);
    sdf_row.prop(ptr, "use_face_sdf", ui::ITEM_R_SPLIT_EMPTY_NAME, "启用 SDF", ICON_NONE);
    sdf_row.prop(ptr, "use_sdf_invert_x", ui::ITEM_R_SPLIT_EMPTY_NAME, "反转 SDF-X", ICON_NONE);
  }
  else if (preset == SHD_GLSL_NPR_HAIR_WET_CLOTH) {
    layout.prop(
        ptr, "use_wet_cloth_mode", ui::ITEM_R_SPLIT_EMPTY_NAME, "湿润布料模式", ICON_NONE);
  }
}

static int node_shader_gpu_glsl_npr(GPUMaterial *mat,
                                    bNode *node,
                                    bNodeExecData * /*execdata*/,
                                    GPUNodeStack *in,
                                    GPUNodeStack *out)
{
  if (!in[SOCK_NORMAL].link) {
    GPU_link(mat, "world_normals_get", GPU_shading_data(), &in[SOCK_NORMAL].link);
  }
  if (!in[SOCK_UV].link) {
    GPUNodeLink *attr_uv = GPU_attribute(mat, CD_AUTO_FROM_NAME, "");
    GPU_link(mat, "node_uvmap", attr_uv, &in[SOCK_UV].link);
  }

  eGPUMaterialFlag flags = GPU_MATFLAG_LIGHTING | GPU_MATFLAG_SHADER_TO_RGBA |
                           GPU_MATFLAG_EMISSION | GPU_MATFLAG_OBJECT_INFO;
  if (in[SOCK_ALPHA].socket_not_one()) {
    flags |= GPU_MATFLAG_TRANSPARENT;
  }
  GPU_material_flag_set(mat, flags);

  /* Check if custom GLSL code from Scripting workspace Text datablock is active. */
  if ((node->custom2 & SHD_GLSL_NPR_FLAG_USE_CUSTOM_GLSL) != 0 && node->storage != nullptr) {
    const NodeShaderGLSLNPR &storage = node_storage(*node);
    if (storage.glsl_script != nullptr) {
      ID *orig_id = DEG_get_original_id(&storage.glsl_script->id);
      Text *glsl_text = (orig_id != nullptr) ? reinterpret_cast<Text *>(orig_id) :
                                               storage.glsl_script;
      size_t buf_len = 0;
      char *buf = txt_to_buf(glsl_text, &buf_len);
      std::string raw_src(buf, buf_len);
      MEM_delete(buf);

      std::string cleaned_src = strip_custom_glsl_source_for_gpu(raw_src);
      if (cleaned_src.find("node_glsl_npr") != std::string::npos) {
        const std::array<StringRefNull, 3> deps = {
            "gpu_shader_material_interface.bsl.hh",
            "gpu_shader_math_base.bsl.hh",
            "gpu_shader_math_vector_safe.bsl.hh",
        };
        GPU_material_generated_source_add(
            mat, "gpu_shader_material_glsl_npr.bsl.hh", deps, cleaned_src.c_str());
      }
    }
  }

  const float f_preset = float(node->custom1);
  const float f_flags = float(node->custom2);

  Image *ima = id_cast<Image *>(node->id);
  if (ima != nullptr) {
    const bool is_shift_repeat = (node->custom1 == SHD_GLSL_NPR_HAIR_WET_CLOTH);
    const GPUSamplerExtendMode ext = is_shift_repeat ? GPU_SAMPLER_EXTEND_MODE_REPEAT :
                                                       GPU_SAMPLER_EXTEND_MODE_EXTEND;
    GPUSamplerState sampler = {
        GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP, ext, ext};
    return GPU_stack_link(mat,
                          node,
                          "node_glsl_npr_image",
                          in,
                          out,
                          GPU_constant(&f_preset),
                          GPU_constant(&f_flags),
                          GPU_image(mat, ima, nullptr, sampler),
                          GPU_kernel_globals(),
                          GPU_shading_data());
  }

  return GPU_stack_link(mat,
                        node,
                        "node_glsl_npr",
                        in,
                        out,
                        GPU_constant(&f_preset),
                        GPU_constant(&f_flags),
                        GPU_kernel_globals(),
                        GPU_shading_data());
}

}  // namespace nodes::node_shader_glsl_npr_cc

void node_shader_glsl_npr_sync_global(Main *bmain, Scene *scene)
{
  namespace file_ns = nodes::node_shader_glsl_npr_cc;
  if (bmain == nullptr || scene == nullptr || !scene->npr_global_use ||
      file_ns::g_npr_global_syncing)
  {
    return;
  }

  file_ns::g_npr_global_syncing = true;
  bool any_changed = false;
  for (Material &ma : bmain->materials) {
    if (ma.nodetree == nullptr) {
      continue;
    }
    bool mat_changed = false;
    for (bNode *node : ma.nodetree->all_nodes()) {
      if (node->type_legacy == SH_NODE_GLSL_NPR) {
        if (file_ns::npr_global_apply_to_node(*node, *scene)) {
          BKE_ntree_update_tag_node_property(ma.nodetree, node);
          mat_changed = true;
        }
      }
    }
    if (mat_changed) {
      any_changed = true;
      BKE_main_ensure_invariants(*bmain, ma.nodetree->id);
      DEG_id_tag_update(&ma.id, ID_RECALC_SHADING);
    }
  }
  file_ns::g_npr_global_syncing = false;

  if (any_changed) {
    WM_main_add_notifier(NC_MATERIAL | ND_SHADING, nullptr);
    WM_main_add_notifier(NC_NODE | NA_EDITED, nullptr);
  }
}

Text *node_shader_glsl_npr_expose_glsl(Main *bmain,
                                       bNodeTree * /*ntree*/,
                                       bNode &node,
                                       bool reset_source)
{
  namespace file_ns = nodes::node_shader_glsl_npr_cc;
  if (bmain == nullptr || node.type_legacy != SH_NODE_GLSL_NPR) {
    return nullptr;
  }
  if (node.storage == nullptr) {
    NodeShaderGLSLNPR *st = MEM_new<NodeShaderGLSLNPR>(__func__);
    STRNCPY(st->preset_name, "NPR_Preset");
    node.storage = st;
  }
  NodeShaderGLSLNPR &storage = *static_cast<NodeShaderGLSLNPR *>(node.storage);

  Text *text = storage.glsl_script;
  if (text == nullptr) {
    text = static_cast<Text *>(
        BLI_findstring(&bmain->texts, "GLSL_NPR_Shader.glsl", offsetof(ID, name) + 2));
    if (text == nullptr) {
      text = BKE_text_add(bmain, "GLSL_NPR_Shader.glsl");
    }
    storage.glsl_script = text;
    id_us_plus(&text->id);
  }

  size_t cur_len = 0;
  char *cur_buf = txt_to_buf(text, &cur_len);
  const bool is_empty = (cur_len == 0 || file_ns::trim_whitespace(std::string(cur_buf, cur_len)).empty());
  MEM_delete(cur_buf);

  if (reset_source || is_empty) {
    const std::string src = file_ns::default_glsl_npr_shader_source();
    BKE_text_clear(text);
    BKE_text_write(text, src.c_str(), int(src.size()));
  }

  node.custom2 |= SHD_GLSL_NPR_FLAG_USE_CUSTOM_GLSL;
  file_ns::focus_text_in_scripting_workspaces(bmain, text, reset_source);
  return text;
}

bool node_shader_glsl_npr_preset_save(Main *bmain,
                                      bNodeTree &ntree,
                                      bNode &node,
                                      bool new_text,
                                      std::string &r_error)
{
  namespace file_ns = nodes::node_shader_glsl_npr_cc;
  if (bmain == nullptr || node.type_legacy != SH_NODE_GLSL_NPR) {
    r_error = "Active node is not a GLSL_NPR node";
    return false;
  }
  if (node.storage == nullptr) {
    NodeShaderGLSLNPR *st = MEM_new<NodeShaderGLSLNPR>(__func__);
    STRNCPY(st->preset_name, "NPR_Preset");
    node.storage = st;
  }
  NodeShaderGLSLNPR &storage = *static_cast<NodeShaderGLSLNPR *>(node.storage);

  const char *desired_name = (storage.preset_name[0] != '\0') ? storage.preset_name : "NPR_Preset";
  Text *text = storage.preset_text;
  if (new_text || text == nullptr) {
    if (text != nullptr) {
      id_us_min(&text->id);
    }
    text = BKE_text_add(bmain, desired_name);
    storage.preset_text = text;
    id_us_plus(&text->id);
  }

  ntree.ensure_topology_cache();

  std::ostringstream ss;
  ss << std::fixed << std::setprecision(6);
  ss << "# GLSL_NPR Preset v1\n";
  ss << "preset_name = " << desired_name << "\n";
  ss << "preset = " << file_ns::preset_enum_to_string(node.custom1) << "\n";
  ss << "specular_style = " << file_ns::spec_style_to_string(node.custom2) << "\n";
  ss << "use_receive_shadows = "
     << (((node.custom2 & SHD_GLSL_NPR_FLAG_RECEIVE_SHADOWS) != 0) ? 1 : 0) << "\n";
  ss << "use_multi_light_flatten = "
     << (((node.custom2 & SHD_GLSL_NPR_FLAG_MULTI_LIGHT_FLATTEN) != 0) ? 1 : 0) << "\n";
  ss << "use_face_sdf = " << (((node.custom2 & SHD_GLSL_NPR_FLAG_USE_FACE_SDF) != 0) ? 1 : 0)
     << "\n";
  ss << "use_sdf_invert_x = " << (((node.custom2 & SHD_GLSL_NPR_FLAG_SDF_INVERT_X) != 0) ? 1 : 0)
     << "\n";
  ss << "use_wet_cloth_mode = "
     << (((node.custom2 & SHD_GLSL_NPR_FLAG_WET_CLOTH_MODE) != 0) ? 1 : 0) << "\n";
  ss << "use_custom_glsl = " << (((node.custom2 & SHD_GLSL_NPR_FLAG_USE_CUSTOM_GLSL) != 0) ? 1 : 0)
     << "\n";

  Image *ima = id_cast<Image *>(node.id);
  ss << "preset_image = " << ((ima != nullptr) ? (ima->id.name + 2) : "") << "\n";

  for (const bNodeSocket &sock : node.inputs) {
    if (STREQ(sock.name, "Weight") || sock.default_value == nullptr) {
      continue;
    }
    if (sock.type == SOCK_FLOAT) {
      const float v = sock.default_value_typed<bNodeSocketValueFloat>()->value;
      ss << "socket." << sock.name << " = " << v << "\n";
    }
    else if (sock.type == SOCK_VECTOR) {
      const float *v = sock.default_value_typed<bNodeSocketValueVector>()->value;
      ss << "socket." << sock.name << " = " << v[0] << " " << v[1] << " " << v[2] << "\n";
    }
    else if (sock.type == SOCK_RGBA) {
      const float *v = sock.default_value_typed<bNodeSocketValueRGBA>()->value;
      ss << "socket." << sock.name << " = " << v[0] << " " << v[1] << " " << v[2] << " " << v[3]
         << "\n";
    }
  }

  const std::string out_str = ss.str();
  BKE_text_clear(text);
  BKE_text_write(text, out_str.c_str(), int(out_str.size()));
  file_ns::focus_text_in_scripting_workspaces(bmain, text, false);
  r_error.clear();
  return true;
}

bool node_shader_glsl_npr_preset_load(Main *bmain,
                                      bNodeTree &ntree,
                                      bNode &node,
                                      std::string &r_error)
{
  namespace file_ns = nodes::node_shader_glsl_npr_cc;
  if (node.type_legacy != SH_NODE_GLSL_NPR || node.storage == nullptr) {
    r_error = "Active node is not a GLSL_NPR node";
    return false;
  }
  NodeShaderGLSLNPR &storage = *static_cast<NodeShaderGLSLNPR *>(node.storage);
  if (storage.preset_text == nullptr) {
    r_error = "请先在节点上选择要使用的预设文本数据块 (preset_text)";
    return false;
  }

  size_t buf_len = 0;
  char *buf = txt_to_buf(storage.preset_text, &buf_len);
  std::string content(buf, buf_len);
  MEM_delete(buf);

  if (file_ns::trim_whitespace(content).empty()) {
    r_error = "所选预设文本内容为空";
    return false;
  }

  ntree.ensure_topology_cache();

  std::istringstream in_ss(content);
  std::string line;
  int parsed_keys = 0;

  auto set_flag = [&](int bit, const std::string &v) {
    const bool on = (v == "1" || v == "true" || v == "True" || v == "TRUE");
    if (on) {
      node.custom2 |= bit;
    }
    else {
      node.custom2 &= ~bit;
    }
  };

  while (std::getline(in_ss, line)) {
    std::string trimmed = file_ns::trim_whitespace(line);
    if (trimmed.empty() || trimmed[0] == '#' || trimmed[0] == ';') {
      continue;
    }
    size_t eq_pos = trimmed.find('=');
    if (eq_pos == std::string::npos) {
      continue;
    }
    std::string key = file_ns::trim_whitespace(trimmed.substr(0, eq_pos));
    std::string val = file_ns::trim_whitespace(trimmed.substr(eq_pos + 1));

    if (key == "preset_name") {
      STRNCPY(storage.preset_name, val.c_str());
      parsed_keys++;
    }
    else if (key == "preset") {
      node.custom1 = file_ns::preset_string_to_enum(val);
      parsed_keys++;
    }
    else if (key == "specular_style") {
      const int sp = file_ns::spec_style_from_string(val);
      node.custom2 = (node.custom2 & ~SHD_GLSL_NPR_SPEC_MASK) | (sp & SHD_GLSL_NPR_SPEC_MASK);
      parsed_keys++;
    }
    else if (key == "use_receive_shadows") {
      set_flag(SHD_GLSL_NPR_FLAG_RECEIVE_SHADOWS, val);
      parsed_keys++;
    }
    else if (key == "use_multi_light_flatten") {
      set_flag(SHD_GLSL_NPR_FLAG_MULTI_LIGHT_FLATTEN, val);
      parsed_keys++;
    }
    else if (key == "use_face_sdf") {
      set_flag(SHD_GLSL_NPR_FLAG_USE_FACE_SDF, val);
      parsed_keys++;
    }
    else if (key == "use_sdf_invert_x") {
      set_flag(SHD_GLSL_NPR_FLAG_SDF_INVERT_X, val);
      parsed_keys++;
    }
    else if (key == "use_wet_cloth_mode") {
      set_flag(SHD_GLSL_NPR_FLAG_WET_CLOTH_MODE, val);
      parsed_keys++;
    }
    else if (key == "use_custom_glsl") {
      set_flag(SHD_GLSL_NPR_FLAG_USE_CUSTOM_GLSL, val);
      parsed_keys++;
    }
    else if (key == "preset_image") {
      if (bmain != nullptr) {
        if (val.empty()) {
          if (node.id != nullptr) {
            id_us_min(node.id);
            node.id = nullptr;
          }
        }
        else {
          Image *found_img = static_cast<Image *>(
              BLI_findstring(&bmain->images, val.c_str(), offsetof(ID, name) + 2));
          if (found_img != nullptr && node.id != &found_img->id) {
            if (node.id != nullptr) {
              id_us_min(node.id);
            }
            node.id = &found_img->id;
            id_us_plus(node.id);
          }
        }
      }
      parsed_keys++;
    }
    else if (StringRef(key).startswith("socket.")) {
      std::string sock_name = key.substr(7);
      for (bNodeSocket &sock : node.inputs) {
        if (sock_name == sock.name && sock.default_value != nullptr) {
          std::istringstream val_ss(val);
          if (sock.type == SOCK_FLOAT) {
            float fv = 0.0f;
            if (val_ss >> fv) {
              sock.default_value_typed<bNodeSocketValueFloat>()->value = fv;
              parsed_keys++;
            }
          }
          else if (sock.type == SOCK_VECTOR) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            if (val_ss >> v0 >> v1 >> v2) {
              float *dst = sock.default_value_typed<bNodeSocketValueVector>()->value;
              dst[0] = v0;
              dst[1] = v1;
              dst[2] = v2;
              parsed_keys++;
            }
          }
          else if (sock.type == SOCK_RGBA) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 1.0f;
            if (val_ss >> c0 >> c1 >> c2) {
              if (!(val_ss >> c3)) {
                c3 = 1.0f;
              }
              float *dst = sock.default_value_typed<bNodeSocketValueRGBA>()->value;
              dst[0] = c0;
              dst[1] = c1;
              dst[2] = c2;
              dst[3] = c3;
              parsed_keys++;
            }
          }
          break;
        }
      }
    }
  }

  if (parsed_keys == 0) {
    r_error = "所选文本未包含有效的 GLSL_NPR 预设键值对";
    return false;
  }

  file_ns::node_update(&ntree, &node);
  r_error.clear();
  return true;
}

void register_node_type_sh_glsl_npr()
{
  namespace file_ns = nodes::node_shader_glsl_npr_cc;

  static bke::bNodeType ntype;

  sh_node_type_base(&ntype, "ShaderNodeGLSLNPR"_ustr, SH_NODE_GLSL_NPR);
  ntype.ui_name = "GLSL_NPR [待实现]";
  ntype.ui_description =
      "【待实现·等待开发】EEVEE integrated GLSL NPR shader preset hub";
  ntype.enum_name_legacy = "GLSL_NPR";
  ntype.nclass = NODE_CLASS_SHADER;
  ntype.declare = file_ns::node_declare;
  ntype.draw_buttons = file_ns::node_draw_buttons;
  ntype.default_width = bke::NodeWidth::_240;
  ntype.initfunc = file_ns::node_init;
  ntype.updatefunc = file_ns::node_update;
  ntype.gpu_fn = file_ns::node_shader_gpu_glsl_npr;
  ntype.add_ui_poll = object_eevee_shader_nodes_poll;

  bke::node_type_storage(
      ntype, "NodeShaderGLSLNPR", node_free_standard_storage, node_copy_standard_storage);

  bke::node_register_type(ntype);
}

}  // namespace blender
