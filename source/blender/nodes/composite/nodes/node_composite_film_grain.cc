/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_node_runtime.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

namespace blender::nodes::node_composite_film_grain_cc {

using namespace blender::compositor;

enum FilmGrainPreset {
  FG_PRESET_CUSTOM = 0,
  FG_PRESET_KODAK_5219_500T = 1,
  FG_PRESET_KODAK_5207_250D = 2,
  FG_PRESET_KODAK_5203_50D = 3,
  FG_PRESET_KODAK_PORTRA_400 = 4,
  FG_PRESET_CINESTILL_800T = 5,
  FG_PRESET_FUJI_ETERNA_500T = 6,
  FG_PRESET_KODAK_TRI_X_400 = 7,
  FG_PRESET_ILFORD_HP5_400 = 8,
  FG_PRESET_ARRI_ALEXA_35 = 9,
  FG_PRESET_SUPER_8_7219 = 10,
};

struct FilmGrainPresetParams {
  float strength;
  float size;
  float clumpiness;
  float chroma;
  float shadows;
  float midtones;
  float highlights;
  float edge_tear;
  float scan_tear;
  float tear_angle;
  float rgb_split;
};

static const EnumPropertyItem preset_items[] = {
    {FG_PRESET_CUSTOM, "CUSTOM", 0, "自定义 (Custom)", "手动微调银盐颗粒与双重微撕裂参数"},
    {FG_PRESET_KODAK_5219_500T,
     "KODAK_5219_500T",
     0,
     "Kodak Vision3 500T (5219 · 35mm)",
     "好莱坞经典 35mm 钨丝灯负片：丰润银盐团块、均衡三段影调与自然边缘咬蚀+走片微撕裂"},
    {FG_PRESET_KODAK_5207_250D,
     "KODAK_5207_250D",
     0,
     "Kodak Vision3 250D (5207 · 35mm)",
     "经典 35mm 日光电影负片：细腻紧实银盐粒径、干净暗部与轻度边缘银盐咬蚀"},
    {FG_PRESET_KODAK_5203_50D,
     "KODAK_5203_50D",
     0,
     "Kodak Vision3 50D (5203 · 极细)",
     "极细粒径 35mm/65mm 日光电影片：高解析微晶颗粒与克制边缘咬蚀"},
    {FG_PRESET_KODAK_PORTRA_400,
     "KODAK_PORTRA_400",
     0,
     "Kodak Portra 400 (120 中画幅)",
     "传奇人像胶片：温润柔和的中画幅色彩染料云颗粒、低团块感与轻柔撕裂质感"},
    {FG_PRESET_CINESTILL_800T,
     "CINESTILL_800T",
     0,
     "CineStill 800T (夜景高感)",
     "去碳层高感夜景电影片：突出暗部与中间调颗粒、鲜明边缘咬蚀+走片撕裂与乳剂色散"},
    {FG_PRESET_FUJI_ETERNA_500T,
     "FUJI_ETERNA_500T",
     0,
     "Fujifilm Eterna 500T (日系电影)",
     "经典富士电影负片：天鹅绒般绵密柔和的中低反差银盐颗粒与顺滑边缘咬合"},
    {FG_PRESET_KODAK_TRI_X_400,
     "KODAK_TRI_X_400",
     0,
     "Kodak Tri-X 400 (经典黑白银盐)",
     "纪实黑白传奇：纯单色高团块粗砺银盐结晶与鲜明边缘银盐咬蚀+定向撕裂"},
    {FG_PRESET_ILFORD_HP5_400,
     "ILFORD_HP5_400",
     0,
     "Ilford HP5 Plus 400 (柔润黑白)",
     "经典英伦黑白银盐：比 Tri-X 更顺滑均匀的纯单色银盐颗粒与适中微撕裂"},
    {FG_PRESET_ARRI_ALEXA_35,
     "ARRI_ALEXA_35",
     0,
     "ARRI Alexa 35 (K445 电影肌理)",
     "现代数字电影机原生肌理：极细单色传感纹理与轻度边缘破锐，消除 CG 塑料感"},
    {FG_PRESET_SUPER_8_7219,
     "SUPER_8_7219",
     0,
     "Super 8mm Kodak 7219 (复古 8mm)",
     "粗犷复古 8mm 胶片：大颗团块银盐、强烈边缘咬蚀+定向走片撕裂与明显乳剂 RGB 色散"},
    {0, nullptr, 0, nullptr, nullptr},
};

static FilmGrainPresetParams get_preset_params(const int preset)
{
  switch (preset) {
    case FG_PRESET_KODAK_5207_250D:
      return {0.24f, 1.30f, 0.42f, 0.30f, 0.55f, 0.95f, 0.28f, 0.14f, 0.08f, 0.0f, 0.04f};
    case FG_PRESET_KODAK_5203_50D:
      return {0.15f, 0.95f, 0.30f, 0.22f, 0.45f, 0.85f, 0.22f, 0.08f, 0.04f, 0.0f, 0.00f};
    case FG_PRESET_KODAK_PORTRA_400:
      return {0.25f, 1.25f, 0.35f, 0.45f, 0.60f, 1.00f, 0.32f, 0.14f, 0.06f, 0.0f, 0.05f};
    case FG_PRESET_CINESTILL_800T:
      return {0.48f, 2.10f, 0.62f, 0.58f, 0.95f, 1.15f, 0.42f, 0.38f, 0.25f, 0.0f, 0.22f};
    case FG_PRESET_FUJI_ETERNA_500T:
      return {0.28f, 1.45f, 0.38f, 0.32f, 0.62f, 0.95f, 0.34f, 0.16f, 0.10f, 0.0f, 0.06f};
    case FG_PRESET_KODAK_TRI_X_400:
      return {0.52f, 2.00f, 0.68f, 0.00f, 0.85f, 1.15f, 0.38f, 0.35f, 0.15f, 0.0f, 0.00f};
    case FG_PRESET_ILFORD_HP5_400:
      return {0.40f, 1.70f, 0.52f, 0.00f, 0.75f, 1.05f, 0.36f, 0.22f, 0.10f, 0.0f, 0.00f};
    case FG_PRESET_ARRI_ALEXA_35:
      return {0.14f, 0.90f, 0.25f, 0.12f, 0.50f, 0.80f, 0.25f, 0.07f, 0.03f, 0.0f, 0.00f};
    case FG_PRESET_SUPER_8_7219:
      return {0.68f, 2.85f, 0.78f, 0.65f, 1.05f, 1.25f, 0.48f, 0.65f, 0.48f, 0.0f, 0.38f};
    case FG_PRESET_KODAK_5219_500T:
    default:
      return {0.32f, 1.60f, 0.50f, 0.35f, 0.65f, 1.00f, 0.35f, 0.22f, 0.14f, 0.0f, 0.08f};
  }
}

/* --------------------------------------------------------------------
 * Bidirectional Socket Preset Sync (Preset -> Sockets & Sockets -> Custom)
 * -------------------------------------------------------------------- */

static int get_sock_menu(bNode *node, const char *id)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id));
  return sock ? sock->default_value_typed<bNodeSocketValueMenu>()->value : 0;
}

static void set_sock_menu(bNode *node, const char *id, const int val)
{
  if (bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id))) {
    sock->default_value_typed<bNodeSocketValueMenu>()->value = val;
  }
}

static void set_sock_float(bNode *node, const char *id, const float val)
{
  if (bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id))) {
    sock->default_value_typed<bNodeSocketValueFloat>()->value = val;
  }
}

static bool match_sock_float(bNode *node, const char *id, const float val)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id));
  if (!sock) {
    return true;
  }
  return std::abs(sock->default_value_typed<bNodeSocketValueFloat>()->value - val) < 1e-4f;
}

static void apply_film_grain_preset(bNode *node, const int preset)
{
  const FilmGrainPresetParams p = get_preset_params(preset);
  set_sock_float(node, "Strength", p.strength);
  set_sock_float(node, "Size", p.size);
  set_sock_float(node, "Clumpiness", p.clumpiness);
  set_sock_float(node, "Chroma", p.chroma);
  set_sock_float(node, "Shadows", p.shadows);
  set_sock_float(node, "Midtones", p.midtones);
  set_sock_float(node, "Highlights", p.highlights);
  set_sock_float(node, "Edge Tear", p.edge_tear);
  set_sock_float(node, "Scan Tear", p.scan_tear);
  set_sock_float(node, "Tear Angle", p.tear_angle);
  set_sock_float(node, "RGB Split", p.rgb_split);
}

static bool match_film_grain_preset(bNode *node, const int preset)
{
  const FilmGrainPresetParams p = get_preset_params(preset);
  return match_sock_float(node, "Strength", p.strength) &&
         match_sock_float(node, "Size", p.size) &&
         match_sock_float(node, "Clumpiness", p.clumpiness) &&
         match_sock_float(node, "Chroma", p.chroma) &&
         match_sock_float(node, "Shadows", p.shadows) &&
         match_sock_float(node, "Midtones", p.midtones) &&
         match_sock_float(node, "Highlights", p.highlights) &&
         match_sock_float(node, "Edge Tear", p.edge_tear) &&
         match_sock_float(node, "Scan Tear", p.scan_tear) &&
         match_sock_float(node, "Tear Angle", p.tear_angle) &&
         match_sock_float(node, "RGB Split", p.rgb_split);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Force initial preset sync on first update. */
  node->custom1 = -1;
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  const int cur_preset = get_sock_menu(node, "Preset");
  const int last_preset = int(node->custom1);

  if (cur_preset != last_preset) {
    if (cur_preset != FG_PRESET_CUSTOM) {
      apply_film_grain_preset(node, cur_preset);
    }
    node->custom1 = int16_t(cur_preset);
  }
  else if (cur_preset != FG_PRESET_CUSTOM) {
    if (!match_film_grain_preset(node, cur_preset)) {
      set_sock_menu(node, "Preset", FG_PRESET_CUSTOM);
      node->custom1 = FG_PRESET_CUSTOM;
    }
  }
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous();
  b.add_output<decl::Color>("Grain"_ustr)
      .description("以中性灰 0.5 为基准的独立银盐颗粒层预览")
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Float>("Fac"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("原始图像 (0.0) 与银盐颗粒及双重微撕裂效果 (1.0) 的混合强度")
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("Preset"_ustr)
      .default_value(FG_PRESET_KODAK_5219_500T)
      .static_items(preset_items)
      .description("真实电影胶片与电影机银盐颗粒预设（修改下方任意滑块将自动切为自定义）");

  /* Silver-Halide Grain Controls (Aligned with ComfyUI-Hajimi-FilmGrade) */
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.32f)
      .min(0.0f)
      .max(1.4f)
      .subtype(PROP_FACTOR)
      .description("颗粒强度：银盐颗粒总体叠加密度");
  b.add_input<decl::Float>("Size"_ustr)
      .default_value(1.60f)
      .min(0.5f)
      .max(5.0f)
      .description("颗粒粒径：控制银盐结晶与微撕裂像素尺度（基于 1080p 短边自适应缩放）");
  b.add_input<decl::Float>("Clumpiness"_ustr)
      .default_value(0.50f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("银盐团块感：控制细颗粒与粗团块之间的混合比例");
  b.add_input<decl::Float>("Chroma"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("彩色颗粒比：三层乳剂 RGB 色彩染料云比例（0 = 纯单色黑白银盐）");

  /* Dual Physical Micro-Tear Controls */
  b.add_input<decl::Float>("Edge Tear"_ustr)
      .default_value(0.22f)
      .min(0.0f)
      .max(1.4f)
      .subtype(PROP_FACTOR)
      .description("第一重微撕裂（边缘银盐咬蚀）：沿画面明暗边缘产生与粒径联动的微观位移咬蚀");
  b.add_input<decl::Float>("Scan Tear"_ustr)
      .default_value(0.14f)
      .min(0.0f)
      .max(1.4f)
      .subtype(PROP_FACTOR)
      .description("第二重微撕裂（定向走片撕裂）：沿撕裂方向角产生各向异性拉长的全画面走片微错位");
  b.add_input<decl::Float>("Tear Angle"_ustr)
      .default_value(0.0f)
      .min(-3.14159265f)
      .max(3.14159265f)
      .subtype(PROP_ANGLE)
      .description("撕裂方向角：控制定向走片撕裂与乳剂 RGB 色散的方向角度");
  b.add_input<decl::Float>("RGB Split"_ustr)
      .default_value(0.08f)
      .min(0.0f)
      .max(1.4f)
      .subtype(PROP_FACTOR)
      .description("乳剂 RGB 色散：沿撕裂方向对红绿蓝三层乳剂施加定向微观错位");

  /* 3-Zone Luma Weights */
  b.add_input<decl::Float>("Shadows"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(1.5f)
      .subtype(PROP_FACTOR)
      .description("暗部颗粒权重");
  b.add_input<decl::Float>("Midtones"_ustr)
      .default_value(1.00f)
      .min(0.0f)
      .max(1.5f)
      .subtype(PROP_FACTOR)
      .description("中间调颗粒权重");
  b.add_input<decl::Float>("Highlights"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(1.5f)
      .subtype(PROP_FACTOR)
      .description("高光颗粒权重");

  /* Temporal Seed */
  b.add_input<decl::Bool>("Animate"_ustr)
      .default_value(true)
      .description("按当前时间轴帧号逐帧自动演化银盐颗粒与双重微撕裂");
  b.add_input<decl::Int>("Seed"_ustr)
      .default_value(42)
      .min(-100000)
      .max(100000)
      .description("颗粒与微撕裂随机种子");
}

/* --------------------------------------------------------------------
 * CPU Math (Exact Mirror of compositor_film_grain.glsl)
 * -------------------------------------------------------------------- */

static inline float fg_mod(const float x, const float y)
{
  return x - y * std::floor(x / y);
}

static inline float fg_fract(const float x)
{
  return x - std::floor(x);
}

static float fg_hash12_cpu(const float2 &p, const float seed_val)
{
  const float2 pw(fg_mod(p.x, 4096.0f), fg_mod(p.y, 4096.0f));
  float3 p3(fg_fract(pw.x * 0.1031f + seed_val * 0.0173f),
            fg_fract(pw.y * 0.1031f + seed_val * 0.0173f),
            fg_fract(pw.x * 0.1031f + seed_val * 0.0173f));
  const float d = math::dot(p3, float3(p3.y + 33.33f, p3.z + 33.33f, p3.x + 33.33f));
  p3 += float3(d);
  return fg_fract((p3.x + p3.y) * p3.z);
}

static float fg_value_noise_cpu(const float2 &p, const float seed_val)
{
  const float2 i(std::floor(p.x), std::floor(p.y));
  const float2 f = p - i;
  const float2 u = f * f * (float2(3.0f) - 2.0f * f);
  const float a = fg_hash12_cpu(i + float2(0.0f, 0.0f), seed_val);
  const float b = fg_hash12_cpu(i + float2(1.0f, 0.0f), seed_val);
  const float c = fg_hash12_cpu(i + float2(0.0f, 1.0f), seed_val);
  const float d = fg_hash12_cpu(i + float2(1.0f, 1.0f), seed_val);
  return math::interpolate(math::interpolate(a, b, u.x), math::interpolate(c, d, u.x), u.y) * 2.0f -
         1.0f;
}

static inline float fg_lin_to_srgb_ch(const float c)
{
  const float cl = math::clamp(c, 0.0f, 1.0f);
  return (cl < 0.0031308f) ? (cl * 12.92f) : (1.055f * std::pow(cl, 1.0f / 2.4f) - 0.055f);
}

static inline float fg_srgb_to_lin_ch(const float c)
{
  const float cl = math::clamp(c, 0.0f, 1.0f);
  return (cl < 0.04045f) ? (cl / 12.92f) : std::pow((cl + 0.055f) / 1.055f, 2.4f);
}

static inline float3 fg_linear_to_srgb_cpu(const float3 &c)
{
  return float3(fg_lin_to_srgb_ch(c.x), fg_lin_to_srgb_ch(c.y), fg_lin_to_srgb_ch(c.z));
}

static inline float3 fg_srgb_to_linear_cpu(const float3 &c)
{
  return float3(fg_srgb_to_lin_ch(c.x), fg_srgb_to_lin_ch(c.y), fg_srgb_to_lin_ch(c.z));
}

static inline float fg_perceptual_luma_cpu(const float3 &lin_rgb)
{
  const float3 disp = fg_linear_to_srgb_cpu(lin_rgb);
  return math::dot(disp, float3(0.2126f, 0.7152f, 0.0722f));
}

static float4 fg_load_clamped_cpu(const Result &res, const int2 &texel, const int2 &size)
{
  const int2 c(math::clamp(texel.x, 0, size.x - 1), math::clamp(texel.y, 0, size.y - 1));
  const Color col = res.load_pixel<Color, true>(c);
  return float4(col.r, col.g, col.b, col.a);
}

static float4 fg_sample_bilinear_cpu(const Result &res, const float2 &fcoord, const int2 &size)
{
  const float2 clamped(math::clamp(fcoord.x, 0.0f, float(size.x - 1)),
                       math::clamp(fcoord.y, 0.0f, float(size.y - 1)));
  const int2 p0(int(std::floor(clamped.x)), int(std::floor(clamped.y)));
  const int2 p1(std::min(p0.x + 1, size.x - 1), std::min(p0.y + 1, size.y - 1));
  const float2 f = clamped - float2(float(p0.x), float(p0.y));

  const float4 c00 = fg_load_clamped_cpu(res, p0, size);
  const float4 c10 = fg_load_clamped_cpu(res, int2(p1.x, p0.y), size);
  const float4 c01 = fg_load_clamped_cpu(res, int2(p0.x, p1.y), size);
  const float4 c11 = fg_load_clamped_cpu(res, p1, size);
  return math::interpolate(math::interpolate(c00, c10, f.x), math::interpolate(c01, c11, f.x), f.y);
}

class FilmGrainOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    Result &output_image = this->get_result("Image");
    Result &grain_output = this->get_result("Grain");

    const bool need_image = output_image.should_compute();
    const bool need_grain = grain_output.should_compute();
    if (!need_image && !need_grain) {
      return;
    }

    const float strength = math::clamp(
        this->get_input("Strength").get_single_value_default<float>(), 0.0f, 2.0f);
    const float grain_size = math::clamp(
        this->get_input("Size").get_single_value_default<float>(), 0.5f, 8.0f);
    const float clumpiness = math::clamp(
        this->get_input("Clumpiness").get_single_value_default<float>(), 0.0f, 1.0f);
    const float chroma = math::clamp(
        this->get_input("Chroma").get_single_value_default<float>(), 0.0f, 1.0f);

    const float shadows = math::clamp(
        this->get_input("Shadows").get_single_value_default<float>(), 0.0f, 2.0f);
    const float midtones = math::clamp(
        this->get_input("Midtones").get_single_value_default<float>(), 0.0f, 2.0f);
    const float highlights = math::clamp(
        this->get_input("Highlights").get_single_value_default<float>(), 0.0f, 2.0f);

    const float edge_tear = math::clamp(
        this->get_input("Edge Tear").get_single_value_default<float>(), 0.0f, 2.0f);
    const float scan_tear = math::clamp(
        this->get_input("Scan Tear").get_single_value_default<float>(), 0.0f, 2.0f);
    const float tear_angle = this->get_input("Tear Angle").get_single_value_default<float>();
    const float rgb_split = math::clamp(
        this->get_input("RGB Split").get_single_value_default<float>(), 0.0f, 2.0f);

    const bool animate = this->get_input("Animate").get_single_value_default<bool>();
    const int base_seed = this->get_input("Seed").get_single_value_default<int>();
    const int frame_num = animate ? this->context().get_frame_number() : 0;
    const float seed_value = float(base_seed + frame_num);

    const bool fac_is_zero = factor_input.is_single_value() &&
                             (factor_input.get_single_value<float>() <= 0.0f);
    const bool all_zero = (strength <= 1e-4f && edge_tear <= 1e-4f && scan_tear <= 1e-4f &&
                           rgb_split <= 1e-4f);

    if (input_image.is_single_value() || fac_is_zero || all_zero) {
      if (need_image) {
        output_image.share_data(input_image);
      }
      if (need_grain) {
        grain_output.allocate_single_value();
        grain_output.set_single_value(Color(0.5f, 0.5f, 0.5f, 1.0f));
      }
      return;
    }

    const float4 params0(strength, grain_size, clumpiness, chroma);
    const float4 params1(shadows, midtones, highlights, seed_value);
    const float4 params2(edge_tear, scan_tear, tear_angle, rgb_split);
    const float4 params3(0.0f, 0.0f, 0.0f, 0.0f);

    if (this->context().use_gpu()) {
      this->execute_gpu(params0, params1, params2, params3, need_image, need_grain);
    }
    else {
      this->execute_cpu(params0, params1, params2, params3, need_image, need_grain);
    }
  }

  void execute_gpu(const float4 &params0,
                   const float4 &params1,
                   const float4 &params2,
                   const float4 &params3,
                   const bool need_image,
                   const bool need_grain)
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    Result &output_image = this->get_result("Image");
    Result &grain_output = this->get_result("Grain");

    const Domain domain = this->compute_domain();
    Result temp_output = this->context().create_result(ResultType::Color);
    Result &active_out = need_image ? output_image : temp_output;
    active_out.allocate_texture(domain);

    const char *shader_name = need_grain ? "compositor_film_grain_with_pass" :
                                           "compositor_film_grain";
    gpu::Shader *shader = this->context().get_shader(shader_name);
    GPU_shader_bind(shader);

    GPU_shader_uniform_4fv(shader, "params0", params0);
    GPU_shader_uniform_4fv(shader, "params1", params1);
    GPU_shader_uniform_4fv(shader, "params2", params2);
    GPU_shader_uniform_4fv(shader, "params3", params3);

    input_image.bind_as_texture(shader, "input_tx");
    gpu::Texture *factor_single_tx = factor_input.bind_as_texture_or_single_value(shader,
                                                                                   "factor_tx");
    active_out.bind_as_image(shader, "output_img");
    if (need_grain) {
      grain_output.allocate_texture(domain);
      grain_output.bind_as_image(shader, "grain_img");
    }

    compute_dispatch_threads_at_least(shader, domain.data_size);

    if (need_grain) {
      grain_output.unbind_as_image();
    }
    active_out.unbind_as_image();
    factor_input.unbind_as_texture_or_single_value(factor_single_tx);
    input_image.unbind_as_texture();
    GPU_shader_unbind();

    if (!need_image) {
      temp_output.release();
    }
  }

  void execute_cpu(const float4 &params0,
                   const float4 &params1,
                   const float4 &params2,
                   const float4 & /*params3*/,
                   const bool need_image,
                   const bool need_grain)
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    Result &output_image = this->get_result("Image");
    Result &grain_output = this->get_result("Grain");

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (need_image) {
      output_image.allocate_texture(domain);
    }
    if (need_grain) {
      grain_output.allocate_texture(domain);
    }

    const float strength = params0.x;
    const float grain_size = std::max(0.5f, params0.y);
    const float clumpiness = params0.z;
    const float chroma = params0.w;

    const float shadows = params1.x;
    const float midtones = params1.y;
    const float highlights = params1.z;
    const float seed_val = params1.w;

    const float edge_tear = params2.x;
    const float scan_tear = params2.y;
    const float tear_angle = params2.z;
    const float rgb_split = params2.w;

    const float res_scale = float(std::min(size.x, size.y)) / 1080.0f;
    const float px_scale = std::max(0.5f, res_scale);
    const float ca = std::cos(tear_angle);
    const float sa = std::sin(tear_angle);

    parallel_for(size, [&](const int2 texel) {
      const float4 orig_color = fg_load_clamped_cpu(input_image, texel, size);
      const float fac = math::clamp(factor_input.load_pixel<float, true>(texel), 0.0f, 1.0f);

      if (fac <= 0.0f) {
        if (need_image) {
          output_image.store_pixel(
              texel, Color(orig_color.x, orig_color.y, orig_color.z, orig_color.w));
        }
        if (need_grain) {
          grain_output.store_pixel(texel, Color(0.5f, 0.5f, 0.5f, 1.0f));
        }
        return;
      }

      const float2 px(float(texel.x) + 0.5f, float(texel.y) + 0.5f);
      float2 disp_px(0.0f, 0.0f);

      if (edge_tear > 1e-4f || scan_tear > 1e-4f) {
        if (edge_tear > 1e-4f) {
          const float4 cl = fg_load_clamped_cpu(input_image, texel + int2(-1, 0), size);
          const float4 cr = fg_load_clamped_cpu(input_image, texel + int2(1, 0), size);
          const float4 cd = fg_load_clamped_cpu(input_image, texel + int2(0, -1), size);
          const float4 cu = fg_load_clamped_cpu(input_image, texel + int2(0, 1), size);
          const float l_l = fg_perceptual_luma_cpu(float3(cl.x, cl.y, cl.z));
          const float l_r = fg_perceptual_luma_cpu(float3(cr.x, cr.y, cr.z));
          const float l_d = fg_perceptual_luma_cpu(float3(cd.x, cd.y, cd.z));
          const float l_u = fg_perceptual_luma_cpu(float3(cu.x, cu.y, cu.z));
          const float edge_mag = std::sqrt((l_r - l_l) * (l_r - l_l) + (l_u - l_d) * (l_u - l_d));
          const float ew = 0.22f + 0.78f * math::clamp(edge_mag * 2.5f, 0.0f, 1.0f);
          const float edge_div = std::max(0.45f, grain_size * 0.9f * px_scale);
          const float2 n_edge(fg_value_noise_cpu(px / edge_div + float2(17.1f, 3.7f), seed_val),
                              fg_value_noise_cpu(px / edge_div + float2(53.4f, 91.2f), seed_val));
          disp_px += n_edge * ew * (edge_tear * 1.9f * px_scale);
        }

        if (scan_tear > 1e-4f) {
          const float2 rot_px(px.x * ca + px.y * sa, -px.x * sa + px.y * ca);
          const float along_div = std::max(1.0f, grain_size * 4.2f * px_scale);
          const float perp_div = std::max(0.45f, grain_size * 0.85f * px_scale);
          const float mid_div = std::max(0.8f, grain_size * 2.2f * px_scale);
          const float n_along = fg_value_noise_cpu(
              float2(rot_px.x / along_div, rot_px.y / perp_div) + float2(12.3f, 45.6f), seed_val);
          const float n_perp = fg_value_noise_cpu(
              float2(rot_px.x / mid_div, rot_px.y / perp_div) + float2(78.9f, 11.4f), seed_val);
          const float2 scan_local(n_along * scan_tear * 2.4f * px_scale,
                                  n_perp * scan_tear * 0.75f * px_scale);
          disp_px += float2(scan_local.x * ca - scan_local.y * sa,
                            scan_local.x * sa + scan_local.y * ca);
        }
      }

      float4 torn_color = orig_color;
      const float2 fcoord(float(texel.x), float(texel.y));
      if (edge_tear > 1e-4f || scan_tear > 1e-4f || rgb_split > 1e-4f) {
        const float2 base_pos = fcoord + disp_px;
        if (rgb_split > 1e-4f) {
          const float2 sp(rgb_split * 1.4f * px_scale, rgb_split * 0.6f * px_scale);
          const float2 sp_px(sp.x * ca - sp.y * sa, sp.x * sa + sp.y * ca);
          const float4 c_r = fg_sample_bilinear_cpu(input_image, base_pos + sp_px, size);
          const float4 c_g = fg_sample_bilinear_cpu(input_image, base_pos, size);
          const float4 c_b = fg_sample_bilinear_cpu(input_image, base_pos - sp_px, size);
          torn_color = float4(c_r.x, c_g.y, c_b.z, c_g.w);
        }
        else {
          torn_color = fg_sample_bilinear_cpu(input_image, base_pos, size);
        }
      }

      float3 lin_rgb(std::max(torn_color.x, 0.0f),
                     std::max(torn_color.y, 0.0f),
                     std::max(torn_color.z, 0.0f));
      float3 grain_delta_vis(0.0f);

      if (strength > 1e-4f) {
        const float fine_div = std::max(0.45f, grain_size * 0.65f * px_scale);
        const float clump_div = std::max(0.80f, grain_size * 1.95f * px_scale);
        const float fine = fg_value_noise_cpu(px / fine_div + float2(3.1f, 7.9f), seed_val);
        const float clump = fg_value_noise_cpu(px / clump_div + float2(41.2f, 19.8f), seed_val);
        const float luma_g = fine * (1.0f - 0.5f * clumpiness) + clump * (0.5f * clumpiness + 0.15f);

        float3 grain_vec(luma_g);
        if (chroma > 1e-4f) {
          const float dye_div = std::max(0.60f, grain_size * 1.4f * px_scale);
          const float3 c_noise(fg_value_noise_cpu(px / dye_div + float2(11.0f, 23.0f), seed_val),
                               fg_value_noise_cpu(px / dye_div + float2(67.0f, 89.0f), seed_val),
                               fg_value_noise_cpu(px / dye_div + float2(101.0f, 37.0f), seed_val));
          grain_vec = math::interpolate(grain_vec, c_noise, chroma * 0.65f);
        }

        const float3 hdr_excess(std::max(lin_rgb.x - 1.0f, 0.0f),
                                std::max(lin_rgb.y - 1.0f, 0.0f),
                                std::max(lin_rgb.z - 1.0f, 0.0f));
        const float3 c_disp = fg_linear_to_srgb_cpu(
            float3(std::min(lin_rgb.x, 1.0f), std::min(lin_rgb.y, 1.0f), std::min(lin_rgb.z, 1.0f)));

        const float lum = math::clamp(
            math::dot(c_disp, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f, 1.0f);
        const float resp = (1.0f - lum) * (1.0f - lum) * shadows +
                           4.0f * lum * (1.0f - lum) * midtones + (lum * lum) * highlights;
        const float3 soft_mask(1.0f - (2.0f * c_disp.x - 1.0f) * (2.0f * c_disp.x - 1.0f),
                               1.0f - (2.0f * c_disp.y - 1.0f) * (2.0f * c_disp.y - 1.0f),
                               1.0f - (2.0f * c_disp.z - 1.0f) * (2.0f * c_disp.z - 1.0f));
        const float3 grain_delta(
            grain_vec.x * resp * (strength * 0.095f) * (0.35f + 0.65f * soft_mask.x),
            grain_vec.y * resp * (strength * 0.095f) * (0.35f + 0.65f * soft_mask.y),
            grain_vec.z * resp * (strength * 0.095f) * (0.35f + 0.65f * soft_mask.z));
        grain_delta_vis = grain_delta;

        const float3 c_grained_disp(math::clamp(c_disp.x + grain_delta.x, 0.0f, 1.0f),
                                    math::clamp(c_disp.y + grain_delta.y, 0.0f, 1.0f),
                                    math::clamp(c_disp.z + grain_delta.z, 0.0f, 1.0f));
        const float3 srgb_lin = fg_srgb_to_linear_cpu(c_grained_disp);
        const float3 hdr_mod(
            std::max(0.0f, 1.0f + grain_vec.x * (highlights * strength * 0.045f)),
            std::max(0.0f, 1.0f + grain_vec.y * (highlights * strength * 0.045f)),
            std::max(0.0f, 1.0f + grain_vec.z * (highlights * strength * 0.045f)));
        lin_rgb = float3(srgb_lin.x + hdr_excess.x * hdr_mod.x,
                         srgb_lin.y + hdr_excess.y * hdr_mod.y,
                         srgb_lin.z + hdr_excess.z * hdr_mod.z);
      }

      if (need_image) {
        const float3 out_rgb = math::interpolate(
            float3(orig_color.x, orig_color.y, orig_color.z), lin_rgb, fac);
        output_image.store_pixel(texel, Color(out_rgb.x, out_rgb.y, out_rgb.z, orig_color.w));
      }
      if (need_grain) {
        const float3 grain_vis(math::clamp(0.5f + grain_delta_vis.x * 2.5f * fac, 0.0f, 1.0f),
                               math::clamp(0.5f + grain_delta_vis.y * 2.5f * fac, 0.0f, 1.0f),
                               math::clamp(0.5f + grain_delta_vis.z * 2.5f * fac, 0.0f, 1.0f));
        grain_output.store_pixel(texel, Color(grain_vis.x, grain_vis.y, grain_vis.z, 1.0f));
      }
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FilmGrainOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeFilmGrain"_ustr);
  ntype.ui_name = "Gemini 胶片颗粒";
  ntype.ui_description = "模拟真实电影胶片银盐颗粒与边缘咬蚀/定向走片双重微撕裂效果，内置多款经典胶片与电影机预设";
  ntype.enum_name_legacy = "FILM_GRAIN";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.default_width = bke::NodeWidth::_220;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_film_grain_cc
