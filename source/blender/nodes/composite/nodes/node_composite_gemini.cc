/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_filter.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_main.hh"
#include "BKE_node_runtime.hh"
#include "BKE_text.h"

#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_text_types.h"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_algorithm_convolve.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

namespace blender::nodes::node_composite_gemini_cc {

using namespace blender::compositor;

static constexpr float GEMINI_PI = 3.14159265358979323846f;

static void node_gemini_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  layout.op("node.gemini_expose_glsl", "暴露 GLSL 代码", ICON_TEXT);
}

/* --------------------------------------------------------------------
 * Socket Preset Sync Helpers (Bidirectional: Preset -> Params & Params -> Custom)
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

static bool match_sock_menu(bNode *node, const char *id, const int val)
{
  return get_sock_menu(node, id) == val;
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

static void set_sock_bool(bNode *node, const char *id, const bool val)
{
  if (bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id))) {
    sock->default_value_typed<bNodeSocketValueBoolean>()->value = val ? 1 : 0;
  }
}

static bool match_sock_bool(bNode *node, const char *id, const bool val)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id));
  if (!sock) {
    return true;
  }
  return (sock->default_value_typed<bNodeSocketValueBoolean>()->value != 0) == val;
}

static void set_sock_color(bNode *node, const char *id, const float4 &val)
{
  if (bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id))) {
    copy_v4_v4(sock->default_value_typed<bNodeSocketValueRGBA>()->value, &val.x);
  }
}

static bool match_sock_color(bNode *node, const char *id, const float4 &val)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, UString(id));
  if (!sock) {
    return true;
  }
  const float *c = sock->default_value_typed<bNodeSocketValueRGBA>()->value;
  return std::abs(c[0] - val.x) < 1e-4f && std::abs(c[1] - val.y) < 1e-4f &&
         std::abs(c[2] - val.z) < 1e-4f && std::abs(c[3] - val.w) < 1e-4f;
}

template<typename ApplyFn, typename MatchFn>
static void gemini_sync_preset(bNode *node, ApplyFn &&apply_fn, MatchFn &&match_fn)
{
  const int cur_preset = get_sock_menu(node, "Preset");
  const int last_preset = int(node->custom1);

  if (cur_preset != last_preset) {
    if (cur_preset != 0) {
      apply_fn(cur_preset);
    }
    node->custom1 = int16_t(cur_preset);
  }
  else if (cur_preset != 0) {
    if (!match_fn(cur_preset)) {
      set_sock_menu(node, "Preset", 0);
      node->custom1 = 0;
    }
  }
}

static void gemini_node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Force initial preset application on first update. */
  node->custom1 = -1;
}

/* --------------------------------------------------------------------
 * Shared CPU / GPU Math & Dispatch Helpers
 * -------------------------------------------------------------------- */

static float gemini_luma(const float3 &c)
{
  return math::dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

static float gemini_fract(const float x)
{
  return x - std::floor(x);
}

static float2 gemini_fract(const float2 &v)
{
  return float2(gemini_fract(v.x), gemini_fract(v.y));
}

static float3 gemini_fract(const float3 &v)
{
  return float3(gemini_fract(v.x), gemini_fract(v.y), gemini_fract(v.z));
}

static float gemini_smoothstep(const float edge0, const float edge1, const float x)
{
  const float denom = edge1 - edge0;
  if (std::abs(denom) < 1e-6f) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = math::clamp((x - edge0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

static float gemini_hash12(const float2 &p)
{
  float3 p3 = gemini_fract(float3(p.x, p.y, p.x) * 0.1031f);
  const float d = math::dot(p3, float3(p3.y + 33.33f, p3.z + 33.33f, p3.x + 33.33f));
  p3 += float3(d);
  return gemini_fract((p3.x + p3.y) * p3.z);
}

static float gemini_noise2d(const float2 &p)
{
  const float2 i = float2(std::floor(p.x), std::floor(p.y));
  const float2 f = gemini_fract(p);
  const float2 u = f * f * (float2(3.0f) - 2.0f * f);
  const float a = gemini_hash12(i + float2(0.0f, 0.0f));
  const float b = gemini_hash12(i + float2(1.0f, 0.0f));
  const float c = gemini_hash12(i + float2(0.0f, 1.0f));
  const float d = gemini_hash12(i + float2(1.0f, 1.0f));
  return math::interpolate(math::interpolate(a, b, u.x), math::interpolate(c, d, u.x), u.y);
}

static float4 gemini_load_clamped(const Result &res, const int2 &texel)
{
  if (!res.is_allocated()) {
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  if (res.is_single_value()) {
    if (res.type() == ResultType::Color) {
      return float4(res.get_single_value<Color>());
    }
    if (res.type() == ResultType::Float3) {
      const float3 v = res.get_single_value<float3>();
      return float4(v.x, v.y, v.z, 1.0f);
    }
    if (res.type() == ResultType::Float) {
      const float v = res.get_single_value<float>();
      return float4(v, v, v, 1.0f);
    }
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  const int2 size = res.domain().data_size;
  const int2 p = math::clamp(texel, int2(0), math::max(int2(0), size - int2(1)));
  if (res.type() == ResultType::Color) {
    return float4(res.load_pixel<Color>(p));
  }
  if (res.type() == ResultType::Float3) {
    const float3 v = res.load_pixel<float3>(p);
    return float4(v.x, v.y, v.z, 1.0f);
  }
  if (res.type() == ResultType::Float) {
    const float v = res.load_pixel<float>(p);
    return float4(v, v, v, 1.0f);
  }
  return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static float4 gemini_sample_bicubic_cpu(const Result &tx, const float2 &uv, const int2 &size)
{
  const float2 fsize = float2(size);
  const float2 coord = uv * fsize - float2(0.5f);
  const float2 base = float2(std::floor(coord.x), std::floor(coord.y));
  const float2 f = coord - base;
  const float2 f2 = f * f;
  const float2 f3 = f2 * f;

  const float2 w0 = -0.5f * f3 + f2 - 0.5f * f;
  const float2 w1 = 1.5f * f3 - 2.5f * f2 + float2(1.0f);
  const float2 w2 = -1.5f * f3 + 2.0f * f2 + 0.5f * f;
  const float2 w3 = 0.5f * f3 - 0.5f * f2;

  const float wx[4] = {w0.x, w1.x, w2.x, w3.x};
  const float wy[4] = {w0.y, w1.y, w2.y, w3.y};

  float4 sum = float4(0.0f);
  const int2 ibase = int2(int(base.x), int(base.y));
  for (int jy = -1; jy <= 2; jy++) {
    for (int ix = -1; ix <= 2; ix++) {
      sum += gemini_load_clamped(tx, ibase + int2(ix, jy)) * (wx[ix + 1] * wy[jy + 1]);
    }
  }
  return math::max(sum, float4(0.0f));
}

static float3 gemini_pow3(const float3 &base, const float3 &exponent)
{
  return float3(std::pow(math::max(base.x, 0.0f), exponent.x),
                std::pow(math::max(base.y, 0.0f), exponent.y),
                std::pow(math::max(base.z, 0.0f), exponent.z));
}

static float3 gemini_spectrum_weight(const float t)
{
  const float r = gemini_smoothstep(0.35f, 0.72f, t) +
                  0.28f * std::exp(-((t - 0.08f) * (t - 0.08f)) / 0.012f);
  const float g = std::exp(-((t - 0.45f) * (t - 0.45f)) / 0.045f);
  const float b = std::exp(-((t - 0.16f) * (t - 0.16f)) / 0.032f);
  return float3(r, g, b);
}

static float3 gemini_procedural_lens_dirt_cpu(const float2 &uv, const float scale, const int dirt_type)
{
  const float2 p = (uv - float2(0.5f)) * scale;
  const float r = math::length(uv - float2(0.5f)) * 1.4142f;

  const float dust = std::pow(gemini_noise2d(p * 42.0f), 4.0f) * 0.85f +
                     std::pow(gemini_noise2d(p * 115.0f), 6.0f) * 1.25f;
  const float2 grid1 = gemini_fract(p * 9.5f) - float2(0.5f);
  const float2 id1 = float2(std::floor(p.x * 9.5f), std::floor(p.y * 9.5f));
  const float rnd = gemini_hash12(id1);
  const float bokeh_spot = gemini_smoothstep(0.32f * rnd, 0.18f * rnd, math::length(grid1)) *
                           ((rnd >= 0.55f) ? 1.0f : 0.0f);

  float pattern = dust + bokeh_spot * 0.75f;
  if (dirt_type == 1) {
    const float2 fp_c = p * 3.2f + float2(0.35f, -0.2f);
    const float whorl = 0.5f + 0.5f * std::sin(math::length(fp_c) * 95.0f +
                                               gemini_noise2d(fp_c * 4.0f) * 6.0f);
    const float mask = gemini_smoothstep(0.65f, 0.15f, math::length(fp_c)) *
                       gemini_noise2d(p * 6.0f);
    pattern = dust * 0.5f + whorl * mask * 1.35f;
  }
  else if (dirt_type == 2) {
    const float2 drop_uv = gemini_fract(p * 7.0f) - float2(0.5f);
    const float2 drop_id = float2(std::floor(p.x * 7.0f), std::floor(p.y * 7.0f));
    const float drnd = gemini_hash12(drop_id + float2(17.0f));
    const float d_len = math::length(drop_uv);
    const float ring = gemini_smoothstep(0.36f * drnd, 0.28f * drnd, d_len) *
                       gemini_smoothstep(0.14f * drnd, 0.26f * drnd, d_len);
    pattern = dust * 0.35f + ring * ((drnd >= 0.35f) ? 1.6f : 0.0f);
  }
  else if (dirt_type == 3) {
    const float scr1 = std::pow(
        gemini_noise2d(float2(p.x * 95.0f + p.y * 12.0f, p.y * 3.5f)), 8.0f);
    const float scr2 = std::pow(
        gemini_noise2d(float2(p.x * 4.0f, p.y * 85.0f - p.x * 15.0f)), 8.0f);
    pattern = dust * 0.6f + (scr1 + scr2) * 1.45f;
  }
  return float3(math::clamp(pattern, 0.0f, 2.0f)) * (0.7f + 0.3f * r);
}

static float4 eval_gemini_uber_pixel_cpu(const int2 &texel,
                                         const int2 &size,
                                         const int gemini_mode,
                                         const int gemini_preset,
                                         const float4 &params0,
                                         const float4 &params1,
                                         const float4 &params2,
                                         const float4 &params3,
                                         const float4 &params4,
                                         const float4 &params5,
                                         const Result &input_tx,
                                         const Result *aux1_ptr,
                                         const Result *aux2_ptr,
                                         const Result *aux3_ptr,
                                         const Result *aux4_ptr)
{
  const Result &aux1_tx = aux1_ptr ? *aux1_ptr : input_tx;
  const Result &aux2_tx = aux2_ptr ? *aux2_ptr : input_tx;
  const Result &aux3_tx = aux3_ptr ? *aux3_ptr : input_tx;
  const Result &aux4_tx = aux4_ptr ? *aux4_ptr : input_tx;

  if (gemini_mode == 1) {
    const float strength = params0.x;
    const float radius = math::max(params0.y, 0.5f);
    const float clamp_halo = math::clamp(params0.z, 0.0f, 1.0f);
    const float noise_thr = math::max(params0.w, 0.0f);
    const int algo_mode = int(std::round(params1.x));

    const float4 center = gemini_load_clamped(input_tx, texel);
    const int step1 = math::max(1, int(std::round(radius)));
    const int step2 = math::max(2, int(std::round(radius * 2.0f)));

    const float3 n = gemini_load_clamped(input_tx, texel + int2(0, step1)).xyz();
    const float3 s = gemini_load_clamped(input_tx, texel + int2(0, -step1)).xyz();
    const float3 e = gemini_load_clamped(input_tx, texel + int2(step1, 0)).xyz();
    const float3 w = gemini_load_clamped(input_tx, texel + int2(-step1, 0)).xyz();

    const float3 ne = gemini_load_clamped(input_tx, texel + int2(step1, step1)).xyz();
    const float3 nw = gemini_load_clamped(input_tx, texel + int2(-step1, step1)).xyz();
    const float3 se = gemini_load_clamped(input_tx, texel + int2(step1, -step1)).xyz();
    const float3 sw = gemini_load_clamped(input_tx, texel + int2(-step1, -step1)).xyz();

    const float3 min_ring = math::min(math::min(n, s), math::min(e, w));
    const float3 max_ring = math::max(math::max(n, s), math::max(e, w));
    const float3 min_all = math::min(min_ring, center.xyz());
    const float3 max_all = math::max(max_ring, center.xyz());

    const float local_contrast = gemini_luma(max_all - min_all);
    const float noise_gate = gemini_smoothstep(noise_thr * 0.5f, noise_thr + 1e-4f, local_contrast);

    const float3 blur_fine = (n + s + e + w) * 0.15f + (ne + nw + se + sw) * 0.10f;
    const float3 detail_fine = center.xyz() - blur_fine;

    float3 out_rgb = center.xyz();
    if (algo_mode == 0) {
      const float luma_c = gemini_luma(center.xyz());
      const float luma_min = gemini_luma(min_ring);
      const float luma_max = gemini_luma(max_ring);
      const float adaptive = 1.0f -
                             math::clamp((luma_max - luma_min) / math::max(luma_max + 0.05f, 1e-4f),
                                         0.0f,
                                         0.9f);
      const float highlight_protect = 1.0f / (1.0f + math::max(luma_c - 1.0f, 0.0f) * 2.0f);
      out_rgb = center.xyz() +
                detail_fine * (strength * 1.65f * adaptive * highlight_protect * noise_gate);
    }
    else if (algo_mode == 1) {
      const float3 n2 = gemini_load_clamped(input_tx, texel + int2(0, step2)).xyz();
      const float3 s2 = gemini_load_clamped(input_tx, texel + int2(0, -step2)).xyz();
      const float3 e2 = gemini_load_clamped(input_tx, texel + int2(step2, 0)).xyz();
      const float3 w2 = gemini_load_clamped(input_tx, texel + int2(-step2, 0)).xyz();
      const float3 blur_med = (n2 + s2 + e2 + w2) * 0.25f;
      const float3 detail_med = blur_fine - blur_med;
      out_rgb = center.xyz() + (detail_fine * 1.35f + detail_med * 0.85f) * (strength * noise_gate);
    }
    else if (algo_mode == 2) {
      const float3 ratio1 = center.xyz() / math::max(blur_fine, float3(1e-4f));
      const float3 deconv = center.xyz() *
                            math::interpolate(
                                float3(1.0f), math::clamp(ratio1, float3(0.4f), float3(2.5f)), 0.75f);
      out_rgb = math::interpolate(center.xyz(), deconv + detail_fine * 0.55f, strength * noise_gate);
    }
    else {
      const float luma_c = gemini_luma(center.xyz());
      const float luma_blur = gemini_luma(blur_fine);
      const float luma_diff = (luma_c - luma_blur) * strength * 1.5f * noise_gate;
      const float new_luma = math::max(0.0f, luma_c + luma_diff);
      out_rgb = center.xyz() * (new_luma / math::max(luma_c, 1e-4f));
    }

    const float3 expand = (max_all - min_all) * (1.0f - clamp_halo * 0.85f) + float3(0.02f);
    out_rgb = math::clamp(out_rgb, min_all - expand, max_all + expand);
    return float4(math::max(out_rgb, float3(0.0f)), center.w);
  }

  if (gemini_mode == 2) {
    const float strength = math::clamp(params0.x, 0.0f, 1.0f);
    const float edge_preserve = math::clamp(params0.z, 0.0f, 1.0f);
    const float highlight_spread = math::max(params0.w, 0.0f);
    const float shadow_lift = math::clamp(params1.x, 0.0f, 0.5f);
    const int soften_mode = int(std::round(params1.y));
    const float highlight_thr = math::max(params1.z, 0.0f);

    const float4 center = gemini_load_clamped(input_tx, texel);
    const float3 fine_blur = gemini_load_clamped(aux1_tx, texel).xyz();
    const float3 wide_blur = gemini_load_clamped(aux2_tx, texel).xyz();

    const float3 c_perc = gemini_pow3(math::max(center.xyz(), float3(0.0f)), float3(0.45f));
    const float3 f_perc = gemini_pow3(math::max(fine_blur, float3(0.0f)), float3(0.45f));
    const float3 gx = gemini_pow3(
                          math::max(gemini_load_clamped(input_tx, texel + int2(1, 0)).xyz(),
                                    float3(0.0f)),
                          float3(0.45f)) -
                      gemini_pow3(
                          math::max(gemini_load_clamped(input_tx, texel + int2(-1, 0)).xyz(),
                                    float3(0.0f)),
                          float3(0.45f));
    const float3 gy = gemini_pow3(
                          math::max(gemini_load_clamped(input_tx, texel + int2(0, 1)).xyz(),
                                    float3(0.0f)),
                          float3(0.45f)) -
                      gemini_pow3(
                          math::max(gemini_load_clamped(input_tx, texel + int2(0, -1)).xyz(),
                                    float3(0.0f)),
                          float3(0.45f));
    const float grad = std::sqrt(math::dot(gx, gx) + math::dot(gy, gy));
    const float diff_fine = math::length(c_perc - f_perc);
    const float edge_energy = math::max(grad * 0.65f, diff_fine);
    const float edge_thr = math::interpolate(1.2f, 0.08f, edge_preserve);
    const float keep_sharp = gemini_smoothstep(edge_thr * 0.35f, edge_thr, edge_energy) *
                             edge_preserve;

    const float3 silky_base = math::interpolate(
        math::interpolate(fine_blur, wide_blur, 0.25f * (1.0f - edge_preserve)),
        center.xyz(),
        keep_sharp);

    float3 out_rgb = center.xyz();
    if (soften_mode == 0) {
      const float3 base_soft = math::interpolate(center.xyz(), silky_base, 0.65f);
      const float3 multi_bloom = fine_blur * 0.38f + wide_blur * 0.62f;
      float3 hi_bloom = math::max(multi_bloom - float3(highlight_thr), float3(0.0f)) *
                        (highlight_spread * 0.95f);
      hi_bloom *= float3(1.04f, 0.99f, 0.94f);
      const float3 lifted = base_soft +
                            float3(shadow_lift) *
                                (float3(1.0f) - math::clamp(base_soft, float3(0.0f), float3(1.0f)));
      out_rgb = math::interpolate(center.xyz(), lifted + hi_bloom, strength);
    }
    else if (soften_mode == 1) {
      const float3 multi_soft = math::interpolate(
          silky_base, wide_blur, (1.0f - edge_preserve) * 0.35f);
      const float3 hi_sheen = math::max(wide_blur - float3(highlight_thr + 0.15f), float3(0.0f)) *
                              (highlight_spread * 0.25f);
      out_rgb = math::interpolate(center.xyz(), multi_soft + hi_sheen, strength);
    }
    else {
      const float3 bright_sharp = silky_base * 1.12f;
      const float3 soft_lush = wide_blur * (1.0f + highlight_spread * 0.55f);
      float3 orton = float3(1.0f) -
                     (float3(1.0f) - math::clamp(bright_sharp, float3(0.0f), float3(1.0f))) *
                         (float3(1.0f) -
                          math::clamp(soft_lush, float3(0.0f), float3(1.0f)) * 0.70f);
      orton += math::max(soft_lush - float3(0.75f), float3(0.0f)) * 0.55f;
      out_rgb = math::interpolate(center.xyz(), orton, strength);
    }
    return float4(math::max(out_rgb, float3(0.0f)), center.w);
  }

  if (gemini_mode == 3) {
    const float strength = math::clamp(params0.x, 0.0f, 1.0f);
    const float detail_hallucination = math::max(params0.y, 0.0f);
    const float denoise_strength = math::clamp(params0.z, 0.0f, 1.0f);
    const float anti_ghost = math::clamp(params0.w, 0.0f, 1.0f);
    const bool has_albedo = params1.x > 0.5f;
    const bool has_normal = params1.y > 0.5f;
    const bool has_depth = params1.z > 0.5f;
    const bool has_local_blur = params1.w > 0.5f;
    const float relight_strength = math::max(params2.x, 0.0f);
    const float clarity_sss = math::max(params2.y, 0.0f);

    const float4 center = gemini_load_clamped(input_tx, texel);
    const float3 c_albedo = has_albedo ? gemini_load_clamped(aux1_tx, texel).xyz() : float3(1.0f);
    const float3 c_normal = has_normal ? gemini_load_clamped(aux2_tx, texel).xyz() :
                                         float3(0.0f, 0.0f, 1.0f);
    const float c_depth = has_depth ? gemini_load_clamped(aux3_tx, texel).x : 0.0f;
    const float3 local_blur = has_local_blur ? gemini_load_clamped(aux4_tx, texel).xyz() :
                                               center.xyz();

    const float3 s_r = gemini_load_clamped(input_tx, texel + int2(1, 0)).xyz();
    const float3 s_l = gemini_load_clamped(input_tx, texel + int2(-1, 0)).xyz();
    const float3 s_u = gemini_load_clamped(input_tx, texel + int2(0, 1)).xyz();
    const float3 s_d = gemini_load_clamped(input_tx, texel + int2(0, -1)).xyz();

    const float3 gx = (s_r - s_l) * 0.5f;
    const float3 gy = (s_u - s_d) * 0.5f;
    const float jxx = math::dot(gx, gx);
    const float jyy = math::dot(gy, gy);
    const float jxy = math::dot(gx, gy);

    float3 recon_sum = float3(0.0f);
    float w_sum = 0.0f;
    float3 m1 = float3(0.0f);
    float3 m2 = float3(0.0f);

    const float sigma_col = math::interpolate(0.32f, 0.08f, 1.0f - denoise_strength * 0.65f);

    for (int jy = -2; jy <= 2; jy++) {
      for (int ix = -2; ix <= 2; ix++) {
        const int2 p = texel + int2(ix, jy);
        const float3 s_col = gemini_load_clamped(input_tx, p).xyz();
        m1 += s_col;
        m2 += s_col * s_col;

        const float dist2 = float(ix * ix + jy * jy);
        const float w_spatial = std::exp(-dist2 / 3.8f);
        const float3 d_col = s_col - center.xyz();
        const float w_col = std::exp(-math::dot(d_col, d_col) /
                                     math::max(2.0f * sigma_col * sigma_col, 1e-5f));

        float w_aux = 1.0f;
        if (has_albedo) {
          const float3 d_alb = gemini_load_clamped(aux1_tx, p).xyz() - c_albedo;
          w_aux *= std::exp(-math::dot(d_alb, d_alb) / 0.025f);
        }
        if (has_normal) {
          const float3 d_nrm = gemini_load_clamped(aux2_tx, p).xyz() - c_normal;
          w_aux *= std::exp(-math::dot(d_nrm, d_nrm) / 0.04f);
        }
        if (has_depth) {
          const float d_dep = (gemini_load_clamped(aux3_tx, p).x - c_depth) /
                              math::max(std::abs(c_depth) + 0.1f, 1e-3f);
          w_aux *= std::exp(-(d_dep * d_dep) / 0.005f);
        }

        const float w = w_spatial * math::interpolate(1.0f, w_col * w_aux, denoise_strength);
        recon_sum += s_col * w;
        w_sum += w;
      }
    }

    float3 clean_rgb = recon_sum / math::max(w_sum, 1e-5f);
    clean_rgb = math::interpolate(center.xyz(), clean_rgb, denoise_strength * 0.85f);

    const float3 mean = m1 / 25.0f;
    const float3 var = math::max(m2 / 25.0f - mean * mean, float3(1e-6f));
    const float3 stddev = float3(std::sqrt(var.x), std::sqrt(var.y), std::sqrt(var.z));
    const float gamma_box = math::interpolate(3.5f, 1.35f, anti_ghost);
    clean_rgb = math::clamp(clean_rgb, mean - stddev * gamma_box, mean + stddev * gamma_box);

    const float3 blur3 = (s_r + s_l + s_u + s_d) * 0.25f;
    const float3 fine_detail = clean_rgb - blur3;
    const float3 mid_detail = clean_rgb - local_blur;
    const float coherence = math::clamp(
        (std::abs(jxx - jyy) + 2.0f * std::abs(jxy)) / (jxx + jyy + 0.0015f), 0.25f, 1.0f);
    float3 detail_boost = fine_detail * (1.15f * detail_hallucination * (0.45f + 0.55f * coherence)) +
                          mid_detail * (0.42f * detail_hallucination);
    if (has_albedo) {
      const float3 alb_lap = c_albedo * 4.0f -
                             (gemini_load_clamped(aux1_tx, texel + int2(1, 0)).xyz() +
                              gemini_load_clamped(aux1_tx, texel + int2(-1, 0)).xyz() +
                              gemini_load_clamped(aux1_tx, texel + int2(0, 1)).xyz() +
                              gemini_load_clamped(aux1_tx, texel + int2(0, -1)).xyz());
      detail_boost += alb_lap * math::max(gemini_luma(clean_rgb), 0.08f) *
                      (0.35f * detail_hallucination);
    }
    const float detail_limit = math::interpolate(0.65f, 0.28f, anti_ghost);
    const float dl_inv = 1.0f / math::max(detail_limit, 1e-4f);
    detail_boost = float3(detail_limit * std::tanh(detail_boost.x * dl_inv),
                          detail_limit * std::tanh(detail_boost.y * dl_inv),
                          detail_limit * std::tanh(detail_boost.z * dl_inv));

    const float luma_c = math::max(gemini_luma(clean_rgb), 1e-4f);
    const float luma_loc = math::max(gemini_luma(local_blur), 0.02f);
    const float local_ratio = math::clamp(luma_c / luma_loc, 0.25f, 3.0f);

    const float contact_ao = math::interpolate(
        1.0f,
        std::pow(math::clamp(local_ratio, 0.35f, 1.0f), 0.55f),
        math::clamp(relight_strength * 0.65f, 0.0f, 0.95f));
    const float spec_lift = 1.0f +
                            math::clamp(local_ratio - 1.0f, 0.0f, 1.2f) *
                                (0.28f * relight_strength);
    float relight_gain = contact_ao * spec_lift;

    if (has_normal) {
      const float3 n_avg = (gemini_load_clamped(aux2_tx, texel + int2(1, 0)).xyz() +
                            gemini_load_clamped(aux2_tx, texel + int2(-1, 0)).xyz() +
                            gemini_load_clamped(aux2_tx, texel + int2(0, 1)).xyz() +
                            gemini_load_clamped(aux2_tx, texel + int2(0, -1)).xyz()) *
                           0.25f;
      const float norm_curv = math::clamp(math::length(c_normal - n_avg) * 2.5f, 0.0f, 1.0f);
      relight_gain *= 1.0f + norm_curv * (0.18f * relight_strength) *
                                 (local_ratio >= 1.0f ? 1.0f : -0.7f);
    }

    const float3 relit_rgb = math::max(clean_rgb * relight_gain + detail_boost, float3(0.0f));

    const float3 hdr_excess = math::max(relit_rgb - float3(1.0f), float3(0.0f));
    const float3 base_ldr = math::clamp(relit_rgb, float3(0.0f), float3(1.0f));
    const float inv_gamma = 1.0f / 2.2f;
    const float3 perc(std::pow(base_ldr.x, inv_gamma),
                      std::pow(base_ldr.y, inv_gamma),
                      std::pow(base_ldr.z, inv_gamma));

    const float s_amt = math::clamp(clarity_sss * 0.28f, 0.0f, 0.45f);
    const float3 s_curve = perc - s_amt * perc * (float3(1.0f) - perc) *
                                      (float3(1.0f) - 2.0f * perc);

    const float p_luma = gemini_luma(perc);
    const float mid_mask = gemini_smoothstep(0.08f, 0.42f, p_luma) *
                           (1.0f - gemini_smoothstep(0.65f, 0.95f, p_luma));
    const float warmth = math::clamp((perc.x - perc.z) * 1.6f, 0.0f, 1.0f);
    const float3 sss_tint(1.06f, 1.015f, 0.965f);
    float3 graded_perc = math::interpolate(
        s_curve,
        s_curve * sss_tint,
        mid_mask * (0.25f + 0.55f * warmth) * math::clamp(clarity_sss * 0.55f, 0.0f, 0.85f));

    const float g_luma = gemini_luma(graded_perc);
    graded_perc = math::interpolate(
        float3(g_luma), graded_perc, 1.0f + math::clamp(clarity_sss * 0.14f, 0.0f, 0.28f));

    const float3 gp_clamped = math::clamp(graded_perc, float3(0.0f), float3(1.0f));
    const float3 dlss_out = float3(std::pow(gp_clamped.x, 2.2f),
                                   std::pow(gp_clamped.y, 2.2f),
                                   std::pow(gp_clamped.z, 2.2f)) +
                            hdr_excess * (1.0f + 0.08f * relight_strength);
    const float3 final_rgb = math::interpolate(
        center.xyz(), math::max(dlss_out, float3(0.0f)), strength);
    return float4(final_rgb, center.w);
  }

  if (gemini_mode == 40) {
    const float threshold = math::max(params0.x, 0.0f);
    const float knee = math::max(params0.y * threshold + 1e-4f, 1e-4f);
    const float4 col = gemini_load_clamped(input_tx, texel);
    const float br = math::max(math::max(col.x, col.y), col.z);
    float soft = math::clamp(br - threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee + 1e-5f);
    const float contrib = math::max(soft, br - threshold) / math::max(br, 1e-4f);
    return float4(math::max(col.xyz() * contrib, float3(0.0f)), col.w);
  }

  if (gemini_mode == 41) {
    const float intensity = math::max(params0.x, 0.0f);
    const float star_strength = math::max(params0.y, 0.0f);
    const float halation_strength = math::max(params0.z, 0.0f);
    const int output_selector = int(std::round(params0.w));
    const float3 tint = params1.xyz();

    const float dispersion = math::clamp(params2.x, 0.0f, 2.0f);
    const float dirt_strength = math::max(params2.y, 0.0f);
    const float dirt_scale = math::max(params2.z, 0.1f);
    const int dirt_type = int(std::round(params2.w));
    const bool has_dirt_tex = params3.x > 0.5f;

    const float2 fsize = float2(size);
    const float2 uv = (float2(texel) + float2(0.5f)) / fsize;
    const float2 radial = uv - float2(0.5f);

    const float4 base_col = gemini_load_clamped(input_tx, texel);
    float3 wide_bloom = gemini_load_clamped(aux1_tx, texel).xyz();
    const float3 halation_blur = gemini_load_clamped(aux2_tx, texel).xyz();
    float3 starburst_col = gemini_load_clamped(aux3_tx, texel).xyz();

    if (dispersion > 1e-4f) {
      const float disp_shift = dispersion * 0.032f;
      const float2 uv_r = math::clamp(uv + radial * disp_shift, float2(0.001f), float2(0.999f));
      const float2 uv_b = math::clamp(
          uv - radial * (disp_shift * 1.15f), float2(0.001f), float2(0.999f));
      const float3 bloom_r = gemini_sample_bicubic_cpu(aux1_tx, uv_r, size).xyz();
      const float3 bloom_b = gemini_sample_bicubic_cpu(aux1_tx, uv_b, size).xyz();
      wide_bloom = float3(bloom_r.x, wide_bloom.y, bloom_b.z);

      if (star_strength > 1e-4f) {
        const float3 star_r = gemini_sample_bicubic_cpu(aux3_tx, uv_r, size).xyz();
        const float3 star_b = gemini_sample_bicubic_cpu(aux3_tx, uv_b, size).xyz();
        starburst_col = float3(star_r.x, starburst_col.y, star_b.z);
      }
    }

    float3 dirt_rgb = float3(0.0f);
    if (dirt_strength > 1e-4f) {
      float3 dirt_tex = gemini_procedural_lens_dirt_cpu(uv, dirt_scale, dirt_type);
      if (has_dirt_tex && aux4_tx.is_allocated()) {
        const float3 ext_dirt =
            gemini_sample_bicubic_cpu(aux4_tx, uv, aux4_tx.domain().data_size).xyz();
        dirt_tex = (dirt_type == 4) ? ext_dirt : math::interpolate(dirt_tex, ext_dirt, 0.75f);
      }
      dirt_rgb = wide_bloom * dirt_tex * (dirt_strength * 1.35f);
    }

    const float3 halation_rgb = halation_blur * float3(1.0f, 0.22f, 0.05f) *
                                (halation_strength * 1.15f);
    const float3 bloom_rgb = wide_bloom * tint * intensity;
    const float3 star_rgb = starburst_col * math::interpolate(tint, float3(1.0f), 0.35f) *
                            star_strength;

    const float3 total_glow = math::max(bloom_rgb + halation_rgb + star_rgb + dirt_rgb,
                                        float3(0.0f));
    if (output_selector == 1) {
      return float4(total_glow, 1.0f);
    }
    return float4(base_col.xyz() + total_glow, base_col.w);
  }

  if (gemini_mode == 5) {
    const float dispersion = params0.x;
    const float angle_rad = params0.y;
    const float radial_mix = math::clamp(params0.z, 0.0f, 1.0f);
    const float spec_gamma = math::max(params0.w, 0.2f);
    const bool has_disp_map = params1.x > 0.5f;
    const float cauchy_scale = math::max(params1.y, 0.1f);
    const float anamorphic_horiz = math::clamp(params1.z, 0.0f, 1.0f);

    const float2 fsize = float2(size);
    const float2 uv = (float2(texel) + float2(0.5f)) / fsize;
    const float2 centered = uv - float2(0.5f);

    const float2 radial_dir = math::interpolate(
        centered, float2(centered.x * 1.6f, centered.y * 0.25f), anamorphic_horiz);
    const float2 prism_dir = float2(std::cos(angle_rad), std::sin(angle_rad)) * 0.35f;
    float2 disp_vec = math::interpolate(prism_dir, radial_dir, radial_mix);

    if (has_disp_map) {
      const float3 dmap = gemini_load_clamped(aux1_tx, texel).xyz();
      disp_vec += (float2(dmap.x, dmap.y) - float2(0.5f)) * 0.8f;
    }

    float3 accum_rgb = float3(0.0f);
    float3 weight_sum = float3(0.0f);
    float alpha_sum = 0.0f;

    constexpr int NUM_BANDS = 12;
    for (int i = 0; i < NUM_BANDS; i++) {
      const float t = (float(i) + 0.5f) / float(NUM_BANDS);
      const float lambda_um = math::interpolate(0.38f, 0.72f, t);
      const float cauchy_delta = (1.0f / (lambda_um * lambda_um) - 1.0f / (0.55f * 0.55f)) *
                                 0.018f * cauchy_scale;
      const float2 sample_uv = math::clamp(
          uv + disp_vec * (dispersion * cauchy_delta), float2(0.001f), float2(0.999f));

      const float4 s_col = gemini_sample_bicubic_cpu(input_tx, sample_uv, size);
      const float3 w_spec = gemini_pow3(math::max(gemini_spectrum_weight(t), float3(1e-4f)),
                                        float3(spec_gamma));

      accum_rgb += s_col.xyz() * w_spec;
      weight_sum += w_spec;
      alpha_sum += s_col.w;
    }
    const float3 final_rgb = accum_rgb / math::max(weight_sum, float3(1e-5f));
    return float4(math::max(final_rgb, float3(0.0f)), alpha_sum / float(NUM_BANDS));
  }

  if (gemini_mode == 6) {
    const float lateral_ca = params0.x;
    const float axial_ca = math::max(params0.y, 0.0f);
    const float axial_thr = math::max(params0.z, 0.0f);
    const float edge_falloff = math::max(params0.w, 0.5f);

    const float shift_r = params1.x;
    const float shift_g = params1.y;
    const float shift_b = params1.z;
    const float anamorphic_mix = math::clamp(params1.w, 0.0f, 1.0f);
    const float3 fringe_tint = params2.xyz();

    const float2 fsize = float2(size);
    const float2 uv = (float2(texel) + float2(0.5f)) / fsize;
    const float2 centered = uv - float2(0.5f);
    const float r = math::length(centered) * 1.41421356f;
    const float falloff = std::pow(math::max(r, 1e-4f), edge_falloff);

    const float lat_scale = 0.035f * lateral_ca * falloff;
    const float2 dir = math::interpolate(
        centered, float2(centered.x * 1.55f, centered.y * 0.22f), anamorphic_mix);

    const float2 uv_r = math::clamp(uv + dir * (lat_scale * shift_r), float2(0.0f), float2(1.0f));
    const float2 uv_g = math::clamp(uv + dir * (lat_scale * shift_g), float2(0.0f), float2(1.0f));
    const float2 uv_b = math::clamp(uv + dir * (lat_scale * shift_b), float2(0.0f), float2(1.0f));

    const float4 col_r = (std::abs(shift_r) > 1e-4f) ? gemini_sample_bicubic_cpu(input_tx, uv_r, size) :
                                                       gemini_load_clamped(input_tx, texel);
    const float4 col_g = (std::abs(shift_g) > 1e-4f) ? gemini_sample_bicubic_cpu(input_tx, uv_g, size) :
                                                       gemini_load_clamped(input_tx, texel);
    const float4 col_b = (std::abs(shift_b) > 1e-4f) ? gemini_sample_bicubic_cpu(input_tx, uv_b, size) :
                                                       gemini_load_clamped(input_tx, texel);

    float3 out_rgb = float3(col_r.x, col_g.y, col_b.z);
    if (axial_ca > 1e-4f) {
      const float3 defocus_hi = gemini_load_clamped(aux1_tx, texel).xyz();
      const float3 edge_diff = math::max(defocus_hi - out_rgb, float3(0.0f));
      const float hi_mask = gemini_smoothstep(
          axial_thr * 0.4f, axial_thr + 0.2f, gemini_luma(defocus_hi));
      out_rgb += edge_diff * fringe_tint * (axial_ca * 1.4f * hi_mask);
    }
    return float4(math::max(out_rgb, float3(0.0f)), col_g.w);
  }

  if (gemini_mode == 7) {
    const float exposure = params0.y;
    const float temp = params0.z * 0.0035f;
    const float tint = params0.w * 0.0035f;

    const float contrast = math::max(params1.x, 0.0f);
    const float pivot = math::clamp(params1.y, 0.05f, 0.95f);

    const float3 lift = (params2.xyz() - float3(0.5f)) * 0.8f;
    const float midtone_detail = params2.w;

    const float3 gamma_wh = math::max(float3(1.0f) + (params3.xyz() - float3(0.5f)) * 1.4f,
                                      float3(0.1f));
    const float color_boost = params3.w;

    const float3 gain = math::max(params4.xyz() * 2.0f, float3(0.0f));
    const float saturation = math::max(params4.w, 0.0f);
    const float3 offset = (params5.xyz() - float3(0.5f)) * 0.5f;

    const float4 center = gemini_load_clamped(input_tx, texel);
    const float exp_scale = std::exp2(exposure);
    float3 rgb = center.xyz() * exp_scale;
    rgb *= float3(1.0f + temp, 1.0f - tint * 0.5f, 1.0f - temp);
    rgb = math::max(rgb, float3(0.0f));

    if (std::abs(midtone_detail) > 1e-4f) {
      const float3 n = gemini_load_clamped(input_tx, texel + int2(0, 2)).xyz() * exp_scale;
      const float3 s = gemini_load_clamped(input_tx, texel + int2(0, -2)).xyz() * exp_scale;
      const float3 e = gemini_load_clamped(input_tx, texel + int2(2, 0)).xyz() * exp_scale;
      const float3 w = gemini_load_clamped(input_tx, texel + int2(-2, 0)).xyz() * exp_scale;
      const float3 detail = rgb - (n + s + e + w) * 0.25f;
      const float luma = math::clamp(gemini_luma(rgb), 0.0f, 1.0f);
      const float mid_mask = 4.0f * luma * (1.0f - luma);
      rgb = math::max(rgb + detail * (midtone_detail * 1.4f * mid_mask), float3(0.0f));
    }

    rgb = rgb * gain + lift * (float3(1.0f) - math::clamp(rgb, float3(0.0f), float3(1.0f))) +
          offset;
    rgb = gemini_pow3(math::max(rgb, float3(0.0f)), float3(1.0f) / gamma_wh);

    if (std::abs(contrast - 1.0f) > 1e-4f) {
      rgb = float3(pivot) *
            gemini_pow3(math::max(rgb / pivot, float3(1e-5f)), float3(contrast));
    }

    const float cur_luma = gemini_luma(rgb);
    const float max_c = math::max(math::max(rgb.x, rgb.y), rgb.z);
    const float min_c = math::min(math::min(rgb.x, rgb.y), rgb.z);
    const float cur_sat = (max_c - min_c) / math::max(max_c, 1e-4f);
    const float skin_prox = math::clamp((rgb.x - rgb.y) * 2.5f, 0.0f, 1.0f) *
                            math::clamp((rgb.y - rgb.z) * 2.5f, 0.0f, 1.0f);
    const float boost_factor = 1.0f + color_boost * (1.0f - cur_sat) * (1.0f - 0.55f * skin_prox);
    const float total_sat = math::max(0.0f, saturation * boost_factor);
    rgb = math::interpolate(float3(cur_luma), rgb, total_sat);

    return float4(math::max(rgb, float3(0.0f)), center.w);
  }

  if (gemini_mode == 8 || gemini_mode == 80) {
    const bool mask_only = (gemini_mode == 80);
    const float intensity = math::max(params0.x, 0.0f);
    const float threshold = math::max(params0.y, 0.0f);
    const float dirt_scale = math::max(params0.z, 0.1f);
    const float edge_bias = math::clamp(params0.w, 0.0f, 1.0f);
    const float3 tint = params1.xyz();
    const bool has_custom_tex = params1.w > 0.5f;
    const int dirt_type = int(std::round(params2.x));

    const float2 fsize = float2(size);
    const float2 uv = (float2(texel) + float2(0.5f)) / fsize;
    const float r = math::length(uv - float2(0.5f)) * 1.41421356f;
    const float edge_weight = math::interpolate(1.0f, gemini_smoothstep(0.1f, 0.95f, r), edge_bias);

    float3 dirt_tex = gemini_procedural_lens_dirt_cpu(uv, dirt_scale, dirt_type);
    if (has_custom_tex && aux2_tx.is_allocated()) {
      const float3 ext_dirt =
          gemini_sample_bicubic_cpu(aux2_tx, uv, aux2_tx.domain().data_size).xyz();
      dirt_tex = (dirt_type == 4) ? ext_dirt : math::interpolate(dirt_tex, ext_dirt, 0.7f);
    }
    dirt_tex *= tint * edge_weight;

    if (mask_only) {
      return float4(math::clamp(dirt_tex, float3(0.0f), float3(1.0f)), 1.0f);
    }

    const float4 base_col = gemini_load_clamped(input_tx, texel);
    const float3 blurred_light = gemini_load_clamped(aux1_tx, texel).xyz();
    const float3 active_light = math::max(blurred_light - float3(threshold * 0.5f), float3(0.0f));
    const float3 dirt_bloom = active_light * dirt_tex * (intensity * 1.5f);
    return float4(base_col.xyz() + dirt_bloom, base_col.w);
  }

  if (gemini_mode == 9 || gemini_mode == 90) {
    const bool mask_only = (gemini_mode == 90);
    const float amount = math::max(params0.x, 0.0f);
    const float focal_mm = math::max(params0.y, 8.0f);
    const float cat_eye = math::clamp(params0.z, 0.0f, 1.0f);
    const float anamorphic = math::max(params0.w, 0.25f);
    const float roundness = math::max(params1.x, 0.2f);
    const float shadow_sat = params1.y;

    const float2 fsize = float2(size);
    const float aspect = fsize.x / math::max(fsize.y, 1.0f);
    const float2 uv = (float2(texel) + float2(0.5f)) / fsize - float2(0.5f);
    const float2 p = float2(uv.x * aspect / anamorphic, uv.y);

    const float r = std::pow(std::pow(std::abs(p.x), 2.0f * roundness) +
                                 std::pow(std::abs(p.y), 2.0f * roundness),
                             0.5f / roundness);
    const float r_mm = r * 24.0f;
    const float cos_theta = 1.0f / std::sqrt(1.0f + (r_mm / focal_mm) * (r_mm / focal_mm));
    const float cos4_falloff = (cos_theta * cos_theta) * (cos_theta * cos_theta);
    const float cat_clip = 1.0f - cat_eye * gemini_smoothstep(0.35f, 1.05f, r) * 0.65f;
    const float vig_mask = math::clamp(
        math::interpolate(1.0f, cos4_falloff * cat_clip, amount), 0.0f, 1.0f);

    if (mask_only) {
      return float4(vig_mask, vig_mask, vig_mask, 1.0f);
    }

    const float4 col = gemini_load_clamped(input_tx, texel);
    float3 dark_rgb = col.xyz() * vig_mask;
    const float luma = gemini_luma(dark_rgb);
    const float sat_boost = 1.0f + shadow_sat * (1.0f - vig_mask);
    dark_rgb = math::interpolate(float3(luma), dark_rgb, math::max(sat_boost, 0.0f));
    return float4(math::max(dark_rgb, float3(0.0f)), col.w);
  }

  if (gemini_mode == 10 || gemini_mode == 100) {
    const bool uv_only = (gemini_mode == 100);
    const float strength = params0.x;
    const float k1 = params0.y * strength;
    const float k2 = params0.z * strength;
    const float k3 = params0.w * strength;
    const float p1 = params1.x * strength;
    const float p2 = params1.y * strength;
    const float squeeze = math::max(params1.z, 0.25f);
    const float fit_scale = params1.w;

    const float2 fsize = float2(size);
    const float aspect = fsize.x / math::max(fsize.y, 1.0f);
    const float2 norm_uv = (float2(texel) + float2(0.5f)) / fsize;
    const float2 p = (norm_uv - float2(0.5f)) * 2.0f * fit_scale;

    const float x = p.x * aspect / squeeze;
    const float y = p.y;
    const float r2 = x * x + y * y;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;

    const float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
    const float xd = x * radial + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
    const float yd = y * radial + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;

    const float2 sample_uv = float2((xd * squeeze / aspect) * 0.5f + 0.5f, yd * 0.5f + 0.5f);
    if (uv_only) {
      return float4(sample_uv.x, sample_uv.y, 0.0f, 1.0f);
    }
    if (sample_uv.x < 0.0f || sample_uv.x > 1.0f || sample_uv.y < 0.0f || sample_uv.y > 1.0f) {
      return float4(0.0f);
    }
    return gemini_sample_bicubic_cpu(input_tx, sample_uv, size);
  }

  return gemini_load_clamped(input_tx, texel);
}

static void execute_gemini_uber(Context &context,
                                const Domain &domain,
                                const int gemini_mode,
                                const int gemini_preset,
                                const float4 &params0,
                                const float4 &params1,
                                const float4 &params2,
                                const float4 &params3,
                                const float4 &params4,
                                const float4 &params5,
                                const Result &input,
                                Result &output,
                                const Result *aux1 = nullptr,
                                const Result *aux2 = nullptr,
                                const Result *aux3 = nullptr,
                                const Result *aux4 = nullptr)
{
  output.allocate_texture(domain);

  if (context.use_gpu()) {
    gpu::Shader *shader = context.get_shader("compositor_gemini_uber");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "gemini_mode", gemini_mode);
    GPU_shader_uniform_1i(shader, "gemini_preset", gemini_preset);
    GPU_shader_uniform_4fv(shader, "params0", params0);
    GPU_shader_uniform_4fv(shader, "params1", params1);
    GPU_shader_uniform_4fv(shader, "params2", params2);
    GPU_shader_uniform_4fv(shader, "params3", params3);
    GPU_shader_uniform_4fv(shader, "params4", params4);
    GPU_shader_uniform_4fv(shader, "params5", params5);

    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
    gpu::Texture *in_tex = input.gpu_texture();
    gpu::Texture *a1_tex = (aux1 && aux1->is_allocated() && !aux1->is_single_value()) ?
                               aux1->gpu_texture() :
                               in_tex;
    gpu::Texture *a2_tex = (aux2 && aux2->is_allocated() && !aux2->is_single_value()) ?
                               aux2->gpu_texture() :
                               in_tex;
    gpu::Texture *a3_tex = (aux3 && aux3->is_allocated() && !aux3->is_single_value()) ?
                               aux3->gpu_texture() :
                               in_tex;
    gpu::Texture *a4_tex = (aux4 && aux4->is_allocated() && !aux4->is_single_value()) ?
                               aux4->gpu_texture() :
                               in_tex;

    GPU_texture_bind(in_tex, GPU_shader_get_sampler_binding(shader, "input_tx"));
    GPU_texture_bind(a1_tex, GPU_shader_get_sampler_binding(shader, "aux1_tx"));
    GPU_texture_bind(a2_tex, GPU_shader_get_sampler_binding(shader, "aux2_tx"));
    GPU_texture_bind(a3_tex, GPU_shader_get_sampler_binding(shader, "aux3_tx"));
    GPU_texture_bind(a4_tex, GPU_shader_get_sampler_binding(shader, "aux4_tx"));

    output.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, domain.data_size);

    output.unbind_as_image();
    GPU_texture_unbind_all();
    GPU_shader_unbind();
  }
  else {
    const int2 size = domain.data_size;
    parallel_for(size, [&](const int2 texel) {
      const float4 col = eval_gemini_uber_pixel_cpu(texel,
                                                    size,
                                                    gemini_mode,
                                                    gemini_preset,
                                                    params0,
                                                    params1,
                                                    params2,
                                                    params3,
                                                    params4,
                                                    params5,
                                                    input,
                                                    aux1,
                                                    aux2,
                                                    aux3,
                                                    aux4);
      output.store_pixel(texel, Color(col));
    });
  }
}

/* ====================================================================
 * 1. CompositorNodeGeminiSharpen (Gemini 锐化)
 * ==================================================================== */

static const EnumPropertyItem sharpen_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节所有锐化参数"},
    {1, "RCAS", 0, "RCAS 对比度自适应锐化", "借鉴 AMD FidelityFX RCAS 的抗振铃自适应边缘锐化"},
    {2, "MULTISCALE", 0, "多尺度微细节增强", "结合高频微细节与中频局部清晰度"},
    {3, "DECONVOLUTION", 0, "光学反卷积锐化", "近似逆 PSF 光学反卷积细节恢复"},
    {4, "LUMA_FILM", 0, "胶片亮度边缘锐化", "保持色度纯净的纯亮度边缘锐化"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem sharpen_algo_items[] = {
    {0, "RCAS", 0, "RCAS 自适应", "抗振铃对比度自适应锐化"},
    {1, "MULTISCALE", 0, "多尺度细节", "高频+中频分层清晰度"},
    {2, "DECONVOLUTION", 0, "光学反卷积", "逆 PSF 反卷积锐化"},
    {3, "LUMA_FILM", 0, "胶片亮度锐化", "仅锐化亮度通道不产生彩边"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct SharpenPresetDef {
  int algo;
  float strength;
  float radius;
  float clamp_halo;
  float noise_floor;
};

static SharpenPresetDef get_sharpen_preset_def(const int preset)
{
  switch (preset) {
    case 2:
      return {1, 0.85f, 1.5f, 0.80f, 0.015f};
    case 3:
      return {2, 0.90f, 1.1f, 0.90f, 0.01f};
    case 4:
      return {3, 0.70f, 1.2f, 0.88f, 0.012f};
    case 1:
    default:
      return {0, 0.75f, 1.2f, 0.85f, 0.01f};
  }
}

static void update_gemini_sharpen(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const SharpenPresetDef d = get_sharpen_preset_def(p);
        set_sock_menu(node, "Algorithm", d.algo);
        set_sock_float(node, "Strength", d.strength);
        set_sock_float(node, "Radius", d.radius);
        set_sock_float(node, "Anti-Halo Clamp", d.clamp_halo);
        set_sock_float(node, "Noise Floor", d.noise_floor);
      },
      [&](const int p) {
        const SharpenPresetDef d = get_sharpen_preset_def(p);
        return match_sock_menu(node, "Algorithm", d.algo) &&
               match_sock_float(node, "Strength", d.strength) &&
               match_sock_float(node, "Radius", d.radius) &&
               match_sock_float(node, "Anti-Halo Clamp", d.clamp_halo) &&
               match_sock_float(node, "Noise Floor", d.noise_floor);
      });
}

static void node_declare_gemini_sharpen(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(sharpen_preset_items)
      .optional_label();
  b.add_input<decl::Menu>("算法模式"_ustr, "Algorithm"_ustr)
      .default_value(MenuValue(0))
      .static_items(sharpen_algo_items)
      .optional_label();
  b.add_input<decl::Float>("锐化强度"_ustr, "Strength"_ustr)
      .default_value(0.75f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("采样半径"_ustr, "Radius"_ustr).default_value(1.2f).min(0.5f).max(5.0f);
  b.add_input<decl::Float>("防白边钳制"_ustr, "Anti-Halo Clamp"_ustr)
      .default_value(0.85f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("噪点保护阈值"_ustr, "Noise Floor"_ustr)
      .default_value(0.01f)
      .min(0.0f)
      .max(0.2f);
}

class GeminiSharpenOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const int algo = this->get_input("Algorithm").get_single_value_default<MenuValue>().value;
    const float4 params0(this->get_input("Strength").get_single_value_default<float>(),
                         this->get_input("Radius").get_single_value_default<float>(),
                         this->get_input("Anti-Halo Clamp").get_single_value_default<float>(),
                         this->get_input("Noise Floor").get_single_value_default<float>());
    const float4 params1(float(algo), 0.0f, 0.0f, 0.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        1,
                        preset,
                        params0,
                        params1,
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        output);
  }
};

static NodeOperation *get_op_gemini_sharpen(Context &context, const bNode &node)
{
  return new GeminiSharpenOperation(context, node);
}

static void register_node_gemini_sharpen()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiSharpen"_ustr);
  ntype.ui_name = "Gemini 锐化";
  ntype.ui_description = "对比度自适应抗振铃锐化、多尺度微细节增强与光学反卷积";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_sharpen;
  ntype.declare = node_declare_gemini_sharpen;
  ntype.get_compositor_operation = get_op_gemini_sharpen;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_sharpen)

/* ====================================================================
 * 2. CompositorNodeGeminiSoften (Gemini 柔化)
 * ==================================================================== */

static const EnumPropertyItem soften_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节所有柔化参数"},
    {1, "PROMIST_1_4", 0, "Tiffen 黑柔镜 1/4", "细腻电影高光晕染与轻微暗部柔化"},
    {2, "PROMIST_1_2", 0, "Tiffen 黑柔镜 1/2", "浓郁电影黑柔扩散与暖调高光晕染"},
    {3, "SURFACE_BILATERAL", 0, "丝滑保边磨皮柔化", "多尺度高斯+结构边缘保护，柔化肌理并保留五官轮廓"},
    {4, "ORTON_DREAM", 0, "奥顿梦幻柔焦", "经典摄影暗房高光叠加梦幻柔焦效果"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem soften_mode_items[] = {
    {0, "PROMIST", 0, "黑柔镜光学扩散", "高光晕染 + 暗部抬升 + 微对比柔化"},
    {1, "SURFACE", 0, "丝滑保边柔化", "保留锐利轮廓并平滑表面纹理"},
    {2, "ORTON", 0, "奥顿梦幻柔焦", "高亮通透正片叠底梦幻效果"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct SoftenPresetDef {
  int mode;
  float strength;
  float radius;
  float edge_preserve;
  float highlight_spread;
  float highlight_thr;
  float shadow_lift;
};

static SoftenPresetDef get_soften_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* 黑柔镜 1/2 */
      return {0, 0.80f, 22.0f, 0.70f, 1.05f, 0.25f, 0.055f};
    case 3: /* 丝滑保边磨皮柔化 */
      return {1, 0.85f, 14.0f, 0.82f, 0.25f, 0.55f, 0.0f};
    case 4: /* 奥顿梦幻柔焦 */
      return {2, 0.72f, 26.0f, 0.50f, 0.90f, 0.30f, 0.0f};
    case 1: /* 黑柔镜 1/4 */
    default:
      return {0, 0.65f, 16.0f, 0.78f, 0.65f, 0.35f, 0.03f};
  }
}

static void update_gemini_soften(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const SoftenPresetDef d = get_soften_preset_def(p);
        set_sock_menu(node, "Mode", d.mode);
        set_sock_float(node, "Strength", d.strength);
        set_sock_float(node, "Radius", d.radius);
        set_sock_float(node, "Edge Preserve", d.edge_preserve);
        set_sock_float(node, "Highlight Spread", d.highlight_spread);
        set_sock_float(node, "Highlight Threshold", d.highlight_thr);
        set_sock_float(node, "Shadow Lift", d.shadow_lift);
      },
      [&](const int p) {
        const SoftenPresetDef d = get_soften_preset_def(p);
        return match_sock_menu(node, "Mode", d.mode) &&
               match_sock_float(node, "Strength", d.strength) &&
               match_sock_float(node, "Radius", d.radius) &&
               match_sock_float(node, "Edge Preserve", d.edge_preserve) &&
               match_sock_float(node, "Highlight Spread", d.highlight_spread) &&
               match_sock_float(node, "Highlight Threshold", d.highlight_thr) &&
               match_sock_float(node, "Shadow Lift", d.shadow_lift);
      });
}

static void node_declare_gemini_soften(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(soften_preset_items)
      .optional_label();
  b.add_input<decl::Menu>("柔化模式"_ustr, "Mode"_ustr)
      .default_value(MenuValue(0))
      .static_items(soften_mode_items)
      .optional_label();
  b.add_input<decl::Float>("柔化强度"_ustr, "Strength"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("扩散半径"_ustr, "Radius"_ustr).default_value(16.0f).min(1.0f).max(120.0f);
  b.add_input<decl::Float>("边缘保护"_ustr, "Edge Preserve"_ustr)
      .default_value(0.78f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("高光漫射"_ustr, "Highlight Spread"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(2.0f);
  b.add_input<decl::Float>("高光阈值"_ustr, "Highlight Threshold"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(2.0f);
  b.add_input<decl::Float>("暗部抬升"_ustr, "Shadow Lift"_ustr)
      .default_value(0.03f)
      .min(0.0f)
      .max(0.5f);
}

class GeminiSoftenOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const int mode = this->get_input("Mode").get_single_value_default<MenuValue>().value;
    const float radius = math::clamp(
        this->get_input("Radius").get_single_value_default<float>(), 1.0f, 120.0f);

    Result fine_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(this->context(),
                             input,
                             fine_blur,
                             float2(math::max(1.0f, radius * 0.25f)),
                             math::FilterKernel::Gauss);

    Result wide_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(
        this->context(), input, wide_blur, float2(radius), math::FilterKernel::Gauss);

    const float4 params0(this->get_input("Strength").get_single_value_default<float>(),
                         radius,
                         this->get_input("Edge Preserve").get_single_value_default<float>(),
                         this->get_input("Highlight Spread").get_single_value_default<float>());
    const float4 params1(this->get_input("Shadow Lift").get_single_value_default<float>(),
                         float(mode),
                         this->get_input("Highlight Threshold").get_single_value_default<float>(),
                         0.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        2,
                        preset,
                        params0,
                        params1,
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        output,
                        &fine_blur,
                        &wide_blur);

    fine_blur.release();
    wide_blur.release();
  }
};

static NodeOperation *get_op_gemini_soften(Context &context, const bNode &node)
{
  return new GeminiSoftenOperation(context, node);
}

static void register_node_gemini_soften()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiSoften"_ustr);
  ntype.ui_name = "Gemini 柔化";
  ntype.ui_description = "多尺度丝滑保边柔化、Tiffen 黑柔镜光学扩散与奥顿梦幻柔焦";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_soften;
  ntype.declare = node_declare_gemini_soften;
  ntype.get_compositor_operation = get_op_gemini_soften;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_soften)

/* ====================================================================
 * 3. CompositorNodeGeminiDLSSFilter (Gemini DLSS 5 滤镜)
 * ==================================================================== */

static const EnumPropertyItem dlss_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节 DLSS 5 神经重建参数"},
    {1, "ULTRA_QUALITY", 0, "DLSS 5 极致画质 (原生 AA + 细节)", "结构张量抗锯齿与神经微细节合成"},
    {2, "CINEMATIC_FILM", 0, "DLSS 5 电影胶片重建", "自然胶片颗粒保留与防闪烁稳定重建"},
    {3, "RAY_RECONSTRUCTION", 0, "DLSS 5 光线重建 (RR 锐利)", "结合 Albedo/Normal/Depth 引导的高精细节恢复"},
    {4, "PERFORMANCE_CLEAN", 0, "DLSS 5 强力降噪净化", "强力萤火虫钳制与快速降噪"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct DLSSPresetDef {
  float strength;
  float detail;
  float denoise;
  float anti_ghost;
  float relight;
  float clarity;
};

static DLSSPresetDef get_dlss_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* CINEMATIC_FILM */
      return {0.85f, 0.70f, 0.35f, 0.70f, 0.80f, 0.75f};
    case 3: /* RAY_RECONSTRUCTION */
      return {0.95f, 1.15f, 0.65f, 0.60f, 0.90f, 0.65f};
    case 4: /* PERFORMANCE_CLEAN */
      return {0.95f, 0.45f, 0.85f, 0.85f, 0.50f, 0.40f};
    case 1: /* ULTRA_QUALITY */
    default:
      return {0.90f, 0.90f, 0.40f, 0.65f, 0.70f, 0.60f};
  }
}

static void update_gemini_dlss(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const DLSSPresetDef d = get_dlss_preset_def(p);
        set_sock_float(node, "Strength", d.strength);
        set_sock_float(node, "Detail Hallucination", d.detail);
        set_sock_float(node, "Denoise Strength", d.denoise);
        set_sock_float(node, "Anti-Ghosting", d.anti_ghost);
        set_sock_float(node, "Relight Strength", d.relight);
        set_sock_float(node, "Subsurface Clarity", d.clarity);
      },
      [&](const int p) {
        const DLSSPresetDef d = get_dlss_preset_def(p);
        return match_sock_float(node, "Strength", d.strength) &&
               match_sock_float(node, "Detail Hallucination", d.detail) &&
               match_sock_float(node, "Denoise Strength", d.denoise) &&
               match_sock_float(node, "Anti-Ghosting", d.anti_ghost) &&
               match_sock_float(node, "Relight Strength", d.relight) &&
               match_sock_float(node, "Subsurface Clarity", d.clarity);
      });
}

static void node_declare_gemini_dlss(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Color>("反照率 (Albedo)"_ustr, "Albedo"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Vector>("法线 (Normal)"_ustr, "Normal"_ustr)
      .default_value({0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("深度 (Depth)"_ustr, "Depth"_ustr)
      .default_value(0.0f)
      .hide_value()
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(dlss_preset_items)
      .optional_label();
  b.add_input<decl::Float>("混合强度"_ustr, "Strength"_ustr)
      .default_value(0.90f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("神经细节生成"_ustr, "Detail Hallucination"_ustr)
      .default_value(0.90f)
      .min(0.0f)
      .max(2.0f);
  b.add_input<decl::Float>("神经重光 (Relight)"_ustr, "Relight Strength"_ustr)
      .default_value(0.70f)
      .min(0.0f)
      .max(2.0f);
  b.add_input<decl::Float>("材质通透与微反差"_ustr, "Subsurface Clarity"_ustr)
      .default_value(0.60f)
      .min(0.0f)
      .max(2.0f);
  b.add_input<decl::Float>("降噪强度"_ustr, "Denoise Strength"_ustr)
      .default_value(0.40f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("防鬼影钳制"_ustr, "Anti-Ghosting"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
}

class GeminiDLSSFilterOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const Result &albedo = this->get_input("Albedo");
    const Result &normal = this->get_input("Normal");
    const Result &depth = this->get_input("Depth");

    const bool has_albedo = !albedo.is_single_value();
    const bool has_normal = !normal.is_single_value();
    const bool has_depth = !depth.is_single_value();

    Result local_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(
        this->context(), input, local_blur, float2(6.5f), math::FilterKernel::Gauss);

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float4 params0(this->get_input("Strength").get_single_value_default<float>(),
                         this->get_input("Detail Hallucination").get_single_value_default<float>(),
                         this->get_input("Denoise Strength").get_single_value_default<float>(),
                         this->get_input("Anti-Ghosting").get_single_value_default<float>());
    const float4 params1(
        has_albedo ? 1.0f : 0.0f, has_normal ? 1.0f : 0.0f, has_depth ? 1.0f : 0.0f, 1.0f);
    const float4 params2(this->get_input("Relight Strength").get_single_value_default<float>(),
                         this->get_input("Subsurface Clarity").get_single_value_default<float>(),
                         0.0f,
                         0.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        3,
                        preset,
                        params0,
                        params1,
                        params2,
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        output,
                        has_albedo ? &albedo : nullptr,
                        has_normal ? &normal : nullptr,
                        has_depth ? &depth : nullptr,
                        &local_blur);

    local_blur.release();
  }
};

static NodeOperation *get_op_gemini_dlss(Context &context, const bNode &node)
{
  return new GeminiDLSSFilterOperation(context, node);
}

static void register_node_gemini_dlss()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiDLSSFilter"_ustr);
  ntype.ui_name = "Gemini DLSS 5 滤镜 [待实现]";
  ntype.ui_description = "【待实现】需要自备 nvngx_dlssnr.dll 实现（当前内置多尺度神经重光/细节重建占位管线）";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_dlss;
  ntype.declare = node_declare_gemini_dlss;
  ntype.get_compositor_operation = get_op_gemini_dlss;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_dlss)

/* ====================================================================
 * 4. CompositorNodeGeminiGlow (Gemini 镜头辉光：含色散 + 污渍 + 卷积星芒)
 * ==================================================================== */

static const EnumPropertyItem glow_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节所有辉光、星芒、色散与污渍参数"},
    {1, "PANAVISION_ANAMORPHIC", 0, "Panavision 变形蓝金炫光", "横向宽银幕拉丝炫光 + 青蓝色散晕染"},
    {2, "KODAK_HALATION", 0, "柯达 Vision3 胶片红晕", "胶片乳剂朱红色背散射晕染与暖调辉光"},
    {3, "STAR_6BLADE", 0, "6 叶片光圈星芒", "六角光圈衍射 PSF 卷积星芒 + 轻微色散"},
    {4, "STAR_8BLADE", 0, "8 叶片电影定焦星芒", "八角光圈衍射 PSF 卷积星芒与镜头微尘"},
    {5, "JWST_DIFFRACTION", 0, "韦伯望远镜 6+2 衍射星芒", "六边形镜面衍射极锐利星芒"},
    {6, "DIRTY_CINEMA_PRISM", 0, "肮脏镜头棱镜炫光", "强色散 + 指纹微尘污渍 + 胶片红晕"},
    {7, "ANAMORPHIC_STREAK_CYAN", 0, "变形宽银幕青蓝拉丝 (2.39:1)", "经典变形镜头纯水平青蓝色拉丝炫光，高亮横向延伸"},
    {8, "ANAMORPHIC_STREAK_AMBER", 0, "变形宽银幕琥珀金拉丝", "库克/阿莱暖金镀膜水平宽银幕拉丝眩光"},
    {9, "ANAMORPHIC_STREAK_SCI_FI", 0, "变形宽银幕科幻极长拉丝", "极长横向强拉丝与边缘棱镜色散"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem glow_star_shape_items[] = {
    {0, "ANAMORPHIC_2", 0, "变形水平拉丝 (2 芒)", "变形宽银幕水平条状核"},
    {1, "BLADE_4", 0, "4 叶片十字星芒", "四点十字衍射核"},
    {2, "BLADE_6", 0, "6 叶片六角星芒", "六点光圈衍射核"},
    {3, "BLADE_8", 0, "8 叶片八角星芒", "八点光圈衍射核"},
    {4, "JWST_6_2", 0, "韦伯 6+2 复合星芒", "六角+水平支架衍射核"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem glow_dirt_type_items[] = {
    {0, "MICRO_DUST", 0, "微尘与散景光斑", "光学微尘颗粒与散焦圆斑"},
    {1, "FINGERPRINTS", 0, "指纹与油污", "镜片表面同心纹指纹与油渍"},
    {2, "RAINDROPS", 0, "雨滴与水渍", "折射水滴光环与水渍斑点"},
    {3, "VINTAGE_SCRATCHES", 0, "复古镀膜划痕", "擦拭细纹与老化镀膜"},
    {4, "CUSTOM_TEXTURE", 0, "外部自定义污渍贴图", "仅使用输入的污渍贴图"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct GlowPresetDef {
  int star_shape;
  float threshold;
  float knee;
  float intensity;
  float radius;
  float star_strength;
  float star_angle;
  float halation;
  float anamorphic;
  float dispersion;
  float dirt_strength;
  float dirt_scale;
  int dirt_type;
  float4 tint;
};

static GlowPresetDef get_glow_preset_def(const int preset)
{
  switch (preset) {
    case 1: /* Panavision 变形蓝金炫光 */
      return {0, 0.75f, 0.50f, 0.90f, 26.0f, 0.85f, 0.0f, 0.25f, 3.6f, 0.45f, 0.20f, 1.0f, 0, float4(0.75f, 0.92f, 1.30f, 1.0f)};
    case 2: /* 柯达 Vision3 胶片红晕 */
      return {1, 0.70f, 0.55f, 0.80f, 22.0f, 0.25f, 15.0f, 0.95f, 1.0f, 0.20f, 0.15f, 1.0f, 0, float4(1.05f, 0.95f, 0.86f, 1.0f)};
    case 4: /* 8 叶片电影定焦星芒 */
      return {3, 0.80f, 0.50f, 0.85f, 24.0f, 0.90f, 22.5f, 0.35f, 1.0f, 0.35f, 0.25f, 1.1f, 0, float4(1.0f, 0.96f, 0.90f, 1.0f)};
    case 5: /* 韦伯望远镜 6+2 衍射星芒 */
      return {4, 0.85f, 0.45f, 0.75f, 20.0f, 1.25f, 30.0f, 0.15f, 1.0f, 0.55f, 0.0f, 1.0f, 0, float4(1.0f, 0.98f, 0.92f, 1.0f)};
    case 6: /* 肮脏镜头棱镜炫光 */
      return {2, 0.65f, 0.60f, 0.95f, 28.0f, 0.80f, 15.0f, 0.65f, 1.2f, 0.85f, 0.95f, 1.2f, 1, float4(1.02f, 0.95f, 0.90f, 1.0f)};
    case 7: /* 变形宽银幕青蓝拉丝 (2.39:1) */
      return {0, 0.72f, 0.45f, 0.88f, 28.0f, 1.65f, 0.0f, 0.15f, 5.5f, 0.30f, 0.12f, 1.0f, 0, float4(0.55f, 0.88f, 1.40f, 1.0f)};
    case 8: /* 变形宽银幕琥珀金拉丝 */
      return {0, 0.72f, 0.45f, 0.85f, 26.0f, 1.55f, 0.0f, 0.30f, 5.0f, 0.25f, 0.15f, 1.0f, 0, float4(1.35f, 0.92f, 0.58f, 1.0f)};
    case 9: /* 变形宽银幕科幻极长拉丝 */
      return {0, 0.65f, 0.50f, 1.05f, 36.0f, 2.20f, 0.0f, 0.20f, 7.5f, 0.65f, 0.18f, 1.1f, 0, float4(0.45f, 0.85f, 1.50f, 1.0f)};
    case 3: /* 6 叶片光圈星芒 */
    default:
      return {2, 0.80f, 0.50f, 0.85f, 24.0f, 0.80f, 15.0f, 0.40f, 1.0f, 0.30f, 0.20f, 1.0f, 0, float4(1.0f, 0.95f, 0.88f, 1.0f)};
  }
}

static void update_gemini_glow(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const GlowPresetDef d = get_glow_preset_def(p);
        set_sock_menu(node, "Star Shape", d.star_shape);
        set_sock_float(node, "Threshold", d.threshold);
        set_sock_float(node, "Soft Knee", d.knee);
        set_sock_float(node, "Intensity", d.intensity);
        set_sock_float(node, "Radius", d.radius);
        set_sock_float(node, "Star Strength", d.star_strength);
        set_sock_float(node, "Star Angle", d.star_angle);
        set_sock_float(node, "Halation", d.halation);
        set_sock_float(node, "Anamorphic Ratio", d.anamorphic);
        set_sock_float(node, "Dispersion", d.dispersion);
        set_sock_float(node, "Dirt Strength", d.dirt_strength);
        set_sock_float(node, "Dirt Scale", d.dirt_scale);
        set_sock_menu(node, "Dirt Type", d.dirt_type);
        set_sock_color(node, "Tint", d.tint);
      },
      [&](const int p) {
        const GlowPresetDef d = get_glow_preset_def(p);
        return match_sock_menu(node, "Star Shape", d.star_shape) &&
               match_sock_float(node, "Threshold", d.threshold) &&
               match_sock_float(node, "Soft Knee", d.knee) &&
               match_sock_float(node, "Intensity", d.intensity) &&
               match_sock_float(node, "Radius", d.radius) &&
               match_sock_float(node, "Star Strength", d.star_strength) &&
               match_sock_float(node, "Star Angle", d.star_angle) &&
               match_sock_float(node, "Halation", d.halation) &&
               match_sock_float(node, "Anamorphic Ratio", d.anamorphic) &&
               match_sock_float(node, "Dispersion", d.dispersion) &&
               match_sock_float(node, "Dirt Strength", d.dirt_strength) &&
               match_sock_float(node, "Dirt Scale", d.dirt_scale) &&
               match_sock_menu(node, "Dirt Type", d.dirt_type) &&
               match_sock_color(node, "Tint", d.tint);
      });
}

static void node_declare_gemini_glow(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("辉光层"_ustr, "Glow"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("星芒层"_ustr, "Starburst"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("高光提取"_ustr, "Highlights"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Color>("自定义星芒核"_ustr, "Star Kernel"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::Transforms);
  b.add_input<decl::Color>("自定义污渍贴图"_ustr, "Dirt Texture"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(3))
      .static_items(glow_preset_items)
      .optional_label();
  b.add_input<decl::Menu>("星芒形态"_ustr, "Star Shape"_ustr)
      .default_value(MenuValue(2))
      .static_items(glow_star_shape_items)
      .optional_label();
  b.add_input<decl::Float>("高光阈值"_ustr, "Threshold"_ustr).default_value(0.80f).min(0.0f).max(10.0f);
  b.add_input<decl::Float>("软膝过渡"_ustr, "Soft Knee"_ustr)
      .default_value(0.50f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("辉光强度"_ustr, "Intensity"_ustr).default_value(0.85f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("扩散半径"_ustr, "Radius"_ustr).default_value(24.0f).min(1.0f).max(200.0f);
  b.add_input<decl::Float>("星芒强度"_ustr, "Star Strength"_ustr).default_value(0.80f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("星芒角度"_ustr, "Star Angle"_ustr).default_value(15.0f).min(-180.0f).max(180.0f);
  b.add_input<decl::Float>("胶片红晕 (Halation)"_ustr, "Halation"_ustr).default_value(0.40f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("变形拉伸比"_ustr, "Anamorphic Ratio"_ustr).default_value(1.0f).min(1.0f).max(8.0f);
  b.add_input<decl::Float>("辉光色散"_ustr, "Dispersion"_ustr)
      .default_value(0.30f)
      .min(0.0f)
      .max(2.0f)
      .description("为辉光与卷积星芒添加径向光谱色散彩边");
  b.add_input<decl::Float>("污渍强度"_ustr, "Dirt Strength"_ustr)
      .default_value(0.20f)
      .min(0.0f)
      .max(2.0f)
      .description("高光激发镜头表面微尘/指纹污渍");
  b.add_input<decl::Float>("污渍缩放"_ustr, "Dirt Scale"_ustr).default_value(1.0f).min(0.2f).max(5.0f);
  b.add_input<decl::Menu>("污渍类型"_ustr, "Dirt Type"_ustr)
      .default_value(MenuValue(0))
      .static_items(glow_dirt_type_items)
      .optional_label();
  b.add_input<decl::Color>("辉光色调"_ustr, "Tint"_ustr).default_value({1.0f, 0.95f, 0.88f, 1.0f});
}

class GeminiGlowOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_glow = this->get_result("Glow");
    Result &out_star = this->get_result("Starburst");
    Result &out_hi = this->get_result("Highlights");

    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_glow.should_compute()) {
        out_glow.share_data(input);
      }
      if (out_star.should_compute()) {
        out_star.share_data(input);
      }
      if (out_hi.should_compute()) {
        out_hi.share_data(input);
      }
      return;
    }

    const Domain domain = this->compute_domain();
    const Domain domain_q(math::max(int2(1), domain.data_size / 4));
    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const int star_shape =
        this->get_input("Star Shape").get_single_value_default<MenuValue>().value;
    const float threshold = this->get_input("Threshold").get_single_value_default<float>();
    const float knee = this->get_input("Soft Knee").get_single_value_default<float>();
    const float intensity = this->get_input("Intensity").get_single_value_default<float>();
    const float radius = math::clamp(
        this->get_input("Radius").get_single_value_default<float>(), 1.0f, 200.0f);
    const float star_strength = this->get_input("Star Strength").get_single_value_default<float>();
    const float star_angle = this->get_input("Star Angle").get_single_value_default<float>();
    const float halation = this->get_input("Halation").get_single_value_default<float>();
    const float anamorphic = math::max(
        1.0f, this->get_input("Anamorphic Ratio").get_single_value_default<float>());
    const float dispersion = this->get_input("Dispersion").get_single_value_default<float>();
    const float dirt_strength = this->get_input("Dirt Strength").get_single_value_default<float>();
    const float dirt_scale = this->get_input("Dirt Scale").get_single_value_default<float>();
    const int dirt_type = this->get_input("Dirt Type").get_single_value_default<MenuValue>().value;
    const Color tint_col = this->get_input("Tint").get_single_value_default<Color>();

    const Result &custom_dirt = this->get_input("Dirt Texture");
    const bool has_dirt_tex = !custom_dirt.is_single_value();

    /* 1. Extract Anti-Aliased Quarter-Resolution Soft-Knee Highlights. */
    Result highlights_q = this->context().create_result(ResultType::Color);
    execute_gemini_uber(this->context(),
                        domain_q,
                        42,
                        preset,
                        float4(threshold, knee, 0.0f, 0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        highlights_q);

    /* 2. Quarter-Res Separable Gaussian Bloom & Kodak Halation Blur. */
    Result wide_bloom_q = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(this->context(),
                             highlights_q,
                             wide_bloom_q,
                             float2(radius * 0.25f * anamorphic, radius * 0.25f),
                             math::FilterKernel::Gauss);

    Result halation_q = this->context().create_result(ResultType::Color);
    if (halation > 1e-4f) {
      symmetric_separable_blur(this->context(),
                               highlights_q,
                               halation_q,
                               float2(radius * 0.42f * 0.25f),
                               math::FilterKernel::Gauss);
    }
    else {
      halation_q.share_data(highlights_q);
    }

    /* 3. Fast Quarter-Res Directional GPU Starburst (or quarter-res FFT convolve for custom kernel). */
    Result starburst_q = this->context().create_result(ResultType::Color);
    const Result &custom_kernel = this->get_input("Star Kernel");
    if (star_strength > 1e-4f || out_star.should_compute()) {
      if (!custom_kernel.is_single_value()) {
        convolve(this->context(), highlights_q, custom_kernel, starburst_q, true);
      }
      else {
        execute_gemini_uber(this->context(),
                            domain_q,
                            43,
                            preset,
                            float4(float(star_shape), star_angle, anamorphic, radius),
                            float4(0.0f),
                            float4(0.0f),
                            float4(0.0f),
                            float4(0.0f),
                            float4(0.0f),
                            highlights_q,
                            starburst_q);
      }
    }
    else {
      starburst_q.share_data(wide_bloom_q);
    }

    const float4 params1(tint_col.r, tint_col.g, tint_col.b, 1.0f);
    const float4 params2(dispersion, dirt_strength, dirt_scale, float(dirt_type));
    const float4 params3(has_dirt_tex ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          41,
                          preset,
                          float4(intensity, star_strength, halation, 0.0f),
                          params1,
                          params2,
                          params3,
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image,
                          &wide_bloom_q,
                          &halation_q,
                          &starburst_q,
                          has_dirt_tex ? &custom_dirt : nullptr);
    }
    if (out_glow.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          41,
                          preset,
                          float4(intensity, star_strength, halation, 1.0f),
                          params1,
                          params2,
                          params3,
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_glow,
                          &wide_bloom_q,
                          &halation_q,
                          &starburst_q,
                          has_dirt_tex ? &custom_dirt : nullptr);
    }
    if (out_star.should_compute()) {
      out_star.share_data(starburst_q);
    }
    if (out_hi.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          40,
                          preset,
                          float4(threshold, knee, 0.0f, 0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_hi);
    }

    highlights_q.release();
    wide_bloom_q.release();
    halation_q.release();
    starburst_q.release();
  }
};

static NodeOperation *get_op_gemini_glow(Context &context, const bNode &node)
{
  return new GeminiGlowOperation(context, node);
}

static void register_node_gemini_glow()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiGlow"_ustr);
  ntype.ui_name = "Gemini 镜头辉光";
  ntype.ui_description = "真实物理镜头辉光：含电影变形炫光、胶片红晕、PSF 卷积星芒、光谱色散与镜头污渍";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_glow;
  ntype.declare = node_declare_gemini_glow;
  ntype.get_compositor_operation = get_op_gemini_glow;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_glow)

/* ====================================================================
 * 5. CompositorNodeGeminiSpectralDispersion (Gemini 光谱色散)
 * ==================================================================== */

static const EnumPropertyItem spectral_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节柯西光谱色散参数"},
    {1, "CROWN_BK7", 0, "冕牌玻璃 (Schott BK7)", "均衡的标准光学玻璃色散"},
    {2, "FLINT_SF10", 0, "重火石玻璃 (SF10)", "高折射率棱镜强烈连续光谱"},
    {3, "DIAMOND_PRISM", 0, "钻石棱镜色散", "极高柯西色散系数与绚丽彩虹光谱"},
    {4, "ANAMORPHIC_EDGE", 0, "变形宽银幕边缘光谱", "水平柱面透镜光谱色散"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct SpectralPresetDef {
  float dispersion;
  float cauchy_scale;
  float angle;
  float radial_mix;
  float contrast;
  float anamorphic_horiz;
};

static SpectralPresetDef get_spectral_preset_def(const int preset)
{
  switch (preset) {
    case 1:
      return {0.35f, 1.0f, 0.0f, 1.0f, 1.05f, 0.0f};
    case 3:
      return {0.75f, 2.40f, 25.0f, 0.85f, 1.35f, 0.0f};
    case 4:
      return {0.50f, 1.45f, 0.0f, 1.0f, 1.15f, 1.0f};
    case 2:
    default:
      return {0.45f, 1.65f, 0.0f, 1.0f, 1.15f, 0.0f};
  }
}

static void update_gemini_spectral(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const SpectralPresetDef d = get_spectral_preset_def(p);
        set_sock_float(node, "Dispersion", d.dispersion);
        set_sock_float(node, "Cauchy Scale", d.cauchy_scale);
        set_sock_float(node, "Prism Angle", d.angle);
        set_sock_float(node, "Radial Mix", d.radial_mix);
        set_sock_float(node, "Spectrum Contrast", d.contrast);
        set_sock_float(node, "Anamorphic Horizontal", d.anamorphic_horiz);
      },
      [&](const int p) {
        const SpectralPresetDef d = get_spectral_preset_def(p);
        return match_sock_float(node, "Dispersion", d.dispersion) &&
               match_sock_float(node, "Cauchy Scale", d.cauchy_scale) &&
               match_sock_float(node, "Prism Angle", d.angle) &&
               match_sock_float(node, "Radial Mix", d.radial_mix) &&
               match_sock_float(node, "Spectrum Contrast", d.contrast) &&
               match_sock_float(node, "Anamorphic Horizontal", d.anamorphic_horiz);
      });
}

static void node_declare_gemini_spectral(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Color>("位移贴图"_ustr, "Displacement Map"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(2))
      .static_items(spectral_preset_items)
      .optional_label();
  b.add_input<decl::Float>("色散强度"_ustr, "Dispersion"_ustr).default_value(0.45f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("柯西倍率"_ustr, "Cauchy Scale"_ustr).default_value(1.65f).min(0.2f).max(4.0f);
  b.add_input<decl::Float>("棱镜角度"_ustr, "Prism Angle"_ustr).default_value(0.0f).min(-180.0f).max(180.0f);
  b.add_input<decl::Float>("径向混合"_ustr, "Radial Mix"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("光谱对比度"_ustr, "Spectrum Contrast"_ustr).default_value(1.15f).min(0.5f).max(2.5f);
  b.add_input<decl::Float>("变形水平化"_ustr, "Anamorphic Horizontal"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
}

class GeminiSpectralDispersionOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const Result &disp_map = this->get_input("Displacement Map");
    const bool has_disp_map = !disp_map.is_single_value();
    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float angle_rad = this->get_input("Prism Angle").get_single_value_default<float>() *
                            (GEMINI_PI / 180.0f);

    const float4 params0(this->get_input("Dispersion").get_single_value_default<float>(),
                         angle_rad,
                         this->get_input("Radial Mix").get_single_value_default<float>(),
                         this->get_input("Spectrum Contrast").get_single_value_default<float>());
    const float4 params1(
        has_disp_map ? 1.0f : 0.0f,
        this->get_input("Cauchy Scale").get_single_value_default<float>(),
        this->get_input("Anamorphic Horizontal").get_single_value_default<float>(),
        0.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        5,
                        preset,
                        params0,
                        params1,
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        output,
                        has_disp_map ? &disp_map : nullptr);
  }
};

static NodeOperation *get_op_gemini_spectral(Context &context, const bNode &node)
{
  return new GeminiSpectralDispersionOperation(context, node);
}

static void register_node_gemini_spectral()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiSpectralDispersion"_ustr);
  ntype.ui_name = "Gemini 光谱色散";
  ntype.ui_description = "基于柯西色散公式的 12 波段 CIE 1931 连续光谱积分色散";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_spectral;
  ntype.declare = node_declare_gemini_spectral;
  ntype.get_compositor_operation = get_op_gemini_spectral;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_spectral)

/* ====================================================================
 * 6. CompositorNodeGeminiChromaticAberration (Gemini 相机色差：红蓝/红绿/黄蓝/紫绿)
 * ==================================================================== */

static const EnumPropertyItem ca_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节红/绿/蓝三通道色差偏移与轴向紫边"},
    {1, "RED_BLUE", 0, "红蓝色差 (Red / Blue)", "经典红通道外扩、蓝通道内缩的横向倍率色差"},
    {2, "RED_GREEN", 0, "红绿色差 (Red / Green)", "红通道外扩、绿通道内缩的冷暖色差分离"},
    {3, "YELLOW_BLUE", 0, "黄蓝色差 (Yellow / Blue)", "红绿合成黄色通道与蓝通道对向偏移色差"},
    {4, "MAGENTA_GREEN", 0, "紫绿色差 (Magenta / Green)", "长焦镜头典型品红/绿色轴向球色差 (LoCA)"},
    {5, "VINTAGE_35MM_F14", 0, "复古 35mm f/1.4 大光圈紫边", "径向红蓝分离叠加高光紫边溢出"},
    {6, "ANAMORPHIC_WIDE", 0, "变形宽银幕横向色差", "水平拉伸型变形镜头边缘红蓝错位"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct CAPresetDef {
  float lateral;
  float shift_r;
  float shift_g;
  float shift_b;
  float axial;
  float axial_thr;
  float falloff;
  float anamorphic;
  float4 fringe_color;
};

static CAPresetDef get_ca_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* 红绿色差 */
      return {0.55f, 0.85f, -0.85f, 0.0f, 0.0f, 0.65f, 1.5f, 0.0f, float4(1.0f, 0.25f, 0.15f, 1.0f)};
    case 3: /* 黄蓝色差 */
      return {0.55f, 0.80f, 0.80f, -0.90f, 0.0f, 0.65f, 1.5f, 0.0f, float4(0.95f, 0.85f, 0.20f, 1.0f)};
    case 4: /* 紫绿色差 */
      return {0.45f, 0.65f, -0.80f, 0.65f, 0.40f, 0.60f, 1.6f, 0.0f, float4(0.75f, 0.95f, 0.65f, 1.0f)};
    case 5: /* 复古 35mm f/1.4 紫边 */
      return {0.38f, 0.70f, 0.0f, -0.80f, 0.65f, 0.60f, 1.6f, 0.0f, float4(0.85f, 0.08f, 1.0f, 1.0f)};
    case 6: /* 变形宽银幕横向色差 */
      return {0.60f, 0.85f, 0.0f, -0.95f, 0.20f, 0.70f, 1.4f, 1.0f, float4(0.45f, 0.75f, 1.0f, 1.0f)};
    case 1: /* 红蓝色差 */
    default:
      return {0.55f, 0.85f, 0.0f, -0.90f, 0.0f, 0.65f, 1.5f, 0.0f, float4(0.85f, 0.08f, 1.0f, 1.0f)};
  }
}

static void update_gemini_ca(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const CAPresetDef d = get_ca_preset_def(p);
        set_sock_float(node, "Lateral CA", d.lateral);
        set_sock_float(node, "Shift R", d.shift_r);
        set_sock_float(node, "Shift G", d.shift_g);
        set_sock_float(node, "Shift B", d.shift_b);
        set_sock_float(node, "Axial CA", d.axial);
        set_sock_float(node, "Axial Threshold", d.axial_thr);
        set_sock_float(node, "Edge Falloff", d.falloff);
        set_sock_float(node, "Anamorphic Mix", d.anamorphic);
        set_sock_color(node, "Fringe Color", d.fringe_color);
      },
      [&](const int p) {
        const CAPresetDef d = get_ca_preset_def(p);
        return match_sock_float(node, "Lateral CA", d.lateral) &&
               match_sock_float(node, "Shift R", d.shift_r) &&
               match_sock_float(node, "Shift G", d.shift_g) &&
               match_sock_float(node, "Shift B", d.shift_b) &&
               match_sock_float(node, "Axial CA", d.axial) &&
               match_sock_float(node, "Axial Threshold", d.axial_thr) &&
               match_sock_float(node, "Edge Falloff", d.falloff) &&
               match_sock_float(node, "Anamorphic Mix", d.anamorphic) &&
               match_sock_color(node, "Fringe Color", d.fringe_color);
      });
}

static void node_declare_gemini_ca(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(ca_preset_items)
      .optional_label();
  b.add_input<decl::Float>("横向色差强度"_ustr, "Lateral CA"_ustr).default_value(0.55f).min(-2.0f).max(2.0f);
  b.add_input<decl::Float>("红通道偏移"_ustr, "Shift R"_ustr).default_value(0.85f).min(-2.0f).max(2.0f);
  b.add_input<decl::Float>("绿通道偏移"_ustr, "Shift G"_ustr).default_value(0.0f).min(-2.0f).max(2.0f);
  b.add_input<decl::Float>("蓝通道偏移"_ustr, "Shift B"_ustr).default_value(-0.90f).min(-2.0f).max(2.0f);
  b.add_input<decl::Float>("轴向高光紫边"_ustr, "Axial CA"_ustr).default_value(0.0f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("轴向高光阈值"_ustr, "Axial Threshold"_ustr).default_value(0.65f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("边缘衰减指数"_ustr, "Edge Falloff"_ustr).default_value(1.5f).min(0.5f).max(4.0f);
  b.add_input<decl::Float>("变形横向混合"_ustr, "Anamorphic Mix"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Color>("轴向溢色色调"_ustr, "Fringe Color"_ustr)
      .default_value({0.85f, 0.08f, 1.0f, 1.0f});
}

class GeminiChromaticAberrationOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float lateral_ca = this->get_input("Lateral CA").get_single_value_default<float>();
    const float axial_ca = this->get_input("Axial CA").get_single_value_default<float>();
    const float axial_thr = this->get_input("Axial Threshold").get_single_value_default<float>();
    const float edge_falloff = this->get_input("Edge Falloff").get_single_value_default<float>();
    const Color fringe = this->get_input("Fringe Color").get_single_value_default<Color>();

    Result axial_blur = this->context().create_result(ResultType::Color);
    if (axial_ca > 1e-4f) {
      symmetric_separable_blur(this->context(),
                               input,
                               axial_blur,
                               float2(math::clamp(axial_ca * 10.0f, 2.0f, 24.0f)),
                               math::FilterKernel::Gauss);
    }

    const float4 params1(this->get_input("Shift R").get_single_value_default<float>(),
                         this->get_input("Shift G").get_single_value_default<float>(),
                         this->get_input("Shift B").get_single_value_default<float>(),
                         this->get_input("Anamorphic Mix").get_single_value_default<float>());
    const float4 params2(fringe.r, fringe.g, fringe.b, 1.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        6,
                        preset,
                        float4(lateral_ca, axial_ca, axial_thr, edge_falloff),
                        params1,
                        params2,
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        output,
                        (axial_ca > 1e-4f) ? &axial_blur : nullptr);

    if (axial_blur.is_allocated()) {
      axial_blur.release();
    }
  }
};

static NodeOperation *get_op_gemini_ca(Context &context, const bNode &node)
{
  return new GeminiChromaticAberrationOperation(context, node);
}

static void register_node_gemini_ca()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiChromaticAberration"_ustr);
  ntype.ui_name = "Gemini 相机色差";
  ntype.ui_description = "真实摄影镜头色差：内置红蓝/红绿/黄蓝/紫绿预设、横向倍率错位与纵向紫边溢色";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_ca;
  ntype.declare = node_declare_gemini_ca;
  ntype.get_compositor_operation = get_op_gemini_ca;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_ca)

/* ====================================================================
 * 7. CompositorNodeGeminiColorGrade (Gemini 达芬奇调色)
 * ==================================================================== */

static const EnumPropertyItem grade_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节所有一级调色轮与曲线参数"},
    {1, "DAVINCI_NEUTRAL", 0, "中性还原 (Neutral)", "无偏色基准状态，适合从零手动调色"},
    {2, "TEAL_AND_ORANGE", 0, "好莱坞青橙色调 (Teal & Orange)", "暗部青蓝冷调与肤色/高光暖金对比"},
    {3, "KODAK_2383", 0, "柯达 2383 电影印片胶片", "浓郁暗部、奶油高光与电影级 S 型反差"},
    {4, "BLEACH_BYPASS", 0, "富士 Eterna 跳漂 (Bleach Bypass)", "保留银盐的高反差与低饱和冷峻金属感"},
    {5, "CYBERPUNK_NEON", 0, "赛博霓虹冷暖撞色", "电光品红/青色氛围与高饱和色彩提升"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct GradePresetDef {
  float exposure;
  float temp;
  float tint;
  float contrast;
  float pivot;
  float4 lift;
  float4 gamma;
  float4 gain;
  float4 offset;
  float midtone_detail;
  float color_boost;
  float saturation;
};

static GradePresetDef get_grade_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* Teal & Orange */
      return {0.0f, 8.0f, -4.0f, 1.18f, 0.435f, float4(0.45f, 0.50f, 0.56f, 1.0f), float4(0.52f, 0.50f, 0.47f, 1.0f), float4(0.56f, 0.51f, 0.45f, 1.0f), float4(0.50f, 0.50f, 0.50f, 1.0f), 0.25f, 0.20f, 1.05f};
    case 3: /* Kodak 2383 */
      return {0.05f, 6.0f, 2.0f, 1.24f, 0.42f, float4(0.48f, 0.49f, 0.52f, 1.0f), float4(0.51f, 0.50f, 0.48f, 1.0f), float4(0.54f, 0.51f, 0.47f, 1.0f), float4(0.50f, 0.50f, 0.50f, 1.0f), 0.15f, 0.12f, 1.02f};
    case 4: /* Bleach Bypass */
      return {0.0f, -6.0f, -2.0f, 1.38f, 0.45f, float4(0.49f, 0.50f, 0.51f, 1.0f), float4(0.49f, 0.50f, 0.50f, 1.0f), float4(0.52f, 0.52f, 0.51f, 1.0f), float4(0.50f, 0.50f, 0.50f, 1.0f), 0.40f, -0.10f, 0.52f};
    case 5: /* Cyberpunk Neon */
      return {0.05f, -12.0f, 16.0f, 1.22f, 0.435f, float4(0.52f, 0.47f, 0.58f, 1.0f), float4(0.50f, 0.51f, 0.54f, 1.0f), float4(0.48f, 0.54f, 0.58f, 1.0f), float4(0.50f, 0.50f, 0.50f, 1.0f), 0.30f, 0.40f, 1.15f};
    case 1: /* Neutral */
    default:
      return {0.0f, 0.0f, 0.0f, 1.0f, 0.435f, float4(0.5f, 0.5f, 0.5f, 1.0f), float4(0.5f, 0.5f, 0.5f, 1.0f), float4(0.5f, 0.5f, 0.5f, 1.0f), float4(0.5f, 0.5f, 0.5f, 1.0f), 0.0f, 0.0f, 1.0f};
  }
}

static void update_gemini_grade(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const GradePresetDef d = get_grade_preset_def(p);
        set_sock_float(node, "Exposure (EV)", d.exposure);
        set_sock_float(node, "Temperature", d.temp);
        set_sock_float(node, "Tint", d.tint);
        set_sock_float(node, "Contrast", d.contrast);
        set_sock_float(node, "Pivot", d.pivot);
        set_sock_color(node, "Lift", d.lift);
        set_sock_color(node, "Gamma", d.gamma);
        set_sock_color(node, "Gain", d.gain);
        set_sock_color(node, "Offset", d.offset);
        set_sock_float(node, "Midtone Detail", d.midtone_detail);
        set_sock_float(node, "Color Boost", d.color_boost);
        set_sock_float(node, "Saturation", d.saturation);
      },
      [&](const int p) {
        const GradePresetDef d = get_grade_preset_def(p);
        return match_sock_float(node, "Exposure (EV)", d.exposure) &&
               match_sock_float(node, "Temperature", d.temp) &&
               match_sock_float(node, "Tint", d.tint) &&
               match_sock_float(node, "Contrast", d.contrast) &&
               match_sock_float(node, "Pivot", d.pivot) &&
               match_sock_color(node, "Lift", d.lift) &&
               match_sock_color(node, "Gamma", d.gamma) &&
               match_sock_color(node, "Gain", d.gain) &&
               match_sock_color(node, "Offset", d.offset) &&
               match_sock_float(node, "Midtone Detail", d.midtone_detail) &&
               match_sock_float(node, "Color Boost", d.color_boost) &&
               match_sock_float(node, "Saturation", d.saturation);
      });
}

static void node_declare_gemini_grade(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(grade_preset_items)
      .optional_label();
  b.add_input<decl::Float>("曝光 (EV)"_ustr, "Exposure (EV)"_ustr).default_value(0.0f).min(-5.0f).max(5.0f);
  b.add_input<decl::Float>("色温"_ustr, "Temperature"_ustr).default_value(0.0f).min(-100.0f).max(100.0f);
  b.add_input<decl::Float>("色调"_ustr, "Tint"_ustr).default_value(0.0f).min(-100.0f).max(100.0f);
  b.add_input<decl::Float>("对比度"_ustr, "Contrast"_ustr).default_value(1.0f).min(0.0f).max(3.0f);
  b.add_input<decl::Float>("对比度轴心 (Pivot)"_ustr, "Pivot"_ustr).default_value(0.435f).min(0.05f).max(0.95f);

  b.add_input<decl::Color>("暗部色轮 (Lift)"_ustr, "Lift"_ustr).default_value({0.5f, 0.5f, 0.5f, 1.0f});
  b.add_input<decl::Color>("中间调色轮 (Gamma)"_ustr, "Gamma"_ustr).default_value({0.5f, 0.5f, 0.5f, 1.0f});
  b.add_input<decl::Color>("亮部色轮 (Gain)"_ustr, "Gain"_ustr).default_value({0.5f, 0.5f, 0.5f, 1.0f});
  b.add_input<decl::Color>("全局偏移 (Offset)"_ustr, "Offset"_ustr).default_value({0.5f, 0.5f, 0.5f, 1.0f});

  b.add_input<decl::Float>("中间调细节"_ustr, "Midtone Detail"_ustr).default_value(0.0f).min(-1.0f).max(1.0f);
  b.add_input<decl::Float>("自然饱和度增强 (Color Boost)"_ustr, "Color Boost"_ustr)
      .default_value(0.0f)
      .min(-1.0f)
      .max(1.0f);
  b.add_input<decl::Float>("总饱和度"_ustr, "Saturation"_ustr).default_value(1.0f).min(0.0f).max(3.0f);
}

class GeminiColorGradeOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const Color lift = this->get_input("Lift").get_single_value_default<Color>();
    const Color gamma = this->get_input("Gamma").get_single_value_default<Color>();
    const Color gain = this->get_input("Gain").get_single_value_default<Color>();
    const Color offset = this->get_input("Offset").get_single_value_default<Color>();

    const float4 params0(1.0f,
                         this->get_input("Exposure (EV)").get_single_value_default<float>(),
                         this->get_input("Temperature").get_single_value_default<float>(),
                         this->get_input("Tint").get_single_value_default<float>());
    const float4 params1(this->get_input("Contrast").get_single_value_default<float>(),
                         this->get_input("Pivot").get_single_value_default<float>(),
                         0.33f,
                         0.55f);
    const float4 params2(
        lift.r, lift.g, lift.b, this->get_input("Midtone Detail").get_single_value_default<float>());
    const float4 params3(
        gamma.r, gamma.g, gamma.b, this->get_input("Color Boost").get_single_value_default<float>());
    const float4 params4(
        gain.r, gain.g, gain.b, this->get_input("Saturation").get_single_value_default<float>());
    const float4 params5(offset.r, offset.g, offset.b, 0.0f);

    execute_gemini_uber(this->context(),
                        this->compute_domain(),
                        7,
                        preset,
                        params0,
                        params1,
                        params2,
                        params3,
                        params4,
                        params5,
                        input,
                        output);
  }
};

static NodeOperation *get_op_gemini_grade(Context &context, const bNode &node)
{
  return new GeminiColorGradeOperation(context, node);
}

static void register_node_gemini_grade()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiColorGrade"_ustr);
  ntype.ui_name = "Gemini 达芬奇调色 [实验性]";
  ntype.ui_description = "【实验性·等待进一步实现】仿达芬奇一级调色四轮 (Lift/Gamma/Gain/Offset)、轴心对比度、中间调细节与肤色保护色彩增强";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_grade;
  ntype.declare = node_declare_gemini_grade;
  ntype.get_compositor_operation = get_op_gemini_grade;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_grade)

/* ====================================================================
 * 8. CompositorNodeGeminiLensDirt (Gemini 镜头污渍)
 * ==================================================================== */

static const EnumPropertyItem dirt_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节所有镜头污渍参数"},
    {1, "MICRO_DUST", 0, "微尘与散景光斑", "光学微尘颗粒与散焦圆形光斑"},
    {2, "FINGERPRINTS", 0, "指纹与油污", "镜片表面指纹纹理与油脂晕染"},
    {3, "RAINDROPS", 0, "雨滴与水渍", "折射水滴光环与水渍斑点"},
    {4, "VINTAGE_SCRATCHES", 0, "复古镀膜划痕", "擦拭细纹与老化镀膜光泽"},
    {5, "CUSTOM_TEXTURE", 0, "仅使用外部污渍贴图", "直接采用外部连接的污渍贴图"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem dirt_type_items[] = {
    {0, "MICRO_DUST", 0, "微尘光斑", "程序化微尘与散景斑点"},
    {1, "FINGERPRINTS", 0, "指纹油污", "程序化指纹油脂纹"},
    {2, "RAINDROPS", 0, "雨滴水渍", "程序化水滴光环"},
    {3, "VINTAGE_SCRATCHES", 0, "镀膜划痕", "程序化镜片划痕"},
    {4, "CUSTOM_TEXTURE", 0, "外部贴图", "仅使用输入污渍贴图"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct DirtPresetDef {
  int dirt_type;
  float intensity;
  float threshold;
  float blur_radius;
  float scale;
  float edge_bias;
  float4 tint;
};

static DirtPresetDef get_dirt_preset_def(const int preset)
{
  switch (preset) {
    case 2:
      return {1, 0.95f, 0.40f, 38.0f, 1.0f, 0.30f, float4(1.0f, 0.95f, 0.88f, 1.0f)};
    case 3:
      return {2, 1.15f, 0.35f, 30.0f, 1.15f, 0.25f, float4(0.92f, 0.96f, 1.0f, 1.0f)};
    case 4:
      return {3, 0.85f, 0.45f, 28.0f, 1.0f, 0.45f, float4(1.0f, 0.90f, 0.80f, 1.0f)};
    case 5:
      return {4, 1.00f, 0.40f, 32.0f, 1.0f, 0.20f, float4(1.0f, 1.0f, 1.0f, 1.0f)};
    case 1:
    default:
      return {0, 0.80f, 0.45f, 32.0f, 1.0f, 0.35f, float4(1.0f, 0.94f, 0.86f, 1.0f)};
  }
}

static void update_gemini_dirt(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const DirtPresetDef d = get_dirt_preset_def(p);
        set_sock_menu(node, "Dirt Type", d.dirt_type);
        set_sock_float(node, "Intensity", d.intensity);
        set_sock_float(node, "Highlight Threshold", d.threshold);
        set_sock_float(node, "Blur Radius", d.blur_radius);
        set_sock_float(node, "Dirt Scale", d.scale);
        set_sock_float(node, "Edge Bias", d.edge_bias);
        set_sock_color(node, "Tint", d.tint);
      },
      [&](const int p) {
        const DirtPresetDef d = get_dirt_preset_def(p);
        return match_sock_menu(node, "Dirt Type", d.dirt_type) &&
               match_sock_float(node, "Intensity", d.intensity) &&
               match_sock_float(node, "Highlight Threshold", d.threshold) &&
               match_sock_float(node, "Blur Radius", d.blur_radius) &&
               match_sock_float(node, "Dirt Scale", d.scale) &&
               match_sock_float(node, "Edge Bias", d.edge_bias) &&
               match_sock_color(node, "Tint", d.tint);
      });
}

static void node_declare_gemini_dirt(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("污渍遮罩"_ustr, "Dirt Mask"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Color>("自定义污渍贴图"_ustr, "Dirt Texture"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(dirt_preset_items)
      .optional_label();
  b.add_input<decl::Menu>("污渍类型"_ustr, "Dirt Type"_ustr)
      .default_value(MenuValue(0))
      .static_items(dirt_type_items)
      .optional_label();
  b.add_input<decl::Float>("污渍强度"_ustr, "Intensity"_ustr).default_value(0.80f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("高光激发阈值"_ustr, "Highlight Threshold"_ustr).default_value(0.45f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("高光扩散半径"_ustr, "Blur Radius"_ustr).default_value(32.0f).min(2.0f).max(150.0f);
  b.add_input<decl::Float>("污渍缩放"_ustr, "Dirt Scale"_ustr).default_value(1.0f).min(0.2f).max(5.0f);
  b.add_input<decl::Float>("边缘分布权重"_ustr, "Edge Bias"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Color>("污渍色调"_ustr, "Tint"_ustr).default_value({1.0f, 0.94f, 0.86f, 1.0f});
}

class GeminiLensDirtOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_mask = this->get_result("Dirt Mask");
    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_mask.should_compute()) {
        out_mask.share_data(input);
      }
      return;
    }

    const Result &dirt_tex = this->get_input("Dirt Texture");
    const bool has_custom_tex = !dirt_tex.is_single_value();
    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const int dirt_type = this->get_input("Dirt Type").get_single_value_default<MenuValue>().value;
    const float blur_radius = math::clamp(
        this->get_input("Blur Radius").get_single_value_default<float>(), 2.0f, 150.0f);
    const Color tint = this->get_input("Tint").get_single_value_default<Color>();

    Result blurred_light = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(
        this->context(), input, blurred_light, float2(blur_radius), math::FilterKernel::Gauss);

    const float4 params0(this->get_input("Intensity").get_single_value_default<float>(),
                         this->get_input("Highlight Threshold").get_single_value_default<float>(),
                         this->get_input("Dirt Scale").get_single_value_default<float>(),
                         this->get_input("Edge Bias").get_single_value_default<float>());
    const float4 params1(tint.r, tint.g, tint.b, has_custom_tex ? 1.0f : 0.0f);
    const float4 params2(float(dirt_type), 0.0f, 0.0f, 0.0f);
    const Domain domain = this->compute_domain();

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          8,
                          preset,
                          params0,
                          params1,
                          params2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image,
                          &blurred_light,
                          has_custom_tex ? &dirt_tex : nullptr);
    }
    if (out_mask.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          80,
                          preset,
                          params0,
                          params1,
                          params2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_mask,
                          &blurred_light,
                          has_custom_tex ? &dirt_tex : nullptr);
    }

    blurred_light.release();
  }
};

static NodeOperation *get_op_gemini_dirt(Context &context, const bNode &node)
{
  return new GeminiLensDirtOperation(context, node);
}

static void register_node_gemini_dirt()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiLensDirt"_ustr);
  ntype.ui_name = "Gemini 镜头污渍 [实验性]";
  ntype.ui_description = "【实验性·等待进一步实现】高光能量激发的镜头微尘、指纹油污、雨滴水渍与镀膜划痕";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_dirt;
  ntype.declare = node_declare_gemini_dirt;
  ntype.get_compositor_operation = get_op_gemini_dirt;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_dirt)

/* ====================================================================
 * 9. CompositorNodeGeminiVignette (Gemini 相机暗角)
 * ==================================================================== */

static const EnumPropertyItem vignette_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节物理暗角参数"},
    {1, "FULLFRAME_24MM_F14", 0, "全画幅 24mm f/1.4 (Cos^4)", "物理广角 cos^4(theta) 自然照度衰减"},
    {2, "LEICA_NOCTILUX_50_F095", 0, "徕卡夜神 Noctilux 50mm f/0.95", "超大光圈边缘强猫眼口径蚀暗角"},
    {3, "PANAVISION_ANAMORPHIC_2X", 0, "Panavision 2x 变形宽银幕椭圆", "2:1 变形镜筒椭圆形暗角衰减"},
    {4, "MEDIUM_FORMAT_65MM", 0, "中画幅 65mm 自然渐晕", "平滑柔和的中画幅物理照度衰减"},
    {5, "HELIOS_44_2_SWIRL", 0, "复古八羽怪 Helios 44-2 机械暗角", "强力老镜机械遮挡边缘暗角"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct VignettePresetDef {
  float amount;
  float focal_mm;
  float cat_eye;
  float anamorphic;
  float roundness;
  float corner_sat;
};

static VignettePresetDef get_vignette_preset_def(const int preset)
{
  switch (preset) {
    case 2:
      return {0.90f, 50.0f, 0.60f, 1.0f, 1.0f, 0.25f};
    case 3:
      return {0.85f, 35.0f, 0.35f, 1.85f, 1.0f, 0.20f};
    case 4:
      return {0.55f, 65.0f, 0.10f, 1.0f, 1.0f, 0.12f};
    case 5:
      return {1.00f, 58.0f, 0.72f, 1.0f, 0.95f, 0.30f};
    case 1:
    default:
      return {0.75f, 24.0f, 0.30f, 1.0f, 1.0f, 0.20f};
  }
}

static void update_gemini_vignette(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const VignettePresetDef d = get_vignette_preset_def(p);
        set_sock_float(node, "Amount", d.amount);
        set_sock_float(node, "Focal Length (mm)", d.focal_mm);
        set_sock_float(node, "Cat-Eye Mechanical", d.cat_eye);
        set_sock_float(node, "Anamorphic Ratio", d.anamorphic);
        set_sock_float(node, "Roundness", d.roundness);
        set_sock_float(node, "Corner Saturation", d.corner_sat);
      },
      [&](const int p) {
        const VignettePresetDef d = get_vignette_preset_def(p);
        return match_sock_float(node, "Amount", d.amount) &&
               match_sock_float(node, "Focal Length (mm)", d.focal_mm) &&
               match_sock_float(node, "Cat-Eye Mechanical", d.cat_eye) &&
               match_sock_float(node, "Anamorphic Ratio", d.anamorphic) &&
               match_sock_float(node, "Roundness", d.roundness) &&
               match_sock_float(node, "Corner Saturation", d.corner_sat);
      });
}

static void node_declare_gemini_vignette(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("暗角遮罩"_ustr, "Vignette Mask"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(vignette_preset_items)
      .optional_label();
  b.add_input<decl::Float>("暗角强度"_ustr, "Amount"_ustr).default_value(0.75f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("等效焦距 (mm)"_ustr, "Focal Length (mm)"_ustr).default_value(24.0f).min(10.0f).max(200.0f);
  b.add_input<decl::Float>("机械口径蚀 (猫眼)"_ustr, "Cat-Eye Mechanical"_ustr)
      .default_value(0.30f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);
  b.add_input<decl::Float>("变形椭圆比"_ustr, "Anamorphic Ratio"_ustr).default_value(1.0f).min(0.5f).max(3.0f);
  b.add_input<decl::Float>("圆润度"_ustr, "Roundness"_ustr).default_value(1.0f).min(0.2f).max(2.0f);
  b.add_input<decl::Float>("边缘饱和度补偿"_ustr, "Corner Saturation"_ustr).default_value(0.20f).min(-1.0f).max(1.0f);
}

class GeminiVignetteOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_mask = this->get_result("Vignette Mask");
    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_mask.should_compute()) {
        out_mask.share_data(input);
      }
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float4 params0(this->get_input("Amount").get_single_value_default<float>(),
                         this->get_input("Focal Length (mm)").get_single_value_default<float>(),
                         this->get_input("Cat-Eye Mechanical").get_single_value_default<float>(),
                         this->get_input("Anamorphic Ratio").get_single_value_default<float>());
    const float4 params1(this->get_input("Roundness").get_single_value_default<float>(),
                         this->get_input("Corner Saturation").get_single_value_default<float>(),
                         0.0f,
                         0.0f);
    const Domain domain = this->compute_domain();

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          9,
                          preset,
                          params0,
                          params1,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image);
    }
    if (out_mask.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          90,
                          preset,
                          params0,
                          params1,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_mask);
    }
  }
};

static NodeOperation *get_op_gemini_vignette(Context &context, const bNode &node)
{
  return new GeminiVignetteOperation(context, node);
}

static void register_node_gemini_vignette()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiVignette"_ustr);
  ntype.ui_name = "Gemini 相机暗角";
  ntype.ui_description = "物理 cos^4(theta) 镜头照度衰减与机械猫眼口径蚀真实相机暗角";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_vignette;
  ntype.declare = node_declare_gemini_vignette;
  ntype.get_compositor_operation = get_op_gemini_vignette;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_vignette)

/* ====================================================================
 * 10. CompositorNodeGeminiLensDistortion (Gemini 镜头畸变)
 * ==================================================================== */

static const EnumPropertyItem lens_dist_preset_items[] = {
    {0, "CUSTOM_BROWN_CONRADY", 0, "自定义 (Brown-Conrady)", "手动调节 k1/k2/k3/p1/p2 与变形挤压比"},
    {1, "ARRI_MASTER_ANAMORPHIC_40", 0, "ARRI Master Anamorphic 40mm", "变形宽银幕桶形畸变与水平挤压呼吸感"},
    {2, "COOKE_S4_18MM", 0, "Cooke S4/i 18mm 广角桶形", "电影广角定焦镜头桶形畸变标定参数"},
    {3, "GOPRO_SUPERVIEW_FISHEYE", 0, "GoPro SuperView 运动鱼眼", "大曲率超广角运动相机鱼眼桶形畸变"},
    {4, "VINTAGE_85MM_PINCUSHION", 0, "复古 85mm 长焦枕形", "经典长焦镜头向内枕形畸变"},
    {5, "ARCHITECTURAL_TILTSHIFT", 0, "建筑移轴切向畸变", "带切向离心系数 p1/p2 的移轴镜透视畸变"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct LensDistPresetDef {
  float strength;
  float k1;
  float k2;
  float k3;
  float p1;
  float p2;
  float squeeze;
};

static LensDistPresetDef get_lens_dist_preset_def(const int preset)
{
  switch (preset) {
    case 1:
      return {1.0f, -0.10f, 0.022f, 0.0f, 0.0f, 0.0f, 1.35f};
    case 3:
      return {1.0f, -0.38f, 0.12f, -0.018f, 0.0f, 0.0f, 1.0f};
    case 4:
      return {1.0f, 0.15f, -0.025f, 0.0f, 0.0f, 0.0f, 1.0f};
    case 5:
      return {1.0f, -0.04f, 0.0f, 0.0f, 0.065f, -0.035f, 1.0f};
    case 2:
    default:
      return {1.0f, -0.18f, 0.035f, -0.005f, 0.0f, 0.0f, 1.0f};
  }
}

static void update_gemini_lens_dist(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const LensDistPresetDef d = get_lens_dist_preset_def(p);
        set_sock_float(node, "Strength", d.strength);
        set_sock_float(node, "K1 (Radial r^2)", d.k1);
        set_sock_float(node, "K2 (Radial r^4)", d.k2);
        set_sock_float(node, "K3 (Radial r^6)", d.k3);
        set_sock_float(node, "P1 (Tangential Y)", d.p1);
        set_sock_float(node, "P2 (Tangential X)", d.p2);
        set_sock_float(node, "Anamorphic Squeeze", d.squeeze);
      },
      [&](const int p) {
        const LensDistPresetDef d = get_lens_dist_preset_def(p);
        return match_sock_float(node, "Strength", d.strength) &&
               match_sock_float(node, "K1 (Radial r^2)", d.k1) &&
               match_sock_float(node, "K2 (Radial r^4)", d.k2) &&
               match_sock_float(node, "K3 (Radial r^6)", d.k3) &&
               match_sock_float(node, "P1 (Tangential Y)", d.p1) &&
               match_sock_float(node, "P2 (Tangential X)", d.p2) &&
               match_sock_float(node, "Anamorphic Squeeze", d.squeeze);
      });
}

static void node_declare_gemini_lens_dist(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("畸变 UV"_ustr, "Distorted UV"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(2))
      .static_items(lens_dist_preset_items)
      .optional_label();
  b.add_input<decl::Float>("畸变总强度"_ustr, "Strength"_ustr).default_value(1.0f).min(-2.0f).max(2.0f);
  b.add_input<decl::Float>("径向 K1 (r²)"_ustr, "K1 (Radial r^2)"_ustr).default_value(-0.18f).min(-1.0f).max(1.0f);
  b.add_input<decl::Float>("径向 K2 (r⁴)"_ustr, "K2 (Radial r^4)"_ustr).default_value(0.035f).min(-1.0f).max(1.0f);
  b.add_input<decl::Float>("径向 K3 (r⁶)"_ustr, "K3 (Radial r^6)"_ustr).default_value(-0.005f).min(-1.0f).max(1.0f);
  b.add_input<decl::Float>("切向 P1 (Y)"_ustr, "P1 (Tangential Y)"_ustr).default_value(0.0f).min(-0.5f).max(0.5f);
  b.add_input<decl::Float>("切向 P2 (X)"_ustr, "P2 (Tangential X)"_ustr).default_value(0.0f).min(-0.5f).max(0.5f);
  b.add_input<decl::Float>("变形挤压比"_ustr, "Anamorphic Squeeze"_ustr).default_value(1.0f).min(0.5f).max(2.5f);
  b.add_input<decl::Bool>("自动适配裁切黑边"_ustr, "Auto-Fit Borders"_ustr).default_value(true);
}

class GeminiLensDistortionOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_uv = this->get_result("Distorted UV");
    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_uv.should_compute()) {
        out_uv.share_data(input);
      }
      return;
    }

    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float strength = this->get_input("Strength").get_single_value_default<float>();
    const float k1 = this->get_input("K1 (Radial r^2)").get_single_value_default<float>();
    const float k2 = this->get_input("K2 (Radial r^4)").get_single_value_default<float>();
    const float k3 = this->get_input("K3 (Radial r^6)").get_single_value_default<float>();
    const float p1 = this->get_input("P1 (Tangential Y)").get_single_value_default<float>();
    const float p2 = this->get_input("P2 (Tangential X)").get_single_value_default<float>();
    const float squeeze = this->get_input("Anamorphic Squeeze").get_single_value_default<float>();
    const bool auto_fit = this->get_input("Auto-Fit Borders").get_single_value_default<bool>();

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const float eff_squeeze = math::max(squeeze, 0.25f);

    float fit_scale = 1.0f;
    if (auto_fit) {
      const float eff_k1 = k1 * strength;
      const float eff_k2 = k2 * strength;
      const float eff_k3 = k3 * strength;
      const float eff_p1 = p1 * strength;
      const float eff_p2 = p2 * strength;
      const float aspect = (size.x > 0 && size.y > 0) ? (float(size.x) / float(size.y)) :
                                                        (16.0f / 9.0f);
      const float a = aspect / eff_squeeze;
      const float inv_a = eff_squeeze / aspect;
      const float limit_x = (size.x > 0) ?
                                math::clamp(1.0f - 2.0f / math::max(float(size.x), 64.0f),
                                            0.95f,
                                            0.996f) :
                                0.996f;
      const float limit_y = (size.y > 0) ?
                                math::clamp(1.0f - 2.0f / math::max(float(size.y), 64.0f),
                                            0.95f,
                                            0.996f) :
                                0.996f;

      auto fits_bounds = [&](const float scale) -> bool {
        auto point_ok = [&](const float px, const float py) -> bool {
          const float x = px * a;
          const float y = py;
          const float x2 = x * x;
          const float y2 = y * y;
          const float r2 = x2 + y2;
          const float r4 = r2 * r2;
          const float r6 = r4 * r2;
          const float radial = 1.0f + eff_k1 * r2 + eff_k2 * r4 + eff_k3 * r6;
          const float drad_dr2 = eff_k1 + 2.0f * eff_k2 * r2 + 3.0f * eff_k3 * r4;
          const float xy = x * y;
          const float xd = x * radial + 2.0f * eff_p1 * xy + eff_p2 * (r2 + 2.0f * x2);
          const float yd = y * radial + eff_p1 * (r2 + 2.0f * y2) + 2.0f * eff_p2 * xy;
          const float dxd_dx = radial + 2.0f * x2 * drad_dr2 + 2.0f * eff_p1 * y +
                               6.0f * eff_p2 * x;
          const float dxd_dy = 2.0f * xy * drad_dr2 + 2.0f * eff_p1 * x + 2.0f * eff_p2 * y;
          const float dyd_dy = radial + 2.0f * y2 * drad_dr2 + 6.0f * eff_p1 * y +
                               2.0f * eff_p2 * x;
          const float det = dxd_dx * dyd_dy - dxd_dy * dxd_dy;
          return (std::abs(xd * inv_a) <= limit_x) && (std::abs(yd) <= limit_y) &&
                 (radial > 0.05f) && (dxd_dx > 0.02f) && (dyd_dy > 0.02f) && (det > 0.02f);
        };

        const float corners[8][2] = {
            {scale, scale},
            {scale, -scale},
            {-scale, scale},
            {-scale, -scale},
            {scale, 0.0f},
            {-scale, 0.0f},
            {0.0f, scale},
            {0.0f, -scale},
        };
        for (int i = 0; i < 8; i++) {
          if (!point_ok(corners[i][0], corners[i][1])) {
            return false;
          }
        }
        constexpr int edge_steps = 64;
        for (int i = 1; i < edge_steps; i++) {
          const float t = (-1.0f + 2.0f * float(i) / float(edge_steps)) * scale;
          if (!point_ok(scale, t) || !point_ok(-scale, t) || !point_ok(t, scale) ||
              !point_ok(t, -scale))
          {
            return false;
          }
        }
        constexpr int interior_steps = 20;
        for (int i = 1; i < interior_steps; i++) {
          const float px = (-1.0f + 2.0f * float(i) / float(interior_steps)) * scale;
          for (int j = 1; j < interior_steps; j++) {
            const float py = (-1.0f + 2.0f * float(j) / float(interior_steps)) * scale;
            if (!point_ok(px, py)) {
              return false;
            }
          }
        }
        return true;
      };

      if (!fits_bounds(1.0f)) {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int iter = 0; iter < 26; iter++) {
          const float mid = 0.5f * (lo + hi);
          if (fits_bounds(mid)) {
            lo = mid;
          }
          else {
            hi = mid;
          }
        }
        fit_scale = math::max(lo, 0.02f);
      }
    }

    const float4 params0(strength, k1, k2, k3);
    const float4 params1(p1, p2, eff_squeeze, fit_scale);

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          10,
                          preset,
                          params0,
                          params1,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image);
    }
    if (out_uv.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          100,
                          preset,
                          params0,
                          params1,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_uv);
    }
  }
};

static NodeOperation *get_op_gemini_lens_dist(Context &context, const bNode &node)
{
  return new GeminiLensDistortionOperation(context, node);
}

static void register_node_gemini_lens_dist()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiLensDistortion"_ustr);
  ntype.ui_name = "Gemini 镜头畸变";
  ntype.ui_description = "Brown-Conrady 5 参数径向/切向畸变与变形挤压比，含真实电影相机预设";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_lens_dist;
  ntype.declare = node_declare_gemini_lens_dist;
  ntype.get_compositor_operation = get_op_gemini_lens_dist;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_lens_dist)

/* ====================================================================
 * 11. CompositorNodeGeminiFilmHalation (Gemini 胶片模拟与乳剂光晕)
 * ==================================================================== */

static const EnumPropertyItem film_halation_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节胶片红晕、密度曲线与银盐颗粒参数"},
    {1, "KODAK_VISION3_500T", 0, "Kodak Vision3 500T (电影夜拍)", "经典好莱坞钨丝灯电影负片，细腻红晕与有机银盐颗粒"},
    {2, "CINESTILL_800T", 0, "CineStill 800T (强红晕霓虹)", "去除防光晕碳层后的标志性朱红强光晕与冷调阴影"},
    {3, "KODAK_2383_PRINT", 0, "Kodak 2383 电影拷贝", "高反差院线胶片密度曲线与沉稳暗部"},
    {4, "FUJI_ETERNA_250D", 0, "Fuji Eterna 250D (日系柔和)", "低反差柔和肩部高光压缩与空气感微抬阴影"},
    {5, "VINTAGE_16MM", 0, "16mm 复古纪录胶片", "粗犷银盐颗粒、柔和怀旧高光与浓郁红晕"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct FilmHalationPresetDef {
  float hal_strength;
  float hal_threshold;
  float hal_radius;
  float4 hal_tint;
  float contrast;
  float shoulder;
  float shadow_lift;
  float grain_amount;
  float grain_size;
};

static FilmHalationPresetDef get_film_halation_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* CineStill 800T */
      return {1.35f, 0.72f, 26.0f, float4(1.25f, 0.72f, 0.48f, 1.0f), 1.08f, 0.45f, 0.008f, 0.35f, 1.4f};
    case 3: /* Kodak 2383 电影拷贝 */
      return {0.55f, 0.85f, 16.0f, float4(1.05f, 0.82f, 0.68f, 1.0f), 1.18f, 0.65f, -0.015f, 0.20f, 1.1f};
    case 4: /* Fuji Eterna 250D */
      return {0.42f, 0.88f, 18.0f, float4(1.00f, 0.88f, 0.78f, 1.0f), 0.94f, 0.80f, 0.028f, 0.18f, 1.1f};
    case 5: /* 16mm 复古纪录胶片 */
      return {0.95f, 0.75f, 22.0f, float4(1.15f, 0.80f, 0.58f, 1.0f), 1.06f, 0.55f, 0.020f, 0.65f, 2.2f};
    case 1: /* Kodak Vision3 500T */
    default:
      return {0.75f, 0.80f, 18.0f, float4(1.10f, 0.80f, 0.62f, 1.0f), 1.04f, 0.40f, 0.005f, 0.25f, 1.2f};
  }
}

static void update_gemini_film_halation(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const FilmHalationPresetDef d = get_film_halation_preset_def(p);
        set_sock_float(node, "Halation Strength", d.hal_strength);
        set_sock_float(node, "Halation Threshold", d.hal_threshold);
        set_sock_float(node, "Halation Radius", d.hal_radius);
        set_sock_color(node, "Halation Tint", d.hal_tint);
        set_sock_float(node, "Film Contrast", d.contrast);
        set_sock_float(node, "Highlight Roll-off", d.shoulder);
        set_sock_float(node, "Shadow Lift", d.shadow_lift);
        set_sock_float(node, "Grain Amount", d.grain_amount);
        set_sock_float(node, "Grain Size", d.grain_size);
      },
      [&](const int p) {
        const FilmHalationPresetDef d = get_film_halation_preset_def(p);
        return match_sock_float(node, "Halation Strength", d.hal_strength) &&
               match_sock_float(node, "Halation Threshold", d.hal_threshold) &&
               match_sock_float(node, "Halation Radius", d.hal_radius) &&
               match_sock_color(node, "Halation Tint", d.hal_tint) &&
               match_sock_float(node, "Film Contrast", d.contrast) &&
               match_sock_float(node, "Highlight Roll-off", d.shoulder) &&
               match_sock_float(node, "Shadow Lift", d.shadow_lift) &&
               match_sock_float(node, "Grain Amount", d.grain_amount) &&
               match_sock_float(node, "Grain Size", d.grain_size);
      });
}

static void node_declare_gemini_film_halation(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("纯红晕遮罩"_ustr, "Halation"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(film_halation_preset_items)
      .optional_label();
  b.add_input<decl::Float>("红晕强度"_ustr, "Halation Strength"_ustr).default_value(0.75f).min(0.0f).max(3.0f);
  b.add_input<decl::Float>("红晕阈值"_ustr, "Halation Threshold"_ustr).default_value(0.80f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("红晕半径"_ustr, "Halation Radius"_ustr).default_value(18.0f).min(1.0f).max(150.0f);
  b.add_input<decl::Color>("红晕色相"_ustr, "Halation Tint"_ustr).default_value({1.10f, 0.80f, 0.62f, 1.0f});
  b.add_input<decl::Float>("胶片反差"_ustr, "Film Contrast"_ustr).default_value(1.04f).min(0.5f).max(2.0f);
  b.add_input<decl::Float>("高光肩部压缩"_ustr, "Highlight Roll-off"_ustr).default_value(0.40f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("阴影趾部微抬"_ustr, "Shadow Lift"_ustr).default_value(0.005f).min(-0.1f).max(0.2f);
  b.add_input<decl::Float>("银盐颗粒强度"_ustr, "Grain Amount"_ustr).default_value(0.25f).min(0.0f).max(1.0f);
  b.add_input<decl::Float>("颗粒粗细"_ustr, "Grain Size"_ustr).default_value(1.2f).min(1.0f).max(4.0f);
  b.add_input<decl::Float>("颗粒随机种子"_ustr, "Grain Seed"_ustr).default_value(1.0f).min(0.0f).max(1000.0f);
}

class GeminiFilmHalationOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_hal = this->get_result("Halation");

    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_hal.should_compute()) {
        out_hal.share_data(input);
      }
      return;
    }

    const Domain domain = this->compute_domain();
    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float hal_strength = this->get_input("Halation Strength").get_single_value_default<float>();
    const float hal_threshold = this->get_input("Halation Threshold").get_single_value_default<float>();
    const float hal_radius = math::clamp(
        this->get_input("Halation Radius").get_single_value_default<float>(), 1.0f, 150.0f);
    const Color hal_tint = this->get_input("Halation Tint").get_single_value_default<Color>();
    const float contrast = this->get_input("Film Contrast").get_single_value_default<float>();
    const float shoulder = this->get_input("Highlight Roll-off").get_single_value_default<float>();
    const float shadow_lift = this->get_input("Shadow Lift").get_single_value_default<float>();
    const float grain_amount = this->get_input("Grain Amount").get_single_value_default<float>();
    const float grain_size = this->get_input("Grain Size").get_single_value_default<float>();
    const float grain_seed = this->get_input("Grain Seed").get_single_value_default<float>();

    Result highlights = this->context().create_result(ResultType::Color);
    execute_gemini_uber(this->context(),
                        domain,
                        40,
                        preset,
                        float4(hal_threshold, 0.45f, 0.0f, 0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        highlights);

    Result hal_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(this->context(),
                             highlights,
                             hal_blur,
                             float2(hal_radius),
                             math::FilterKernel::Gauss);
    highlights.release();

    const float4 p0(hal_strength, contrast, shoulder, shadow_lift);
    const float4 p1(grain_amount, grain_size, grain_seed, 0.0f);
    const float4 p2(hal_tint.r, hal_tint.g, hal_tint.b, 1.0f);

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          11,
                          preset,
                          p0,
                          p1,
                          p2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image,
                          &hal_blur);
    }

    if (out_hal.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          110,
                          preset,
                          p0,
                          p1,
                          p2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_hal,
                          &hal_blur);
    }

    hal_blur.release();
  }
};

static NodeOperation *get_op_gemini_film_halation(Context &context, const bNode &node)
{
  return new GeminiFilmHalationOperation(context, node);
}

static void register_node_gemini_film_halation()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiFilmHalation"_ustr);
  ntype.ui_name = "Gemini 胶片光晕";
  ntype.ui_description = "物理胶片乳剂背散射红晕、S型密度曲线与亮度自适应银盐颗粒";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_film_halation;
  ntype.declare = node_declare_gemini_film_halation;
  ntype.get_compositor_operation = get_op_gemini_film_halation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_film_halation)

/* ====================================================================
 * 12. CompositorNodeGeminiLensFlare (Gemini 光学鬼影与眩光)
 * ==================================================================== */

static const EnumPropertyItem lens_flare_preset_items[] = {
    {0, "CUSTOM", 0, "自定义", "手动调节光学鬼影、光环与镀膜拉丝参数"},
    {1, "ZEISS_T_STAR", 0, "蔡司 T* 蓝紫镀膜", "高对比蓝紫抗反射镀膜鬼影与干净光环"},
    {2, "COOKE_WARM_GOLD", 0, "库克暖金电影镀膜", "经典暖琥珀色电影镜片内部折射鬼影"},
    {3, "ANAMORPHIC_CYAN_FLARE", 0, "变形宽银幕青蓝眩光", "青蓝水平拉丝炫光 + 椭圆镜片鬼影"},
    {4, "VINTAGE_UNCOATED", 0, "复古无镀膜彩虹眩光", "强烈镜片色散鬼影与浓郁复古光环"},
    {5, "SUNBURST_HEX", 0, "强日光高阈值炫光", "仅对极亮光源响应的暖白多片光学鬼影"},
    {0, nullptr, 0, nullptr, nullptr},
};

struct LensFlarePresetDef {
  float threshold;
  float knee;
  float intensity;
  float ghost_strength;
  float ghost_spread;
  float chroma_shift;
  float halo_strength;
  float streak_strength;
  float4 tint;
};

static LensFlarePresetDef get_lens_flare_preset_def(const int preset)
{
  switch (preset) {
    case 2: /* 库克暖金电影镀膜 */
      return {0.82f, 0.45f, 1.0f, 0.90f, 1.05f, 0.55f, 0.70f, 0.15f, float4(1.22f, 0.94f, 0.65f, 1.0f)};
    case 3: /* 变形宽银幕青蓝眩光 */
      return {0.75f, 0.45f, 1.15f, 0.75f, 1.15f, 0.65f, 0.45f, 1.45f, float4(0.62f, 0.95f, 1.35f, 1.0f)};
    case 4: /* 复古无镀膜彩虹眩光 */
      return {0.68f, 0.55f, 1.25f, 1.20f, 1.25f, 1.40f, 1.10f, 0.25f, float4(1.10f, 0.98f, 0.88f, 1.0f)};
    case 5: /* 强日光高阈值炫光 */
      return {1.20f, 0.35f, 1.10f, 1.00f, 0.95f, 0.75f, 0.85f, 0.35f, float4(1.15f, 1.05f, 0.90f, 1.0f)};
    case 1: /* 蔡司 T* 蓝紫镀膜 */
    default:
      return {0.85f, 0.45f, 1.0f, 0.85f, 1.0f, 0.45f, 0.55f, 0.10f, float4(0.80f, 0.88f, 1.25f, 1.0f)};
  }
}

static void update_gemini_lens_flare(bNodeTree * /*ntree*/, bNode *node)
{
  gemini_sync_preset(
      node,
      [&](const int p) {
        const LensFlarePresetDef d = get_lens_flare_preset_def(p);
        set_sock_float(node, "Threshold", d.threshold);
        set_sock_float(node, "Soft Knee", d.knee);
        set_sock_float(node, "Intensity", d.intensity);
        set_sock_float(node, "Ghost Strength", d.ghost_strength);
        set_sock_float(node, "Ghost Spread", d.ghost_spread);
        set_sock_float(node, "Chromatic Shift", d.chroma_shift);
        set_sock_float(node, "Halo Strength", d.halo_strength);
        set_sock_float(node, "Streak Strength", d.streak_strength);
        set_sock_color(node, "Tint", d.tint);
      },
      [&](const int p) {
        const LensFlarePresetDef d = get_lens_flare_preset_def(p);
        return match_sock_float(node, "Threshold", d.threshold) &&
               match_sock_float(node, "Soft Knee", d.knee) &&
               match_sock_float(node, "Intensity", d.intensity) &&
               match_sock_float(node, "Ghost Strength", d.ghost_strength) &&
               match_sock_float(node, "Ghost Spread", d.ghost_spread) &&
               match_sock_float(node, "Chromatic Shift", d.chroma_shift) &&
               match_sock_float(node, "Halo Strength", d.halo_strength) &&
               match_sock_float(node, "Streak Strength", d.streak_strength) &&
               match_sock_color(node, "Tint", d.tint);
      });
}

static void node_declare_gemini_lens_flare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("图像"_ustr, "Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("图像"_ustr, "Image"_ustr).structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("纯眩光层"_ustr, "Flare"_ustr).structure_type(StructureType::Dynamic);

  b.add_input<decl::Menu>("预设"_ustr, "Preset"_ustr)
      .default_value(MenuValue(1))
      .static_items(lens_flare_preset_items)
      .optional_label();
  b.add_input<decl::Float>("触发阈值"_ustr, "Threshold"_ustr).default_value(0.85f).min(0.0f).max(10.0f);
  b.add_input<decl::Float>("柔和过渡"_ustr, "Soft Knee"_ustr).default_value(0.45f).min(0.0f).max(1.0f);
  b.add_input<decl::Float>("眩光总强度"_ustr, "Intensity"_ustr).default_value(1.0f).min(0.0f).max(5.0f);
  b.add_input<decl::Float>("鬼影强度"_ustr, "Ghost Strength"_ustr).default_value(0.85f).min(0.0f).max(3.0f);
  b.add_input<decl::Float>("鬼影扩散比例"_ustr, "Ghost Spread"_ustr).default_value(1.0f).min(0.2f).max(2.5f);
  b.add_input<decl::Float>("镀膜色散"_ustr, "Chromatic Shift"_ustr).default_value(0.45f).min(0.0f).max(2.0f);
  b.add_input<decl::Float>("光环强度"_ustr, "Halo Strength"_ustr).default_value(0.55f).min(0.0f).max(3.0f);
  b.add_input<decl::Float>("水平拉丝强度"_ustr, "Streak Strength"_ustr).default_value(0.10f).min(0.0f).max(3.0f);
  b.add_input<decl::Color>("镀膜主色调"_ustr, "Tint"_ustr).default_value({0.80f, 0.88f, 1.25f, 1.0f});
}

class GeminiLensFlareOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image");
    Result &out_image = this->get_result("Image");
    Result &out_flare = this->get_result("Flare");

    if (input.is_single_value()) {
      if (out_image.should_compute()) {
        out_image.share_data(input);
      }
      if (out_flare.should_compute()) {
        out_flare.share_data(input);
      }
      return;
    }

    const Domain domain = this->compute_domain();
    const int preset = this->get_input("Preset").get_single_value_default<MenuValue>().value;
    const float threshold = this->get_input("Threshold").get_single_value_default<float>();
    const float knee = this->get_input("Soft Knee").get_single_value_default<float>();
    const float intensity = this->get_input("Intensity").get_single_value_default<float>();
    const float ghost_strength = this->get_input("Ghost Strength").get_single_value_default<float>();
    const float ghost_spread = this->get_input("Ghost Spread").get_single_value_default<float>();
    const float chroma_shift = this->get_input("Chromatic Shift").get_single_value_default<float>();
    const float halo_strength = this->get_input("Halo Strength").get_single_value_default<float>();
    const float streak_strength = this->get_input("Streak Strength").get_single_value_default<float>();
    const Color tint = this->get_input("Tint").get_single_value_default<Color>();

    Result highlights = this->context().create_result(ResultType::Color);
    execute_gemini_uber(this->context(),
                        domain,
                        40,
                        preset,
                        float4(threshold, knee, 0.0f, 0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        float4(0.0f),
                        input,
                        highlights);

    Result ghost_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(this->context(),
                             highlights,
                             ghost_blur,
                             float2(10.0f),
                             math::FilterKernel::Gauss);

    Result halo_blur = this->context().create_result(ResultType::Color);
    symmetric_separable_blur(this->context(),
                             highlights,
                             halo_blur,
                             float2(28.0f),
                             math::FilterKernel::Gauss);
    highlights.release();

    const float4 p0(intensity, ghost_strength, ghost_spread, chroma_shift);
    const float4 p1(halo_strength, streak_strength, 0.0f, 0.0f);
    const float4 p2(tint.r, tint.g, tint.b, 1.0f);

    if (out_image.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          12,
                          preset,
                          p0,
                          p1,
                          p2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_image,
                          &ghost_blur,
                          &halo_blur);
    }

    if (out_flare.should_compute()) {
      execute_gemini_uber(this->context(),
                          domain,
                          120,
                          preset,
                          p0,
                          p1,
                          p2,
                          float4(0.0f),
                          float4(0.0f),
                          float4(0.0f),
                          input,
                          out_flare,
                          &ghost_blur,
                          &halo_blur);
    }

    ghost_blur.release();
    halo_blur.release();
  }
};

static NodeOperation *get_op_gemini_lens_flare(Context &context, const bNode &node)
{
  return new GeminiLensFlareOperation(context, node);
}

static void register_node_gemini_lens_flare()
{
  static bke::bNodeType ntype;
  cmp_node_type_base(&ntype, "CompositorNodeGeminiLensFlare"_ustr);
  ntype.ui_name = "Gemini 光学鬼影";
  ntype.ui_description = "多片镜头抗反射镀膜鬼影、外圈光环与变形宽银幕眩光";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.draw_buttons = node_gemini_draw_buttons;
  ntype.initfunc = gemini_node_init;
  ntype.updatefunc = update_gemini_lens_flare;
  ntype.declare = node_declare_gemini_lens_flare;
  ntype.get_compositor_operation = get_op_gemini_lens_flare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_node_gemini_lens_flare)

}  // namespace blender::nodes::node_composite_gemini_cc

extern "C" {
extern const int datatoc_compositor_gemini_glsl_tmp_size;
extern const char datatoc_compositor_gemini_glsl_tmp[];
}

namespace blender::nodes {

static std::string strip_glsl_preprocessor_noise(const std::string_view src)
{
  std::string out;
  out.reserve(src.size());
  size_t pos = 0;
  while (pos < src.size()) {
    size_t nl = src.find('\n', pos);
    if (nl == std::string_view::npos) {
      nl = src.size();
    }
    const std::string_view line = src.substr(pos, nl - pos);
    if (!line.starts_with("#line ") && !line.starts_with("COMPUTE_SHADER_CREATE_INFO")) {
      out.append(line);
      out.push_back('\n');
    }
    pos = nl + 1;
  }
  return out;
}

static void gemini_focus_text_in_scripting_workspaces(Main *bmain, Text *text)
{
  if (bmain == nullptr || text == nullptr) {
    return;
  }
  for (bScreen &screen : bmain->screens) {
    for (ScrArea &area : screen.areabase) {
      for (SpaceLink &sl : area.spacedata) {
        if (sl.spacetype == SPACE_TEXT) {
          SpaceText *st = reinterpret_cast<SpaceText *>(&sl);
          st->text = text;
          st->top = 0;
          st->showsyntax = 1;
          st->showlinenrs = 1;
        }
      }
    }
  }
}

bool node_composite_gemini_is_gemini_node(const bNode &node)
{
  return StringRef(node.idname).startswith("CompositorNodeGemini");
}

Text *node_composite_gemini_expose_glsl(Main *bmain, bNode &node)
{
  if (bmain == nullptr || !node_composite_gemini_is_gemini_node(node)) {
    return nullptr;
  }

  const StringRef idname(node.idname);
  const char *text_name = "Gemini_Shader.glsl";
  const char *fn_marker = nullptr;

  if (idname == "CompositorNodeGeminiSharpen") {
    text_name = "Gemini_Sharpen.glsl";
    fn_marker = "float4 eval_gemini_sharpen(";
  }
  else if (idname == "CompositorNodeGeminiSoften") {
    text_name = "Gemini_Soften.glsl";
    fn_marker = "float4 eval_gemini_soften(";
  }
  else if (idname == "CompositorNodeGeminiDLSSFilter") {
    text_name = "Gemini_DLSS5.glsl";
    fn_marker = "float4 eval_gemini_dlss_filter(";
  }
  else if (idname == "CompositorNodeGeminiGlow") {
    text_name = "Gemini_Glow.glsl";
    fn_marker = "float4 eval_gemini_glow_extract(";
  }
  else if (idname == "CompositorNodeGeminiSpectralDispersion") {
    text_name = "Gemini_SpectralDispersion.glsl";
    fn_marker = "float4 eval_gemini_spectral_dispersion(";
  }
  else if (idname == "CompositorNodeGeminiChromaticAberration") {
    text_name = "Gemini_ChromaticAberration.glsl";
    fn_marker = "float4 eval_gemini_chromatic_aberration(";
  }
  else if (idname == "CompositorNodeGeminiColorGrade") {
    text_name = "Gemini_ColorGrade.glsl";
    fn_marker = "float4 eval_gemini_color_grade(";
  }
  else if (idname == "CompositorNodeGeminiLensDirt") {
    text_name = "Gemini_LensDirt.glsl";
    fn_marker = "float4 eval_gemini_lens_dirt(";
  }
  else if (idname == "CompositorNodeGeminiVignette") {
    text_name = "Gemini_Vignette.glsl";
    fn_marker = "float4 eval_gemini_vignette(";
  }
  else if (idname == "CompositorNodeGeminiLensDistortion") {
    text_name = "Gemini_LensDistortion.glsl";
    fn_marker = "float4 eval_gemini_lens_distortion(";
  }
  else if (idname == "CompositorNodeGeminiFilmHalation") {
    text_name = "Gemini_FilmHalation.glsl";
    fn_marker = "float4 eval_gemini_film_halation(";
  }
  else if (idname == "CompositorNodeGeminiLensFlare") {
    text_name = "Gemini_LensFlare.glsl";
    fn_marker = "float4 eval_gemini_lens_flare(";
  }
  else {
    return nullptr;
  }

  const std::string clean_all = strip_glsl_preprocessor_noise(
      std::string_view(datatoc_compositor_gemini_glsl_tmp, datatoc_compositor_gemini_glsl_tmp_size));

  std::string out_src = "/* ==========================================================================\n";
  out_src += " * Gemini Compositor Node GLSL: ";
  out_src += (node.typeinfo && !node.typeinfo->ui_name.empty()) ? node.typeinfo->ui_name.c_str() : node.idname;
  out_src += " (";
  out_src += node.idname;
  out_src += ")\n";
  out_src += " * Source: source/blender/compositor/shaders/compositor_gemini.glsl\n";
  out_src += " * ========================================================================== */\n\n";

  /* Include shared helper routines (everything before eval_gemini_sharpen). */
  const size_t helpers_end = clean_all.find("float4 eval_gemini_sharpen(");
  if (helpers_end != std::string::npos) {
    out_src += "/* --- Shared Gemini GPU Helpers --- */\n";
    out_src += clean_all.substr(0, helpers_end);
    out_src += "\n";
  }

  /* Extract the node's own eval_gemini_* function(s). */
  const size_t fn_pos = clean_all.find(fn_marker);
  if (fn_pos != std::string::npos) {
    size_t search_from = fn_pos + 1;
    if (idname == "CompositorNodeGeminiGlow") {
      const size_t combine_pos = clean_all.find("float4 eval_gemini_glow_combine(");
      if (combine_pos != std::string::npos) {
        search_from = combine_pos + 1;
      }
    }
    size_t sec_end = clean_all.find("\nfloat4 eval_gemini_", search_from);
    if (sec_end == std::string::npos) {
      sec_end = clean_all.find("\nvoid main()", search_from);
    }
    if (sec_end == std::string::npos) {
      sec_end = clean_all.size();
    }
    /* Trim trailing section banner comment belonging to the next function. */
    const size_t banner_pos = clean_all.rfind("\n/*", sec_end);
    if (banner_pos != std::string::npos && banner_pos > search_from) {
      const size_t brace_pos = clean_all.rfind('}', sec_end);
      if (brace_pos != std::string::npos && banner_pos > brace_pos) {
        sec_end = banner_pos + 1;
      }
    }
    out_src += clean_all.substr(fn_pos, sec_end - fn_pos);
  }
  else {
    out_src += clean_all;
  }

  Text *text = static_cast<Text *>(
      BLI_findstring(&bmain->texts, text_name, offsetof(ID, name) + 2));
  if (text == nullptr) {
    text = BKE_text_add(bmain, text_name);
  }
  BKE_text_clear(text);
  BKE_text_write(text, out_src.c_str(), int(out_src.size()));
  gemini_focus_text_in_scripting_workspaces(bmain, text);
  return text;
}

}  // namespace blender::nodes
