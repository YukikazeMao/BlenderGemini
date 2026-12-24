/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_defines.hh"
#include "gpu_shader_math_base.bsl.hh"
#include "gpu_shader_utildefines.bsl.hh"

namespace eevee::outline {

/* Outline info is stored in integer channels to avoid Vulkan storage-image issues with UNORM
 * formats. Reserve the top width code-point so unpacking never hits 1.0 exactly and can
 * represent very large widths. */
#define OUTLINE_INFO_CODE_MAX 65535u
#define OUTLINE_WIDTH_PACK_MAX 65534u
#define OUTLINE_WIDTH_PACK_MASK 65535u

#define OUTLINE_THRESHOLD_VALUE_MASK OUTLINE_INFO_CODE_MAX
#define OUTLINE_UNORM8_MAX 255u

#define OUTLINE_DEPTH_THRESHOLD_RANGE_SHIFT 16u
#define OUTLINE_DEPTH_EDGE_WIDTH_SHIFT 24u
#define OUTLINE_NORMAL_THRESHOLD_RANGE_SHIFT 16u
#define OUTLINE_NORMAL_EDGE_WIDTH_SHIFT 24u
#define OUTLINE_ID_EDGE_WIDTH_SHIFT 23u

#define OUTLINE_ID_VALUE_MASK 32767u
#define OUTLINE_ID_EDGE_BIT 32768u
#define OUTLINE_NORMAL_THRESHOLD_VALUE_MASK OUTLINE_INFO_CODE_MAX
#define OUTLINE_FREESTYLE_EDGE_BIT 2147483648u

inline uint outline_unorm16_pack(float value)
{
  return uint(saturate(value) * float(OUTLINE_INFO_CODE_MAX) + 0.5f);
}

inline uint outline_unorm_pack(float value, uint max_value)
{
  return uint(saturate(value) * float(max_value) + 0.5f);
}

inline uint outline_width_pack(float width)
{
  width = max(width, 0.0f);
  if (width <= 0.0f) {
    return 0u;
  }
  return min(outline_unorm16_pack(width / (width + 1.0f)), OUTLINE_WIDTH_PACK_MAX);
}

inline float outline_width_unpack(uint width_packed)
{
  width_packed = min(width_packed & OUTLINE_WIDTH_PACK_MASK, OUTLINE_WIDTH_PACK_MAX);
  if (width_packed == 0u) {
    return 0.0f;
  }
  const float width_normalized = float(width_packed) / float(OUTLINE_INFO_CODE_MAX);
  return width_normalized / (1.0f - width_normalized);
}

inline uint outline_info_r_pack(float line_width,
                                float depth_threshold_range,
                                float depth_edge_width)
{
  return outline_width_pack(line_width) |
         (outline_unorm_pack(depth_threshold_range, OUTLINE_UNORM8_MAX)
          << OUTLINE_DEPTH_THRESHOLD_RANGE_SHIFT) |
         (outline_unorm_pack(depth_edge_width, OUTLINE_UNORM8_MAX)
          << OUTLINE_DEPTH_EDGE_WIDTH_SHIFT);
}

inline float outline_depth_threshold_range_unpack(uint info_r)
{
  return float((info_r >> OUTLINE_DEPTH_THRESHOLD_RANGE_SHIFT) & OUTLINE_UNORM8_MAX) /
         float(OUTLINE_UNORM8_MAX);
}

inline float outline_depth_edge_width_unpack(uint info_r)
{
  return float((info_r >> OUTLINE_DEPTH_EDGE_WIDTH_SHIFT) & OUTLINE_UNORM8_MAX) /
         float(OUTLINE_UNORM8_MAX);
}

inline uint outline_info_g_pack(float depth_threshold,
                                float normal_threshold_range,
                                float normal_edge_width)
{
  return outline_unorm16_pack(depth_threshold) |
         (outline_unorm_pack(normal_threshold_range, OUTLINE_UNORM8_MAX)
          << OUTLINE_NORMAL_THRESHOLD_RANGE_SHIFT) |
         (outline_unorm_pack(normal_edge_width, OUTLINE_UNORM8_MAX)
          << OUTLINE_NORMAL_EDGE_WIDTH_SHIFT);
}

inline float outline_depth_threshold_unpack(uint threshold_packed)
{
  return float(threshold_packed & OUTLINE_THRESHOLD_VALUE_MASK) /
         float(OUTLINE_THRESHOLD_VALUE_MASK);
}

inline float outline_normal_threshold_range_unpack(uint info_g)
{
  return float((info_g >> OUTLINE_NORMAL_THRESHOLD_RANGE_SHIFT) & OUTLINE_UNORM8_MAX) /
         float(OUTLINE_UNORM8_MAX);
}

inline float outline_normal_edge_width_unpack(uint info_g)
{
  return float((info_g >> OUTLINE_NORMAL_EDGE_WIDTH_SHIFT) & OUTLINE_UNORM8_MAX) /
         float(OUTLINE_UNORM8_MAX);
}

inline uint outline_info_b_pack(float normal_threshold,
                                float id_edge_width,
                                bool freestyle_edge)
{
  uint packed_b = outline_unorm16_pack(normal_threshold);
  packed_b |= outline_unorm_pack(id_edge_width, OUTLINE_UNORM8_MAX)
              << OUTLINE_ID_EDGE_WIDTH_SHIFT;
  if (freestyle_edge) {
    packed_b |= OUTLINE_FREESTYLE_EDGE_BIT;
  }
  return packed_b;
}

inline float outline_normal_threshold_unpack(uint threshold_packed)
{
  return float(threshold_packed & OUTLINE_NORMAL_THRESHOLD_VALUE_MASK) /
         float(OUTLINE_NORMAL_THRESHOLD_VALUE_MASK);
}

inline float outline_id_edge_width_unpack(uint info_b)
{
  return float((info_b >> OUTLINE_ID_EDGE_WIDTH_SHIFT) & OUTLINE_UNORM8_MAX) /
         float(OUTLINE_UNORM8_MAX);
}

inline bool outline_freestyle_edge_unpack(uint threshold_packed)
{
  return (threshold_packed & OUTLINE_FREESTYLE_EDGE_BIT) != 0u;
}

inline uint outline_id_pack(uint outline_id, bool id_edge)
{
  uint packed_id = min(outline_id, OUTLINE_ID_VALUE_MASK);
  if (id_edge) {
    packed_id |= OUTLINE_ID_EDGE_BIT;
  }
  return packed_id;
}

inline uint outline_id_unpack(uint outline_id_packed)
{
  return outline_id_packed & OUTLINE_ID_VALUE_MASK;
}

inline bool outline_id_edge_unpack(uint outline_id_packed)
{
  return (outline_id_packed & OUTLINE_ID_EDGE_BIT) != 0u;
}

struct OutlineOutput {
  [[image(OUTLINE_COLOR_SLOT, write, SFLOAT_16_16_16_16)]] image2D outline_color_img;
  [[image(OUTLINE_INFO_SLOT, write, UINT_32_32_32_32)]] uimage2D outline_info_img;
};

}  // namespace eevee::outline
