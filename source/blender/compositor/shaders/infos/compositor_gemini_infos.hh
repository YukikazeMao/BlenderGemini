/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_gemini_uber)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int, gemini_mode)
PUSH_CONSTANT(int, gemini_preset)
PUSH_CONSTANT(float4, params0)
PUSH_CONSTANT(float4, params1)
PUSH_CONSTANT(float4, params2)
PUSH_CONSTANT(float4, params3)
PUSH_CONSTANT(float4, params4)
PUSH_CONSTANT(float4, params5)
SAMPLER(0, sampler2D, input_tx)
SAMPLER(1, sampler2D, aux1_tx)
SAMPLER(2, sampler2D, aux2_tx)
SAMPLER(3, sampler2D, aux3_tx)
SAMPLER(4, sampler2D, aux4_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_gemini.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
