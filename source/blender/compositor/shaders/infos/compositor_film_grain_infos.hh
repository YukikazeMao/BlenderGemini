/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_film_grain_common)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float4, params0)
PUSH_CONSTANT(float4, params1)
PUSH_CONSTANT(float4, params2)
PUSH_CONSTANT(float4, params3)
SAMPLER(0, sampler2D, input_tx)
SAMPLER(1, sampler2D, factor_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_film_grain.glsl")
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_film_grain)
ADDITIONAL_INFO(compositor_film_grain_common)
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_film_grain_with_pass)
ADDITIONAL_INFO(compositor_film_grain_common)
DEFINE("OUTPUT_GRAIN_PASS")
IMAGE(1, SFLOAT_16_16_16_16, write, image2D, grain_img)
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
