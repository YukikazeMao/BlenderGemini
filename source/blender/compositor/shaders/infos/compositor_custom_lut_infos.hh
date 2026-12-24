/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_custom_lut)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int, lut_size)
PUSH_CONSTANT(int, input_mode)
SAMPLER(0, sampler2D, input_tx)
SAMPLER(1, sampler2D, factor_tx)
SAMPLER(2, sampler3D, lut_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_custom_lut.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
