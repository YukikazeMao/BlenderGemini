/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "OCIO_colorspace.hh"
#include "OCIO_config.hh"
#include "OCIO_cpu_processor.hh"
#include "OCIO_display.hh"
#include "OCIO_gpu_shader_binder.hh"
#include "OCIO_look.hh"
#include "OCIO_matrix.hh"
#include "OCIO_packed_image.hh"
#include "OCIO_role_names.hh"
#include "OCIO_scope.hh"
#include "OCIO_view.hh"

#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

namespace blender::ocio {

/**
 * Load an external LUT file (.cube, .3dl, .csp, .spi3d, .clf, .ctf, etc.) via OpenColorIO
 * FileTransform and bake it onto a uniform 3D RGBA float grid of size `grid_size`.
 */
bool bake_file_transform_lut3d(StringRefNull filepath, int grid_size, Vector<float> &r_rgba);

}  // namespace blender::ocio
