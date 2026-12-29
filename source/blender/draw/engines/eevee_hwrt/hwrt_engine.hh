/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "DRW_render.hh"
#include "RE_engine.h"

namespace blender {

extern RenderEngineType DRW_engine_viewport_eevee_hwrt_type;

namespace eevee_hwrt {

struct Engine : public DrawEngine::Pointer {
  DrawEngine *create_instance() final;
};

bool supported();
constexpr char unsupported_message[] =
    "EEVEE HWRT requires Vulkan with hardware ray queries. Select EEVEE for this backend.";

}  // namespace eevee_hwrt
}  // namespace blender
