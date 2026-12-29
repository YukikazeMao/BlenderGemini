/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "hwrt_engine.hh"

#include "BLI_string.hh"
#include "GPU_capabilities.hh"
#include "GPU_context.hh"
#include "GPU_framebuffer.hh"

#include "draw_context_private.hh"
#include "draw_view_data.hh"
#include "engines/eevee/eevee_engine.h"
#include "engines/eevee/eevee_instance.hh"

namespace blender {
namespace eevee_hwrt {

bool supported()
{
  return GPU_backend_get_type() == GPU_BACKEND_VULKAN && GPU_ray_query_support();
}

/** A capability failure must not initialize the raster engine or leave a stale frame behind. */
class UnsupportedViewport final : public DrawEngine {
 public:
  StringRefNull name_get() final
  {
    return "EEVEE HWRT";
  }
  void init() final
  {
    STRNCPY(info, unsupported_message);
  }
  void begin_sync() final {}
  void object_sync(draw::ObjectRef & /*ob_ref*/, draw::Manager & /*manager*/) final {}
  void end_sync() final {}
  void draw(draw::Manager & /*manager*/) final
  {
    DefaultFramebufferList *fb = DRW_context_get()->viewport_framebuffer_list_get();
    GPU_framebuffer_clear_color_depth(fb->default_fb, double4(0.02, 0.02, 0.02, 1.0), 1.0f);
    GPU_framebuffer_viewport_reset(fb->default_fb);
  }
};

DrawEngine *Engine::create_instance()
{
  if (!supported()) {
    return new UnsupportedViewport();
  }
  return new eevee::Instance(true);
}

static void render(RenderEngine *engine, Depsgraph *depsgraph)
{
  eevee::render_to_image(engine, depsgraph, true);
}

}  // namespace eevee_hwrt

RenderEngineType DRW_engine_viewport_eevee_hwrt_type = {
    /*next*/ nullptr,
    /*prev*/ nullptr,
    /*idname*/ "BLENDER_EEVEE_HWRT",
    /*name*/ N_("EEVEE HWRT"),
    /*flag*/ RE_INTERNAL | RE_USE_PREVIEW | RE_USE_STEREO_VIEWPORT | RE_USE_GPU_CONTEXT,
    /*update*/ nullptr,
    /*render*/ &eevee_hwrt::render,
    /*render_frame_finish*/ nullptr,
    /*draw*/ nullptr,
    /*bake*/ nullptr,
    /*view_update*/ nullptr,
    /*view_draw*/ nullptr,
    /*view_pause*/ nullptr,
    /*view_resume*/ nullptr,
    /*update_script_node*/ nullptr,
    /*update_render_passes*/ &eevee::Instance::update_passes,
    /*update_custom_camera*/ nullptr,
    /*rna_ext*/
    {
        /*data*/ nullptr,
        /*srna*/ nullptr,
        /*call*/ nullptr,
    },
};

}  // namespace blender
