/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "BLI_rect.hh"

#include "GPU_capabilities.hh"
#include "GPU_context.hh"
#include "GPU_framebuffer.hh"
#include "GPU_state.hh"

#include "ED_screen.hh"
#include "ED_view3d.hh"

#include "DRW_render.hh"

#include "RE_pipeline.h"

#include "eevee_engine.h" /* Own include. */

#include "draw_view_data.hh"

#include "eevee_instance.hh"

namespace blender {

namespace eevee {

DrawEngine *Engine::create_instance()
{
  return new Instance();
}

void Engine::free_static()
{
  Film::free_oidn_cache();
  ShaderModule::module_free();
}

}  // namespace eevee

using namespace blender::eevee;

struct EEVEEFrameCache final : RenderEngineFrameCache {
  draw::Texture shadow_atlas{"shadow_atlas_tx_"};
  GPUContext *context = nullptr;
};

static void eevee_render(RenderEngine *engine, Depsgraph *depsgraph)
{
  Instance *instance = nullptr;

  auto eevee_render_to_image = [&](RenderEngine *engine, RenderLayer *layer, const rcti /*rect*/) {
    Render *render = engine->re;
    Object *camera_original_ob = RE_GetCamera(engine->re);
    const char *viewname = RE_GetActiveRenderView(engine->re);
    int size[2] = {engine->resolution_x, engine->resolution_y};

    /* Avoid leaking in the case of multiview. (see #145743) */
    delete instance;
    /* WORKAROUND: Fails if created in the parent scope. Must be because of lack of active
     * `DRWContext`. To be revisited. */
    instance = new Instance();

    /* Only reuse backing storage. Page mappings, visibility and sampling history stay
     * local to each new instance. The shadow module checks size and format on init. */
    EEVEEFrameCache *cache = nullptr;
    if ((engine->flag & RE_ENGINE_ANIMATION) && GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
        engine->depsgraph && GPU_mem_stats_supported())
    {
      if (!engine->frame_cache) {
        engine->frame_cache = new EEVEEFrameCache();
      }
      cache = static_cast<EEVEEFrameCache *>(engine->frame_cache);
      if (cache->context == GPU_context_active_get()) {
        instance->shadows.swap_atlas(cache->shadow_atlas);
      }
      else {
        cache->shadow_atlas.free();
        cache->context = GPU_context_active_get();
      }
    }

    rctf view_rect;
    rcti rect;
    RE_GetViewPlane(render, &view_rect, &rect);
    rcti visible_rect = rect;

    instance->init(size, &rect, &visible_rect, engine, depsgraph, camera_original_ob, layer);
    instance->render_frame(engine, layer, viewname);

    if (cache) {
      /* Leave room for compositing on memory-constrained devices. */
      int total_kib, free_kib;
      GPU_mem_stats_get(&total_kib, &free_kib);
      if (total_kib > 0 && free_kib > total_kib / 8) {
        instance->shadows.swap_atlas(cache->shadow_atlas);
      }
    }
  };

  auto eevee_store_metadata = [&](RenderResult *render_result) {
    instance->store_metadata(render_result);
  };

  DRW_render_to_image(engine, depsgraph, eevee_render_to_image, eevee_store_metadata);

  delete instance;

  /* The instance owns large atlases that outlive DRW_render_to_image's last submission.
   * Hand their released references to the submission thread before the next frame. */
  if (GPU_backend_get_type() == GPU_BACKEND_VULKAN) {
    GPU_flush();
  }
}

static void eevee_render_update_passes(RenderEngine *engine, Scene *scene, ViewLayer *view_layer)
{
  Instance::update_passes(engine, scene, view_layer);
}

RenderEngineType DRW_engine_viewport_eevee_type = {
    /*next*/ nullptr,
    /*prev*/ nullptr,
    /*idname*/ "BLENDER_EEVEE",
    /*name*/ N_("EEVEE"),
    /*flag*/ RE_INTERNAL | RE_USE_PREVIEW | RE_USE_STEREO_VIEWPORT | RE_USE_GPU_CONTEXT,
    /*update*/ nullptr,
    /*render*/ &eevee_render,
    /*render_frame_finish*/ nullptr,
    /*draw*/ nullptr,
    /*bake*/ nullptr,
    /*view_update*/ nullptr,
    /*view_draw*/ nullptr,
    /*view_pause*/ nullptr,
    /*view_resume*/ nullptr,
    /*update_script_node*/ nullptr,
    /*update_render_passes*/ &eevee_render_update_passes,
    /*update_custom_camera*/ nullptr,
    /*rna_ext*/
    {
        /*data*/ nullptr,
        /*srna*/ nullptr,
        /*call*/ nullptr,
    },
};

}  // namespace blender
