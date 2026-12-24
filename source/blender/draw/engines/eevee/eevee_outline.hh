/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "DRW_gpu_wrapper.hh"
#include "draw_pass.hh"

struct Object;

namespace blender::eevee {

using namespace draw;

class Instance;

class OutlineModule {
 private:
  Instance &inst_;
  bool enabled_ = false;
  bool has_outline_materials_ = false;

  PassSimple detect_ps_ = {"Outline.Detect"};
  PassMain freestyle_edge_ps_ = {"Outline.FreestyleEdge"};
  PassSimple factor_blur_ps_ = {"Outline.FactorBlur"};
  PassSimple jfa_init_ps_ = {"Outline.JFA.Init"};
  PassSimple jfa_step_ps_ = {"Outline.JFA.Step"};
  PassSimple resolve_ps_ = {"Outline.Resolve"};

  Framebuffer freestyle_fb_ = {"Outline.Freestyle.FB"};

  SwapChain<TextureFromPool, 2> edge_seed_tx_;
  SwapChain<TextureFromPool, 2> jfa_tx_;

 public:
  OutlineModule(Instance &inst) : inst_(inst) {}

  void begin_sync();
  void sync_object(Object *ob, ResourceHandleRange res_handle);
  void set_has_outline_materials(bool has_outline)
  {
    has_outline_materials_ = has_outline;
  }

  void sync();
  void render(View &view, int2 extent, gpu::Texture *combined_tx);

  bool enabled() const
  {
    return enabled_;
  }
};

}  // namespace blender::eevee
