/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Visibility Bitmask Ambient Occlusion (VBAO) module.
 * Pure screen-space 32-bit visibility bitmask AO with finite thickness,
 * temporal variance-clamped accumulation, and joint bilateral upsampling.
 */

#pragma once

#include "DRW_gpu_wrapper.hh"
#include "draw_pass.hh"

#include "eevee_defines.hh"
#include "eevee_vbao_shared.hh"

namespace blender::eevee {

using namespace draw;

class Instance;

using VBAODataBuf = draw::UniformBuffer<VBAOData>;

class VBAOModule {
 private:
  Instance &inst_;

  VBAODataBuf data_buf_ = {"VBAODataBuf"};

  bool enabled_ = false;
  bool use_denoise_ = true;
  int resolution_scale_ = 2;
  int frame_index_ = 0;
  bool history_valid_ = false;
  int history_index_ = 0;
  int2 last_trace_extent_ = int2(0);
  int2 last_full_extent_ = int2(0);
  float4x4 prev_persmat_ = float4x4::identity();

  Texture vbao_raw_tx_ = {"vbao_raw_tx"};
  Texture vbao_history_tx_[2] = {{"vbao_history_tx_0"}, {"vbao_history_tx_1"}};
  Texture vbao_resolved_tx_ = {"vbao_resolved_tx"};
  Texture dummy_white_tx_ = {"vbao_dummy_white_tx"};
  gpu::Texture *bound_resolved_tx_ = nullptr;

  PassSimple trace_ps_ = {"VBAO.Trace"};
  PassSimple temporal_ps_ = {"VBAO.Temporal"};
  PassSimple resolve_ps_ = {"VBAO.Resolve"};

  void ensure_dummy_texture();

 public:
  VBAOModule(Instance &inst) : inst_(inst) {}

  void init();
  void sync();
  void render(View &view, int2 extent, bool fast_gi_active, bool ddgi_active);

  bool enabled() const
  {
    return enabled_;
  }

  gpu::Texture *resolved_tx() const
  {
    return enabled_ ? vbao_resolved_tx_ : dummy_white_tx_;
  }

  template<typename PassType> void bind_resources(PassType &pass)
  {
    ensure_dummy_texture();
    pass.bind_ubo(VBAO_BUF_SLOT, &data_buf_);
    pass.bind_texture(VBAO_RESOLVED_TEX_SLOT, &bound_resolved_tx_);
  }
};

}  // namespace blender::eevee
