/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "eevee_vbao.hh"
#include "eevee_instance.hh"

#include "BLI_math_base.hh"

namespace blender::eevee {

void VBAOModule::ensure_dummy_texture()
{
  if (!dummy_white_tx_.is_valid()) {
    const float one = 1.0f;
    dummy_white_tx_.ensure_2d(
        gpu::TextureFormat::SFLOAT_16, int2(1), GPU_TEXTURE_USAGE_SHADER_READ);
    dummy_white_tx_.clear(float4(one));
  }
  if (bound_resolved_tx_ == nullptr) {
    bound_resolved_tx_ = dummy_white_tx_;
  }
}

void VBAOModule::init()
{
  ensure_dummy_texture();
  const SceneEEVEE &sce_eevee = inst_.scene->eevee;
  enabled_ = (sce_eevee.vbao_flags & SCE_EEVEE_VBAO_ENABLED) != 0;
  use_denoise_ = (sce_eevee.vbao_flags & SCE_EEVEE_VBAO_DENOISE) != 0;
  resolution_scale_ = (sce_eevee.vbao_resolution_scale == 1) ? 1 : 2;

  /* Safe default population even when disabled so shaders always read valid UBO data. */
  VBAOData &data = data_buf_;
  const float intensity = std::clamp(sce_eevee.vbao_intensity, 0.0f, 4.0f);
  const float radius = (sce_eevee.vbao_radius > 0.001f) ?
                           std::clamp(sce_eevee.vbao_radius, 0.05f, 10.0f) :
                           0.5f;
  const float thickness = (sce_eevee.vbao_thickness > 0.001f) ?
                              std::clamp(sce_eevee.vbao_thickness, 0.01f, 5.0f) :
                              0.25f;
  const float ddgi_weight = std::clamp(sce_eevee.vbao_ddgi_weight, 0.0f, 1.0f);
  int slices = std::clamp(sce_eevee.vbao_slices, 2, 8);
  slices = (slices + 1) & ~1; /* Force even slice count. */
  const int steps = std::clamp(sce_eevee.vbao_steps, 2, 16);

  data.params0 = float4(intensity, radius, thickness, ddgi_weight);
  data.params1 = int4(slices, steps, resolution_scale_, frame_index_);
  data.flags = int4(enabled_ ? 1 : 0, use_denoise_ ? 1 : 0, 0, 0);
  data.extents = int4(1, 1, 1, 1);
  data.history_persmat = prev_persmat_;
  data.history_flags = int4(0, 0, 0, 0);
  data_buf_.push_update();
}

void VBAOModule::sync()
{
  ensure_dummy_texture();
  if (!enabled_) {
    history_valid_ = false;
    return;
  }
}

void VBAOModule::render(View &view, int2 extent, bool fast_gi_active, bool ddgi_active)
{
  ensure_dummy_texture();

  VBAOData &data = data_buf_;
  data.flags.x = enabled_ ? 1 : 0;
  data.flags.y = use_denoise_ ? 1 : 0;
  data.flags.z = fast_gi_active ? 1 : 0;
  data.flags.w = ddgi_active ? 1 : 0;

  if (!enabled_ || extent.x <= 0 || extent.y <= 0) {
    bound_resolved_tx_ = dummy_white_tx_;
    data_buf_.push_update();
    return;
  }

  const int2 trace_extent = math::divide_ceil(extent, int2(resolution_scale_));
  const eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;

  bool reset_history = !history_valid_ || (trace_extent != last_trace_extent_) ||
                       (extent != last_full_extent_);

  if (vbao_raw_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16, trace_extent, usage_rw)) {
    vbao_raw_tx_.clear(float4(1.0f));
    reset_history = true;
  }
  for (int i = 0; i < 2; i++) {
    if (vbao_history_tx_[i].ensure_2d(gpu::TextureFormat::SFLOAT_16, trace_extent, usage_rw)) {
      vbao_history_tx_[i].clear(float4(1.0f));
      reset_history = true;
    }
  }
  if (vbao_resolved_tx_.ensure_2d(gpu::TextureFormat::SFLOAT_16, extent, usage_rw)) {
    vbao_resolved_tx_.clear(float4(1.0f));
  }
  bound_resolved_tx_ = vbao_resolved_tx_;

  last_trace_extent_ = trace_extent;
  last_full_extent_ = extent;

  const int prev_idx = history_index_;
  const int curr_idx = 1 - history_index_;

  data.params1.w = frame_index_;
  data.extents = int4(trace_extent.x, trace_extent.y, extent.x, extent.y);
  data.history_persmat = prev_persmat_;
  data.history_flags = int4(reset_history ? 0 : 1, 0, 0, 0);
  data_buf_.push_update();

  const int3 trace_dispatch = int3(math::divide_ceil(trace_extent, int2(VBAO_GROUP_SIZE)), 1);
  const int3 full_dispatch = int3(math::divide_ceil(extent, int2(VBAO_GROUP_SIZE)), 1);

  /* Pass 1: 32-bit Visibility Bitmask AO trace. */
  {
    PassSimple &pass = trace_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(VBAO_TRACE));
    pass.bind_ubo(VBAO_BUF_SLOT, &data_buf_);
    pass.bind_resources(inst_.uniform_data);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_image("vbao_raw_img", &vbao_raw_tx_);
    pass.dispatch(trace_dispatch);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Pass 2: Temporal accumulation with variance clamping (when denoise is enabled). */
  gpu::Texture *resolve_input_tx = vbao_raw_tx_;
  if (use_denoise_) {
    PassSimple &pass = temporal_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(VBAO_TEMPORAL));
    pass.bind_ubo(VBAO_BUF_SLOT, &data_buf_);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture("vbao_raw_tx", &vbao_raw_tx_);
    pass.bind_texture("vbao_history_prev_tx", &vbao_history_tx_[prev_idx]);
    pass.bind_image("vbao_history_curr_img", &vbao_history_tx_[curr_idx]);
    pass.dispatch(trace_dispatch);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
    resolve_input_tx = vbao_history_tx_[curr_idx];
  }

  /* Pass 3: Joint bilateral filter / upsample to full resolution. */
  {
    PassSimple &pass = resolve_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(VBAO_RESOLVE));
    pass.bind_ubo(VBAO_BUF_SLOT, &data_buf_);
    pass.bind_resources(inst_.hiz_buffer.front);
    pass.bind_resources(inst_.gbuffer);
    pass.bind_texture("vbao_input_tx", resolve_input_tx);
    pass.bind_image("vbao_resolved_img", &vbao_resolved_tx_);
    pass.dispatch(full_dispatch);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(pass, view);
  }

  /* Advance history state. */
  prev_persmat_ = view.winmat() * view.viewmat();
  history_index_ = curr_idx;
  history_valid_ = true;
  frame_index_ = (frame_index_ + 1) & 0xFFFF;
}

}  // namespace blender::eevee
