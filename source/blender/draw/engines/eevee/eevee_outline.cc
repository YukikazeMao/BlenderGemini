/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"

#include "DNA_layer_types.h"
#include "DNA_object_types.h"

#include "GPU_capabilities.hh"
#include "GPU_texture.hh"

#include "draw_cache.hh"

#include "eevee_instance.hh"
#include "eevee_outline.hh"

namespace blender::eevee {

void OutlineModule::begin_sync()
{
  has_outline_materials_ = false;
  freestyle_edge_ps_.init();
  freestyle_edge_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_CLIP_CONTROL_UNIT_RANGE);
  freestyle_edge_ps_.shader_set(inst_.shaders.static_shader_get(OUTLINE_FREESTYLE));
  freestyle_edge_ps_.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
  freestyle_edge_ps_.bind_texture("outline_color_tx", &inst_.render_buffers.outline_color_tx);
  freestyle_edge_ps_.bind_texture("outline_info_tx", &inst_.render_buffers.outline_info_tx);
  freestyle_edge_ps_.bind_resources(inst_.uniform_data);
}

void OutlineModule::sync_object(Object *ob, ResourceHandleRange res_handle)
{
  if ((inst_.scene->eevee.flag & SCE_EEVEE_OUTLINE_ENABLED) == 0) {
    return;
  }
  if ((ob->base_flag & BASE_HOLDOUT) || (ob->visibility_flag & OB_HOLDOUT)) {
    return;
  }

  UNUSED_VARS(res_handle);
  /* Freestyle edge batch extraction is not yet ported; depth/normal/ID outlines still run. */
  gpu::Batch *geom = nullptr;
  if (geom != nullptr) {
    freestyle_edge_ps_.draw(geom, res_handle);
  }
}

void OutlineModule::sync()
{
  const bool previous_enabled = enabled_;
  const bool scene_outline_enabled = (inst_.scene->eevee.flag & SCE_EEVEE_OUTLINE_ENABLED) != 0;
  enabled_ = scene_outline_enabled && has_outline_materials_ &&
             (GPU_max_images() > OUTLINE_INFO_SLOT);

  if (inst_.is_viewport() && (previous_enabled != enabled_)) {
    inst_.sampling.reset();
  }
}

void OutlineModule::render(View &view, int2 extent, gpu::Texture *combined_tx)
{
  if (!enabled_ || combined_tx == nullptr) {
    return;
  }

  constexpr eGPUTextureUsage seed_usage = GPU_TEXTURE_USAGE_SHADER_READ |
                                          GPU_TEXTURE_USAGE_SHADER_WRITE |
                                          GPU_TEXTURE_USAGE_ATTACHMENT;
  edge_seed_tx_.current().acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16_16_16, seed_usage);
  edge_seed_tx_.previous().acquire_2d(extent, gpu::TextureFormat::SFLOAT_16_16_16_16, seed_usage);

  /* 1. Edge detection pass. */
  {
    PassSimple &pass = detect_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(OUTLINE_DETECT));
    pass.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
    pass.bind_texture("prepass_normal_tx", &inst_.render_buffers.prepass_normal_tx);
    pass.bind_texture("outline_color_tx", &inst_.render_buffers.outline_color_tx);
    pass.bind_texture("outline_info_tx", &inst_.render_buffers.outline_info_tx);
    pass.bind_image("out_outline_seed_img", &edge_seed_tx_.current());
    pass.bind_resources(inst_.gbuffer);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    pass.dispatch(math::divide_ceil(extent, int2(8)));
    inst_.manager->submit(pass, view);
  }

  /* 2. Freestyle edge pass: render marked edges into the seed buffer. */
  {
    freestyle_fb_.ensure(GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_TEXTURE(edge_seed_tx_.current()));
    freestyle_edge_ps_.framebuffer_set(&freestyle_fb_);
    GPU_framebuffer_bind(freestyle_fb_);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_FRAMEBUFFER |
                       GPU_BARRIER_TEXTURE_FETCH);
    inst_.manager->submit(freestyle_edge_ps_, view);
    GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);
  }

  /* 3. Factor blur ping-pong (even iteration count leaves result in edge_seed_tx_.current()). */
  const int factor_blur_iterations = 6;
  for (int i = 0; i < factor_blur_iterations; i++) {
    edge_seed_tx_.swap();
    PassSimple &pass = factor_blur_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(OUTLINE_FACTOR_BLUR));
    pass.bind_texture("outline_seed_tx", &edge_seed_tx_.previous());
    pass.bind_texture("outline_info_tx", &inst_.render_buffers.outline_info_tx);
    pass.bind_image("out_outline_seed_img", &edge_seed_tx_.current());
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    pass.dispatch(math::divide_ceil(extent, int2(8)));
    inst_.manager->submit(pass, view);
  }

  /* 4. JFA Init. */
  constexpr eGPUTextureUsage jfa_usage = GPU_TEXTURE_USAGE_SHADER_READ |
                                         GPU_TEXTURE_USAGE_SHADER_WRITE;
  jfa_tx_.current().acquire_2d(extent, gpu::TextureFormat::SFLOAT_32_32, jfa_usage);
  jfa_tx_.previous().acquire_2d(extent, gpu::TextureFormat::SFLOAT_32_32, jfa_usage);
  {
    PassSimple &pass = jfa_init_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(OUTLINE_JFA_INIT));
    pass.bind_texture("outline_seed_tx", &edge_seed_tx_.current());
    pass.bind_image("out_jfa_img", &jfa_tx_.current());
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    pass.dispatch(math::divide_ceil(extent, int2(8)));
    inst_.manager->submit(pass, view);
  }

  /* 5. 1+JFA Passes. */
  const int3 jfa_dispatch = int3(math::divide_ceil(extent, int2(OUTLINE_JFA_STEP_GROUP_SIZE)), 1);
  const int max_dim = math::max(extent.x, extent.y);
  int step_size = power_of_2_max_i(max_dim) / 2;

  auto run_jfa_step = [&](int step) {
    jfa_tx_.swap();
    PassSimple &pass = jfa_step_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(OUTLINE_JFA_STEP));
    pass.bind_image("jfa_in_img", &jfa_tx_.previous());
    pass.bind_image("jfa_out_img", &jfa_tx_.current());
    pass.push_constant("jfa_step_size", step);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
    pass.dispatch(jfa_dispatch);
    inst_.manager->submit(pass, view);
  };

  run_jfa_step(1);
  while (step_size >= 1) {
    run_jfa_step(step_size);
    step_size /= 2;
  }

  /* 6. Resolve & composite onto combined_tx. */
  {
    PassSimple &pass = resolve_ps_;
    pass.init();
    pass.shader_set(inst_.shaders.static_shader_get(OUTLINE_RESOLVE));
    pass.bind_texture("depth_tx", &inst_.render_buffers.depth_tx);
    pass.bind_texture("outline_seed_tx", &edge_seed_tx_.current());
    pass.bind_texture("outline_color_tx", &inst_.render_buffers.outline_color_tx);
    pass.bind_texture("outline_info_tx", &inst_.render_buffers.outline_info_tx);
    pass.bind_texture("jfa_tx", &jfa_tx_.current());
    pass.bind_image("combined_img", combined_tx);
    pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    pass.dispatch(math::divide_ceil(extent, int2(8)));
    inst_.manager->submit(pass, view);
  }

  edge_seed_tx_.current().release();
  edge_seed_tx_.previous().release();
  jfa_tx_.current().release();
  jfa_tx_.previous().release();
}

}  // namespace blender::eevee
