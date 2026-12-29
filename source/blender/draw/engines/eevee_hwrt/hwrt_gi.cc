/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cstdio>

#include "BLI_path_utils.hh"
#include "GPU_debug.hh"
#include "GPU_state.hh"
#include "engines/eevee/eevee_instance.hh"

namespace blender::eevee {

gpu::Texture *RayTraceBuffer::DiffuseHistory::render(Instance &inst, View &view, int2 extent)
{
  const SceneHWRT &settings = inst.scene->hwrt;
  const int mode = settings.gi_reconstruction;
  const int scale = ELEM(mode, 1, 4) ? 1 : 2;
  const int count = std::clamp(settings.gi_samples, 1, 64);
  const float max_length = std::max(settings.gi_distance, 0.01f);
  const int current = inst.scene->r.cfra;
  const int2 low = math::divide_ceil(extent, int2(scale));
  const bool temporal = mode == 0 && inst.is_viewport() && inst.sampling.interactive_mode();
  const Object *camera_id = inst.camera_orig_object ? inst.camera_orig_object : inst.scene->camera;
  const uint64_t version = inst.rt_scene.radiance_version();
  const uint64_t sky = inst.world.environment_version();
  constexpr auto format = gpu::TextureFormat::SFLOAT_16_16_16_16;
  constexpr eGPUTextureUsage use = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
  const bool resized = frames[0].ensure_2d_array(format, extent, 2, use);
  bool valid = false;
  if (temporal) {
    const bool changed = frames[1].ensure_2d_array(format, extent, 2, use);
    valid = reusable && !resized && !changed && samples == count && distance == max_length &&
            clamp == settings.gi_clamp && camera_id == camera && version == lighting &&
            environment == sky && (frame == current || frame == current - 1) &&
            !inst.camera.camera_changed() && !inst.camera.overscan_changed() &&
            !inst.velocity.camera_changed_projection() && !inst.is_transforming &&
            inst.film.get_data().use_history;
  }
  else {
    /* Keep the binding valid without a second full-size history in reference renders. */
    frames[1].ensure_2d_array(format, int2(1), 2, use);
    index = 1;
  }
  sequence = valid ? (sequence + 1) & 65535 : int(inst.sampling.sample_index() & 65535);
  if (BLI_getenv("BLENDER_EEVEE_RT_STATS")) {
    std::fprintf(stderr,
                 "HWRTGIHistory valid=%d temporal=%d frame=%d sequence=%d lighting=%llu "
                 "environment=%llu view=%d consecutive=%d size=%d\n",
                 int(valid), int(temporal), current, sequence,
                 static_cast<unsigned long long>(version), static_cast<unsigned long long>(sky),
                 int(camera_id == camera), int(frame == current || frame == current - 1),
                 int(!resized));
    std::fprintf(stderr,
                 "HWRTGI width=%d height=%d trace_x=%d trace_y=%d mode=%d rays=%d "
                 "lights=%d textures=%d shadow_budget=0 cache=0 ddgi=0 secondary=%d\n",
                 extent.x, extent.y, low.x, low.y, mode, count, inst.rt_scene.light_count(),
                 int(inst.rt_scene.textures_ready()),
                 int(settings.gi_secondary && inst.raytracing.wants_hwrt()));
  }

  GPU_debug_group_begin("HWRT Diffuse");
  TextureFromPool raw;
  raw.acquire_2d_array(low, 2, format, use);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  auto trace = [&](bool repair) {
    PassSimple pass(repair ? "HWRT.Diffuse.Repair" : "HWRT.Diffuse.Trace");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GI_TRACE));
    inst.rt_scene.bind_resources(pass);
    inst.rt_scene.bind_textures(pass);
    pass.bind_resources(inst.gbuffer);
    pass.bind_resources(inst.sphere_probes);
    pass.bind_texture("gi_depth_tx", &inst.render_buffers.depth_tx);
    if (repair) {
      pass.bind_image("gi_raw_img", &frames[1 - index]);
    }
    else {
      pass.bind_image("gi_raw_img", &raw);
    }
    pass.push_constant("gi_repair", repair);
    pass.push_constant("gi_extent", extent);
    pass.push_constant("gi_scale", repair ? 1 : scale);
    pass.push_constant("gi_count", count);
    pass.push_constant("gi_lights", inst.rt_scene.light_count());
    pass.push_constant("gi_sequence", sequence);
    pass.push_constant("gi_distance", max_length);
    pass.push_constant("gi_clamp", settings.gi_clamp);
    pass.push_constant("gi_textured", inst.rt_scene.textures_ready());
    pass.dispatch(int3(math::divide_ceil(repair ? extent : low, int2(8)), 1));
    inst.manager->submit(pass, view);
  };
  trace(false);
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  {
    PassSimple pass("HWRT.Diffuse.Resolve");
    pass.init();
    pass.state_set(DRW_STATE_NO_DRAW);
    pass.shader_set(inst.shaders.static_shader_get(HWRT_GI_RESOLVE));
    pass.bind_resources(inst.gbuffer);
    pass.bind_texture("gi_raw_tx", &raw);
    pass.bind_texture("gi_depth_tx", &inst.render_buffers.depth_tx);
    pass.bind_texture("gi_velocity_tx", &inst.render_buffers.vector_tx);
    pass.bind_texture("gi_previous_tx", &frames[index]);
    pass.bind_image("gi_resolved_img", &frames[1 - index]);
    pass.push_constant("gi_scale", scale);
    pass.push_constant("gi_mode", mode);
    pass.push_constant("gi_history", valid);
    pass.push_constant("gi_prev_projection", projection);
    pass.push_constant("gi_prev_depth_row", depth_row);
    pass.dispatch(int3(math::divide_ceil(extent, int2(8)), 1));
    inst.manager->submit(pass, view);
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  if (scale == 2 && mode != 2) {
    /* A sparse exact repair avoids dark pixels on wires, bevels and depth discontinuities. */
    trace(true);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  }
  raw.release();
  GPU_debug_group_end();

  index = 1 - index;
  frame = current;
  samples = count;
  distance = max_length;
  clamp = settings.gi_clamp;
  lighting = version;
  environment = sky;
  camera = camera_id;
  reusable = temporal;
  projection = view.persmat();
  const float4x4 &m = view.viewmat();
  depth_row = -float4(m[0][2], m[1][2], m[2][2], m[3][2]);
  return frames[index].gpu_texture();
}

}  // namespace blender::eevee
