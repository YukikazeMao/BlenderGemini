/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include "GPU_shader.hh"
#include "gpu_shader_create_info.hh"

namespace blender::gpu {
/* Caller owns immutable shaders through completion of the parallel batch. */
struct PipelineWarmup {
  Shader *shader;
  shader::PipelineState state;
};
struct PipelineWarmupBatch {
  Vector<PipelineWarmup> jobs;
};
void warm_graphics_pipelines(Span<PipelineWarmup> batch);
}  // namespace blender::gpu
