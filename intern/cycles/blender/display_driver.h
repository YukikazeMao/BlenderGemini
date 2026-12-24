/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <atomic>

#include "session/display_driver.h"

#include "util/thread.h"
#include "util/unique_ptr.h"

namespace blender {
struct CyclesEEVEEDOFHandle;
struct Depsgraph;
struct GPUContext;
struct GPUFence;
struct Object;
struct RenderEngine;
struct Scene;
namespace gpu {
class Shader;
class Texture;
}  // namespace gpu
}  // namespace blender

CCL_NAMESPACE_BEGIN

/* Base class of shader used for display driver rendering. */
class BlenderDisplayShader {
 public:
  static constexpr const char *position_attribute_name = "pos";
  static constexpr const char *tex_coord_attribute_name = "texCoord";

  /* Create shader implementation suitable for the given render engine and scene configuration. */
  static unique_ptr<BlenderDisplayShader> create(blender::RenderEngine &b_engine,
                                                 blender::Scene &b_scene);

  BlenderDisplayShader() = default;
  virtual ~BlenderDisplayShader() = default;

  virtual blender::gpu::Shader *bind(const int width, const int height) = 0;
  virtual void unbind() = 0;

  /* Get attribute location for position and texture coordinate respectively.
   * NOTE: The shader needs to be bound to have access to those. */
  virtual int get_position_attrib_location();
  virtual int get_tex_coord_attrib_location();

 protected:
  /* Get program of this display shader.
   * NOTE: The shader needs to be bound to have access to this. */
  virtual blender::gpu::Shader *get_shader_program() = 0;

  /* Cached values of various OpenGL resources. */
  int position_attribute_location_ = -1;
  int tex_coord_attribute_location_ = -1;
};

class BlenderDisplaySpaceShader : public BlenderDisplayShader {
 public:
  BlenderDisplaySpaceShader(blender::RenderEngine &b_engine, blender::Scene &b_scene);

  blender::gpu::Shader *bind(const int width, const int height) override;
  void unbind() override;

 protected:
  blender::gpu::Shader *get_shader_program() override;

  blender::RenderEngine &b_engine_;
  blender::Scene &b_scene_;

  /* Cached values of various OpenGL resources. */
  blender::gpu::Shader *shader_program_ = nullptr;
};

/* Display driver implementation which is specific for Blender viewport integration. */
class BlenderDisplayDriver : public DisplayDriver {
 public:
  BlenderDisplayDriver(blender::RenderEngine &b_engine,
                       blender::Scene &b_scene,
                       blender::RegionView3D *b_rv3d,
                       const bool background);
  ~BlenderDisplayDriver() override;

  void graphics_interop_activate() override;
  void graphics_interop_deactivate() override;

  void zero() override;

  void set_zoom(const float zoom_x, const float zoom_y);

  bool supports_eevee_dof() const override;
  void set_eevee_dof_enabled(bool enabled) override;
  void update_eevee_dof_depth(const float *depth_pixels, int width, int height) override;
  void set_eevee_dof_scene_context(blender::Scene *scene,
                                   blender::Object *camera_ob,
                                   blender::Depsgraph *depsgraph);

 protected:
  void reset() override;
  void next_tile_begin() override;

  bool update_begin(const Params &params,
                    const int texture_width,
                    const int texture_height) override;
  void update_end() override;

  half4 *map_texture_buffer() override;
  void unmap_texture_buffer() override;

  GraphicsInteropDevice graphics_interop_get_device() override;
  void graphics_interop_update_buffer() override;

  void draw(const Params &params) override;

  void flush() override;

  /* Helper function which allocates new GPU context. */
  void gpu_context_create();
  bool gpu_context_enable();
  void gpu_context_disable();
  void gpu_context_destroy();
  void gpu_context_lock();
  void gpu_context_unlock();

  /* Create GPU resources used by the display driver. */
  bool gpu_resources_create();

  /* Destroy all GPU resources which are being used by this object. */
  void gpu_resources_destroy();

  blender::RenderEngine &b_engine_;
  blender::RegionView3D *b_rv3d_;
  bool background_;

  /* Content of the display is to be filled with zeroes. */
  std::atomic<bool> need_zero_ = true;

  unique_ptr<BlenderDisplayShader> display_shader_;

  /* Opaque storage for an internal state and data for tiles. */
  struct Tiles;
  unique_ptr<Tiles> tiles_;

  blender::GPUFence *gpu_render_sync_ = nullptr;
  blender::GPUFence *gpu_upload_sync_ = nullptr;

  float2 zoom_ = make_float2(1.0f, 1.0f);

  thread_condition_variable has_update_cond_;
  thread_mutex has_update_mutex_;
  bool update_pending_ = true;

  /* Pure native EEVEE DepthOfField resources (used on the viewport draw thread). */
  thread_mutex eevee_dof_mutex_;
  bool eevee_dof_enabled_ = false;
  vector<float> eevee_dof_depth_staging_;
  int eevee_dof_depth_width_ = 0;
  int eevee_dof_depth_height_ = 0;
  bool eevee_dof_depth_dirty_ = false;
  bool eevee_dof_dirty_ = true;

  blender::Scene *eevee_dof_scene_ = nullptr;
  blender::Object *eevee_dof_camera_obj_ = nullptr;
  blender::Depsgraph *eevee_dof_depsgraph_ = nullptr;

  blender::CyclesEEVEEDOFHandle *eevee_dof_handle_ = nullptr;
  blender::gpu::Texture *eevee_dof_depth_tex_ = nullptr;
  int eevee_dof_depth_tex_w_ = 0;
  int eevee_dof_depth_tex_h_ = 0;
  blender::gpu::Texture *eevee_dof_output_tx_ = nullptr;
  int eevee_dof_output_w_ = 0;
  int eevee_dof_output_h_ = 0;
  bool eevee_dof_output_valid_ = false;
  int2 eevee_dof_last_viewport_size_ = make_int2(0, 0);
  int2 eevee_dof_last_tile_offset_ = make_int2(0, 0);
  int2 eevee_dof_last_tile_size_ = make_int2(0, 0);
  uint64_t eevee_dof_last_settings_hash_ = 0;
};

CCL_NAMESPACE_END
