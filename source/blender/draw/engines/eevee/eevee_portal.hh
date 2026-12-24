/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * EEVEE Picture-in-Picture / Ray Portal view capture module.
 */

#pragma once

#include <array>

#include "eevee_defines.hh"
#include "eevee_portal_shared.hh"

#include "draw_pass.hh"
#include "draw_view.hh"

namespace blender::eevee {

using namespace draw;

class Instance;
class ObjectHandle;
struct Material;

using PortalDataBuf = draw::StorageArrayBuffer<PortalData, PORTAL_MAX>;

class PortalModule {
  friend class Instance;

 private:
  Instance &inst_;

  struct PortalEntry {
    float4x4 viewmat;
    float4x4 winmat;
    float3 origin;
    float3 forward;
    uint source_resource_id;
  };

  struct PortalResources : NonCopyable {
    Framebuffer prepass_fb = {"portal.prepass_fb"};
    Framebuffer combined_fb = {"portal.combined_fb"};
    Framebuffer gbuffer_fb = {"portal.gbuffer_fb"};
    draw::View view = {"portal.view"};
  };

  std::array<PortalResources, PORTAL_MAX> resources_;
  Vector<PortalEntry> portals_;

  /* Double-buffered radiance arrays for feedback-hazard-free multi-bounce nested portals. */
  Texture radiance_tx_[2] = {{"portal.radiance_tx_0"}, {"portal.radiance_tx_1"}};
  Texture depth_tx_ = {"portal.depth_tx"};
  PortalDataBuf portal_buf_ = {"portal_buf"};
  gpu::Texture *final_read_tx_ = nullptr;

  bool enabled_ = false;

 public:
  PortalModule(Instance &instance) : inst_(instance) {}

  void init();
  void begin_sync();
  void sync_object(const ObjectHandle &ob_handle, Span<Material *> materials);
  void end_sync();

  void set_view(const draw::View &main_view, int2 main_view_extent);

  template<typename PassType> void bind_resources(PassType &pass)
  {
    pass.bind_ssbo(PORTAL_BUF_SLOT, &portal_buf_);
    pass.bind_texture(
        PORTAL_RADIANCE_TEX_SLOT, &final_read_tx_, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
  }

  /** Used during nested portal / planar capture passes (ping-pong read of previous bounce). */
  struct Capture {
    gpu::StorageBuf **portal_buf_ptr_ = nullptr;
    gpu::Texture *capture_read_tx_ = nullptr;

    template<typename PassType> void bind_resources(PassType &pass)
    {
      pass.bind_ssbo(PORTAL_BUF_SLOT, portal_buf_ptr_);
      pass.bind_texture(PORTAL_RADIANCE_TEX_SLOT,
                        &capture_read_tx_,
                        GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
    }
  } capture_resources;

  /** Used during auxiliary captures (prepasses, lookdev) where portal sampling is disabled. */
  struct Dummy {
    PortalDataBuf dummy_portal_buf_ = {"portal_dummy_buf"};
    Texture dummy_radiance_tx_ = {"portal.dummy_radiance_tx"};

    template<typename PassType> void bind_resources(PassType &pass)
    {
      pass.bind_ssbo(PORTAL_BUF_SLOT, &dummy_portal_buf_);
      pass.bind_texture(PORTAL_RADIANCE_TEX_SLOT, &dummy_radiance_tx_);
    }
  } dummy_resources;

  bool enabled() const
  {
    return enabled_;
  }
};

}  // namespace blender::eevee
