// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

/** \file
 * \ingroup eevee
 *
 * OIDN operates on diffuse direct and indirect radiance independently. Allocate
 * its working set once per Film and reuse the network for both lighting passes.
 */

#include "eevee_film.hh"
#include "eevee_instance.hh"

#ifdef WITH_OPENIMAGEDENOISE
#  include "BLI_array.hh"
#  include "BLI_time.hh"
#  include "CLG_log.h"
#  include "GPU_platform.hh"
#  include "GPU_texture.hh"
#  include <OpenImageDenoise/oidn.hpp>
#  include <mutex>
#endif

namespace blender::eevee {

#ifdef WITH_OPENIMAGEDENOISE
static CLG_LogRef LOG_OIDN = {"draw.eevee.oidn"};

static std::mutex oidn_cache_mutex;

struct Film::OIDNState {
  /* An offline Film is recreated for every frame. Keep a single warm network
   * without sharing mutable device buffers between concurrent Film instances. */
  inline static std::shared_ptr<OIDNState> cache;
  oidn::DeviceRef device;
  oidn::BufferRef buffer;
  oidn::FilterRef filter;
  Array<uint16_t> staging;
  int2 size = int2(0);
  bool failed = false;

  bool check(const char *operation)
  {
    const char *message = nullptr;
    oidn::Error error = device ? device.getError(message) : oidn::getError(message);
    if (error != oidn::Error::None || !device) {
      CLOG_WARN(&LOG_OIDN, "%s: %s", operation, message ? message : "no device");
      return false;
    }
    return true;
  }

  bool init_device()
  {
    /* Prefer the renderer's physical GPU, then another accelerator, then CPU.
     * A failed device must not prevent the original Film result being displayed. */
    const Span<uint8_t> uuid = GPU_platform_uuid();
    const int count = oidn::getNumPhysicalDevices();
    for (int priority = 0; priority < 3; priority++) {
      for (int i = 0; i < count; i++) {
        oidn::PhysicalDeviceRef physical(i);
        const auto type = physical.get<oidn::DeviceType>("type");
        int rank = type == oidn::DeviceType::CPU ? 2 : 1;
        if (rank == 1 && physical.get<bool>("uuidSupported")) {
          const oidn::UUID id = physical.get<oidn::UUID>("uuid");
          if (uuid == Span<uint8_t>(id.bytes, sizeof(id.bytes))) {
            rank = 0;
          }
        }
        if (rank != priority) {
          continue;
        }
        device = physical.newDevice();
        if (device) {
          device.commit();
        }
        if (check("device initialization")) {
          CLOG_INFO(&LOG_OIDN,
                    "OIDN device: %s (type %d)",
                    physical.get<const char *>("name"),
                    int(type));
          return true;
        }
        device = {};
      }
    }
    return false;
  }

  bool prepare(const int2 extent, bool viewport)
  {
    if (!device && !init_device()) {
      return false;
    }
    if (size == extent && filter) {
      return true;
    }
    filter = {};
    buffer = {};
    size = extent;
    const size_t stride = 4 * sizeof(uint16_t);
    const size_t bytes = size_t(size.x) * size.y * stride;
    /* One input/output and two constant guides. All are RGBA16F, alpha is skipped. */
    buffer = device.newBuffer(3 * bytes, oidn::Storage::Device);
    if (!check("allocate lighting buffers") || !buffer) {
      return false;
    }
    filter = device.newFilter("RT");
    if (!check("create RT filter") || !filter) {
      return false;
    }
    auto bind = [&](const char *name, size_t offset) {
      filter.setImage(name, buffer, oidn::Format::Half3, size.x, size.y, offset, stride);
    };
    bind("color", 0);
    bind("output", 0);
    bind("albedo", bytes);
    bind("normal", 2 * bytes);
    filter.set("hdr", true);
    filter.set("cleanAux", false);
    filter.set("quality", viewport ? oidn::Quality::Balanced : oidn::Quality::High);
    filter.commit();
    if (!check("commit RT filter")) {
      return false;
    }
    staging.reinitialize(4 * bytes / sizeof(uint16_t));
    return true;
  }

  bool run()
  {
    const size_t bytes = size_t(size.x) * size.y * 8;
    /* Queue both evaluations on the same OIDN device. The shared guides only cross
     * the host/device boundary once. Keep the staging area alive until sync. */
    uint8_t *pixels = reinterpret_cast<uint8_t *>(staging.data());
    buffer.writeAsync(bytes, 2 * bytes, pixels + 2 * bytes);
    for (int i = 0; i < 2; i++) {
      buffer.writeAsync(0, bytes, pixels + i * bytes);
      filter.executeAsync();
      buffer.readAsync(0, bytes, pixels + i * bytes);
    }
    device.sync();
    return check("filter diffuse lighting");
  }
};

void Film::free_oidn_cache()
{
  std::scoped_lock lock(oidn_cache_mutex);
  OIDNState::cache.reset();
}

bool Film::denoise_lighting(View &view, uint64_t samples)
{
  /* As sampling converges, model bias dominates the remaining noise. Smoothly
   * return to unmodified Film and stop inference entirely at the cutoff. */
  const bool live_view = inst_.is_viewport() && !inst_.is_viewport_image_render;
  const float limit = live_view ? 16.0f : 64.0f;
  if (float(samples) >= limit) {
    return false;
  }
  const float t = math::clamp((float(samples) - 4.0f) / (limit - 4.0f), 0.0f, 1.0f);
  const float strength = (1.0f - t) * (1.0f - t);
  const double start = BLI_time_now_seconds();
  if (!oidn_) {
    if (inst_.is_viewport()) {
      oidn_ = std::make_shared<OIDNState>();
    }
    else {
      std::scoped_lock lock(oidn_cache_mutex);
      auto &cached = OIDNState::cache;
      if (cached && cached.use_count() == 1 && !cached->failed) {
        oidn_ = cached;
      }
      else {
        oidn_ = std::make_shared<OIDNState>();
      }
      /* Avoid retaining large device allocations after a high-resolution still. */
      cached = int64_t(data_.extent.x) * data_.extent.y <= 2560 * 1440 ? oidn_ : nullptr;
    }
  }
  if (oidn_->failed) {
    return false;
  }
  if (!oidn_->prepare(data_.extent, inst_.is_viewport())) {
    oidn_->failed = true;
    CLOG_WARN(&LOG_OIDN, "OIDN unavailable, using unfiltered diffuse lighting");
    return false;
  }

  const gpu::TextureFormat format = gpu::TextureFormat::SFLOAT_16_16_16_16;
  gpu::Texture *layers = GPU_texture_create_view(
      "OIDN.Lighting", color_accum_tx_, format, 0, 1, data_.oidn_id, 4, false, false);
  if (!layers) {
    return false;
  }
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
  GPU_texture_read(layers, GPU_DATA_HALF_FLOAT, 0, oidn_->staging.data());
  GPU_texture_free(layers);
  const double before_filter = BLI_time_now_seconds();
  if (!oidn_->run()) {
    oidn_->failed = true;
    return false;
  }
  const double after_filter = BLI_time_now_seconds();
  oidn_filtered_tx_.ensure_2d_array(format, data_.extent, 2);
  oidn_combined_tx_.ensure_2d(format, data_.extent);
  GPU_texture_update(oidn_filtered_tx_, GPU_DATA_HALF_FLOAT, oidn_->staging.data());

  PassSimple pass("Film.OIDN.Combine");
  pass.init();
  pass.state_set(DRW_STATE_NO_DRAW);
  pass.shader_set(inst_.shaders.static_shader_get(FILM_OIDN_COMBINE));
  pass.bind_texture("native_tx", &combined_tx_.current());
  pass.bind_texture("lighting_tx", &color_accum_tx_);
  pass.bind_texture("filtered_tx", &oidn_filtered_tx_);
  pass.bind_image("result_img", &oidn_combined_tx_);
  pass.push_constant("layer_start", data_.oidn_id);
  pass.push_constant("strength", strength);
  pass.push_constant("single_sample", samples == 1);
  pass.barrier(GPU_BARRIER_TEXTURE_FETCH | GPU_BARRIER_SHADER_IMAGE_ACCESS);
  pass.dispatch(int3(math::divide_ceil(data_.extent, int2(FILM_GROUP_SIZE)), 1));
  inst_.manager->submit(pass, view);
  CLOG_DEBUG(&LOG_OIDN,
             "%s %dx%d samples=%d strength=%.3f prepare+read=%.2f ms OIDN=%.2f ms",
             inst_.is_viewport() ? "Viewport" : "Render",
             data_.extent.x,
             data_.extent.y,
             int(samples),
             strength,
             (before_filter - start) * 1000.0,
             (after_filter - before_filter) * 1000.0);
  return true;
}
#else
void Film::free_oidn_cache() {}

bool Film::denoise_lighting(View & /*view*/, uint64_t /*samples*/)
{
  return false;
}
#endif

}  // namespace blender::eevee
