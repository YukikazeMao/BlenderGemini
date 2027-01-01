/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * The ray-tracing module class handles ray generation, scheduling, tracing and denoising.
 */

#pragma once

#include <array>

#include <memory>

#include "BLI_function_ref.hh"
#include "DNA_scene_types.h"

#include "DRW_gpu_wrapper.hh"
#include "DRW_render.hh"

#include "eevee_raytrace_shared.hh"

namespace blender::eevee {

class Instance;

using RayTraceTileBuf = draw::StorageArrayBuffer<uint, 1024, true>;

/* -------------------------------------------------------------------- */
/** \name Ray-tracing Buffers
 *
 * Contain persistent data used for temporal denoising. Similar to \class GBuffer but only contains
 * persistent data.
 * \{ */

/**
 * Contain persistent buffer that need to be stored per view, per deferred layer.
 */
struct RayTraceBuffer {
  /* Opaque-view history. Only the completed bank is ever sampled. Filter scratch
   * and display results are transient and never train the radiance cache. */
  struct Reconstruction {
    std::shared_ptr<void> nrd_session;
    std::shared_ptr<void> spec_session;
    std::array<std::shared_ptr<void>, 5> shadow_sessions;
    Texture spec_input = {"NRD.Reflection"};
    bool nrd_full = false, spec_written = false;
    uint64_t spec_stamp = 0;
    int sigma_history = 0;
    bool filter_nrd(Instance &inst, View &view, Texture &raw, std::shared_ptr<void> &session,
                    int kind, int slot, bool restart);
    bool nrd_active = false, nrd_failed = false;
    Texture geometry[2];
    Texture links;
    Texture radiance[2];
    Texture moments[2];
    Texture direct[2];
    bool direct_active = false, direct_ready = false, direct_written = false;
    void filter_direct(Instance &inst, View &view, TextureFromPool &lighting);
    Texture visibility[2];
    Texture phase_tile;
    int2 size = int2(0);
    int bank = 0;
    int frame = 0;
    int mode = 0;
    int shadow_slots = 0;
    int directional = 0;
    int pending_slots = 0;
    std::array<uint64_t, 5> slot_keys{};
    int route = 0;
    int layout = 0;
    int gi_sampler = -1;
    int gi_samples = 0;
    float distance = 0.0f, clamp = 0.0f;
    uint64_t geometry_id = 0, lights_id = 0, sky_id = 0;
    uint64_t last_draw = 0;
    /* Previous-space correction for a polished reflection, tagged with
     * the hit object and quantized travel at ray resolution. */
    Texture virtual_hit[2];
    int2 virtual_phase[2] = {int2(0), int2(0)};
    uint64_t virtual_stamp = 0, virtual_bytes = 0;
    int virtual_scale = 0;
    bool virtual_record = false, virtual_pair = false;
    const Object *camera = nullptr;
    const View *owner = nullptr;
    bool published = false, active = false, temporal = false;
    bool reuse = false, gi_ready = false, gi_written = false, shadow_written = false;
    float4x4 vp = float4x4::identity();
    float4x4 inverse = float4x4::identity();
    float4 prev_depth = float4(0.0f);
    float4 prev_z = float4(0.0f);
    float3 origin = float3(0.0f);
    float3 dirty_min = float3(0.0f), dirty_max = float3(0.0f);
    bool local_change = false;

    float projection_scale = 0.0f;
    uint reset = 0;
    void release();
    void begin(Instance &inst, View &view, int2 extent, bool use_gi, int slots, bool use_direct);
    void finish(Instance &inst, View &view);
    void filter(Instance &inst, View &view, Texture &raw, int scale);
    gpu::Texture *shadows(Instance &inst, View &view);
  } reconstruction;
  struct DirectHistory {
    Texture frames[2];
    std::array<uint64_t, 32> ids{};
    float4x4 vp = float4x4::identity();
    float4 depth = float4(0.0f);
    const Object *camera = nullptr;
    uint64_t geometry = 0;
    uint64_t lighting = 0;
    int frame = 0;
    int index = 0;
    bool valid = false;
  } direct_history;
  /** Set of buffers that need to be allocated for each ray type. */
  struct DenoiseBuffer {
    /* Persistent history buffers. */
    TextureFromPool radiance_history_tx = {"radiance_tx"};
    TextureFromPool variance_history_tx = {"variance_tx"};
    /* Map of tiles that were processed inside the history buffer. */
    Texture tilemask_history_tx = {"tilemask_tx"};
    /** Perspective matrix for which the history buffers were recorded. */
    float4x4 history_persmat;
    /** True if history buffer was used last frame and can be re-projected. */
    bool valid_history = false;
    /* Owned by this closure and this view only. Serialize with the completed
     * U geometry bank, independently of the frame-global color matrix. */
    Texture hit_features[2];
    uint64_t hit_stamp = 0;
    bool guided = false;
    void release_features()
    {
      hit_features[0].free();
      hit_features[1].free();
      hit_stamp = 0;
      guided = false;
    }
    /**
     * Textures containing the ray hit radiance denoised (full-res). One of them is result_tx.
     * One might become result buffer so it need instantiation by closure type to avoid reuse.
     */
    TextureFromPool denoised_spatial_tx = {"denoised_spatial_tx"};
    TextureFromPool denoised_temporal_tx = {"denoised_temporal_tx"};
    TextureFromPool denoised_bilateral_tx = {"denoised_bilateral_tx"};
  };
  /**
   * One for each closure. Not to be mistaken with deferred layer type.
   */
  DenoiseBuffer closures[3];

  /* View-local history. Separate from ray-traced reflections and Film. */
  struct ShadowHistory {
    Texture frames[2];
    float4x4 projection = float4x4::identity();
    float4 depth_row = float4(0.0f);
    int index = 0;
    int settings = -1;
    int frame = 0;
    const Object *camera = nullptr;
    uint64_t illumination_version = 0;

    void release()
    {
      frames[0].free();
      frames[1].free();
      settings = -1;
    }
  } shadow_history;

  /** Unmodulated diffuse lighting and a separate geometry/rejection record per pixel. */
  struct DiffuseHistory {
    /* Borrowed only during the reflection callback, before the training
     * pass. Never persists across samples, layers or an NRD invocation. */
    gpu::Texture *segment_sites = nullptr;
    Texture fallback_links = {"RT.Film.EmptyLinks"};
    /* Low-rate per-view scheduler feedback, not a radiance history. */
    Texture demand[2];
    int demand_bank = 0;
    bool demand_valid = false;
    Texture frames[2];
    float4x4 projection = float4x4::identity();
    float4 depth_row = float4(0.0f);
    uint64_t lighting = 0;
    uint64_t environment = 0;
    const Object *camera = nullptr;
    int index = 0;
    int frame = 0;
    int sequence = 0;
    int samples = 0;
    float distance = 0.0f;
    float clamp = 0.0f;
    bool reusable = false;
    bool filtered = false;
    using Buffer = std::unique_ptr<gpu::StorageBuf, decltype(&GPU_storagebuf_free)>;
    Buffer grid{nullptr, GPU_storagebuf_free};
    Buffer counters{nullptr, GPU_storagebuf_free};
    Buffer sky_table{nullptr, GPU_storagebuf_free};
    Buffer receivers{nullptr, GPU_storagebuf_free};
    DispatchIndirectBuf receiver_cmd = {"HWRTReceiverDispatch"};
    Buffer repairs{nullptr, GPU_storagebuf_free};
    draw::StorageArrayBuffer<float4, 8, false> gi_inputs = {"GIFrameInputs"};
    DispatchIndirectBuf repair_cmd = {"HWRTRepairDispatch"};
    size_t repair_bytes = 0;
    int gi_policy = -1;
    bool guarded = false;
    size_t receiver_bytes = 0;
    bool gi_bank_odd = false;
    bool gi_bank_valid = false;
    uint64_t capture = 0;
    size_t grid_bytes = 0;
    int grid_epoch = 0;
    int grid_mode = 0;
    int grid_slots = 0;
    int mirror_slots = 0;
    int mirror_base = 0;
    int mirror_log = 0;
    int2 mirror_size = int2(0);
    int grid_scale = 0;
    float grid_spacing = 0.0f;
    uint64_t grid_geometry = 0;
    bool grid_temporal = false;
    int grid_sample = -1;

    void release()
    {
      frames[0].free();
      frames[1].free();
      reusable = false;
      grid.reset();
      counters.reset();
      sky_table.reset();
      repairs.reset();
      demand[0].free();
      demand[1].free();
      demand_bank = 0;
      demand_valid = false;
      repair_bytes = 0;
      gi_policy = -1;
      guarded = false;
      receivers.reset();
      receiver_bytes = 0;
      gi_bank_valid = false;
      capture = 0;
      grid_bytes = 0;
      grid_epoch = 0;
      grid_mode = 0;
      grid_slots = 0;
      mirror_slots = 0;
      mirror_base = 0;
      mirror_log = 0;
      mirror_size = int2(0);
      index = 0;
    }

    void bind_shared(draw::PassSimple &pass, int closure, bool diagnostic) const;
    void merge_shared(Instance &inst, bool diagnostic) const;
    gpu::Texture *render(Instance &inst, View &view, int2 extent,
                         Reconstruction &reconstruction, FunctionRef<void()> trace_reflections);
  } diffuse_history;

  /* Optional rough-reflection cache belongs to a single opaque view. No large
   * allocation on the legacy, reflection-only or non-cached GI paths. */
  struct ReflectionCache {
    using Buffer = std::unique_ptr<gpu::StorageBuf, decltype(&GPU_storagebuf_free)>;
    Buffer table{nullptr, GPU_storagebuf_free};
    Buffer report{nullptr, GPU_storagebuf_free};
    int2 size = int2(0);
    int2 extent = int2(0);
    int slots = 0;
    int sequence = 0;
    int flags = 0;
    int mode = 0;
    int frame = 0;
    int samples = 0;
    int options = 0;
    int fallback = 0;
    size_t bytes = 0;
    float spacing = 0.0f;
    float distance = 0.0f;
    float clamp = 0.0f;
    uint64_t geometry = 0;
    uint64_t lighting = 0;
    uint64_t environment = 0;
    const Object *camera = nullptr;
    float4x4 previous = float4x4::identity();

    void release();
    bool prepare(Instance &inst, View &view, int2 tracing_res, int2 full_res, int trace_options);
    void bind(draw::PassSimple &pass);
    void resolve(Instance &inst);
  } reflected_cache;

  /**
   * Radiance feedback of the deferred layer for next sample's reflection or next layer's
   * transmission.
   */
  int last_trace_mode = -1;
  int last_trace_options = -1;
  Texture radiance_feedback_tx = {"radiance_feedback_tx"};
  /**
   * Perspective matrix for which the radiance feedback buffer was recorded.
   * Can be different from de-noise buffer's history matrix.
   */
  float4x4 history_persmat = float4x4::zero();

  gpu::Texture *feedback_ensure(bool is_dummy, int2 extent)
  {
    eGPUTextureUsage usage_rw = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE;
    if (radiance_feedback_tx.ensure_2d(
            gpu::TextureFormat::SFLOAT_16_16_16_16, is_dummy ? int2(1) : extent, usage_rw))
    {
      radiance_feedback_tx.clear(float4(0.0f));
    }
    return radiance_feedback_tx;
  }
};

/**
 * Contains the result texture.
 * The result buffer is usually short lived and is kept in a TextureFromPool managed by the mode.
 * This structure contains a reference to it so that it can be freed after use by the caller.
 */
class RayTraceResultTexture {
 private:
  /** Result is in a temporary texture that needs to be released. */
  TextureFromPool *result_ = nullptr;
  /** Value of `result_->tx_` that can be referenced in advance. */
  gpu::Texture *tx_ = nullptr;
  /** History buffer to swap the temporary texture that does not need to be released. */
  TextureFromPool *history_ = nullptr;

 public:
  RayTraceResultTexture() = default;
  RayTraceResultTexture(TextureFromPool &result) : result_(result.ptr()), tx_(result) {};
  RayTraceResultTexture(TextureFromPool &result, TextureFromPool &history)
      : result_(result.ptr()), tx_(result), history_(history.ptr()) {};

  operator gpu::Texture *() const
  {
    BLI_assert(tx_ != nullptr);
    return tx_;
  }

  gpu::Texture **operator&()
  {
    return &tx_;
  }

  void release()
  {
    if (history_) {
      /* Swap after last use, retain history until next cycle. */
      TextureFromPool::swap(*result_, *history_);
      history_->retain();
    }
    /* Release previous history. */
    result_->release();
  }
};

struct RayTraceResult {
  RayTraceResultTexture closures[3];

  void release()
  {
    for (int i = 0; i < 3; i++) {
      closures[i].release();
    }
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Ray-tracing
 * \{ */

class RayTraceModule {
 private:
  Instance &inst_;

  draw::PassSimple tile_classify_ps_ = {"TileClassify"};
  draw::PassSimple tile_compact_ps_ = {"TileCompact"};
  draw::PassSimple generate_ps_ = {"RayGenerate"};
  draw::PassSimple trace_planar_ps_ = {"Trace.Planar"};
  draw::PassSimple trace_screen_ps_ = {"Trace.Screen"};
  draw::PassSimple route_ps_ = {"Trace.Route"};
  draw::PassSimple residual_screen_ps_ = {"Trace.ScreenResidual"};
  DispatchIndirectBuf residual_dispatch_ = {"RTScreenDispatch"};
  RayTraceTileBuf residual_tiles_ = {"RTScreenTiles"};
  bool route_supported_ = false;
  bool route_active_ = false;
  Texture virtual_dummy_ = {"HWRT.VirtualDummy"};
  draw::PassSimple hwrt_compact_ps_ = {"Trace.HWRT.Compact"};
  draw::PassSimple hwrt_first_ps_ = {"Trace.HWRT.First"};
  draw::PassSimple hwrt_second_ps_ = {"Trace.HWRT.Second"};
  DispatchIndirectBuf hwrt_dispatch_ = {"HWRTDispatch"};
  DispatchIndirectBuf hwrt_secondary_dispatch_ = {"HWRTSecondaryDispatch"};
  RayTraceTileBuf hwrt_pixels_ = {"HWRTPixels"};
  draw::StorageArrayBuffer<uint4, 2, true> hwrt_secondary_ = {"HWRTSecondary"};
  void trace_hardware(View &view, int2 tracing_res, RayTraceBuffer &rt_buffer);
  draw::PassSimple trace_fallback_ps_ = {"Trace.Fallback"};
  draw::PassSimple denoise_spatial_ps_ = {"DenoiseSpatial"};
  draw::PassSimple denoise_temporal_ps_ = {"DenoiseTemporal"};
  draw::PassSimple denoise_bilateral_ps_ = {"DenoiseBilateral"};
  draw::PassSimple fast_gi_schedule_ps_ = {"FastGI.Schedule"};
  draw::PassSimple fast_gi_setup_ps_ = {"FastGI.Setup"};
  draw::PassSimple fast_gi_scan_ps_ = {"FastGI.Trace"};
  draw::PassSimple fast_gi_denoise_ps_ = {"FastGI.Denoise"};
  draw::PassSimple fast_gi_resolve_ps_ = {"FastGI.Resolve"};

  /** Dispatch with enough tiles for the whole screen. */
  int3 tile_classify_dispatch_size_ = int3(1);
  /** Dispatch with enough tiles for the tile mask. */
  int3 tile_compact_dispatch_size_ = int3(1);
  int3 fast_gi_schedule_dispatch_size_ = int3(1);
  /** Dispatch with enough tiles for the tracing resolution. */
  int3 tracing_dispatch_size_ = int3(1);
  int3 fast_gi_tracing_dispatch_size_ = int3(1);
  /**
   * 2D tile mask to check which unused adjacent tile we need to clear and which tile we need to
   * dispatch for each work type.
   */
  Texture tile_raytrace_denoise_tx_ = {"tile_raytrace_denoise_tx_"};
  Texture tile_raytrace_tracing_tx_ = {"tile_raytrace_tracing_tx_"};
  Texture tile_fast_gi_denoise_tx_ = {"tile_fast_gi_denoise_tx_"};
  Texture tile_fast_gi_tracing_tx_ = {"tile_fast_gi_tracing_tx_"};
  /** Indirect dispatch rays. Avoid dispatching work-groups that will not trace anything. */
  DispatchIndirectBuf raytrace_tracing_dispatch_buf_ = {"raytrace_tracing_dispatch_buf_"};
  /** Indirect dispatch denoise full-resolution tiles. */
  DispatchIndirectBuf raytrace_denoise_dispatch_buf_ = {"raytrace_denoise_dispatch_buf_"};
  /** Indirect dispatch fast GI scan. Avoid dispatching work-groups that will not scan anything. */
  DispatchIndirectBuf fast_gi_tracing_dispatch_buf_ = {"fast_gi_tracing_dispatch_buf_"};
  /** Indirect dispatch denoise full-resolution tiles. */
  DispatchIndirectBuf fast_gi_denoise_dispatch_buf_ = {"fast_gi_denoise_dispatch_buf_"};
  /** Pointer to the texture to store the result of fast GI scan in. */
  gpu::Texture *fast_gi_scan_output_tx_[3] = {nullptr};
  /** Tile buffer that contains tile coordinates. */
  RayTraceTileBuf raytrace_tracing_tiles_buf_ = {"raytrace_tracing_tiles_buf_"};
  RayTraceTileBuf raytrace_denoise_tiles_buf_ = {"raytrace_denoise_tiles_buf_"};
  RayTraceTileBuf fast_gi_tracing_tiles_buf_ = {"fast_gi_tracing_tiles_buf_"};
  RayTraceTileBuf fast_gi_denoise_tiles_buf_ = {"fast_gi_denoise_tiles_buf_"};
  /** Texture containing the ray direction and PDF. */
  TextureFromPool ray_data_tx_ = {"ray_data_tx"};
  /** Texture containing the ray hit time. */
  TextureFromPool ray_time_tx_ = {"ray_data_tx"};
  /** Texture containing the ray hit radiance (tracing-res). */
  TextureFromPool reflected_raw_ = {"reflected_raw"};
  TextureFromPool reflected_spatial_ = {"reflected_spatial"};
  TextureFromPool ray_radiance_tx_ = {"ray_radiance_tx"};
  /** Texture containing the fast GI local radiance. */
  TextureFromPool fast_gi_radiance_tx_[4] = {{"fast_gi_radiance_tx_"}};
  TextureFromPool fast_gi_radiance_denoised_tx_[4] = {{"fast_gi_radiance_denoised_tx_"}};
  /** Texture containing the input screen radiance but re-projected. */
  Texture downsampled_in_radiance_tx_ = {"downsampled_in_radiance_tx_"};
  /** Texture containing the view space normal. The BSDF normal is arbitrarily chosen. */
  Texture downsampled_in_normal_tx_ = {"downsampled_in_normal_tx_"};
  /** Pointers to the mip view of the above textures. Available after sync. */
  gpu::Texture *downsampled_in_radiance_tx_ptr_[4] = {nullptr};
  gpu::Texture *downsampled_in_normal_tx_ptr_[4] = {nullptr};
  /** Textures containing the ray hit radiance denoised (full-res). One of them is result_tx. */
  gpu::Texture *denoised_spatial_tx_ = nullptr;
  Texture spec_capture_dummy_ = {"HWRT.SpecDummy"};
  gpu::Texture *spec_capture_tx_ = nullptr;
  bool modern_gather_ = false;
  gpu::Texture *denoised_temporal_tx_ = nullptr;
  gpu::Texture *denoised_bilateral_tx_ = nullptr;
  /** Ray hit depth for temporal denoising. Output of spatial denoise. */
  TextureFromPool hit_depth_tx_ = {"hit_depth_tx_"};
  /** Ray hit variance for temporal denoising. Output of spatial denoise. */
  TextureFromPool hit_variance_tx_ = {"hit_variance_tx_"};
  /** Temporally stable variance for temporal denoising. Output of temporal denoise. */
  TextureFromPool denoise_variance_tx_ = {"denoise_variance_tx_"};
  /** Persistent texture reference for temporal denoising input. */
  gpu::Texture *radiance_history_tx_ = nullptr;
  gpu::Texture *variance_history_tx_ = nullptr;
  gpu::Texture *tilemask_history_tx_ = nullptr;
  /** Radiance input for screen space tracing. */
  gpu::Texture *screen_radiance_front_tx_ = nullptr;
  gpu::Texture *screen_radiance_back_tx_ = nullptr;

  Texture radiance_dummy_black_tx_ = {"radiance_dummy_black_tx"};
  /** Unoccluded sky/distant visibility factor from Fast GI for DDGI blending. */
  Texture fast_gi_visibility_tx_ = {"fast_gi_visibility_tx"};
  /** Dummy texture when the tracing is disabled. */
  TextureFromPool dummy_result_tx_ = {"dummy_result_tx"};
  /** Pointer to `inst_.render_buffers.depth_tx` updated before submission. */
  gpu::Texture *renderbuf_depth_view_ = nullptr;

  /** Copy of the scene options to avoid changing parameters during motion blur. */
  RaytraceEEVEE ray_tracing_options_;
  int fast_gi_ray_count_ = 0;
  int fast_gi_step_count_ = 0;
  bool fast_gi_ao_only_ = false;

  bool use_raytracing_ = false;

  RaytraceEEVEE_Method tracing_method_ = RAYTRACE_EEVEE_METHOD_PROBE;

  RayTraceData &data_;

 public:
  RayTraceModule(Instance &inst, RayTraceData &data) : inst_(inst), data_(data) {};

  void init();

  Texture &fast_gi_visibility_tx()
  {
    if (!fast_gi_visibility_tx_.is_valid()) {
      fast_gi_visibility_tx_.ensure_2d(
          gpu::TextureFormat::SFLOAT_16,
          int2(1),
          GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE);
      fast_gi_visibility_tx_.clear(float4(1.0f));
    }
    return fast_gi_visibility_tx_;
  }

  void sync();
  bool wants_hwrt() const
  {
    return use_raytracing_ && (tracing_method_ == RAYTRACE_EEVEE_METHOD_HYBRID ||
                               tracing_method_ == RAYTRACE_EEVEE_METHOD_HARDWARE);
  }

  /**
   * RayTrace the scene and resolve radiance buffer for the corresponding `closure_bit`.
   *
   * IMPORTANT: Should not be conditionally executed as it manages the RayTraceResult.
   * IMPORTANT: The screen tracing will be using the front and back Hierarchical-Z Buffer in its
   * current state.
   *
   * \arg rt_buffer is the layer's permanent storage.
   * \arg active_closures is a mask of all active closures in a deferred layer.
   * \arg render_view is the TAA jittered view.
   * \arg force_no_tracing will run the pipeline without any tracing, relying only on local probes.
   */
  RayTraceResult render(RayTraceBuffer &rt_buffer,
                        gpu::Texture *screen_radiance_back_tx,
                        eClosureBits active_closures,
                        View &render_view,
                        bool diffuse_gather = false);

  /**
   * Only allocate the RayTraceResult results buffers to be used by other passes.
   */
  RayTraceResult alloc_only(RayTraceBuffer &rt_buffer);

  /**
   * Only allocate the RayTraceResult results buffers as dummy texture to ensure correct bindings.
   */
  RayTraceResult alloc_dummy(RayTraceBuffer &rt_buffer);

  void debug_pass_sync();
  void debug_draw(View &view, gpu::FrameBuffer *view_fb);

  bool use_raytracing() const
  {
    return use_raytracing_;
  }

  bool use_fast_gi() const
  {
    return use_raytracing() && ray_tracing_options_.trace_max_roughness < 1.0f;
  }

  /**
   * Update screen space thickness parameters.
   * Needs to be called early in the frame to allow ray-cast node usage.
   * Needs uniform_data.push_update() to be called afterward to take effect.
   */
  void thickness_parameters_setup(const float4x4 &winmat, const int2 extent);

 private:
  RayTraceResultTexture trace(int closure_index,
                              bool active_layer,
                              RaytraceEEVEE options,
                              RayTraceBuffer &rt_buffer,
                              View &render_view);
};

/** \} */

}  // namespace blender::eevee
