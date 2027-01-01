/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * The light module manages light data buffers and light culling system.
 *
 * The culling follows the principles of Tiled Culling + Z binning from:
 * "Improved Culling for Tiled and Clustered Rendering"
 * by Michal Drobot
 * http://advances.realtimerendering.com/s2017/2017_Sig_Improved_Culling_final.pdf
 *
 * The culling is separated in 4 compute phases:
 * - View Culling (select pass): Create a z distance and a index buffer of visible lights.
 * - Light sorting: Outputs visible lights sorted by Z distance.
 * - Z binning: Compute the Z bins min/max light indices.
 * - Tile intersection: Fine grained 2D culling of each lights outputting a bitmap per tile.
 */

#pragma once

#include <array>

#include <memory>

#include "DNA_light_types.h"
#include "GPU_material.hh"

#include "DRW_gpu_wrapper.hh"

#include "eevee_camera.hh"
#include "eevee_light_shared.hh"
#include "eevee_sampling.hh"
#include "eevee_sync.hh"

namespace blender::eevee {

class Instance;
class ShadowModule;
class ShadowDirectional;
class ShadowPunctual;

/* -------------------------------------------------------------------- */
/** \name Light Object
 * \{ */

using LightCullingDataBuf = draw::StorageBuffer<LightCullingData>;
using LightCullingKeyBuf = draw::StorageArrayBuffer<uint, LIGHT_CHUNK, true>;
using LightCullingTileBuf = draw::StorageArrayBuffer<uint, LIGHT_CHUNK, true>;
using LightCullingZbinBuf = draw::StorageArrayBuffer<uint, CULLING_ZBIN_COUNT, true>;
using LightCullingZdistBuf = draw::StorageArrayBuffer<float, LIGHT_CHUNK, true>;
using LightDataBuf = draw::StorageArrayBuffer<LightData, LIGHT_CHUNK>;

struct Light : public LightData, NonCopyable {
  /* Persistent ObjectKey entry, independent of view culling and display name. */
  uint64_t di_identity = 0;
  int di_slot = -1;
 public:
  bool initialized = false;
  bool used = false;
  blender::Image *style_image = nullptr;
  bNodeTree *style_nodetree = nullptr;
  const char *style_nodetree_name = nullptr;
  uint64_t style_light_uid = 0;
  bool style_nodetree_dirty = false;
  const blender::Object *emitter_object = nullptr;

  /** Pointers to source Shadow. Type depends on `LightData::type`. */
  ShadowDirectional *directional = nullptr;
  ShadowPunctual *punctual = nullptr;

  /** Used by shadow sync. */
  uint2 shadow_set_membership = uint2(0);

  Light()
  {
    /* Avoid valgrind warning. */
    this->type = LIGHT_SUN;
  }

  /* Only used for debugging. */
#ifndef NDEBUG
  Light(Light &&other)
  {
    *static_cast<LightData *>(this) = other;
    this->initialized = other.initialized;
    this->used = other.used;
    this->style_image = other.style_image;
    this->style_nodetree = other.style_nodetree;
    this->style_nodetree_name = other.style_nodetree_name;
    this->style_light_uid = other.style_light_uid;
    this->style_nodetree_dirty = other.style_nodetree_dirty;
    this->emitter_object = other.emitter_object;
    this->directional = other.directional;
    this->punctual = other.punctual;
    this->shadow_set_membership = other.shadow_set_membership;
    other.directional = nullptr;
    other.punctual = nullptr;
  }

  ~Light()
  {
    BLI_assert(directional == nullptr);
    BLI_assert(punctual == nullptr);
  }
#endif

  void sync(ShadowModule &shadows,
            float4x4 object_to_world,
            char visibility_flag,
            const blender::Light *la,
            uint64_t light_set_membership,
            uint64_t shadow_set_membership,
            float threshold,
            bool hwrt);

  void shadow_ensure(ShadowModule &shadows);
  void shadow_discard_safe(ShadowModule &shadows);

  void debug_draw();

 private:
  float shadow_lod_min_get(const blender::Light *la);
  float shadow_shape_size_get(const blender::Light *la);
  float attenuation_radius_get(const blender::Light *la, float light_threshold, float light_power);
  void shape_parameters_set(const blender::Light *la,
                            const float3 &scale,
                            const float3 &z_axis,
                            float threshold,
                            float area_surface_power,
                            bool use_jitter);
  float shape_radiance_get();
  float point_radiance_get();
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name LightModule
 * \{ */

/**
 * The light module manages light data buffers and light culling system.
 */
class LightModule {
  friend ShadowModule;

 private:
  /* Keep tile count reasonable for memory usage and 2D culling performance. */
  static constexpr uint max_memory_threshold = 32 * 1024 * 1024; /* 32 MiB */
  static constexpr uint max_word_count_threshold = max_memory_threshold / sizeof(uint);
  static constexpr uint max_tile_count_threshold = 8192;

  Instance &inst_;

  /** Map of light objects data. Converted to flat array each frame. */
  Map<ObjectKey, Light> light_map_;
  int hwrt_shadow_count_ = 0;
  int hwrt_map_count_ = 0;
  int soft_count_ = 0;
  std::array<int, 5> soft_slots_{};
  std::array<float3, 5> soft_direction_{};
  std::array<uint64_t, 5> soft_keys_{};

  uint64_t di_serial_ = 0;
  /* Per Engine/viewport. Advance only after a real primary view was rendered. */
  bool di_route_ = false;
  bool di_offline_frozen_ = false;
  int2 filter_extent_ = int2(-1);
  uint64_t filter_cap_ = 0;
  bool suppress_di_ = false;
  bool di_auto_ = false;
  bool di_promote_ = false;
  bool di_demote_ = false;
  bool di_active_ = false;
  bool di_pending_ = false;
  bool di_tables_ = false;
  int di_hold_ = 0;
  int di_count_ = 0;
  float di_coverage_ = 0.0f;

  std::array<uint64_t, 32> di_ids_{};
  Vector<int> di_previous_to_current_;
  Vector<int> di_current_to_previous_;
  /**
   * In order to treat the world sun lights the same way as regular lights,
   * an #ObjectKey needs to be associated to each of them.
   */
  ObjectKey world_sunlight_key_[WORLD_SUN_MAX] = {ObjectKey(WORLD_SUN_DIFFUSE),
                                                  ObjectKey(WORLD_SUN_GLOSSY)};
  /** Flat array sent to GPU, populated from light_map_. Source buffer for light culling. */
  LightDataBuf light_buf_ = {"Lights_no_cull"};
  /** Luminous intensity to consider the light boundary at. Used for culling. */
  float light_threshold_ = 0.01f;
  /** If false, will prevent all scene lights from being synced. */
  bool use_scene_lights_ = false;
  /** Number of sun lights synced during the last sync. Used as offset. */
  int sun_lights_len_ = 0;
  int local_lights_len_ = 0;
  /** Sun plus local lights count for convenience. */
  int lights_len_ = 0;

  /**
   * Light Culling
   */

  /** LightData buffer used for rendering. Filled by the culling pass. */
  LightDataBuf culling_light_buf_ = {"Lights_culled"};
  /** Culling information. */
  LightCullingDataBuf culling_data_buf_ = {"LightCull_data"};
  /** Z-distance matching the key for each visible lights. Used for sorting. */
  LightCullingZdistBuf culling_zdist_buf_ = {"LightCull_zdist"};
  /** Key buffer containing only visible lights indices. Used for sorting. */
  LightCullingKeyBuf culling_key_buf_ = {"LightCull_key"};
  /** Zbins containing min and max light index for each Z bin. */
  LightCullingZbinBuf culling_zbin_buf_ = {"LightCull_zbin"};
  /** Bitmap of lights touching each tiles. */
  LightCullingTileBuf culling_tile_buf_ = {"LightCull_tile"};
  /** Culling compute passes. */
  PassSimple culling_ps_ = {"LightCulling"};
  /** Total number of words the tile buffer needs to contain for the render resolution. */
  uint total_word_count_ = 0;
  /** Flipped state of the view being processed. True for planar probe views. */
  bool view_is_flipped_ = false;

  /** Update light on the GPU after culling. Ran for each sample. */
  PassSimple update_ps_ = {"LightUpdate"};
  /** Draw camera-visible light shapes. */
  PassSimple shape_display_ps_ = {"Light.ShapeDisplay"};

  /** Debug Culling visualization. */
  PassSimple debug_draw_ps_ = {"LightCulling.Debug"};

  /** Stylized light cookie atlas texture & packing pass. */
  draw::Texture cookie_dummy_tx_ = {"LightCookieDummy"};
  draw::Texture cookie_atlas_tx_ = {"LightCookieAtlas"};
  gpu::Texture *cookie_atlas_bind_ = nullptr;
  int cookie_atlas_res_ = LIGHT_COOKIE_ATLAS_RES;
  bool cookie_has_layers_ = false;
  bool cookie_pack_pending_ = false;
  bool cookie_bake_pending_ = false;
  Vector<gpu::Texture *> cookie_src_textures_;
  PassSimple cookie_pack_ps_ = {"LightCookiePack"};

  struct LightBakeEntry {
    ListBaseT<LinkData> gpumaterials = {nullptr, nullptr};
    bNodeTree *last_nodetree = nullptr;
    bool constant_emission = false;
    float4 last_color = float4(0.0f);
    float last_strength = 0.0f;
  };
  struct CookieBakeItem {
    int layer = 0;
    int light_bake_type = 0;
    float spot_tan = 1.0f;
    ObjectKey light_key = {};
    GPUMaterial *gpumat = nullptr;
    Framebuffer fb = {"LightCookieBake"};
    PassSimple pass = {"LightCookieBake"};
  };
  Map<uint64_t, LightBakeEntry> node_cookie_gpumats_;
  Vector<std::unique_ptr<CookieBakeItem>> cookie_bake_items_;

  /** Light Blocker (3D volume + Mesh SDF atlas) and per-collection intensity overrides. */
  struct BlockerSDFCache {
    uint64_t geom_hash = 0;
    float3 bounds_min = float3(-1.0f);
    float3 bounds_max = float3(1.0f);
    Vector<float> sdf;
    bool used = false;
  };
  struct PendingReceiver {
    const blender::Object *ob = nullptr;
    const blender::Object *parent = nullptr;
    uint32_t res_start = 0;
    uint32_t res_count = 0;
    float4x4 object_to_world;
  };
  Map<const blender::Mesh *, BlockerSDFCache> blocker_sdf_cache_;
  Vector<PendingReceiver> pending_receivers_;
  Map<ObjectKey, uint> receiver_ids_[2];
  Map<ObjectKey, uint> receiver_draw_ids_;
  Vector<uint2, 8> hwrt_links_;

  uint next_receiver_id_ = 0;
  uint receiver_bank_ = 0;
  bool record_ids_ = false;
  bool receiver_upload_pending_ = false;
  using ReceiverTokens = draw::StorageVectorBuffer<uint4, 64>;
  std::unique_ptr<ReceiverTokens> receiver_tokens_;

  Map<const blender::Object *, uint64_t> object_override_map_;
  draw::StorageVectorBuffer<LightBlockerData, 16> blocker_buf_ = {"LightBlockerBuf"};
  draw::StorageVectorBuffer<LightCollectionOverrideData, 16> override_buf_ = {"LightOverrideBuf"};
  draw::StorageVectorBuffer<uint2, 64> obj_override_mask_buf_ = {"LightObjOverrideMaskBuf"};
  draw::Texture blocker_sdf_dummy_tx_ = {"LightBlockerSdfDummy"};
  draw::Texture blocker_sdf_tx_ = {"LightBlockerSdfAtlas"};
  gpu::Texture *blocker_sdf_bind_ = nullptr;
  uint64_t blocker_sdf_atlas_hash_ = 0;
  uint64_t blocker_override_signature_ = 0;
  uint64_t cookie_bake_revision_ = 0;

 public:
  LightModule(Instance &inst) : inst_(inst) {};
  ~LightModule();

  void begin_sync();
  void sync_light(const ObjectRef &ob_ref);
  void sync_shadow_focus(Light &light);
  void sync_receiver_object(const ObjectHandle &ob_handle);
  void end_sync();

  /**
   * Update acceleration structure for the given view.
   */
  void set_view(View &view, const int2 extent);

  void shape_display_draw(View &view, gpu::FrameBuffer *view_fb);
  void debug_draw(View &view, gpu::FrameBuffer *view_fb);

  /** Zero-radius emitters cast hard shadows. Preserve their exact edge when
   * there is no soft source to denoise in the combined diffuse lighting. */
  const std::array<uint64_t, 32> &di_ids() const { return di_ids_; }
  int di_local_count() const { return local_lights_len_; }
  bool no_light_sources() const { return lights_len_ == 0; }
  bool di_active() const { return di_active_; }
  uint64_t filter_budget() const { return filter_cap_; }
  void publish_direct_view();

  void bind_di_keys(PassSimple &pass)
  {
    pass.bind_ssbo("di_keys", &culling_key_buf_);
    pass.push_constant("di_stride", lights_len_);
  }

  void receiver_material_signature(uint index, uint signature);
  void receiver_discontinuous(uint index);
  void receiver_motion(uint index, const float4x4 &delta);
  void bind_receiver_tokens(PassSimple &pass)
  {
    if (receiver_upload_pending_) {
      receiver_tokens_->push_update();
      receiver_upload_pending_ = false;
    }
    pass.bind_ssbo("u_receivers", &*receiver_tokens_);
  }
  bool has_receiver_tokens() const
  {
    return record_ids_ && receiver_tokens_ != nullptr;
  }

  uint receiver_draw_id(const ObjectKey &key) const
  {
    return receiver_draw_ids_.lookup_default(key, 0u);
  }
  Span<uint2> shadow_links() const
  {
    return hwrt_links_.as_span();
  }

  float3 soft_direction(int slot) const { return soft_direction_[slot]; }
  int soft_count() const
  {
    return soft_count_;
  }
  const std::array<uint64_t, 5> &soft_keys() const
  {
    return soft_keys_;
  }
  void bind_soft(PassSimple &pass)
  {
    pass.bind_ssbo("u_lamps", &light_buf_);
    pass.push_constant("u_slots", int4(soft_slots_[0], soft_slots_[1], soft_slots_[2], soft_slots_[3]));
    pass.push_constant("u_fifth", soft_slots_[4]);
  }

  int hwrt_map_count() const
  {
    return hwrt_map_count_;
  }

  int hwrt_shadow_count() const
  {
    return hwrt_shadow_count_;
  }

  bool has_soft_shadows() const
  {
    for (const Light &light : light_map_.values()) {
      if ((light.directional && light.sun.shadow_angle > 0.0f) ||
          (light.punctual && light.local.local.shadow_radius > 0.0f))
      {
        return true;
      }
    }
    return false;
  }

  const Light *lookup_light(const ObjectKey &key) const
  {
    return light_map_.lookup_ptr(key);
  }

  gpu::Texture **cookie_atlas_texture_ptr()
  {
    return &cookie_atlas_bind_;
  }

  gpu::Texture **blocker_sdf_texture_ptr()
  {
    return &blocker_sdf_bind_;
  }

  draw::StorageVectorBuffer<LightBlockerData, 16> &blocker_buf()
  {
    return blocker_buf_;
  }

  draw::StorageVectorBuffer<LightCollectionOverrideData, 16> &override_buf()
  {
    return override_buf_;
  }

  uint64_t get_object_override_mask(const blender::Object *ob) const;

  uint64_t blocker_override_signature() const
  {
    return blocker_override_signature_;
  }

  uint64_t cookie_bake_revision() const
  {
    return cookie_bake_revision_;
  }

  template<typename PassType> void bind_resources(PassType &pass)
  {
    pass.bind_ssbo(LIGHT_CULL_BUF_SLOT, &culling_data_buf_);
    pass.bind_ssbo(LIGHT_BUF_SLOT, &culling_light_buf_);
    pass.bind_ssbo(LIGHT_ZBIN_BUF_SLOT, &culling_zbin_buf_);
    pass.bind_ssbo(LIGHT_TILE_BUF_SLOT, &culling_tile_buf_);
    pass.bind_ssbo(LIGHT_BLOCKER_BUF_SLOT, &blocker_buf_);
    pass.bind_ssbo(LIGHT_OVERRIDE_BUF_SLOT, &override_buf_);
    pass.bind_ssbo(LIGHT_OBJ_OVERRIDE_MASK_BUF_SLOT, &obj_override_mask_buf_);
    pass.bind_texture(
        LIGHT_COOKIE_TEX_SLOT,
        &cookie_atlas_bind_,
        GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP});
    pass.bind_texture(
        LIGHT_BLOCKER_SDF_TEX_SLOT,
        &blocker_sdf_bind_,
        GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR});
  }

 private:
  void culling_pass_sync();
  void update_pass_sync();
  void shape_display_pass_sync();
  void debug_pass_sync();

  void add_world_sun_light(const ObjectKey &key, bool use_diffuse, bool use_glossy);
};

/** \} */

}  // namespace blender::eevee
