/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 *
 * Random number generator, contains persistent state and sample count logic.
 */

#include "RNA_access.hh"

#include "BKE_colortools.hh"
#include "BKE_scene.hh"

#include "BLI_rand.hh"
#include "BLI_rand_c.hh"
#include "BLI_time.hh"

#include "BLI_math_base.hh"
#include "BLI_math_base_safe.hh"

#include "eevee_instance.hh"
#include "eevee_sampling.hh"
#include "engines/eevee_hwrt/hwrt_options.hh"
#include "engines/eevee_hwrt/hwrt_film.hh"
#include <cmath>
#include <cstdio>

namespace blender::eevee {

/* -------------------------------------------------------------------- */
/** \name Sampling
 * \{ */

void Sampling::init(const Scene *scene)
{
  /* Note: Cycles have different option for view layers sample overrides. The current behavior
   * matches the default `Use`, which simply override if non-zero. */
  uint64_t render_sample_count = (inst_.view_layer->samples > 0) ? inst_.view_layer->samples :
                                                                   inst_.settings().taa_render_samples;

  sample_count_ = inst_.is_viewport() ? inst_.settings().taa_samples : render_sample_count;
  time_limit_ = inst_.settings().time_limit;

  if (inst_.is_image_render) {
    sample_count_ = math::max(uint64_t(1), sample_count_);
  }

  if (sample_count_ == 0) {
    BLI_assert(inst_.is_viewport());
    sample_count_ = infinite_sample_count_;
  }

  if (inst_.is_viewport()) {
    /* We can't rely on the film module as it is initialized later. */
    int pixel_size = BKE_render_preview_pixel_size(&inst_.scene->r);
    if (pixel_size > 1) {
      /* Enforce to render at least all the film pixel once. */
      sample_count_ = max_ii(sample_count_, square_i(pixel_size));
    }
  }

  motion_blur_steps_ = !inst_.is_viewport() && ((scene->r.mode & R_MBLUR) != 0) ?
                           inst_.settings().motion_blur_steps :
                           1;
  sample_count_ = divide_ceil_u(sample_count_, motion_blur_steps_);

  if (inst_.settings().flag & SCE_EEVEE_DOF_JITTER) {
    if (sample_count_ == infinite_sample_count_) {
      /* Special case for viewport continuous rendering. We clamp to a max sample
       * to avoid the jittered dof never converging. */
      dof_ring_count_ = 6;
    }
    else {
      dof_ring_count_ = sampling_web_ring_count_get(dof_web_density_, sample_count_);
    }
    dof_sample_count_ = sampling_web_sample_count_get(dof_web_density_, dof_ring_count_);
    /* Change total sample count to fill the web pattern entirely. */
    sample_count_ = divide_ceil_u(sample_count_, dof_sample_count_) * dof_sample_count_;
  }
  else {
    dof_ring_count_ = 0;
    dof_sample_count_ = 1;
  }

  /* Only multiply after to have full the full DoF web pattern for each time steps. */
  sample_count_ *= motion_blur_steps_;

  auto clamp_value_load = [](float value) { return (value > 0.0) ? value : unclamped_max; };

  clamp_data_.sun_threshold = clamp_value_load(inst_.world.sun_threshold());
  clamp_data_.surface_direct = clamp_value_load(inst_.settings().clamp_surface_direct);
  clamp_data_.surface_indirect = clamp_value_load(inst_.settings().clamp_surface_indirect);
  clamp_data_.volume_direct = clamp_value_load(inst_.settings().clamp_volume_direct);
  clamp_data_.volume_indirect = clamp_value_load(inst_.settings().clamp_volume_indirect);

  /* An invalid animated gain affects both deferred and forward lighting. */
  const auto finite_gain = [](float gain) { return std::isfinite(gain) ? gain : 1.0f; };
  clamp_data_.direct_scale = finite_gain(inst_.settings().direct_light_intensity);
  clamp_data_.indirect_scale = finite_gain(inst_.settings().indirect_light_intensity);

  /* Options for overwriting pixel jitter sample position. */
  PointerRNA prop_scene = RNA_id_pointer_create(const_cast<ID *>(&scene->id));
  blender::PropertyRNA *override_pixel_jitter_sample_prop = RNA_struct_find_property(
      &prop_scene, "[\"override_pixel_jitter_sample\"]");
  use_custom_pixel_jitter_sample_ = false;
  if (override_pixel_jitter_sample_prop) {
    const int array_length = RNA_property_array_length(&prop_scene,
                                                       override_pixel_jitter_sample_prop);
    if (array_length == 2) {
      RNA_property_float_get_array(
          &prop_scene, override_pixel_jitter_sample_prop, &custom_pixel_jitter_sample_[0]);
      use_custom_pixel_jitter_sample_ = true;
    }
    else if (array_length != 0) {
      printf("%s: scene.custom_pixel_jitter_sample length is not 0 or 2.\n", __func__);
    }
  }

  if (!inst_.is_viewport()) {
    start_render_time_ = BLI_time_now_seconds();
  }
}

void Sampling::init(const Object &probe_object)
{
  BLI_assert(inst_.is_baking());
  const blender::LightProbe &lightprobe = DRW_object_get_data_for_drawing<blender::LightProbe>(
      probe_object);

  sample_count_ = max_ii(1, lightprobe.grid_bake_samples);
  sample_ = 0;
  start_render_time_ = BLI_time_now_seconds();
}

void Sampling::end_sync()
{
  if (reset_) {
    viewport_sample_ = 0;
    start_render_time_ = BLI_time_now_seconds();
  }

  if (inst_.is_viewport()) {

    /* Do not count a moving preview as the first three still samples. Start
     * the independent deterministic prefix once, and stay there until reset. */
    const bool rt_preview = inst_.is_hwrt_engine &&
                        !inst_.is_viewport_image_render && !inst_.camera.is_panoramic() &&
                        !inst_.film.raster_active() && !inst_.film.dlss_enabled();
    if (reset_ || !rt_preview) {
      progressive_ = false;
    }
    if (rt_preview && !progressive_ && viewport_sample_ >= interactive_mode_threshold) {
      viewport_sample_ = 0;
      sample_ = 0;
      progressive_ = true;
    }
    interactive_mode_ = !progressive_ && viewport_sample_ < interactive_mode_threshold;

    const bool interactive_mode_disabled =
        (!rt_preview && !inst_.film.dlss_enabled() &&
         (inst_.settings().flag & SCE_EEVEE_TAA_REPROJECTION) == 0) ||
        inst_.is_viewport_image_render;
    if (interactive_mode_disabled) {
      interactive_mode_ = false;
      sample_ = viewport_sample_;
    }
    else if (interactive_mode_) {
      int interactive_sample_count = interactive_sample_max_;

      if (viewport_sample_ < interactive_sample_count) {
        /* Loop over the same starting samples. */
        sample_ = sample_ % interactive_sample_count;
      }
      else {
        /* Break out of the loop and resume normal pattern. */
        sample_ = interactive_sample_count;
      }
    }
  }
}

void Sampling::update_time()
{
  if (time_limit_ > 0.0f) {
    current_time_ = BLI_time_now_seconds();
  }
}

bool Sampling::check_time_limit_reached() const
{
  if (time_limit_ > 0.0f && sample_ > 0 && viewport_sample_ > 0) {
    if (current_time_ - start_render_time_ >= time_limit_) {
      return true;
    }
  }
  return false;
}

/* Film-specific digital nets. Each flip depends on a dimension key and the
 * previous scrambled digits. Never derive closure or alpha from camera jitter. */
static uint32_t film_mix(uint32_t x)
{
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}

static float film_owen(uint32_t index, uint32_t key, bool second = false)
{
  uint32_t value = 0;
  uint32_t direction = 1u << 31u;
  while (index != 0u) {
    if (index & 1u) {
      value ^= direction;
    }
    direction = second ? (direction ^ (direction >> 1u)) : (direction >> 1u);
    index >>= 1u;
  }
  uint32_t prefix = 1u;
  for (int i = 0; i < 24; i++) {
    const uint32_t flip = film_mix(prefix ^ key);
    prefix = (prefix << 1u) | ((value ^ flip) >> 31u);
    value <<= 1u;
  }
  return float(prefix & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static float2 film_pixel(uint32_t index, uint64_t samples)
{
  /* A centrally symmetric (0,4,2) net. Every dyadic 2/4/8/16 prefix
   * has zero first moment and one point in each equal-area dyadic box.
   * Prefixes 4, 8 and 16 also have equal axis variance and zero covariance. */
  static constexpr uint8_t net[16][2] = {
      {2, 6},   {13, 9}, {6, 13},  {9, 2},  {4, 1}, {11, 14}, {1, 11}, {14, 4},
      {15, 12}, {0, 3},  {10, 7},  {5, 8},  {7, 5}, {8, 10},  {3, 15}, {12, 0}};
  if (samples == 1) {
    return float2(0.5f);
  }
  const uint32_t slot = index & 15u;
  const uint32_t block = index >> 4u;
  float2 sub(0.5f);
  if (block != 0) {
    /* Further blocks refine each cell with a different scrambled 2D
     * sequence. The two members of a pair have opposite sub-cell offsets. */
    const uint32_t salt = (slot >> 1u) * 0x9e3779b9u;
    sub = float2(film_owen(block - 1u, salt ^ 0x2a4929bdu),
                 film_owen(block - 1u, salt ^ 0xc38d8fd9u, true));
    if (slot & 1u) {
      sub = 1.0f - sub;
    }
    sub = math::clamp(sub, float2(0.00001f), float2(0.99999f));
  }
  return (float2(float(net[slot][0]), float(net[slot][1])) + sub) * (1.0f / 16.0f);
}

/* Centered Hammersley set with a different cyclic shift on each axis.
 * Use only for the interactive camera, independently of exposure time. */
static float2 moving_sensor(uint32_t index)
{
  const uint32_t i = index & 7u;
  const uint32_t r = ((i & 1u) << 2u) | (i & 2u) | ((i & 4u) >> 2u);
  return (float2((i * 3u + 3u) & 7u, (r + 5u) & 7u) + 0.5f) * 0.125f;
}

void Sampling::film_sample(const uint32_t index)
{
  const auto &opt = hwrt::film_options();
  if (opt.camera && !use_custom_pixel_jitter_sample_ &&
      inst_.film.scaling_factor_get() == 1 && opt.sequence == 0)
  {
    const bool realtime = interactive_mode() && inst_.is_playback;
    const float2 uv = realtime ? moving_sensor(index) :
                                 film_pixel(index, interactive_mode() ? 16 : sample_count_);
    data_.dimensions[SAMPLING_FILTER_U] = uv.x;
    data_.dimensions[SAMPLING_FILTER_V] = uv.y;
  }
  if (opt.domains) {
    /* No branch can consume a later domain's random numbers. The lens web,
     * area-light disk and volumetric integration retain their own contracts. */
    data_.dimensions[SAMPLING_TIME] = film_owen(index, 0x422951abu);
    data_.dimensions[SAMPLING_CLOSURE] = film_owen(index, 0x12524a51u, true);
    data_.dimensions[SAMPLING_RAYTRACE_X] = film_owen(index, 0x098356f9u);
    data_.dimensions[SAMPLING_RAYTRACE_U] = film_owen(index, 0x8e41744bu);
    data_.dimensions[SAMPLING_RAYTRACE_V] = film_owen(index, 0xf66d77d1u, true);
    data_.dimensions[SAMPLING_RAYTRACE_W] = film_owen(index, 0x0951b5d9u);
    data_.dimensions[SAMPLING_TRANSPARENCY] = film_owen(index, 0xa1667ea9u, true);
    data_.dimensions[SAMPLING_SSS_U] = film_owen(index, 0x3bc5278fu);
    data_.dimensions[SAMPLING_SSS_V] = film_owen(index, 0xf1ab3647u, true);
    data_.dimensions[SAMPLING_FILM_U] = film_owen(index, 0x508ad325u);
  }
}

void Sampling::film_commit()
{
  if (interactive_mode() && inst_.materials.queued_shaders_count == 0 &&
      inst_.materials.queued_textures_count == 0)
  {
    draw_sequence_++;
  }
}

void Sampling::step()
{
  const uint64_t raster_index = sample_ + inst_.film.raster_phase();
  {
    /* Repeat the sequence for all pixels that are being up-scaled. */
    uint64_t sample_filter = raster_index / square_i(inst_.film.scaling_factor_get());
    if (interactive_mode()) {
      sample_filter = sample_filter % interactive_sample_aa_;
    }
    /* TODO(fclem) we could use some persistent states to speedup the computation. */
    double2 r, offset = {0, 0};
    if (use_custom_pixel_jitter_sample_) {
      r[0] = custom_pixel_jitter_sample_[0];
      r[1] = custom_pixel_jitter_sample_[1];
      data_.dimensions[SAMPLING_FILTER_U] = fractf(r[0] + 0.5f);
      data_.dimensions[SAMPLING_FILTER_V] = fractf(r[1] + 0.5f);
    }
    else {
      /* Using 2,3 primes as per UE4 Temporal AA presentation.
       * http://advances.realtimerendering.com/s2014/epic/TemporalAA.pptx (slide 14) */
      uint2 primes = {2, 3};
      BLI_halton_2d(primes, offset, sample_filter + 1, r);
      /* WORKAROUND: We offset the distribution to make the first sample (0,0). This way, we are
       * assured that at least one of the samples inside the TAA rotation will match the one from
       * the draw manager. This makes sure overlays are correctly composited in static scene. */
      data_.dimensions[SAMPLING_FILTER_U] = fractf(r[0] + (1.0f / 2.0f));
      data_.dimensions[SAMPLING_FILTER_V] = fractf(r[1] + (2.0f / 3.0f));
    }
    /* TODO de-correlate. */
    if (inst_.film.raster_group() > 1) {
      const int group = inst_.film.raster_group();
      const uint64_t position = sample_filter / group;
      if (sample_count() == 8 && group == 2) {
        constexpr float pattern[4][2] = {{0.375f, 0.125f}, {0.875f, 0.375f},
                                         {0.125f, 0.625f}, {0.625f, 0.875f}};
        data_.dimensions[SAMPLING_FILTER_U] = pattern[position % 4][0];
        data_.dimensions[SAMPLING_FILTER_V] = pattern[position % 4][1];
      }
      else {
        double2 camera;
        uint2 bases = {2, 3};
        BLI_halton_2d(bases, offset, position + 1, camera);
        data_.dimensions[SAMPLING_FILTER_U] = fractf(camera[0] + 0.5f);
        data_.dimensions[SAMPLING_FILTER_V] = fractf(camera[1] + 2.0f / 3.0f);
      }
    }
    data_.dimensions[SAMPLING_TIME] = r[0];
    data_.dimensions[SAMPLING_CLOSURE] = r[1];
    data_.dimensions[SAMPLING_RAYTRACE_X] = r[0];
  }
  {
    double3 r, offset = {0, 0, 0};
    uint3 primes = {5, 7, 3};
    BLI_halton_3d(primes, offset, raster_index + 1, r);
    data_.dimensions[SAMPLING_LENS_U] = r[0];
    data_.dimensions[SAMPLING_LENS_V] = r[1];
    /* TODO de-correlate. */
    data_.dimensions[SAMPLING_LIGHTPROBE] = r[0];
    data_.dimensions[SAMPLING_TRANSPARENCY] = r[1];
    /* TODO de-correlate. */
    data_.dimensions[SAMPLING_AO_U] = r[0];
    data_.dimensions[SAMPLING_AO_V] = r[1];
    data_.dimensions[SAMPLING_AO_W] = r[2];
    /* TODO de-correlate. */
    data_.dimensions[SAMPLING_CURVES_U] = r[0];
  }
  {
    uint64_t sample_raytrace = raster_index;
    if (interactive_mode()) {
      sample_raytrace = sample_raytrace % interactive_sample_raytrace_;
    }
    /* Using leaped Halton sequence so we can reused the same primes as lens. */
    double3 r, offset = {0, 0, 0};
    uint64_t leap = 13;
    uint3 primes = {5, 7, 11};
    BLI_halton_3d(primes, offset, sample_raytrace * leap + 1, r);
    data_.dimensions[SAMPLING_RAYTRACE_U] = r[0];
    data_.dimensions[SAMPLING_RAYTRACE_V] = r[1];
    data_.dimensions[SAMPLING_RAYTRACE_W] = r[2];

    /* The first four leaped base-7 samples cluster around the angular seam. With
     * one shadow ray and a short accumulation, take the bit-reversed prefix of
     * eight samples to cover opposite sectors early. Keep longer sequences intact. */
    if (sample_count_ <= 4 && inst_.settings().shadow_ray_count == 1 &&
        (sample_raytrace == 1 || sample_raytrace == 3))
    {
      offset = double3(0.0);
      BLI_halton_3d(primes, offset, (sample_raytrace + 3) * leap + 1, r);
    }
    /* Rotate the whole disk by fractions of one sector. The first two and
     * four samples interleave the ray sets, even for an even ray count. */
    const int rays = inst_.settings().shadow_ray_count;
    if (sample_count_ <= 4 && rays > 1 &&
        (inst_.settings().shadow_filter_flags & SCE_EEVEE_SHADOW_POISSON))
    {
      constexpr double rotation[4] = {0.0, 0.5, 0.25, 0.75};
      r[1] = (1.0 / 7.0) + rotation[sample_raytrace % 4] / double(rays);
    }
    data_.dimensions[SAMPLING_SHADOW_U] = r[0];
    data_.dimensions[SAMPLING_SHADOW_V] = r[1];
    data_.dimensions[SAMPLING_SHADOW_W] = r[2];
  }
  {
    double3 r, offset = {0, 0, 0};
    uint3 primes = {2, 3, 5};
    BLI_halton_3d(primes, offset, raster_index + 1, r);
    /* WORKAROUND: We offset the distribution to make the first sample (0,0,0). */
    /* TODO de-correlate. */
    data_.dimensions[SAMPLING_SHADOW_I] = fractf(r[0] + (1.0 / 2.0));
    data_.dimensions[SAMPLING_SHADOW_J] = fractf(r[1] + (2.0 / 3.0));
    data_.dimensions[SAMPLING_SHADOW_K] = fractf(r[2] + (4.0 / 5.0));
  }
  {
    uint64_t sample_volume = sample_;
    if (interactive_mode()) {
      sample_volume = sample_volume % interactive_sample_volume_;
    }
    double3 r, offset = {0, 0, 0};
    uint3 primes = {2, 3, 5};
    BLI_halton_3d(primes, offset, sample_volume + 1, r);
    /* WORKAROUND: We offset the distribution to make the first sample (0,0,0). */
    data_.dimensions[SAMPLING_VOLUME_U] = fractf(r[0] + (1.0 / 2.0));
    data_.dimensions[SAMPLING_VOLUME_V] = fractf(r[1] + (2.0 / 3.0));
    data_.dimensions[SAMPLING_VOLUME_W] = fractf(r[2] + (4.0 / 5.0));
  }
  {
    /* Using leaped Halton sequence so we can reused the same primes. */
    double2 r, offset = {0, 0};
    uint64_t leap = 5;
    uint2 primes = {2, 3};
    BLI_halton_2d(primes, offset, raster_index * leap + 1, r);
    data_.dimensions[SAMPLING_SHADOW_X] = r[0];
    data_.dimensions[SAMPLING_SHADOW_Y] = r[1];
    /* TODO de-correlate. */
    data_.dimensions[SAMPLING_SSS_U] = r[0];
    data_.dimensions[SAMPLING_SSS_V] = r[1];
  }
  {
    /* Separate sequence for G-buffer quantization dithering. */
    double3 r, offset = {0, 0, 0};
    uint3 primes = {11, 13, 17};
    BLI_halton_3d(primes, offset, raster_index + 1, r);
    data_.dimensions[SAMPLING_GBUFFER_U] = r[0];
    data_.dimensions[SAMPLING_GBUFFER_V] = r[1];
    data_.dimensions[SAMPLING_GBUFFER_W] = r[2];
  }
  {
    /* Separate sequence for film accumulation buffer quantization dithering (see #129533). */
    double x, offset = 0;
    BLI_halton_1d(19, offset, raster_index + 1, &x);
    data_.dimensions[SAMPLING_FILM_U] = float(x);
  }
  {
    /* Separate sequence for panoramic film sample jittering. */
    double2 r, offset = {0, 0};
    uint64_t leap = 4;
    uint2 primes = {5, 7};
    BLI_halton_2d(primes, offset, raster_index * leap + 1, r);
    data_.dimensions[SAMPLING_PANORAMIC_U] = r[0];
    data_.dimensions[SAMPLING_PANORAMIC_V] = r[1];
  }

  /* Only the experimental interaction stream changes. Camera jitter remains
   * coherent over the whole image. No mutation of the shutter, lens, custom
   * overrides, integer pixel stratification or final-render sequences. */
  if (inst_.is_hwrt_engine && interactive_mode() && inst_.film.temporal_geometry_requested() &&
      hwrt::film_options().sequence != 0)
  {
    const auto &opt = hwrt::film_options();
    const int percent = inst_.film.film_percent();
    const int count = opt.phase ? opt.phase :
        std::clamp((80000 + percent * percent - 1) / (percent * percent), 8, 32);
    const int phase = int(sample_ % count);
    if (!use_custom_pixel_jitter_sample_ && inst_.film.scaling_factor_get() == 1) {
      data_.dimensions[SAMPLING_FILTER_U] = fractf(0.5f + phase * 0.754877666f);
      data_.dimensions[SAMPLING_FILTER_V] = fractf(0.5f + phase * 0.569840291f);
    }
    /* Modular products give different full-period, reproducible rotations
     * from one index. Use the high 24 bits to stay strictly below 1. */
    const uint32_t n = uint32_t(sample_ + 1);
    data_.dimensions[SAMPLING_CLOSURE] = float((n * 2654435769u) >> 8u) / 16777216.0f;
    data_.dimensions[SAMPLING_RAYTRACE_X] = float((n * 1779033703u) >> 8u) / 16777216.0f;
    data_.dimensions[SAMPLING_AO_W] = float((n * 3144134277u) >> 8u) / 16777216.0f;
    if (opt.trace) {
      std::fprintf(stderr, "FilmPhase index=%d period=%d override=%d uv=%.8g,%.8g closure=%.8g "
                           "ray=%.8g ao=%.8g\n",
                   phase, count, int(use_custom_pixel_jitter_sample_),
                   double(data_.dimensions[SAMPLING_FILTER_U]), double(data_.dimensions[SAMPLING_FILTER_V]),
                   double(data_.dimensions[SAMPLING_CLOSURE]), double(data_.dimensions[SAMPLING_RAYTRACE_X]),
                   double(data_.dimensions[SAMPLING_AO_W]));
    }
  }

  if (inst_.is_hwrt_engine && inst_.is_viewport()) {
    const int frame = inst_.scene->r.cfra;
    const bool playing = interactive_mode() && inst_.is_playback;
    if (playing && (!playing_ || playback_camera_ != inst_.camera_orig_object ||
                    (frame != playback_frame_ && frame != playback_frame_ + 1) ||
                    inst_.velocity.camera_changed_projection()))
    {
      draw_sequence_ = 0;
    }
    playing_ = playing;
    playback_frame_ = frame;
    playback_camera_ = inst_.camera_orig_object;
  }
  film_index_ = interactive_mode() ? draw_sequence_ : uint32_t(raster_index);
  if (inst_.is_hwrt_engine && !inst_.is_baking() &&
      !inst_.camera.is_panoramic() && !inst_.film.raster_active() &&
      !inst_.film.dlss_enabled())
  {
    film_sample(film_index_);
  }

  /* Development-only Cranley-Patterson rotations for matched multi-seed tests.
   * Do not disturb raster jitter, the camera, DOF or any other render engine. */
  const bool animate = inst_.is_hwrt_engine && !inst_.is_viewport() &&
                       hwrt::film_options().stage >= 6 && hwrt::film_options().frame_seed;
  if (inst_.is_hwrt_engine && (hwrt::options().seed || animate)) {
    const uint32_t seed = uint32_t(hwrt::options().seed) +
                          (animate ? uint32_t(inst_.scene->r.cfra) : 0u);
    for (const int dim : {SAMPLING_SHADOW_U, SAMPLING_SHADOW_V, SAMPLING_SHADOW_W,
                          SAMPLING_RAYTRACE_X, SAMPLING_RAYTRACE_U, SAMPLING_RAYTRACE_V,
                          SAMPLING_RAYTRACE_W}) {
      uint32_t key = seed * 2654435761u + uint32_t(dim) * 2246822519u;
      key = (key ^ (key >> 16u)) * 3266489917u;
      key ^= key >> 15u;
      const float shift = float(key >> 8u) * (1.0f / 16777216.0f);
      data_.dimensions[dim] = fractf(data_.dimensions[dim] + shift);
    }
  }

  for (int i : IndexRange(SAMPLING_DIMENSION_COUNT)) {
    /* These numbers are often fed to `sqrt`. Make sure their values are in the expected range. */
    BLI_assert(data_.dimensions[i] >= 0.0f);
    BLI_assert(data_.dimensions[i] < 1.0f);
    UNUSED_VARS_NDEBUG(i);
  }

  data_.push_update();

  viewport_sample_++;
  sample_++;

  reset_ = false;
}

void Sampling::reset()
{
  BLI_assert(inst_.is_viewport());
  reset_ = true;
}

bool Sampling::is_reset() const
{
  BLI_assert(inst_.is_viewport());
  return reset_;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sampling patterns
 * \{ */

float3 Sampling::sample_ball(const float3 &rand)
{
  float3 sample;
  sample.z = rand.x * 2.0f - 1.0f; /* cos theta */

  float r = sqrtf(fmaxf(0.0f, 1.0f - square_f(sample.z))); /* sin theta */

  float omega = rand.y * 2.0f * M_PI;
  sample.x = r * cosf(omega);
  sample.y = r * sinf(omega);

  sample *= sqrtf(sqrtf(rand.z));
  return sample;
}

float2 Sampling::sample_disk(const float2 &rand)
{
  float omega = rand.y * 2.0f * M_PI;
  return sqrtf(rand.x) * float2(cosf(omega), sinf(omega));
}

float3 Sampling::sample_hemisphere(const float2 &rand)
{
  const float omega = rand.y * 2.0f * M_PI;
  const float cos_theta = rand.x;
  const float sin_theta = safe_sqrtf(1.0f - square_f(cos_theta));
  return float3(sin_theta * float2(cosf(omega), sinf(omega)), cos_theta);
}

float3 Sampling::sample_sphere(const float2 &rand)
{
  const float omega = rand.y * 2.0f * M_PI;
  const float cos_theta = rand.x * 2.0f - 1.0f;
  const float sin_theta = safe_sqrtf(1.0f - square_f(cos_theta));
  return float3(sin_theta * float2(cosf(omega), sinf(omega)), cos_theta);
}

float2 Sampling::sample_spiral(const float2 &rand)
{
  /* Fibonacci spiral. */
  float omega = 4.0f * M_PI * (1.0f + sqrtf(5.0f)) * rand.x;
  float r = sqrtf(rand.x);
  /* Random rotation. */
  omega += rand.y * 2.0f * M_PI;
  return r * float2(cosf(omega), sinf(omega));
}

void Sampling::dof_disk_sample_get(float *r_radius, float *r_theta) const
{
  if (dof_ring_count_ == 0) {
    *r_radius = *r_theta = 0.0f;
    return;
  }

  int s = sample_ - 1;
  int ring = 0;
  int ring_sample_count = 1;
  int ring_sample = 1;

  s = s * (dof_web_density_ - 1);
  s = s % dof_sample_count_;

  /* Choosing sample to we get faster convergence.
   * The issue here is that we cannot map a low discrepancy sequence to this sampling pattern
   * because the same sample could be chosen twice in relatively short intervals. */
  /* For now just use an ascending sequence with an offset. This gives us relatively quick
   * initial coverage and relatively high distance between samples. */
  /* TODO(@fclem) We can try to order samples based on a LDS into a table to avoid duplicates.
   * The drawback would be some memory consumption and initialize time. */
  int samples_passed = 1;
  while (s >= samples_passed) {
    ring++;
    ring_sample_count = ring * dof_web_density_;
    ring_sample = s - samples_passed;
    ring_sample = (ring_sample + 1) % ring_sample_count;
    samples_passed += ring_sample_count;
  }

  *r_radius = ring / float(dof_ring_count_);
  *r_theta = 2.0f * M_PI * ring_sample / float(ring_sample_count);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cumulative Distribution Function (CDF)
 * \{ */

void Sampling::cdf_from_curvemapping(const CurveMapping &curve, Vector<float> &cdf)
{
  BLI_assert(cdf.size() > 1);
  cdf[0] = 0.0f;
  /* Actual CDF evaluation. */
  for (int u : IndexRange(cdf.size() - 1)) {
    float x = float(u + 1) / float(cdf.size() - 1);
    cdf[u + 1] = cdf[u] + BKE_curvemapping_evaluateF(&curve, 0, x);
  }
  /* Normalize the CDF. */
  for (int u : cdf.index_range()) {
    cdf[u] /= cdf.last();
  }
  /* Just to make sure. */
  cdf.last() = 1.0f;
}

void Sampling::cdf_invert(Vector<float> &cdf, Vector<float> &inverted_cdf)
{
  BLI_assert(cdf.first() == 0.0f && cdf.last() == 1.0f);
  for (int u : inverted_cdf.index_range()) {
    float x = clamp_f(u / float(inverted_cdf.size() - 1), 1e-5f, 1.0f - 1e-5f);
    for (int i : cdf.index_range().drop_front(1)) {
      if (cdf[i] >= x) {
        float t = (x - cdf[i]) / (cdf[i] - cdf[i - 1]);
        inverted_cdf[u] = (float(i) + t) / float(cdf.size() - 1);
        break;
      }
    }
  }
}

/** \} */

}  // namespace blender::eevee
