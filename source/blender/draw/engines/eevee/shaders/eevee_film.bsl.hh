/* SPDX-FileCopyrightText: 2022-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Film accumulation utils functions.
 */

#include "draw_math_geom.bsl.hh"
#include "eevee_camera_lib.bsl.hh"
#include "eevee_colorspace_lib.bsl.hh"
#include "eevee_hwrt_film_grid.bsl.hh"
#include "eevee_cryptomatte.bsl.hh"
#include "eevee_reverse_z_lib.bsl.hh"
#include "eevee_sampling_lib.bsl.hh"
#include "eevee_uniform.bsl.hh"
#include "eevee_velocity.bsl.hh"
#include "gpu_shader_fullscreen.bsl.hh"
#include "gpu_shader_math_safe.bsl.hh"
#include "gpu_shader_math_vector.bsl.hh"
#include "gpu_shader_math_vector_compare.bsl.hh"
#include "gpu_shader_math_vector_safe.bsl.hh"
#include "gpu_shader_utildefines.bsl.hh"

namespace eevee::film {

/* Return scene linear Z depth from the camera or radial depth for panoramic cameras. */
float depth_convert_to_scene(const ViewMatrices view,
                             float depth,
                             float2 uv,
                             bool is_panoramic_camera)
{
  if (is_panoramic_camera) {
    return length(view.point_screen_to_view(float3(uv, depth)));
  }
  return -view.depth_screen_to_view(depth);
}

ePanoramicFace panoramic_face_index(float3 direction)
{
  float3 abs_direction = abs(direction);
  if (abs_direction.x >= abs_direction.y && abs_direction.x >= abs_direction.z) {
    return (direction.x >= 0.0f) ? PANORAMIC_FACE_POS_X : PANORAMIC_FACE_NEG_X;
  }
  if (abs_direction.y >= abs_direction.z) {
    return (direction.y >= 0.0f) ? PANORAMIC_FACE_POS_Y : PANORAMIC_FACE_NEG_Y;
  }
  return (direction.z >= 0.0f) ? PANORAMIC_FACE_POS_Z : PANORAMIC_FACE_NEG_Z;
}

float display_depth_amend(float depth)
{
  /* This effectively offsets the depth of the whole 2x2 region to the lowest value of the region
   * twice. One for X and one for Y direction. */
  /* TODO(fclem): This could be improved as it gives flickering result at depth discontinuity.
   * But this is the quickest stable result I could come with for now. */
  depth += gpu_fwidth(depth);
  /* Small offset to avoid depth test lessEqual failing because of all the conversions loss. */
  depth += 2.4e-7f * 4.0f;
  return saturate(depth);
}

/* Load a texture sample in a specific format. Combined pass needs to use this. */
float4 texelfetch_as_YCoCg_opacity(sampler2D tx, int2 texel)
{
  float4 color = texelFetch(tx, texel, 0);
  /* Convert transmittance to opacity. */
  color.a = saturate(1.0f - color.a);
  /* Transform to YCoCg for accumulation. */
  color.rgb = colorspace::YCoCg_from_scene_linear(color.rgb);
  return color;
}

/* Returns a Karis / Reinhard tone-space weight based on Luma to suppress HDR bright-edge
 * aliasing and firefly flickering during spatial filtering and temporal/static accumulation. */
float luma_weight(const Uniform &uni, float luma)
{
  /* Slide 20 of "High Quality Temporal Supersampling" by Brian Karis at SIGGRAPH 2014. */
  const float safe_luma = max(luma, 0.0f);
  const float exposure = max(uni.uniform_buf.film.exposure_scale, 1e-4f);
  return 1.0f / (1.0f + safe_luma * exposure);
}

/**
 * Round floats mantissa before they get written to a 16 bit float storage to avoid drifting.
 *
 * Apparently, most (if not all) hardware truncate the mantissa when writing the attribute to a 16
 * bit float texture. This biases our accumulation drastically (see #126947). Manually rounding the
 * mantissa right before storage (and thus truncation) fixes the issue.
 *
 * A fixed offset stays biased under repeated accumulation. Drawing a random offset below 1 ULP
 * seems to fix the drift (see #129533).
 */
float4 patch_float_for_16f_storage(float4 color, float dither)
{
  return uintBitsToFloat(floatBitsToUint(color) + uint4(dither * 0x2000));
}
float patch_float_for_16f_storage(float value, float dither)
{
  return uintBitsToFloat(floatBitsToUint(value) + uint(dither * 0x2000));
}

float4 safe_divide_even_color(float4 a, float4 b)
{
  a *= safe_rcp(b);
  /* Try to get gray even if b is zero. */
  if (b.x == 0.0f) {
    if (b.y == 0.0f) {
      a.x = a.z;
      a.y = a.z;
    }
    else if (b.z == 0.0f) {
      a.x = a.y;
      a.z = a.y;
    }
    else {
      a.x = 0.5f * (a.y + a.z);
    }
  }
  else if (b.y == 0.0f) {
    if (b.z == 0.0f) {
      a.y = a.x;
      a.z = a.x;
    }
    else {
      a.y = 0.5f * (a.x + a.z);
    }
  }
  else if (b.z == 0.0f) {
    a.z = 0.5f * (a.x + a.y);
  }
  return a;
}

struct FilmConstants {
  [[compilation_constant]] bool use_panoramic;
};

struct Film {
  [[resource_table]] FilmConstants constants;

  [[resource_table]] CameraVelocity camera;
  [[resource_table]] draw::View views;
  [[resource_table]] Uniform uniforms;
  [[resource_table]] Sampling sampling;
  [[resource_table]] Cryptomatte cryptomatte;

  /* Pixel padding of the *camera* grid, before rounding the internal render size. */
  [[push_constant]] int film_border;
  [[push_constant]] float film_handoff;
  [[specialization_constant(false)]] bool correct_grid;
  [[specialization_constant(1)]] uint enabled_categories;
  [[specialization_constant(9)]] int samples_len;
  [[specialization_constant(true)]] bool use_reprojection;
  [[specialization_constant(1)]] int scaling_factor;
  [[specialization_constant(0)]] int combined_id;
  [[specialization_constant(-1)]] int display_id;
  [[specialization_constant(-1)]] int normal_id;

  /* Sample inputs. Data freshly rendered. */
  [[sampler(0)]] sampler2DDepth depth_tx;
  [[sampler(1)]] sampler2D combined_tx;
  [[sampler(2)]] sampler2D vector_tx;
  [[sampler(3)]] sampler2DArray rp_color_tx;
  [[sampler(4)]] sampler2DArray rp_value_tx;
  [[sampler(6)]] sampler2D cryptomatte_tx;

  /* Color History for TAA needs to be sampler to leverage bilinear sampling. */
  [[sampler(5)]] sampler2D in_combined_tx;

  [[image(0, read, SFLOAT_32)]] const image2DArray in_weight_img;
  [[image(1, write, SFLOAT_32)]] image2DArray out_weight_img;

  /* Accumulation buffers. */
  [[image(2, read_write, SFLOAT_16_16_16_16)]] image2D out_combined_img;
  [[image(3, read_write, SFLOAT_32)]] image2D depth_img;
  [[image(4, read_write, SFLOAT_16_16_16_16)]] image2DArray color_accum_img;
  [[image(5, read_write, SFLOAT_16)]] image2DArray value_accum_img;
  [[image(6, read_write, SFLOAT_32)]] image2D denoising_depth_img;

  /* Same dither value for every pixel and every buffer, so render passes reconstruct correctly. */
  float quantization_dither()
  {
    return sampling.rng_1D_get(SAMPLING_FILM_U);
  }

  /* -------------------------------------------------------------------- */
  /** \name Filter
   * \{ */

  /* Returns a null vector outside the projection. */
  float3 panoramic_direction_get(float2 film_co)
  {
    const CameraData cam = uniforms.uniform_buf.camera;
    const float2 film_uv = film_co * uniforms.uniform_buf.film.extent_inv;
    return eevee::camera::view_from_uv(cam, film_uv);
  }

  float3 panoramic_direction_get(int2 texel_film)
  {
    return panoramic_direction_get(float2(texel_film) + 0.5f);
  }

  bool panoramic_texel_is_owned_by_view(float3 camera_direction, ePanoramicFace view_id)
  {
    if (is_zero(camera_direction)) {
      return false;
    }
    return panoramic_face_index(camera_direction) == view_id;
  }

  ePanoramicFace panoramic_view_id_get()
  {

    const ViewMatrices view = views.get(0);
    const float4x4 face_mat = view.viewmat * uniforms.uniform_buf.camera.viewinv;
    const float3 direction = normalize(transpose(to_float3x3(face_mat)) *
                                       float3(0.0f, 0.0f, -1.0f));
    return panoramic_face_index(direction);
  }

  /* Panoramic samples outside the projection or on another face have an invalid texel. */
  bool sample_is_black(FilmSample samp)
  {
    if (constants.use_panoramic) [[static_branch]] {
      return samp.texel.x < 0;
    }
    else {
      return false;
    }
  }

  /**
   * Project a jittered film sample to the current face, then back to the film for its weight.
   * Samples on another face are black with a zero weight. Samples outside the projection are
   * black with their filter weight.
   */
  FilmSample panoramic_sample_get(int sample_n, int2 texel_film)
  {
    const CameraData cam = uniforms.uniform_buf.camera;
    const float filter_radius = uniforms.uniform_buf.film.filter_radius;
    const ePanoramicFace view_id = panoramic_view_id_get();

    FilmSample film_sample = {.texel = int2(-1), .weight = 0.0f, .weight_sum_inv = 0.0f};

    /* Per pixel jitter. */
    const float seed = float(sample_n) * 2.0f;
    const float2 rand = random::interleaved_gradient_2d(
        float2(texel_film), float2(seed, seed + 1.0f), sampling.rng_2D_get(SAMPLING_PANORAMIC_U));
    const float2 jitter = sample_disk(rand) * filter_radius;

    const float3 camera_direction = panoramic_direction_get(float2(texel_film) + 0.5f + jitter);
    if (is_zero(camera_direction)) {
      /* Only accumulate once in the first rendered face. */
      if (int(view_id) == findLSB(cam.panoramic_view_mask)) {
        film_sample.weight = film_filter_weight(filter_radius, length_squared(jitter));
      }
      return film_sample;
    }
    if (!panoramic_texel_is_owned_by_view(camera_direction, view_id)) {
      return film_sample;
    }

    /* The face projection contains the render jitter. */
    const ViewMatrices view = views.get(0);
    const int2 render_extent = textureSize(depth_tx, 0).xy;

    const float3 face_direction = to_float3x3(view.viewmat) *
                                  (to_float3x3(cam.viewinv) * camera_direction);
    const float3 ndc = project_point(view.winmat, face_direction);
    const float2 render_co = (ndc.xy * 0.5f + 0.5f) * float2(render_extent);
    film_sample.texel = clamp(int2(floor(render_co)), int2(0), render_extent - 1);

    const float2 render_uv = (float2(film_sample.texel) + 0.5f) / float2(render_extent);
    const float3 sample_direction = to_float3x3(cam.viewmat) *
                                    (to_float3x3(view.viewinv) *
                                     eevee::camera::view_from_uv(view.wininv, render_uv));
    /* Relative to the sample position to avoid the seam of periodic projections. */
    const float2 film_offset = (eevee::camera::uv_from_view(cam, normalize(sample_direction)) -
                                eevee::camera::uv_from_view(cam, normalize(camera_direction))) *
                               float2(uniforms.uniform_buf.film.extent);

    const float distance_sqr = length_squared(jitter + film_offset);
    /* Ensure a minimum weight to avoid missing data when the render pixel is far away. */
    film_sample.weight = max(film_filter_weight(filter_radius, distance_sqr), 1e-8f);
    return film_sample;
  }

  bool fractional_grid()
  {
    const FilmData f = uniforms.uniform_buf.film;
    return correct_grid && scaling_factor == 1 &&
           any(notEqual(f.render_extent - 2 * f.overscan, f.extent));
  }

  float2 render_ratio()
  {
    const FilmData f = uniforms.uniform_buf.film;
    return scaling_factor > 1 ? float2(1.0f / float(scaling_factor)) :
                               float2(f.render_extent - 2 * f.overscan) / float2(f.extent);
  }

  FilmSample sample_get(int sample_n, int2 texel_film)
  {

    FilmSample film_sample = uniforms.uniform_buf.film.samples[sample_n];
    const CameraData cam = uniforms.uniform_buf.camera;

    if (fractional_grid()) {
      const FilmData film = uniforms.uniform_buf.film;
      float2 ratio = render_ratio();
      float2 pin = film_grid::sensor_to_pinhole(
          float2(texel_film) + 0.5f, cam, float2(film.extent));
      float2 pos = pin * ratio + float2(film.overscan) + film.subpixel_offset;
      /* Use a bounded, nonnegative kernel. At the raster edge drop unseen
       * neighbors, normalize what remains, and never read outside the image. */
      pos = clamp(pos, float2(0.0001f), float2(film.render_extent) - 0.001f);
      int2 src = int2(floor(pos)) + film_sample.texel;
      film_sample.texel = clamp(src, int2(0), film.render_extent - 1);
      float2 delta = (float2(src) + 0.5f - pos) / ratio;
      float radius = max(film.filter_radius, 0.8f);
      float w = film_filter_weight(radius, dot(delta, delta));
      film_sample.weight = all(equal(film_sample.texel, src)) ? max(w, 1.0e-8f) : 0.0f;
      if (film.filter_radius < 0.01f) {
        film_sample.weight = sample_n == 0 ? 1.0f : 0.0f;
      }
      return film_sample;
    }

    if (cam.brown_conrady_k.w > 0.5f) {
      /* Real-time Brown-Conrady 5-parameter (k1, k2, k3, p1, p2) + Anamorphic Squeeze film projection. */
      float2 film_uv = (float2(texel_film) + 0.5f) * uniforms.uniform_buf.film.extent_inv;
      float2 p = (film_uv - 0.5f) * (2.0f * cam.brown_conrady_p.w);
      float aspect = float(uniforms.uniform_buf.film.extent.x) *
                     uniforms.uniform_buf.film.extent_inv.y;
      float squeeze = max(cam.brown_conrady_p.z, 0.25f);
      float x = p.x * aspect / squeeze;
      float y = p.y;
      float r2 = x * x + y * y;
      float r4 = r2 * r2;
      float r6 = r4 * r2;

      float radial = 1.0f + cam.brown_conrady_k.x * r2 + cam.brown_conrady_k.y * r4 +
                     cam.brown_conrady_k.z * r6;
      float xd = x * radial + 2.0f * cam.brown_conrady_p.x * x * y +
                 cam.brown_conrady_p.y * (r2 + 2.0f * x * x);
      float yd = y * radial + cam.brown_conrady_p.x * (r2 + 2.0f * y * y) +
                 2.0f * cam.brown_conrady_p.y * x * y;
      float2 distorted_uv = float2((xd * squeeze / aspect) * 0.5f + 0.5f, yd * 0.5f + 0.5f);

      float2 render_coord = (distorted_uv * float2(uniforms.uniform_buf.film.extent)) /
                                float(scaling_factor) +
                            float2(uniforms.uniform_buf.film.overscan);
      int2 base_texel = int2(floor(render_coord));
      float2 subpixel_frac = (render_coord - float2(base_texel)) * float(scaling_factor);

      float2 jittered_sample_coord = (0.5f - uniforms.uniform_buf.film.subpixel_offset +
                                      float2(film_sample.texel)) *
                                     float(scaling_factor);
      float sample_dist_sqr = length_squared(jittered_sample_coord - subpixel_frac);
      film_sample.weight = max(
          film_filter_weight(uniforms.uniform_buf.film.filter_radius, sample_dist_sqr), 1e-8f);
      film_sample.texel = clamp(
          base_texel + film_sample.texel, int2(0, 0), uniforms.uniform_buf.film.render_extent - 1);
      return film_sample;
    }

    if (scaling_factor > 1) {
      /* We are working in the render pixel region on the film. We use film pixel units. */

      float2 film_coord = 0.5f + float2(texel_film % scaling_factor);
      /* Sample position inside the render pixel region. */
      float2 jittered_sample_coord = (0.5f - uniforms.uniform_buf.film.subpixel_offset) *
                                     float(scaling_factor);
      /* Offset the film samples to always sample the 4 nearest neighbors in the render target.
       * `film_sample.texel` is set to visit all 4 neighbors in [0..1] region. */
      int2 quad_offset = -int2(lessThan(film_coord, jittered_sample_coord));
      /* Select correct sample depending on which quadrant the film pixel lies. */
      film_sample.texel += quad_offset;
      jittered_sample_coord += float2(film_sample.texel * scaling_factor);

      float sample_dist_sqr = length_squared(jittered_sample_coord - film_coord);
      film_sample.weight = film_filter_weight(uniforms.uniform_buf.film.filter_radius,
                                              sample_dist_sqr);
      /* Ensure a minimum weight for each sample to avoid missing data at 4x or 8x up-scaling. */
      film_sample.weight = max(film_sample.weight, 1e-8f);
    }

    film_sample.texel += (texel_film / scaling_factor) + uniforms.uniform_buf.film.overscan;

    /* Use extend on borders. */
    film_sample.texel = clamp(
        film_sample.texel, int2(0, 0), uniforms.uniform_buf.film.render_extent - 1);

    return film_sample;
  }

  FilmSample sample_get(int sample_n,
                        int2 texel_film,
                        const FilmSample (&panoramic_samples)[FILM_PANORAMIC_SAMPLE_LEN])
  {
    if (constants.use_panoramic) [[static_branch]] {
      return panoramic_samples[sample_n];
    }
    else {
      return sample_get(sample_n, texel_film);
    }
  }

  /* Geometry is evaluated at the closest real raster sample, independently of
   * the spatial integration table (quadrant selection or stochastic large kernels). */
  FilmSample geometry_center(int2 pixel, FilmSample fallback)
  {
    if (!correct_grid) {
      return fallback;
    }
    const FilmData data = uniforms.uniform_buf.film;
    float2 target = film_grid::sensor_to_pinhole(
        float2(pixel) + 0.5f, uniforms.uniform_buf.camera, float2(data.extent));
    float2 center = target * render_ratio() + float2(data.overscan) + data.subpixel_offset;
    FilmSample result = fallback;
    result.texel = clamp(int2(floor(center)), int2(0), data.render_extent - 1);
    float2 d = (float2(result.texel) + 0.5f - center) / render_ratio();
    result.weight = 1.0f / (1.0f + dot(d, d));
    return result;
  }

  /* Returns the combined weights of all samples affecting this film pixel. */
  float weight_accumulation(int2 texel_film)
  {
    /* TODO(fclem): Reference implementation, also needed for panoramic cameras. */
    if (scaling_factor > 1 || fractional_grid() || uniforms.uniform_buf.camera.brown_conrady_k.w > 0.5f) {
      float weight = 0.0f;
      for (int i = 0; i < samples_len; i++) {
        weight += sample_get(i, texel_film).weight;
      }
      return weight;
    }
    return uniforms.uniform_buf.film.samples_weight_total;
  }

  void sample_accum(FilmSample samp, int pass_id, int layer, sampler2DArray tex, float4 &accum)
  {
    if (pass_id < 0 || layer < 0) {
      return;
    }
    float4 value = sample_is_black(samp) ? float4(0.0f) :
                                           texelFetch(tex, int3(samp.texel, layer), 0);
    accum += value * samp.weight;
  }

  void sample_accum(FilmSample samp, int pass_id, int layer, sampler2DArray tex, float &accum)
  {
    if (pass_id < 0 || layer < 0) {
      return;
    }
    float value = sample_is_black(samp) ? 0.0f : texelFetch(tex, int3(samp.texel, layer), 0).x;
    accum += value * samp.weight;
  }

  void sample_accum_mist(FilmSample samp, float &accum)
  {

    if (uniforms.uniform_buf.film.mist_id == -1 || sample_is_black(samp)) {
      return;
    }
    const ViewMatrices view = views.get(0);
    float depth = reverse_z::read(texelFetch(depth_tx, samp.texel, 0).x);
    float2 uv = (float2(samp.texel) + 0.5f) / float2(textureSize(depth_tx, 0).xy);
    float3 vP = view.point_screen_to_view(float3(uv, depth));
    bool is_persp = view.winmat[3][3] == 0.0f;
    float mist = (is_persp) ? length(vP) : abs(vP.z);
    /* Remap to 0..1 range. */
    mist = saturate(mist * uniforms.uniform_buf.film.mist_scale +
                    uniforms.uniform_buf.film.mist_bias);
    /* Falloff. */
    mist = pow(mist, uniforms.uniform_buf.film.mist_exponent);
    accum += mist * samp.weight;
  }

  void sample_accum_combined(FilmSample samp, float4 &accum, float &weight_accum)
  {
    if (combined_id == -1) {
      return;
    }
    /* Black samples are opaque. */
    float4 color = sample_is_black(samp) ? float4(0.0f, 0.0f, 0.0f, 1.0f) :
                                           texelfetch_as_YCoCg_opacity(combined_tx, samp.texel);

    /* Weight by luma to remove fireflies. */
    float weight = luma_weight(uniforms, color.x) * samp.weight;

    accum += color * weight;
    weight_accum += weight;
  }

  void sample_cryptomatte_accum(FilmSample samp,
                                int layer,
                                sampler2D tex,
                                float2 (&crypto_samples)[4])
  {
    if (sample_is_black(samp)) {
      return;
    }
    float hash = texelFetch(tex, samp.texel, 0)[layer];
    /* Find existing entry. */
    for (int i = 0; i < 4; i++) {
      if (crypto_samples[i].x == hash) {
        crypto_samples[i].y += samp.weight;
        return;
      }
    }
    /* Overwrite entry with less weight. */
    for (int i = 0; i < 4; i++) {
      if (crypto_samples[i].y < samp.weight) {
        crypto_samples[i] = float2(hash, samp.weight);
        return;
      }
    }
  }

  /* Every retained ID participates in the denominator, even when this
   * projection does not hit it. Changing only matching slots leaves stale
   * coverage at silhouettes. Keep all available levels until the final sort. */
  void rt_id_coverage(FilmSample dst,
                      const FilmSample (&panoramic_samples)[FILM_PANORAMIC_SAMPLE_LEN],
                      int pass_id,
                      int layer)
  {
    if (pass_id < 0) {
      return;
    }
    int n = min(uniforms.uniform_buf.film.cryptomatte_samples_len, 16);
    float2 slots[16];
    float keep = dst.weight * dst.weight_sum_inv;
    for (int i = 0; i < n; i += 2) {
      float4 ids = float4(0.0f);
      if (keep > 0.0f) {
        ids = imageLoad(cryptomatte.cryptomatte_img, int3(dst.texel, pass_id + i / 2));
      }
      slots[i] = float2(ids.x, ids.y * keep);
      slots[i + 1] = float2(ids.z, ids.w * keep);
    }
    for (int k = 0; k < samples_len; ++k) {
      FilmSample t = sample_get(k, dst.texel, panoramic_samples);
      if (t.weight <= 0.0f || sample_is_black(t)) {
        continue;
      }
      float hash = texelFetch(cryptomatte_tx, t.texel, 0)[layer];
      float weight = t.weight * dst.weight_sum_inv;
      int candidate = 0;
      for (int i = 0; i < n; i++) {
        if (slots[i].x == hash && slots[i].y > 0.0f) {
          candidate = i;
          break;
        }
        if (slots[i].y < slots[candidate].y) {
          candidate = i;
        }
      }
      if (slots[candidate].x == hash) {
        slots[candidate].y += weight;
      }
      else if (slots[candidate].y < weight) {
        slots[candidate] = float2(hash, weight);
      }
    }
    float total = 0.0f;
    for (int i = 0; i < n; i++) {
      total += slots[i].y;
    }
    /* Never redistribute unrepresented or invalid coverage to opaque IDs. */
    float scale = 1.0f / max(total, 1.0f);
    for (int i = 0; i < n; i += 2) {
      float4 ids = float4(slots[i].x, slots[i].y * scale, 0.0f, 0.0f);
      if (i + 1 < n) {
        ids.zw = float2(slots[i + 1].x, slots[i + 1].y * scale);
      }
      imageStoreFast(cryptomatte.cryptomatte_img, int3(dst.texel, pass_id + i / 2), ids);
    }
  }

  void cryptomatte_layer_accum_and_store(
      FilmSample dst,
      int2 texel_film,
      const FilmSample (&panoramic_samples)[FILM_PANORAMIC_SAMPLE_LEN],
      int pass_id,
      int layer_component,
      float4 &out_color)
  {
    if (pass_id == -1) {
      return;
    }

    /* x = hash, y = accumulated weight. Only keep track of 4 highest weighted samples. */
    float2 crypto_samples[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
    for (int i = 0; i < samples_len; i++) {
      FilmSample src = sample_get(i, texel_film, panoramic_samples);
      sample_cryptomatte_accum(src, layer_component, cryptomatte_tx, crypto_samples);
    }
    float4 display_color = float4(0.0f);
    for (int i = 0; i < 4; i++) {
      cryptomatte.store_film_sample(dst,
                                    pass_id,
                                    uniforms.uniform_buf.film.cryptomatte_samples_len,
                                    crypto_samples[i],
                                    display_color);
    }

    if (uniforms.uniform_buf.film.display_storage_type == PASS_STORAGE_CRYPTOMATTE) {
      out_color = display_color;
    }
  }

  /** \} */

  /* -------------------------------------------------------------------- */
  /** \name Load/Store Data
   * \{ */

  /* Returns the distance used to store nearest interpolation data. */
  float distance_load(int2 texel)
  {
    /* Repeat texture coordinates as the weight can be optimized to a small portion of the film. */
    texel = texel % imageSize(in_weight_img).xy;

    if (!uniforms.uniform_buf.film.use_history || use_reprojection) {
      return 0.0f;
    }
    return imageLoadFast(in_weight_img, int3(texel, FILM_WEIGHT_LAYER_DISTANCE)).x;
  }

  float weight_load(int2 texel)
  {
    /* Repeat texture coordinates as the weight can be optimized to a small portion of the film. */
    texel = texel % imageSize(in_weight_img).xy;

    if (!uniforms.uniform_buf.film.use_history || use_reprojection) {
      return 0.0f;
    }
    return imageLoadFast(in_weight_img, int3(texel, FILM_WEIGHT_LAYER_ACCUMULATION)).x;
  }

  float4 display_color_load(int2 texel_film)
  {

    if (display_id == -1) {
      return texelFetch(in_combined_tx, texel_film, 0);
    }
    if (uniforms.uniform_buf.film.display_storage_type == PASS_STORAGE_VALUE) {
      return float4(imageLoadFast(value_accum_img, int3(texel_film, display_id)).rrr, 1.0f);
    }
    if (uniforms.uniform_buf.film.display_storage_type == PASS_STORAGE_COLOR) {
      return imageLoadFast(color_accum_img, int3(texel_film, display_id));
    }
    return eevee::cryptomatte::false_color(
        imageLoadFast(cryptomatte.cryptomatte_img, int3(texel_film, display_id)).r);
  }

  void copy_history(int2 texel_film, float4 &out_color, float &out_depth)
  {
    float weight = weight_load(texel_film);
    float distance = distance_load(texel_film);
    imageStoreFast(
        out_weight_img, int3(texel_film, FILM_WEIGHT_LAYER_ACCUMULATION), float4(weight));
    imageStoreFast(out_weight_img, int3(texel_film, FILM_WEIGHT_LAYER_DISTANCE), float4(distance));

    if (combined_id != -1) {
      float4 color = texelFetch(in_combined_tx, texel_film, 0);
      imageStoreFast(out_combined_img, texel_film, color);
    }

    out_color = display_color_load(texel_film);
    out_depth = imageLoadFast(depth_img, texel_film).r;
  }

  /* Returns motion in pixel space to retrieve the pixel history. */
  float2 pixel_history_motion_vector(int2 texel_sample)
  {

    /**
     * Dilate velocity by using the nearest pixel in a cross pattern.
     * "High Quality Temporal Supersampling" by Brian Karis at SIGGRAPH 2014 (Slide 27)
     */
    const int2 corners[4] = {int2(-2, -2), int2(2, -2), int2(-2, 2), int2(2, 2)};
    float min_depth = reverse_z::read(texelFetch(depth_tx, texel_sample, 0).x);
    int2 nearest_texel = texel_sample;
    for (int i = 0; i < 4; i++) {
      int2 texel = clamp(texel_sample + corners[i], int2(0), textureSize(depth_tx, 0).xy - 1);
      float depth = reverse_z::read(texelFetch(depth_tx, texel, 0).x);
      if (min_depth > depth) {
        min_depth = depth;
        nearest_texel = texel;
      }
    }

    /* Only ever called through use_reprojection, which implies a non-panoramic camera. */
    float4 vector = camera.resolve_local(views, vector_tx, nearest_texel, min_depth);

    /* CameraData includes the cropped Film's overscan, not necessarily the
     * rounded overscan of the smaller render buffer. Velocity already excludes jitter. */
    vector.xy *= float2(uniforms.uniform_buf.film.extent + (correct_grid ? 2 * film_border : 0));

    return vector.xy;
  }

  /* \a t is inter-pixel position. 0 means perfectly on a pixel center.
   * Returns weights in both dimensions.
   * Multiply each dimension weights to get final pixel weights. */
  void get_catmull_rom_weights(float2 t, float2 (&weights)[4])
  {
    float2 t2 = t * t;
    float2 t3 = t2 * t;
    float fc = 0.5f; /* Catmull-Rom. */

    float2 fct = t * fc;
    float2 fct2 = t2 * fc;
    float2 fct3 = t3 * fc;
    weights[0] = (fct2 * 2.0f - fct3) - fct;
    weights[1] = (t3 * 2.0f - fct3) + (-t2 * 3.0f + fct2) + 1.0f;
    weights[2] = (-t3 * 2.0f + fct3) + (t2 * 3.0f - (2.0f * fct2)) + fct;
    weights[3] = fct3 - fct2;
  }

  /* Load color using a special filter to avoid losing detail.
   * \a texel is sample position with subpixel accuracy. */
  float4 sample_catmull_rom(sampler2D color_tx, float2 input_texel)
  {

    float2 center_texel;
    float2 inter_texel = modf(input_texel, center_texel);
    float2 weights[4];
    get_catmull_rom_weights(inter_texel, weights);

#if 0 /* Reference. 16 Taps. */
    float4 color = float4(0.0f);
    for (int y = 0; y < 4; y++) {
      for (int x = 0; x < 4; x++) {
        int2 texel = int2(center_texel) + int2(x, y) - 1;
        texel = clamp(texel, int2(0), textureSize(color_tx, 0).xy - 1);
        color += texelFetch(color_tx, texel, 0) * weights[x].x * weights[y].y;
      }
    }
    return color;

#elif 1 /* Optimize version. 5 Bilinear Taps. */
    /**
     * Use optimized version by leveraging bilinear filtering from hardware sampler and by removing
     * corner taps.
     * From "Filmic SMAA" by Jorge Jimenez at SIGGRAPH 2016
     * http://advances.realtimerendering.com/s2016/Filmic%20SMAA%20v7.pptx
     */
    center_texel += 0.5f;

    /* Slide 92. */
    float2 weight_12 = weights[1] + weights[2];
    float2 uv_12 = (center_texel + weights[2] / weight_12) * uniforms.uniform_buf.film.extent_inv;
    float2 uv_0 = (center_texel - 1.0f) * uniforms.uniform_buf.film.extent_inv;
    float2 uv_3 = (center_texel + 2.0f) * uniforms.uniform_buf.film.extent_inv;

    float4 color;
    float4 weight_cross = weight_12.xyyx * float4(weights[0].yx, weights[3].xy);
    float weight_center = weight_12.x * weight_12.y;

    color = textureLod(color_tx, uv_12, 0.0f) * weight_center;
    color += textureLod(color_tx, float2(uv_12.x, uv_0.y), 0.0f) * weight_cross.x;
    color += textureLod(color_tx, float2(uv_0.x, uv_12.y), 0.0f) * weight_cross.y;
    color += textureLod(color_tx, float2(uv_3.x, uv_12.y), 0.0f) * weight_cross.z;
    color += textureLod(color_tx, float2(uv_12.x, uv_3.y), 0.0f) * weight_cross.w;
    /* Re-normalize for the removed corners. */
    return color / (weight_center + reduce_add(weight_cross));

#else /* Nearest interpolation for debugging. 1 Tap. */
    int2 texel = int2(center_texel) + int2(greaterThan(inter_texel, float2(0.5f)));
    texel = clamp(texel, int2(0), textureSize(color_tx, 0).xy - 1);
    return texelFetch(color_tx, texel, 0);
#endif
  }

  int2 neighborhood_coordinate(int2 p)
  {
    return correct_grid ? clamp(p, int2(0), textureSize(combined_tx, 0).xy - 1) : p;
  }

  /* Return history clipping bounding box in YCoCg color space. */
  void combined_neighbor_boundbox(int2 texel, float4 &min_c, float4 &max_c)
  {
    /* Plus (+) shape offsets. */
    const int2 plus_offsets[5] = {int2(0, 0), /* Center */
                                  int2(-1, 0),
                                  int2(0, -1),
                                  int2(1, 0),
                                  int2(0, 1)};
#if 0
    /**
     * Compute Variance of neighborhood as described in:
     * "An Excursion in Temporal Supersampling" by Marco Salvi at GDC 2016.
     * and:
     * "A Survey of Temporal Anti-aliasing Techniques" by Yang et al.
     */

    /* First 2 moments. */
    float4 mu1 = float4(0), mu2 = float4(0);
    for (int i = 0; i < 5; i++) {
      float4 color = texelfetch_as_YCoCg_opacity(
          combined_tx, neighborhood_coordinate(texel + plus_offsets[i]));
      mu1 += color;
      mu2 += square(color);
    }
    mu1 *= (1.0f / 5.0f);
    mu2 *= (1.0f / 5.0f);

    /* Extent scaling. Range [0.75..1.25].
     * Balance between more flickering (0.75) or more ghosting (1.25). */
    constexpr float gamma = 1.25f;
    /* Standard deviation. */
    float4 sigma = sqrt(abs(mu2 - square(mu1)));
    /* eq. 6 in "A Survey of Temporal Anti-aliasing Techniques". */
    min_c = mu1 - gamma * sigma;
    max_c = mu1 + gamma * sigma;
#else
    /**
     * Simple bounding box calculation in YCoCg as described in:
     * "High Quality Temporal Supersampling" by Brian Karis at SIGGRAPH 2014
     */
    min_c = float4(1e16f);
    max_c = float4(-1e16f);
    for (int i = 0; i < 5; i++) {
      float4 color = texelfetch_as_YCoCg_opacity(
          combined_tx, neighborhood_coordinate(texel + plus_offsets[i]));
      min_c = min(min_c, color);
      max_c = max(max_c, color);
    }
    /* (Slide 32) Simple clamp to min/max of 8 neighbors results in 3x3 box artifacts.
     * Round bbox shape by averaging 2 different min/max from 2 different neighborhood. */
    float4 min_c_3x3 = min_c;
    float4 max_c_3x3 = max_c;
    const int2 corners[4] = {int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)};
    for (int i = 0; i < 4; i++) {
      float4 color = texelfetch_as_YCoCg_opacity(
          combined_tx, neighborhood_coordinate(texel + corners[i]));
      min_c_3x3 = min(min_c_3x3, color);
      max_c_3x3 = max(max_c_3x3, color);
    }
    min_c = (min_c + min_c_3x3) * 0.5f;
    max_c = (max_c + max_c_3x3) * 0.5f;
#endif
  }

  /* 1D equivalent of line_aabb_clipping_dist(). */
  float aabb_clipping_dist_alpha(float origin, float direction, float aabb_min, float aabb_max)
  {
    if (abs(direction) < 1e-5f) {
      return 0.0f;
    }
    float nearest_plane = (direction > 0.0f) ? aabb_min : aabb_max;
    return (nearest_plane - origin) / direction;
  }

  /* Modulate the history color to avoid ghosting artifact. */
  float4 amend_combined_history(float4 min_color,
                                float4 max_color,
                                float4 color_history,
                                float4 src_color)
  {
    /* Clip instead of clamping to avoid color accumulating in the AABB corners. */
    float4 clip_dir = src_color - color_history;

    float t = line_aabb_clipping_dist(
        color_history.rgb, clip_dir.rgb, min_color.rgb, max_color.rgb);
    color_history.rgb += clip_dir.rgb * saturate(t);

    /* Clip alpha on its own to avoid interference with other channels. */
    float t_a = aabb_clipping_dist_alpha(color_history.a, clip_dir.a, min_color.a, max_color.a);
    color_history.a += clip_dir.a * saturate(t_a);

    return color_history;
  }

  float history_blend_factor(
      float velocity, float2 texel, float luma_min, float luma_max, float luma_history)
  {
    /* 5% of incoming color by default. */
    float blend = 0.05f;
    /* Blend less history if the pixel has substantial velocity. */
    blend = mix(blend, 0.20f, saturate(velocity * 0.02f));
    /**
     * "High Quality Temporal Supersampling" by Brian Karis at SIGGRAPH 2014 (Slide 43)
     * Bias towards history if incoming pixel is near clamping. Reduces flicker.
     */
    float distance_to_luma_clip = reduce_min(
        float2(luma_history - luma_min, luma_max - luma_history));
    /* Divide by bbox size to get a factor. 2 factor to compensate the line above. */
    distance_to_luma_clip *= 2.0f * safe_rcp(luma_max - luma_min);
    /* Linearly blend when history gets below to 25% of the bbox size. */
    blend *= saturate(distance_to_luma_clip * 4.0f + 0.1f);
    /* Discard out of view history. */
    if (any(lessThan(texel, float2(0))) ||
        any(greaterThanEqual(texel, float2(uniforms.uniform_buf.film.extent))))
    {
      blend = 1.0f;
    }
    /* Discard history if invalid. */
    if (uniforms.uniform_buf.film.use_history == false) {
      blend = 1.0f;
    }
    return blend;
  }

  float4 clamp_negative_values(float4 color)
  {
    /* Clamp negative values caused by float imprecision to 0.0f. This also covers the case of
     * -0.0f, as (-0.0f > 0.0f) evaluates to false and therefore the whole ternary operator to
     * 0.0f. This is important for certain compositor operations that work differently depending on
     * the sign of the input. In theory, color = max(0.0f, color) could also be used for that,
     * however, the output of max(0.0f, -0.0f) depends on both the exact wording of the
     * specification of the max() function and the order of function parameters, which is why it is
     * not used. */
    for (int i = 0; i < 4; i++) [[unroll]] {
      color[i] = (color[i] > 0.0f) ? color[i] : 0.0f;
    }
    return color;
  }

  /* Returns resolved final color. */
  void store_combined(
      FilmSample dst, int2 src_texel, float4 color, float color_weight, float4 &display)
  {
    if (combined_id == -1) {
      return;
    }

    float4 color_src, color_dst;
    float weight_src, weight_dst;

    /* Undo the weighting to get final spatially-filtered color. */
    color_src = color * safe_rcp(color_weight);

    if (use_reprojection) {
      /* Interactive accumulation. Do reprojection and Temporal Anti-Aliasing. */

      /* Reproject by finding where this pixel was in the previous frame. */
      float2 motion = pixel_history_motion_vector(src_texel);
      float2 history_texel = float2(dst.texel) + motion;

      float velocity = length(motion);

      /* Load weight if it is not uniform across the whole buffer (i.e: upsampling, panoramic). */
      // dst.weight = weight_load(texel_combined);

      if (correct_grid && (!uniforms.uniform_buf.film.use_history ||
                           uniforms.uniform_buf.camera.brown_conrady_k.w > 0.5f ||
                           !all(greaterThanEqual(history_texel, float2(0.0f))) ||
                           !all(lessThan(history_texel, float2(uniforms.uniform_buf.film.extent)))))
      {
        /* Do not evaluate an invalid Catmull-Rom position even with a zero weight. */
        color_dst = color_src;
        history_texel = float2(-1.0f);
        velocity = 0.0f;
      }
      else {
        color_dst = sample_catmull_rom(in_combined_tx, history_texel);
        color_dst.rgb = colorspace::YCoCg_from_scene_linear(color_dst.rgb);
      }

      /* Get local color bounding box of source neighborhood. */
      float4 min_color, max_color;
      combined_neighbor_boundbox(src_texel, min_color, max_color);

      float blend = history_blend_factor(
          velocity, history_texel, min_color.x, max_color.x, color_dst.x);

      if ((uniforms.uniform_buf.scene.hwrt_surface_ids & 2u) != 0u && blend < 1.0f) {
        /* The RT estimators are noisy at one ray per sample. A narrow,
         * correlated 3x3 footprint is not a reliable bound on flat surfaces.
         * Keep the original box on silhouettes and large innovations. */
        float level = max(0.001f, abs(color_src.x) + abs(color_dst.x));
        float span = max(0.0f, max_color.x - min_color.x);
        float over = max(min_color.x - color_dst.x, color_dst.x - max_color.x);
        float flat_weight = 1.0f - smoothstep(0.08f, 0.35f, span / level);
        float reactive = smoothstep(0.10f, 0.32f, over / level);
        float motion_weight = smoothstep(0.5f, 10.0f, velocity);
        float margin = level * flat_weight * (1.0f - reactive) *
                       mix(0.08f, 0.055f, motion_weight);
        float3 slack = margin * float3(1.0f, 0.55f, 0.55f);
        min_color.rgb -= slack;
        max_color.rgb += slack;
        /* Keep the existing edge response when local contrast is high. */
        blend = max(blend, flat_weight * mix(0.025f, 0.05f, motion_weight));
        blend = max(blend, reactive * flat_weight * mix(0.10f, 0.35f, motion_weight));
      }
      color_dst = amend_combined_history(min_color, max_color, color_dst, color_src);

      /* Luma weighted blend to avoid flickering. */
      weight_dst = luma_weight(uniforms, color_dst.x) * (1.0f - blend);
      weight_src = luma_weight(uniforms, color_src.x) * (blend);
    }
    else {
      /* Everything is static. Use render accumulation. */
      color_dst = texelFetch(in_combined_tx, dst.texel, 0);
      color_dst.rgb = colorspace::YCoCg_from_scene_linear(color_dst.rgb);

      /* Luma weighted blend to avoid flickering. */
      weight_dst = luma_weight(uniforms, color_dst.x) * dst.weight;
      weight_src = color_weight;
    }
    /* Weighted blend. */
    color = color_dst * weight_dst + color_src * weight_src;
    color *= safe_rcp(weight_src + weight_dst);

    color.rgb = colorspace::scene_linear_from_YCoCg(color.rgb);

    /* Fix alpha not accumulating to 1 because of float imprecision. */
    if (color.a > 0.995f) {
      color.a = 1.0f;
    }

    /* Filter NaNs. */
    if (any(isnan(color))) {
      color = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    color = clamp_negative_values(color);

    if (display_id == -1) {
      display = color;
    }
    color = patch_float_for_16f_storage(color, quantization_dither());
    imageStoreFast(out_combined_img, dst.texel, color);
  }

  void store_color_ex(
      FilmSample dst, int pass_id, float4 color, float4 &display, bool do_clamp_negative_values)
  {
    /* Filter NaNs. */
    if (any(isnan(color))) {
      color = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if (do_clamp_negative_values) {
      color = clamp_negative_values(color);
    }

    /* Fix alpha not accumulating to 1 because of float imprecision. But here we cannot assume that
     * the alpha contains actual transparency and not user data. Only bias if very close to 1. */
    if (color.a > 0.9999f && color.a < 1.0f) {
      color.a = 1.0f;
    }

    if (display_id == pass_id) {
      display = color;
    }
    color = patch_float_for_16f_storage(color, quantization_dither());
    imageStoreFast(color_accum_img, int3(dst.texel, pass_id), color);
  }

  void store_color(FilmSample dst,
                   int pass_id,
                   float4 color,
                   float4 &display,
                   bool do_clamp_negative_values = true)
  {
    if (pass_id == -1) {
      return;
    }

    float4 data_film = imageLoadFast(color_accum_img, int3(dst.texel, pass_id));

    color = (data_film * dst.weight + color) * dst.weight_sum_inv;

    store_color_ex(dst, pass_id, color, display, do_clamp_negative_values);
  }

  void store_color_and_light(FilmSample dst,
                             int color_pass_id,
                             int light_pass_id,
                             float4 color,
                             float4 light,
                             float4 &display)
  {
    if (color_pass_id == -1) {
      return;
    }

    float4 color_film = imageLoadFast(color_accum_img, int3(dst.texel, color_pass_id));
    color = (color_film * dst.weight + color) * dst.weight_sum_inv;
    store_color_ex(dst, color_pass_id, color, display, true);

    if (light_pass_id == -1) {
      return;
    }

    float4 light_film = imageLoadFast(color_accum_img, int3(dst.texel, light_pass_id));
    /* Undivide. */
    light_film *= color_film;
    light = (light_film * dst.weight + light) * dst.weight_sum_inv;
    light = safe_divide_even_color(light, color);
    store_color_ex(dst, light_pass_id, light, display, true);
  }

  void store_value(FilmSample dst, int pass_id, float value, float4 &display)
  {
    if (pass_id == -1) {
      return;
    }

    float data_film = imageLoadFast(value_accum_img, int3(dst.texel, pass_id)).x;

    value = (data_film * dst.weight + value) * dst.weight_sum_inv;

    /* Filter NaNs. */
    if (isnan(value)) {
      value = 0.0f;
    }

    if (display_id == pass_id) {
      display = float4(value, value, value, 1.0f);
    }
    value = patch_float_for_16f_storage(value, quantization_dither());
    imageStoreFast(value_accum_img, int3(dst.texel, pass_id), float4(value));
  }

  /* Nearest sample variant. Always stores the data. */
  void store_data(int2 texel_film, int pass_id, float4 data_sample, float4 &display)
  {
    if (pass_id == -1) {
      return;
    }

    if (display_id == pass_id) {
      display = data_sample;
    }
    imageStoreFast(color_accum_img, int3(texel_film, pass_id), data_sample);
  }

  void store_depth(int2 texel_film, int2 texel_sample, float value, float &out_depth)
  {

    if (uniforms.uniform_buf.film.depth_id == -1) {
      return;
    }

    float2 uv = (float2(texel_sample) + 0.5f) / float2(textureSize(depth_tx, 0).xy);
    float depth_value = depth_convert_to_scene(views.get(0), value, uv, constants.use_panoramic);
    out_depth = depth_value;

    if (value == 1.0f) {
      /* Match clear value in render_layer_allocate_pass. */
      depth_value = 1e10f;
    }

    imageStoreFast(depth_img, texel_film, float4(depth_value));
  }

  void store_denoising_depth(FilmSample dst, float value, float4 &display)
  {
    if (uniforms.uniform_buf.film.denoising_depth_id == -1) {
      return;
    }

    float data_film = imageLoadFast(denoising_depth_img, dst.texel).x;

    value = (data_film * dst.weight + value) * dst.weight_sum_inv;

    if (uniforms.uniform_buf.film.display_storage_type == PASS_STORAGE_DENOISING_DEPTH &&
        display_id == uniforms.uniform_buf.film.denoising_depth_id)
    {
      display = float4(value, value, value, 1.0f);
    }
    imageStoreFast(denoising_depth_img, dst.texel, float4(value));
  }

  void store_distance(int2 texel, float value)
  {
    if (all(lessThan(texel, imageSize(out_weight_img).xy))) {
      imageStoreFast(out_weight_img, int3(texel, FILM_WEIGHT_LAYER_DISTANCE), float4(value));
    }
  }

  void store_weight(int2 texel, float value)
  {
    if (all(lessThan(texel, imageSize(out_weight_img).xy))) {
      imageStoreFast(out_weight_img, int3(texel, FILM_WEIGHT_LAYER_ACCUMULATION), float4(value));
    }
  }

  /** \} */

  /** NOTE: out_depth is scene linear depth from the camera origin. */
  /* Both engines expose the same typed outputs to RenderEngine. This
   * helper only consumes the surface sample and the output pass table. */
  void write_blender_passes(const FilmSample dst,
                            float weight_accum,
                            const FilmSample (&panoramic_samples)[FILM_PANORAMIC_SAMPLE_LEN],
                            float4 &out_color,
                            float &out_depth)
  {
    const UniformData &uni = uniforms.uniform_buf;
    int2 texel_film = dst.texel;
    if (flag_test(enabled_categories, PASS_CATEGORY_DATA)) {
      float film_distance = distance_load(texel_film);

      FilmSample film_sample = geometry_center(
          texel_film, sample_get(0, texel_film, panoramic_samples));

      /* Using film weight as distance to the pixel. So the check is inverted. */
      if (film_sample.weight > film_distance) {
        if (sample_is_black(film_sample)) {
          /* No data outside the projection. */
          if (uni.film.depth_id != -1) {
            imageStoreFast(depth_img, texel_film, float4(1e10f));
          }
          out_depth = 1e10f;
          store_data(texel_film, normal_id, float4(0.0f), out_color);
          store_data(texel_film, uni.film.position_id, float4(0.0f), out_color);
          store_data(texel_film, uni.film.vector_id, float4(0.0f), out_color);
        }
        else {
          float depth = reverse_z::read(texelFetch(depth_tx, film_sample.texel, 0).x);
          float4 vector;
          if (constants.use_panoramic) [[static_branch]] {
            vector = camera.resolve_panoramic(views, vector_tx, film_sample.texel, depth);
          }
          else {
            vector = camera.resolve_local(views, vector_tx, film_sample.texel, depth);
          }
          /* Transform to pixel space, matching Cycles format. */
          vector *= float4(float2(uni.film.render_extent), float2(uni.film.render_extent));

          store_depth(texel_film, film_sample.texel, depth, out_depth);
          if (normal_id != -1) {
            float4 normal = texelFetch(
                rp_color_tx, int3(film_sample.texel, uni.render_pass.normal_id), 0);
            store_data(texel_film, normal_id, normal, out_color);
          }
          if (uni.film.position_id != -1) {
            float4 position = texelFetch(
                rp_color_tx, int3(film_sample.texel, uni.render_pass.position_id), 0);
            store_data(texel_film, uni.film.position_id, position, out_color);
          }
          store_data(texel_film, uni.film.vector_id, vector, out_color);
        }
        store_distance(texel_film, film_sample.weight);
      }
      else {
        out_depth = imageLoadFast(depth_img, texel_film).r;
        if (display_id == -1) {
          /* NOP. */
        }
        else if (display_id == normal_id) {
          out_color = imageLoadFast(color_accum_img, int3(texel_film, display_id));
        }
        else if (display_id == uni.film.position_id) {
          out_color = imageLoadFast(color_accum_img, int3(texel_film, uni.film.position_id));
        }
      }
    }

    if (flag_test(enabled_categories, PASS_CATEGORY_COLOR_1)) {
      float4 diffuse_color_accum = float4(0.0f);
      float4 specular_color_accum = float4(0.0f);
      float4 diffuse_light_accum = float4(0.0f);
      float4 specular_light_accum = float4(0.0f);

      for (int i = 0; i < samples_len; i++) {
        FilmSample src = sample_get(i, texel_film, panoramic_samples);
        sample_accum(src,
                     uni.film.diffuse_color_id,
                     uni.render_pass.diffuse_color_id,
                     rp_color_tx,
                     diffuse_color_accum);
        sample_accum(src,
                     uni.film.specular_color_id,
                     uni.render_pass.specular_color_id,
                     rp_color_tx,
                     specular_color_accum);
        sample_accum(src,
                     uni.film.diffuse_light_id,
                     uni.render_pass.diffuse_light_id,
                     rp_color_tx,
                     diffuse_light_accum);
        sample_accum(src,
                     uni.film.specular_light_id,
                     uni.render_pass.specular_light_id,
                     rp_color_tx,
                     specular_light_accum);
      }

      store_color_and_light(dst,
                            uni.film.diffuse_color_id,
                            uni.film.diffuse_light_id,
                            diffuse_color_accum,
                            diffuse_light_accum,
                            out_color);
      store_color_and_light(dst,
                            uni.film.specular_color_id,
                            uni.film.specular_light_id,
                            specular_color_accum,
                            specular_light_accum,
                            out_color);
    }

    if (flag_test(enabled_categories, PASS_CATEGORY_COLOR_2)) {
      float4 environment_accum = float4(0.0f);
      float4 volume_light_accum = float4(0.0f);
      float4 emission_accum = float4(0.0f);
      float mist_accum = 0.0f;
      float shadow_accum = 0.0f;
      float ao_accum = 0.0f;

      for (int i = 0; i < samples_len; i++) {
        FilmSample src = sample_get(i, texel_film, panoramic_samples);
        sample_accum(src,
                     uni.film.volume_light_id,
                     uni.render_pass.volume_light_id,
                     rp_color_tx,
                     volume_light_accum);
        sample_accum(
            src, uni.film.emission_id, uni.render_pass.emission_id, rp_color_tx, emission_accum);
        sample_accum(src,
                     uni.film.environment_id,
                     uni.render_pass.environment_id,
                     rp_color_tx,
                     environment_accum);
        sample_accum(
            src, uni.film.shadow_id, uni.render_pass.shadow_id, rp_value_tx, shadow_accum);
        sample_accum(src,
                     uni.film.ambient_occlusion_id,
                     uni.render_pass.ambient_occlusion_id,
                     rp_value_tx,
                     ao_accum);
        sample_accum_mist(src, mist_accum);
      }
      /* Monochrome render passes that have colored outputs. Set alpha to 1. */
      float4 shadow_accum_color = float4(float3(shadow_accum), weight_accum);
      float4 ao_accum_color = float4(float3(ao_accum), weight_accum);

      store_color(dst, uni.film.volume_light_id, volume_light_accum, out_color);
      store_color(dst, uni.film.emission_id, emission_accum, out_color);
      store_color(dst, uni.film.environment_id, environment_accum, out_color);
      store_color(dst, uni.film.shadow_id, shadow_accum_color, out_color);
      store_color(dst, uni.film.ambient_occlusion_id, ao_accum_color, out_color);
      store_value(dst, uni.film.mist_id, mist_accum, out_color);
    }

    if (flag_test(enabled_categories, PASS_CATEGORY_COLOR_3)) {
      float4 transparent_accum = float4(0.0f);

      for (int i = 0; i < samples_len; i++) {
        FilmSample src = sample_get(i, texel_film, panoramic_samples);
        sample_accum(src,
                     uni.film.transparent_id,
                     uni.render_pass.transparent_id,
                     rp_color_tx,
                     transparent_accum);
      }
      /* Alpha stores transmittance for transparent pass. */
      transparent_accum.a = weight_accum - transparent_accum.a;

      store_color(dst, uni.film.transparent_id, transparent_accum, out_color);
    }

    if (uni.film.oidn_id >= 0) {
      /* Private layers have the same reconstruction weights and projection as Film.
       * Keep them contiguous for a single half-precision transfer to the OIDN device. */
      for (int layer = 0; layer < 4; layer++) {
        int source = (layer == 3) ? uni.render_pass.denoising_normal_id :
                     (layer == 2) ? uni.render_pass.denoising_diffuse_albedo_id :
                                    uni.render_pass.oidn_id + layer;
        float4 lighting = float4(0.0f);
        for (int i = 0; i < samples_len; i++) {
          FilmSample src = sample_get(i, texel_film, panoramic_samples);
          sample_accum(src, 0, source, rp_color_tx, lighting);
        }
        store_color(dst, uni.film.oidn_id + layer, lighting, out_color, layer != 3);
      }
    }

    if (flag_test(enabled_categories, PASS_CATEGORY_DENOISE)) {
      float denoising_depth_accum = 0.0f;
      float4 denoising_normal_accum = float4(0.0f);
      float denoising_roughness_accum = 0.0f;
      float4 denoising_diffuse_albedo_accum = float4(0.0f);
      float4 denoising_specular_albedo_accum = float4(0.0f);

      for (int i = 0; i < samples_len; i++) {
        FilmSample src = sample_get(i, texel_film, panoramic_samples);
        if (uni.film.denoising_depth_id >= 0 && !sample_is_black(src)) {
          float depth = reverse_z::read(texelFetch(depth_tx, src.texel, 0).x);
          if (depth == 1.0f) {
            /* Match clear value of depth pass. */
            depth = 1e10f;
          }
          else {
            /* Average over view space z. */
            float2 uv = (float2(src.texel) + 0.5f) / float2(textureSize(depth_tx, 0).xy);
            depth = depth_convert_to_scene(views.get(0), depth, uv, constants.use_panoramic);
          }
          denoising_depth_accum += depth * src.weight;
        }
        sample_accum(src,
                     uni.film.denoising_normal_id,
                     uni.render_pass.denoising_normal_id,
                     rp_color_tx,
                     denoising_normal_accum);
        sample_accum(src,
                     uni.film.denoising_roughness_id,
                     uni.render_pass.denoising_roughness_id,
                     rp_value_tx,
                     denoising_roughness_accum);
        sample_accum(src,
                     uni.film.denoising_diffuse_albedo_id,
                     uni.render_pass.denoising_diffuse_albedo_id,
                     rp_color_tx,
                     denoising_diffuse_albedo_accum);
        sample_accum(src,
                     uni.film.denoising_specular_albedo_id,
                     uni.render_pass.denoising_specular_albedo_id,
                     rp_color_tx,
                     denoising_specular_albedo_accum);
      }

      store_denoising_depth(dst, denoising_depth_accum, out_color);
      store_color(dst, uni.film.denoising_normal_id, denoising_normal_accum, out_color, false);
      store_value(dst, uni.film.denoising_roughness_id, denoising_roughness_accum, out_color);
      store_color(
          dst, uni.film.denoising_diffuse_albedo_id, denoising_diffuse_albedo_accum, out_color);
      store_color(
          dst, uni.film.denoising_specular_albedo_id, denoising_specular_albedo_accum, out_color);
    }

    if (flag_test(enabled_categories, PASS_CATEGORY_AOV)) {
      for (int aov = 0; aov < uni.film.aov_color_len; aov++) {
        float4 aov_accum = float4(0.0f);

        for (int i = 0; i < samples_len; i++) {
          FilmSample src = sample_get(i, texel_film, panoramic_samples);
          sample_accum(src, 0, uni.render_pass.color_len + aov, rp_color_tx, aov_accum);
        }
        store_color(dst, uni.film.aov_color_id + aov, aov_accum, out_color, false);
      }

      for (int aov = 0; aov < uni.film.aov_value_len; aov++) {
        float aov_accum = 0.0f;

        for (int i = 0; i < samples_len; i++) {
          FilmSample src = sample_get(i, texel_film, panoramic_samples);
          sample_accum(src, 0, uni.render_pass.value_len + aov, rp_value_tx, aov_accum);
        }
        store_value(dst, uni.film.aov_value_id + aov, aov_accum, out_color);
      }
    }
  }

  /* RT Film data-only dispatch. The color integrator owns its own measure.
   * These weights exclusively describe the typed pass footprint. There is
   * no read or write of the scene-color history, even on untouched faces. */
  void write_rt_passes(int2 p)
  {
    const UniformData &uni = uniforms.uniform_buf;
    FilmSample site[FILM_PANORAMIC_SAMPLE_LEN];
    float mass = 0.0f;
    if (constants.use_panoramic) [[static_branch]] {
      for (int k = 0; k < samples_len; ++k) {
        site[k] = panoramic_sample_get(k, p);
        mass += site[k].weight;
        if (site[k].weight > site[0].weight) {
          FilmSample t = site[k];
          site[k] = site[0];
          site[0] = t;
        }
      }
      if (mass <= 0.0f) {
        store_weight(p, weight_load(p));
        store_distance(p, distance_load(p));
        return;
      }
    }
    else {
      mass = weight_accumulation(p);
    }
    FilmSample dst;
    dst.texel = p;
    float completed = weight_load(p);
    float next_weight;
    if (constants.use_panoramic) [[static_branch]] {
      /* Faces partition a projection. Preserve the actual mass. */
      dst.weight = completed;
      next_weight = completed + mass;
    }
    else {
      /* RT color integrates a normalized estimate per projection. Express
       * the count in units of this projection's footprint for typed outputs
       * as well. Bypass zero support on cropped or undersampled footprints. */
      if (mass <= 1.0e-12f) {
        store_weight(p, completed);
        store_distance(p, distance_load(p));
        return;
      }
      dst.weight = completed * mass;
      next_weight = completed + 1.0f;
    }
    dst.weight_sum_inv = 1.0f / max(dst.weight + mass, 1.0e-12f);
    store_weight(p, next_weight);

    float4 unused = float4(0.0f);
    float z = 0.0f;
    write_blender_passes(dst, mass, site, unused, z);
    if (flag_test(enabled_categories, PASS_CATEGORY_CRYPTOMATTE) &&
        uni.film.cryptomatte_samples_len != 0)
    {
      rt_id_coverage(dst, site, uni.film.cryptomatte_object_id, 0);
      rt_id_coverage(dst, site, uni.film.cryptomatte_asset_id, 1);
      rt_id_coverage(dst, site, uni.film.cryptomatte_material_id, 2);
    }
  }

  void process_render_sample(int2 texel_film,
                             float4 &out_color,
                             float &out_depth)
  {
    const UniformData &uni = uniforms.uniform_buf;

    out_color = float4(0.0f);
    out_depth = 0.0f;

    FilmSample panoramic_samples[FILM_PANORAMIC_SAMPLE_LEN];
    float panoramic_weight = 0.0f;

    if (constants.use_panoramic) [[static_branch]] {
      /* Each sample is accumulated by the face it projects to. */
      for (int i = 0; i < samples_len; i++) {
        panoramic_samples[i] = panoramic_sample_get(i, texel_film);
        panoramic_weight += panoramic_samples[i].weight;
        if (panoramic_samples[i].weight > panoramic_samples[0].weight) {
          /* Use the first sample as the closest one. */
          const FilmSample closest = panoramic_samples[i];
          panoramic_samples[i] = panoramic_samples[0];
          panoramic_samples[0] = closest;
        }
      }
      if (panoramic_weight == 0.0f) {
        /* TODO: Have a stencil mask of each sub-view to avoid computing weights for the whole
         * screen for each. Using a mesh to draw the region is not recommended due to quad
         * over-shading and the amount of tessellation needed. Using a mesh to mark the stencil
         * might be beneficial (passthrough fragment shader). */
        copy_history(texel_film, out_color, out_depth);
        return;
      }
    }

    float weight_accum;
    if (constants.use_panoramic) [[static_branch]] {
      weight_accum = panoramic_weight;
    }
    else {
      weight_accum = weight_accumulation(texel_film);
    }
    float film_weight = weight_load(texel_film);
    float weight_sum = film_weight + weight_accum;
    store_weight(texel_film, weight_sum);

    FilmSample dst;
    dst.texel = texel_film;
    dst.weight = film_weight;
    dst.weight_sum_inv = 1.0f / weight_sum;

    /* NOTE: We split the accumulations into separate loops to avoid using too much registers and
     * maximize occupancy. */

    if (combined_id != -1) {
      /* NOTE: Do weight accumulation again since we use custom weights. */
      float weight_accum = 0.0f;
      float4 combined_accum = float4(0.0f);

      FilmSample src;
      for (int i = samples_len - 1; i >= 0; i--) {
        src = sample_get(i, texel_film, panoramic_samples);
        sample_accum_combined(src, combined_accum, weight_accum);
      }
      int2 center = geometry_center(texel_film, src).texel;
      store_combined(dst, center, combined_accum, weight_accum, out_color);
    }

    write_blender_passes(dst, weight_accum, panoramic_samples, out_color, out_depth);

    if (flag_test(enabled_categories, PASS_CATEGORY_CRYPTOMATTE)) {
      if (uni.film.cryptomatte_samples_len != 0) {

        /* Cryptomatte passes cannot be cleared by a weighted store like other passes. */
        if (!uni.film.use_history || use_reprojection) {
          cryptomatte.clear_samples(dst);
        }

        cryptomatte_layer_accum_and_store(
            dst, texel_film, panoramic_samples, uni.film.cryptomatte_object_id, 0, out_color);
        cryptomatte_layer_accum_and_store(
            dst, texel_film, panoramic_samples, uni.film.cryptomatte_asset_id, 1, out_color);
        cryptomatte_layer_accum_and_store(
            dst, texel_film, panoramic_samples, uni.film.cryptomatte_material_id, 2, out_color);
      }
    }
  }
};

[[vertex]] void fullscreen_vert([[vertex_id]] const int vert_id, [[position]] float4 &out_position)
{
  fullscreen_vertex(vert_id, out_position);
}

struct FilmFragOut {
  [[frag_color(0)]] float4 color;
};

struct FilmDisplay {
  /* True if we bypass the accumulation and directly output the accumulation buffer. */
  [[push_constant]] bool display_only;
};

/* Accumulate and output to the render frame-buffer.
 * Used for viewport. */
[[fragment]]
void accumulate_or_display_frag([[resource_table]] const FilmDisplay &srt,
                                [[resource_table]] Film &film,
                                [[resource_table]] const Uniform &uni,
                                [[resource_table]] const draw::View &views,
                                [[out]] FilmFragOut &frag_out,
                                [[frag_coord]] const float4 frag_co,
                                [[frag_depth(any)]] float out_depth)
{
  [[resource_table]] Cryptomatte &cryptomatte = film.cryptomatte;

  int2 texel_film = int2(frag_co.xy) - uni.uniform_buf.film.offset;

  if (is_panoramic(uni.uniform_buf.camera.type) &&
      is_zero(film.panoramic_direction_get(texel_film)))
  {
    /* A zero direction means failed panoramic sampling, e.g. outside the fisheye lens.
     * Display as black with background depth so overlay can draw over them. */
    frag_out.color = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out_depth = 1.0f;
    return;
  }
  else if (srt.display_only) {
    out_depth = imageLoadFast(film.depth_img, texel_film).r;

    if (film.display_id == -1) {
      frag_out.color = texelFetch(film.in_combined_tx, texel_film, 0);
    }
    else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_VALUE) {
      frag_out.color.rgb =
          imageLoadFast(film.value_accum_img, int3(texel_film, film.display_id)).rrr;
      frag_out.color.a = 1.0f;
    }
    else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_COLOR) {
      frag_out.color = imageLoadFast(film.color_accum_img, int3(texel_film, film.display_id));
    }
    else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_CRYPTOMATTE) {
      frag_out.color = cryptomatte::false_color(
          imageLoadFast(cryptomatte.cryptomatte_img, int3(texel_film, film.display_id)).r);
    }
    else /* PASS_STORAGE_DENOISING_DEPTH */ {
      frag_out.color.rgb = imageLoadFast(film.denoising_depth_img, texel_film).rrr;
      frag_out.color.a = 1.0f;
    }
  }
  else {
    film.process_render_sample(texel_film, frag_out.color, out_depth);
  }

  out_depth = views.get(0).depth_view_to_screen(-out_depth);

  out_depth = display_depth_amend(out_depth);
}

/**
 * `display_frag` is used to work around iGPU issues.
 *
 * Caches are not flushed in the eevee_film_frag shader due to unsupported read/write access.
 * We schedule the eevee_film_comp shader instead. Resources are attached read only and does the
 * part that is missing from the eevee_film_frag shader.
 */
[[fragment]]
void display_frag([[resource_table]] Film &film,
                  [[out]] FilmFragOut &frag_out,
                  [[resource_table]] const Uniform &uni,
                  [[resource_table]] const draw::View &views,
                  [[frag_coord]] const float4 frag_co,
                  [[frag_depth(any)]] float out_depth)
{
  [[resource_table]] Cryptomatte &cryptomatte = film.cryptomatte;

  int2 texel = int2(frag_co.xy) - uni.uniform_buf.film.offset;

  if (film.display_id == -1) {
    frag_out.color = texelFetch(film.in_combined_tx, texel, 0);
    if (film.correct_grid && film.film_handoff > 0.0f) {
      float4 previous = texelFetch(film.combined_tx, texel, 0);
      float coverage = saturate(1.0f - abs(previous.a - frag_out.color.a) * 4.0f);
      frag_out.color = mix(frag_out.color, previous, coverage * film.film_handoff);
    }
  }
  else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_VALUE) {
    frag_out.color.rgb = imageLoadFast(film.value_accum_img, int3(texel, film.display_id)).rrr;
    frag_out.color.a = 1.0f;
  }
  else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_COLOR) {
    frag_out.color = imageLoadFast(film.color_accum_img, int3(texel, film.display_id));
  }
  else if (uni.uniform_buf.film.display_storage_type == PASS_STORAGE_CRYPTOMATTE) {
    frag_out.color = cryptomatte::false_color(
        imageLoadFast(cryptomatte.cryptomatte_img, int3(texel, film.display_id)).r);
  }
  else /* PASS_STORAGE_DENOISING_DEPTH */ {
    frag_out.color = imageLoadFast(film.denoising_depth_img, texel);
  }

  out_depth = imageLoadFast(film.depth_img, texel).r;
  out_depth = views.get(0).depth_view_to_screen(-out_depth);
  out_depth += 2.4e-7f * 4.0f + gpu_fwidth(out_depth);
  out_depth = saturate(out_depth);
}

/* Accumulate sample result. */
[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void accumulate_comp([[resource_table]] Film &film,
                     [[resource_table]] const Uniform &uni,
                     [[global_invocation_id]] const uint3 global_id)
{
  int2 texel_film = int2(global_id.xy);
  /* Not used. */
  float4 out_color;
  float out_depth;

  if (any(greaterThanEqual(texel_film, uni.uniform_buf.film.extent))) {
    return;
  }

  film.process_render_sample(texel_film, out_color, out_depth);
}

/* Output adapter for Blender's typed passes. There is no TAA or Combined
 * invocation on this path. The caller also binds combined_id = -1 for
 * panoramic pixels outside the current face. Keep the ID, coverage, Z,
 * motion and cryptomatte conventions identical across the two engines. */
[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void attributes_comp([[resource_table]] Film &film,
                     [[resource_table]] const Uniform &uni,
                     [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  if (any(greaterThanEqual(p, uni.uniform_buf.film.extent))) {
    return;
  }
  film.write_rt_passes(p);
}

/* The combined pass is stored into its own 2D texture with a format of
 * SFLOAT_16_16_16_16. */
struct ConvertCombined {
  [[push_constant]] const int2 offset;
  [[sampler(0)]] sampler2D input_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D output_img;
};

/* The depth pass is stored into its own 2D texture with a format of SFLOAT_32. */
struct ConvertDepth {
  [[push_constant]] const int2 offset;
  [[sampler(0)]] sampler2DDepth input_tx;
  [[image(0, write, SFLOAT_32)]] image2D output_img;
};

/* Value passes are stored in a slice of a 2D texture array with a format of
 * SFLOAT_16. */
struct ConvertValue {
  [[push_constant]] const int2 offset;
  [[sampler(0)]] sampler2DArray input_tx;
  [[image(0, write, SFLOAT_16)]] image2D output_img;
};

/* Color passes are stored in a slice of a 2D texture array with a format of
 * SFLOAT_16_16_16_16. */
struct ConvertColor {
  [[push_constant]] const int2 offset;
  [[sampler(0)]] sampler2DArray input_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D output_img;
};

/* Cryptomatte passes are stored in a slice of a 2D texture array with a format of
 * SFLOAT_32_32_32_32. */
struct ConvertCryptomatte {
  [[push_constant]] const int2 offset;
  [[sampler(0)]] sampler2DArray input_tx;
  [[image(0, write, SFLOAT_32_32_32_32)]] image2D output_img;
};

/* Used by the Viewport Compositor to copy EEVEE passes to the compositor DRW passes textures. The
 * output passes covert the entire display extent even when border rendering because that's what
 * the compositor expects, so areas outside of the border are zeroed. */
template<typename ResourceT, bool layered>
[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void pass_convert([[resource_table]] ResourceT &srt,
                  [[global_invocation_id]] const uint3 global_id)
{
  int2 texel = int2(global_id.xy);
  if (any(greaterThan(texel, imageSize(srt.output_img) - int2(1)))) {
    return;
  }
  /* In case of border rendering, clear areas outside of the border. The offset is the lower left
   * corner of the border. */
  int2 input_bounds = textureSize(srt.input_tx, 0).xy - int2(1);
  if (any(lessThan(texel, srt.offset)) || any(greaterThan(texel, srt.offset + input_bounds))) {
    imageStoreFast(srt.output_img, texel, float4(0.0f));
  }
  else {
    if constexpr (layered) {
      imageStoreFast(
          srt.output_img, texel, texelFetch(srt.input_tx, int3(texel - srt.offset, 0), 0));
    }
    else {
      imageStoreFast(srt.output_img, texel, texelFetch(srt.input_tx, texel - srt.offset, 0));
    }
  }
}

template void pass_convert<ConvertCombined, false>(ConvertCombined &, const uint3);
template void pass_convert<ConvertDepth, false>(ConvertDepth &, const uint3);
template void pass_convert<ConvertValue, true>(ConvertValue &, const uint3);
template void pass_convert<ConvertColor, true>(ConvertColor &, const uint3);
template void pass_convert<ConvertCryptomatte, true>(ConvertCryptomatte &, const uint3);

struct OidnCombine {
  [[sampler(0)]] sampler2D native_tx;
  [[sampler(1)]] sampler2DArray lighting_tx;
  [[sampler(2)]] sampler2DArray filtered_tx;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D result_img;
  [[push_constant]] const int layer_start;
  [[push_constant]] const float strength;
  [[push_constant]] bool single_sample;
};

[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void oidn_combine_comp([[resource_table]] OidnCombine &srt,
                       [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  if (any(greaterThanEqual(p, imageSize(srt.result_img)))) {
    return;
  }
  float4 color = texelFetch(srt.native_tx, p, 0);
  float4 direct = texelFetch(srt.lighting_tx, int3(p, srt.layer_start), 0);
  float3 indirect = texelFetch(srt.lighting_tx, int3(p, srt.layer_start + 1), 0).rgb;
  float3 clean_direct = texelFetch(srt.filtered_tx, int3(p, 0), 0).rgb;
  float3 clean_indirect = texelFetch(srt.filtered_tx, int3(p, 1), 0).rgb;
  float3 delta = (clean_direct - direct.rgb) + (clean_indirect - indirect);
  /* Keep the original opacity, sharp highlights and emission. Avoid bleeding into
   * uncovered pixels and suppress corrections where post effects changed the signal. */
  float coverage = saturate(direct.a) * saturate(color.a);
  float3 total = direct.rgb + indirect;
  float excess = reduce_add(max(total - color.rgb, float3(0.0f)));
  float confidence = saturate(1.0f - excess / (reduce_add(total) + 1e-4f));
  if (srt.single_sample) {
    /* At one sample, even a completely dark neighborhood can lie in the
     * penumbra. Retain large corrections without shifting flat colors. */
    float relative_change = reduce_add(abs(delta)) / (reduce_add(total) + 1e-3f);
    confidence *= smoothstep(0.003f, 0.015f, relative_change);
  }
  else {
    /* Measure local lighting changes after removing material contrast. Flat, well
     * sampled areas should keep their original texture even if the network predicts
     * a slightly different mean. Ignore neighbors across a surface discontinuity. */
    const int2 offsets[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
    float3 albedo = texelFetch(srt.lighting_tx, int3(p, srt.layer_start + 2), 0).rgb;
    float3 normal = texelFetch(srt.lighting_tx, int3(p, srt.layer_start + 3), 0).rgb;
    float irradiance = reduce_add(total) / max(reduce_add(albedo), 1e-3f);
    float variation = 0.0f;
    for (int i = 0; i < 4; i++) {
      int2 q = clamp(p + offsets[i], int2(0), imageSize(srt.result_img) - 1);
      float3 n = texelFetch(srt.lighting_tx, int3(q, srt.layer_start + 3), 0).rgb;
      float3 a = texelFetch(srt.lighting_tx, int3(q, srt.layer_start + 2), 0).rgb;
      float3 light = texelFetch(srt.lighting_tx, int3(q, srt.layer_start), 0).rgb +
                     texelFetch(srt.lighting_tx, int3(q, srt.layer_start + 1), 0).rgb;
      float neighbor = reduce_add(light) / max(reduce_add(a), 1e-3f);
      float contrast = abs(neighbor - irradiance) / (neighbor + irradiance + 1e-3f);
      variation = max(variation, contrast * smoothstep(0.75f, 0.95f, dot(n, normal)));
    }
    confidence *= smoothstep(0.004f, 0.025f, variation);
  }
  if (!any(isnan(delta)) && !any(isinf(delta)) && coverage > 0.0f) {
    color.rgb = clamp(color.rgb + delta * (srt.strength * coverage * confidence),
                      float3(0.0f), float3(65504.0f));
  }
  imageStoreFast(srt.result_img, p, color);
}

struct DlaaPrep {
  [[resource_table]] CameraVelocity camera;
  [[resource_table]] draw::View views;
  [[resource_table]] Uniform uniforms;

  [[specialization_constant(1)]] int scaling_factor;
  [[specialization_constant(false)]] bool use_reprojection;

  [[sampler(0)]] sampler2DDepth depth_tx;
  [[sampler(1)]] sampler2D combined_tx;
  [[sampler(2)]] sampler2D vector_tx;

  [[sampler(3)]] sampler2D film_color_tx;
  [[sampler(4)]] sampler2D film_depth_tx;
  [[sampler(5)]] sampler2D native_tx;
  [[push_constant]] bool use_oidn;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D dlaa_color_img;
  [[image(1, write, SFLOAT_32)]] image2D dlaa_depth_img;
  [[image(2, write, SFLOAT_16_16)]] image2D dlaa_mv_img;
  [[sampler(6)]] sampler2DArray rr_color_tx;
  [[sampler(7)]] sampler2DArray rr_value_tx;
  [[image(3, write, SFLOAT_16_16_16_16)]] image2D rr_normal_img;
  [[image(4, write, SFLOAT_16_16_16_16)]] image2D rr_diffuse_img;
  [[image(5, write, SFLOAT_16_16_16_16)]] image2D rr_specular_img;
  [[push_constant]] bool rr_active;
};

[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void dlaa_prep_comp([[resource_table]] DlaaPrep &srt,
                    [[global_invocation_id]] const uint3 global_id)
{
  int2 texel_film = int2(global_id.xy);
  int2 input_size = imageSize(srt.dlaa_color_img);
  if (any(greaterThanEqual(texel_film, input_size))) {
    return;
  }

  const CameraData cam = srt.uniforms.uniform_buf.camera;
  int2 src_texel;
  if (cam.brown_conrady_k.w > 0.5f) {
    float2 film_uv = (float2(texel_film) + 0.5f) * srt.uniforms.uniform_buf.film.extent_inv;
    float2 p = (film_uv - 0.5f) * (2.0f * cam.brown_conrady_p.w);
    float aspect = float(srt.uniforms.uniform_buf.film.extent.x) *
                   srt.uniforms.uniform_buf.film.extent_inv.y;
    float squeeze = max(cam.brown_conrady_p.z, 0.25f);
    float x = p.x * aspect / squeeze;
    float y = p.y;
    float r2 = x * x + y * y;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float radial = 1.0f + cam.brown_conrady_k.x * r2 + cam.brown_conrady_k.y * r4 +
                   cam.brown_conrady_k.z * r6;
    float xd = x * radial + 2.0f * cam.brown_conrady_p.x * x * y +
               cam.brown_conrady_p.y * (r2 + 2.0f * x * x);
    float yd = y * radial + cam.brown_conrady_p.x * (r2 + 2.0f * y * y) +
               2.0f * cam.brown_conrady_p.y * x * y;
    float2 distorted_uv = float2((xd * squeeze / aspect) * 0.5f + 0.5f, yd * 0.5f + 0.5f);
    float2 render_coord = (distorted_uv * float2(srt.uniforms.uniform_buf.film.extent)) /
                              float(srt.scaling_factor) +
                          float2(srt.uniforms.uniform_buf.film.overscan);
    src_texel = int2(floor(render_coord));
  }
  else {
    src_texel = (texel_film / srt.scaling_factor) + srt.uniforms.uniform_buf.film.overscan;
  }

  src_texel = clamp(src_texel, int2(0), srt.uniforms.uniform_buf.film.render_extent - 1);

  float2 input_uv = (float2(texel_film) + 0.5f) / float2(input_size);
  int2 output_size = srt.uniforms.uniform_buf.film.extent;
  int2 output_texel = min(int2(input_uv * float2(output_size)), output_size - 1);
  float4 color;
  if (srt.use_reprojection) {
    color = texelFetch(srt.combined_tx, src_texel, 0);
    if (srt.use_oidn) {
      /* Feed only the lighting correction to the current jittered sample. */
      color.rgb += texelFetch(srt.film_color_tx, texel_film, 0).rgb -
                   texelFetch(srt.native_tx, texel_film, 0).rgb;
    }
    color.a = saturate(1.0f - color.a);
  }
  else {
    /* Film already applied the projection, reconstruction filter and opacity conversion. */
    color = all(equal(input_size, output_size)) ?
                texelFetch(srt.film_color_tx, texel_film, 0) :
                textureLod(srt.film_color_tx, input_uv, 0.0f);
  }
  if (any(isnan(color)) || any(isinf(color))) {
    color = float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  color.rgb = max(color.rgb, float3(0.0f));

  /* Raw depth texture is reversed-Z (1.0 near, 0.0 far), matching DLSS DepthInverted flag. */
  float raw_depth;

  float2 motion = float2(0.0f);
  if (srt.use_reprojection) {
    raw_depth = texelFetch(srt.depth_tx, src_texel, 0).x;
    float lin_depth = reverse_z::read(raw_depth);
    float4 vec = srt.camera.resolve_local(srt.views, srt.vector_tx, src_texel, lin_depth);
    motion = vec.xy * float2(input_size);
    if (any(isnan(motion)) || any(isinf(motion))) {
      motion = float2(0.0f);
    }
  }
  else {
    float depth = texelFetch(srt.film_depth_tx, output_texel, 0).x;
    raw_depth = 1.0f - saturate(srt.views.get(0).depth_view_to_screen(-depth));
  }

  if (srt.rr_active) {
    /* RR consumes positive view distance. DLAA still receives reversed hardware depth. */
    raw_depth = min(1.0e5f, -srt.views.get(0).depth_screen_to_view(reverse_z::read(raw_depth)));
    int normal_id = srt.uniforms.uniform_buf.render_pass.denoising_normal_id;
    int rough_id = srt.uniforms.uniform_buf.render_pass.denoising_roughness_id;
    int diff_id = srt.uniforms.uniform_buf.render_pass.denoising_diffuse_albedo_id;
    int spec_id = srt.uniforms.uniform_buf.render_pass.denoising_specular_albedo_id;
    float3 n = texelFetch(srt.rr_color_tx, int3(src_texel, normal_id), 0).xyz;
    n.z = -n.z;
    n = dot(n, n) > 1.0e-6f ? normalize(srt.views.get(0).normal_view_to_world(n)) :
                              float3(0.0f, 0.0f, 1.0f);
    float rough = texelFetch(srt.rr_value_tx, int3(src_texel, rough_id), 0).x;
    float4 diff = texelFetch(srt.rr_color_tx, int3(src_texel, diff_id), 0);
    float4 spec = texelFetch(srt.rr_color_tx, int3(src_texel, spec_id), 0);
    imageStoreFast(srt.rr_normal_img, texel_film, float4(n, saturate(rough)));
    imageStoreFast(srt.rr_diffuse_img, texel_film, saturate(diff));
    imageStoreFast(srt.rr_specular_img, texel_film, saturate(spec));
  }
  imageStoreFast(srt.dlaa_color_img, texel_film, color);
  imageStoreFast(srt.dlaa_depth_img, texel_film, float4(raw_depth, 0.0f, 0.0f, 0.0f));
  imageStoreFast(srt.dlaa_mv_img, texel_film, float4(motion, 0.0f, 0.0f));
}

struct DlaaResolve {
  [[uniform(VELOCITY_CAMERA_PREV_BUF)]] const CameraData &camera_prev;
  [[resource_table]] draw::View views;
  [[sampler(4)]] sampler2D dlss_input_tx;
  [[image(2, write, SFLOAT_32)]] image2D dlss_view_depth_img;
  [[push_constant]] const bool direct_view;
  [[push_constant]] const bool ngx_valid;
  [[sampler(5)]] sampler2D rr_hit_tx;
  [[sampler(6)]] sampler2D rr_surface_tx;
  [[push_constant]] const bool linear_depth;
  [[sampler(1)]] sampler2D rr_history_tx;
  [[sampler(2)]] sampler2D rr_motion_tx;
  [[sampler(3)]] sampler2D rr_depth_tx;
  [[image(1, write, SFLOAT_16_16_16_16)]] image2D rr_next_img;
  [[push_constant]] const bool rr_store;
  [[push_constant]] const bool rr_reuse;
  [[push_constant]] const float2 rr_jitter;
  [[sampler(0)]] sampler2D film_color_tx;
  [[image(0, read_write, SFLOAT_16_16_16_16)]] image2D out_combined_img;
};

[[compute, local_size(FILM_GROUP_SIZE, FILM_GROUP_SIZE)]]
void dlaa_resolve_comp([[resource_table]] DlaaResolve &srt,
                       [[global_invocation_id]] const uint3 global_id)
{
  int2 texel = int2(global_id.xy);
  int2 extent = imageSize(srt.out_combined_img);
  if (any(greaterThanEqual(texel, extent))) {
    return;
  }

  float4 dlaa_col = float4(0.0f);
  if (srt.ngx_valid) {
    dlaa_col = imageLoadFast(srt.out_combined_img, texel);
  }
  float2 uv = (float2(texel) + 0.5f) / float2(extent);
  int2 low = textureSize(srt.rr_depth_tx, 0);
  /* RR output and history are unjittered. Depth, motion and material
   * guides belong to the jittered input grid. */
  float2 source = uv * float2(low);
  if (srt.rr_store && srt.direct_view) {
    source += srt.rr_jitter;
  }
  int2 q = clamp(int2(floor(source)), int2(0), low - 1);
  bool invalid = !srt.ngx_valid || any(isnan(dlaa_col.rgb)) || any(isinf(dlaa_col.rgb));
  float4 film_col = srt.direct_view ? textureLod(srt.dlss_input_tx, uv, 0.0f) :
                                      texelFetch(srt.film_color_tx, texel, 0);
  float3 rgb = invalid ? film_col.rgb : max(dlaa_col.rgb, float3(0.0f));
  float z = texelFetch(srt.rr_depth_tx, q, 0).x;
  if (srt.direct_view) {
    /* The overlay framebuffer reads positive scene depth. SR uses hardware Z. */
    float view_z = srt.linear_depth ? z :
                       -srt.views.get(0).depth_screen_to_view(reverse_z::read(z));
    imageStoreFast(srt.dlss_view_depth_img, texel, float4(view_z));
  }
  if (srt.rr_store && srt.ngx_valid) {
    /* The sign in private history separates sharp reflections from matte receivers.
     * Reject history across that boundary, including pixels at the same depth. */
    bool mirror = texelFetch(srt.rr_surface_tx, q, 0).a < 0.1f &&
                  texelFetch(srt.rr_hit_tx, q, 0).x > 0.0f;
    if (!(z > 0.0f && z < 65000.0f) || invalid || any(isnan(rgb)) || any(isinf(rgb))) {
      z = 0.0f;
    }
    if (srt.rr_reuse && z > 0.0f && film_col.a > 0.99f) {
      float2 mv = texelFetch(srt.rr_motion_tx, q, 0).xy / float2(low);
      /* For a planar mirror the virtual image lies behind the reflector. Apply
       * only its differential parallax to the measured surface motion. Preserve
       * object motion, and reject implausible offsets at grazing incidence. */
      const ViewMatrices view = srt.views.get(0);
      float3 p = view.point_screen_to_world(float3(source / float2(low), view.depth_view_to_screen(-z)));
      float expected_z = -(srt.camera_prev.viewmat * float4(p, 1.0f)).z;
      if (mirror) {
        float hit = min(texelFetch(srt.rr_hit_tx, q, 0).x, 1000.0f * z);
        float3 v = p - view.world_incident_vector(p) * hit;
        float4 surface_clip = srt.camera_prev.persmat * float4(p, 1.0f);
        float4 virtual_clip = srt.camera_prev.persmat * float4(v, 1.0f);
        if (surface_clip.w > 1.0e-5f && virtual_clip.w > 1.0e-5f) {
          float2 parallax = 0.5f * (virtual_clip.xy / virtual_clip.w -
                                    surface_clip.xy / surface_clip.w);
          if (length(parallax * float2(extent)) < 8.0f) {
            mv += parallax;
          }
        }
      }
      float2 prev = uv + mv;
      if (all(greaterThan(prev, float2(0.0f))) && all(lessThan(prev, float2(1.0f)))) {
        /* Validate each tap before interpolation. Blending foreground and
         * background depths can fabricate a match on a moving silhouette. */
        float2 pos = prev * float2(extent) - 0.5f;
        int2 origin = int2(floor(pos));
        float2 f = fract(pos);
        float4 h = float4(0.0f);
        float support = 0.0f;
        float occluded = 0.0f;
        for (int k = 0; k < 4; k++) {
          int2 offset = int2(k & 1, k >> 1);
          int2 t = origin + offset;
          if (any(lessThan(t, int2(0))) || any(greaterThanEqual(t, extent))) {
            continue;
          }
          float4 v = texelFetch(srt.rr_history_tx, t, 0);
          float2 b = 1.0f - abs(f - float2(offset));
          float w = b.x * b.y;
          float d = mirror ? -v.a : v.a;
          if (abs(v.a) > 0.0f && abs(v.a) < expected_z * 0.94f) {
            occluded += w;
          }
          if (d > 0.0f && abs(d - expected_z) < 0.03f * expected_z) {
            support += w;
            h += v * w;
          }
        }
        h /= max(support, 1.0e-6f);
        /* Only repair newly exposed opaque diffuse pixels. Use the current
         * depth layer, never bilinear samples from the old foreground. */
        if (srt.direct_view && !mirror && occluded > 0.25f && length(mv * float2(extent)) > 0.5f) {
          float3 fresh = texelFetch(srt.dlss_input_tx, q, 0).rgb;
          float3 lo = fresh;
          float3 hi = fresh;
          for (int j = 0; j < 4; j++) {
            int2 t = q + int2((j == 0 ? -1 : j == 1 ? 1 : 0), (j == 2 ? -1 : j == 3 ? 1 : 0));
            t = clamp(t, int2(0), low - 1);
            float d = texelFetch(srt.rr_depth_tx, t, 0).x;
            if (abs(d - z) < 0.02f * z) {
              float3 tap = texelFetch(srt.dlss_input_tx, t, 0).rgb;
              lo = min(lo, tap);
              hi = max(hi, tap);
            }
          }
          rgb = mix(rgb, clamp(rgb, max(lo, float3(0.0f)), max(hi, float3(0.0f))),
                    0.85f * smoothstep(0.25f, 0.9f, occluded));
        }
        /* Compare in linear HDR. Only small residuals receive long history.
         * Reject fast motion and cap the correction to avoid trails on thin detail. */
        float old_z = mirror ? -h.a : h.a;
        float dz = abs(old_z - expected_z) / max(expected_z, 1.0e-3f);
        if (old_z > 0.0f && dz < 0.03f && !any(isnan(h.rgb)) && !any(isinf(h.rgb))) {
          float amplitude = 0.055f + length(rgb) + length(h.rgb);
          float delta = length(h.rgb - rgb) / amplitude;
          float speed = length(mv * float2(extent));
          float color_gate = mirror ? smoothstep(0.12f, 0.32f, delta) :
                                      smoothstep(0.06f, 0.19f, delta);
          float confidence = (1.0f - smoothstep(0.008f, 0.03f, dz)) * (1.0f - color_gate);
          float blend = mix(0.87f, mirror ? 0.78f : 0.38f, smoothstep(0.1f, 3.0f, speed));
          blend *= 1.0f - smoothstep(5.0f, 18.0f, speed);
          /* Reduce the extra temporal pass during motion.
           * Partial coverage at a depth boundary must respond immediately. */
          if (!mirror && srt.direct_view) {
            blend *= smoothstep(0.55f, 0.98f, support);
          }
          float limit = mirror ? 0.11f : 0.06f;
          rgb = mix(rgb, h.rgb, min(blend * confidence * support, limit / max(delta, 1.0e-4f)));
        }
      }
    }
    float stored_z = mirror ? -z : z;
    imageStoreFast(srt.rr_next_img, texel, float4(rgb, film_col.a > 0.99f ? stored_z : 0.0f));
  }
  imageStoreFast(srt.out_combined_img, texel, float4(rgb, film_col.a));
}

/* Reproject the previous opaque radiance onto this raster before the first trace.
 * Geometry comes from this frame's prepass. Validate each tap against the previous
 * Film guide, not an interpolated foreground/background depth. */
struct RasterSeed {
  [[sampler(0)]] sampler2D rs_z;
  [[sampler(1)]] sampler2D rs_light;
  [[sampler(2)]] sampler2D rs_guide;
  [[sampler(3)]] sampler2D rs_motion;
  [[push_constant]] const bool rs_moving;
  [[push_constant]] const float2 rs_current_jitter;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D rs_out;
  [[push_constant]] const float4x4 rs_matrix;
  [[push_constant]] const float4 rs_row;
  [[push_constant]] const float2 rs_jitter;
  [[push_constant]] const int rs_border;
};

[[compute, local_size(8, 8)]]
void raster_seed([[resource_table]] RasterSeed &srt,
                 [[resource_table]] const draw::View &views,
                 [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.rs_out);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  float z = reverse_z::read(texelFetch(srt.rs_z, p, 0).x);
  float4 light = float4(0.0f);
  float support = 0.0f;
  if (z < 1.0f) {
    float2 uv = (float2(p) + 0.5f) / float2(size);
    float3 P = views.get(0).point_screen_to_world(float3(uv, z));
    float4 prev = srt.rs_matrix * float4(P, 1.0f);
    float expected = dot(srt.rs_row, float4(P, 1.0f));
    float2 pos = (prev.xy / max(prev.w, 1.0e-6f) * 0.5f + 0.5f) * float2(size) - 0.5f;
    if (srt.rs_moving) {
      float4 v = texelFetch(srt.rs_motion, p, 0);
      if (v.x != VELOCITY_INVALID && all(lessThan(abs(v.xy), float2(0.01f)))) {
        pos = float2(p) + velocity::unpack(v).xy * float2(size) +
              srt.rs_jitter - srt.rs_current_jitter;
      }
    }
    if (prev.w > 0.0f && expected > 0.0f && all(greaterThan(pos, float2(-1.0f))) &&
        all(lessThan(pos, float2(size)))) {
      float2 frac = fract(pos);
      int2 shape = textureSize(srt.rs_guide, 0).xy;
      float2 scale = float2(shape) / float2(size - 2 * srt.rs_border);
      for (int i = 0; i < 4; i++) {
        int2 d = int2(i & 1, i >> 1);
        int2 q = int2(floor(pos)) + d;
        float2 h = (float2(q - srt.rs_border) + 0.5f - srt.rs_jitter) * scale;
        if (any(lessThan(h, float2(0.0f))) || any(greaterThanEqual(h, float2(shape))) ||
            any(lessThan(q, int2(0))) || any(greaterThanEqual(q, size))) {
          continue;
        }
        float2 guide = texelFetch(srt.rs_guide, int2(h), 0).xy;
        if (guide.y < 1.0f || abs(guide.x - expected) > max(0.002f, 0.008f * expected)) {
          continue;
        }
        float4 v = texelFetch(srt.rs_light, q, 0);
        if (any(isnan(v)) || any(isinf(v))) {
          continue;
        }
        float2 weight = 1.0f - abs(frac - float2(d));
        light += v * (weight.x * weight.y);
        support += weight.x * weight.y;
      }
    }
  }
  /* RGB is consumed by screen tracing. Carry reprojection coverage in alpha
   * for the first adaptive horizon scan only. */
  float3 seed = support > 0.45f ? light.rgb / support : float3(0.0f);
  imageStore(srt.rs_out, p, float4(seed, support));
}

/* Raster only. View-space depth plus age, no ray guides or per-object scene hash. */
struct RasterResolve {
  [[sampler(0)]] sampler2D rf_color;
  [[sampler(1)]] sampler2D rf_depth;
  [[sampler(2)]] sampler2D rf_previous;
  [[sampler(3)]] sampler2D rf_guide;
  [[sampler(4)]] sampler2D rf_motion;
  [[storage(0, write)]] float4 (&rf_packed)[];
  [[push_constant]] const bool rf_stage;
  [[push_constant]] const bool rf_moving;
  [[push_constant]] const float2 rf_jitter;
  [[image(0, write, SFLOAT_16_16_16_16)]] image2D rf_out;
  [[image(1, write, SFLOAT_32_32)]] image2D rf_save;
  [[image(2, read_write, UINT_32)]] uimage2DAtomic rf_stats;
  [[push_constant]] const float4x4 rf_prev_vp;
  [[push_constant]] const float4 rf_prev_z;
  [[push_constant]] const float rf_cap;
  [[push_constant]] const int rf_border;
  [[push_constant]] const bool rf_reuse;
  [[push_constant]] const bool rf_probe;
};

[[compute, local_size(8, 8)]]
void raster_resolve([[resource_table]] RasterResolve &srt,
                    [[resource_table]] const Uniform &uni,
                    [[global_invocation_id]] const uint3 global_id)
{
  int2 p = int2(global_id.xy);
  int2 size = imageSize(srt.rf_out);
  if (any(greaterThanEqual(p, size))) {
    return;
  }
  float4 cur = texelFetch(srt.rf_color, p, 0);
  float depth = texelFetch(srt.rf_depth, p, 0).x;
  bool valid = cur.a > 0.998f && depth > 0.0f && depth < 1.0e9f &&
               !any(isnan(cur)) && !any(isinf(cur));
  float age = valid ? 1.0f : 0.0f;
  bool changed = true;
  if (srt.rf_reuse && valid) {
    /* Camera matrices have no AA jitter. Projection uses the output grid's
     * overscan even when the raster grid rounds its own border differently. */
    CameraData cam = uni.uniform_buf.camera;
    float2 span = float2(size + 2 * srt.rf_border);
    float2 uv = (float2(p + srt.rf_border) + 0.5f) / span;
    float4 ray = cam.wininv * float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    float4 world = cam.viewinv * float4(ray.xyz * (depth / max(-ray.z, 1.0e-8f)), 1.0f);
    float4 clip = srt.rf_prev_vp * world;
    float expected = dot(srt.rf_prev_z, world);
    float2 prev = (clip.xy / max(clip.w, 1.0e-6f) * 0.5f + 0.5f) * span -
                  float(srt.rf_border) - 0.5f;
    if (srt.rf_moving) {
      int2 dimensions = textureSize(srt.rf_motion, 0).xy;
      int2 at = clamp(int2(uv * float2(dimensions) + srt.rf_jitter), int2(0), dimensions - 1);
      float4 motion = texelFetch(srt.rf_motion, at, 0);
      if (motion.x != VELOCITY_INVALID && all(lessThan(abs(motion.xy), float2(0.01f)))) {
        prev = float2(p) + velocity::unpack(motion).xy * span;
      }
    }
    if (clip.w > 0.0f && expected > 0.0f && all(greaterThan(prev, float2(-1.0f))) &&
        all(lessThan(prev, float2(size)))) {
      int2 base = int2(floor(prev));
      float2 f = fract(prev);
      float support = 0.0f;
      float prior_age = 0.0f;
      float3 old = float3(0.0f);
      for (int k = 0; k < 4; k++) {
        int2 offset = int2(k & 1, k >> 1);
        int2 q = base + offset;
        if (any(lessThan(q, int2(0))) || any(greaterThanEqual(q, size))) {
          continue;
        }
        float2 guide = texelFetch(srt.rf_guide, q, 0).xy;
        if (guide.y < 1.0f || abs(guide.x - expected) > max(0.001f, 0.007f * expected)) {
          continue;
        }
        float2 w = 1.0f - abs(f - float2(offset));
        float tap = w.x * w.y;
        support += tap;
        prior_age += tap * guide.y;
        old += tap * texelFetch(srt.rf_previous, q, 0).rgb;
      }
      if (support > 0.55f) {
        float3 c = colorspace::YCoCg_from_scene_linear(cur.rgb);
        float3 h = colorspace::YCoCg_from_scene_linear(old / support);
        float3 lo = c;
        float3 hi = c;
        float3 sum = c;
        float3 moment = c * c;
        float n = 1.0f;
        for (int k = 0; k < 9; k++) {
          if (k == 4) {
            continue;
          }
          int2 q = clamp(p + int2(k % 3, k / 3) - 1, int2(0), size - 1);
          float z = texelFetch(srt.rf_depth, q, 0).x;
          if (abs(z - depth) > 0.012f * depth) {
            continue;
          }
          float3 v = colorspace::YCoCg_from_scene_linear(texelFetch(srt.rf_color, q, 0).rgb);
          lo = min(lo, v);
          hi = max(hi, v);
          sum += v;
          moment += v * v;
          n += 1.0f;
        }
        float3 mean = sum / n;
        float3 sigma = sqrt(max(moment / n - mean * mean, float3(0.0f)));
        float scale = 0.045f + abs(c.x) + abs(h.x);
        float residual = length(h - c) / scale;
        float confidence = (1.0f - smoothstep(0.055f, 0.32f, residual)) * support;
        /* Under a short exposure, reject genuine changes outside the local
         * distribution. Do not treat every noisy shading sample as motion. */
        if (srt.rf_cap > 0.7f) {
          float noise = min(0.20f * scale, 1.2f * sigma.x);
          float difference = max(0.0f, length(h - c) - noise) / scale;
          confidence = (1.0f - smoothstep(0.075f, 0.40f, difference)) * support;
        }
        float3 radius = 1.45f * sigma + 0.008f * scale;
        float3 clipped = clamp(h, min(c, max(lo, mean - radius)), max(c, min(hi, mean + radius)));
        float count = min(6.0f, prior_age / support);
        float weight = confidence * min(srt.rf_cap, count / (1.0f + count));
        /* A noisy low-energy sample is not itself a disocclusion. Estimate
         * change in scene-linear YCoCg units, including local variance. */
        changed = length(h - c) > 0.04f + 0.22f * scale + 0.50f * sigma.x;
        /* Suppress interpolation blur across high-contrast subpixel detail. */
        float contrast = (hi.x - lo.x) / scale;
        if (srt.rf_cap < 0.2f) {
          /* High-contrast interpolation is biased at occluders. Reject even
           * same-depth changes, e.g. painted lines or reflections on a wall. */
          weight *= 1.0f - smoothstep(0.045f, 0.22f, contrast);
        }
        else {
          weight *= 1.0f - (srt.rf_cap > 0.7f ? 0.50f : 0.80f) *
                               smoothstep(0.24f, 0.85f, contrast);
        }
        if (weight > 0.001f && n >= 3.0f) {
          float3 rgb = colorspace::scene_linear_from_YCoCg(mix(c, clipped, weight));
          cur.rgb = clamp(rgb, float3(0.0f), float3(65000.0f));
          age = 1.0f + count * confidence;
        }
      }
    }
  }
  if (srt.rf_probe && changed && (p.x % 4 == 0) && (p.y % 4 == 0)) {
    imageAtomicAdd(srt.rf_stats, int2(0), 1u);
  }
  if (any(isnan(cur)) || any(isinf(cur))) {
    cur = float4(0.0f);
    age = 0.0f;
  }
  if (srt.rf_stage) {
    /* Match the half precision Film history and hand Blender its native RGBA32. */
    srt.rf_packed[p.y * size.x + p.x] = float4(unpackHalf2x16(packHalf2x16(cur.xy)),
                                               unpackHalf2x16(packHalf2x16(cur.zw)));
  }
  imageStore(srt.rf_out, p, cur);
  imageStore(srt.rf_save, p, float4(depth, age, 0.0f, 0.0f));
}

}  // namespace eevee::film

PipelineCompute eevee_film_raster_seed(eevee::film::raster_seed);
PipelineCompute eevee_film_raster_resolve(eevee::film::raster_resolve);

PipelineCompute eevee_film_oidn_combine(eevee::film::oidn_combine_comp);
PipelineCompute eevee_film_dlaa_prep(eevee::film::dlaa_prep_comp);
PipelineCompute eevee_film_dlaa_resolve(eevee::film::dlaa_resolve_comp);

PipelineCompute eevee_hwrt_film_passes(eevee::film::attributes_comp,
                                       eevee::film::FilmConstants{.use_panoramic = false});
PipelineCompute eevee_hwrt_film_passes_panorama(eevee::film::attributes_comp,
                                                eevee::film::FilmConstants{.use_panoramic = true});
PipelineCompute eevee_film_comp(eevee::film::accumulate_comp,
                                eevee::film::FilmConstants{
                                    .use_panoramic = false,
                                });
PipelineCompute eevee_film_comp_panoramic(eevee::film::accumulate_comp,
                                          eevee::film::FilmConstants{
                                              .use_panoramic = true,
                                          });
PipelineGraphic eevee_film_frag(eevee::film::fullscreen_vert,
                                eevee::film::accumulate_or_display_frag,
                                eevee::film::FilmConstants{
                                    .use_panoramic = false,
                                });
PipelineGraphic eevee_film_copy_frag(eevee::film::fullscreen_vert,
                                     eevee::film::display_frag,
                                     eevee::film::FilmConstants{
                                         .use_panoramic = false,
                                     });

PipelineCompute eevee_film_pass_convert_combined(
    eevee::film::pass_convert<eevee::film::ConvertCombined, false>);
PipelineCompute eevee_film_pass_convert_depth(
    eevee::film::pass_convert<eevee::film::ConvertDepth, false>);
PipelineCompute eevee_film_pass_convert_value(
    eevee::film::pass_convert<eevee::film::ConvertValue, true>);
PipelineCompute eevee_film_pass_convert_color(
    eevee::film::pass_convert<eevee::film::ConvertColor, true>);
PipelineCompute eevee_film_pass_convert_cryptomatte(
    eevee::film::pass_convert<eevee::film::ConvertCryptomatte, true>);
