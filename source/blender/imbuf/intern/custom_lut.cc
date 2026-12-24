/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup imbuf
 *
 * Unified loader, parser, CPU trilinear evaluator, and GPU 3D texture cache
 * for custom LUT filters (.cube, .3dl, .csp, .spi3d, PNG HaldCLUT & Strip LUTs).
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>

#include "BLI_fileops.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"

#include "BKE_main.hh"

#include "DNA_color_types.h"

#include "GPU_texture.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "OCIO_api.hh"

namespace blender {

CustomLUTData::~CustomLUTData()
{
  if (gpu_tex != nullptr) {
    GPU_texture_free(gpu_tex);
    gpu_tex = nullptr;
  }
}

namespace {

static std::mutex g_custom_lut_mutex;

struct CachedCustomLUT {
  int64_t mtime = -1;
  uint64_t file_size = 0;
  std::shared_ptr<CustomLUTData> data;
};

static Map<std::string, CachedCustomLUT> &custom_lut_cache()
{
  static Map<std::string, CachedCustomLUT> cache;
  return cache;
}

static bool has_image_lut_extension(const char *filepath)
{
  return BLI_path_extension_check_n(filepath,
                                    ".png",
                                    ".exr",
                                    ".tif",
                                    ".tiff",
                                    ".jpg",
                                    ".jpeg",
                                    ".tga",
                                    ".bmp",
                                    ".webp",
                                    nullptr);
}

static void read_imbuf_pixel_srgb(const ImBuf *ibuf, int x, int y_bottom_up, float r_rgb[3])
{
  const int w = ibuf->x;
  const int h = ibuf->y;
  x = std::clamp(x, 0, w - 1);
  y_bottom_up = std::clamp(y_bottom_up, 0, h - 1);
  const size_t idx = (size_t(y_bottom_up) * size_t(w) + size_t(x)) * 4;

  if (const float *fdata = ibuf->float_data()) {
    r_rgb[0] = fdata[idx + 0];
    r_rgb[1] = fdata[idx + 1];
    r_rgb[2] = fdata[idx + 2];
  }
  else if (const uchar *bdata = ibuf->byte_data()) {
    r_rgb[0] = float(bdata[idx + 0]) * (1.0f / 255.0f);
    r_rgb[1] = float(bdata[idx + 1]) * (1.0f / 255.0f);
    r_rgb[2] = float(bdata[idx + 2]) * (1.0f / 255.0f);
  }
  else {
    r_rgb[0] = r_rgb[1] = r_rgb[2] = 0.0f;
  }
}

static bool parse_image_lut(const char *filepath,
                            const int layout_mode,
                            int &r_size,
                            Vector<float> &r_rgba)
{
  ImBuf *ibuf = IMB_load_image_from_filepath(
      filepath, ImBufFlags::ByteData | ImBufFlags::FloatData);
  if (ibuf == nullptr) {
    return false;
  }
  BLI_SCOPED_DEFER([&]() { IMB_freeImBuf(ibuf); });

  const int w = ibuf->x;
  const int h = ibuf->y;
  if (w <= 0 || h <= 0 || (ibuf->byte_data() == nullptr && ibuf->float_data() == nullptr)) {
    return false;
  }

  int detected_layout = layout_mode;
  int n = 0;

  if (detected_layout == CUSTOM_LUT_LAYOUT_AUTO) {
    if (w == h * h && h >= 4 && h <= 128) {
      detected_layout = CUSTOM_LUT_LAYOUT_STRIP_H;
      n = h;
    }
    else if (h == w * w && w >= 4 && w <= 128) {
      detected_layout = CUSTOM_LUT_LAYOUT_STRIP_V;
      n = w;
    }
    else {
      const double approx_n = std::cbrt(double(w) * double(h));
      const int cand = int(std::llround(approx_n));
      if (cand >= 4 && cand <= 256 && size_t(cand) * size_t(cand) * size_t(cand) == size_t(w) * size_t(h)) {
        detected_layout = CUSTOM_LUT_LAYOUT_HALD;
        n = cand;
      }
    }
  }
  else if (detected_layout == CUSTOM_LUT_LAYOUT_STRIP_H) {
    if (w == h * h && h >= 4) {
      n = h;
    }
  }
  else if (detected_layout == CUSTOM_LUT_LAYOUT_STRIP_V) {
    if (h == w * w && w >= 4) {
      n = w;
    }
  }
  else if (detected_layout == CUSTOM_LUT_LAYOUT_HALD) {
    const int cand = int(std::llround(std::cbrt(double(w) * double(h))));
    if (cand >= 4 && cand <= 256 && size_t(cand) * size_t(cand) * size_t(cand) == size_t(w) * size_t(h)) {
      n = cand;
    }
  }

  if (n < 4 || n > 256) {
    return false;
  }

  r_size = n;
  r_rgba.resize(size_t(n) * size_t(n) * size_t(n) * 4);

  for (int b = 0; b < n; b++) {
    for (int g = 0; g < n; g++) {
      for (int r = 0; r < n; r++) {
        int px = 0;
        int py_top = 0;
        if (detected_layout == CUSTOM_LUT_LAYOUT_STRIP_H) {
          px = b * n + r;
          py_top = g;
        }
        else if (detected_layout == CUSTOM_LUT_LAYOUT_STRIP_V) {
          px = r;
          py_top = b * n + g;
        }
        else {
          /* Standard HaldCLUT row-major top-to-bottom scanline order. */
          const int linear_idx = r + n * (g + n * b);
          px = linear_idx % w;
          py_top = linear_idx / w;
        }

        const int py_bottom = (h - 1) - py_top;
        float rgb[3];
        read_imbuf_pixel_srgb(ibuf, px, py_bottom, rgb);

        const size_t dst = (size_t(b) * n * n + size_t(g) * n + size_t(r)) * 4;
        r_rgba[dst + 0] = rgb[0];
        r_rgba[dst + 1] = rgb[1];
        r_rgba[dst + 2] = rgb[2];
        r_rgba[dst + 3] = 1.0f;
      }
    }
  }
  return true;
}

static bool parse_cube_fallback(const char *filepath, int &r_size, Vector<float> &r_rgba)
{
  std::ifstream file(filepath);
  if (!file.is_open()) {
    return false;
  }

  int lut_3d_size = 0;
  int lut_1d_size = 0;
  float domain_min[3] = {0.0f, 0.0f, 0.0f};
  float domain_max[3] = {1.0f, 1.0f, 1.0f};
  Vector<float> raw_triplets;

  std::string line;
  while (std::getline(file, line)) {
    const size_t hash_pos = line.find('#');
    if (hash_pos != std::string::npos) {
      line.resize(hash_pos);
    }
    std::istringstream iss(line);
    std::string token;
    if (!(iss >> token)) {
      continue;
    }

    if (token == "LUT_3D_SIZE") {
      iss >> lut_3d_size;
    }
    else if (token == "LUT_1D_SIZE") {
      iss >> lut_1d_size;
    }
    else if (token == "DOMAIN_MIN") {
      iss >> domain_min[0] >> domain_min[1] >> domain_min[2];
    }
    else if (token == "DOMAIN_MAX") {
      iss >> domain_max[0] >> domain_max[1] >> domain_max[2];
    }
    else if (token == "TITLE" || token == "LUT_1D_INPUT_RANGE" || token == "LUT_3D_INPUT_RANGE") {
      continue;
    }
    else {
      char *endptr = nullptr;
      const float r = std::strtof(token.c_str(), &endptr);
      float g = 0.0f;
      float b = 0.0f;
      if (endptr != token.c_str() && (iss >> g >> b)) {
        raw_triplets.append(r);
        raw_triplets.append(g);
        raw_triplets.append(b);
      }
    }
  }

  if (lut_3d_size >= 2 &&
      size_t(lut_3d_size) * size_t(lut_3d_size) * size_t(lut_3d_size) * 3 == raw_triplets.size())
  {
    r_size = lut_3d_size;
    const size_t count = size_t(lut_3d_size) * size_t(lut_3d_size) * size_t(lut_3d_size);
    r_rgba.resize(count * 4);
    for (size_t i = 0; i < count; i++) {
      r_rgba[i * 4 + 0] = raw_triplets[i * 3 + 0];
      r_rgba[i * 4 + 1] = raw_triplets[i * 3 + 1];
      r_rgba[i * 4 + 2] = raw_triplets[i * 3 + 2];
      r_rgba[i * 4 + 3] = 1.0f;
    }
    return true;
  }

  if (lut_1d_size >= 2 && size_t(lut_1d_size) * 3 == raw_triplets.size()) {
    const int n = 33;
    r_size = n;
    r_rgba.resize(size_t(n) * size_t(n) * size_t(n) * 4);
    auto sample_1d = [&](float v, int ch) -> float {
      const float span = std::max(domain_max[ch] - domain_min[ch], 1e-6f);
      const float t = std::clamp((v - domain_min[ch]) / span, 0.0f, 1.0f) * float(lut_1d_size - 1);
      const int i0 = std::clamp(int(std::floor(t)), 0, lut_1d_size - 1);
      const int i1 = std::min(i0 + 1, lut_1d_size - 1);
      const float f = t - float(i0);
      return math::interpolate(raw_triplets[size_t(i0) * 3 + ch],
                               raw_triplets[size_t(i1) * 3 + ch],
                               f);
    };
    const float inv = 1.0f / float(n - 1);
    for (int b = 0; b < n; b++) {
      const float vb = sample_1d(float(b) * inv, 2);
      for (int g = 0; g < n; g++) {
        const float vg = sample_1d(float(g) * inv, 1);
        for (int r = 0; r < n; r++) {
          const float vr = sample_1d(float(r) * inv, 0);
          const size_t idx = (size_t(b) * n * n + size_t(g) * n + size_t(r)) * 4;
          r_rgba[idx + 0] = vr;
          r_rgba[idx + 1] = vg;
          r_rgba[idx + 2] = vb;
          r_rgba[idx + 3] = 1.0f;
        }
      }
    }
    return true;
  }

  return false;
}

static void eval_lut_trilinear(const CustomLUTData &lut, const float in[3], float out[3])
{
  const int n = lut.size;
  const float scale = float(n - 1);
  const float rx = std::clamp(in[0], 0.0f, 1.0f) * scale;
  const float ry = std::clamp(in[1], 0.0f, 1.0f) * scale;
  const float rz = std::clamp(in[2], 0.0f, 1.0f) * scale;

  const int x0 = std::clamp(int(std::floor(rx)), 0, n - 1);
  const int y0 = std::clamp(int(std::floor(ry)), 0, n - 1);
  const int z0 = std::clamp(int(std::floor(rz)), 0, n - 1);
  const int x1 = std::min(x0 + 1, n - 1);
  const int y1 = std::min(y0 + 1, n - 1);
  const int z1 = std::min(z0 + 1, n - 1);

  const float fx = rx - float(x0);
  const float fy = ry - float(y0);
  const float fz = rz - float(z0);

  auto at = [&](int x, int y, int z, int c) -> float {
    return lut.rgba[(size_t(z) * n * n + size_t(y) * n + size_t(x)) * 4 + c];
  };

  for (int c = 0; c < 3; c++) {
    const float c000 = at(x0, y0, z0, c);
    const float c100 = at(x1, y0, z0, c);
    const float c010 = at(x0, y1, z0, c);
    const float c110 = at(x1, y1, z0, c);
    const float c001 = at(x0, y0, z1, c);
    const float c101 = at(x1, y0, z1, c);
    const float c011 = at(x0, y1, z1, c);
    const float c111 = at(x1, y1, z1, c);

    const float c00 = c000 + (c100 - c000) * fx;
    const float c10 = c010 + (c110 - c010) * fx;
    const float c01 = c001 + (c101 - c001) * fx;
    const float c11 = c011 + (c111 - c011) * fx;

    const float c0 = c00 + (c10 - c00) * fy;
    const float c1 = c01 + (c11 - c01) * fy;

    out[c] = c0 + (c1 - c0) * fz;
  }
}

}  // namespace

std::shared_ptr<const CustomLUTData> IMB_custom_lut_load(const char *filepath,
                                                         const int layout_mode)
{
  if (filepath == nullptr || filepath[0] == '\0') {
    return nullptr;
  }

  char abs_path[FILE_MAX];
  STRNCPY(abs_path, filepath);
  if (BLI_path_is_rel(abs_path)) {
    const char *base_path = BKE_main_blendfile_path_from_global();
    if (base_path != nullptr && base_path[0] != '\0') {
      BLI_path_abs(abs_path, base_path);
    }
  }

  BLI_stat_t st = {};
  if (BLI_stat(abs_path, &st) != 0) {
    return nullptr;
  }

  const std::string cache_key = std::string(abs_path) + "#" + std::to_string(layout_mode);

  std::lock_guard<std::mutex> lock(g_custom_lut_mutex);
  if (CachedCustomLUT *existing = custom_lut_cache().lookup_ptr(cache_key)) {
    if (existing->mtime == int64_t(st.st_mtime) && existing->file_size == uint64_t(st.st_size)) {
      return existing->data;
    }
  }

  auto data = std::make_shared<CustomLUTData>();
  bool loaded = false;

  if (has_image_lut_extension(abs_path)) {
    loaded = parse_image_lut(abs_path, layout_mode, data->size, data->rgba);
  }
  else {
    constexpr int ocio_grid_size = 33;
    if (ocio::bake_file_transform_lut3d(abs_path, ocio_grid_size, data->rgba)) {
      data->size = ocio_grid_size;
      loaded = true;
    }
    else {
      loaded = parse_cube_fallback(abs_path, data->size, data->rgba);
    }
  }

  if (!loaded || data->size < 2) {
    return nullptr;
  }

  CachedCustomLUT entry;
  entry.mtime = int64_t(st.st_mtime);
  entry.file_size = uint64_t(st.st_size);
  entry.data = data;
  custom_lut_cache().add_overwrite(cache_key, std::move(entry));
  return data;
}

gpu::Texture *IMB_custom_lut_gpu_texture_get(const CustomLUTData *lut)
{
  if (lut == nullptr || lut->size < 2 || lut->rgba.is_empty()) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(g_custom_lut_mutex);
  if (lut->gpu_tex == nullptr) {
    lut->gpu_tex = GPU_texture_create_3d("custom_lut_3d",
                                         lut->size,
                                         lut->size,
                                         lut->size,
                                         1,
                                         gpu::TextureFormat::SFLOAT_16_16_16_16,
                                         GPU_TEXTURE_USAGE_SHADER_READ,
                                         lut->rgba.data());
    if (lut->gpu_tex != nullptr) {
      GPU_texture_filter_mode(lut->gpu_tex, true);
      GPU_texture_extend_mode(lut->gpu_tex, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    }
  }
  return lut->gpu_tex;
}

void IMB_custom_lut_apply_pixel(const CustomLUTData *lut, float rgb[3], const float intensity)
{
  if (lut == nullptr || lut->size < 2 || intensity <= 0.0f) {
    return;
  }
  float graded[3];
  eval_lut_trilinear(*lut, rgb, graded);
  const float fac = std::clamp(intensity, 0.0f, 1.0f);
  rgb[0] = rgb[0] + (graded[0] - rgb[0]) * fac;
  rgb[1] = rgb[1] + (graded[1] - rgb[1]) * fac;
  rgb[2] = rgb[2] + (graded[2] - rgb[2]) * fac;
}

void IMB_custom_lut_apply_buffer(const CustomLUTData *lut,
                                 float *buffer,
                                 const int width,
                                 const int height,
                                 const int channels,
                                 const float intensity)
{
  if (lut == nullptr || lut->size < 2 || buffer == nullptr || channels < 3 || intensity <= 0.0f) {
    return;
  }
  const float fac = std::clamp(intensity, 0.0f, 1.0f);
  const size_t pixel_count = size_t(width) * size_t(height);
  threading::parallel_for(IndexRange(pixel_count), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      float *px = buffer + size_t(i) * size_t(channels);
      float graded[3];
      eval_lut_trilinear(*lut, px, graded);
      px[0] = px[0] + (graded[0] - px[0]) * fac;
      px[1] = px[1] + (graded[1] - px[1]) * fac;
      px[2] = px[2] + (graded[2] - px[2]) * fac;
    }
  });
}

void IMB_custom_lut_exit()
{
  std::lock_guard<std::mutex> lock(g_custom_lut_mutex);
  custom_lut_cache().clear();
}

}  // namespace blender
