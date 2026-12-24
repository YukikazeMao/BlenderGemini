/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "libocio_processor.hh"

#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "error_handling.hh"

namespace blender::ocio {

OCIO_NAMESPACE::ConstProcessorRcPtr create_ocio_processor(
    const OCIO_NAMESPACE::ConstConfigRcPtr &ocio_config,
    const StringRefNull from_colorspace,
    const StringRefNull to_colorspace)
{
  try {
    OCIO_NAMESPACE::ConstProcessorRcPtr processor = ocio_config->getProcessor(
        from_colorspace.c_str(), to_colorspace.c_str());
    return processor;
  }
  catch (OCIO_NAMESPACE::Exception &exception) {
    report_exception(exception);
  }
  return nullptr;
}

OCIO_NAMESPACE::ConstProcessorRcPtr create_ocio_processor_silent(
    const OCIO_NAMESPACE::ConstConfigRcPtr &ocio_config,
    const StringRefNull from_colorspace,
    const StringRefNull to_colorspace)
{
  try {
    OCIO_NAMESPACE::ConstProcessorRcPtr processor = ocio_config->getProcessor(
        from_colorspace.c_str(), to_colorspace.c_str());
    return processor;
  }
  catch (OCIO_NAMESPACE::Exception &exception) {
    (void)exception;
  }
  return nullptr;
}

OCIO_NAMESPACE::ConstProcessorRcPtr create_ocio_processor_between_configs(
    const OCIO_NAMESPACE::ConstConfigRcPtr &from_config,
    const StringRefNull from_colorspace,
    const OCIO_NAMESPACE::ConstConfigRcPtr &to_config,
    const StringRefNull to_colorspace)
{
  try {
    return OCIO_NAMESPACE::Config::GetProcessorFromConfigs(
        from_config, from_colorspace.c_str(), to_config, to_colorspace.c_str());
  }
  catch (OCIO_NAMESPACE::Exception &exception) {
    (void)exception;
  }
  return nullptr;
}

bool bake_file_transform_lut3d(const StringRefNull filepath,
                                 const int grid_size,
                                 Vector<float> &r_rgba)
{
  if (filepath.is_empty() || grid_size < 2) {
    return false;
  }
  try {
    OCIO_NAMESPACE::ConstConfigRcPtr raw_config = OCIO_NAMESPACE::Config::CreateRaw();
    OCIO_NAMESPACE::FileTransformRcPtr transform = OCIO_NAMESPACE::FileTransform::Create();
    transform->setSrc(filepath.c_str());
    transform->setInterpolation(OCIO_NAMESPACE::INTERP_BEST);

    OCIO_NAMESPACE::ConstProcessorRcPtr processor = raw_config->getProcessor(transform);
    OCIO_NAMESPACE::ConstCPUProcessorRcPtr cpu = processor->getDefaultCPUProcessor();

    const int n = grid_size;
    r_rgba.resize(size_t(n) * n * n * 4);
    const float inv_denom = 1.0f / float(n - 1);

    for (int b = 0; b < n; b++) {
      const float bf = float(b) * inv_denom;
      for (int g = 0; g < n; g++) {
        const float gf = float(g) * inv_denom;
        for (int r = 0; r < n; r++) {
          float rgb[3] = {float(r) * inv_denom, gf, bf};
          cpu->applyRGB(rgb);
          const size_t idx = (size_t(b) * n * n + size_t(g) * n + size_t(r)) * 4;
          r_rgba[idx + 0] = rgb[0];
          r_rgba[idx + 1] = rgb[1];
          r_rgba[idx + 2] = rgb[2];
          r_rgba[idx + 3] = 1.0f;
        }
      }
    }
    return true;
  }
  catch (OCIO_NAMESPACE::Exception &) {
    r_rgba.clear();
    return false;
  }
}

}  // namespace blender::ocio
