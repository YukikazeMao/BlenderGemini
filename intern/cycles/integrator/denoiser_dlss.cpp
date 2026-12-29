/* SPDX-FileCopyrightText: 2025 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_DLSS

#  include "integrator/denoiser_dlss.h"
#  include "integrator/pass_accessor_gpu.h"

#  include "device/cuda/device_impl.h"

#  include "util/path.h"
#  include "util/tbb.h"
#  include "util/vector.h"

#  define NVSDK_NGX_HEADER_ONLY
#  define NGXProgressCallbackHelper CyclesNGXProgressCallbackHelper
#  include <nvsdk_ngx.h>
#  undef NGXProgressCallbackHelper
#  include <nvsdk_ngx_defs.h>
#  include <nvsdk_ngx_defs_dlssd.h>

CCL_NAMESPACE_BEGIN

/* Application ID for Blender from NVIDIA. */
static const int NGX_APPLICATION_ID = 100334311;

static PassType get_actual_display_pass_type(const BufferParams &buffer_params)
{
  return buffer_params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED)->type;
}

void DLSSDenoiser::CUDATexture::init(Device *device, int width, int height, int num_components)
{
  CUDA_ARRAY_DESCRIPTOR desc = {};
  desc.Width = width;
  desc.Height = height;
  desc.Format = CU_AD_FORMAT_FLOAT;
  desc.NumChannels = num_components;

  cuda_device_assert(device, cuArrayCreate((CUarray *)&array, &desc));

  CUDA_TEXTURE_DESC tex_desc = {};
  tex_desc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
  tex_desc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
  tex_desc.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
  tex_desc.flags = CU_TRSF_NORMALIZED_COORDINATES;

  CUDA_RESOURCE_DESC res_desc = {};
  res_desc.resType = CU_RESOURCE_TYPE_ARRAY;
  res_desc.res.array.hArray = (CUarray)array;

  cuda_device_assert(
      device, cuTexObjectCreate((CUtexObject *)&texture_handle, &res_desc, &tex_desc, nullptr));
  cuda_device_assert(device, cuSurfObjectCreate((CUsurfObject *)&surface_handle, &res_desc));
}
void DLSSDenoiser::CUDATexture::destroy()
{
  cuSurfObjectDestroy((CUsurfObject)surface_handle);
  surface_handle = 0;
  cuTexObjectDestroy((CUtexObject)texture_handle);
  texture_handle = 0;

  cuArrayDestroy((CUarray)array);
  array = 0;
}

DLSSDenoiser::DLSSDenoiser(Device *denoiser_device, const DenoiseParams &params)
    : DenoiserGPU(denoiser_device, params)
{
  CUDADevice *const cuda_device = static_cast<CUDADevice *>(denoiser_device_);
  const CUDAContextScope scope(cuda_device);

  /* Path to optionally search for features, in addition to the executable directory and driver. */
  const wstring app_path = string_to_wstring(path_get());
  /* Path to write NGX logs to. */
  const wstring app_data_path = string_to_wstring(path_cache_get());

  const wchar_t *const app_paths[] = {app_path.c_str()};

  NVSDK_NGX_FeatureCommonInfo feature_info = {};
  feature_info.PathListInfo.Path = app_paths;
  feature_info.PathListInfo.Length = 1;
  feature_info.LoggingInfo.LoggingCallback =
      [](const char *message, NVSDK_NGX_Logging_Level loggingLevel, NVSDK_NGX_Feature) {
        switch (loggingLevel) {
          case NVSDK_NGX_LOGGING_LEVEL_OFF:
          case NVSDK_NGX_LOGGING_LEVEL_NUM:
            assert(false);
            break;
          case NVSDK_NGX_LOGGING_LEVEL_ON:
            LOG_INFO << message;
            break;
          case NVSDK_NGX_LOGGING_LEVEL_VERBOSE:
            LOG_INFO << message;
            break;
        }
      };
  feature_info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;

  /* Create a fixed handle for this particular CUDA context and queue combination, since NGX uses
   * it for lookup internally. */
  ngx_device_ = new NVSDK_NGX_CUDADevice{
      cuda_device->cuContext, static_cast<CUDADeviceQueue *>(denoiser_queue_.get())->stream()};

  const NVSDK_NGX_Result result = NVSDK_NGX_CUDA_Init1(
      NGX_APPLICATION_ID, app_data_path.c_str(), ngx_device_, &feature_info);

  if (result == NVSDK_NGX_Result_FAIL_FeatureNotSupported) {
    delete ngx_device_;
    ngx_device_ = nullptr;
    set_error("Failed to load NGX driver");
  }
  else if (NVSDK_NGX_FAILED(result)) {
    set_error("Failed to initialize NGX driver");
  }
}

DLSSDenoiser::~DLSSDenoiser()
{
  CUDADevice *const cuda_device = static_cast<CUDADevice *>(denoiser_device_);
  const CUDAContextScope scope(cuda_device);

  tex_color_.destroy();
  tex_depth_.destroy();
  tex_diffuse_albedo_.destroy();
  tex_specular_albedo_.destroy();
  tex_normal_roughness_.destroy();
  tex_motion_.destroy();
  tex_specular_motion_.destroy();
  tex_output_.destroy();

  if (ngx_device_ == nullptr) {
    return;
  }

  if (handle_ != nullptr) {
    NVSDK_NGX_CUDA_ReleaseFeature(handle_);
  }

  const NVSDK_NGX_Result result = NVSDK_NGX_CUDA_Shutdown1(ngx_device_);

  if (NVSDK_NGX_FAILED(result)) {
    set_error("Failed to shutdown NGX driver");
  }

  delete ngx_device_;
}

bool DLSSDenoiser::is_device_supported(const DeviceInfo &device)
{
  if (device.type != DEVICE_CUDA && device.type != DEVICE_OPTIX) {
    return false;
  }

  /* 'NVSDK_NGX_CUDA_GetFeatureRequirements' is an expensive call, so cache the result (since
   * 'is_device_supported' is called a lot). */
  static ccl::map<int, NVSDK_NGX_Feature_Support_Result> supported_cache;
  if (const auto it = supported_cache.find(device.num); it != supported_cache.end()) {
    return it->second == NVSDK_NGX_FeatureSupportResult_Supported;
  }

  /* Path to write NGX logs to. */
  const wstring app_data_path = string_to_wstring(path_cache_get());

  CUdevice cuDevice = 0;
  cuDeviceGet(&cuDevice, device.num);

  /* Query driver whether the DLSS-RR feature is supported on this particular device. */
  NVSDK_NGX_FeatureDiscoveryInfo discovery_info = {};
  discovery_info.SDKVersion = NVSDK_NGX_Version_API;
  discovery_info.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
  discovery_info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Application_Id;
  discovery_info.Identifier.v.ApplicationId = NGX_APPLICATION_ID;
  discovery_info.ApplicationDataPath = app_data_path.c_str();

  NVSDK_NGX_FeatureRequirement requirement = {NVSDK_NGX_FeatureSupportResult_Supported};

  const NVSDK_NGX_Result result = NVSDK_NGX_CUDA_GetFeatureRequirements(
      cuDevice, &discovery_info, &requirement);

  if (NVSDK_NGX_SUCCEED(result)) {
    supported_cache.emplace(device.num, requirement.FeatureSupported);
    return requirement.FeatureSupported == NVSDK_NGX_FeatureSupportResult_Supported;
  }
  else {
    return false;
  }
}

bool DLSSDenoiser::denoise_create_if_needed(DenoiseContext &context)
{
  const bool recreate_denoiser = last_width_ != context.denoised_buffer_params.width ||
                                 last_height_ != context.denoised_buffer_params.height ||
                                 last_upscale_factor_ != context.denoise_params.upscale_factor;
  if (handle_ != nullptr && !recreate_denoiser) {
    return true;
  }

  CUDADevice *const cuda_device = static_cast<CUDADevice *>(denoiser_device_);
  const CUDAContextScope scope(cuda_device);

  if (handle_ != nullptr) {
    denoiser_queue_->synchronize();

    NVSDK_NGX_CUDA_ReleaseFeature(handle_);
    handle_ = nullptr;
  }

  tex_color_.destroy();
  tex_depth_.destroy();
  tex_diffuse_albedo_.destroy();
  tex_specular_albedo_.destroy();
  tex_normal_roughness_.destroy();
  tex_motion_.destroy();
  tex_specular_motion_.destroy();
  tex_output_.destroy();

  /* Feature creation fails below these dimensions.
   * Avoid hard error that stops rendering and only disable denoising for very small viewports. */
  if (context.denoised_buffer_params.width < 32 || context.denoised_buffer_params.height < 32) {
    last_width_ = 0;
    last_height_ = 0;
    return false;
  }

  NVSDK_NGX_Parameter *params = nullptr;
  if (NVSDK_NGX_FAILED(NVSDK_NGX_CUDA_AllocateParameters(&params))) {
    return false;
  }

  /* Input params (with resolution divider applied). */
  params->Set(NVSDK_NGX_Parameter_Width, context.buffer_params.width);
  params->Set(NVSDK_NGX_Parameter_Height, context.buffer_params.height);
  /* Output params. */
  params->Set(NVSDK_NGX_Parameter_OutWidth, context.denoised_buffer_params.width);
  params->Set(NVSDK_NGX_Parameter_OutHeight, context.denoised_buffer_params.height);

  /* Usually the DLSS quality mode is set first and then DLSS should be queried for the optimal
   * upscale factor to go along with it. In Cycles the upscale factor is already determined before
   * the denoiser is initialized though, so we do it backwards and instead try to find a
   * reasonable quality mode to match the denoiser settings here. */
  NVSDK_NGX_PerfQuality_Value perf_quality_value = NVSDK_NGX_PerfQuality_Value_DLAA;
  if (context.denoise_params.upscale_factor > 1) {
    switch (context.denoise_params.quality) {
      default:
      case DENOISER_QUALITY_HIGH:
        perf_quality_value = NVSDK_NGX_PerfQuality_Value_MaxQuality;
        break;
      case DENOISER_QUALITY_BALANCED:
        perf_quality_value = NVSDK_NGX_PerfQuality_Value_Balanced;
        break;
      case DENOISER_QUALITY_FAST:
        perf_quality_value = NVSDK_NGX_PerfQuality_Value_MaxPerf;
        if (context.denoise_params.upscale_factor >= 3) {
          perf_quality_value = NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        }
        break;
    }
  }
  params->Set(NVSDK_NGX_Parameter_PerfQualityValue, perf_quality_value);

  params->Set(NVSDK_NGX_Parameter_DLSS_Denoise_Mode, NVSDK_NGX_DLSS_Denoise_Mode_DLUnified);
  params->Set(NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags,
              NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure |
                  NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                  NVSDK_NGX_DLSS_Feature_Flags_AlphaUpscaling);
  params->Set(NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects, 0);
  params->Set(NVSDK_NGX_Parameter_Use_HW_Depth, NVSDK_NGX_DLSS_Depth_Type_Linear);
  /* Normals and roughness are packed into one texture in 'denoise_filter_guiding_preprocess'. */
  params->Set(NVSDK_NGX_Parameter_DLSS_Roughness_Mode, NVSDK_NGX_DLSS_Roughness_Mode_Packed);

  /* Prefer latest transformer Ray Reconstruction preset for better highlight and DoF fidelity. */
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
              NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
              NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
              NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
              NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
  params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
              NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);

  /* Free internal resources immediately on release instead of doing delayed destruction. This is
   * safe to do since the denoiser queue is synchronized before release above. */
  params->Set(NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);

  const NVSDK_NGX_Result result = NVSDK_NGX_CUDA_CreateFeature1(
      ngx_device_, NVSDK_NGX_Feature_RayReconstruction, params, &handle_);

  NVSDK_NGX_CUDA_DestroyParameters(params);

  if (NVSDK_NGX_FAILED(result)) {
    set_error("Failed to create DLSS instance");
    return false;
  }

  /* DLSS requires inputs and outputs in separate CUDA textures/surfaces, while Cycles stores them
   * in an interleaved buffer, so need to create these temporary textures and convert between the
   * two storage variants (in 'denoise_filter_color_preprocess',
   * 'denoise_filter_guiding_preprocess' and 'denoise_filter_color_postprocess'). */
  tex_color_.init(cuda_device, context.buffer_params.width, context.buffer_params.height, 4);
  tex_depth_.init(cuda_device, context.buffer_params.width, context.buffer_params.height, 1);
  tex_diffuse_albedo_.init(
      cuda_device, context.buffer_params.width, context.buffer_params.height, 4);
  tex_specular_albedo_.init(
      cuda_device, context.buffer_params.width, context.buffer_params.height, 4);
  tex_normal_roughness_.init(
      cuda_device, context.buffer_params.width, context.buffer_params.height, 4);
  tex_motion_.init(cuda_device, context.buffer_params.width, context.buffer_params.height, 2);
  tex_specular_motion_.init(
      cuda_device, context.buffer_params.width, context.buffer_params.height, 2);

  tex_output_.init(
      cuda_device, context.denoised_buffer_params.width, context.denoised_buffer_params.height, 4);

  last_width_ = context.denoised_buffer_params.width;
  last_height_ = context.denoised_buffer_params.height;
  last_upscale_factor_ = context.denoise_params.upscale_factor;
  need_reset_ = true;

  return !cuda_device->have_error();
}

bool DLSSDenoiser::denoise_configure_if_needed(DenoiseContext & /*context*/)
{
  return true;
}

bool DLSSDenoiser::denoise_filter_color_preprocess(const DenoiseContext &context,
                                                   const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return DenoiserGPU::denoise_filter_color_preprocess(context, pass);
  }

  /* Input params (with resolution divider applied). */
  const BufferParams &buffer_params = context.buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  const DeviceKernelArguments args(&tex_color_.surface_handle,
                                   &context.render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &pass.denoised_offset,
                                   &pass.num_components);

  return denoiser_queue_->enqueue(
      DEVICE_KERNEL_FILTER_COLOR_PREPROCESS_TO_SURFACE, work_size, args);
}
bool DLSSDenoiser::denoise_filter_color_postprocess(const DenoiseContext &context,
                                                    const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return DenoiserGPU::denoise_filter_color_postprocess(context, pass);
  }

  /* Output params. */
  const BufferParams &buffer_params = context.denoised_buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  const DeviceKernelArguments args(&tex_output_.surface_handle,
                                   &context.render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &context.num_samples,
                                   &pass.noisy_offset,
                                   &pass.denoised_offset,
                                   &context.pass_sample_count,
                                   &pass.num_components,
                                   &params_.upscale_factor);

  return denoiser_queue_->enqueue(
      DEVICE_KERNEL_FILTER_COLOR_POSTPROCESS_FROM_SURFACE, work_size, args);
}

bool DLSSDenoiser::denoise_filter_guiding_preprocess(DenoiseContext &context)
{
  const BufferParams &buffer_params = context.buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  const int pass_depth = context.buffer_params.get_pass_offset(PASS_DENOISING_DEPTH);
  const int pass_specular_albedo = context.buffer_params.get_pass_offset(
      PASS_DENOISING_SPECULAR_ALBEDO);
  const int pass_roughness = context.buffer_params.get_pass_offset(PASS_DENOISING_ROUGHNESS);
  const int pass_backward_motion = context.buffer_params.get_pass_offset(
      PASS_DENOISING_BACKWARD_MOTION);
  const int pass_specular_motion = context.buffer_params.get_pass_offset(
      PASS_DENOISING_SPECULAR_MOTION);

  const DeviceKernelArguments args(&tex_depth_.surface_handle,
                                   &tex_diffuse_albedo_.surface_handle,
                                   &tex_specular_albedo_.surface_handle,
                                   &tex_normal_roughness_.surface_handle,
                                   &tex_motion_.surface_handle,
                                   &tex_specular_motion_.surface_handle,
                                   &context.render_buffers->buffer.device_pointer,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &context.pass_sample_count,
                                   &pass_depth,
                                   &context.pass_denoising_albedo,
                                   &pass_specular_albedo,
                                   &context.pass_denoising_normal,
                                   &pass_roughness,
                                   &pass_backward_motion,
                                   &pass_specular_motion,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &context.num_samples);

  return denoiser_queue_->enqueue(
      DEVICE_KERNEL_FILTER_GUIDING_PREPROCESS_TO_SURFACE, work_size, args);
}

static bool copy_array_to_host(
    void *array_handle, void *dst, const int width, const int height, const int num_components)
{
  CUDA_MEMCPY2D copy = {};
  copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
  copy.srcArray = (CUarray)array_handle;
  copy.dstMemoryType = CU_MEMORYTYPE_HOST;
  copy.dstHost = dst;
  copy.dstPitch = size_t(width) * num_components * sizeof(float);
  copy.WidthInBytes = size_t(width) * num_components * sizeof(float);
  copy.Height = height;
  return cuMemcpy2D(&copy) == CUDA_SUCCESS;
}

static bool copy_host_to_array(
    const void *src, void *array_handle, const int width, const int height, const int num_components)
{
  CUDA_MEMCPY2D copy = {};
  copy.srcMemoryType = CU_MEMORYTYPE_HOST;
  copy.srcHost = src;
  copy.srcPitch = size_t(width) * num_components * sizeof(float);
  copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  copy.dstArray = (CUarray)array_handle;
  copy.WidthInBytes = size_t(width) * num_components * sizeof(float);
  copy.Height = height;
  return cuMemcpy2D(&copy) == CUDA_SUCCESS;
}

bool DLSSDenoiser::denoise_run(const DenoiseContext &context, const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return true;
  }

  NVSDK_NGX_Parameter *params = nullptr;
  if (NVSDK_NGX_FAILED(NVSDK_NGX_CUDA_AllocateParameters(&params))) {
    return false;
  }

  CUDADevice *const cuda_device = static_cast<CUDADevice *>(denoiser_device_);
  const CUDAContextScope scope(cuda_device);

  /* Under Depth of Field (aperture > 0), out-of-focus bokeh regions have noisy per-ray
   * depth/albedo/normal speckles and sparse high-energy highlight hits that DLSS-RR treats as
   * sharp G-buffer edges and isolated fireflies (destroying bokeh energy and shape).
   * Apply a depth-guarded, energy-conserving CoC-bounded pre-gather and neutral guiding blend
   * strictly on out-of-focus pixels while leaving in-focus regions completely untouched. */
  if (context.denoise_params.use_dof && context.denoise_params.dof_coc_scale > 0.0f &&
      context.denoise_params.dof_focal_distance > 0.0f)
  {
    const int w = context.buffer_params.width;
    const int h = context.buffer_params.height;
    const size_t npix = size_t(w) * size_t(h);
    const float focal_dist = context.denoise_params.dof_focal_distance;
    const float coc_px_scale = context.denoise_params.dof_coc_scale * float(max(w, h));
    const int max_r = (context.num_samples >= 256) ? 1 : ((context.num_samples >= 64) ? 2 : 3);

    denoiser_queue_->synchronize();

    vector<float> color_in(npix * 4);
    vector<float> color_out(npix * 4);
    vector<float> depth_in(npix);
    vector<float> depth_out(npix);
    vector<float> diff_albedo(npix * 4);
    vector<float> spec_albedo(npix * 4);
    vector<float> normal_rough(npix * 4);
    vector<float> motion(npix * 2);
    vector<float> spec_motion(npix * 2);

    const bool ok =
        copy_array_to_host(tex_color_.array, color_in.data(), w, h, 4) &&
        copy_array_to_host(tex_depth_.array, depth_in.data(), w, h, 1) &&
        copy_array_to_host(tex_diffuse_albedo_.array, diff_albedo.data(), w, h, 4) &&
        copy_array_to_host(tex_specular_albedo_.array, spec_albedo.data(), w, h, 4) &&
        copy_array_to_host(tex_normal_roughness_.array, normal_rough.data(), w, h, 4) &&
        copy_array_to_host(tex_motion_.array, motion.data(), w, h, 2) &&
        copy_array_to_host(tex_specular_motion_.array, spec_motion.data(), w, h, 2);

    if (ok) {
      vector<float> coc_buf(npix);
      parallel_for(0, h, [&](const int y) {
        const size_t row = size_t(y) * size_t(w);
        for (int x = 0; x < w; x++) {
          const float d = max(depth_in[row + x], 1e-4f);
          coc_buf[row + x] = coc_px_scale * fabsf(d - focal_dist) / d;
        }
      });

      parallel_for(0, h, [&](const int y) {
        const size_t row = size_t(y) * size_t(w);
        for (int x = 0; x < w; x++) {
          const size_t idx = row + x;
          const size_t idx4 = idx * 4;
          const size_t idx2 = idx * 2;
          const float d_c = max(depth_in[idx], 1e-4f);
          const float coc_c = coc_buf[idx];

          /* 1. Energy-conserving CoC-bounded color gather strictly on out-of-focus pixels. */
          float c0 = color_in[idx4 + 0];
          float c1 = color_in[idx4 + 1];
          float c2 = color_in[idx4 + 2];
          float c3 = color_in[idx4 + 3];
          if (coc_c > 1.5f) {
            const int r = clamp(int(floorf(coc_c * 0.25f)), 1, max_r);
            const int r_sq = r * r;
            const bool center_bg = (d_c >= focal_dist);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, w_sum = 0.0f;
            const int y0 = max(0, y - r);
            const int y1 = min(h - 1, y + r);
            const int x0 = max(0, x - r);
            const int x1 = min(w - 1, x + r);
            for (int ny = y0; ny <= y1; ny++) {
              const int dy = ny - y;
              const size_t nrow = size_t(ny) * size_t(w);
              for (int nx = x0; nx <= x1; nx++) {
                const int dx = nx - x;
                const int dist_sq = dx * dx + dy * dy;
                if (dist_sq > r_sq) {
                  continue;
                }
                const size_t nidx = nrow + nx;
                if (coc_buf[nidx] <= 1.5f) {
                  continue;
                }
                const bool neighbor_bg = (depth_in[nidx] >= focal_dist);
                if (neighbor_bg != center_bg) {
                  continue;
                }
                const float wt = 1.0f - 0.45f * (float(dist_sq) / float(r_sq + 1));
                const size_t nidx4 = nidx * 4;
                s0 += color_in[nidx4 + 0] * wt;
                s1 += color_in[nidx4 + 1] * wt;
                s2 += color_in[nidx4 + 2] * wt;
                s3 += color_in[nidx4 + 3] * wt;
                w_sum += wt;
              }
            }
            if (w_sum > 0.0f) {
              const float inv_w = 1.0f / w_sum;
              const float blend = clamp((coc_c - 1.5f) / 2.5f, 0.0f, 1.0f);
              c0 = mix(c0, s0 * inv_w, blend);
              c1 = mix(c1, s1 * inv_w, blend);
              c2 = mix(c2, s2 * inv_w, blend);
              c3 = mix(c3, s3 * inv_w, blend);
            }
          }
          color_out[idx4 + 0] = c0;
          color_out[idx4 + 1] = c1;
          color_out[idx4 + 2] = c2;
          color_out[idx4 + 3] = c3;

          /* 2. Guiding pass neutralization on out-of-focus pixels + normal renormalization. */
          const float dof_blur = clamp((coc_c - 1.0f) / 3.0f, 0.0f, 1.0f);

          float d_out = depth_in[idx];
          if (dof_blur > 0.0f) {
            const float smooth_d = (d_c >= focal_dist) ? (focal_dist * 4.0f) : (focal_dist * 0.25f);
            d_out = mix(d_out, smooth_d, dof_blur);
          }
          depth_out[idx] = d_out;

          if (dof_blur > 0.0f) {
            diff_albedo[idx4 + 0] = mix(diff_albedo[idx4 + 0], 0.5f, dof_blur);
            diff_albedo[idx4 + 1] = mix(diff_albedo[idx4 + 1], 0.5f, dof_blur);
            diff_albedo[idx4 + 2] = mix(diff_albedo[idx4 + 2], 0.5f, dof_blur);

            const float keep = 1.0f - dof_blur;
            spec_albedo[idx4 + 0] *= keep;
            spec_albedo[idx4 + 1] *= keep;
            spec_albedo[idx4 + 2] *= keep;

            motion[idx2 + 0] *= keep;
            motion[idx2 + 1] *= keep;
            spec_motion[idx2 + 0] *= keep;
            spec_motion[idx2 + 1] *= keep;
          }

          float nx = normal_rough[idx4 + 0];
          float ny = normal_rough[idx4 + 1];
          float nz = normal_rough[idx4 + 2];
          float rough = clamp(normal_rough[idx4 + 3], 0.0f, 1.0f);
          const float n_len_sq = nx * nx + ny * ny + nz * nz;
          if (n_len_sq > 1e-8f) {
            const float inv_len = 1.0f / sqrtf(n_len_sq);
            nx *= inv_len;
            ny *= inv_len;
            nz *= inv_len;
          }
          else {
            nx = 0.0f;
            ny = 0.0f;
            nz = -1.0f;
            rough = 1.0f;
          }
          if (dof_blur > 0.0f) {
            nx = mix(nx, 0.0f, dof_blur);
            ny = mix(ny, 0.0f, dof_blur);
            nz = mix(nz, -1.0f, dof_blur);
            const float b_len_sq = nx * nx + ny * ny + nz * nz;
            if (b_len_sq > 1e-8f) {
              const float inv_len = 1.0f / sqrtf(b_len_sq);
              nx *= inv_len;
              ny *= inv_len;
              nz *= inv_len;
            }
            else {
              nx = 0.0f;
              ny = 0.0f;
              nz = -1.0f;
            }
            rough = mix(rough, 1.0f, dof_blur);
          }
          normal_rough[idx4 + 0] = nx;
          normal_rough[idx4 + 1] = ny;
          normal_rough[idx4 + 2] = nz;
          normal_rough[idx4 + 3] = rough;
        }
      });

      copy_host_to_array(color_out.data(), tex_color_.array, w, h, 4);
      copy_host_to_array(depth_out.data(), tex_depth_.array, w, h, 1);
      copy_host_to_array(diff_albedo.data(), tex_diffuse_albedo_.array, w, h, 4);
      copy_host_to_array(spec_albedo.data(), tex_specular_albedo_.array, w, h, 4);
      copy_host_to_array(normal_rough.data(), tex_normal_roughness_.array, w, h, 4);
      copy_host_to_array(motion.data(), tex_motion_.array, w, h, 2);
      copy_host_to_array(spec_motion.data(), tex_specular_motion_.array, w, h, 2);
    }
  }

  const bool has_valid_jitter = (context.pixel_jitter.x != FLT_MAX &&
                                 context.pixel_jitter.y != FLT_MAX);
  const bool reset_history = need_reset_ || !has_valid_jitter || context.num_samples > 1 ||
                             context.denoise_params.use_dof;
  params->Set(NVSDK_NGX_Parameter_Reset, reset_history ? 1 : 0);
  need_reset_ = false;

  params->Set(NVSDK_NGX_Parameter_Jitter_Offset_X,
              has_valid_jitter ? context.pixel_jitter.x : 0.0f);
  params->Set(NVSDK_NGX_Parameter_Jitter_Offset_Y,
              has_valid_jitter ? context.pixel_jitter.y : 0.0f);

  params->Set(NVSDK_NGX_Parameter_Color, &tex_color_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_Depth, &tex_depth_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_DiffuseAlbedo, &tex_diffuse_albedo_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_SpecularAlbedo, &tex_specular_albedo_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_GBuffer_Normals, &tex_normal_roughness_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_GBuffer_Roughness, &tex_normal_roughness_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_MotionVectors, &tex_motion_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_GBuffer_SpecularMvec, &tex_specular_motion_.texture_handle);
  params->Set(NVSDK_NGX_Parameter_Output, &tex_output_.surface_handle);

  params->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width,
              context.buffer_params.width);
  params->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height,
              context.buffer_params.height);

  params->Set(NVSDK_NGX_Parameter_DLSS_Indicator_Invert_Y_Axis, 1);

  const NVSDK_NGX_Result result = NVSDK_NGX_CUDA_EvaluateFeature(handle_, params, nullptr);

  NVSDK_NGX_CUDA_DestroyParameters(params);

  return NVSDK_NGX_SUCCEED(result);
}

CCL_NAMESPACE_END

#endif
