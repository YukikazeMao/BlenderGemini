/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "RNA_types.hh"

#include "IMB_colormanagement.hh"

#include "COM_algorithm_parallel_reduction.hh"
#include "COM_node_operation.hh"
#include "COM_context.hh"
#include "GPU_context.hh"
#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture_pool.hh"
#include "BLI_path_utils.hh"

#include "node_composite_util.hh"

namespace blender::nodes::node_composite_levels_cc {

static const EnumPropertyItem channel_items[] = {
    {CMP_NODE_LEVLES_LUMINANCE, "COMBINED_RGB", 0, N_("Combined"), N_("Combined RGB")},
    {CMP_NODE_LEVLES_RED, "RED", 0, N_("Red"), N_("Red Channel")},
    {CMP_NODE_LEVLES_GREEN, "GREEN", 0, N_("Green"), N_("Green Channel")},
    {CMP_NODE_LEVLES_BLUE, "BLUE", 0, N_("Blue"), N_("Blue Channel")},
    {CMP_NODE_LEVLES_LUMINANCE_BT709, "LUMINANCE", 0, N_("Luminance"), N_("Luminance Channel")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Menu>("Channel"_ustr)
      .default_value(CMP_NODE_LEVLES_LUMINANCE)
      .static_items(channel_items)
      .optional_label();

  b.add_output<decl::Float>("Mean"_ustr);
  b.add_output<decl::Float>("Standard Deviation"_ustr);
  b.add_output<decl::Float>("Minimum"_ustr);
  b.add_output<decl::Float>("Maximum"_ustr);
}

using namespace blender::compositor;

class LevelsOperation : public NodeOperation {
 private:
  constexpr static float luminance_coefficients_bt709_[3] = {0.2126f, 0.7152f, 0.0722f};

 public:
  using NodeOperation::NodeOperation;

  /* Keep the full precision sum on the GPU. A one-texel luminance reduction
   * projects the sum onto the requested channel and divides by the pixel count. */
  void viewport_mean(Result &output)
  {
    const Result &image = this->get_input("Image");
    int2 size = image.domain().data_size;
    float3 weights;
    switch (this->get_channel()) {
      case CMP_NODE_LEVLES_RED: weights = float3(1, 0, 0); break;
      case CMP_NODE_LEVLES_GREEN: weights = float3(0, 1, 0); break;
      case CMP_NODE_LEVLES_BLUE: weights = float3(0, 0, 1); break;
      case CMP_NODE_LEVLES_LUMINANCE_BT709: weights = float3(luminance_coefficients_bt709_); break;
      default: IMB_colormanagement_get_luminance_coefficients(weights); break;
    }
    weights /= float(math::reduce_mul(size));
    auto &pool = gpu::TexturePool::get();
    gpu::Texture *source = image;
    gpu::Shader *sum = this->context().get_shader("compositor_sum_color", ResultPrecision::Full);
    GPU_shader_bind(sum);
    GPU_shader_uniform_1b(sum, "is_initial_reduction", true);
    while (size != int2(1)) {
      size = math::divide_ceil(size, int2(16));
      gpu::Texture *dest = pool.acquire_texture_2d(
          size, 1, Result::gpu_texture_format(ResultType::Color, ResultPrecision::Full),
          GPU_TEXTURE_USAGE_GENERAL);
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
      GPU_texture_bind(source, GPU_shader_get_sampler_binding(sum, "input_tx"));
      GPU_texture_image_bind(dest, GPU_shader_get_sampler_binding(sum, "output_img"));
      GPU_compute_dispatch(sum, size.x, size.y, 1);
      GPU_texture_image_unbind(dest);
      GPU_texture_unbind(source);
      if (source != image.gpu_texture()) {
        pool.release_texture(source);
      }
      source = dest;
      GPU_shader_uniform_1b(sum, "is_initial_reduction", false);
    }
    GPU_shader_unbind();
    output.set_precision(ResultPrecision::Full);
    output.allocate_texture(Domain::identity());
    output.meta_data.fields.add_new("__blender_compositor_viewport_meter_f32", "1");
    gpu::Shader *project = this->context().get_shader("compositor_minimum_luminance",
                                                      ResultPrecision::Full);
    GPU_shader_bind(project);
    GPU_shader_uniform_1b(project, "is_initial_reduction", true);
    GPU_shader_uniform_3fv(project, "luminance_coefficients", weights);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
    GPU_texture_bind(source, GPU_shader_get_sampler_binding(project, "input_tx"));
    output.bind_as_image(project, "output_img");
    GPU_compute_dispatch(project, 1, 1, 1);
    output.unbind_as_image();
    GPU_texture_unbind(source);
    GPU_shader_unbind();
    pool.release_texture(source);
  }

  void execute() override
  {
    if (this->get_input("Image").is_single_value()) {
      this->execute_single_value();
      return;
    }

    /* GPU reductions end in a synchronous readback. Only reduce connected
     * outputs. Standard deviation shares the mean even if Mean is unlinked. */
    Result &mean_result = this->get_result("Mean");
    Result &standard_deviation_result = this->get_result("Standard Deviation");
    if (this->context().is_viewport() && this->context().use_gpu() &&
        GPU_backend_get_type() == GPU_BACKEND_VULKAN && mean_result.should_compute() &&
        !standard_deviation_result.should_compute() && !this->get_result("Minimum").should_compute() &&
        !this->get_result("Maximum").should_compute() &&
        math::reduce_mul(this->get_input("Image").domain().data_size) > 1 &&
        !flag_is_set(this->context().needed_side_effect_output_types(),
                     SideEffectOutputTypes::NodePreviews) &&
        !BLI_getenv("EEVEE_CPU_METER"))
    {
      this->viewport_mean(mean_result);
      return;
    }
    const float4 mean = (mean_result.should_compute() || standard_deviation_result.should_compute()) ?
                            this->compute_mean() :
                            float4(0.0f);
    if (mean_result.should_compute()) {
      mean_result.allocate_single_value();
      this->set_output(mean, mean_result);
    }

    if (standard_deviation_result.should_compute()) {
      const float4 standard_deviation = this->compute_standard_deviation(mean);
      standard_deviation_result.allocate_single_value();
      this->set_output(standard_deviation, standard_deviation_result);
    }

    Result &minimum_result = this->get_result("Minimum");
    if (minimum_result.should_compute()) {
      const Color minimum = minimum_color(this->context(), this->get_input("Image"));
      minimum_result.allocate_single_value();
      this->set_output(float4(minimum), minimum_result);
    }

    Result &maximum_result = this->get_result("Maximum");
    if (maximum_result.should_compute()) {
      const Color maximum = maximum_color(this->context(), this->get_input("Image"));
      maximum_result.allocate_single_value();
      this->set_output(float4(maximum), maximum_result);
    }
  }

  void execute_single_value()
  {
    Result &minimum_result = this->get_result("Minimum");
    if (minimum_result.should_compute()) {
      minimum_result.allocate_single_value();
      this->set_output(float4(this->get_input("Image").get_single_value<Color>()), minimum_result);
    }

    Result &maximum_result = this->get_result("Maximum");
    if (maximum_result.should_compute()) {
      maximum_result.allocate_single_value();
      this->set_output(float4(this->get_input("Image").get_single_value<Color>()), maximum_result);
    }

    Result &standard_deviation_result = this->get_result("Standard Deviation");
    if (standard_deviation_result.should_compute()) {
      standard_deviation_result.allocate_single_value();
      standard_deviation_result.set_single_value(0.0f);
    }

    Result &mean_result = this->get_result("Mean");
    if (!mean_result.should_compute()) {
      return;
    }

    mean_result.allocate_single_value();
    this->set_output(float4(this->get_input("Image").get_single_value<Color>()), mean_result);
  }

  float4 compute_mean()
  {
    const Result &input = this->get_input("Image");
    return sum_color(this->context(), input) / math::reduce_mul(input.domain().data_size);
  }

  float4 compute_standard_deviation(float4 mean)
  {
    const Result &input = this->get_input("Image");
    const float4 sum_of_squared_difference_to_mean = sum_squared_difference_color(
        this->context(), input, mean);
    const float4 mean_squared_difference_to_mean = sum_of_squared_difference_to_mean /
                                                   math::reduce_mul(input.domain().data_size);
    return math::sqrt(mean_squared_difference_to_mean);
  }

  void set_output(const float4 value, Result &output)
  {
    switch (this->get_channel()) {
      case CMP_NODE_LEVLES_RED:
        output.set_single_value(value.x);
        return;
      case CMP_NODE_LEVLES_GREEN:
        output.set_single_value(value.y);
        return;
      case CMP_NODE_LEVLES_BLUE:
        output.set_single_value(value.z);
        return;
      case CMP_NODE_LEVLES_LUMINANCE_BT709:
        output.set_single_value(math::dot(value.xyz(), float3(luminance_coefficients_bt709_)));
        return;
      case CMP_NODE_LEVLES_LUMINANCE: {
        float luminance_coefficients[3];
        IMB_colormanagement_get_luminance_coefficients(luminance_coefficients);
        output.set_single_value(math::dot(value.xyz(), float3(luminance_coefficients)));
        return;
      }
    }
  }

  CMPNodeLevelsChannel get_channel()
  {
    return CMPNodeLevelsChannel(
        this->get_input("Channel").get_single_value_default<MenuValue>().value);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new LevelsOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeLevels"_ustr, CMP_NODE_VIEW_LEVELS);
  ntype.ui_name = "Levels";
  ntype.ui_description = "Compute average and standard deviation of pixel values";
  ntype.enum_name_legacy = "LEVELS";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.flag |= NODE_PREVIEW;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_levels_cc
