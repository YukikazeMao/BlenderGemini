/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>

#include "UI_interface_layout.hh"

#include "BLI_math_color.hh"

#include "IMB_colormanagement.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "BKE_node_legacy_types.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

namespace blender::nodes::node_composite_custom_lut_cc {

NODE_STORAGE_FUNCS(NodeCustomLUT)

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Fac"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("原始图像 (0.0) 与 LUT 调色图像 (1.0) 之间的混合强度")
      .structure_type(StructureType::Dynamic);

  b.add_output<decl::Color>("Image"_ustr).structure_type(StructureType::Dynamic);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  NodeCustomLUT *data = MEM_new<NodeCustomLUT>("node custom lut");
  node->storage = data;
}

static void node_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.menu("NODE_MT_custom_lut_presets", "加载预设...", ICON_PRESET);
  layout.prop(ptr, "filepath", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
  layout.prop(ptr, "input_space", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
  layout.prop(ptr, "layout", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
}

using namespace blender::compositor;

class CustomLUTOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    const NodeCustomLUT &storage = node_storage(this->node());

    std::shared_ptr<const CustomLUTData> lut = IMB_custom_lut_load(storage.filepath,
                                                                   storage.layout);
    const bool factor_is_zero = factor_input.is_single_value() &&
                                (factor_input.get_single_value<float>() <= 0.0f);

    if (!lut || factor_is_zero) {
      Result &output_image = this->get_result("Image");
      output_image.share_data(input_image);
      return;
    }

    if (input_image.is_single_value() && factor_input.is_single_value()) {
      this->execute_single(lut.get(), storage.input_space);
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu(lut.get(), storage.input_space);
      return;
    }

    this->execute_cpu(lut.get(), storage.input_space);
  }

  void execute_gpu(const CustomLUTData *lut, const int input_space)
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    Result &output_image = this->get_result("Image");

    gpu::Texture *lut_tex = IMB_custom_lut_gpu_texture_get(lut);
    if (lut_tex == nullptr) {
      output_image.share_data(input_image);
      return;
    }

    gpu::Shader *shader = this->context().get_shader("compositor_custom_lut");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "lut_size", lut->size);
    GPU_shader_uniform_1i(shader, "input_mode", input_space);

    input_image.bind_as_texture(shader, "input_tx");
    gpu::Texture *factor_single_tx = factor_input.bind_as_texture_or_single_value(shader,
                                                                                   "factor_tx");
    const int lut_slot = GPU_shader_get_sampler_binding(shader, "lut_tx");
    GPU_texture_bind(lut_tex, lut_slot);

    const Domain domain = compute_domain();
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_texture_unbind(lut_tex);
    factor_input.unbind_as_texture_or_single_value(factor_single_tx);
    input_image.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu(const CustomLUTData *lut, const int input_space)
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    const Domain domain = compute_domain();
    Result &output_image = this->get_result("Image");
    output_image.allocate_texture(domain);

    parallel_for(domain.data_size, [&](const int2 texel) {
      Color color = input_image.load_pixel<Color, true>(texel);
      const float fac = std::clamp(factor_input.load_pixel<float, true>(texel), 0.0f, 1.0f);
      float rgb[3] = {color.r, color.g, color.b};
      if (input_space == CUSTOM_LUT_INPUT_DISPLAY_SRGB) {
        linearrgb_to_srgb_v3_v3(rgb, rgb);
        IMB_custom_lut_apply_pixel(lut, rgb, fac);
        srgb_to_linearrgb_v3_v3(rgb, rgb);
      }
      else {
        IMB_custom_lut_apply_pixel(lut, rgb, fac);
      }
      output_image.store_pixel(texel, Color(rgb[0], rgb[1], rgb[2], color.a));
    });
  }

  void execute_single(const CustomLUTData *lut, const int input_space)
  {
    const Result &input_image = this->get_input("Image");
    const Result &factor_input = this->get_input("Fac");
    Color color = input_image.get_single_value<Color>();
    const float fac = std::clamp(factor_input.get_single_value<float>(), 0.0f, 1.0f);

    float rgb[3] = {color.r, color.g, color.b};
    if (input_space == CUSTOM_LUT_INPUT_DISPLAY_SRGB) {
      linearrgb_to_srgb_v3_v3(rgb, rgb);
      IMB_custom_lut_apply_pixel(lut, rgb, fac);
      srgb_to_linearrgb_v3_v3(rgb, rgb);
    }
    else {
      IMB_custom_lut_apply_pixel(lut, rgb, fac);
    }

    Result &output_image = this->get_result("Image");
    output_image.allocate_single_value();
    output_image.set_single_value(Color(rgb[0], rgb[1], rgb[2], color.a));
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new CustomLUTOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeCustomLUT"_ustr, CMP_NODE_CUSTOM_LUT);
  ntype.ui_name = "Gemini LUTs";
  ntype.ui_description = "Apply a 3D LUT file (.cube, .3dl, .csp, PNG HaldCLUT/Strip)";
  ntype.enum_name_legacy = "CUSTOM_LUT";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_draw_buttons;
  ntype.default_width = bke::NodeWidth::_180;
  ntype.initfunc = node_init;
  bke::node_type_storage(
      ntype, "NodeCustomLUT", node_free_standard_storage, node_copy_standard_storage);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_custom_lut_cc
