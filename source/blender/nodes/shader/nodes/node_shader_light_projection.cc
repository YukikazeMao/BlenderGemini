/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "DNA_light_types.h"

#include "RNA_access.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"

#include "node_shader_util.hh"
#include "node_util.hh"

namespace blender {

namespace nodes::node_shader_light_projection_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Color"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .description("与投影图案相乘的基础色调颜色");
  b.add_input<decl::Vector>("Vector"_ustr)
      .hide_value()
      .description("用于表面着色器的可选纹理/物体坐标");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(1.0f)
      .min(0.01f)
      .max(100.0f)
      .description("图案缩放或图像投影平铺倍率");
  b.add_input<decl::Float>("Blend"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("纯白未样式化灯光 (0.0) 与投影图案 (1.0) 之间的混合强度");
  b.add_input<decl::Float>("Coverage"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("投影 Gobo 形状的开孔率或覆盖密度");
  b.add_input<decl::Float>("Softness"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("投影阴影边缘的柔和度与羽化程度");
  b.add_input<decl::Float>("Phase"_ustr)
      .default_value(0.0f)
      .description("动画相位或角度旋转偏移（可打关键帧或使用 #frame 驱动）");
  b.add_input<decl::Float>("Dispersion"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("支持色彩的预设所使用的色散偏移强度");

  b.add_output<decl::Color>("Color"_ustr);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  node->custom1 = LA_STYLE_LEAVES;
  node->custom2 = 0;
}

static void node_draw_buttons(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  layout.prop(ptr, "preset", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
  if (RNA_enum_get(ptr, "preset") == LA_STYLE_IMAGE) {
    ui::template_id(&layout, C, ptr, "image", "IMAGE_OT_new", "IMAGE_OT_open", nullptr);
  }
  ui::Layout &row = layout.row(true);
  row.prop(ptr, "invert", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
  row.prop(ptr, "world_space", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
}

static int node_shader_gpu_light_projection(GPUMaterial *mat,
                                            bNode *node,
                                            bNodeExecData * /*execdata*/,
                                            GPUNodeStack *in,
                                            GPUNodeStack *out)
{
  node_shader_gpu_default_tex_coord(mat, node, &in[1].link);

  const float f_mode = float(node->custom1);
  const float f_invert = (node->custom2 & LA_STYLE_INVERT) ? 1.0f : 0.0f;

  if (node->custom1 == LA_STYLE_IMAGE) {
    Image *ima = id_cast<Image *>(node->id);
    if (ima) {
      GPUSamplerState sampler = {GPU_SAMPLER_FILTERING_LINEAR | GPU_SAMPLER_FILTERING_MIPMAP,
                                 GPU_SAMPLER_EXTEND_MODE_REPEAT,
                                 GPU_SAMPLER_EXTEND_MODE_REPEAT};
      return GPU_stack_link(mat,
                            node,
                            "node_light_projection_image",
                            in,
                            out,
                            GPU_constant(&f_mode),
                            GPU_constant(&f_invert),
                            GPU_image(mat, ima, nullptr, sampler));
    }
  }

  return GPU_stack_link(mat,
                        node,
                        "node_light_projection",
                        in,
                        out,
                        GPU_constant(&f_mode),
                        GPU_constant(&f_invert));
}

}  // namespace nodes::node_shader_light_projection_cc

void register_node_type_sh_light_projection()
{
  namespace file_ns = nodes::node_shader_light_projection_cc;

  static bke::bNodeType ntype;

  sh_node_type_base(&ntype, "ShaderNodeLightProjection"_ustr, SH_NODE_LIGHT_PROJECTION);
  ntype.ui_name = "Light Projection";
  ntype.ui_description =
      "Project procedural gobo patterns or an image cookie; connect to a Light's Emission "
      "Color input in EEVEE to enable stylized light projection";
  ntype.enum_name_legacy = "LIGHT_PROJECTION";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = file_ns::node_declare;
  ntype.draw_buttons = file_ns::node_draw_buttons;
  ntype.default_width = bke::NodeWidth::_240;
  ntype.initfunc = file_ns::node_init;
  ntype.gpu_fn = file_ns::node_shader_gpu_light_projection;

  bke::node_register_type(ntype);
}

}  // namespace blender
