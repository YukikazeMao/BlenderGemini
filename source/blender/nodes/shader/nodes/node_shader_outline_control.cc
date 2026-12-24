/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "DNA_material_types.h"

#include "BKE_context.hh"

#include "node_shader_util.hh"
#include "node_util.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

namespace blender {

namespace nodes::node_shader_outline_control_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Enable custom socket order so that collapsible panels work. */
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  /* Top-level: line style. Always visible. */
  b.add_input<decl::Color>("Line Color"_ustr).default_value({0.0f, 0.0f, 0.0f, 1.0f});
  b.add_input<decl::Float>("Line Alpha"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("控制描边轮廓线的不透明度");
  b.add_input<decl::Float>("Line Width"_ustr).default_value(2.0f).min(0.0f);

  /* Depth / silhouette edge settings. */
  PanelDeclarationBuilder &depth = b.add_panel("深度 (Depth)"_ustr).default_closed(true);
  depth.add_input<decl::Float>("Depth Threshold"_ustr).default_value(0.1f).min(0.0f).max(1.0f);
  depth.add_input<decl::Float>("Depth Threshold Range"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "超出深度阈值后线条从 0 渐变到“深度边缘宽度”的过渡区间（0 表示硬切换）");
  depth.add_input<decl::Float>("Depth Edge Width"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("应用于深度/轮廓边缘的线宽倍率");

  /* Normal / crease edge settings. */
  PanelDeclarationBuilder &normal = b.add_panel("法线 (Normal)"_ustr).default_closed(true);
  normal.add_input<decl::Float>("Normal Threshold"_ustr).default_value(0.5f).min(0.0f).max(1.0f);
  normal.add_input<decl::Float>("Normal Threshold Range"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "超出法线阈值后线条从 0 渐变到“法线边缘宽度”的过渡区间（0 表示硬切换）");
  normal.add_input<decl::Float>("Normal Edge Width"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("应用于法线/折痕边缘的线宽倍率");

  /* ID-boundary edge settings. */
  PanelDeclarationBuilder &id = b.add_panel("ID 边界"_ustr).default_closed(true);
  id.add_input<decl::Int>("Outline ID"_ustr).default_value(0).min(0).max(32767);
  id.add_input<decl::Bool>("ID Edge"_ustr)
      .default_value(true)
      .description("在 Outline ID 发生变化的边界处绘制描边");
  id.add_input<decl::Float>("ID Edge Width"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("应用于 ID 边界线条的线宽倍率（独立于深度与法线）");

  /* Freestyle sits at the top level (single socket, not worth a panel). */
  b.add_input<decl::Bool>("Freestyle Edge"_ustr)
      .default_value(true)
      .description("在网格上标记为 Freestyle 边的边缘处绘制描边");
}

static int node_shader_gpu_outline_control(GPUMaterial *mat,
                                           bNode *node,
                                           bNodeExecData * /*execdata*/,
                                           GPUNodeStack *in,
                                           GPUNodeStack *out)
{
  GPU_material_flag_set(mat, GPU_MATFLAG_OBJECT_INFO);
  GPUNodeLink *outlink = nullptr;
  GPU_stack_link(mat,
                 node,
                 "node_output_outline",
                 in,
                 out,
                 GPU_kernel_globals(),
                 GPU_shading_data(),
                 &outlink);
  GPU_material_add_output_link_outline(mat, outlink);
  return true;
}

static bool node_add_ui_poll(const bContext *C)
{
  return object_eevee_shader_nodes_poll(C);
}

}  // namespace nodes::node_shader_outline_control_cc

void register_node_type_sh_outline_control()
{
  namespace file_ns = nodes::node_shader_outline_control_cc;

  static bke::bNodeType ntype;

  sh_node_type_base(&ntype, "ShaderNodeOutlineControl"_ustr, SH_NODE_OUTLINE_CONTROL);
  ntype.enum_name_legacy = "OUTLINE_CONTROL";
  ntype.ui_name = "描边控制 (Outline Control) [待实现]";
  ntype.ui_description = "【待实现·等待开发】向 EEVEE 内置屏幕空间描边通道写入描边参数";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = file_ns::node_declare;
  ntype.add_ui_poll = file_ns::node_add_ui_poll;
  ntype.gpu_fn = file_ns::node_shader_gpu_outline_control;
  ntype.no_muting = true;

  bke::node_register_type(ntype);
}

}  // namespace blender
