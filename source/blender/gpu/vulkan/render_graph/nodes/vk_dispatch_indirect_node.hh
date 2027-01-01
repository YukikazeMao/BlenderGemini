/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#pragma once

#include "render_graph/vk_render_graph_links.hh"
#include "render_graph/vk_resource_access_info.hh"
#include "vk_node_info.hh"

namespace blender::gpu::render_graph {
/**
 * Information stored inside the render graph node. See `VKRenderGraphNode`.
 */
/* Links retain the resource handle. Command recording only needs the
 * Vulkan handle. Keep diagnostic labels within the existing node budget. */
template<typename Buffer> struct VKDispatchIndirectPayload {
  VKPipelineData pipeline_data;
  Buffer buffer;
  VkDeviceSize offset;
  const char *profile_label;
};

/**
 * Information needed to add a node to the render graph.
 */
using VKDispatchIndirectData = VKDispatchIndirectPayload<VkBuffer>;

struct VKDispatchIndirectCreateInfo : NonCopyable {
  VKDispatchIndirectPayload<VKResourceWithHandle<VkBuffer>> dispatch_indirect_node = {};
  const VKResourceAccessInfo &resources;
  VKDispatchIndirectCreateInfo(const VKResourceAccessInfo &resources) : resources(resources) {}
};

/* Although confusing the spec mentions that VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT should also be
 * used for dispatches.
 * (https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineStageFlagBits.html)
 */
class VKDispatchIndirectNode
    : public VKNodeInfo<VKNodeType::DISPATCH_INDIRECT,
                        VKDispatchIndirectCreateInfo,
                        VKDispatchIndirectData,
                        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VKResourceType::IMAGE | VKResourceType::BUFFER> {
 public:
  /**
   * Update the node data with the data inside create_info.
   *
   * Has been implemented as a template to ensure all node specific data
   * (`VK*Data`/`VK*CreateInfo`) types can be included in the same header file as the logic. The
   * actual node data (`VKRenderGraphNode` includes all header files.)
   */
  template<typename Node, typename Storage>
  static void set_node_data(Node &node, Storage & /* storage */, const CreateInfo &create_info)
  {
    const auto &src = create_info.dispatch_indirect_node;
    node.dispatch_indirect = {src.pipeline_data, src.buffer.vk_handle, src.offset, src.profile_label};
  }

  /**
   * Extract read/write resource dependencies from `create_info` and add them to `node_links`.
   */
  void build_links(VKResourceStateTracker &resources,
                   VKRenderGraphLinks &links,
                   const CreateInfo &create_info) override
  {
    create_info.resources.build_links(resources, links);
    ResourceWithStamp buffer_resource = resources.get_buffer(
        create_info.dispatch_indirect_node.buffer);
    links.buffers.append({buffer_resource, VK_ACCESS_INDIRECT_COMMAND_READ_BIT});
  }

  /**
   * Build the commands and add them to the command_buffer.
   */
  void build_commands(VKCommandBufferInterface &command_buffer,
                      Data &data,
                      Span<uint8_t> storage_push_constants,
                      VKBoundPipelines &r_bound_pipelines) override
  {
    vk_pipeline_data_build_commands(command_buffer,
                                    data.pipeline_data,
                                    storage_push_constants,
                                    r_bound_pipelines.compute,
                                    VK_PIPELINE_BIND_POINT_COMPUTE,
                                    VK_SHADER_STAGE_COMPUTE_BIT);
    if (data.profile_label) {
      command_buffer.profile_begin(data.profile_label);
    }
    command_buffer.dispatch_indirect(data.buffer, data.offset);
    if (data.profile_label) {
      command_buffer.profile_end();
    }
  }
};
}  // namespace blender::gpu::render_graph
