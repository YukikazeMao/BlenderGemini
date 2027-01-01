/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include <chrono>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <condition_variable>
#include <thread>

#include "BLI_mutex.hh"

#include "vk_device.hh"
#include "vk_context.hh"
#include <functional>
#include <unordered_map>
#include <vector>
#include "vk_to_string.hh"

#include "CLG_log.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace blender {

static CLG_LogRef LOG = {"gpu.vulkan"};

namespace gpu {

namespace render_graph {
extern thread_local std::function<void(int64_t)> offline_node_stamp;
extern thread_local VkCommandBuffer blas_recording;
}  // namespace render_graph

static constexpr char view_start[] = "Viewport.Start";
static constexpr char view_stop[] = "Viewport.Stop";

struct OfflineMark {
  const char *label;
  uint64_t ticket;
  int frame, sample;
  bool log;
  int64_t first;
  uint64_t simultaneous_view_begin = 0;
};

struct OfflineFeedback {
  uint64_t ticket = 0;
  double us[32] = {};
};
static std::mutex offline_guard;
static OfflineFeedback offline_feedback[64];
static std::unordered_map<void *, std::vector<OfflineMark>> offline_marks;
static std::atomic<bool> offline_pending{false};

void vk_offline_mark(const char *label, uint64_t ticket, int frame, int sample, bool log)
{
  auto &graph = VKContext::get()->render_graph();
  std::lock_guard lock(offline_guard);
  auto &marks = offline_marks[&graph];
  const int64_t first = graph.next_node_handle();
  uint64_t begin = 0;
  if (!marks.empty() && first <= marks.back().first) {
    const auto &prior = marks.back();
    if (first == prior.first && label != view_start) {
      begin = prior.label == view_start ? prior.ticket : prior.simultaneous_view_begin;
    }
    marks.pop_back();
  }
  marks.push_back({label, ticket, frame, sample, log, first, begin});
  offline_pending.store(true, std::memory_order_release);
}

/* Begin and end can be in separate passes, graphs and submissions. Keep
 * both timestamps on the same device queue. Retrieve only retired results
 * and match the full ticket so stale intervals cannot be used after a cut. */
struct ViewInterval {
  uint64_t ticket = 0, start = 0, end = 0;
  uint8_t seen = 0;
  double ms = 0.0;
};

static std::array<ViewInterval, 128> view_intervals;

uint64_t vk_view_interval_begin(int frame)
{
  static std::atomic<uint64_t> next{1};
  const uint64_t ticket = next.fetch_add(1, std::memory_order_relaxed);
  vk_offline_mark(view_start, ticket, frame, 0, false);
  return ticket;
}

void vk_view_interval_end(uint64_t ticket, int frame)
{
  vk_offline_mark(view_stop, ticket, frame, 0, false);
}

double vk_view_interval_ms(uint64_t ticket)
{
  std::lock_guard lock(offline_guard);
  const ViewInterval &q = view_intervals[ticket % view_intervals.size()];
  return ticket == q.ticket && q.seen == 3 ? q.ms : 0.0;
}

static void collect_view_interval(const OfflineMark &m, uint64_t tick, uint64_t mask, double period)
{
  std::lock_guard lock(offline_guard);
  ViewInterval &q = view_intervals[m.ticket % view_intervals.size()];
  if (q.ticket > m.ticket) {
    return;
  }
  if (q.ticket != m.ticket) {
    q = {};
    q.ticket = m.ticket;
  }
  if (m.label == view_start && !(q.seen & 1)) {
    q.start = tick;
    q.seen |= 1;
  }
  else if (m.label == view_stop) {
    q.end = tick;
    q.seen |= 2;
  }
  if (q.seen == 3) {
    q.ms = double((q.end - q.start) & mask) * period * 1.0e-6;
  }
}

double vk_offline_light_us(uint64_t ticket, int sample)
{
  std::lock_guard lock(offline_guard);
  const auto &f = offline_feedback[ticket % 64];
  return f.ticket == ticket && sample >= 0 && sample < 32 ? f.us[sample] : 0.0;
}


/* -------------------------------------------------------------------- */
/** \name Render graph
 * \{ */

struct VKRenderGraphSubmitTask {
  render_graph::VKRenderGraph *render_graph;
  uint64_t timeline;
  bool submit_to_device;
  VkPipelineStageFlags wait_dst_stage_mask;
  VkSemaphore wait_semaphore;
  VkSemaphore signal_semaphore;
  VkFence signal_fence;
  VKRenderGraphWait *wait_for_submission;
};

TimelineValue VKDevice::render_graph_submit(render_graph::VKRenderGraph *render_graph,
                                            VKDiscardPool &context_discard_pool,
                                            bool submit_to_device,
                                            bool wait_for_submission,
                                            bool wait_for_completion,
                                            VkPipelineStageFlags wait_dst_stage_mask,
                                            VkSemaphore wait_semaphore,
                                            VkSemaphore signal_semaphore,
                                            VkFence signal_fence,
                                            VKRenderGraphWait *deferred)
{
  BLI_assert(!deferred || (!wait_for_completion && !wait_for_submission && !deferred->armed));
  submit_to_device |= deferred != nullptr;
  /* Syncing input flags. */
  /* When we wait for completion/submission we must submit to device. */
  submit_to_device |= wait_for_completion;
  submit_to_device |= wait_for_submission;
  /* We don't need to wait for submission when waiting for completion. */
  wait_for_submission &= !wait_for_completion;

  VKRenderGraphSubmitTask *submit_task = MEM_new<VKRenderGraphSubmitTask>(__func__);
  submit_task->render_graph = render_graph;
  submit_task->submit_to_device = submit_to_device;
  submit_task->wait_dst_stage_mask = wait_dst_stage_mask;
  submit_task->wait_semaphore = wait_semaphore;
  submit_task->signal_semaphore = signal_semaphore;
  submit_task->signal_fence = signal_fence;
  VKRenderGraphWait wait_condition{};
  submit_task->wait_for_submission = wait_for_submission ? &wait_condition : deferred;
  if (submit_task->wait_for_submission) {
    submit_task->wait_for_submission->armed = true;
  }
  TimelineValue timeline = 0;
  {
    std::scoped_lock lock(orphaned_data.mutex_get());
    timeline = submit_task->timeline = submit_to_device ? ++timeline_value_ : timeline_value_ + 1;
    orphaned_data.timeline_ = timeline;
    orphaned_data.move_data(context_discard_pool, timeline);
    BLI_thread_queue_push(
        submitted_render_graphs_, submit_task, BLI_THREAD_QUEUE_WORK_PRIORITY_NORMAL);
  }
  submit_task = nullptr;

  wait_condition.wait();

  if (wait_for_completion) {
    wait_for_timeline(timeline);
  }
  return timeline;
}

void VKDevice::wait_for_timeline(TimelineValue timeline)
{
  if (timeline == 0) {
    return;
  }
  static const bool profile_wait = std::getenv("EEVEE_QUEUE_TRACE") != nullptr;
  using Clock = std::chrono::steady_clock;
  const auto begin = profile_wait ? Clock::now() : Clock::time_point{};
  VkSemaphoreWaitInfo vk_semaphore_wait_info = {
      VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &vk_timeline_semaphore_, &timeline};
  VkResult wait_result = functions.vkWaitSemaphoresKHR(
      vk_device_, &vk_semaphore_wait_info, UINT64_MAX);
  if (profile_wait) {
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    if (us > 10.0) {
      std::fprintf(stderr, "QueueWait id=%llu us=%.2f\n", (unsigned long long)timeline, us);
    }
  }
  if (wait_result != VK_SUCCESS) {
    CLOG_ERROR(
        &LOG, "Vulkan: failed to wait for synchronization timeline [%s]", to_string(wait_result));
  }
}

void VKDevice::wait_queue_idle()
{
  std::scoped_lock lock(*queue_mutex_);
  functions.vkQueueWaitIdle(vk_queue_);
}

render_graph::VKRenderGraph *VKDevice::render_graph_new()
{
  render_graph::VKRenderGraph *render_graph = static_cast<render_graph::VKRenderGraph *>(
      BLI_thread_queue_pop_timeout(unused_render_graphs_, 0));
  if (render_graph) {
    return render_graph;
  }

  std::scoped_lock lock(resources.mutex);
  render_graph = MEM_new<render_graph::VKRenderGraph>(__func__, resources);
  render_graphs_.append(render_graph);
  return render_graph;
}

void VKDevice::submission_runner(VKDevice *device)
{
  CLOG_TRACE(&LOG, "Submission runner has started");

  VkCommandPool vk_command_pool = VK_NULL_HANDLE;
  VkCommandPoolCreateInfo vk_command_pool_create_info = {
      VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      nullptr,
      VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      device->vk_queue_family_};
  device->functions.vkCreateCommandPool(
      device->vk_device_, &vk_command_pool_create_info, nullptr, &vk_command_pool);

  render_graph::VKScheduler scheduler;
  render_graph::VKCommandBuilder command_builder;
  Vector<VkCommandBuffer> command_buffers_unused;
  TimelineResources<VkCommandBuffer> command_buffers_in_use;
  VkCommandBuffer vk_command_buffer = VK_NULL_HANDLE;
  std::optional<render_graph::VKCommandBufferWrapper> command_buffer;
  /* Read only completed submissions. Never wait for a query or recycle
   * its storage while a command buffer referencing it is pending. */
  using Queries = render_graph::VKDispatchQueries;
  std::vector<Queries> profile;
  uint64_t timestamp_mask = 0;
  const char *timing = std::getenv("BLENDER_HWRT_GI_TIMESTAMPS");
  if (timing && timing[0] == '1') {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device->physical_device_get(), &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device->physical_device_get(), &count, families.data());
    const uint32_t bits = device->vk_queue_family_ < count ?
                              families[device->vk_queue_family_].timestampValidBits : 0;
    if (bits) {
      timestamp_mask = UINT64_MAX >> (64 - bits);
      profile.resize(8);
    }
    else {
      std::fprintf(stderr, "EEVEE_RT_GPU timestamps unavailable on this queue\n");
    }
  }
  auto collect = [&](uint64_t completed) {
    for (Queries &q : profile) {
      if (!q.timeline || q.timeline > completed) {
        continue;
      }
      uint64_t ticks[Queries::capacity * 2];
      if (q.used && device->functions.vkGetQueryPoolResults(
                        device->vk_device_, q.pool, 0, 2 * q.used, sizeof(ticks), ticks,
                        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      {
        const double ns = device->physical_device_properties_get().limits.timestampPeriod;
        for (uint32_t i = 0; i < q.used; ++i) {
          const uint64_t dt = (ticks[2 * i + 1] - ticks[2 * i]) & timestamp_mask;
          std::fprintf(stderr, "EEVEE_RT_GPU submission=%llu dispatch=%u stage=%s ms=%.6f\n",
                       static_cast<unsigned long long>(q.timeline), i, q.labels[i],
                       double(dt) * ns * 1e-6);
        }
      }
      else if (q.used) {
        std::fprintf(stderr, "EEVEE_RT_GPU submission=%llu unmeasured=%u reason=query_result\n",
                     static_cast<unsigned long long>(q.timeline), q.used);
      }
      q.timeline = 0;
      q.used = 0;
    }
  };
  /* Consecutive bottom-of-pipe deltas in scheduled node order. The first stamp
   * and the label transitions live in the same command buffer as the passes. */
  struct PassQueries {
    VkQueryPool pool = VK_NULL_HANDLE;
    uint64_t id = 0;
    std::vector<OfflineMark> spans;
  };
  constexpr uint32_t pass_limit = 512;
  std::array<PassQueries, 16> pass_queries;
  PassQueries *pass_record = nullptr;
  uint64_t valid_mask = 0;
  bool checked_queue = false;
  auto collect_passes = [&](uint64_t done) {
    if (!valid_mask) {
      return;
    }
    for (auto &q : pass_queries) {
      if (!q.id || q.id > done) {
        continue;
      }
      uint64_t ticks[pass_limit];
      uint32_t n = uint32_t(q.spans.size());
      if (n && device->functions.vkGetQueryPoolResults(device->vk_device_, q.pool, 0, n + 1,
                   sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      {
        for (uint32_t i = 0; i < n; i++) {
          const auto &m = q.spans[i];
          if (m.simultaneous_view_begin) {
            auto begin = m;
            begin.label = view_start;
            begin.ticket = m.simultaneous_view_begin;
            collect_view_interval(begin, ticks[i], valid_mask,
                                  device->physical_device_properties_get().limits.timestampPeriod);
          }
          if (m.label == view_start || m.label == view_stop) {
            collect_view_interval(m, ticks[i + int(m.label == view_stop)], valid_mask,
                                  device->physical_device_properties_get().limits.timestampPeriod);
          }
          const double us = double((ticks[i + 1] - ticks[i]) & valid_mask) *
                            device->physical_device_properties_get().limits.timestampPeriod * 0.001;
          if (m.log && m.label) {
            std::fprintf(stderr, "PassGPU id=%llu ticket=%llu frame=%d sample=%d pass=%s us=%.3f "
                                 "tick=%llu end=%llu ordinal=%u ns_per_tick=%.9f\n",
                         (unsigned long long)q.id, (unsigned long long)m.ticket,
                         m.frame, m.sample, m.label, us,
                         (unsigned long long)(ticks[i] & valid_mask),
                         (unsigned long long)(ticks[i + 1] & valid_mask), i,
                         double(device->physical_device_properties_get().limits.timestampPeriod));
          }
          if (m.label && strncmp(m.label, "Light.", 6) == 0 && m.sample >= 0 && m.sample < 32) {
            std::lock_guard lock(offline_guard);
            auto &f = offline_feedback[m.ticket % 64];
            if (f.ticket < m.ticket) {
              f = {};
              f.ticket = m.ticket;
            }
            if (f.ticket == m.ticket) {
              f.us[m.sample] += us;
            }
          }
        }
      }
      else if (n) {
        std::fprintf(stderr, "PassGPU missing=query_result\n");
      }
      q.spans.clear();
      q.id = 0;
    }
  };

  /* One timestamp pair per submission. Collect completed pairs only.
   * Never wait for diagnostics or overwrite a pending pair. */
  struct QueueStamp {
    VkQueryPool pool = VK_NULL_HANDLE;
    uint64_t id = 0;
  };
  std::array<QueueStamp, 64> stamps{};
  QueueStamp *recording = nullptr;
  const bool trace_queue = std::getenv("EEVEE_QUEUE_TRACE") &&
                           device->physical_device_properties_get().limits.timestampComputeAndGraphics;
  auto retire_stamps = [&](uint64_t completed) {
    if (!trace_queue) {
      return;
    }
    for (auto &q : stamps) {
      if (!q.id || q.id > completed) {
        continue;
      }
      uint64_t ticks[2];
      if (device->functions.vkGetQueryPoolResults(device->vk_device_, q.pool, 0, 2, sizeof(ticks),
            ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      {
        std::fprintf(stderr, "QueueGPU id=%llu begin=%llu end=%llu ns=%.6f\n",
                     (unsigned long long)q.id, (unsigned long long)ticks[0],
                     (unsigned long long)ticks[1],
                     double(device->physical_device_properties_get().limits.timestampPeriod));
      }
      q.id = 0;
    }
  };
  uint64_t previous_gc_timeline = 0;
  uint64_t last_submitted_timeline = 0;
  uint64_t num_nodes = 0;

  CLOG_TRACE(&LOG, "Submission runner initialized");
  while (!device->submission_thread_should_exit_) {
    VKRenderGraphSubmitTask *submit_task = static_cast<VKRenderGraphSubmitTask *>(
        BLI_thread_queue_pop_timeout(device->submitted_render_graphs_, 1));
    /* A frame can end with a large discard batch and no further work until the next
     * frame has allocated its targets. Collect completed batches during this gap.
     * Stop polling as soon as the last actual submission has completed. */
    if (submit_task == nullptr && previous_gc_timeline == last_submitted_timeline) {
      continue;
    }
    uint64_t current_timeline = device->submission_finished_timeline_get();
    if (assign_if_different(previous_gc_timeline, current_timeline)) {
      collect(current_timeline);
      collect_passes(current_timeline);
      retire_stamps(current_timeline);
      device->orphaned_data.destroy_discarded_resources(*device, current_timeline);
    }

    if (submit_task == nullptr) {
      continue;
    }

    if (!command_buffer.has_value()) {
      /* Check for completed command buffers that can be reused. */
      if (command_buffers_unused.is_empty()) {
        command_buffers_in_use.remove_old(current_timeline,
                                          [&](VkCommandBuffer vk_command_buffer) {
                                            command_buffers_unused.append(vk_command_buffer);
                                          });
      }

      /* Create new command buffers when there are no left to be reused. */
      if (command_buffers_unused.is_empty()) {
        command_buffers_unused.resize(10, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo vk_command_buffer_allocate_info = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            nullptr,
            vk_command_pool,
            VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            10};
        device->functions.vkAllocateCommandBuffers(
            device->vk_device_, &vk_command_buffer_allocate_info, command_buffers_unused.data());
      };

      vk_command_buffer = command_buffers_unused.pop_last();
      command_buffer = std::make_optional<render_graph::VKCommandBufferWrapper>(
          vk_command_buffer, device->functions, device->extensions_, device->workarounds_);
      command_buffer->begin_recording();
      if (trace_queue) {
        for (auto &q : stamps) {
          if (q.id) {
            continue;
          }
          if (!q.pool) {
            VkQueryPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = 2;
            if (device->functions.vkCreateQueryPool(device->vk_device_, &info, nullptr, &q.pool) !=
                VK_SUCCESS)
            {
              q.pool = VK_NULL_HANDLE;
              break;
            }
          }
          recording = &q;
          device->functions.vkCmdResetQueryPool(vk_command_buffer, q.pool, 0, 2);
          device->functions.vkCmdWriteTimestamp(vk_command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 q.pool, 0);
          break;
        }
      }
      command_buffer->profile_requested = !profile.empty();
      for (Queries &q : profile) {
        if (q.timeline != 0) {
          continue;
        }
        if (!q.pool) {
          VkQueryPoolCreateInfo info{};
          info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
          info.queryType = VK_QUERY_TYPE_TIMESTAMP;
          info.queryCount = Queries::capacity * 2;
          VkQueryPool pool = VK_NULL_HANDLE;
          if (device->functions.vkCreateQueryPool(device->vk_device_, &info, nullptr, &pool) !=
              VK_SUCCESS)
          {
            break;
          }
          q.pool = pool;
        }
        command_buffer->queries = &q;
        break;
      }
    }

    BLI_assert(vk_command_buffer != VK_NULL_HANDLE);

    render_graph::VKRenderGraph &render_graph = *submit_task->render_graph;
    Span<render_graph::NodeHandle> node_handles = scheduler.select_nodes(render_graph);
    {
      std::scoped_lock lock_resources(device->resources.mutex);
      render_graph::blas_recording = std::getenv("EEVEE_SERIAL_BLAS") ? VK_NULL_HANDLE :
                                                                        vk_command_buffer;
      command_builder.build_nodes(render_graph, *command_buffer, node_handles);
    }
    std::vector<OfflineMark> marks;
    if (offline_pending.load(std::memory_order_acquire)) {
      std::lock_guard lock(offline_guard);
      auto it = offline_marks.find(&render_graph);
      if (it != offline_marks.end()) {
        marks.swap(it->second);
        offline_marks.erase(it);
        offline_pending.store(!offline_marks.empty(), std::memory_order_release);
      }
    }
    if (!marks.empty() && !checked_queue) {
      checked_queue = true;
      uint32_t count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(device->physical_device_get(), &count, nullptr);
      std::vector<VkQueueFamilyProperties> families(count);
      vkGetPhysicalDeviceQueueFamilyProperties(device->physical_device_get(), &count, families.data());
      if (device->vk_queue_family_ < count) {
        const uint32_t bits = families[device->vk_queue_family_].timestampValidBits;
        valid_mask = bits ? UINT64_MAX >> (64 - bits) : 0;
      }
      if (!valid_mask) {
        std::fprintf(stderr, "PassGPU missing=unsupported_queue\n");
      }
    }
    if (!marks.empty() && valid_mask && !pass_record) {
      for (auto &q : pass_queries) {
        if (q.id) {
          continue;
        }
        if (!q.pool) {
          VkQueryPoolCreateInfo info{};
          info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
          info.queryType = VK_QUERY_TYPE_TIMESTAMP;
          info.queryCount = pass_limit;
          if (device->functions.vkCreateQueryPool(device->vk_device_, &info, nullptr, &q.pool) != VK_SUCCESS) {
            q.pool = VK_NULL_HANDLE;
            break;
          }
        }
        device->functions.vkCmdResetQueryPool(vk_command_buffer, q.pool, 0, pass_limit);
        pass_record = &q;
        break;
      }
      if (!pass_record) {
        std::fprintf(stderr, "PassGPU missing=pool\n");
      }
    }
    if (pass_record && !marks.empty()) {
      /* Look up labels using the original node handle even after the scheduler
       * moved transfer or dispatch nodes. Do not force render-pass breaks. */
      render_graph::offline_node_stamp = [&](int64_t index) {
        auto it = std::upper_bound(marks.begin(), marks.end(), index,
                                   [](int64_t x, const OfflineMark &m) { return x < m.first; });
        auto &v = pass_record->spans;
        OfflineMark m = it == marks.begin() ? OfflineMark{} : *std::prev(it);
        if ((!m.label && v.empty()) ||
            (!v.empty() && v.back().label == m.label && v.back().ticket == m.ticket &&
             v.back().sample == m.sample &&
             v.back().simultaneous_view_begin == m.simultaneous_view_begin))
        {
          return;
        }
        if (v.size() + 1 >= pass_limit) {
          if (v.back().label) {
            std::fprintf(stderr, "PassGPU missing=capacity\n");
            v.back().label = nullptr;
          }
          return;
        }
        device->functions.vkCmdWriteTimestamp(vk_command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                              pass_record->pool, uint32_t(v.size()));
        v.push_back(m);
      };
    }
    command_builder.record_commands(render_graph, *command_buffer, node_handles);
    render_graph::blas_recording = VK_NULL_HANDLE;
    render_graph::offline_node_stamp = {};
    num_nodes += node_handles.size();

    if (submit_task->submit_to_device) {
      /* Finalize current command buffer. */
      if (pass_record) {
        device->functions.vkCmdWriteTimestamp(vk_command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                              pass_record->pool, uint32_t(pass_record->spans.size()));
        pass_record->id = submit_task->timeline;
        pass_record = nullptr;
      }
      if (recording) {
        device->functions.vkCmdWriteTimestamp(vk_command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                              recording->pool, 1);
        recording->id = submit_task->timeline;
        recording = nullptr;
      }
      command_buffer->end_recording();

      uint32_t wait_semaphore_len = submit_task->wait_semaphore == VK_NULL_HANDLE ? 1 : 2;
      VkSemaphore wait_semaphores[2] = {device->vk_timeline_semaphore_,
                                        submit_task->wait_semaphore};
      uint64_t wait_semaphore_values[2] = {submit_task->timeline - 1, 0};

      uint32_t signal_semaphore_len = submit_task->signal_semaphore == VK_NULL_HANDLE ? 1 : 2;
      VkSemaphore signal_semaphores[2] = {device->vk_timeline_semaphore_,
                                          submit_task->signal_semaphore};
      uint64_t signal_semaphore_values[2] = {submit_task->timeline, 0};
      VkPipelineStageFlags pipeline_stage_flags[2] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                      submit_task->wait_dst_stage_mask};

      VkTimelineSemaphoreSubmitInfo vk_timeline_semaphore_submit_info = {
          VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
          nullptr,
          wait_semaphore_len,
          wait_semaphore_values,
          signal_semaphore_len,
          signal_semaphore_values};
      VkSubmitInfo vk_submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                     &vk_timeline_semaphore_submit_info,
                                     wait_semaphore_len,
                                     wait_semaphores,
                                     pipeline_stage_flags,
                                     1,
                                     &vk_command_buffer,
                                     signal_semaphore_len,
                                     signal_semaphores};

      CLOG_TRACE(&LOG, "Submitting %u render graph nodes to device.", uint32_t(num_nodes));
      if (trace_queue) {
        std::fprintf(stderr, "QueueSubmit id=%llu nodes=%llu cpu_us=%lld\n",
                     (unsigned long long)submit_task->timeline, (unsigned long long)num_nodes,
                     (long long)std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now().time_since_epoch()).count());
      }
      num_nodes = 0;

      VKRenderGraphWait *order = submit_task->wait_for_submission;
      VkCommandBuffer batch[2] = {vk_command_buffer, VK_NULL_HANDLE};
      VkFence signal_fence = submit_task->signal_fence;
      if (order && order->accept_external) {
        std::scoped_lock lock(order->is_submitted_mutex);
        order->sealed = true;
        if (order->external) {
          /* Only the standalone external flush can opt in. It has no
           * application fence, swapchain wait or presentation signal. */
          BLI_assert(!signal_fence && !submit_task->wait_semaphore &&
                     !submit_task->signal_semaphore && order->external_fence);
          batch[1] = order->external;
          signal_fence = order->external_fence;
          vk_submit_info.commandBufferCount = 2;
          vk_submit_info.pCommandBuffers = batch;
        }
      }
      VkResult result;
      {
        std::scoped_lock lock_queue(*device->queue_mutex_);
        result = device->functions.vkQueueSubmit(
            device->vk_queue_, 1, &vk_submit_info, signal_fence);
      }
      if (batch[1]) {
        /* Published when is_submitted is signaled under the same mutex. */
        order->external_result = result;
      }
      if (command_buffer->queries && command_buffer->queries->used) {
        command_buffer->queries->timeline = submit_task->timeline;
      }
      if (command_buffer->unprofiled) {
        std::fprintf(stderr, "EEVEE_RT_GPU submission=%llu unmeasured=%u reason=query_capacity\n",
                     static_cast<unsigned long long>(submit_task->timeline),
                     command_buffer->unprofiled);
      }
      last_submitted_timeline = submit_task->timeline;
      command_buffers_in_use.append_timeline(submit_task->timeline, vk_command_buffer);
      vk_command_buffer = VK_NULL_HANDLE;
      command_buffer.reset();
    }

    /* Release the graph's references; zero-ref resources become discardable and are flushed
     * below. */
    render_graph.deref_resources();

    /* Discard zero-ref resources, stamped with this submission's timeline: their last use is
     * in this task's commands. */
    {
      Vector<render_graph::VKResourceStateTracker::DiscardableResource> discardable =
          device->resources.pop_discardable_resources();
      device->orphaned_data.discard_resources(discardable, submit_task->timeline);
    }

    render_graph.reset();
    /* Signal only after the graph's resource references are released. Otherwise swapchain images
     * aren't dereffed in correct order. */
    if (submit_task->wait_for_submission != nullptr) {
      std::unique_lock<Mutex> lock(submit_task->wait_for_submission->is_submitted_mutex);
      submit_task->wait_for_submission->is_submitted = true;
      submit_task->wait_for_submission->is_submitted_condition.notify_one();
    }

    BLI_thread_queue_push(device->unused_render_graphs_,
                          std::move(submit_task->render_graph),
                          BLI_THREAD_QUEUE_WORK_PRIORITY_NORMAL);
    MEM_delete<VKRenderGraphSubmitTask>(submit_task);
  }
  CLOG_TRACE(&LOG, "Submission runner is being canceled");

  /* Clear command buffers and pool */
  {
    std::scoped_lock lock(*device->queue_mutex_);
    device->functions.vkDeviceWaitIdle(device->vk_device_);
  }
  collect(UINT64_MAX);
  for (Queries &q : profile) {
    if (q.pool) {
      device->functions.vkDestroyQueryPool(device->vk_device_, q.pool, nullptr);
    }
  }
  collect_passes(UINT64_MAX);
  for (auto &q : pass_queries) {
    if (q.pool) {
      device->functions.vkDestroyQueryPool(device->vk_device_, q.pool, nullptr);
    }
  }
  retire_stamps(UINT64_MAX);
  for (auto &q : stamps) {
    if (q.pool) {
      device->functions.vkDestroyQueryPool(device->vk_device_, q.pool, nullptr);
    }
  }
  command_buffers_in_use.remove_old(UINT64_MAX, [&](VkCommandBuffer vk_command_buffer) {
    command_buffers_unused.append(vk_command_buffer);
  });
  device->functions.vkFreeCommandBuffers(device->vk_device_,
                                         vk_command_pool,
                                         command_buffers_unused.size(),
                                         command_buffers_unused.data());
  device->functions.vkDestroyCommandPool(device->vk_device_, vk_command_pool, nullptr);
  CLOG_TRACE(&LOG, "Submission runner finished");
}

void VKDevice::init_submission_thread()
{
  CLOG_TRACE(&LOG, "Create submission thread");
  submission_thread_should_exit_ = false;
  submitted_render_graphs_ = BLI_thread_queue_init();
  unused_render_graphs_ = BLI_thread_queue_init();

  VkSemaphoreTypeCreateInfo vk_semaphore_type_create_info = {
      VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
  VkSemaphoreCreateInfo vk_semaphore_create_info = {
      VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &vk_semaphore_type_create_info, 0};
  functions.vkCreateSemaphore(
      vk_device_, &vk_semaphore_create_info, nullptr, &vk_timeline_semaphore_);

  submission_thread_ = std::thread(VKDevice::submission_runner, this);
}

void VKDevice::deinit_submission_thread()
{
  CLOG_TRACE(&LOG, "Stopping submission thread");
  submission_thread_should_exit_ = true;
  CLOG_TRACE(&LOG, "Waiting for completion");
  submission_thread_.join();

  while (!BLI_thread_queue_is_empty(submitted_render_graphs_)) {
    VKRenderGraphSubmitTask *submit_task = static_cast<VKRenderGraphSubmitTask *>(
        BLI_thread_queue_pop(submitted_render_graphs_));
    MEM_delete<VKRenderGraphSubmitTask>(submit_task);
  }
  BLI_thread_queue_free(submitted_render_graphs_);
  submitted_render_graphs_ = nullptr;
  BLI_thread_queue_free(unused_render_graphs_);
  unused_render_graphs_ = nullptr;

  functions.vkDestroySemaphore(vk_device_, vk_timeline_semaphore_, nullptr);
  vk_timeline_semaphore_ = VK_NULL_HANDLE;
}

/** \} */

}  // namespace gpu
}  // namespace blender
