/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cstdlib>

#include "BKE_lightprobe.h"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "DEG_depsgraph_query.hh"
#include "DNA_lightprobe_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "MEM_guardedalloc.h"
#include "RE_engine.h"
#include "RNA_prototypes.hh"

#include "device/device.h"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/stats.h"

#include "session/buffers.h"
#include "session/session.h"

#include "util/hash.h"
#include "util/log.h"
#include "util/murmurhash.h"
#include "util/path.h"
#include "util/progress.h"
#include "util/time.h"

#include "blender/display_driver.h"
#include "blender/output_driver.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

CCL_NAMESPACE_BEGIN

DeviceTypeMask BlenderSession::device_override = DEVICE_MASK_ALL;
bool BlenderSession::headless = false;
bool BlenderSession::print_render_stats = false;

BlenderSession::BlenderSession(blender::RenderEngine &b_engine,
                               blender::UserDef &b_userpref,
                               blender::Main &b_data,
                               bool preview_osl)
    : session(nullptr),
      scene(nullptr),
      sync(nullptr),
      b_engine(b_engine),
      b_userpref(b_userpref),
      b_data(&b_data),
      b_render(RE_engine_get_render_data(b_engine.re)),
      b_depsgraph(nullptr),
      b_scene(nullptr),
      b_screen(nullptr),
      b_v3d(nullptr),
      b_rv3d(nullptr),
      width(0),
      height(0),
      pixelsize(1.0f),
      preview_osl(preview_osl),
      use_developer_ui(b_userpref.experimental.use_cycles_debug &&
                       (b_userpref.flag & blender::USER_DEVELOPER_UI) != 0)
{
  /* offline render */
  background = true;
  last_redraw_time = 0.0;
  start_resize_time = 0.0;
  last_status_time = 0.0;
}

BlenderSession::BlenderSession(blender::RenderEngine &b_engine,
                               blender::UserDef &b_userpref,
                               blender::Main &b_data,
                               blender::bScreen *b_screen,
                               blender::View3D *b_v3d,
                               blender::RegionView3D *b_rv3d,
                               const int width,
                               const int height)
    : session(nullptr),
      scene(nullptr),
      sync(nullptr),
      b_engine(b_engine),
      b_userpref(b_userpref),
      b_data(&b_data),
      b_render(nullptr),
      b_depsgraph(nullptr),
      b_scene(nullptr),
      b_screen(b_screen),
      b_v3d(b_v3d),
      b_rv3d(b_rv3d),
      width(width),
      height(height),
      pixelsize(blender::U.pixelsize),
      preview_osl(false),
      use_developer_ui(b_userpref.experimental.use_cycles_debug &&
                       (b_userpref.flag & blender::USER_DEVELOPER_UI) != 0)
{
  /* 3d view render */
  background = false;
  last_redraw_time = 0.0;
  start_resize_time = 0.0;
  last_status_time = 0.0;
}

BlenderSession::~BlenderSession()
{
  free_session();
}

void BlenderSession::create_session()
{
  const SessionParams session_params = BlenderSync::get_session_params(
      b_engine, b_userpref, *b_scene, background, pixelsize);
  const SceneParams scene_params = BlenderSync::get_scene_params(
      b_userpref, *b_data, *b_scene, background, use_developer_ui);

  /* reset status/progress */
  last_status = "";
  last_error = "";
  last_progress = -1.0;
  start_resize_time = 0.0;

  /* create session */
  session = make_unique<Session>(session_params, scene_params);
  session->progress.set_update_callback([this] { tag_redraw(); });
  session->progress.set_cancel_callback([this] { test_cancel(); });
  session->set_pause(view_paused);

  /* create scene */
  scene = session->scene.get();
  scene->name = BKE_id_name(b_scene->id);

  /* create sync */
  sync = make_unique<BlenderSync>(
      b_engine, *b_data, *b_scene, scene, !background, use_developer_ui, session->progress);
  if (b_v3d) {
    sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);
  }
  else {
    sync->sync_camera(*b_render, width, height, "");
  }

  /* set buffer parameters */
  const BufferParams buffer_params = BlenderSync::get_buffer_params(
      b_v3d, b_rv3d, scene->camera, width, height);
  session->reset(session_params, buffer_params);

  /* Viewport and preview (as in, material preview) does not do tiled rendering, so can inform
   * engine that no tracking of the tiles state is needed.
   * The offline rendering will make a decision when tile is being written. The penalty of asking
   * the engine to keep track of tiles state is minimal, so there is nothing to worry about here
   * about possible single-tiled final render. */
  if ((b_engine.flag & blender::RE_ENGINE_PREVIEW) == 0 && !b_v3d) {
    b_engine.flag |= blender::RE_ENGINE_HIGHLIGHT_TILES;
  }
}

void BlenderSession::reset_session(blender::Main &b_data, blender::Depsgraph &b_depsgraph)
{
  /* Update data, scene and depsgraph pointers. These can change after undo. */
  this->b_data = &b_data;
  this->b_depsgraph = &b_depsgraph;
  this->b_scene = DEG_get_evaluated_scene(&b_depsgraph);
  if (sync) {
    sync->reset(*this->b_data, *this->b_scene);
  }

  if (preview_osl) {
    blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
    blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
    RNA_boolean_set(&cscene, "shading_system", preview_osl);
  }

  if (b_v3d) {
    this->b_render = &b_scene->r;
  }
  else {
    this->b_render = RE_engine_get_render_data(b_engine.re);
    width = render_resolution_x(*b_render);
    height = render_resolution_y(*b_render);
  }

  const bool is_new_session = (session == nullptr);
  if (is_new_session) {
    /* Initialize session and remember it was just created so not to
     * re-create it below.
     */
    create_session();
  }

  if (b_v3d) {
    /* NOTE: We need to create session, but all the code from below
     * will make viewport render to stuck on initialization.
     */
    return;
  }

  const SessionParams session_params = BlenderSync::get_session_params(
      b_engine, b_userpref, *b_scene, background, pixelsize);
  const SceneParams scene_params = BlenderSync::get_scene_params(
      b_userpref, b_data, *b_scene, background, use_developer_ui);

  if (scene->params.modified(scene_params) || session->params.modified(session_params) ||
      (this->b_render->mode & blender::R_PERSISTENT_DATA) == 0)
  {
    /* if scene or session parameters changed, it's easier to simply re-create
     * them rather than trying to distinguish which settings need to be updated
     */
    if (!is_new_session) {
      free_session();
      create_session();
    }
    return;
  }

  session->progress.reset();

  /* peak memory usage should show current render peak, not peak for all renders
   * made by this render session
   */
  session->stats.mem_peak = session->stats.mem_used;

  if (is_new_session) {
    /* Sync object should be re-created for new scene. */
    sync = make_unique<BlenderSync>(
        b_engine, b_data, *b_scene, scene, !background, use_developer_ui, session->progress);
  }
  else {
    /* Sync recalculations to do just the required updates. */
    sync->sync_recalc(b_depsgraph, b_screen, b_v3d, b_rv3d);
  }

  sync->sync_camera(*b_render, width, height, "");

  const BufferParams buffer_params = BlenderSync::get_buffer_params(
      nullptr, nullptr, scene->camera, width, height);
  session->reset(session_params, buffer_params);

  /* reset time */
  start_resize_time = 0.0;

  {
    const thread_scoped_lock lock(draw_state_.mutex);
    draw_state_.last_pass_index = -1;
  }
}

void BlenderSession::free_session()
{
  if (session) {
    session->cancel(true);
  }

  sync.reset();
  session.reset();

  display_driver_ = nullptr;
}

void BlenderSession::full_buffer_written(string_view filename)
{
  full_buffer_files_.emplace_back(filename);
}

static void add_cryptomatte_layer(blender::RenderResult &b_rr, string name, string manifest)
{
  const string identifier = string_printf("%08x",
                                          util_murmur_hash3(name.c_str(), name.length(), 0));
  const string prefix = "cryptomatte/" + identifier.substr(0, 7) + "/";

  render_add_metadata(b_rr, prefix + "name", name);
  render_add_metadata(b_rr, prefix + "hash", "MurmurHash3_32");
  render_add_metadata(b_rr, prefix + "conversion", "uint32_to_float32");
  render_add_metadata(b_rr, prefix + "manifest", manifest);
}

void BlenderSession::stamp_view_layer_metadata(Scene *scene, const string &view_layer_name)
{
  blender::RenderResult *b_rr = RE_engine_get_result(&b_engine);
  const string prefix = "cycles." + view_layer_name + ".";

  /* Configured number of samples for the view layer. */
  BKE_render_result_stamp_data(
      b_rr, (prefix + "samples").c_str(), to_string(session->params.samples).c_str());

  /* Store ranged samples information. */
  /* TODO(sergey): Need to bring this information back. */
#if 0
  if (session->tile_manager.range_num_samples != -1) {
    b_rr.stamp_data_add_field((prefix + "range_start_sample").c_str(),
                              to_string(session->tile_manager.range_start_sample).c_str());
    b_rr.stamp_data_add_field((prefix + "range_num_samples").c_str(),
                              to_string(session->tile_manager.range_num_samples).c_str());
  }
#endif

  /* Write cryptomatte metadata. */
  if (scene->film->get_cryptomatte_passes() & CRYPT_OBJECT) {
    add_cryptomatte_layer(*b_rr,
                          view_layer_name + ".CryptoObject",
                          scene->object_manager->get_cryptomatte_objects(scene));
  }
  if (scene->film->get_cryptomatte_passes() & CRYPT_MATERIAL) {
    add_cryptomatte_layer(*b_rr,
                          view_layer_name + ".CryptoMaterial",
                          scene->shader_manager->get_cryptomatte_materials(scene));
  }
  if (scene->film->get_cryptomatte_passes() & CRYPT_ASSET) {
    add_cryptomatte_layer(*b_rr,
                          view_layer_name + ".CryptoAsset",
                          scene->object_manager->get_cryptomatte_assets(scene));
  }

  /* Store synchronization and bare-render times. */
  double total_time;
  double render_time;
  session->progress.get_time(total_time, render_time);
  BKE_render_result_stamp_data(
      b_rr, (prefix + "total_time").c_str(), time_human_readable_from_seconds(total_time).c_str());
  BKE_render_result_stamp_data(b_rr,
                               (prefix + "render_time").c_str(),
                               time_human_readable_from_seconds(render_time).c_str());
  BKE_render_result_stamp_data(b_rr,
                               (prefix + "synchronization_time").c_str(),
                               time_human_readable_from_seconds(total_time - render_time).c_str());
}

void BlenderSession::render(blender::Depsgraph &b_depsgraph_)
{
  b_depsgraph = &b_depsgraph_;

  if (session->progress.get_cancel()) {
    update_status_progress();
    return;
  }

  /* Create driver to write out render results. */
  ensure_display_driver_if_needed();
  session->set_output_driver(make_unique<BlenderOutputDriver>(b_engine));

  session->full_buffer_written_cb = [&](string_view filename) { full_buffer_written(filename); };

  blender::ViewLayer &b_view_layer = *DEG_get_evaluated_view_layer(b_depsgraph);

  /* get buffer parameters */
  const SessionParams session_params = BlenderSync::get_session_params(
      b_engine, b_userpref, *b_scene, background, pixelsize);
  BufferParams buffer_params = BlenderSync::get_buffer_params(
      b_v3d, b_rv3d, scene->camera, width, height);

  /* temporary render result to find needed passes and views */
  blender::RenderResult *b_rr = RE_engine_begin_result(
      &b_engine, 0, 0, 1, 1, b_view_layer.name, nullptr);
  blender::RenderLayer *b_rlay = b_rr->layers.first();

  {
    const thread_scoped_lock lock(draw_state_.mutex);
    b_rlay_name = b_view_layer.name;

    /* Signal that the display pass is to be updated. */
    draw_state_.last_pass_index = -1;
  }

  /* Compute render passes and film settings. */
  sync->sync_render_passes(*b_rlay, b_view_layer);

  const int num_views = b_rr->views.count();

  for (const auto [view_index, b_view] : b_rr->views.enumerate()) {
    b_rview_name = b_view.name;

    buffer_params.layer = b_view_layer.name;
    buffer_params.view = b_rview_name;

    /* set the current view */
    RE_engine_active_view_set(&b_engine, b_rview_name.c_str());

    /* Force update in this case, since the camera transform on each frame changes
     * in different views. This could be optimized by somehow storing the animated
     * camera transforms separate from the fixed stereo transform. */
    if ((scene->need_motion() != Scene::MOTION_NONE) && view_index > 0) {
      sync->tag_update();
    }

    /* update scene */
    sync->sync_camera(*b_render, width, height, b_rview_name.c_str());
    sync->sync_data(*b_render,
                    *b_depsgraph,
                    b_screen,
                    b_v3d,
                    b_rv3d,
                    width,
                    height,
                    session_params.denoise_device);

    /* At the moment we only free if we are not doing multi-view
     * (or if we are rendering the last view). See #58142/D4239 for discussion.
     */
    const bool can_free_cache = (view_index == num_views - 1);
    if (can_free_cache) {
      sync->free_data_after_sync(*b_depsgraph);
    }

    builtin_images_load();

    /* Attempt to free all data which is held by Blender side, since at this
     * point we know that we've got everything to render current view layer.
     */
    if (can_free_cache) {
      free_blender_memory_if_possible();
    }

    /* Make sure all views have different noise patterns. - hardcoded value just to make it
     * random
     */
    if (view_index != 0) {
      int seed = scene->integrator->get_seed();
      seed += hash_uint2(seed, hash_uint2(view_index * 0xdeadbeef, 0));
      scene->integrator->set_seed(seed);
    }

    /* Update number of samples per layer. */
    const int samples = sync->get_layer_samples();
    const bool bound_samples = sync->get_layer_bound_samples();

    SessionParams effective_session_params = session_params;
    if (samples != 0 && (!bound_samples || (samples < session_params.samples))) {
      effective_session_params.samples = samples;
    }

    /* Update session itself. */
    session->reset(effective_session_params, buffer_params);

    /* render */
    if ((b_engine.flag & blender::RE_ENGINE_PREVIEW) == 0 && background && print_render_stats) {
      scene->enable_update_stats();
    }

    session->start();
    session->wait();

    if ((b_engine.flag & blender::RE_ENGINE_PREVIEW) == 0 && background && print_render_stats) {
      RenderStats stats;
      session->collect_statistics(&stats);
      printf("Render statistics:\n%s\n", stats.full_report().c_str());
    }

    if (session->progress.get_cancel()) {
      break;
    }
  }

  /* add metadata */
  stamp_view_layer_metadata(scene, b_rlay_name);

  /* free result without merging */
  RE_engine_end_result(&b_engine, b_rr, true, false, false);

  /* When tiled rendering is used there will be no "write" done for the tile. Forcefully clear
   * highlighted tiles now, so that the highlight will be removed while processing full frame
   * from file. */
  RE_engine_tile_highlight_clear_all(&b_engine);

  double total_time;
  double render_time;
  session->progress.get_time(total_time, render_time);
  LOG_INFO << "Total render time: " << total_time;
  LOG_INFO << "Render time (without synchronization): " << render_time;
}

void BlenderSession::render_frame_finish()
{
  /* Processing of all layers and views is done. Clear the strings so that we can communicate
   * progress about reading files and denoising them. */
  b_rlay_name = "";
  b_rview_name = "";

  if ((b_render->mode & blender::R_PERSISTENT_DATA) == 0) {
    /* Free the sync object so that it can properly dereference nodes from the scene graph before
     * the graph is freed. */
    sync.reset();

    session->device_free();
  }

  for (const string_view filename : full_buffer_files_) {
    session->process_full_buffer_from_disk(filename);
    if (check_and_report_session_error()) {
      break;
    }
  }

  for (const string_view filename : full_buffer_files_) {
    path_remove(filename);
  }

  /* Clear output driver. */
  session->set_output_driver(nullptr);
  session->full_buffer_written_cb = nullptr;

  /* The display driver is the source of drawing context for both drawing and possible graphics
   * interoperability objects in the path trace. Once the frame is finished the OpenGL context
   * might be freed form Blender side. Need to ensure that all GPU resources are freed prior to
   * that point.
   * Ideally would only do this when OpenGL context is actually destroyed, but there is no way to
   * know when this happens (at least in the code at the time when this comment was written).
   * The penalty of re-creating resources on every frame is unlikely to be noticed. */
  display_driver_ = nullptr;
  session->set_display_driver(nullptr);

  /* All the files are handled.
   * Clear the list so that this session can be re-used by Persistent Data. */
  full_buffer_files_.clear();
}

static bool bake_setup_pass(Scene *scene, const string &bake_type, const int bake_filter)
{
  Integrator *integrator = scene->integrator;
  Film *film = scene->film;

  const bool filter_direct = (bake_filter & blender::R_BAKE_PASS_FILTER_DIRECT) != 0;
  const bool filter_indirect = (bake_filter & blender::R_BAKE_PASS_FILTER_INDIRECT) != 0;
  const bool filter_color = (bake_filter & blender::R_BAKE_PASS_FILTER_COLOR) != 0;

  PassType type = PASS_NONE;
  bool use_direct_light = false;
  bool use_indirect_light = false;
  bool include_albedo = false;

  /* Data passes. */
  if (bake_type == "POSITION") {
    type = PASS_POSITION;
  }
  else if (bake_type == "NORMAL") {
    type = PASS_NORMAL;
  }
  else if (bake_type == "UV") {
    type = PASS_UV;
  }
  else if (bake_type == "ROUGHNESS") {
    type = PASS_ROUGHNESS;
  }
  else if (bake_type == "EMIT") {
    type = PASS_EMISSION;
  }
  /* Environment pass. */
  else if (bake_type == "ENVIRONMENT") {
    type = PASS_BACKGROUND;
  }
  /* AO pass. */
  else if (bake_type == "AO") {
    type = PASS_AO;
  }
  /* Shadow pass. */
  else if (bake_type == "SHADOW") {
    /* Bake as combined pass, together with marking the object as a shadow catcher. */
    type = PASS_SHADOW_CATCHER;
    film->set_use_approximate_shadow_catcher(true);

    use_direct_light = true;
    use_indirect_light = true;
    include_albedo = true;

    integrator->set_use_diffuse(true);
    integrator->set_use_glossy(true);
    integrator->set_use_transmission(true);
    integrator->set_use_emission(true);
  }
  /* Combined pass. */
  else if (bake_type == "COMBINED") {
    type = PASS_COMBINED;
    film->set_use_approximate_shadow_catcher(true);

    use_direct_light = filter_direct;
    use_indirect_light = filter_indirect;
    include_albedo = filter_color;

    integrator->set_use_diffuse((bake_filter & blender::R_BAKE_PASS_FILTER_DIFFUSE) != 0);
    integrator->set_use_glossy((bake_filter & blender::R_BAKE_PASS_FILTER_GLOSSY) != 0);
    integrator->set_use_transmission((bake_filter & blender::R_BAKE_PASS_FILTER_TRANSM) != 0);
    integrator->set_use_emission((bake_filter & blender::R_BAKE_PASS_FILTER_EMIT) != 0);
  }
  /* Light component passes. */
  else if ((bake_type == "DIFFUSE") || (bake_type == "GLOSSY") || (bake_type == "TRANSMISSION")) {
    use_direct_light = filter_direct;
    use_indirect_light = filter_indirect;
    include_albedo = filter_color;

    integrator->set_use_diffuse(bake_type == "DIFFUSE");
    integrator->set_use_glossy(bake_type == "GLOSSY");
    integrator->set_use_transmission(bake_type == "TRANSMISSION");

    if (bake_type == "DIFFUSE") {
      if (filter_direct && filter_indirect) {
        type = PASS_DIFFUSE;
      }
      else if (filter_direct) {
        type = PASS_DIFFUSE_DIRECT;
      }
      else if (filter_indirect) {
        type = PASS_DIFFUSE_INDIRECT;
      }
      else {
        type = PASS_DIFFUSE_COLOR;
      }
    }
    else if (bake_type == "GLOSSY") {
      if (filter_direct && filter_indirect) {
        type = PASS_GLOSSY;
      }
      else if (filter_direct) {
        type = PASS_GLOSSY_DIRECT;
      }
      else if (filter_indirect) {
        type = PASS_GLOSSY_INDIRECT;
      }
      else {
        type = PASS_GLOSSY_COLOR;
      }
    }
    else if (bake_type == "TRANSMISSION") {
      if (filter_direct && filter_indirect) {
        type = PASS_TRANSMISSION;
      }
      else if (filter_direct) {
        type = PASS_TRANSMISSION_DIRECT;
      }
      else if (filter_indirect) {
        type = PASS_TRANSMISSION_INDIRECT;
      }
      else {
        type = PASS_TRANSMISSION_COLOR;
      }
    }
  }

  if (type == PASS_NONE) {
    return false;
  }

  /* Create pass. */
  Pass *pass = scene->create_node<Pass>();
  pass->set_name(ustring("Combined"));
  pass->set_type(type);
  pass->set_include_albedo(include_albedo);

  /* Disable direct indirect light for performance when not needed. */
  integrator->set_use_direct_light(use_direct_light);
  integrator->set_use_indirect_light(use_indirect_light);

  /* Disable denoiser if the pass does not support it.
   * For the passes which support denoising follow the user configuration. */
  const PassInfo pass_info = Pass::get_info(type);
  if (integrator->get_use_denoise() && !pass_info.support_denoise) {
    integrator->set_use_denoise(false);
  }

  return true;
}

void BlenderSession::bake(blender::Depsgraph &b_depsgraph_,
                          blender::Object &b_object,
                          const string &bake_type,
                          const int bake_filter,
                          const int bake_width,
                          const int bake_height)
{
  b_depsgraph = &b_depsgraph_;

  /* Get session parameters. */
  const SessionParams session_params = BlenderSync::get_session_params(
      b_engine, b_userpref, *b_scene, background, pixelsize);

  /* Initialize bake manager, before we load the baking kernels. */
  scene->bake_manager->set_baking(scene, true);

  session->set_display_driver(nullptr);
  session->set_output_driver(make_unique<BlenderOutputDriver>(b_engine));
  session->full_buffer_written_cb = [&](string_view filename) { full_buffer_written(filename); };

  /* Sync scene. */
  sync->set_bake_target(b_object);
  sync->sync_camera(*b_render, width, height, "");
  sync->sync_data(*b_render,
                  *b_depsgraph,
                  b_screen,
                  b_v3d,
                  b_rv3d,
                  width,
                  height,
                  session_params.denoise_device);

  /* Save the current state of the denoiser, as it might be disabled by the pass configuration
   * (for passed which do not support denoising). */
  Integrator *integrator = scene->integrator;
  const bool was_denoiser_enabled = integrator->get_use_denoise();

  /* Add render pass that we want to bake, and name it Combined so that it is
   * used as that on the Blender side. */
  if (!bake_setup_pass(scene, bake_type, bake_filter)) {
    session->cancel(true);
  }

  /* Always use transparent background for baking. */
  scene->background->set_transparent(true);

  if (!session->progress.get_cancel()) {
    /* Load built-in images from Blender. */
    builtin_images_load();
  }

  /* Object might have been disabled for rendering or excluded in some
   * other way, in that case Blender will report a warning afterwards. */
  Object *bake_object = nullptr;
  if (!session->progress.get_cancel()) {
    for (Object *ob : scene->objects) {
      if (ob->get_is_bake_target()) {
        bake_object = ob;
        break;
      }
    }
  }

  /* For the shadow pass, temporarily mark the object as a shadow catcher. */
  const bool was_shadow_catcher = (bake_object) ? bake_object->get_is_shadow_catcher() : false;
  if (bake_object && bake_type == "SHADOW") {
    bake_object->set_is_shadow_catcher(true);
  }

  if (bake_object && !session->progress.get_cancel()) {
    /* Get buffer parameters. */
    BufferParams buffer_params;
    buffer_params.width = bake_width;
    buffer_params.height = bake_height;
    buffer_params.window_width = bake_width;
    buffer_params.window_height = bake_height;
    /* Unique layer name for multi-image baking. */
    buffer_params.layer = string_printf("bake_%d\n", bake_id++);

    /* Update session. */
    session->reset(session_params, buffer_params);

    session->progress.set_update_callback([this] { update_bake_progress(); });
  }

  /* Perform bake. Check cancel to avoid crash with incomplete scene data. */
  if (bake_object && !session->progress.get_cancel()) {
    session->start();
    session->wait();
  }

  /* Restore object state. */
  if (bake_object) {
    bake_object->set_is_shadow_catcher(was_shadow_catcher);
  }

  /* Restore the state of denoiser to before it was possibly disabled by the pass, so that the
   * next baking pass can use the original value. */
  integrator->set_use_denoise(was_denoiser_enabled);
}

void BlenderSession::synchronize(blender::Depsgraph &b_depsgraph_)
{
  /* only used for viewport render */
  if (!b_v3d) {
    return;
  }

  /* on session/scene parameter changes, we recreate session entirely */
  const SessionParams session_params = BlenderSync::get_session_params(
      b_engine, b_userpref, *b_scene, background, pixelsize);
  const SceneParams scene_params = BlenderSync::get_scene_params(
      b_userpref, *b_data, *b_scene, background, use_developer_ui);

  if (session->params.modified(session_params) || scene->params.modified(scene_params)) {
    free_session();
    create_session();
  }

  ensure_display_driver_if_needed();

  /* increase samples and render time, but never decrease */
  session->set_samples(session_params.samples);
  session->set_time_limit(session_params.time_limit);

  /* copy recalc flags, outside of mutex so we can decide to do the real
   * synchronization at a later time to not block on running updates */
  sync->sync_recalc(b_depsgraph_, b_screen, b_v3d, b_rv3d);

  /* don't do synchronization if on pause */
  if (view_paused) {
    tag_update();
    return;
  }

  /* try to acquire mutex. if we don't want to or can't, come back later */
  if (!session->ready_to_reset() || !session->scene->mutex.try_lock()) {
    tag_update();
    return;
  }

  /* data and camera synchronize */
  b_depsgraph = &b_depsgraph_;

  sync->sync_data(*b_render,
                  *b_depsgraph,
                  b_screen,
                  b_v3d,
                  b_rv3d,
                  width,
                  height,
                  session_params.denoise_device);

  if (b_rv3d) {
    sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);
  }
  else {
    sync->sync_camera(*b_render, width, height, "");
  }

  /* get buffer parameters */
  const BufferParams buffer_params = BlenderSync::get_buffer_params(
      b_v3d, b_rv3d, scene->camera, width, height);

  /* reset if needed */
  if (scene->need_reset()) {
    session->reset(session_params, buffer_params);

    /* After session reset, so device is not accessing image data anymore. */
    builtin_images_load();

    /* reset time */
    start_resize_time = 0.0;
  }

  /* unlock */
  session->scene->mutex.unlock();

  /* Start rendering thread, if it's not running already. Do this
   * after all scene data has been synced at least once. */
  session->start();
}

void BlenderSession::draw(blender::bScreen &b_screen, blender::SpaceImage &space_image)
{
  if (!session || !session->scene) {
    /* Offline render drawing does not force the render engine update, which means it's possible
     * that the Session is not created yet. */
    return;
  }

  const thread_scoped_lock lock(draw_state_.mutex);

  const int pass_index = space_image.iuser.pass;
  if (pass_index != draw_state_.last_pass_index) {
    blender::RenderPass *b_display_pass = RE_engine_pass_by_index_get(
        &b_engine, b_rlay_name.c_str(), pass_index);
    if (!b_display_pass) {
      /* Fall back to displaying the first pass, like image editor drawing does too. */
      b_display_pass = RE_engine_pass_by_index_get(&b_engine, b_rlay_name.c_str(), 0);
    }
    if (!b_display_pass) {
      return;
    }

    Scene *scene = session->scene.get();

    /* Only try to lock, so the user interface stays responsive while
     * the session thread holds the mutex. */
    const thread_scoped_lock lock(scene->mutex, std::try_to_lock);
    if (!lock) {
      return;
    }

    const Pass *pass = Pass::find(scene->passes, b_display_pass->name);
    if (!pass) {
      return;
    }

    scene->film->set_display_pass(pass->get_type());

    draw_state_.last_pass_index = pass_index;
  }

  if (display_driver_) {
    blender::PointerRNA space_image_rna_ptr = RNA_pointer_create_id_subdata(
        b_screen.id, blender::RNA_SpaceImageEditor, &space_image);
    float zoom[2];
    RNA_float_get_array(&space_image_rna_ptr, "zoom", zoom);
    display_driver_->set_zoom(zoom[0], zoom[1]);
  }

  session->draw();
}

void BlenderSession::view_pause(const bool pause)
{
  view_paused = pause;
  session->set_pause(pause);
}

void BlenderSession::view_draw(const int w, const int h)
{
  /* Update navigating state. */
  const bool dimensions_changed = (width != w || height != h || pixelsize != blender::U.pixelsize);
  const bool is_navigating = region_view3d_navigating_or_transforming(b_rv3d) ||
                             dimensions_changed;
  session->set_navigating(is_navigating);

  /* before drawing, we verify camera and viewport size changes, because
   * we do not get update callbacks for those, we must detect them here */
  if (session->ready_to_reset()) {
    bool reset = false;

    /* If dimensions changed, reset. We need to check pixel size here because
     * it's only valid during drawing, as it can change per window. */
    if (dimensions_changed) {
      if (start_resize_time == 0.0) {
        /* don't react immediately to resizes to avoid flickery resizing
         * of the viewport, and some window managers changing the window
         * size temporarily on unminimize */
        start_resize_time = time_dt();
        tag_redraw();
      }
      else if (time_dt() - start_resize_time < 0.2) {
        tag_redraw();
      }
      else {
        width = w;
        height = h;
        pixelsize = blender::U.pixelsize;
        reset = true;
      }
    }

    /* try to acquire mutex. if we can't, come back later */
    if (!session->scene->mutex.try_lock()) {
      tag_update();
    }
    else {
      /* update camera from 3d view */

      sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);

      if (scene->camera->is_modified()) {
        reset = true;
      }

      session->scene->mutex.unlock();
    }

    /* reset if requested */
    if (reset) {
      const SessionParams session_params = BlenderSync::get_session_params(
          b_engine, b_userpref, *b_scene, background, pixelsize);
      const BufferParams buffer_params = BlenderSync::get_buffer_params(
          b_v3d, b_rv3d, scene->camera, width, height);
      if (view_paused == false) {
        session->reset(session_params, buffer_params);
        start_resize_time = 0.0;
      }
    }
  }
  else {
    tag_update();
  }

  /* Pass active original Scene & Camera to BlenderDisplayDriver for native EEVEE 11-pass DOF. */
  if (display_driver_ && b_scene && b_v3d && b_rv3d) {
    blender::Scene *orig_scene = b_scene->id.orig_id ?
                                     reinterpret_cast<blender::Scene *>(b_scene->id.orig_id) :
                                     b_scene;
    blender::Object *cam_ob = nullptr;
    if (b_rv3d->persp == blender::RV3D_CAMOB) {
      cam_ob = (b_v3d->scenelock) ? orig_scene->camera : b_v3d->camera;
    }
    display_driver_->set_eevee_dof_scene_context(orig_scene, cam_ob, b_depsgraph);
  }

  /* update status and progress for 3d view draw */
  update_status_progress();

  /* draw */
  session->draw();
}

void BlenderSession::get_status(string &status, string &substatus)
{
  session->progress.get_status(status, substatus);
}

void BlenderSession::get_progress(double &progress, double &total_time, double &render_time)
{
  session->progress.get_time(total_time, render_time);
  progress = session->progress.get_progress();
}

void BlenderSession::update_bake_progress()
{
  const double progress = session->progress.get_progress();

  if (progress != last_progress) {
    RE_engine_update_progress(&b_engine, (float)progress);
    last_progress = progress;
  }
}

void BlenderSession::update_status_progress()
{
  string timestatus;
  string status;
  string substatus;
  get_status(status, substatus);
  if (background && !substatus.empty()) {
    status += " | " + substatus;
  }

  double progress;
  double total_time;
  double render_time;
  get_progress(progress, total_time, render_time);

  const float mem_used = (float)session->stats.mem_used / 1024.0f / 1024.0f;
  const float mem_peak = (float)session->stats.mem_peak / 1024.0f / 1024.0f;
  if (background) {

    if (progress > 0) {
      const double remaining_time = session->get_estimated_remaining_time();
      if (remaining_time > 0) {
        timestatus = "Remaining: " + time_human_readable_from_seconds(remaining_time) + " | ";
      }
    }

    timestatus += string_printf("Mem: %dM | ", (int)ceilf(mem_used));
  }

  const double current_time = time_dt();
  /* When rendering in a window, redraw the status at least once per second to keep things
   * up to date. For headless rendering, only report when something significant changes to
   * keep the console output readable. */
  if (status != last_status || (!headless && (current_time - last_status_time) > 1.0)) {
    RE_engine_update_stats(&b_engine, "", (timestatus + status).c_str());
    RE_engine_update_memory_stats(&b_engine, mem_used, mem_peak);
    last_status = status;
    last_status_time = current_time;
  }
  if (progress != last_progress) {
    RE_engine_update_progress(&b_engine, (float)progress);
    last_progress = progress;
  }

  check_and_report_session_error();
}

bool BlenderSession::check_and_report_session_error()
{
  if (!session->progress.get_error()) {
    return false;
  }

  const string error = session->progress.get_error_message();
  if (error != last_error) {
    /* TODO(sergey): Currently C++ RNA API doesn't let us to use mnemonic name for the variable.
     * Would be nice to have this figured out.
     *
     * For until then, 1 << 5 means RPT_ERROR. */
    RE_engine_report(&b_engine, 1 << 5, error.c_str());
    RE_engine_set_error_message(&b_engine, error.c_str());
    last_error = error;
  }

  return true;
}

void BlenderSession::tag_update()
{
  /* tell blender that we want to get another update callback */
  b_engine.flag |= blender::RE_ENGINE_DO_UPDATE;
}

void BlenderSession::tag_redraw()
{
  if (background) {
    /* update stats and progress, only for background here because
     * in 3d view we do it in draw for thread safety reasons */
    update_status_progress();

    /* offline render, redraw if timeout passed */
    if (time_dt() - last_redraw_time > 1.0) {
      b_engine.flag |= blender::RE_ENGINE_DO_DRAW;
      last_redraw_time = time_dt();
    }
  }
  else {
    /* tell blender that we want to redraw */
    b_engine.flag |= blender::RE_ENGINE_DO_DRAW;
  }
}

void BlenderSession::test_cancel()
{
  /* test if we need to cancel rendering */
  if (background) {
    if (RE_engine_test_break(&b_engine)) {
      session->progress.set_cancel("Cancelled");
    }
  }
}

void BlenderSession::free_blender_memory_if_possible()
{
  if (!background) {
    /* During interactive render we can not free anything: attempts to save
     * memory would cause things to be allocated and evaluated for every
     * updated sample.
     */
    return;
  }
  RE_engine_free_blender_memory(&b_engine);
}

void BlenderSession::ensure_display_driver_if_needed()
{
  if (display_driver_) {
    /* Driver is already created. */
    return;
  }

  if (headless) {
    /* No display needed for headless. */
    return;
  }

  if ((b_engine.flag & blender::RE_ENGINE_PREVIEW) != 0) {
    /* TODO(sergey): Investigate whether DisplayDriver can be used for the preview as well. */
    return;
  }

  unique_ptr<BlenderDisplayDriver> display_driver = make_unique<BlenderDisplayDriver>(
      b_engine, *b_scene, b_rv3d, background);
  display_driver_ = display_driver.get();
  session->set_display_driver(std::move(display_driver));
}

namespace {

class ProbeOutputDriver : public OutputDriver {
 public:
  ProbeOutputDriver(int width, int height)
      : width_(width),
        height_(height),
        combined_(size_t(width) * height * 4, 0.0f),
        depth_(size_t(width) * height, 0.0f),
        normal_(size_t(width) * height * 3, 0.0f)
  {
  }

  void write_render_tile(const Tile &tile) override
  {
    const int w = tile.size.x;
    const int h = tile.size.y;
    std::vector<float> buf_rgba(size_t(w) * h * 4, 0.0f);
    if (tile.get_pass_pixels("Combined", 4, buf_rgba.data())) {
      for (int y = 0; y < h; y++) {
        const int dy = tile.offset.y + y;
        if (dy < 0 || dy >= height_) {
          continue;
        }
        for (int x = 0; x < w; x++) {
          const int dx = tile.offset.x + x;
          if (dx < 0 || dx >= width_) {
            continue;
          }
          const size_t si = (size_t(y) * w + x) * 4;
          const size_t di = (size_t(dy) * width_ + dx) * 4;
          for (int c = 0; c < 4; c++) {
            combined_[di + c] = buf_rgba[si + c];
          }
        }
      }
    }
    std::vector<float> buf_depth(size_t(w) * h, 0.0f);
    if (tile.get_pass_pixels("Depth", 1, buf_depth.data())) {
      for (int y = 0; y < h; y++) {
        const int dy = tile.offset.y + y;
        if (dy < 0 || dy >= height_) {
          continue;
        }
        for (int x = 0; x < w; x++) {
          const int dx = tile.offset.x + x;
          if (dx < 0 || dx >= width_) {
            continue;
          }
          depth_[size_t(dy) * width_ + dx] = buf_depth[size_t(y) * w + x];
        }
      }
    }
    std::vector<float> buf_normal(size_t(w) * h * 3, 0.0f);
    if (tile.get_pass_pixels("Normal", 3, buf_normal.data())) {
      for (int y = 0; y < h; y++) {
        const int dy = tile.offset.y + y;
        if (dy < 0 || dy >= height_) {
          continue;
        }
        for (int x = 0; x < w; x++) {
          const int dx = tile.offset.x + x;
          if (dx < 0 || dx >= width_) {
            continue;
          }
          const size_t si = (size_t(y) * w + x) * 3;
          const size_t di = (size_t(dy) * width_ + dx) * 3;
          for (int c = 0; c < 3; c++) {
            normal_[di + c] = buf_normal[si + c];
          }
        }
      }
    }
  }

  void clear()
  {
    std::fill(combined_.begin(), combined_.end(), 0.0f);
    std::fill(depth_.begin(), depth_.end(), 0.0f);
    std::fill(normal_.begin(), normal_.end(), 0.0f);
  }

  const std::vector<float> &combined() const
  {
    return combined_;
  }
  const std::vector<float> &depth() const
  {
    return depth_;
  }
  const std::vector<float> &normal() const
  {
    return normal_;
  }

 private:
  int width_;
  int height_;
  std::vector<float> combined_;
  std::vector<float> depth_;
  std::vector<float> normal_;
};

}  // namespace

bool bake_lightprobe_volume_cycles(blender::Depsgraph &b_depsgraph,
                                   blender::Main &b_data,
                                   blender::Scene &b_scene,
                                   blender::UserDef &b_userpref,
                                   blender::Object &b_probe_ob,
                                   int samples,
                                   int pano_width,
                                   int pano_height,
                                   int max_bounces,
                                   float indirect_clamp,
                                   float inside_threshold,
                                   int smooth_passes,
                                   float l1_deringing,
                                   std::string &r_error)
{
  if (b_probe_ob.type != blender::OB_LIGHTPROBE || b_probe_ob.data == nullptr) {
    r_error = "Object is not a LightProbe";
    return false;
  }
  const blender::LightProbe &probe = *blender::id_cast<const blender::LightProbe *>(
      b_probe_ob.data);
  if (probe.type != blender::LIGHTPROBE_TYPE_VOLUME) {
    r_error = "LightProbe is not a Volume probe";
    return false;
  }

  blender::RenderEngineType *re_type = blender::RE_engines_find("CYCLES");
  if (re_type == nullptr) {
    r_error = "CYCLES render engine type not found";
    return false;
  }
  blender::RenderEngine *b_engine = blender::RE_engine_create(re_type);
  if (b_engine == nullptr) {
    r_error = "Failed to create temporary Cycles RenderEngine";
    return false;
  }

  const int rx = std::max(probe.grid_resolution_x, 1);
  const int ry = std::max(probe.grid_resolution_y, 1);
  const int rz = std::max(probe.grid_resolution_z, 1);
  const int64_t sample_count = int64_t(rx) * ry * rz;
  const int eff_samples = std::max(samples, 1);
  const int pw = std::max(pano_width, 8);
  const int ph = std::max(pano_height, 4);

  SessionParams session_params = BlenderSync::get_session_params(
      *b_engine, b_userpref, b_scene, true, 1.0f);
  session_params.background = true;
  session_params.headless = false;
  session_params.samples = eff_samples;
  session_params.tile_size = std::max(pw, ph);

  SceneParams scene_params = BlenderSync::get_scene_params(
      b_userpref, b_data, b_scene, true, false);
  scene_params.bvh_type = BVH_TYPE_STATIC;

  unique_ptr<Session> session = make_unique<Session>(session_params, scene_params);
  auto output_driver_ptr = make_unique<ProbeOutputDriver>(pw, ph);
  ProbeOutputDriver *output_driver = output_driver_ptr.get();
  session->set_output_driver(std::move(output_driver_ptr));

  Scene *scene = session->scene.get();
  scene->name = "CyclesProbeBake";

  BlenderSync sync(*b_engine, b_data, b_scene, scene, false, false, session->progress);
  blender::ViewLayer *b_vlay = DEG_get_evaluated_view_layer(&b_depsgraph);
  if (b_vlay == nullptr) {
    blender::RE_engine_free(b_engine);
    r_error = "No evaluated view layer";
    return false;
  }

  sync.sync_recalc(b_depsgraph, nullptr, nullptr, nullptr);
  sync.sync_data(b_scene.r, b_depsgraph, nullptr, nullptr, nullptr, pw, ph, session_params.denoise_device);
  sync.sync_view_layer(*b_vlay);
  sync.sync_integrator(*b_vlay, true, session_params.denoise_device);
  const int eff_bounces = std::clamp(max_bounces, 1, 16);
  scene->integrator->set_max_bounce(eff_bounces);
  scene->integrator->set_max_diffuse_bounce(eff_bounces);
  scene->integrator->set_max_glossy_bounce(std::min(eff_bounces, 2));
  scene->integrator->set_transparent_max_bounce(std::min(eff_bounces + 2, 6));
  scene->integrator->set_use_adaptive_sampling(false);
  scene->integrator->set_use_denoise(false);
  scene->integrator->set_ao_bounces(0);
  scene->film->set_exposure(1.0f);

  /* Ensure Combined, Depth and Normal passes exist. */
  bool has_combined = false;
  bool has_depth = false;
  bool has_normal = false;
  for (Pass *p : scene->passes) {
    if (p->get_type() == PASS_COMBINED && p->get_name() == "Combined") {
      has_combined = true;
    }
    else if (p->get_type() == PASS_DEPTH && p->get_name() == "Depth") {
      has_depth = true;
    }
    else if (p->get_type() == PASS_NORMAL && p->get_name() == "Normal") {
      has_normal = true;
    }
  }
  if (!has_combined) {
    Pass *p = scene->create_node<Pass>();
    p->set_name(ustring("Combined"));
    p->set_type(PASS_COMBINED);
    p->set_mode(PassMode::NOISY);
  }
  if (!has_depth) {
    Pass *p = scene->create_node<Pass>();
    p->set_name(ustring("Depth"));
    p->set_type(PASS_DEPTH);
    p->set_mode(PassMode::NOISY);
  }
  if (!has_normal) {
    Pass *p = scene->create_node<Pass>();
    p->set_name(ustring("Normal"));
    p->set_type(PASS_NORMAL);
    p->set_mode(PassMode::NOISY);
  }

  Camera *cam = scene->camera;
  cam->set_camera_type(CAMERA_PANORAMA);
  cam->set_panorama_type(PANORAMA_EQUIRECTANGULAR);
  cam->set_latitude_min(-M_PI_2_F);
  cam->set_latitude_max(M_PI_2_F);
  cam->set_longitude_min(-M_PI_F);
  cam->set_longitude_max(M_PI_F);
  cam->set_full_width(pw);
  cam->set_full_height(ph);
  cam->set_sensorwidth(1.0f);
  cam->set_sensorheight(1.0f);
  cam->set_use_spherical_stereo(false);
  cam->set_border_left(0.0f);
  cam->set_border_right(1.0f);
  cam->set_border_bottom(0.0f);
  cam->set_border_top(1.0f);
  cam->compute_auto_viewplane();
  cam->set_aperturesize(0.0f);
  cam->set_nearclip(0.01f);
  cam->set_farclip(10000.0f);

  const blender::float4x4 ob_mat = b_probe_ob.object_to_world();
  const blender::float3 ax = blender::math::normalize(blender::float3(ob_mat.x_axis()));
  const blender::float3 ay = blender::math::normalize(blender::float3(ob_mat.y_axis()));
  const blender::float3 az = blender::math::normalize(blender::float3(ob_mat.z_axis()));

  /* Precompute per-pixel equirectangular directions & solid angle weights. */
  std::vector<float3> dirs(size_t(pw) * ph);
  std::vector<float> omegas(size_t(pw) * ph);
  double omega_sum = 0.0;
  const float dphi = M_2PI_F / float(pw);
  const float dtheta = M_PI_F / float(ph);
  for (int y = 0; y < ph; y++) {
    const float v = (float(y) + 0.5f) / float(ph);
    const float theta = -M_PI_F * v + M_PI_F;
    const float sin_t = sinf(theta);
    const float cos_t = cosf(theta);
    const float w_row = std::max(sin_t, 1e-6f) * dphi * dtheta;
    for (int x = 0; x < pw; x++) {
      const float u = (float(x) + 0.5f) / float(pw);
      const float phi = -M_2PI_F * u + M_PI_F;
      const size_t idx = size_t(y) * pw + x;
      dirs[idx] = make_float3(sin_t * cosf(phi), sin_t * sinf(phi), cos_t);
      omegas[idx] = w_row;
      omega_sum += double(w_row);
    }
  }
  const float omega_norm = (omega_sum > 0.0) ? float((4.0 * M_PI) / omega_sum) : 1.0f;

  blender::LightProbeGridCacheFrame *cache_frame = blender::BKE_lightprobe_grid_cache_frame_create();
  cache_frame->size[0] = rx;
  cache_frame->size[1] = ry;
  cache_frame->size[2] = rz;
  cache_frame->data_layout = blender::LIGHTPROBE_CACHE_UNIFORM_GRID;
  cache_frame->irradiance.L0 = MEM_new_array_uninitialized<float[3]>(sample_count, __func__);
  cache_frame->irradiance.L1_a = MEM_new_array_uninitialized<float[3]>(sample_count, __func__);
  cache_frame->irradiance.L1_b = MEM_new_array_uninitialized<float[3]>(sample_count, __func__);
  cache_frame->irradiance.L1_c = MEM_new_array_uninitialized<float[3]>(sample_count, __func__);
  cache_frame->visibility.L0 = MEM_new_array_uninitialized<float>(sample_count, __func__);
  cache_frame->visibility.L1_a = MEM_new_array_uninitialized<float>(sample_count, __func__);
  cache_frame->visibility.L1_b = MEM_new_array_uninitialized<float>(sample_count, __func__);
  cache_frame->visibility.L1_c = MEM_new_array_uninitialized<float>(sample_count, __func__);
  cache_frame->connectivity.validity = MEM_new_array_uninitialized<uint8_t>(sample_count, __func__);

  const float eff_clamp = (indirect_clamp > 0.0f) ? indirect_clamp : probe.grid_clamp_indirect;
  const float eff_inside_thr = std::clamp(inside_threshold, 0.1f, 0.99f);
  const float eff_dering = std::clamp(l1_deringing, 0.1f, 1.5f);
  const BufferParams buffer_params = BlenderSync::get_buffer_params(
      nullptr, nullptr, cam, pw, ph);

  /* Cell size metrics for bounded anti-wall-clipping probe offset. */
  const float cell_x = 2.0f * blender::math::length(blender::float3(ob_mat.x_axis())) /
                       float(rx + 1);
  const float cell_y = 2.0f * blender::math::length(blender::float3(ob_mat.y_axis())) /
                       float(ry + 1);
  const float cell_z = 2.0f * blender::math::length(blender::float3(ob_mat.z_axis())) /
                       float(rz + 1);
  const float min_cell = std::min(cell_x, std::min(cell_y, cell_z));
  const float wall_margin = std::clamp(min_cell * 0.22f, 0.04f, 0.25f);
  const float max_nudge = std::clamp(min_cell * 0.45f, 0.06f, 0.45f);
  const int total_px = pw * ph;

  struct ProbeSampleResult {
    float3 sh_L0 = zero_float3();
    float3 sh_L1_a = zero_float3();
    float3 sh_L1_b = zero_float3();
    float3 sh_L1_c = zero_float3();
    float close_frac = 0.0f;
    float tight_frac = 0.0f;
    float min_hit_dist = 1e9f;
    blender::float3 min_hit_dir = blender::float3(0.0f);
    blender::float3 wall_push_dir = blender::float3(0.0f);
    blender::float3 open_dir = blender::float3(0.0f);
    bool ok = true;
  };

  auto sample_probe_at = [&](const blender::float3 &pos) -> ProbeSampleResult {
    ProbeSampleResult res;
    Transform cam_tfm;
    cam_tfm.x = make_float4(ax.x, ay.x, az.x, pos.x);
    cam_tfm.y = make_float4(ax.y, ay.y, az.y, pos.y);
    cam_tfm.z = make_float4(ax.z, ay.z, az.z, pos.z);
    cam->set_matrix(cam_tfm);
    cam->tag_modified();

    output_driver->clear();
    session->reset(session_params, buffer_params);
    session->start();
    session->wait();

    if (session->progress.get_error()) {
      res.ok = false;
      return res;
    }

    const std::vector<float> &comb = output_driver->combined();
    const std::vector<float> &depth = output_driver->depth();
    const std::vector<float> &norm = output_driver->normal();

    double close_omega = 0.0;
    double tight_omega = 0.0;
    double total_omega = 0.0;

    for (int p = 0; p < total_px; p++) {
      float3 rad = make_float3(
          comb[size_t(p) * 4 + 0], comb[size_t(p) * 4 + 1], comb[size_t(p) * 4 + 2]);
      if (eff_clamp > 0.0f) {
        const float luma = std::max(rad.x, std::max(rad.y, rad.z));
        if (luma > eff_clamp) {
          rad *= eff_clamp / luma;
        }
      }
      const float w = omegas[p] * omega_norm;
      total_omega += double(w);
      const float3 lL = dirs[p];
      const blender::float3 wdir = ax * lL.x + ay * lL.y + az * lL.z;

      const float d = depth[p];
      const bool hit_geo = (d > 0.0f && d < 1e8f);
      if (hit_geo && d < res.min_hit_dist) {
        res.min_hit_dist = d;
        res.min_hit_dir = wdir;
      }
      if (hit_geo && d < 0.03f) {
        tight_omega += double(w);
      }
      if (hit_geo && d < wall_margin) {
        close_omega += double(w);
        const blender::float3 n_w(
            norm[size_t(p) * 3 + 0], norm[size_t(p) * 3 + 1], norm[size_t(p) * 3 + 2]);
        const float n_len = blender::math::length(n_w);
        const float prox_w = (1.0f - d / wall_margin) * w;
        if (n_len > 1e-4f) {
          res.wall_push_dir += (n_w / n_len) * prox_w;
        }
        else {
          res.wall_push_dir -= wdir * prox_w;
        }
      }
      else {
        const float open_d = hit_geo ? std::min(d, min_cell * 2.0f) : (min_cell * 2.0f);
        res.open_dir += wdir * (w * open_d);
      }

      res.sh_L0 += rad * (0.282094792f * w);
      res.sh_L1_a += rad * (-0.488602512f * lL.y * w);
      res.sh_L1_b += rad * (0.488602512f * lL.z * w);
      res.sh_L1_c += rad * (-0.488602512f * lL.x * w);
    }

    res.close_frac = (total_omega > 0.0) ? float(close_omega / total_omega) : 0.0f;
    res.tight_frac = (total_omega > 0.0) ? float(tight_omega / total_omega) : 0.0f;
    return res;
  };

  for (int iz = 0; iz < rz; iz++) {
    for (int iy = 0; iy < ry; iy++) {
      for (int ix = 0; ix < rx; ix++) {
        const float ls_x = (float(ix + 1) / float(rx + 1)) * 2.0f - 1.0f;
        const float ls_y = (float(iy + 1) / float(ry + 1)) * 2.0f - 1.0f;
        const float ls_z = (float(iz + 1) / float(rz + 1)) * 2.0f - 1.0f;
        const blender::float3 P = blender::math::transform_point(
            ob_mat, blender::float3(ls_x, ls_y, ls_z));

        ProbeSampleResult best = sample_probe_at(P);
        if (!best.ok) {
          r_error = session->progress.get_error_message();
          blender::BKE_lightprobe_grid_cache_frame_free(cache_frame);
          session->set_output_driver(nullptr);
          blender::RE_engine_free(b_engine);
          return false;
        }

        /* Anti-wall-clipping probe offset: if a voxel is grazing or embedded inside a wall,
         * nudge it within half a voxel cell toward open space (or out the nearest wall face)
         * and keep the nudged sample if it strictly improves unoccluded clearance. */
        if (best.close_frac > 0.12f) {
          blender::float3 escape_dir(0.0f);
          float nudge_dist = 0.0f;
          if (best.close_frac > 0.60f && best.min_hit_dist < max_nudge) {
            /* Enclosed inside a thin wall: punch out through the nearest face. */
            escape_dir = best.min_hit_dir;
            nudge_dist = std::min(best.min_hit_dist + 0.05f, max_nudge);
          }
          else {
            const float push_len = blender::math::length(best.wall_push_dir);
            const float open_len = blender::math::length(best.open_dir);
            if (push_len > 1e-4f) {
              escape_dir = best.wall_push_dir / push_len;
            }
            if (open_len > 1e-4f) {
              escape_dir += (best.open_dir / open_len) * 0.5f;
            }
            nudge_dist = std::min(std::max(wall_margin - best.min_hit_dist, 0.05f), max_nudge);
          }

          const float esc_len = blender::math::length(escape_dir);
          if (esc_len > 1e-4f && nudge_dist > 1e-3f) {
            const blender::float3 P_nudged = P + (escape_dir / esc_len) * nudge_dist;
            ProbeSampleResult nudged = sample_probe_at(P_nudged);
            if (!nudged.ok) {
              r_error = session->progress.get_error_message();
              blender::BKE_lightprobe_grid_cache_frame_free(cache_frame);
              session->set_output_driver(nullptr);
              blender::RE_engine_free(b_engine);
              return false;
            }
            const float orig_score = best.tight_frac * 2.0f + best.close_frac;
            const float nudged_score = nudged.tight_frac * 2.0f + nudged.close_frac;
            if (nudged_score + 0.02f < orig_score) {
              best = nudged;
            }
          }
        }

        float3 sh_L0 = best.sh_L0;
        float3 sh_L1_a = best.sh_L1_a;
        float3 sh_L1_b = best.sh_L1_b;
        float3 sh_L1_c = best.sh_L1_c;

        /* SH L1 de-ringing to prevent negative/black ringing around bright lights. */
        for (int c = 0; c < 3; c++) {
          const float l0_c = std::max((&sh_L0.x)[c], 0.0f);
          (&sh_L0.x)[c] = l0_c;
          const float l1a = (&sh_L1_a.x)[c];
          const float l1b = (&sh_L1_b.x)[c];
          const float l1c = (&sh_L1_c.x)[c];
          const float l1_mag = sqrtf(l1a * l1a + l1b * l1b + l1c * l1c);
          const float max_l1 = l0_c * eff_dering;
          if (l1_mag > max_l1 && l1_mag > 1e-8f) {
            const float s = max_l1 / l1_mag;
            (&sh_L1_a.x)[c] = l1a * s;
            (&sh_L1_b.x)[c] = l1b * s;
            (&sh_L1_c.x)[c] = l1c * s;
          }
        }

        const int64_t idx = int64_t(ix) + int64_t(iy) * rx + int64_t(iz) * rx * ry;
        cache_frame->irradiance.L0[idx][0] = sh_L0.x;
        cache_frame->irradiance.L0[idx][1] = sh_L0.y;
        cache_frame->irradiance.L0[idx][2] = sh_L0.z;
        cache_frame->irradiance.L1_a[idx][0] = sh_L1_a.x;
        cache_frame->irradiance.L1_a[idx][1] = sh_L1_a.y;
        cache_frame->irradiance.L1_a[idx][2] = sh_L1_a.z;
        cache_frame->irradiance.L1_b[idx][0] = sh_L1_b.x;
        cache_frame->irradiance.L1_b[idx][1] = sh_L1_b.y;
        cache_frame->irradiance.L1_b[idx][2] = sh_L1_b.z;
        cache_frame->irradiance.L1_c[idx][0] = sh_L1_c.x;
        cache_frame->irradiance.L1_c[idx][1] = sh_L1_c.y;
        cache_frame->irradiance.L1_c[idx][2] = sh_L1_c.z;

        /* Combined pass already captures world lighting + indirect bounces, so mask distant
         * world light inside the baked volume to override rather than double-count it. */
        cache_frame->visibility.L0[idx] = 0.0f;
        cache_frame->visibility.L1_a[idx] = 0.0f;
        cache_frame->visibility.L1_b[idx] = 0.0f;
        cache_frame->visibility.L1_c[idx] = 0.0f;

        const float effective_occ = std::max(best.tight_frac, best.close_frac * 0.85f);
        const float val_f = 1.0f - std::clamp((effective_occ - eff_inside_thr) / 0.25f, 0.0f, 1.0f);
        cache_frame->connectivity.validity[idx] = uint8_t(
            std::clamp(val_f * 255.0f + 0.5f, 0.0f, 255.0f));
      }
    }
  }

  /* Inpaint invalid (buried) probes from 6-connected valid neighbors to eliminate black leaks. */
  {
    std::vector<uint8_t> has_data(size_t(sample_count), 0);
    for (int64_t i = 0; i < sample_count; i++) {
      has_data[i] = (cache_frame->connectivity.validity[i] > 16) ? 1 : 0;
    }
    const int dx[6] = {-1, 1, 0, 0, 0, 0};
    const int dy[6] = {0, 0, -1, 1, 0, 0};
    const int dz[6] = {0, 0, 0, 0, -1, 1};
    for (int pass = 0; pass < 3; pass++) {
      std::vector<uint8_t> next_data = has_data;
      for (int iz = 0; iz < rz; iz++) {
        for (int iy = 0; iy < ry; iy++) {
          for (int ix = 0; ix < rx; ix++) {
            const int64_t idx = int64_t(ix) + int64_t(iy) * rx + int64_t(iz) * rx * ry;
            if (has_data[idx]) {
              continue;
            }
            float3 a0 = zero_float3(), a1 = zero_float3(), a2 = zero_float3(), a3 = zero_float3();
            int count = 0;
            for (int k = 0; k < 6; k++) {
              const int nx = ix + dx[k], ny = iy + dy[k], nz = iz + dz[k];
              if (nx < 0 || nx >= rx || ny < 0 || ny >= ry || nz < 0 || nz >= rz) {
                continue;
              }
              const int64_t nidx = int64_t(nx) + int64_t(ny) * rx + int64_t(nz) * rx * ry;
              if (has_data[nidx]) {
                for (int c = 0; c < 3; c++) {
                  (&a0.x)[c] += cache_frame->irradiance.L0[nidx][c];
                  (&a1.x)[c] += cache_frame->irradiance.L1_a[nidx][c];
                  (&a2.x)[c] += cache_frame->irradiance.L1_b[nidx][c];
                  (&a3.x)[c] += cache_frame->irradiance.L1_c[nidx][c];
                }
                count++;
              }
            }
            if (count > 0) {
              const float inv = 1.0f / float(count);
              for (int c = 0; c < 3; c++) {
                cache_frame->irradiance.L0[idx][c] = (&a0.x)[c] * inv;
                cache_frame->irradiance.L1_a[idx][c] = (&a1.x)[c] * inv;
                cache_frame->irradiance.L1_b[idx][c] = (&a2.x)[c] * inv;
                cache_frame->irradiance.L1_c[idx][c] = (&a3.x)[c] * inv;
              }
              next_data[idx] = 1;
            }
          }
        }
      }
      has_data.swap(next_data);
    }
  }

  /* Optional spatial SH smoothing passes to remove voxel stepping and MC noise. */
  const int eff_smooth = std::clamp(smooth_passes, 0, 8);
  if (eff_smooth > 0 && sample_count > 1) {
    std::vector<float> tmp_L0(size_t(sample_count) * 3);
    std::vector<float> tmp_L1a(size_t(sample_count) * 3);
    std::vector<float> tmp_L1b(size_t(sample_count) * 3);
    std::vector<float> tmp_L1c(size_t(sample_count) * 3);
    const int dx[6] = {-1, 1, 0, 0, 0, 0};
    const int dy[6] = {0, 0, -1, 1, 0, 0};
    const int dz[6] = {0, 0, 0, 0, -1, 1};
    for (int pass = 0; pass < eff_smooth; pass++) {
      for (int iz = 0; iz < rz; iz++) {
        for (int iy = 0; iy < ry; iy++) {
          for (int ix = 0; ix < rx; ix++) {
            const int64_t idx = int64_t(ix) + int64_t(iy) * rx + int64_t(iz) * rx * ry;
            float3 s0 = zero_float3(), s1 = zero_float3(), s2 = zero_float3(), s3 = zero_float3();
            float wsum = 0.0f;
            for (int c = 0; c < 3; c++) {
              (&s0.x)[c] = cache_frame->irradiance.L0[idx][c] * 2.0f;
              (&s1.x)[c] = cache_frame->irradiance.L1_a[idx][c] * 2.0f;
              (&s2.x)[c] = cache_frame->irradiance.L1_b[idx][c] * 2.0f;
              (&s3.x)[c] = cache_frame->irradiance.L1_c[idx][c] * 2.0f;
            }
            wsum += 2.0f;
            for (int k = 0; k < 6; k++) {
              const int nx = ix + dx[k], ny = iy + dy[k], nz = iz + dz[k];
              if (nx < 0 || nx >= rx || ny < 0 || ny >= ry || nz < 0 || nz >= rz) {
                continue;
              }
              const int64_t nidx = int64_t(nx) + int64_t(ny) * rx + int64_t(nz) * rx * ry;
              const float nw = 0.25f + 0.75f * (float(cache_frame->connectivity.validity[nidx]) / 255.0f);
              for (int c = 0; c < 3; c++) {
                (&s0.x)[c] += cache_frame->irradiance.L0[nidx][c] * nw;
                (&s1.x)[c] += cache_frame->irradiance.L1_a[nidx][c] * nw;
                (&s2.x)[c] += cache_frame->irradiance.L1_b[nidx][c] * nw;
                (&s3.x)[c] += cache_frame->irradiance.L1_c[nidx][c] * nw;
              }
              wsum += nw;
            }
            const float inv = 1.0f / wsum;
            for (int c = 0; c < 3; c++) {
              tmp_L0[size_t(idx) * 3 + c] = (&s0.x)[c] * inv;
              tmp_L1a[size_t(idx) * 3 + c] = (&s1.x)[c] * inv;
              tmp_L1b[size_t(idx) * 3 + c] = (&s2.x)[c] * inv;
              tmp_L1c[size_t(idx) * 3 + c] = (&s3.x)[c] * inv;
            }
          }
        }
      }
      for (int64_t i = 0; i < sample_count; i++) {
        for (int c = 0; c < 3; c++) {
          cache_frame->irradiance.L0[i][c] = tmp_L0[size_t(i) * 3 + c];
          cache_frame->irradiance.L1_a[i][c] = tmp_L1a[size_t(i) * 3 + c];
          cache_frame->irradiance.L1_b[i][c] = tmp_L1b[size_t(i) * 3 + c];
          cache_frame->irradiance.L1_c[i][c] = tmp_L1c[size_t(i) * 3 + c];
        }
      }
    }
  }

  session->set_output_driver(nullptr);
  session->device_free();
  blender::RE_engine_free(b_engine);

  blender::Object *orig_ob = DEG_get_original(&b_probe_ob);
  if (orig_ob->lightprobe_cache == nullptr) {
    blender::BKE_lightprobe_cache_create(orig_ob);
  }
  if (orig_ob->lightprobe_cache->grid_static_cache != nullptr) {
    blender::BKE_lightprobe_grid_cache_frame_free(orig_ob->lightprobe_cache->grid_static_cache);
  }
  orig_ob->lightprobe_cache->grid_static_cache = cache_frame;
  orig_ob->lightprobe_cache->cache_type = blender::LIGHTPROBE_CACHE_TYPE_STATIC;
  orig_ob->lightprobe_cache->dirty = 0;

  return true;
}

CCL_NAMESPACE_END
