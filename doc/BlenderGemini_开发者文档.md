# BlenderGemini 5.3 开发者技术文档

> **版本号**：`gemini-5.3.v0.34`（P17，基于 Blender 5.3.0 `02f0899d78e`）  
> **代码库根目录**：`D:\Blender_EEVEE_OIDN\blender`（实验性 HWRT / P17 开发工作树位于 `D:\Blender_EEVEE_OIDN\hwrt\blender`）  
> **Release 构建与安装目录**：`D:\Blender_EEVEE_OIDN\hwrt\packages\EEVEE_P17\runtime`（独立构建；主构建目录 `D:\Blender_EEVEE_OIDN\build_windows_x64_vc17_Release`）  
> **基准提交**：基于 Blender 5.3.0 (`02f0899d78e` `Release: Bump to 5.3 release`)  
> **本版增量概览（相对 `v0.20`）**：在 `EEVEE_RT` 独立硬件光追引擎基础上合入 **P10–P17 全链路性能与画质优化**：离线动画跨帧复用合成器求值器与着色器缓存、VSM 整页裁剪与多灯调度、动态网格 `20³` 重心分箱局部阴影失效与方向光 GPU 簇正交保守投影、Vulkan 视口并行法线/切线与 MikkTSpace 单 UV 直接入口、合成器 `Levels` 按需归约与 `1×1` 全精度 GPU 纹理广播、`RTSceneModule` 动态网格 75% 阈值局部区间更新/并行打包/脏区映射上传、Vulkan 最多 128 个单三角网格 BLAS 合批构建（`EEVEE_SERIAL_BLAS=1` / `EEVEE_SERIAL_VIEW_RT=1` 可调回退），以及 P17 的 DDGI 探针加权合力防抖重定位与分类滞回、细网格（1–2 px）体积光 `2×2` 分层深度抖动与散射 4 邻域反差保边滤波。  
> **文档目标**：为后续在其他工作区或新对话中进行功能迭代、Bug 修复与模块扩展提供准确的代码定位、数据流契约与编译验证指南。

---

## 目录索引

1. [系统整体架构与渲染管线挂接点](#一-系统整体架构与渲染管线挂接点)
2. [代码库修改全景索引（按子系统分类）](#二-代码库修改全景索引按子系统分类)
3. [核心底层机制：`node_tree_update` 与预设双向联动](#三-核心底层机制node_tree_update-与预设双向联动)
4. [模块一：`gemini_node` 14 节点 GPU 合成器架构 (`compositor_gemini.glsl` / `compositor_film_grain.glsl` / `compositor_custom_lut.glsl`)](#四-模块一gemini_node-14-节点-gpu-合成器架构)
5. [模块二：EEVEE NPR 与可编程 GLSL 着色系统（实验性功能）(`GLSL_NPR` + 全局参数 + `GLSLFunction`)](#五-模块二eevee-npr-与可编程-glsl-着色系统实验性功能)
6. [模块三：EEVEE & Cycles 高级物理光学景深 (`Optical Bokeh FX 2.0`) 与 Cycles「不参考景深」桥接](#六-模块三eevee--cycles-高级物理光学景深与-cycles不参考景深桥接)
7. [模块四：EEVEE 物理相机 Brown-Conrady 5 参数畸变](#七-模块四eevee-物理相机-brown-conrady-畸变)
8. [模块五：EEVEE 实时 JFA + Freestyle 描边与 `OutlineControl`](#八-模块五eevee-实时-jfa--freestyle-描边与-outlinecontrol)
9. [模块六：EEVEE 实时传送门画中画 (`Ray Portal` / `PortalModule`)](#九-模块六eevee-实时传送门画中画-portalmodule)
10. [模块七：EEVEE & Cycles 灯光投影 (`LightProjection`) 与自定义衰减](#十-模块七eevee--cycles-灯光投影与自定义衰减)
11. [模块八：EEVEE 原理化 / 光泽 BSDF 各向异性高光](#十一-模块八eevee-原理化--光泽-bsdf-各向异性高光)
12. [模块九：Cycles DLSS 降噪器与 `Light Probe RT` 路径追踪烘焙](#十二-模块九cycles-dlss-降噪器与-light-probe-rt-烘焙)
13. [模块十：全局 Custom LUT (`imbuf` / `OCIO`) 与合成器 `Gemini LUTs` 节点](#十三-模块十全局-custom-lut-与合成器-gemini-luts)
14. [模块十一：命令行后台渲染 (`CLI Render`)、兼容性开关与版本迁移](#十四-模块十一命令行后台渲染兼容性开关与版本迁移)
15. [模块十二：EEVEE 硬件光追动态全局光照 (`DDGI`) 与可见性位掩码遮挡 (`VBAO`)](#十五-模块十二eevee-硬件光追动态全局光照-ddgi-与可见性位掩码遮挡-vbao)
16. [模块十三：EEVEE_RT 独立硬件光追渲染引擎 (`HWRT`) [实验性]](#十六-模块十三eevee_rt-独立硬件光追渲染引擎-hwrt-实验性)
17. [模块十四：EEVEE 硬件光追次表面厚度估计 (`RT Thickness` / `RTSSS`)](#十七-模块十四eevee-硬件光追次表面厚度估计-rt-thickness--rtsss)
18. [模块十五：EEVEE OIDN 光照降噪与 NVIDIA DLAA 抗锯齿管线](#十八-模块十五eevee-oidn-光照降噪与-nvidia-dlaa-抗锯齿管线)
19. [模块十六：EEVEE 阴影改进（局部高精度投影、亚纹素抖动、阴影降噪与 Vulkan 管线优化）](#十九-模块十六eevee-阴影改进局部高精度投影亚纹素抖动阴影降噪与-vulkan-管线优化)
20. [模块十七：EEVEE 硬件光追混合 / 纯硬件反射 (`HWRT Reflections`)](#二十-模块十七eevee-硬件光追混合--纯硬件反射-hwrt-reflections)
21. [模块十八：EEVEE 离线动画渲染与 Vulkan 帧间性能全链路优化](#二十一-模块十八eevee-离线动画渲染与-vulkan-帧间性能全链路优化)
22. [关键资源槽位、枚举 ID 与 `gemini_mode` 注册表](#二十二-关键资源槽位枚举-id-与-gemini_mode-注册表)
23. [二次开发实操指南 (How-to Recipes)](#二十三-二次开发实操指南-how-to-recipes)
24. [构建、NTFS 热重命名、回归测试与开发红线](#二十四-构建ntfs-热重命名回归测试与开发红线)

---

## 一、 系统整体架构与渲染管线挂接点

```mermaid
flowchart TD
  DNA["DNA & RNA 数据模型 (Camera / Scene / Light / Object / Node / UserDef)"] --> DEG["Depsgraph & node_tree_update (NTREE_CHANGED_SOCKET_PROPERTY)"]
  DEG --> MAT_EVAL["GPU Codegen & 材质编译 (gpu_codegen.cc / gpu_node_graph.cc)"]
  MAT_EVAL --> SHD_NODES["定制材质节点 (GLSL_NPR / GLSLFunction / OutlineControl / LightProjection / Aniso BSDF)"]

  SHD_NODES --> EEVEE_PIPE["EEVEE 实时管线 (eevee_instance.cc / eevee_pipeline.cc)"]
  EEVEE_PIPE --> PORTAL["PortalModule (最多8路画中画Capture)"]
  EEVEE_PIPE --> COOKIE["Light Cookie Atlas (2048/4096x16) & LightBlocker 3D SDF + Overrides"]
  EEVEE_PIPE --> DDGI["RTSceneModule -> DDGIModule (Gobo/Blocker/Emission) & HWRT Reflections (1-2 Bounce + Hit Textures) & VBAO"]
  EEVEE_PIPE --> HWRT_ENG["EEVEE_RT 独立引擎 (实验性: 光追阴影 / Diffuse GI / SHaRC / NRD / DLSS SR&RR / OptiX)"]
  EEVEE_PIPE --> RTSSS["RTThicknessModule (Vulkan/Metal rayQuery SSS厚度 + 联合双边/线性深度EMA)"]
  EEVEE_PIPE --> SHDW_DEN["ShadowFilter (泊松盘 + 5点双边 + 交互时域 + À-Trous)"]
  EEVEE_PIPE --> DOF["DepthOfField (Optical Bokeh FX 2.0 + 边缘锐度/全分辨率Scatter)"]
  EEVEE_PIPE --> OUTLINE["OutlineModule (Detect -> JFA -> Resolve)"]
  EEVEE_PIPE --> FILM["eevee_film (OIDN漫反射降噪 -> Vulkan NGX DLAA -> Brown-Conrady精确二分畸变 + 离线零拷贝/多线程回读)"]

  DNA --> CYCLES_EXT["Cycles 扩展管线"]
  SHD_NODES --> CYCLES_EXT
  CYCLES_EXT --> DLSS["DLSSDenoiser (NVIDIA RTX Ray Reconstruction)"]
  CYCLES_EXT --> PROBE_RT["bake_lightprobe_volume_cycles (Light Probe RT)"]
  CYCLES_EXT --> CYC_PROJ["shader.cpp (LightProjection 子图翻译) & blocker.h (Light Blocker/Override)"]
  CYCLES_EXT --> CYC_DOF["Cycles Ignore DOF Bridge (DRW_cycles_dof -> EEVEE 11-Pass DepthOfField)"]
  CYC_DOF --> DOF

  FILM --> COMP["GPU 合成器管线"]
  COMP --> GEMINI_12["gemini_node 12节点 (compositor_gemini_uber / 42-43 1/4降采样)"]
  COMP --> COMP_FG["Gemini 胶片颗粒 (CompositorNodeFilmGrain / GPU+CPU 双端)"]
  COMP --> COMP_LUT["Gemini LUTs (CompositorNodeCustomLUT / imbuf/custom_lut.cc)"]
  GEMINI_12 --> DISPLAY["OCIO 显示变换 (gpu_shader_display_transform_frag.glsl + Custom LUT)"]
  COMP_FG --> DISPLAY
  COMP_LUT --> DISPLAY
```

---

## 二、 代码库修改全景索引（按子系统分类）

| 子系统 | 核心修改与新增文件 |
| :--- | :--- |
| **DNA / RNA / Versioning** | `DNA_camera_types.h`, `DNA_color_types.h`, `DNA_light_types.h`, `DNA_lightprobe_types.h`, `DNA_node_types.h`, `DNA_object_types.h`, `DNA_scene_types.h`, `DNA_userdef_types.h`, `rna_camera.cc`, `rna_color.cc`, `rna_light.cc`, `rna_lightprobe.cc`, `rna_node_socket.cc`, `rna_nodetree.cc`, `rna_object.cc`, `rna_scene.cc`, `rna_userdef.cc`, `versioning_503.cc` |
| **BlenKernel / Depsgraph** | `BKE_light_linking.h`, `light_linking.cc`, `BKE_node_legacy_types.hh`, `BKE_node_runtime.hh`, `camera.cc`, `light.cc`, `lightprobe.cc`, `node.cc`, `node_tree_update.cc`, `object.cc`, `deg_builder_nodes.cc`, `deg_builder_relations.cc` |
| **GPU 光追、DLAA/NRD/OptiX、Vulkan 性能与材质 Codegen** | `GPU_dlaa.hh` / `gpu_dlaa.cc` / `vk_dlaa.cc`（支持 DLAA 与 DLSS SR/RR）, `GPU_nrd.hh` / `gpu_nrd.cc`（NRD 桥接）, `eevee_optix_bridge.h`（OptiX 互操作）, `GPU_pipeline_warmup.hh` / `vk_pipeline_pool.cc`（管线并行预热与本地缓存）, `vk_device.{cc,hh}`, `vk_device_submission.cc`, `vk_texture_pool.cc`, `vk_data_conversion.cc`, `GHOST_ContextVK.cc`, `GPU_ray_tracing.hh`, `vk_ray_tracing.hh/.cc`（含程序化 AABB BLAS 与实例非透明标记）, `mtl_ray_tracing.hh/.mm`, `GPU_material.hh`, `gpu_codegen.cc`, `gpu_material.cc`, `gpu_node_graph.cc/.hh`, `gpu_shader_codegen_lib.glsl`, `gpu_shader_material_glsl_npr.bsl.hh`（新增）, `gpu_shader_material_light_projection*.bsl.hh`（新增）, `gpu_shader_material_outline_control.bsl.hh`（新增）, `gpu_shader_material_emission.bsl.hh`, `gpu_shader_material_principled.bsl.hh`, `gpu_shader_material_subsurface_scattering.bsl.hh`, `gpu_shader_material_glossy.bsl.hh`, `gpu_shader_material_open_pbr_util.bsl.hh`, `gpu_shader_material_ray_portal.bsl.hh` |
| **Nodes & Editor** | `node_composite_gemini.cc`（新增）, `node_composite_film_grain.cc`（新增）, `node_composite_custom_lut.cc`（新增）, `node_shader_glsl_npr.cc`（新增）, `node_shader_glsl_function.cc`（新增）, `node_shader_light_projection.cc`（新增）, `node_shader_outline_control.cc`（新增）, `node_shader_bsdf_principled.cc`, `node_shader_emission.cc`, `node_shader_subsurface_scattering.cc`, `node_edit.cc`, `node_intern.hh`, `node_ops.cc`, `object_add.cc`, `object_light_linking_ops.cc`, `object_intern.hh`, `object_ops.cc` |
| **Compositor** | `compositor_gemini.glsl`（新增）, `infos/compositor_gemini_infos.hh`（新增）, `compositor_film_grain.glsl`（新增）, `infos/compositor_film_grain_infos.hh`（新增）, `compositor_custom_lut.glsl`（新增）, `infos/compositor_custom_lut_infos.hh`（新增）, `CMakeLists.txt`, `shaders/CMakeLists.txt` |
| **EEVEE / EEVEE_RT 引擎与 Render 帧管线** | `DRW_cycles_dof.hh`（新增）, `eevee_cycles_dof.cc`（新增）, `eevee_oidn.cc`（新增）, `eevee_hwrt/{hwrt_engine.{hh,cc},hwrt_gi.cc,hwrt_cache.cc,hwrt_denoise.cc,hwrt_film.{hh,cc},hwrt_film_offline.cc,hwrt_film_sequence.{hh,cc},hwrt_proxy.cc,hwrt_options.hh}`（实验性独立引擎）, `eevee_ddgi.{cc,hh}` / `eevee_ddgi_accel.{cc,hh}` (`RTSceneModule`) / `eevee_ddgi_shared.hh`（新增）, `eevee_vbao.{cc,hh}` / `eevee_vbao_shared.hh`（新增）, `eevee_rt_thickness.{cc,hh}` / `eevee_rt_thickness_shared.hh`（新增）, `eevee_outline.cc/.hh`（新增）, `eevee_portal.cc/.hh`（新增）, `eevee_camera.*`, `eevee_depth_of_field.*`, `eevee_engine.cc`, `eevee_film.*`, `eevee_light.*`, `eevee_lightprobe.cc`, `eevee_raytrace.*`, `eevee_sampling.cc`, `eevee_shadow.*`, `eevee_instance.cc/.hh`, `eevee_pipeline.*`, `eevee_renderbuffers.*`, `eevee_shader.cc/.hh`, `eevee_sync.cc`, `eevee_view.cc/.hh`, `overlay_lightprobe.hh`, `RE_engine.h`, `render/intern/{engine.cc,pipeline.cc,render_result.h,render_result.cc}`, 及 `eevee/shaders/*.bsl.hh`（含新增 `eevee_ddgi_gobo_bake.bsl.hh`, `eevee_hwrt*.bsl.hh`, `eevee_light_blocker_lib.bsl.hh`, `eevee_rt_shading_lib.bsl.hh`） |
| **ImBuf / OCIO / LUT / JPEG / OpenEXR** | `custom_lut.cc`（新增）, `IMB_colormanagement.hh`, `colormanagement.cc`（含原地浮点色彩变换优化）, `format_jpeg.cc`（`JCS_EXT_RGBX` 直写优化）, `openexr_api.cpp`（单视图无压缩动画扫描线并行写出）, `OCIO_api.hh`, `gpu_shader_binder.cc`, `libocio_processor.cc`, `gpu_shader_display_transform_frag.glsl`, `release/datafiles/colormanagement/custom_luts/*`（新增 16 预设 + LICENSE） |
| **Cycles** | `FindDLSS.cmake`, `denoiser_dlss.cpp/.h`, `intern/cycles/kernel/light/blocker.h`（新增）, `intern/cycles/kernel/{data_arrays.h,types.h,light/light.h,integrator/shade_{dedicated_light,light,surface,volume}.h}`, `intern/cycles/scene/{camera.*,film.cpp,devicescene.*,light.cpp,object.*}`, `intern/cycles/blender/{CMakeLists.txt,camera.cpp,display_driver.*,object.cpp,python.cpp,session.*,shader.cpp,sync.*}`, `intern/cycles/session/{display_driver.h,session.cpp}`, `intern/cycles/device/denoise.*`, `intern/cycles/integrator/{path_trace*,path_trace_display.*,path_trace_work*.*}`, `intern/cycles/blender/addon/{operators.py,properties.py,ui.py}` |
| **UI / Operators / Branding** | `scripts/startup/bl_operators/{render.py,presets.py,__init__.py}`, `scripts/startup/bl_ui/{node_add_menu_compositor.py,node_add_menu_shader.py,properties_data_camera.py,properties_data_light.py,properties_data_lightprobe.py,properties_object.py,properties_render.py,properties_render_hwrt.py,properties_scene.py,space_topbar.py,space_userpref.py}`, `scripts/presets/camera/dof/*`（3 套散景预设）, `release/datafiles/splash.png`, `wm_splash_screen.cc`, `wm_window.cc` |

---

## 三、 核心底层机制：`node_tree_update` 与预设双向联动

1. **为什么之前改节点 Socket 不触发 `updatefunc`**：
   - 修改节点插槽默认值会触发 `rna_NodeSocket_update` (`source/blender/makesrna/intern/rna_node_socket.cc`) -> `BKE_ntree_update_tag_socket_property(ntree, sock)` -> 仅在 `ntree.runtime->changed_flag` 和 `sock->runtime->changed_flag` 置位 `NTREE_CHANGED_SOCKET_PROPERTY` (`1 << 7`)。
   - 而 `should_update_individual_node(const bNodeTree &ntree, const bNode &node)`（[node_tree_update.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/blenkernel/intern/node_tree_update.cc#L811-L845)）原本只检查 `NTREE_CHANGED_ANY`、`NTREE_CHANGED_NODE_PROPERTY` 与 `NTREE_CHANGED_LINK`。
   - **修复方案**：在 `should_update_individual_node()` 中加入快速判断：仅当 `ntree.runtime->changed_flag & NTREE_CHANGED_SOCKET_PROPERTY` 成立时遍历 `node.input_sockets()`，若任一输入插槽带 `NTREE_CHANGED_SOCKET_PROPERTY` 标志，即返回 `true`，精确触发该节点的 `ntype.updatefunc(&ntree, node)`。
   - **影响范围与性能**：无插槽改动时仅做 1 次整数位与判断（零遍历开销）；有插槽改动时仅更新对应节点。该机制同时支撑了 **12 个 `gemini_node` 合成器节点的预设双向联动** 与 **`GLSL_NPR` 全局日光/阴影参数同步**。

2. **`gemini_sync_preset` 双向同步状态机**（`node_composite_gemini.cc`）：
   - 利用 `node->custom1` 记录上次已应用的 `last_preset`。
   - 节点初始化（`gemini_node_init`）先将 `node->custom1` 置为与默认 `Preset` 一致，避免新建时触发误判。
   - `update_gemini_*` 被触发时：
     - 若 `cur_preset != last_preset` 且 `cur_preset != 0`（用户切换了新预设）：调用 `apply_preset(cur_preset)` 写入所有受控插槽，并置 `node->custom1 = cur_preset`。
     - 否则若 `cur_preset != 0` 且 `!matches_preset(cur_preset)`（用户手动修改了受控参数）：将 `Preset` 插槽重置为 `0`（`自定义`）并置 `node->custom1 = 0`。

---

## 四、 模块一：`gemini_node` 14 节点 GPU 合成器架构

### 核心文件
- 12 节点超级着色器套件：[node_composite_gemini.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/composite/nodes/node_composite_gemini.cc)、[compositor_gemini_infos.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/compositor/shaders/infos/compositor_gemini_infos.hh)、[compositor_gemini.glsl](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/compositor/shaders/compositor_gemini.glsl)
- 第 13 节点 `Gemini 胶片颗粒`（独立 GPU+CPU 双端）：[node_composite_film_grain.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/composite/nodes/node_composite_film_grain.cc)、[compositor_film_grain_infos.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/compositor/shaders/infos/compositor_film_grain_infos.hh)、[compositor_film_grain.glsl](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/compositor/shaders/compositor_film_grain.glsl)
- 第 14 节点 `Gemini LUTs`（独立 GPU+CPU 双端）：[node_composite_custom_lut.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/composite/nodes/node_composite_custom_lut.cc)（原 `Custom LUT` 更名并归入 `gemini_node` 菜单，保留 `CompositorNodeCustomLUT` ID 向后兼容）
- 菜单与 RNA 注册：[node_add_menu_compositor.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/node_add_menu_compositor.py#L475-L512)、[rna_nodetree.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_nodetree.cc#L11938-L12004)
- 脚本工作区代码暴露算子：[node_edit.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/editors/space_node/node_edit.cc#L2410-L2452)、[node_ops.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/editors/space_node/node_ops.cc#L120-L122)

### 技术架构与关键设计
1. **统一超级着色器调度 (`compositor_gemini_uber`)**：
   - 使用单个 16×16 局部工作组 Compute Shader，避免 12 个独立着色器对象管理开销。
   - Push Constants：`int gemini_mode`、`int gemini_preset`、`float4 params0..5`（24 个浮点参数槽）。
   - Samplers：`input_tx` (`0`)、`aux1_tx` (`1`)、`aux2_tx` (`2`)、`aux3_tx` (`3`)、`aux4_tx` (`4`)；输出 `output_img` (`0`, `SFLOAT_16_16_16_16`)。
   - `main()` 使用 `int2 out_size = imageSize(output_img);` 做边界检查，因此同一个 Compute Shader 既可调度全分辨率也可直接调度 1/4 分辨率 Domain。
2. **关键节点算法实现要点**：
   - **`CompositorNodeGeminiDLSSFilter` (`mode 3`) —— 多尺度神经重建与重光管线**：
     - 在 `GeminiDLSSFilterOperation::execute()` 中通过 `symmetric_separable_blur`（高斯半径 `6.5`）生成局部光照基缓冲传入 `aux4_tx`，实现与 `aux1..3_tx`（可选 `Albedo` / `Normal` / `Depth`）正交的 4 阶段重建：3D-Guided 边缘保真去噪 -> 高/中双尺度微细节重建（`tanh` 软限幅防振铃）-> 局部接触阴影（Contact AO）与法线曲率神经重光（`Relight Strength`）-> 感知空间 S 曲线微反差与暖色次表面响应（`Subsurface Clarity`，保留 `> 1.0` HDR 能量）。GPU 与 CPU 双端逐像素一致（实测 `gpu_vs_cpu = 0.00000`）。
   - **`CompositorNodeGeminiSoften` (`mode 2`)**：组合 `symmetric_separable_blur` 两尺度模糊缓冲（`fine_blur` + `wide_blur`）并结合亮部权重与边缘保护因子（Black Pro-Mist / Surface Soften / Orton），由显式 `params1.y`（Mode）驱动而非写死 `gemini_preset`。
   - **`CompositorNodeGeminiGlow` (`mode 42 -> 模糊 -> 43 -> 41`) —— 性能优化架构**：
     - 早期全分辨率 `49×49` CPU 生成核 + `convolve()`（全分辨率 2D FFT）耗时高达 **`+156.31 ms` (`1080p`)**。
     - 重构为 **`domain_q = Domain(math::max(int2(1), domain.data_size / 4))`**（**像素数降至 1/16**）：
       1. `mode 42` (`eval_gemini_glow_extract_quarter`)：4 点双线性抗锯齿盒式下采样 + Soft-Knee 亮部提取。
       2. `symmetric_separable_blur` at `domain_q`：生成 `wide_bloom_q`（横向乘以 `anamorphic` 支持 `2.39:1` 等拉丝）及按需 `halation_q`（仅在 `halation > 1e-4` 时运行）。
       3. `mode 43` (`eval_gemini_glow_starburst`)：当使用程序化星芒/拉丝时，在 1/4 分辨率对 `1..4` 对叶片方向执行 `12` 对称双线性采样 + 色散调制；仅当连接外部 `Star Kernel` 时走 1/4 分辨率 `convolve()`。
       4. `mode 41` (`eval_gemini_glow_combine`)：使用 4-tap `gemini_sample_linear(aux*_tx, uv, texture_size(aux*_tx))` 对 `wide_bloom_q`、`halation_q`、`starburst_q` 上采样并叠加径向色散与程序化/外部（`aux4_tx`）污渍。
     - **实测结果**：1080p `Delta` 从 `+156.31 ms` 降至 **`+1.21 ms`**（总耗时 `20.48 ms`）。
   - **`CompositorNodeGeminiLensFlare` (`mode 40 -> Blur -> 12/120`)**：两次 `symmetric_separable_blur`（高斯半径 `10` 与 `28`）构建柔和亮部缓冲，在单 Pass 中用 `gemini_sample_linear` 采样 6 组光轴对称镜片鬼影（带 R/G/B 径向偏移与镀膜染色）+ 衍射光环 + 水平拉丝，1080p `Delta = +7.09 ms`。
   - **`CompositorNodeGeminiFilmHalation` (`mode 40 -> Blur -> 11/110`)**：提取亮部模糊模拟片基反射回红/绿乳剂层红晕，搭配 S 型趾/肩部密度曲线与亮度自适应 `gemini_hash12` RGB 银盐颗粒，1080p `Delta = +7.18 ms`。
   - **`CompositorNodeGeminiLensDistortion` (`mode 10/100`)** & **`ChromaticAberration` (`mode 6`)**：均使用 `gemini_sample_bicubic`（16-tap Catmull-Rom 权重插值）保证边缘形变与通道偏移锐利无模糊；`GeminiLensDistortionOperation` 的 `Auto-Fit Borders` 现已升级为 **26 轮精确二分查找**，对 8 角点/中点 + 64×4 边缘点 + 20×20 内部网格校验出界与雅可比行列式单调性（`radial > 0.05`、`dxd_dx > 0.02`、`dyd_dy > 0.02`、`det > 0.02`），彻底消除极端畸变黑边与折叠。
3. **脚本工作区 GLSL 代码暴露 (`NODE_OT_gemini_expose_glsl`)**：
   - 在编译生成的 `datatoc_compositor_gemini_glsl_tmp` 源码缓冲区中剥离 `#line ` 与 `COMPUTE_SHADER_CREATE_INFO`，切片提取公用 Helpers 与目标节点自身 `eval_gemini_*()` 函数，写入 `bmain->texts` 的 `Gemini_<Name>.glsl` 并自动聚焦至所有打开的 `SPACE_TEXT`。
   - **限制与扩展**：当前为只读查阅；若未来需要合成器也支持运行时热重编译，需在 `COM_shader` 管线增加动态 `GPUShader` 缓存（类似 `GPUMaterialGeneratedSource`）。
   - **1080p 性能实测总表（5 次平均，最近同批次基线 `19.27 ms`）**：除 `Sharpen/ColorGrade/SpectralDispersion/ChromaticAberration/LensDirt/Vignette` 仅 `0–6.5 ms`、`Glow` `+1.21 ms` 外，`Soften` (`+9.85 ms`)、`DLSSFilter` (`+8.14 ms`)、`FilmHalation` (`+7.18 ms`)、`LensFlare` (`+7.09 ms`)、`LensDistortion` (`+6.17 ms`) **全部处于 `< 10 ms` 实时区间**。
4. **独立 GPU/CPU 双端节点：`CompositorNodeFilmGrain`（`Gemini 胶片颗粒`）**：
   - **纯 Socket 零 DNA 扩展**：全部参数（`Fac`、`Preset`、`Strength`、`Size`、`Clumpiness`、`Chroma`、`Edge Tear`、`Scan Tear`、`Tear Angle`、`RGB Split`、`Shadows`、`Midtones`、`Highlights`、`Animate`、`Seed`）均为原生 `NodeSocket`，不新增 DNA 结构体；沿用 `node->custom1` + `node_update()` 双向预设状态机，内置 10 款真实胶片与电影机预设（`Kodak Vision3 500T/250D/50D`、`Portra 400`、`CineStill 800T`、`Fuji Eterna 500T`、`Tri-X 400`、`Ilford HP5 400`、`ARRI Alexa 35`、`Super 8mm 7219`）；开启 `Animate` 时通过 `context().get_frame_number()` 逐帧偏移种子。
   - **双静态变体着色器（`compositor_film_grain_infos.hh`）**：定义 `compositor_film_grain`（仅绑定 `output_img`）与 `compositor_film_grain_with_pass`（`DEFINE("OUTPUT_GRAIN_PASS")`，额外绑定 `grain_img`），仅在 `Grain` 输出端口连接时分配第二张缓冲；Push Constants 为 `float4 params0..3`（64 字节，远低于 Vulkan 128 字节下限）。
   - **算法契约（对齐 `ComfyUI-Hajimi-FilmGrade`）**：
     - 短边分辨率自适应：`px_scale = max(0.5f, min(w, h) / 1080.0f)`；
     - **第一重微撕裂 (`Edge Tear`)**：感知 sRGB 亮度梯度 `ew = 0.22 + 0.78 * clamp(edge_mag * 2.5, 0, 1)` 乘以线性 `valueNoise(px / (gSize * 0.9 * pxScale))` × `1.9 * pxScale`；
     - **第二重微撕裂 (`Scan Tear` + `Tear Angle`)**：按 `tear_angle` 旋转像素坐标，沿轴 `4.2x` 拉长噪声 × `2.4 * pxScale`、垂直轴 × `0.75 * pxScale`；
     - **乳剂 RGB 色散 (`RGB Split`)**：沿 `tear_angle` 直接叠加 `(1.4, 0.6) * pxScale` 通道偏移并以手写双线性采样保证 GPU/CPU 一致；
     - **HDR 安全银盐颗粒**：将 `[0, 1]` 部分转至感知 sRGB 叠加 `fine (0.65x) + clump (1.95x)` 与 `chroma (1.4x)` 及 `soft_mask = 1 - (2c - 1)²`，`> 1.0` 的 `hdr_excess` 单独保留并轻度乘性调制后还原至场景线性；`execute_cpu()` 为逐行镜像多线程实现，实测 GPU/CPU `mean_abs_diff = 0.001806`。

---

## 五、 模块二：EEVEE NPR 与可编程 GLSL 着色系统（实验性功能）

> **状态标记**：本模块为 **实验性功能（NPR 渲染开发中功能）**，着色模型与节点接口仍处于持续迭代阶段。

### 核心文件
- 节点定义与同步：[node_shader_glsl_npr.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/shader/nodes/node_shader_glsl_npr.cc)、[node_shader_glsl_function.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/shader/nodes/node_shader_glsl_function.cc)
- BSL 着色器实现：[gpu_shader_material_glsl_npr.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_glsl_npr.bsl.hh)
- EEVEE 灯光迭代器与材质共享头：[eevee_nodetree_lib.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_nodetree_lib.bsl.hh)、[gpu_shader_material_interface.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_interface.bsl.hh)
- 动态着色器注入框架：[GPU_material.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/GPU_material.hh)、[gpu_codegen.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/intern/gpu_codegen.cc)、[gpu_node_graph.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/intern/gpu_node_graph.cc)
- Scene 全局 NPR 属性与 UI：[DNA_scene_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_scene_types.h#L3000-L3015)、[rna_scene.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_scene.cc#L9550-L9610)、[properties_render.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/properties_render.py#L1350-L1385)

### 技术方案要点
1. **`GPU_stack_link_custom` 与动态源码注入 (`gpu_codegen.cc`)**：
   - `GPUMaterial` 维护 `Vector<GPUMaterialGeneratedSource>`（通过 `GPU_material_generated_source_add` 注册），并在 `GPUCodegen::generate_graphs()` 中把文件名、依赖列表和源码文本纳入 `hm2a_` 材质哈希，保证热编辑文本后材质编译缓存能精确失效并重编。
   - 若自定义 GLSL 节点请求场景几何或探针/灯光访问，自动挂载 `GPU_MATFLAG_GLSL_LIGHT_ACCESS` / `GPU_MATFLAG_LIGHTPROBE_ACCESS` 与辅助依赖文件（`__glsl_function_geometry_helpers.glsl`、`__glsl_function_lightprobe_helpers.glsl`）。
2. **`ShaderNodeGLSLNPR` 风格化 PBR-Toon 着色架构**：
   - 存储结构体 `NodeShaderGLSLNPR`（`DNA_node_types.h`）保存 `Text *preset_text`、`Text *glsl_script` 与 `char preset_name[64]`。
   - **输入贴图契约**：`_D` (sRGB Albedo/Alpha)、`_P` (**R=Metallic, G=AO, B=Smoothness**，`Roughness = 1 - Smoothness * SmoothnessMax`)、`_N`/`_HN` (RG 切线法线，使用前重建 B=1.0)。
   - **BSL 核心升级**：`glsl_npr_sigmoid_sharp` S 型阴影过渡、`glsl_npr_desaturate` 阴影去饱和、三因子边缘光（Fresnel × DirLight × Vertical）、Smith-Joint GGX Aniso (`lambdaV + lambdaL`) + `F_Schlick`、面部 SDF + `Front transparent red` 交界散射、双色发丝各向异性高光。
   - **实测性能**：36 材质风格化角色工程替换 11,448 个原节点组内节点后，128 采样单帧渲染耗时由 **`19.84 s` -> `4.26 s`**。
3. **Scene 级全局 NPR 顶级参数双向同步**：
   - `Scene` 末尾 8 字节对齐插入 `48` 字节（`npr_global_use` + 3 float + `float[4] lit_tint` + `float[4] shadow_color`）。
   - 前向：`rna_Scene_npr_global_update` -> `blender::node_shader_glsl_npr_sync_global()`（由 `thread_local bool g_npr_global_syncing` 防递归）遍历 `bmain->materials` 更新所有 `SH_NODE_GLSL_NPR`。
   - 反向：当任意单节点受上述 `NTREE_CHANGED_SOCKET_PROPERTY` 触发 `node_update` 时，调用 `npr_global_pull_from_node` 回写 `Scene` 再调用 `node_shader_glsl_npr_sync_global` 推给其余材质；新建节点在 `node_init` 时无法操作尚不存在的插槽，故先打标 `node->custom2 |= (1 << 8)`，待插槽就绪后的首次 `node_update` 完成自动继承。
4. **`ShaderNodeGLSLFunction`**：
   - 动态解析 GLSL 函数签名、`[[node]]` 风格参数类型与 `#define` 宏列表（`NodeShaderGLSLDefineValue *define_values`），通过 `NOD_sync_sockets` 更新动态插槽并支持将源码打包至 `NodeShaderGLSLFunction::packed_source`。
   - **兼容性与限制**：纯 EEVEE/GPU 实现，Cycles 不翻译自定义 GLSL 节点。

---

## 六、 模块三：EEVEE & Cycles 高级物理光学景深与 Cycles「不参考景深」桥接

### 核心文件
- DNA / RNA：[DNA_camera_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_camera_types.h#L178-L220)、[rna_camera.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_camera.cc#L716-L980)
- EEVEE C++ & BSL 着色器：[eevee_depth_of_field.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_depth_of_field.cc)、[eevee_depth_of_field_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_depth_of_field_shared.hh)、`eevee_depth_of_field_{bokeh_lut,setup,scatter,gather,accumulator,lib}.bsl.hh`
- Cycles「不参考景深」原生 EEVEE 11-Pass 桥接层：[DRW_cycles_dof.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/DRW_cycles_dof.hh)（新增）、[eevee_cycles_dof.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_cycles_dof.cc)（新增）、[eevee_instance.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_instance.hh)、[eevee_depth_of_field.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_depth_of_field.hh)
- Cycles 侧深度回读、硬隔离与显示驱动：`intern/cycles/scene/{camera.h,camera.cpp,film.cpp}`、`intern/cycles/integrator/{path_trace.{h,cpp},path_trace_display.{h,cpp},path_trace_work.{h,cpp},path_trace_work_gpu.{h,cpp}}`、`intern/cycles/session/{display_driver.h,session.cpp}`、`intern/cycles/blender/{CMakeLists.txt,camera.cpp,display_driver.{h,cpp},session.cpp,sync.cpp}`
- UI 与预设：[properties_data_camera.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/properties_data_camera.py#L350-L420)、[intern/cycles/blender/addon/properties.py](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/addon/properties.py)、[intern/cycles/blender/addon/ui.py](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/addon/ui.py#L1310-L1385)、`scripts/presets/camera/dof/*.py`

### 技术方案要点

#### 1. Optical Bokeh FX 2.0（EEVEE & Cycles 共用着色器升级）
- **DNA & UBO 扩展**：`CameraDOFSettings` 末尾新增字段（含 `bokeh_cats_eye_asymmetry`、`bokeh_hood_cut`、`bokeh_blade_curvature`、`bokeh_donut_radius`、`bokeh_donut_eccentricity`、`bokeh_donut_spider`、`bokeh_astigmatism`、`bokeh_coma`、`bokeh_cats_eye_invert_fg`、`bokeh_bubble_invert_fg`、`bokeh_anamorphic_flip_fg`、`bokeh_preset`、`bokeh_rim_width = 0.12f`、`bokeh_bubble_width = 0.22f`，以及 EEVEE 专用 `focus_range = 0.0f` 和标志位 `CAM_DOF_USE_FOCUS_RANGE = 1 << 1`、`CAM_DOF_DEBUG_FOCUS_RANGE = 1 << 2`）；`SceneEEVEE` 同步新增 `bokeh_edge_sharpness`（高光抗锯齿过渡锐度）与 `use_bokeh_full_resolution`（全分辨率高光 Scatter 开关）。`DepthOfFieldData` 同步扩展对应字段、`bokeh_inv_area`（在全分辨率 + 能量守恒 + `blades >= 3` 时通过 64 步半叶片数值积分 `circle_to_curved_polygon_radius` 计算精确弧形多边形面积倒数，弥补内接多边形通量损失）、`focus_half_range`（负值表示沿用原生光学 CoC）与 `show_focus_range`。
- **景深算法核心升级（手动焦平面范围、全分辨率高光 Scatter、守恒式边缘重构与 SDF 球差权重）**：
  1. **手动焦平面范围与焦平面调试（`eevee_depth_of_field.cc` / `shared.hh` / `lib.bsl.hh` / `resolve.bsl.hh`）**：
     - 启用 `CAM_DOF_USE_FOCUS_RANGE` 时 `data_.focus_half_range = 0.5f * focus_range`，且与 `show_focus_range` 一并强制关闭 `do_jitter_`（因抖动相机仅能保证单一深度绝对清晰）；Cycles 桥接路径在 `set_external_postfx_scale()` 中将其隔离为 `-1.0f / 0`。
     - `coc_radius_from_camera_depth()` 在清晰带 `[focus_distance - half, focus_distance + half]` 内返回 `0.0f`，在边界之外以 Resolve 半像素阈值 `0.5f` 起步并保持原有光学斜率（`sign_z * (0.5f + excess * scale)`），同时 `dof_coc_from_depth()` 在边界深度处估算屏幕深度 ULP 精度容差，防止远景背景因近裁面精度漂移误入清晰带；`eevee_depth_of_field_resolve.bsl.hh` 在 `show_focus_range != 0` 时对最终颜色叠加 50% 预乘三色（`|coc| <= 0.5` 绿、`coc < 0` 蓝、`coc > 0` 红），保留实际模糊与透射率语义。
  2. **全分辨率 HDR 高光提取与能量扣除（`eevee_depth_of_field_setup.bsl.hh` / `DOF_REDUCE`）**：额外绑定全分辨率 `hdr_color_tx` 与 `hdr_depth_tx`，在全分辨率直接评估高光分离；开启能量守恒时按 `0.25f * bokeh_inv_area` 缩放每像素通量，当超出 `scatter_max_rect` 上限时将未分配高光保留回 Gather 防止丢失，并对 Gather 基底按双边权重做逐通道精确扣除（`local_color.rgb *= 1.0f - saturate(removed / max(total, 1e-8f))`），保留剩余颜色的覆盖率与时域稳定性。
  3. **全分辨率 Scatter 渲染与边缘抗锯齿收窄（`eevee_depth_of_field.cc` / `eevee_depth_of_field_scatter.bsl.hh`）**：`use_bokeh_full_resolution != 0` 时分配全分辨率 `scatter_bg_tx_` / `scatter_fg_tx_`（尺寸 `half_res * 2` 对齐奇偶边界），顶点/片元侧使用 `tap_scale = -0.5f` 与 `pixel_size = 0.5f`，边缘抗锯齿宽度按 `edge = mix(1.6f, 0.5f, bokeh_edge_sharpness) * pixel_size` 收窄，并将 `min_width = pixel_size / max(coc, 1.0f)` 保护极窄亮环；最终输出 `out_intensity = coma_weight * intensity / energy_comp`。
  4. **守恒式高光边缘陡峭化重构（`eevee_depth_of_field_resolve.bsl.hh`）**：新增 `dof_reconstruct_scatter()` 对独立线性高光层执行 4 向步长 `±2` 的双向对称传输（对比度 `smoothstep(0.12, 0.45)`、双侧单调斜率检测、`0.24` 单向流出上限），确保每对像素 RGB 传输严格抵消、能量守恒且不破坏平坦光斑内部与已锐利边界；同时补充无半分辨率前景 Gather Tile 时的全分辨率前景孤立高光合成路径。
  5. **SDF 驱动球差权重与非乘性叠加（`eevee_depth_of_field_lib.bsl.hh` / `accumulator.bsl.hh`）**：`dof_bubble_weight(sdf, bubble, width, is_fg, invert_fg)` 改为基于光圈有向距离 `sdf` 与可调 `width` 计算，以圆盘面积均值 `mean = width * (4.0f - width) / 6.0f` 精确归一化（同步贴合多边形与弧形/忍者镖叶片）；球差项改为 `w += base_weight * (bubble_w - 1.0f)` 与外轮廓亮边加性叠加，避免叠乘过曝。
- **关键历史 Bug 修复**：
  1. **`data_.extent` / `data_.texel_size` 上传顺序 Bug**：`DepthOfField::render_internal()` 原本在 `data_.push_update()` 之后才写入 `extent` 与 `texel_size`，导致首帧及单帧 F12 渲染时着色器读到 `(0, 0)`；现已提前至 `push_update()` 之前。
  2. **猫眼非对称抵消与 Gather `k_uv` 归一化 Bug**：原单圆偏心裁切导致 Gather (`-k`) 与 Scatter (`+k`) 抵消且边缘光斑缩水；同时 Gather 原本用 Tile 最大弥散圆 `orig_base_radius`（常被无限远天空拉满）而非当前采样点自身 `abs(pair_data[i].coc)` 归一化 `k_uv`，导致中远景物体完全躲过猫眼裁切。现已统一改为按单点自身 `sample_coc` 归一化并引入 `DofGatherData::shape_mask` 乘入 `inter_weight`（同步消除前景猫眼黑边）。
- **新增 6 大光学数学模型**（`eevee_depth_of_field_lib.bsl.hh` / `shared.hh`）：
  - **口径蚀 2.0 (`dof_cats_eye_sdf`)**：通过 `dof_screen_polar()` 按画幅宽高比计算真实物理径向向量与距离，采用保持完整切向主轴直径的 Vesica Piscis 双圆交集（`R = (1 + a²) / (2a)`, `c = (1 - a²) / (2a)`），支持内外弧非对称曲率（`a_outer / a_inner`）、前景极性反转与水平遮光罩平切口（`bokeh_hood_cut`）。
  - **双向球面像差 (`dof_bubble_weight`)**：正值保留 `0.12 + 2.64 r⁴` 肥皂泡，负值使用 `3(1 - r²)²`（单位圆积分严格等于 `1.0`）实现无曝光漂移的奶油焦外，并支持 `bokeh_bubble_invert_fg` 前后景极性反转。
  - **弧形/忍者镖叶片 (`circle_to_curved_polygon_radius`)**：无 `fabsf` 纯跨端兼容实现（共用 `GPU_SHADER` 与 C++），正值向圆弧外鼓，负值按 `(1 - u²) * 0.42` 向内凹陷还原老蔡司忍者镖，贯穿 `bokeh_lut`、`scatter` 与 `jitter_apply`。
  - **折返甜甜圈 (`dof_donut_sdf`)**：副镜空心圆遮挡 + 离轴偏心位移 + 4 条旋转十字支架阴影，并在 `dof_stylized_energy_compensation()` 中按 `1 - r²` 补偿面积曝光。
  - **像散 (`dof_astigmatism_warp`) & 慧差 (`dof_coma_eval`)**：像散按 `is_fg` 自动 90° 翻转径向/切向压缩；慧差将海鸥翼/彗星尾翼映射到单位圆内，确保 Gather 与 Scatter 严格一致且不超出 Sprite 包围盒。
  - **变形宽银幕前景轴向反转 (`bokeh_anamorphic_flip_fg`)**：在 `setup`（`half_extent_fg`）、`scatter`（绕过 fast LUT 并交换 `anisotropic_scale_inv.yx`）与 `accumulator`（交换 `anisotropic_scale.yx`）三处协同翻转前景椭圆轴向。

#### 2. Cycles「不参考景深」原生 EEVEE 11-Pass 桥接架构
- **严格零物理景深采样 + 零重采样隔离**：
  - `ccl::Camera` 新增 `NODE_SOCKET_API(bool, use_ignore_dof)`；`Camera::device_update()` 硬锁 `kcam->aperturesize = use_ignore_dof ? 0.0f : aperturesize;`（无头像素级对比验证与针孔相机 `max_pixel_diff = 0.00000000`）。
  - `BlenderSync::sync_camera()` 在开启时将 Cycles Camera Node 的全部 DOF 插槽锁定为常量（`aperturesize=0, focaldistance=10, blades=0, bladesrotation=0, aperture_ratio=1`），从而拖动任意相机景深/风格化散景滑块均不触发 Cycles `camera->is_modified()` 重新采样。
  - `Film::device_update()` 在 `scene->camera->get_use_ignore_dof()` 为真时自动启用 `PASS_DEPTH`。
- **单通道 GPU 深度高速回读**：
  - `PathTraceWorkGPU::copy_depth_pass_to_host()` 通过 `PassAccessorGPU` + 专用单通道 `depth_readback_buf_`（分配后先 `queue_->zero_to_device()` 防止 CUDA `Invalid value`）仅回读深度通道，带宽较全缓冲回读降低约 15 倍；`PathTrace` 将 Cycles 无穷远背景深度 `<= 0` 转为 `1e10f` 匹配 EEVEE `DOF_DEPTH_FROM_LINEAR`，经 `PathTraceDisplay` 上传至 `BlenderDisplayDriver`。
- **EEVEE 11-Pass 视口/终渲接管 (`eevee_cycles_dof.cc`)**：
  - `intern/cycles/blender/CMakeLists.txt` 私有链接 `bf::draw`，由 `BlenderDisplayDriver` 在绘制阶段调用 `DRW_cycles_eevee_post_dof_render()` -> `eevee::Instance::render_cycles_post_dof()` -> `DepthOfField::render_post_denoise()`。
  - 按当前 3D 视口缩放裁切构造 `cycles_dof_crop_matrix` 并通过 `DepthOfField::set_external_postfx_scale()` 传递分辨率比例，确保缩放相机视口与播放动画时散景尺寸恒定无抖动。
  - **关键初始化顺序约束**：`eevee_cycles_dof.cc` 中必须先设置 `this->v3d = ctx->v3d; this->rv3d = ctx->rv3d;` 并先调用 `film.init()` 再调用 `sampling.step()`，避免 `scaling_factor == 0` 除零或空指针解引用。
- **兼容性**：全套风格化散景仍受 `USER_GEMINI_DISABLE_BOKEH_FX` 首选项开关统一保护。

---

## 七、 模块四：EEVEE 物理相机 Brown-Conrady 畸变

### 核心文件
- [DNA_camera_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_camera_types.h#L289-L300)、[rna_camera.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_camera.cc#L96-L150)、[eevee_camera_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_camera_shared.hh#L69-L73)、[eevee_camera.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_camera.cc)、[eevee_film.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_film.bsl.hh)

### 技术方案要点
- `Camera` 末尾增加 `brown_conrady_*` 10 个 4 字节字段（40 字节精确对齐）；经由 `CameraData` 中的 `float4 brown_conrady_k` (`k1, k2, k3, enable`) 与 `float4 brown_conrady_p` (`p1, p2, squeeze, fit_scale`) 上传至 GPU UBO，在 `eevee_film.bsl.hh` 阶段完成逆映射重采样。
- **Auto-Fit 精确数值二分求解**：`eevee_camera.cc` 新增 `brown_conrady_eval_point()` 与 `brown_conrady_fits_bounds()`，按当前 `film_extent` 宽高比与挤压比，对 8 角点/中点 + 64×4 边缘点 + 20×20 内部网格执行雅可比行列式（`det > 0.02`）与单调性检查并做二分查找求最优 `fit_scale`（与合成器 `GeminiLensDistortionOperation` 算法完全对齐）。
- **Presets 双向联动**：通过独立的 `rna_Camera_brown_conrady_preset_update`（写参数）和 `rna_Camera_brown_conrady_param_update`（校验容差 `1e-4f`，不匹配则置 `preset = 0`）避免 `eevee_camera.cc` 额外覆盖用户手工参数。

---

## 八、 模块五：EEVEE 实时 JFA + Freestyle 描边与 `OutlineControl`

### 核心文件
- C++ 模块：[eevee_outline.cc/.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_outline.hh)
- 着色器与代码生成：`eevee_outline{,_freestyle,_lib}.bsl.hh`、[gpu_shader_material_outline_control.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_outline_control.bsl.hh)、[node_shader_outline_control.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/shader/nodes/node_shader_outline_control.cc)、[gpu_codegen.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/intern/gpu_codegen.cc#L672-L676)

### 技术方案要点
- 在材质编译图新增 `GPU_NODE_TAG_OUTLINE` 输出支路与 `GPU_MATFLAG_OUTLINE` 标志：各材质可通过 `ShaderNodeOutlineControl` 输出每像素线色、透明、总宽、`Outline ID`、`Depth/Normal/ID` 三套独立阈值+范围+倍率及 `Freestyle Edge` 开关到专用图像槽（`OUTLINE_COLOR_SLOT 6` / `OUTLINE_INFO_SLOT 7`）。
- 渲染阶段 `OutlineModule` 依次调度：`Detect`（深度/法线/ID 边缘提取）+ `FreestyleEdge`（网格标记边光栅化）-> `FactorBlur` -> `JFA.Init` -> `JFA.Step`（16×16 跳洪传播精确到线宽距离场）-> `Resolve` 混合叠加至 `combined_tx`。
- **默认关闭与位槽安全**：`SCE_EEVEE_OUTLINE_ENABLED` 分配在未使用的独立高位 `(1 << 29)`（避开旧版 `startup.blend` 中默认置 `1` 的 `1 << 16`），确保所有新建场景与历史 `.blend` 文件默认关闭 NPR 描边。
- **扩展性**：不改动拓扑几何即可做随距离变化或贴图驱动线宽。

---

## 九、 模块六：EEVEE 实时传送门画中画 (`PortalModule`)

### 核心文件
- [eevee_portal.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_portal.hh)、`eevee_portal.cc`、`eevee_portal_shared.hh`、`eevee_portal.bsl.hh`
- [DNA_object_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_object_types.h#L672-L676)、[gpu_shader_material_ray_portal.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_ray_portal.bsl.hh)

### 技术方案要点
- `PortalModule` 在帧渲染前收集场景中挂载 `portal_target` 且使用 `GPU_MATFLAG_RAY_PORTAL` 材质的物体（上限 `PORTAL_MAX = 8`），为每个可见 Portal 构造独立的 `draw::View` 及 `prepass_fb / gbuffer_fb / combined_fb`，渲染结果写入双缓冲乒乓 2D Array `radiance_tx_[2]`（主视图绑定 `&final_read_tx_` 至 `PORTAL_RADIANCE_TEX_SLOT 21`，嵌套抓取阶段通过 `PortalModule::Capture` 绑定上一轮缓冲 `&capture_read_tx_`），并将视角矩阵信息一次性写入 SSBO `portal_buf_`（`PORTAL_BUF_SLOT 12`，避开 `draw` 占用的 8..11 槽位）。
- **多层递归嵌套（`SceneEEVEE::portal_max_bounces`，`1..8`）**：在 `PortalModule::set_view()` 中按 `bounce = 0 .. max_bounces - 1` 交替读写 `radiance_tx_[0]` 与 `radiance_tx_[1]`（`bounce == 0` 读取清零的 `dummy_radiance_tx_`，`bounce > 0` 插入 `GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH` 屏障后读取上一轮另一张纹理），全程零读写竞态且支持任意多层镜廊/画中画嵌套；UI 位于 `RENDER_PT_eevee_portal`（`画中画嵌套次数`），`versioning_503.cc` 确保老工程自动初始化为 `1`。
- **关键修复记录**：
  - `eevee_portal.cc` 复用 `PlanarProbePipeline` 抓取传送门视角时，必须将 `world_clip_buf_.plane` 设为 `float4(0, 0, 0, -1.0f)`（因 `eevee_surf_depth.bsl.hh` 对 `clip_distance > 0` 执行 `gpu_discard_fragment()`，若设为 `+1.0f` 会裁掉全场景几何体导致只剩背景）；
  - `deg_builder_relations.cc` 中 `portal_target` 依赖边目标改为 `NodeType::PARAMETERS`（而非 Mesh 物体不存在的 `NodeType::SHADING`），彻底消除控制台依赖图报错。

---

## 十、 模块七：EEVEE & Cycles 灯光投影、Light Blocker、集合强度覆写、体积对比度与自发光间接贡献

### 核心文件
- DNA / RNA & 版本迁移：[DNA_light_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_light_types.h#L80-L217)、[DNA_object_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_object_types.h#L446-L515)、[rna_light.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_light.cc)、[rna_object.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_object.cc)、[versioning_503.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/blenloader/intern/versioning_503.cc#L748-L752)
- BlenKernel / Editors / Depsgraph：[BKE_light_linking.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/blenkernel/BKE_light_linking.h)、[light_linking.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/blenkernel/intern/light_linking.cc)、[object_light_linking_ops.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/editors/object/object_light_linking_ops.cc)、`deg_builder_{nodes,relations}.cc`、`properties_object.py`、`properties_data_light.py`
- EEVEE 实现：`eevee_light.cc/.hh/_shared.hh`、[eevee_light_blocker_lib.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_light_blocker_lib.bsl.hh)（新增）、`eevee_light_cookie_pack.bsl.hh`、`eevee_light_style_lib.bsl.hh`、`eevee_light_eval.bsl.hh`、`eevee_volume.bsl.hh`、`eevee_forward_lib.bsl.hh`
- Cycles 实现：[intern/cycles/kernel/light/blocker.h](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/kernel/light/blocker.h)（新增）、`intern/cycles/blender/{object.cpp,shader.cpp,sync.*}`、`intern/cycles/scene/{devicescene.*,light.cpp,object.*}`、`intern/cycles/kernel/{data_arrays.h,types.h,light/light.h,integrator/shade_{dedicated_light,light,surface,volume}.h}`
- 节点与自发光间接倍率：`node_shader_light_projection.cc`、`gpu_shader_material_light_projection*.bsl.hh`、`node_shader_bsdf_principled.cc`、`node_shader_emission.cc`、`gpu_shader_material_{principled,emission}.bsl.hh`

### 技术方案要点
1. **Cookie Atlas（分辨率升级）**：EEVEE 在每帧光源同步时为带样式节点（13 种 `eLightStyleMode`）的灯光分配图集图层（`LIGHT_COOKIE_ATLAS_RES = 2048`、`LIGHT_COOKIE_ATLAS_MAX_RES = 4096`、`LIGHT_COOKIE_MAX_LAYERS = 16`，纹理槽 `LIGHT_COOKIE_TEX_SLOT = 20`），通过 `eevee_light_cookie_pack.bsl.hh` 烘焙/更新图案；同时在 `eevee_light_eval.bsl.hh` 应用 `LA_USE_CUSTOM_FALLOFF` 非物理参考距离衰减与 `indirect_fac` 间接光倍率。
2. **Light Blocker（3D 空间区域强度修改器）与集合独立灯光强度（EEVEE + Cycles 双端一致）**：
   - **数据结构**：在 `LightLinking` 下新增 `ListBaseT<LightBlocker> light_blockers`（`object`、`intensity [0..100]`、`softness [0..1]`、`shape`：`MESH/BOX/SPHERE/CYLINDER`、`flag`：`ENABLED/INVERT`）与 `ListBaseT<LightCollectionOverride> collection_overrides`（`collection`、`intensity [0..100]`、`flag`），并配套 `object.light_blocker_{add,remove,new_mesh}` 与 `object.light_collection_override_{add,remove}` 算子及依赖图关系。
   - **EEVEE 评估**：将 `MESH` 形状体素化为 `LIGHT_BLOCKER_SDF_RES = 32` 的 3D 有向距离场图集纹理（`LIGHT_BLOCKER_SDF_TEX_SLOT = 27`），连同 `LightBlockerData`（`LIGHT_BLOCKER_BUF_SLOT = 13`）、`LightCollectionOverrideData`（`LIGHT_OVERRIDE_BUF_SLOT = 14`）及 64-bit 物体集合位掩码（`LIGHT_OBJ_OVERRIDE_MASK_BUF_SLOT = 15`）统一注入 Deferred、Forward、Volume（`eevee_volume.bsl.hh`）与 DDGI 光追。
   - **Cycles 评估**：`blocker.h` 实现与 EEVEE 完全等价的三线性 SDF 采样与解析 `BOX/SPHERE/CYLINDER` 距离评估，通过 `light_blockers` / `light_blocker_sdfs` 核数组接入 `shade_surface.h`、`shade_volume.h`、`shade_light.h` 与 `shade_dedicated_light.h`。
3. **灯光体积对比度 (`Light::volume_contrast`)**：打包在 `LightData::style_tex_rot.w` 中，在 `eevee_volume.bsl.hh` 内对锥形衰减、投影 Gobo 亮度与体积阴影分别施加阈值裁切、Gamma 塑形与峰值增益，雕刻锐利通透的 Godray 光束。
4. **自发光间接光照倍率**：`Principled BSDF` 新增 `Emission Indirect Strength`（`贡献光照强度`，`0..10`）与 `Emission` 节点新增 `Indirect Strength`（`贡献光照强度`，`0..10`），在 EEVEE 着色与 DDGI 材质抽取中独立缩放自发光对间接光环境的贡献，不影响直接可见亮度。
5. **Cycles 投影对齐与兼容性**：`shader.cpp` 遇到 `ShaderNodeLightProjection` 时在 SVM/OSL 节点图中等价重建投影坐标与程序纹理子图；灯光投影仍受 `USER_GEMINI_DISABLE_LIGHT_PROJ` 首选项开关控制。

---

## 十一、 模块八：EEVEE 原理化 / 光泽 BSDF 各向异性高光

### 核心文件
- [gpu_shader_material_principled.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_principled.bsl.hh#L63-L165)、[gpu_shader_material_glossy.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_glossy.bsl.hh)、[gpu_shader_material_open_pbr_util.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/shaders/material/gpu_shader_material_open_pbr_util.bsl.hh)
- [eevee_gbuffer_write.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_gbuffer_write.bsl.hh#L46-L56)、[eevee_bxdf_microfacet.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_bxdf_microfacet.bsl.hh)、[eevee_ltc_lut_lib.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_ltc_lut_lib.bsl.hh)

### 技术方案要点
1. `node_bsdf_principled` 与 `node_bsdf_glossy` 取消对 `anisotropic`、`anisotropic_rotation`、`T` 的屏蔽，利用 `openpbr_encode_tangent_angle(N, T, effective_rot)` 将切线方向编码至 `ClosureReflection::{anisotropy, tangent_angle}`（负 `anisotropic` 通过旋转 `+0.25` 转角处理）。
2. `eevee_gbuffer_write.bsl.hh` 中的 `pack_closure` 在检测到 `CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID && cl.data.y > 1e-4f`（即启用各向异性）时保留非灰度编码，防止 GBuffer 优化丢失切线角。
3. 光照阶段：`bxdf_ggx_light_reflection` 调用 `eevee::LTCData::pack_ltc_lut_aniso`（根据各向异性切线基底旋转采样矩阵），`bxdf_ggx_lightprobe_reflection` 依据 `B_surf` 修正反射主导方向 `N_probe`。

---

## 十二、 模块九：Cycles DLSS 降噪器与 `Light Probe RT` 烘焙

### 核心文件
- DLSS：`build_files/cmake/Modules/FindDLSS.cmake`、[intern/cycles/integrator/denoiser_dlss.{cpp,h}](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/integrator/denoiser_dlss.h)、[intern/cycles/blender/addon/properties.py](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/addon/properties.py#L283-L325)、`intern/cycles/device/denoise.*`、`intern/cycles/integrator/path_trace*`
- Light Probe RT：[intern/cycles/blender/python.cpp](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/python.cpp#L896-L975)、`intern/cycles/blender/session.{cpp,h}`、[intern/cycles/blender/addon/operators.py](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/addon/operators.py#L151-L235)、[properties_scene.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/properties_scene.py#L452-L485)、[properties_data_lightprobe.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/properties_data_lightprobe.py#L210-L246)

### 技术方案要点
1. **`DLSSDenoiser`**：继承 `DenoiserGPU`，枚举 ID 为 `8`，`need_reset_` 控制分辨率变化或重新渲染时的历史帧重置；Python UI 仅在 `_cycles.with_dlss` 为真且系统配置存在 `CUDA` 设备时显示。已在 `denoiser_dlss.cpp` 中通过 `#define NGXProgressCallbackHelper CyclesNGXProgressCallbackHelper` 隔离 NGX 头文件符号，避免与 EEVEE Vulkan DLAA 共存编译冲突。
2. **`Light Probe RT` (`bake_lightprobe_volume_cycles`)**：通过 `_cycles.bake_lightprobe_volume` C-API 直接在 Scene/Depsgraph 中调用 Cycles 对 Volume 探针的每一个球面体素采样全景辐照度，支持 `inside_threshold`、`smooth_passes` 与 `l1_deringing`（L1 球谐去振铃）后回写至 EEVEE 的 `LightProbeObjectCache` 并 `update_tag(refresh={'DATA'})`。受首选项 `USER_GEMINI_DISABLE_PROBE_RT` 开关控制。

---

## 十三、 模块十：全局 Custom LUT 与合成器 `Gemini LUTs`

### 核心文件
- ImBuf 解析与缓存：[custom_lut.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/imbuf/intern/custom_lut.cc)、`IMB_colormanagement.hh`、`colormanagement.cc`
- OCIO GPU & CPU 集成：`gpu_shader_binder.cc`、`libocio_processor.cc`、`gpu_shader_display_transform_frag.glsl`
- 合成器节点：[node_composite_custom_lut.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/nodes/composite/nodes/node_composite_custom_lut.cc)、`compositor_custom_lut.glsl`、`infos/compositor_custom_lut_infos.hh`
- 内置预设：`release/datafiles/colormanagement/custom_luts/*.cube`（16 套）

### 技术方案要点
- `IMB_custom_lut_load(filepath, layout)` 支持 `.cube`、`.3dl`、`.csp`、`.spi3d` 以及 `.png`/`.exr`/`.tif` 等 2D Hald/Strip 图像自动解析，结合 `(mtime, file_size)` 在 `std::mutex` 保护的全局 Map 中缓存 `CustomLUTData` 并按需延迟生成可复用的 `gpu::Texture *`（3D 纹理硬件三线性采样）。
- OCIO 与合成器共用同一份缓存与解析器，支持 `CUSTOM_LUT_INPUT_DISPLAY_SRGB` 与 `CUSTOM_LUT_INPUT_SCENE_LINEAR` 两种输入色域约定。

---

## 十四、 模块十一：命令行后台渲染、兼容性开关与版本迁移

1. **命令行后台渲染**（[scripts/startup/bl_operators/render.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_operators/render.py)、[space_topbar.py](file:///D:/Blender_EEVEE_OIDN/blender/scripts/startup/bl_ui/space_topbar.py#L580-L602)）：
   - `RENDER_OT_cli_render_animation` 先执行 `bpy.ops.wm.save_as_mainfile`（需有效可写路径）-> Windows 平台生成含 `chcp 65001` 与 PowerShell 循环检测父进程 `parent_pid` 退出逻辑的 `*_cli_render.bat` -> 以 `CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP` 分离进程拉起 `blender -b` -> 调用 `bpy.ops.wm.quit_blender()` 释放显存。
2. **兼容性开关 (`UserDef::gemini_compat_flags`)**：
   - 采用反逻辑布尔绑定 `RNA_def_property_boolean_negative_sdna`，因此 DNA 零初始化 `0` 即代表“全功能默认启用”（避免损坏现有用户配置）。
3. **版本迁移 (`versioning_503.cc`)**：
   - 使用 `#define DNA_GENFILE_VERSIONING_MACROS` 检查 `DNA_struct_member_exists(fd->filesdna, ...)`，当加载无新增成员的旧版 `.blend` 时自动初始化 `Light::indirect_fac = 1.0f`、`Light::shadow_focus_margin = 0.15f`、`SceneEEVEE::portal_max_bounces = 1`、`RaytraceEEVEE::hwrt_{max_roughness,max_distance,bounces,shadow_samples}`，以及 `SceneEEVEE` 的 DDGI、VBAO 与 RT Thickness 默认字段。

---

## 十五、 模块十二：EEVEE 硬件光追动态全局光照 (`DDGI`) 与可见性位掩码遮挡 (`VBAO`)

### 核心文件
- **共享硬件光追场景与 DDGI 模块**：`eevee_ddgi_shared.hh`、`eevee_ddgi_accel.{hh,cc}`（重构为通用 `RTSceneModule`，供 DDGI 与 HWRT 反射共享）、`eevee_ddgi.{hh,cc}`、`shaders/eevee_rt_shading_lib.bsl.hh`（新增公共光追命中着色/Gobo/Blocker 库）、`shaders/eevee_ddgi_{lib,ray_trace,classify,blend,gobo_bake}.bsl.hh`
- **VBAO 模块（新增 5 文件）**：`eevee_vbao_shared.hh`、`eevee_vbao.{hh,cc}`、`shaders/eevee_vbao.bsl.hh`、`shaders/eevee_vbao_denoise.bsl.hh`
- **集成与对象扩展**：`DNA_scene_types.h`、`DNA_lightprobe_types.h`、`rna_scene.cc`、`rna_lightprobe.cc`、`lightprobe.cc`、`object_add.cc`、`overlay_lightprobe.hh`、`properties_render.py`、`properties_data_lightprobe.py`、`eevee_instance.{hh,cc}`、`eevee_pipeline.cc`、`eevee_raytrace.{hh,cc}`、`shaders/eevee_fast_gi.bsl.hh`、`shaders/eevee_deferred_combine.bsl.hh`

### 架构设计与执行时序
1. **Clean-Room DDGI（GPL 兼容，基于 Majercik et al. 2019/2021）**：
   - 复用 Blender 5.3 原生 `GPU_ray_tracing.hh`（Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`）构建场景 BLAS/TLAS，并通过独立对象 `LIGHTPROBE_TYPE_DDGI = 3`（`Add -> Light Probe -> DDGI Volume`）定义体积范围与分辨率（默认 `12×12×8`）。
   - **纯灯光增量策略**：射线 Miss 严格返回 `0`（不采样 World 环境光），仅累积场景直接光（含离屏光源）、自发光（受 `Emission Indirect Strength` / `Indirect Strength` 调制）及上一帧原始 DDGI 递归反弹；最终合成阶段才乘以 `ddgi_intensity` 叠加至漫反射结果。
   - **Gobo 投影与 Light Blocker 集成**：新增 `DDGI_GOBO_BAKE`（`eevee_ddgi_gobo_bake.bsl.hh`）烘焙 `256×256×16` 程序化 Cookie 图集（图层 `0..15` 复用 EEVEE `cookie_atlas_tx_`，图层 `16..31` 采样 DDGI `proc_cookie_tx_`），且 `DDGILight` 携带 `blocker_and_override` 索引直接评估 Light Blocker 与集合强度覆写。
   - **5 个 Compute Pass 与执行位置**：`GoboBake`（按签名脏标记按需执行）-> `RayTrace` -> `BlendIrradiance` / `BlendDistance` -> `Classify/Relocate`；`ddgi.update()` 已从 `DeferredLayer::render()` 上移至 `DeferredPipeline::render()`（每采样仅执行一次，避免含折射层场景重复更新）。
   - **近期 P0/P1 & P17 全量加固**：支持 `ID_RECALC_GEOMETRY` + 位置指纹触发动态/变形网格 BLAS 与法线更新；实例记录 `neg_scale` 修正镜像网格 `front_face`；新增独立 `DDGI_FLAG_FIRST_FRAME` 位消除 16 位帧号回绕闪烁；`blend_distance_main` 跳过 `probe_inactive` 并防止大体积距离二阶矩溢出；修复半透明材质二次着色一致性；**P17（`eevee_ddgi_classify.bsl.hh` / `eevee_ddgi_ray_trace.bsl.hh`）** 改用邻近正面命中的加权合力限制探针位移、背面出口要求多数近距离命中、分类加入滞回，非活动探针用至多 32 条全向覆盖射线复检且与追踪共享方向序列，实测动态角色脸颊同帧灰度标准差由 `3.124` 降至 `0.779`（`-75.1%`），脸颊与下巴灰度差波动由 `2.689` 降至 `0.496`（`-81.6%`）。
2. **VBAO（基于 Therrien et al. 2023 32-bit Visibility Bitmask AO）**：
   - 纯屏幕空间 Compute 管线，不依赖硬件光追，Vulkan / OpenGL / Metal 均可运行。
   - 支持有限几何体厚度（`vbao_thickness`）消除薄物体黑晕、四次方平滑距离衰减（无视口硬边方框）、时域方差裁剪累积与半/全分辨率联合双边滤波。
3. **`Fast GI × DDGI × VBAO` 8 态防冲突合成**：
   - **直接光保护**：开启 VBAO 或 DDGI 时 `do_split_direct_indirect_radiance()` 强制为 `true`，VBAO 绝不压暗直接光。
   - **杜绝 `AO²` 双重压暗**：Fast GI 关闭时在 `eevee_deferred_combine.bsl.hh` 乘算 VBAO；Fast GI 开启时由 `eevee_fast_gi.bsl.hh` 接管 VBAO 调制，`combine` 不重复乘算。
   - **杜绝循环增亮**：`ddgi.is_active()` 时强制走 `radiance_feedback_img` 写出路径，先写入**不含 DDGI** 的 `out_direct + out_indirect` 作为反馈缓冲，随后再叠加 DDGI；Fast GI + DDGI 同开时按 `fast_gi_visibility_tx_` 未遮挡率混合。

### 关键工程避坑备忘
- `ddgi.end_sync()` **必须**在 `pipelines.end_sync()` 之前执行，确保 `DeferredLayer::end_sync()` 看到已构建的 TLAS 和 Atlas。
- 跨帧可能重置分辨率的纹理必须传间接引用/指针（如 `&Texture` 或 `&gpu::Texture *`），避免 Vulkan Render Graph 持有悬空句柄挂起。
- `hiz.hiz_tx` 已经是正向深度（`0=近, 1=远`），禁止再调用 `reverse_z::read()`。
- 共享头中的 `BLI_STATIC_ASSERT_ALIGN` 必须包裹在 `#ifndef GPU_SHADER` 中；`RAYTRACE_RADIANCE_FORMAT` 为 `UFLOAT_11_11_10`（无 Alpha 通道），因此 Fast GI 可见度走独立 `SFLOAT_16` 纹理 `fast_gi_visibility_tx_`。
- **验收数据（Cornell Box 320×240, 8 spp）**：8 态组合 Vulkan / OpenGL 全通过、0 NaN；Vulkan 单开 DDGI 平均亮度由 `0.5165` 提升至 `0.6424`（真实多反弹溢色），OpenGL 自动零开销回退至 `0.5165` 且 VBAO 独立工作正常。

---

## 十六、 模块十三：EEVEE_RT 独立硬件光追渲染引擎 (`HWRT`) [实验性]

> **状态标记**：本模块当前标记为 **`[实验性]`**，目前在独立工作树 `hwrt/blender`（分支 `eevee-hwrt`）中持续演进，本文仅作简要架构概览。

### 核心文件
- **引擎与管线核心**：`source/blender/draw/engines/eevee_hwrt/{hwrt_engine.{hh,cc},hwrt_gi.cc,hwrt_cache.cc,hwrt_denoise.cc,hwrt_film.{hh,cc},hwrt_film_offline.cc,hwrt_film_sequence.{hh,cc},hwrt_proxy.cc,hwrt_options.hh}`
- **BSL 着色器**：`source/blender/draw/engines/eevee/shaders/eevee_hwrt_{gi,cache,surface,denoise,film,film_grid,shadow_lib,sphere}.bsl.hh`
- **重建与降噪桥接**：`source/blender/gpu/{GPU_nrd.hh,intern/gpu_nrd.cc,GPU_dlaa.hh,vulkan/vk_dlaa.cc,vulkan/eevee_optix_bridge.h}`
- **DNA / RNA / UI**：`DNA_scene_types.h`（`SceneHWRT`、`RE_engine_id_BLENDER_EEVEE_HWRT`）、`DNA_light_types.h`（`LA_HWRT_USE_SHADOW_MAP`、`LA_HWRT_PRIMARY_SUN`）、`rna_scene.cc`、`rna_light.cc`、`scripts/startup/bl_ui/properties_render_hwrt.py`

### 架构要点
1. **引擎与数据存储隔离**：独立注册 `DRW_engine_viewport_eevee_hwrt_type`（`idname = "BLENDER_EEVEE_HWRT"`，显示名 `EEVEE_RT`）。`Scene` 新增无指针成员 `SceneHWRT hwrt`（内含独立 `SceneEEVEE raster` 副本），通过 `Instance(true)` 进入 HWRT 路径，与原版 `BLENDER_EEVEE` 配置互不污染；非 Vulkan 或不支持 `VK_KHR_ray_query` 的设备由 `UnsupportedViewport` 安全接管。
2. **光追渲染管线**：复用并扩展 `RTSceneModule`（支持按消费者共享、变形/拓扑编辑时紧凑三角形区间增量更新、`TopLevelAS::set_instance_non_opaque` 及 `BottomLevelAS::add_aabbs` 程序化 AABB 几何体）；管线覆盖硬件光追直接阴影（主太阳光 / 全部适用光源 + 非网格投射物与单灯光栅回退）、无缓存/SHaRC 多段世界空间辐射缓存漫反射 GI、光追反射与多种光照诊断视图。
3. **多后端重建与后台持久数据**：`scene.hwrt.viewport_reconstruction` 统一调度原生 GPU 滤波（`RTX` / `RTX_VARIANCE`）、NVIDIA NRD（`RELAX` / `RELAX + SIGMA`）、NVIDIA NGX DLSS（`SR` / `RR` 多档位）及 OptiX（CUDA/Vulkan 互操作）；同时支持后台 Vulkan 连续静帧的 `RE_engine_use_persistent_data` 复用求值数据与 `hwrt_options.hh` 环境变量调试控制。

---

## 十七、 模块十四：EEVEE 硬件光追次表面厚度估计 (`RT Thickness` / `RTSSS`)

### 核心文件
- **GPU 光追自定义实例 ID 扩展**：[GPU_ray_tracing.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/GPU_ray_tracing.hh)、[vk_ray_tracing.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_ray_tracing.hh) / [vk_ray_tracing.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_ray_tracing.cc)、`mtl_ray_tracing.{hh,mm}`
- **BSDF 菜单与材质标记**：`DNA_node_types.h`、`rna_nodetree.cc`、`GPU_material.hh`、`node_shader_bsdf_principled.cc`、`node_shader_subsurface_scattering.cc`、`intern/cycles/blender/shader.cpp`
- **RT 厚度核心模块与着色器（新增 6 文件）**：[eevee_rt_thickness_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness_shared.hh)、[eevee_rt_thickness.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness.hh) / [eevee_rt_thickness.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness.cc)、[eevee_rt_thickness_eval.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_eval.bsl.hh)、[eevee_rt_thickness_filter.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_filter.bsl.hh)、[eevee_rt_thickness_debug.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_debug.bsl.hh)
- **G-Buffer、管线与 UI 集成**：`eevee_gbuffer_types.bsl.hh`、`eevee_gbuffer_write.bsl.hh`、`eevee_deferred_thickness_amend.bsl.hh`、`eevee_defines.hh`、`eevee_shader.{hh,cc}`、`eevee_instance.{hh,cc}`、`eevee_sync.cc`、`eevee_pipeline.cc`、`DNA_scene_types.h`、`versioning_503.cc`、`rna_scene.cc`、`properties_render.py`

### 技术架构与关键实现
1. **双层激活机制（材质级 + 场景级）与比例尺对齐**：
   - **材质级入口**：在 `Principled BSDF` 与 `Subsurface Scattering` 的 `Subsurface Method` 下拉菜单新增 **`RT厚度估计`**（`SHD_SUBSURFACE_RT_THICKNESS = 7`，`RT_THICKNESS`），**散射半径保持 `1.0×` 原比例（不再乘以 `4π`）**，与 EEVEE Skin / Christensen-Burley 比例尺一致；着色器通过 `rt_thickness_mode`（`0=Burley / 1=RandomWalk / 2=RT_THICKNESS`）区分行为，确保 `Christensen-Burley` 即使在全局开启时也保留原生厚度；打上 `GPU_MATFLAG_SUBSURFACE_RT_THICKNESS = (1 << 30)` 并通过 G-Buffer `Header` 传递；在 Cycles 中自动回退为 `CLOSURE_BSSRDF_RANDOM_WALK_ID`。
   - **场景级入口**：`Render Properties -> RT Thickness (SSS)`（`SceneEEVEE` 新增 `rt_thickness_flags`、`rt_thickness_samples`、`rt_thickness_resolution`、`rt_thickness_override_mode`、`rt_thickness_max_distance`），旧 `.blend` 工程经 `versioning_503.cc` 自动初始化默认参数。
2. **仅同步 SSS 网格 + 骨骼形变检测 + 24-bit 同物体隔离 + 跨后端修复**：
   - `SyncModule::sync_common()` 仅为挂载了 SSS / RT 厚度材质的 `OB_MESH` 调用 `rt_thickness.sync_mesh_object()`，将 `ResourceID::index()` 写入 `instanceCustomIndex`（`RT_THICKNESS_MAX_OBJECT_ID = 0x00ffffffu`，Vulkan 与 Metal `MTLTopLevelAS::userID` 均已打通），并结合 `ID_RECALC_GEOMETRY` 检测动态蒙皮与形态键形变，自动修正负缩放（镜像）网格绕序。
3. **两阶段 Compute 管线 + 零侵入写回 G-Buffer（近期 P0/P1 加固）**：
   - **Pass 1 (`eevee_rt_thickness_eval`)**：在 G-Buffer 后、Deferred Lighting 前执行（仅当 `closure_bits_ & CLOSURE_SSS`）；对 SSS 像素沿 `-Ng` 做稳健起点偏移并处理负缩放镜像绕序，在候选循环内严格比对 `object_id` 过滤相邻物体；`AUTO` 模式保留连接到 Material Output 的显式厚度，`FORCE_RT` 优先使用有效光追厚度。
   - **Pass 2 (`eevee_rt_thickness_filter`)**：消除此前 `gbuffer.normal_tx` 在 Vulkan 下同时作为采样纹理与读写 Image 的布局冲突；使用 `prev_persmat` + `prev_viewmat` 进行线性深度重投影 EMA 并通过 `RT_THICKNESS_FLAG_WRITE_HISTORY` 禁止折射层污染不透明层时域历史；同时不再在 C++ 侧跳过 `DEFERRED_THICKNESS_AMEND`，保护折射/半透明材质并确保无光追硬件自动安全回退。
   - **可选热力图调试 (`eevee_rt_thickness_debug`)**：统一在主视图末段叠加一次物理厚度热力图。

---

## 十八、 模块十五：EEVEE OIDN 光照降噪与 NVIDIA DLAA 抗锯齿管线

### 核心文件
- **EEVEE OIDN 光照降噪**：[eevee_oidn.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_oidn.cc)（新增）、`eevee_film.{hh,cc,_shared.hh}`、`eevee_renderbuffers.{cc,_shared.hh}`、`eevee_film.bsl.hh`、`eevee_deferred_combine.bsl.hh`、`source/blender/draw/CMakeLists.txt`
- **EEVEE NVIDIA DLAA (Vulkan)**：[GPU_dlaa.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/GPU_dlaa.hh)（新增）、[gpu_dlaa.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/intern/gpu_dlaa.cc)（新增）、[vk_dlaa.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_dlaa.cc)（新增）、`source/blender/gpu/CMakeLists.txt`、`vk_device.{hh,cc}`、`GHOST_ContextVK.cc`、`eevee_film.{hh,cc}`、`eevee_sampling.cc`
- **DNA / RNA / UI**：`DNA_scene_types.h`（`SCE_EEVEE_DLAA_ENABLED = 1 << 30`、`eSceneEEVEE_OIDNFlag`、`SceneEEVEE::oidn_flags`）、`rna_scene.cc`、`properties_render.py`

### 技术架构与关键实现
1. **EEVEE OIDN 漫反射光照降噪 (`Film::denoise_lighting` / `FILM_OIDN_COMBINE`)**：
   - 在 `RenderBuffersInfoData` 与 `FilmData` 新增 `oidn_id`（指向连续的 Direct / Indirect / Albedo / Normal 4 个内部 Film 层），当 `use_oidn_viewport` 或 `use_oidn_render` 开启时，仅对直接漫反射与间接漫反射光照独立执行 OpenImageDenoise `RT` 滤镜（`hdr=true, cleanAux=false`，视口用 `Balanced`、渲染用 `High`），随后由 `FILM_OIDN_COMBINE` 重新合成回画面，保留高光与高频纹理锐度。
   - **采样上限渐弱/跳过**：实时视口渐弱至 `16` 采样，视口图像渲染渐弱至 `64` 采样，最终渲染预算 `>= 64` 采样时直接跳过 OIDN；离线渲染跨帧复用 `Film::OIDNState::cache` 热网络；设备选择按 `当前 GPU UUID 匹配 -> 其他加速器 -> CPU` 降级，失败时不破坏原始 Film 输出。
2. **EEVEE NVIDIA DLAA 原生分辨率抗锯齿 (`FILM_DLAA_PREP` -> `GPU_dlaa_evaluate` -> `FILM_DLAA_RESOLVE`)**：
   - `vk_dlaa.cc` 在 Windows + Vulkan + `WITH_DLSS` 条件下通过 NGX SDK（`NGX_BLENDER_APP_ID = 100334311ULL`）创建原生 `1.0×` DLAA 特性，接收 `color_tx`、`depth_tx`、`motion_tx`、`jitter_x/y` 与 `reset` 标志输出至 `output_tx`；`GHOST_ContextVK.cc` 与 `vk_device.{hh,cc}` 负责查询并开启 NGX 所需 Vulkan 实例/设备扩展。
   - 执行顺序严格位于 **OIDN 光照降噪之后**，非 RTX 或非 Vulkan 环境下 `GPU_dlaa_is_supported()` 返回 `false` 并自动无缝回退。

---

## 十九、 模块十六：EEVEE 阴影改进（局部高精度投影、亚纹素抖动、阴影降噪与 Vulkan 管线优化）

### 核心文件
- **局部高精度投影与亚纹素抖动**：[DNA_light_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_light_types.h)（`shadow_focus_collection`、`shadow_projection_flags`、`shadow_focus_margin`）、[rna_light.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_light.cc)、`blenkernel/intern/light.cc`、`versioning_503.cc`、`properties_data_light.py`、`eevee_light.{hh,cc,_shared.hh}`、[eevee_shadow.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_shadow.hh) / [eevee_shadow.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_shadow.cc)、`eevee_shadow_shared.hh`、`eevee_light_shadow_setup.bsl.hh`、`eevee_shadow.bsl.hh`、`eevee_shadow_tilemap_lib.bsl.hh`、`eevee_shadow_tag_usage.bsl.hh`、`eevee_shadow_page_defrag.bsl.hh`
- **采样与追踪**：[eevee_uniform_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_uniform_shared.hh)（`ShadowSceneData::use_poisson`）、[eevee_shadow_tracing.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_shadow_tracing.bsl.hh)
- **屏幕空间阴影重构与时域历史**：[eevee_deferred_eval.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_deferred_eval.bsl.hh)（`shadow_filter_comp`）、[eevee_pipeline.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_pipeline.cc)（`diffuse_shadow_filters` / `filter_diffuse_shadows`）、[eevee_raytrace.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_raytrace.hh)（`RayTraceBuffer::ShadowHistory`）、`eevee_shader.{hh,cc}`（`DEFERRED_SHADOW_FILTER`）
- **DNA / RNA / UI**：`DNA_scene_types.h`（`eSceneEEVEE_ShadowFilterFlag`、`SceneEEVEE::shadow_filter_flags`）、`rna_scene.cc`、`properties_render.py`

### 技术架构与关键实现
1. **局部光源亚纹素抖动 (`LIGHT_PROJECTION_JITTER` / `use_shadow_projection_jitter`)**：
   - 仅限非日光局部光源，存储在 `Light::shadow_projection_flags` bit 0；在 `eevee_light_shadow_setup.bsl.hh` 中配合 `uni.uniform_buf.shadow.use_jitter` 计算 `shift = (rng_2D(SAMPLING_SHADOW_X) * 2 - 1) / SHADOW_MAP_MAX_RES`，每采样从未偏移视锥体重新构造 `winmat` 与 `corners`（绝不累积偏移），并将偏移量写入 `LightLocalData::{projection_shift_x, projection_shift_y}` 供 `shadow_punctual_coordinates` / `shadow_focus_coordinates` 对齐采样。
2. **局部光源高精度裁切投影 (`use_shadow_focus` / `light.shadow_focus`)**：
   - `Light::shadow_projection_flags` bit 1 开启，`shadow_focus_collection` 指向目标集合（`light_foreach_id` 维护 ID 引用，`versioning_503.cc` 对老工程自动初始化 `shadow_focus_margin = 0.15f`）。
   - `LightModule::sync_shadow_focus()` 根据集合及子集合可见物体包围盒与 `margin` 计算紧裁切范围 `(cx, cy, extent, face_id)` 存入 `light.shadow_focus`，`ShadowPunctual` 为该立方体面额外分配 1 张 Tilemap（`local_tilemap_count() + 1`）；`shadow_focus_contains()` / `shadow_focus_coordinates()` 与 `eevee_shadow.bsl.hh` (`punctual_depth`) 优先采样高精度图并保留原面用于缺页回退与跨边界射线；`eevee_shadow_tag_usage.bsl.hh` 跳过过大透明/体积接收物（`radius >= -_lP.z * crop.z * 0.125f`）避免铺满整个高精度页面池。
3. **Vulkan 离线阴影快速路径减同步与峰值溢出统计**：
   - `shadow_view_upper_bound()` 区分方向光（仅 LOD 0）与局部光（`SHADOW_TILEMAP_LOD + 1`）精确计算视口上限；在 `max_views <= 2 * SHADOW_VIEW_MAX` 的离线快速路径下，Vulkan 跳过每采样多余的 `async_flush_to_host()` 与第二批前的 `GPU_flush()`。
   - `ShadowStatistics` 新增 `peak_page_used_count`，由 `eevee_shadow_page_defrag.bsl.hh` 跨采样持续取最大值，离线渲染结束后由 `ShadowModule::report_page_usage()` 统一读回一次汇报阴影池溢出；`ShadowModule::swap_atlas()` 支持复用阴影 Atlas 显存。
4. **分层泊松盘软阴影采样 (`SCE_EEVEE_SHADOW_POISSON`)**：
   - 在 `eevee_shadow_tracing.bsl.hh` 中，当 `use_poisson && ray_count > 1 && light.type != LIGHT_RECT && shadow_random` 成立时，利用蓝噪声旋转等面积圆环分层采样点，并结合 `noise.a - 0.5f` 做奇偶反向受限扇区抖动（`0.04 * j * inv_count`，保证至少 80% 单扇区最小角间距）与逐光线独立 `trace_jitter`；矩形面光（`LIGHT_RECT`）继续采用 `SAMPLING_RAYTRACE_U` 笛卡尔 Halton 序列。
5. **漫反射阴影可见性解耦存储与三模式 Compute 重构 (`light_eval_frag` + `shadow_filter_comp`)**：
   - 开启任意屏幕空间阴影滤波且存在软阴影光源时，`direct_radiance_imgs` 扩展层 `3..5` 分别写入：`Layer 3` = RGB9E5 逐通道阴影可见性比值 `saturate(light_shadowed / light_unshadowed)`、`Layer 4` = RGB9E5 无遮挡照度 `full`、`Layer 5` = `packSnorm4x8(Ng, (bin + 1) / 127)` 元数据；仅针对 `CLOSURE_BSDF_DIFFUSE_ID` 且 `!use_transmission && ctx.has_soft_shadow` 像素写入，绝不污染高光、透射或材质反照率。
   - **`shadow_filter_comp`（8×8 Compute，`DEFERRED_SHADOW_FILTER`）**：
     - **联合保边权重**：对 5 点十字核（双边/钳制）或 3×3 扩张核（À-Trous `mode=2`，对角权重 `0.25`、正交 `0.5`）计算 `exp2(-plane - 16 * |delta|² - 24 * |n - N|²)`，其中 `plane = abs(dot(Q - P, N)) / max(1e-5, abs(z) * 0.001 * step_size)`，`delta` 为无遮挡照度相对差。
     - **方差引导 À-Trous (`SCE_EEVEE_SHADOW_ATROUS`)**：首轮估算局部可见性方差并写入 `filtered_img` Alpha 通道，后续 2 轮扩张尺度乘以 `exp2(-|diff|² / (0.01 + 6 * (var_c + var_q)))` 防止跨影界渗色。
     - **交互视口时间累积 (`SCE_EEVEE_SHADOW_TEMPORAL`)**：视图级 `RayTraceBuffer::ShadowHistory` 维护双缓冲 `frames[2]`（Layer 0 存 `(value, variance)`、Layer 1 存 `(N, z)`）；优先通过 `velocity_tx`（无效时回退 `prev_projection`）重投影上一帧坐标，以 `dot(geom.xyz, N) > 0.95` 且 `abs(geom.w - expected) < 0.01 * abs(expected)` 拒绝遮挡变化，并将历史值钳制在当前邻域 `[lo, hi]` 后以 `0.8` 权重混合。
     - **最终回写**：末轮（`last_pass`）按元数据 `bin` 将 `full * saturate(value)` 写回 `lighting_img` 对应漫反射层，随后正常进入次表面散射与 `Deferred.Combine`。

---

## 二十、 模块十七：EEVEE 硬件光追混合 / 纯硬件反射 (`HWRT Reflections`)

### 核心文件
- **共享光追场景与贴图缓存**：[eevee_ddgi_accel.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_ddgi_accel.hh) / [eevee_ddgi_accel.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_ddgi_accel.cc)（`RTSceneModule` + `TextureCache`）、[eevee_rt_shading_lib.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_shading_lib.bsl.hh)（新增）
- **HWRT 反射追踪与集成**：[eevee_hwrt.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_hwrt.bsl.hh)（新增）、[eevee_raytrace.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_raytrace.hh) / [eevee_raytrace.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_raytrace.cc) / [eevee_raytrace_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_raytrace_shared.hh)、`eevee_ray_{generate,trace,denoise}.bsl.hh`、`eevee_shader.{hh,cc}`、`eevee_instance.{hh,cc}`
- **DNA / RNA / UI / 版本迁移**：`DNA_scene_types.h`（`RAYTRACE_EEVEE_METHOD_HYBRID = 2`、`RAYTRACE_EEVEE_METHOD_HARDWARE = 3`、`RAYTRACE_EEVEE_HWRT_{COMPACT,DEBUG,FILTER,TEXTURES}`、`hwrt_{max_roughness,max_distance,bounces,shadow_samples}`）、`rna_scene.cc`、`properties_render.py`、`versioning_503.cc`

### 技术架构与关键实现
1. **统一 `RTSceneModule` 与材质贴图同步**：
   - 将原 `DDGIRayTraceBackend` 升级为 `RTSceneModule`（挂在 `Instance::rt_scene`），在 DDGI 或 HWRT 反射任一激活时统一构建 BLAS/TLAS、三角面八面体法线缓冲（`tri_normal_buf_` 压缩为 `uint4`）、实例材质表、灯光/Gobo/Light Blocker 资源。
   - 启用 `RAYTRACE_EEVEE_HWRT_TEXTURES` 时通过 `RTSceneModule::TextureCache` 为命中网格上传打包 UV（`hit_uv`）、材质通道映射参数（`hit_params`）及双采样模式纹理数组（`hit_repeat_tx` / `hit_clamp_tx`），在光追命中点基于射线圆锥扩散角计算 Mipmap LOD 采样 Base Color / Roughness / Metallic / Emission。
2. **两级模式与射线分流 (`eevee_ray_trace.bsl.hh` + `eevee_hwrt.bsl.hh`)**：
   - **`Hybrid` (`hwrt_mode = 2`)**：仅对 `CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID` 且 `roughness <= hwrt_max_roughness` 的像素执行候选标记；先跑 `Trace.Planar` 与 `Trace.Screen`（首采样或模式切换无历史反馈时直接交由 HWRT），屏幕未命中写入 `ray_time = -1.0`，交由 HWRT 精确补齐离屏反射。
   - **`Hardware` (`hwrt_mode = 3`)**：符合条件的镜面/光泽像素直接跳过屏幕与平面追踪，全程走 `Trace.HWRT`。
   - **压缩队列与二次反弹**：可选 `RAY_HWRT_COMPACT` 将分散未命中像素压缩进连续 `hwrt_pixels_` 缓冲区以间接调度 `RAY_HWRT_TRACE`；在非视口交互且 `hwrt_bounces >= 2` 时，对低粗糙（`r < 0.25`）高菲涅尔（`max(F) > 0.15`）的首次命中点原子压入 `hwrt_secondary_` 队列并派发 `Trace.HWRT.Second`（`second = true` 特化常量）。
   - **命中着色与降噪保护**：复用了 `eevee_rt_shading_lib.bsl.hh` 的直接光/阴影/Gobo/Blocker/自发光与 DDGI + LightProbe 间接光评估；在 `eevee_ray_denoise.bsl.hh` 中当启用 `RAYTRACE_EEVEE_HWRT_FILTER` 且 `apparent_roughness < 0.05` 时按中心 `ray_time` 施加指数深度边缘权重，抑制镜面边缘远处漏光；非 Vulkan / 无 Ray Query 设备自动回退 `RAYTRACE_EEVEE_METHOD_SCREEN`。

---

## 二十一、 模块十八：EEVEE 离线动画渲染与 Vulkan 帧间性能全链路优化

### 核心文件
- **跨帧显存缓存与零拷贝结果合并**：[RE_engine.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/render/RE_engine.h)（`RenderEngineFrameCache`）、[engine.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/render/intern/engine.cc)、[render_result.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/render/intern/render_result.h) / [render_result.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/render/intern/render_result.cc)、[eevee_engine.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_engine.cc)（`EEVEEFrameCache`）
- **Vulkan 纹理池、提交线程 GC 与并行回读**：[vk_texture_pool.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_texture_pool.cc)、[vk_device_submission.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_device_submission.cc)、[vk_data_conversion.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_data_conversion.cc)
- **色彩转换与 JPEG 编码加速**：[colormanagement.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/imbuf/intern/colormanagement.cc)、[format_jpeg.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/imbuf/intern/format_jpeg.cc)
- **v0.20 / v0.34 (P10–P17) 新增**：`source/blender/imbuf/intern/openexr/openexr_api.cpp`、`source/blender/gpu/GPU_pipeline_warmup.hh`、`source/blender/gpu/vulkan/{vk_pipeline_pool.cc,vk_device_submission.cc,vk_storage_buffer.cc,render_graph/vk_command_builder.cc}`、`source/blender/gpu/intern/gpu_storage_buffer.cc`、`source/blender/depsgraph/intern/eval/deg_eval.cc`、`source/blender/render/{RE_compositor.hh,intern/compositor.cc,intern/pipeline.cc}`、`source/blender/compositor/{intern/node_tree_evaluator.cc,intern/shader_operation.cc,cached_resources/intern/cached_shader.cc}`、`source/blender/nodes/composite/nodes/node_composite_levels.cc`、`source/blender/draw/intern/{draw_context.cc,draw_cache_impl_mesh.cc,mesh_extractors/extract_mesh_vbo_tan.cc}`、`source/blender/draw/engines/eevee/{eevee_engine.cc,eevee_instance.cc,eevee_light.cc,eevee_shadow.cc,eevee_sync.cc,eevee_ddgi_accel.cc}` 及着色器 `eevee_shadow_tilemap_{lib,finalize}.bsl.hh`、`eevee_shadow_tag_{update,usage}.bsl.hh`、`eevee_depth_of_field_{scatter,accumulator}.bsl.hh`、`eevee_ddgi_{classify,ray_trace}.bsl.hh`、`eevee_volume{,_lib}.bsl.hh`、`eevee_surf_{volume,occupancy}.bsl.hh`

### 技术方案要点
1. **离线动画跨帧复用 Shadow Atlas (`EEVEEFrameCache`)**：在 `RenderEngine` 上挂载随 Depsgraph 生命周期释放的 `frame_cache`；Vulkan 离线动画（`RE_ENGINE_ANIMATION`）每帧将 `shadow_atlas_tx_` 后备显存交换给新 `Instance` 复用（仅在剩余显存 `free_kib > total_kib / 8` 时保留，为合成器留出安全余量），并在 `delete instance` 后调用 `GPU_flush()` 及时向提交线程移交已释放的大型图集引用。
2. **整帧通道零拷贝合并 (`share_full_frame`)**：后台离线 EEVEE 动画（`G.background && RE_ENGINE_ANIMATION`）渲染完成全尺寸单 Tile 帧后，`RE_engine_end_result()` 调用 `render_result_merge(re->result, result, true)`，直接共享 `rpassp->ibuf->float_buffer` 的 `ImplicitSharingInfo` 句柄，省去整帧多通道逐行 `memcpy`。
3. **Vulkan 内存池与回读并行化**：
   - `VKTexturePool::acquire_texture_impl()` 改为零拷贝扫描段列表，且在 `G.background` 离线模式下采用最佳紧匹配（Best-Fit）避免小目标切碎大段显存；
   - `VKDevice::submission_runner()` 在无新提交任务但存在未回收完成批次（`previous_gc_timeline != last_submitted_timeline`）时主动触发 `orphaned_data.destroy_discarded_resources()`，降低帧间峰值显存；
   - `vk_data_conversion.cc` 的 `HALF_TO_FLOAT` 转换以 `256K` 粒度并行化（`threading::parallel_for`）。
4. **ImBuf 原地色彩变换与 `JCS_EXT_RGBX` 直写**：
   - `do_display_buffer_apply_thread()` 识别 `display_buffer == handle->buffer` 原地场景，跳过临时 `linear_buffer` 分配与两次全帧拷贝；
   - `format_jpeg.cc` 在支持 `JCS_EXTENSIONS` 的 `libjpeg-turbo` 下将 3 通道 `JCS_RGB` 切换为 4 字节 `JCS_EXT_RGBX` 直接逐行喂入 `ibuf->byte_data()`，跳过 4→3 字节重排拷贝，同时保留 ICC 色彩配置写入。
5. **v0.20 扩展（OpenEXR 扫描线并行写出、Vulkan 管线预热与跨引擎默认优化）**：
   - `openexr_api.cpp` 为单视图无压缩动画 EXR 引入 128 行分带（band）流水线，通过 `threading::parallel_invoke` 并行执行下一分带的 `float_to_half_clamp_array` 转换与当前分带的 `output.writePixels(band)`；
   - 新增 `GPU_pipeline_warmup.hh` (`warm_graphics_pipelines`) 批量并行预热 Vulkan 图形管线，并在 `vk_pipeline_pool.cc` 支持本地增量构建管线缓存；
   - `RE_engine_end_result()` 整帧零拷贝合并同时覆盖 `BLENDER_EEVEE` 与 `BLENDER_EEVEE_HWRT`，采样循环在采样边界安全响应任务取消，且 `SceneEEVEE` 默认采样调整为 `taa_samples = 8`、`taa_render_samples = 16`。
6. **v0.34 (P10–P17) 离线与视口全链路提速 + 体积光/DDGI 画质修复**：
   - **离线动画合成器复用与 VSM/DOF 优化（P10–P12）**：`deg_eval.cc`、`eevee_shadow.cc`、`eevee_shadow_tilemap_{lib,finalize}.bsl.hh`、`eevee_depth_of_field_{scatter,accumulator}.bsl.hh` 及 `render/intern/{compositor,pipeline}.cc`、`compositor/{node_tree_evaluator.cc,cached_shader.cc}` 实现离线动画跨帧复用合成器求值器与着色器缓存、VSM 整页矩形裁剪与多灯调度优化；实测 Ai Kotoba 2400×1080 16 spp 20 帧动画相对官方 5.3 吞吐提升 `+118.74%`（对齐散射分辨率）/`+94.85%`（保留全分辨率光斑）。
   - **视口零同步 `Levels` 与并行网格准备（P13–P14）**：`node_composite_levels.cc` 按输出连接按需计算均值/标准差；仅请求均值且无节点预览时将测光结果保留为全精度 `1×1` GPU 纹理并由 `ShaderOperation` 广播至图像像素，彻底消除 Vulkan 视口 CPU/GPU 同步回读停顿；`draw_context.cc` 在对象模式按缓存去重并行准备法线与切线；`eevee_shadow.cc` / `eevee_light.cc` 在 DDGI 视口启用整页矩形裁剪并修复太阳灯正交级联无谓释放阴影资源。
   - **动态网格 `20³` 分区阴影失效与方向光 GPU 簇保守投影（P15–P16）**：在 CPU 对符合条件的视口更新网格（256–65536 顶点、最多 65536 三角形、对角线 ≥ 3 单位，预算 3072 分区）按三角形重心分箱分区并同时标记前后帧包围盒，保留未波及静态驻留页；`eevee_shadow_tag_update.bsl.hh` 在方向光顶点阶段对簇包围盒做正交投影并追加 `0.52` 页保守边界；`extract_mesh_vbo_tan.cc` / `draw_cache_impl_mesh.cc` 为单 UV 完整角法线三角/四边面提供 MikkTSpace 直接入口。
   - **Vulkan BLAS 合批与 `RTSceneModule` 并行/增量同步（P14–P16）**：`eevee_ddgi_accel.cc` 放宽普通视口局部区间更新阈值至 `75%`、合并相邻脏区拷贝、并行准备索引/材质/法线/UV（上限 80 万三角形，`EEVEE_SERIAL_VIEW_RT=1` 可禁用）并通过映射缓冲批量上传（`vk_storage_buffer.cc` / `gpu_storage_buffer.cc`）；`vk_device_submission.cc` / `vk_command_builder.cc` 合批构建最多 128 个连续独立新建单三角网格 BLAS（`EEVEE_SERIAL_BLAS=1` 可禁用）。实测重负载 10 灯 + HWRT + 合成器场景前台播放由 `3.80 FPS` 升至 `17.73 FPS`。
   - **细网格体积光抗斜纹滤波（P17）**：`eevee_volume{,_lib}.bsl.hh`、`eevee_surf_{volume,occupancy}.bsl.hh` 与 `eevee_shadow_tag_usage.bsl.hh` 在普通 EEVEE 体积网格宽度为 `1` 或 `2` 像素时采用 `2×2` 分层深度抖动（统一占用、介质、阴影和散射采样），仅对散射量增加 4 个同深度邻域反差保边取样，消除规则斜纹伪影且不影响粗网格及独立 RT 体积路径。

---

## 二十二、 关键资源槽位、枚举 ID 与 `gemini_mode` 注册表

### 1. EEVEE 自定义着/采样/缓冲槽位（`eevee_defines.hh`）
- `PORTAL_MAX = 8`、`PORTAL_BUF_SLOT = 12`（SSBO）、`PORTAL_RADIANCE_TEX_SLOT = 21`（Sampler）
- `LIGHT_COOKIE_TEX_SLOT = 20`（Sampler）、`LIGHT_COOKIE_ATLAS_RES = 2048`、`LIGHT_COOKIE_ATLAS_MAX_RES = 4096`、`LIGHT_COOKIE_MAX_LAYERS = 16`、`LIGHT_COOKIE_PACK_GROUP_SIZE = 16`
- `LIGHT_BLOCKER_SDF_TEX_SLOT = 27`（Sampler3D，`LIGHT_BLOCKER_SDF_RES = 32`）、`LIGHT_BLOCKER_BUF_SLOT = 13`（SSBO）、`LIGHT_OVERRIDE_BUF_SLOT = 14`（SSBO）、`LIGHT_OBJ_OVERRIDE_MASK_BUF_SLOT = 15`（SSBO）
- `OUTLINE_COLOR_SLOT = 6`（Image）、`OUTLINE_INFO_SLOT = 7`（Image）、`OUTLINE_JFA_STEP_GROUP_SIZE = 16`
- `VBAO_BUF_SLOT = 7`（UBO）、`DDGI_BUF_SLOT = 8`（UBO）、`RT_THICKNESS_BUF_SLOT = 9`（UBO）
- `VBAO_RESOLVED_TEX_SLOT = 22`、`DDGI_IRRADIANCE_TEX_SLOT = 23`、`DDGI_DISTANCE_TEX_SLOT = 24`、`DDGI_PROBE_DATA_TEX_SLOT = 25`、`FAST_GI_VISIBILITY_TEX_SLOT = 26`
- `DDGI_PROC_COOKIE_RES = 256`、`DDGI_PROC_COOKIE_MAX_LAYERS = 16`、`DDGI_PROC_COOKIE_LAYER_OFFSET = 16`
- 新增着色器枚举（`eevee_shader.hh`）：`FILM_OIDN_COMBINE`、`FILM_DLAA_PREP`、`FILM_DLAA_RESOLVE`、`DEFERRED_SHADOW_FILTER`、`RAY_HWRT_COMPACT`、`RAY_HWRT_TRACE`、`DDGI_GOBO_BAKE`
- 新增场景与光追标志位（`DNA_scene_types.h`）：`SCE_EEVEE_DLAA_ENABLED = (1 << 30)`、`eSceneEEVEE_OIDNFlag`（`VIEWPORT=1<<0`, `RENDER=1<<1`）、`eSceneEEVEE_ShadowFilterFlag`（`POISSON=1<<0`, `BILATERAL=1<<1`, `TEMPORAL=1<<2`, `ATROUS=1<<3`）、`RaytraceEEVEE_Method`（`HYBRID=2`, `HARDWARE=3`）、`RaytraceEEVEE_Flag`（`HWRT_COMPACT=1<<2`, `HWRT_DEBUG=1<<3`, `HWRT_FILTER=1<<4`, `HWRT_TEXTURES=1<<5`）

### 2. Legacy 节点与 Flag 注册表（`BKE_node_legacy_types.hh` & `DNA_node_types.h` / `GPU_material.hh`）
- `SH_NODE_LIGHT_PROJECTION = 726`、`SH_NODE_GLSL_FUNCTION = 807`、`SH_NODE_OUTLINE_CONTROL = 813`、`SH_NODE_GLSL_NPR = 814`、`CMP_NODE_CUSTOM_LUT = 336`（注：12 个 `CompositorNodeGemini*` 及独立双端节点 `CompositorNodeFilmGrain` 均采用纯 UString ID 注册，无需占用 Legacy 数字宏）
- `LIGHTPROBE_TYPE_DDGI = 3`（`DNA_lightprobe_types.h`）
- `SHD_SUBSURFACE_RT_THICKNESS = 7`（`DNA_node_types.h`）、`GPU_MATFLAG_SUBSURFACE_RT_THICKNESS = (1 << 30)`（`GPU_material.hh`）、G-Buffer `Header` bit 30 `use_rt_thickness`（`eevee_gbuffer_types.bsl.hh`）
- `NodeShaderGLSLNPR` `custom1` 预设：`0 UNIVERSAL_CEL`, `1 SKIN_FACE_SDF`, `2 METAL_ENDFIELD`, `3 EYE_PARALLAX`, `4 HAIR_WET_CLOTH`
- `NodeShaderGLSLNPR` `custom2` 位掩码：`[0..1] SPEC_MASK`, `(1<<2) MULTI_LIGHT_FLATTEN`, `(1<<3) RECEIVE_SHADOWS`, `(1<<4) USE_FACE_SDF`, `(1<<5) WET_CLOTH_MODE`, `(1<<6) SDF_INVERT_X`, `(1<<7) USE_CUSTOM_GLSL`, `(1<<8) PENDING_GLOBAL_INIT`（`node_shader_glsl_npr.cc` 运行时初始化标记）

### 3. `compositor_gemini.glsl` `gemini_mode` 分发表
| `gemini_mode` | 功能 | `gemini_mode` | 功能 |
| :--- | :--- | :--- | :--- |
| `1` | `eval_gemini_sharpen` | `43` | `eval_gemini_glow_starburst`（1/4 Res GPU 星芒/拉丝） |
| `2` | `eval_gemini_soften` | `5` | `eval_gemini_spectral_dispersion` |
| `3` | `eval_gemini_dlss_filter` | `6` | `eval_gemini_chromatic_aberration` |
| `40` | `eval_gemini_glow_extract`（全分辨率高亮） | `7` | `eval_gemini_color_grade` |
| `41` | `eval_gemini_glow_combine`（含上采样/色散/污渍） | `8 / 80` | `eval_gemini_lens_dirt`（全图 / 纯遮罩） |
| `42` | `eval_gemini_glow_extract_quarter`（1/4 Res 4× 抗锯齿） | `9 / 90` | `eval_gemini_vignette`（全图 / 纯暗角） |
| `10 / 100` | `eval_gemini_lens_distortion`（图像 / UV） | `11 / 110` | `eval_gemini_film_halation`（全图 / 纯红晕） |
| `12 / 120` | `eval_gemini_lens_flare`（全图 / 纯眩光） | | |

---

## 二十三、 二次开发实操指南 (How-to Recipes)

### Recipe A：如何在 `gemini_node` 中新增第 13 个合成器节点
1. **Shader 侧**：在 `compositor_gemini.glsl` 编写 `float4 eval_gemini_<name>(...)` 并在 `main()` 分配空闲 `gemini_mode`（如 `13 / 130`）；确保新函数放置在 `float4 eval_gemini_sharpen(` 之后，否则会被 GLSL 暴露功能误识别为公共 Helper。
2. **节点 C++ 侧**：在 `node_composite_gemini.cc` 的 `node_composite_gemini_cc` 命名空间追加预设表、`get_*_preset_def`、`update_gemini_*`（套用 `gemini_sync_preset`）、`node_declare_*`、`Gemini*Operation`、`register_node_*`（挂载 `node_gemini_draw_buttons` + `gemini_node_init`），并在底部 `node_composite_gemini_expose_glsl()` 增加 `else if (idname == "CompositorNodeGemini...")` 分支（`fn_marker` 填 `"float4 eval_gemini_<name>("`）。
3. **RNA 与菜单**：在 `rna_nodetree.cc` 追加 `define("CompositorNode", "CompositorNodeGemini...");`，在 `node_add_menu_compositor.py` 的 `NODE_MT_compositor_node_gemini_base` 插入菜单项。

### Recipe B：如何扩充相机畸变预设或 LUT 预设
- **相机 Brown-Conrady 预设**：同步修改 `rna_camera.cc` 中的 `brown_conrady_preset_items` 与 `rna_camera_brown_conrady_preset_vals()`（严格保持 ID 一致，且保证默认 `strength == 1.0f` 以兼容反向校对）。
- **胶片 LUT 预设**：直接把 `.cube` 拷贝至 `release/datafiles/colormanagement/custom_luts/`，C++ 目录扫描与安装脚本会自动包含。

### Recipe C：安全扩展 `DNA` 结构体与兼容旧工程
- 修改 `DNA_*.h` 后，`makesdna` 会自动校验对齐；**严禁在结构体中间插入字段或打破 8 字节指针成员对齐**（新增字段尽量 4 字节成对或放至 `*runtime` 指针之前）。
- 若非 0 初始化字段（例如倍率默认 `1.0f`），必须在 `versioning_503.cc` 使用 `DNA_struct_member_exists(fd->filesdna, ...)` 补充老文件初始化，否则打开老工程会因零填充而异常。

---

## 二十四、 构建、NTFS 热重命名、回归测试与开发红线

1. **标准增量编译安装命令**：
   ```powershell
   cmake --build D:\Blender_EEVEE_OIDN\build_windows_x64_vc17_Release --config Release --target INSTALL -- /m
   ```
   > **重要**：UI Python 脚本（`scripts/startup/bl_ui/*.py` 等）必须通过 `--target INSTALL` 才会同步到 `bin\Release\5.3\scripts\`。

2. **解决 Windows `LNK1104`（运行中 `blender.exe` 被用户占用）**：
   - 在不强杀用户当前窗口的前提下，利用 NTFS 允许对已映射进程可执行文件原地重命名的特性：
     ```powershell
     Rename-Item -Path "D:\Blender_EEVEE_OIDN\build_windows_x64_vc17_Release\bin\Release\blender.exe" -NewName "blender_running_old.exe" -Force
     ```
   - 重命名后原进程继续正常运行，随后重新执行 `cmake --build ... --target INSTALL` 即可无阻链接出全新 `blender.exe`。

3. **无头回归验证规范（务必加 `--factory-startup`）**：
   - 基础 smoke & EEVEE/合成器自动化验证示例：
     ```powershell
     D:\Blender_EEVEE_OIDN\build_windows_x64_vc17_Release\bin\Release\blender.exe --factory-startup -b --python <your_test_script.py>
     ```
   - 在脚本中新建测试节点后如需触发生命周期 `updatefunc`，调用 `tree.update_tag()` 后接 `bpy.context.view_layer.update()`。
   - 现有可复用验证脚本目录：`C:\Users\31173\.gemini\antigravity\brain\632fd715-ce80-4490-9558-38da092450cb\scratch\`（含 `verify_gemini_presets_and_upgrades.py`、`verify_gemini_film_flare_anamorphic.py`、`benchmark_and_verify_expose.py`、`verify_npr_global_sync.py`）。

4. **开发红线与硬性约束**：
   - **禁止修改 `intern/cycles/kernel/device/gpu/kernel.h`**（已有约束）。
   - 修改 `compositor_gemini.glsl` 中 `CompositorNodeGemini*` 各分段顺序或签名时，务必同步检查 `node_composite_gemini_expose_glsl()` 中的 `helpers_end` (`float4 eval_gemini_sharpen(`) 与函数截取边界，避免导出的脚本夹带相邻节点源码。
