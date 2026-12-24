# BlenderGemini 5.3 开发者技术文档

> **版本号**：`gemini-5.3.v0.14`（基于 Blender 5.3.0 `02f0899d78e`）  
> **代码库根目录**：`D:\Blender_EEVEE_OIDN\blender`  
> **Release 构建与安装目录**：`D:\Blender_EEVEE_OIDN\build_windows_x64_vc17_Release`（可执行文件位于 `bin\Release\blender.exe`）  
> **基准提交**：基于 Blender 5.3.0 (`02f0899d78e` `Release: Bump to 5.3 release`)  
> **改动规模**：`157` 个追踪文件修改（`+9206 / -234` 行）+ `31` 个新增源码/预设/LUT 文件  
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
16. [模块十三：EEVEE 硬件光追次表面厚度估计 (`RT Thickness` / `RTSSS`)](#十六-模块十三eevee-硬件光追次表面厚度估计-rt-thickness--rtsss)
17. [关键资源槽位、枚举 ID 与 `gemini_mode` 注册表](#十七-关键资源槽位枚举-id-与-gemini_mode-注册表)
18. [二次开发实操指南 (How-to Recipes)](#十八-二次开发实操指南-how-to-recipes)
19. [构建、NTFS 热重命名、回归测试与开发红线](#十九-构建ntfs-热重命名回归测试与开发红线)

---

## 一、 系统整体架构与渲染管线挂接点

```mermaid
flowchart TD
  DNA["DNA & RNA 数据模型 (Camera / Scene / Light / Object / Node / UserDef)"] --> DEG["Depsgraph & node_tree_update (NTREE_CHANGED_SOCKET_PROPERTY)"]
  DEG --> MAT_EVAL["GPU Codegen & 材质编译 (gpu_codegen.cc / gpu_node_graph.cc)"]
  MAT_EVAL --> SHD_NODES["定制材质节点 (GLSL_NPR / GLSLFunction / OutlineControl / LightProjection / Aniso BSDF)"]

  SHD_NODES --> EEVEE_PIPE["EEVEE 实时管线 (eevee_instance.cc / eevee_pipeline.cc)"]
  EEVEE_PIPE --> PORTAL["PortalModule (最多8路画中画Capture)"]
  EEVEE_PIPE --> COOKIE["Light Cookie Atlas (512x512x16 灯光投影)"]
  EEVEE_PIPE --> DDGI["DDGIModule & VBAOModule (Vulkan HWRT探针GI + 32-bit位掩码AO)"]
  EEVEE_PIPE --> RTSSS["RTThicknessModule (Vulkan rayQuery SSS几何厚度估计 + 联合双边/EMA)"]
  EEVEE_PIPE --> DOF["DepthOfField (Optical Bokeh FX 2.0 + 猫眼/口径蚀/双向球差/甜甜圈/弧形叶片/像散/慧差)"]
  EEVEE_PIPE --> OUTLINE["OutlineModule (Detect -> JFA -> Resolve)"]
  EEVEE_PIPE --> FILM["eevee_film (Brown-Conrady 5参数实时畸变)"]

  DNA --> CYCLES_EXT["Cycles 扩展管线"]
  SHD_NODES --> CYCLES_EXT
  CYCLES_EXT --> DLSS["DLSSDenoiser (NVIDIA RTX Ray Reconstruction)"]
  CYCLES_EXT --> PROBE_RT["bake_lightprobe_volume_cycles (Light Probe RT)"]
  CYCLES_EXT --> CYC_PROJ["shader.cpp (LightProjection 子图翻译)"]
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
| **BlenKernel / Depsgraph** | `BKE_node_legacy_types.hh`, `BKE_node_runtime.hh`, `camera.cc`, `light.cc`, `lightprobe.cc`, `node.cc`, `node_tree_update.cc`, `object.cc`, `deg_builder_nodes.cc`, `deg_builder_relations.cc` |
| **GPU 光追与材质 Codegen** | `GPU_ray_tracing.hh`, `vk_ray_tracing.hh/.cc`, `mtl_ray_tracing.hh/.mm`, `GPU_material.hh`, `gpu_codegen.cc`, `gpu_material.cc`, `gpu_node_graph.cc/.hh`, `gpu_shader_codegen_lib.glsl`, `gpu_shader_material_glsl_npr.bsl.hh`（新增）, `gpu_shader_material_light_projection*.bsl.hh`（新增）, `gpu_shader_material_outline_control.bsl.hh`（新增）, `gpu_shader_material_principled.bsl.hh`, `gpu_shader_material_glossy.bsl.hh`, `gpu_shader_material_open_pbr_util.bsl.hh`, `gpu_shader_material_ray_portal.bsl.hh` |
| **Nodes & Editor** | `node_composite_gemini.cc`（新增）, `node_composite_film_grain.cc`（新增）, `node_composite_custom_lut.cc`（新增）, `node_shader_glsl_npr.cc`（新增）, `node_shader_glsl_function.cc`（新增）, `node_shader_light_projection.cc`（新增）, `node_shader_outline_control.cc`（新增）, `node_shader_bsdf_principled.cc`, `node_shader_subsurface_scattering.cc`, `node_edit.cc`, `node_intern.hh`, `node_ops.cc`, `object_add.cc` |
| **Compositor** | `compositor_gemini.glsl`（新增）, `infos/compositor_gemini_infos.hh`（新增）, `compositor_film_grain.glsl`（新增）, `infos/compositor_film_grain_infos.hh`（新增）, `compositor_custom_lut.glsl`（新增）, `infos/compositor_custom_lut_infos.hh`（新增）, `CMakeLists.txt`, `shaders/CMakeLists.txt` |
| **EEVEE 引擎** | `DRW_cycles_dof.hh`（新增）, `eevee_cycles_dof.cc`（新增）, `eevee_ddgi.{cc,hh}` / `eevee_ddgi_accel.{cc,hh}` / `eevee_ddgi_shared.hh`（新增）, `eevee_vbao.{cc,hh}` / `eevee_vbao_shared.hh`（新增）, `eevee_rt_thickness.{cc,hh}` / `eevee_rt_thickness_shared.hh`（新增）, `eevee_outline.cc/.hh`（新增）, `eevee_portal.cc/.hh`（新增）, `eevee_camera.*`, `eevee_depth_of_field.*`, `eevee_light.*`, `eevee_lightprobe.cc`, `eevee_raytrace.*`, `eevee_instance.cc/.hh`, `eevee_pipeline.cc`, `eevee_renderbuffers.cc/.hh`, `eevee_shader.cc/.hh`, `eevee_sync.cc`, `eevee_view.cc/.hh`, `overlay_lightprobe.hh`, 及 `eevee/shaders/*.bsl.hh` |
| **ImBuf / OCIO / LUT** | `custom_lut.cc`（新增）, `IMB_colormanagement.hh`, `colormanagement.cc`, `OCIO_api.hh`, `gpu_shader_binder.cc`, `libocio_processor.cc`, `gpu_shader_display_transform_frag.glsl`, `release/datafiles/colormanagement/custom_luts/*`（新增 16 预设 + LICENSE） |
| **Cycles** | `FindDLSS.cmake`, `denoiser_dlss.cpp/.h`, `intern/cycles/scene/{camera.h,camera.cpp,film.cpp}`, `intern/cycles/blender/{CMakeLists.txt,camera.cpp,display_driver.h,display_driver.cpp,python.cpp,session.cpp,.h,shader.cpp,sync.cpp}`, `intern/cycles/session/{display_driver.h,session.cpp}`, `intern/cycles/device/denoise.*`, `intern/cycles/integrator/{path_trace*,path_trace_display.*,path_trace_work*.*}`, `intern/cycles/blender/addon/{operators.py,properties.py,ui.py}` |
| **UI / Operators / Branding** | `scripts/startup/bl_operators/{render.py,presets.py,__init__.py}`, `scripts/startup/bl_ui/{node_add_menu_compositor.py,node_add_menu_shader.py,properties_data_camera.py,properties_data_light.py,properties_data_lightprobe.py,properties_object.py,properties_render.py,properties_scene.py,space_topbar.py,space_userpref.py}`, `scripts/presets/camera/dof/*`（3 套散景预设）, `release/datafiles/splash.png`, `wm_splash_screen.cc`, `wm_window.cc` |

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
   - **`CompositorNodeGeminiLensDistortion` (`mode 10/100`)** & **`ChromaticAberration` (`mode 6`)**：均使用 `gemini_sample_bicubic`（16-tap Catmull-Rom 权重插值）保证边缘形变与通道偏移锐利无模糊。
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
- **DNA & UBO 扩展**：`CameraDOFSettings` 末尾新增 12 个 4 字节对齐字段（48 字节，严格 8/16 字节对齐）：`bokeh_cats_eye_asymmetry`、`bokeh_hood_cut`、`bokeh_blade_curvature`、`bokeh_donut_radius`、`bokeh_donut_eccentricity`、`bokeh_donut_spider`、`bokeh_astigmatism`、`bokeh_coma`、`bokeh_cats_eye_invert_fg`、`bokeh_bubble_invert_fg`、`bokeh_anamorphic_flip_fg` 与 `bokeh_preset`（`0=CUSTOM` 默认暴露全部参数，`1..7` 对应泡泡焦/旋焦/变形宽银幕/折返甜甜圈/大光圈猫眼/奶油人像/老蔡司忍者镖，经 `rna_CameraDOF_bokeh_preset_update` 自动填入参数并在 EEVEE 与 Cycles 面板中仅展示关键调节项）；`bokeh_bubble` 范围扩展为 `[-1.0, 1.0]`。`DepthOfFieldData` 按 std140 16 字节对齐同步扩展 4 行 `vec4` 槽位。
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

## 十、 模块七：EEVEE & Cycles 灯光投影与自定义衰减

### 核心文件
- DNA / RNA & 版本迁移：[DNA_light_types.h](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesdna/DNA_light_types.h#L80-L215)、[rna_light.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/makesrna/intern/rna_light.cc)、[versioning_503.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/blenloader/intern/versioning_503.cc#L748-L752)
- EEVEE 实现：`eevee_light.cc/.hh/_shared.hh`、`eevee_light_cookie_pack.bsl.hh`、`eevee_light_style_lib.bsl.hh`
- Cycles 实现：[intern/cycles/blender/shader.cpp](file:///D:/Blender_EEVEE_OIDN/blender/intern/cycles/blender/shader.cpp)（`build_light_projection_color` / `add_light_projection_subgraph`）
- 节点：`node_shader_light_projection.cc`、`gpu_shader_material_light_projection.bsl.hh`、`gpu_shader_material_light_projection_lib.bsl.hh`

### 技术方案要点
- **Cookie Atlas**：EEVEE 在每帧光源同步时为带样式节点（13 种 `eLightStyleMode`）的灯光分配图集图层（`LIGHT_COOKIE_ATLAS_RES = 512`、`LIGHT_COOKIE_MAX_LAYERS = 16`，纹理槽 `LIGHT_COOKIE_TEX_SLOT = 20`），通过 `eevee_light_cookie_pack.bsl.hh` 烘焙/更新图案；同时在 `eevee_light_eval.bsl.hh` 应用 `LA_USE_CUSTOM_FALLOFF` 非物理参考距离衰减与 `indirect_fac` 间接光倍率。
- **Cycles 对齐**：`shader.cpp` 遇到 `ShaderNodeLightProjection` 时在 SVM/OSL 节点图中等价重建投影坐标与程序纹理子图，实现**EEVEE 与 Cycles 双引擎通用**。
- **兼容性**：受 `USER_GEMINI_DISABLE_LIGHT_PROJ` 首选项开关控制。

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
1. **`DLSSDenoiser`**：继承 `DenoiserGPU`，枚举 ID 为 `8`，`need_reset_` 控制分辨率变化或重新渲染时的历史帧重置；Python UI 仅在 `_cycles.with_dlss` 为真且系统配置存在 `CUDA` 设备时显示。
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
   - 使用 `#define DNA_GENFILE_VERSIONING_MACROS` 检查 `DNA_struct_member_exists(fd->filesdna, ...)`，当加载无新增成员的旧版 `.blend` 时自动初始化 `Light::indirect_fac = 1.0f`、`SceneEEVEE::portal_max_bounces = 1`，以及 `SceneEEVEE` 的 DDGI、VBAO 与 RT Thickness 默认字段。

---

## 十五、 模块十二：EEVEE 硬件光追动态全局光照 (`DDGI`) 与可见性位掩码遮挡 (`VBAO`)

### 核心文件
- **DDGI 模块（新增 9 文件）**：`eevee_ddgi_shared.hh`、`eevee_ddgi_accel.{hh,cc}`、`eevee_ddgi.{hh,cc}`、`shaders/eevee_ddgi_{lib,ray_trace,classify,blend}.bsl.hh`
- **VBAO 模块（新增 5 文件）**：`eevee_vbao_shared.hh`、`eevee_vbao.{hh,cc}`、`shaders/eevee_vbao.bsl.hh`、`shaders/eevee_vbao_denoise.bsl.hh`
- **集成与对象扩展**：`DNA_scene_types.h`、`DNA_lightprobe_types.h`、`rna_scene.cc`、`rna_lightprobe.cc`、`lightprobe.cc`、`object_add.cc`、`overlay_lightprobe.hh`、`properties_render.py`、`properties_data_lightprobe.py`、`eevee_instance.{hh,cc}`、`eevee_pipeline.cc`、`eevee_raytrace.{hh,cc}`、`shaders/eevee_fast_gi.bsl.hh`、`shaders/eevee_deferred_combine.bsl.hh`

### 架构设计与执行时序
1. **Clean-Room DDGI（GPL 兼容，基于 Majercik et al. 2019/2021）**：
   - 复用 Blender 5.3 原生 `GPU_ray_tracing.hh`（Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`）构建场景 BLAS/TLAS，并通过独立对象 `LIGHTPROBE_TYPE_DDGI = 3`（`Add -> Light Probe -> DDGI Volume`）定义体积范围与分辨率（默认 `12×12×8`）。
   - **纯灯光增量策略**：射线 Miss 严格返回 `0`（不采样 World 环境光），仅累积场景直接光（含离屏光源）、自发光及上一帧原始 DDGI 递归反弹；最终合成阶段才乘以 `ddgi_intensity` 叠加至漫反射结果。
   - 4 个 Compute Pass：`RayTrace` -> `Classify/Relocate` -> `BlendIrradiance`（`6×6` 八面体 + `1px` 镜像边框）-> `BlendDistance`（`14×14` Chebyshev 深度矩 + `1px` 边框），附带可选视口探针调试球。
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

## 十六、 模块十三：EEVEE 硬件光追次表面厚度估计 (`RT Thickness` / `RTSSS`)

### 核心文件
- **GPU 光追自定义实例 ID 扩展**：[GPU_ray_tracing.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/GPU_ray_tracing.hh)、[vk_ray_tracing.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_ray_tracing.hh) / [vk_ray_tracing.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/gpu/vulkan/vk_ray_tracing.cc)、`mtl_ray_tracing.{hh,mm}`
- **BSDF 菜单与材质标记**：`DNA_node_types.h`、`rna_nodetree.cc`、`GPU_material.hh`、`node_shader_bsdf_principled.cc`、`node_shader_subsurface_scattering.cc`、`intern/cycles/blender/shader.cpp`
- **RT 厚度核心模块与着色器（新增 6 文件）**：[eevee_rt_thickness_shared.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness_shared.hh)、[eevee_rt_thickness.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness.hh) / [eevee_rt_thickness.cc](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/eevee_rt_thickness.cc)、[eevee_rt_thickness_eval.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_eval.bsl.hh)、[eevee_rt_thickness_filter.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_filter.bsl.hh)、[eevee_rt_thickness_debug.bsl.hh](file:///D:/Blender_EEVEE_OIDN/blender/source/blender/draw/engines/eevee/shaders/eevee_rt_thickness_debug.bsl.hh)
- **G-Buffer、管线与 UI 集成**：`eevee_gbuffer_types.bsl.hh`、`eevee_gbuffer_write.bsl.hh`、`eevee_deferred_thickness_amend.bsl.hh`、`eevee_defines.hh`、`eevee_shader.{hh,cc}`、`eevee_instance.{hh,cc}`、`eevee_sync.cc`、`eevee_pipeline.cc`、`DNA_scene_types.h`、`versioning_503.cc`、`rna_scene.cc`、`properties_render.py`

### 技术架构与关键实现
1. **双层激活机制（材质级 + 场景级）**：
   - **材质级入口**：在 `Principled BSDF` 与 `Subsurface Scattering` 的 `Subsurface Method` 下拉菜单新增 **`RT厚度估计`**（`SHD_SUBSURFACE_RT_THICKNESS = 7`，`RT_THICKNESS`），与 Blender 5.2+ 默认 Random Walk 保持一致的 `4π` 半径缩放，打上 `GPU_MATFLAG_SUBSURFACE_RT_THICKNESS = (1 << 30)` 并通过 G-Buffer `Header` bit 30（`use_rt_thickness`）传递到延迟管线；在 Cycles 中自动回退为 `CLOSURE_BSSRDF_RANDOM_WALK_ID`。
   - **场景级入口**：`Render Properties -> RT Thickness (SSS)`（`SceneEEVEE` 新增 `rt_thickness_flags`、`rt_thickness_samples`、`rt_thickness_resolution`、`rt_thickness_override_mode`、`rt_thickness_max_distance`），旧 `.blend` 工程经 `versioning_503.cc` 自动初始化默认参数。
2. **仅同步 SSS 网格 + 骨骼形变指纹 + 24-bit 同物体隔离**：
   - `SyncModule::sync_common()` 仅为挂载了 SSS / RT 厚度材质的 `OB_MESH` 调用 `rt_thickness.sync_mesh_object()`，并将 `ResourceID::index()` 通过 `TopLevelAS::add_instance(..., custom_index)` 写入 `VkAccelerationStructureInstanceKHR.instanceCustomIndex`（24-bit），与 G-Buffer `object_id` 严格对齐。
   - `compute_position_fingerprint()` 对顶点数、三角形数及 16 点抽样顶点坐标做 $O(1)$ 指纹校验，自动检测 MMD 骨骼蒙皮与形态键形变并即时更新 BLAS。
3. **两阶段 Compute 管线 + 零侵入写回 G-Buffer**：
   - **Pass 1 (`eevee_rt_thickness_eval`)**：在 G-Buffer 后、Deferred Lighting 前执行；对 SSS 像素沿 `-Ng` 做 Wächter & Binder 稳健起点偏移，采用 45° 聚焦余弦圆锥 + 蓝噪声多样本 `rayQuery`（`gpu_RayFlagsCullFrontFacingTriangles | gpu_RayFlagsNoOpaque`），在候选循环内严格比对 `rayQueryGetIntersectionInstanceCustomIndex(rq, false) == (object_id & 0x00FFFFFFu)` 过滤掉相邻物体（衣物、牙齿、饰品），按 $t_{\max} = \min(\max(r_R,r_G,r_B) \times 6.0,\ d_{\text{max}})$ 自适应截断；支持 `AUTO`（尊重显式 `Thin Wall`/Slab 厚度）与 `FORCE_RT` 模式，非 SSS 像素输出 `-1.0f` 哨兵。
   - **Pass 2 (`eevee_rt_thickness_filter`)**：3x3 物体 ID + 深度 + 法线联合双边滤波（在 `HALF` 模式下兼作双边上采样）+ `prev_persmat` 时域 EMA（`alpha = 0.2` 与深度 Disocclusion 拒绝），并将最终结果以 `ThicknessMode::Slab` **直接写回 G-Buffer 额外数据层**；同时 `eevee_deferred_thickness_amend.bsl.hh` 自动跳过 `header.use_rt_thickness()` 像素，使直接光透射与探针间接光透射无缝复用。
   - **可选热力图调试 (`eevee_rt_thickness_debug`)**：在 `combined_fb` 后以不透明覆盖（`holdout alpha = 0.0f`）叠加蓝→青→绿→黄→红物理厚度热力图。
4. **实测验证（`E:\MMD\P\TEST_G\YYB_ambitious.blend`）**：
   - Vulkan 后端下在角色皮肤节点组 `Body/SKIN` 中切换为 `RT厚度估计`（全局开关关闭），热力图精准呈现手指/小臂（蓝青薄）→小腿（青绿）→大腿/胸腔（黄绿厚）的平滑梯度，裙子/头发零串扰，逆光透射彻底消除原生 Sphere 包围盒近似导致的整腿均匀泛红；OpenGL 后端开启全局开关渲染安全回退无报错（`OPENGL_FALLBACK_OK`）。

---

## 十七、 关键资源槽位、枚举 ID 与 `gemini_mode` 注册表

### 1. EEVEE 自定义着/采样/缓冲槽位（`eevee_defines.hh`）
- `PORTAL_MAX = 8`、`PORTAL_BUF_SLOT = 12`（SSBO）、`PORTAL_RADIANCE_TEX_SLOT = 21`（Sampler）
- `LIGHT_COOKIE_TEX_SLOT = 20`（Sampler）、`LIGHT_COOKIE_ATLAS_RES = 512`、`LIGHT_COOKIE_MAX_LAYERS = 16`、`LIGHT_COOKIE_PACK_GROUP_SIZE = 16`
- `OUTLINE_COLOR_SLOT = 6`（Image）、`OUTLINE_INFO_SLOT = 7`（Image）、`OUTLINE_JFA_STEP_GROUP_SIZE = 16`
- `VBAO_BUF_SLOT = 7`（UBO）、`DDGI_BUF_SLOT = 8`（UBO）、`RT_THICKNESS_BUF_SLOT = 9`（UBO）
- `VBAO_RESOLVED_TEX_SLOT = 22`、`DDGI_IRRADIANCE_TEX_SLOT = 23`、`DDGI_DISTANCE_TEX_SLOT = 24`、`DDGI_PROBE_DATA_TEX_SLOT = 25`、`FAST_GI_VISIBILITY_TEX_SLOT = 26`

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

## 十八、 二次开发实操指南 (How-to Recipes)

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

## 十九、 构建、NTFS 热重命名、回归测试与开发红线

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
