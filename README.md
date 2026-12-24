# BlenderGemini 5.3 定制版用户手册

> **适用版本**：Blender 5.3.0（BlenderGemini 定制分支）  
> **适用人群**：三维美术、角色技术美术（TA）、二次元/风格化创作者、动画与合成师  
> **文档范围**：完整覆盖当前工作区所有已实装且生效的定制模块（合成器、EEVEE 着色器/NPR 实验性系统、景深/畸变/描边/传送门/灯光、Cycles DLSS 与探针烘焙、Custom LUT 色彩管理及工作流工具）

---

## 目录索引

0. [开发进度总览（实验性 / 开发中待测试 / 待实现）](#零-开发进度总览实验性--开发中待测试--待实现)
1. [快速上手与典型工作流推荐](#一-快速上手与典型工作流推荐)
2. [模块 1：`gemini_node` 14 节点 GPU 合成器后期套件](#二-模块-1gemini_node-14-节点-gpu-合成器后期套件)
3. [模块 2：EEVEE NPR 与可编程 GLSL 着色系统 `[待实现]`](#三-模块-2eevee-npr-与可编程-glsl-着色系统-待实现)
4. [模块 3：EEVEE & Cycles 高级物理光学景深、风格化散景与 Cycles「不参考景深」](#四-模块-3eevee--cycles-高级物理光学景深风格化散景与-cycles不参考景深)
5. [模块 4：EEVEE 物理相机 Brown-Conrady 5 参数实时镜头畸变](#五-模块-4eevee-物理相机-brown-conrady-5-参数实时镜头畸变)
6. [模块 5：EEVEE 实时描边管线（JFA + Freestyle）与描边控制节点 `[待实现]`](#六-模块-5eevee-实时描边管线jfa--freestyle与描边控制节点-待实现)
7. [模块 6：EEVEE 实时传送门 / 画中画渲染 (`Ray Portal`)](#七-模块-6eevee-实时传送门--画中画渲染-ray-portal)
8. [模块 7：风格化灯光投影与自定义距离衰减 (`Light Projection` & `Custom Falloff`)](#八-模块-7风格化灯光投影与自定义距离衰减-light-projection--custom-falloff)
9. [模块 8：EEVEE 原理化 / 光泽 BSDF 各向异性高光](#九-模块-8eevee-原理化--光泽-bsdf-各向异性高光)
10. [模块 9：Cycles NVIDIA DLSS 渲染降噪 `[实验性]` 与 `Light Probe RT` 探针烘焙 `[开发中待测试]`](#十-模块-9cycles-nvidia-dlss-渲染降噪-实验性-与-light-probe-rt-探针烘焙-开发中待测试)
11. [模块 10：全局自定义 3D LUT 色彩管理与合成器 `Gemini LUTs` 节点](#十一-模块-10全局自定义-3d-lut-色彩管理与合成器-gemini-luts-节点)
12. [模块 11：命令行后台渲染动画与系统兼容性总控](#十二-模块-11命令行后台渲染动画与系统兼容性总控)
13. [模块 12：EEVEE 实时硬件光追全局光照 (`DDGI`) `[开发中待测试]` 与可见性位掩码遮挡 (`VBAO`)](#十三-模块-12eevee-实时硬件光追全局光照-ddgi-开发中待测试-与可见性位掩码遮挡-vbao)
14. [模块 13：EEVEE 硬件光追次表面厚度估计 (`RT厚度估计` / `RTSSS`) `[开发中待测试]`](#十四-模块-13eevee-硬件光追次表面厚度估计-rt厚度估计--rtsss-开发中待测试)
15. [常见问题与兼容性排障](#十五-常见问题与兼容性排障)

---

## 零、 开发进度总览（实验性 / 开发中待测试 / 待实现）

为方便评估各模块成熟度，当前定制分支中尚未完全定型的功能按以下三个状态分级（已在 Blender UI 面板、下拉菜单与节点标题中同步标注）：

### 1. 实验性 (`[实验性]`)
| 功能模块 | 当前状态与注意事项 |
| :--- | :--- |
| **Cycles NVIDIA DLSS 渲染降噪** | 体积雾不受支持；`DLSS_RR` 未完全接入，档位选择不可用（默认为无）；景深支持较差，但已提供相机 **`不参考景深`** 选项交由 EEVEE 接管后处理景深管线。 |
| **Gemini 达芬奇调色** | 等待进一步实现。 |
| **Gemini 镜头污渍** | 等待进一步实现。 |

### 2. 开发中待测试 (`[开发中待测试]`)
| 功能模块 | 当前状态与注意事项 |
| :--- | :--- |
| **Light Probe RT 探针烘焙** | 只针对静态场景，烘焙速度较慢。 |
| **DDGI** | 只参考漫反射和光泽实现间接光，金属等其他表面待开发。 |
| **RTSSS (`RT厚度估计`)** | 注意跟原版 EEVEE 的比例尺不一样，需要缩小比例尺；多光源可能存在隐藏问题。 |

### 3. 待实现 (`[待实现]`)
| 功能模块 | 当前状态与注意事项 |
| :--- | :--- |
| **Gemini DLSS 5 滤镜** | 需要自备 `nvngx_dlssnr.dll` 实现。 |
| **NPR 相关内容** | 等待开发（包含 `GLSL_NPR`、全局 NPR 日光/阴影顶级参数、`GLSL Function`、`NPR 描边 (Outline)` 及 `描边控制 (Outline Control)`）。 |

---

## 一、 快速上手与典型工作流推荐

### 1. NPR渲染（待实现 / 开发中功能）
- **材质着色（实验性功能）**：在材质中使用 **`ShaderNodeGLSLNPR`（`GLSL_NPR`）**，按部位选择内置预设（通用赛璐璐用 `UNIVERSAL_CEL`、身体/金属布料用 `METAL_ENDFIELD`、面部用 `SKIN_FACE_SDF`、头发用 `HAIR_WET_CLOTH`、瞳孔用 `EYE_PARALLAX`）。
- **统一角色打光**：在任意一个 `GLSL_NPR` 节点面板或 `渲染属性 -> NPR 全局日光与阴影 (顶级参数)` 勾选 **启用全局日光/阴影顶级参数**，即可一键联动全角色所有材质的受光色与阴影阈值/颜色。
- **轮廓描边**：在渲染属性中开启 **EEVEE 实时描边 (`Outline`)**，可在不同材质中接入 **`ShaderNodeOutlineControl`**，用不同的 `Outline ID` 区分身体边缘、服饰内线与发丝线宽。
- **后期氛围**：在 GPU 合成器串联 `Gemini 柔化`（`Black Pro-Mist 1/4`）+ `Gemini 镜头辉光`（`变形宽银幕青蓝拉丝`）。

### 2. 电影写实 / 复古胶片摄影组合
- **机内光学（EEVEE 与 Cycles「不参考景深」双端实时视口可见）**：
  - 相机 `镜头` 面板启用 **`Brown-Conrady 镜头畸变`**，选用 `Cooke S4/i 18mm` 或 `ARRI Master Anamorphic 40mm` 预设（EEVEE）。
  - 相机 `景深 -> 光圈` 面板启用风格化散景（如 `Helios_44_2_Swirl` 漩涡散景、**非对称猫眼口径蚀 + 遮光罩平切口**、**双向奶油↔泡泡球差**、**折返甜甜圈**、**忍者镖弧形光圈**、**像散/慧差**与**变形宽银幕前景轴向反转**）。在 **Cycles** 下勾选 **`不参考景深`** 即可零物理景深采样耗时、实时拖动滑块预览上述全套散景效果，且不触发 Cycles 重新采样。
- **合成器后期（`< 10 ms/帧` 实时交互）**：
  - 串联 `Gemini 光学鬼影` + `Gemini 镜头辉光` + `Gemini 胶片光晕`（如 `CineStill 800T (强红晕霓虹)`）+ **`Gemini 胶片颗粒`**（内置 10 款 Kodak / Fuji / Ilford / ARRI / Super 8mm 银盐颗粒与双重微撕裂预设）+ `Gemini 相机暗角` + **`Gemini LUTs`**（内置 16 套胶片 `.cube`）。

### 3. 长序列动画防爆显存与离线探针烘焙组合
- 如启用了光追体积间接光，可用场景/探针属性下的 **`Light Probe RT`** 以 Cycles 路径追踪精确烘焙体积探针（消除漏光）。
- 动画最终出图使用顶部菜单 **`Render -> Command Line Render Animation`**，自动保存工程并关闭前台 UI 在独立命令行窗口后台渲染。

---

## 二、 模块 1：`gemini_node` 14 节点 GPU 合成器后期套件

### 1. 用处与界面入口
- **入口**：在合成器节点编辑器按 `Shift + A` -> **`gemini_node`** 分类（`Gemini 胶片颗粒` 同时亦可在 `Shift + A -> Creative` 中找到；需启用合成器，推荐在渲染设置中将合成器设备设为 **`GPU`**）。
- **全部 14 个节点及预设特点**：
  1. **Gemini 锐化**：多尺度微细节与边缘自适应锐化，带振铃伪影抑制。
  2. **Gemini 柔化**：双尺度高频/广域模糊 + 边缘保留，提供 Tiffen Black Pro-Mist 黑柔、丝滑柔肤 (`Surface Soften`)、Orton 等预设。
  3. **Gemini DLSS 5 滤镜 `[待实现]`**：需要自备 `nvngx_dlssnr.dll` 实现（当前节点内置多尺度神经微细节与重光占位管线）。
  4. **Gemini 镜头辉光**：软拐点高光提取 + 扩散晕染 + 胶片红晕 + 多叶片星芒 + **辉光色散 (`Dispersion`)** + **高光驱动污渍** + **3 套变形宽银幕拉丝预设**（青蓝 `2.39:1` / 琥珀金 / 科幻极长拉丝）。
  5. **Gemini 光谱色散**：基于柯西光学方程与 CIE 1931 光谱权重的 12 波段连续棱镜色散。
  6. **Gemini 相机色差**：内置 **红蓝、红绿、黄蓝、紫绿**、大光圈紫边与变形宽银幕横向色差预设，开放 R/G/B 独立偏移插槽。
  7. **Gemini 达芬奇调色 `[实验性]`**：Lift/Gamma/Gain、色温/色调、胶片反差曲线与色轮调色（等待进一步实现）。
  8. **Gemini 镜头污渍 `[实验性]`**：微尘散景、指纹油污、雨滴水渍、复古划痕预设及外部污渍贴图输入（等待进一步实现）。
  9. **Gemini 相机暗角**：物理 $\cos^4(\theta)$ 渐晕 + 真实镜头边缘“猫眼”机械口径蚀遮挡模拟。
  10. **Gemini 镜头畸变**：Brown-Conrady 5 参数（`K1/K2/K3/P1/P2`）+ 变形挤压比 + 自动适配黑边裁切。
  11. **Gemini 胶片光晕**：模拟胶片乳剂背散射朱红光晕 (`Halation`)、趾/肩部密度曲线与亮度自适应银盐颗粒，内置 `Kodak Vision3 500T`、`CineStill 800T`、`Kodak 2383`、`Fuji Eterna 250D`、`16mm 复古` 预设。
  12. **Gemini 光学鬼影**：多片镜片光轴对称折射鬼影 + 外圈衍射光环 + 水平拉丝，内置蔡司 `T*` 蓝紫镀膜、库克暖金镀膜、变形青蓝、复古无镀膜彩虹与强日光炫光预设。
  13. **Gemini 胶片颗粒**（`CompositorNodeFilmGrain`）：对齐 `ComfyUI-Hajimi-FilmGrade` 的物理银盐颗粒与**双重微撕裂**专用节点，提供 `Image` 主输出与 `Grain` 中性灰 `0.5` 独立颗粒层输出：
      - **物理银盐颗粒**：`Strength`（颗粒强度）、`Size`（基于 1080p 短边自适应缩放的颗粒粒径）、`Clumpiness`（细颗粒与银盐团块混合比）、`Chroma`（三层乳剂彩色颗粒比，`0` 为纯单色黑白银盐）及三段明度权重（`Shadows` / `Midtones` / `Highlights`），完整保留场景线性 HDR `> 1.0` 高光能量。
      - **双重物理微撕裂**：第一重 **`Edge Tear`（边缘银盐咬蚀）**（沿画面感知亮度边缘产生与粒径联动的微观咬蚀位移，打破生硬 CG 像素锐边）+ 第二重 **`Scan Tear`（定向走片撕裂）** 与 **`Tear Angle`（撕裂方向角）**（沿指定角度施加各向异性拉长的全图走片微错位）+ **`RGB Split`（乳剂 RGB 色散）**（沿撕裂方向对三原色乳剂施加定向微错位）。
      - **时间演化与 10 套真实相机/胶片预设（双向联动）**：支持 `Animate` 逐帧自动演化与 `Seed` 种子，内置 `Kodak Vision3 500T (5219 · 35mm)`、`Kodak Vision3 250D (5207 · 35mm)`、`Kodak Vision3 50D (5203 · 极细)`、`Kodak Portra 400 (120 中画幅)`、`CineStill 800T (夜景高感)`、`Fujifilm Eterna 500T (日系电影)`、`Kodak Tri-X 400 (经典黑白银盐)`、`Ilford HP5 Plus 400 (柔润黑白)`、`ARRI Alexa 35 (K445 电影肌理)` 与 `Super 8mm Kodak 7219 (复古 8mm)`。
  14. **Gemini LUTs**（`CompositorNodeCustomLUT`）：热加载 `.cube` / `.3dl` / `.csp` / `.spi3d` 与 PNG HaldCLUT/Strip 3D 调色表，内置 16 套胶片 LUT 预设与 `Fac` 强度混合，详见模块 10。
- **通用交互特性**：
  - **预设双向联动**：切换预设下拉菜单立即填充所有受控参数；手动调整任意参数脱离当前预设时，预设栏自动切回 `自定义`。
  - **暴露 GLSL 代码**：点击前 12 个超级着色器节点上的 **`暴露 GLSL 代码`** 按钮，可将当前节点对应的 GPU 着色器源码精确切片生成至脚本工作区（`Gemini_*.glsl`）。

### 2. 优势
- 全中文界面与插槽提示，内置真实摄影机与胶片光学档案，开箱即用。
- 纯 GPU Compute Shader 执行（12 节点合一超级着色器 `compositor_gemini.glsl` + 独立双后端着色器 `compositor_film_grain.glsl`），单节点净增耗时全部控制在实时级别；`Gemini 胶片颗粒` 同时内置与 GPU 数值高度一致的多线程 CPU 实现（实测平均绝对误差 `0.0018`）。

### 3. 限制
- **GLSL 暴露只读**：合成器节点暴露出的 `Gemini_*.glsl` 仅用于查看算法与参数映射，不支持在脚本编辑器修改后直接热编译（仅材质节点 `GLSL_NPR` / `GLSL Function` 支持实时热编译）；`Gemini 胶片颗粒` 为独立着色器节点，暂不提供 `暴露 GLSL 代码` 按钮。
- **`Gemini 镜头辉光` 外部卷积核**：默认程序化星芒与拉丝已改为 1/4 分辨率 GPU 方向性着色器，但若外部接入自定义 `Star Kernel` 贴图，仍会执行 FFT 卷积（已降为 1/4 分辨率执行以控制耗时）。
- **1/4 分辨率采样特性**：极细的 1 像素孤立闪烁高光在 `Glow` 降采样下会有轻微平滑衰减。
- 与相机自带的 **Brown-Conrady 畸变** 或 **Optical Bokeh 污渍/色散** 同时开启时，需注意避免光学效果重复叠加；若已使用 `Gemini 胶片颗粒`，建议将 `Gemini 胶片光晕` 中的内置简易颗粒调低或关闭，避免双重叠加颗粒。

### 4. 性能（1920×1080 HDR 浮点图像 GPU 合成器实测，5 次平均）
> 基线参考：无优化前测试基线 `12.55 ms`；最近一次优化后同批次测试基线 `19.27 ms`（均按“当前节点总耗时 − 当次基线”计算净增 `Delta`）。

| 节点 | 1080p 净增耗时 (`Delta`) | 说明 |
| :--- | :---: | :--- |
| `Gemini 锐化` / `达芬奇调色` / `光谱色散` | `0.0 – 3.3 ms` | 单 Pass 像素/邻域级运算 |
| `Gemini 相机暗角` / `镜头污渍` / `相机色差` | `1.0 – 6.5 ms` | 双三次重采样或轻量程序噪声 |
| `Gemini 镜头畸变` | `6.17 ms` | Brown-Conrady 逆映射 + 双三次采样 |
| `Gemini 光学鬼影` / `胶片光晕` | `7.09 ms` / `7.18 ms` | 双线性 6 层鬼影 / 红晕模糊 + 颗粒 |
| `Gemini 柔化` / `DLSS 5 滤镜` | `7.91 ms` / `8.14 ms` | 双尺度模糊 / 结构张量引导滤波 |
| `Gemini 镜头辉光`（变形青蓝拉丝预设） | **`+1.21 ms`** | **已由优化前 `+156.31 ms` 大幅降至 `1.21 ms`**（总耗时 `20.48 ms`） |
| `Gemini 胶片颗粒`（银盐颗粒 + 双重微撕裂） | **`< 2 ms`** | 单 Pass GPU Compute Shader，附带完整多线程 CPU 回退路径 |

### 5. 兼容性
- 兼容 GPU 与 CPU 合成器节点执行框架；核心加速依托 Blender GPU Compute Shader 后端，需显卡驱动支持 Compute Shader。
- 内部保留英文 ASCII 插槽标识符，中文 UI 显示不破坏既有 Python 自动化脚本。

### 6. 扩展性
- 可直接在节点面板开启多个分输出端口（如 `纯红晕遮罩`、`纯眩光层`、`Stars`、`Distorted UV`）二次合成。
- `Glow` 与 `LensDirt` 均预留外部贴图入口（`Star Kernel`、`Dirt Texture`），可接入实拍贴图库。

---

## 三、 模块 2：EEVEE NPR 与可编程 GLSL 着色系统 `[待实现]`

> **状态标记**：本模块及 NPR 相关内容当前标记为 **`[待实现]`（等待开发）**，后续版本的节点接口、预设与着色行为将持续重构完善。

包含 **`ShaderNodeGLSLNPR`**、**全局 NPR 日光/阴影顶级参数** 以及 **`ShaderNodeGLSLFunction`** 三部分，位置在着色器编辑器 `Add -> Shader` 菜单。

### 1. 用处与界面入口
- **`GLSL_NPR` (`ShaderNodeGLSLNPR`)**：面向二次元与风格化 PBR-Toon 的一体化实时着色节点。
  - **5 套内置预设**：`UNIVERSAL_CEL`（通用赛璐璐）、`SKIN_FACE_SDF`（面部 SDF + 球面法线 + 交界透红）、`METAL_ENDFIELD`（风格化 PBR-Toon 金属/布料）、`EYE_PARALLAX`（虹膜视差与焦散）、`HAIR_WET_CLOTH`（双色各向异性发丝高光 / 湿衣模式）。
  - **文本预设管理**：节点内置 `保存` / `使用` 按钮，可将节点预设名、开关与所有参数保存为工程内的 `Text` 文本块共享复用。
  - **脚本工作区暴露与热重载**：点击节点上的 **`暴露代码`**，将完整着色器生成到 Scripting 工作区 `GLSL_NPR_Shader.glsl`；修改 GLSL 后点击 **刷新图标** 即可不重启 Blender 实时重编译生效。
- **全局 NPR 日光/阴影顶级参数**：
  - **入口**：渲染属性 `NPR 全局日光与阴影 (顶级参数)`，以及每个 `GLSL_NPR` 节点面板顶部。
  - **参数**：`启用全局日光/阴影顶级参数`、`全局日光颜色`、`全局阴影颜色`、`全局阴影强度`、`全局阴影阈值`、`全局阴影羽化`。启用后，顶级参数与全工程所有材质中的所有 `GLSL_NPR` 节点保持**双向实时同步**，且新建节点自动继承当前全局值。
- **`GLSL Function` (`ShaderNodeGLSLFunction`)**：
  - 用于在文本块或外部 `.glsl` 文件中编写自定义 GLSL 函数，节点自动解析函数参数签名（含 `_ref` / `out` 输出）与 `#define` 宏并在节点上动态生成对应插槽，支持 `新建文本`、`刷新节点`、`重置参数` 与随 `.blend` 打包（`packed_source`）。

### 2. 优势
- **大幅简化超复杂节点树**：集成 `SigmoidSharp` 阴影滚降、暗部去饱和（`DeSaturation`）、`Smith-Joint GGX` 各向异性高光、`Front transparent red` 次表面透红与三因子边缘光衰减，用 **1 个节点** 替代原本动辄三百多节点的节点组。
- **实时多角色统一调光**：几十个角色材质无需逐一打开修改，顶级参数一处微调全场景同步生效。
- **最高二创自由度**：从开箱预设、文本预设共享到直接改 GLSL 源码热编译，无缝覆盖美术与技术美术工作流。

### 3. 限制
- **引擎限制**：`GLSL_NPR` 与 `GLSL Function` 仅在 **EEVEE / Blender GPU 材质管线** 中执行，**Cycles 渲染器不执行** 自定义 GLSL 节点。
- **重编译成本**：点击热刷新（`refresh_glsl` / `glsl_function_refresh`）会释放并重建对应材质的 `GPUMaterial`，复杂工程会有短暂编译卡顿；若 GLSL 源码有语法错误会回退至错误材质（粉红/控制台报错）。
- `GLSL Function` 需遵循 Blender BSL/GLSL 语法规范与函数签名解析规则，不支持任意预处理复杂嵌套。

### 4. 性能
- **风格化角色实测对比**（多角色工程 36 个角色材质，合计 **11,448 个原节点组内节点** 替换为 **36 个单 `GLSL_NPR` 节点**）：
  - 原版 11,448 节点渲染耗时：**`19.84 秒`**（128 采样）
  - `GLSL_NPR` 替换版渲染耗时：**`4.26 秒`**（**提速约 4.6 倍**），显存与着色器指令膨胀显著下降。
- **全局同步实测**：在包含 37 个 `GLSL_NPR` 节点的场景中完成顶级参数双向同步与新建继承测试，全量即时响应。

### 5. 兼容性
- 仅面向 EEVEE；启用自定义 GLSL 源码时会将其保存在当前工程 `Text` 数据块中，跨机器打开只要使用本定制版 Blender 即可直接编译；原版 Blender 因缺少节点定义无法识别 `ShaderNodeGLSLNPR` / `ShaderNodeGLSLFunction`（会显示为未知节点）。

### 6. 扩展性
- 在脚本工作区可直接编辑 `GLSL_NPR_Shader.glsl` 增加自定义着色模型或通过 `GLSL Function` 编写工具节点封装阴影/法线/边缘光库，配合 `packed_source` 随工程或资产库分发。

---

## 四、 模块 3：EEVEE & Cycles 高级物理光学景深、风格化散景与 Cycles「不参考景深」

### 1. 用处与界面入口
- **EEVEE 入口**：选中相机进入 `数据属性 (Camera) -> Depth of Field -> Aperture`。面板内提供 **`散景预设 (bokeh_preset)`** 下拉菜单：
  - 默认选择 **`自定义`** 时完整暴露全部风格化光学散景参数；
  - 切换为预设档案（**`泡泡焦 (Trioplan 100mm)`**、**`旋焦 (Helios 44-2)`**、**`变形宽银幕镜头 (Anamorphic 2x)`**、**`折返甜甜圈镜头 (Reflex Mirror)`**、**`大光圈猫眼口径蚀 (Cat's Eye)`**、**`奶油人像柔焦 (Leica / Cooke)`**、**`老蔡司忍者镖 (Contax Ninja Star)`**）后，系统自动填入对应光学参数并**仅暴露该镜头最核心的关键调节项**（EEVEE 与 Cycles「不参考景深」双端界面完全一致）。
- **Cycles「不参考景深」入口**：切换渲染引擎为 `Cycles`，在相机 `数据属性 (Camera) -> Depth of Field` 中勾选 **`不参考景深 (Ignore Depth of Field)`**（`scene.cycles.use_ignore_dof`）。
  - 勾选后，Cycles 底层自动切换为纯针孔相机（`aperturesize = 0`）跳过耗时的物理薄透镜景深采样，直接借用原生 **EEVEE 11-Pass Z 深度后处理景深管线**实时渲染景深（**不走合成器**），并在 Cycles 相机景深面板自动展开 EEVEE 散景核心控制（`Max Size` / `Threshold` / `Overblur` 等）与全套风格化光学散景参数。
- **完整风格化光学散景参数（EEVEE 与 Cycles「不参考景深」双端共用）**：
  - **口径蚀进阶（Optical Vignetting 2.0）**：
    - `猫眼散景 (bokeh_cats_eye)`：采用保持完整切向主轴直径的宽高比自适应 Vesica Piscis 双圆裁切，中心保持正圆，四周与四角沿真实物理径向严格切向收窄成尖锐猫眼（Gather 与 Scatter 双通道一致，无重心偏移与尺寸萎缩）。
    - `口径蚀非对称 (bokeh_cats_eye_asymmetry, -1.0 ~ 1.0)`：模拟前后镜筒半径差异导致的内外弧非对称曲率。
    - `遮光罩平切口 (bokeh_hood_cut, 0.0 ~ 1.0)`：模拟电影遮光罩或反光镜箱遮挡产生的水平平直切边（焦前与焦后按光学倒像自动翻转上下切口）。
    - `反转前景口径蚀 (bokeh_cats_eye_invert_fg)`：在焦前与焦后之间翻转口径蚀非对称方向与猫眼单侧亮边（`Rim Mode`：`双侧` / `单侧主光圈弧` / `单侧暗角裁剪弧`）。
  - **双向球面像差（奶油 ↔ 泡泡）**：
    - `球面像差 (bokeh_bubble, -1.0 ~ 1.0)`：负值为中心柔和羽化的徕卡/Cooke 风格**奶油焦外**（欠校正球差），正值为边缘提亮的**肥皂泡二线性散景**（过校正球差），正负两端均严格能量守恒。
    - `反转前景球面像差 (bokeh_bubble_invert_fg)`：在前景与背景之间自动翻转奶油/泡泡极性（如焦后奶油柔焦 + 焦前硬边泡泡）。
  - **弧形光圈叶片 / 忍者镖散景**：
    - `叶片曲率 (bokeh_blade_curvature, -1.0 ~ 1.0)`（需 `Blades >= 3`）：正值为圆润的现代弧形多边形光圈，负值为老蔡司 Contax 风格的凹边**忍者镖 / 手里剑**散景。
  - **折返镜头甜甜圈散景（Catadioptric Donut）**：
    - `折返甜甜圈半径 (bokeh_donut_radius, 0.0 ~ 0.85)`（副镜中央空心遮挡，开启能量守恒时自动补偿环面积曝光）、`甜甜圈离轴偏心 (bokeh_donut_eccentricity)`（边缘呈月牙甜甜圈）、`副镜十字支架 (bokeh_donut_spider)`（4 条十字支架暗条阴影）。
  - **旋焦、像散、慧差与像场弯曲**：
    - `旋涡散景 (bokeh_swirl)`（八羽怪风格径向压缩）、`像散 (bokeh_astigmatism, -1.0 ~ 1.0)`（离轴子午/弧矢焦面分离，焦前与焦后自动呈 90° 垂直的径向/切向椭圆）、`慧差 (bokeh_coma, -1.0 ~ 1.0)`（离轴亮核 + 发散海鸥翼/彗星尾翼，焦前自动反向）、`像场弯曲 (bokeh_field_curvature)`、`外轮廓亮边 (bokeh_outline_strength)`。
  - **变形宽银幕前景轴向反转**：
    - `变形前景轴向反转 (bokeh_anamorphic_flip_fg)`（`aperture_ratio != 1.0` 时生效）：自动将前景散景的横竖椭圆轴向与背景对调（例如背景竖椭圆、前景自动翻转为横椭圆）。
  - **镜片污渍、色散、辉光与自定义光斑**：
    - `Dirt Strength / Shape / Seed / Rotation / Diffraction`（灰尘、擦痕、水渍、洋葱圈、镜面划痕与衍射）、`Dispersion Mode / Strength / Invert Foreground`（轴向与横向色散）、`Bloom / Bloom Radius`、`Gamma`、`Preserve Energy`（能量守恒）以及自定义 RGB `Bokeh Image` 贴图。
  - **内置 3 套预设**：`Helios_44_2_Swirl`（螺旋焦外）、`Trioplan_100mm_Bubble`（肥皂泡焦外）、`Vintage_Anamorphic_Cats_Eye`（复古变形猫眼）。

### 2. 优势
- **EEVEE 与 Cycles 双端一致**：无论是 EEVEE 还是开启「不参考景深」的 Cycles，均在 3D 视口与最终渲染中直接呈现完全一致的复古/电影镜头光学散景性格。
- **Cycles 景深实时无重采样**：Cycles 开启「不参考景深」后，彻底免除物理薄透镜大光圈带来的极慢噪点收敛问题；在视口中实时拖动焦距、光圈 F 值、猫眼、甜甜圈、球差等全部参数均**零延迟即时反馈且不触发 Cycles 重新采样**，缩放相机视口与播放动画时散景尺度恒定无抖动。

### 3. 限制
- **Cycles「不参考景深」的物理边界**：因采用单层 Z 深度后处理卷积，反射镜面内部或半透明玻璃/折射物体后方的景深虚化无法像物理光追那样精确区分多层深度；若镜头高度依赖透明折射内景深，取消勾选 `不参考景深` 即可一键切回 Cycles 原生路径追踪景深。
- 同时拉高大半径散景 + 污渍衍射 + 多通道色散 + 泛光会增加 GPU Gather/Scatter 着色器负载。

### 4. 性能
- Cycles 开启「不参考景深」后，Cycles 渲染收敛速度等同于无景深针孔相机（复杂大光圈场景通常可减少数倍采样数），后处理仅增加单通道深度上传与原生 EEVEE 11-Pass GPU 耗时（毫秒级）。
- EEVEE 下开启基础猫眼/双向球差/弧形叶片/甜甜圈/像散/慧差开销极低；仅在大弥散圆半径同时叠加多通道色散与复杂污渍衍射时耗时随屏幕覆盖率上升。

### 5. 兼容性
- 全部扩展参数持久化保存于 `.blend` 的 `CameraDOFSettings` 结构中；旧工程打开默认均为中性值 `0`（完全向后兼容）。
- 若对比原版或排查 DoF 问题，可在系统首选项 **`BlenderGemini5.3 兼容性`** 取消勾选 `Optical Bokeh FX`。

### 6. 扩展性
- 支持直接往 `scripts/presets/camera/dof/` 目录保存自定义 Python 预设，也可通过替换 `Bokeh Image` 贴图实现无限多种异形散景形状。

---

## 五、 模块 4：EEVEE 物理相机 Brown-Conrady 5 参数实时镜头畸变

### 1. 用处与界面入口
- **入口**：选中透视相机（Perspective）且引擎为 `BLENDER_EEVEE` 时，打开 `数据属性 (Camera) -> Lens -> Brown-Conrady 镜头畸变`。
- **功能参数**：总开关、`预设`（内置多种真实广角/运动相机/变形/移轴预设，含 **预设与参数双向联动**）、`总强度`、径向畸变 **`K1 / K2 / K3`**、切向离心 **`P1 / P2`**、`变形挤压比 (Squeeze)`、`自动适配画面边界 (Auto-Fit)`。

### 2. 优势
- **所见即所得（WYSIWYG）**：在 EEVEE 视口布局和构图阶段直接预览真实镜头畸变边界，无需渲染完再去合成器看透视裁剪。
- **行业标准模型**：5 参数 Brown-Conrady 模型可直接对接实拍相机标定数据（OpenCV/实拍反求镜头畸变参数），方便 CG 与实拍合成对位。

### 3. 限制
- **仅透视相机 + EEVEE 有效**：正交相机或 Cycles 不会应用该畸变。
- 极大负畸变（超广角桶形）且关闭 `自动适配画面边界` 时，视口边缘可能出现拉伸或黑边（建议留出一定 Overscan 或开启 Auto-Fit）。
- 避免同时在**相机畸变**和合成器 **`Gemini 镜头畸变`** 中同时开启非零畸变，以免产生双重畸变。

### 4. 性能
- 集成在 EEVEE 相机数据与 `eevee_film` 重采样阶段，在实时视口中额外开销极小，不影响互动构图流畅度。

### 5. 兼容性
- 畸变参数存储在 `DNA_camera_types.h` 的 `Camera` 结构中；关闭总开关时与标准透视相机画面完全一致。

### 6. 扩展性
- 可继续扩充 `rna_camera.cc` 中的 `rna_camera_brown_conrady_preset_vals()` 镜头标定预设库，并与合成器 `Gemini 镜头畸变` 参数体系一一对应。

---

## 六、 模块 5：EEVEE 实时描边管线（JFA + Freestyle）与描边控制节点 `[待实现]`

> **状态标记**：属于 NPR 相关内容，当前标记为 **`[待实现]`（等待开发）**，默认处于关闭状态。

### 1. 用处与界面入口
- **全局开关**：`渲染属性 (EEVEE) -> 实时描边 (Outline)`（新建工程与打开旧工程均**默认关闭**，按需勾选开启）。
- **材质精细控制**：在材质节点树中添加 **`ShaderNodeOutlineControl`**，独立指定当前材质的：
  - **基础线型**：`Line Color`、`Line Alpha`、`Line Width`。
  - **深度/轮廓边缘 (`Depth`)**：`Depth Threshold`、`Threshold Range`、`Edge Width`。
  - **法线/折痕边缘 (`Normal`)**：`Normal Threshold`、`Threshold Range`、`Edge Width`。
  - **ID 边界 (`Outline ID`)**：`Outline ID` 整数编号（不同 ID 相邻表面交界必出线，同一物体不同材质可精准控制是否勾线）、`ID Edge` 开关、`ID Edge Width`。
  - **网格标记边缘 (`Freestyle Edge`)**：响应建模阶段手动 `Mark Freestyle Edge` 的线段。

### 2. 优势
- **无需实体化翻面壳体 (`Solidify`)**：不增加模型顶点数量，不破坏骨骼蒙皮权重和布料解算网格，也不会像普通 Solidify 在尖锐边角出现“破面/漏线”。
- **统一混合线条控制**：同时融合“深度轮廓 + 法线折痕 + 材质 ID 分界 + 艺术指定 Freestyle 边”，且每类边缘拥有独立线宽权重和渐变过渡范围。

### 3. 限制
- **屏幕空间分辨率依赖**：基于屏幕缓冲与跳洪算法（JFA）生成线条，在极远距离或极薄重叠片面处仍受深度与像素网格精度限制；与传统 Solidify 外壳相比，超宽描边在极端特写时边缘抗锯齿表现略有不同。
- 仅在 **EEVEE** 下工作（Cycles 会忽略 `ShaderNodeOutlineControl`）。

### 4. 性能
- 基于 GPU 跳洪距离场（JFA）多 Pass 计算（`Detect -> FreestyleEdge -> FactorBlur -> JFA.Init -> JFA.Step -> Resolve`），不依赖 CPU 遍历网格或几何倍增，对百万面角色场景尤其友好；关闭开关或场景无任何描边需求时自动跳过。

### 5. 兼容性
- 与 `GLSL_NPR`、原理化 BSDF、传统材质完全正交兼容，可在任意 EEVEE 材质中混合使用；老文件默认关闭全局描边开关。

### 6. 扩展性
- 材质内 `ShaderNodeOutlineControl` 的全部核心输入均为可连接插槽（`NodeSocket`），可用贴图（如手绘粗糙度贴图或顶点色）动态控制线宽、透明度与颜色，实现手绘铅笔线/断线效果。

---

## 七、 模块 6：EEVEE 实时传送门 / 画中画渲染 (`Ray Portal`)

### 1. 用处与界面入口
- **物体设置**：在模型 `物体属性 -> Ray Portal` 指定 **`目标相机/物体 (Portal Target)`** 与 **`FOV 缩放 (FOV Scale)`**。
- **材质设置**：为门面/监视器/镜面物体赋予材质，并使用 **`Ray Portal BSDF`**（`ShaderNodeBsdfRayPortal`）。
- **多层嵌套设置**：在 `渲染属性 (EEVEE) -> 画中画 (Ray Portal)` 面板调节 **`画中画嵌套次数 (portal_max_bounces)`**（范围 `1 ~ 8`，默认 `1`）；设为 `> 1` 时支持屏幕内套屏幕、双传送门对望镜廊等实时多层嵌套递归效果。

### 2. 优势
- 无需渲染纹理烘焙、无需合成器二次抠像，直接在 EEVEE 单帧渲染管线内实现**奇幻空间传送门、实时监控屏幕（画中画）、潜望镜或空间折叠走廊**，光影与实时动态均与主场景同步。

### 3. 限制
- 最多同时支持 **`PORTAL_MAX = 8`** 个传送门视图，递归嵌套次数上限为 **`8` 层**（采用双缓冲乒乓抓取，零读写竞态、安全防死锁）。
- 该画中画多视角渲染仅针对 EEVEE（Cycles 使用自身的 Ray Portal 路径追踪逻辑）。

### 4. 性能
- 每激活一个可见传送门视图，EEVEE 会额外渲染一套子视图的 `Prepass + GBuffer + Combined` 缓冲，因此 GPU 开销近似与 `可见传送门数量 × 画中画嵌套次数` 成正比；无 Portal 时零额外开销，默认 `1` 次嵌套与单次画中画开销完全一致。

### 5. 兼容性
- 可与主场景中的后处理景深、畸变、合成器 `gemini_node` 自然衔接，老版本 Blender 打开将忽略物体上的自定义 Portal 目标属性。

### 6. 扩展性
- `Object.portal_fov_scale` 与材质 `ShaderNodeBsdfRayPortal` 的偏移/方向参数均支持动画关键帧，可用于制作传送门开启缩放与时空扭曲演出。

---

## 八、 模块 7：风格化灯光投影与自定义距离衰减 (`Light Projection` & `Custom Falloff`)

### 1. 用处与界面入口
- **自定义距离衰减与间接光倍率**（点光/聚光/面光等 `数据属性 (Light)` -> **`自定义衰减`** 面板）：
  - `use_custom_falloff`（启用非物理自定义衰减）、`falloff_strength`（衰减强度）、`falloff_reference_distance`（参考距离）。
  - 在 `Influence` 面板新增 **`间接光 (indirect_factor)`** 独立控制单盏灯光对间接光照的贡献倍率。
- **灯光投影节点 (`ShaderNodeLightProjection`)**：
  - 在灯光材质节点树中添加，内置 **13 种模式**：`IMAGE`（自定义 Gobo 贴图）、`LEAVES`（树叶斑驳）、`CLOUDS`（云影）、`CAUSTICS`（水波焦散）、`IES`（光域网风）、`DISCO`（霓虹舞厅）、`BLINDS`（百叶窗）、`WINDOW`（窗格）、`STARBURST`（星芒）、`AURORA`（极光）、`FIRE`（火光波动）、`PRISM`（棱镜散射）、`RAIN`（雨丝）。
  - 支持 `Scale`、`Blend`、`Coverage`、`Softness`、`Phase`（可直接用 `#frame` 驱动动态投影！）、`Dispersion` 色散、`Invert` 与 `World Space`。

### 2. 优势
- **EEVEE 与 Cycles 双引擎打通**：不仅 EEVEE 实时渲染可用，Cycles 也有原生节点翻译支持，切引擎预览不丢光效。
- 无需在灯前真实建模“百叶窗/树叶遮挡板”并担心阴影贴图锯齿，零几何损耗投射丝滑动画阴影纹理。

### 3. 限制
- EEVEE 灯光投影 Cookie 图集最多容纳 **`16` 层（`512×512`）**，超出图集容量的极端大量投影灯可能触发槽位上限；纹理固定 `512×512` 分辨率，贴脸超近距离投射像素画文字会有轻微软化。
- 若使用系统兼容性开关禁用 `Light Projection`，灯光恢复标准纯色照明。

### 4. 性能
- EEVEE 通过每帧快速打包至静态 `512×512×16` 图集纹理数组，在光照评估阶段仅需极轻量单次查表，性能极高；无开启投影的灯光零开销。

### 5. 兼容性
- 双引擎兼容（EEVEE + Cycles）。
- `versioning_503.cc` 确保打开旧 `.blend` 时 `Light.indirect_fac` 自动初始化为 `1.0f`，老工程亮度完全不变。
- 可在 `Edit -> Preferences -> System -> BlenderGemini5.3 兼容性` 开关 **`Light Projection`**。

### 6. 扩展性
- `Phase` 支持驱动动画（动态树影摇曳、水底焦散、极光流转、火焰闪烁），也可接入外部任意序列图或程序纹理。

---

## 九、 模块 8：EEVEE 原理化 / 光泽 BSDF 各向异性高光

### 1. 用处与界面入口
- **入口**：标准材质节点 **`Principled BSDF`** 与 **`Glossy BSDF`** 中的 **`Anisotropic`**（各向异性程度 `[-0.99, 0.99]`）、**`Anisotropic Rotation`**（各向异性旋转 `0..1`）与 **`Tangent`**（切线向量）插槽。
- **用途**：在 EEVEE 中真实呈现不锈钢拉丝、黑胶唱片纹路、丝绸面料或顺滑长发的长条状方向性高光反射。

### 2. 优势
- 补齐了原生 EEVEE 长期忽略 `Principled BSDF` 各向异性参数、导致 EEVEE 与 Cycles 高光表现不一致的短板，直接兼容海量的现成 PBR 材质资产（无需专门改节点即可在 EEVEE 看到拉丝质感）。

### 3. 限制
- 物理各向异性依赖模型具备连续且合理的切线空间（通常需要展平的 UV 映射或 `ShaderNodeTangent` 指定方向）；在没有 UV 的球体两极处，默认切线可能出现旋涡状奇异点。
- 为节省显存带宽，无各向异性且灰度高光的材质仍走精简 GBuffer 编码；启用各向异性后高光会完整写入角度/各向异性信息并关闭纯无色 GBuffer 压缩优化。

### 4. 性能
- 区域光与点光高光复用改良后的各向异性 LTC 查表（`pack_ltc_lut_aniso`），探针反射进行主导方向偏移修正；对整体 GBuffer 与着色性能影响很小，仅略微增加极小部分数学运算指令。

### 5. 兼容性
- **完全向后兼容**：老工程中 `Anisotropic = 0` 的所有材质 100% 保持原路径与原外观；与 Cycles 参数语义对齐，跨引擎渲染效果更加统一。

### 6. 扩展性
- 支持输入贴图（如金属度/发丝流向 Flowmap 或各向异性角度贴图）直接接入 `Anisotropic Rotation` 或 `Tangent`。

---

## 十、 模块 9：Cycles NVIDIA DLSS 渲染降噪 `[实验性]` 与 `Light Probe RT` 探针烘焙 `[开发中待测试]`

> **状态说明**：
> - **Cycles NVIDIA DLSS 渲染降噪 `[实验性]`**：体积雾不受支持；`DLSS_RR` 未完全接入，档位选择不可用（默认为无）；景深支持较差，但已提供相机 **`不参考景深`** 选项使用 EEVEE 接管后处理景深管线。
> - **Light Probe RT 探针烘焙 `[开发中待测试]`**：只针对静态场景，烘焙速度较慢。

### 1. 用处与界面入口
- **Cycles NVIDIA DLSS 降噪器 `[实验性]`**：
  - **入口**：切换渲染引擎为 `Cycles`，在 `Sampling -> Denoise -> Denoiser` 下拉中选择 **`DLSS [实验性]`**（NVIDIA DLSS Ray Reconstruction）。
- **`Light Probe RT [开发中待测试]`（Cycles 路径追踪烘焙 EEVEE Volume 探针）**：
  - **入口**：`场景属性 -> Light Probe RT` 或选中 Volume 光照探针后的 `数据属性 (Light Probe) -> Light Probe RT`。
  - **核心参数**：`烘焙全部 Light Probe RT` 按钮、`Samples`（探针像素路径追踪采样数）、`Pano Resolution`（全景分辨率）、`Max Bounces`（最大反弹）、`Indirect Clamp`（间接光钳位）、`Inside Threshold`（防内部穿模阈值）、`Smooth Passes`（平滑次数）、`L1 Deringing`（球谐 L1 去振铃）。

### 2. 优势
- **DLSS Ray Reconstruction**：在 NVIDIA RTX 硬件上能够利用 AI 光线重建快速收敛极低采样率（如 1–8 spp）下的光追画面与细腻反射细节。
- **Light Probe RT**：直接借用 Cycles 的真实物理路径追踪器，离线一次性精准烘焙供 EEVEE 实时使用的球谐/辐照度体积（Volume Probe），彻底根治传统 EEVEE 光栅化探针“室内漏光、多次反弹缺失、薄墙穿光”问题，还自带去振铃与平滑处理。

### 3. 限制
- **DLSS**：仅限配备 **NVIDIA RTX GPU** 且在首选项开启 `CUDA` 设备，同时编译期已链接 DLSS SDK（`_cycles.with_dlss`）时可选；否则菜单自动隐藏 `DLSS` 选项。
- **Light Probe RT**：仅支持 **Volume 类型探针**；烘焙属于离线阶段调用 Cycles 求交计算，高分辨率 + 高采样会在按下烘焙时占用数秒至数十秒，视口实时移动光源后需重新烘焙更新间接光。

### 4. 性能
- **DLSS** 可大幅减少 Cycles 渲染所需采样数；**Light Probe RT** 虽然在烘焙瞬间花费几秒调用 Cycles，但烘焙完成后在 **EEVEE 视口与渲染时零额外渲染开销**（直接复用 EEVEE 标准探针缓存）。

### 5. 兼容性
- **无硬件时不崩溃**：非 RTX / 未配置 CUDA 环境下 `DLSS` 自动优雅隐藏。
- `Light Probe RT` 烘焙结果回写至标准 Blender `LightProbeObjectCache`；可通过系统首选项 **`BlenderGemini5.3 兼容性`** 单独隐藏/禁用 `Light Probe RT` 面板。

### 6. 扩展性
- 烘焙操作对外暴露为算子 `bpy.ops.cycles.lightprobe_cache_bake(subset='ALL'|'SELECTED'|'ACTIVE', samples=...)` 与 `_cycles.bake_lightprobe_volume(...)`，支持脚本批量自动化场景多房间探针烘焙。

---

## 十一、 模块 10：全局自定义 3D LUT 色彩管理与合成器 `Gemini LUTs` 节点

### 1. 用处与界面入口
- **全局色彩管理 LUT**（不影响场景线性数值，直接作用于最终显示与所有视图）：
  - **入口**：`渲染属性 -> Color Management -> Custom LUT`。
  - **参数**：开关、`预设菜单`（快速选用内置 **16 套胶片 `.cube` LUT**）、`File Path`（支持 `.cube` / `.3dl` / `.csp` / `.spi3d` 与 PNG Hald/条带图）、`Intensity`（混合强度）、`Input Space`（`Display sRGB` 或 `Scene Linear`）、`Layout`（自动 / Hald / 横条 / 竖条）。
- **合成器节点 `Gemini LUTs` (`CompositorNodeCustomLUT`)**：
  - **入口**：合成器 `Shift + A -> gemini_node -> Gemini LUTs`（支持内置 16 套 LUT 预设菜单及单独接入 `Fac` 混合因子）。

### 2. 优势
- 解决原版 Blender 若想加载第三方 `.cube` 调色文件就必须手动修改 OpenColorIO `config.ocio` 并重启软件的繁琐痛点——实现 **热加载、带强度滑动条、直接切换 16 套柯达/富士/宝丽来胶片预设**，且同时覆盖全局视口与局部合成节点树。

### 3. 限制
- **PNG Hald/Strip 布局**：若使用非正方形或非常规尺寸的 PNG LUT 图片，`Auto` 自动识别偶有偏差，需手动将 `Layout` 切换为 `Hald` / `Horizontal Strip` / `Vertical Strip`。
- 全局 LUT 引用的是外部文件路径；工程跨电脑迁移时，除内置的 16 套胶片库（随 `release/datafiles/colormanagement/custom_luts/` 随行安装）外，用户自选的绝对路径 `.cube` 需注意打包或使用相对路径。

### 4. 性能
- `custom_lut.cc` 带 **线程安全文件时间戳+大小缓存**，同一张 LUT 解析一次即上传为 **GPU 3D 纹理**（支持硬采样三线性插值），无论全局显示变换还是 GPU 合成器节点均达到亚毫秒级开销，几乎不掉帧；CPU 合成器同样提供完整多线程三线性插值回退路径。

### 5. 兼容性
- 与 AgX、Filmic、ACES 及原生色彩管理完全兼容（可选择输入空间为显示变换后的 `Display sRGB` 或变换前 `Scene Linear`）；合成器同时支持 GPU 与 CPU 双执行端。

### 6. 扩展性
- 只需将任意标准 `.cube` 文件放入 `datafiles/colormanagement/custom_luts/` 目录，即可直接在预设菜单中选择；支持无限扩充调色库。

---

## 十二、 模块 11：命令行后台渲染动画与系统兼容性总控

### 1. 用处与界面入口
- **命令行后台渲染动画**：
  - **入口**：软件顶部主菜单栏 **`Render -> Command Line Render Animation`**（及带剪辑台的 **`Command Line Render Sequencer Animation`**）。
  - **行为流程**：自动保存当前 `.blend` 文件 -> 自动拼接 `-b <file> -S <scene> -s <start> -e <end> -j <step> -a` 后台命令 -> 在 Windows 下生成 `*_cli_render.bat` 与终端窗口（或日志文件），等当前主 UI 进程退出后再开始渲染，随后自动关闭前台 Blender UI。
- **`BlenderGemini5.3 兼容性` 系统首选项**：
  - **入口**：`Edit -> Preferences -> System -> BlenderGemini5.3 兼容性`。
  - **功能**：提供 3 个独立热关开关：`use_gemini_probe_rt`、`use_gemini_light_projection`、`use_gemini_bokeh_fx`，遇到驱动兼容或特定对比测试需求时可秒级关闭单个特性。
- **底层节点更新与定制启动界面**：
  - 修复节点输入插槽修改不触发节点 `updatefunc` 的底层行为，保障所有预设双向同步与全局调光同步；集成 BlenderGemini 专属 `splash.png` 启动闪屏。

### 2. 优势
- 命令行后台渲染可在**极重显存负载序列渲染前完全释放 Blender 前台 UI、视口纹理与撤销栈占用的显存/内存**，显著减少中途爆显存崩溃概率。
- 兼容性面板让用户在定制高性能特性与“回退原版标准行为”之间拥有一键切换保险。

### 3. 限制
- **命令行渲染需有可写磁盘路径**：若当前是全新未保存过的新工程，请先保存一次至目标磁盘（否则若工程完全无路径会在自动保存时提示或存至默认位置）；点击后前台主窗口会自动退出。
- **兼容性开关部分生效粒度**：如禁用 `Light Projection` / `Bokeh FX` / `Probe RT`，对新同步或下一帧渲染即时生效（部分面板开关需重绘/刷新）。

### 4. 性能
- 后台命令行模式无 UI 绘制及视口交互开销，长序列多帧稳定性及峰值可用显存明显优于前台直接按 `Ctrl + F12` 渲染。

### 5. 兼容性
- Windows 平台针对批处理脚本生成（UTF-8 `chcp 65001`）与父进程退出等待逻辑（PowerShell 检测 PID 释放显存后启动）做了专门适配；macOS/Linux 自动走无头 `subprocess.Popen` 后台日志路径。

### 6. 扩展性
- CLI 算子 `bpy.ops.render.cli_render_animation` 支持 `quit_blender`、`show_console`、`wait_for_completion`、`use_sequencer_scene` 参数，可用于编写自动化渲染队列脚本。

---

## 十三、 模块 12：EEVEE 实时硬件光追全局光照 (`DDGI`) `[开发中待测试]` 与可见性位掩码遮挡 (`VBAO`)

> **状态标记**：**DDGI** 当前标记为 **`[开发中待测试]`**——目前只参考漫反射和光泽实现间接光，金属等其他表面待开发。

### 1. 用处与界面入口
- **DDGI（动态漫反射全局光照）**：利用 Vulkan 硬件光追实时计算场景灯光（含离屏光源）与自发光表面的多反弹漫反射溢色，不依赖手动烘焙体积探针，灯光与物体移动时间接光实时响应。
  - **添加探针体积**：3D 视口 `Shift + A -> Light Probe -> DDGI Volume`，缩放包围盒覆盖室内或主场景区域；在探针属性面板可调 3D 分辨率（默认 `12×12×8`）、`Relocation`（自动避墙重定位）与 `Classification`（内部死探针休眠）。
  - **渲染属性总控**：`渲染属性 -> DDGI`，可调 `Indirect Intensity`（间接光强度）、`Rays per Probe`（`32 / 64 / 128 / 256`）、`Hysteresis`（时域稳定度）、`Max Ray Distance`、`Bounce Energy`（多反弹能量）、`Normal/View Bias` 与 `Debug Probes`（视口探针调试球）。
- **VBAO（可见性位掩码环境光遮挡）**：纯屏幕空间 32-bit 位掩码 AO，带物理有限厚度，能为地面、墙角、褶皱提供细腻接触阴影，同时不会在薄物体周围产生黑晕或硬边方框。
  - **入口**：`渲染属性 -> VBAO`，可调 `Intensity`、`Radius`、`Thickness`、`Slices`、`Steps`、`Resolution`（全/半分辨率）、`Denoise` 与 `DDGI Weight`（对 DDGI 间接光的遮挡权重）。

### 2. 优势与组合建议
- **纯灯光增量设计**：DDGI 射线未命中时返回 `0`（不重复采样世界背景光），与 EEVEE 原生世界照明、Fast GI 完美协同，不会出现循环增亮或发灰。
- **推荐组合**：日常室内/角色写实渲染推荐 **Vulkan 后端 + `DDGI` + `VBAO`**（可选叠加 `Fast GI`）；与 `Fast GI` 同时开启时底层会自动防止 `AO²` 双重压暗与双重间接光叠加。

### 3. 兼容性
- **DDGI** 需在 `Edit -> Preferences -> System -> Display Graphics` 切换至 **Vulkan** 后端且显卡支持硬件 Ray Query；在 OpenGL 后端或无活跃 DDGI 体积时自动零开销跳过。
- **VBAO** 为纯屏幕空间算法，Vulkan / OpenGL / Metal 全后端均可独立运行。

---

## 十四、 模块 13：EEVEE 硬件光追次表面厚度估计 (`RT厚度估计` / `RTSSS`) `[开发中待测试]`

> **状态标记**：**RTSSS** 当前标记为 **`[开发中待测试]`**——注意与原版 EEVEE 的比例尺不一样，使用时需要缩小比例尺；多光源场景可能存在隐藏问题。

### 1. 用处与界面入口
解决原版 EEVEE 次表面散射（SSS）依靠阴影贴图深度差或 `Sphere`/`Slab` 包围盒近似厚度时，角色耳朵、手指、鼻翼、薄蜡等部位容易整块均匀泛红、漏光或出现 VSM 锯齿的痛点，且无需手动烘焙厚度贴图。
- **材质级一键开启（推荐）**：在 **`原理化 BSDF`（Principled BSDF）** 或 **`次表面散射`（Subsurface Scattering）** 节点的 **`Subsurface Method`** 下拉菜单中，直接选择 **`RT厚度估计`**。选中后该材质在 Vulkan 后端下会自动启用硬件光追几何厚度估计，**无需再去渲染属性勾选全局开关**。
- **渲染属性全局与微调面板**：`渲染属性 -> RT Thickness (SSS)`：
  - **面板总开关 (`RT Thickness (Global)`)**：开启后可对场景中所有 SSS 材质统一启用 RT 厚度估计（默认关闭，仅逐材质选择 `RT厚度估计` 的材质生效）。
  - **参数**：`Samples`（`1~4` 每像素射线样本数）、`Resolution`（`1:2 Half` 性价比最高 / `1:1 Full` 最高精度）、`Max Distance`（全局射线截断上限，默认 `0.5m`）、`Override Mode`（`Auto` 自动尊重材质显式 `Thin Wall`/薄壁厚度；`Force RT` 强制光追覆盖）、`Denoise`（3x3 联合双边滤波 + 轻量时域 EMA）、`Debug Heatmap`（在画面上直接叠加蓝→青→绿→黄→红物理厚度热力图）。

### 2. 优势
- **精准同物体隔离**：追踪射线只接受同物体（`instanceCustomIndex == object_id`）的背面穿出距离，贴合的衣物、饰品、头发或牙齿绝不会串扰皮肤厚度。
- **实时跟随骨骼动画**：内置顶点指纹检测，MMD / 绑定角色在骨骼蒙皮或形态键动画中自动实时更新加速结构，无残影与闪烁。
- **零额外光照开销**：在 G-Buffer 后一次性生成稳定化厚度并写回 G-Buffer，场景中无论有多少盏灯光或探针都能直接复用。

### 3. 限制与兼容性
- **后端要求**：需 **Vulkan** 后端与支持 `VK_KHR_ray_query` 的显卡；在 OpenGL 后端或无光追设备上会自动无缝回退至 EEVEE 原生厚度逻辑，不崩溃、无报错。
- **Cycles 兼容**：材质中选了 `RT厚度估计` 后切换到 Cycles 渲染时，会自动安全回退为标准 `Random Walk`，无需手动改回材质节点。

---

## 十五、 常见问题与兼容性排障

1. **Q：我的新合成器节点调整参数后，下拉菜单显示还是“自定义”正常吗？**  
   **A**：正常且这是刻意设计的预设双向同步机制。只要你手动修改的任意参数不再匹配某个预设的所有参数，菜单栏会自动切换为 **`自定义`**，防止出现“界面挂着某镜头名称但参数已被改乱”的误导；想回到预设效果只需重新点选一次目标预设即可。
2. **Q：为什么我在 `GLSL_NPR` 节点里修改了着色器源码点击刷新，但用 Cycles 渲染时材质没变化？**  
   **A**：`GLSL_NPR`、`GLSL Function` 与 `ShaderNodeOutlineControl` 均是面向 **EEVEE 实时 GPU 管线** 开发的着色器节点，Cycles 目前仅跨引擎翻译支持 `ShaderNodeLightProjection` 等灯光投影与常规 BSDF 各向异性。
3. **Q：相机里启用了 Brown-Conrady 畸变，合成器里又接了 `Gemini 镜头畸变` 会怎么样？**  
   **A**：两者都会施加光学畸变，叠加会导致画面发生双倍桶形/枕形畸变。建议优先二选一：需要实时构图对齐实拍就开相机面板，只需出图后可随时撤回或加色差就放在合成器 `Gemini 镜头畸变` 中完成。
4. **Q：某些老工程打开时部分新特性表现异常或遇到驱动闪退怎么排查？**  
   **A**：前往 `Edit -> Preferences -> System -> BlenderGemini5.3 兼容性`，逐一取消勾选 `Light Probe RT`、`Light Projection`、`Optical Bokeh FX`，即可一键退回 Blender 标准路径完成问题定位。
5. **Q：Cycles 开启「不参考景深」后，拖动光圈、焦距或猫眼/甜甜圈等参数为什么不会触发重新采样？**  
   **A**：这是刻意设计的管线隔离机制。开启后 Cycles 相机底层被硬锁定为针孔模式（`aperturesize = 0`）并自动附带 Z 深度通道，所有景深与风格化散景参数均只交由下游的原生 EEVEE 11-Pass GPU 后处理管线实时读取，因此可以像 EEVEE 一样丝滑调参而不必等待 Cycles 重新收敛。
6. **Q：`Gemini 胶片颗粒` 的双重微撕裂效果在低分辨率下是否会显得太重？**  
   **A**：节点已内置基于短边 `min(W, H) / 1080` 的分辨率自适应缩放（下限 `0.5`），确保预览分辨率与 4K 成片保持一致的物理颗粒粒径与微撕裂比例；如果画面需要更细腻克制的撕裂感，可以优先选择 `Kodak Vision3 50D` 或 `ARRI Alexa 35` 预设，或手动降低 `Edge Tear` / `Scan Tear`。

---

> **开发者技术文档**：详见 [doc/BlenderGemini_开发者文档.md](doc/BlenderGemini_开发者文档.md)  
> **上游项目**：基于 [Blender](https://github.com/blender/blender) 5.3.0 定制构建（GPL-2.0-or-later）

