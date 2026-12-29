# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

import bpy

HWRT = 'BLENDER_EEVEE_HWRT'

# Only Blender panels using the same data model, shading targets and shared pass layout.
# Leave third-party panels, bake-only features and engine-specific settings alone.
_SHARED_MODULES = {
    "properties_data_camera", "properties_data_curves", "properties_data_light",
    "properties_data_lightprobe", "properties_data_mesh", "properties_data_pointcloud",
    "properties_data_speaker", "properties_data_volume", "properties_freestyle",
    "properties_material", "properties_object", "properties_output", "properties_particle",
    "properties_physics_cloth", "properties_physics_common", "properties_physics_dynamicpaint",
    "properties_physics_field", "properties_physics_fluid", "properties_physics_rigidbody",
    "properties_physics_rigidbody_constraint", "properties_physics_softbody", "properties_render",
    "properties_scene", "properties_texture", "properties_view_layer", "properties_world",
}
_LEGACY_PANELS = {
    "RENDER_PT_npr_global_lighting", "RENDER_PT_eevee_outline",
    "RENDER_PT_eevee_raytracing", "RENDER_PT_eevee_screen_trace",
    "RENDER_PT_eevee_gi_approximation", "RENDER_PT_eevee_denoise",
    "RENDER_PT_eevee_sampling", "RENDER_PT_eevee_sampling_shadows",
    "RENDER_PT_eevee_sampling_viewport", "RENDER_PT_eevee_sampling_render",
    "RENDER_PT_eevee_sampling_advanced",
    "RENDER_PT_eevee_ddgi", "SCENE_PT_lightprobe_rt", "DATA_PT_lightprobe_rt",
}


def share_panels(module):
    if module.__name__.split(".")[-1] not in _SHARED_MODULES:
        return
    for cls in module.classes:
        engines = getattr(cls, "COMPAT_ENGINES", ())
        if 'BLENDER_EEVEE' in engines and cls.__name__ not in _LEGACY_PANELS:
            # Never mutate an inherited set shared by a different panel.
            cls.COMPAT_ENGINES = {*engines, HWRT}


def raster_settings(scene):
    return scene.hwrt.raster if scene.render.engine == HWRT else scene.eevee


class RENDER_OT_hwrt_copy_settings(bpy.types.Operator):
    """从同一场景的 EEVEE 复制采样、反射和后处理。保留当前光追阴影和全局光照，不复制探针或动画"""
    bl_idname = "render.hwrt_copy_settings"
    bl_label = "从 EEVEE 复制兼容设置"
    bl_options = {'UNDO', 'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.scene.render.engine == HWRT

    def execute(self, context):
        source = context.scene.eevee
        dest = context.scene.hwrt.raster
        for key in ("taa_samples", "taa_render_samples", "use_raytracing",
                    "use_oidn_viewport", "use_oidn_render", "use_dlaa"):
            setattr(dest, key, getattr(source, key))
        dest.ray_tracing_method = (source.ray_tracing_method
                                   if source.ray_tracing_method in {'HYBRID', 'HARDWARE'}
                                   else 'HARDWARE')
        for key in ("resolution_scale", "hwrt_max_distance", "hwrt_max_roughness",
                    "hwrt_bounces", "hwrt_textures", "hwrt_compact", "hwrt_filter",
                    "hwrt_shadow_samples", "use_denoise", "denoise_spatial",
                    "denoise_temporal", "denoise_bilateral"):
            setattr(dest.ray_tracing_options, key, getattr(source.ray_tracing_options, key))
        self.report({'INFO'}, "已复制采样、反射和后处理，原 EEVEE 设置保持不变")
        return {'FINISHED'}


# UI-only aliases keep the original RNA setters, update callbacks and .blend storage.
# Their labels and tips also work when the rest of Blender is in English.
_FIELDS = {
    "shadow_mode": ("直接阴影", "选择不透明表面的阴影计算方法。其他表面继续使用阴影贴图", (
        ("阴影贴图", "所有光源使用光栅化阴影贴图"),
        ("主太阳光", "仅对指定的主太阳光追踪阴影，其他灯使用阴影贴图"),
        ("全部适用光源", "追踪符合条件的太阳光、点光、聚光和面光，其余光源自动使用阴影贴图"))),
    "shadow_limit": ("追踪光源上限", "零表示不限制。优先计算太阳光，其次按功率和名称排序，超出的灯使用阴影贴图"),
    "shadow_samples": ("软阴影采样", "每个软光源的可见性采样次数。提高可减少半影噪点，也会增加追踪开销"),
    "sun_origin": ("太阳投影中心", "屏幕外太阳光程序纹理投影的世界坐标中心"),
    "sun_size": ("太阳投影半径", "太阳光投影平面的半边长，扩大范围可以覆盖更大的场景"),
    "gi_mode": ("漫反射间接光", "在延迟着色表面追踪一次漫反射反弹，可独立于反射开启", (
        ("关闭", "停用硬件光追漫反射间接光"),
        ("实时光追", "追踪一次漫反射反弹，计算间接照明与颜色传递"))),
    "gi_reconstruction": ("重建方式", "决定漫反射射线密度、空间滤波和交互视口中的历史复用", (
        ("交互式", "宽高各减半，使用空间滤波和交互视口时域重建"),
        ("全分辨率", "逐像素追踪，不做间接光重建滤波"),
        ("半分辨率", "宽高各减半，使用最近邻放大，适合检查原始信号"),
        ("空间滤波", "宽高各减半，依据深度和法线重建边缘"),
        ("全分辨率＋空间滤波", "逐像素追踪，依据深度和法线降低噪点"))),
    "gi_samples": ("每像素射线数", "每次渲染采样中，每个追踪像素发射的漫反射射线数。提高可降低噪点"),
    "gi_secondary": ("反射中的间接光", "在硬件反射的命中位置额外计算漫反射间接光，改善镜中暗部"),
    "gi_distance": ("追踪距离", "超过此距离仍未命中表面时，漫反射射线采样世界环境"),
    "gi_clamp": ("亮度钳制", "限制每条漫反射射线的峰值以减少亮斑。零表示关闭，过小会损失光能"),
    "cache_mode": ("缓存模式", "实验功能，仅尝试复用反射命中处的漫反射间接光。容量或设备能力不足时自动回退", (
        ("关闭", "始终重新计算反射中的间接光"),
        ("仅统计 · 26 万槽", "记录小表的复用机会，保留真实追踪结果"),
        ("仅统计 · 105 万槽", "记录大表的复用机会，保留真实追踪结果"),
        ("复用 · 26 万槽", "使用 262144 个槽位，未命中时重新追踪"),
        ("复用 · 105 万槽", "使用 1048576 个槽位，适合测试较大场景，显存开销更高"))),
    "cache_spacing": ("缓存间距", "世界空间中缓存单元的基础边长。较小的单元可保留细节，但可能降低命中率"),
    "debug_mode": ("间接光显示", "检查漫反射光照与历史重建。调试显示也影响最终渲染", (
        ("合成画面", "显示正常合成结果"),
        ("漫反射照明", "显示乘以材质底色前的间接照明"),
        ("命中距离", "显示平均命中距离与追踪距离上限的比值"),
        ("历史长度", "显示成功复用的历史采样长度"),
        ("重建覆盖", "绿色表示有可用的邻域样本，红色表示样本不足"))),
    "use_shadows": ("启用阴影", "同时控制光追阴影和阴影贴图。关闭后光源不再产生直接阴影"),
    "use_raytracing": ("启用反射", "启用所选反射路径。关闭后仍可使用独立的光追阴影和漫反射间接光"),
    "ray_tracing_method": ("反射方法", "选择反射射线的求交方式。硬件光追可命中屏幕外网格", (
        ("探针", "仅使用反射探针和环境"),
        ("屏幕空间", "在屏幕内追踪可见表面"),
        ("混合追踪", "先尝试屏幕空间追踪，再用硬件光追补充缺失命中"),
        ("硬件光追", "直接使用硬件光线查询，可追踪屏幕外的几何体"))),
    "resolution_scale": ("追踪分辨率", "仅调整反射追踪的宽高，保留主画面的输出分辨率", tuple(
        ("全分辨率" if i == 1 else "宽高各 1/%d" % i, "每 %d × %d 个输出像素对应一个追踪像素" % (i, i))
        for i in (1, 2, 4, 8, 16))),
    "hwrt_max_roughness": ("粗糙度上限", "仅对粗糙度不超过此值的表面执行硬件反射追踪"),
    "hwrt_max_distance": ("单段追踪距离", "限制每段反射射线的最大长度，过小可能遗漏远处物体"),
    "hwrt_bounces": ("反射反弹次数", "两次反弹可显示镜中镜，视口导航或变换期间减为一次"),
    "hwrt_shadow_samples": ("镜中灯光采样", "零表示计算全部灯光。多于四盏灯时，可使用一至两个重要性样本降低开销"),
    "hwrt_compact": ("压缩射线队列", "将屏幕空间未解决的射线集中送入硬件追踪"),
    "hwrt_filter": ("保护反射边缘", "排除锐利反射边缘附近的远处样本，减少轮廓串色"),
    "hwrt_textures": ("命中表面纹理", "使用网格的渲染 UV 读取受支持的图像纹理。其他输入使用常量近似"),
    "hwrt_debug": ("反射命中诊断", "绿色表示几何命中，蓝色表示环境，橙色表示第二次反弹"),
    "use_denoise": ("反射降噪", "过滤反射噪点，依次使用启用的空间、时域和双边滤波"),
    "denoise_spatial": ("空间复用", "利用相邻像素的反射样本减少噪点"),
    "denoise_temporal": ("时域累积", "重投影并合并前几帧的反射结果，需要开启空间复用"),
    "denoise_bilateral": ("双边滤波", "在时域累积后保留几何边缘并平滑噪点"),
    "screen_trace_quality": ("屏幕追踪精度", "增大屏幕空间求交精度，可减少漏检并增加计算成本"),
    "screen_trace_thickness": ("屏幕厚度", "屏幕追踪时使用的表面厚度，过大会造成错误命中"),
    "use_backface_hit": ("允许背面命中", "允许屏幕射线使用表面背面的命中结果"),
    "backface_radiance_scale": ("背面亮度", "缩放屏幕射线命中背面时的辐射亮度"),
    "trace_max_roughness": ("屏幕粗糙度上限", "表面粗糙度超过此值时限制屏幕空间追踪"),

    "shadow_ray_count": ("贴图射线数", "每个像素用于阴影贴图遮挡测试的射线数，不控制硬件光追采样"),
    "shadow_step_count": ("每条射线步数", "增加阴影贴图的步进次数可减少漏光，也会增加计算成本"),
    "use_shadow_poisson": ("分层泊松采样", "对多条贴图阴影射线分层采样，降低软阴影的颗粒感"),
    "use_shadow_bilateral": ("联合双边滤波", "使用深度和法线引导五点滤波，平滑阴影并保护边缘"),
    "use_shadow_temporal": ("交互时域累积", "在交互视口中复用历史阴影样本，减少闪烁"),
    "use_shadow_atrous": ("多尺度滤波", "根据方差执行多尺度阴影降噪，适合高质量预览"),
    "use_volumetric_shadows": ("体积阴影", "计算雾和其他体积介质中的阴影"),
    "volumetric_shadow_samples": ("体积步数", "沿体积阴影射线的采样步数。提高可改善细节"),
    "shadow_resolution_scale": ("贴图分辨率比例", "缩放光栅阴影贴图分辨率，降低比例可节省显存和绘制时间"),
    "use_shadow_jitter_viewport": ("视口阴影抖动", "在静止视口中逐样本更新抖动阴影贴图，提高软阴影质量，也会增加更新成本"),
    "taa_samples": ("视口采样", "视口静止后的累积采样上限，零表示持续采样"),
    "taa_render_samples": ("最终渲染采样", "最终图像或动画每帧的累积采样上限"),
    "use_taa_reprojection": ("时域重投影", "视口交互时复用可用的历史样本，减少画面闪烁"),
    "use_oidn_viewport": ("视口光照降噪", "使用 OIDN 处理视口光照，静止时逐渐减弱至第 16 次采样"),
    "use_oidn_render": ("渲染光照降噪", "使用 OIDN 处理最终光照，实际采样达到 64 时跳过"),
    "use_dlaa": ("DLAA 抗锯齿", "在支持的 Vulkan 显卡上使用深度学习抗锯齿"),
    "time_limit": ("渲染时限", "限制最终渲染每帧的计算时间，零表示不限制"),
    "light_threshold": ("灯光阈值", "忽略低于阈值的微弱灯光贡献。提高可以减少运算，也会缩短灯光影响范围"),
    "use_hwrt_shadow": ("允许光追阴影", "允许此灯在不透明表面使用硬件光追阴影。关闭后使用阴影贴图"),
    "hwrt_primary_sun": ("优先作为主太阳光", "单太阳光模式优先选择此灯。多盏灯同时指定时按对象名称排序"),
}


def _owner(key):
    for cls, path in ((bpy.types.SceneHWRT, "hwrt"), (bpy.types.RaytraceEEVEE, "hwrt.raster.ray_tracing_options"),
                      (bpy.types.SceneEEVEE, "hwrt.raster"), (bpy.types.Light, "")):
        if key in cls.bl_rna.properties:
            return cls.bl_rna.properties[key], path
    raise KeyError(key)


def _field(key, label, hint, choices=None):
    prop, path = _owner(key)
    owner = bpy.types.Scene if path else bpy.types.Light

    def target(obj):
        return obj.path_resolve(path) if path else obj

    def read(obj):
        return getattr(target(obj), key)

    def write(obj, value):
        setattr(target(obj), key, value)

    common = dict(name=label, description=hint, options={'SKIP_SAVE'}, get=read, set=write)
    if choices:
        assert len(choices) == len(prop.enum_items)
        items = [(entry.identifier, name, tip, entry.value)
                 for entry, (name, tip) in zip(prop.enum_items, choices)]
        to_int = {identifier: value for identifier, _, _, value in items}
        to_id = {value: identifier for identifier, value in to_int.items()}
        common.update(get=lambda obj: to_int[read(obj)], set=lambda obj, v: write(obj, to_id[v]))
        field = bpy.props.EnumProperty(items=items, default=prop.default, **common)
    elif prop.type == 'BOOLEAN':
        field = bpy.props.BoolProperty(default=prop.default, **common)
    else:
        common.update(min=prop.hard_min, max=prop.hard_max, soft_min=prop.soft_min, soft_max=prop.soft_max,
                      step=prop.step, subtype=prop.subtype)
        if prop.type == 'INT':
            field = bpy.props.IntProperty(default=prop.default, **common)
        else:
            common.update(precision=prop.precision, unit=prop.unit)
            if prop.is_array:
                field = bpy.props.FloatVectorProperty(size=prop.array_length, default=tuple(prop.default_array), **common)
            else:
                field = bpy.props.FloatProperty(default=prop.default, **common)
    setattr(owner, "hwrt_ui_" + key, field)


def register_fields():
    for key, spec in _FIELDS.items():
        _field(key, *spec)


def unregister_fields():
    for key in _FIELDS:
        owner = bpy.types.Scene if _owner(key)[1] else bpy.types.Light
        delattr(owner, "hwrt_ui_" + key)


def _narrow():
    region = bpy.context.region
    return region and region.width < 360 * bpy.context.preferences.system.ui_scale


def control(layout, scene, key, enabled=True):
    prop, path = _owner(key)
    narrow = _narrow()
    stack = narrow and prop.type != 'BOOLEAN'
    col = layout.column(align=True)
    col.active = enabled
    if stack:
        col.label(text=_FIELDS[key][0], translate=False)
    row = col.row(align=True)
    row.use_property_split = not narrow
    row.use_property_decorate = False
    row.prop(scene, "hwrt_ui_" + key, text="" if stack else _FIELDS[key][0], translate=False)
    # The keyframe button always targets the real engine property.
    if prop.is_animatable:
        row.prop_decorator(scene.path_resolve(path) if path else scene, key)


# Viewport accumulation, final samples, GI rays, reflection scale and bounces,
# direct shadow samples, maximum traced lights, reflected light sampling.
_PROFILES = (
    ("FAST", "流畅", "用于布局和快速预览。间接光每像素一条射线，反射宽高各四分之一，优先追踪一盏灯", (4, 16, 1, '4', 1, 1, 1, 1)),
    ("BALANCED", "均衡", "用于日常编辑。间接光每像素一条射线，反射宽高各减半，所有适用灯光均参与", (8, 32, 1, '2', 1, 1, 0, 2)),
    ("HIGH", "高质", "用于材质和灯光预览。间接光与软阴影各两次采样，启用反射中的间接光", (16, 64, 2, '2', 1, 2, 0, 2)),
    ("ULTRA", "极致", "用于静帧检查。全分辨率追踪间接光和反射，最多两次反弹，显著增加显卡负载", (32, 128, 4, '1', 2, 4, 0, 0)),
)


def _settings(scene, index):
    h = scene.hwrt
    e = h.raster
    t = e.ray_tracing_options
    vp, final, gi, scale, bounces, shadows, limit, lights = _PROFILES[index][3]
    return (
        (h, dict(shadow_mode='ALL', shadow_limit=limit, shadow_samples=shadows,
                 gi_mode='DIFFUSE', gi_samples=gi, gi_secondary=index >= 2,
                 gi_reconstruction='FULL_SPATIAL' if index == 3 else 'TEMPORAL',
                 cache_mode='OFF', debug_mode='BEAUTY')),
        (e, dict(use_shadows=True, use_raytracing=True, ray_tracing_method='HARDWARE',
                 taa_samples=vp, taa_render_samples=final, use_taa_reprojection=True,
                 use_shadow_jitter_viewport=index >= 2, use_fast_gi=False, use_ddgi=False)),
        (t, dict(resolution_scale=scale, hwrt_bounces=bounces, hwrt_shadow_samples=lights,
                 hwrt_textures=True, hwrt_compact=True, hwrt_filter=True, hwrt_debug=False)),
    )


def _active(scene):
    for i in range(len(_PROFILES)):
        if all(getattr(obj, k) == v for obj, values in _settings(scene, i) for k, v in values.items()):
            return i
    return -1


class RENDER_OT_hwrt_profile(bpy.types.Operator):
    """应用当前场景的硬件光追参数，不更改输出尺寸、材质和原 EEVEE 设置"""
    bl_idname = "render.hwrt_profile"
    bl_label = "应用光追性能预设"
    bl_options = {'UNDO'}

    profile: bpy.props.EnumProperty(name="性能预设", items=[p[:3] for p in _PROFILES])

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.scene.render.engine == HWRT and context.scene.is_editable

    @classmethod
    def description(cls, context, properties):
        tip = next((p[2] for p in _PROFILES if p[0] == properties.profile), "设置当前场景的光追质量")
        return tip + "。启用光追阴影、间接光和反射，关闭实验缓存与诊断显示"

    def execute(self, context):
        scene = context.scene
        index = next(i for i, p in enumerate(_PROFILES) if p[0] == self.profile)
        for obj, values in _settings(scene, index):
            for key, value in values.items():
                if getattr(obj, key) != value:
                    setattr(obj, key, value)
        self.report({'INFO'}, "已应用“%s”预设" % _PROFILES[index][1])
        return {'FINISHED'}



class _HWRTPanel:
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "render"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        return context.engine == HWRT


class RENDER_PT_hwrt(_HWRTPanel, bpy.types.Panel):
    bl_label = "性能预设 · HWRT"

    def draw(self, context):
        import gpu
        layout = self.layout
        scene = context.scene
        if gpu.platform.backend_type_get() != 'VULKAN':
            layout.label(text="需要支持硬件光线查询的 Vulkan 设备", icon='ERROR')
        active = _active(scene)
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.scale_y = 1.18
        for i, (identifier, label, _, _) in enumerate(_PROFILES):
            grid.operator("render.hwrt_profile", text=label, depress=i == active).profile = identifier
        if active < 0:
            layout.label(text="自定义参数", icon='PREFERENCES')
        e = scene.hwrt.raster
        layout.label(text="视口 %s  ·  渲染 %d" % (e.taa_samples or "持续", e.taa_render_samples))
        if scene.camera and scene.camera.data.type == 'PANO':
            layout.label(text="全景使用贴图阴影", icon='INFO')


class RENDER_PT_hwrt_shadows(_HWRTPanel, bpy.types.Panel):
    bl_label = "光追阴影"

    def draw(self, context):
        s = context.scene
        h = s.hwrt
        layout = self.layout
        control(layout, s, "use_shadows")
        if not h.raster.use_shadows:
            return
        control(layout, s, "shadow_mode")
        if h.shadow_mode == 'ALL':
            control(layout, s, "shadow_samples")
            control(layout, s, "shadow_limit")
        elif h.shadow_mode == 'SUN':
            layout.label(text="在灯光属性指定主光", icon='LIGHT_SUN')
        if h.shadow_mode != 'OFF':
            layout.label(text="其他表面用阴影贴图", icon='INFO')


class RENDER_PT_hwrt_gi(_HWRTPanel, bpy.types.Panel):
    bl_label = "全局光照 · GI"

    def draw(self, context):
        s = context.scene
        h = s.hwrt
        layout = self.layout
        control(layout, s, "gi_mode")
        if h.gi_mode == 'DIFFUSE':
            for key in ("gi_reconstruction", "gi_samples", "gi_distance", "gi_clamp"):
                control(layout, s, key)
            control(layout, s, "gi_secondary", _hardware(h.raster))


def _hardware(e):
    return e.use_raytracing and e.ray_tracing_method in {'HYBRID', 'HARDWARE'}


class RENDER_PT_hwrt_reflections(_HWRTPanel, bpy.types.Panel):
    bl_label = "光追反射"

    def draw(self, context):
        s = context.scene
        e = s.hwrt.raster
        layout = self.layout
        control(layout, s, "use_raytracing")
        if not e.use_raytracing:
            return
        control(layout, s, "ray_tracing_method")
        control(layout, s, "resolution_scale")
        if _hardware(e):
            for key in ("hwrt_bounces", "hwrt_max_roughness", "hwrt_max_distance", "hwrt_shadow_samples",
                        "hwrt_textures", "hwrt_compact", "hwrt_filter"):
                control(layout, s, key)
        if e.ray_tracing_method in {'SCREEN', 'HYBRID'}:
            for key in ("screen_trace_quality", "screen_trace_thickness", "use_backface_hit"):
                control(layout, s, key)
            control(layout, s, "backface_radiance_scale", e.ray_tracing_options.use_backface_hit)


class RENDER_PT_hwrt_sampling(_HWRTPanel, bpy.types.Panel):
    bl_label = "采样与降噪"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene
        e = s.hwrt.raster
        t = e.ray_tracing_options
        layout = self.layout
        for heading, fields in (
                ("视口与最终渲染", ("taa_samples", "taa_render_samples", "time_limit", "use_taa_reprojection",
                                "use_oidn_viewport", "use_oidn_render", "use_dlaa")),
                ("阴影滤波", ("use_shadow_bilateral", "use_shadow_temporal", "use_shadow_atrous"))):
            layout.label(text=heading)
            for key in fields:
                control(layout, s, key)
        if e.use_raytracing:
            layout.label(text="反射滤波")
            control(layout, s, "use_denoise")
            if t.use_denoise:
                control(layout, s, "denoise_spatial")
                control(layout, s, "denoise_temporal", t.denoise_spatial)
                control(layout, s, "denoise_bilateral", t.denoise_spatial and t.denoise_temporal)


class RENDER_PT_hwrt_cache(_HWRTPanel, bpy.types.Panel):
    bl_label = "辐射缓存 · 实验"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene
        h = s.hwrt
        active = h.gi_mode == 'DIFFUSE' and h.gi_secondary and _hardware(h.raster)
        if not active:
            self.layout.label(text="需要镜中间接光", icon='INFO')
        control(self.layout, s, "cache_mode", active or h.cache_mode != 'OFF')
        if h.cache_mode != 'OFF':
            control(self.layout, s, "cache_spacing", active)
            self.layout.label(text="每视图上限 64 MiB")


class RENDER_PT_hwrt_compatibility(_HWRTPanel, bpy.types.Panel):
    bl_label = "光栅兼容与投影"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene
        e = s.hwrt.raster
        layout.operator("render.hwrt_copy_settings", icon='COPYDOWN')
        control(layout, s, "light_threshold")
        col = layout.column()
        col.active = e.use_shadows
        col.label(text="阴影贴图与体积")
        for key in ("shadow_ray_count", "shadow_step_count", "shadow_resolution_scale", "use_shadow_jitter_viewport"):
            control(col, s, key)
        control(col, s, "use_shadow_poisson", e.shadow_ray_count > 1)
        control(col, s, "use_volumetric_shadows")
        control(col, s, "volumetric_shadow_samples", e.use_volumetric_shadows)
        layout.label(text="太阳光纹理投影")
        control(layout, s, "sun_origin")
        control(layout, s, "sun_size")


class RENDER_PT_hwrt_debug(_HWRTPanel, bpy.types.Panel):
    bl_label = "光追诊断"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene
        h = s.hwrt
        control(self.layout, s, "debug_mode", h.gi_mode == 'DIFFUSE' or h.debug_mode != 'BEAUTY')
        control(self.layout, s, "hwrt_debug", _hardware(h.raster) or h.raster.ray_tracing_options.hwrt_debug)
        if h.debug_mode != 'BEAUTY' or h.raster.ray_tracing_options.hwrt_debug:
            self.layout.label(text="诊断会影响出图", icon='ERROR')


classes = (
    RENDER_OT_hwrt_copy_settings,
    RENDER_OT_hwrt_profile,
    RENDER_PT_hwrt,
    RENDER_PT_hwrt_shadows,
    RENDER_PT_hwrt_gi,
    RENDER_PT_hwrt_reflections,
    RENDER_PT_hwrt_sampling,
    RENDER_PT_hwrt_cache,
    RENDER_PT_hwrt_compatibility,
    RENDER_PT_hwrt_debug,
)
