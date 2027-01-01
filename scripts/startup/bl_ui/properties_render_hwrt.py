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
                    "hwrt_bounces", "hwrt_shadow_samples"):
            setattr(dest.ray_tracing_options, key, getattr(source.ray_tracing_options, key))
        _apply(((dest, _AUTO_RASTER), (dest.ray_tracing_options, _AUTO_TRACE)))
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
    "gi_mode": ("漫反射间接光", "计算漫反射间接光和颜色传递，可独立于反射开启", (
        ("关闭", "停用硬件光追漫反射间接光"),
        ("实时光追", "使用硬件光追计算间接照明，自动进行边缘保护与降噪"))),
    "gi_reconstruction": ("追踪分辨率", "选择间接光追踪密度。两档均按深度和法线保护轮廓", {
        'TEMPORAL': ("半分辨率", "宽高各减半，空间滤波并在交互视口复用历史，适合实时预览"),
        'FULL_SPATIAL': ("全分辨率", "逐像素追踪并进行空间滤波，适合细节丰富的静帧，显卡负载较高")}),
    "gi_samples": ("每像素射线数", "基础漫反射射线数。RR 时域重建开启 GI 降噪且设为 1 时，预览斜视和新显露区域可补至 2 或 4 条，最终渲染每个稀疏采样点使用 4 条。设为 2 或 3 时复杂轮廓可补至 4 条"),
    "hwrt_reflected_filter": ("镜中间接光降噪", "静止视口和最终渲染分离镜中间接光，在线性空间平滑噪点并保护高亮。需要启用反射空间降噪"),
    "hwrt_diffuse_filter": ("漫反射 GI 降噪", "按方差、深度和法线平滑间接光。自适应静帧使用多级重建，其余使用两级滤波。原始追踪模式不启用"),
    "gi_secondary": ("反射中的间接光", "在硬件反射的命中位置额外计算漫反射间接光，改善镜中暗部"),
    "gi_distance": ("追踪距离", "超过此距离仍未命中表面时，漫反射射线采样世界环境"),
    "gi_clamp": ("亮度钳制", "限制每条漫反射射线的峰值以减少亮斑。零表示关闭，过小会损失光能"),
    "cache_mode": ("辐射缓存", "选择 SHaRC 间接光传播深度。增加反弹可改善室内照明，也会增加追踪成本", {
        'OFF': ("关闭", "直接追踪间接光，不建立辐射缓存"),
        'SHARC_COMPACT': ("SHaRC · 两段", "复用末段间接光，未命中时补追，适合实时预览"),
        'SHARC_THREE': ("SHaRC · 三段", "增加一次漫反射传播，适合需要更多反弹光的室内场景"),
        'SHARC_FOUR': ("SHaRC · 四段", "进一步增加间接光传播深度，适合检查多次反弹，开销较高")}),
    "hwrt_shared_irradiance": ("镜中共享辐照度", "让粗糙反射复用相机可见表面和镜中命中点的间接漫反射。纯镜面、透射和遮挡校验失败的命中仍独立追踪。开启会增加查询开销"),
    "cache_spacing": ("缓存间距", "SHaRC 按像素在世界空间的覆盖范围分级，以此值缩放格宽。建议从 0.25 至 0.32 开始，减小间距可减少串色"),
    "debug_mode": ("光照诊断", "检查直接光、漫反射间接光、反射与缓存重建。调试显示也影响最终渲染", (
        ("合成画面", "显示正常合成结果"),
        ("漫反射照明", "显示乘以材质底色前的间接照明"),
        ("命中距离", "显示平均命中距离与追踪距离上限的比值"),
        ("历史长度", "显示成功复用的历史采样长度"),
        ("重建覆盖", "绿色表示有可用的邻域样本，红色表示样本不足"),
        ("直接漫反射", "显示包含阴影的漫反射直接光"),
        ("间接漫反射", "显示乘以材质底色后的漫反射间接光"),
        ("直接高光", "显示直接光产生的镜面高光"),
        ("间接反射", "只显示反射闭包的间接光贡献，不含透射，用于检查镜面能量"),
        ("零贡献对照", "将延迟着色的光照置零，用于从其他诊断图中扣除背景与前向着色贡献"),
        ("路径缓存支持度与占用", "两段传播模式中，红色表示缺少历史，绿色表示样本充足，蓝色表示探测范围内的槽位占用。显示逐像素平均值"),
        ("追踪深度", "两段传播模式中，蓝色表示首段结束，绿色表示缓存早停，红色表示继续追踪第二段"),
        ("GI 首段发光", "只看第一段命中的发光分量及对应的显式发光采样"),
        ("GI 天空", "只看第一段未命中时的天空贡献和环境采样"),
        ("GI 命中点照明", "只看第一段命中后的太阳和场景灯贡献"),
        ("GI 真实修补", "红色标记缺少邻域支持而重新追踪的像素"))),
    "use_persistent_data": ("后台持久数据", "后台 Vulkan 连续静帧复用场景求值数据，增加内存占用。照明历史每次重新建立。此开关也会影响其他支持持久数据的引擎"),
    "use_shadows": ("启用阴影", "同时控制光追阴影和阴影贴图。关闭后光源不再产生直接阴影"),
    "use_raytracing": ("启用反射", "启用所选反射路径。关闭后仍可使用独立的光追阴影和漫反射间接光"),
    "ray_tracing_method": ("反射方法", "选择硬件或混合追踪，两种方法都可追踪屏幕外物体", {
        'HARDWARE': ("硬件光追", "直接追踪场景几何体，适合镜面和屏幕外反射"),
        'HYBRID': ("混合追踪", "优先使用屏幕空间追踪，再用硬件光追补充缺失命中")}),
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
    "use_taa_reprojection": ("体积历史", "允许体积着色使用跨帧历史，RT Film 独立处理最终图像"),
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
    if key == 'use_persistent_data':
        return bpy.types.RenderSettings.bl_rna.properties[key], 'render'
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
        # Use the original RNA numbers even for sparse subsets. Saved developer
        # modes are handled explicitly in control(), never remapped on load.
        if isinstance(choices, dict):
            items = [(key_id, name, tip, prop.enum_items[key_id].value)
                     for key_id, (name, tip) in choices.items()]
        else:
            assert len(choices) == len(prop.enum_items)
            items = [(entry.identifier, name, tip, entry.value)
                     for entry, (name, tip) in zip(prop.enum_items, choices)]
        to_int = {identifier: value for identifier, _, _, value in items}
        to_id = {value: identifier for identifier, value in to_int.items()}
        default = prop.default if prop.default in to_int else items[0][0]
        common.update(get=lambda obj: to_int.get(read(obj), to_int[default]),
                      set=lambda obj, v: write(obj, to_id[v]))
        field = bpy.props.EnumProperty(items=items, default=default, **common)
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
    if key in _MODE_DEFAULTS and getattr(scene.path_resolve(path), key) not in _FIELDS[key][2]:
        layout.label(text=_FIELDS[key][0] + "使用旧设置", icon='INFO')
        return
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
    ("FAST", "流畅", "用于布局和快速预览。间接光每像素一条射线，反射宽高各四分之一，优先追踪一盏灯", (8, 16, 1, '4', 1, 1, 1, 1)),
    ("BALANCED", "均衡", "用于日常编辑。间接光每像素一条射线，反射宽高各减半，所有适用灯光均参与", (8, 16, 1, '2', 1, 1, 0, 2)),
    ("HIGH", "高质", "用于材质和灯光预览。间接光与软阴影各两次采样，启用反射中的间接光", (8, 16, 2, '2', 1, 2, 0, 2)),
    ("ULTRA", "极致", "用于静帧检查。全分辨率追踪间接光和反射，最多两次反弹，显著增加显卡负载", (8, 16, 4, '1', 2, 4, 0, 0)),
)


_MODE_DEFAULTS = dict(gi_reconstruction='TEMPORAL', cache_mode='OFF', ray_tracing_method='HARDWARE')
_AUTO_RASTER = dict(use_taa_reprojection=True, use_shadow_bilateral=True,
                    use_shadow_temporal=True, use_shadow_atrous=True, use_shadow_poisson=True)
_AUTO_TRACE = dict(hwrt_textures=True, hwrt_compact=True, hwrt_filter=True,
                   hwrt_shared_irradiance=True, hwrt_reflected_filter=True, hwrt_diffuse_filter=True,
                   use_denoise=True, denoise_spatial=True, denoise_temporal=True,
                   denoise_bilateral=True, hwrt_debug=False)


def _recommended(scene):
    h = scene.hwrt
    yield h.raster, _AUTO_RASTER
    yield h.raster.ray_tracing_options, _AUTO_TRACE
    yield h, dict(debug_mode='BEAUTY')
    for key, value in _MODE_DEFAULTS.items():
        obj = scene.path_resolve(_owner(key)[1])
        if getattr(obj, key) not in _FIELDS[key][2]:
            yield obj, {key: value}


def _apply(settings):
    for obj, values in settings:
        for key, value in values.items():
            if getattr(obj, key) != value:
                setattr(obj, key, value)


class RENDER_OT_hwrt_film_quality(bpy.types.Operator):
    """仅设置硬件追踪、共享 GI 与 NRD 滤波和预览采样预算。保留画幅、帧率、同步、平稳播放和输出采样数。共享光照设置会影响最终画面"""
    bl_idname = "render.hwrt_film_quality"
    bl_label = "仅应用 RT Film 画质"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene
        return s and s.is_editable and s.render.engine == HWRT

    def execute(self, context):
        s = context.scene
        h = s.hwrt
        e = h.raster
        _apply((
            (h, dict(gi_mode='DIFFUSE', gi_secondary=True, gi_samples=1, gi_adaptive=True,
                     gi_sky_mis=True, gi_cache_guard=True, gi_reuse=True, use_film_budget=True,
                     cache_mode='SHARC_COMPACT', gi_reconstruction='TEMPORAL',
                     debug_mode='BEAUTY', viewport_reconstruction='NRD_FULL')),
            (e, dict(use_raytracing=True, ray_tracing_method='HARDWARE', use_dlaa=False,
                     use_oidn_viewport=False)),
            (e.ray_tracing_options, _AUTO_TRACE),
        ))
        self.report({'INFO'}, "已应用 RT Film 画质，保留画幅、帧率和同步方式")
        return {'FINISHED'}


class RENDER_OT_hwrt_film_45(bpy.types.Operator):
    """将当前场景设为 1920×1080 和 45 帧每秒，按帧顺序播放。会改变时间线速度，支持撤销。视口按实际窗口尺寸渲染"""
    bl_idname = "render.hwrt_film_45"
    bl_label = "RT Film · 1080p / 45 FPS"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene and context.scene.is_editable and context.scene.render.engine == HWRT

    def execute(self, context):
        s = context.scene
        h = s.hwrt
        e = h.raster
        r = s.render
        # Explicit opt-in only. No on-load rescaling, frame skipping, preference
        # writes, exposure changes or edits to existing output paths / AOVs.
        _apply((
            (r, dict(resolution_x=1920, resolution_y=1080, resolution_percentage=100,
                     preview_pixel_size='1', fps=45, fps_base=1.0)),
            (s, dict(sync_mode='NONE')),
            (h, dict(gi_mode='DIFFUSE', gi_secondary=True, gi_samples=1, gi_adaptive=True,
                     gi_sky_mis=True, gi_cache_guard=True, gi_reuse=True, use_film_budget=True,
                     use_film_pacing=True,
                     cache_mode='SHARC_COMPACT', gi_reconstruction='TEMPORAL',
                     debug_mode='BEAUTY', viewport_reconstruction='NRD_FULL')),
            (e, dict(use_raytracing=True, ray_tracing_method='HARDWARE', use_dlaa=False,
                     use_oidn_viewport=False)),
            (e.ray_tracing_options, dict(hwrt_filter=True, hwrt_shared_irradiance=True)),
        ))
        self.report({'INFO'}, "RT Film 已设为 1080p / 45 FPS，视口按窗口实际尺寸绘制")
        return {'FINISHED'}


def _rt_output_limits(scene):
    h = scene.hwrt
    e = h.raster
    o = e.ray_tracing_options
    if e.taa_render_samples != 8 or e.time_limit:
        yield "需 8 采样且不限时"
    if (h.viewport_reconstruction != 'NRD_FULL' or e.use_dlaa or e.use_oidn_render):
        yield "需 NRD 完整，关闭 DLAA 和输出 OIDN"
    if (h.gi_mode != 'DIFFUSE' or h.gi_reconstruction != 'TEMPORAL' or h.gi_samples != 1
            or h.debug_mode != 'BEAUTY' or not o.hwrt_diffuse_filter):
        yield "需时域漫反射、基础 1 采样、滤波与正常输出"
    if h.cache_mode in {'SHARC_REFERENCE', 'SHARC_REF_THREE', 'SHARC_REF_FOUR'}:
        yield "需退出参考缓存模式"
    if not e.use_raytracing or e.ray_tracing_method != 'HARDWARE':
        yield "完整反射需开启硬件追踪"
    if not (o.use_denoise and o.denoise_spatial and o.denoise_temporal):
        yield "完整镜面重建需开启空间与时域滤波"
    if scene.camera and getattr(scene.camera.data, "type", None) == 'PANO':
        yield "全景相机使用独立积分路径"


class RENDER_OT_hwrt_film_output(bpy.types.Operator):
    """设置八次投影、每次三个 GI 方向，启用硬件反射、紧凑缓存和 NRD 完整重建。修改共享光照与降噪选项，保留帧率、尺寸、快门和输出路径"""
    bl_idname = "render.hwrt_film_output"
    bl_label = "应用 8 × 3 输出设置"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene
        return s and s.is_editable and s.render.engine == HWRT

    def execute(self, context):
        s = context.scene
        h = s.hwrt
        e = h.raster
        if s.camera and getattr(s.camera.data, "type", None) == 'PANO':
            self.report({'WARNING'}, "全景相机不支持该预设，已保留原设置")
            return {'CANCELLED'}
        _apply((
            (e, dict(taa_render_samples=8, time_limit=0.0, use_raytracing=True,
                     ray_tracing_method='HARDWARE', use_dlaa=False, use_oidn_render=False)),
            (e.ray_tracing_options, _AUTO_TRACE),
            (h, dict(gi_mode='DIFFUSE', gi_secondary=True, gi_samples=1, gi_adaptive=True,
                     gi_sky_mis=True, gi_cache_guard=True, gi_reuse=True, cache_mode='SHARC_COMPACT',
                     gi_reconstruction='TEMPORAL', debug_mode='BEAUTY',
                     viewport_reconstruction='NRD_FULL', use_film_quality_output=True)),
        ))
        limits = tuple(_rt_output_limits(s))
        if limits:
            self.report({'WARNING'}, "，".join(limits))
        else:
            self.report({'INFO'}, "已设置 RT Film 8 × 3，保留帧率、尺寸和输出路径")
        return {'FINISHED'}


class RENDER_OT_hwrt_recommended(bpy.types.Operator):
    """启用自动滤波、命中纹理、射线压缩与镜中缓存共享，退出诊断显示。仅替换已移除的旧模式，保留采样数和其他自定义参数"""
    bl_idname = "render.hwrt_recommended"
    bl_label = "应用推荐设置"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene and context.scene.is_editable and context.scene.render.engine == HWRT

    def execute(self, context):
        _apply(_recommended(context.scene))
        return {'FINISHED'}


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
                 taa_samples=vp, taa_render_samples=final, **_AUTO_RASTER,
                 use_shadow_jitter_viewport=index >= 2, use_fast_gi=False, use_ddgi=False)),
        (t, dict(resolution_scale=scale, hwrt_bounces=bounces, hwrt_shadow_samples=lights,
                 **_AUTO_TRACE)),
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
        return tip + "。视口 8 次，最终渲染 16 次。启用光追阴影、间接光和反射，关闭实验缓存与诊断显示"

    def execute(self, context):
        scene = context.scene
        index = next(i for i, p in enumerate(_PROFILES) if p[0] == self.profile)
        _apply(_settings(scene, index))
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
    bl_label = "EEVEE_RT · 性能预设"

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
        if scene.hwrt.debug_mode != 'BEAUTY' or e.ray_tracing_options.hwrt_debug:
            layout.label(text="诊断显示会影响出图", icon='ERROR')
        if any(getattr(obj, key) != value for obj, values in _recommended(scene)
               for key, value in values.items()):
            layout.operator("render.hwrt_recommended", icon='FILE_REFRESH')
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
        if h.shadow_mode != 'OFF':
            layout.prop(h, "shadow_policy", text="阴影页策略")
            if h.shadow_policy == 'ELIGIBLE':
                layout.label(text="RTX 优先，缺少覆盖时保留贴图", icon='INFO')
            elif h.shadow_policy == 'AUDIT':
                layout.label(text="对照模式，保留阴影页开销", icon='INFO')
        if h.shadow_mode == 'ALL':
            control(layout, s, "shadow_samples")
            control(layout, s, "shadow_limit")
        elif h.shadow_mode == 'SUN':
            layout.label(text="在灯光属性指定主光", icon='LIGHT_SUN')


class RENDER_PT_hwrt_gi(_HWRTPanel, bpy.types.Panel):
    bl_label = "全局光照 · GI"

    def draw(self, context):
        s = context.scene
        h = s.hwrt
        layout = self.layout
        control(layout, s, "gi_mode")
        if h.gi_mode == 'DIFFUSE':
            for key in ("gi_reconstruction", "gi_samples", "cache_mode"):
                control(layout, s, key)
            control(layout, s, "gi_secondary", _hardware(h.raster))
            box = layout.box()
            box.label(text="实验性 GI")
            box.prop(h, "gi_adaptive", text="自适应采样与稀疏修补")
            box.prop(h, "gi_sky_mis", text="完整环境与天空重要性采样")
            box.prop(h, "gi_emitters", text="发光三角形采样")
            if h.gi_emitters and h.gi_clamp > 0.0:
                box.label(text="启用发光采样需将亮度钳制设为零", icon='INFO')
            row = box.row()
            row.active = h.gi_samples == 1 and not h.gi_emitters
            row.prop(h, "gi_reuse", text="时空重采样")
            if h.gi_reuse and not row.active:
                box.label(text="复用需要单射线并关闭发光采样", icon='INFO')
            row = box.row()
            row.active = h.cache_mode != 'OFF'
            row.prop(h, "gi_cache_guard", text="多反弹缓存几何保护")
            if h.cache_mode != 'OFF' and h.gi_secondary:
                box.prop(h.raster.ray_tracing_options, "hwrt_shared_irradiance", text="共享镜中辐照度")
            box.prop(h, "gi_light_samples", text="次级阴影采样（0 为全灯）")
            if h.gi_light_samples:
                box.label(text="少于 8 盏灯时保留全灯计算", icon='INFO')
            control(box, s, "debug_mode")
            header, body = layout.panel("hwrt_gi_limits", default_closed=True)
            header.label(text="距离与亮度")
            if body:
                control(body, s, "gi_distance")
                control(body, s, "gi_clamp")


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
            control(layout, s, "hwrt_bounces")
            control(layout, s, "hwrt_max_roughness")
            header, body = layout.panel("hwrt_reflection_limits", default_closed=True)
            header.label(text="距离与镜中灯光")
            if body:
                control(body, s, "hwrt_max_distance")
                control(body, s, "hwrt_shadow_samples")


class RENDER_PT_hwrt_sampling(_HWRTPanel, bpy.types.Panel):
    bl_label = "采样与降噪"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        s = context.scene
        self.layout.operator("render.hwrt_film_quality", icon='SHADING_RENDERED')
        self.layout.operator("render.hwrt_film_45", icon='TIME')
        self.layout.prop(s.hwrt, "use_film_pacing", text="平稳播放 · 1080p / 45 FPS")
        if s.hwrt.use_film_pacing:
            r = s.render
            if ((r.resolution_x, r.resolution_y, r.resolution_percentage) != (1920, 1080, 100)
                    or abs(r.fps / r.fps_base - 45) >= 0.01 or s.sync_mode != 'NONE'):
                self.layout.label(text="需 1080p、45 FPS 和逐帧播放", icon='INFO')
            else:
                self.layout.label(text="全屏预览可延后提交，最多 10 毫秒")
        self.layout.prop(s.hwrt, "viewport_reconstruction", text="RTX 重建")
        h = s.hwrt
        if not h.viewport_reconstruction.startswith(('DLSS_', 'OPTIX')):
            box = self.layout.box()
            box.label(text="RT Film · 播放重建与静帧独立累积")
            row = box.row()
            row.active = (h.gi_adaptive and h.gi_samples == 1 and h.gi_mode != 'OFF' and
                          h.gi_reconstruction == 'TEMPORAL' and h.viewport_reconstruction != 'COMPATIBLE')
            row.prop(h, "use_film_budget", text="按 45 FPS 预算增加间接光采样")
            if h.use_film_budget and row.active:
                box.label(text="先提高漫反射采样，余量用于反射中的间接光")
                if h.gi_reuse:
                    box.label(text="加采样时暂停单候选复用", icon='INFO')
            elif not row.active:
                box.label(text="需开启自适应、单采样和时域 GI", icon='INFO')
        if s.hwrt.viewport_reconstruction != 'COMPATIBLE':
            if s.hwrt.viewport_reconstruction.startswith('DLSS_'):
                rr = s.hwrt.viewport_reconstruction.startswith('DLSS_RR')
                self.layout.label(text="RR · 光追降噪与重建" if rr else "SR · 超分辨率", icon='INFO')
                self.layout.label(text="RTX / Vulkan · 透视镜头 · 关闭过扫描")
                self.layout.label(text="DLSS 接管重建，暂停 OIDN 和独立 DLAA")
                if rr:
                    self.layout.label(text="实时视口由 RR 统一处理反射、间接光和阴影")
            elif s.hwrt.viewport_reconstruction == 'OPTIX':
                self.layout.label(text="OptiX · 原生分辨率 · CUDA / Vulkan", icon='INFO')
                self.layout.label(text="交互时域降噪，最终渲染逐帧独立")
                self.layout.label(text="透视相机 · 关闭过扫描 · 暂停 OIDN 和 DLAA")
            elif s.hwrt.raster.use_oidn_viewport or s.hwrt.raster.use_dlaa:
                self.layout.label(text="请关闭视口 OIDN 和 DLAA 以启用统一重建", icon='ERROR')
            elif s.hwrt.viewport_reconstruction in {'NRD','NRD_FULL'}:
                if s.hwrt.gi_reconstruction != 'TEMPORAL' or s.hwrt.gi_mode == 'OFF':
                    self.layout.label(text="NRD 需要间接光和时域 GI", icon='ERROR')
                else:
                    if s.hwrt.viewport_reconstruction == 'NRD_FULL':
                        self.layout.label(text="RELAX 漫反射与镜面 · 视口和输出", icon='INFO')
                        if s.hwrt.raster.use_shadows and s.hwrt.shadow_mode == 'ALL' and s.hwrt.shadow_samples > 1:
                            self.layout.label(text="多采样阴影独立滤波，跳过 SIGMA")
                        elif s.hwrt.raster.use_shadows and s.hwrt.shadow_mode == 'ALL':
                            self.layout.label(text="单采样阴影可使用 SIGMA")
                        if s.hwrt.raster.use_oidn_render:
                            self.layout.label(text="最终渲染 OIDN 优先", icon='INFO')
                    else:
                        self.layout.label(text="交互间接光 · NRD 不可用时回退原生滤波", icon='INFO')
            else:
                self.layout.label(text="原生 GPU 滤波 · 仅渲染视口", icon='INFO')
        for key in ("taa_samples", "taa_render_samples"):
            control(self.layout, s, key)
        block = self.layout.box()
        block.label(text="RT Film · 单帧与序列")
        block.operator("render.hwrt_film_output", icon='RENDER_ANIMATION')
        block.prop(h, "use_film_quality_output", text="8 次首面 · 每次 3 个 GI 方向")
        if h.use_film_quality_output:
            limits = tuple(_rt_output_limits(s))
            if limits:
                for message in limits:
                    block.label(text=message, icon='INFO')
            else:
                block.label(text="配置就绪，逐投影重建漫反射和镜面")
                block.label(text="实际执行取决于设备及镜头采样条件")

        if not s.hwrt.viewport_reconstruction.startswith(('DLSS_', 'OPTIX')):
            for key in ("use_oidn_viewport", "use_oidn_render", "use_dlaa"):
                control(self.layout, s, key)
        if s.hwrt.raster.time_limit > 0:
            control(self.layout, s, "time_limit")


class RENDER_PT_hwrt_compatibility(_HWRTPanel, bpy.types.Panel):
    bl_label = "光栅兼容与投影"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene
        e = s.hwrt.raster
        layout.operator("render.hwrt_copy_settings", icon='COPYDOWN')
        col = layout.column()
        col.active = e.use_shadows
        control(col, s, "shadow_resolution_scale")
        control(col, s, "use_volumetric_shadows")
        control(col, s, "volumetric_shadow_samples", e.use_volumetric_shadows)
        layout.label(text="太阳光纹理投影")
        control(layout, s, "sun_origin")
        control(layout, s, "sun_size")


classes = (
    RENDER_OT_hwrt_copy_settings,
    RENDER_OT_hwrt_profile,
    RENDER_OT_hwrt_recommended,
    RENDER_OT_hwrt_film_quality,
    RENDER_OT_hwrt_film_45,
    RENDER_OT_hwrt_film_output,
    RENDER_PT_hwrt,
    RENDER_PT_hwrt_shadows,
    RENDER_PT_hwrt_gi,
    RENDER_PT_hwrt_reflections,
    RENDER_PT_hwrt_sampling,
    RENDER_PT_hwrt_compatibility,
)
