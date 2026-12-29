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
    """Copy compatible EEVEE sampling, reflections and post-processing once. Excludes DDGI, Fast GI, animation and primary ray lighting"""
    bl_idname = "render.hwrt_copy_settings"
    bl_label = "Copy Compatible EEVEE Settings"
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
        self.report({'INFO'}, "Copied sampling, reflections and post-processing. DDGI, Fast GI and animation excluded")
        return {'FINISHED'}


class RENDER_PT_hwrt(bpy.types.Panel):
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "render"
    bl_label = "EEVEE HWRT"
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return context.engine == HWRT

    def draw(self, context):
        import gpu
        layout = self.layout
        if gpu.platform.backend_type_get() != 'VULKAN':
            layout.label(text="Vulkan hardware ray queries required", icon='ERROR')
        layout.operator("render.hwrt_copy_settings", icon='COPYDOWN')
        layout.label(text="DDGI volumes are inactive", icon='INFO')
        layout.use_property_split = True
        scene = context.scene
        row = layout.row()
        row.active = scene.hwrt.raster.use_shadows
        row.prop(scene.hwrt, "shadow_mode")
        if scene.hwrt.shadow_mode == 'ALL':
            layout.prop(scene.hwrt, "shadow_samples")
            layout.prop(scene.hwrt, "shadow_limit")
        if scene.hwrt.shadow_mode != 'OFF':
            layout.label(text="Opaque surfaces only. Other paths use shadow maps", icon='INFO')
        layout.prop(context.scene.hwrt, "sun_origin")
        layout.prop(context.scene.hwrt, "sun_size")
        layout.separator()
        options = scene.hwrt
        layout.prop(options, "gi_mode")
        if options.gi_mode == 'DIFFUSE':
            layout.prop(options, "gi_reconstruction")
            layout.prop(options, "gi_samples")
            layout.prop(options, "gi_distance")
            layout.prop(options, "gi_clamp")
            row = layout.row()
            row.active = options.raster.use_raytracing
            row.prop(options, "gi_secondary")
            if options.gi_secondary and options.raster.use_raytracing:
                layout.prop(options, "cache_mode")
                if options.cache_mode != 'OFF':
                    layout.prop(options, "cache_spacing")
                    layout.label(text="Experimental, rough reflections only", icon='INFO')
                    layout.label(text="Falls back to uncached GI above 64 MiB", icon='INFO')
            layout.prop(options, "debug_mode")
            if options.debug_mode != 'BEAUTY':
                layout.label(text="Diagnostic view also affects renders", icon='INFO')


classes = (
    RENDER_OT_hwrt_copy_settings,
    RENDER_PT_hwrt,
)
