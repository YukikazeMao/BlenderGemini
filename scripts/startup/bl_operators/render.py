# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

import os
import subprocess
import bpy
from bpy.types import Operator
from bpy.props import BoolProperty, StringProperty


_CLI_RENDER_TRANSLATIONS = {
    "zh_HANS": {
        ("*", "Command Line Render Animation"): "命令行渲染动画",
        ("Operator", "Command Line Render Animation"): "命令行渲染动画",
        ("*", "Command Line Render Sequencer Animation"): "命令行渲染序列编辑器动画",
        ("Operator", "Command Line Render Sequencer Animation"): "命令行渲染序列编辑器动画",
        (
            "*",
            "Automatically save the current file, close the Blender UI, and render the animation sequence in background command-line mode",
        ): "自动保存当前工程并关闭 Blender 界面，使用命令行在后台渲染动画序列",
    },
    "zh_CN": {
        ("*", "Command Line Render Animation"): "命令行渲染动画",
        ("Operator", "Command Line Render Animation"): "命令行渲染动画",
        ("*", "Command Line Render Sequencer Animation"): "命令行渲染序列编辑器动画",
        ("Operator", "Command Line Render Sequencer Animation"): "命令行渲染序列编辑器动画",
        (
            "*",
            "Automatically save the current file, close the Blender UI, and render the animation sequence in background command-line mode",
        ): "自动保存当前工程并关闭 Blender 界面，使用命令行在后台渲染动画序列",
    },
}


class RENDER_OT_swap_dimensions(Operator):
    bl_label = "Swap Dimensions"
    bl_idname = 'render.swap_dimensions'
    bl_description = "Flip X and Y resolutions"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        rd = context.scene.render
        rd.resolution_x, rd.resolution_y = (rd.resolution_y, rd.resolution_x)

        return {'FINISHED'}


class RENDER_OT_cli_render_animation(Operator):
    bl_label = "Command Line Render Animation"
    bl_idname = 'render.cli_render_animation'
    bl_description = (
        "Automatically save the current file, close the Blender UI, "
        "and render the animation sequence in background command-line mode"
    )

    use_sequencer_scene: BoolProperty(
        name="Use Sequencer Scene",
        description="Render the sequencer scene instead of the active scene",
        default=False,
        options={'SKIP_SAVE'},
    )
    quit_blender: BoolProperty(
        name="Close Blender UI",
        description="Close the current Blender UI after launching the background command-line render",
        default=True,
        options={'SKIP_SAVE'},
    )
    show_console: BoolProperty(
        name="Show Console Window",
        description="Open a command-line console window to display live background render progress",
        default=True,
        options={'SKIP_SAVE'},
    )
    wait_for_completion: BoolProperty(
        name="Wait for Completion",
        description="Wait for the background command-line render process to finish before returning",
        default=False,
        options={'HIDDEN', 'SKIP_SAVE'},
    )
    custom_blend_path: StringProperty(
        name="Custom Blend Path",
        description="Optional file path to save the .blend file before launching CLI render",
        default="",
        subtype='FILE_PATH',
        options={'HIDDEN', 'SKIP_SAVE'},
    )

    @staticmethod
    def _resolve_autosave_blend_path(target_scene, custom_path=""):
        if custom_path:
            return os.path.abspath(bpy.path.abspath(custom_path))
        if bpy.data.filepath:
            return os.path.abspath(bpy.data.filepath)

        # Fallback for unsaved files: try the scene render output folder, or tempdir.
        raw_out = target_scene.render.filepath or ""
        out_dir = ""
        if raw_out and not raw_out.startswith("//"):
            abs_out = os.path.abspath(bpy.path.abspath(raw_out))
            out_dir = abs_out if os.path.isdir(abs_out) else os.path.dirname(abs_out)
        if not out_dir:
            out_dir = bpy.app.tempdir or os.path.join(os.path.expanduser("~"), "Blender_CLI_Renders")

        os.makedirs(out_dir, exist_ok=True)
        clean_scene = bpy.path.clean_name(target_scene.name) or "Scene"
        return os.path.join(out_dir, f"autosave_cli_render_{clean_scene}.blend")

    def execute(self, context):
        seq_scene = getattr(context, "sequencer_scene", None)
        target_scene = seq_scene if (self.use_sequencer_scene and seq_scene) else context.scene
        if target_scene is None:
            if not bpy.data.scenes:
                self.report({'ERROR'}, "No scene available to render")
                return {'CANCELLED'}
            target_scene = bpy.data.scenes[0]

        blend_path = self._resolve_autosave_blend_path(target_scene, self.custom_blend_path)
        blend_dir = os.path.dirname(blend_path)
        if blend_dir:
            os.makedirs(blend_dir, exist_ok=True)

        # Ensure output filepath is valid so background CLI render saves frames to a known location.
        if not target_scene.render.filepath:
            target_scene.render.filepath = os.path.join(blend_dir, "frame_")

        # Step 1: Automatically save the .blend file.
        try:
            if bpy.data.filepath and os.path.abspath(bpy.data.filepath) == blend_path:
                bpy.ops.wm.save_mainfile(filepath=blend_path, check_existing=False)
            else:
                bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
        except Exception as ex:
            self.report({'ERROR'}, f"Failed to auto-save blend file '{blend_path}': {ex}")
            return {'CANCELLED'}

        # Step 2: Build the command-line background render command and helper script.
        blender_exe = os.path.abspath(bpy.app.binary_path)
        scene_name = target_scene.name
        frame_start = int(target_scene.frame_start)
        frame_end = int(target_scene.frame_end)
        frame_step = max(1, int(target_scene.frame_step))
        parent_pid = os.getpid()

        cmd_args = [
            blender_exe,
            "-b",
            blend_path,
            "-S",
            scene_name,
            "-s",
            str(frame_start),
            "-e",
            str(frame_end),
            "-j",
            str(frame_step),
            "-a",
        ]

        blend_stem = os.path.splitext(os.path.basename(blend_path))[0]
        bat_path = os.path.join(blend_dir, f"{blend_stem}_cli_render.bat")
        log_path = os.path.join(blend_dir, f"{blend_stem}_cli_render.log")

        if os.name == 'nt':
            wait_snippet = ""
            if self.quit_blender and not bpy.app.background and not self.wait_for_completion:
                wait_snippet = (
                    f'echo [Blender CLI Render] Waiting for Blender UI (PID {parent_pid}) to close... & '
                    f'powershell -NoProfile -Command "for ($i=0; $i -lt 15; $i++) {{ '
                    f'if (-not (Get-Process -Id {parent_pid} -ErrorAction SilentlyContinue)) {{ break }}; '
                    f'Start-Sleep -Milliseconds 200 }}" >nul 2>&1\n'
                )
            bat_content = (
                "@echo off\n"
                "chcp 65001 >nul\n"
                f"title Blender CLI Render - {blend_stem} [{scene_name}]\n"
                f"{wait_snippet}"
                f'echo [Blender CLI Render] Rendering "{blend_path}" (Scene: {scene_name}, Frames: {frame_start}..{frame_end}, Step: {frame_step})\n'
                f'"{blender_exe}" -b "{blend_path}" -S "{scene_name}" -s {frame_start} -e {frame_end} -j {frame_step} -a\n'
                "set EXIT_CODE=%ERRORLEVEL%\n"
                "echo.\n"
                "echo [Blender CLI Render] Finished with exit code %EXIT_CODE%.\n"
                "exit /b %EXIT_CODE%\n"
            )
            try:
                with open(bat_path, "w", encoding="utf-8") as f:
                    f.write(bat_content)
            except OSError:
                pass

        # Step 3: Spawn the detached background command-line render process.
        try:
            if os.name == 'nt' and self.show_console and not self.wait_for_completion and os.path.exists(bat_path):
                creationflags = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
                proc = subprocess.Popen(
                    ["cmd.exe", "/k" if not bpy.app.background else "/c", bat_path],
                    cwd=blend_dir or None,
                    creationflags=creationflags,
                    close_fds=True,
                )
            else:
                creationflags = (
                    (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
                    if os.name == 'nt'
                    else 0
                )
                log_fh = open(log_path, "w", encoding="utf-8")
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=blend_dir or None,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=creationflags,
                    close_fds=True,
                )
                if self.wait_for_completion:
                    ret = proc.wait()
                    log_fh.close()
                    if ret != 0:
                        self.report({'ERROR'}, f"CLI background render exited with code {ret}")
                        return {'CANCELLED'}
        except Exception as ex:
            self.report({'ERROR'}, f"Failed to launch CLI background render: {ex}")
            return {'CANCELLED'}

        self.report(
            {'INFO'},
            f"Auto-saved '{blend_path}' and launched CLI animation render (frames {frame_start}-{frame_end}).",
        )

        # Step 4: Close the Blender UI if requested.
        if self.quit_blender:
            bpy.ops.wm.quit_blender()

        return {'FINISHED'}


def register():
    try:
        bpy.app.translations.register(__name__, _CLI_RENDER_TRANSLATIONS)
    except ValueError:
        pass


def unregister():
    try:
        bpy.app.translations.unregister(__name__)
    except ValueError:
        pass


classes = (
    RENDER_OT_swap_dimensions,
    RENDER_OT_cli_render_animation,
)

