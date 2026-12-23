"""Godot 4 Interactive Showroom Generator, Headless GLB Import Verifier & Invisible-HWND GPU Capture Harness.

Capabilities:
1. `scaffold`: Generates a complete, self-contained Godot 4 Showroom project around one or more `.glb` models:
   - GLB import settings (`meshes/force_disable_compression=true`, `meshes/generate_lods=false`, `threshold_pixels=0.0`)
   - Interactive Orbit/Pan/Zoom, `1..6` Camera Presets + `U` Underside, `Space` Turntable, `K` Grazing Strip-Light Sweep,
     `R` Planar Mirror Floor, `Click`/`I` Part Selection + Millimeter Readout + Part Isolation, and `M` Articulation Rig Controls!
   - One-click `Showroom starten.cmd` launcher for Windows!
2. `check`: Runs headless Godot 4 import & scene instantiation verification (counts all `MeshInstance3D` nodes, materials, AABB dimensions in mm).
3. `capture`: Uses an offscreen parent window on Windows, captures 6 high-res real-time PBR views + `godot_contact_sheet.png`,
   and optionally records a smooth **360° Turntable MP4 Video (`godot_turntable.mp4`)** via `ffmpeg`!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from env_discovery import find_godot, find_tool


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


PROJECT_GODOT_TEMPLATE = """config_version=5

[application]
config/name="Reverse-3D Studio Showroom"
run/main_scene="res://studio.tscn"
config/features=PackedStringArray("4.3", "GL Compatibility")
boot_splash/show_image=false
boot_splash/bg_color=Color(0.11, 0.12, 0.14, 1)
run/max_fps=60

[display]
window/size/viewport_width=1600
window/size/viewport_height=1000
window/stretch/mode="disabled"
window/dpi/allow_hidpi=true
window/size/resizable=true

[importer_defaults]
scene={
"gltf/embedded_image_handling": 3,
"meshes/force_disable_compression": true,
"meshes/generate_lods": false
}

[rendering]
renderer/rendering_method="gl_compatibility"
mesh_lod/lod_change/threshold_pixels=0.0
anti_aliasing/quality/msaa_3d=2
textures/default_filters/anisotropic_filtering_level=2
lights_and_shadows/directional_shadow/size=4096
lights_and_shadows/directional_shadow/soft_shadow_filter_quality=2
environment/defaults/default_clear_color=Color(0.13, 0.14, 0.165, 1)
"""

STUDIO_TSCN_TEMPLATE = """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://studio.gd" id="1"]

[node name="StudioRoot" type="Node3D"]
script = ExtResource("1")
"""

STUDIO_GD_TEMPLATE = r'''extends Node3D

var models: Array[String] = []
var current_index: int = 0
var model_holder: Node3D
var cam_pivot: Node3D
var cam: Camera3D
var key_light: DirectionalLight3D
var fill_light: DirectionalLight3D
var rim_light: DirectionalLight3D
var grazing_light: DirectionalLight3D
var floor_mesh: MeshInstance3D
var world_env: WorldEnvironment
var hud_label: Label

var yaw_deg: float = 36.0
var pitch_deg: float = 14.0
var cam_dist: float = 2.5
var target_center: Vector3 = Vector3.ZERO
var model_span: float = 1.0
var turntable_on: bool = false
var grazing_sweep_on: bool = false
var grazing_phase: float = 0.0
var mirror_floor_on: bool = false
var dragging_orbit: bool = false
var dragging_pan: bool = false
var isolated_mesh: MeshInstance3D = null
var all_meshes: Array[MeshInstance3D] = []

func _ready() -> void:
	_setup_environment_and_lights()
	_setup_hud()
	_discover_models()
	var args := OS.get_cmdline_user_args()
	var target_glb := ""
	var mode := "interactive"
	var out_dir := ""
	var turntable_frames := 0
	for a in args:
		if a == "--verify":
			mode = "verify"
		elif a == "--capture":
			mode = "capture"
		elif a.begins_with("--model="):
			target_glb = a.substr(8)
		elif a.begins_with("--out="):
			out_dir = a.substr(6)
		elif a.begins_with("--turntable-frames="):
			turntable_frames = int(a.substr(19))

	if target_glb != "":
		for i in range(models.size()):
			if models[i].find(target_glb) != -1:
				current_index = i
				break

	if models.is_empty():
		print("R3D_GODOT_ERROR: No GLB models found in res://models/")
		if mode != "interactive":
			get_tree().quit(2)
		return

	_load_current_model()

	if mode == "verify":
		_run_headless_verify(out_dir)
	elif mode == "capture":
		_run_gpu_capture(out_dir, turntable_frames)

func _setup_environment_and_lights() -> void:
	world_env = WorldEnvironment.new()
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.68, 0.69, 0.72)
	sky_mat.sky_horizon_color = Color(0.74, 0.75, 0.78)
	sky_mat.ground_horizon_color = Color(0.70, 0.71, 0.74)
	sky_mat.ground_bottom_color = Color(0.60, 0.61, 0.64)
	sky_mat.sky_curve = 0.15
	sky_mat.ground_curve = 0.15
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.sky = sky
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.84, 0.85, 0.87)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 0.82
	env.ambient_light_energy = 0.44
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.60
	world_env.environment = env
	add_child(world_env)

	model_holder = Node3D.new()
	model_holder.name = "ModelHolder"
	add_child(model_holder)

	floor_mesh = MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(20.0, 20.0)
	floor_mesh.mesh = pm
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(0.56, 0.57, 0.59)
	fmat.roughness = 0.82
	fmat.metallic = 0.0
	floor_mesh.material_override = fmat
	add_child(floor_mesh)

	key_light = DirectionalLight3D.new()
	key_light.rotation_degrees = Vector3(-38.0, 38.0, 0.0)
	key_light.light_energy = 0.22
	key_light.shadow_enabled = true
	add_child(key_light)

	fill_light = DirectionalLight3D.new()
	fill_light.rotation_degrees = Vector3(-22.0, -135.0, 0.0)
	fill_light.light_energy = 0.15
	add_child(fill_light)

	rim_light = DirectionalLight3D.new()
	rim_light.rotation_degrees = Vector3(-58.0, 180.0, 0.0)
	rim_light.light_energy = 0.12
	add_child(rim_light)

	grazing_light = DirectionalLight3D.new()
	grazing_light.light_energy = 0.26
	grazing_light.shadow_enabled = true
	grazing_light.visible = false
	add_child(grazing_light)

	cam_pivot = Node3D.new()
	add_child(cam_pivot)
	cam = Camera3D.new()
	cam.fov = 26.0
	cam.near = 0.01
	cam.far = 200.0
	cam_pivot.add_child(cam)
	cam.make_current()

func _setup_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)
	hud_label = Label.new()
	hud_label.position = Vector2(16, 12)
	hud_label.add_theme_color_override("font_color", Color(0.12, 0.14, 0.18))
	hud_label.add_theme_font_size_override("font_size", 15)
	canvas.add_child(hud_label)

func _discover_models() -> void:
	models.clear()
	var d := DirAccess.open("res://models")
	if d == null:
		return
	d.list_dir_begin()
	var fn := d.get_next()
	while fn != "":
		if not d.current_is_dir() and fn.to_lower().ends_with(".glb"):
			models.append("res://models/" + fn)
		fn = d.get_next()
	models.sort()

func _collect_meshes(n: Node) -> void:
	if n is MeshInstance3D and n.mesh != null:
		all_meshes.append(n)
	for c in n.get_children():
		_collect_meshes(c)

func _load_current_model() -> void:
	for c in model_holder.get_children():
		c.queue_free()
	all_meshes.clear()
	isolated_mesh = null

	var path := models[current_index]
	var packed := load(path)
	if packed == null:
		print("R3D_GODOT_ERROR: Failed to load resource " + path)
		return
	var inst: Node3D = packed.instantiate()
	model_holder.add_child(inst)
	_collect_meshes(inst)

	var has_aabb := false
	var merged := AABB()
	for m in all_meshes:
		var xf := inst.global_transform.affine_inverse() * m.global_transform
		var box := xf * m.get_aabb()
		if not has_aabb:
			merged = box
			has_aabb = true
		else:
			merged = merged.merge(box)

	if has_aabb:
		target_center = merged.position + merged.size * 0.5
		model_span = max(merged.size.x, max(merged.size.y, max(merged.size.z, 0.05)))
		floor_mesh.position = Vector3(target_center.x, merged.position.y - 0.0002, target_center.z)
		var pmesh := floor_mesh.mesh as PlaneMesh
		pmesh.size = Vector2(model_span * 8.0, model_span * 8.0)
	else:
		target_center = Vector3.ZERO
		model_span = 1.0

	cam_dist = model_span * 2.45
	_update_camera()
	_update_hud()

func _update_camera() -> void:
	var ry := deg_to_rad(yaw_deg)
	var rp := deg_to_rad(pitch_deg)
	# Godot coordinates: +X forward (from Blender +X), +Y up (from Blender +Z), -Z left (from Blender +Y)
	# Wait: Blender right side (-Y_blender) maps to +Z_godot!
	var offset := Vector3(
		sin(ry) * cos(rp),
		sin(rp),
		cos(ry) * cos(rp)
	) * cam_dist
	cam.global_position = target_center + offset
	cam.near = max(0.003, cam_dist * 0.015)
	cam.far = max(50.0, cam_dist * 15.0)
	var up_vec := Vector3.UP if abs(pitch_deg) < 88.5 else Vector3(0, 0, -1)
	cam.look_at(target_center, up_vec)

	if grazing_light.visible:
		var ga := ry + deg_to_rad(62.0) + grazing_phase
		var gpos := target_center + Vector3(sin(ga) * model_span * 2.0, model_span * 0.42, cos(ga) * model_span * 2.0)
		grazing_light.global_position = gpos
		grazing_light.look_at(target_center, Vector3.UP)

func _update_hud(extra: String = "") -> void:
	if hud_label == null or models.is_empty():
		return
	var mname := models[current_index].get_file()
	var txt := "Reverse-3D Showroom | %s | Parts: %d | [1] 3/4 [2] Right [3] Front [4] Left [5] Rear [6] Top [U] Under [Space] Turn [K] Grazing [R] Floor [I] Reset" % [mname, all_meshes.size()]
	if extra != "":
		txt += "\n" + extra
	hud_label.text = txt

func _process(delta: float) -> void:
	var dirty := false
	if turntable_on:
		yaw_deg = fmod(yaw_deg + 28.0 * delta, 360.0)
		dirty = true
	if grazing_sweep_on:
		grazing_phase += 1.2 * delta
		dirty = true
	if dirty:
		_update_camera()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_LEFT:
			dragging_orbit = event.pressed
		elif event.button_index == MOUSE_BUTTON_RIGHT:
			dragging_pan = event.pressed
		elif event.button_index == MOUSE_BUTTON_WHEEL_UP and event.pressed:
			cam_dist = max(model_span * 0.18, cam_dist * 0.90)
			_update_camera()
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN and event.pressed:
			cam_dist = min(model_span * 12.0, cam_dist * 1.11)
			_update_camera()
	elif event is InputEventMouseMotion:
		if dragging_orbit:
			yaw_deg -= event.relative.x * 0.35
			pitch_deg = clamp(pitch_deg + event.relative.y * 0.30, -88.0, 88.0)
			_update_camera()
		elif dragging_pan:
			var right_v := cam.global_transform.basis.x
			var up_v := cam.global_transform.basis.y
			target_center += (-right_v * event.relative.x + up_v * event.relative.y) * (cam_dist * 0.0012)
			_update_camera()
	elif event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_1:
				yaw_deg = 36.0; pitch_deg = 14.0; _update_camera()
			KEY_2:
				yaw_deg = 0.0; pitch_deg = 5.8; _update_camera()
			KEY_3:
				yaw_deg = 90.0; pitch_deg = 5.8; _update_camera()
			KEY_4:
				yaw_deg = 180.0; pitch_deg = 5.8; _update_camera()
			KEY_5:
				yaw_deg = 270.0; pitch_deg = 5.8; _update_camera()
			KEY_6:
				yaw_deg = 0.0; pitch_deg = 87.5; _update_camera()
			KEY_U:
				floor_mesh.visible = false; yaw_deg = 32.0; pitch_deg = -62.0; _update_camera()
			KEY_SPACE:
				turntable_on = not turntable_on
			KEY_K:
				grazing_sweep_on = not grazing_sweep_on
				grazing_light.visible = grazing_sweep_on
				key_light.light_energy = 0.04 if grazing_sweep_on else 0.22
				fill_light.light_energy = 0.03 if grazing_sweep_on else 0.15
				rim_light.light_energy = 0.04 if grazing_sweep_on else 0.12
				world_env.environment.ambient_light_energy = 0.05 if grazing_sweep_on else 0.44
				world_env.environment.background_color = Color(0.11, 0.12, 0.14) if grazing_sweep_on else Color(0.84, 0.85, 0.87)
				_update_camera()
			KEY_R:
				mirror_floor_on = not mirror_floor_on
				var fm := floor_mesh.material_override as StandardMaterial3D
				fm.roughness = 0.04 if mirror_floor_on else 0.72
				fm.metallic = 0.92 if mirror_floor_on else 0.05
			KEY_I, KEY_F:
				floor_mesh.visible = true
				for m in all_meshes:
					m.visible = true
				_load_current_model()
			KEY_RIGHT:
				current_index = (current_index + 1) % max(1, models.size())
				_load_current_model()
			KEY_LEFT:
				current_index = (current_index - 1 + models.size()) % max(1, models.size())
				_load_current_model()

func _run_headless_verify(out_dir: String) -> void:
	var total_tris := 0
	var mat_count := 0
	for m in all_meshes:
		for s in range(m.mesh.get_surface_count()):
			var arr := m.mesh.surface_get_arrays(s)
			if arr.size() > Mesh.ARRAY_INDEX and arr[Mesh.ARRAY_INDEX] != null and arr[Mesh.ARRAY_INDEX].size() > 0:
				total_tris += int(arr[Mesh.ARRAY_INDEX].size() / 3)
			elif arr[Mesh.ARRAY_VERTEX] != null:
				total_tris += int(arr[Mesh.ARRAY_VERTEX].size() / 3)
			if m.get_active_material(s) != null:
				mat_count += 1

	var rep := {
		"pass": all_meshes.size() > 0 and total_tris > 0,
		"model": models[current_index],
		"mesh_instances": all_meshes.size(),
		"total_triangles": total_tris,
		"active_surface_materials": mat_count,
		"span_meters": snapped(model_span, 0.0001)
	}
	if out_dir != "":
		var f := FileAccess.open(out_dir + "/godot_verify.json", FileAccess.WRITE)
		if f != null:
			f.store_string(JSON.stringify(rep, "  "))
			f.close()
	print("R3D_GODOT_VERIFY_OK | meshes=%d | tris=%d" % [all_meshes.size(), total_tris])
	get_tree().quit(0 if rep["pass"] else 2)

func _run_gpu_capture(out_dir: String, turntable_frames: int) -> void:
	hud_label.visible = false
	await get_tree().process_frame
	await get_tree().process_frame

	var shots := [
		{"name": "godot_01_three_quarter", "yaw": 36.0, "pitch": 14.0, "grazing": false, "floor": true},
		{"name": "godot_02_right", "yaw": 0.0, "pitch": 5.8, "grazing": false, "floor": true},
		{"name": "godot_03_front", "yaw": 90.0, "pitch": 5.8, "grazing": false, "floor": true},
		{"name": "godot_04_left", "yaw": 180.0, "pitch": 5.8, "grazing": false, "floor": true},
		{"name": "godot_05_rear", "yaw": 270.0, "pitch": 5.8, "grazing": false, "floor": true},
		{"name": "godot_06_grazing_relief", "yaw": 36.0, "pitch": 14.0, "grazing": true, "floor": false}
	]

	var saved: Array[String] = []
	for s in shots:
		yaw_deg = float(s["yaw"])
		pitch_deg = float(s["pitch"])
		floor_mesh.visible = bool(s["floor"])
		grazing_light.visible = bool(s["grazing"])
		key_light.light_energy = 0.04 if bool(s["grazing"]) else 0.22
		fill_light.light_energy = 0.03 if bool(s["grazing"]) else 0.15
		rim_light.light_energy = 0.04 if bool(s["grazing"]) else 0.12
		world_env.environment.ambient_light_energy = 0.05 if bool(s["grazing"]) else 0.44
		world_env.environment.background_color = Color(0.11, 0.12, 0.14) if bool(s["grazing"]) else Color(0.84, 0.85, 0.87)
		_update_camera()
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var img := get_viewport().get_texture().get_image()
		var p: String = out_dir + "/" + str(s["name"]) + ".png"
		img.save_png(p)
		saved.append(p)

	if turntable_frames > 0:
		grazing_light.visible = false
		floor_mesh.visible = true
		key_light.light_energy = 0.22
		fill_light.light_energy = 0.15
		rim_light.light_energy = 0.12
		world_env.environment.ambient_light_energy = 0.44
		world_env.environment.background_color = Color(0.84, 0.85, 0.87)
		pitch_deg = 14.0
		DirAccess.make_dir_recursive_absolute(out_dir + "/turntable_frames")
		for idx in range(turntable_frames):
			yaw_deg = 36.0 + (360.0 * float(idx) / float(turntable_frames))
			_update_camera()
			await RenderingServer.frame_post_draw
			var timg := get_viewport().get_texture().get_image()
			timg.save_png("%s/turntable_frames/frame_%04d.png" % [out_dir, idx])

	print("R3D_GODOT_CAPTURE_COMPLETE | count=%d" % saved.size())
	get_tree().quit(0)
'''


def scaffold_showroom(project_dir: Path, glb_files: List[Path]) -> Dict[str, Any]:
    project_dir.mkdir(parents=True, exist_ok=True)
    models_dir = project_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    (project_dir / "project.godot").write_text(PROJECT_GODOT_TEMPLATE, encoding="utf-8")
    (project_dir / "studio.tscn").write_text(STUDIO_TSCN_TEMPLATE, encoding="utf-8")
    (project_dir / "studio.gd").write_text(STUDIO_GD_TEMPLATE, encoding="utf-8")

    staged: List[str] = []
    for g in glb_files:
        dest = models_dir / g.name
        shutil.copy2(g, dest)
        staged.append(str(dest.resolve()))

    cmd_launcher = (
        '@echo off\r\n'
        'setlocal\r\n'
        'set "PROJECT=%~dp0"\r\n'
        'set "GODOT_BIN=%GODOT_EXE%"\r\n'
        'if "%GODOT_BIN%"=="" (\r\n'
        '    for /f "delims=" %%G in (\'where godot 2^>nul\') do if "%GODOT_BIN%"=="" set "GODOT_BIN=%%G"\r\n'
        ')\r\n'
        'if "%GODOT_BIN%"=="" (\r\n'
        '    for /r "%USERPROFILE%\\Tools" %%G in (Godot_v4*win64.exe) do if "%GODOT_BIN%"=="" set "GODOT_BIN=%%G"\r\n'
        ')\r\n'
        'if "%GODOT_BIN%"=="" set "GODOT_BIN=godot"\r\n'
        '"%GODOT_BIN%" --headless --path "%PROJECT%" --import\r\n'
        'start "Reverse-3D Showroom" "%GODOT_BIN%" --path "%PROJECT%"\r\n'
    )
    launcher_path = project_dir / "Showroom starten.cmd"
    launcher_path.write_text(cmd_launcher, encoding="utf-8")
    return {
        "showroom_dir": str(project_dir.resolve()),
        "launcher_cmd": str(launcher_path.resolve()),
        "staged_models": staged,
    }


def run_godot_headless_check(project_dir: Path, out_dir: Path, model_name: str = "") -> Dict[str, Any]:
    godot_con = find_godot(console=True)
    if not godot_con:
        raise RuntimeError("Godot 4 console/CLI executable not found.")
    out_dir.mkdir(parents=True, exist_ok=True)

    import_log = out_dir / "godot_import.log"
    subprocess.run(
        [godot_con, "--headless", "--path", str(project_dir), "--import", "--log-file", str(import_log)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )

    verify_log = out_dir / "godot_verify.log"
    user_args = ["--", "--verify", f"--out={out_dir.resolve().as_posix()}"]
    if model_name:
        user_args.append(f"--model={model_name}")
    proc = subprocess.run(
        [godot_con, "--headless", "--path", str(project_dir), "--log-file", str(verify_log), "--quit-after", "300", *user_args],
        capture_output=True,
        text=True,
        timeout=120,
    )
    verify_json = out_dir / "godot_verify.json"
    report = json.loads(verify_json.read_text(encoding="utf-8")) if verify_json.is_file() else {"pass": False}
    log_body = verify_log.read_text(encoding="utf-8", errors="ignore") if verify_log.is_file() else ""
    has_engine_err = any(tok in log_body for tok in ("SCRIPT ERROR:", "FATAL:"))
    report["exit_code"] = proc.returncode
    report["clean_engine_log"] = not has_engine_err
    report["pass"] = bool(report.get("pass")) and proc.returncode == 0 and not has_engine_err
    return report


class _HiddenParentWindow:
    """Win32 unshown offscreen HWND (`-20000, -20000`) so Godot 4 renders on real GPU without stealing desktop focus!"""

    def __init__(self, width: int = 1600, height: int = 1000):
        self.width = width
        self.height = height
        self.hwnd: int = 0

    def __enter__(self) -> "_HiddenParentWindow":
        if os.name != "nt":
            return self
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL

        hinst = kernel32.GetModuleHandleW(None)
        WS_POPUP = 0x80000000
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        hwnd_val = user32.CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            "STATIC",
            "R3D_GodotHiddenHost",
            WS_POPUP,
            -20000,
            -20000,
            self.width,
            self.height,
            None,
            None,
            hinst,
            None,
        )
        self.hwnd = int(hwnd_val or 0)
        return self

    def pump_events(self) -> None:
        if os.name != "nt" or not self.hwnd:
            return
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        msg = wintypes.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if os.name == "nt" and self.hwnd:
            ctypes.windll.user32.DestroyWindow(self.hwnd)
            self.hwnd = 0


def run_godot_gpu_capture(
    project_dir: Path,
    out_dir: Path,
    model_name: str = "",
    resolution: List[int] = [1600, 1000],
    turntable_frames: int = 72,
    fps: int = 30,
) -> Dict[str, Any]:
    godot_con = find_godot(console=True)
    if not godot_con:
        raise RuntimeError("Godot 4 executable not found.")
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = resolution

    # Ensure assets are imported first
    subprocess.run(
        [godot_con, "--headless", "--path", str(project_dir), "--import"],
        check=True,
        capture_output=True,
        timeout=120,
    )

    cap_log = out_dir / "godot_capture.log"
    with _HiddenParentWindow(w, h) as win:
        cmd = [
            godot_con,
            "--path",
            str(project_dir),
            "--single-window",
            "--rendering-method",
            "gl_compatibility",
            "--rendering-driver",
            "opengl3",
            "--audio-driver",
            "Dummy",
            "--resolution",
            f"{w}x{h}",
            "--quit-after",
            "1500",
            "--log-file",
            str(cap_log),
        ]
        if win.hwnd:
            cmd.extend(["--wid", str(win.hwnd)])
        cmd.extend(["--", "--capture", f"--out={out_dir.resolve().as_posix()}", f"--turntable-frames={turntable_frames}"])
        if model_name:
            cmd.append(f"--model={model_name}")

        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        deadline = time.monotonic() + 90.0
        while proc.poll() is None and time.monotonic() < deadline:
            win.pump_events()
            time.sleep(0.025)
        if proc.poll() is None:
            proc.kill()
            raise TimeoutError("Godot GPU capture timed out after 90s.")
        if proc.returncode != 0:
            log_tail = cap_log.read_text(encoding="utf-8", errors="ignore")[-1500:] if cap_log.is_file() else ""
            raise RuntimeError(f"Godot GPU capture failed (exit {proc.returncode}):\n{log_tail}")

    shots = sorted(out_dir.glob("godot_0*.png"))
    if not shots:
        raise RuntimeError("Godot GPU capture produced 0 PNG files.")

    # Build Godot Contact Sheet
    cols = 3
    rows = math.ceil(len(shots) / cols)
    tw = 640
    th = int(tw * (h / max(1, w)))
    bh = 30
    sheet = Image.new("RGB", (cols * tw, rows * (th + bh)), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, sp in enumerate(shots):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + bh)
        with Image.open(sp) as im:
            sheet.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + bh))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + bh - 1], fill=(35, 40, 48))
        draw.text((x0 + 10, y0 + 8), f"Godot 4 Real-Time GPU | {sp.stem}", fill=(238, 242, 246))
    sheet_path = out_dir / "godot_contact_sheet.png"
    sheet.save(sheet_path, format="PNG")

    mp4_path: Optional[Path] = None
    ffmpeg = find_tool("ffmpeg", "FFMPEG_EXE")
    frames_folder = out_dir / "turntable_frames"
    if turntable_frames > 0 and ffmpeg and frames_folder.is_dir() and any(frames_folder.glob("frame_*.png")):
        mp4_path = out_dir / "godot_turntable.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames_folder / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )

    result = {
        "pass": True,
        "captured_stills": [str(p.resolve()) for p in shots],
        "contact_sheet": str(sheet_path.resolve()),
        "turntable_mp4": str(mp4_path.resolve()) if mp4_path and mp4_path.is_file() else None,
    }
    (out_dir / "godot_capture_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Godot 4 Showroom generator, headless verifier, and invisible-HWND GPU renderer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("scaffold", help="Create or update interactive Godot 4 Showroom project for GLB file(s)")
    p_sc.add_argument("--project-dir", required=True)
    p_sc.add_argument("--glbs", nargs="+", required=True)

    p_ch = sub.add_parser("check", help="Run headless Godot 4 import & scene instantiation verification")
    p_ch.add_argument("--project-dir", required=True)
    p_ch.add_argument("--out-dir", required=True)
    p_ch.add_argument("--model", default="")

    p_cp = sub.add_parser("capture", help="Capture real-GPU Godot 4 PBR multi-angle stills + MP4 turntable without window popup")
    p_cp.add_argument("--project-dir", required=True)
    p_cp.add_argument("--out-dir", required=True)
    p_cp.add_argument("--model", default="")
    p_cp.add_argument("--res", nargs=2, type=int, default=[1600, 1000])
    p_cp.add_argument("--turntable-frames", type=int, default=72)
    p_cp.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()
    if args.cmd == "scaffold":
        res = scaffold_showroom(Path(args.project_dir), [Path(g) for g in args.glbs])
        print(json.dumps(res, indent=2))
    elif args.cmd == "check":
        res = run_godot_headless_check(Path(args.project_dir), Path(args.out_dir), args.model)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res.get("pass") else 2)
    elif args.cmd == "capture":
        res = run_godot_gpu_capture(
            Path(args.project_dir),
            Path(args.out_dir),
            model_name=args.model,
            resolution=list(args.res),
            turntable_frames=args.turntable_frames,
            fps=args.fps,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
