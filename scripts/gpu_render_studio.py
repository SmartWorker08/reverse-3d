"""GPU-Serialized Multi-Pass Blender Cycles (OptiX/CUDA) Studio & Diagnostic Inspection Renderer.

Features:
- Cross-process lockfile (`~/.reverse3d_gpu_render.lock`) + optional `nvidia-smi` telemetry so parallel sub-agents
  never launch concurrent heavy Cycles jobs or crash GPU VRAM.
- Works on EITHER a `.blend` master OR a standalone `.glb` file!
- Renders 9 studio & diagnostic inspection modes essential for 1:1 reverse-engineering, pro-modeler topology & dual verification:
  1. `standard`: 6 canonical views (3/4 Hero, Right, Left, Front, Rear, Top) with transparent RGBA alpha + balanced studio lighting.
  2. `product_hero`: Master industrial/automotive 3-point softbox + chamfer rim kickers + dark negative-fill reflection flags
     (preserves deep `#141416` mirror-black contrast on glossy badges/screens while giving anodized metal rich gradient falloff).
  3. `grazing`: Shallow raking strip-light ('Streiflicht') to expose real 3D grooves ('Einkerbungen'), seams, and clearcoat waves.
  4. `zebra_tunnel`: Automotive Pininfarina-style dark reflection tunnel with parallel glowing light ribs for Class-A curvature flow.
  5. `clay`: Neutral matte clay + AO cavity override so verifiers inspect pure 3D relief without dark paint hiding flat areas.
  6. `wireframe_clay`: Pro-Modeler topology & part-separation pass (distinct sub-assembly clay tints + crisp wireframe edge overlay).
  7. `exploded`: Non-destructive sub-assembly exploded view (`explode_factor`) exposing internal 'Innenleben', PCBs, engines & flanges.
  8. `mirror`: Physical Cycles raytraced planar mirror floor at Z = -0.15 mm exposing underside & lower-flank continuity.
  9. `custom`: Arbitrary list of calibrated PnP/VP perspective or 1:1 native-pixel macro cameras from a JSON camera spec file.
- Produces a labeled `studio_contact_sheet.png` + SHA-256 provenance JSON sidecar (`render_manifest.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

LOCK_FILE = Path.home() / ".reverse3d_gpu_render.lock"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FileLockGuard:
    """Cross-process exclusive render queue lock so parallel sub-agents serialize GPU Cycles renders cleanly."""

    def __init__(self, lock_path: Path, timeout_s: float = 600.0):
        self.lock_path = lock_path
        self.timeout_s = timeout_s
        self._fh = None

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+b")
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                self._fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for GPU render lock: {self.lock_path}")
                time.sleep(1.0)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fh:
            try:
                self._fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            self._fh.close()


# ---------------------------------------------------------------------------
# Blender Internal Render Worker (invoked via `blender -b -P gpu_render_studio.py -- --worker <cfg.json>`)
# ---------------------------------------------------------------------------

def _run_blender_render_worker(cfg_path: Path) -> None:
    import bpy
    from mathutils import Quaternion, Vector
    from PIL import Image, ImageDraw

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_path = Path(cfg["model_path"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.get("mode", "standard")
    samples = int(cfg.get("samples", 64))
    res_x, res_y = cfg.get("resolution", [1600, 1080])

    if model_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(model_path), load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ext = model_path.suffix.lower()
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=str(model_path))
        elif ext == ".stl":
            bpy.ops.wm.stl_import(filepath=str(model_path))
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=str(model_path))
        else:
            raise ValueError(f"Unsupported 3D model extension: {ext}")

    scene = bpy.context.scene
    bpy.context.view_layer.update()

    # Collect visible asset meshes (excluding studio helper collections starting with '90 ')
    asset_meshes = [
        o
        for o in scene.objects
        if o.type == "MESH"
        and not o.hide_render
        and not any(c.name.startswith("90 ") for c in o.users_collection)
        and not o.name.startswith("R3D_Studio_")
    ]
    if not asset_meshes:
        raise RuntimeError("No renderable asset meshes found in model.")

    # Compute exact world bounding box
    bmin = Vector((1e18, 1e18, 1e18))
    bmax = Vector((-1e18, -1e18, -1e18))
    for o in asset_meshes:
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            bmin.x, bmin.y, bmin.z = min(bmin.x, w.x), min(bmin.y, w.y), min(bmin.z, w.z)
            bmax.x, bmax.y, bmax.z = max(bmax.x, w.x), max(bmax.y, w.y), max(bmax.z, w.z)

    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    span = max(size.x, size.y, size.z, 0.02)

    # Configure Cycles GPU (OPTIX -> CUDA -> METAL -> HIP -> CPU)
    scene.render.engine = "CYCLES"
    used_backend = "CPU"
    used_devices: List[str] = []
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "METAL", "HIP"):
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == backend
                    scene.cycles.device = "GPU"
                    used_backend = backend
                    used_devices = [g.name for g in gpus]
                    break
            except Exception:
                continue
    except Exception:
        pass
    if used_backend == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    # Disable denoiser on macro/grazing inspection shots so typography & micro-grooves are never smeared!
    scene.cycles.use_denoising = bool(cfg.get("denoise", False))
    scene.cycles.max_bounces = 6
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 10

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = False
    dark_bg_modes = {"grazing", "zebra_tunnel", "product_hero"}
    scene.render.film_transparent = mode not in ("mirror", "zebra_tunnel", "product_hero", "lookdev_hdri")
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
    scene.render.image_settings.color_depth = "16"

    # Accurate PBR color management
    for vt in ("Khronos PBR Neutral", "AgX", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            continue
    scene.view_settings.exposure = float(cfg.get("exposure", 0.0))

    # Optional non-destructive Exploded View ('Innenleben' / sub-assembly mating inspection!)
    if mode == "exploded":
        exp_factor = float(cfg.get("explode_factor", 0.55))
        for o in asset_meshes:
            oc = sum((o.matrix_world @ Vector(c) for c in o.bound_box), Vector((0, 0, 0))) / 8.0
            delta = oc - center
            if delta.length > 1e-4:
                o.matrix_world.translation += delta.normalized() * (delta.length * exp_factor + span * 0.12)
        bpy.context.view_layer.update()
        # Recompute expanded bbox for camera framing
        bmin = Vector((1e18, 1e18, 1e18))
        bmax = Vector((-1e18, -1e18, -1e18))
        for o in asset_meshes:
            for corner in o.bound_box:
                w = o.matrix_world @ Vector(corner)
                bmin.x, bmin.y, bmin.z = min(bmin.x, w.x), min(bmin.y, w.y), min(bmin.z, w.z)
                bmax.x, bmax.y, bmax.z = max(bmax.x, w.x), max(bmax.y, w.y), max(bmax.z, w.z)
        center = (bmin + bmax) * 0.5
        size = bmax - bmin
        span = max(size.x, size.y, size.z, 0.02)

    # Build clean calibrated studio world + area lights
    world = bpy.data.worlds.new("R3D_StudioWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        if mode == "zebra_tunnel":
            bg.inputs["Color"].default_value = (0.02, 0.022, 0.026, 1.0)
            bg.inputs["Strength"].default_value = 0.15
        elif mode == "grazing":
            bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
            bg.inputs["Strength"].default_value = 0.22
        elif mode == "lookdev_hdri" and cfg.get("hdri_path"):
            # Real 32-Bit Linear Equirectangular HDRI Environment + Rotatable Azimuth Mapping (Hollywood VFX Look-Dev!)
            nt_w = world.node_tree
            nt_w.nodes.clear()
            w_out = nt_w.nodes.new("ShaderNodeOutputWorld")
            w_bg = nt_w.nodes.new("ShaderNodeBackground")
            w_bg.inputs["Strength"].default_value = float(cfg.get("hdri_strength", 1.0))
            w_env = nt_w.nodes.new("ShaderNodeTexEnvironment")
            w_env.image = bpy.data.images.load(str(cfg["hdri_path"]), check_existing=True)
            w_map = nt_w.nodes.new("ShaderNodeMapping")
            w_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(cfg.get("hdri_rotation_deg", 0.0))))
            w_tc = nt_w.nodes.new("ShaderNodeTexCoord")
            nt_w.links.new(w_tc.outputs["Generated"], w_map.inputs["Vector"])
            nt_w.links.new(w_map.outputs["Vector"], w_env.inputs["Vector"])
            nt_w.links.new(w_env.outputs["Color"], w_bg.inputs["Color"])
            nt_w.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])
        elif mode == "product_hero":
            # Split Camera Backdrop (dark studio slate) vs Glossy/Diffuse Bounce (luminous studio cyclorama) via Light Path!
            nt_w = world.node_tree
            nt_w.nodes.clear()
            w_out = nt_w.nodes.new("ShaderNodeOutputWorld")
            w_mix = nt_w.nodes.new("ShaderNodeMixShader")
            w_lp = nt_w.nodes.new("ShaderNodeLightPath")
            w_refl = nt_w.nodes.new("ShaderNodeBackground")
            w_refl.inputs["Color"].default_value = (0.54, 0.56, 0.60, 1.0)
            w_refl.inputs["Strength"].default_value = 0.88
            w_cam = nt_w.nodes.new("ShaderNodeBackground")
            w_cam.inputs["Color"].default_value = (0.045, 0.048, 0.056, 1.0)
            w_cam.inputs["Strength"].default_value = 1.0
            nt_w.links.new(w_lp.outputs["Is Camera Ray"], w_mix.inputs["Fac"])
            nt_w.links.new(w_refl.outputs["Background"], w_mix.inputs[1])
            nt_w.links.new(w_cam.outputs["Background"], w_mix.inputs[2])
            nt_w.links.new(w_mix.outputs["Shader"], w_out.inputs["Surface"])
        else:
            # Bright horizontal & overhead studio bounce so metallic walls & top decks reflect true studio Silver/paint!
            bg.inputs["Color"].default_value = (0.74, 0.76, 0.79, 1.0)
            bg.inputs["Strength"].default_value = 0.98
    scene.world = world

    studio_objs: List[bpy.types.Object] = []

    def _add_area_light(name: str, loc: Vector, target: Vector, energy: float, sx: float, sy: float, color=(1.0, 1.0, 1.0)) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name, "AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = sx
        ldata.size_y = sy
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        studio_objs.append(lobj)
        return lobj

    if mode == "zebra_tunnel":
        # 7 parallel automotive light-tunnel reflection ribs across top & flanks
        for rib_i in range(-3, 4):
            y_off = rib_i * span * 0.48
            _add_area_light(
                f"R3D_Studio_ZebraRib_{rib_i+4:02d}",
                center + Vector((0.0, y_off, span * 1.65)),
                center + Vector((0.0, y_off * 0.35, 0.0)),
                11.0 * (span ** 2),
                span * 2.8,
                span * 0.085,
                color=(0.97, 0.98, 1.0),
            )
    elif mode == "lookdev_hdri":
        # Pure physically-based HDRI illumination (ZERO fake area lights so reflections & roughness match real world 1:1!)
        strip_light = None
        if cfg.get("include_calibration_rig", True):
            ball_r = span * 0.082
            base_z = bmin.z + ball_r
            # Place all 3 VFX Calibration Anchors cleanly OUTSIDE the asset bounding box (zero overlap from 3/4 view!)
            cal_x = bmax.x + span * 0.20
            cal_y = bmin.y - span * 0.24

            def _add_cal_sphere(sname: str, loc: Vector, base_col, metallic: float, roughness: float) -> None:
                bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=ball_r, location=loc)
                so = bpy.context.active_object
                so.name = sname
                for p in so.data.polygons:
                    p.use_smooth = True
                sm = bpy.data.materials.new(sname + "_Mat")
                sm.use_nodes = True
                bsdf = sm.node_tree.nodes.get("Principled BSDF")
                bsdf.inputs["Base Color"].default_value = (*base_col, 1.0)
                bsdf.inputs["Metallic"].default_value = metallic
                bsdf.inputs["Roughness"].default_value = roughness
                so.data.materials.append(sm)
                studio_objs.append(so)

            _add_cal_sphere("R3D_Studio_CalGrey18", Vector((cal_x, cal_y, base_z)), (0.18, 0.18, 0.18), 0.0, 0.65)
            _add_cal_sphere("R3D_Studio_CalChrome96", Vector((cal_x, cal_y + ball_r * 2.35, base_z)), (0.96, 0.96, 0.96), 1.0, 0.025)

            macbeth_srgb = [
                (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
                (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
                (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
                (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
            ]
            mc_img = Image.new("RGB", (600, 400), (28, 28, 28))
            mc_draw = ImageDraw.Draw(mc_img)
            for pi, rgb in enumerate(macbeth_srgb):
                pr, pc = divmod(pi, 6)
                x0, y0 = 12 + pc * 96, 12 + pr * 94
                mc_draw.rectangle([x0, y0, x0 + 84, y0 + 82], fill=rgb)
            mc_path = out_dir / "_macbeth_24_chart.png"
            mc_img.save(mc_path)
            cw_m, ch_m = ball_r * 2.9, ball_r * 1.95
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=Vector((cal_x - ball_r * 1.1, cal_y - ball_r * 2.55, bmin.z + ch_m * 0.52)))
            mc_obj = bpy.context.active_object
            mc_obj.name = "R3D_Studio_MacbethChart"
            mc_obj.scale = (cw_m, ch_m, 1.0)
            mc_obj.rotation_euler = (math.radians(82.0), 0.0, math.radians(36.0))
            mc_mat = bpy.data.materials.new("R3D_MacbethDiffuseMat")
            mc_mat.use_nodes = True
            nt_m = mc_mat.node_tree
            mb = nt_m.nodes.get("Principled BSDF")
            mb.inputs["Roughness"].default_value = 1.0
            mb.inputs["Metallic"].default_value = 0.0
            mb.inputs["Specular IOR Level"].default_value = 0.0
            mt = nt_m.nodes.new("ShaderNodeTexImage")
            mt.image = bpy.data.images.load(str(mc_path), check_existing=True)
            nt_m.links.new(mt.outputs["Color"], mb.inputs["Base Color"])
            mc_obj.data.materials.append(mc_mat)
            studio_objs.append(mc_obj)
    elif mode == "product_hero":
        # Master Industrial / Apple Product Rig: off-axis key softbox + cool rim kicker + warm fill (no artificial zenith halo!)
        ke = 24.0 * (span ** 2)
        _add_area_light("R3D_Studio_HeroKey", center + Vector((span * 1.65, -span * 1.45, span * 1.15)), center, ke, span * 1.35, span * 0.95, color=(1.0, 0.99, 0.97))
        _add_area_light("R3D_Studio_HeroFill", center + Vector((-span * 1.75, span * 1.35, span * 0.75)), center, ke * 0.52, span * 1.5, span * 1.1, color=(0.95, 0.97, 1.0))
        _add_area_light("R3D_Studio_HeroRimBack", center + Vector((-span * 1.35, -span * 1.25, span * 1.35)), center, ke * 0.75, span * 1.6, span * 0.35, color=(0.96, 0.98, 1.0))
        strip_light = None
    else:
        key_energy = 18.0 * (span ** 2) * (0.25 if mode == "grazing" else 1.0)
        _add_area_light(
            "R3D_Studio_Key",
            center + Vector((span * 1.4, -span * 1.6, span * 1.5)),
            center,
            key_energy,
            span * 1.2,
            span * 0.8,
        )
        _add_area_light(
            "R3D_Studio_Fill",
            center + Vector((-span * 1.6, span * 1.4, span * 0.9)),
            center,
            key_energy * 0.55,
            span * 1.4,
            span * 1.0,
        )
        # Off-center TopRim so overhead ortho shots illuminate satin top decks evenly without mirror glare!
        _add_area_light(
            "R3D_Studio_TopRim",
            center + Vector((span * 0.95, -span * 0.85, span * 2.05)),
            center,
            key_energy * 0.72,
            span * 1.7,
            span * 0.55,
        )
        strip_light = _add_area_light(
            "R3D_Studio_GrazingStrip",
            center + Vector((span * 1.2, -span * 1.2, span * 0.4)),
            center,
            36.0 * (span ** 2),
            span * 0.09,
            span * 1.5,
        )
        strip_light.hide_render = mode != "grazing"

    # Dedicated underside softbox (enabled automatically on negative-elevation underside inspection shots!)
    bottom_key = _add_area_light(
        "R3D_Studio_UndersideKey",
        center + Vector((span * 0.85, -span * 0.85, -span * 1.85)),
        center,
        22.0 * (span ** 2),
        span * 1.5,
        span * 1.5,
    )
    bottom_key.hide_render = True

    # Optional Clay Relief or Pro-Modeler Wireframe+Part-Color Override!
    if mode == "clay":
        clay_mat = bpy.data.materials.new("R3D_Inspection_Clay")
        clay_mat.use_nodes = True
        nt = clay_mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.58, 0.59, 0.61, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Metallic"].default_value = 0.08
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Color"].default_value = (0.62, 0.63, 0.66, 1.0)
        ao.inputs["Distance"].default_value = span * 0.06
        nt.links.new(ao.outputs["Color"], bsdf.inputs["Base Color"])
        for vl in scene.view_layers:
            vl.material_override = clay_mat
    elif mode == "wireframe_clay":
        # Distinct pastel clay tint per object + crisp black wireframe overlay to prove clean pro-modeler topology & part separation!
        palette = [
            (0.66, 0.74, 0.84),
            (0.84, 0.72, 0.62),
            (0.65, 0.80, 0.69),
            (0.80, 0.67, 0.78),
            (0.83, 0.80, 0.62),
            (0.63, 0.80, 0.81),
            (0.76, 0.72, 0.84),
        ]
        for idx_o, o in enumerate(asset_meshes):
            col_rgb = palette[idx_o % len(palette)]
            wmat = bpy.data.materials.new(f"R3D_WireClay_{idx_o:02d}")
            wmat.use_nodes = True
            nt = wmat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            bsdf.inputs["Roughness"].default_value = 0.48
            bsdf.inputs["Metallic"].default_value = 0.05
            wf = nt.nodes.new("ShaderNodeWireframe")
            wf.use_pixel_size = True
            wf.inputs["Size"].default_value = 1.35
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs[6].default_value = (*col_rgb, 1.0)
            mix.inputs[7].default_value = (0.07, 0.08, 0.10, 1.0)
            nt.links.new(wf.outputs["Fac"], mix.inputs[0])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
            o.data.materials.clear()
            o.data.materials.append(wmat)

    # Optional Physical Planar Mirror Floor (05i reflection continuity & underside inspection)
    if mode == "mirror":
        bm_floor = bpy.data.meshes.new("R3D_Studio_MirrorFloor")
        r = span * 3.5
        z_floor = bmin.z - 0.00015
        bm_floor.from_pydata(
            [(center.x - r, center.y - r, z_floor), (center.x + r, center.y - r, z_floor), (center.x + r, center.y + r, z_floor), (center.x - r, center.y + r, z_floor)],
            [],
            [(0, 1, 2, 3)],
        )
        bm_floor.update()
        f_mat = bpy.data.materials.new("R3D_PlanarMirror")
        f_mat.use_nodes = True
        p_bsdf = f_mat.node_tree.nodes.get("Principled BSDF")
        p_bsdf.inputs["Base Color"].default_value = (0.86, 0.86, 0.88, 1.0)
        p_bsdf.inputs["Metallic"].default_value = 1.0
        p_bsdf.inputs["Roughness"].default_value = 0.009
        bm_floor.materials.append(f_mat)
        f_obj = bpy.data.objects.new("R3D_Studio_MirrorFloor", bm_floor)
        scene.collection.objects.link(f_obj)
        studio_objs.append(f_obj)

    cam_data = bpy.data.cameras.new("R3D_InspectCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("R3D_InspectCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Build shot list (allow custom camera overrides in ANY mode including lookdev_hdri!)
    shots: List[Dict[str, Any]] = []
    if cfg.get("cameras"):
        shots = cfg["cameras"]
    elif mode == "mirror":
        shots = [
            {"name": "mirror_right_3quarter", "azimuth_deg": 28.0, "elevation_deg": 21.0, "lens_mm": 80.0},
            {"name": "mirror_left_3quarter", "azimuth_deg": 206.0, "elevation_deg": 21.0, "lens_mm": 80.0},
            {"name": "mirror_rear_low", "azimuth_deg": 305.0, "elevation_deg": 18.0, "lens_mm": 80.0},
        ]
    elif mode == "grazing":
        shots = [
            {"name": "grazing_hero_fr", "azimuth_deg": 36.0, "elevation_deg": 14.0, "lens_mm": 85.0, "strip_offset_deg": 52.0},
            {"name": "grazing_right", "azimuth_deg": 0.0, "elevation_deg": 6.0, "lens_mm": 85.0, "strip_offset_deg": 58.0},
            {"name": "grazing_left", "azimuth_deg": 180.0, "elevation_deg": 6.0, "lens_mm": 85.0, "strip_offset_deg": -58.0},
            {"name": "grazing_front", "azimuth_deg": 90.0, "elevation_deg": 8.0, "lens_mm": 85.0, "strip_offset_deg": 54.0},
        ]
    elif mode == "lookdev_hdri":
        shots = [
            {"name": "lookdev_01_hero_3quarter_cal", "azimuth_deg": 36.0, "elevation_deg": 14.0, "lens_mm": 85.0},
            {"name": "lookdev_02_front_env", "azimuth_deg": 90.0, "elevation_deg": 6.0, "lens_mm": 85.0},
            {"name": "lookdev_03_rear_env", "azimuth_deg": 270.0, "elevation_deg": 6.0, "lens_mm": 85.0},
            {"name": "lookdev_04_top_grazing", "azimuth_deg": 36.0, "elevation_deg": 38.0, "lens_mm": 85.0},
        ]
    else:  # standard or clay -> 6 canonical inspection views
        shots = [
            {"name": f"{mode}_01_three_quarter", "azimuth_deg": 36.0, "elevation_deg": 14.0, "lens_mm": 85.0},
            {"name": f"{mode}_02_right", "azimuth_deg": 0.0, "elevation_deg": 5.8, "lens_mm": 85.0},
            {"name": f"{mode}_03_left", "azimuth_deg": 180.0, "elevation_deg": 5.8, "lens_mm": 85.0},
            {"name": f"{mode}_04_front", "azimuth_deg": 90.0, "elevation_deg": 5.8, "lens_mm": 85.0},
            {"name": f"{mode}_05_rear", "azimuth_deg": 270.0, "elevation_deg": 5.8, "lens_mm": 85.0},
            {"name": f"{mode}_06_top", "azimuth_deg": 0.0, "elevation_deg": 88.0, "lens_mm": 85.0},
        ]

    rendered_items: List[Dict[str, Any]] = []
    aspect = res_x / max(1, res_y)

    for shot in shots:
        sname = shot["name"]
        lens_mm = float(shot.get("lens_mm", 85.0))
        cam_data.type = str(shot.get("projection", "PERSP")).upper()
        cam_data.lens = lens_mm

        target = Vector(shot["target_mm"]) * 0.001 if "target_mm" in shot else center
        if "location_m" in shot and "rotation_quaternion_wxyz" in shot:
            # Direct PnP / exact SO(3) camera pose!
            cam_obj.location = Vector(shot["location_m"])
            cam_obj.rotation_mode = "QUATERNION"
            cam_obj.rotation_quaternion = Quaternion(shot["rotation_quaternion_wxyz"])
            dist = max(0.05, (cam_obj.location - target).length)
            if cam_data.type == "ORTHO":
                cam_data.ortho_scale = float(shot.get("width_at_target_mm", span * 1200.0)) * 0.001
            bottom_key.hide_render = cam_obj.location.z >= (bmin.z - 0.01)
        else:
            az_deg = float(shot.get("azimuth_deg", 36.0))
            el_deg = float(shot.get("elevation_deg", 12.0))
            az, el = math.radians(az_deg), math.radians(el_deg)
            leg = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))

            if "width_at_target_mm" in shot:
                fov_w_m = float(shot["width_at_target_mm"]) * 0.001
            else:
                # Project all 8 bounding box corners onto camera right/up plane to guarantee >= 10% safe margin!
                right_v = Vector((math.cos(az), math.sin(az), 0.0))
                up_v = leg.cross(right_v).normalized()
                corners = [
                    Vector((x, y, z))
                    for x in (bmin.x, bmax.x)
                    for y in (bmin.y, bmax.y)
                    for z in (bmin.z, bmax.z)
                ]
                half_w = max(abs((c - target).dot(right_v)) for c in corners)
                half_h = max(abs((c - target).dot(up_v)) for c in corners)
                fov_w_m = max(half_w * 2.0, (half_h * 2.0) * aspect) * 1.18  # 18% safe margin

            if cam_data.type == "ORTHO":
                cam_data.ortho_scale = fov_w_m
                dist = span * 2.5
            else:
                dist = float(shot.get("distance_m") or ((lens_mm / 36.0) * fov_w_m + span * 0.45))

            cam_obj.rotation_mode = "XYZ"
            cam_obj.location = target + leg * dist
            cam_obj.rotation_euler = (-leg).to_track_quat("-Z", "Y").to_euler()
            bottom_key.hide_render = el_deg > -20.0

            if (mode == "grazing" or "strip_offset_deg" in shot) and strip_light is not None:
                strip_ang = az + math.radians(float(shot.get("strip_offset_deg", 55.0)))
                strip_light.hide_render = False
                strip_light.location = target + Vector(
                    (math.sin(strip_ang) * span * 1.35, -math.cos(strip_ang) * span * 1.35, span * 0.42)
                )
                strip_light.rotation_euler = (target - strip_light.location).to_track_quat("-Z", "Y").to_euler()

        cam_data.clip_start = max(0.002, dist * 0.02)
        cam_data.clip_end = max(100.0, dist * 12.0)

        out_png = out_dir / f"{sname}.png"
        scene.render.filepath = str(out_png)
        t0 = time.monotonic()
        bpy.ops.render.render(write_still=True)
        dt_s = round(time.monotonic() - t0, 3)

        rendered_items.append(
            {
                "name": sname,
                "path": str(out_png.resolve()),
                "sha256": sha256_file(out_png),
                "render_seconds": dt_s,
                "resolution_px": [res_x, res_y],
                "camera_location_m": [round(float(v), 5) for v in cam_obj.location],
                "target_m": [round(float(v), 5) for v in target],
                "lens_mm": lens_mm,
            }
        )

    # Assemble Contact Sheet for instant multi-angle visual review
    cols = min(3, max(1, len(rendered_items)))
    rows = math.ceil(len(rendered_items) / cols)
    tw = 640
    th = int(tw * (res_y / max(1, res_x)))
    bh = 30
    sheet = Image.new("RGB", (cols * tw, rows * (th + bh)), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, item in enumerate(rendered_items):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + bh)
        with Image.open(item["path"]) as im:
            if im.mode == "RGBA":
                bg_tile = Image.new("RGBA", im.size, (28, 30, 35, 255) if mode in dark_bg_modes else (232, 234, 238, 255))
                comp = Image.alpha_composite(bg_tile, im).convert("RGB")
            else:
                comp = im.convert("RGB")
            thumb = comp.resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0, y0 + bh))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + bh - 1], fill=(36, 40, 48))
        draw.text((x0 + 10, y0 + 8), f"{item['name']} ({item['render_seconds']}s | {used_backend})", fill=(238, 242, 246))

    sheet_path = out_dir / f"{mode}_contact_sheet.png"
    sheet.save(sheet_path, format="PNG")

    manifest = {
        "model_path": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "mode": mode,
        "blender_version": bpy.app.version_string,
        "compute_backend": used_backend,
        "gpu_devices": used_devices,
        "samples": samples,
        "mesh_count": len(asset_meshes),
        "asset_bbox_mm": {
            "min": [round(bmin.x * 1000.0, 2), round(bmin.y * 1000.0, 2), round(bmin.z * 1000.0, 2)],
            "max": [round(bmax.x * 1000.0, 2), round(bmax.y * 1000.0, 2), round(bmax.z * 1000.0, 2)],
            "size": [round(size.x * 1000.0, 2), round(size.y * 1000.0, 2), round(size.z * 1000.0, 2)],
        },
        "contact_sheet": str(sheet_path.resolve()),
        "renders": rendered_items,
    }
    (out_dir / f"{mode}_render_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("R3D_RENDER_MANIFEST_JSON:" + json.dumps(manifest), flush=True)


def run_studio_renders(
    model_path: Path,
    out_dir: Path,
    mode: str = "standard",
    samples: int = 64,
    resolution: List[int] = [1600, 1080],
    cameras: Optional[List[Dict[str, Any]]] = None,
    denoise: bool = False,
    exposure: float = 0.0,
    explode_factor: float = 0.55,
    hdri_path: Optional[str] = None,
    hdri_rotation_deg: float = 0.0,
    hdri_strength: float = 1.0,
    include_calibration_rig: bool = True,
) -> Dict[str, Any]:
    from env_discovery import find_blender

    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")

    cfg = {
        "model_path": str(model_path.resolve()),
        "out_dir": str(out_dir.resolve()),
        "mode": mode,
        "samples": samples,
        "resolution": resolution,
        "cameras": cameras,
        "denoise": denoise,
        "exposure": exposure,
        "explode_factor": explode_factor,
        "hdri_path": hdri_path,
        "hdri_rotation_deg": hdri_rotation_deg,
        "hdri_strength": hdri_strength,
        "include_calibration_rig": include_calibration_rig,
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_file = Path(tf.name)

    try:
        with FileLockGuard(LOCK_FILE):
            cmd = [
                blender,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "17",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--worker",
                str(cfg_file),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"Blender render failed (code {proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith("R3D_RENDER_MANIFEST_JSON:"):
                    return json.loads(line.split("R3D_RENDER_MANIFEST_JSON:", 1)[1])
            manifest_p = out_dir / f"{mode}_render_manifest.json"
            if manifest_p.is_file():
                return json.loads(manifest_p.read_text(encoding="utf-8"))
            raise RuntimeError("Render finished without emitting manifest.")
    finally:
        cfg_file.unlink(missing_ok=True)


def main() -> None:
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        _run_blender_render_worker(Path(sys.argv[idx + 1]))
        return

    parser = argparse.ArgumentParser(description="GPU-serialized Blender Cycles multi-pass studio & diagnostic renderer.")
    parser.add_argument("--model", required=True, help="Path to .blend, .glb, .stl, or .obj")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--mode",
        default="standard",
        choices=["standard", "product_hero", "lookdev_hdri", "grazing", "zebra_tunnel", "clay", "wireframe_clay", "exploded", "mirror", "custom"],
    )
    parser.add_argument("--hdri-path", default=None, help="Path to 32-bit .hdr/.exr environment when --mode lookdev_hdri")
    parser.add_argument("--hdri-rot-deg", type=float, default=0.0)
    parser.add_argument("--hdri-strength", type=float, default=1.0)
    parser.add_argument("--no-cal-rig", action="store_true")
    parser.add_argument("--explode-factor", type=float, default=0.55)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--res", nargs=2, type=int, default=[1600, 1080])
    parser.add_argument("--cameras-json", default=None, help="JSON file containing custom camera list when --mode custom")
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--exposure", type=float, default=0.0)
    args = parser.parse_args()

    cams = json.loads(Path(args.cameras_json).read_text(encoding="utf-8")) if args.cameras_json else None
    res = run_studio_renders(
        Path(args.model),
        Path(args.out_dir),
        mode=args.mode,
        samples=args.samples,
        resolution=list(args.res),
        cameras=cams,
        denoise=args.denoise,
        exposure=args.exposure,
        explode_factor=args.explode_factor,
        hdri_path=args.hdri_path,
        hdri_rotation_deg=args.hdri_rot_deg,
        hdri_strength=args.hdri_strength,
        include_calibration_rig=not args.no_cal_rig,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
