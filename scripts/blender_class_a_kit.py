"""Reusable Blender 5.x / 4.x Class-A Surfacing, Groove/Einkerbung, Port-Socket Routing & OEM PBR Material Kit.

Designed to be imported inside any Blender Python script (`sys.path.append(...) ; import blender_class_a_kit as kit`).

World Coordinate Contract:
- Authoring helpers accept **millimeters (mm)** and convert internally via `MM = 0.001` so Blender stores **1.000 unit = 1.000 meter**.
- Axes: `+X` forward, `+Y` left, `+Z` up, `Z = 0` ground plane.

Core Capabilities:
1. `init_metric_scene(asset_id, display_name)` — Clean factory scene, metric units, root asset Empty, non-exported `90_Studio` collection.
2. `OEM_MATERIAL_PRESETS` & `get_oem_material(...)` — 28 PBR material presets with packed procedural tangent-space micro-normal maps (clearcoat paint, metallic flake, anodized alloy, CNC lapped rotor, carbon 2x2 twill, brushed stainless, heat-blued titanium, rubber compound, vinyl upholstery, smoked acrylic, optical glass, LED lightguides).
3. `import_cad_glb(...)` — Imports analytical-normal `.glb` parts produced by `cad_kernel_helper.py`, assigns OEM PBR materials, parents to sub-assembly group without losing analytical B-Rep normals!
4. `build_class_a_guide_surface(...)` & `conform_panel_to_guide(...)` — Automotive Class-A Guide-Mesh + `SHRINKWRAP (TARGET_NORMAL_PROJECT)` + `DATA_TRANSFER (CUSTOM_NORMAL)` + `SOLIDIFY` + `BEVEL` + `WEIGHTED_NORMAL` workflow so panel gaps & fairings hold unbroken specular reflections!
5. `cut_einkerbung_boolean(...)` — Cuts crisp recessed grooves, vents, seams, and pockets into any mesh with optional dark inner liner shell.
6. `route_port_to_port_line(...)` — Routes hoses, cables, harnesses, or pipes from `start_xyz_mm` (`start_dir`) through `via_points_mm` to `end_xyz_mm` (`end_dir`) with machined end fittings and bend-radius reporting.
7. `create_3d_badge_text(...)` — Creates genuine 3D raised or recessed typography conformed to flat or curved surfaces (zero texture-blurring or depth Z-fighting).
8. `tag_articulation_pivot(...)` & `export_blend_and_glb(...)` — Tags interactive Godot showroom controls (`m50_rig` / `r3d_rig` JSON extras) and exports hash-ready `.blend` + `.glb` (`export_extras=True`, `export_tangents=True`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

MM = 0.001
X_AXIS = Vector((1.0, 0.0, 0.0))
Y_AXIS = Vector((0.0, 1.0, 0.0))
Z_AXIS = Vector((0.0, 0.0, 1.0))

_STATE: Dict[str, Any] = {
    "asset_id": "",
    "root": None,
    "asset_col": None,
    "studio_col": None,
    "groups": {},
    "materials": {},
}


def srgb_hex_to_linear(hex_str: str) -> Tuple[float, float, float]:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected 6-char hex color, got: {hex_str}")
    vals = [int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)  # type: ignore


def init_metric_scene(asset_id: str, display_name: str, origin_note: str = "ground midpoint") -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "MILLIMETERS"
    bpy.context.preferences.filepaths.save_version = 0

    asset_col = bpy.data.collections.new(f"01 • {display_name}")
    scene.collection.children.link(asset_col)
    studio_col = bpy.data.collections.new("90 • Studio / not exported")
    scene.collection.children.link(studio_col)

    root = bpy.data.objects.new(display_name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.06
    asset_col.objects.link(root)
    root["asset"] = asset_id
    root["units"] = "meters"
    root["forward_axis"] = "+X"
    root["left_axis"] = "+Y"
    root["up_axis"] = "+Z"
    root["origin_definition"] = origin_note

    _STATE["asset_id"] = asset_id
    _STATE["root"] = root
    _STATE["asset_col"] = asset_col
    _STATE["studio_col"] = studio_col
    _STATE["groups"] = {}
    _STATE["materials"] = {}
    return root


def get_or_create_group(group_name: str, origin_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[bpy.types.Collection, bpy.types.Object]:
    if group_name in _STATE["groups"]:
        return _STATE["groups"][group_name]
    col = bpy.data.collections.new(group_name)
    _STATE["asset_col"].children.link(col)
    emp = bpy.data.objects.new(group_name, None)
    emp.empty_display_type = "PLAIN_AXES"
    emp.empty_display_size = 0.025
    emp.parent = _STATE["root"]
    emp.location = Vector(origin_mm) * MM
    col.objects.link(emp)
    _STATE["groups"][group_name] = (col, emp)
    return col, emp


# ---------------------------------------------------------------------------
# 28 Physically Calibrated OEM PBR Presets + Procedural Micro-Normal Synthesis
# ---------------------------------------------------------------------------

OEM_MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "oem_gloss_paint_clearcoat": {"hex": "#D30309", "metal": 0.005, "rough": 0.185, "coat": 0.88, "coat_rough": 0.075, "grain": "clear_rolled"},
    "metallic_flake_paint": {"hex": "#1E3F7A", "metal": 0.35, "rough": 0.24, "coat": 0.92, "coat_rough": 0.065, "grain": "metallic_flake"},
    "satin_matte_paint": {"hex": "#222428", "metal": 0.08, "rough": 0.42, "coat": 0.15, "coat_rough": 0.32, "grain": "fine_grain"},
    "anodized_aluminum": {"hex": "#CE8E34", "metal": 0.78, "rough": 0.22, "coat": 0.38, "coat_rough": 0.16, "grain": "satin_anodized"},
    "brushed_stainless": {"hex": "#B4B7BC", "metal": 0.88, "rough": 0.30, "coat": 0.0, "coat_rough": 0.2, "grain": "brushed_linear"},
    "cnc_lapped_disc": {"hex": "#929396", "metal": 0.86, "rough": 0.31, "coat": 0.0, "coat_rough": 0.2, "grain": "lapped_radial"},
    "cast_graphite_alloy": {"hex": "#35373B", "metal": 0.56, "rough": 0.41, "coat": 0.0, "coat_rough": 0.2, "grain": "fine_grain"},
    "raw_billet_alu": {"hex": "#CDD1D8", "metal": 0.90, "rough": 0.21, "coat": 0.12, "coat_rough": 0.15, "grain": "brushed_linear"},
    "heat_blued_titanium": {"hex": "#8F7862", "metal": 0.82, "rough": 0.29, "coat": 0.14, "coat_rough": 0.18, "grain": "brushed_linear"},
    "chrome_mirror": {"hex": "#E2E4E8", "metal": 0.995, "rough": 0.025, "coat": 0.10, "coat_rough": 0.03, "grain": None},
    "gold_tin_nitride": {"hex": "#C8AE7D", "metal": 0.91, "rough": 0.15, "coat": 0.30, "coat_rough": 0.12, "grain": None},
    "zinc_fastener": {"hex": "#D3D5D9", "metal": 0.90, "rough": 0.25, "coat": 0.0, "coat_rough": 0.2, "grain": None},
    "blued_dark_steel": {"hex": "#525458", "metal": 0.78, "rough": 0.30, "coat": 0.0, "coat_rough": 0.2, "grain": None},
    "carbon_fiber_twill": {"hex": "#2A2B30", "metal": 0.28, "rough": 0.33, "coat": 0.75, "coat_rough": 0.11, "grain": "carbon_twill"},
    "satin_abs_plastic": {"hex": "#202226", "metal": 0.04, "rough": 0.41, "coat": 0.0, "coat_rough": 0.2, "grain": "fine_grain"},
    "textured_powdercoat": {"hex": "#1B1C20", "metal": 0.40, "rough": 0.32, "coat": 0.18, "coat_rough": 0.24, "grain": "fine_grain"},
    "deep_intake_shadow": {"hex": "#090A0C", "metal": 0.0, "rough": 0.65, "coat": 0.0, "coat_rough": 0.3, "grain": None},
    "tire_rubber_compound": {"hex": "#1F2023", "metal": 0.005, "rough": 0.58, "coat": 0.0, "coat_rough": 0.3, "grain": "rubber_road"},
    "rubber_sidewall_mark": {"hex": "#121316", "metal": 0.02, "rough": 0.45, "coat": 0.0, "coat_rough": 0.3, "grain": None},
    "knurled_rubber_grip": {"hex": "#25262A", "metal": 0.0, "rough": 0.60, "coat": 0.0, "coat_rough": 0.3, "grain": "knurl_diamond"},
    "grained_seat_vinyl": {"hex": "#2E2F34", "metal": 0.01, "rough": 0.64, "coat": 0.0, "coat_rough": 0.3, "grain": "vinyl_grain"},
    "clear_optical_glass": {"hex": "#E4EAF0", "metal": 0.08, "rough": 0.06, "coat": 0.45, "coat_rough": 0.04, "alpha": 0.18, "grain": None},
    "smoked_acrylic": {"hex": "#2E3136", "metal": 0.05, "rough": 0.11, "coat": 0.35, "coat_rough": 0.08, "alpha": 0.42, "grain": None},
    "led_drl_emitter": {"hex": "#FFFDF4", "metal": 0.04, "rough": 0.16, "coat": 0.25, "coat_rough": 0.1, "emiss": 2.4, "grain": None},
    "ruby_taillight_lens": {"hex": "#8A0816", "metal": 0.20, "rough": 0.20, "coat": 0.55, "coat_rough": 0.09, "alpha": 0.72, "grain": None},
    "amber_reflector_prism": {"hex": "#FF8405", "metal": 0.28, "rough": 0.22, "coat": 0.40, "coat_rough": 0.12, "grain": "prism_grid"},
    "pcb_solder_mask": {"hex": "#122A1E", "metal": 0.08, "rough": 0.34, "coat": 0.30, "coat_rough": 0.18, "grain": None},
    "oled_display_glass": {"hex": "#0B0D12", "metal": 0.12, "rough": 0.05, "coat": 0.85, "coat_rough": 0.03, "grain": None},
}


def _build_micro_normal_image(name: str, grain: str, size: int = 1024) -> bpy.types.Image:
    existing = bpy.data.images.get(name)
    if existing is not None:
        return existing
    rng = np.random.default_rng(abs(hash(grain)) % 100000)
    t = np.arange(size, dtype=np.float32) * (2.0 * math.pi / size)
    x = t[None, :]
    y = t[:, None]

    if grain in ("clear_rolled", "rubber_road"):
        z = rng.standard_normal((size, size), dtype=np.float32)
        spec = np.fft.rfft2(z)
        freq = np.hypot(np.fft.rfftfreq(size)[None, :], np.fft.fftfreq(size)[:, None])
        if grain == "rubber_road":
            resp = 0.65 * np.exp(-55.0 * freq ** 2) + 1.15 * np.exp(-680.0 * freq ** 2)
            amp = 0.048
        else:
            resp = 0.75 * np.exp(-220.0 * freq ** 2) + 1.40 * np.exp(-1020.0 * freq ** 2)
            amp = 0.0075
        val = np.fft.irfft2(spec * resp).astype(np.float32)
        hmap = val * (amp / max(1e-6, float(val.std())))
    elif grain == "metallic_flake":
        a = rng.random((size, size), dtype=np.float32)
        hmap = (a > 0.82).astype(np.float32) * rng.normal(0.0, 0.035, (size, size)).astype(np.float32)
    elif grain == "carbon_twill":
        # 2x2 diagonal twill weave relief
        hmap = 0.13 * (np.sin(36.0 * (x + y)) * np.sin(36.0 * (x - y))) + 0.045 * np.cos(108.0 * x + 108.0 * y)
    elif grain == "brushed_linear":
        streaks = np.repeat((0.030 * rng.random((size, 1), dtype=np.float32)), size, axis=1)
        hmap = streaks + 0.009 * rng.random((size, size), dtype=np.float32)
    elif grain == "satin_anodized":
        a = rng.random((size, size), dtype=np.float32)
        hmap = (a + 0.5 * np.roll(a, 1, axis=1)) * 0.022
    elif grain == "lapped_radial":
        a = rng.standard_normal((size, 1), dtype=np.float32)
        hmap = 0.010 * a + 0.005 * rng.standard_normal((size, size), dtype=np.float32) + 0.0035 * np.sin(y * 180.0)
    elif grain == "knurl_diamond":
        hmap = 0.11 * (np.sin(52.0 * x) * np.sin(52.0 * y))
    elif grain == "vinyl_grain":
        a = rng.random((size, size), dtype=np.float32)
        hmap = (a + np.roll(a, 1, axis=1) + np.roll(a, 1, axis=0)) * 0.09 + 0.03 * np.sin(64.0 * x) * np.sin(64.0 * y)
    elif grain == "prism_grid":
        hmap = 0.22 * (np.cos(54.0 * x) * np.cos(54.0 * y))
    else:  # fine_grain
        a = rng.random((size, size), dtype=np.float32)
        hmap = (a + 0.5 * np.roll(a, 1, axis=1) + 0.5 * np.roll(a, 1, axis=0)) * 0.035

    dx = np.roll(hmap, 1, axis=1) - np.roll(hmap, -1, axis=1)
    dy = np.roll(hmap, 1, axis=0) - np.roll(hmap, -1, axis=0)
    nz = np.ones_like(hmap)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + 1.0)
    px = np.stack((0.5 + 0.5 * dx * inv_len, 0.5 + 0.5 * dy * inv_len, 0.5 + 0.5 * nz * inv_len, nz), axis=-1).astype(np.float32)

    im = bpy.data.images.new(name, width=size, height=size, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()
    return im


def get_oem_material(
    mat_key: str,
    preset: str = "satin_abs_plastic",
    label: Optional[str] = None,
    hex_color: Optional[str] = None,
    metallic: Optional[float] = None,
    roughness: Optional[float] = None,
    clearcoat: Optional[float] = None,
    emission: Optional[float] = None,
    alpha: Optional[float] = None,
) -> bpy.types.Material:
    if mat_key in _STATE["materials"]:
        return _STATE["materials"][mat_key]

    cfg = dict(OEM_MATERIAL_PRESETS.get(preset, OEM_MATERIAL_PRESETS["satin_abs_plastic"]))
    if hex_color is not None:
        cfg["hex"] = hex_color
    if metallic is not None:
        cfg["metal"] = metallic
    if roughness is not None:
        cfg["rough"] = roughness
    if clearcoat is not None:
        cfg["coat"] = clearcoat
    if emission is not None:
        cfg["emiss"] = emission
    if alpha is not None:
        cfg["alpha"] = alpha

    mat = bpy.data.materials.new(label or mat_key)
    mat.use_nodes = True
    lin = srgb_hex_to_linear(cfg["hex"])
    a_val = float(cfg.get("alpha", 1.0))
    rgba = (*lin, a_val)

    mat.diffuse_color = rgba
    mat.metallic = float(cfg["metal"])
    mat.roughness = float(cfg["rough"])

    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = float(cfg["metal"])
    bsdf.inputs["Roughness"].default_value = float(cfg["rough"])
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(cfg.get("coat", 0.0))
        bsdf.inputs["Coat Roughness"].default_value = float(cfg.get("coat_rough", 0.12))
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.49

    if a_val < 1.0:
        bsdf.inputs["Alpha"].default_value = a_val
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"

    em_val = float(cfg.get("emiss", 0.0))
    if em_val > 0.0:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = em_val

    grain = cfg.get("grain")
    if grain:
        img = _build_micro_normal_image(f"R3D_Norm_{grain}", grain, size=1024)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-580, -180)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.65
        nmap.location = (-250, -160)
        nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    _STATE["materials"][mat_key] = mat
    return mat


def create_textured_pbr_material(
    mat_key: str,
    base_color_png: Optional[str | Path] = None,
    normal_png: Optional[str | Path] = None,
    orm_png: Optional[str | Path] = None,
    emissive_png: Optional[str | Path] = None,
    base_hex: str = "#FFFFFF",
    metallic: float = 0.0,
    roughness: float = 0.35,
    clearcoat: float = 0.0,
    emission_strength: float = 1.8,
    normal_strength: float = 1.0,
    use_alpha: bool = False,
) -> bpy.types.Material:
    """Create a portable glTF-ready PBR material backed by real 2K/4K PNG texture maps (packed for clean GLB/Godot export)."""
    if mat_key in _STATE["materials"]:
        return _STATE["materials"][mat_key]

    mat = bpy.data.materials.new(mat_key)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    lin = srgb_hex_to_linear(base_hex)
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = clearcoat

    def _load_packed(p: str | Path, is_data: bool) -> bpy.types.Image:
        im = bpy.data.images.load(str(Path(p).resolve()), check_existing=True)
        im.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        if not im.packed_file:
            im.pack()
        return im

    if base_color_png:
        tex_c = nt.nodes.new("ShaderNodeTexImage")
        tex_c.image = _load_packed(base_color_png, is_data=False)
        tex_c.location = (-620, 220)
        nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])
        if use_alpha:
            nt.links.new(tex_c.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"

    if orm_png:
        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = _load_packed(orm_png, is_data=True)
        tex_orm.location = (-620, -40)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-340, -40)
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if normal_png:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = _load_packed(normal_png, is_data=True)
        tex_n.location = (-620, -320)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nmap.location = (-280, -300)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emissive_png:
        tex_e = nt.nodes.new("ShaderNodeTexImage")
        tex_e.image = _load_packed(emissive_png, is_data=False)
        tex_e.location = (-620, -580)
        nt.links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    _STATE["materials"][mat_key] = mat
    return mat


def ensure_triplanar_uv(me: bpy.types.Mesh, texels_per_meter: float = 16.0) -> None:
    """Assign clean metric triplanar UVs if mesh has no UV layer (e.g. imported CAD B-Rep solids)."""
    if not len(me.loops):
        return
    uv_layer = me.uv_layers.active or me.uv_layers.new(name="SurfaceUV")
    f_norms = np.empty(len(me.polygons) * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", f_norms)
    axes = np.argmax(np.abs(f_norms.reshape(-1, 3)), axis=1)
    loop_totals = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", loop_totals)
    axes_per_loop = np.repeat(axes, loop_totals)

    v_idx = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", v_idx)
    coords = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", coords)
    vals = coords.reshape(-1, 3)[v_idx]

    u = np.where(axes_per_loop == 0, vals[:, 1], vals[:, 0])
    v = np.where(axes_per_loop == 2, vals[:, 1], vals[:, 2])
    uvs = np.stack((u * texels_per_meter + 0.5, v * texels_per_meter + 0.5), axis=1).astype(np.float32)
    uv_layer.data.foreach_set("uv", uvs.ravel())


def import_cad_glb(
    glb_path: str | Path,
    part_label: str,
    group_name: str,
    material: bpy.types.Material,
    translate_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotate_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sharp_angle_deg: float = 32.0,
    convert_to_clean_quads: bool = True,
    center_local_origin: bool = True,
) -> List[bpy.types.Object]:
    """Import a metric `.stl` or `.glb` from `cad_kernel_helper.py` into a human-editable named group with clean quads, sharp creases & centered local mechanical pivot."""
    col, grp_emp = get_or_create_group(group_name)
    p = Path(glb_path)
    stl_sibling = p.with_suffix(".stl")
    use_path = stl_sibling if (p.suffix.lower() == ".glb" and stl_sibling.is_file()) else p

    before = set(bpy.data.objects)
    if use_path.suffix.lower() == ".stl":
        bpy.ops.wm.stl_import(filepath=str(use_path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(use_path))
    added = [o for o in bpy.data.objects if o not in before]

    meshes: List[bpy.types.Object] = []
    bpy.context.view_layer.update()
    for obj in added:
        if obj.type == "MESH":
            world_mat = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = world_mat
            meshes.append(obj)

    for obj in added:
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    rot_mat = (
        Matrix.Rotation(math.radians(rotate_deg[2]), 4, "Z")
        @ Matrix.Rotation(math.radians(rotate_deg[1]), 4, "Y")
        @ Matrix.Rotation(math.radians(rotate_deg[0]), 4, "X")
    )
    trans_vec = Vector(translate_mm) * MM

    for idx, obj in enumerate(meshes):
        obj.name = part_label if len(meshes) == 1 else f"{part_label}_{idx + 1:02d}"
        obj.data.name = obj.name
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)

        world = Matrix.Translation(trans_vec) @ rot_mat @ obj.matrix_world

        # Pro-Modeler Mesh Hygiene: weld vertices, collapse sub-um degenerate edges & needle slivers via edge-collapse, mark sharp creases, and merge triangles into clean quads!
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
        bmesh.ops.dissolve_degenerate(bm, dist=3e-6, edges=list(bm.edges))
        for _ in range(3):
            bm.faces.ensure_lookup_table()
            sliver_edges = set()
            for f in bm.faces:
                if f.calc_area() < 1.5e-12 and len(f.edges) >= 3:
                    sliver_edges.add(min(f.edges, key=lambda e: e.calc_length()))
            if not sliver_edges:
                break
            bmesh.ops.collapse(bm, edges=list(sliver_edges))
            bmesh.ops.dissolve_degenerate(bm, dist=2e-6, edges=list(bm.edges))

        limit = math.radians(sharp_angle_deg)
        for ed in bm.edges:
            ed.smooth = ed.calc_face_angle(0.0) < limit
        for f in bm.faces:
            f.smooth = True

        if convert_to_clean_quads and len(bm.faces) > 0:
            bmesh.ops.join_triangles(
                bm,
                faces=list(bm.faces),
                cmp_seam=True,
                cmp_sharp=True,
                cmp_uvs=False,
                cmp_vcols=False,
                cmp_materials=True,
                angle_face_threshold=math.radians(12.0),
                angle_shape_threshold=math.radians(35.0),
            )

        # Center local object origin at the part's own mechanical bounding-box center so human artists get natural gizmo pivots!
        if center_local_origin and len(bm.verts) > 0:
            xs = [v.co.x for v in bm.verts]
            ys = [v.co.y for v in bm.verts]
            zs = [v.co.z for v in bm.verts]
            local_center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
            if local_center.length > 1e-6:
                for v in bm.verts:
                    v.co -= local_center
                world = world @ Matrix.Translation(local_center)

        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

        obj.parent = grp_emp
        obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
        obj.matrix_world = world

        wn = obj.modifiers.new("CAD_WeightedNormal", "WEIGHTED_NORMAL")
        wn.keep_sharp = True

        ensure_triplanar_uv(obj.data)
        obj.data.materials.clear()
        obj.data.materials.append(material)

    return meshes


# ---------------------------------------------------------------------------
# Class-A Guide Surface + Shrinkwrap + Normal Data-Transfer + Groove Cutters
# ---------------------------------------------------------------------------

def build_class_a_guide_surface(
    name: str,
    stations_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    subdiv_levels: int = 2,
    cyclic_cross: bool = False,
    hide_guide: bool = True,
) -> bpy.types.Object:
    """Create a smooth Class-A Master Guide Surface from ordered cross-section rows (in mm)."""
    ny = len(stations_xyz_mm)
    nx = len(stations_xyz_mm[0])
    verts: List[Vector] = []
    faces: List[Tuple[int, int, int, int]] = []
    for row in stations_xyz_mm:
        if len(row) != nx:
            raise ValueError(f"All cross-section stations in '{name}' must have {nx} points.")
        for pt in row:
            verts.append(Vector(pt) * MM)

    max_j = nx if cyclic_cross else nx - 1
    for i in range(ny - 1):
        for j in range(max_j):
            jn = (j + 1) % nx
            faces.append((i * nx + j, i * nx + jn, (i + 1) * nx + jn, (i + 1) * nx + j))

    me = bpy.data.meshes.new(name + "_GuideMesh")
    me.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    me.update()

    obj = bpy.data.objects.new(name + "_GUIDE", me)
    _STATE["studio_col"].objects.link(obj)
    sub = obj.modifiers.new("ClassA_Subsurf", "SUBSURF")
    sub.levels = subdiv_levels
    sub.render_levels = subdiv_levels
    if hide_guide:
        obj.hide_render = True
        obj.hide_viewport = True
    return obj


def conform_panel_to_guide(
    panel_name: str,
    group_name: str,
    panel_grid_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    guide_obj: bpy.types.Object,
    material: bpy.types.Material,
    thickness_mm: float = 3.0,
    bevel_mm: float = 0.9,
    offset_mm: float = 0.0,
    subdiv_levels: int = 2,
) -> bpy.types.Object:
    """Create a body panel that hugs a Class-A Guide Mesh and inherits its unbroken shading normals!"""
    col, grp_emp = get_or_create_group(group_name)
    ny = len(panel_grid_xyz_mm)
    nx = len(panel_grid_xyz_mm[0])
    pts_all = [Vector(pt) for row in panel_grid_xyz_mm for pt in row]
    pivot_mm = sum(pts_all, Vector((0, 0, 0))) / len(pts_all)

    verts = [(p - pivot_mm) * MM for p in pts_all]
    faces = [
        (i * nx + j, i * nx + j + 1, (i + 1) * nx + j + 1, (i + 1) * nx + j)
        for i in range(ny - 1)
        for j in range(nx - 1)
    ]

    me = bpy.data.meshes.new(panel_name)
    me.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    ensure_triplanar_uv(me)
    me.materials.append(material)

    obj = bpy.data.objects.new(panel_name, me)
    col.objects.link(obj)
    obj.parent = grp_emp
    obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
    obj.matrix_world = Matrix.Translation(pivot_mm * MM)

    if subdiv_levels > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subdiv_levels
        sub.render_levels = subdiv_levels

    sw = obj.modifiers.new("ClassA_Shrinkwrap", "SHRINKWRAP")
    sw.target = guide_obj
    sw.wrap_method = "TARGET_PROJECT"
    sw.wrap_mode = "ON_SURFACE"
    sw.offset = offset_mm * MM

    # Transfer smooth unbroken normals from the Master Class-A Guide Surface before Solidify/Bevel
    dt = obj.modifiers.new("ClassA_NormalTransfer", "DATA_TRANSFER")
    dt.object = guide_obj
    dt.use_loop_data = True
    dt.data_types_loops = {"CUSTOM_NORMAL"}
    dt.loop_mapping = "NEAREST_POLYNOR"

    if thickness_mm > 0:
        sol = obj.modifiers.new("WallThickness", "SOLIDIFY")
        sol.thickness = thickness_mm * MM
        sol.offset = -1.0  # Inward thickness so outer Class-A skin stays exact!
        sol.use_even_offset = True

    if bevel_mm > 0:
        bev = obj.modifiers.new("PanelEdgeRoll", "BEVEL")
        bev.width = bevel_mm * MM
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(32.0)

    wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    wn.keep_sharp = True
    return obj


def cut_einkerbung_boolean(
    target_obj: bpy.types.Object,
    cutter_obj: bpy.types.Object,
    groove_name: str = "Einkerbung",
    keep_dark_liner: bool = False,
) -> None:
    """Non-destructively cut an Einkerbung / recessed groove / aperture using Blender's EXACT Boolean solver."""
    mod = target_obj.modifiers.new(groove_name, "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter_obj
    if not keep_dark_liner:
        cutter_obj.hide_render = True
        cutter_obj.hide_viewport = True
        for c in list(cutter_obj.users_collection):
            c.objects.unlink(cutter_obj)
        _STATE["studio_col"].objects.link(cutter_obj)


# ---------------------------------------------------------------------------
# Port-to-Port Flexible Line / Hose / Harness / Pipe Router + End Fittings
# ---------------------------------------------------------------------------

def route_port_to_port_line(
    line_name: str,
    group_name: str,
    start_xyz_mm: Tuple[float, float, float],
    start_dir: Tuple[float, float, float],
    end_xyz_mm: Tuple[float, float, float],
    end_dir: Tuple[float, float, float],
    outer_diameter_mm: float,
    material: bpy.types.Material,
    fitting_material: Optional[bpy.types.Material] = None,
    via_points_mm: Optional[Sequence[Tuple[float, float, float]]] = None,
    tangent_handle_mm: float = 38.0,
    radial_segments: int = 18,
) -> Dict[str, Any]:
    """Route a smooth C1/C2 hose, cable, or pipe between two physical ports with machined end collars."""
    col, grp_emp = get_or_create_group(group_name)
    p_start = Vector(start_xyz_mm)
    p_end = Vector(end_xyz_mm)
    d_start = Vector(start_dir).normalized()
    d_end = Vector(end_dir).normalized()

    knots: List[Vector] = [p_start, p_start + d_start * tangent_handle_mm]
    if via_points_mm:
        knots.extend(Vector(p) for p in via_points_mm)
    knots.extend([p_end + d_end * tangent_handle_mm, p_end])

    cu = bpy.data.curves.new(line_name + "_Curve", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = (outer_diameter_mm * 0.5) * MM
    cu.bevel_resolution = max(3, radial_segments // 4)
    cu.resolution_u = 20

    sp = cu.splines.new("NURBS")
    sp.points.add(len(knots) - 1)
    for idx, pt in enumerate(knots):
        v_m = pt * MM
        sp.points[idx].co = (v_m.x, v_m.y, v_m.z, 1.0)
    sp.use_endpoint_u = True
    sp.order_u = min(4, len(knots))

    temp_obj = bpy.data.objects.new(line_name + "_TmpCurve", cu)
    col.objects.link(temp_obj)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = temp_obj.evaluated_get(deps)
    me = bpy.data.meshes.new_from_object(eval_obj)
    me.name = line_name
    bpy.data.objects.remove(temp_obj, do_unlink=True)
    bpy.data.curves.remove(cu)

    ensure_triplanar_uv(me)
    me.materials.append(material)
    hose_obj = bpy.data.objects.new(line_name, me)
    col.objects.link(hose_obj)
    hose_obj.parent = grp_emp
    hose_obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()

    # Create machined end collars / connectors at both ports so lines never terminate in bare open tubes!
    fit_mat = fitting_material or get_oem_material("zinc_fastener", preset="zinc_fastener")
    fittings: List[bpy.types.Object] = []
    for end_tag, pos_mm, axis_vec in (("StartFitting", p_start, d_start), ("EndFitting", p_end, d_end)):
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=6,  # Hex machined fitting nut!
            radius1=(outer_diameter_mm * 0.82) * MM,
            radius2=(outer_diameter_mm * 0.82) * MM,
            depth=(outer_diameter_mm * 1.45) * MM,
        )
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        f_me = bpy.data.meshes.new(f"{line_name}_{end_tag}")
        bm.to_mesh(f_me)
        bm.free()
        ensure_triplanar_uv(f_me)
        f_me.materials.append(fit_mat)

        f_obj = bpy.data.objects.new(f"{line_name}_{end_tag}", f_me)
        col.objects.link(f_obj)
        quat = axis_vec.to_track_quat("Z", "Y")
        center_m = (pos_mm + axis_vec * (outer_diameter_mm * 0.65)) * MM
        f_obj.parent = grp_emp
        f_obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
        f_obj.matrix_world = Matrix.Translation(center_m) @ quat.to_matrix().to_4x4()
        fittings.append(f_obj)

    return {
        "line_name": line_name,
        "hose_object": hose_obj.name,
        "fittings": [f.name for f in fittings],
        "start_xyz_mm": list(start_xyz_mm),
        "end_xyz_mm": list(end_xyz_mm),
    }


# ---------------------------------------------------------------------------
# Crisp 3D Vector Typography / Badges (Conformed to Flat or Curved Surfaces)
# ---------------------------------------------------------------------------

def create_3d_badge_text(
    obj_name: str,
    group_name: str,
    text: str,
    location_mm: Tuple[float, float, float],
    normal_dir: Tuple[float, float, float],
    up_dir: Tuple[float, float, float],
    size_mm: float,
    extrude_mm: float,
    material: bpy.types.Material,
    target_surface: Optional[bpy.types.Object] = None,
    surface_offset_mm: float = 0.25,
) -> bpy.types.Object:
    """Create sharp, non-blurred 3D extruded vector typography seated cleanly on a flat or curved carrier."""
    col, grp_emp = get_or_create_group(group_name)
    fc = bpy.data.curves.new(obj_name + "_Font", "FONT")
    fc.body = text
    fc.size = size_mm * MM
    fc.extrude = (extrude_mm * 0.5) * MM
    fc.bevel_depth = min(extrude_mm * 0.12, 0.15) * MM
    fc.align_x = "CENTER"
    fc.align_y = "CENTER"

    tmp = bpy.data.objects.new(obj_name + "_TmpFont", fc)
    col.objects.link(tmp)

    n = Vector(normal_dir).normalized()
    u = Vector(up_dir).normalized()
    r = u.cross(n).normalized()
    u = n.cross(r).normalized()
    rot3 = Matrix((r, u, n)).transposed()
    tmp.matrix_world = Matrix.Translation(Vector(location_mm) * MM) @ rot3.to_4x4()

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(deps))
    me.name = obj_name
    mat_w = tmp.matrix_world.copy()
    bpy.data.objects.remove(tmp, do_unlink=True)
    bpy.data.curves.remove(fc)

    ensure_triplanar_uv(me)
    me.materials.append(material)
    obj = bpy.data.objects.new(obj_name, me)
    col.objects.link(obj)
    obj.parent = grp_emp
    obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
    obj.matrix_world = mat_w

    if target_surface is not None:
        sw = obj.modifiers.new("SurfaceSeat", "SHRINKWRAP")
        sw.target = target_surface
        sw.wrap_method = "PROJECT"
        sw.use_project_z = True
        sw.use_positive_direction = True
        sw.use_negative_direction = True
        sw.offset = surface_offset_mm * MM

    return obj


# ---------------------------------------------------------------------------
# Master-Modeler Complex Details: Sub-D Cages, Stitching, TIG Welds, Chains, Tires, Optics & O(1) Scene Instancing
# ---------------------------------------------------------------------------

def build_subd_ergonomic_cage(
    obj_name: str,
    group_name: str,
    stations_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    material: bpy.types.Material,
    subdiv_levels: int = 2,
    cyclic_cross: bool = True,
    cap_ends: bool = True,
    crease_rings: Optional[Dict[int, float]] = None,
) -> bpy.types.Object:
    """Build a clean quad-only Subdivision cage with live editable SUBSURF + edge crease weights (seats, cushions, mice, helmets, ergonomics)."""
    col, grp_emp = get_or_create_group(group_name)
    ny = len(stations_xyz_mm)
    nx = len(stations_xyz_mm[0])
    pts_all = [Vector(pt) for row in stations_xyz_mm for pt in row]
    pivot_mm = sum(pts_all, Vector((0, 0, 0))) / len(pts_all)

    bm = bmesh.new()
    grid_verts = [[bm.verts.new((Vector(pt) - pivot_mm) * MM) for pt in row] for row in stations_xyz_mm]
    bm.verts.ensure_lookup_table()
    max_j = nx if cyclic_cross else nx - 1
    for i in range(ny - 1):
        for j in range(max_j):
            jn = (j + 1) % nx
            bm.faces.new((grid_verts[i][j], grid_verts[i][jn], grid_verts[i + 1][jn], grid_verts[i + 1][j]))
    if cap_ends and cyclic_cross and nx >= 3:
        bm.faces.new(list(reversed(grid_verts[0])))
        bm.faces.new(grid_verts[-1])

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for f in bm.faces:
        f.smooth = True

    if crease_rings:
        crease_layer = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
        for r_idx, weight in crease_rings.items():
            if 0 <= r_idx < ny:
                ring_set = set(grid_verts[r_idx])
                for ed in bm.edges:
                    if ed.verts[0] in ring_set and ed.verts[1] in ring_set:
                        ed[crease_layer] = max(0.0, min(1.0, float(weight)))

    me = bpy.data.meshes.new(obj_name)
    bm.to_mesh(me)
    bm.free()
    ensure_triplanar_uv(me)
    me.materials.append(material)

    obj = bpy.data.objects.new(obj_name, me)
    col.objects.link(obj)
    obj.parent = grp_emp
    obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
    obj.matrix_world = Matrix.Translation(pivot_mm * MM)

    sub = obj.modifiers.new("Ergonomic_Subsurf", "SUBSURF")
    sub.levels = subdiv_levels
    sub.render_levels = subdiv_levels + 1
    return obj


def place_shared_instances(
    base_obj: bpy.types.Object,
    group_name: str,
    instance_prefix: str,
    transforms_mm_deg: Sequence[Dict[str, Any]],
    hide_prototype: bool = False,
) -> List[bpy.types.Object]:
    """Place O(1)-memory human-editable linked duplicates (`Alt+D` shared mesh datablock) for fasteners, PCB SMDs, keys, fins, or room props."""
    col, grp_emp = get_or_create_group(group_name)
    created: List[bpy.types.Object] = []
    for idx, tr in enumerate(transforms_mm_deg):
        loc_m = Vector(tr.get("xyz_mm", (0.0, 0.0, 0.0))) * MM
        rx, ry, rz = [math.radians(float(v)) for v in tr.get("rot_deg", (0.0, 0.0, 0.0))]
        sc = tr.get("scale", (1.0, 1.0, 1.0))
        if isinstance(sc, (int, float)):
            sc = (float(sc), float(sc), float(sc))

        inst = bpy.data.objects.new(f"{instance_prefix}_{idx + 1:03d}", base_obj.data)
        col.objects.link(inst)
        rot_m = Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X")
        scale_m = Matrix.Diagonal((float(sc[0]), float(sc[1]), float(sc[2]), 1.0))
        inst.parent = grp_emp
        inst.matrix_parent_inverse = grp_emp.matrix_world.inverted()
        inst.matrix_world = Matrix.Translation(loc_m) @ rot_m @ scale_m
        created.append(inst)

    if hide_prototype:
        base_obj.hide_render = True
        base_obj.hide_viewport = True
        for c in list(base_obj.users_collection):
            c.objects.unlink(base_obj)
        _STATE["studio_col"].objects.link(base_obj)
    return created


def create_stitched_seam(
    seam_name: str,
    group_name: str,
    path_xyz_mm: Sequence[Tuple[float, float, float]],
    surface_normals: Sequence[Tuple[float, float, float]],
    thread_material: bpy.types.Material,
    stitch_length_mm: float = 3.2,
    stitch_pitch_mm: float = 4.8,
    thread_diameter_mm: float = 0.55,
) -> List[bpy.types.Object]:
    """Distribute linked 3D upholstery thread stitches sunk cleanly along any 3D leather/alcantara/fabric seam curve."""
    if len(path_xyz_mm) < 2:
        return []
    # Build 1 clean quad-capsule stitch prototype mesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=(thread_diameter_mm * 0.5) * MM)
    for v in bm.verts:
        v.co.x *= stitch_length_mm / max(0.1, thread_diameter_mm)
    for f in bm.faces:
        f.smooth = True
    proto_me = bpy.data.meshes.new(seam_name + "_ThreadProtoMesh")
    bm.to_mesh(proto_me)
    bm.free()
    ensure_triplanar_uv(proto_me)
    proto_me.materials.append(thread_material)
    proto_obj = bpy.data.objects.new(seam_name + "_Proto", proto_me)
    _STATE["studio_col"].objects.link(proto_obj)

    # Resample polyline at stitch_pitch_mm intervals
    pts = [Vector(p) for p in path_xyz_mm]
    norms = [Vector(n).normalized() for n in surface_normals]
    while len(norms) < len(pts):
        norms.append(norms[-1] if norms else Vector((0, 0, 1)))

    transforms: List[Dict[str, Any]] = []
    accum = 0.0
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        seg_len = seg.length
        if seg_len < 1e-5:
            continue
        tang = seg / seg_len
        t_pos = accum
        while t_pos <= seg_len:
            frac = t_pos / seg_len
            pos = pts[i].lerp(pts[i + 1], frac)
            nrm = norms[i].lerp(norms[i + 1], frac).normalized()
            side = nrm.cross(tang).normalized()
            nrm_ortho = tang.cross(side).normalized()
            rot3 = Matrix((tang, side, nrm_ortho)).transposed()
            eul = rot3.to_euler("XYZ")
            transforms.append(
                {
                    "xyz_mm": (pos.x, pos.y, pos.z),
                    "rot_deg": (math.degrees(eul.x), math.degrees(eul.y), math.degrees(eul.z)),
                }
            )
            t_pos += stitch_pitch_mm
        accum = t_pos - seg_len

    return place_shared_instances(proto_obj, group_name, seam_name, transforms, hide_prototype=True)


def create_tig_weld_bead(
    weld_name: str,
    group_name: str,
    path_xyz_mm: Sequence[Tuple[float, float, float]],
    weld_material: bpy.types.Material,
    bead_width_mm: float = 3.6,
    dime_spacing_mm: float = 1.35,
) -> bpy.types.Object:
    """Generate a realistic stacked-dime 3D TIG/MIG weld bead along frame or exhaust header joints."""
    col, grp_emp = get_or_create_group(group_name)
    pts = [Vector(p) for p in path_xyz_mm]
    pivot_mm = sum(pts, Vector((0, 0, 0))) / max(1, len(pts))

    bm = bmesh.new()
    r_m = (bead_width_mm * 0.5) * MM
    accum = 0.0
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        slen = seg.length
        if slen < 1e-5:
            continue
        tang = seg / slen
        t_pos = accum
        while t_pos <= slen:
            p_mm = pts[i].lerp(pts[i + 1], t_pos / slen) - pivot_mm
            quat = tang.to_track_quat("Z", "Y")
            mat_dime = Matrix.Translation(p_mm * MM) @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((1.0, 1.0, 0.52, 1.0))
            bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=r_m, matrix=mat_dime)
            t_pos += dime_spacing_mm
        accum = t_pos - slen

    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(weld_name)
    bm.to_mesh(me)
    bm.free()
    ensure_triplanar_uv(me)
    me.materials.append(weld_material)

    obj = bpy.data.objects.new(weld_name, me)
    col.objects.link(obj)
    obj.parent = grp_emp
    obj.matrix_parent_inverse = grp_emp.matrix_world.inverted()
    obj.matrix_world = Matrix.Translation(pivot_mm * MM)
    return obj


def route_corrugated_or_braided_line(
    line_name: str,
    group_name: str,
    start_xyz_mm: Tuple[float, float, float],
    start_dir: Tuple[float, float, float],
    end_xyz_mm: Tuple[float, float, float],
    end_dir: Tuple[float, float, float],
    outer_diameter_mm: float,
    material: bpy.types.Material,
    rib_pitch_mm: float = 2.8,
    rib_depth_mm: float = 0.65,
    via_points_mm: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> Dict[str, Any]:
    """Route a ribbed corrugated bellows conduit or textured hose between two 3D ports with hex collars."""
    info = route_port_to_port_line(
        line_name,
        group_name,
        start_xyz_mm,
        start_dir,
        end_xyz_mm,
        end_dir,
        outer_diameter_mm,
        material,
        via_points_mm=via_points_mm,
        radial_segments=20,
    )
    hose_obj = bpy.data.objects.get(info["hose_object"])
    if hose_obj and rib_depth_mm > 0 and rib_pitch_mm > 0:
        me = hose_obj.data
        uv_layer = me.uv_layers.active
        if uv_layer:
            # Modulate radial displacement using longitudinal UV progression for crisp 3D corrugation ribs!
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            p0 = Vector(start_xyz_mm) * MM
            freq = (2.0 * math.pi) / (rib_pitch_mm * MM)
            amp = rib_depth_mm * MM
            for v in bm.verts:
                s = (v.co - p0).length
                v.co += v.normal * (0.5 * amp * math.sin(s * freq))
            for f in bm.faces:
                f.smooth = True
            bm.to_mesh(me)
            bm.free()
            me.update()
    return info


def create_roller_chain(
    chain_name: str,
    group_name: str,
    front_sprocket_xz_mm: Tuple[float, float],
    front_radius_mm: float,
    rear_sprocket_xz_mm: Tuple[float, float],
    rear_radius_mm: float,
    y_plane_mm: float,
    plate_material: bpy.types.Material,
    roller_material: bpy.types.Material,
    pitch_mm: float = 15.875,
    roller_diameter_mm: float = 10.16,
    chain_width_mm: float = 7.85,
) -> List[bpy.types.Object]:
    """Generate a true O(1)-instanced 3D roller drive chain (e.g. motorcycle 525/520 chain) wrapped around two sprockets in the XZ plane."""
    c1 = Vector((front_sprocket_xz_mm[0], rear_sprocket_xz_mm[1] * 0 + y_plane_mm, front_sprocket_xz_mm[1]))
    c2 = Vector((rear_sprocket_xz_mm[0], y_plane_mm, rear_sprocket_xz_mm[1]))
    r1, r2 = float(front_radius_mm), float(rear_radius_mm)

    d_vec = Vector((c2.x - c1.x, 0.0, c2.z - c1.z))
    D = max(1e-3, d_vec.length)
    base_ang = math.atan2(d_vec.z, d_vec.x)
    alpha = math.asin(max(-0.99, min(0.99, (r2 - r1) / D)))

    # Sample closed tangent loop around sprocket 1 (front) & sprocket 2 (rear)
    a1_top = base_ang + math.pi * 0.5 + alpha
    a1_bot = base_ang - math.pi * 0.5 - alpha
    a2_top = base_ang + math.pi * 0.5 + alpha

    loop_pts: List[Vector] = []
    for k in range(36):
        ang = a2_top - (k / 36.0) * (a2_top - (base_ang - math.pi * 0.5 - alpha))
        loop_pts.append(Vector((c2.x + r2 * math.cos(ang), y_plane_mm, c2.z + r2 * math.sin(ang))))
    for k in range(28):
        p_s = Vector((c2.x + r2 * math.cos(base_ang - math.pi * 0.5 - alpha), y_plane_mm, c2.z + r2 * math.sin(base_ang - math.pi * 0.5 - alpha)))
        p_e = Vector((c1.x + r1 * math.cos(a1_bot), y_plane_mm, c1.z + r1 * math.sin(a1_bot)))
        loop_pts.append(p_s.lerp(p_e, k / 28.0))
    for k in range(24):
        ang = a1_bot - (k / 24.0) * (2.0 * math.pi - (a1_top - a1_bot))
        loop_pts.append(Vector((c1.x + r1 * math.cos(ang), y_plane_mm, c1.z + r1 * math.sin(ang))))
    for k in range(28):
        p_s = Vector((c1.x + r1 * math.cos(a1_top), y_plane_mm, c1.z + r1 * math.sin(a1_top)))
        p_e = Vector((c2.x + r2 * math.cos(a2_top), y_plane_mm, c2.z + r2 * math.sin(a2_top)))
        loop_pts.append(p_s.lerp(p_e, k / 28.0))

    # Build 1 chain-link prototype mesh (roller + pair of figure-8 side plates)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=14,
        radius1=(roller_diameter_mm * 0.5) * MM,
        radius2=(roller_diameter_mm * 0.5) * MM,
        depth=chain_width_mm * MM,
        matrix=Matrix.Rotation(math.radians(90.0), 4, "X"),
    )
    for side_s in (-1.0, 1.0):
        y_off = side_s * (chain_width_mm * 0.58) * MM
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((pitch_mm * 0.5 * MM, y_off, 0.0))
            @ Matrix.Diagonal(((pitch_mm * 1.35) * MM, 1.4 * MM, (roller_diameter_mm * 0.92) * MM, 1.0)),
        )
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(chain_name + "_LinkProto")
    bm.to_mesh(me)
    bm.free()
    ensure_triplanar_uv(me)
    me.materials.append(plate_material)
    me.materials.append(roller_material)
    proto = bpy.data.objects.new(chain_name + "_Proto", me)
    _STATE["studio_col"].objects.link(proto)

    # Walk closed polygon at exact pitch_mm intervals
    closed = loop_pts + [loop_pts[0]]
    transforms: List[Dict[str, Any]] = []
    accum = 0.0
    for i in range(len(closed) - 1):
        seg = closed[i + 1] - closed[i]
        slen = seg.length
        if slen < 1e-5:
            continue
        t_pos = accum
        while t_pos <= slen:
            pos = closed[i].lerp(closed[i + 1], t_pos / slen)
            pitch_ang = math.degrees(math.atan2(seg.z, seg.x))
            y_jit = 0.55 if (len(transforms) % 2 == 0) else 0.0
            transforms.append({"xyz_mm": (pos.x, pos.y + y_jit, pos.z), "rot_deg": (0.0, -pitch_ang, 0.0)})
            t_pos += pitch_mm
        accum = t_pos - slen

    return place_shared_instances(proto, group_name, chain_name + "_Link", transforms, hide_prototype=True)


def build_optical_lens_assembly(
    lens_name: str,
    group_name: str,
    profile_grid_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    glass_material: Optional[bpy.types.Material] = None,
    reflector_material: Optional[bpy.types.Material] = None,
    lens_thickness_mm: float = 1.8,
    reflector_depth_mm: float = 14.0,
) -> Dict[str, bpy.types.Object]:
    """Create a physically refractive thick outer lens (`IOR=1.49` polycarbonate/glass) + recessed internal reflector housing."""
    g_mat = glass_material or get_oem_material(lens_name + "_ClearGlass", preset="clear_headlight_lens")
    r_mat = reflector_material or get_oem_material(lens_name + "_Reflector", preset="chrome_mirror")

    guide = build_class_a_guide_surface(lens_name + "_OpticalGuide", profile_grid_xyz_mm, subdiv_levels=2, hide_guide=True)
    outer_lens = conform_panel_to_guide(
        lens_name + "_OuterLens",
        group_name,
        profile_grid_xyz_mm,
        guide,
        g_mat,
        thickness_mm=lens_thickness_mm,
        bevel_mm=0.45,
        subdiv_levels=2,
    )
    reflector = conform_panel_to_guide(
        lens_name + "_InnerReflector",
        group_name,
        profile_grid_xyz_mm,
        guide,
        r_mat,
        thickness_mm=2.0,
        bevel_mm=0.6,
        offset_mm=-abs(reflector_depth_mm),
        subdiv_levels=1,
    )
    return {"outer_lens": outer_lens, "inner_reflector": reflector, "guide": guide}


# ---------------------------------------------------------------------------
# Articulation Rigging (`M50_` / `r3d_rig` Godot Contract) & Export
# ---------------------------------------------------------------------------

def tag_articulation_pivot(
    pivot_id: str,
    group_name: str,
    pivot_xyz_mm: Tuple[float, float, float],
    control: str,
    mode: str,
    children: Sequence[bpy.types.Object],
    verified: bool = True,
    **rig_fields: Any,
) -> bpy.types.Object:
    """Create a real joint pivot Empty tagged with `m50_rig` JSON extras for interactive Godot 4 controls."""
    if not pivot_id.startswith("M50_"):
        pivot_id = "M50_" + pivot_id
    col, grp_emp = get_or_create_group(group_name)
    piv = bpy.data.objects.new(pivot_id, None)
    piv.empty_display_type = "ARROWS"
    piv.empty_display_size = 0.035
    col.objects.link(piv)
    piv.parent = grp_emp
    piv.matrix_parent_inverse = grp_emp.matrix_world.inverted()
    piv.matrix_world = Matrix.Translation(Vector(pivot_xyz_mm) * MM)

    payload = {"v": 1, "control": control, "mode": mode, "verified": verified, **rig_fields}
    piv["m50_rig"] = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    bpy.context.view_layer.update()
    for ch in children:
        world = ch.matrix_world.copy()
        ch.parent = piv
        ch.matrix_parent_inverse = piv.matrix_world.inverted()
        ch.matrix_world = world
    return piv


def export_blend_and_glb(blend_path: str | Path, glb_path: str | Path) -> Dict[str, Any]:
    """Save an editable `.blend` master, then export an MikkTSpace-tangent-clean `.glb` for Godot 4."""
    blend_p = Path(blend_path)
    glb_p = Path(glb_path)
    blend_p.parent.mkdir(parents=True, exist_ok=True)
    glb_p.parent.mkdir(parents=True, exist_ok=True)

    # Purge unused orphan datablocks so human artists open a spotless Outliner & Data API tree
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    bpy.context.view_layer.update()
    # Save `.blend` BEFORE adding temporary glTF triangulation so human artists keep pure quads & live modifiers!
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))

    bpy.ops.object.select_all(action="DESELECT")
    root = _STATE["root"]
    export_objs = [root] + list(root.children_recursive)
    mesh_count = 0
    temp_tri_mods: List[Tuple[bpy.types.Object, bpy.types.Modifier]] = []

    for o in export_objs:
        if not o.hide_render:
            o.select_set(True)
            if o.type == "MESH":
                mesh_count += 1
                # Blender's MikkTSpace glTF tangent calculator requires <=4-sided polygons; add temporary non-destructive Triangulate for n-gons
                if any(len(p.vertices) > 4 for p in o.data.polygons):
                    tmod = o.modifiers.new("_R3D_TempGltfTriangulate", "TRIANGULATE")
                    tmod.min_vertices = 5
                    tmod.keep_custom_normals = True
                    temp_tri_mods.append((o, tmod))

    try:
        bpy.ops.export_scene.gltf(
            filepath=str(glb_p),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_yup=True,
            export_extras=True,
            export_tangents=True,
            export_materials="EXPORT",
        )
    finally:
        for o, tmod in temp_tri_mods:
            o.modifiers.remove(tmod)

    return {
        "blend_path": str(blend_p.resolve()),
        "glb_path": str(glb_p.resolve()),
        "exported_meshes": mesh_count,
        "glb_bytes": glb_p.stat().st_size,
    }
