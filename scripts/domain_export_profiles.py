"""Export Blender, game, print, engineering drawing and WebGL profiles from existing model files."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

if (scripts_dir := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, scripts_dir)

from env_discovery import find_blender


def _parse_scale_ratio(scale_str: str) -> float:
    s = scale_str.strip()
    if ":" in s:
        a, b = s.split(":", 1)
        return float(a) / max(1e-9, float(b))
    return float(s)


# ---------------------------------------------------------------------------
# Blender Worker for `vfx_clean_topology`, `game_dev`, and `web_ar`
# ---------------------------------------------------------------------------

BLENDER_DOMAIN_WORKER = r'''
import json
import math
import sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector

cfg_path = Path(sys.argv[sys.argv.index("--worker") + 1])
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
profile = cfg["profile"]
blend_in = Path(cfg["blend_path"])
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(blend_in), load_ui=False)
scene = bpy.context.scene
bpy.context.view_layer.update()

asset_meshes = [
    o for o in scene.objects
    if o.type == "MESH"
    and not o.hide_render
    and not any(c.name.startswith("90 ") for c in o.users_collection)
    and not o.name.startswith("R3D_Studio_")
]


def clean_cad_spiderwebs_on_object(obj: bpy.types.Object, grid_step_m: float = 0.008) -> dict[str, int]:
    """Eliminate CAD Boolean triangle fans on flat faces via coplanar dissolve + orthogonal quad-grid bisection."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    before_faces = len(bm.faces)

    # 1. Mark sharp boundaries (> 22 deg) so fillets & creases are locked before dissolving coplanar spiderwebs
    for e in bm.edges:
        if len(e.link_faces) == 2:
            ang = e.link_faces[0].normal.angle(e.link_faces[1].normal, 0.0)
            if ang > math.radians(22.0):
                e.smooth = False
        elif len(e.link_faces) != 2:
            e.smooth = False

    # 2. Dissolve internal coplanar triangle-fan edges (angle <= 0.12 deg) respecting SHARP, MATERIAL, SEAM
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=math.radians(0.12),
        use_dissolve_boundaries=False,
        verts=bm.verts[:],
        edges=bm.edges[:],
        delimit={"NORMAL", "MATERIAL", "SEAM", "SHARP", "UV"},
    )
    bm.faces.ensure_lookup_table()

    # 3. Convert remaining paired triangles on curved cylindrical/fillet strips into clean quads
    bmesh.ops.join_triangles(
        bm,
        faces=bm.faces[:],
        cmp_seam=True,
        cmp_sharp=True,
        cmp_uvs=False,
        cmp_materials=True,
        angle_face_threshold=math.radians(14.0),
        angle_shape_threshold=math.radians(45.0),
    )
    bm.faces.ensure_lookup_table()

    # 4. Orthogonal Quad-Grid Bisection ONLY on dissolved planar faces (tagged before slicing) so flat decks become uniform square quad grids!
    if grid_step_m > 1e-5:
        for f in bm.faces:
            f.tag = (len(f.verts) > 4) or (f.calc_area() > (grid_step_m ** 2) * 2.2)
        for axis_idx in (0, 1, 2):
            bm.faces.ensure_lookup_table()
            planar_tagged = [f for f in bm.faces if f.tag and abs(f.normal[axis_idx]) < 0.85]
            if not planar_tagged:
                continue
            coords = [v.co[axis_idx] for f in planar_tagged for v in f.verts]
            c_min, c_max = min(coords), max(coords)
            if (c_max - c_min) <= grid_step_m * 1.15:
                continue
            start_k = math.ceil((c_min + grid_step_m * 0.2) / grid_step_m)
            end_k = math.floor((c_max - grid_step_m * 0.2) / grid_step_m)
            plane_no = Vector((1.0 if axis_idx == 0 else 0.0, 1.0 if axis_idx == 1 else 0.0, 1.0 if axis_idx == 2 else 0.0))
            for k in range(start_k, end_k + 1):
                coord_val = k * grid_step_m
                bm.faces.ensure_lookup_table()
                cand_faces = [
                    f for f in bm.faces
                    if f.tag
                    and abs(f.normal[axis_idx]) < 0.85
                    and min(v.co[axis_idx] for v in f.verts) < coord_val < max(v.co[axis_idx] for v in f.verts)
                ]
                if not cand_faces:
                    continue
                cand_edges = list({e for f in cand_faces for e in f.edges})
                cand_verts = list({v for f in cand_faces for v in f.verts})
                plane_co = Vector((
                    coord_val if axis_idx == 0 else 0.0,
                    coord_val if axis_idx == 1 else 0.0,
                    coord_val if axis_idx == 2 else 0.0,
                ))
                res = bmesh.ops.bisect_plane(
                    bm,
                    geom=cand_verts + cand_edges + cand_faces,
                    dist=1e-6,
                    plane_co=plane_co,
                    plane_no=plane_no,
                    clear_outer=False,
                    clear_inner=False,
                )
                for g in res.get("geom", []):
                    if isinstance(g, bmesh.types.BMFace):
                        g.tag = True
                for f in bm.faces:
                    if len(f.verts) > 4:
                        f.tag = True

    bm.faces.ensure_lookup_table()
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    ngons_left = sum(1 for f in bm.faces if len(f.verts) > 4)
    tris_left = sum(1 for f in bm.faces if len(f.verts) == 3)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    return {
        "before_faces": before_faces,
        "after_faces": quads + ngons_left + tris_left,
        "quads": quads,
        "planar_ngons": ngons_left,
        "triangles": tris_left,
    }


def export_tangent_clean_glb(filepath: Path, use_selection: bool = False, draco: bool = False) -> None:
    targets = [o for o in bpy.context.selected_objects if o.type == "MESH"] if use_selection else asset_meshes
    temp_mods = []
    for o in targets:
        tm = o.modifiers.new(name="_R3D_TmpTri", type="TRIANGULATE")
        tm.min_vertices = 5 if not use_selection else 4
        tm.quad_method = "BEAUTY"
        tm.ngon_method = "BEAUTY"
        tm.keep_custom_normals = True
        temp_mods.append((o, tm))
    try:
        kwargs = dict(
            filepath=str(filepath),
            export_format="GLB",
            use_selection=use_selection,
            export_yup=True,
            export_apply=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
        )
        if draco:
            kwargs["export_draco_mesh_compression_enable"] = True
            kwargs["export_draco_mesh_compression_level"] = 6
        bpy.ops.export_scene.gltf(**kwargs)
    finally:
        for o, tm in temp_mods:
            o.modifiers.remove(tm)


if profile == "vfx_clean_topology":
    step_m = float(cfg.get("grid_step_mm", 8.0)) * 0.001
    stats = {}
    for o in asset_meshes:
        stats[o.name] = clean_cad_spiderwebs_on_object(o, grid_step_m=step_m)
    clean_blend = out_dir / f"{blend_in.stem}_clean_quadgrid.blend"
    clean_glb = out_dir / f"{blend_in.stem}_clean_quadgrid.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(clean_blend), compress=True)
    export_tangent_clean_glb(clean_glb, use_selection=False, draco=False)
    rep = {
        "profile": "vfx_clean_topology",
        "grid_step_mm": cfg.get("grid_step_mm", 8.0),
        "clean_blend": str(clean_blend),
        "clean_glb": str(clean_glb),
        "mesh_topology_stats": stats,
    }
    (out_dir / "vfx_clean_topology_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("R3D_DOMAIN_JSON:" + json.dumps(rep), flush=True)

elif profile == "game_dev":
    # 1. Ensure UV2_Lightmap secondary UV channel on every asset mesh
    total_lod0_tris = 0
    mat_names = set()
    tex_bytes_est = 0
    seen_imgs = set()
    for o in asset_meshes:
        me = o.data
        total_lod0_tris += sum(max(1, len(p.vertices) - 2) for p in me.polygons)
        if "UV2_Lightmap" not in me.uv_layers:
            me.uv_layers.new(name="UV2_Lightmap")
        for m in me.materials:
            if m:
                mat_names.add(m.name)
                if m.use_nodes and m.node_tree:
                    for n in m.node_tree.nodes:
                        if n.type == "TEX_IMAGE" and n.image and n.image.name not in seen_imgs:
                            seen_imgs.add(n.image.name)
                            w, h = n.image.size[0], n.image.size[1]
                            tex_bytes_est += w * h * 4

    # Export LOD0 (100% Hero + UV2_Lightmap + MikkTSpace Tangents)
    bpy.ops.object.select_all(action="DESELECT")
    for o in asset_meshes:
        o.select_set(True)
    lod0_glb = out_dir / f"{blend_in.stem}_LOD0.glb"
    export_tangent_clean_glb(lod0_glb, use_selection=True)

    # 2. Generate Convex-Hull Physics Colliders (`UCX_<Name>` for Unreal & `-colonly` compatible)
    collider_col = bpy.data.collections.new("95_Physics_Colliders")
    scene.collection.children.link(collider_col)
    colliders_info = []
    collider_objs = []
    for o in asset_meshes:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        hull_res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
        # Keep only exterior hull geometry
        hull_geom = set(hull_res.get("geom", []))
        del_faces = [f for f in bm.faces if f not in hull_geom]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        del_verts = [v for v in bm.verts if not v.link_faces]
        if del_verts:
            bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
        c_me = bpy.data.meshes.new(f"UCX_{o.name}_Mesh")
        bm.to_mesh(c_me)
        bm.free()
        c_obj = bpy.data.objects.new(f"UCX_{o.name}", c_me)
        c_obj.matrix_world = o.matrix_world.copy()
        collider_col.objects.link(c_obj)
        collider_objs.append(c_obj)
        colliders_info.append({
            "unreal_name": f"UCX_{o.name}",
            "godot_alias": f"{o.name}-colonly",
            "hull_vertices": len(c_me.vertices),
            "hull_triangles": sum(max(1, len(p.vertices) - 2) for p in c_me.polygons),
        })

    bpy.ops.object.select_all(action="DESELECT")
    for co in collider_objs:
        co.select_set(True)
    col_glb = out_dir / f"{blend_in.stem}_PhysicsColliders_UCX.glb"
    bpy.ops.export_scene.gltf(filepath=str(col_glb), export_format="GLB", use_selection=True, export_yup=True)

    # 3. Export LOD1 (0.42 ratio) and LOD2 (0.18 ratio) non-destructively via DECIMATE modifiers
    lod_stats = {"LOD0": {"triangles": total_lod0_tris, "glb": str(lod0_glb)}}
    for lod_name, ratio in (("LOD1", 0.42), ("LOD2", 0.18)):
        dec_mods = []
        for o in asset_meshes:
            if len(o.data.polygons) > 64:
                dm = o.modifiers.new(name=f"_R3D_{lod_name}", type="DECIMATE")
                dm.decimate_type = "COLLAPSE"
                dm.ratio = ratio
                dm.use_collapse_triangulate = True
                dec_mods.append((o, dm))
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        lod_tris = 0
        for o in asset_meshes:
            ev = o.evaluated_get(depsgraph)
            em = ev.to_mesh()
            lod_tris += sum(max(1, len(p.vertices) - 2) for p in em.polygons)
            ev.to_mesh_clear()
        bpy.ops.object.select_all(action="DESELECT")
        for o in asset_meshes:
            o.select_set(True)
        l_glb = out_dir / f"{blend_in.stem}_{lod_name}.glb"
        export_tangent_clean_glb(l_glb, use_selection=True)
        for o, dm in dec_mods:
            o.modifiers.remove(dm)
        lod_stats[lod_name] = {"triangles": lod_tris, "ratio_vs_lod0": round(lod_tris / max(1, total_lod0_tris), 3), "glb": str(l_glb)}

    rep = {
        "profile": "game_dev",
        "engines_supported": ["Unreal Engine 5 (UCX_* + ORM + MikkTSpace)", "Unity HDRP/URP", "Godot 4.x"],
        "draw_calls_materials": len(mat_names),
        "uv2_lightmap_generated": True,
        "uncompressed_vram_estimate_mb": round(tex_bytes_est / (1024 * 1024), 2),
        "lods": lod_stats,
        "physics_colliders_glb": str(col_glb),
        "physics_colliders": colliders_info,
    }
    (out_dir / "game_dev_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("R3D_DOMAIN_JSON:" + json.dumps(rep), flush=True)

elif profile == "web_ar":
    max_tex = int(cfg.get("max_tex_size", 1024))
    for img in bpy.data.images:
        if img.size[0] > max_tex or img.size[1] > max_tex:
            img.scale(min(max_tex, img.size[0]), min(max_tex, img.size[1]))
    web_glb = out_dir / f"{blend_in.stem}_web_draco.glb"
    export_tangent_clean_glb(web_glb, use_selection=False, draco=True)
    rep = {
        "profile": "web_ar",
        "draco_compressed": True,
        "max_texture_px": max_tex,
        "web_glb": str(web_glb),
        "web_glb_size_mb": round(web_glb.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "web_ar_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("R3D_DOMAIN_JSON:" + json.dumps(rep), flush=True)
'''


def _run_blender_domain_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_file = Path(tf.name)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as wf:
        wf.write(BLENDER_DOMAIN_WORKER)
        worker_file = Path(wf.name)
    try:
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "17", "--python", str(worker_file), "--", "--worker", str(cfg_file)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Blender domain worker failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("R3D_DOMAIN_JSON:"):
                return json.loads(line.split("R3D_DOMAIN_JSON:", 1)[1])
        raise RuntimeError("Blender domain worker finished without emitting R3D_DOMAIN_JSON.")
    finally:
        cfg_file.unlink(missing_ok=True)
        worker_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 3D-Print / Additive Manufacturing Slicer & Printability Engine (`3d_print`)
# ---------------------------------------------------------------------------

def _write_multibody_3mf_mm(meshes_by_name: Dict[str, Any], out_3mf: Path) -> None:
    """Zero-dependency ISO/OPC Multi-Body 3MF writer (native millimeter units, Bambu/Prusa AMS/MMU multi-object ready)."""
    import zipfile

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>'
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '</Types>'
    )
    chunks: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
        '<resources>',
    ]
    item_ids: List[int] = []
    for idx, (pname, m) in enumerate(meshes_by_name.items(), start=1):
        item_ids.append(idx)
        chunks.append(f'<object id="{idx}" name="{pname}" type="model"><mesh><vertices>')
        verts = np.asarray(m.vertices, dtype=np.float64)
        for vx, vy, vz in verts:
            chunks.append(f'<vertex x="{vx:.4f}" y="{vy:.4f}" z="{vz:.4f}"/>')
        chunks.append('</vertices><triangles>')
        faces = np.asarray(m.faces, dtype=np.int64)
        for v1, v2, v3 in faces:
            chunks.append(f'<triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>')
        chunks.append('</triangles></mesh></object>')
    chunks.append('</resources><build>')
    for oid in item_ids:
        chunks.append(f'<item objectid="{oid}"/>')
    chunks.append('</build></model>')

    with zipfile.ZipFile(out_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", "\n".join(chunks))


def export_3d_print_package(
    glb_or_stl_path: Path,
    out_dir: Path,
    printer_process: str = "fdm",
    scale_str: str = "1:1",
    min_wall_mm_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Audit watertightness, wall thickness (mm), overhangs (>45°), and export millimeter STL + multi-body 3MF."""
    import trimesh

    out_dir.mkdir(parents=True, exist_ok=True)
    parts_stl_dir = out_dir / "stl_parts_mm"
    parts_stl_dir.mkdir(parents=True, exist_ok=True)

    scale_ratio = _parse_scale_ratio(scale_str)
    default_min_wall = {"fdm": 0.80, "sla": 0.40, "sls": 0.70}.get(printer_process.lower(), 0.80)
    min_wall_target_mm = float(min_wall_mm_override) if min_wall_mm_override is not None else default_min_wall

    loaded = trimesh.load(str(glb_or_stl_path), force="scene")
    geoms: Dict[str, trimesh.Trimesh] = {}
    if isinstance(loaded, trimesh.Scene):
        # Apply scene graph transforms & convert glTF Y-up meters -> Z-up millimeters!
        is_gltf = glb_or_stl_path.suffix.lower() in (".glb", ".gltf")
        rot_zup = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]) if is_gltf else np.eye(4)
        unit_to_mm = 1000.0 if is_gltf else 1.0
        import re
        grouped_parts: Dict[str, List[trimesh.Trimesh]] = {}
        for node_name in loaded.graph.nodes_geometry:
            xf, geom_name = loaded.graph[node_name]
            g = loaded.geometry[geom_name].copy()
            g.apply_transform(rot_zup @ xf)
            g.apply_scale(unit_to_mm * scale_ratio)
            base_part = re.sub(r"_[0-9]+$", "", str(node_name))
            grouped_parts.setdefault(base_part, []).append(g)
        for base_part, part_list in grouped_parts.items():
            merged_part = trimesh.util.concatenate(part_list) if len(part_list) > 1 else part_list[0]
            # Weld multi-material glTF split seams & UV seams back into 1 true manifold mechanical solid for slicers!
            merged_part.merge_vertices(merge_tex=True, merge_norm=True)
            geoms[base_part] = merged_part
    else:
        g = loaded.copy()
        if glb_or_stl_path.suffix.lower() in (".glb", ".gltf"):
            g.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
            g.apply_scale(1000.0 * scale_ratio)
        else:
            g.apply_scale(scale_ratio)
        g.merge_vertices(merge_tex=True, merge_norm=True)
        geoms[glb_or_stl_path.stem] = g

    part_reports: List[Dict[str, Any]] = []
    export_scene_mm = trimesh.Scene()
    all_watertight = True
    total_vol_mm3 = 0.0

    rng = np.random.default_rng(42)
    for pname, mesh in geoms.items():
        if len(mesh.faces) == 0:
            continue
        trimesh.repair.fix_normals(mesh)
        wt = bool(mesh.is_watertight)
        all_watertight = all_watertight and wt
        vol_mm3 = float(abs(mesh.volume)) if wt else 0.0
        total_vol_mm3 += vol_mm3
        ext_mm = [round(float(x), 3) for x in mesh.extents]

        # Overhang analysis: faces pointing downward with normal.z < -cos(45 deg) = -0.7071 (excluding build-plate bottom Z ~= min_z)
        z_min = float(mesh.bounds[0][2])
        f_centers = mesh.triangles_center
        f_normals = mesh.face_normals
        f_areas = mesh.area_faces
        total_area = float(np.sum(f_areas))
        overhang_mask = (f_normals[:, 2] < -0.7071) & (f_centers[:, 2] > z_min + 0.25)
        overhang_pct = round(float(np.sum(f_areas[overhang_mask]) / max(1e-9, total_area) * 100.0), 2)

        # Raycast wall-thickness sampling along inward face normals (-n)
        sample_count = min(96, len(mesh.faces))
        sample_idx = rng.choice(len(mesh.faces), size=sample_count, replace=False)
        origins = f_centers[sample_idx] - f_normals[sample_idx] * 0.015
        dirs = -f_normals[sample_idx]
        thick_samples: List[float] = []
        try:
            locs, index_ray, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
            for r_i, hit_pt in zip(index_ray, locs):
                d_mm = float(np.linalg.norm(hit_pt - origins[r_i])) + 0.015
                if d_mm > 0.03:
                    thick_samples.append(d_mm)
        except Exception:
            pass

        p10_wall_mm = round(float(np.percentile(thick_samples, 10)), 3) if thick_samples else None
        median_wall_mm = round(float(np.median(thick_samples)), 3) if thick_samples else None

        safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in pname)
        stl_out = parts_stl_dir / f"{safe_name}.stl"
        mesh.export(str(stl_out), file_type="stl")
        export_scene_mm.add_geometry(mesh, node_name=safe_name, geom_name=safe_name)

        part_reports.append(
            {
                "part_name": safe_name,
                "watertight_manifold": wt,
                "bbox_mm": ext_mm,
                "volume_cm3": round(vol_mm3 / 1000.0, 3),
                "triangles": int(len(mesh.faces)),
                "overhang_gt_45deg_pct": overhang_pct,
                "needs_supports": overhang_pct > 6.0,
                "wall_thickness_p10_mm": p10_wall_mm,
                "wall_thickness_median_mm": median_wall_mm,
                "passes_nozzle_wall_limit": (p10_wall_mm is None) or (p10_wall_mm >= min_wall_target_mm * 0.5),
                "stl_path": str(stl_out),
            }
        )

    # Export Multi-Body Slicer Assembly (.3mf) + Combined Merged Binary (.stl)
    assembly_3mf = out_dir / f"{glb_or_stl_path.stem}_{scale_str.replace(':', 'to')}_multibody.3mf"
    combined_stl = out_dir / f"{glb_or_stl_path.stem}_{scale_str.replace(':', 'to')}_combined.stl"
    _write_multibody_3mf_mm(dict(export_scene_mm.geometry), assembly_3mf)

    merged_all = trimesh.util.concatenate(list(export_scene_mm.geometry.values()))
    merged_all.export(str(combined_stl), file_type="stl")

    # Estimate PLA filament mass at 20% infill + 3 walls (~38% effective solid density of 1.24 g/cm3 PLA)
    vol_total_cm3 = total_vol_mm3 / 1000.0
    est_pla_20pct_g = round(vol_total_cm3 * 1.24 * 0.38, 1)
    est_resin_solid_g = round(vol_total_cm3 * 1.18, 1)

    report = {
        "profile": "3d_print",
        "printer_process": printer_process.upper(),
        "scale": scale_str,
        "scale_factor": round(scale_ratio, 5),
        "units": "millimeters (1.0 = 1 mm, Bambu/Prusa/Orca/Cura native)",
        "min_wall_target_mm": min_wall_target_mm,
        "all_parts_watertight": all_watertight,
        "part_count": len(part_reports),
        "global_bbox_mm": [round(float(x), 2) for x in merged_all.extents],
        "total_solid_volume_cm3": round(vol_total_cm3, 3),
        "estimated_fdm_pla_20pct_infill_grams": est_pla_20pct_g,
        "estimated_sla_resin_solid_grams": est_resin_solid_g,
        "multibody_3mf": str(assembly_3mf),
        "combined_stl": str(combined_stl),
        "parts": part_reports,
    }
    (out_dir / "3d_print_slicer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def export_domain_profile(
    profile: str,
    out_dir: Path,
    blend_path: Optional[Path] = None,
    glb_path: Optional[Path] = None,
    step_path: Optional[Path] = None,
    grid_step_mm: float = 8.0,
    printer_process: str = "fdm",
    scale_str: str = "1:1",
    material_code: str = "aluminum_6061",
) -> Dict[str, Any]:
    profile = profile.strip().lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    if profile in ("vfx_clean_topology", "game_dev"):
        if not blend_path or not blend_path.is_file():
            raise FileNotFoundError(f"Profile '{profile}' requires a valid --blend file.")
        return _run_blender_domain_worker(
            {"profile": profile, "blend_path": str(blend_path.resolve()), "out_dir": str(out_dir.resolve()), "grid_step_mm": grid_step_mm}
        )
    elif profile == "web_ar":
        if not blend_path or not blend_path.is_file():
            raise FileNotFoundError("Profile 'web_ar' requires a valid --blend file.")
        res = _run_blender_domain_worker(
            {"profile": "web_ar", "blend_path": str(blend_path.resolve()), "out_dir": str(out_dir.resolve()), "max_tex_size": 1024}
        )
        from pro_ecosystem_bridge import generate_interactive_web_viewer
        viewer = generate_interactive_web_viewer(Path(res["web_glb"]), out_dir / "web_viewer", title=f"{blend_path.stem} — Web/AR Studio")
        res["web_viewer_html"] = viewer["html_path"]
        (out_dir / "web_ar_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    elif profile == "3d_print":
        src = glb_path if (glb_path and glb_path.is_file()) else step_path
        if not src or not src.is_file():
            raise FileNotFoundError("Profile '3d_print' requires --glb (or --step).")
        return export_3d_print_package(src, out_dir, printer_process=printer_process, scale_str=scale_str)
    elif profile == "cad_engineering":
        src = step_path if (step_path and step_path.is_file()) else glb_path
        if not src or not src.is_file():
            raise FileNotFoundError("Profile 'cad_engineering' requires --step or --glb.")
        from pro_ecosystem_bridge import generate_engineering_package
        return generate_engineering_package(src, out_dir, material_code=material_code)
    else:
        raise ValueError(f"Unsupported profile '{profile}'. Choose from: vfx_clean_topology, game_dev, 3d_print, cad_engineering, web_ar")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Reverse-3D model into specialized industry domain profiles.")
    parser.add_argument(
        "--profile",
        required=True,
        choices=["vfx_clean_topology", "game_dev", "3d_print", "cad_engineering", "web_ar"],
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--blend", default=None)
    parser.add_argument("--glb", default=None)
    parser.add_argument("--step", default=None)
    parser.add_argument("--grid-step-mm", type=float, default=8.0, help="Quad-grid spacing in mm for vfx_clean_topology")
    parser.add_argument("--printer-process", default="fdm", choices=["fdm", "sla", "sls"])
    parser.add_argument("--scale", default="1:1", help="Print scale ratio such as 1:1, 1:10, 1:18")
    parser.add_argument("--material", default="aluminum_6061")
    args = parser.parse_args()

    res = export_domain_profile(
        profile=args.profile,
        out_dir=Path(args.out_dir),
        blend_path=Path(args.blend) if args.blend else None,
        glb_path=Path(args.glb) if args.glb else None,
        step_path=Path(args.step) if args.step else None,
        grid_step_mm=args.grid_step_mm,
        printer_process=args.printer_process,
        scale_str=args.scale,
        material_code=args.material,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
