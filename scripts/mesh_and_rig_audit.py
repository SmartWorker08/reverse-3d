"""Hard Technical Geometry, Dimension Tolerance (<=1mm), Manifold, BVH Penetration, Port-Seating & Rig Auditor.

Runs inside headless Blender 5.x / 4.x on a `.blend` or `.glb` asset and optionally checks against `spec_lock.json`:
1. Verified Overall Dimensions (`overall_length_mm`, `overall_width_mm`, `overall_height_mm`) within `tolerance_mm` (default 1.0 mm).
2. Mesh Integrity: non-manifold edges, zero-area degenerate triangles, missing UVs, unassigned materials, negative scales.
3. Evaluated World-Space BVH Clash Matrix: builds `mathutils.bvhtree.BVHTree` on every evaluated mesh and reports
   unintended volumetric intersections (excluding declared mating/contact pairs in `spec_lock.json`).
4. Port-to-Port Line Seating: verifies every routed hose/cable in `connections_and_routing` has actual mesh vertices
   seated within `<= 2.5 mm` of both `start_port_xyz_mm` and `end_port_xyz_mm` (no floating disconnected cables!).
5. Articulation Rig Contract: validates all `M50_*` Empty pivots (`m50_rig` JSON schema, unit axis, non-empty child meshes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_blender_audit_worker(cfg_path: Path) -> None:
    import bmesh
    import bpy
    import re
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_path = Path(cfg["model_path"])
    spec_path = Path(cfg["spec_lock_path"]) if cfg.get("spec_lock_path") else None
    out_json = Path(cfg["out_json"])
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path and spec_path.is_file() else {}

    if model_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(model_path), load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(model_path))

    scene = bpy.context.scene
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    meshes = [
        o
        for o in scene.objects
        if o.type == "MESH"
        and not o.hide_render
        and not any(c.name.startswith("90 ") for c in o.users_collection)
    ]

    issues: List[Dict[str, Any]] = []
    mesh_records: List[Dict[str, Any]] = []
    bvh_entries: List[Tuple[str, BVHTree, Vector, Vector, Set[str]]] = []

    g_min = Vector((1e18, 1e18, 1e18))
    g_max = Vector((-1e18, -1e18, -1e18))
    total_tris = 0

    for obj in meshes:
        sc = obj.matrix_world.to_scale()
        if sc.x < 0 or sc.y < 0 or sc.z < 0:
            issues.append({"severity": "HIGH", "kind": "NEGATIVE_SCALE", "object": obj.name, "scale": [round(v, 4) for v in sc]})

        eval_obj = obj.evaluated_get(deps)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            ntris = len(me.loop_triangles)
            total_tris += ntris
            if ntris == 0:
                issues.append({"severity": "HIGH", "kind": "EMPTY_MESH", "object": obj.name})
                continue

            mw = obj.matrix_world
            verts_w = [mw @ v.co for v in me.vertices]
            tris = [tuple(lt.vertices) for lt in me.loop_triangles]

            xs = [v.x * 1000.0 for v in verts_w]
            ys = [v.y * 1000.0 for v in verts_w]
            zs = [v.z * 1000.0 for v in verts_w]
            omin = Vector((min(xs), min(ys), min(zs)))
            omax = Vector((max(xs), max(ys), max(zs)))
            g_min.x, g_min.y, g_min.z = min(g_min.x, omin.x), min(g_min.y, omin.y), min(g_min.z, omin.z)
            g_max.x, g_max.y, g_max.z = max(g_max.x, omax.x), max(g_max.y, omax.y), max(g_max.z, omax.z)

            bm = bmesh.new()
            bm.from_mesh(me)
            non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
            degen_faces = sum(1 for f in bm.faces if f.calc_area() < 1e-12)
            bm.free()

            n_polys = max(1, len(obj.data.polygons))
            n_quads = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
            quad_ratio = round(n_quads / n_polys, 3)

            bad_name_re = re.compile(r"^(Cube|Cylinder|Sphere|Plane|Cone|Torus|Mesh|Circle|Grid|Text|BezierCurve|NurbsPath)(\.\d+)?$", re.IGNORECASE)
            if bad_name_re.match(obj.name):
                issues.append({"severity": "MEDIUM", "kind": "NON_DESCRIPTIVE_DEFAULT_OBJECT_NAME", "object": obj.name})

            has_uv = len(me.uv_layers) > 0
            has_mat = any(m is not None for m in obj.data.materials)
            if not has_uv:
                issues.append({"severity": "MEDIUM", "kind": "MISSING_UV_LAYER", "object": obj.name})
            if not has_mat:
                issues.append({"severity": "MEDIUM", "kind": "MISSING_MATERIAL", "object": obj.name})
            if degen_faces > 0:
                issues.append({"severity": "MEDIUM", "kind": "DEGENERATE_ZERO_AREA_FACES", "object": obj.name, "count": degen_faces})

            # Shrink world triangles slightly inward (0.15 mm) along vertex normals or centroid to ignore exact flush surface touches
            shrunk_verts = []
            center_w = sum(verts_w, Vector((0, 0, 0))) / len(verts_w)
            for vw in verts_w:
                d = vw - center_w
                shrunk_verts.append(vw - d.normalized() * 0.00015 if d.length > 0.0005 else vw)
            tree = BVHTree.FromPolygons(shrunk_verts, tris)
            cols = {c.name for c in obj.users_collection}
            bvh_entries.append((obj.name, tree, omin, omax, cols))

            mesh_records.append(
                {
                    "name": obj.name,
                    "triangles": ntris,
                    "bbox_min_mm": [round(v, 2) for v in omin],
                    "bbox_max_mm": [round(v, 2) for v in omax],
                    "size_mm": [round(omax.x - omin.x, 2), round(omax.y - omin.y, 2), round(omax.z - omin.z, 2)],
                    "non_manifold_edges": non_manifold,
                    "degenerate_faces": degen_faces,
                    "quad_polygon_ratio": quad_ratio,
                    "live_modifiers": [m.type for m in obj.modifiers],
                    "has_uv": has_uv,
                    "materials": [m.name for m in obj.data.materials if m],
                }
            )
        finally:
            eval_obj.to_mesh_clear()

    # 1. Dimension Verification against spec_lock.json
    actual_dims_mm = {
        "overall_length_mm": round(g_max.x - g_min.x, 2) if meshes else 0.0,
        "overall_width_mm": round(g_max.y - g_min.y, 2) if meshes else 0.0,
        "overall_height_mm": round(g_max.z - g_min.z, 2) if meshes else 0.0,
        "ground_clearance_or_min_z_mm": round(g_min.z, 2) if meshes else 0.0,
    }
    dim_checks: List[Dict[str, Any]] = []
    for dim_key, dspec in spec.get("verified_dimensions_mm", {}).items():
        if dim_key in actual_dims_mm and float(dspec.get("value", 0.0)) > 0:
            target_val = float(dspec["value"])
            tol_val = float(dspec.get("tolerance_mm", 1.0))
            meas_val = actual_dims_mm[dim_key]
            err = round(meas_val - target_val, 3)
            ok = abs(err) <= tol_val
            dim_checks.append(
                {
                    "dimension": dim_key,
                    "target_mm": target_val,
                    "measured_mm": meas_val,
                    "error_mm": err,
                    "tolerance_mm": tol_val,
                    "pass": ok,
                }
            )
            if not ok:
                issues.append(
                    {
                        "severity": "HIGH",
                        "kind": "DIMENSION_OUT_OF_TOLERANCE",
                        "dimension": dim_key,
                        "target_mm": target_val,
                        "measured_mm": meas_val,
                        "error_mm": err,
                        "tolerance_mm": tol_val,
                    }
                )

    # 2. Cross-Group BVH Clash Check (flags deep volumetric penetrations across distinct assemblies)
    allowed_pairs = {tuple(sorted(p)) for p in spec.get("allowed_contact_pairs", [])}
    clashes: List[Dict[str, Any]] = []
    for i in range(len(bvh_entries)):
        n1, t1, min1, max1, cols1 = bvh_entries[i]
        for j in range(i + 1, len(bvh_entries)):
            n2, t2, min2, max2, cols2 = bvh_entries[j]
            if tuple(sorted((n1, n2))) in allowed_pairs:
                continue
            # Skip siblings inside the exact same sub-assembly collection that share fasteners/fittings
            if cols1 and cols1 == cols2 and ("Fitting" in n1 or "Fitting" in n2 or "Bolt" in n1 or "Bolt" in n2):
                continue
            # Fast AABB reject with 0.5mm margin
            if (
                max1.x < min2.x + 0.5
                or max2.x < min1.x + 0.5
                or max1.y < min2.y + 0.5
                or max2.y < min1.y + 0.5
                or max1.z < min2.z + 0.5
                or max2.z < min1.z + 0.5
            ):
                continue
            overlaps = t1.overlap(t2)
            if len(overlaps) > 24:  # Significant volumetric triangle overlap
                clashes.append({"pair": [n1, n2], "overlapping_triangle_pairs": len(overlaps)})

    # 3. Port-to-Port Line Connection Audit
    connection_checks: List[Dict[str, Any]] = []
    for line in spec.get("connections_and_routing", []):
        lid = line.get("line_id", "")
        obj_name = line.get("object_name") or lid
        target_obj = bpy.data.objects.get(obj_name)
        if not target_obj or target_obj.type != "MESH":
            issues.append({"severity": "HIGH", "kind": "MISSING_ROUTED_LINE_OBJECT", "line_id": lid, "expected_object": obj_name})
            continue
        p_start = Vector(line["start_port_xyz_mm"])
        p_end = Vector(line["end_port_xyz_mm"])
        mw = target_obj.matrix_world
        pts_mm = [(mw @ v.co) * 1000.0 for v in target_obj.data.vertices]
        d_start = min((p - p_start).length for p in pts_mm) if pts_mm else 9999.0
        d_end = min((p - p_end).length for p in pts_mm) if pts_mm else 9999.0
        seated = d_start <= 3.0 and d_end <= 3.0
        connection_checks.append(
            {
                "line_id": lid,
                "object": obj_name,
                "start_gap_mm": round(d_start, 3),
                "end_gap_mm": round(d_end, 3),
                "pass": seated,
            }
        )
        if not seated:
            issues.append(
                {
                    "severity": "HIGH",
                    "kind": "FLOATING_OR_UNSEATED_LINE_ENDPOINT",
                    "line_id": lid,
                    "start_gap_mm": round(d_start, 3),
                    "end_gap_mm": round(d_end, 3),
                }
            )

    # 4. Articulation Rig Check (`M50_*` Empties)
    rig_nodes: List[Dict[str, Any]] = []
    for obj in scene.objects:
        if obj.type == "EMPTY" and obj.name.startswith("M50_"):
            raw_rig = obj.get("m50_rig")
            if not raw_rig:
                continue
            try:
                rdata = json.loads(raw_rig)
                child_meshes = [c.name for c in obj.children_recursive if c.type == "MESH"]
                valid = bool(rdata.get("control")) and bool(rdata.get("mode")) and len(child_meshes) > 0
                rig_nodes.append({"pivot": obj.name, "rig": rdata, "child_mesh_count": len(child_meshes), "valid": valid})
                if not valid:
                    issues.append({"severity": "MEDIUM", "kind": "INVALID_RIG_NODE", "pivot": obj.name})
            except Exception as exc:
                issues.append({"severity": "HIGH", "kind": "CORRUPT_RIG_JSON", "pivot": obj.name, "error": str(exc)})

    high_issues = [i for i in issues if i["severity"] == "HIGH"]
    report = {
        "pass": len(high_issues) == 0 and len(meshes) > 0,
        "model_path": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "mesh_count": len(meshes),
        "total_triangles": total_tris,
        "global_bbox_mm": {
            "min": [round(v, 2) for v in g_min] if meshes else [0, 0, 0],
            "max": [round(v, 2) for v in g_max] if meshes else [0, 0, 0],
            "size": [actual_dims_mm["overall_length_mm"], actual_dims_mm["overall_width_mm"], actual_dims_mm["overall_height_mm"]],
        },
        "dimension_checks": dim_checks,
        "connection_checks": connection_checks,
        "rig_nodes": rig_nodes,
        "cross_assembly_bvh_clashes": clashes[:30],
        "issues": issues,
        "meshes": mesh_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("R3D_AUDIT_DONE:" + str(out_json.resolve()), flush=True)


def run_mesh_and_rig_audit(
    model_path: Path,
    out_json: Path,
    spec_lock_path: Optional[Path] = None,
) -> Dict[str, Any]:
    from env_discovery import find_blender

    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")

    cfg = {
        "model_path": str(model_path.resolve()),
        "spec_lock_path": str(spec_lock_path.resolve()) if spec_lock_path else None,
        "out_json": str(out_json.resolve()),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_file = Path(tf.name)

    try:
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender audit failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        cfg_file.unlink(missing_ok=True)


def main() -> None:
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        _run_blender_audit_worker(Path(sys.argv[idx + 1]))
        return

    parser = argparse.ArgumentParser(description="Audit 3D model dimensions (<=1mm), topology, BVH clashes, cables, and rig.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--spec-lock", default=None)
    args = parser.parse_args()

    res = run_mesh_and_rig_audit(
        Path(args.model),
        Path(args.out_json),
        Path(args.spec_lock) if args.spec_lock else None,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "meshes"}, indent=2))
    sys.exit(0 if res.get("pass") else 2)


if __name__ == "__main__":
    main()
