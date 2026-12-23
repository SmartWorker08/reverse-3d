"""Asset downloads, mesh feature fitting, CAD drawings, scene layout, WebGL viewer and component storage."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests
from PIL import Image

try:
    import trimesh
except ImportError:
    trimesh = None  # type: ignore[assignment]

MATERIAL_DENSITIES_G_CM3: Dict[str, float] = {
    "aluminum_6061": 2.70,
    "aluminum_7075": 2.81,
    "steel_carbon": 7.85,
    "stainless_304": 8.00,
    "titanium_ti6al4v": 4.43,
    "copper_c110": 8.96,
    "brass_c360": 8.50,
    "carbon_cfrp": 1.60,
    "abs_polymer": 1.04,
    "polycarbonate": 1.20,
    "glass_borosilicate": 2.23,
    "rubber_epdm": 1.15,
}

POLYHAVEN_UA = {"User-Agent": "reverse-3d/0.1.0 (https://github.com/SmartWorker08/reverse-3d)"}
VAULT_ROOT = Path.home() / ".reverse3d_component_vault"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Poly Haven CC0 Cloud Bridge (HDRIs, glTF-Repacked ORM Textures & 3D Models)
# ---------------------------------------------------------------------------

def polyhaven_search(asset_type: str = "textures", query: str = "", max_results: int = 15) -> Dict[str, Any]:
    """Search CC0 HDRIs ('hdris'), scanned PBR textures ('textures'), or 3D models ('models') on Poly Haven."""
    resp = requests.get("https://api.polyhaven.com/assets", params={"type": asset_type}, headers=POLYHAVEN_UA, timeout=20)
    resp.raise_for_status()
    catalog: Dict[str, Any] = resp.json()
    q_tokens = [t.lower() for t in query.strip().split() if t.strip()]

    matches: List[Dict[str, Any]] = []
    for aid, meta in catalog.items():
        hay = " ".join([aid, str(meta.get("name", "")), " ".join(meta.get("categories", [])), " ".join(meta.get("tags", []))]).lower()
        if all(tok in hay for tok in q_tokens):
            matches.append(
                {
                    "asset_id": aid,
                    "name": meta.get("name", aid),
                    "categories": meta.get("categories", []),
                    "tags": meta.get("tags", [])[:10],
                    "download_count": int(meta.get("download_count", 0)),
                    "max_resolution": meta.get("max_resolution"),
                }
            )
    matches.sort(key=lambda x: x["download_count"], reverse=True)
    return {"asset_type": asset_type, "query": query, "total_matches": len(matches), "results": matches[:max_results]}


def polyhaven_download(
    asset_id: str,
    out_dir: Path,
    resolution: str = "2k",
    asset_kind: str = "auto",
) -> Dict[str, Any]:
    """Download a Poly Haven HDRI, PBR Texture Set (auto-packed into glTF `BaseColor`+`ORM`+`Normal`), or 3D Model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(f"https://api.polyhaven.com/files/{asset_id}", headers=POLYHAVEN_UA, timeout=20)
    resp.raise_for_status()
    files_meta: Dict[str, Any] = resp.json()

    def _dl(url: str, dst: Path) -> Path:
        with requests.get(url, headers=POLYHAVEN_UA, stream=True, timeout=60) as r:
            r.raise_for_status()
            with dst.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        return dst

    # Detect HDRI
    if asset_kind == "hdri" or (asset_kind == "auto" and ("hdri" in files_meta)):
        hdri_node = files_meta.get("hdri", {})
        res_node = hdri_node.get(resolution) or next(iter(hdri_node.values()))
        fmt = "hdr" if "hdr" in res_node else next(iter(res_node.keys()))
        url = res_node[fmt]["url"]
        dst = _dl(url, out_dir / f"{asset_id}_{resolution}.{fmt}")
        return {"kind": "hdri", "asset_id": asset_id, "hdri_path": str(dst.resolve()), "sha256": sha256_file(dst)}

    # Detect 3D Model (gltf)
    if asset_kind == "model" or (asset_kind == "auto" and "gltf" in files_meta and "Diffuse" not in files_meta):
        g_node = files_meta["gltf"]
        res_node = g_node.get(resolution) or next(iter(g_node.values()))
        info = res_node["gltf"]
        main_gltf = _dl(info["url"], out_dir / f"{asset_id}.gltf")
        for rel_path, inc_meta in info.get("include", {}).items():
            sub_p = out_dir / rel_path
            sub_p.parent.mkdir(parents=True, exist_ok=True)
            _dl(inc_meta["url"], sub_p)
        return {"kind": "model_gltf", "asset_id": asset_id, "gltf_path": str(main_gltf.resolve())}

    # PBR Texture Set -> download Diffuse/col, Rough, AO, Metal, nor_gl and pack glTF ORM!
    def _fetch_map(candidates: Sequence[str]) -> Optional[np.ndarray]:
        for key in candidates:
            if key in files_meta:
                r_dict = files_meta[key]
                r_sel = r_dict.get(resolution) or next(iter(r_dict.values()))
                fmt = "png" if "png" in r_sel else next(iter(r_sel.keys()))
                tmp_p = _dl(r_sel[fmt]["url"], out_dir / f"_{asset_id}_{key}.{fmt}")
                with Image.open(tmp_p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                tmp_p.unlink(missing_ok=True)
                return arr
        return None

    col_arr = _fetch_map(("Diffuse", "col", "Color", "albedo"))
    nor_arr = _fetch_map(("nor_gl", "Normal", "nor_dx"))
    rough_arr = _fetch_map(("Rough", "roughness"))
    ao_arr = _fetch_map(("AO", "ao"))
    metal_arr = _fetch_map(("Metal", "metallic"))

    if col_arr is None:
        raise RuntimeError(f"Could not locate diffuse/color map in Poly Haven asset '{asset_id}'.")
    h, w = col_arr.shape[:2]

    def _chan(arr: Optional[np.ndarray], default_val: int) -> np.ndarray:
        if arr is None:
            return np.full((h, w), default_val, dtype=np.uint8)
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
        return arr[:, :, 0]

    orm = np.stack([_chan(ao_arr, 255), _chan(rough_arr, 140), _chan(metal_arr, 0)], axis=-1)
    base_p = out_dir / f"{asset_id}_BaseColor.png"
    orm_p = out_dir / f"{asset_id}_ORM.png"
    Image.fromarray(col_arr).save(base_p, format="PNG")
    Image.fromarray(orm).save(orm_p, format="PNG")

    nor_p = None
    if nor_arr is not None:
        if nor_arr.shape[:2] != (h, w):
            nor_arr = cv2.resize(nor_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        nor_p = out_dir / f"{asset_id}_Normal.png"
        Image.fromarray(nor_arr).save(nor_p, format="PNG")

    return {
        "kind": "pbr_texture_set_gltf_packed",
        "asset_id": asset_id,
        "resolution_px": [w, h],
        "base_color_png": str(base_p.resolve()),
        "orm_png": str(orm_p.resolve()),
        "normal_png": str(nor_p.resolve()) if nor_p else None,
        "license": "CC0 (Poly Haven)",
    }


# ---------------------------------------------------------------------------
# 2. `mesh2cad` Reverse-Engineering Primitive, Cylinder, Symmetry & Station Fitter
# ---------------------------------------------------------------------------

def _fit_circle_algebraic_2d(xy: np.ndarray) -> Tuple[float, float, float, float]:
    """Kasa / algebraic least-squares circle fit returning `(cx, cy, radius, rms_residual)`."""
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(c[0]), float(c[1])
    rad = math.sqrt(max(1e-9, float(c[2]) + cx * cx + cy * cy))
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((dists - rad) ** 2)))
    return cx, cy, rad, rms


def _load_zup_trimesh_mm(mesh_path: Path, input_units: str = "auto") -> Tuple[trimesh.Trimesh, float]:
    """Load `.glb`/`.gltf` (converting glTF Y-up -> Reverse-3D Z-up!) or `.stl`/`.obj`/`.ply` in millimeters."""
    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    tm: trimesh.Trimesh = loaded.copy()
    if mesh_path.suffix.lower() in (".glb", ".gltf"):
        # glTF Y-up (x, y_up, z) -> Reverse-3D Z-up (x, -z, y_up)
        rx_pos90 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        tm.apply_transform(rx_pos90)
    raw_span = float(np.max(tm.bounds[1] - tm.bounds[0]))
    scale_to_mm = 1000.0 if (input_units == "meters" or (input_units == "auto" and raw_span < 12.0)) else 1.0
    tm.apply_scale(scale_to_mm)
    return tm, scale_to_mm


def reverse_fit_mesh_to_cad_features(
    mesh_path: Path,
    out_dir: Path,
    input_units: str = "auto",
    slice_count: int = 9,
) -> Dict[str, Any]:
    """Analyze a raw scan / photogrammetry / AI proxy mesh into exact CAD bounding dimensions, symmetries, planes, cylindrical bores/bosses (along X, Y, & Z), and multi-height 2D CAD profiles."""
    tm_mm, scale_to_mm = _load_zup_trimesh_mm(mesh_path, input_units=input_units)
    verts_mm = np.asarray(tm_mm.vertices, dtype=np.float64)

    bmin = tm_mm.bounds[0]
    bmax = tm_mm.bounds[1]
    bsize = bmax - bmin
    bcenter = (bmin + bmax) * 0.5

    # Exact point-to-surface bilateral symmetry check across X, Y, Z midplanes
    sample_pts = tm_mm.sample(min(800, max(250, len(verts_mm))))
    symmetries: Dict[str, Any] = {}
    for ax_idx, ax_name in enumerate(("X", "Y", "Z")):
        mirrored = sample_pts.copy()
        mirrored[:, ax_idx] = 2.0 * bcenter[ax_idx] - mirrored[:, ax_idx]
        try:
            _, dists, _ = trimesh.proximity.closest_point(tm_mm, mirrored)
            med_err = float(np.median(dists))
        except Exception:
            dmat = np.linalg.norm(mirrored[:, None, :] - verts_mm[None, :: max(1, len(verts_mm) // 1500), :], axis=-1)
            med_err = float(np.median(np.min(dmat, axis=1)))
        symmetries[ax_name] = {
            "midplane_mm": round(float(bcenter[ax_idx]), 3),
            "median_mirror_deviation_mm": round(med_err, 3),
            "is_symmetric": bool(med_err <= max(0.35, float(np.max(bsize)) * 0.008)),
        }

    # Dominant orthogonal plane detection from area-weighted face normals
    fnorms = np.asarray(tm_mm.face_normals, dtype=np.float64)
    fareas = np.asarray(tm_mm.area_faces, dtype=np.float64)
    fcenters = np.asarray(tm_mm.triangles_center, dtype=np.float64)
    total_area = max(1e-9, float(np.sum(fareas)))

    dominant_planes: List[Dict[str, Any]] = []
    for ax_idx, ax_lbl in enumerate(("+X", "-X", "+Y", "-Y", "+Z", "-Z")):
        axis_i = ax_idx // 2
        sign = 1.0 if (ax_idx % 2 == 0) else -1.0
        aligned = (fnorms[:, axis_i] * sign) > 0.965
        if np.any(aligned):
            area_frac = float(np.sum(fareas[aligned])) / total_area
            if area_frac >= 0.02:
                coord_med = float(np.median(fcenters[aligned, axis_i]))
                dominant_planes.append(
                    {
                        "orientation": ax_lbl,
                        "position_mm": round(coord_med, 3),
                        "surface_area_fraction": round(area_frac, 4),
                    }
                )

    # Multi-Z cross-section CAD profiles + algebraic circular bore/boss detection!
    out_dir.mkdir(parents=True, exist_ok=True)
    z_levels = np.linspace(bmin[2] + bsize[2] * 0.08, bmax[2] - bsize[2] * 0.08, slice_count)
    station_profiles: List[Dict[str, Any]] = []
    detected_cylinders: List[Dict[str, Any]] = []

    for z_mm in z_levels:
        sec = tm_mm.section(plane_origin=[0.0, 0.0, float(z_mm)], plane_normal=[0.0, 0.0, 1.0])
        if sec is None:
            continue
        for ent in sec.entities:
            pts3 = sec.vertices[ent.points]
            if len(pts3) < 8:
                continue
            xy = pts3[:, :2]
            span_xy = np.max(xy, axis=0) - np.min(xy, axis=0)
            cx, cy, rad, rms = _fit_circle_algebraic_2d(xy)
            if rad > 0.4 and rms <= max(0.18, rad * 0.035) and abs(span_xy[0] - span_xy[1]) <= rad * 0.25:
                detected_cylinders.append(
                    {
                        "axis": "Z",
                        "z_sample_mm": round(float(z_mm), 2),
                        "center_xy_mm": [round(cx, 3), round(cy, 3)],
                        "radius_mm": round(rad, 3),
                        "diameter_mm": round(rad * 2.0, 3),
                        "circle_fit_rms_mm": round(rms, 4),
                    }
                )
        # Subsample outer boundary polygon for declarative `loft_sections` / `extrude_polygon`
        all_xy = sec.vertices[:, :2]
        if len(all_xy) >= 4:
            hull_idx = cv2.convexHull(all_xy.astype(np.float32), returnPoints=False).ravel()
            hull_pts = [[round(float(all_xy[i, 0]), 3), round(float(all_xy[i, 1]), 3)] for i in hull_idx[:24]]
            station_profiles.append({"z_mm": round(float(z_mm), 3), "outer_hull_xy_mm": hull_pts})

    report = {
        "source_mesh": str(mesh_path.resolve()),
        "scale_applied_to_mm": scale_to_mm,
        "bbox_mm": {
            "min": [round(float(v), 3) for v in bmin],
            "max": [round(float(v), 3) for v in bmax],
            "size": [round(float(v), 3) for v in bsize],
        },
        "symmetries": symmetries,
        "dominant_planar_faces": dominant_planes,
        "detected_z_cylinders_and_bores": detected_cylinders[:30],
        "z_station_profiles_mm": station_profiles,
        "recommended_cad_strategy": (
            "revolve_profile"
            if len(detected_cylinders) >= slice_count // 2
            else ("extrude_or_pocket_prismatic" if sum(p["surface_area_fraction"] for p in dominant_planes) > 0.55 else "loft_sections_or_class_a_guide")
        ),
    }
    (out_dir / "mesh2cad_reverse_fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# 3. CAD Engineering Suite: Mass/CoG/Inertia + 3MF + ISO 3-View Blueprint (`SVG` + `DXF`)
# ---------------------------------------------------------------------------

def generate_engineering_package(
    model_path: Path,
    out_dir: Path,
    material_code: str = "aluminum_6061",
    title: str = "Reverse-3D 1:1 Engineering Package",
) -> Dict[str, Any]:
    """Compute mass/CoG/inertia, export 3D-print `.3mf`, and generate an OpenCASCADE HLR 3-View + Isometric Technical Blueprint (`.svg` & `.dxf`)."""
    import build123d as bd

    out_dir.mkdir(parents=True, exist_ok=True)
    density = MATERIAL_DENSITIES_G_CM3.get(material_code.lower(), 2.70)
    ext = model_path.suffix.lower()

    if ext in (".step", ".stp"):
        shape = bd.import_step(str(model_path))
        bb = shape.bounding_box()
        bmin_mm = np.array([bb.min.X, bb.min.Y, bb.min.Z], dtype=np.float64)
        bmax_mm = np.array([bb.max.X, bb.max.Y, bb.max.Z], dtype=np.float64)
        bsize_mm = bmax_mm - bmin_mm
        vol_mm3 = float(getattr(shape, "volume", 0.0))
        # Export temporary STL for inertia & 3MF
        tmp_stl = out_dir / "_tmp_eng_mm.stl"
        bd.export_stl(shape, str(tmp_stl), tolerance=0.04)
        tm_mm = trimesh.load_mesh(str(tmp_stl), process=True)
        tmp_stl.unlink(missing_ok=True)
    else:
        shape = None
        tm_mm, _ = _load_zup_trimesh_mm(model_path, input_units="auto")
        bmin_mm, bmax_mm = tm_mm.bounds[0], tm_mm.bounds[1]
        bsize_mm = bmax_mm - bmin_mm
        vol_mm3 = abs(float(tm_mm.volume)) if tm_mm.is_watertight else float(np.prod(bsize_mm) * 0.35)

    vol_cm3 = vol_mm3 / 1000.0
    mass_g = vol_cm3 * density
    cog_mm = [round(float(v), 3) for v in (tm_mm.center_mass if tm_mm.is_watertight else (bmin_mm + bmax_mm) * 0.5)]

    # Export 3MF manufacturing package (in millimeters, industry 3D-slicer convention)
    threemf_path = out_dir / f"{model_path.stem}.3mf"
    try:
        tm_mm.export(str(threemf_path))
    except Exception:
        threemf_path = None

    # Generate ISO 3-View + Isometric Orthographic Blueprint SVG & DXF
    svg_path = out_dir / f"{model_path.stem}_3view_blueprint.svg"
    dxf_path = out_dir / f"{model_path.stem}_3view_blueprint.dxf"

    if shape is not None:
        # True OpenCASCADE Hidden-Line-Removal (HLR) vector projection!
        cx, cy, cz = [float(v) for v in (bmin_mm + bmax_mm) * 0.5]
        dist = float(np.max(bsize_mm)) * 4.0
        exporter_svg = bd.ExportSVG(unit=bd.Unit.MM, line_weight=0.28)
        exporter_svg.add_layer("Visible", line_color=0x141C26, line_weight=0.35)
        exporter_svg.add_layer("Hidden", line_color=0x8791A0, line_weight=0.18, line_type=bd.LineType.DASHED)

        exporter_dxf = bd.ExportDXF(unit=bd.Unit.MM, line_weight=0.25)
        exporter_dxf.add_layer("VISIBLE")
        exporter_dxf.add_layer("HIDDEN", line_type=bd.LineType.DASHED)

        gap = float(np.max(bsize_mm)) * 1.45
        views = [
            ((cx + dist, cy, cz), (0, 0, 1), (0.0, 0.0)),                # Front (+X)
            ((cx, cy, cz + dist), (-1, 0, 0), (0.0, gap)),               # Top (+Z)
            ((cx, cy - dist, cz), (0, 0, 1), (gap, 0.0)),                # Right (-Y)
            ((cx + dist, cy - dist, cz + dist * 0.8), (0, 0, 1), (gap, gap)),  # Isometric
        ]
        for origin, up, (ox, oy) in views:
            vis_edges, hid_edges = shape.project_to_viewport(origin, viewport_up=up, look_at=(cx, cy, cz))
            for e in vis_edges:
                e2 = bd.Pos(ox, oy, 0) * e
                exporter_svg.add_shape(e2, layer="Visible")
                exporter_dxf.add_shape(e2, layer="VISIBLE")
            for e in hid_edges[:400]:
                e2 = bd.Pos(ox, oy, 0) * e
                exporter_svg.add_shape(e2, layer="Hidden")
                exporter_dxf.add_shape(e2, layer="HIDDEN")
        exporter_svg.write(str(svg_path))
        exporter_dxf.write(str(dxf_path))
    else:
        # Clean mesh silhouette + feature-crease 3-view orthographic SVG & DXF!
        edges_idx = tm_mm.face_adjacency_edges[tm_mm.face_adjacency_angles > math.radians(22.0)]
        if len(edges_idx) == 0:
            edges_idx = tm_mm.edges_unique[:2500]
        v = np.asarray(tm_mm.vertices)
        pad = float(np.max(bsize_mm)) * 0.25
        span_m = float(np.max(bsize_mm)) + pad
        svg_lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-span_m:.1f} {-span_m:.1f} {span_m*3.2:.1f} {span_m*2.4:.1f}" width="1600" height="1100">',
            '<rect x="-100%" y="-100%" width="400%" height="400%" fill="#0F141C"/>',
            f'<text x="{-span_m*0.85:.1f}" y="{-span_m*0.78:.1f}" fill="#E6EDF3" font-family="monospace" font-size="{span_m*0.08:.2f}">{title} | {bsize_mm[0]:.2f} x {bsize_mm[1]:.2f} x {bsize_mm[2]:.2f} mm | {mass_g:.1f} g ({material_code})</text>',
        ]
        proj_defs = [
            ("FRONT (YZ)", lambda p: (p[1], -p[2]), (0.0, 0.0)),
            ("RIGHT (XZ)", lambda p: (p[0], -p[2]), (span_m * 1.35, 0.0)),
            ("TOP (YX)", lambda p: (p[1], -p[0]), (0.0, span_m * 1.15)),
        ]
        exporter_dxf = bd.ExportDXF(unit=bd.Unit.MM)
        exporter_dxf.add_layer("CREASE_EDGES")
        for lbl, fn, (ox, oy) in proj_defs:
            svg_lines.append(f'<g stroke="#58A6FF" stroke-width="{max(0.2, span_m*0.004):.3f}" fill="none">')
            for i0, i1 in edges_idx[:4000]:
                x0, y0 = fn(v[i0])
                x1, y1 = fn(v[i1])
                svg_lines.append(f'<line x1="{x0+ox:.3f}" y1="{y0+oy:.3f}" x2="{x1+ox:.3f}" y2="{y1+oy:.3f}"/>')
                if math.hypot(x1 - x0, y1 - y0) > 1e-3:
                    exporter_dxf.add_shape(bd.Edge.make_line((x0 + ox, -(y0 + oy), 0), (x1 + ox, -(y1 + oy), 0)), layer="CREASE_EDGES")
            svg_lines.append("</g>")
        svg_lines.append("</svg>")
        svg_path.write_text("\n".join(svg_lines), encoding="utf-8")
        exporter_dxf.write(str(dxf_path))

    rep = {
        "model_path": str(model_path.resolve()),
        "material": material_code,
        "density_g_cm3": density,
        "bbox_size_mm": [round(float(v), 3) for v in bsize_mm],
        "volume_mm3": round(vol_mm3, 2),
        "volume_cm3": round(vol_cm3, 3),
        "estimated_mass_grams": round(mass_g, 2),
        "center_of_gravity_mm": cog_mm,
        "is_watertight_manifold": bool(tm_mm.is_watertight),
        "files": {
            "blueprint_3view_svg": str(svg_path.resolve()),
            "blueprint_3view_dxf": str(dxf_path.resolve()),
            "print_3mf": str(threemf_path.resolve()) if threemf_path and threemf_path.is_file() else None,
        },
    }
    (out_dir / "engineering_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# 4. Holodeck / Infinigen-Style 3D OBB Spatial Constraint & Collision Solver
# ---------------------------------------------------------------------------

def solve_scene_spatial_constraints(layout_spec: Dict[str, Any], iterations: int = 260) -> Dict[str, Any]:
    """Resolve 3D multi-object room/desk placements (`on_top_of`, `against_wall`, `facing`, `min_clearance_mm`); check residual overlap."""
    room_w, room_d, room_h = [float(v) for v in layout_spec.get("room_size_mm", [4000.0, 4000.0, 2600.0])]
    half_w, half_d = room_w * 0.5, room_d * 0.5
    objs = [dict(o) for o in layout_spec["objects"]]
    by_id: Dict[str, Dict[str, Any]] = {o["id"]: o for o in objs}

    for o in objs:
        o["pos"] = np.array([float(v) for v in o.get("initial_xyz_mm", [0.0, 0.0, 0.0])], dtype=np.float64)
        o["size"] = np.array([float(v) for v in o["size_mm"]], dtype=np.float64)
        o["yaw_deg"] = float(o.get("yaw_deg", 0.0))
        o["pinned"] = bool(o.get("pinned", False))

    def _eff_xy_half(o: Dict[str, Any]) -> Tuple[float, float]:
        rad = math.radians(o["yaw_deg"])
        c, s = abs(math.cos(rad)), abs(math.sin(rad))
        sx, sy = o["size"][0] * 0.5, o["size"][1] * 0.5
        return (c * sx + s * sy, s * sx + c * sy)

    # 1. Resolve support heights (`on_top_of`) & wall snapping (`against_wall`) + `facing`
    for _ in range(iterations):
        max_pen = 0.0
        for o in objs:
            if o["pinned"]:
                continue
            hx, hy = _eff_xy_half(o)
            # Vertical support (`floor` Z=0 or parent top Z)
            sup_id = o.get("on_top_of")
            if sup_id and sup_id in by_id:
                par = by_id[sup_id]
                o["pos"][2] = par["pos"][2] + par["size"][2]
                phx, phy = _eff_xy_half(par)
                # Keep child footprint within parent tabletop!
                o["pos"][0] = float(np.clip(o["pos"][0], par["pos"][0] - max(0.0, phx - hx), par["pos"][0] + max(0.0, phx - hx)))
                o["pos"][1] = float(np.clip(o["pos"][1], par["pos"][1] - max(0.0, phy - hy), par["pos"][1] + max(0.0, phy - hy)))
            else:
                o["pos"][2] = float(o.get("elevation_z_mm", 0.0))

            # Wall alignment (`north`=-X, `south`=+X, `east`=-Y, `west`=+Y)
            wall = str(o.get("against_wall", "")).lower()
            margin = float(o.get("wall_gap_mm", 12.0))
            if wall == "back_neg_x":
                o["pos"][0] = -half_w + hx + margin
            elif wall == "front_pos_x":
                o["pos"][0] = half_w - hx - margin
            elif wall == "right_neg_y":
                o["pos"][1] = -half_d + hy + margin
            elif wall == "left_pos_y":
                o["pos"][1] = half_d - hy - margin

            # Room boundary clamp
            o["pos"][0] = float(np.clip(o["pos"][0], -half_w + hx, half_w - hx))
            o["pos"][1] = float(np.clip(o["pos"][1], -half_d + hy, half_d - hy))

        # Pairwise 3D AABB/OBB collision repulsion on objects sharing vertical Z overlap
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                a, b = objs[i], objs[j]
                if a.get("on_top_of") == b["id"] or b.get("on_top_of") == a["id"]:
                    continue
                z_overlap = min(a["pos"][2] + a["size"][2], b["pos"][2] + b["size"][2]) - max(a["pos"][2], b["pos"][2])
                if z_overlap <= 1.0:
                    continue
                clear = max(float(a.get("min_clearance_mm", 15.0)), float(b.get("min_clearance_mm", 15.0)))
                ahx, ahy = _eff_xy_half(a)
                bhx, bhy = _eff_xy_half(b)
                dx = b["pos"][0] - a["pos"][0]
                dy = b["pos"][1] - a["pos"][1]
                px = (ahx + bhx + clear) - abs(dx)
                py = (ahy + bhy + clear) - abs(dy)
                if px > 0.0 and py > 0.0:
                    max_pen = max(max_pen, min(px, py))
                    if px < py:
                        push = np.array([math.copysign(px * 0.55, dx if abs(dx) > 1e-3 else 1.0), 0.0, 0.0])
                    else:
                        push = np.array([0.0, math.copysign(py * 0.55, dy if abs(dy) > 1e-3 else 1.0), 0.0])
                    if a["pinned"] and not b["pinned"]:
                        b["pos"] += push * 2.0
                    elif b["pinned"] and not a["pinned"]:
                        a["pos"] -= push * 2.0
                    elif not a["pinned"] and not b["pinned"]:
                        a["pos"] -= push
                        b["pos"] += push

        if max_pen < 0.05:
            break

    # Apply `facing` yaw alignment after positions settle
    for o in objs:
        target_id = o.get("facing")
        if target_id and target_id in by_id:
            tgt = by_id[target_id]
            o["yaw_deg"] = round(math.degrees(math.atan2(tgt["pos"][1] - o["pos"][1], tgt["pos"][0] - o["pos"][0])), 2)

    solved = [
        {
            "id": o["id"],
            "xyz_mm": [round(float(v), 2) for v in o["pos"]],
            "rot_deg": [0.0, 0.0, round(o["yaw_deg"], 2)],
            "size_mm": [round(float(v), 2) for v in o["size"]],
            "support_surface_z_mm": round(float(o["pos"][2]), 2),
        }
        for o in objs
    ]
    return {"collision_free": max_pen < 1.0, "max_residual_overlap_mm": round(max_pen, 3), "room_size_mm": [room_w, room_d, room_h], "placements": solved}


# ---------------------------------------------------------------------------
# 5. Standalone Interactive HTML5 / Three.js WebGL PBR Inspector (`web_showroom`)
# ---------------------------------------------------------------------------

def generate_interactive_web_viewer(glb_path: Path, out_dir: Path, title: str = "Reverse-3D Interactive 1:1 Studio") -> Dict[str, Any]:
    """Create a CDN-backed HTML5 Three.js WebGL PBR Inspector with Wireframe, Grazing-Light, Explode & Part-Tree controls!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    local_glb = out_dir / glb_path.name
    if glb_path.resolve() != local_glb.resolve():
        shutil.copy2(glb_path, local_glb)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  body {{ margin:0; background:#0d1117; color:#e6edf3; font-family:system-ui,-apple-system,sans-serif; overflow:hidden; }}
  #hud {{ position:fixed; top:14px; left:14px; width:310px; background:rgba(18,23,33,0.90); border:1px solid #30363d; border-radius:10px; padding:14px; backdrop-filter:blur(10px); z-index:10; max-height:90vh; overflow:auto; }}
  h1 {{ font-size:15px; margin:0 0 6px 0; color:#58a6ff; }}
  .metric {{ font-size:12px; color:#8b949e; margin-bottom:10px; font-family:monospace; }}
  label {{ display:block; font-size:12px; margin:8px 0 3px; }}
  input[type=range] {{ width:100%; }}
  button {{ background:#21262d; color:#c9d1d9; border:1px solid #30363d; border-radius:6px; padding:5px 9px; margin:2px; cursor:pointer; font-size:12px; }}
  button:hover {{ background:#30363d; }}
  #parts {{ margin-top:10px; font-size:11px; max-height:200px; overflow:auto; border-top:1px solid #21262d; padding-top:6px; }}
  .part-row {{ display:flex; justify-content:space-between; padding:2px 0; }}
</style>
<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }}
}}
</script>
</head>
<body>
<div id="hud">
  <h1>{title}</h1>
  <div id="bbox" class="metric">Loading 1:1 metric GLB...</div>
  <div>
    <button id="btnWire">Wireframe</button>
    <button id="btnClay">Clay Relief</button>
    <button id="btnSpin">Auto-Turntable</button>
    <button id="btnReset">Reset View</button>
  </div>
  <label>Exploded View ("Innenleben"): <span id="expVal">0%</span></label>
  <input id="expSlider" type="range" min="0" max="120" value="0"/>
  <label>Grazing Strip-Light Angle: <span id="litVal">45°</span></label>
  <input id="litSlider" type="range" min="0" max="360" value="45"/>
  <div id="parts"></div>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
import {{ RoomEnvironment }} from 'three/addons/environments/RoomEnvironment.js';

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x11151c);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.002, 50);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xdbe9ff, 1.1);
rimLight.position.set(-2, 2, -2);
scene.add(rimLight);

let meshes = [], origMats = new Map(), origPos = new Map(), center = new THREE.Vector3(), span = 0.2;
let wireOn = false, clayOn = false;
const clayMat = new THREE.MeshStandardMaterial({{ color: 0x9aa0a8, roughness: 0.45, metalness: 0.06 }});

new GLTFLoader().load('./{local_glb.name}', (gltf) => {{
  const root = gltf.scene;
  scene.add(root);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  box.getCenter(center);
  span = Math.max(size.x, size.y, size.z, 0.02);
  document.getElementById('bbox').textContent =
    `BBox: ${{(size.x*1000).toFixed(2)}} × ${{(size.z*1000).toFixed(2)}} × ${{(size.y*1000).toFixed(2)}} mm`;
  camera.position.set(center.x + span*1.8, center.y + span*1.1, center.z + span*1.8);
  controls.target.copy(center);
  controls.update();

  const partsDiv = document.getElementById('parts');
  root.traverse((o) => {{
    if (o.isMesh) {{
      meshes.push(o);
      origMats.set(o, o.material);
      origPos.set(o, o.position.clone());
      const row = document.createElement('div');
      row.className = 'part-row';
      row.innerHTML = `<span>${{o.name}}</span><input type="checkbox" checked/>`;
      row.querySelector('input').onchange = (e) => {{ o.visible = e.target.checked; }};
      partsDiv.appendChild(row);
    }}
  }});
}});

function updateGrazing(deg) {{
  const r = deg * Math.PI / 180;
  keyLight.position.set(center.x + Math.cos(r)*span*3, center.y + span*0.9, center.z + Math.sin(r)*span*3);
}}
updateGrazing(45);

document.getElementById('litSlider').oninput = (e) => {{
  document.getElementById('litVal').textContent = e.target.value + '°';
  updateGrazing(parseFloat(e.target.value));
}};
document.getElementById('expSlider').oninput = (e) => {{
  const f = parseFloat(e.target.value) / 100.0;
  document.getElementById('expVal').textContent = e.target.value + '%';
  meshes.forEach((m) => {{
    const p0 = origPos.get(m);
    const wc = new THREE.Box3().setFromObject(m).getCenter(new THREE.Vector3());
    const dir = wc.sub(center);
    if (dir.length() > 1e-4) m.position.copy(p0).addScaledVector(dir.normalize(), span * 0.45 * f);
  }});
}};
document.getElementById('btnWire').onclick = () => {{
  wireOn = !wireOn;
  meshes.forEach((m) => {{ m.material.wireframe = wireOn; }});
}};
document.getElementById('btnClay').onclick = () => {{
  clayOn = !clayOn;
  meshes.forEach((m) => {{ m.material = clayOn ? clayMat : origMats.get(m); m.material.wireframe = wireOn; }});
}};
document.getElementById('btnSpin').onclick = () => {{ controls.autoRotate = !controls.autoRotate; }};
document.getElementById('btnReset').onclick = () => {{
  document.getElementById('expSlider').value = 0;
  document.getElementById('expSlider').dispatchEvent(new Event('input'));
  controls.autoRotate = false;
}};
window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});
renderer.setAnimationLoop(() => {{ controls.update(); renderer.render(scene, camera); }});
</script>
</body>
</html>
"""
    html_path = out_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")
    return {
        "viewer_html": str(html_path.resolve()),
        "staged_glb": str(local_glb.resolve()),
        "launch_hint": f"python -m http.server 8765 --directory \"{out_dir.resolve()}\"",
    }


# ---------------------------------------------------------------------------
# 6. SceneCraft-Style Persistent Verified 1:1 Component Vault
# ---------------------------------------------------------------------------

def component_vault_action(
    action: str,
    component_id: str = "",
    glb_path: Optional[Path] = None,
    step_path: Optional[Path] = None,
    metadata: Optional[Dict[str, Any]] = None,
    target_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Save, list, or pull reusable verified 1:1 hardware components (USB-C, RJ-45, M6 bolts, 525 chain links, etc.)."""
    VAULT_ROOT.mkdir(parents=True, exist_ok=True)
    index_p = VAULT_ROOT / "vault_index.json"
    index = json.loads(index_p.read_text(encoding="utf-8")) if index_p.is_file() else {"components": {}}

    act = action.lower()
    if act == "list":
        return {"vault_root": str(VAULT_ROOT), "count": len(index["components"]), "components": index["components"]}
    if act == "save":
        if not component_id or not glb_path or not glb_path.is_file():
            raise ValueError("vault save requires component_id and valid glb_path.")
        cdir = VAULT_ROOT / component_id
        cdir.mkdir(parents=True, exist_ok=True)
        dst_glb = cdir / f"{component_id}.glb"
        shutil.copy2(glb_path, dst_glb)
        dst_step = None
        if step_path and step_path.is_file():
            dst_step = cdir / f"{component_id}.step"
            shutil.copy2(step_path, dst_step)
        rec = {
            "component_id": component_id,
            "glb": str(dst_glb),
            "glb_sha256": sha256_file(dst_glb),
            "step": str(dst_step) if dst_step else None,
            "metadata": metadata or {},
        }
        index["components"][component_id] = rec
        index_p.write_text(json.dumps(index, indent=2), encoding="utf-8")
        return rec
    if act == "pull":
        rec = index["components"].get(component_id)
        if not rec:
            raise KeyError(f"Component '{component_id}' not found in vault.")
        if target_dir:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rec["glb"], target_dir / Path(rec["glb"]).name)
            if rec.get("step") and Path(rec["step"]).is_file():
                shutil.copy2(rec["step"], target_dir / Path(rec["step"]).name)
        return rec
    raise ValueError(f"Unknown vault action '{action}'. Use 'list', 'save', or 'pull'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pro 3D Ecosystem Supersuite (PolyHaven, mesh2cad, 3-View DXF/SVG, OBB Solver, WebGL Viewer, Vault).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ph = sub.add_parser("polyhaven", help="Search or download CC0 HDRIs, glTF-packed ORM PBR textures & models")
    p_ph.add_argument("--mode", choices=["search", "download"], required=True)
    p_ph.add_argument("--type", default="textures", choices=["hdris", "textures", "models"])
    p_ph.add_argument("--query", default="")
    p_ph.add_argument("--asset-id", default="")
    p_ph.add_argument("--out-dir", default=".")
    p_ph.add_argument("--res", default="2k")

    p_m2c = sub.add_parser("mesh-to-cad", help="Reverse-fit analytical planes, cylindrical bores, symmetries & CAD stations from any mesh")
    p_m2c.add_argument("--mesh", required=True)
    p_m2c.add_argument("--out-dir", required=True)
    p_m2c.add_argument("--units", default="auto", choices=["auto", "mm", "meters"])

    p_eng = sub.add_parser("cad-engineering", help="Compute mass/CoG + export 3MF & ISO 3-View Technical Blueprint SVG/DXF")
    p_eng.add_argument("--model", required=True)
    p_eng.add_argument("--out-dir", required=True)
    p_eng.add_argument("--material", default="aluminum_6061")
    p_eng.add_argument("--title", default="Reverse-3D 1:1 Engineering Package")

    p_sol = sub.add_parser("solve-scene-layout", help="Holodeck-style bounding-box spatial layout solver")
    p_sol.add_argument("--layout-json", required=True)

    p_web = sub.add_parser("web-viewer", help="Generate standalone HTML5 Three.js PBR Inspector with Explode & Grazing sliders")
    p_web.add_argument("--glb", required=True)
    p_web.add_argument("--out-dir", required=True)
    p_web.add_argument("--title", default="Reverse-3D Interactive 1:1 Studio")

    p_vlt = sub.add_parser("vault", help="Manage reusable verified 1:1 hardware component library")
    p_vlt.add_argument("--action", choices=["list", "save", "pull"], required=True)
    p_vlt.add_argument("--id", default="")
    p_vlt.add_argument("--glb", default=None)
    p_vlt.add_argument("--step", default=None)
    p_vlt.add_argument("--target-dir", default=None)

    args = parser.parse_args()
    if args.cmd == "polyhaven":
        if args.mode == "search":
            print(json.dumps(polyhaven_search(args.type, args.query), indent=2))
        else:
            print(json.dumps(polyhaven_download(args.asset_id, Path(args.out_dir), args.res), indent=2))
    elif args.cmd == "mesh-to-cad":
        print(json.dumps(reverse_fit_mesh_to_cad_features(Path(args.mesh), Path(args.out_dir), args.units), indent=2))
    elif args.cmd == "cad-engineering":
        print(json.dumps(generate_engineering_package(Path(args.model), Path(args.out_dir), args.material, args.title), indent=2))
    elif args.cmd == "solve-scene-layout":
        spec = json.loads(Path(args.layout_json).read_text(encoding="utf-8"))
        print(json.dumps(solve_scene_spatial_constraints(spec), indent=2))
    elif args.cmd == "web-viewer":
        print(json.dumps(generate_interactive_web_viewer(Path(args.glb), Path(args.out_dir), args.title), indent=2))
    elif args.cmd == "vault":
        print(
            json.dumps(
                component_vault_action(
                    args.action,
                    args.id,
                    Path(args.glb) if args.glb else None,
                    Path(args.step) if args.step else None,
                    target_dir=Path(args.target_dir) if args.target_dir else None,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
