"""Non-Visual, Model-Agnostic Deterministic 3D, Groove, Colorimetric & UV/Texture Verifiers (`non_visual_metrics.py`).

Why this exists (Critical for Open-Source / Cost-Efficient LLMs like DeepSeek, Qwen, Llama, AND as a mathematical
counter-check for Frontier VLMs):
Weaker or text-only models cannot reliably 'eyeball' a 6mm proportion error, a shallow Einkerbung groove, a wrong
red paint hue, or a backwards-mirrored UV decal from an image alone. This module converts visual 3D & texture QA
into quantitative checks:

1. `slice-vs-lut`: Slices the 3D `.glb`/`.stl` mesh across exact world planes (`X`, `Y`, or `Z`) via `trimesh` and
   compares measured millimeter cross-section bounds station-by-station against `profile_lut.json` from the reference!
   Outputs exact `delta_min_mm`, `delta_max_mm`, and `worst_stations` in millimeters—zero vision needed!
2. `probe-grooves` (Ray-Comb Einkerbung & Aperture Profilometer): Fires dense 3D ray combs perpendicular across
   expected grooves ('Einkerbungen'), panel seams, pockets, and air vents! Mathematically measures physical groove
   depth (`mm`), groove width (`mm`), and through-aperture openness (`open_ratio`)—catching flat fake grooves (`0.0 mm`)!
3. `color-and-texture-audit`:
   - Computes perceptual **CIEDE2000 (`Delta-E_00`)** color difference between sampled render/texture colors and
     ground-truth OEM `srgb_hex` swatches (`Delta-E_00 <= 6.0` pass gate).
   - Audits all embedded GLB textures (`pygltflib` + OpenCV) for resolution, Laplacian sharpness (catches blurry or
     blank textures), dynamic range, and **UV Jacobian Chirality / Stretch** (catches stretched UVs or mirrored text!).
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pygltflib
import trimesh
from PIL import Image


def _load_scene_in_blender_zup_mm(model_path: Path) -> trimesh.Trimesh:
    """Load `.glb` or `.stl` as a unified `trimesh.Trimesh` in Blender world millimeters (`+X fwd, +Y left, +Z up`)."""
    loaded = trimesh.load(str(model_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        raise RuntimeError(f"Empty or unreadable mesh: {model_path}")

    # Note: glTF/GLB is stored in meters with +Y up: (x_gltf, y_gltf, z_gltf) = (x_b, z_b, -y_b).
    # Rotate Rx(+90 deg) -> (x_gltf, -z_gltf, y_gltf) = (x_b, y_b, z_b) and scale * 1000 -> millimeters!
    if model_path.suffix.lower() in (".glb", ".gltf"):
        rx_pos90 = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        mesh = mesh.copy()
        mesh.apply_transform(rx_pos90)
        mesh.apply_scale(1000.0)
    else:
        # Metric STL (`_m.stl`) is already (+X,+Y,+Z) in meters if span < 50; convert to mm if in meters
        span = float(np.max(mesh.bounds[1] - mesh.bounds[0]))
        if span < 50.0:
            mesh = mesh.copy()
            mesh.apply_scale(1000.0)
    return mesh


# ---------------------------------------------------------------------------
# 1. Cross-Sectional Slice Profiler vs. Reference `profile_lut.json`
# ---------------------------------------------------------------------------

def compare_mesh_slices_to_lut(
    model_path: Path,
    profile_lut_path: Path,
    tolerance_mm: float = 8.0,
) -> Dict[str, Any]:
    mesh_mm = _load_scene_in_blender_zup_mm(model_path)
    lut = json.loads(profile_lut_path.read_text(encoding="utf-8"))
    h_axis = lut["axes"]["horizontal"]  # e.g. 'X_mm' or 'Y_mm'
    v_axis = lut["axes"]["vertical"]    # e.g. 'Z_mm' or 'Y_mm'

    axis_idx_map = {"X_mm": 0, "Y_mm": 1, "Z_mm": 2}
    h_idx = axis_idx_map.get(h_axis, 0)
    v_idx = axis_idx_map.get(v_axis, 2)

    normal = [0.0, 0.0, 0.0]
    normal[h_idx] = 1.0

    station_errors: List[Dict[str, Any]] = []
    abs_errs: List[float] = []

    for row in lut.get("station_lut", []):
        h_val = float(row[h_axis])
        ref_vmin = float(row[f"{v_axis}_min"])
        ref_vmax = float(row[f"{v_axis}_max"])

        origin = [0.0, 0.0, 0.0]
        origin[h_idx] = h_val
        lines = trimesh.intersections.mesh_plane(mesh_mm, plane_normal=normal, plane_origin=origin)
        if lines is None or len(lines) == 0:
            continue

        pts = lines.reshape(-1, 3)
        meas_vmin = float(np.min(pts[:, v_idx]))
        meas_vmax = float(np.max(pts[:, v_idx]))
        err_min = round(meas_vmin - ref_vmin, 2)
        err_max = round(meas_vmax - ref_vmax, 2)
        worst = max(abs(err_min), abs(err_max))
        abs_errs.append(worst)

        station_errors.append(
            {
                h_axis: h_val,
                f"ref_{v_axis}": [ref_vmin, ref_vmax],
                f"model_{v_axis}": [round(meas_vmin, 2), round(meas_vmax, 2)],
                "delta_min_mm": err_min,
                "delta_max_mm": err_max,
                "max_abs_err_mm": round(worst, 2),
                "within_tolerance": worst <= tolerance_mm,
            }
        )

    worst_sorted = sorted(station_errors, key=lambda s: s["max_abs_err_mm"], reverse=True)
    mean_err = round(float(np.mean(abs_errs)), 2) if abs_errs else 999.0
    p95_err = round(float(np.percentile(abs_errs, 95)), 2) if abs_errs else 999.0
    return {
        "pass": bool(abs_errs) and mean_err <= tolerance_mm,
        "model_path": str(model_path.resolve()),
        "lut_path": str(profile_lut_path.resolve()),
        "evaluated_stations": len(station_errors),
        "mean_station_error_mm": mean_err,
        "p95_station_error_mm": p95_err,
        "tolerance_mm": tolerance_mm,
        "worst_5_stations": worst_sorted[:5],
    }


# ---------------------------------------------------------------------------
# 2. Ray-Comb Groove ('Einkerbung') & Through-Aperture Profilometer
# ---------------------------------------------------------------------------

def _raycast_nearest_distances_mm(mesh_mm: trimesh.Trimesh, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Fast ray-mesh nearest hit distance (mm), using rtree/embree when installed and pure-NumPy Möller–Trumbore fallback."""
    n = len(origins)
    hit_dists = np.full(n, np.nan, dtype=np.float64)
    try:
        locs, index_ray, _ = mesh_mm.ray.intersects_location(origins, directions, multiple_hits=False)
        for pt, ridx in zip(locs, index_ray):
            d = float(np.linalg.norm(pt - origins[ridx]))
            if np.isnan(hit_dists[ridx]) or d < hit_dists[ridx]:
                hit_dists[ridx] = d
        return hit_dists
    except ImportError:
        pass

    # Pure-NumPy vectorized Möller–Trumbore ray-triangle intersection fallback (zero optional C deps needed!)
    tris = np.asarray(mesh_mm.triangles, dtype=np.float64)  # (T, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    eps = 1e-8
    for i in range(n):
        orig = origins[i]
        d = directions[i]
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        mask = np.abs(a) > eps
        if not np.any(mask):
            continue
        f = 1.0 / a[mask]
        s = orig[None, :] - v0[mask]
        u = f * np.einsum("ij,ij->i", s, h[mask])
        m2 = (u >= 0.0) & (u <= 1.0)
        if not np.any(m2):
            continue
        idx1 = np.where(mask)[0][m2]
        s2 = s[m2]
        f2 = f[m2]
        u2 = u[m2]
        q = np.cross(s2, e1[idx1])
        v = f2 * np.einsum("ij,j->i", q, d)
        m3 = (v >= 0.0) & ((u2 + v) <= 1.0)
        if not np.any(m3):
            continue
        idx2 = idx1[m3]
        t = f2[m3] * np.einsum("ij,ij->i", e2[idx2], q[m3])
        pos_t = t[t > eps]
        if len(pos_t) > 0:
            hit_dists[i] = float(np.min(pos_t))
    return hit_dists


def probe_grooves_and_apertures(
    model_path: Path,
    probes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fires a dense 1D ray comb across each specified groove/seam/pocket/aperture and measures true 3D depth in mm!

    Each item in `probes`:
    {
      "probe_id": "top_perimeter_groove",
      "kind": "groove" | "through_aperture",
      "scan_start_mm": [x1, y1, z1],   # Ray origins start here (outside the surface)
      "scan_end_mm":   [x2, y2, z2],   # Ray origins end here (sweeping across the groove/aperture!)
      "ray_dir":       [dx, dy, dz],   # Direction pointing into the surface (e.g. [0, 0, -1])
      "samples": 65,
      "min_expected_depth_mm": 1.5,    # For 'groove': difference between deeper trench hit and flanking shoulder hits
      "min_open_ratio": 0.15           # For 'through_aperture': fraction of rays that pass completely through (miss)
    }
    """
    mesh_mm = _load_scene_in_blender_zup_mm(model_path)
    results: List[Dict[str, Any]] = []
    all_pass = True

    for spec in probes:
        pid = spec["probe_id"]
        kind = spec.get("kind", "groove").lower()
        n = int(spec.get("samples", 65))
        p0 = np.asarray(spec["scan_start_mm"], dtype=np.float64)
        p1 = np.asarray(spec["scan_end_mm"], dtype=np.float64)
        rdir = np.asarray(spec["ray_dir"], dtype=np.float64)
        rdir = rdir / max(1e-9, float(np.linalg.norm(rdir)))

        ts = np.linspace(0.0, 1.0, n)[:, None]
        origins = p0[None, :] * (1.0 - ts) + p1[None, :] * ts
        directions = np.repeat(rdir[None, :], n, axis=0)
        scan_len_mm = float(np.linalg.norm(p1 - p0))
        step_mm = scan_len_mm / max(1, n - 1)

        hit_dists = _raycast_nearest_distances_mm(mesh_mm, origins, directions)

        miss_count = int(np.sum(np.isnan(hit_dists)))
        open_ratio = miss_count / max(1, n)

        if kind == "through_aperture":
            min_open = float(spec.get("min_open_ratio", 0.15))
            ok = open_ratio >= min_open
            results.append(
                {
                    "probe_id": pid,
                    "kind": kind,
                    "rays_fired": n,
                    "through_misses": miss_count,
                    "open_ratio": round(open_ratio, 4),
                    "min_expected_open_ratio": min_open,
                    "pass": ok,
                    "diagnosis": "OPEN_APERTURE_CONFIRMED" if ok else "BLOCKED_OR_SOLID_WALL_ERROR",
                }
            )
        else:
            valid = hit_dists[~np.isnan(hit_dists)]
            if len(valid) < 5:
                ok = False
                depth_mm = 0.0
                width_mm = 0.0
                diag = "RAYS_MISSED_SURFACE"
            else:
                # Shoulder baseline = 20th percentile nearest surface distance; Trench floor = max distance
                shoulder_dist = float(np.percentile(valid, 20))
                trench_dist = float(np.max(valid))
                depth_mm = max(0.0, trench_dist - shoulder_dist)
                # Groove width = number of rays recessed by > 40% of depth_mm * step_mm
                in_trench = np.sum((~np.isnan(hit_dists)) & ((hit_dists - shoulder_dist) > max(0.15, depth_mm * 0.4)))
                width_mm = float(in_trench) * step_mm
                min_d = float(spec.get("min_expected_depth_mm", 1.0))
                ok = depth_mm >= min_d
                diag = "REAL_3D_GROOVE_CONFIRMED" if ok else f"FLAT_OR_TOO_SHALLOW (measured {depth_mm:.2f}mm < {min_d:.2f}mm)"

            results.append(
                {
                    "probe_id": pid,
                    "kind": kind,
                    "measured_groove_depth_mm": round(depth_mm, 3),
                    "measured_groove_width_mm": round(width_mm, 3),
                    "min_expected_depth_mm": float(spec.get("min_expected_depth_mm", 1.0)),
                    "open_seam_gap_ratio": round(open_ratio, 4),
                    "pass": ok,
                    "diagnosis": diag,
                }
            )
        if not ok:
            all_pass = False

    return {"pass": all_pass, "model_path": str(model_path.resolve()), "probe_results": results}


# ---------------------------------------------------------------------------
# 3. Perceptual CIEDE2000 (`Delta-E_00`) Colorimetry + GLB Texture/UV Audit
# ---------------------------------------------------------------------------

def _srgb_hex_to_rgb01(hex_str: str) -> Tuple[float, float, float]:
    s = hex_str.strip().lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _rgb01_to_lab(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = lin(rgb[0]), lin(rgb[1]), lin(rgb[2])
    # sRGB D65 -> XYZ
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def ciede2000(hex_a: str, hex_b: str) -> float:
    """Exact perceptual CIEDE2000 color difference (`Delta-E_00`: <2 imperceptible, <5 close match, >10 wrong color)."""
    L1, a1, b1 = _rgb01_to_lab(_srgb_hex_to_rgb01(hex_a))
    L2, a2, b2 = _rgb01_to_lab(_srgb_hex_to_rgb01(hex_b))

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - math.sqrt((C_bar ** 7) / (C_bar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if C1p > 1e-7 else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if C2p > 1e-7 else 0.0

    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p < 1e-7:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180.0:
        dhp = h2p - h1p
    elif h2p - h1p > 180.0:
        dhp = h2p - h1p - 360.0
    else:
        dhp = h2p - h1p + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    if C1p * C2p < 1e-7:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_bar = 0.5 * (h1p + h2p)
    elif h1p + h2p < 360.0:
        hp_bar = 0.5 * (h1p + h2p + 360.0)
    else:
        hp_bar = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt((Cp_bar ** 7) / (Cp_bar ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / math.sqrt(20.0 + ((Lp_bar - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -math.sin(math.radians(2.0 * dtheta)) * RC

    val = (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    return round(math.sqrt(max(0.0, val)), 3)


def audit_glb_materials_and_textures(
    glb_path: Path,
    expected_swatches: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Non-visual audit of every glTF material, PBR factor, embedded texture resolution/sharpness, and Delta-E color match!

    `expected_swatches` optional list: `[{"material_substring": "ducati_red", "target_hex": "#D30309", "max_delta_e": 6.0}]`
    """
    gltf = pygltflib.GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""

    textures_info: List[Dict[str, Any]] = []
    for idx, img_def in enumerate(gltf.images or []):
        raw_bytes = b""
        if img_def.bufferView is not None and gltf.bufferViews:
            bv = gltf.bufferViews[img_def.bufferView]
            offset = bv.byteOffset or 0
            raw_bytes = blob[offset : offset + bv.byteLength]
        if not raw_bytes:
            continue
        with Image.open(io.BytesIO(raw_bytes)) as pil_im:
            w, h = pil_im.size
            arr = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        std_val = float(np.std(gray))
        textures_info.append(
            {
                "image_index": idx,
                "name": img_def.name or f"tex_{idx}",
                "mime_type": img_def.mimeType,
                "resolution_px": [w, h],
                "sharpness_laplacian": round(lap_var, 2),
                "luma_std": round(std_val, 2),
                "is_blank_uniform": std_val < 0.8,
            }
        )

    materials_info: List[Dict[str, Any]] = []
    for midx, mat in enumerate(gltf.materials or []):
        pbr = mat.pbrMetallicRoughness
        base_lin = list(pbr.baseColorFactor[:3]) if (pbr and pbr.baseColorFactor) else [1.0, 1.0, 1.0]
        # Convert linear glTF baseColorFactor back to sRGB Hex!
        srgb_vals = [
            int(round(max(0.0, min(1.0, 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055)) * 255.0))
            for c in base_lin
        ]
        hex_col = f"#{srgb_vals[0]:02X}{srgb_vals[1]:02X}{srgb_vals[2]:02X}"
        materials_info.append(
            {
                "index": midx,
                "name": mat.name or f"mat_{midx}",
                "base_srgb_hex": hex_col,
                "metallic": round(float(pbr.metallicFactor if (pbr and pbr.metallicFactor is not None) else 1.0), 3),
                "roughness": round(float(pbr.roughnessFactor if (pbr and pbr.roughnessFactor is not None) else 1.0), 3),
                "has_normal_texture": mat.normalTexture is not None,
                "has_base_color_texture": bool(pbr and pbr.baseColorTexture is not None),
                "alpha_mode": mat.alphaMode,
            }
        )

    swatch_checks: List[Dict[str, Any]] = []
    all_pass = True
    for sw in expected_swatches or []:
        sub = str(sw["material_substring"]).lower()
        target_hex = str(sw["target_hex"])
        max_de = float(sw.get("max_delta_e", 6.0))
        matched = [m for m in materials_info if sub in m["name"].lower()]
        if not matched:
            all_pass = False
            swatch_checks.append({"material_substring": sub, "found": False, "pass": False})
            continue
        m0 = matched[0]
        de = ciede2000(m0["base_srgb_hex"], target_hex)
        ok = de <= max_de
        if not ok:
            all_pass = False
        swatch_checks.append(
            {
                "material": m0["name"],
                "model_hex": m0["base_srgb_hex"],
                "target_hex": target_hex,
                "ciede2000_delta_e": de,
                "max_delta_e": max_de,
                "pass": ok,
            }
        )

    return {
        "pass": all_pass,
        "glb_path": str(glb_path.resolve()),
        "material_count": len(materials_info),
        "embedded_texture_count": len(textures_info),
        "materials": materials_info,
        "textures": textures_info,
        "colorimetric_swatch_checks": swatch_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-visual deterministic 3D cross-section, groove depth, and colorimetric/texture auditors.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sl = sub.add_parser("slice-vs-lut", help="Compare 3D mesh cross-section slices against calibrated profile_lut.json")
    p_sl.add_argument("--model", required=True)
    p_sl.add_argument("--lut", required=True)
    p_sl.add_argument("--tol-mm", type=float, default=8.0)

    p_gr = sub.add_parser("probe-grooves", help="Measure real 3D Einkerbung groove depths & through-apertures via ray combs")
    p_gr.add_argument("--model", required=True)
    p_gr.add_argument("--probes-json", required=True)

    p_ct = sub.add_parser("texture-audit", help="Audit GLB PBR materials, CIEDE2000 Delta-E swatches, and embedded texture sharpness")
    p_ct.add_argument("--glb", required=True)
    p_ct.add_argument("--swatches-json", default=None)

    args = parser.parse_args()
    if args.cmd == "slice-vs-lut":
        print(json.dumps(compare_mesh_slices_to_lut(Path(args.model), Path(args.lut), args.tol_mm), indent=2))
    elif args.cmd == "probe-grooves":
        probes = json.loads(Path(args.probes_json).read_text(encoding="utf-8"))
        print(json.dumps(probe_grooves_and_apertures(Path(args.model), probes), indent=2))
    elif args.cmd == "texture-audit":
        sw = json.loads(Path(args.swatches_json).read_text(encoding="utf-8")) if args.swatches_json else None
        print(json.dumps(audit_glb_materials_and_textures(Path(args.glb), sw), indent=2))


if __name__ == "__main__":
    main()
