"""Camera PnP Calibrator, Orthographic Pixel-to-Millimeter Mapper & Automatic SVG/Profile LUT Extractor.

Why this exists (Speed + Token-Efficiency + Open-Source-LLM Friendly):
Instead of an LLM hand-typing 2,000 raw pixel tuples into Python scripts (burning tokens and hallucinating coordinates):
1. `ortho-profile`: Calibrates a side/front/top/rear reference image using 2 physical landmarks in millimeters
   (e.g. front & rear axle centers, or left/right chassis edges), extracts the binary silhouette mask + internal
   aperture cutouts + Canny internal groove/seam edges, and outputs:
   - Exact millimeter-scaled `.svg` vector contours (directly importable by `build123d` `import_svg` or Blender!)
   - A compact `profile_lut.json` station lookup table (e.g., 48 longitudinal stations giving exact `[min_mm, max_mm]`),
     ready for programmatic CAD lofting or Class-A guide surface generation!
   - A diagnostic millimeter-grid overlay PNG (`calibrated_ruler_overlay.png`).
2. `solve-pnp`: Given >= 4 3D world landmarks (`xyz_mm`) and their 2D image pixels (`uv_px`) + 35mm-eq focal length,
   solves exact camera extrinsics (`cv2.solvePnP`) and outputs Blender camera `location_m`, `rotation_quaternion_wxyz`,
   `rotation_euler_deg`, `lens_mm`, and reprojection error in pixels!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _to_uint8_image(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def extract_foreground_mask(
    img_bgra_or_bgr: np.ndarray,
    bg_mode: str = "auto",
    canny_sigma: float = 0.33,
) -> np.ndarray:
    """Return uint8 binary mask (255 = object foreground, 0 = background)."""
    img_bgra_or_bgr = _to_uint8_image(img_bgra_or_bgr)
    h, w = img_bgra_or_bgr.shape[:2]
    if img_bgra_or_bgr.shape[2] == 4:
        alpha = img_bgra_or_bgr[:, :, 3]
        trans_ratio = float(np.mean(alpha < 20))
        if bg_mode in ("auto", "alpha") and 0.02 < trans_ratio < 0.99:
            return np.where(alpha > 127, 255, 0).astype(np.uint8)

    bgr = img_bgra_or_bgr[:, :, :3]
    # Prefer clean 8x8 exterior corners first so tightly cropped objects touching top/side borders aren't misclassified as background!
    csz = min(8, h // 6, w // 6)
    corners = [
        bgr[0:csz, 0:csz, :].reshape(-1, 3),
        bgr[0:csz, w - csz : w, :].reshape(-1, 3),
        bgr[h - csz : h, 0:csz, :].reshape(-1, 3),
        bgr[h - csz : h, w - csz : w, :].reshape(-1, 3),
    ]
    clean_corners = [c.astype(np.float32) for c in corners if float(np.mean(np.std(c.astype(np.float32), axis=0))) < 7.5]
    if bg_mode in ("auto", "studio") and len(clean_corners) >= 2:
        # Pick the brightest (or darkest) uniform exterior corner cluster as true studio backdrop
        c_meds = [np.median(c, axis=0) for c in clean_corners]
        c_meds.sort(key=lambda m: float(np.mean(m)), reverse=True)
        bg_med = c_meds[0]
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
        raw = np.where(diff > 13.5, 255, 0).astype(np.uint8)
    else:
        # Sample border pixels to estimate uniform studio background color (white, gray, black)
        border = np.concatenate(
            [
                bgr[0:6, :, :].reshape(-1, 3),
                bgr[h - 6 : h, :, :].reshape(-1, 3),
                bgr[:, 0:6, :].reshape(-1, 3),
                bgr[:, w - 6 : w, :].reshape(-1, 3),
            ],
            axis=0,
        ).astype(np.float32)
        bg_med = np.median(border, axis=0)
        bg_std = float(np.mean(np.std(border, axis=0)))

        if bg_mode in ("auto", "studio") and bg_std < 26.0:
            diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
            thresh_val = max(18.0, bg_std * 3.2)
            raw = np.where(diff > thresh_val, 255, 0).astype(np.uint8)
        else:
            # GrabCut seeded with central 84% box
            mask_gc = np.zeros((h, w), np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            rect = (int(w * 0.06), int(h * 0.06), int(w * 0.88), int(h * 0.88))
            cv2.grabCut(bgr, mask_gc, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
            raw = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cleaned


def draw_millimeter_ruler_overlay(
    bgr: np.ndarray,
    mask: np.ndarray,
    origin_uv: Tuple[float, float],
    px_per_mm: float,
    h_axis_label: str = "X_mm",
    v_axis_label: str = "Z_mm",
    step_mm: float = 100.0,
    flip_h: bool = False,
) -> np.ndarray:
    """Burn a crisp millimeter world-coordinate grid + silhouette contour onto the image for VLM/LLM precision."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    u0, v0 = origin_uv

    # Auto-pick grid spacing so there are ~8-16 grid lines across the image
    span_mm = w / max(1e-6, px_per_mm)
    if step_mm <= 0:
        raw_step = span_mm / 12.0
        for candidate in (5, 10, 20, 25, 50, 100, 200, 250, 500):
            if candidate >= raw_step:
                step_mm = float(candidate)
                break
        else:
            step_mm = 500.0

    sign_h = -1.0 if flip_h else 1.0
    min_h_mm = math.floor(((0 - u0) / px_per_mm * sign_h) / step_mm) * step_mm
    max_h_mm = math.ceil(((w - u0) / px_per_mm * sign_h) / step_mm) * step_mm
    if min_h_mm > max_h_mm:
        min_h_mm, max_h_mm = max_h_mm, min_h_mm

    # Draw vertical millimeter grid lines
    cur = min_h_mm
    while cur <= max_h_mm + 1e-6:
        u = int(round(u0 + (cur * sign_h) * px_per_mm))
        if 0 <= u < w:
            is_zero = abs(cur) < 1e-5
            color = (60, 220, 255) if is_zero else (95, 95, 95)
            overlay = vis.copy()
            cv2.line(overlay, (u, 0), (u, h - 1), color, 2 if is_zero else 1)
            cv2.addWeighted(overlay, 0.38 if not is_zero else 0.75, vis, 0.62 if not is_zero else 0.25, 0, vis)
            cv2.putText(
                vis,
                f"{int(round(cur))}",
                (u + 3, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (40, 240, 255) if is_zero else (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
        cur += step_mm

    # Draw horizontal millimeter grid lines (+Z goes UP, so v = v0 - z_mm * px_per_mm)
    min_v_mm = math.floor(((v0 - h) / px_per_mm) / step_mm) * step_mm
    max_v_mm = math.ceil(((v0 - 0) / px_per_mm) / step_mm) * step_mm
    cur = min_v_mm
    while cur <= max_v_mm + 1e-6:
        v = int(round(v0 - cur * px_per_mm))
        if 0 <= v < h:
            is_zero = abs(cur) < 1e-5
            color = (60, 255, 120) if is_zero else (95, 95, 95)
            overlay = vis.copy()
            cv2.line(overlay, (0, v), (w - 1, v), color, 2 if is_zero else 1)
            cv2.addWeighted(overlay, 0.38 if not is_zero else 0.75, vis, 0.62 if not is_zero else 0.25, 0, vis)
            cv2.putText(
                vis,
                f"{int(round(cur))}mm",
                (6, max(14, v - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (60, 255, 120) if is_zero else (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
        cur += step_mm

    # Draw extracted outer & inner contours
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, contours, -1, (0, 255, 180), 1)
    cv2.putText(
        vis,
        f"Axes: horiz={h_axis_label} ({'-' if flip_h else '+'}right), vert={v_axis_label} (+up) | scale={px_per_mm:.4f} px/mm",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 240, 120),
        1,
        cv2.LINE_AA,
    )
    return vis


def calibrate_ortho_and_extract_profile(
    image_path: Path,
    out_dir: Path,
    anchor_a_uv: Tuple[float, float],
    anchor_a_mm: Tuple[float, float],
    anchor_b_uv: Tuple[float, float],
    anchor_b_mm: Tuple[float, float],
    h_axis_label: str = "X_mm",
    v_axis_label: str = "Z_mm",
    stations: int = 48,
    simplify_eps_mm: float = 1.2,
    bg_mode: str = "auto",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    img = _to_uint8_image(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    du = anchor_b_uv[0] - anchor_a_uv[0]
    dv = anchor_b_uv[1] - anchor_a_uv[1]
    d_px = math.hypot(du, dv)
    dh_mm = anchor_b_mm[0] - anchor_a_mm[0]
    dv_mm = anchor_b_mm[1] - anchor_a_mm[1]
    d_mm = math.hypot(dh_mm, dv_mm)
    if d_px < 5.0 or d_mm < 1e-3:
        raise ValueError("Anchors must be distinct in both pixels and millimeters.")

    px_per_mm = d_px / d_mm
    # Check whether image +U points along -H (e.g. left-side vehicle photo where +X forward points left!)
    flip_h = (du * dh_mm) < 0 if abs(dh_mm) > 1e-3 else False
    sign_h = -1.0 if flip_h else 1.0

    # Compute pixel coordinates of world (0, 0) in (H_mm, V_mm)
    u0 = anchor_a_uv[0] - (anchor_a_mm[0] * sign_h) * px_per_mm
    v0 = anchor_a_uv[1] + anchor_a_mm[1] * px_per_mm  # +V_mm is UP (-v pixel)

    mask = extract_foreground_mask(img, bg_mode=bg_mode)
    mask_path = out_dir / "silhouette_mask.png"
    cv2.imwrite(str(mask_path), mask)

    # Extract internal feature edges (grooves / Einkerbungen / panel lines) inside silhouette
    bgr = img[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray[mask > 0])) if np.any(mask > 0) else 128.0
    edges = cv2.Canny(gray, int(max(20, 0.5 * med)), int(min(240, 1.35 * med)))
    eroded_mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    internal_edges = cv2.bitwise_and(edges, eroded_mask)
    edges_path = out_dir / "internal_feature_edges.png"
    cv2.imwrite(str(edges_path), internal_edges)

    # Convert contours to millimeter coordinates & export SVG
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    eps_px = max(1.0, simplify_eps_mm * px_per_mm)
    svg_paths: List[str] = []
    contour_polys_mm: List[Dict[str, Any]] = []
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise RuntimeError("Empty foreground silhouette mask.")

    h_coords_all = ((xs - u0) / px_per_mm) * sign_h
    v_coords_all = (v0 - ys) / px_per_mm
    bbox_mm = {
        f"{h_axis_label}_min": round(float(np.min(h_coords_all)), 2),
        f"{h_axis_label}_max": round(float(np.max(h_coords_all)), 2),
        f"{v_axis_label}_min": round(float(np.min(v_coords_all)), 2),
        f"{v_axis_label}_max": round(float(np.max(v_coords_all)), 2),
        f"{h_axis_label}_span": round(float(np.max(h_coords_all) - np.min(h_coords_all)), 2),
        f"{v_axis_label}_span": round(float(np.max(v_coords_all) - np.min(v_coords_all)), 2),
    }

    for idx, cnt in enumerate(contours):
        area_mm2 = cv2.contourArea(cnt) / (px_per_mm ** 2)
        if area_mm2 < 25.0:  # Ignore tiny <25 mm^2 dust specks
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, True)[:, 0, :]
        pts_mm = [
            [
                round(float(((pt[0] - u0) / px_per_mm) * sign_h), 3),
                round(float((v0 - pt[1]) / px_per_mm), 3),
            ]
            for pt in approx
        ]
        is_hole = bool(hierarchy is not None and hierarchy[0][idx][3] != -1)
        contour_polys_mm.append(
            {
                "index": idx,
                "kind": "aperture_hole" if is_hole else "outer_boundary",
                "area_mm2": round(float(area_mm2), 2),
                "vertex_count": len(pts_mm),
                "points_mm": pts_mm,
            }
        )
        # SVG uses +Y down, so negate V_mm in SVG coordinates so shape is upright
        d_cmds = " ".join(
            f"{'M' if i == 0 else 'L'} {p[0]:.3f} {-p[1]:.3f}" for i, p in enumerate(pts_mm)
        ) + " Z"
        svg_paths.append(d_cmds)

    svg_file = out_dir / "silhouette_mm.svg"
    vb_x = bbox_mm[f"{h_axis_label}_min"] - 20.0
    vb_y = -bbox_mm[f"{v_axis_label}_max"] - 20.0
    vb_w = bbox_mm[f"{h_axis_label}_span"] + 40.0
    vb_h = bbox_mm[f"{v_axis_label}_span"] + 40.0
    svg_body = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb_x:.2f} {vb_y:.2f} {vb_w:.2f} {vb_h:.2f}" '
        f'width="{vb_w:.2f}mm" height="{vb_h:.2f}mm">\n'
        f'  <path fill-rule="evenodd" fill="#d30309" stroke="#111" stroke-width="0.5" d="{" ".join(svg_paths)}"/>\n'
        f"</svg>\n"
    )
    svg_file.write_text(svg_body, encoding="utf-8")

    # Build compact station LUT along horizontal axis
    h_min = bbox_mm[f"{h_axis_label}_min"]
    h_max = bbox_mm[f"{h_axis_label}_max"]
    station_rows: List[Dict[str, Any]] = []
    for h_val in np.linspace(h_min, h_max, stations):
        u_col = int(round(u0 + (h_val * sign_h) * px_per_mm))
        u_lo = max(0, u_col - 1)
        u_hi = min(mask.shape[1], u_col + 2)
        col_slice = mask[:, u_lo:u_hi]
        active_v = np.where(np.any(col_slice > 0, axis=1))[0]
        if len(active_v) == 0:
            continue
        v_top_px = int(np.min(active_v))
        v_bot_px = int(np.max(active_v))
        v_max_mm = round(float((v0 - v_top_px) / px_per_mm), 2)
        v_min_mm = round(float((v0 - v_bot_px) / px_per_mm), 2)
        station_rows.append(
            {
                h_axis_label: round(float(h_val), 2),
                f"{v_axis_label}_min": v_min_mm,
                f"{v_axis_label}_max": v_max_mm,
                f"{v_axis_label}_span": round(v_max_mm - v_min_mm, 2),
            }
        )

    ruler_vis = draw_millimeter_ruler_overlay(
        bgr,
        mask,
        origin_uv=(u0, v0),
        px_per_mm=px_per_mm,
        h_axis_label=h_axis_label,
        v_axis_label=v_axis_label,
        step_mm=0,
        flip_h=flip_h,
    )
    ruler_path = out_dir / "calibrated_ruler_overlay.png"
    cv2.imwrite(str(ruler_path), ruler_vis)

    lut = {
        "image_path": str(image_path.resolve()),
        "image_size_px": [img.shape[1], img.shape[0]],
        "px_per_mm": round(px_per_mm, 6),
        "mm_per_px": round(1.0 / px_per_mm, 6),
        "origin_uv_px": [round(u0, 3), round(v0, 3)],
        "flip_horizontal_axis": flip_h,
        "axes": {"horizontal": h_axis_label, "vertical": v_axis_label},
        "bounding_box_mm": bbox_mm,
        "files": {
            "silhouette_mask_png": str(mask_path.resolve()),
            "internal_edges_png": str(edges_path.resolve()),
            "silhouette_svg_mm": str(svg_file.resolve()),
            "ruler_overlay_png": str(ruler_path.resolve()),
        },
        "station_lut": station_rows,
        "contours_mm": contour_polys_mm,
    }
    lut_path = out_dir / "profile_lut.json"
    lut_path.write_text(json.dumps(lut, indent=2), encoding="utf-8")
    # Return compact summary without huge vertex arrays to keep STDOUT/MCP token-lean
    summary = dict(lut)
    summary["contour_count"] = len(contour_polys_mm)
    summary["contours_mm"] = f"Saved in {lut_path.resolve()} ({len(contour_polys_mm)} contours)"
    return summary


def solve_blender_camera_pnp(
    image_width_px: int,
    image_height_px: int,
    points_3d_mm: List[List[float]],
    points_2d_px: List[List[float]],
    focal_mm_35eq: float = 85.0,
    sensor_width_mm: float = 36.0,
) -> Dict[str, Any]:
    """Solve camera pose from >= 4 3D(mm)-to-2D(px) correspondences and output exact Blender camera transforms."""
    if len(points_3d_mm) < 4 or len(points_3d_mm) != len(points_2d_px):
        raise ValueError("Need at least 4 matching 3D (mm) and 2D (px) landmark pairs.")

    pts3d_m = np.asarray(points_3d_mm, dtype=np.float64) * 0.001
    pts2d = np.asarray(points_2d_px, dtype=np.float64)
    f_px = image_width_px * (focal_mm_35eq / sensor_width_mm)
    cx, cy = image_width_px * 0.5, image_height_px * 0.5
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    flag = cv2.SOLVEPNP_EPNP if len(pts3d_m) >= 6 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(pts3d_m, pts2d, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("cv2.solvePnP failed to converge on landmarks.")
    if len(pts3d_m) >= 4:
        rvec, tvec = cv2.solvePnPRefineLM(pts3d_m, pts2d, K, dist, rvec, tvec)

    proj, _ = cv2.projectPoints(pts3d_m, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    errors_px = np.linalg.norm(proj - pts2d, axis=1)

    R_cv, _ = cv2.Rodrigues(rvec)
    # OpenCV camera: +X right, +Y down, +Z forward.
    # Blender camera: +X right, +Y up, -Z forward => flip Y and Z axes:
    flip = np.diag([1.0, -1.0, -1.0])
    R_world_to_bcam = flip @ R_cv
    R_bcam_to_world = R_world_to_bcam.T
    cam_loc_m = (-R_cv.T @ tvec).ravel()

    # Convert 3x3 rotation matrix to Quaternion (w, x, y, z)
    tr = np.trace(R_bcam_to_world)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R_bcam_to_world[2, 1] - R_bcam_to_world[1, 2]) / s
        qy = (R_bcam_to_world[0, 2] - R_bcam_to_world[2, 0]) / s
        qz = (R_bcam_to_world[1, 0] - R_bcam_to_world[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R_bcam_to_world)))
        if i == 0:
            s = math.sqrt(1.0 + R_bcam_to_world[0, 0] - R_bcam_to_world[1, 1] - R_bcam_to_world[2, 2]) * 2.0
            qw = (R_bcam_to_world[2, 1] - R_bcam_to_world[1, 2]) / s
            qx = 0.25 * s
            qy = (R_bcam_to_world[0, 1] + R_bcam_to_world[1, 0]) / s
            qz = (R_bcam_to_world[0, 2] + R_bcam_to_world[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + R_bcam_to_world[1, 1] - R_bcam_to_world[0, 0] - R_bcam_to_world[2, 2]) * 2.0
            qw = (R_bcam_to_world[0, 2] - R_bcam_to_world[2, 0]) / s
            qx = (R_bcam_to_world[0, 1] + R_bcam_to_world[1, 0]) / s
            qy = 0.25 * s
            qz = (R_bcam_to_world[1, 2] + R_bcam_to_world[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R_bcam_to_world[2, 2] - R_bcam_to_world[0, 0] - R_bcam_to_world[1, 1]) * 2.0
            qw = (R_bcam_to_world[1, 0] - R_bcam_to_world[0, 1]) / s
            qx = (R_bcam_to_world[0, 2] + R_bcam_to_world[2, 0]) / s
            qy = (R_bcam_to_world[1, 2] + R_bcam_to_world[2, 1]) / s
            qz = 0.25 * s

    return {
        "image_size_px": [image_width_px, image_height_px],
        "sensor_width_mm": sensor_width_mm,
        "lens_mm": focal_mm_35eq,
        "blender_camera": {
            "location_m": [round(float(c), 6) for c in cam_loc_m],
            "rotation_quaternion_wxyz": [round(float(q), 6) for q in (qw, qx, qy, qz)],
            "matrix_3x3": [[round(float(v), 6) for v in row] for row in R_bcam_to_world],
        },
        "reprojection_error_px": {
            "mean_px": round(float(np.mean(errors_px)), 3),
            "max_px": round(float(np.max(errors_px)), 3),
            "per_point_px": [round(float(e), 3) for e in errors_px],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate reference views, extract SVG contours & profile LUTs, or solve PnP cameras.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_o = sub.add_parser("ortho-profile", help="Calibrate orthographic/side/top/front view and extract SVG + millimeter LUT")
    p_o.add_argument("--image", required=True)
    p_o.add_argument("--out-dir", required=True)
    p_o.add_argument("--anchor-a-uv", nargs=2, type=float, required=True)
    p_o.add_argument("--anchor-a-mm", nargs=2, type=float, required=True)
    p_o.add_argument("--anchor-b-uv", nargs=2, type=float, required=True)
    p_o.add_argument("--anchor-b-mm", nargs=2, type=float, required=True)
    p_o.add_argument("--h-axis", default="X_mm")
    p_o.add_argument("--v-axis", default="Z_mm")
    p_o.add_argument("--stations", type=int, default=48)
    p_o.add_argument("--simplify-eps-mm", type=float, default=1.2)
    p_o.add_argument("--bg-mode", default="auto", choices=["auto", "alpha", "studio", "grabcut"])

    p_p = sub.add_parser("solve-pnp", help="Solve Blender 3D camera pose from >=4 3D-to-2D correspondences JSON")
    p_p.add_argument("--correspondences-json", required=True, help="JSON file with image_size_px, focal_mm_35eq, points_3d_mm, points_2d_px")

    args = parser.parse_args()
    if args.cmd == "ortho-profile":
        res = calibrate_ortho_and_extract_profile(
            Path(args.image),
            Path(args.out_dir),
            tuple(args.anchor_a_uv),
            tuple(args.anchor_a_mm),
            tuple(args.anchor_b_uv),
            tuple(args.anchor_b_mm),
            h_axis_label=args.h_axis,
            v_axis_label=args.v_axis,
            stations=args.stations,
            simplify_eps_mm=args.simplify_eps_mm,
            bg_mode=args.bg_mode,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "solve-pnp":
        spec = json.loads(Path(args.correspondences_json).read_text(encoding="utf-8"))
        w_px, h_px = spec["image_size_px"]
        res = solve_blender_camera_pnp(
            w_px,
            h_px,
            spec["points_3d_mm"],
            spec["points_2d_px"],
            focal_mm_35eq=float(spec.get("focal_mm_35eq", 85.0)),
            sensor_width_mm=float(spec.get("sensor_width_mm", 36.0)),
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
