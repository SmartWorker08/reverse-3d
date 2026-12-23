"""Universal Photo, Video & Full-Scene 3D Metrology Toolkit (`scene_and_photo_metrology.py`).

Enables accurate 1:1 metric 3D reverse engineering even when orthographic blueprints or OEM spec sheets
DO NOT EXIST — e.g., a single perspective photo, casual multi-angle snapshots, raw handheld video frames,
or an entire multi-object room / desk / street scene!

Capabilities:
1. `single-photo-vp` (fSpy 2-Point / 3-Point Vanishing-Point Camera Calibration):
   - Intersects parallel pixel line segments along orthogonal world axes (`X`, `Y`, and optionally `Z`) via SVD.
   - Solves camera focal length `f_px` and `lens_mm_35eq` from the vanishing-point orthogonality constraint
     `v_i^T K^-T K^-1 v_j = 0`, recovers an exact `SO(3)` camera rotation matrix `R` via SVD orthogonalization,
     computes metric camera position `t_mm` from a single known reference dimension, and exports a ready-to-use
     Blender / `gpu_render_studio.py` perspective camera JSON + `vp_calibration_overlay.png`.
2. `cross-ratio-measure` (Criminisi Projective Single-View Height & Length Metrology):
   - Uses projective cross-ratio invariance between the ground-plane horizon line, vertical vanishing point `v_z`,
     and ONE known reference height (e.g., standard door `2000 mm`, desk `730 mm`, credit card `85.60 mm`,
     USB-C port `8.40 mm`, 17" rim `431.8 mm`) to measure exact heights in millimeters of arbitrary objects in a single photo.
3. `rectify-plane` (Perspective-to-Orthographic Homography Unwarper):
   - Warps any angled planar surface (facade, PCB, control panel, wall, floor, license/badge plate, tabletop)
     from 4 pixel corners + real `width_mm x height_mm` into a true metric orthographic blueprint & texture PNG
     with an annotated millimeter coordinate grid (`rectified_ruler_overlay.png`).
4. `multiview-triangulate` (Two-View / Video-Keyframe SIFT + Essential-Matrix 3D Metric Point Cloud):
   - Matches SIFT (or ORB fallback) features across two perspective photos or video frames, estimates the Essential
     Matrix with RANSAC, recovers relative camera pose `(R, t)`, triangulates 3D landmarks, applies metric scale
     from any single known point-to-point distance, and exports `sparse_cloud_mm.ply` + `epipolar_matches.png`.
5. `lighting-probe` (Photometric Key-Light, Shadow-Softness & White-Balance Analyzer):
   - Analyzes diffuse/specular luminance percentiles, neutral gray balance (Kelvin estimate), and dominant shadow
     gradient angle from a reference photo so Blender Cycles & Godot 4 studio rigs match reference lighting.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _intersect_homogeneous_lines(segments_uv: Sequence[Sequence[float]]) -> Tuple[np.ndarray, float]:
    """Find best-fit vanishing point `[vx, vy, vw]` in homogeneous image coords from >=2 2D segments `[u1,v1,u2,v2]`."""
    if len(segments_uv) < 2:
        raise ValueError("Each vanishing point requires at least 2 parallel line segments [u1, v1, u2, v2].")
    lines = []
    for seg in segments_uv:
        u1, v1, u2, v2 = [float(c) for c in seg]
        p1 = np.array([u1, v1, 1.0], dtype=np.float64)
        p2 = np.array([u2, v2, 1.0], dtype=np.float64)
        ln = np.cross(p1, p2)
        nrm = math.hypot(ln[0], ln[1])
        if nrm < 1e-9:
            continue
        lines.append(ln / nrm)
    if len(lines) < 2:
        raise ValueError("Degenerate zero-length line segments supplied.")
    L = np.stack(lines, axis=0)
    _, _, vt = np.linalg.svd(L)
    vp = vt[-1]
    if abs(vp[2]) > 1e-9:
        vp = vp / vp[2]
        residuals = np.abs(L @ vp)
        rms_px = float(np.sqrt(np.mean(residuals ** 2)))
    else:
        rms_px = 0.0
    return vp, rms_px


def calibrate_single_photo_vanishing_points(
    image_path: Path,
    out_dir: Path,
    x_lines_uv: Sequence[Sequence[float]],
    y_lines_uv: Sequence[Sequence[float]],
    z_lines_uv: Optional[Sequence[Sequence[float]]] = None,
    origin_uv: Optional[Tuple[float, float]] = None,
    reference_segment: Optional[Dict[str, Any]] = None,
    fallback_fov_mm_35eq: float = 35.0,
) -> Dict[str, Any]:
    """Recover focal length, SO(3) camera pose, and metric Blender camera from 2 or 3 orthogonal vanishing points."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    bgr = _to_uint8_bgr(raw)
    h, w = bgr.shape[:2]
    cx, cy = w * 0.5, h * 0.5

    vp_x, rms_x = _intersect_homogeneous_lines(x_lines_uv)
    vp_y, rms_y = _intersect_homogeneous_lines(y_lines_uv)
    vp_z, rms_z = (_intersect_homogeneous_lines(z_lines_uv) if z_lines_uv and len(z_lines_uv) >= 2 else (None, 0.0))

    # Solve focal length f_px from orthogonality: (vx - cx)(vy - cx) + (vx_y - cy)(vy_y - cy) + f^2 = 0
    f2_candidates: List[float] = []
    pairs = [(vp_x, vp_y)]
    if vp_z is not None:
        pairs.extend([(vp_x, vp_z), (vp_y, vp_z)])

    for va, vb in pairs:
        if abs(va[2]) > 1e-7 and abs(vb[2]) > 1e-7:
            dot_c = (va[0] - cx) * (vb[0] - cx) + (va[1] - cy) * (vb[1] - cy)
            if dot_c < -1.0:
                f2_candidates.append(-dot_c)

    if f2_candidates:
        f_px = float(math.sqrt(float(np.median(f2_candidates))))
        focal_method = "vanishing_point_orthogonality"
    else:
        # Parallel / near-orthographic vertical lines (1-point or architectural 2-point where horizon passes near center)
        f_px = float((max(w, h) * fallback_fov_mm_35eq) / 36.0)
        focal_method = "fallback_35mm_equiv"

    lens_mm_35eq = float(f_px * 36.0 / max(w, h))
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    def _vp_to_cam_dir(vp: np.ndarray) -> np.ndarray:
        if abs(vp[2]) <= 1e-7:
            d = np.array([vp[0], vp[1], 0.0], dtype=np.float64)
        else:
            d = K_inv @ vp
        return d / max(1e-12, float(np.linalg.norm(d)))

    rx = _vp_to_cam_dir(vp_x)
    ry = _vp_to_cam_dir(vp_y)
    # Orient Z upward in image (negative OpenCV camera Y) by convention
    rz = _vp_to_cam_dir(vp_z) if vp_z is not None else np.cross(rx, ry)
    if rz[1] > 0:
        rz = -rz
    # Ensure right-handed basis (rx x ry) . rz > 0
    if float(np.dot(np.cross(rx, ry), rz)) < 0:
        ry = -ry

    R_raw = np.column_stack([rx, ry, rz])
    U, _, Vt = np.linalg.svd(R_raw)
    R_wc = U @ Vt
    if np.linalg.det(R_wc) < 0:
        U[:, -1] *= -1.0
        R_wc = U @ Vt

    # Metric camera translation t_mm (in OpenCV camera frame: X_cam = R_wc * X_world + t_cam)
    o_uv = origin_uv if origin_uv is not None else (cx, cy)
    ray_o = K_inv @ np.array([float(o_uv[0]), float(o_uv[1]), 1.0], dtype=np.float64)
    ray_o = ray_o / float(np.linalg.norm(ray_o))

    depth_mm = 1000.0
    if reference_segment:
        # Segment starting at world origin (or base_xyz_mm) along axis ("X","Y","Z") with known length_mm
        axis_map = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
        ax_vec = axis_map[str(reference_segment.get("axis", "X")).upper()]
        L_mm = float(reference_segment["length_mm"])
        p1_uv = reference_segment.get("p1_uv", o_uv)
        p2_uv = reference_segment["p2_uv"]
        r1 = K_inv @ np.array([float(p1_uv[0]), float(p1_uv[1]), 1.0], dtype=np.float64)
        r2 = K_inv @ np.array([float(p2_uv[0]), float(p2_uv[1]), 1.0], dtype=np.float64)
        # Solve lambda1 * r1 + L_mm * (R_wc @ ax_vec) = lambda2 * r2 in least squares!
        A_ls = np.column_stack([r1, -r2])
        b_ls = -L_mm * (R_wc @ ax_vec)
        sol, _, _, _ = np.linalg.lstsq(A_ls, b_ls, rcond=None)
        if sol[0] > 1.0:
            depth_mm = float(sol[0]) * float(np.linalg.norm(r1))

    t_cam_mm = ray_o * depth_mm
    # Camera center in world coordinates: C_world = -R_wc^T * t_cam
    cam_pos_world_mm = -(R_wc.T @ t_cam_mm)

    # Convert OpenCV camera basis (+X right, +Y down, +Z forward) to Blender camera basis (+X right, +Y up, -Z forward)
    cv_to_bl = np.diag([1.0, -1.0, -1.0])
    R_bl_world = R_wc.T @ cv_to_bl

    # Derive spherical azimuth/elevation around origin for gpu_render_studio.py compatibility
    dx, dy, dz = float(cam_pos_world_mm[0]), float(cam_pos_world_mm[1]), float(cam_pos_world_mm[2])
    horiz_dist = math.hypot(dx, dy)
    elev_deg = math.degrees(math.atan2(dz, max(1e-6, horiz_dist)))
    azim_deg = (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0

    out_dir.mkdir(parents=True, exist_ok=True)
    vis = bgr.copy()
    colors = {"X": (60, 70, 245), "Y": (80, 220, 70), "Z": (245, 160, 50)}
    for axis_lbl, segs, vp in (("X", x_lines_uv, vp_x), ("Y", y_lines_uv, vp_y), ("Z", z_lines_uv or [], vp_z)):
        col = colors[axis_lbl]
        for s in segs:
            u1, v1, u2, v2 = [int(round(float(v))) for v in s]
            cv2.line(vis, (u1, v1), (u2, v2), col, 2, cv2.LINE_AA)
            if vp is not None and abs(vp[2]) > 1e-6:
                cv2.line(vis, (u1, v1), (int(round(vp[0])), int(round(vp[1]))), col, 1, cv2.LINE_AA)

    if abs(vp_x[2]) > 1e-6 and abs(vp_y[2]) > 1e-6:
        cv2.line(
            vis,
            (int(round(vp_x[0])), int(round(vp_x[1]))),
            (int(round(vp_y[0])), int(round(vp_y[1]))),
            (0, 240, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.circle(vis, (int(round(o_uv[0])), int(round(o_uv[1]))), 6, (255, 255, 255), -1, cv2.LINE_AA)
    banner = f"VP Camera Solve | f={f_px:.1f}px ({lens_mm_35eq:.1f}mm 35eq) | Cam_mm=[{dx:.0f},{dy:.0f},{dz:.0f}]"
    cv2.rectangle(vis, (12, 12), (min(w - 12, 860), 52), (18, 20, 25), -1)
    cv2.putText(vis, banner, (22, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 2, cv2.LINE_AA)
    overlay_path = out_dir / "vp_calibration_overlay.png"
    cv2.imwrite(str(overlay_path), vis)

    result = {
        "image_path": str(image_path.resolve()),
        "resolution_px": [w, h],
        "focal_method": focal_method,
        "focal_px": round(f_px, 3),
        "lens_mm_35eq": round(lens_mm_35eq, 3),
        "vanishing_points_px": {
            "X": [round(float(v), 3) for v in vp_x],
            "Y": [round(float(v), 3) for v in vp_y],
            "Z": [round(float(v), 3) for v in vp_z] if vp_z is not None else None,
            "rms_residual_px": {"X": round(rms_x, 3), "Y": round(rms_y, 3), "Z": round(rms_z, 3)},
        },
        "camera_world_position_mm": [round(float(v), 3) for v in cam_pos_world_mm],
        "camera_world_position_meters": [round(float(v) * 0.001, 6) for v in cam_pos_world_mm],
        "blender_camera_matrix_3x3": [[round(float(v), 6) for v in row] for row in R_bl_world],
        "studio_custom_camera_spec": {
            "name": "matched_vp_photo_cam",
            "projection": "PERSP",
            "lens_mm": round(lens_mm_35eq, 2),
            "target_mm": [0.0, 0.0, 0.0],
            "azimuth_deg": round(azim_deg, 2),
            "elevation_deg": round(elev_deg, 2),
            "distance_mm": round(float(np.linalg.norm(cam_pos_world_mm)), 2),
        },
        "overlay_png": str(overlay_path.resolve()),
    }
    (out_dir / "vp_camera_solve.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def measure_single_view_cross_ratio(
    horizon_p1_uv: Tuple[float, float],
    horizon_p2_uv: Tuple[float, float],
    vertical_vp_uv: Optional[Tuple[float, float]],
    ref_base_uv: Tuple[float, float],
    ref_top_uv: Tuple[float, float],
    ref_height_mm: float,
    targets: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Criminisi single-view projective metrology: measure vertical object heights off a shared ground plane."""
    hl = np.cross(
        np.array([float(horizon_p1_uv[0]), float(horizon_p1_uv[1]), 1.0]),
        np.array([float(horizon_p2_uv[0]), float(horizon_p2_uv[1]), 1.0]),
    )
    hl = hl / max(1e-12, math.hypot(hl[0], hl[1]))

    b_r = np.array([float(ref_base_uv[0]), float(ref_base_uv[1]), 1.0], dtype=np.float64)
    t_r = np.array([float(ref_top_uv[0]), float(ref_top_uv[1]), 1.0], dtype=np.float64)
    vz = (
        np.array([float(vertical_vp_uv[0]), float(vertical_vp_uv[1]), 1.0], dtype=np.float64)
        if vertical_vp_uv is not None
        else np.array([0.0, -1.0, 0.0], dtype=np.float64)  # Verticals parallel (infinite Vz)
    )

    measurements: List[Dict[str, Any]] = []
    for item in targets:
        b_x = np.array([float(item["base_uv"][0]), float(item["base_uv"][1]), 1.0], dtype=np.float64)
        t_x = np.array([float(item["top_uv"][0]), float(item["top_uv"][1]), 1.0], dtype=np.float64)

        # Ground line connecting b_r and b_x intersects horizon line hl at vanishing point v_g
        l_ground = np.cross(b_r, b_x)
        if np.linalg.norm(l_ground[:2]) < 1e-8:
            # Collinear / same base point -> simple vertical cross-ratio along single pole
            if abs(vz[2]) < 1e-7:
                ratio = np.linalg.norm(t_x[:2] - b_x[:2]) / max(1e-9, np.linalg.norm(t_r[:2] - b_r[:2]))
            else:
                vz_2d = vz[:2] / vz[2]
                ratio = (
                    (np.linalg.norm(t_x[:2] - b_x[:2]) * np.linalg.norm(vz_2d - t_r[:2]))
                    / max(1e-9, np.linalg.norm(t_r[:2] - b_r[:2]) * np.linalg.norm(vz_2d - t_x[:2]))
                )
            h_mm = float(ref_height_mm) * float(ratio)
        else:
            v_g = np.cross(l_ground, hl)
            # Projective transfer of ref_top onto target vertical line (b_x <-> vz):
            # Line (v_g <-> t_r) intersects line (b_x <-> vz) at transferred reference top t_r_on_x!
            l_transfer = np.cross(v_g, t_r)
            l_target_vert = np.cross(b_x, vz)
            t_ref_proj = np.cross(l_transfer, l_target_vert)
            t_ref_proj = t_ref_proj / t_ref_proj[2]

            bx2 = b_x[:2]
            tx2 = t_x[:2]
            trp2 = t_ref_proj[:2]
            if abs(vz[2]) < 1e-7:
                ratio = np.linalg.norm(tx2 - bx2) / max(1e-9, np.linalg.norm(trp2 - bx2))
            else:
                vz2 = vz[:2] / vz[2]
                # Cross-ratio (b_x, t_ref_proj; t_x, vz) -> H_target / H_ref
                ratio = (
                    (np.linalg.norm(tx2 - bx2) * np.linalg.norm(vz2 - trp2))
                    / max(1e-9, np.linalg.norm(trp2 - bx2) * np.linalg.norm(vz2 - tx2))
                )
            h_mm = float(ref_height_mm) * float(ratio)

        measurements.append(
            {
                "id": item.get("id", f"target_{len(measurements)+1}"),
                "measured_height_mm": round(h_mm, 3),
                "height_ratio_vs_ref": round(h_mm / float(ref_height_mm), 5),
                "base_uv": list(item["base_uv"]),
                "top_uv": list(item["top_uv"]),
            }
        )

    return {
        "reference_height_mm": float(ref_height_mm),
        "measurements": measurements,
    }


def rectify_planar_surface(
    image_path: Path,
    out_dir: Path,
    corners_tl_tr_br_bl_uv: Sequence[Sequence[float]],
    width_mm: float,
    height_mm: float,
    px_per_mm: float = 8.0,
) -> Dict[str, Any]:
    """Unwarp a perspective planar quad into an exact metric orthographic blueprint & albedo texture PNG."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    bgr = _to_uint8_bgr(raw)

    out_w = max(64, int(round(width_mm * px_per_mm)))
    out_h = max(64, int(round(height_mm * px_per_mm)))
    src = np.array(corners_tl_tr_br_bl_uv, dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src, dst)
    rectified = cv2.warpPerspective(bgr, H, (out_w, out_h), flags=cv2.INTER_LANCZOS4)

    out_dir.mkdir(parents=True, exist_ok=True)
    ortho_png = out_dir / "rectified_ortho.png"
    cv2.imwrite(str(ortho_png), rectified)

    # Build annotated millimeter grid overlay for open-source / smaller LLMs
    grid = rectified.copy()
    step_mm = 10.0 if max(width_mm, height_mm) <= 300.0 else (50.0 if max(width_mm, height_mm) <= 1500.0 else 200.0)
    x_mm = 0.0
    while x_mm <= width_mm + 1e-6:
        px = min(out_w - 1, int(round(x_mm * px_per_mm)))
        cv2.line(grid, (px, 0), (px, out_h - 1), (255, 220, 60), 1)
        cv2.putText(grid, f"{x_mm:.0f}mm", (px + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 240, 120), 1, cv2.LINE_AA)
        x_mm += step_mm
    y_mm = 0.0
    while y_mm <= height_mm + 1e-6:
        py = min(out_h - 1, int(round((height_mm - y_mm) * px_per_mm)))
        cv2.line(grid, (0, py), (out_w - 1, py), (255, 220, 60), 1)
        cv2.putText(grid, f"{y_mm:.0f}mm", (4, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 240, 120), 1, cv2.LINE_AA)
        y_mm += step_mm

    ruler_png = out_dir / "rectified_ruler_overlay.png"
    cv2.imwrite(str(ruler_png), grid)

    rep = {
        "source_image": str(image_path.resolve()),
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
        "px_per_mm": float(px_per_mm),
        "output_resolution_px": [out_w, out_h],
        "homography_3x3": [[round(float(v), 8) for v in row] for row in H],
        "rectified_ortho_png": str(ortho_png.resolve()),
        "rectified_ruler_overlay_png": str(ruler_png.resolve()),
    }
    (out_dir / "rectify_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def triangulate_two_views_metric(
    image_a_path: Path,
    image_b_path: Path,
    out_dir: Path,
    lens_mm_35eq: float = 35.0,
    scale_distance_mm: Optional[float] = None,
    scale_points_uv: Optional[Dict[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Two-view SIFT + Essential-Matrix RANSAC pose recovery & metric 3D point-cloud triangulation."""
    img_a = _to_uint8_bgr(cv2.imread(str(image_a_path), cv2.IMREAD_UNCHANGED))
    img_b = _to_uint8_bgr(cv2.imread(str(image_b_path), cv2.IMREAD_UNCHANGED))
    h, w = img_a.shape[:2]
    if img_b.shape[:2] != (h, w):
        img_b = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_AREA)

    f_px = float(max(w, h) * lens_mm_35eq / 36.0)
    K = np.array([[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    detector = cv2.SIFT_create(nfeatures=4000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(4000)
    kp1, des1 = detector.detectAndCompute(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = detector.detectAndCompute(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        raise RuntimeError("Insufficient visual features between the two frames for triangulation.")

    norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        raise RuntimeError(f"Only {len(good)} feature matches survived Lowe's ratio test (need >= 10).")

    pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in good])

    E, mask_e = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
    if E is None or mask_e is None:
        raise RuntimeError("Essential Matrix estimation failed (frames may lack translation parallax).")
    inl = mask_e.ravel() > 0
    pts1_in = pts1[inl]
    pts2_in = pts2[inl]

    _, R, t, mask_pose = cv2.recoverPose(E, pts1_in, pts2_in, K)
    pose_inl = mask_pose.ravel() > 0
    pts1_ok = pts1_in[pose_inl]
    pts2_ok = pts2_in[pose_inl]

    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])
    pts4 = cv2.triangulatePoints(P1, P2, pts1_ok.T, pts2_ok.T)
    pts3 = (pts4[:3] / np.where(np.abs(pts4[3:]) < 1e-12, 1e-12, pts4[3:])).T

    # Keep points with positive depth in camera 1 and reasonable depth range
    valid = (pts3[:, 2] > 0.05) & (pts3[:, 2] < np.percentile(pts3[:, 2], 96) * 2.5)
    pts3 = pts3[valid]
    pts1_ok = pts1_ok[valid]

    scale_factor_mm = 1000.0
    if scale_distance_mm and scale_points_uv:
        # Triangulate the two user-marked anchor correspondences (`a_p1`,`b_p1`) and (`a_p2`,`b_p2`)
        sa = np.float64([scale_points_uv["a_p1"], scale_points_uv["a_p2"]]).T
        sb = np.float64([scale_points_uv["b_p1"], scale_points_uv["b_p2"]]).T
        s4 = cv2.triangulatePoints(P1, P2, sa, sb)
        s3 = (s4[:3] / s4[3:]).T
        unit_dist = float(np.linalg.norm(s3[1] - s3[0]))
        if unit_dist > 1e-7:
            scale_factor_mm = float(scale_distance_mm) / unit_dist

    pts3_mm = pts3 * scale_factor_mm
    colors_rgb = [img_a[min(h - 1, int(p[1])), min(w - 1, int(p[0]))][::-1] for p in pts1_ok]

    out_dir.mkdir(parents=True, exist_ok=True)
    ply_path = out_dir / "sparse_cloud_mm.ply"
    lines_ply = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(pts3_mm)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for (x, y, z), (cr, cg, cb) in zip(pts3_mm, colors_rgb):
        lines_ply.append(f"{x:.3f} {-z:.3f} {-y:.3f} {int(cr)} {int(cg)} {int(cb)}")
    ply_path.write_text("\n".join(lines_ply), encoding="utf-8")

    # Save match visualization
    draw_matches = [good[i] for i in np.where(inl)[0][:80]]
    vis_m = cv2.drawMatches(img_a, kp1, img_b, kp2, draw_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    match_png = out_dir / "epipolar_matches.png"
    cv2.imwrite(str(match_png), vis_m)

    bbox_min = np.min(pts3_mm, axis=0) if len(pts3_mm) else np.zeros(3)
    bbox_max = np.max(pts3_mm, axis=0) if len(pts3_mm) else np.zeros(3)
    rep = {
        "image_a": str(image_a_path.resolve()),
        "image_b": str(image_b_path.resolve()),
        "inlier_3d_points": int(len(pts3_mm)),
        "metric_scale_applied": bool(scale_distance_mm and scale_points_uv),
        "baseline_mm": round(float(np.linalg.norm(t) * scale_factor_mm), 3),
        "cloud_bbox_size_mm": [round(float(v), 2) for v in (bbox_max - bbox_min)],
        "sparse_cloud_ply_mm": str(ply_path.resolve()),
        "epipolar_matches_png": str(match_png.resolve()),
    }
    (out_dir / "multiview_solve.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def probe_reference_lighting(image_path: Path) -> Dict[str, Any]:
    """Estimate dominant key-light direction, highlight-to-midtone contrast, and neutral white-balance cast."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    bgr = _to_uint8_bgr(raw)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    gx = float(np.mean(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=5)))
    gy = float(np.mean(cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=5)))
    light_screen_angle_deg = math.degrees(math.atan2(-gy, gx))

    p10, p50, p95, p99 = [float(v) for v in np.percentile(lum, [10, 50, 95, 99])]
    contrast_ratio = round((p95 + 0.02) / (p50 + 0.02), 3)

    # Estimate warm/cool cast on unsaturated midtones
    sat = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    neutral_mask = (sat < 0.12) & (lum > 0.2) & (lum < 0.85)
    if np.any(neutral_mask):
        mean_rgb = np.mean(rgb[neutral_mask], axis=0)
        rb_ratio = float(mean_rgb[0] / max(1e-4, mean_rgb[2]))
    else:
        rb_ratio = 1.0
    approx_kelvin = int(round(6500.0 / max(0.65, min(1.45, rb_ratio))))

    return {
        "image_path": str(image_path.resolve()),
        "luminance_percentiles": {"p10": round(p10, 3), "p50": round(p50, 3), "p95": round(p95, 3), "p99": round(p99, 3)},
        "highlight_to_midtone_ratio": contrast_ratio,
        "dominant_screen_light_dir_deg": round(light_screen_angle_deg, 2),
        "estimated_color_temp_kelvin": approx_kelvin,
        "studio_lighting_recommendation": (
            "Soft diffused studio dome + off-axis key area light (avoid placing large white softbox directly on specular reflection normal of dark glossy badges/screens)."
            if contrast_ratio < 1.9
            else "Harder directional key light with crisp grazing rim highlights."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-photo VP, cross-ratio, plane-rectification & multi-view SfM metrology.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_vp = sub.add_parser("single-photo-vp", help="Calibrate camera focal length & 3D pose from 2 or 3 vanishing points")
    p_vp.add_argument("--config-json", required=True, help="JSON with image, out_dir, x_lines_uv, y_lines_uv, [z_lines_uv, origin_uv, reference_segment]")

    p_cr = sub.add_parser("cross-ratio-measure", help="Measure heights off a ground plane from a single photo")
    p_cr.add_argument("--config-json", required=True)

    p_rp = sub.add_parser("rectify-plane", help="Unwarp an angled planar quad into a true metric orthographic PNG")
    p_rp.add_argument("--image", required=True)
    p_rp.add_argument("--out-dir", required=True)
    p_rp.add_argument("--corners", nargs=8, type=float, required=True, metavar=("TL_U", "TL_V", "TR_U", "TR_V", "BR_U", "BR_V", "BL_U", "BL_V"))
    p_rp.add_argument("--width-mm", type=float, required=True)
    p_rp.add_argument("--height-mm", type=float, required=True)
    p_rp.add_argument("--px-per-mm", type=float, default=8.0)

    p_mv = sub.add_parser("multiview-triangulate", help="Triangulate 3D metric landmarks from two photos or video frames")
    p_mv.add_argument("--image-a", required=True)
    p_mv.add_argument("--image-b", required=True)
    p_mv.add_argument("--out-dir", required=True)
    p_mv.add_argument("--lens-mm", type=float, default=35.0)
    p_mv.add_argument("--scale-mm", type=float, default=None)
    p_mv.add_argument("--scale-json", default=None)

    p_lp = sub.add_parser("lighting-probe", help="Estimate lighting direction, contrast & Kelvin from reference photo")
    p_lp.add_argument("--image", required=True)

    args = parser.parse_args()
    if args.cmd == "single-photo-vp":
        cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        res = calibrate_single_photo_vanishing_points(
            Path(cfg["image"]),
            Path(cfg["out_dir"]),
            cfg["x_lines_uv"],
            cfg["y_lines_uv"],
            cfg.get("z_lines_uv"),
            tuple(cfg["origin_uv"]) if cfg.get("origin_uv") else None,
            cfg.get("reference_segment"),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "cross-ratio-measure":
        cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        res = measure_single_view_cross_ratio(
            tuple(cfg["horizon_p1_uv"]),
            tuple(cfg["horizon_p2_uv"]),
            tuple(cfg["vertical_vp_uv"]) if cfg.get("vertical_vp_uv") else None,
            tuple(cfg["ref_base_uv"]),
            tuple(cfg["ref_top_uv"]),
            float(cfg["ref_height_mm"]),
            cfg["targets"],
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "rectify-plane":
        c = args.corners
        quad = [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]]
        res = rectify_planar_surface(Path(args.image), Path(args.out_dir), quad, args.width_mm, args.height_mm, args.px_per_mm)
        print(json.dumps(res, indent=2))
    elif args.cmd == "multiview-triangulate":
        s_pts = json.loads(Path(args.scale_json).read_text(encoding="utf-8")) if args.scale_json else None
        res = triangulate_two_views_metric(Path(args.image_a), Path(args.image_b), Path(args.out_dir), args.lens_mm, args.scale_mm, s_pts)
        print(json.dumps(res, indent=2))
    elif args.cmd == "lighting-probe":
        print(json.dumps(probe_reference_lighting(Path(args.image)), indent=2))


if __name__ == "__main__":
    main()
