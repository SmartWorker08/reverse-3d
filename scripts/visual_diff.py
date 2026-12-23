"""Mathematical Silhouette, Internal-Edge & Millimeter Defect-Localizer (`visual_diff.py`).

Why this is a superpower for BOTH Frontier VLMs (Claude/GPT/Gemini) AND Open-Source/Cheaper LLMs (DeepSeek/Qwen):
Instead of relying solely on vague subjective guesses ("looks a bit off"), this tool aligns a rendered model view
against a real reference photo/frame and produces:
1. `silhouette_iou` (0.0 .. 1.0) — exact foreground overlap score.
2. `contour_mean_error_px` / `contour_max_error_px` (and exact **millimeters** when calibrated!).
3. `internal_edge_f1` — checks whether internal Einkerbungen (grooves), panel seams, vents, and graphics sit in the right place!
4. `defect_clusters` — top ranked mismatch regions (`MISSING_MODEL_VOLUME` vs `EXCESS_MODEL_BULGE` vs `MISSING_INTERNAL_GROOVE`)
   with exact pixel boxes AND **world-space millimeter coordinate bounds** (e.g. `H=[+120..+240 mm], V=[+580..+645 mm]`),
   so ANY coding LLM immediately knows which exact millimeter station/part to adjust!
5. `diff_4panel.png` — 4-panel visual diagnostic sheet:
   [1] Reference (+ optional mm ruler grid) | [2] Model Render (+ optional mm ruler grid)
   [3] Red/Cyan/Green Silhouette Overlay + Numbered Defect Boxes #1..#6 | [4] Magenta/Lime Internal Groove & Edge Map!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from calibrate_and_contour import _to_uint8_image, draw_millimeter_ruler_overlay, extract_foreground_mask


def _align_image_and_mask_by_bbox_or_anchors(
    ref_img: np.ndarray,
    ref_mask: np.ndarray,
    ren_img: np.ndarray,
    ren_mask: np.ndarray,
    align_mode: str = "auto_bbox",
    ref_anchors_uv: Optional[List[List[float]]] = None,
    ren_anchors_uv: Optional[List[List[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Warp rendered image & mask into the exact pixel frame of `ref_img`."""
    hr, wr = ref_img.shape[:2]

    if align_mode == "none" and ren_img.shape[:2] == (hr, wr):
        return ren_img[:, :, :3], ren_mask, {"mode": "none", "scale": 1.0, "tx": 0.0, "ty": 0.0}

    if ref_anchors_uv and ren_anchors_uv and len(ref_anchors_uv) >= 2 and len(ren_anchors_uv) >= 2:
        p_ref = np.asarray(ref_anchors_uv[:2], dtype=np.float64)
        p_ren = np.asarray(ren_anchors_uv[:2], dtype=np.float64)
        d_ref = np.linalg.norm(p_ref[1] - p_ref[0])
        d_ren = max(1e-6, np.linalg.norm(p_ren[1] - p_ren[0]))
        scale = float(d_ref / d_ren)
        c_ref = 0.5 * (p_ref[0] + p_ref[1])
        c_ren = 0.5 * (p_ren[0] + p_ren[1])
        tx = float(c_ref[0] - scale * c_ren[0])
        ty = float(c_ref[1] - scale * c_ren[1])
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        align_meta = {"mode": "two_point_anchors", "scale": round(scale, 5), "tx": round(tx, 2), "ty": round(ty, 2)}
    else:
        # Align foreground silhouette bounding boxes with isotropic scale (never distorting aspect ratio!)
        ry, rx = np.where(ref_mask > 0)
        my, mx = np.where(ren_mask > 0)
        if len(rx) == 0 or len(mx) == 0:
            resized_bgr = cv2.resize(ren_img[:, :, :3], (wr, hr))
            resized_m = cv2.resize(ren_mask, (wr, hr), interpolation=cv2.INTER_NEAREST)
            return resized_bgr, resized_m, {"mode": "fallback_resize"}

        ref_w = max(1.0, float(rx.max() - rx.min()))
        ref_h = max(1.0, float(ry.max() - ry.min()))
        ren_w = max(1.0, float(mx.max() - mx.min()))
        ren_h = max(1.0, float(my.max() - my.min()))
        scale = float(min(ref_w / ren_w, ref_h / ren_h))
        ref_cx = 0.5 * float(rx.min() + rx.max())
        ren_cx = 0.5 * float(mx.min() + mx.max())
        tx = ref_cx - scale * ren_cx
        if align_mode == "center_bbox":
            ref_cy = 0.5 * float(ry.min() + ry.max())
            ren_cy = 0.5 * float(my.min() + my.max())
            ty = ref_cy - scale * ren_cy
            mode_lbl = "center_bbox"
        else:
            ref_bot = float(ry.max())
            ren_bot = float(my.max())
            ty = ref_bot - scale * ren_bot
            mode_lbl = "auto_bbox_ground_locked"
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        align_meta = {"mode": mode_lbl, "scale": round(scale, 5), "tx": round(tx, 2), "ty": round(ty, 2)}

    warped_bgr = cv2.warpAffine(
        ren_img[:, :, :3],
        M,
        (wr, hr),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(232, 234, 238),
    )
    warped_mask = cv2.warpAffine(
        ren_mask,
        M,
        (wr, hr),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped_bgr, warped_mask, align_meta


def _extract_clusters(
    binary_err: np.ndarray,
    kind: str,
    min_area_px: int,
    origin_uv: Optional[Tuple[float, float]],
    px_per_mm: Optional[float],
    flip_h: bool,
    h_label: str,
    v_label: str,
    max_items: int = 4,
) -> List[Dict[str, Any]]:
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_err.astype(np.uint8), connectivity=8)
    clusters: List[Dict[str, Any]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        entry: Dict[str, Any] = {
            "kind": kind,
            "area_px": area,
            "bbox_xywh_px": [x, y, w, h],
        }
        if origin_uv is not None and px_per_mm and px_per_mm > 0:
            u0, v0 = origin_uv
            sign_h = -1.0 if flip_h else 1.0
            h0 = ((x - u0) / px_per_mm) * sign_h
            h1 = (((x + w) - u0) / px_per_mm) * sign_h
            v0_mm = (v0 - (y + h)) / px_per_mm
            v1_mm = (v0 - y) / px_per_mm
            entry["world_bounds_mm"] = {
                h_label: [round(min(h0, h1), 1), round(max(h0, h1), 1)],
                v_label: [round(min(v0_mm, v1_mm), 1), round(max(v0_mm, v1_mm), 1)],
            }
            entry["approx_area_mm2"] = round(area / (px_per_mm ** 2), 1)
        clusters.append(entry)

    clusters.sort(key=lambda c: c["area_px"], reverse=True)
    return clusters[:max_items]


def compare_render_to_reference(
    reference_path: Path,
    render_path: Path,
    out_dir: Path,
    align_mode: str = "auto_bbox",
    ref_anchors_uv: Optional[List[List[float]]] = None,
    ren_anchors_uv: Optional[List[List[float]]] = None,
    origin_uv: Optional[Tuple[float, float]] = None,
    px_per_mm: Optional[float] = None,
    flip_h: bool = False,
    h_axis_label: str = "X_mm",
    v_axis_label: str = "Z_mm",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_raw = cv2.imread(str(reference_path), cv2.IMREAD_UNCHANGED)
    ren_raw = cv2.imread(str(render_path), cv2.IMREAD_UNCHANGED)
    if ref_raw is None or ren_raw is None:
        raise RuntimeError(f"Could not read reference ({reference_path}) or render ({render_path}).")
    ref_raw = _to_uint8_image(ref_raw)
    ren_raw = _to_uint8_image(ren_raw)
    if ref_raw.ndim == 2:
        ref_raw = cv2.cvtColor(ref_raw, cv2.COLOR_GRAY2BGR)
    if ren_raw.ndim == 2:
        ren_raw = cv2.cvtColor(ren_raw, cv2.COLOR_GRAY2BGR)

    ref_mask = extract_foreground_mask(ref_raw, bg_mode="auto")
    ren_mask_raw = extract_foreground_mask(ren_raw, bg_mode="auto")

    # Composite RGBA images onto neutral light studio gray for clean visual display
    def _to_display_bgr(im: np.ndarray) -> np.ndarray:
        if im.shape[2] == 4:
            a = (im[:, :, 3:4].astype(np.float32)) / 255.0
            bg = np.full_like(im[:, :, :3], 232, dtype=np.float32)
            return (im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)).astype(np.uint8)
        return im[:, :, :3].copy()

    ref_bgr = _to_display_bgr(ref_raw)
    ren_disp_raw = _to_display_bgr(ren_raw)
    ren_bgr, ren_mask, align_meta = _align_image_and_mask_by_bbox_or_anchors(
        ref_bgr,
        ref_mask,
        ren_disp_raw,
        ren_mask_raw,
        align_mode=align_mode,
        ref_anchors_uv=ref_anchors_uv,
        ren_anchors_uv=ren_anchors_uv,
    )

    ref_fg = ref_mask > 0
    ren_fg = ren_mask > 0
    inter = int(np.sum(ref_fg & ren_fg))
    union = int(np.sum(ref_fg | ren_fg))
    iou = float(inter / max(1, union))

    # Boundary Chamfer / Hausdorff contour distance in pixels (and mm if calibrated)
    ref_boundary = cv2.morphologyEx(ref_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ren_boundary = cv2.morphologyEx(ren_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if np.any(ref_boundary) and np.any(ren_boundary):
        dt_to_ref = distance_transform_edt(~ref_boundary)
        dt_to_ren = distance_transform_edt(~ren_boundary)
        d1 = dt_to_ref[ren_boundary]
        d2 = dt_to_ren[ref_boundary]
        all_d = np.concatenate([d1, d2])
        chamfer_mean_px = float(np.mean(all_d))
        chamfer_p95_px = float(np.percentile(all_d, 95))
        chamfer_max_px = float(np.max(all_d))
    else:
        chamfer_mean_px = chamfer_p95_px = chamfer_max_px = 999.0

    # Internal feature & Einkerbungen (groove/seam) edge comparison inside shared foreground
    shared_inner = cv2.erode(((ref_fg & ren_fg).astype(np.uint8)) * 255, np.ones((7, 7), np.uint8), iterations=1) > 0
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ren_gray = cv2.cvtColor(ren_bgr, cv2.COLOR_BGR2GRAY)
    ref_edges = (cv2.Canny(ref_gray, 55, 145) > 0) & shared_inner
    ren_edges = (cv2.Canny(ren_gray, 55, 145) > 0) & shared_inner

    # Allow 4-pixel tolerance band for internal edge alignment
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ref_edges_dil = cv2.dilate(ref_edges.astype(np.uint8) * 255, dil_kernel) > 0
    ren_edges_dil = cv2.dilate(ren_edges.astype(np.uint8) * 255, dil_kernel) > 0

    edge_recall = float(np.sum(ref_edges & ren_edges_dil) / max(1, int(np.sum(ref_edges))))
    edge_prec = float(np.sum(ren_edges & ref_edges_dil) / max(1, int(np.sum(ren_edges))))
    edge_f1 = (2.0 * edge_recall * edge_prec / max(1e-6, edge_recall + edge_prec)) if (edge_recall + edge_prec) > 0 else 0.0

    # Localize top defect clusters so ANY model (including DeepSeek/open-source) gets actionable coordinates!
    min_cluster_px = max(45, int(union * 0.0018))
    missing_vol_mask = ref_fg & (~ren_fg)
    excess_vol_mask = ren_fg & (~ref_fg)
    missing_groove_mask = cv2.dilate((ref_edges & (~ren_edges_dil)).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0

    defects = (
        _extract_clusters(missing_vol_mask, "MISSING_MODEL_VOLUME", min_cluster_px, origin_uv, px_per_mm, flip_h, h_axis_label, v_axis_label, 3)
        + _extract_clusters(excess_vol_mask, "EXCESS_MODEL_BULGE", min_cluster_px, origin_uv, px_per_mm, flip_h, h_axis_label, v_axis_label, 3)
        + _extract_clusters(missing_groove_mask, "MISSING_INTERNAL_GROOVE_OR_SEAM", max(35, min_cluster_px // 2), origin_uv, px_per_mm, flip_h, h_axis_label, v_axis_label, 2)
    )
    defects.sort(key=lambda d: d["area_px"], reverse=True)
    for i, d in enumerate(defects[:6], start=1):
        d["defect_id"] = f"D{i}"

    # Build Panel 1 & Panel 2 (with optional calibrated millimeter world-coordinate rulers!)
    if origin_uv is not None and px_per_mm and px_per_mm > 0:
        p1 = draw_millimeter_ruler_overlay(ref_bgr, ref_mask, origin_uv, px_per_mm, h_axis_label, v_axis_label, 0, flip_h)
        p2 = draw_millimeter_ruler_overlay(ren_bgr, ren_mask, origin_uv, px_per_mm, h_axis_label, v_axis_label, 0, flip_h)
    else:
        p1 = ref_bgr.copy()
        p2 = ren_bgr.copy()

    # Build Panel 3: 50/50 Blend + Red (Missing Volume) / Cyan (Excess Bulge) + Numbered Defect Boxes!
    p3 = cv2.addWeighted(ref_bgr, 0.45, ren_bgr, 0.55, 0)
    p3[missing_vol_mask] = (35, 40, 235)   # BGR Red = Model is missing geometry here
    p3[excess_vol_mask] = (235, 210, 30)   # BGR Cyan = Model protrudes outside reference here
    for d in defects[:6]:
        x, y, w, h = d["bbox_xywh_px"]
        col = (40, 220, 255) if d["kind"] != "MISSING_INTERNAL_GROOVE_OR_SEAM" else (255, 90, 255)
        cv2.rectangle(p3, (x, y), (x + w, y + h), col, 2)
        cv2.putText(p3, f"#{d['defect_id']} {d['kind'][:14]}", (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # Build Panel 4: Internal Groove / Einkerbung & Silhouette Edge Map
    p4 = np.full_like(ref_bgr, 22)
    p4[ref_boundary] = (140, 140, 140)
    p4[ref_edges & (~ren_edges_dil)] = (230, 50, 230)  # Magenta = Reference groove/edge missing in model
    p4[ren_edges & (~ref_edges_dil)] = (235, 190, 40)  # Cyan = Model edge not in reference
    p4[ref_edges & ren_edges_dil] = (80, 250, 100)     # Bright Green = Matched internal groove/edge!

    # Assemble 2x2 4-Panel Diagnostic Image
    h_img, w_img = ref_bgr.shape[:2]
    scale_panel = min(1.0, 960.0 / max(1, w_img))
    pw, ph = int(round(w_img * scale_panel)), int(round(h_img * scale_panel))
    bh = 34
    sheet = Image.new("RGB", (pw * 2, (ph + bh) * 2), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    panels = [
        ("1. GROUND-TRUTH REFERENCE", p1),
        (f"2. MODEL RENDER (align={align_meta['mode']})", p2),
        (f"3. SILHOUETTE DIFF (IoU={iou:.3f} | Red=Missing, Cyan=Excess)", p3),
        (f"4. EINKERBUNGEN & EDGE MAP (F1={edge_f1:.3f} | Green=Match, Magenta=Missing)", p4),
    ]
    for idx, (title, bgr_tile) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0, y0 = c * pw, r * (ph + bh)
        rgb_tile = cv2.cvtColor(cv2.resize(bgr_tile, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(rgb_tile), (x0, y0 + bh))
        draw.rectangle([x0, y0, x0 + pw - 1, y0 + bh - 1], fill=(32, 36, 44))
        draw.text((x0 + 10, y0 + 9), title, fill=(240, 244, 248))

    diff_png = out_dir / "diff_4panel.png"
    sheet.save(diff_png, format="PNG")

    metrics: Dict[str, Any] = {
        "reference_path": str(reference_path.resolve()),
        "render_path": str(render_path.resolve()),
        "diff_4panel_png": str(diff_png.resolve()),
        "alignment": align_meta,
        "silhouette_iou": round(iou, 4),
        "contour_mean_error_px": round(chamfer_mean_px, 2),
        "contour_p95_error_px": round(chamfer_p95_px, 2),
        "contour_max_error_px": round(chamfer_max_px, 2),
        "internal_edge_recall": round(edge_recall, 4),
        "internal_edge_precision": round(edge_prec, 4),
        "internal_edge_f1": round(edge_f1, 4),
        "top_defect_clusters": defects[:6],
    }
    if px_per_mm and px_per_mm > 0:
        metrics["contour_mean_error_mm"] = round(chamfer_mean_px / px_per_mm, 2)
        metrics["contour_p95_error_mm"] = round(chamfer_p95_px / px_per_mm, 2)
        metrics["contour_max_error_mm"] = round(chamfer_max_px / px_per_mm, 2)

    (out_dir / "visual_diff_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute silhouette IoU, internal groove alignment, and 4-panel visual diff.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--render", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--align", default="auto_bbox", choices=["auto_bbox", "none", "anchors"])
    parser.add_argument("--calibration-lut", default=None, help="Optional profile_lut.json from calibrate_and_contour.py for mm rulers & mm error bounds")
    args = parser.parse_args()

    origin_uv = None
    px_per_mm = None
    flip_h = False
    h_lbl, v_lbl = "X_mm", "Z_mm"
    if args.calibration_lut:
        lut = json.loads(Path(args.calibration_lut).read_text(encoding="utf-8"))
        origin_uv = tuple(lut["origin_uv_px"])
        px_per_mm = float(lut["px_per_mm"])
        flip_h = bool(lut.get("flip_horizontal_axis", False))
        h_lbl = lut.get("axes", {}).get("horizontal", "X_mm")
        v_lbl = lut.get("axes", {}).get("vertical", "Z_mm")

    res = compare_render_to_reference(
        Path(args.reference),
        Path(args.render),
        Path(args.out_dir),
        align_mode=args.align,
        origin_uv=origin_uv,
        px_per_mm=px_per_mm,
        flip_h=flip_h,
        h_axis_label=h_lbl,
        v_axis_label=v_lbl,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
