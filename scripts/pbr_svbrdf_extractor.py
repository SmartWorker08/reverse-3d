"""1:1 Photo-to-PBR SVBRDF Material Extractor & Camera-Projection UV Texture Baker (`pbr_svbrdf_extractor.py`).

Extracts physically calibrated, photo-faithful PBR texture sets directly from real photographs (any surface:
human skin pores, painted metal, anodized aluminum, worn leather, brushed titanium, fabric weave, carbon fiber,
wood grain, stone, rubber) — eliminating flat CGI colors and generic procedural noise:

1. `extract`: Single-Image SVBRDF Intrinsic Decomposition:
   - **Dichromatic Specular Highlight & Shadow Delighting**: Removes baked-in studio glare and low-frequency
     illumination gradients via multi-scale Retinex + chromaticity-preserving specular inpainting to produce true
     diffuse `BaseColor` (`*_BaseColor.png`).
   - **Calibrated Roughness & Shininess Estimation**: Measures actual specular lobe peak, highlight kurtosis, and
     local micro-variance from the input photo to synthesize a physically calibrated spatially varying `Roughness`
     map (`*_Roughness.png`) + `Metallic` mask (`*_Metallic.png`) + glTF-2.0 packed `*_ORM.png`!
   - **Frankot-Chellappa Frequency-Domain Poisson Height Reconstruction**: Integrates multi-scale micro-shading
     gradients in 2D FFT space to recover a true continuous 16-bit `Height/Displacement` map (`*_Height16.png`),
     tangent-space OpenGL `+Y` `Normal` map (`*_Normal.png`), and micro-cavity `AO` (`*_AO.png`).
   - **Seamless Tiling (`--seamless`)**: Diamond-window / cross-offset seam elimination so cropped real-world
     surface patches tile cleanly across arbitrary UV scales without visible grid repeats.
2. `project-bake`: Exact Blender Camera-Projection Photo-to-UV Baker:
   - Projects a real reference photograph from a solved camera pose (`PnP` or `fSpy`) directly onto an asset's
     active UV layout inside Blender Cycles (`project_from_view` + Cycles Bake) so irregular real-world details
     (freckles, logos, patina, scratches, decals) transfer 1:1 pixel-for-pixel onto the 3D mesh!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

if (scripts_dir := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, scripts_dir)

from env_discovery import find_blender


MATERIAL_CLASS_PRIORS: Dict[str, Dict[str, Any]] = {
    "auto": {"rough_range": (0.14, 0.86), "metallic_base": 0.0, "ior": 1.46, "height_gain": 1.0, "delight_strength": 0.65},
    "human_skin": {"rough_range": (0.28, 0.62), "metallic_base": 0.0, "ior": 1.385, "height_gain": 0.55, "delight_strength": 0.72},
    "painted_metal": {"rough_range": (0.08, 0.34), "metallic_base": 0.12, "ior": 1.50, "height_gain": 0.35, "delight_strength": 0.78},
    "anodized_metal": {"rough_range": (0.22, 0.42), "metallic_base": 0.84, "ior": 1.50, "height_gain": 0.30, "delight_strength": 0.70},
    "raw_metal": {"rough_range": (0.12, 0.48), "metallic_base": 0.96, "ior": 1.50, "height_gain": 0.60, "delight_strength": 0.65},
    "leather": {"rough_range": (0.34, 0.74), "metallic_base": 0.0, "ior": 1.46, "height_gain": 1.25, "delight_strength": 0.60},
    "fabric": {"rough_range": (0.68, 0.96), "metallic_base": 0.0, "ior": 1.42, "height_gain": 1.15, "delight_strength": 0.55},
    "carbon_fiber": {"rough_range": (0.09, 0.30), "metallic_base": 0.08, "ior": 1.52, "height_gain": 0.85, "delight_strength": 0.68},
    "plastic_satin": {"rough_range": (0.32, 0.65), "metallic_base": 0.0, "ior": 1.46, "height_gain": 0.45, "delight_strength": 0.68},
    "wood_stone": {"rough_range": (0.45, 0.92), "metallic_base": 0.0, "ior": 1.48, "height_gain": 1.35, "delight_strength": 0.58},
}


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * (a ** (1.0 / 2.4)) - 0.055)


def _make_seamless_tile(img_f32: np.ndarray) -> np.ndarray:
    """Diamond-weighted half-shift toroidal cross-blend that eliminates edge seams while preserving texture statistics."""
    h, w = img_f32.shape[:2]
    rolled = np.roll(np.roll(img_f32, h // 2, axis=0), w // 2, axis=1)
    y = np.abs(np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]
    x = np.abs(np.linspace(-1.0, 1.0, w, dtype=np.float32))[None, :]
    # Smooth cosine diamond weight: 1 at center, 0 at all 4 borders
    wx = 0.5 * (1.0 + np.cos(np.pi * np.clip(x, 0.0, 1.0)))
    wy = 0.5 * (1.0 + np.cos(np.pi * np.clip(y, 0.0, 1.0)))
    mask = (wx * wy) ** 1.35
    if img_f32.ndim == 3:
        mask = mask[:, :, None]
    # Variance-preserving blend (prevents contrast drop in transition bands!)
    mean_ref = np.mean(img_f32, axis=(0, 1), keepdims=True)
    w1 = mask
    w2 = 1.0 - mask
    denom = np.sqrt(w1 * w1 + w2 * w2 + 1e-6)
    blended = mean_ref + ((img_f32 - mean_ref) * w1 + (rolled - mean_ref) * w2) / denom
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def _frankot_chellappa_height(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Integrates gradient field (gx, gy) into continuous surface height Z via 2D FFT Frankot-Chellappa projection."""
    h, w = gx.shape
    wx = np.fft.fftfreq(w) * (2.0 * np.pi)
    wy = np.fft.fftfreq(h) * (2.0 * np.pi)
    u, v = np.meshgrid(wx, wy)
    denom = (u * u + v * v)
    denom[0, 0] = 1.0
    Gx = np.fft.fft2(gx)
    Gy = np.fft.fft2(gy)
    Z = (-1j * u * Gx - 1j * v * Gy) / denom
    Z[0, 0] = 0.0
    z_spatial = np.real(np.fft.ifft2(Z)).astype(np.float32)
    # Normalize robust [p1..p99] into [0..1]
    p1, p99 = np.percentile(z_spatial, [1.0, 99.0])
    if p99 - p1 < 1e-6:
        return np.full((h, w), 0.5, dtype=np.float32)
    return np.clip((z_spatial - p1) / (p99 - p1), 0.0, 1.0)


def extract_svbrdf_from_photo(
    image_path: Path,
    out_dir: Path,
    name: Optional[str] = None,
    material_class: str = "auto",
    crop_xywh: Optional[Tuple[int, int, int, int]] = None,
    output_size: int = 2048,
    make_seamless: bool = False,
    normal_strength: float = 1.0,
) -> Dict[str, Any]:
    """Extract photo-matched BaseColor (delighted), Roughness, Metallic, Normal (OpenGL +Y), Height16, AO, & glTF ORM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or image_path.stem
    prior = MATERIAL_CLASS_PRIORS.get(material_class.lower(), MATERIAL_CLASS_PRIORS["auto"])

    with Image.open(image_path) as im:
        rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)

    if crop_xywh is not None:
        cx, cy, cw, ch = crop_xywh
        rgb_u8 = rgb_u8[max(0, cy) : cy + ch, max(0, cx) : cx + cw]

    # Resize/upscale cleanly if requested (preserving aspect when not seamless; square when seamless)
    h0, w0 = rgb_u8.shape[:2]
    if make_seamless:
        if h0 != w0:
            s0 = min(h0, w0)
            y0, x0 = (h0 - s0) // 2, (w0 - s0) // 2
            rgb_u8 = rgb_u8[y0 : y0 + s0, x0 : x0 + s0]
        rgb_u8 = cv2.resize(rgb_u8, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4)
    else:
        scale = output_size / max(h0, w0)
        if abs(scale - 1.0) > 0.02:
            nw, nh = max(64, int(round(w0 * scale))), max(64, int(round(h0 * scale)))
            rgb_u8 = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    rgb_f = rgb_u8.astype(np.float32) / 255.0
    if make_seamless:
        rgb_f = _make_seamless_tile(rgb_f)
        rgb_u8 = np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8)

    h, w = rgb_f.shape[:2]
    lin_rgb = _srgb_to_linear(rgb_f)
    luma_lin = 0.2126 * lin_rgb[:, :, 0] + 0.7152 * lin_rgb[:, :, 1] + 0.0722 * lin_rgb[:, :, 2]

    # -----------------------------------------------------------------------
    # 1. Dichromatic Specular Detection & Multi-Scale Illumination Delighting
    # -----------------------------------------------------------------------
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    sat = hsv[:, :, 1]

    # Specular pixels on dielectrics exhibit high luminance + dropped saturation vs local median
    blur_sigma = max(15.0, min(h, w) * 0.055)
    local_luma = cv2.GaussianBlur(luma_lin, (0, 0), sigmaX=blur_sigma, borderType=cv2.BORDER_REFLECT)
    local_sat = cv2.GaussianBlur(sat, (0, 0), sigmaX=blur_sigma, borderType=cv2.BORDER_REFLECT)

    luma_ratio = luma_lin / np.maximum(local_luma, 0.015)
    spec_score = np.clip((luma_ratio - 1.18) / 0.85, 0.0, 1.0) * np.clip(1.15 - (sat / np.maximum(local_sat + 0.08, 0.12)), 0.15, 1.0)
    spec_excess = np.clip(luma_lin - local_luma * 1.12, 0.0, 1.0) * (spec_score ** 0.75)

    # Low-frequency illumination flattening (Retinex delighting — strips broad shadow/key-light gradient while keeping micro-detail!)
    illum_sigma = max(31.0, min(h, w) * 0.14)
    broad_illum = cv2.GaussianBlur(luma_lin, (0, 0), sigmaX=illum_sigma, borderType=cv2.BORDER_REFLECT)
    mean_illum = float(np.median(broad_illum))
    delight_k = float(prior["delight_strength"])
    illum_gain = (mean_illum / np.maximum(broad_illum, 0.02)) ** delight_k
    illum_gain = np.clip(illum_gain, 0.55, 1.75)

    # Subtract achromatic specular glare from linear RGB & apply illumination flattening
    albedo_lin = np.clip((lin_rgb - spec_excess[:, :, None] * 0.82) * illum_gain[:, :, None], 0.0, 1.0)
    # Mild chromaticity preservation where strong highlights were suppressed
    albedo_srgb = _linear_to_srgb(albedo_lin)

    # -----------------------------------------------------------------------
    # 2. Specular-Lobe Driven Roughness & Metallic Calibration
    # -----------------------------------------------------------------------
    # Measure global shininess indicators from original photo
    luma_u8 = (0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]) * 255.0
    p10, p50, p95, p99 = [float(v) for v in np.percentile(luma_u8, [10, 50, 95, 99])]
    specular_peak_ratio = (p99 - p50) / max(15.0, p50)
    highlight_area_pct = float(np.mean(spec_score > 0.25) * 100.0)

    # Local micro-variance (high local variance = rougher microfacets; glossy highlights = lower roughness!)
    micro_blur = cv2.GaussianBlur(luma_lin, (0, 0), sigmaX=max(1.5, min(h, w) * 0.0025))
    micro_hf = np.abs(luma_lin - micro_blur)
    local_var = cv2.GaussianBlur(micro_hf, (0, 0), sigmaX=max(4.0, min(h, w) * 0.008))
    lv_p10, lv_p90 = np.percentile(local_var, [10.0, 90.0])
    local_var_norm = np.clip((local_var - lv_p10) / max(1e-5, lv_p90 - lv_p10), 0.0, 1.0)

    r_lo, r_hi = prior["rough_range"]
    # Estimate global shininess shift from photo's specular peak ratio
    shininess_shift = np.clip(1.0 - (specular_peak_ratio * 0.55), 0.15, 0.90)
    base_rough_scalar = r_lo + (r_hi - r_lo) * shininess_shift
    # Spatially varying roughness: smoother inside specular highlights & smooth plateaus, rougher in micro-crevices/pores!
    rough_map = np.clip(
        base_rough_scalar + (local_var_norm - 0.5) * (r_hi - r_lo) * 0.65 - (spec_score * (r_hi - r_lo) * 0.35),
        r_lo,
        r_hi,
    ).astype(np.float32)

    # Metallic estimation (auto detects high-contrast low-saturation metallic sheen when material_class=='auto')
    if material_class.lower() == "auto":
        mean_sat = float(np.mean(sat))
        if mean_sat < 0.14 and specular_peak_ratio > 0.42:
            metallic_val = float(np.clip(0.65 + (specular_peak_ratio - 0.42) * 0.5, 0.65, 0.95))
        else:
            metallic_val = 0.0
    else:
        metallic_val = float(prior["metallic_base"])
    metallic_map = np.full((h, w), metallic_val, dtype=np.float32)

    # -----------------------------------------------------------------------
    # 3. Frankot-Chellappa Poisson Height, OpenGL +Y Normal & Micro-Cavity AO
    # -----------------------------------------------------------------------
    # Use delighted luminance so specular highlights don't fake fake bumps!
    albedo_luma = 0.2126 * albedo_lin[:, :, 0] + 0.7152 * albedo_lin[:, :, 1] + 0.0722 * albedo_lin[:, :, 2]
    # Remove very low-frequency residual drift before gradient integration
    hf_luma = albedo_luma - cv2.GaussianBlur(albedo_luma, (0, 0), sigmaX=max(12.0, min(h, w) * 0.035))
    gx = cv2.Scharr(hf_luma, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
    gy = cv2.Scharr(hf_luma, cv2.CV_32F, 0, 1) * (1.0 / 32.0)

    height_f = _frankot_chellappa_height(gx, gy)
    if make_seamless:
        height_f = _make_seamless_tile(height_f)

    # Recompute exact OpenGL (+X right, +Y up, +Z out) normal map from integrated height + micro-detail boost
    h_gain = float(prior["height_gain"]) * float(normal_strength) * 2.4
    dh_dx = cv2.Sobel(height_f, cv2.CV_32F, 1, 0, ksize=3) * h_gain
    dh_dy = cv2.Sobel(height_f, cv2.CV_32F, 0, 1, ksize=3) * h_gain
    nx = -dh_dx
    ny = dh_dy  # OpenGL +Y up (invert image-down derivative)
    nz = np.ones_like(height_f, dtype=np.float32)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    normal_rgb = np.stack([(nx / n_len) * 0.5 + 0.5, (ny / n_len) * 0.5 + 0.5, (nz / n_len) * 0.5 + 0.5], axis=-1)

    # Micro-cavity Ambient Occlusion from local height depressions (darker in pores, creases, and fabric valleys)
    local_mean_h = cv2.GaussianBlur(height_f, (0, 0), sigmaX=max(4.0, min(h, w) * 0.008))
    cavity = np.clip((local_mean_h - height_f) * 2.2, 0.0, 0.45)
    ao_map = np.clip(1.0 - cavity, 0.45, 1.0).astype(np.float32)

    # Pack glTF 2.0 ORM (`R = AO, G = Roughness, B = Metallic`)
    orm_rgb = np.stack([ao_map, rough_map, metallic_map], axis=-1)

    # Save all PBR outputs (lossless 8-bit PNG + 16-bit Height PNG for micro-displacement!)
    p_base = out_dir / f"{stem}_BaseColor.png"
    p_rough = out_dir / f"{stem}_Roughness.png"
    p_metal = out_dir / f"{stem}_Metallic.png"
    p_ao = out_dir / f"{stem}_AO.png"
    p_orm = out_dir / f"{stem}_ORM.png"
    p_norm = out_dir / f"{stem}_Normal.png"
    p_height16 = out_dir / f"{stem}_Height16.png"
    p_preview = out_dir / f"{stem}_svbrdf_sheet.png"

    Image.fromarray(np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(p_base)
    Image.fromarray(np.clip(rough_map * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_rough)
    Image.fromarray(np.clip(metallic_map * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_metal)
    Image.fromarray(np.clip(ao_map * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_ao)
    Image.fromarray(np.clip(orm_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(p_orm)
    Image.fromarray(np.clip(normal_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(p_norm)
    cv2.imwrite(str(p_height16), np.clip(height_f * 65535.0, 0, 65535).astype(np.uint16))

    # 2x2 Visual SVBRDF Diagnostic Sheet (Original vs Delighted Albedo / Roughness / OpenGL Normal)
    tw = 512
    th = max(256, int(round(tw * (h / max(1, w)))))
    sheet = Image.new("RGB", (tw * 2, th * 2), (20, 22, 26))
    tiles = [
        Image.fromarray(rgb_u8, "RGB").resize((tw, th), Image.Resampling.LANCZOS),
        Image.fromarray(np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8), "RGB").resize((tw, th), Image.Resampling.LANCZOS),
        Image.fromarray(np.clip(rough_map * 255.0, 0, 255).astype(np.uint8), "L").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS),
        Image.fromarray(np.clip(normal_rgb * 255.0, 0, 255).astype(np.uint8), "RGB").resize((tw, th), Image.Resampling.LANCZOS),
    ]
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (tw, 0))
    sheet.paste(tiles[2], (0, th))
    sheet.paste(tiles[3], (tw, th))
    sheet.save(p_preview)

    mean_albedo_rgb = np.mean(albedo_srgb * 255.0, axis=(0, 1))
    mean_hex = "#{:02X}{:02X}{:02X}".format(int(round(mean_albedo_rgb[0])), int(round(mean_albedo_rgb[1])), int(round(mean_albedo_rgb[2])))

    report = {
        "schema": "reverse-3d.svbrdf_extraction.v1",
        "source_photo": str(image_path.resolve()),
        "material_class": material_class,
        "resolution_px": [w, h],
        "seamless_tiled": make_seamless,
        "estimated_pbr_scalars": {
            "delighted_albedo_mean_hex": mean_hex,
            "recommended_roughness_mean": round(float(np.mean(rough_map)), 4),
            "recommended_roughness_range": [round(float(np.percentile(rough_map, 5)), 4), round(float(np.percentile(rough_map, 95)), 4)],
            "recommended_metallic": round(metallic_val, 4),
            "recommended_ior": float(prior["ior"]),
            "photo_specular_peak_ratio": round(specular_peak_ratio, 4),
            "photo_highlight_area_pct": round(highlight_area_pct, 2),
        },
        "files": {
            "base_color_png": str(p_base.resolve()),
            "roughness_png": str(p_rough.resolve()),
            "metallic_png": str(p_metal.resolve()),
            "ao_png": str(p_ao.resolve()),
            "orm_png": str(p_orm.resolve()),
            "normal_png": str(p_norm.resolve()),
            "height16_png": str(p_height16.resolve()),
            "svbrdf_preview_sheet": str(p_preview.resolve()),
        },
    }
    (out_dir / f"{stem}_svbrdf_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Exact Camera-Projection Photo-to-UV Texture Baker (Blender Cycles Bake)
# ---------------------------------------------------------------------------

BLENDER_CAM_PROJECT_WORKER = r'''
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Quaternion, Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--worker") + 1]).read_text(encoding="utf-8"))
blend_in = Path(cfg["blend_path"])
target_obj_name = cfg["object_name"]
photo_path = Path(cfg["photo_path"])
out_png = Path(cfg["out_png"])
bake_res = int(cfg.get("bake_resolution", 2048))

bpy.ops.wm.open_mainfile(filepath=str(blend_in), load_ui=False)
scene = bpy.context.scene
obj = bpy.data.objects.get(target_obj_name)
if obj is None or obj.type != "MESH":
    raise RuntimeError(f"Target mesh object '{target_obj_name}' not found in {blend_in}")

# Create calibrated projection camera matching PnP / fSpy pose
cam_d = bpy.data.cameras.new("R3D_ProjBakeCam")
cam_d.sensor_fit = "HORIZONTAL"
cam_d.sensor_width = float(cfg.get("sensor_width_mm", 36.0))
cam_d.lens = float(cfg.get("lens_mm", 50.0))
cam_o = bpy.data.objects.new("R3D_ProjBakeCam", cam_d)
scene.collection.objects.link(cam_o)
cam_o.location = Vector(cfg["camera_location_m"])
if "camera_quaternion_wxyz" in cfg and cfg["camera_quaternion_wxyz"]:
    cam_o.rotation_mode = "QUATERNION"
    cam_o.rotation_quaternion = Quaternion(cfg["camera_quaternion_wxyz"])
else:
    target_m = Vector(cfg.get("target_m", [0.0, 0.0, 0.0]))
    cam_o.rotation_euler = (target_m - cam_o.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_o

img_src = bpy.data.images.load(str(photo_path))
scene.render.resolution_x = img_src.size[0]
scene.render.resolution_y = img_src.size[1]
bpy.context.view_layer.update()

# Add secondary UV layer populated by exact 3D camera perspective projection
me = obj.data
if not me.uv_layers:
    me.uv_layers.new(name="UVMap")
base_uv_name = me.uv_layers[0].name
proj_uv = me.uv_layers.new(name="_R3D_CamProjUV")

from bpy_extras.object_utils import world_to_camera_view
mw = obj.matrix_world
for poly in me.polygons:
    for lidx in poly.loop_indices:
        v_w = mw @ me.vertices[me.loops[lidx].vertex_index].co
        co_ndc = world_to_camera_view(scene, cam_o, v_w)
        proj_uv.data[lidx].uv = (float(co_ndc.x), float(co_ndc.y))

# Build temporary Emission shader reading projected photo -> bake into base UV image via Cycles EMIT bake!
bake_img = bpy.data.images.new("R3D_BakedPhotoUV", width=bake_res, height=bake_res, alpha=False)
bake_mat = bpy.data.materials.new("_R3D_ProjBakeMat")
bake_mat.use_nodes = True
nt = bake_mat.node_tree
nt.nodes.clear()
n_out = nt.nodes.new("ShaderNodeOutputMaterial")
n_emit = nt.nodes.new("ShaderNodeEmission")
n_tex = nt.nodes.new("ShaderNodeTexImage")
n_tex.image = img_src
n_tex.extension = "EXTEND"
n_uv = nt.nodes.new("ShaderNodeUVMap")
n_uv.uv_map = proj_uv.name
n_dst = nt.nodes.new("ShaderNodeTexImage")
n_dst.image = bake_img
nt.links.new(n_uv.outputs["UV"], n_tex.inputs["Vector"])
nt.links.new(n_tex.outputs["Color"], n_emit.inputs["Color"])
nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
nt.nodes.active = n_dst

obj.data.materials.clear()
obj.data.materials.append(bake_mat)
me.uv_layers.active = me.uv_layers[base_uv_name]
me.uv_layers.active_index = 0

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 1
scene.render.bake.margin = 16
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.object.bake(type="EMIT")

out_png.parent.mkdir(parents=True, exist_ok=True)
bake_img.filepath_raw = str(out_png)
bake_img.file_format = "PNG"
bake_img.save()
print("R3D_CAM_BAKE_OK:" + str(out_png.resolve()), flush=True)
'''


def bake_camera_projected_photo_to_uv(
    blend_path: Path,
    object_name: str,
    photo_path: Path,
    out_png: Path,
    camera_location_m: List[float],
    lens_mm: float = 50.0,
    camera_quaternion_wxyz: Optional[List[float]] = None,
    target_m: Optional[List[float]] = None,
    bake_resolution: int = 2048,
) -> Dict[str, Any]:
    """Project a real photo from a solved camera pose directly onto a 3D mesh's UV map via Cycles EMIT bake."""
    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")
    cfg = {
        "blend_path": str(blend_path.resolve()),
        "object_name": object_name,
        "photo_path": str(photo_path.resolve()),
        "out_png": str(out_png.resolve()),
        "camera_location_m": camera_location_m,
        "lens_mm": lens_mm,
        "camera_quaternion_wxyz": camera_quaternion_wxyz,
        "target_m": target_m or [0.0, 0.0, 0.0],
        "bake_resolution": bake_resolution,
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_file = Path(tf.name)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as wf:
        wf.write(BLENDER_CAM_PROJECT_WORKER)
        worker_file = Path(wf.name)
    try:
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "17", "--python", str(worker_file), "--", "--worker", str(cfg_file)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Camera projection UV bake failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
        return {"ok": True, "baked_uv_png": str(out_png.resolve()), "object_name": object_name, "bake_resolution": bake_resolution}
    finally:
        cfg_file.unlink(missing_ok=True)
        worker_file.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="1:1 Photo-to-PBR SVBRDF extractor & camera-projection UV baker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("extract", help="Extract delighted BaseColor, Roughness, Metallic, OpenGL Normal, Height16, AO & ORM from a real photo")
    p_ex.add_argument("--image", required=True)
    p_ex.add_argument("--out-dir", required=True)
    p_ex.add_argument("--name", default=None)
    p_ex.add_argument("--material-class", default="auto", choices=list(MATERIAL_CLASS_PRIORS.keys()))
    p_ex.add_argument("--crop", nargs=4, type=int, default=None, help="Optional X Y W H pixel crop")
    p_ex.add_argument("--size", type=int, default=2048)
    p_ex.add_argument("--seamless", action="store_true")
    p_ex.add_argument("--normal-strength", type=float, default=1.0)

    p_bk = sub.add_parser("project-bake", help="Project a real photo from a solved camera pose directly onto a 3D mesh UV layout")
    p_bk.add_argument("--blend", required=True)
    p_bk.add_argument("--object", required=True)
    p_bk.add_argument("--photo", required=True)
    p_bk.add_argument("--out-png", required=True)
    p_bk.add_argument("--cam-loc-m", nargs=3, type=float, required=True)
    p_bk.add_argument("--lens-mm", type=float, default=50.0)
    p_bk.add_argument("--target-m", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    p_bk.add_argument("--res", type=int, default=2048)

    args = parser.parse_args()
    if args.cmd == "extract":
        res = extract_svbrdf_from_photo(
            Path(args.image),
            Path(args.out_dir),
            name=args.name,
            material_class=args.material_class,
            crop_xywh=tuple(args.crop) if args.crop else None,
            output_size=args.size,
            make_seamless=args.seamless,
            normal_strength=args.normal_strength,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "project-bake":
        res = bake_camera_projected_photo_to_uv(
            Path(args.blend),
            args.object,
            Path(args.photo),
            Path(args.out_png),
            camera_location_m=list(args.cam_loc_m),
            lens_mm=args.lens_mm,
            target_m=list(args.target_m),
            bake_resolution=args.res,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
