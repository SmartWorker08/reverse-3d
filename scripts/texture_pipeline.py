"""Generate decal sheets, displays, tire sidewall normals and procedural BaseColor, Normal and ORM tiles."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_clean_font(size_px: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "calibri.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size_px)
        except Exception:
            continue
    return ImageFont.load_default()


def heightmap_to_tangent_normal_png(height_f32: np.ndarray, strength: float = 2.2, out_path: Optional[Path] = None) -> Image.Image:
    """Convert a [0..1] float32 heightmap into an OpenGL/glTF standard (+Y up) tangent-space normal map."""
    gx = cv2.Sobel(height_f32, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(height_f32, cv2.CV_32F, 0, 1, ksize=3) * strength
    nx = -gx
    ny = gy  # OpenGL / glTF +Y up tangent convention
    nz = np.ones_like(height_f32, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack(
        [
            np.clip((nx * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * inv_len * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format="PNG")
    return im


def generate_decal_or_livery_sheet(
    out_dir: Path,
    name: str,
    width: int = 2048,
    height: int = 1024,
    bg_rgba: Tuple[int, int, int, int] = (0, 0, 0, 0),
    elements: Optional[List[Dict[str, Any]]] = None,
    relief_strength: float = 1.8,
) -> Dict[str, Any]:
    """Render a crisp multi-element 2K/4K RGBA decal/livery/silkscreen atlas + relief normal map.

    Supported `elements` items:
    - `{"type": "rect"|"stripe", "xywh": [x,y,w,h], "color": "#FFFFFF", "radius": 12, "relief": 0.4}`
    - `{"type": "polygon", "points": [[x1,y1],[x2,y2],...], "color": "#D30309", "relief": 0.5}`
    - `{"type": "text", "text": "PANIGALE V4 S", "xy": [1024, 512], "size": 140, "color": "#EFEFEF", "bold": true, "relief": 1.0}`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    albedo = Image.new("RGBA", (width, height), bg_rgba)
    relief_img = Image.new("L", (width, height), 0)
    d_alb = ImageDraw.Draw(albedo)
    d_rel = ImageDraw.Draw(relief_img)

    for el in elements or []:
        etype = el.get("type", "text").lower()
        col_hex = str(el.get("color", "#FFFFFF")).lstrip("#")
        alpha = int(el.get("alpha", 255))
        rgba = (int(col_hex[0:2], 16), int(col_hex[2:4], 16), int(col_hex[4:6], 16), alpha)
        rel_val = int(round(max(0.0, min(1.0, float(el.get("relief", 0.6)))) * 255.0))

        if etype in ("rect", "stripe"):
            x, y, w, h = [int(v) for v in el["xywh"]]
            rad = int(el.get("radius", 0))
            if rad > 0:
                d_alb.rounded_rectangle([x, y, x + w, y + h], radius=rad, fill=rgba)
                d_rel.rounded_rectangle([x, y, x + w, y + h], radius=rad, fill=rel_val)
            else:
                d_alb.rectangle([x, y, x + w, y + h], fill=rgba)
                d_rel.rectangle([x, y, x + w, y + h], fill=rel_val)
        elif etype == "polygon":
            pts = [tuple(int(c) for c in p) for p in el["points"]]
            d_alb.polygon(pts, fill=rgba)
            d_rel.polygon(pts, fill=rel_val)
        elif etype == "text":
            txt = str(el["text"])
            fsize = int(el.get("size", 110))
            font = _load_clean_font(fsize, bold=bool(el.get("bold", True)))
            cx, cy = [int(v) for v in el.get("xy", [width // 2, height // 2])]
            d_alb.text((cx, cy), txt, fill=rgba, font=font, anchor="mm")
            d_rel.text((cx, cy), txt, fill=rel_val, font=font, anchor="mm")

    alb_path = out_dir / f"{name}_BaseColor.png"
    norm_path = out_dir / f"{name}_Normal.png"
    albedo.save(alb_path, format="PNG")

    h_f32 = cv2.GaussianBlur(np.asarray(relief_img, dtype=np.float32) / 255.0, (3, 3), 0.7)
    heightmap_to_tangent_normal_png(h_f32, strength=relief_strength, out_path=norm_path)
    return {
        "name": name,
        "resolution_px": [width, height],
        "base_color_png": str(alb_path.resolve()),
        "normal_png": str(norm_path.resolve()),
    }


def generate_tft_dashboard_texture(
    out_dir: Path,
    name: str = "oem_tft_dash",
    width: int = 2048,
    height: int = 1200,
    brand_title: str = "RACE  •  TRACK  EVO",
    gear: str = "N",
    speed_kmh: str = "0",
    rpm_max: int = 16500,
    accent_hex: str = "#E31218",
) -> Dict[str, Any]:
    """Generate a crisp 2K illuminated TFT/OLED instrument cluster BaseColor + Emissive map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), (10, 12, 16))
    draw = ImageDraw.Draw(im)

    acc_s = accent_hex.lstrip("#")
    accent = (int(acc_s[0:2], 16), int(acc_s[2:4], 16), int(acc_s[4:6], 16))

    # Outer bezel grid & telemetry header bar
    draw.rounded_rectangle([36, 36, width - 36, height - 36], radius=42, outline=(42, 48, 58), width=4)
    draw.rectangle([70, 74, width - 70, 146], fill=(18, 22, 29))
    draw.text((110, 110), brand_title, fill=accent, font=_load_clean_font(46, True), anchor="lm")
    draw.text((width - 110, 110), "DTC 2  •  DWC 1  •  DSC 1  •  EBC 2", fill=(210, 218, 228), font=_load_clean_font(36, False), anchor="rm")

    # Sweeping RPM bargraph ticks (1..16 x1000 rpm)
    total_ticks = 48
    for i in range(total_ticks):
        t = i / (total_ticks - 1)
        x = int(120 + t * (width - 240))
        arc_y = int(310 - 95 * math.sin(math.pi * t * 0.85))
        bar_h = int(58 + 34 * t)
        active = i < 14
        col = accent if (i > 38 and active) else ((238, 242, 248) if active else (36, 41, 50))
        draw.rectangle([x, arc_y, x + 22, arc_y + bar_h], fill=col)

    for k in range(0, (rpm_max // 1000) + 1, 2):
        t = min(1.0, (k * 1000) / max(1, rpm_max))
        x = int(128 + t * (width - 240))
        arc_y = int(285 - 95 * math.sin(math.pi * t * 0.85))
        draw.text((x, arc_y - 16), str(k), fill=(170, 178, 190), font=_load_clean_font(34, True), anchor="mm")

    # Central Speed + Gear Indicator Box
    draw.text((width // 2 - 140, 680), speed_kmh, fill=(246, 248, 252), font=_load_clean_font(290, True), anchor="mm")
    draw.text((width // 2 - 140, 865), "km/h", fill=(150, 158, 172), font=_load_clean_font(44, False), anchor="mm")

    draw.rounded_rectangle([width // 2 + 120, 500, width // 2 + 390, 840], radius=28, fill=(20, 24, 32), outline=accent, width=5)
    draw.text((width // 2 + 255, 545), "GEAR", fill=(160, 168, 180), font=_load_clean_font(34, True), anchor="mm")
    draw.text((width // 2 + 255, 695), gear, fill=(75, 240, 120) if gear == "N" else (248, 250, 252), font=_load_clean_font(200, True), anchor="mm")

    # Bottom lap & temperature telemetry strip
    draw.line([(90, 980), (width - 90, 980)], fill=(42, 48, 58), width=3)
    draw.text((120, 1060), "LAP  00:00.00", fill=(225, 230, 238), font=_load_clean_font(48, True), anchor="lm")
    draw.text((width // 2, 1060), "ÖHLINS SMART EC 3.0  [TRACK]", fill=(235, 188, 66), font=_load_clean_font(40, True), anchor="mm")
    draw.text((width - 120, 1060), "TEMP  84°C", fill=(225, 230, 238), font=_load_clean_font(48, True), anchor="rm")

    base_p = out_dir / f"{name}_BaseColor.png"
    emiss_p = out_dir / f"{name}_Emissive.png"
    im.save(base_p, format="PNG")
    im.save(emiss_p, format="PNG")
    return {"name": name, "base_color_png": str(base_p.resolve()), "emissive_png": str(emiss_p.resolve())}


def generate_tire_sidewall_normal_map(
    out_dir: Path,
    name: str = "tire_sidewall",
    size: int = 2048,
    top_label: str = "PIRELLI   DIABLO SUPERCORSA SP",
    bottom_label: str = "200/60 ZR17 M/C (80W)   TUBELESS",
) -> Dict[str, Any]:
    """Synthesize a radial embossed tire sidewall height & tangent-space normal map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h_im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(h_im)
    cx = cy = size // 2

    # Fine concentric molding ribs on the sidewall band
    for r in (int(size * 0.31), int(size * 0.32), int(size * 0.44), int(size * 0.455)):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=110, width=3)

    font = _load_clean_font(int(size * 0.033), bold=True)
    r_text = size * 0.382
    for base_ang_deg, label in ((-90.0, top_label), (90.0, bottom_label)):
        span_deg = len(label) * 3.1
        start_deg = base_ang_deg - span_deg * 0.5
        for idx, ch in enumerate(label):
            if ch == " ":
                continue
            ang_deg = start_deg + idx * 3.1
            ang_rad = math.radians(ang_deg)
            px = int(cx + r_text * math.cos(ang_rad))
            py = int(cy + r_text * math.sin(ang_rad))

            glyph = Image.new("L", (120, 120), 0)
            gd = ImageDraw.Draw(glyph)
            gd.text((60, 60), ch, fill=245, font=font, anchor="mm")
            rot_deg = -(ang_deg + 90.0) if base_ang_deg < 0 else -(ang_deg - 90.0)
            rotated = glyph.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)
            h_im.paste(rotated, (px - rotated.width // 2, py - rotated.height // 2), rotated)

    h_arr = cv2.GaussianBlur(np.asarray(h_im, dtype=np.float32) / 255.0, (3, 3), 0.6)
    norm_p = out_dir / f"{name}_Normal.png"
    height_p = out_dir / f"{name}_Height.png"
    h_im.save(height_p, format="PNG")
    heightmap_to_tangent_normal_png(h_arr, strength=2.6, out_path=norm_p)
    return {"name": name, "normal_png": str(norm_p.resolve()), "height_png": str(height_p.resolve())}


def generate_portable_pbr_tile_set(
    out_dir: Path,
    surface_type: str = "carbon_twill_2x2",
    size: int = 1024,
    base_hex: str = "#26282D",
) -> Dict[str, Any]:
    """Generate seamless glTF-standard BaseColor + Normal + ORM (Occlusion/Roughness/Metallic) PNG maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(size, dtype=np.float32) * (2.0 * math.pi / size)
    x, y = t[None, :], t[:, None]
    s = base_hex.lstrip("#")
    base_rgb = np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)

    if surface_type == "carbon_twill_2x2":
        # Authentic 2x2 diagonal twill weave: alternating warp/weft anisotropy & height
        ix = (np.arange(size)[:, None] // 16) % 4
        iy = (np.arange(size)[None, :] // 16) % 4
        warp_mask = (((ix + iy) % 4) < 2).astype(np.float32)
        fiber_fine = 0.08 * np.sin(128.0 * x) * warp_mask + 0.08 * np.sin(128.0 * y) * (1.0 - warp_mask)
        hmap = 0.65 * warp_mask + fiber_fine
        shade = 0.82 + 0.32 * warp_mask + fiber_fine
        rough = np.clip(0.26 + 0.14 * (1.0 - warp_mask), 0.05, 0.95)
        metal = np.full((size, size), 0.25, dtype=np.float32)
    elif surface_type == "brushed_anodized":
        rng = np.random.default_rng(42)
        streaks = np.repeat(rng.normal(0.0, 0.12, (size, 1)).astype(np.float32), size, axis=1)
        streaks = cv2.GaussianBlur(streaks, (31, 1), 7.0)
        hmap = 0.5 + streaks
        shade = 1.0 + streaks * 0.45
        rough = np.clip(0.24 - streaks * 0.15, 0.08, 0.6)
        metal = np.full((size, size), 0.85, dtype=np.float32)
    elif surface_type == "knurled_diamond":
        hmap = 0.5 + 0.45 * (np.sin(48.0 * (x + y)) * np.sin(48.0 * (x - y)))
        shade = 0.78 + 0.35 * hmap
        rough = np.clip(0.62 - 0.18 * hmap, 0.2, 0.9)
        metal = np.full((size, size), 0.05, dtype=np.float32)
    else:  # perforated_hex_grille
        hmap = 0.5 + 0.45 * (np.cos(36.0 * x) + np.cos(18.0 * x + 31.176 * y) + np.cos(18.0 * x - 31.176 * y)) / 3.0
        shade = np.where(hmap > 0.38, 1.05, 0.18)
        rough = np.where(hmap > 0.38, 0.32, 0.85)
        metal = np.where(hmap > 0.38, 0.75, 0.0)

    albedo = np.clip(base_rgb[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    # glTF ORM packing: R = Ambient Occlusion, G = Roughness, B = Metallic
    ao = np.clip((0.75 + 0.25 * hmap) * 255.0, 0, 255)
    orm = np.stack([ao, np.clip(rough * 255.0, 0, 255), np.clip(metal * 255.0, 0, 255)], axis=-1).astype(np.uint8)

    alb_p = out_dir / f"{surface_type}_BaseColor.png"
    orm_p = out_dir / f"{surface_type}_ORM.png"
    nrm_p = out_dir / f"{surface_type}_Normal.png"
    Image.fromarray(albedo, "RGB").save(alb_p, format="PNG")
    Image.fromarray(orm, "RGB").save(orm_p, format="PNG")
    heightmap_to_tangent_normal_png(hmap.astype(np.float32), strength=2.0, out_path=nrm_p)
    return {
        "surface_type": surface_type,
        "resolution_px": [size, size],
        "base_color_png": str(alb_p.resolve()),
        "orm_occlusion_roughness_metallic_png": str(orm_p.resolve()),
        "normal_png": str(nrm_p.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-res 2K/4K decals, TFT dashboards, tire sidewall normals, and glTF PBR tile sets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("decal", help="Render 2K/4K RGBA decal/livery/silkscreen atlas + relief normal map from JSON spec")
    p_d.add_argument("--spec-json", required=True)
    p_d.add_argument("--out-dir", required=True)

    p_t = sub.add_parser("tft-dash", help="Render 2K illuminated TFT/OLED instrument cluster BaseColor + Emissive maps")
    p_t.add_argument("--out-dir", required=True)
    p_t.add_argument("--name", default="oem_tft_dash")
    p_t.add_argument("--title", default="RACE  •  TRACK  EVO")
    p_t.add_argument("--accent-hex", default="#E31218")

    p_sw = sub.add_parser("tire-sidewall", help="Render radial embossed tire sidewall height + normal map")
    p_sw.add_argument("--out-dir", required=True)
    p_sw.add_argument("--top-label", default="PIRELLI   DIABLO SUPERCORSA SP")
    p_sw.add_argument("--bottom-label", default="200/60 ZR17 M/C (80W)   TUBELESS")

    p_pb = sub.add_parser("pbr-tile", help="Render seamless glTF BaseColor + ORM + Normal texture triplet")
    p_pb.add_argument("--out-dir", required=True)
    p_pb.add_argument("--type", default="carbon_twill_2x2", choices=["carbon_twill_2x2", "brushed_anodized", "knurled_diamond", "perforated_hex_grille"])
    p_pb.add_argument("--hex", default="#26282D")
    p_pb.add_argument("--size", type=int, default=1024)

    args = parser.parse_args()
    if args.cmd == "decal":
        spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        print(
            json.dumps(
                generate_decal_or_livery_sheet(
                    Path(args.out_dir),
                    name=spec.get("name", "decal_sheet"),
                    width=int(spec.get("width", 2048)),
                    height=int(spec.get("height", 1024)),
                    bg_rgba=tuple(spec.get("bg_rgba", [0, 0, 0, 0])),  # type: ignore
                    elements=spec.get("elements", []),
                ),
                indent=2,
            )
        )
    elif args.cmd == "tft-dash":
        print(json.dumps(generate_tft_dashboard_texture(Path(args.out_dir), args.name, brand_title=args.title, accent_hex=args.accent_hex), indent=2))
    elif args.cmd == "tire-sidewall":
        print(json.dumps(generate_tire_sidewall_normal_map(Path(args.out_dir), top_label=args.top_label, bottom_label=args.bottom_label), indent=2))
    elif args.cmd == "pbr-tile":
        print(json.dumps(generate_portable_pbr_tile_set(Path(args.out_dir), args.type, size=args.size, base_hex=args.hex), indent=2))


if __name__ == "__main__":
    main()
