"""Total-Internet Web Reference, Gallery, EXIF & Paint Swatch Harvester.

Capabilities:
1. Download single or batch reference image/SVG/PDF/GLB URLs with browser-grade headers, SHA-256 hashing, and EXIF focal-length extraction.
2. Scrape all high-resolution images (`<img>`, `srcset`, `og:image`, JSON-LD, inline links to `.png`/`.jpg`/`.webp`/`.svg`) from a manufacturer, press-kit, configurator, or auction webpage.
3. Sample exact sRGB Hex + Linear PBR Base Color swatches from a neutral-lit region `(x, y, w, h)` of a real reference photo (eliminating color guessing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import ExifTags, Image

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def extract_image_metadata(path: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "width_px": 0,
        "height_px": 0,
        "mode": "",
        "has_alpha_cutout": False,
        "exif_focal_mm": None,
        "exif_focal_35mm_eq": None,
        "camera_model": None,
    }
    try:
        with Image.open(path) as im:
            meta["width_px"], meta["height_px"] = im.size
            meta["mode"] = im.mode
            if "A" in im.mode:
                alpha = np.asarray(im.getchannel("A"))
                transparent_ratio = float(np.mean(alpha < 16))
                meta["has_alpha_cutout"] = bool(0.03 < transparent_ratio < 0.98)

            exif_raw = im.getexif()
            if exif_raw:
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
                if "Model" in tag_map:
                    meta["camera_model"] = str(tag_map["Model"]).strip()
                if "FocalLength" in tag_map:
                    try:
                        meta["exif_focal_mm"] = round(float(tag_map["FocalLength"]), 2)
                    except Exception:
                        pass
                if "FocalLengthIn35mmFilm" in tag_map:
                    try:
                        meta["exif_focal_35mm_eq"] = round(float(tag_map["FocalLengthIn35mmFilm"]), 2)
                    except Exception:
                        pass
                # Check Exif IFD 0x8769 if present
                try:
                    ifd = exif_raw.get_ifd(0x8769)
                    for k, v in ifd.items():
                        name = ExifTags.TAGS.get(k, k)
                        if name == "FocalLength" and meta["exif_focal_mm"] is None:
                            meta["exif_focal_mm"] = round(float(v), 2)
                        elif name == "FocalLengthIn35mmFilm" and meta["exif_focal_35mm_eq"] is None:
                            meta["exif_focal_35mm_eq"] = round(float(v), 2)
                except Exception:
                    pass
    except Exception as exc:
        meta["parse_note"] = str(exc)
    return meta


def download_url(
    url: str,
    out_dir: Path,
    prefix: str = "ref",
    min_bytes: int = 4096,
    timeout: int = 30,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
    resp.raise_for_status()

    parsed = urlparse(url)
    raw_name = Path(parsed.path).name or "download.bin"
    raw_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name)
    if "." not in raw_name:
        ctype = resp.headers.get("Content-Type", "")
        ext = ".png" if "png" in ctype else ".webp" if "webp" in ctype else ".svg" if "svg" in ctype else ".pdf" if "pdf" in ctype else ".jpg"
        raw_name += ext

    dest = out_dir / f"{prefix}_{raw_name}"
    idx = 1
    while dest.exists():
        dest = out_dir / f"{prefix}_{idx:02d}_{raw_name}"
        idx += 1

    data = resp.content
    if len(data) < min_bytes:
        return {"ok": False, "url": url, "reason": f"Too small ({len(data)} bytes < {min_bytes})"}

    dest.write_bytes(data)
    digest = sha256_file(dest)
    record: Dict[str, Any] = {
        "ok": True,
        "url": url,
        "local_path": str(dest.resolve()),
        "bytes": len(data),
        "sha256": digest,
        "content_type": resp.headers.get("Content-Type", ""),
    }
    if dest.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        record.update(extract_image_metadata(dest))
    return record


def scrape_page_images(
    page_url: str,
    out_dir: Path,
    min_width: int = 600,
    max_images: int = 40,
    filter_regex: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(page_url, headers=headers, timeout=30)
    resp.raise_for_status()
    html = resp.text
    soup = BeautifulSoup(html, "lxml")

    candidate_urls: List[str] = []

    def _add(u: Optional[str]) -> None:
        if not u:
            return
        u = u.strip()
        if u.startswith("data:"):
            return
        full = urljoin(page_url, u)
        if filter_regex and not re.search(filter_regex, full, re.IGNORECASE):
            return
        if full not in candidate_urls:
            candidate_urls.append(full)

    for meta in soup.find_all("meta"):
        if meta.get("property") in ("og:image", "twitter:image") or meta.get("name") in ("og:image", "twitter:image"):
            _add(meta.get("content"))

    for img in soup.find_all("img"):
        srcset = img.get("srcset") or img.get("data-srcset")
        if srcset:
            parts = [p.strip().split(" ")[0] for p in srcset.split(",") if p.strip()]
            if parts:
                _add(parts[-1])  # Usually highest resolution in srcset
        for attr in ("data-original", "data-zoom-image", "data-highres", "data-src", "src"):
            _add(img.get(attr))

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"\.(png|jpe?g|webp|svg|pdf|glb|gltf|step|stl)(\?|$)", href, re.IGNORECASE):
            _add(href)

    # Also catch raw JSON / inline CDN image URLs (e.g., Contentful, Cloudinary, Ducati Mediahouse, etc.)
    for match in re.findall(r'https?://[^\s"\'<>]+\.(?:png|jpg|jpeg|webp|svg)(?:\?[^\s"\'<>]*)?', html, re.IGNORECASE):
        _add(match)

    downloaded: List[Dict[str, Any]] = []
    seen_hashes = set()
    for idx, u in enumerate(candidate_urls):
        if len(downloaded) >= max_images:
            break
        try:
            rec = download_url(u, out_dir, prefix=f"img{idx:03d}")
            if not rec.get("ok"):
                continue
            p = Path(rec["local_path"])
            if rec.get("width_px", 9999) < min_width and p.suffix.lower() != ".svg":
                p.unlink(missing_ok=True)
                continue
            if rec["sha256"] in seen_hashes:
                p.unlink(missing_ok=True)
                continue
            seen_hashes.add(rec["sha256"])
            downloaded.append(rec)
        except Exception:
            continue

    manifest_path = out_dir / "web_harvest_manifest.json"
    summary = {
        "page_url": page_url,
        "candidates_found": len(candidate_urls),
        "downloaded_count": len(downloaded),
        "items": downloaded,
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def sample_color_swatch(
    image_path: Path,
    crop_xywh: Optional[Tuple[int, int, int, int]] = None,
    exclude_specular_pct: float = 15.0,
    exclude_shadow_pct: float = 15.0,
) -> Dict[str, Any]:
    """Sample median diffuse sRGB + Linear PBR color from a photo region, filtering glare & deep shadow."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if crop_xywh:
            x, y, w, h = crop_xywh
            rgb = rgb.crop((x, y, x + w, y + h))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

    pixels = arr.reshape(-1, 3)
    luma = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
    lo = np.percentile(luma, exclude_shadow_pct)
    hi = np.percentile(luma, 100.0 - exclude_specular_pct)
    mask = (luma >= lo) & (luma <= hi)
    filtered = pixels[mask] if np.any(mask) else pixels
    med_srgb = np.median(filtered, axis=0)
    r8, g8, b8 = [int(round(float(c) * 255.0)) for c in med_srgb]
    hex_code = f"#{r8:02X}{g8:02X}{b8:02X}"
    linear_rgb = [round(srgb_to_linear(float(c)), 6) for c in med_srgb]
    return {
        "image_path": str(image_path.resolve()),
        "crop_xywh": crop_xywh,
        "sampled_pixels": int(len(filtered)),
        "srgb_255": [r8, g8, b8],
        "srgb_hex": hex_code,
        "linear_rgb": linear_rgb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest web reference images, EXIF focal lengths, and color swatches.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download one or more direct asset URLs")
    p_dl.add_argument("--urls", nargs="+", required=True)
    p_dl.add_argument("--out-dir", required=True)
    p_dl.add_argument("--prefix", default="ref")

    p_sc = sub.add_parser("scrape", help="Scrape high-res images/SVGs from a webpage")
    p_sc.add_argument("--page-url", required=True)
    p_sc.add_argument("--out-dir", required=True)
    p_sc.add_argument("--min-width", type=int, default=600)
    p_sc.add_argument("--max-images", type=int, default=35)
    p_sc.add_argument("--filter-regex", default=None)

    p_sw = sub.add_parser("swatch", help="Sample diffuse sRGB Hex and Linear RGB from a reference photo crop")
    p_sw.add_argument("--image", required=True)
    p_sw.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"), default=None)

    args = parser.parse_args()
    if args.cmd == "download":
        out = Path(args.out_dir)
        results = []
        for i, u in enumerate(args.urls):
            try:
                results.append(download_url(u, out, prefix=f"{args.prefix}{i:02d}"))
            except Exception as exc:
                results.append({"ok": False, "url": u, "error": str(exc)})
        (out / "download_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps({"downloaded": sum(1 for r in results if r.get("ok")), "results": results}, indent=2))
    elif args.cmd == "scrape":
        res = scrape_page_images(
            args.page_url,
            Path(args.out_dir),
            min_width=args.min_width,
            max_images=args.max_images,
            filter_regex=args.filter_regex,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "swatch":
        crop = tuple(args.crop) if args.crop else None
        print(json.dumps(sample_color_swatch(Path(args.image), crop), indent=2))


if __name__ == "__main__":
    main()
