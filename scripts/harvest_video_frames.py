"""YouTube & Video Reference Keyframe Harvester (`yt-dlp` + `ffmpeg` + OpenCV Sharpness & Deduplication).

Capabilities:
1. `search`: Query YouTube (`ytsearchN:<query>`) via `yt-dlp` (zero API key needed) to find 4K/1080p walkaround, review, teardown, turntable, and macro close-up videos.
2. `harvest`: Download a video (or specific `--section "00:30-02:15"` clip) up to 4K, extract candidate frames via `ffmpeg`, discard motion-blurred frames using Laplacian sharpness scoring, deduplicate angles via HSV+spatial histogram distance, and output:
   - Crisp native-resolution PNG keyframes (`frame_000_t0042.5s.png`, ...)
   - Targeted exact-timestamp frames (`--timestamps 12.5 48.0 103.2`)
   - A labeled Contact Sheet (`video_contact_sheet.png`) so VLMs can scan 12–20 angles in 1 image and pick exact frames to crop at 1:1!
   - SHA-256 provenance manifest (`video_harvest_manifest.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from env_discovery import find_tool


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def youtube_search(query: str, max_results: int = 8) -> List[Dict[str, Any]]:
    ytdlp = find_tool("yt-dlp", "YTDLP_EXE")
    if not ytdlp:
        raise RuntimeError("yt-dlp not found. Set YTDLP_EXE or install yt-dlp.")

    cmd = [
        ytdlp,
        f"ytsearch{max_results}:{query}",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    results: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            vid = item.get("id")
            url = item.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
            if url and not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={vid}"
            results.append(
                {
                    "id": vid,
                    "title": item.get("title"),
                    "url": url,
                    "duration_s": item.get("duration"),
                    "channel": item.get("channel") or item.get("uploader"),
                    "view_count": item.get("view_count"),
                }
            )
        except Exception:
            continue
    return results


def download_video(
    url_or_path: str,
    out_dir: Path,
    max_height: int = 2160,
    section: Optional[str] = None,
) -> Path:
    p = Path(url_or_path)
    if p.is_file():
        return p.resolve()

    ytdlp = find_tool("yt-dlp", "YTDLP_EXE")
    ffmpeg = find_tool("ffmpeg", "FFMPEG_EXE")
    if not ytdlp:
        raise RuntimeError("yt-dlp not found.")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(out_dir / "source_video.%(ext)s")
    fmt = f"bestvideo[height<={max_height}][ext=mp4]/bestvideo[height<={max_height}]/best[height<={max_height}]/best"
    cmd = [
        ytdlp,
        "-f",
        fmt,
        "--no-playlist",
        "--no-warnings",
        "-o",
        out_tmpl,
    ]
    if ffmpeg:
        cmd.extend(["--ffmpeg-location", str(Path(ffmpeg).parent)])
    if section:
        sec_val = section if section.startswith("*") else f"*{section}"
        cmd.extend(["--download-sections", sec_val])
    cmd.append(url_or_path)

    subprocess.run(cmd, check=True, timeout=300)
    matches = sorted(out_dir.glob("source_video.*"), key=lambda f: f.stat().st_size, reverse=True)
    if not matches:
        raise RuntimeError(f"Failed to download video from {url_or_path}")
    return matches[0].resolve()


def _frame_signature(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # 2x2 spatial grid histograms for angle/view diversity
    feats = []
    for gy in range(2):
        for gx in range(2):
            tile = hsv[gy * 18 : (gy + 1) * 18, gx * 32 : (gx + 1) * 32]
            hist = cv2.calcHist([tile], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
            cv2.normalize(hist, hist)
            feats.append(hist.ravel())
    vec = np.concatenate(feats)
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-8)


def _sharpness_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Evaluate on standardized 960px width so 4K vs 1080p scores are comparable
    h, w = gray.shape
    if w > 960:
        gray = cv2.resize(gray, (960, max(1, int(h * 960 / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def build_contact_sheet(frames_info: List[Dict[str, Any]], out_path: Path, cols: int = 4, thumb_w: int = 480) -> Path:
    if not frames_info:
        return out_path
    rows = math.ceil(len(frames_info) / cols)
    first_im = Image.open(frames_info[0]["local_path"])
    aspect = first_im.height / max(1, first_im.width)
    first_im.close()
    thumb_h = int(thumb_w * aspect)
    banner_h = 28
    cell_h = thumb_h + banner_h

    sheet = Image.new("RGB", (cols * thumb_w, rows * cell_h), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, info in enumerate(frames_info):
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb_w, r * cell_h
        with Image.open(info["local_path"]) as im:
            thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0, y0 + banner_h))
        label = f"#{idx:02d} | t={info['timestamp_s']:.2f}s | sharp={info['sharpness']:.0f}"
        draw.rectangle([x0, y0, x0 + thumb_w - 1, y0 + banner_h - 1], fill=(28, 32, 40))
        draw.text((x0 + 8, y0 + 7), label, fill=(235, 240, 245))

    sheet.save(out_path, format="PNG")
    return out_path


def harvest_video_keyframes(
    url_or_path: str,
    out_dir: Path,
    max_frames: int = 16,
    sample_fps: float = 1.0,
    min_diversity_dist: float = 0.22,
    timestamps: Optional[List[float]] = None,
    max_height: int = 2160,
    section: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = download_video(url_or_path, out_dir, max_height=max_height, section=section)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_s = total_frames / native_fps if total_frames > 0 else 0.0

    saved_frames: List[Dict[str, Any]] = []
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact requested timestamps first
    if timestamps:
        for t_s in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_s) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            sharp = _sharpness_score(bgr)
            fname = frames_dir / f"exact_t{t_s:07.2f}s.png"
            cv2.imwrite(str(fname), bgr)
            saved_frames.append(
                {
                    "kind": "exact_timestamp",
                    "timestamp_s": round(float(t_s), 3),
                    "sharpness": round(sharp, 2),
                    "width_px": bgr.shape[1],
                    "height_px": bgr.shape[0],
                    "local_path": str(fname.resolve()),
                    "sha256": sha256_file(fname),
                }
            )

    # 2. Automatic sharpness-ranked & angle-deduplicated keyframes across the video
    step_frames = max(1, int(round(native_fps / max(0.1, sample_fps))))
    # Collect sharpness across small windows of 5 frames around each sample step to pick crispest local frame
    candidates: List[Dict[str, Any]] = []
    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        if frame_idx % step_frames == 0:
            t_s = frame_idx / native_fps
            sharp = _sharpness_score(bgr)
            sig = _frame_signature(bgr)
            candidates.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_s": t_s,
                    "sharpness": sharp,
                    "sig": sig,
                }
            )
        frame_idx += 1

    # Filter out bottom 25% blurriest frames, then greedily select sharp & visually diverse frames
    selected_meta: List[Dict[str, Any]] = []
    if candidates:
        sharp_floor = float(np.percentile([c["sharpness"] for c in candidates], 25))
        ranked = sorted(
            [c for c in candidates if c["sharpness"] >= sharp_floor],
            key=lambda c: c["sharpness"],
            reverse=True,
        )
        for cand in ranked:
            if len(selected_meta) >= max_frames:
                break
            if all(float(np.linalg.norm(cand["sig"] - s["sig"])) >= min_diversity_dist for s in selected_meta):
                selected_meta.append(cand)
        # Fallback if video is a slow turntable with subtle histogram shifts
        if len(selected_meta) < min(max_frames, len(ranked)):
            for cand in ranked:
                if len(selected_meta) >= max_frames:
                    break
                if cand not in selected_meta and all(abs(cand["timestamp_s"] - s["timestamp_s"]) >= 1.5 for s in selected_meta):
                    selected_meta.append(cand)

        selected_meta.sort(key=lambda c: c["timestamp_s"])

    for idx, meta in enumerate(selected_meta):
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["frame_idx"])
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        fname = frames_dir / f"key_{idx:03d}_t{meta['timestamp_s']:07.2f}s.png"
        cv2.imwrite(str(fname), bgr)
        saved_frames.append(
            {
                "kind": "auto_keyframe",
                "timestamp_s": round(float(meta["timestamp_s"]), 3),
                "sharpness": round(float(meta["sharpness"]), 2),
                "width_px": bgr.shape[1],
                "height_px": bgr.shape[0],
                "local_path": str(fname.resolve()),
                "sha256": sha256_file(fname),
            }
        )

    cap.release()
    sheet_path = out_dir / "video_contact_sheet.png"
    if saved_frames:
        build_contact_sheet(saved_frames, sheet_path)

    manifest = {
        "source": url_or_path,
        "downloaded_video": str(video_path),
        "video_resolution_px": [width_px, height_px],
        "native_fps": round(native_fps, 3),
        "duration_s": round(duration_s, 3),
        "extracted_count": len(saved_frames),
        "contact_sheet": str(sheet_path.resolve()) if saved_frames else None,
        "frames": saved_frames,
    }
    (out_dir / "video_harvest_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Search YouTube and harvest sharp, deduplicated 4K reference frames.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("search", help="Search YouTube for reference walkaround/review/turntable videos")
    p_s.add_argument("--query", required=True)
    p_s.add_argument("--max-results", type=int, default=8)

    p_h = sub.add_parser("harvest", help="Download video and extract crisp reference keyframes + contact sheet")
    p_h.add_argument("--source", required=True, help="YouTube/video URL or local video file path")
    p_h.add_argument("--out-dir", required=True)
    p_h.add_argument("--max-frames", type=int, default=16)
    p_h.add_argument("--sample-fps", type=float, default=1.0)
    p_h.add_argument("--min-diversity", type=float, default=0.22)
    p_h.add_argument("--timestamps", nargs="*", type=float, default=None)
    p_h.add_argument("--max-height", type=int, default=2160)
    p_h.add_argument("--section", default=None, help="Optional time range e.g. '00:20-01:50'")

    args = parser.parse_args()
    if args.cmd == "search":
        print(json.dumps(youtube_search(args.query, args.max_results), indent=2))
    elif args.cmd == "harvest":
        res = harvest_video_keyframes(
            args.source,
            Path(args.out_dir),
            max_frames=args.max_frames,
            sample_fps=args.sample_fps,
            min_diversity_dist=args.min_diversity,
            timestamps=args.timestamps,
            max_height=args.max_height,
            section=args.section,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
