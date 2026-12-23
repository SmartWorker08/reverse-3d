"""Persistent Local Texture & 3D-Model Library Manager, Free Multi-Source Internet Harvester,
Material Remixer & Self-Evolving PC Learning Engine (`library_and_learning_engine.py`).

Assets and review lessons persist locally across projects:

PART A — Persistent Local Asset Libraries & Free Open-Internet Harvester (`~/.reverse3d_library/`):
1. `search-library`: Searches the user's local persistent Texture Library (`textures/`), 3D Model/Component
   Library (`models/`), and Calibrated Material Preset Library (`materials/`) FIRST before rebuilding or downloading.
2. `search-free` and `download-free`: Searches & downloads strictly FREE (never paid) PBR textures & 3D models from the open internet:
   - **ambientCG v2 API** (`https://ambientcg.com/api/v2/full_json` — free 2K/4K/8K PBR texture ZIPs, auto-unpacked
     and repacked into glTF/Godot `_ORM.png` + OpenGL `_Normal.png` + `_BaseColor.png`!),
   - **Poly Haven API** (free HDRIs, scanned PBR textures, & 3D models),
   - **Direct Open-Web URL Fetch** (downloads any free public `.glb`, `.gltf`, `.obj`, `.stl`, `.step`, `.fbx`, `.png`, `.jpg`,
     `.zip` texture/model URL; verify license and access rights separately)
   and automatically registers every downloaded asset into `~/.reverse3d_library/library_index.json` for permanent reuse!
3. `save_asset_to_library` & `pull_asset_from_library`: Catalogs custom-built verified 3D parts (bolts, ports, wheels, props) or
   extracted PBR textures into `~/.reverse3d_library/` and copies/links them into any active project workspace.
4. `remix-material`: Programmatically custom-edits any downloaded or library PBR texture set to match a target
   reference 1:1 (recolor/tint toward target hex, shift brightness/contrast, scale/offset roughness map, adjust normal
   intensity, overlay subtle wear/micro-grain, and re-pack `_ORM.png`!).

PART B — Self-Evolving Local PC Learning Engine (`~/.reverse3d_memory/` + `<project>/coordination/project_lessons.json`):
1. `record-lesson`: Logs any mistake, Verifier A/B rejection, technical failure, or user correction with exact
   `root_cause`, `preventive_rule`, `domain`, and `tags` into project memory AND (when generalizable) global PC memory.
2. `learn-from-revisions`: Automatically diffs a failed frozen revision (`r01` `06_independent_A/B.json`) against a
   subsequent passing revision (`r03` `PASS`) to harvest verified lessons (`mistake -> proven fix`) with zero manual effort!
3. `recall-lessons`: Mandatory Step-0 preflight recall returning ranked global + project preventive rules, verified
   material calibrations, and matching reusable local library textures/models before modeling begins!
4. `evolve-rules`: Compiles and deduplicates `~/.reverse3d_memory/global_lessons.json` into a clean, compact
   `~/.reverse3d_memory/evolved_rules.md` loaded automatically on every future 3D run so the skill continuously evolves!
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

LIBRARY_ROOT = Path.home() / ".reverse3d_library"
LIBRARY_INDEX = LIBRARY_ROOT / "library_index.json"
MEMORY_ROOT = Path.home() / ".reverse3d_memory"
GLOBAL_LESSONS_JSON = MEMORY_ROOT / "global_lessons.json"
MATERIAL_CAL_JSON = MEMORY_ROOT / "material_calibrations.json"
EVOLVED_RULES_MD = MEMORY_ROOT / "evolved_rules.md"

HTTP_HEADERS = {"User-Agent": "reverse-3d/0.1.0 (https://github.com/SmartWorker08/reverse-3d)"}


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", s.strip()).strip("_").lower() or "asset"


# ===========================================================================
# PART A — PERSISTENT LOCAL LIBRARY & FREE INTERNET HARVESTER
# ===========================================================================

def _load_library_index() -> Dict[str, Any]:
    LIBRARY_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("textures", "models", "materials", "hdris"):
        (LIBRARY_ROOT / sub).mkdir(exist_ok=True)
    if LIBRARY_INDEX.is_file():
        try:
            return json.loads(LIBRARY_INDEX.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"schema": "reverse-3d.local_library.v1", "updated_utc": _now_iso(), "textures": {}, "models": {}, "materials": {}}


def _save_library_index(idx: Dict[str, Any]) -> None:
    idx["updated_utc"] = _now_iso()
    LIBRARY_INDEX.write_text(json.dumps(idx, indent=2), encoding="utf-8")


def search_local_library(query: str = "", kind: str = "all", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Search the persistent local PC library (`~/.reverse3d_library/`) for reusable textures, 3D models & materials."""
    idx = _load_library_index()
    q_tokens = [t.lower() for t in re.split(r"[\s,_\-]+", query) if t.strip()]
    tag_set = {t.lower() for t in (tags or [])}
    buckets = ["textures", "models", "materials"] if kind == "all" else [kind]
    matches: List[Dict[str, Any]] = []

    for b in buckets:
        for item_id, meta in idx.get(b, {}).items():
            hay = " ".join([item_id, meta.get("display_name", ""), meta.get("source", ""), " ".join(meta.get("tags", [])), meta.get("notes", "")]).lower()
            score = 0
            if not q_tokens and not tag_set:
                score = 1
            else:
                for tok in q_tokens:
                    if tok in hay:
                        score += 2
                for tg in tag_set:
                    if tg in [x.lower() for x in meta.get("tags", [])] or tg in hay:
                        score += 3
            if score > 0:
                matches.append({"kind": b, "id": item_id, "score": score, **meta})

    matches.sort(key=lambda x: (-x["score"], x["id"]))
    return {
        "library_root": str(LIBRARY_ROOT.resolve()),
        "total_cached": {b: len(idx.get(b, {})) for b in ("textures", "models", "materials")},
        "matches_count": len(matches),
        "matches": matches[:25],
    }


def save_asset_to_library(
    kind: str,
    asset_id: str,
    files: Dict[str, Path],
    tags: Optional[List[str]] = None,
    source: str = "custom_built",
    display_name: str = "",
    notes: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Store any verified texture set, 3D model/component, or material preset permanently in `~/.reverse3d_library/`."""
    if kind not in ("textures", "models", "materials"):
        raise ValueError("kind must be 'textures', 'models', or 'materials'")
    idx = _load_library_index()
    cid = _slug(asset_id)
    dest_dir = LIBRARY_ROOT / kind / cid
    dest_dir.mkdir(parents=True, exist_ok=True)

    stored_files: Dict[str, str] = {}
    for role_key, src_path in files.items():
        sp = Path(src_path)
        if not sp.is_file():
            continue
        dst = dest_dir / sp.name
        if sp.resolve() != dst.resolve():
            shutil.copy2(sp, dst)
        stored_files[role_key] = str(dst.resolve())

    entry = {
        "display_name": display_name or asset_id,
        "source": source,
        "tags": sorted({t.lower() for t in (tags or []) if t.strip()}),
        "notes": notes,
        "saved_utc": _now_iso(),
        "dir": str(dest_dir.resolve()),
        "files": stored_files,
        "metadata": metadata or {},
    }
    idx[kind][cid] = entry
    _save_library_index(idx)
    return {"ok": True, "kind": kind, "id": cid, **entry}


def pull_asset_from_library(kind: str, asset_id: str, target_dir: Path) -> Dict[str, Any]:
    """Copy a cached texture set or 3D model from `~/.reverse3d_library/` into the current project workspace."""
    idx = _load_library_index()
    cid = _slug(asset_id)
    entry = idx.get(kind, {}).get(cid)
    if not entry:
        raise KeyError(f"Asset '{cid}' not found in local library bucket '{kind}'.")
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    for k, fpath in entry.get("files", {}).items():
        sp = Path(fpath)
        if sp.is_file():
            dst = target_dir / sp.name
            shutil.copy2(sp, dst)
            copied[k] = str(dst.resolve())
    return {"ok": True, "kind": kind, "id": cid, "copied_files": copied, "metadata": entry.get("metadata", {})}


def _pack_orm_from_maps(
    out_dir: Path,
    stem: str,
    ao_path: Optional[Path] = None,
    rough_path: Optional[Path] = None,
    metal_path: Optional[Path] = None,
) -> Optional[Path]:
    """Pack AO + Roughness + Metallic single-channel maps into a glTF-2.0 / Godot-4 compliant `_ORM.png`."""
    ref_im = None
    for p in (rough_path, ao_path, metal_path):
        if p and p.is_file():
            ref_im = Image.open(p).convert("L")
            break
    if ref_im is None:
        return None
    w, h = ref_im.size
    ao_arr = np.asarray(Image.open(ao_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8) if (ao_path and ao_path.is_file()) else np.full((h, w), 255, dtype=np.uint8)
    r_arr = np.asarray(Image.open(rough_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8) if (rough_path and rough_path.is_file()) else np.full((h, w), 140, dtype=np.uint8)
    m_arr = np.asarray(Image.open(metal_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8) if (metal_path and metal_path.is_file()) else np.zeros((h, w), dtype=np.uint8)
    orm = np.stack([ao_arr, r_arr, m_arr], axis=-1)
    out_orm = out_dir / f"{stem}_ORM.png"
    Image.fromarray(orm, mode="RGB").save(out_orm)
    return out_orm


def search_free_internet_assets(query: str, source: str = "all", kind: str = "textures", limit: int = 10) -> Dict[str, Any]:
    """Search strictly FREE PBR texture & 3D model hubs (ambientCG v2 API + Poly Haven API) with zero API keys."""
    results: List[Dict[str, Any]] = []
    errors: List[str] = []

    if source in ("all", "ambientcg") and kind in ("textures", "all"):
        try:
            r = requests.get(
                "https://ambientcg.com/api/v2/full_json",
                params={"q": query, "type": "Material", "include": "downloadData,tagData", "limit": limit},
                headers=HTTP_HEADERS,
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            for item in data.get("foundAssets", [])[:limit]:
                aid = item.get("assetId", "")
                dl_url = ""
                dl_folders = item.get("downloadFolders", {}).get("default", {}).get("downloadFiletypeCategories", {}).get("zip", {}).get("downloads", [])
                # Prefer 2K-PNG or 2K-JPG (fast, high-res)
                for pref in ("2K-PNG", "2K-JPG", "1K-PNG", "1K-JPG", "4K-JPG"):
                    for d in dl_folders:
                        if d.get("attribute") == pref:
                            dl_url = d.get("fullDownloadPath") or d.get("downloadLink", "")
                            break
                    if dl_url:
                        break
                if not dl_url and dl_folders:
                    dl_url = dl_folders[0].get("fullDownloadPath") or dl_folders[0].get("downloadLink", "")
                results.append(
                    {
                        "source": "ambientcg",
                        "kind": "textures",
                        "asset_id": aid,
                        "display_name": item.get("displayName", aid),
                        "tags": item.get("tags", [])[:8],
                        "download_url": dl_url,
                        "free": True,
                    }
                )
        except Exception as exc:
            errors.append(f"ambientcg: {exc}")

    if source in ("all", "polyhaven"):
        try:
            from pro_ecosystem_bridge import polyhaven_search

            ph_types = ["textures", "models"] if kind == "all" else [kind]
            for pt in ph_types:
                ph = polyhaven_search(pt, query, max_results=limit)
                for m in ph.get("matches", [])[:limit]:
                    results.append(
                        {
                            "source": "polyhaven",
                            "kind": pt,
                            "asset_id": m["id"],
                            "display_name": m.get("name", m["id"]),
                            "tags": m.get("tags", [])[:8],
                            "free": True,
                        }
                    )
        except Exception as exc:
            errors.append(f"polyhaven: {exc}")

    return {"query": query, "count": len(results), "results": results, "errors": errors}


def download_free_asset_to_library(
    source: str,
    asset_id: str,
    kind: str = "textures",
    direct_url: str = "",
    resolution: str = "2k",
    tags: Optional[List[str]] = None,
    copy_to_project_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Download a free texture pack or 3D model from ambientCG, Poly Haven, or any direct free URL,
    auto-pack glTF ORM maps, store permanently in `~/.reverse3d_library/`, and optionally stage into a project!
    """
    src = source.lower()
    cid = _slug(f"{src}_{asset_id}")
    lib_bucket = "models" if kind == "models" else "textures"
    dest_dir = LIBRARY_ROOT / lib_bucket / cid
    dest_dir.mkdir(parents=True, exist_ok=True)

    stored_files: Dict[str, Path] = {}
    extra_tags = list(tags or []) + [src, asset_id.lower()]

    if src == "polyhaven":
        from pro_ecosystem_bridge import polyhaven_download

        res = polyhaven_download(asset_id, dest_dir, resolution=resolution)
        for k, v in res.items():
            if isinstance(v, str) and Path(v).is_file():
                stored_files[k] = Path(v)
    elif src == "ambientcg":
        dl_url = direct_url
        if not dl_url:
            srch = search_free_internet_assets(asset_id, source="ambientcg", kind="textures", limit=5)
            for item in srch["results"]:
                if item["asset_id"].lower() == asset_id.lower() or not dl_url:
                    dl_url = item.get("download_url", "")
                    extra_tags.extend(item.get("tags", []))
        if not dl_url:
            raise RuntimeError(f"Could not resolve free ambientCG download URL for '{asset_id}'.")
        r = requests.get(dl_url, headers=HTTP_HEADERS, timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            for member in zf.namelist():
                bn = Path(member).name
                if not bn or bn.endswith("/") or bn.lower().endswith((".usdc", ".mtlx")):
                    continue
                low = bn.lower()
                if "normaldx" in low:
                    continue  # Skip DirectX normal; keep OpenGL NormalGL!
                out_f = dest_dir / bn
                with zf.open(member) as src_f, out_f.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                if "color" in low or "albedo" in low:
                    stored_files["base_color_png"] = out_f
                elif "normalgl" in low or "normal" in low:
                    stored_files["normal_png"] = out_f
                elif "roughness" in low:
                    stored_files["roughness_png"] = out_f
                elif "metalness" in low or "metallic" in low:
                    stored_files["metallic_png"] = out_f
                elif "ambientocclusion" in low or "_ao" in low:
                    stored_files["ao_png"] = out_f
                elif "displacement" in low or "height" in low:
                    stored_files["height_png"] = out_f
        orm_p = _pack_orm_from_maps(
            dest_dir,
            cid,
            ao_path=stored_files.get("ao_png"),
            rough_path=stored_files.get("roughness_png"),
            metal_path=stored_files.get("metallic_png"),
        )
        if orm_p:
            stored_files["orm_png"] = orm_p
    elif src == "direct_url":
        if not direct_url:
            raise ValueError("direct_url is required when source='direct_url'.")
        r = requests.get(direct_url, headers=HTTP_HEADERS, timeout=60)
        r.raise_for_status()
        fname = Path(direct_url.split("?")[0]).name or f"{cid}.bin"
        out_f = dest_dir / fname
        out_f.write_bytes(r.content)
        if out_f.suffix.lower() == ".zip":
            with zipfile.ZipFile(out_f) as zf:
                zf.extractall(dest_dir)
            out_f.unlink(missing_ok=True)
            for p in dest_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".glb", ".gltf", ".obj", ".stl", ".step", ".fbx", ".png", ".jpg", ".jpeg", ".webp", ".hdr", ".exr"):
                    stored_files[p.stem] = p
        else:
            stored_files["primary_file"] = out_f
    else:
        raise ValueError("source must be 'ambientcg', 'polyhaven', or 'direct_url'")

    entry = save_asset_to_library(
        lib_bucket,
        cid,
        stored_files,
        tags=extra_tags,
        source=src,
        display_name=asset_id,
        notes=f"Downloaded free from {src} ({direct_url or asset_id})",
    )
    if copy_to_project_dir is not None:
        pulled = pull_asset_from_library(lib_bucket, cid, copy_to_project_dir)
        entry["staged_in_project"] = pulled["copied_files"]
    return entry


def remix_pbr_texture_set(
    base_color_path: Path,
    out_dir: Path,
    name: str,
    roughness_path: Optional[Path] = None,
    normal_path: Optional[Path] = None,
    ao_path: Optional[Path] = None,
    metallic_path: Optional[Path] = None,
    target_hex: Optional[str] = None,
    tint_strength: float = 0.65,
    brightness_mult: float = 1.0,
    contrast_mult: float = 1.0,
    roughness_scale: float = 1.0,
    roughness_offset: float = 0.0,
    metallic_override: Optional[float] = None,
    normal_strength_mult: float = 1.0,
    save_to_library_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Programmatically customize/edit ANY downloaded or library PBR material so it matches the target object 1:1!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _slug(name)

    # 1. Albedo / BaseColor tinting, brightness & contrast matching
    with Image.open(base_color_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]

    if target_hex:
        hx = target_hex.lstrip("#")
        t_rgb = np.array([int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)], dtype=np.float32) / 255.0
        src_mean = np.maximum(np.mean(rgb, axis=(0, 1)), 0.02)
        recolored = np.clip(rgb * (t_rgb / src_mean)[None, None, :], 0.0, 1.0)
        rgb = rgb * (1.0 - tint_strength) + recolored * tint_strength

    mean_c = np.mean(rgb, axis=(0, 1), keepdims=True)
    rgb = np.clip((rgb - mean_c) * contrast_mult + mean_c * brightness_mult, 0.0, 1.0)
    p_base = out_dir / f"{stem}_BaseColor.png"
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(p_base)

    # 2. Roughness curve adjustment (scale + offset, clamped strictly physical [0.02..0.98])
    if roughness_path and roughness_path.is_file():
        r_arr = np.asarray(Image.open(roughness_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    else:
        r_arr = np.full((h, w), 0.45, dtype=np.float32)
    r_arr = np.clip(r_arr * roughness_scale + roughness_offset, 0.02, 0.98)
    p_rough = out_dir / f"{stem}_Roughness.png"
    Image.fromarray(np.clip(r_arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_rough)

    # 3. Metallic map
    if metallic_override is not None:
        m_arr = np.full((h, w), float(np.clip(metallic_override, 0.0, 1.0)), dtype=np.float32)
    elif metallic_path and metallic_path.is_file():
        m_arr = np.asarray(Image.open(metallic_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    else:
        m_arr = np.zeros((h, w), dtype=np.float32)
    p_metal = out_dir / f"{stem}_Metallic.png"
    Image.fromarray(np.clip(m_arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_metal)

    # 4. AO map & re-packed glTF ORM
    if ao_path and ao_path.is_file():
        ao_arr = np.asarray(Image.open(ao_path).convert("L").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    else:
        ao_arr = np.ones((h, w), dtype=np.float32)
    p_ao = out_dir / f"{stem}_AO.png"
    Image.fromarray(np.clip(ao_arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(p_ao)
    p_orm = out_dir / f"{stem}_ORM.png"
    orm_u8 = np.clip(np.stack([ao_arr, r_arr, m_arr], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(orm_u8, mode="RGB").save(p_orm)

    # 5. Normal strength scaling (re-normalizes XY/Z vectors cleanly in tangent space!)
    files_out: Dict[str, Path] = {"base_color_png": p_base, "roughness_png": p_rough, "metallic_png": p_metal, "ao_png": p_ao, "orm_png": p_orm}
    if normal_path and normal_path.is_file():
        n_rgb = (np.asarray(Image.open(normal_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0) * 2.0 - 1.0
        n_rgb[:, :, 0] *= normal_strength_mult
        n_rgb[:, :, 1] *= normal_strength_mult
        n_len = np.sqrt(np.sum(n_rgb * n_rgb, axis=-1, keepdims=True) + 1e-8)
        n_out = np.clip((n_rgb / n_len) * 0.5 + 0.5, 0.0, 1.0)
        p_norm = out_dir / f"{stem}_Normal.png"
        Image.fromarray(np.clip(n_out * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(p_norm)
        files_out["normal_png"] = p_norm

    mean_rgb = np.mean(rgb * 255.0, axis=(0, 1))
    res_hex = "#{:02X}{:02X}{:02X}".format(int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2])))

    out = {
        "ok": True,
        "remixed_name": stem,
        "result_mean_hex": res_hex,
        "result_roughness_mean": round(float(np.mean(r_arr)), 4),
        "result_metallic_mean": round(float(np.mean(m_arr)), 4),
        "files": {k: str(v.resolve()) for k, v in files_out.items()},
    }
    if save_to_library_tags is not None:
        lib_entry = save_asset_to_library(
            "textures",
            stem,
            files_out,
            tags=save_to_library_tags + ["remixed"],
            source="remixed_custom",
            display_name=name,
            notes=f"Remixed from {base_color_path.name} (hex={res_hex}, rough={out['result_roughness_mean']})",
            metadata={"mean_hex": res_hex, "roughness_mean": out["result_roughness_mean"], "metallic_mean": out["result_metallic_mean"]},
        )
        out["saved_to_library_id"] = lib_entry["id"]
    return out


# ===========================================================================
# PART B — SELF-EVOLVING LOCAL PC LEARNING ENGINE (`~/.reverse3d_memory/`)
# ===========================================================================

def _load_json_safe(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def _compile_evolved_rules_markdown() -> Path:
    """Compile `~/.reverse3d_memory/global_lessons.json` into a concise, high-signal rulebook read at Step 0."""
    MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
    db = _load_json_safe(GLOBAL_LESSONS_JSON, {"lessons": []})
    lessons: List[Dict[str, Any]] = db.get("lessons", [])
    # Prioritize verified-resolved + high-recurrence lessons so evolved_rules.md stays crisp & token-efficient
    lessons_sorted = sorted(
        lessons,
        key=lambda x: (1 if x.get("verified_fix") else 0, int(x.get("times_seen", 1)), x.get("updated_utc", "")),
        reverse=True,
    )

    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for les in lessons_sorted[:60]:
        by_domain.setdefault(les.get("domain", "general"), []).append(les)

    lines = [
        "# Reverse-3D Self-Evolved Local PC Lessons (`~/.reverse3d_memory/evolved_rules.md`)",
        f"> Auto-evolved from real project verdicts, technical audits & user corrections (`updated: {_now_iso()}`).",
        "> **Mandatory:** Apply every matching rule below BEFORE modeling, texturing, rendering, or exporting!",
        "",
    ]
    for dom, items in sorted(by_domain.items()):
        lines.append(f"## Domain: `{dom}`")
        for it in items:
            badge = "[VERIFIED FIX]" if it.get("verified_fix") else "[LEARNED]"
            seen = int(it.get("times_seen", 1))
            lines.append(f"- {badge} *(seen {seen}x)* **{it.get('title', it.get('lesson_id'))}**:")
            lines.append(f"  - *Mistake / Symptom:* {it.get('mistake', '')}")
            lines.append(f"  - *Preventive Rule:* {it.get('preventive_rule', '')}")
        lines.append("")

    EVOLVED_RULES_MD.write_text("\n".join(lines), encoding="utf-8")
    return EVOLVED_RULES_MD


def record_lesson(
    title: str,
    mistake: str,
    preventive_rule: str,
    domain: str = "general",
    scope: str = "both",
    project_dir: Optional[Path] = None,
    tags: Optional[List[str]] = None,
    verified_fix: bool = False,
    source: str = "agent_or_user",
) -> Dict[str, Any]:
    """Record a learned mistake -> preventive rule into project memory and/or global PC skill memory."""
    MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
    lid = _slug(f"{domain}_{title}")[:64]
    norm_tags = sorted({t.lower() for t in (tags or []) if t.strip()} | {domain.lower()})

    def _upsert(db_path: Path) -> Dict[str, Any]:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db = _load_json_safe(db_path, {"schema": "reverse-3d.lessons.v1", "lessons": []})
        existing = None
        for it in db["lessons"]:
            if it.get("lesson_id") == lid or it.get("title", "").strip().lower() == title.strip().lower():
                existing = it
                break
        if existing:
            existing["times_seen"] = int(existing.get("times_seen", 1)) + 1
            existing["mistake"] = mistake or existing["mistake"]
            existing["preventive_rule"] = preventive_rule or existing["preventive_rule"]
            existing["verified_fix"] = bool(existing.get("verified_fix") or verified_fix)
            existing["tags"] = sorted(set(existing.get("tags", [])) | set(norm_tags))
            existing["updated_utc"] = _now_iso()
            rec = existing
        else:
            rec = {
                "lesson_id": lid,
                "title": title,
                "domain": domain,
                "mistake": mistake,
                "preventive_rule": preventive_rule,
                "tags": norm_tags,
                "verified_fix": verified_fix,
                "times_seen": 1,
                "source": source,
                "created_utc": _now_iso(),
                "updated_utc": _now_iso(),
            }
            db["lessons"].append(rec)
        db["updated_utc"] = _now_iso()
        db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")
        return rec

    saved_rec: Dict[str, Any] = {}
    if scope in ("project", "both") and project_dir is not None:
        saved_rec = _upsert(project_dir / "coordination" / "project_lessons.json")
    if scope in ("global", "both"):
        saved_rec = _upsert(GLOBAL_LESSONS_JSON)
        _compile_evolved_rules_markdown()

    return {"ok": True, "scope": scope, "lesson": saved_rec, "evolved_rules_md": str(EVOLVED_RULES_MD.resolve())}


def record_verified_material_calibration(
    material_key: str,
    domain: str,
    pbr_params: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Persist verified PBR material parameters (hex, metallic, roughness, IOR, SSS) that passed Verifier B!"""
    MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
    db = _load_json_safe(MATERIAL_CAL_JSON, {"schema": "reverse-3d.material_calibrations.v1", "calibrations": {}})
    mk = _slug(material_key)
    db["calibrations"][mk] = {
        "material_key": mk,
        "domain": domain,
        "pbr_params": pbr_params,
        "notes": notes,
        "verified_utc": _now_iso(),
    }
    MATERIAL_CAL_JSON.write_text(json.dumps(db, indent=2), encoding="utf-8")
    return {"ok": True, "calibration": db["calibrations"][mk]}


def learn_from_verdicts(
    failed_revision_dir: Path,
    passed_revision_dir: Optional[Path] = None,
    project_dir: Optional[Path] = None,
    promote_global: bool = True,
) -> Dict[str, Any]:
    """Automatically extract every Verifier A/B OPEN defect from a failed revision and record it as a permanent lesson!"""
    harvested: List[Dict[str, Any]] = []
    verified_resolved = False
    if passed_revision_dir and (passed_revision_dir / "verdicts" / "06_reconcile.json").is_file():
        rec = json.loads((passed_revision_dir / "verdicts" / "06_reconcile.json").read_text(encoding="utf-8"))
        verified_resolved = rec.get("overall_result") == "PASS"

    for slot in ("A", "B"):
        vp = failed_revision_dir / "verdicts" / f"06_independent_{slot}.json"
        if not vp.is_file():
            continue
        vdata = json.loads(vp.read_text(encoding="utf-8"))
        for obs in vdata.get("open_issues", []):
            oid = obs.get("id") or obs.get("issue_id") or f"V{slot}_issue"
            part = obs.get("part_or_pair") or obs.get("domain") or "geometry_surface"
            mistake_txt = obs.get("detail") or obs.get("issue") or obs.get("description") or json.dumps(obs)[:220]
            fix_txt = obs.get("requested_fix") or obs.get("fix") or f"Verify and fix {part} before freezing next revision."
            dom = "geometry_framing" if slot == "A" else "materials_lighting_surface"
            res = record_lesson(
                title=f"{part} ({oid})",
                mistake=mistake_txt[:340],
                preventive_rule=fix_txt[:340],
                domain=dom,
                scope="both" if promote_global else "project",
                project_dir=project_dir,
                tags=[f"verifier_{slot.lower()}", _slug(part), failed_revision_dir.name[:16]],
                verified_fix=verified_resolved,
                source=f"auto_harvest:{vp.name}",
            )
            harvested.append(res["lesson"])

    return {
        "ok": True,
        "failed_revision": failed_revision_dir.name,
        "verified_resolved_by_pass_revision": verified_resolved,
        "lessons_harvested": len(harvested),
        "evolved_rules_md": str(EVOLVED_RULES_MD.resolve()),
    }


def recall_lessons_and_assets(
    query: str = "",
    domain: str = "",
    project_dir: Optional[Path] = None,
    tags: Optional[List[str]] = None,
    max_lessons: int = 12,
) -> Dict[str, Any]:
    """Step-0 Preflight Recall: surfaces relevant past mistakes, calibrated PBR presets & matching local library assets!"""
    q_tokens = [t.lower() for t in re.split(r"[\s,_\-]+", f"{query} {domain}") if t.strip()]
    tag_set = {t.lower() for t in (tags or [])}

    all_lessons: List[Dict[str, Any]] = []
    if project_dir and (project_dir / "coordination" / "project_lessons.json").is_file():
        pdb = _load_json_safe(project_dir / "coordination" / "project_lessons.json", {"lessons": []})
        for lesson in pdb.get("lessons", []):
            all_lessons.append({"scope": "project", **lesson})
    gdb = _load_json_safe(GLOBAL_LESSONS_JSON, {"lessons": []})
    for lesson in gdb.get("lessons", []):
        all_lessons.append({"scope": "global", **lesson})

    scored: List[Tuple[int, Dict[str, Any]]] = []
    for lesson in all_lessons:
        hay = " ".join([lesson.get("title", ""), lesson.get("domain", ""), lesson.get("mistake", ""), lesson.get("preventive_rule", ""), " ".join(lesson.get("tags", []))]).lower()
        sc = int(lesson.get("times_seen", 1)) + (3 if lesson.get("verified_fix") else 0) + (4 if lesson.get("scope") == "project" else 0)
        for tok in q_tokens:
            if tok in hay:
                sc += 5
        for tg in tag_set:
            if tg in hay:
                sc += 6
        scored.append((sc, lesson))

    scored.sort(key=lambda pair: -pair[0])
    top_lessons = [item for _, item in scored[:max_lessons]]
    cal_db = _load_json_safe(MATERIAL_CAL_JSON, {"calibrations": {}})
    lib_hits = search_local_library(query=query or domain, kind="all", tags=tags)

    return {
        "memory_root": str(MEMORY_ROOT.resolve()),
        "evolved_rules_md": str(EVOLVED_RULES_MD.resolve()) if EVOLVED_RULES_MD.is_file() else None,
        "total_global_lessons": len(gdb.get("lessons", [])),
        "recalled_lessons": top_lessons,
        "verified_material_calibrations": list(cal_db.get("calibrations", {}).values())[:15],
        "matching_local_library_assets": lib_hits["matches"][:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local PC Texture/3D-Model Library Manager, Free Internet Harvester & Self-Evolving Learning Engine.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sl = sub.add_parser("search-library", help="Search persistent local PC texture/model/material library")
    p_sl.add_argument("--query", default="")
    p_sl.add_argument("--kind", default="all", choices=["all", "textures", "models", "materials"])

    p_sf = sub.add_parser("search-free", help="Search free open-internet PBR textures & 3D models (ambientCG + Poly Haven)")
    p_sf.add_argument("--query", required=True)
    p_sf.add_argument("--source", default="all", choices=["all", "ambientcg", "polyhaven"])
    p_sf.add_argument("--kind", default="textures", choices=["textures", "models", "all"])
    p_sf.add_argument("--limit", type=int, default=10)

    p_dl = sub.add_parser("download-free", help="Download a free texture/model into ~/.reverse3d_library/ (auto-packs glTF ORM!)")
    p_dl.add_argument("--source", required=True, choices=["ambientcg", "polyhaven", "direct_url"])
    p_dl.add_argument("--asset-id", required=True)
    p_dl.add_argument("--kind", default="textures", choices=["textures", "models"])
    p_dl.add_argument("--url", default="")
    p_dl.add_argument("--res", default="2k")
    p_dl.add_argument("--stage-dir", default=None)

    p_rm = sub.add_parser("remix-material", help="Customize/recolor/adjust roughness & normal strength on any downloaded PBR material")
    p_rm.add_argument("--base-color", required=True)
    p_rm.add_argument("--out-dir", required=True)
    p_rm.add_argument("--name", required=True)
    p_rm.add_argument("--roughness", default=None)
    p_rm.add_argument("--normal", default=None)
    p_rm.add_argument("--ao", default=None)
    p_rm.add_argument("--target-hex", default=None)
    p_rm.add_argument("--tint-strength", type=float, default=0.65)
    p_rm.add_argument("--rough-scale", type=float, default=1.0)
    p_rm.add_argument("--rough-offset", type=float, default=0.0)
    p_rm.add_argument("--metallic", type=float, default=None)
    p_rm.add_argument("--normal-mult", type=float, default=1.0)

    p_rl = sub.add_parser("record-lesson", help="Record a mistake & preventive rule into project + global PC learning memory")
    p_rl.add_argument("--title", required=True)
    p_rl.add_argument("--mistake", required=True)
    p_rl.add_argument("--rule", required=True)
    p_rl.add_argument("--domain", default="general")
    p_rl.add_argument("--scope", default="both", choices=["project", "global", "both"])
    p_rl.add_argument("--project-dir", default=None)
    p_rl.add_argument("--verified", action="store_true")

    p_lv = sub.add_parser("learn-from-verdicts", help="Auto-harvest lessons from a failed revision's Verifier A/B reports")
    p_lv.add_argument("--failed-rev-dir", required=True)
    p_lv.add_argument("--passed-rev-dir", default=None)
    p_lv.add_argument("--project-dir", default=None)

    p_rc = sub.add_parser("recall-lessons", help="Step-0 preflight recall of evolved rules, material calibrations & reusable library assets")
    p_rc.add_argument("--query", default="")
    p_rc.add_argument("--domain", default="")
    p_rc.add_argument("--project-dir", default=None)

    args = parser.parse_args()
    if args.cmd == "search-library":
        print(json.dumps(search_local_library(args.query, args.kind), indent=2))
    elif args.cmd == "search-free":
        print(json.dumps(search_free_internet_assets(args.query, args.source, args.kind, args.limit), indent=2))
    elif args.cmd == "download-free":
        res = download_free_asset_to_library(
            args.source,
            args.asset_id,
            kind=args.kind,
            direct_url=args.url,
            resolution=args.res,
            copy_to_project_dir=Path(args.stage_dir) if args.stage_dir else None,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "remix-material":
        res = remix_pbr_texture_set(
            Path(args.base_color),
            Path(args.out_dir),
            args.name,
            roughness_path=Path(args.roughness) if args.roughness else None,
            normal_path=Path(args.normal) if args.normal else None,
            ao_path=Path(args.ao) if args.ao else None,
            target_hex=args.target_hex,
            tint_strength=args.tint_strength,
            roughness_scale=args.rough_scale,
            roughness_offset=args.rough_offset,
            metallic_override=args.metallic,
            normal_strength_mult=args.normal_mult,
            save_to_library_tags=["remixed"],
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "record-lesson":
        res = record_lesson(
            args.title,
            args.mistake,
            args.rule,
            domain=args.domain,
            scope=args.scope,
            project_dir=Path(args.project_dir) if args.project_dir else None,
            verified_fix=args.verified,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "learn-from-verdicts":
        res = learn_from_verdicts(
            Path(args.failed_rev_dir),
            passed_revision_dir=Path(args.passed_rev_dir) if args.passed_rev_dir else None,
            project_dir=Path(args.project_dir) if args.project_dir else None,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "recall-lessons":
        res = recall_lessons_and_assets(args.query, args.domain, Path(args.project_dir) if args.project_dir else None)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
