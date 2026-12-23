"""Revision Freezer & Dual Independent Visual Verifier Gate (`verify_gate.py`).

Enforces the Zero-Self-Approval & Dual-Verifier Contract:
1. `freeze`: Copies `.blend`, `.glb`, and `spec_lock.json` into a hash-bound revision directory:
   `revisions/<asset_id>/<rev_label>_<blend12>_<glb12>/snapshot.json` and verifies SHA-256 before and after copy.
2. `seal`: Records a sealed independent verdict (`06_independent_A.json` or `06_independent_B.json`) bound to the exact
   `snapshot_sha256`, `blend_sha256`, and `glb_sha256`, enforcing `verifier_id != builder_id` and evidence SHA-256 binding.
3. `reconcile`: Hard release gate (`exit 0` ONLY on unanimous `PASS`, `exit 2` on any `FAIL`, mismatch, or open issue):
   - Verifier A (`Macro Form, Silhouette IoU, PnP Alignment & Mechanical Assembly`) == `PASS`
   - Verifier B (`Surface Relief, Einkerbungen/Grooves under Grazing Light, PBR Materials, Typography & Godot Parity`) == `PASS`
   - `verifier_a_id != verifier_b_id`, neither equals `builder_id`
   - Technical Mesh & Rig Audit (`mesh_audit.json`) == `pass: true`
   - Godot 4 import check (`godot_verify.json`) == `pass: true`
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image


def _build_precomputed_telemetry(project_root: Path, rev_dir: Path) -> str:
    """Summarize render luminance, clipping, grain and visual diffs for reviewers."""
    render_stats: Dict[str, Any] = {}
    renders_root = project_root / "renders"
    if renders_root.is_dir():
        for png in sorted(renders_root.rglob("*.png")):
            if "contact_sheet" in png.name or "turntable_frames" in str(png):
                continue
            try:
                with Image.open(png) as im:
                    rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                h, w = rgba.shape[:2]
                alpha = rgba[:, :, 3]
                if float(np.mean(alpha < 20)) > 0.03:
                    fg = rgba[:, :, :3][alpha > 180]
                else:
                    fg = rgba[int(h * 0.28) : int(h * 0.72), int(w * 0.28) : int(w * 0.72), :3].reshape(-1, 3)
                if len(fg) < 32:
                    continue
                luma = 0.2126 * fg[:, 0] + 0.7152 * fg[:, 1] + 0.0722 * fg[:, 2]
                mean_rgb = np.mean(fg, axis=0)
                hex_mean = "#{:02X}{:02X}{:02X}".format(int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2])))
                # High-frequency central patch noise std
                patch = rgba[int(h * 0.42) : int(h * 0.58), int(w * 0.42) : int(w * 0.58), :3].astype(np.float32)
                hp = patch[:, 1:, :] - patch[:, :-1, :]
                rel_key = png.relative_to(project_root).as_posix()
                render_stats[rel_key] = {
                    "resolution_px": [w, h],
                    "fg_mean_srgb_hex": hex_mean,
                    "luma_p05_p50_p95_p99": [round(float(v), 1) for v in np.percentile(luma, [5, 50, 95, 99])],
                    "pure_white_clipped_pct": round(float(np.mean(np.all(fg >= 253, axis=1)) * 100.0), 3),
                    "highfreq_grain_std": round(float(np.std(hp)), 2),
                }
            except Exception:
                continue

    diffs_summary: Dict[str, Any] = {}
    checks_root = project_root / "checks"
    if checks_root.is_dir():
        for dj in sorted(checks_root.glob("diff_*/*.json")):
            try:
                d = json.loads(dj.read_text(encoding="utf-8"))
                diffs_summary[dj.parent.name] = {
                    "silhouette_iou": d.get("silhouette_iou"),
                    "internal_edge_f1": d.get("internal_edge_f1"),
                    "contour_mean_error_px": d.get("contour_mean_error_px"),
                    "alignment": d.get("alignment"),
                    "top_defect_clusters": d.get("top_defect_clusters", [])[:4],
                }
            except Exception:
                continue

    telemetry = {
        "schema": "reverse-3d.precomputed_verifier_telemetry.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "render_colorimetry_and_noise": render_stats,
        "visual_diffs_summary": diffs_summary,
    }
    out_p = rev_dir / "precomputed_telemetry.json"
    out_p.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return str(out_p.resolve())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_revision(
    project_root: Path,
    asset_id: str,
    rev_label: str,
    blend_path: Path,
    glb_path: Path,
    spec_lock_path: Path,
    builder_id: str = "builder_main",
) -> Dict[str, Any]:
    for p in (blend_path, glb_path, spec_lock_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required artifact for freeze: {p}")

    blend_sha = sha256_file(blend_path)
    glb_sha = sha256_file(glb_path)
    spec_sha = sha256_file(spec_lock_path)

    folder_name = f"{rev_label}_{blend_sha[:12]}_{glb_sha[:12]}"
    rev_dir = project_root / "revisions" / asset_id / folder_name
    rev_dir.mkdir(parents=True, exist_ok=False)

    dst_blend = rev_dir / f"{asset_id}.blend"
    dst_glb = rev_dir / f"{asset_id}.glb"
    dst_spec = rev_dir / "spec_lock.json"

    shutil.copy2(blend_path, dst_blend)
    shutil.copy2(glb_path, dst_glb)
    shutil.copy2(spec_lock_path, dst_spec)

    if sha256_file(dst_blend) != blend_sha or sha256_file(dst_glb) != glb_sha or sha256_file(dst_spec) != spec_sha:
        raise RuntimeError("SHA-256 mismatch after copying frozen revision artifacts!")

    snapshot = {
        "schema": "reverse-3d.snapshot.v1",
        "asset_id": asset_id,
        "revision": folder_name,
        "rev_label": rev_label,
        "builder_id": builder_id,
        "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "blend": {"file": dst_blend.name, "bytes": dst_blend.stat().st_size, "sha256": blend_sha},
        "glb": {"file": dst_glb.name, "bytes": dst_glb.stat().st_size, "sha256": glb_sha},
        "spec_lock": {"file": dst_spec.name, "bytes": dst_spec.stat().st_size, "sha256": spec_sha},
    }
    snap_path = rev_dir / "snapshot.json"
    snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    snapshot["snapshot_path"] = str(snap_path.resolve())
    snapshot["snapshot_sha256"] = sha256_file(snap_path)
    snapshot["revision_dir"] = str(rev_dir.resolve())
    snapshot["precomputed_telemetry_json"] = _build_precomputed_telemetry(project_root, rev_dir)
    return snapshot


def seal_independent_verdict(
    revision_dir: Path,
    slot: str,
    verifier_id: str,
    result: str,
    inspected_images: List[str],
    inspected_references: List[str],
    observations: List[Dict[str, Any]],
    domain_scores: Dict[str, Any],
) -> Dict[str, Any]:
    if slot not in ("A", "B"):
        raise ValueError("slot must be 'A' or 'B'")
    result = result.upper()
    if result not in ("PASS", "FAIL"):
        raise ValueError("result must be 'PASS' or 'FAIL'")

    snap_path = revision_dir / "snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_sha = sha256_file(snap_path)

    if verifier_id.strip().lower() == snap["builder_id"].strip().lower():
        raise PermissionError(f"Self-approval forbidden! Verifier '{verifier_id}' matches builder '{snap['builder_id']}'.")

    project_root = revision_dir.resolve().parents[2] if len(revision_dir.resolve().parents) >= 3 else revision_dir.resolve()

    def _clean_rel_path(target: Path) -> str:
        resolved = target.resolve()
        try:
            return resolved.relative_to(project_root).as_posix()
        except ValueError:
            return resolved.name

    # Bind SHA-256 of every inspected render & reference image for the review record.
    evidence_renders = []
    for p_str in inspected_images:
        p = Path(p_str)
        if not p.is_file() and (project_root / p_str).is_file():
            p = project_root / p_str
        if not p.is_file():
            raise FileNotFoundError(f"Inspected render image does not exist: {p}")
        evidence_renders.append({"path": _clean_rel_path(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    evidence_refs = []
    for p_str in inspected_references:
        p = Path(p_str)
        if not p.is_file() and (project_root / p_str).is_file():
            p = project_root / p_str
        if not p.is_file():
            raise FileNotFoundError(f"Inspected reference file does not exist: {p}")
        evidence_refs.append({"path": _clean_rel_path(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    if len(evidence_renders) < 2 or len(evidence_refs) < 1:
        raise ValueError("Verifier must bind at least 2 rendered images and 1 ground-truth reference image.")

    open_issues = [obs for obs in observations if str(obs.get("status", "OPEN")).upper() != "RESOLVED"]
    if open_issues and result == "PASS":
        raise ValueError("Cannot seal PASS while open_issues is non-empty!")

    review_uuid = str(uuid.uuid4())
    verdict = {
        "schema": "reverse-3d.independent_verdict.v1",
        "slot": slot,
        "review_id": review_uuid,
        "verifier_id": verifier_id,
        "builder_id": snap["builder_id"],
        "sealed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "asset_id": snap["asset_id"],
        "revision": snap["revision"],
        "snapshot_sha256": snap_sha,
        "blend_sha256": snap["blend"]["sha256"],
        "glb_sha256": snap["glb"]["sha256"],
        "result": result,
        "open_issues_count": len(open_issues),
        "open_issues": open_issues,
        "observations": observations,
        "domain_scores": domain_scores,
        "inspected_renders": evidence_renders,
        "inspected_references": evidence_refs,
        "attestation": f"{verifier_id}:{review_uuid}:{snap_sha}:{result}",
    }

    checks_dir = revision_dir / "verdicts"
    checks_dir.mkdir(parents=True, exist_ok=True)
    out_path = checks_dir / f"06_independent_{slot}.json"
    out_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    verdict["verdict_path"] = str(out_path.resolve())
    verdict["verdict_sha256"] = sha256_file(out_path)
    return verdict


def reconcile_gate(
    revision_dir: Path,
    mesh_audit_json: Path,
    godot_verify_json: Path,
) -> Dict[str, Any]:
    snap_path = revision_dir / "snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_sha = sha256_file(snap_path)

    # Verify frozen files untouched
    actual_blend_sha = sha256_file(revision_dir / snap["blend"]["file"])
    actual_glb_sha = sha256_file(revision_dir / snap["glb"]["file"])

    va_path = revision_dir / "verdicts" / "06_independent_A.json"
    vb_path = revision_dir / "verdicts" / "06_independent_B.json"
    blockers: List[str] = []

    if actual_blend_sha != snap["blend"]["sha256"] or actual_glb_sha != snap["glb"]["sha256"]:
        blockers.append("TAMPERED_FROZEN_ARTIFACTS")

    if not mesh_audit_json.is_file():
        blockers.append("MISSING_MESH_AUDIT_JSON")
        mesh_rep = {}
    else:
        mesh_rep = json.loads(mesh_audit_json.read_text(encoding="utf-8"))
        if not mesh_rep.get("pass"):
            blockers.append("MESH_AND_RIG_AUDIT_FAILED")

    if not godot_verify_json.is_file():
        blockers.append("MISSING_GODOT_VERIFY_JSON")
        godot_rep = {}
    else:
        godot_rep = json.loads(godot_verify_json.read_text(encoding="utf-8"))
        if not godot_rep.get("pass"):
            blockers.append("GODOT_IMPORT_OR_VERIFY_FAILED")

    va = json.loads(va_path.read_text(encoding="utf-8")) if va_path.is_file() else None
    vb = json.loads(vb_path.read_text(encoding="utf-8")) if vb_path.is_file() else None

    if not va:
        blockers.append("MISSING_INDEPENDENT_VERIFIER_A")
    if not vb:
        blockers.append("MISSING_INDEPENDENT_VERIFIER_B")

    if va and vb:
        if va["verifier_id"].strip().lower() == vb["verifier_id"].strip().lower():
            blockers.append("DUPLICATE_VERIFIER_IDENTITY_A_EQUALS_B")
        for label, v in (("A", va), ("B", vb)):
            if v["verifier_id"].strip().lower() == snap["builder_id"].strip().lower():
                blockers.append(f"VERIFIER_{label}_IS_BUILDER")
            if v["snapshot_sha256"] != snap_sha or v["glb_sha256"] != actual_glb_sha or v["blend_sha256"] != actual_blend_sha:
                blockers.append(f"VERIFIER_{label}_STALE_OR_WRONG_HASH")
            if v["result"] != "PASS" or v["open_issues_count"] > 0:
                blockers.append(f"VERIFIER_{label}_REJECTED_OR_OPEN_ISSUES")

    overall_pass = len(blockers) == 0
    reconcile = {
        "schema": "reverse-3d.reconcile_gate.v1",
        "reconciled_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "asset_id": snap["asset_id"],
        "revision": snap["revision"],
        "snapshot_sha256": snap_sha,
        "blend_sha256": actual_blend_sha,
        "glb_sha256": actual_glb_sha,
        "overall_result": "PASS" if overall_pass else "FAIL",
        "blockers": blockers,
        "verifier_a_sha256": sha256_file(va_path) if va_path.is_file() else None,
        "verifier_b_sha256": sha256_file(vb_path) if vb_path.is_file() else None,
        "mesh_audit_sha256": sha256_file(mesh_audit_json) if mesh_audit_json.is_file() else None,
        "godot_verify_sha256": sha256_file(godot_verify_json) if godot_verify_json.is_file() else None,
    }
    rec_path = revision_dir / "verdicts" / "06_reconcile.json"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(json.dumps(reconcile, indent=2), encoding="utf-8")
    reconcile["reconcile_path"] = str(rec_path.resolve())

    # Automatic Self-Evolving PC Learning Hook: harvest every Verifier A/B rejection into ~/.reverse3d_memory/
    try:
        from library_and_learning_engine import learn_from_verdicts

        proj_root = revision_dir.resolve().parents[2] if len(revision_dir.resolve().parents) >= 3 else None
        if not overall_pass:
            learn_res = learn_from_verdicts(revision_dir, passed_revision_dir=None, project_dir=proj_root, promote_global=True)
            reconcile["self_learning_auto_harvest"] = learn_res
        else:
            # Mark any earlier failed revisions of this same asset as verified-resolved lessons!
            sibling_revs = sorted(p for p in revision_dir.parent.iterdir() if p.is_dir() and p != revision_dir)
            for prev in sibling_revs:
                prev_rec = prev / "verdicts" / "06_reconcile.json"
                if prev_rec.is_file() and json.loads(prev_rec.read_text(encoding="utf-8")).get("overall_result") == "FAIL":
                    learn_from_verdicts(prev, passed_revision_dir=revision_dir, project_dir=proj_root, promote_global=True)
    except Exception:
        pass

    return reconcile


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze 3D revisions and reconcile Dual Independent Verifier gates.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fr = sub.add_parser("freeze", help="Freeze .blend + .glb + spec_lock.json with SHA-256 verification")
    p_fr.add_argument("--project-root", required=True)
    p_fr.add_argument("--asset-id", required=True)
    p_fr.add_argument("--rev-label", required=True)
    p_fr.add_argument("--blend", required=True)
    p_fr.add_argument("--glb", required=True)
    p_fr.add_argument("--spec-lock", required=True)
    p_fr.add_argument("--builder-id", default="builder_main")

    p_sl = sub.add_parser("seal", help="Seal an independent Verifier A or B verdict from a JSON payload file")
    p_sl.add_argument("--revision-dir", required=True)
    p_sl.add_argument("--payload-json", required=True)

    p_rc = sub.add_parser("reconcile", help="Run final dual-verifier + technical + Godot reconciliation gate")
    p_rc.add_argument("--revision-dir", required=True)
    p_rc.add_argument("--mesh-audit-json", required=True)
    p_rc.add_argument("--godot-verify-json", required=True)

    args = parser.parse_args()
    if args.cmd == "freeze":
        res = freeze_revision(
            Path(args.project_root),
            args.asset_id,
            args.rev_label,
            Path(args.blend),
            Path(args.glb),
            Path(args.spec_lock),
            builder_id=args.builder_id,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "seal":
        payload = json.loads(Path(args.payload_json).read_text(encoding="utf-8"))
        res = seal_independent_verdict(
            Path(args.revision_dir),
            slot=payload["slot"],
            verifier_id=payload["verifier_id"],
            result=payload["result"],
            inspected_images=payload["inspected_images"],
            inspected_references=payload["inspected_references"],
            observations=payload.get("observations", []),
            domain_scores=payload.get("domain_scores", {}),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "reconcile":
        res = reconcile_gate(Path(args.revision_dir), Path(args.mesh_audit_json), Path(args.godot_verify_json))
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["overall_result"] == "PASS" else 2)


if __name__ == "__main__":
    main()
