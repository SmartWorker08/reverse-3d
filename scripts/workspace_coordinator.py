"""Multi-Agent Studio Workspace Blackboard, 3D Attachment Socket Registry & Handoff Coordinator (`workspace_coordinator.py`).

Enables 2 to 12+ parallel sub-agents across any harness (Antigravity `invoke_subagent`/`run_workflow`, Claude Code `Task`,
OpenAI Codex native sub-agents / `$dotduo`, or CLI pipelines) to collaborate without overwriting files, drifting on
attachment coordinates, or losing state on session restarts:

1. `init`: Scaffolds a clean, standardized Reverse-3D project workspace:
   `references/`, `staging/<role>/`, `textures/`, `sources/`, `output/`, `renders/`, `checks/`, `revisions/`,
   `showroom/`, and `coordination/` (`board.json`, `sockets.json`, `handoffs/`).
2. `register-socket`: Publishes exact 3D attachment ports/interfaces in millimeters (`socket_id`, `owner_role`,
   `xyz_mm`, `normal_dir`, `diameter_mm`, `notes`) into `coordination/sockets.json` with atomic file locking so
   sibling builders (e.g. hoses, exhaust, wheels, fairing mounts, GPU PCIe slots) connect with `0.00 mm` mismatch!
3. `publish-task`: Updates a sub-assembly's build status (`IN_PROGRESS`, `READY_FOR_ASSEMBLY`, `INTEGRATED`,
   `NEEDS_FIX`), binding artifact paths + SHA-256 hashes + open defects into `coordination/board.json` and writing
   a human-readable `coordination/handoffs/<role>_LATEST.md`.
4. `status`: Returns the full project coordination dashboard, socket registry, and next required actions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _CoordLock:
    def __init__(self, lock_file: Path):
        self.lock_file = lock_file
        self._fh = None

    def __enter__(self):
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_file, "a+b")
        deadline = time.monotonic() + 30.0
        while True:
            try:
                self._fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for coordination lock: {self.lock_file}")
                time.sleep(0.1)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fh:
            try:
                self._fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            self._fh.close()


def init_project_workspace(project_dir: Path, asset_id: str, display_name: str, roles: Optional[List[str]] = None) -> Dict[str, Any]:
    roles = roles or ["Harvester", "Builder-CAD", "Builder-ClassA", "Builder-Textures", "Assembler-Lead", "Verifier-A", "Verifier-B"]
    for sub in ("references", "textures", "sources", "output", "renders", "checks", "revisions", "showroom", "coordination/handoffs"):
        (project_dir / sub).mkdir(parents=True, exist_ok=True)
    for r in roles:
        (project_dir / "staging" / r).mkdir(parents=True, exist_ok=True)

    board_path = project_dir / "coordination" / "board.json"
    if not board_path.is_file():
        board = {
            "schema": "reverse-3d.coordination_board.v1",
            "asset_id": asset_id,
            "display_name": display_name,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "current_poc_stage": "PoC-0_REFERENCE_AND_SPEC_LOCK",
            "active_revision": None,
            "roles": {r: {"status": "IDLE", "updated_utc": None, "artifacts": [], "notes": ""} for r in roles},
        }
        board_path.write_text(json.dumps(board, indent=2), encoding="utf-8")

    sockets_path = project_dir / "coordination" / "sockets.json"
    if not sockets_path.is_file():
        sockets_path.write_text(json.dumps({"asset_id": asset_id, "sockets": {}}, indent=2), encoding="utf-8")

    return {
        "project_dir": str(project_dir.resolve()),
        "asset_id": asset_id,
        "roles_initialized": roles,
        "board_json": str(board_path.resolve()),
        "sockets_json": str(sockets_path.resolve()),
    }


def register_attachment_socket(
    project_dir: Path,
    socket_id: str,
    owner_role: str,
    xyz_mm: List[float],
    normal_dir: List[float],
    diameter_mm: float = 0.0,
    notes: str = "",
) -> Dict[str, Any]:
    coord = project_dir / "coordination"
    sockets_p = coord / "sockets.json"
    with _CoordLock(coord / ".coord.lock"):
        data = json.loads(sockets_p.read_text(encoding="utf-8")) if sockets_p.is_file() else {"sockets": {}}
        entry = {
            "socket_id": socket_id,
            "owner_role": owner_role,
            "xyz_mm": [round(float(v), 3) for v in xyz_mm],
            "normal_dir": [round(float(v), 4) for v in normal_dir],
            "diameter_mm": round(float(diameter_mm), 3),
            "notes": notes,
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        data.setdefault("sockets", {})[socket_id] = entry
        sockets_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return entry


def publish_role_update(
    project_dir: Path,
    role: str,
    status: str,
    poc_stage: Optional[str] = None,
    artifact_paths: Optional[List[str]] = None,
    notes: str = "",
    next_step: str = "",
) -> Dict[str, Any]:
    coord = project_dir / "coordination"
    board_p = coord / "board.json"
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    artifacts_recorded = []
    for ap in artifact_paths or []:
        p = Path(ap)
        if p.is_file():
            artifacts_recorded.append({"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    with _CoordLock(coord / ".coord.lock"):
        board = json.loads(board_p.read_text(encoding="utf-8")) if board_p.is_file() else {"roles": {}}
        if poc_stage:
            board["current_poc_stage"] = poc_stage
        role_rec = {
            "status": status,
            "updated_utc": now_utc,
            "artifacts": artifacts_recorded,
            "notes": notes,
            "next_step": next_step,
        }
        board.setdefault("roles", {})[role] = role_rec
        board_p.write_text(json.dumps(board, indent=2), encoding="utf-8")

    # Write crash-safe Markdown handoff file per role
    handoff_dir = coord / "handoffs"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        f"# Role Handoff: {role}",
        f"- **Updated UTC**: {now_utc}",
        f"- **Status**: `{status}`",
        f"- **Notes**: {notes}",
        f"- **Next Step**: {next_step}",
        "",
        "## Bound Artifacts (SHA-256)",
    ]
    for a in artifacts_recorded:
        md_lines.append(f"- `{a['path']}` (`{a['bytes']} B`, sha256 `{a['sha256'][:16]}...`)")
    (handoff_dir / f"{role}_LATEST.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return role_rec


def get_workspace_status(project_dir: Path) -> Dict[str, Any]:
    coord = project_dir / "coordination"
    board_p = coord / "board.json"
    sockets_p = coord / "sockets.json"
    scene_p = project_dir / "scene_manifest.json"
    board = json.loads(board_p.read_text(encoding="utf-8")) if board_p.is_file() else {}
    sockets = json.loads(sockets_p.read_text(encoding="utf-8")) if sockets_p.is_file() else {}
    scene = json.loads(scene_p.read_text(encoding="utf-8")) if scene_p.is_file() else None
    return {
        "board": board,
        "registered_sockets_count": len(sockets.get("sockets", {})),
        "sockets": sockets.get("sockets", {}),
        "scene_manifest": scene,
    }


def init_scene_workspace(scene_dir: Path, scene_id: str, display_name: str, source_modality: str = "video_or_photo") -> Dict[str, Any]:
    """Scaffold a modular Multi-Object Scene workspace where each distinct object gets an isolated `assets/<id>/` sub-project."""
    for sub in ("references/video", "references/photos", "references/metrology", "stage_shell", "assets", "sources", "output", "renders", "checks", "revisions", "showroom", "coordination/handoffs"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest_p = scene_dir / "scene_manifest.json"
    if not manifest_p.is_file():
        manifest = {
            "schema": "reverse-3d.scene_manifest.v1",
            "scene_id": scene_id,
            "display_name": display_name,
            "source_modality": source_modality,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "coordinate_contract": {
                "units": "millimeters_authored_meters_stored",
                "axes": "+X forward, +Y left, +Z up, Z=0 floor/ground plane",
            },
            "solved_cameras": [],
            "assets": {},
        }
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    init_project_workspace(scene_dir, scene_id, display_name, roles=["Scene-Harvester", "Stage-Builder", "Asset-Builders", "Scene-Composer", "Verifier-A", "Verifier-B"])
    return {"scene_dir": str(scene_dir.resolve()), "scene_id": scene_id, "scene_manifest_json": str(manifest_p.resolve())}


def register_scene_asset(
    scene_dir: Path,
    asset_id: str,
    display_name: str,
    tier: str,
    expected_size_mm: List[float],
    placements: List[Dict[str, Any]],
    notes: str = "",
) -> Dict[str, Any]:
    """Register an individual object inside a multi-object video/photo scene and scaffold its standalone `assets/<asset_id>/` sub-project."""
    manifest_p = scene_dir / "scene_manifest.json"
    if not manifest_p.is_file():
        init_scene_workspace(scene_dir, scene_dir.name, scene_dir.name)

    asset_sub_dir = scene_dir / "assets" / asset_id
    init_project_workspace(asset_sub_dir, asset_id, display_name)

    with _CoordLock(scene_dir / "coordination" / ".coord.lock"):
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        rec = {
            "asset_id": asset_id,
            "display_name": display_name,
            "tier": tier.upper(),  # HERO, REPEATED_PROP, or STAGE_SHELL
            "expected_size_mm": [round(float(v), 2) for v in expected_size_mm],
            "subproject_dir": str(asset_sub_dir.resolve()),
            "expected_glb": str((asset_sub_dir / "output" / f"{asset_id}.glb").resolve()),
            "instance_count": len(placements),
            "placements": placements,
            "notes": notes,
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        manifest.setdefault("assets", {})[asset_id] = rec
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rec


_SCENE_COMPOSER_BLENDER_PY = r'''
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

SCRIPTS_DIR = Path(sys.argv[sys.argv.index("--") + 1])
SCENE_DIR = Path(sys.argv[sys.argv.index("--") + 2])
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import blender_class_a_kit as kit

manifest = json.loads((SCENE_DIR / "scene_manifest.json").read_text(encoding="utf-8"))
kit.init_metric_scene(manifest["scene_id"], manifest["display_name"], origin_note="Scene floor datum Z=0m")

placed_records = []
missing_assets = []

for aid, aspec in manifest.get("assets", {}).items():
    glb_p = Path(aspec["expected_glb"])
    if not glb_p.is_file():
        missing_assets.append(aid)
        continue
    tier = aspec.get("tier", "HERO")
    grp_name = "01_Stage_Shell" if tier == "STAGE_SHELL" else ("02_Hero_Assets" if tier == "HERO" else "03_Repeated_Props")
    col, grp_emp = kit.get_or_create_group(grp_name)

    # Import prototype once
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    imp_meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    bpy.context.view_layer.update()
    # Snapshot each mesh's world matrix relative to asset local (0,0,0) before clearing helper empties
    proto_items = []
    bmin_z = 1e9
    for mo in imp_meshes:
        wm = mo.matrix_world.copy()
        for c in mo.bound_box:
            bmin_z = min(bmin_z, (wm @ Vector(c)).z)
        mo.parent = None
        mo.matrix_world = wm
        proto_items.append((mo, wm))
    for o in [x for x in bpy.data.objects if x not in before and x.type != "MESH"]:
        bpy.data.objects.remove(o, do_unlink=True)

    placements = aspec.get("placements") or [{"xyz_mm": [0.0, 0.0, 0.0], "rot_deg": [0.0, 0.0, 0.0], "scale": 1.0}]
    for idx, pl in enumerate(placements):
        loc_m = Vector([float(v) * 0.001 for v in pl.get("xyz_mm", [0.0, 0.0, 0.0])])
        rx, ry, rz = [math.radians(float(v)) for v in pl.get("rot_deg", [0.0, 0.0, 0.0])]
        sc = pl.get("scale", 1.0)
        sc_v = (float(sc), float(sc), float(sc)) if isinstance(sc, (int, float)) else tuple(float(x) for x in sc)
        # Optional support surface contact snap (prevents floating props or floor clipping!)
        if "support_surface_z_mm" in pl and bmin_z < 1e8:
            loc_m.z = (float(pl["support_surface_z_mm"]) * 0.001) - (bmin_z * sc_v[2])
        xf = Matrix.Translation(loc_m) @ Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X") @ Matrix.Diagonal((*sc_v, 1.0))

        inst_root = bpy.data.objects.new(f"{aid}_inst_{idx+1:02d}", None)
        inst_root.empty_display_size = 0.05
        col.objects.link(inst_root)
        inst_root.parent = grp_emp
        inst_root.matrix_parent_inverse = grp_emp.matrix_world.inverted()
        inst_root.matrix_world = xf

        for p_idx, (proto_mo, rel_wm) in enumerate(proto_items):
            # Share mesh datablock (`proto_mo.data`) across all instances -> O(1) memory & clean human-editable linked duplicates!
            inst_m = bpy.data.objects.new(f"{aid}_{idx+1:02d}_part_{p_idx+1:02d}", proto_mo.data)
            col.objects.link(inst_m)
            inst_m.parent = inst_root
            inst_m.matrix_local = rel_wm
        placed_records.append({"asset_id": aid, "instance": idx + 1, "world_xyz_mm": [round(v * 1000.0, 2) for v in loc_m]})

    # Hide raw prototype objects inside Studio collection
    for proto_mo, _ in proto_items:
        proto_mo.hide_render = True
        proto_mo.hide_viewport = True
        for c in list(proto_mo.users_collection):
            c.objects.unlink(proto_mo)
        kit._STATE["studio_col"].objects.link(proto_mo)

exp = kit.export_blend_and_glb(
    SCENE_DIR / "sources" / f"{manifest['scene_id']}.blend",
    SCENE_DIR / "output" / f"{manifest['scene_id']}.glb",
)
rep = {"ok": len(missing_assets) == 0, "placed_instances": len(placed_records), "missing_assets": missing_assets, "export": exp, "placements": placed_records}
(SCENE_DIR / "checks" / "scene_composition_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
print("R3D_SCENE_COMPOSE_OK:" + json.dumps(rep), flush=True)
'''


def compose_master_scene(scene_dir: Path) -> Dict[str, Any]:
    """Assemble all individual `assets/<id>/output/<id>.glb` models into a unified, O(1)-instanced, ground-snapped master scene `.blend` & `.glb`."""
    from env_discovery import find_blender

    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")
    scripts_dir = Path(__file__).resolve().parent
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(_SCENE_COMPOSER_BLENDER_PY)
        py_file = Path(tf.name)
    try:
        proc = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "17", "--python", str(py_file), "--", str(scripts_dir), str(scene_dir.resolve())],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Scene composition failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
        return json.loads((scene_dir / "checks" / "scene_composition_report.json").read_text(encoding="utf-8"))
    finally:
        py_file.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent Reverse-3D workspace blackboard & 3D socket registry.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("init")
    p_in.add_argument("--project-dir", required=True)
    p_in.add_argument("--asset-id", required=True)
    p_in.add_argument("--display-name", required=True)
    p_in.add_argument("--roles", nargs="*", default=None)

    p_sk = sub.add_parser("register-socket")
    p_sk.add_argument("--project-dir", required=True)
    p_sk.add_argument("--socket-id", required=True)
    p_sk.add_argument("--owner-role", required=True)
    p_sk.add_argument("--xyz-mm", nargs=3, type=float, required=True)
    p_sk.add_argument("--normal-dir", nargs=3, type=float, required=True)
    p_sk.add_argument("--diameter-mm", type=float, default=0.0)
    p_sk.add_argument("--notes", default="")

    p_up = sub.add_parser("publish-task")
    p_up.add_argument("--project-dir", required=True)
    p_up.add_argument("--role", required=True)
    p_up.add_argument("--status", required=True)
    p_up.add_argument("--poc-stage", default=None)
    p_up.add_argument("--artifacts", nargs="*", default=None)
    p_up.add_argument("--notes", default="")
    p_up.add_argument("--next-step", default="")

    p_st = sub.add_parser("status")
    p_st.add_argument("--project-dir", required=True)

    p_is = sub.add_parser("init-scene", help="Scaffold a modular multi-object scene workspace (assets/<id>/ + scene_manifest.json)")
    p_is.add_argument("--scene-dir", required=True)
    p_is.add_argument("--scene-id", required=True)
    p_is.add_argument("--display-name", required=True)
    p_is.add_argument("--modality", default="video_or_photo")

    p_ra = sub.add_parser("register-scene-asset", help="Register an individual object + world placements inside scene_manifest.json")
    p_ra.add_argument("--scene-dir", required=True)
    p_ra.add_argument("--asset-json", required=True, help="JSON with asset_id, display_name, tier, expected_size_mm, placements")

    p_cs = sub.add_parser("compose-scene", help="Compose all built assets/<id>/output/<id>.glb into scene_master.blend & .glb")
    p_cs.add_argument("--scene-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "init":
        print(json.dumps(init_project_workspace(Path(args.project_dir), args.asset_id, args.display_name, args.roles), indent=2))
    elif args.cmd == "register-socket":
        print(
            json.dumps(
                register_attachment_socket(
                    Path(args.project_dir),
                    args.socket_id,
                    args.owner_role,
                    list(args.xyz_mm),
                    list(args.normal_dir),
                    args.diameter_mm,
                    args.notes,
                ),
                indent=2,
            )
        )
    elif args.cmd == "publish-task":
        print(
            json.dumps(
                publish_role_update(
                    Path(args.project_dir),
                    args.role,
                    args.status,
                    args.poc_stage,
                    args.artifacts,
                    args.notes,
                    args.next_step,
                ),
                indent=2,
            )
        )
    elif args.cmd == "status":
        print(json.dumps(get_workspace_status(Path(args.project_dir)), indent=2))
    elif args.cmd == "init-scene":
        print(json.dumps(init_scene_workspace(Path(args.scene_dir), args.scene_id, args.display_name, args.modality), indent=2))
    elif args.cmd == "register-scene-asset":
        cfg = json.loads(Path(args.asset_json).read_text(encoding="utf-8"))
        print(
            json.dumps(
                register_scene_asset(
                    Path(args.scene_dir),
                    cfg["asset_id"],
                    cfg["display_name"],
                    cfg.get("tier", "HERO"),
                    cfg.get("expected_size_mm", [100, 100, 100]),
                    cfg.get("placements", []),
                    cfg.get("notes", ""),
                ),
                indent=2,
            )
        )
    elif args.cmd == "compose-scene":
        print(json.dumps(compose_master_scene(Path(args.scene_dir)), indent=2))


if __name__ == "__main__":
    main()
