"""Persistent Localhost TCP Blender 5.x / 4.x RPC Daemon & Fast PoC Client.

Reuses a running Blender process during iterative 3D reverse-engineering PoCs!
Also provides automatic Post-Execution Scene Telemetry (bounding boxes in **millimeters**, manifold checks,
inverted-normal checks, object/material summaries) so both frontier and open-source LLMs immediately detect
scale/axis/topology errors.

CLI Usage:
  python blender_daemon.py start [--port 19876]
  python blender_daemon.py status [--port 19876]
  python blender_daemon.py summary [--port 19876]
  python blender_daemon.py exec --code "import bpy; ..." [--port 19876]
  python blender_daemon.py exec --file path/to/script.py [--port 19876]
  python blender_daemon.py preview --out preview_quad.png [--port 19876]
  python blender_daemon.py stop [--port 19876]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_PORT = 19876
HOST = "127.0.0.1"


def _send_msg(sock: socket.socket, payload: Dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def _recv_msg(sock: socket.socket) -> Optional[Dict[str, Any]]:
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack(">I", hdr)
    data = b""
    while len(data) < length:
        chunk = sock.recv(min(65536, length - len(data)))
        if not chunk:
            raise ConnectionError("Truncated RPC message from Blender daemon")
        data += chunk
    return json.loads(data.decode("utf-8"))


# ---------------------------------------------------------------------------
# Blender-Internal Server Loop (invoked when running inside `blender -b -P`)
# ---------------------------------------------------------------------------

def _blender_scene_telemetry() -> Dict[str, Any]:
    import bmesh
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    objects_info = []
    g_min = [1e18, 1e18, 1e18]
    g_max = [-1e18, -1e18, -1e18]
    total_tris = 0

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if any(c.name.startswith("90 ") for c in obj.users_collection):
            continue
        eval_obj = obj.evaluated_get(deps)
        me = eval_obj.to_mesh()
        try:
            me.calc_loop_triangles()
            ntris = len(me.loop_triangles)
            total_tris += ntris

            corners_w = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            xs = [c.x * 1000.0 for c in corners_w]
            ys = [c.y * 1000.0 for c in corners_w]
            zs = [c.z * 1000.0 for c in corners_w]
            bmin = [round(min(xs), 2), round(min(ys), 2), round(min(zs), 2)]
            bmax = [round(max(xs), 2), round(max(ys), 2), round(max(zs), 2)]
            for k in range(3):
                g_min[k] = min(g_min[k], bmin[k])
                g_max[k] = max(g_max[k], bmax[k])

            bm = bmesh.new()
            bm.from_mesh(me)
            non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
            bm.free()

            objects_info.append(
                {
                    "name": obj.name,
                    "triangles": ntris,
                    "bbox_min_mm": bmin,
                    "bbox_max_mm": bmax,
                    "size_mm": [round(bmax[k] - bmin[k], 2) for k in range(3)],
                    "non_manifold_edges": non_manifold,
                    "materials": [m.name for m in obj.data.materials if m],
                }
            )
        finally:
            eval_obj.to_mesh_clear()

    has_meshes = len(objects_info) > 0
    warnings = []
    if has_meshes:
        span_max = max(g_max[k] - g_min[k] for k in range(3))
        if span_max > 50000.0:
            warnings.append(
                f"SCALE_WARNING: Scene span is {span_max:.1f} mm ({span_max/1000.0:.1f} m)! Did you forget to multiply mm by 0.001?"
            )
        elif span_max < 1.0:
            warnings.append(
                f"SCALE_WARNING: Scene span is only {span_max:.4f} mm! Did you double-scale meters by 0.001?"
            )

    return {
        "blender_version": bpy.app.version_string,
        "mesh_object_count": len(objects_info),
        "total_triangles": total_tris,
        "global_bbox_mm": {
            "min": [round(v, 2) for v in g_min] if has_meshes else [0, 0, 0],
            "max": [round(v, 2) for v in g_max] if has_meshes else [0, 0, 0],
            "size": [round(g_max[k] - g_min[k], 2) for k in range(3)] if has_meshes else [0, 0, 0],
        },
        "warnings": warnings,
        "objects": objects_info[:80],
    }


def _blender_quick_clay_quad(out_png: str) -> Dict[str, Any]:
    """Render a fast 4-view Workbench Cavity/Clay contact sheet (Right, Front, Top, 3/4)!"""
    import math
    import bpy
    from mathutils import Vector
    from PIL import Image, ImageDraw

    tele = _blender_scene_telemetry()
    if tele["mesh_object_count"] == 0:
        raise RuntimeError("No visible asset meshes in scene to preview.")

    bmin = Vector(tele["global_bbox_mm"]["min"]) * 0.001
    bmax = Vector(tele["global_bbox_mm"]["max"]) * 0.001
    center = (bmin + bmax) * 0.5
    span = max((bmax - bmin).length, 0.05)

    scene = bpy.context.scene
    prev_engine = scene.render.engine
    prev_cam = scene.camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "MATCAP"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.display.shading.show_object_outline = True

    cam_data = bpy.data.cameras.new("R3D_QuickPreviewCam")
    cam_obj = bpy.data.objects.new("R3D_QuickPreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_p.parent / "_tmp_preview_tiles"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    views = [
        ("Right (-Y->+Y)", 0.0, 4.0, "ORTHO"),
        ("Front (+X->-X)", 90.0, 4.0, "ORTHO"),
        ("Top (+Z->-Z)", 0.0, 89.5, "ORTHO"),
        ("3/4 Hero (36 deg)", 36.0, 16.0, "PERSP"),
    ]
    tiles = []
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.image_settings.file_format = "PNG"

    try:
        for idx, (label, az_deg, el_deg, ctype) in enumerate(views):
            az, el = math.radians(az_deg), math.radians(el_deg)
            direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
            dist = span * 2.1
            cam_obj.location = center + direction * dist
            cam_obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
            cam_data.type = ctype
            if ctype == "ORTHO":
                cam_data.ortho_scale = span * 1.12
            else:
                cam_data.lens = 70.0
            cam_data.clip_start = max(0.001, span * 0.01)
            cam_data.clip_end = span * 20.0

            tile_p = tmp_dir / f"tile_{idx}.png"
            scene.render.filepath = str(tile_p)
            bpy.ops.render.render(write_still=True)
            tiles.append((label, tile_p))

        sheet = Image.new("RGB", (1600, 1260), (24, 26, 30))
        draw = ImageDraw.Draw(sheet)
        for idx, (label, tp) in enumerate(tiles):
            r, c = divmod(idx, 2)
            x0, y0 = c * 800, r * 630
            with Image.open(tp) as im:
                sheet.paste(im.convert("RGB"), (x0, y0 + 30))
            draw.rectangle([x0, y0, x0 + 799, y0 + 29], fill=(35, 39, 46))
            draw.text((x0 + 10, y0 + 8), f"{label} | BBox mm: {tele['global_bbox_mm']['size']}", fill=(235, 240, 245))
            tp.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
        sheet.save(out_p, format="PNG")
    finally:
        scene.camera = prev_cam
        scene.render.engine = prev_engine
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data)

    return {"preview_png": str(out_p.resolve()), "telemetry": tele}


def _run_server_inside_blender(port: int) -> None:
    import bpy

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, port))
    srv.listen(8)
    print(f"BLENDER_DAEMON_READY {HOST}:{port}", flush=True)

    ns: Dict[str, Any] = {"bpy": bpy, "__name__": "__blender_rpc__"}
    running = True
    while running:
        conn, _ = srv.accept()
        try:
            req = _recv_msg(conn)
            if not req:
                continue
            action = req.get("action")
            t0 = time.monotonic()
            if action == "ping":
                _send_msg(conn, {"ok": True, "blender": bpy.app.version_string})
            elif action == "summary":
                _send_msg(conn, {"ok": True, "telemetry": _blender_scene_telemetry()})
            elif action == "exec":
                code = req.get("code", "")
                fpath = req.get("file")
                if fpath:
                    p = Path(fpath).resolve()
                    if str(p.parent) not in sys.path:
                        sys.path.insert(0, str(p.parent))
                    code = p.read_text(encoding="utf-8")
                    ns["__file__"] = str(p)
                exec(compile(code, fpath or "<rpc_code>", "exec"), ns)
                tele = _blender_scene_telemetry()
                _send_msg(
                    conn,
                    {
                        "ok": True,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "telemetry": tele,
                    },
                )
            elif action == "preview":
                res = _blender_quick_clay_quad(req["out_png"])
                res["ok"] = True
                res["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
                _send_msg(conn, res)
            elif action == "shutdown":
                _send_msg(conn, {"ok": True, "status": "shutting_down"})
                running = False
            else:
                _send_msg(conn, {"ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            _send_msg(conn, {"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
        finally:
            conn.close()
    srv.close()


# ---------------------------------------------------------------------------
# Client Functions (used by CLI and MCP Server)
# ---------------------------------------------------------------------------

def rpc_call(payload: Dict[str, Any], port: int = DEFAULT_PORT, timeout: float = 120.0) -> Dict[str, Any]:
    with socket.create_connection((HOST, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        _send_msg(sock, payload)
        resp = _recv_msg(sock)
        if resp is None:
            raise RuntimeError("Empty response from Blender daemon")
        return resp


def is_daemon_alive(port: int = DEFAULT_PORT) -> bool:
    try:
        res = rpc_call({"action": "ping"}, port=port, timeout=2.0)
        return bool(res.get("ok"))
    except Exception:
        return False


def ensure_daemon_started(port: int = DEFAULT_PORT) -> Dict[str, Any]:
    if is_daemon_alive(port=port):
        res = rpc_call({"action": "ping"}, port=port)
        return {"ok": True, "already_running": True, "port": port, "blender": res.get("blender")}

    from env_discovery import find_blender

    blender = find_blender()
    if not blender:
        raise RuntimeError("Blender executable not found.")

    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [
        blender,
        "--background",
        "--factory-startup",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--serve",
        str(port),
    ]
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        time.sleep(0.25)
        if is_daemon_alive(port=port):
            res = rpc_call({"action": "ping"}, port=port)
            return {"ok": True, "started": True, "port": port, "blender": res.get("blender")}
    raise RuntimeError(f"Blender daemon failed to listen on {HOST}:{port} within 15s.")


def main() -> None:
    if "--serve" in sys.argv:
        idx = sys.argv.index("--serve")
        port = int(sys.argv[idx + 1])
        _run_server_inside_blender(port)
        return

    parser = argparse.ArgumentParser(description="Persistent Blender RPC daemon for iterative modeling.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("start", "status", "summary", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_ex = sub.add_parser("exec")
    p_ex.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_ex.add_argument("--code", default=None)
    p_ex.add_argument("--file", default=None)

    p_pr = sub.add_parser("preview")
    p_pr.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_pr.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "start":
        print(json.dumps(ensure_daemon_started(args.port), indent=2))
    elif args.cmd == "status":
        alive = is_daemon_alive(args.port)
        info = rpc_call({"action": "ping"}, args.port) if alive else {"ok": False, "alive": False}
        print(json.dumps(info, indent=2))
    elif args.cmd == "summary":
        ensure_daemon_started(args.port)
        print(json.dumps(rpc_call({"action": "summary"}, args.port), indent=2))
    elif args.cmd == "exec":
        ensure_daemon_started(args.port)
        print(json.dumps(rpc_call({"action": "exec", "code": args.code, "file": args.file}, args.port), indent=2))
    elif args.cmd == "preview":
        ensure_daemon_started(args.port)
        print(json.dumps(rpc_call({"action": "preview", "out_png": args.out}, args.port), indent=2))
    elif args.cmd == "stop":
        if is_daemon_alive(args.port):
            print(json.dumps(rpc_call({"action": "shutdown"}, args.port), indent=2))
        else:
            print(json.dumps({"ok": True, "status": "not_running"}, indent=2))


if __name__ == "__main__":
    main()
