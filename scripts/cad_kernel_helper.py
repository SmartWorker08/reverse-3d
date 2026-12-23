"""Compile build123d recipes in millimeters and export STEP (mm), STL and GLB (meters)."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh
import build123d as bd

logging.getLogger("build123d").setLevel(logging.WARNING)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_edges(part: bd.Part, selector: str, param: Optional[Dict[str, Any]] = None) -> List[bd.Edge]:
    param = param or {}
    edges = list(part.edges())
    if not edges:
        return []
    bb = part.bounding_box()
    if selector == "all":
        return edges
    if selector == "vertical_z":
        return [e for e in edges if e.geom_type == bd.GeomType.LINE and abs(abs(e.tangent_at(0).Z) - 1.0) < 1e-3]
    if selector == "top_z":
        tol = float(param.get("tol_mm", 0.25))
        return [e for e in edges if abs(e.bounding_box().min.Z - bb.max.Z) <= tol and abs(e.bounding_box().max.Z - bb.max.Z) <= tol]
    if selector == "bottom_z":
        tol = float(param.get("tol_mm", 0.25))
        return [e for e in edges if abs(e.bounding_box().min.Z - bb.min.Z) <= tol and abs(e.bounding_box().max.Z - bb.min.Z) <= tol]
    if selector == "front_x":
        tol = float(param.get("tol_mm", 0.25))
        return [e for e in edges if abs(e.bounding_box().min.X - bb.max.X) <= tol]
    if selector == "rear_x":
        tol = float(param.get("tol_mm", 0.25))
        return [e for e in edges if abs(e.bounding_box().max.X - bb.min.X) <= tol]
    if selector == "length_range":
        lo = float(param.get("min_mm", 0.0))
        hi = float(param.get("max_mm", 1e9))
        return [e for e in edges if lo <= e.length <= hi]
    return edges


def _make_workplane(plane_spec: Union[str, Dict[str, Any]]) -> bd.Plane:
    if isinstance(plane_spec, str):
        mapping = {
            "XY": bd.Plane.XY,
            "YZ": bd.Plane.YZ,
            "XZ": bd.Plane.XZ,
            "TOP": bd.Plane.XY,
            "FRONT": bd.Plane.YZ,
            "RIGHT": bd.Plane.XZ.rotated((0, 0, 180)),
            "LEFT": bd.Plane.XZ,
        }
        return mapping.get(plane_spec.upper(), bd.Plane.XY)
    base_name = str(plane_spec.get("base", "XY")).upper()
    plane = _make_workplane(base_name)
    if "origin_mm" in plane_spec:
        ox, oy, oz = [float(v) for v in plane_spec["origin_mm"]]
        plane = bd.Plane(origin=(ox, oy, oz), x_dir=plane.x_dir, z_dir=plane.z_dir)
    if "offset_mm" in plane_spec:
        plane = plane.offset(float(plane_spec["offset_mm"]))
    if "normal" in plane_spec:
        nx, ny, nz = [float(v) for v in plane_spec["normal"]]
        origin = tuple(float(v) for v in plane_spec.get("origin_mm", (0.0, 0.0, 0.0)))
        plane = bd.Plane(origin=origin, z_dir=(nx, ny, nz))
    return plane


def _make_involute_gear_wire(
    teeth: int,
    module_mm: float,
    pressure_angle_deg: float = 20.0,
) -> bd.Wire:
    """Generate an exact closed 2D involute spur-gear profile wire in millimeters."""
    alpha = math.radians(pressure_angle_deg)
    r_pitch = 0.5 * module_mm * teeth
    r_base = r_pitch * math.cos(alpha)
    r_add = r_pitch + module_mm
    r_ded = max(0.4 * module_mm, r_pitch - 1.25 * module_mm)

    def _inv_angle(r: float) -> float:
        if r <= r_base:
            return 0.0
        phi = math.acos(max(-1.0, min(1.0, r_base / r)))
        return math.tan(phi) - phi

    half_tooth_pitch = (math.pi / (2.0 * teeth)) + (math.tan(alpha) - alpha)
    t_max = math.sqrt(max(0.0, (r_add / r_base) ** 2 - 1.0)) if r_add > r_base else 0.0
    n_flank = 7

    pts: List[Tuple[float, float]] = []
    for k in range(teeth):
        base_ang = (2.0 * math.pi * k) / teeth
        # Left root -> involute flank -> tip -> right involute flank -> right root
        ang_root_l = base_ang - half_tooth_pitch
        pts.append((r_ded * math.cos(ang_root_l), r_ded * math.sin(ang_root_l)))
        for s in range(n_flank + 1):
            t = (t_max * s) / n_flank
            r = r_base * math.hypot(1.0, t)
            theta = base_ang - half_tooth_pitch + _inv_angle(r)
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        for s in range(n_flank, -1, -1):
            t = (t_max * s) / n_flank
            r = r_base * math.hypot(1.0, t)
            theta = base_ang + half_tooth_pitch - _inv_angle(r)
            pts.append((r * math.cos(theta), r * math.sin(theta)))
        ang_root_r = base_ang + half_tooth_pitch
        pts.append((r_ded * math.cos(ang_root_r), r_ded * math.sin(ang_root_r)))

    # Deduplicate adjacent ultra-close vertices
    clean: List[Tuple[float, float]] = []
    for p in pts:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4:
            clean.append(p)
    if len(clean) > 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-4:
        clean.pop()
    return bd.Wire.make_polygon([bd.Vector(x, y, 0.0) for x, y in clean])


def build_part_from_recipe(recipe: Dict[str, Any]) -> bd.Part:
    """Compile a declarative JSON CAD recipe (in millimeters) into an exact OpenCASCADE `bd.Part`."""
    base_spec = recipe["base"]
    btype = base_spec["type"].lower()
    plane = _make_workplane(base_spec.get("plane", "XY"))

    if btype == "box":
        lx, wy, hz = [float(v) for v in base_spec["size_mm"]]
        cx, cy, cz = [float(v) for v in base_spec.get("center_mm", (0.0, 0.0, 0.0))]
        part = bd.Pos(cx, cy, cz) * bd.Box(lx, wy, hz)
    elif btype == "rounded_box":
        lx, wy, hz = [float(v) for v in base_spec["size_mm"]]
        rad = float(base_spec.get("corner_radius_mm", 4.0))
        cx, cy, cz = [float(v) for v in base_spec.get("center_mm", (0.0, 0.0, 0.0))]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XY.offset(cz - hz * 0.5)):
                bd.RectangleRounded(lx, wy, rad)
            bd.extrude(amount=hz)
        part = bd.Pos(cx, cy, 0.0) * bp.part
    elif btype == "cylinder":
        r = float(base_spec["radius_mm"])
        h = float(base_spec["height_mm"])
        cx, cy, cz = [float(v) for v in base_spec.get("center_mm", (0.0, 0.0, 0.0))]
        axis = str(base_spec.get("axis", "Z")).upper()
        cyl = bd.Cylinder(radius=r, height=h)
        if axis == "X":
            cyl = bd.Rot(0, 90, 0) * cyl
        elif axis == "Y":
            cyl = bd.Rot(90, 0, 0) * cyl
        part = bd.Pos(cx, cy, cz) * cyl
    elif btype == "extrude_polygon":
        pts = [tuple(float(c) for c in pt) for pt in base_spec["points_mm"]]
        amount = float(base_spec["amount_mm"])
        both = bool(base_spec.get("both", False))
        corner_r = float(base_spec.get("fillet_2d_mm", 0.0))
        with bd.BuildPart() as bp:
            with bd.BuildSketch(plane) as sk:
                bd.Polygon(*pts, align=None)
                if corner_r > 0:
                    bd.fillet(sk.vertices(), radius=corner_r)
            bd.extrude(amount=amount, both=both)
        part = bp.part
    elif btype == "extrude_svg":
        svg_path = Path(base_spec["svg_path"])
        amount = float(base_spec["amount_mm"])
        both = bool(base_spec.get("both", False))
        faces = bd.import_svg(str(svg_path))
        face_list = [f for f in faces if isinstance(f, bd.Face)]
        if not face_list:
            raise RuntimeError(f"No closed faces imported from SVG: {svg_path}")
        solids = [bd.extrude(plane * f, amount=amount, both=both) for f in face_list]
        part = solids[0]
        for s in solids[1:]:
            part = part + s
    elif btype == "revolve_profile":
        # 2D profile [(r_mm, z_mm), ...] revolved around Z (or X/Y) axis — ideal for wheels, brake rotors, pistons, bezels!
        pts = [tuple(float(c) for c in pt) for pt in base_spec["profile_rz_mm"]]
        angle_deg = float(base_spec.get("angle_deg", 360.0))
        axis_name = str(base_spec.get("axis", "Z")).upper()
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ) as sk:
                bd.Polygon(*pts, align=None)
            bd.revolve(axis=bd.Axis.Z, revolution_arc=angle_deg)
        part = bp.part
        if axis_name == "Y":
            part = bd.Rot(-90, 0, 0) * part
        elif axis_name == "X":
            part = bd.Rot(0, 90, 0) * part
        if "center_mm" in base_spec:
            cx, cy, cz = [float(v) for v in base_spec["center_mm"]]
            part = bd.Pos(cx, cy, cz) * part
    elif btype == "loft_sections":
        # Cross-sectional stations: list of {"plane": ..., "points_mm": [...]} or {"plane": ..., "circle_r_mm": ...}
        ruled = bool(base_spec.get("ruled", False))
        sections = []
        for sec in base_spec["sections"]:
            sec_plane = _make_workplane(sec["plane"])
            with bd.BuildSketch(sec_plane) as sk:
                if "points_mm" in sec:
                    pts = [tuple(float(c) for c in p) for p in sec["points_mm"]]
                    bd.Polygon(*pts, align=None)
                    if sec.get("fillet_2d_mm", 0) > 0:
                        bd.fillet(sk.vertices(), radius=float(sec["fillet_2d_mm"]))
                elif "rect_mm" in sec:
                    rw, rh = [float(v) for v in sec["rect_mm"]]
                    rr = float(sec.get("radius_mm", 0.0))
                    if rr > 0:
                        bd.RectangleRounded(rw, rh, rr)
                    else:
                        bd.Rectangle(rw, rh)
                elif "circle_r_mm" in sec:
                    bd.Circle(float(sec["circle_r_mm"]))
            sections.append(sk.sketch.faces()[0])
        part = bd.loft(sections, ruled=ruled)
    elif btype == "involute_gear":
        # Precision involute spur or helical gear (watches, gearboxes, engines, sprockets, robotics!)
        teeth = int(base_spec["teeth"])
        mod_mm = float(base_spec["module_mm"])
        width_mm = float(base_spec["width_mm"])
        press_deg = float(base_spec.get("pressure_angle_deg", 20.0))
        helix_deg = float(base_spec.get("helix_angle_deg", 0.0))
        bore_r = float(base_spec.get("bore_radius_mm", 0.0))
        hub_r = float(base_spec.get("hub_radius_mm", 0.0))
        hub_h = float(base_spec.get("hub_height_mm", 0.0))
        wire = _make_involute_gear_wire(teeth, mod_mm, press_deg)
        face = bd.Face(wire)
        if abs(helix_deg) > 1e-3:
            r_pitch = 0.5 * mod_mm * teeth
            twist_deg = math.degrees((width_mm * math.tan(math.radians(helix_deg))) / max(1e-3, r_pitch))
            f_bot = bd.Pos(0, 0, -width_mm * 0.5) * face
            f_mid = bd.Rot(0, 0, twist_deg * 0.5) * face
            f_top = bd.Pos(0, 0, width_mm * 0.5) * (bd.Rot(0, 0, twist_deg) * face)
            part = bd.loft([f_bot, f_mid, f_top], ruled=False)
        else:
            part = bd.Pos(0, 0, -width_mm * 0.5) * bd.extrude(face, amount=width_mm)
        if hub_r > 0 and hub_h > width_mm:
            part = part + bd.Cylinder(radius=hub_r, height=hub_h)
        if bore_r > 0:
            part = part - bd.Cylinder(radius=bore_r, height=max(width_mm, hub_h) + 4.0)
        if "center_mm" in base_spec:
            cx, cy, cz = [float(v) for v in base_spec["center_mm"]]
            part = bd.Pos(cx, cy, cz) * part
    elif btype == "helical_spring":
        # True 3D swept helical coil spring (Ohlins suspension shocks, valve springs, mechanical coils!)
        coil_r = float(base_spec["coil_radius_mm"])
        wire_r = float(base_spec["wire_radius_mm"])
        pitch_mm = float(base_spec["pitch_mm"])
        height_mm = float(base_spec["height_mm"])
        helix_edge = bd.Helix(pitch=pitch_mm, height=height_mm, radius=coil_r)
        p0 = helix_edge.position_at(0.0)
        t0 = helix_edge.tangent_at(0.0)
        prof_plane = bd.Plane(origin=p0, z_dir=t0)
        with bd.BuildSketch(prof_plane) as sk:
            bd.Circle(wire_r)
        part = bd.sweep(sk.sketch.faces()[0], path=helix_edge, is_frenet=True)
        if base_spec.get("ground_flat_ends", False):
            trim_h = wire_r * 2.2
            cut_bot = bd.Pos(0, 0, -trim_h * 0.5) * bd.Box(coil_r * 4.0, coil_r * 4.0, trim_h)
            cut_top = bd.Pos(0, 0, height_mm + trim_h * 0.5) * bd.Box(coil_r * 4.0, coil_r * 4.0, trim_h)
            part = part - cut_bot - cut_top
        if "center_mm" in base_spec:
            cx, cy, cz = [float(v) for v in base_spec["center_mm"]]
            part = bd.Pos(cx, cy, cz) * part
    elif btype == "sweep_profile_3d":
        # Sweep a 2D cross-section along a 3D spline/polyline (exhaust headers, roll cages, trellis frames, watercooling tubes, moldings!)
        pts_3d = [tuple(float(c) for c in pt) for pt in base_spec["path_3d_mm"]]
        use_spline = bool(base_spec.get("spline", True))
        corner_r = float(base_spec.get("fillet_path_mm", 0.0))
        with bd.BuildLine() as bl:
            if use_spline and len(pts_3d) >= 3 and corner_r <= 0:
                bd.Spline(*pts_3d)
            elif corner_r > 0 and len(pts_3d) >= 3:
                bd.FilletedPolyline(*pts_3d, radius=corner_r)
            else:
                bd.Polyline(*pts_3d)
        path_wire = bl.wires()[0]
        p0 = path_wire.position_at(0.0)
        t0 = path_wire.tangent_at(0.0)
        prof_plane = bd.Plane(origin=p0, z_dir=t0)
        with bd.BuildSketch(prof_plane) as sk:
            if "pipe_outer_inner_mm" in base_spec:
                ro, ri = [float(v) for v in base_spec["pipe_outer_inner_mm"]]
                bd.Circle(ro)
                if ri > 0:
                    bd.Circle(ri, mode=bd.Mode.SUBTRACT)
            elif "circle_r_mm" in base_spec:
                bd.Circle(float(base_spec["circle_r_mm"]))
            elif "rect_mm" in base_spec:
                rw, rh = [float(v) for v in base_spec["rect_mm"]]
                rr = float(base_spec.get("radius_mm", 0.0))
                if rr > 0:
                    bd.RectangleRounded(rw, rh, rr)
                else:
                    bd.Rectangle(rw, rh)
            elif "points_mm" in base_spec:
                p2 = [tuple(float(c) for c in p) for p in base_spec["points_mm"]]
                bd.Polygon(*p2, align=None)
        part = bd.sweep(sk.sketch.faces()[0], path=path_wire)
    else:
        raise ValueError(f"Unsupported CAD base type: {btype}")

    # Apply sequential boolean / feature / Einkerbung / edge operations
    for op_spec in recipe.get("operations", []):
        op = op_spec["op"].lower()
        op_plane = _make_workplane(op_spec["plane"]) if "plane" in op_spec else bd.Plane.XY

        if op == "pocket_rect":
            w_mm, h_mm = [float(v) for v in op_spec["size_mm"]]
            depth_mm = float(op_spec["depth_mm"])
            rad_mm = float(op_spec.get("corner_radius_mm", 0.0))
            loc_2d = tuple(float(v) for v in op_spec.get("at_2d_mm", (0.0, 0.0)))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(loc_2d):
                    if rad_mm > 0:
                        bd.RectangleRounded(w_mm, h_mm, rad_mm)
                    else:
                        bd.Rectangle(w_mm, h_mm)
            cutter = bd.extrude(sk.sketch, amount=-depth_mm)
            part = part - cutter

        elif op == "pocket_polygon":
            pts = [tuple(float(c) for c in pt) for pt in op_spec["points_mm"]]
            depth_mm = float(op_spec["depth_mm"])
            rad_mm = float(op_spec.get("fillet_2d_mm", 0.0))
            with bd.BuildSketch(op_plane) as sk:
                bd.Polygon(*pts, align=None)
                if rad_mm > 0:
                    bd.fillet(sk.vertices(), radius=rad_mm)
            cutter = bd.extrude(sk.sketch, amount=-depth_mm)
            part = part - cutter

        elif op == "groove_path":
            # Recessed Einkerbung / panel line / seal channel along a 2D polyline or spline on op_plane!
            pts = [tuple(float(c) for c in pt) for pt in op_spec["path_2d_mm"]]
            width_mm = float(op_spec["width_mm"])
            depth_mm = float(op_spec["depth_mm"])
            use_spline = bool(op_spec.get("spline", False))
            with bd.BuildSketch(op_plane) as sk:
                with bd.BuildLine() as ln:
                    if use_spline and len(pts) >= 3:
                        bd.Spline(*pts)
                    else:
                        bd.Polyline(*pts)
                bd.make_face(bd.offset(ln.wires()[0], amount=width_mm * 0.5))
            cutter = bd.extrude(sk.sketch, amount=-depth_mm, both=bool(op_spec.get("through_surface_band", True)))
            part = part - cutter

        elif op == "through_hole":
            r_mm = float(op_spec["radius_mm"])
            depth_mm = float(op_spec.get("depth_mm", 500.0))
            locs = [tuple(float(c) for c in p) for p in op_spec.get("locations_2d_mm", [(0.0, 0.0)])]
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(*locs):
                    bd.Circle(r_mm)
            cutter = bd.extrude(sk.sketch, amount=-depth_mm, both=bool(op_spec.get("both", False)))
            part = part - cutter

        elif op == "counterbore_hole":
            hole_r = float(op_spec["hole_radius_mm"])
            cb_r = float(op_spec["cbore_radius_mm"])
            cb_d = float(op_spec["cbore_depth_mm"])
            total_d = float(op_spec.get("through_depth_mm", 200.0))
            locs = [tuple(float(c) for c in p) for p in op_spec.get("locations_2d_mm", [(0.0, 0.0)])]
            with bd.BuildSketch(op_plane) as sk_cb:
                with bd.Locations(*locs):
                    bd.Circle(cb_r)
            with bd.BuildSketch(op_plane) as sk_thru:
                with bd.Locations(*locs):
                    bd.Circle(hole_r)
            part = part - bd.extrude(sk_cb.sketch, amount=-cb_d) - bd.extrude(sk_thru.sketch, amount=-total_d)

        elif op == "polar_hole_pattern":
            # Ideal for brake rotor drilling patterns, wheel lug bolts, fan grilles, clutch covers!
            count = int(op_spec["count"])
            pcd_r = float(op_spec["pitch_radius_mm"])
            hole_r = float(op_spec["hole_radius_mm"])
            start_deg = float(op_spec.get("start_angle_deg", 0.0))
            depth_mm = float(op_spec.get("depth_mm", 200.0))
            center_2d = tuple(float(v) for v in op_spec.get("center_2d_mm", (0.0, 0.0)))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(center_2d):
                    with bd.PolarLocations(radius=pcd_r, count=count, start_angle=start_deg):
                        bd.Circle(hole_r)
            cutter = bd.extrude(sk.sketch, amount=-depth_mm, both=bool(op_spec.get("both", True)))
            part = part - cutter

        elif op == "grid_slot_vents":
            # Ideal for PC case vents, GPU heatsinks, radiator fins, speaker grilles!
            nx = int(op_spec["cols"])
            ny = int(op_spec["rows"])
            pitch_x, pitch_y = [float(v) for v in op_spec["pitch_mm"]]
            slot_w, slot_h = [float(v) for v in op_spec["slot_size_mm"]]
            rad_mm = min(slot_w, slot_h) * 0.49 if op_spec.get("pill_rounded", True) else 0.0
            depth_mm = float(op_spec.get("depth_mm", 100.0))
            center_2d = tuple(float(v) for v in op_spec.get("center_2d_mm", (0.0, 0.0)))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(center_2d):
                    with bd.GridLocations(pitch_x, pitch_y, nx, ny):
                        if rad_mm > 0:
                            bd.RectangleRounded(slot_w, slot_h, rad_mm)
                        else:
                            bd.Rectangle(slot_w, slot_h)
            part = part - bd.extrude(sk.sketch, amount=-depth_mm, both=bool(op_spec.get("both", False)))

        elif op == "heatsink_fin_stack":
            # Batched single-compound cooling fin cutter or fin adder (GPUs, CPU coolers, VRM blocks, air-cooled cylinders!)
            fin_count = int(op_spec["count"])
            pitch_mm = float(op_spec["pitch_mm"])
            gap_or_thick_mm = float(op_spec["thickness_mm"])
            span_mm = float(op_spec["span_mm"])
            depth_mm = float(op_spec["depth_mm"])
            mode_str = str(op_spec.get("mode", "subtract_channels")).lower()
            center_2d = tuple(float(v) for v in op_spec.get("center_2d_mm", (0.0, 0.0)))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(center_2d):
                    with bd.GridLocations(pitch_mm, 0.0, fin_count, 1):
                        bd.Rectangle(gap_or_thick_mm, span_mm)
            if mode_str == "add_fins":
                part = part + bd.extrude(sk.sketch, amount=depth_mm)
            else:
                part = part - bd.extrude(sk.sketch, amount=-depth_mm)

        elif op == "hex_honeycomb_grille":
            # Single-sketch staggered hexagonal honeycomb mesh cutter
            cols = int(op_spec["cols"])
            rows = int(op_spec["rows"])
            cell_r = float(op_spec["cell_radius_mm"])
            wall_mm = float(op_spec.get("wall_thickness_mm", 0.8))
            depth_mm = float(op_spec.get("depth_mm", 50.0))
            cx2, cy2 = [float(v) for v in op_spec.get("center_2d_mm", (0.0, 0.0))]
            dx = (math.sqrt(3.0) * cell_r) + wall_mm
            dy = 1.5 * cell_r + wall_mm * 0.866
            locs: List[Tuple[float, float]] = []
            for r_i in range(rows):
                y_off = (r_i - (rows - 1) * 0.5) * dy
                x_shift = (0.5 * dx) if (r_i % 2 == 1) else 0.0
                for c_i in range(cols):
                    x_off = (c_i - (cols - 1) * 0.5) * dx + x_shift
                    locs.append((cx2 + x_off, cy2 + y_off))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(*locs):
                    bd.RegularPolygon(radius=cell_r, side_count=6, rotation=30.0)
            part = part - bd.extrude(sk.sketch, amount=-depth_mm, both=bool(op_spec.get("both", False)))

        elif op in ("emboss_text", "engrave_text"):
            txt = str(op_spec["text"])
            fsize = float(op_spec.get("font_size_mm", 10.0))
            amount = float(op_spec.get("height_mm", 0.8))
            font = str(op_spec.get("font", "Arial"))
            loc_2d = tuple(float(v) for v in op_spec.get("at_2d_mm", (0.0, 0.0)))
            with bd.BuildSketch(op_plane) as sk:
                with bd.Locations(loc_2d):
                    bd.Text(txt, font_size=fsize, font=font)
            solid_txt = bd.extrude(sk.sketch, amount=amount if op == "emboss_text" else -amount)
            part = (part + solid_txt) if op == "emboss_text" else (part - solid_txt)

        elif op == "boolean_add_box":
            lx, wy, hz = [float(v) for v in op_spec["size_mm"]]
            cx, cy, cz = [float(v) for v in op_spec["center_mm"]]
            part = part + (bd.Pos(cx, cy, cz) * bd.Box(lx, wy, hz))

        elif op == "boolean_sub_box":
            lx, wy, hz = [float(v) for v in op_spec["size_mm"]]
            cx, cy, cz = [float(v) for v in op_spec["center_mm"]]
            part = part - (bd.Pos(cx, cy, cz) * bd.Box(lx, wy, hz))

        elif op == "boolean_add_cylinder":
            r = float(op_spec["radius_mm"])
            h = float(op_spec["height_mm"])
            cx, cy, cz = [float(v) for v in op_spec["center_mm"]]
            axis = str(op_spec.get("axis", "Z")).upper()
            cyl = bd.Cylinder(radius=r, height=h)
            if axis == "X":
                cyl = bd.Rot(0, 90, 0) * cyl
            elif axis == "Y":
                cyl = bd.Rot(90, 0, 0) * cyl
            part = part + (bd.Pos(cx, cy, cz) * cyl)

        elif op == "boolean_sub_cylinder":
            r = float(op_spec["radius_mm"])
            h = float(op_spec["height_mm"])
            cx, cy, cz = [float(v) for v in op_spec["center_mm"]]
            axis = str(op_spec.get("axis", "Z")).upper()
            cyl = bd.Cylinder(radius=r, height=h)
            if axis == "X":
                cyl = bd.Rot(0, 90, 0) * cyl
            elif axis == "Y":
                cyl = bd.Rot(90, 0, 0) * cyl
            part = part - (bd.Pos(cx, cy, cz) * cyl)

        elif op == "fillet":
            rad = float(op_spec["radius_mm"])
            sel = str(op_spec.get("edges", "all"))
            target_edges = _select_edges(part, sel, op_spec)
            if target_edges:
                part = bd.fillet(target_edges, radius=rad)

        elif op == "chamfer":
            dist = float(op_spec["length_mm"])
            sel = str(op_spec.get("edges", "all"))
            target_edges = _select_edges(part, sel, op_spec)
            if target_edges:
                part = bd.chamfer(target_edges, length=dist)

        elif op == "shell_hollow":
            thick = float(op_spec["thickness_mm"])
            open_dir = str(op_spec.get("open_face", "bottom_z")).lower()
            faces = list(part.faces())
            bb = part.bounding_box()
            open_faces = []
            if open_dir == "bottom_z":
                open_faces = [f for f in faces if abs(f.center().Z - bb.min.Z) < 0.25]
            elif open_dir == "top_z":
                open_faces = [f for f in faces if abs(f.center().Z - bb.max.Z) < 0.25]
            elif open_dir == "rear_x":
                open_faces = [f for f in faces if abs(f.center().X - bb.min.X) < 0.25]
            elif open_dir == "front_x":
                open_faces = [f for f in faces if abs(f.center().X - bb.max.X) < 0.25]
            part = bd.offset(part, amount=-abs(thick), openings=open_faces if open_faces else None)
        else:
            raise ValueError(f"Unsupported CAD recipe operation: {op}")

    if "transform" in recipe:
        tr = recipe["transform"]
        if "rotate_deg" in tr:
            rx, ry, rz = [float(v) for v in tr["rotate_deg"]]
            part = bd.Rot(rx, ry, rz) * part
        if "translate_mm" in tr:
            tx, ty, tz = [float(v) for v in tr["translate_mm"]]
            part = bd.Pos(tx, ty, tz) * part

    return part


def make_gordon_surface_shell(
    profiles_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    guides_xyz_mm: Sequence[Sequence[Tuple[float, float, float]]],
    thickness_mm: float = 2.8,
) -> bd.Part:
    """Build an automotive/aerodynamic Class-A B-spline Gordon surface from intersecting profile & guide curves."""
    prof_edges = [bd.Spline(*[tuple(float(c) for c in p) for p in curve]) for curve in profiles_xyz_mm]
    guide_edges = [bd.Spline(*[tuple(float(c) for c in p) for p in curve]) for curve in guides_xyz_mm]
    face = bd.Face.gordon_surface(profiles=prof_edges, guides=guide_edges)
    return bd.thicken(face, amount=thickness_mm)


def export_brep_to_metric_meshes(
    part: Union[bd.Part, bd.Compound],
    out_dir: Path,
    part_name: str,
    linear_deflection_mm: float = 0.05,
    angular_deflection_rad: float = 0.12,
    export_step_file: bool = True,
) -> Dict[str, Any]:
    """Export an OpenCASCADE B-Rep solid authored in millimeters into:
    - `<part_name>.step` (exact B-Rep in mm)
    - `<part_name>_m.stl` (tessellated at native mm precision so OpenCASCADE produces ZERO degenerate faces,
      then vertex-scaled in float64 by 0.001 into exact Blender meters: `+X fwd, +Y left, +Z up`!)
    - `<part_name>_m.glb` (glTF 2.0 binary in meters, Y-up mapped so Blender & Godot glTF importers land at exact
      `(+X, +Y, +Z)` coordinates with `1 unit = 1.000 meter`!)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    step_path = out_dir / f"{part_name}.step"
    if export_step_file:
        bd.export_step(part, str(step_path))

    # IMPORTANT: Tessellate at native millimeter scale inside OpenCASCADE (where Precision::Confusion = 1e-7 mm
    # avoids collapsing sub-millimeter chamfers/grooves into zero-area triangles!), then scale vertices 0.001x!
    raw_mm_stl = out_dir / f"_{part_name}_raw_mm.stl"
    bd.export_stl(
        part,
        str(raw_mm_stl),
        tolerance=max(0.005, linear_deflection_mm),
        angular_tolerance=angular_deflection_rad,
    )
    tm = trimesh.load_mesh(str(raw_mm_stl), process=True)
    raw_mm_stl.unlink(missing_ok=True)
    tm.update_faces(tm.nondegenerate_faces())
    tm.merge_vertices()

    # Scale float64 vertices from millimeters -> meters (0.001) preserving (+X fwd, +Y left, +Z up)
    tm.apply_scale(0.001)
    stl_path = out_dir / f"{part_name}_m.stl"
    tm.export(str(stl_path))

    # For glTF 2.0 (which is Y-up: x_gltf = x, y_gltf = z, z_gltf = -y), rotate Rx(-90 deg) before GLB export
    tm_yup = tm.copy()
    rot_x_neg90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Wait: Rx(-90 deg) maps (x, y, z) -> (x, z, -y): row1=[0,0,1], row2=[0,-1,0], det = +1!
    tm_yup.apply_transform(rot_x_neg90)
    glb_path = out_dir / f"{part_name}_m.glb"
    tm_yup.export(str(glb_path))

    size_m = tm.bounds[1] - tm.bounds[0]
    report = {
        "part_name": part_name,
        "authoring_units": "mm",
        "exported_mesh_units": "meters",
        "bbox_mm": {
            "min": [round(float(v) * 1000.0, 3) for v in tm.bounds[0]],
            "max": [round(float(v) * 1000.0, 3) for v in tm.bounds[1]],
            "size": [round(float(v) * 1000.0, 3) for v in size_m],
        },
        "cad_volume_mm3": round(float(getattr(part, "volume", 0.0)), 3),
        "mesh_stats": {
            "vertices": int(len(tm.vertices)),
            "triangles": int(len(tm.faces)),
            "is_watertight": bool(tm.is_watertight),
            "is_winding_consistent": bool(tm.is_winding_consistent),
        },
        "files": {
            "step_mm": str(step_path.resolve()) if export_step_file else None,
            "stl_meters": str(stl_path.resolve()),
            "glb_meters": str(glb_path.resolve()),
            "glb_sha256": sha256_file(glb_path),
        },
    }
    (out_dir / f"{part_name}_cad_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile declarative JSON CAD recipes or Python build123d parts to STEP + metric GLB/STL.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("recipe", help="Build a precision B-Rep CAD part from a JSON recipe file")
    p_rec.add_argument("--recipe-json", required=True)
    p_rec.add_argument("--out-dir", required=True)
    p_rec.add_argument("--name", default=None)
    p_rec.add_argument("--deflection-mm", type=float, default=0.05)

    args = parser.parse_args()
    if args.cmd == "recipe":
        recipe_path = Path(args.recipe_json)
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        name = args.name or recipe.get("part_name") or recipe_path.stem
        part = build_part_from_recipe(recipe)
        res = export_brep_to_metric_meshes(
            part,
            Path(args.out_dir),
            part_name=name,
            linear_deflection_mm=args.deflection_mm,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
