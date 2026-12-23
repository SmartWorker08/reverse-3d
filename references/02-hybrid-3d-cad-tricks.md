# The 7 High-Speed, Token-Efficient 3D & CAD Tricks

Pure vertex-by-vertex polygon scripting in Blender (`bmesh` / raw `(u,v,w)` coordinate arrays) burns massive output tokens, creates self-folding non-manifold meshes, breaks reflections across panel seams, and causes weaker/open-source LLMs to fail on 3D math. Use these **7 Hybrid Tricks** instead.

---

## Trick 1: Kernel Routing (`KERNEL_CAD` vs `KERNEL_CLASS_A` vs `KERNEL_CURVE_RIG`)

Assign every sub-assembly in `spec_lock.json` to the geometry kernel built for its physics:

| Object / Part Archetype | Kernel | Tool / Library | Why It Wins |
|---|---|---|---|
| CNC frames, engine blocks/covers, brake rotors & calipers, forged wheels, gears, PC cases, GPUs, heatsinks, I/O ports, watch cases, brackets, bolts | **`KERNEL_CAD`** | `build123d` / OpenCASCADE (`cad_kernel_helper.py` or MCP `reverse3d_build_cad_part`) | Exact `0.001 mm` watertight B-Rep booleans, variable fillets, chamfers, polar bolt patterns, and `groove_path` Einkerbungen in 15 lines instead of 500 lines of `bmesh`. Exports `.glb` with **analytical B-Rep surface normals**! |
| Aerodynamic motorcycle fairings, fuel tanks, car hoods/fenders/doors, ergonomic mouse/headphone shells | **`KERNEL_CLASS_A`** | `blender_class_a_kit.py` (`build_class_a_guide_surface` + `conform_panel_to_guide`) | Decouples smooth continuous **Master Guide Surface** curvature from individual panel cuts via `SHRINKWRAP (TARGET_PROJECT)` + `DATA_TRANSFER (CUSTOM_NORMAL)` + `WEIGHTED_NORMAL`. Eliminates seam pinching and broken clearcoat reflections! |
| Compound-curved engineering shells from exact intersecting orthogonal curves | **`KERNEL_GORDON`** | `ocp_gordon` (`make_gordon_surface_shell` in `cad_kernel_helper.py`) | Interpolates exact B-spline Gordon surface networks over profile + guide splines and thickens into watertight CAD solids. |
| Brake hoses, coolant pipes, wiring harnesses, exhaust headers, tubular trellis frames | **`KERNEL_CURVE_RIG`** | `blender_class_a_kit.py` (`route_port_to_port_line`) | C2 NURBS tangent routing from `start_xyz_mm` (`start_dir`) through clip waypoints to `end_xyz_mm` (`end_dir`) with automatic hex machined end collars. |

---

## Trick 2: Declarative JSON CAD Recipes (Open-Source & Cost-Efficient LLM Superpower)

When running on DeepSeek, Qwen-Coder, Llama, Flash, or whenever rapid iteration is needed, avoid writing verbose OpenCASCADE Python from scratch. Pass a compact JSON recipe to `cad_kernel_helper.py recipe` (or MCP `reverse3d_build_cad_part`):

```json
{
  "part_name": "front_brake_rotor_330mm",
  "base": {
    "type": "revolve_profile",
    "axis": "Y",
    "profile_rz_mm": [[132.0, -2.5], [165.0, -2.5], [165.0, 2.5], [132.0, 2.5]]
  },
  "operations": [
    {
      "op": "polar_hole_pattern",
      "plane": {"base": "XZ"},
      "count": 36,
      "pitch_radius_mm": 154.0,
      "hole_radius_mm": 2.2,
      "both": true
    },
    {
      "op": "polar_hole_pattern",
      "plane": {"base": "XZ"},
      "count": 36,
      "pitch_radius_mm": 143.0,
      "hole_radius_mm": 2.2,
      "start_angle_deg": 5.0,
      "both": true
    },
    {"op": "chamfer", "edges": "all", "length_mm": 0.35}
  ]
}
```
This recipe describes a chamfered 330 mm rotor with two rings of 36 holes. Inspect the exported mesh report for watertightness.

---

## Trick 3: Automatic Contour-to-SVG & Millimeter Station LUTs (`calibrate_and_contour.py`)

**NEVER** hand-type hundreds of magic pixel numbers into Python scripts. Run `calibrate_and_contour.py ortho-profile` anchored on 2 verified physical landmarks (e.g. rear axle `(-738.5, 299.9)` and front axle `(+738.5, 299.9)` for a `1477 mm` wheelbase):

- Outputs `silhouette_mm.svg` (ready for `extrude_svg` in `build123d`!).
- Outputs `profile_lut.json` (48 stations giving exact `[Z_min_mm, Z_max_mm]` along `X_mm` and `[Y_min_mm, Y_max_mm]` from top/front view). Your Python build script simply reads `profile_lut.json` to drive cross-section stations mathematically!
- Outputs `calibrated_ruler_overlay.png` with a burned-in millimeter coordinate grid so any VLM reads exact millimeter positions directly off the reference photo!

---

## Trick 4: Real 3D Einkerbungen (Grooves, Seams, Vents & Recessed Pockets)

**Hard Rule:** Any physical groove, panel gap, screw recess, vent louver, air intake channel, or stamped rib visible under grazing light MUST be real 3D relief—never a flat painted line!

- **On CAD parts (`KERNEL_CAD`)**: Use `"op": "groove_path"` (2D polyline/spline offset extruded to `-depth_mm`), `"op": "pocket_rect"` / `"pocket_polygon"`, or `"op": "grid_slot_vents"`, followed by a `0.3–0.8 mm` fillet/chamfer so edges catch realistic specular highlights!
- **On Class-A curved shells (`KERNEL_CLASS_A`)**: Build adjacent panels separately on the shared **Master Guide Surface** leaving the exact physical `1.5–2.5 mm` seam gap (backed by a `deep_intake_shadow` dark inner flange/liner so you never see through into empty void!), OR use `cut_einkerbung_boolean(panel, cutter)` before `BEVEL` + `WEIGHTED_NORMAL`.

---

## Trick 5: Live PoC Iteration via Persistent Blender Daemon (`blender_daemon.py`)

For trusted scripts, reuse a Blender process during active modeling. Stop it afterward with `python scripts/blender_daemon.py stop`.
- `reverse3d_blender_daemon(action="exec", file_path="...")` returns every object's world bounding box in **millimeters** + non-manifold edge counts (catching `1000x` meter/mm bugs immediately).
- `reverse3d_blender_daemon(action="preview", preview_out_png="...")` renders a 4-view Workbench MatCap + Cavity contact sheet for shape/proportion PoC checks before launching heavy Cycles raytracing!

---

## Trick 6: Mathematical Visual Diff + World-Millimeter Defect Localization (`visual_diff.py`)

After rendering matched views, run `visual_diff.py` (or MCP `reverse3d_visual_diff`) with `--calibration-lut profile_lut.json`:
- Inspect `silhouette_iou` (target `>= 0.93` on orthographic/matched turntable views before advancing from PoC-1/PoC-2!).
- Read `top_defect_clusters`: each cluster tells you whether it is `MISSING_MODEL_VOLUME`, `EXCESS_MODEL_BULGE`, or `MISSING_INTERNAL_GROOVE_OR_SEAM` **and gives the exact world-space millimeter range** (e.g., `X_mm: [120.5, 245.0], Z_mm: [880.0, 945.0]`). Edit those exact station coordinates rather than guessing!

---

## Trick 7: True 3D Vector Typography & Curvature-Seated Emblems (`create_3d_badge_text` / `emboss_text`)

Low-res texture decals blur under 1:1 macro cameras, and floating flat decal planes suffer 24-bit depth-buffer Z-fighting in Godot 4 at medium distances.
- Model brand wordmarks, model badges, tire sidewall markings, and port labels as **real 3D vector geometry** (`0.35–1.2 mm` thickness with micro-bevel) via `kit.create_3d_badge_text(..., target_surface=panel, surface_offset_mm=0.25)` or CAD `emboss_text` / `engrave_text` / `extrude_svg`!
