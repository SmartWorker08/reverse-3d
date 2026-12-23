# Blender 5.x/4.x to Godot 4.x Metric Coordinate, PBR & Real-Time Pipeline

A 1:1 reverse-engineered model is only complete when it renders accurately in **both** offline path-tracing (**Blender Cycles**) and real-time interactive PBR (**Godot 4 Showroom**), from a single self-contained `.glb` exported directly from the `.blend` master.

---

## 1. Strict Coordinate, Scale & Hierarchy Contract

| Property | Blender Master (`.blend`) | CAD Helper (`build123d`) | Exported `.glb` & Godot 4 (`Node3D`) |
|---|---|---|---|
| **Authoring Math** | Millimeters (`mm * 0.001`) | Millimeters (`mm`) | Meters (`1.0 unit = 1.000 m`) |
| **Stored Scene Units** | `METRIC`, `scale_length = 1.0` (`1u = 1m`) | Scaled `0.001x` on mesh export | Meters (`1.0 unit = 1.000 m`) |
| **Forward Axis** | **`+X`** | **`+X`** | **`+X`** |
| **Left Axis** | **`+Y`** | **`+Y`** | **`-Z`** (automatic glTF `+Y Up` conversion) |
| **Up Axis** | **`+Z`** | **`+Z`** | **`+Y`** (automatic glTF `+Y Up` conversion) |
| **Ground Plane** | `Z = 0.000 m` | `Z = 0.0 mm` | `Y = 0.000 m` |

### Critical Transport Rules
1. **Never Double-Convert Axes**: Author in Blender `+X fwd, +Y left, +Z up` and export glTF with `export_yup=True` (handled automatically by `kit.export_blend_and_glb` and `cad_kernel_helper.export_brep_to_metric_meshes`). Never manually rotate the root by 90° before `.glb` export.
2. **Zero Negative Scales**: Mirrored left/right components must have clean positive scale `(1, 1, 1)` and outward-pointing face normals (`bmesh.ops.recalc_face_normals`). Negative scale matrices flip backface culling in Godot 4!
3. **Avoid Reserved Godot Import Suffixes**: Never end object names with `-col`, `-colonly`, `-convcol`, `-lod1`, or `-noimp`, or Godot's scene importer will convert visible geometry into invisible physics colliders or strip them!
4. **Separate Editable Parts in Named Collections**: Group parts logically (`01 • Chassis`, `02 • Powertrain`, `03 • Bodywork`, `04 • Running Gear`, `05 • Cockpit & Optics`, `06 • Harness & Lines`), keeping studio lights/floors/cutters inside `90 • Studio / not exported`.

---

## 2. Godot 4 Zero-Loss GLB Quality Configuration

By default, game engines compress vertex positions into 16-bit/octahedral formats, generate aggressive LODs that collapse thin grooves (*Einkerbungen*), and compress normal maps with noticeable block artifacts.
`godot_showroom_harness.py` configures import settings in `project.godot`:

```ini
[importer_defaults]
scene={
"gltf/embedded_image_handling": 3,
"meshes/force_disable_compression": true,
"meshes/generate_lods": false
}

[rendering]
mesh_lod/lod_change/threshold_pixels=0.0
anti_aliasing/quality/msaa_3d=2
```

---

## 3. Running Headless Checks vs. Real-GPU Captures in Godot 4

- **Technical Import & Instantiation Check (`--headless`)**:
  ```bash
  python scripts/godot_showroom_harness.py scaffold --project-dir showroom --glbs output/model.glb
  python scripts/godot_showroom_harness.py check --project-dir showroom --out-dir checks/godot
  ```
  *Note:* `--headless` uses Godot's `Dummy` rendering driver—it validates zero import errors, mesh counts, triangle counts, materials, and AABB span, **but cannot render optical GPU pixels**.
- **Optical Real-GPU Multi-Angle PNG + 360° MP4 Turntable Capture (`capture`)**:
  ```bash
  python scripts/godot_showroom_harness.py capture --project-dir showroom --out-dir renders/godot --turntable-frames 72 --fps 30
  ```
  Windows capture uses an off-screen parent window. Capture still requires a graphics context; MP4 encoding needs FFmpeg.
- **Interactive User Inspection**:
  The user can double-click `showroom/Showroom starten.cmd` anytime to orbit (`Left-Drag`), pan (`Right-Drag`), zoom (`Wheel`), toggle camera presets (`1–6`, `U` underside), start the turntable (`Space`), sweep a live grazing strip-light across Einkerbungen & clearcoat (`K`), or toggle the mirror floor (`R`).
