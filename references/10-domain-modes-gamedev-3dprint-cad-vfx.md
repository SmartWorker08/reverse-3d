# 10 • Target-Domain Production Modes (`Game-Dev`, `3D-Print`, `VFX Clean-Quad`, `CAD Engineering`, `Web/AR`)

A single 1:1 Reverse-3D reconstruction (`sources/<asset>.blend` + `output/<asset>.glb` + `staging/*/*.step`) can be compiled into **5 industry-specific production packages** via `domain_export_profiles.py` (or MCP tool `reverse3d_export_domain_profile`).

---

## 1. Mode Summary Matrix

| Domain Profile (`--profile`) | Target Users & Engines | Generated Deliverables & Automated Gates |
| :--- | :--- | :--- |
| **`vfx_clean_topology`** | Blender / Maya Hard-Surface Artists, Sub-D & Clean Wireframe | Dissolves CAD Boolean "spiderweb" triangle fans on flat planar decks (`angle_limit = 0.12°`, preserving sharp/fillet/material seams) and slices large planar plates into a **ruler-straight orthogonal Quad Grid (`--grid-step-mm 8.0`)**. Outputs `<asset>_clean_quadgrid.blend` + `.glb`. |
| **`game_dev`** | Unreal Engine 5, Unity HDRP/URP, Godot 4.x | Multi-tier **`LOD0` (`100%`), `LOD1` (`~42%`), `LOD2` (`~18%`)** `.glb` chain with MikkTSpace tangents & `_ORM.png` textures; tight **Convex-Hull Physics Colliders (`UCX_<Part>` / `-colonly`)**; secondary **`UV2_Lightmap`** GI UV channel; draw-call & VRAM telemetry (`game_dev_report.json`). |
| **`3d_print`** | Bambu Studio, PrusaSlicer, OrcaSlicer, Cura, Lychee (FDM / SLA / SLS) | Converts meters to **native slicer millimeters (`1.0 = 1 mm`)** with exact scale ratio (`--scale 1:1`, `1:10`, `1:18`, `1:24`); audits **100% manifold watertightness**, **inward-raycast wall thickness (`mm`)** vs nozzle/resin limits (`0.8 mm` FDM / `0.4 mm` SLA), **`> 45°` overhang %**, and PLA/Resin gram estimates; exports **Multi-Body AMS/MMU `.3mf`** + per-part binary **`.stl`**. |
| **`cad_engineering`** | SolidWorks, Fusion 360, FreeCAD, CATIA, CNC / Sheet-Metal | From existing STEP solids: OpenCASCADE Hidden-Line-Removal **3-View + Isometric Technical Drawings (`SVG` + `DXF`)**, physical volume (`cm³`), mass (`g` across 12 engineering alloys/polymers), and Center of Gravity (`mm`). |
| **`web_ar`** | E-Commerce, Three.js, `<model-viewer>`, WebXR / AR | Downscales oversized textures (`1K`) + applies **Draco level-6 mesh compression** for mobile/web loading, bundled with a CDN-backed **HTML5 Three.js PBR Studio Inspector (`index.html`)**. |

---

## 2. CLI & MCP Invocation Examples

```bash
# 1. Eliminate CAD Boolean spiderwebs -> clean human-editable orthogonal Quad-Grid .blend:
python scripts/domain_export_profiles.py --profile vfx_clean_topology \
  --blend sources/asset.blend --grid-step-mm 8.0 --out-dir exports/vfx_clean_topology

# 2. Unreal / Unity / Godot Game-Dev Pack (LOD0/1/2 + UCX Physics Colliders + UV2 Lightmap):
python scripts/domain_export_profiles.py --profile game_dev \
  --blend sources/asset.blend --out-dir exports/game_dev

# 3. 3D-Printing Slicer Package (FDM/SLA wall-thickness & overhang check + native-mm 3MF & per-part STLs):
python scripts/domain_export_profiles.py --profile 3d_print \
  --glb output/asset.glb --printer-process fdm --scale 1:1 --out-dir exports/3d_print

# 4. Mechanical CAD & ISO 3-View SVG/DXF Blueprints:
python scripts/domain_export_profiles.py --profile cad_engineering \
  --step staging/cad/part.step --material aluminum_6061 --out-dir exports/cad_engineering

# 5. Draco-Compressed Web/AR GLB + Standalone Three.js WebGL Studio Viewer:
python scripts/domain_export_profiles.py --profile web_ar \
  --blend sources/asset.blend --out-dir exports/web_ar
```

---

## 3. When to Trigger Automatically

- Whenever a user mentions **Unreal, Unity, Godot game optimization, FPS/VRAM budget, LODs, or Colliders** -> run `profile="game_dev"`.
- Whenever a user mentions **3D printing, Bambu, Prusa, STL, 3MF, resin/filament, scale model (`1:10`, `1:18`), or CNC/manufacturing** -> run `profile="3d_print"` (and `cad_engineering` when `.step`/`DXF` drawings are needed).
- Whenever a user asks for **clean Blender wireframe, Sub-D artist handoff, or removing CAD Boolean triangle fans** -> run `profile="vfx_clean_topology"`.
- Whenever a user asks to **embed on a website, Shopify/e-commerce, or mobile AR** -> run `profile="web_ar"`.
