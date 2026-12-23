---
name: reverse-3d
description: >-
  Master-level universal 1:1 3D reverse-engineering workflow and hybrid CAD/Blender/Godot toolkit for
  reconstructing any real-world object, vehicle (motorcycles like Ducati Panigale V4S, supercars),
  PC/electronics/internals ("Innenleben"), watch/mechanism, single photo, multi-object video, or entire 3D
  room/scene into a clean, human-editable metric 3D model (.blend + .glb + .step + interactive Godot 4
  showroom & 360° MP4 turntable). Combines total-internet + YouTube 4K teardown harvesting, single-photo
  vanishing-point/cross-ratio/homography & multi-view SfM metrology, OpenCASCADE/build123d B-Rep CAD +
  Blender Class-A guide-mesh/Sub-D/stitching/chain/weld surfacing, 9 studio & diagnostic render passes,
  deterministic non-visual math proofs (engineered for both frontier VLMs and open-source LLMs like DeepSeek
  and Qwen), and an unbounded closed-loop Dual Independent Verifier system (Verifier A + Verifier B).
---

# Reverse-3D — Master Universal 1:1 3D Reverse-Engineering Playbook

Use this workflow to reconstruct objects, mechanisms, internal assemblies or multi-object scenes from measured references. Aim for an editable Blender model and a Godot 4 preview. Treat 1:1, the `<= 1.0 mm` tolerance and visual parity as **review targets**, not guaranteed outcomes. Report uncertain dimensions and request additional evidence where needed.

- **Local MCP server (`reverse-3d-mcp`)**: 26 tools for workspace coordination, measurements, CAD, textures, renders, audits, review and export. Some return inline previews alongside JSON. See [the ecosystem guide](./references/09-ecosystem-supersuite-and-comparison.md).
- **Python scripts (`./scripts/*.py`)**: use command-line tools or import the Blender kit inside Blender. Resolve script and template paths relative to this skill directory, and put project outputs in a separate workspace.
- **Before starting**: agree on the scope, available applications, permitted network access, review process and iteration budget. If the host cannot run independent reviewers, report the review as pending.

---

## 1. Eight Non-Negotiable Master-Modeler Laws

0. **MANDATORY PARALLEL SUBAGENT ORCHESTRATION — ZERO SOLO MONOLITHS & STRICTLY NO `swarm` MODE (USE AS MANY SUBAGENTS AS NEEDED ON FULL FLAGSHIP MODEL!)**
   - **Never build a complex 3D asset solo inside one bloated main conversation!** The Lead Agent acts strictly as **Architect, Board Coordinator, and Integrator**—never writing CAD, organic sculpting, hair grooming, 4K SVBRDF textures, and assembly all by itself.
   - **STRICTLY PARALLEL SUBAGENTS ONLY — NEVER USE `swarm` MODE (NOT EVEN IN ANTIGRAVITY!):**
     - **Antigravity**: Spawn **as many parallel subagents as the asset has distinct subsystems (`4–12+` concurrent specialists — ZERO artificial cap!)** via **`invoke_subagent(TypeName="self", Model="inherit", ...)`** (or specialist plugin subagents with `Model="inherit"`). **DO NOT** invoke the `swarm` tool!
     - **Claude Code / OpenAI Codex**: Launch parallel subagents (`Task`/`Agent`/`spawn_agent`) inheriting your full flagship model.
     - **STRICT ZERO-DOWNGRADE RULE**: Every specialist subagent (Harvesters, CAD Builders, Organic Sculptors, Hair Groomers, Texture/SVBRDF Artists, Assemblers, and Blind Verifiers A & B) MUST run on the **full flagship model** (e.g. **Hydrogen Extra High / Neon Extra High / Opus** via `Model="inherit"`). **NEVER** downgrade any subagent to `flash` or `flash_lite`!
   - **Isolation Contract**: Every parallel builder subagent owns its own `staging/<Role>/` folder, publishes outputs via `workspace_coordinator.py`, and never overwrites another subagent's `.blend` file. See [03-subagent-and-harness-playbook.md](./references/03-subagent-and-harness-playbook.md).
1. **Triage Input Modality & Structural Scope First (Single Object vs. Internals vs. Multi-Object Video/Scene)**
   Follow [07-any-reference-and-full-scenes.md](./references/07-any-reference-and-full-scenes.md):
   - **`SINGLE_HERO_ASSET`**: Decompose into logical sub-assembly collections sharing one `spec_lock.json` and `coordination/sockets.json`.
   - **`HERO_WITH_INTERNALS` (*"Innenleben"* / Cutaways / Openable Machines)**: Harvest concentric teardown layers (`iFixit`, `GamersNexus`, `fccid.io`, repair manuals), organize into hideable/rigged concentric collections (`01 • Exterior` -> `02 • Midframe` -> `03 • Thermal` -> `04 • Main_PCB` -> `05 • Harnesses`), and verify with `--mode exploded`.
   - **`MULTI_OBJECT_SCENE` (Videos or Photos of Whole Rooms, Desks, Garages, Streets)**: **NEVER model 15 room objects in one giant blob!** Initialize a scene workspace (`workspace_coordinator.py init-scene`), model every distinct object **individually at its own local `(0,0,0)`** inside `assets/<asset_id>/`, and assemble the scene with shared-mesh instancing & surface-contact snapping (`workspace_coordinator.py compose-scene`).
2. **Zero Guessing, Total-Internet Ground Truth & Mandatory User Clarification on Unseen Regions**
   Harvest OEM spec tables, 360° turntables, exploded spare-parts manuals, existing 3D/CAD references, and **YouTube 4K walkaround/teardown keyframes** (`harvest_video_frames.py`). When working from a **single perspective photo or casual video**, estimate camera focal length, 3D pose, cross-ratio heights, rectified planar textures, and two-view metric point clouds with [scene_and_photo_metrology.py](./scripts/scene_and_photo_metrology.py) (`reverse3d_photo_and_scene_metrology`). **User-provided photos/video always override generic factory web specs** on modified/custom items. If an internal cavity or non-symmetric backside has **zero** evidence in the user's files and **zero** public teardowns online, **STOP and ask the user**—never hallucinate fake parts! See [01-total-reference-harvesting.md](./references/01-total-reference-harvesting.md).
3. **Lock `spec_lock.json` & Metric Coordinate Contract Before Modeling**
   Copy [spec_lock.template.json](./templates/spec_lock.template.json) to `spec_lock.json`.
   - **Authoring units**: millimeters (`mm`). **Stored Blender / GLB / Godot units**: meters (`1.0 = 1000 mm`).
   - **Axes**: `+X` forward, `+Y` left, `+Z` up, `Z = 0` ground plane. Documented dimensions must pass within **`<= 1.0 mm`**.
4. **Route Every Part to the Optimal Geometry Kernel**
   - **`KERNEL_CAD` (`build123d` / OpenCASCADE via [cad_kernel_helper.py](./scripts/cad_kernel_helper.py) or `reverse3d_build_cad_part`)**: CNC housings, frames, engines, brake rotors, wheels, I/O ports, `involute_gear` gear trains, `helical_spring` coils, `sweep_profile_3d` pipes/moldings, `heatsink_fin_stack`, and `hex_honeycomb_grille`.
   - **`KERNEL_CLASS_A` & `KERNEL_SUBD_DETAIL` ([blender_class_a_kit.py](./scripts/blender_class_a_kit.py))**: Master Guide-Mesh + `SHRINKWRAP` + `DATA_TRANSFER` + `WEIGHTED_NORMAL` for compound bodywork; `build_subd_ergonomic_cage` for seats/ergonomics; `create_stitched_seam` for 3D upholstery thread; `create_tig_weld_bead` for frame/exhaust welds; `create_roller_chain` for drive chains; `build_optical_lens_assembly` for thick `IOR=1.49` refractive headlights/glass; `place_shared_instances` for instanced fasteners/PCB SMDs/props.
   - **`KERNEL_CURVE_RIG` (`route_port_to_port_line` / `route_corrugated_or_braided_line` + `M50_*` pivots)**: Port-seated hoses, harnesses, bellows, and interactive joints.
   See [02-hybrid-3d-cad-tricks.md](./references/02-hybrid-3d-cad-tricks.md) and [08-master-modeler-techniques-and-blend-hygiene.md](./references/08-master-modeler-techniques-and-blend-hygiene.md).
5. **Human-Editable Pro-Modeler `.blend` Craftsmanship & Real 3D *Einkerbungen***
   Every `.blend` MUST be clean for human 3D artists: quad-converted CAD faces (`convert_to_clean_quads=True`), centered per-part local mechanical origins (`center_local_origin=True`), live unapplied modifiers in `.blend` (with temporary n-gon triangulation applied ONLY during `.glb` export so Godot 4 gets spotless MikkTSpace tangents!), semantic numbered collections & PascalCase names (zero `Cube.001`/`Material.001`), and real 3D physical *Einkerbungen* (never flat painted lines).
6. **Master Studio Photography Passes (9 Modes) + Deterministic Visual & Non-Visual Proofs**
   Render with [gpu_render_studio.py](./scripts/gpu_render_studio.py) across `product_hero` (negative-fill flags so mirror-gloss black inlays stay deep `#141416` black while metallic finishes pop!), `standard`, `grazing` (*Streiflicht*), `zebra_tunnel` (Class-A light ribs), `clay`, `wireframe_clay` (topology & part separation), `exploded` (*"Innenleben"*), `mirror`, and `custom` PnP/macro cameras. Run [visual_diff.py](./scripts/visual_diff.py) AND [non_visual_metrics.py](./scripts/non_visual_metrics.py) (`slice-vs-lut`, `probe-grooves`, `texture-audit`).
7. **Godot 4 Real-Time Showroom & Unbounded Closed-Loop Dual Independent Verifiers in Full Neon Mode**
   The builder **never** approves its own model. Stage in **Godot 4** ([godot_showroom_harness.py](./scripts/godot_showroom_harness.py) stills + 360° `.mp4` turntable), freeze copies with SHA-256 hashes ([verify_gate.py](./scripts/verify_gate.py)), and spawn **TWO blind independent sub-agents (`Verifier A` + `Verifier B`) at full flagship / Neon Mode (`Model="inherit"`)**, iterating `r01 -> r02 -> ...` until unanimous `overall_result == "PASS"` in `06_reconcile.json`.

---

## 2. Step-by-Step Execution Workflow (`PoC-0` to `PoC-4`)

Follow [03-subagent-and-harness-playbook.md](./references/03-subagent-and-harness-playbook.md):

### Step 0 — Preflight, Self-Learning Recall, Local Library Check & Workspace Initialization
```bash
python scripts/env_discovery.py
# MANDATORY: Recall self-evolved PC lessons, verified material calibrations & reusable ~/.reverse3d_library/ assets!
python scripts/library_and_learning_engine.py recall-lessons --query "<target & materials>" --project-dir <dir>
# Single asset (with or without internals):
python scripts/workspace_coordinator.py init --project-dir <dir> --asset-id <id> --display-name "<Name>"
# OR Multi-object video/photo scene (scaffolds isolated assets/<id>/ sub-projects):
python scripts/workspace_coordinator.py init-scene --scene-dir <dir> --scene-id <id> --display-name "<Scene>"
```
*(After any user correction or solved defect, log it immediately via `library_and_learning_engine.py record-lesson`; `verify_gate.py reconcile` also auto-learns from every failed Verifier A/B revision! See [12-free-asset-libraries-and-self-learning.md](./references/12-free-asset-libraries-and-self-learning.md).)*

### Step 1 (`PoC-0`) — SUBAGENT DISPATCH: Reference Harvester & Metrology Specialist(s) -> `spec_lock.json`
**MANDATORY:** Delegate harvesting, video keyframe extraction, color swatching, and orthographic/single-photo metrology to dedicated Harvester subagent(s) (`invoke_subagent(TypeName="self", Model="inherit")` — NEVER `swarm` mode!) — do NOT bloat the coordinator context with raw scraping!
1. **Web, Teardown & YouTube 4K Keyframe Harvest**:
   ```bash
   python scripts/harvest_web_refs.py scrape --page-url "<url>" --out-dir references/web
   python scripts/harvest_web_refs.py swatch --image references/web/hero.jpg --crop <X> <Y> <W> <H>
   python scripts/harvest_video_frames.py search --query "<Target> 4K walkaround teardown internals"
   python scripts/harvest_video_frames.py harvest --source "<video_url_or_mp4>" --out-dir references/video --max-frames 20
   ```
2. **Orthographic OR Perspective / Single-Photo / Video Metrology**:
   - Orthographic views: `python scripts/calibrate_and_contour.py ortho-profile ...` -> `silhouette_mm.svg` + `profile_lut.json` + `calibrated_ruler_overlay.png`.
   - Single perspective photo / room / angled PCB or facade:
     ```bash
     python scripts/scene_and_photo_metrology.py single-photo-vp --config-json vp_cfg.json
     python scripts/scene_and_photo_metrology.py cross-ratio-measure --config-json cr_cfg.json
     python scripts/scene_and_photo_metrology.py rectify-plane --image photo.jpg --out-dir references/rectified --corners ... --width-mm W --height-mm H
     python scripts/scene_and_photo_metrology.py multiview-triangulate --image-a f1.png --image-b f2.png --out-dir references/sfm
     python scripts/scene_and_photo_metrology.py lighting-probe --image photo.jpg
     ```
3. **Clarify Any Unseen Non-Symmetric Internals/Backsides**, then lock `spec_lock.json` (and `scene_manifest.json` for scenes).

### Step 2 (`PoC-1` & `PoC-2`) — PARALLEL SUBAGENT FAN-OUT: Spawn Specialist Builders (`3–10+` Concurrent Full-Flagship Subagents!)
**HARD RULE — ZERO SOLO BUILDING & NO `swarm` MODE:** Immediately fan out **as many parallel specialist subagents as the target has distinct subsystems** via parallel **`invoke_subagent(TypeName="self", Model="inherit")`** calls (always full flagship e.g. **Hydrogen Extra High / Neon Extra High**, NEVER `flash`, NEVER `swarm` mode!), giving each specialist its own isolated `staging/<Role>/` folder (e.g., separate CAD sub-assemblies, dedicated Organic Head/Eyes sculptor, dedicated Hair-Curves Groomer, dedicated seamless 4K SVBRDF/Skin Texture Artist, dedicated Cables/Hardware builder; or 1 dedicated subagent per object in multi-object scenes!):
- Build precision mechanical/CNC/gear/spring/fin parts via `cad_kernel_helper.py` (`reverse3d_build_cad_part`).
- Generate 2K/4K decals, laser-etched icons, OLED/TFT screens, radial tire sidewalls, and seamless PBR tiles via [texture_pipeline.py](./scripts/texture_pipeline.py) (`reverse3d_generate_textures`).
- Assemble in Blender via `blender_class_a_kit as kit` (using `blender_daemon.py` for live iteration), keeping quad-clean meshes, centered per-part local origins, shared instances, and live non-destructive modifiers.

- **Reuse & Free Open-Internet Libraries + Custom Material Remixing (`library_and_learning_engine.py`)**:
  - Check `~/.reverse3d_library/` FIRST before building generic textures or secondary/standard 3D parts from scratch.
  - Freely search & download strictly **free** PBR textures & 3D models from **ambientCG**, **Poly Haven**, and public open-web URLs (`reverse3d_asset_library` — check reuse rights and attribution requirements; never purchase paid assets), auto-save everything into `~/.reverse3d_library/` for permanent reuse, and custom-edit downloaded textures (`remix-material`: tint, roughness/shininess, normal strength, glTF ORM) so they match the reference 1:1!
- **1:1 Photo-to-PBR SVBRDF, Camera-Projection UV Baking & Ultra-Realistic Human Faces**:
  - Extract photo-matched delighted `BaseColor`, specular-lobe calibrated `Roughness`, Frankot-Chellappa Poisson 16-bit `Height`/OpenGL `Normal`/`AO` & glTF `ORM` directly from real surface photos via `pbr_svbrdf_extractor.py` (`reverse3d_extract_photo_pbr`), or camera-project photo pixels 1:1 onto 3D UVs (`project-bake`).
  - For **photorealistic humans, faces, skin & organic digital doubles**, use `organic_human_and_sculpt_kit.py` (`reverse3d_human_and_organic_rig` — `RANDOM_WALK_SKIN` hemoglobin SSS, dual-lobe sebum coat + Vellus peach-fuzz sheen, `Ø24 mm` 3-shell `IOR=1.376` refractive eyes, `Principled Hair BSDF`, and MICA/DECA/FLAME/MPFB2/Hunyuan3D metric scan bridge). See [11-photoreal-pbr-svbrdf-and-human-faces.md](./references/11-photoreal-pbr-svbrdf-and-human-faces.md).
- **Mandatory Realistic HDRI Environment & Mathematical Texture Verification**:
  - Never sign off textures solely under flat grey studio light! Render `lookdev_hdri` under real 32-bit linear CC0 Poly Haven HDRIs (`studio_neutral`, `outdoor_daylight`, `indoor_loft`) with **18% Mid-Grey Sphere + 96% Chrome Mirror Sphere + 24-Patch Macbeth ColorChecker** AND run `realistic_env_and_texture_verifier.py verify-texture` (`CIEDE2000`, Specular Shininess Lobe, 2D Radial FFT Micro-Texture Spectrum & Structure-Tensor Grain Anisotropy!).

### Step 3 (`PoC-3`) — Master Export, Technical/Hygiene Audit, Non-Visual Proofs & Multi-Pass Studio Renders
1. Export human-editable `.blend` + tangent-clean `.glb` (`kit.export_blend_and_glb`, or `workspace_coordinator.py compose-scene` for multi-object scenes).
2. Run `mesh_and_rig_audit.py` (`<= 1.0 mm` dimensions, manifoldness, quad ratio & semantic naming hygiene, BVH clash matrix, port seating, `M50_*` rig) + `non_visual_metrics.py` (`slice-vs-lut`, `probe-grooves`, `texture-audit`).
3. Render `product_hero`, `standard`, `grazing`, `clay`, `wireframe_clay` (plus `zebra_tunnel` for curved bodywork, `exploded` for internals, `mirror` for undersides, and `custom` matched cameras) via `gpu_render_studio.py`.
4. Run `visual_diff.py` (ensuring orthographic `width_at_target_mm >= max(span_w, span_h * res_x / res_y) * 1.18` or exact perspective `lens_mm` match!) and fix all `top_defect_clusters` before freezing.

### Step 4 (`PoC-4`) — Godot 4 Interactive Showroom, Freeze & Unbounded Closed-Loop Dual Verifiers
1. Scaffold, check & capture real-GPU stills + 360° MP4 turntable via `godot_showroom_harness.py` (see [05-blender-to-godot-pipeline.md](./references/05-blender-to-godot-pipeline.md)).
2. Freeze SHA-256 revision (`verify_gate.py freeze`).
3. Spawn **TWO blind independent subagents (`Verifier A` + `Verifier B`) at full flagship model (`invoke_subagent(TypeName="self", Model="inherit")` — e.g. Hydrogen Extra High / Neon Extra High, NEVER `swarm` mode!)** per [04-dual-independent-verifiers.md](./references/04-dual-independent-verifiers.md). Reconcile via `verify_gate.py reconcile`, spawning targeted specialist fixer subagents across new frozen revisions (`r02`, `r03`, ...) until unanimous `overall_result == "PASS"`.

### Step 5 — Target-Domain Production Modes (`Game-Dev`, `3D-Print`, `VFX Clean-Quad`, `CAD`, `Web/AR`)
Compile the verified 1:1 asset into specialized industry deliverables via `domain_export_profiles.py` (`reverse3d_export_domain_profile` — see [10-domain-modes-gamedev-3dprint-cad-vfx.md](./references/10-domain-modes-gamedev-3dprint-cad-vfx.md)):
- **`vfx_clean_topology`**: Eliminates CAD Boolean spiderweb triangle fans on flat faces via coplanar dissolve + orthogonal Quad-Grid bisection (`--grid-step-mm 8.0`) for clean artist-editable Blender wireframes.
- **`game_dev`**: Multi-tier `LOD0`/`LOD1`/`LOD2` `.glb` chain + `UCX_*`/`-colonly` convex-hull physics colliders + `UV2_Lightmap` GI channel + VRAM/draw-call budget report for Unreal 5, Unity, and Godot 4.
- **`3d_print`**: Slicer printability gate (watertightness, raycast wall-thickness in mm vs FDM `0.8 mm` / SLA `0.4 mm`, `> 45°` overhang %, PLA/Resin gram estimates), scale presets (`1:1`, `1:10`, `1:18`), and native-mm multi-body `.3mf` + per-part binary `.stl`.
- **`cad_engineering`**: Use an existing `.step` file for OpenCASCADE HLR 3-View & Isometric `SVG`/`DXF` technical drawings + volume/mass/CoG.
- **`web_ar`**: Request Draco compression for `.glb` and generate a CDN-backed HTML5 Three.js WebGL PBR Studio Inspector (`index.html`).

---

## 3. Open-Source & Cost-Efficient LLM Playbook (DeepSeek / Qwen / Llama / Flash)

1. Call `reverse3d_list_material_presets()` first and use **Declarative JSON CAD Recipes** (`reverse3d_build_cad_part`) + `blender_class_a_kit.py` high-level builders rather than raw vertex-index loops.
2. Always generate `calibrated_ruler_overlay.png` / `rectified_ruler_overlay.png` and `profile_lut.json` so coordinates are read directly from millimeter grids.
3. Combine `visual_diff.py` (`world_bounds_mm` defect boxes) with deterministic **non-visual proofs** (`non_visual_metrics.py`: `slice-vs-lut`, `probe-grooves`, `texture-audit`) to check dimensions and sampled groove depths against evidence. Record the tolerance and coverage of each check. See [06-textures-nonvisual-and-coordination.md](./references/06-textures-nonvisual-and-coordination.md).
