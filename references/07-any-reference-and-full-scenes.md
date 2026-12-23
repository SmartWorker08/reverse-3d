# Universal Input Modalities, Video-to-Scene Decomposition, Internals ("Innenleben") & Edge-Case Playbook

Real-world 3D reverse-engineering requests arrive in wildly different forms: a single smartphone snapshot, a raw `.mp4` walkaround video of an entire room or desk setup, a YouTube teardown of internal electronics, an industrial PDF schematic, or a named factory superbike.

Before modeling a single vertex, classify the **Input Modality** and **Structural Scope** using this playbook.

---

## 1. Structural Scope Triage: Single Object vs. Internals vs. Multi-Object Scene

When a user drops a **video, photo set, or prompt**, immediately classify the target into one of three structural scopes:

### Scope 1 — `SINGLE_HERO_ASSET` (One Product, Vehicle, or Cohesive Machine)
*Examples: Apple Mac mini M4, Ducati Panigale V4S, RTX 5090 GPU, Rolex Submariner, Espresso Machine.*
- **Architecture**: One project workspace (`workspace_coordinator.py init`), decomposed into clean **Sub-Assembly Collections** (`01 • Chassis`, `02 • Powertrain`, `03 • Suspension`, `04 • Bodywork`, `05 • Controls_And_IO`) sharing one world coordinate contract (`+X` forward, `+Y` left, `+Z` up, `Z = 0` ground contact) and `coordination/sockets.json`.
- **Output**: One human-editable master `sources/<asset>.blend` + `output/<asset>.glb` + `.step` CAD parts + Godot 4 Showroom.

### Scope 2 — `HERO_WITH_INTERNALS` ("Innenleben" / Openable / Cutaway / Full Interior)
*Examples: "Model the Mac mini WITH its complete internal logic board, blower fan, copper heatsink, and PSU", "PC build with tempered glass showing full GPU/VRM/watercooling", "Car with openable hood & full engine bay".*
- **Concentric Layer Harvesting**:
  1. Search teardown videos (`iFixit`, `GamersNexus`, `JerryRigEverything`, repair channels) via `harvest_video_frames.py` and extract **layer-by-layer disassembly timestamps** (Exterior -> Cover Removed -> Shield/Fan Layer -> Main PCB/Engine Layer -> Base Chassis).
  2. Search regulatory & service sources (`fccid.io` internal teardown photos, OEM service/repair manuals, spare-parts exploded microfiche) via `harvest_web_refs.py`.
  3. Rectify angled PCB / internal plate photos into flat metric blueprints + textures using `scene_and_photo_metrology.py rectify-plane`!
- **Layered Human-Editable Collection Contract**:
  - `01 • Exterior_Enclosure` (rigged with `M50_cover_open` slide/hinge pivot OR clean visibility toggle so humans can open/hide the shell in 1 click!)
  - `02 • Structural_Midframe_And_Shields`
  - `03 • Thermal_Blower_Heatsinks_Pipes`
  - `04 • Main_Logic_Board_And_ICs` (use `place_shared_instances` for repeating SMD capacitors, inductors, RAM chips, PCIe pins, and M2/Torx screws!)
  - `05 • Power_Supply_And_Harnesses` (`route_port_to_port_line` between real PCB headers)
- **Verification**: Always render **`--mode exploded`** (`gpu_render_studio.py --mode exploded`) in addition to `product_hero`, `grazing`, and `wireframe_clay` so both Independent Verifiers inspect every internal layer without exterior occlusion!

### Scope 3 — `MULTI_OBJECT_SCENE` (Video or Photos of a Whole Room, Desk Setup, Garage, Workshop, or Street!)
*Question: "When someone drops a video of a whole scene with 15 objects, do we model everything together in one blob or each object individually?"*
**Golden Rule: ALWAYS model every distinct object INDIVIDUALLY in its own isolated sub-project at local `(0,0,0)`, then compose the master scene with `O(1)` shared instancing!**

Never build 15 different room objects inside one monolithic script. Follow the **4-Stage Modular Video/Scene Pipeline**:

1. **Stage S1 — Video Keyframing & Spatial Metrology**:
   - Extract sharp, blur-filtered keyframes across the video timeline (`harvest_video_frames.py harvest --max-frames 24`). Select:
     - **Wide Establishing Frames** (showing global room/desk layout and relative object positions).
     - **Close-Up Hero Frames** (timestamps where the camera sweeps close to individual objects).
   - Run `scene_and_photo_metrology.py single-photo-vp` on establishing frames to solve **camera focal length (`lens_mm`), camera pose, room walls, and horizon**, plus `cross-ratio-measure` / `multiview-triangulate` to measure exact millimeter sizes and `(X, Y, Z)` positions of every object!
2. **Stage S2 — Scene Manifest & Tier Classification (`workspace_coordinator.py init-scene`)**:
   - Register every visible object via `workspace_coordinator.py register-scene-asset` into three tiers:
     - **`STAGE_SHELL`**: Floor (`Z = 0`), walls, ceiling, windows, doors, baseboards/moldings (`sweep_profile_3d`), desk tabletop (`Z = 730 mm`) — defines support surfaces (`support_surface_z_mm`).
     - **`HERO`**: Focal high-detail objects (e.g., computer, hero vehicle, monitor, espresso machine) — each gets its own standalone `assets/<asset_id>/` sub-project with full `spec_lock.json`, *Einkerbungen*, and 2K/4K textures!
     - **`REPEATED_PROP`**: Any item appearing $2..N$ times (chairs, lamps, speakers, monitors, books, tiles, rack units, trees, street bollards) — modeled **ONCE** at local `(0,0,0)` and placed $N$ times via `placements: [{xyz_mm, rot_deg, support_surface_z_mm}, ...]`.
3. **Stage S3 — Parallel Isolated Per-Asset Modeling**:
   - Spawn parallel Builder sub-agents (in full flagship / Neon Mode), each owning 1–3 standalone `assets/<asset_id>/` sub-projects.
   - Because each asset is centered at its own local `(0, 0, 0)` ground datum (`+X` front, `+Z` up), humans can open and edit `assets/mechanical_keyboard/sources/mechanical_keyboard.blend` cleanly on its own AND reuse it in other projects!
4. **Stage S4 — Master Scene Composition, Support-Snap & Multi-Timestamp Camera Verification**:
   - Run `workspace_coordinator.py compose-scene --scene-dir .` -> imports each built `assets/<id>/output/<id>.glb` once, creates `O(1)` shared-mesh linked instances, snaps every object cleanly onto its `support_surface_z_mm` (zero floating props, zero floor clipping!), and exports `sources/<scene>.blend` + `output/<scene>.glb`.
   - Probe reference lighting (`scene_and_photo_metrology.py lighting-probe`), render through the **exact solved video keyframe perspective cameras** (`gpu_render_studio.py --mode custom`), run `visual_diff.py` against 3+ video timestamps, stage the walkable scene in **Godot 4**, and run Dual Independent Verifiers!

---

## 2. Input-Modality Routing & Edge-Case Rules (All 7 Tricky Cases)

### Case 1: Only ONE Single Uncalibrated Perspective Photo Exists
- Do **NOT** eyeball proportions!
- Run `scene_and_photo_metrology.py single-photo-vp` on 2 or 3 sets of parallel orthogonal scene edges (`X`, `Y`, `Z`) to solve exact focal length `lens_mm_35eq` and 3D camera rotation `R`.
- Anchor global millimeter scale using any **Universal Physical Scale Datum** visible in the photo:
  | Standard Feature Visible in Photo | Exact Physical Dimension (`mm`) |
  |---|---|
  | USB-C receptacle opening | `8.34 × 2.56 mm` |
  | USB-A receptacle opening | `12.00 × 4.50 mm` |
  | RJ-45 Ethernet opening | `11.70 × 11.40 mm` (`12.35 mm` outer cutout) |
  | HDMI Type-A receptacle | `14.00 × 4.55 mm` |
  | 3.5 mm audio jack bore | `3.50 mm` inner (`4.00..5.00 mm` sleeve) |
  | Credit / ID Card (`ISO/IEC 7810 ID-1`) | `85.60 × 53.98 mm` (`R = 3.18 mm` corners) |
  | 120 mm PC Fan frame / screw pitch | `120.0 × 120.0 × 25.0 mm` (`105.0 mm` hole pitch) |
  | Standard ATX Motherboard | `305.0 × 244.0 mm` |
  | 19-inch Server Rack faceplate (`1U`) | `482.60 × 44.45 mm` |
  | Motorcycle 17" wheel rim bead seat | `431.8 mm` (`525` chain pitch = `15.875 mm`) |
  | ISO Metric Socket Head Cap Screw (`M3 / M4 / M5 / M6 / M8`) | Head Ø = `5.5 / 7.0 / 8.5 / 10.0 / 13.0 mm` |
  | Standard Interior Door (EU / US) | Height `1985–2032 mm`, Handle height `~1000–1050 mm` |
  | Standard Office Desk Height | `720–750 mm` |
- Run `cross-ratio-measure` to measure all remaining heights and `rectify-plane` to unwarp planar faces into orthographic CAD blueprints and crisp albedo textures.

### Case 2: Missing / Unseen Internals or Occluded Backside (Mandatory User Escalation Rule!)
When a part is **completely occluded** (e.g., internal electronics when no teardown exists online, the back of a custom one-off prototype from a single front photo, or what sits behind a closed cabinet door):
1. First exhaust external ground-truth searches (YouTube teardowns, `fccid.io`, OEM manuals, sister-model patents).
2. Check if physical symmetry applies (e.g., left/right wheel, symmetric table legs — record `"symmetry_assumed"` in `spec_lock.json`).
3. **If still unknown and non-symmetric: NEVER HALLUCINATE!** Pause before locking `spec_lock.json`, tell the user clearly which hidden region lacks public/provided visual evidence, and ask whether they can supply a photo/detail, want it modeled as a clean sealed housing, or want a specific reference architecture used.

### Case 3: User's Custom / Modified Object Differs from Factory Web Photos
- *Example: User uploads a video of their own Ducati with custom mirrors, carbon exhaust, and stickers, or a modded PC.*
- **Precedence Law**: **User-supplied photos/video are Rank-1 Ground Truth** for every visible shape, color, decal, and accessory. Factory web specs are used strictly as Rank-2 dimensional anchors for unmodified base chassis interfaces (wheelbase, ATX mount holes, OEM port pitch).

### Case 4: Close-Up Wide-Angle Smartphone Distortion (`13–26 mm` Foreshortening)
- Close-up smartphone photos can exaggerate near protrusions relative to rear edges.
- Always inspect `exif_focal_mm_35eq` (`harvest_web_refs.py`) or `single-photo-vp` output.
- **Never** run `visual_diff.py` comparing a close-up `24 mm` perspective photo against an `ORTHO` Blender render! Render through a **matched `PERSP` camera (`lens_mm` + distance)** so perspective foreshortening aligns 1:1.

### Case 5: Orthographic Sensor Aspect-Ratio Clipping Trap
- In Blender, `cam_data.sensor_fit = "HORIZONTAL"` means `ortho_scale` equals the **horizontal** world width `W_view`. On a `16:9` (`1.778`) or `4:3` (`1.333`) image, the **vertical** visible world height is `H_view = W_view * (res_y / res_x)`!
- **Mandatory Formula**: For any orthographic camera viewing an object of horizontal span `span_w_mm` and vertical span `span_h_mm`:
  ```text
  width_at_target_mm = max(span_w_mm, span_h_mm * (res_x / res_y)) * 1.18
  ```
  (e.g., a `127 × 127 mm` top view on a `1600 × 1200` sensor requires `width_at_target_mm >= 127 * (1600/1200) * 1.18 = 200.0 mm`, never `152 mm`!).

### Case 6: Mirror-Gloss Black, Chrome & Refractive Clear Glass Trap
- Sampling raw pixels on a glossy black badge reflecting a studio softbox yields `#A0A0A5` gray — painting that gray as `BaseColor` destroys the material!
- **Glossy Black Inlays / Piano Black**: Lock `BaseColor = #101114`, `Metallic = 0.0`, `Roughness = 0.03`, `Coat Weight = 1.0`, and render with **`--mode product_hero`** (which places a dark negative-fill absorber flag on the zenith reflection normal so the badge stays deep mirror-black with crisp specular rim highlights!).
- **Clear Optical Glass / Tempered Side Panels / Headlight Lenses**: Always model **real physical wall thickness (`1.5–4.0 mm`)** (`build_optical_lens_assembly` or `SOLIDIFY`). Zero-thickness single planes refract as solid glass blocks and distort everything behind them!

### Case 7: Concept Art / 2D Sketch / AI-Generated Reference Input
- 2D illustrations often have non-collinear wheel axles, drifting vanishing points, or asymmetrical left/right perspectives.
- Reconcile 3D Euclidean consistency explicitly in `spec_lock.json` first (enforce coplanar ground contact `Z = 0`, orthogonal mechanical axes, non-colliding clearances) so the resulting `.blend` and `.glb` is a physically sound, human-editable 3D engineering model.
