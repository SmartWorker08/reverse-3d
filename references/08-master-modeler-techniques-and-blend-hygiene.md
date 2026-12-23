# Master-Modeler Geometry Encyclopedia, Studio Photography Lighting & Human-Editable `.blend` Standard

Every model produced by `reverse-3d` must look, render, and open inside Blender 4.x/5.x and Godot 4.x **as if crafted by a Senior Industrial / Automotive Hard-Surface Modeler**.

---

## 1. Human-Editable Pro-Modeler `.blend` Hygiene Contract

A 3D model is NOT finished if it only looks okay from one camera angle while its `.blend` file is a chaotic dump of unnamed triangle soup. Every `.blend` saved in `sources/` MUST obey six craftsmanship rules so human 3D artists can effortlessly inspect, edit, rig, re-texture, or extend it:

1. **Quad-Dominant Clean Topology & Marked Sharp Creases**:
   - **Class-A & Ergonomic Meshes**: Keep clean even quad grids (`build_class_a_guide_surface`, `conform_panel_to_guide`, `build_subd_ergonomic_cage`).
   - **Imported B-Rep CAD Solids**: Always use `kit.import_cad_glb(..., convert_to_clean_quads=True, center_local_origin=True)` which welds vertices, removes sub-micrometer slivers, marks analytical feature creases (`sharp_angle_deg`), and merges coplanar/smooth triangle pairs into **clean quads**!
2. **Non-Destructive Live Modifier Stacks in `.blend` (Triangulate ONLY Temporarily for `.glb`)**:
   - Keep `SUBSURF`, `SHRINKWRAP`, `DATA_TRANSFER`, `SOLIDIFY`, `BEVEL`, `BOOLEAN (EXACT)`, and `WEIGHTED_NORMAL` modifiers **live (unapplied)** inside the `.blend` file!
   - Keep all Master Guide Surfaces (`*_GUIDE`) and Boolean Cutters organized cleanly inside `90 • Studio` (`hide_render=True, hide_viewport=True`) — never delete them, so a human artist can tweak curvature or groove width non-destructively!
   - `kit.export_blend_and_glb()` saves the clean quad/non-destructive `.blend` FIRST, then adds temporary n-gon triangulation ONLY while writing `.glb` to prepare tangents for Godot 4. Check normal-map shading after import.
3. **True Mechanical Local Object Origins (Pivots)**:
   - Never dump 40 parts whose local origins `(0,0,0)` all sit at the world floor! Every part's local origin must sit at its own **mechanical datum / bounding-box center** (or hinge/rotation axis for articulated parts), with uniform unit scale `(1.0, 1.0, 1.0)` and zero negative scales.
4. **Semantic Numbered Outliner Hierarchy & Naming**:
   - Group collections logically: `01_Unibody_Enclosure`, `02_Thermal_Base`, `03_IO_Ports`, `04_Internal_PCB`, `05_Fasteners`.
   - Name every Object, Mesh datablock, and Material semantically (`Unibody_Aluminum_Shell`, `Bottom_Power_Button`, `mat_apple_silver_aluminum`). Default Blender names (`Cube.001`, `Cylinder.002`, `Mesh.004`, `Material.001`) are flagged by `mesh_and_rig_audit.py`!
5. **O(1) Shared-Mesh Linked Instancing (`Alt+D`) for Repeated Hardware**:
   - Whenever bolts, cooling fins, chain links, keyboard keys, SMD capacitors, or room chairs repeat, use `kit.place_shared_instances(...)` so all instances share **one single `bpy.types.Mesh` datablock** — editing 1 screw edits all 64 screws automatically!
6. **Zero Orphan Datablocks & Self-Contained Packed Textures**:
   - Pack all 2K/4K PBR PNG maps (`BaseColor`, `ORM`, `Normal`, `Emissive`) cleanly and purge unused orphan datablocks (`outliner.orphans_purge`).

---

## 2. Master Studio Photography & Diagnostic Render Suite (9 Modes in `gpu_render_studio.py`)

A professional 3D artist never relies on one flat render pass. Choose the exact render passes that expose every geometric, shading, and material truth:

| Mode | Purpose & Studio Physics | When to Run |
|---|---|---|
| `product_hero` | **Master Industrial / Automotive Beauty Rig**: 3-point gradient softboxes + chamfer rim kickers + **overhead dark negative-fill absorber flag** so mirror-gloss black inlays (`#141416`) stay deep black with crisp rim highlights while metallic/anodized surfaces show rich falloff. | **Every asset** (hero beauty & chromatic check). |
| `standard` | Neutral balanced 6-view RGBA orthographic/telephoto studio pass (`3/4`, `Right`, `Left`, `Front`, `Rear`, `Top`) on transparent alpha. | **Every asset** (silhouette extraction & baseline review). |
| `grazing` | **Raking Strip-Light (*Streiflicht*)** across dark background — casts crisp shadows inside every `0.25–5.0 mm` *Einkerbung*, groove, chamfer, deboss, and panel seam. | **Every asset** (Verifier B *Einkerbung* relief proof). |
| `zebra_tunnel` | **Pininfarina Automotive Light-Rib Tunnel**: 7 parallel glowing overhead ribs reflected in dark tunnel — exposes pinched normals, facet stepping, or broken Class-A reflections across panel gaps. | Curved bodywork, fairings, cars, glossy shells, watches. |
| `clay` | Matte neutral clay + AO cavity override across all objects — strips away dark paint/textures to prove details are real 3D geometry. | **Every asset** (anti-texture-faking proof). |
| `wireframe_clay` | **Pro-Modeler Topology & Part-Separation Pass**: distinct pastel clay tint per separate part + crisp `1.35 px` black wireframe overlay. | Proving clean quad flow, clean CAD chamfers & separate BOM parts (not a fused blob!). |
| `exploded` | Non-destructively separates all parts radially (`--explode-factor 0.55`) without modifying `.blend` — exposes internal **"Innenleben"**, logic boards, fans, engines & mating flanges. | Multi-part assemblies & internal teardown models. |
| `mirror` | Raytraced planar mirror floor at `Z = -0.15 mm` — inspects underside vents, feet, exhaust belly pans, and ground contact in one shot. | Vehicles, hardware with underside ports/vents, furniture. |
| `custom` | Exact PnP / Vanishing-Point matched perspective cameras OR `105 mm` 1:1 native-pixel macro cameras (`denoise=False`) on badges, ports & laser-etched icons. | **Every asset** (`visual_diff.py` & 1:1 typography signoff). |

---

## 3. Master-Modeler Recipes for the Hardest 3D Archetypes

### A. Superbikes & Motorcycles (e.g., *Ducati Panigale V4S*)
- **Compound Bodywork & Aero Winglets (`KERNEL_CLASS_A`)**: Build one seamless Master Guide Surface (`kit.build_class_a_guide_surface`) spanning upper cowl -> side fairing -> belly pan from calibrated side/top/front station LUTs. Conform individual panels (`kit.conform_panel_to_guide`) leaving `1.5 mm` physical panel gaps backed by dark inner mounting lips.
- **Drilled Brake Rotors, Calipers, Triple Clamps & Wheels (`KERNEL_CAD`)**: Compile `revolve_profile` + `polar_hole_pattern` + `pocket_polygon` via `cad_kernel_helper.py` -> crisp analytical normals!
- **Drive Chain & Sprockets**: Build front & rear sprockets via `involute_gear` in `cad_kernel_helper.py`, then wrap a `15.875 mm`-pitch 525 chain in 1 call via `kit.create_roller_chain(...)`!
- **Suspension Springs & Exhaust Headers**: Build progressive shock coils with `helical_spring`, sweep multi-bend titanium headers with `sweep_profile_3d` (`pipe_outer_inner_mm`), and place stacked-dime welds at collector joints with `kit.create_tig_weld_bead(...)`!
- **Alcantara Seat & Headlight**: Sculpt seat cushion with `kit.build_subd_ergonomic_cage` + contrast thread stitching via `kit.create_stitched_seam(...)`; build refractive `1.8 mm` thick `IOR=1.49` outer lens + inner reflector bowl via `kit.build_optical_lens_assembly(...)`.

### B. Automobiles & Supercars
- **Never model doors/hoods/fenders independently without a Guide Mesh!** Independent Sub-D panels always pinch at corners and break reflection lines under `zebra_tunnel`.
- Model the unified flank/hood Master Guide Surface first -> verify smooth rib reflections -> slice panel boundaries -> `SHRINKWRAP (TARGET_PROJECT)` + `DATA_TRANSFER (CUSTOM_NORMAL)` + inward `SOLIDIFY` + `0.8 mm` `BEVEL` + `1.8 mm` rubber seal liners around flush glass!

### C. PCs, GPUs, Motherboards & Internal Electronics ("Innenleben")
- **CNC Unibodies & I/O Shields (`KERNEL_CAD`)**: Machine exact port cutouts (USB-C stadium `2.67 × 8.48 mm`, beveled HDMI, stepped RJ-45, Figure-8/IEC power) directly into B-Rep solids (`linear_deflection_mm=0.025..0.04`). Back every open port with dark internal housing + metallic contact pins/tongues so no port looks like a hollow void!
- **Heatsinks & Honeycomb Grilles**: Use `heatsink_fin_stack` and `hex_honeycomb_grille` single-sketch compound operations in `cad_kernel_helper.py`.
- **PCBs & Dense Internal Components**: Rectify teardown PCB photo (`rectify-plane`) for exact trace/silkscreen alignment, extrude the `1.6 mm` FR-4 board (`pcb_solder_mask`), and populate VRMs, RAM slots, SMD capacitors, and Torx fasteners with `kit.place_shared_instances(...)`.

### D. Watches, Horology & Precision Mechanisms
- **Gear Trains & Escapements**: Generate true meshing involute gears (`involute_gear` with matching `module_mm` and center distance $d = \frac{m(Z_1 + Z_2)}{2}$).
- **Surface Contrast**: Combine radial/linear brushed metal (`texture_pipeline.py pbr-tile --surface-type brushed_metal_linear`) on top lug flats with mirror-polished `0.35 mm` chamfer bevels (`chrome_mirror`, `roughness=0.02`) — that dual-finish contrast is what makes luxury metalwork photorealistic!

### E. Upholstery, Footwear, Ergonomics & Soft Goods
- Use sparse quad cages (`kit.build_subd_ergonomic_cage`) with `crease_rings` along piped seams (`0.4..0.7` crease weight), recess a `0.8 mm` V-groove along panel stitch lines, sink 3D stitches with `kit.create_stitched_seam(...)`, and apply micro-grain normal/ORM maps (`grained_seat_vinyl` or `knurled_rubber_grip`).

### F. Micro-Perforation & Lattice Scaling Law (Performance + Fidelity)
Choose a representation by hole count and measure viewport performance on the target hardware:
- **`<= 1,500` apertures** (vents, brake rotors, Mac mini 108 radial slots, speaker slots): **100% real 3D B-Rep compound boolean cutouts** backed by a dark inner plenum liner.
- **`1,500 .. 15,000` repeating lattice cells** (3D-printed gyroids, dense radiator cores, cheese-grater panels): **Model 1 watertight unit cell** and tile via `kit.place_shared_instances(...)`.
- **`> 15,000` microscopic fabric/acoustic pores** (`< 0.4 mm` micro-mesh): **4K procedural `BaseColor` + `Alpha/ORM` + deep `Normal` relief map** over a `1.5 mm` solidified shell with a pitch-black inner acoustic backing chamber (`deep_intake_shadow`).
