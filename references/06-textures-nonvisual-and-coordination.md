# Non-Visual Deterministic Proofs, PBR Texture Pipeline & Multi-Agent Socket Coordination

## 1. Non-Visual Deterministic Verifiers (`non_visual_metrics.py`)

Frontier VLMs inspect images sharply, whereas open-source or text-first coding models (DeepSeek, Qwen-Coder, Llama) benefit enormously from **non-visual mathematical proofs** that verify geometry, *Einkerbungen* (grooves), colors, and textures without relying on subjective vision:

1. **Cross-Sectional Slice Profiler vs. Reference LUT (`slice-vs-lut`)**:
   Slices the exported `.glb` across all 48 reference stations in `profile_lut.json` via `trimesh.intersections.mesh_plane` and outputs exact `delta_min_mm`, `delta_max_mm`, and `worst_5_stations` in millimeters:
   ```bash
   python scripts/non_visual_metrics.py slice-vs-lut --model output/asset.glb --lut references/cal_side/profile_lut.json --tol-mm 6.0
   ```
2. **Ray-Comb *Einkerbung* & Aperture Profilometer (`probe-grooves`)**:
   Fires dense 3D ray combs perpendicular across every expected groove, panel gap, screw counterbore, and vent opening—proving physical `measured_groove_depth_mm >= min_expected_depth_mm` and `open_ratio >= min_open_ratio` (instantly exposing flat 0.0 mm fake grooves or blocked vents!):
   ```bash
   python scripts/non_visual_metrics.py probe-grooves --model output/asset.glb --probes-json checks/groove_probes.json
   ```
3. **Perceptual `CIEDE2000` (`Delta-E_00`) Colorimetry & Embedded GLB Texture Sharpness Gate (`texture-audit`)**:
   Converts glTF linear PBR `baseColorFactor` and embedded textures to CIE `L*a*b*`, computes exact `CIEDE2000` distance against sampled OEM photo swatches (`Delta-E_00 <= 5.0`), and checks Laplacian sharpness so blank or blurry textures fail deterministically:
   ```bash
   python scripts/non_visual_metrics.py texture-audit --glb output/asset.glb --swatches-json checks/expected_swatches.json
   ```

---

## 2. High-Resolution 2K/4K Portable PBR Texture & Decal Pipeline (`texture_pipeline.py`)

Never neglect 2D/PBR textures or rely on Blender-only procedural node tricks that disappear on `.glb` export:

- **OEM Decal, Livery & Silkscreen Sheets (`decal` / `reverse3d_generate_textures(mode="decal_sheet")`)**: Renders crisp 2K/4K RGBA BaseColor + matching tangent-space relief Normal maps.
- **Illuminated TFT / OLED Dashboards & Hardware Displays (`tft-dash`)**: Generates high-contrast 2K `BaseColor.png` + `Emissive.png` maps for digital instrument clusters, monitors, and gauges.
- **Radial Embossed Tire Sidewall Markings (`tire-sidewall`)**: Generates curved sidewall typography (e.g. `PIRELLI DIABLO SUPERCORSA SP  200/60 ZR17`) as a tangent-space normal map so raised rubber letters catch raking light realistically.
- **Seamless glTF PBR Tile Triplets (`pbr-tile`)**: Generates portable `BaseColor.png` + `ORM.png` (Occlusion/Roughness/Metallic) + `Normal.png` maps for `carbon_twill_2x2`, `brushed_anodized`, `knurled_diamond`, and `perforated_hex_grille`, wired into Blender via `kit.create_textured_pbr_material(...)` and automatically packed into `.glb` for inspection in Godot 4.

---

## 3. Multi-Agent Blackboard & 3D Attachment Socket Coordination (`workspace_coordinator.py`)

When multiple sub-agents work in parallel on different sub-assemblies (e.g., Chassis, Powertrain, Fairings, Front Fork/Brakes, Rear Swingarm, Hoses/Cables, Textures, Verifier A, Verifier B):

1. **Initialize Standardized Workspace**:
   ```bash
   python scripts/workspace_coordinator.py init --project-dir . --asset-id 01_target --display-name "Target 1:1"
   ```
2. **Share Exact 3D Attachment Sockets (`coordination/sockets.json`)**:
   Every builder that exposes a mounting boss, axle bore, caliper banjo port, radiator spigot, or PCIe connector registers its exact millimeter coordinates and normal vector:
   ```bash
   python scripts/workspace_coordinator.py register-socket --project-dir . --socket-id front_caliper_banjo_R \
     --owner-role Builder-Brakes --xyz-mm 642.0 -118.5 348.0 --normal-dir -0.25 0.0 0.968 --diameter-mm 10.0
   ```
   Sibling builders read `coordination/sockets.json` so hoses, pipes, wheels, and panels mate with **`0.00 mm` interface drift**!
3. **Crash-Safe Role Handoffs (`coordination/board.json` & `coordination/handoffs/<Role>_LATEST.md`)**:
   Every sub-agent logs its completed artifacts (with automatic SHA-256 binding) and next steps via `publish-task`, allowing seamless multi-agent assembly and instant resumption after any interruption.
