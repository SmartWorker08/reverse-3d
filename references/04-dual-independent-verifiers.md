# Dual Independent Adversarial Visual Verification Protocol (Verifier A + Verifier B)

**Golden Rule:** The agent that built the geometry carries confirmation bias and is **strictly forbidden** from approving its own model (`verify_gate.py` raises `PermissionError` if `verifier_id == builder_id`). Every frozen revision starts at `FAIL` and reaches `PASS` **only** when two distinct, independent verifiers (`Verifier A` and `Verifier B`) both inspect the actual rendered pixels against ground-truth references and seal `PASS` with `0` open issues.

---

## 1. Blind Isolation Rules

1. **Hash-Locked Frozen Inputs Only**: Both verifiers inspect ONLY artifacts inside `revisions/<asset_id>/<rev>_<blend12>_<glb12>/` and renders proven to match its `blend_sha256` / `glb_sha256`. Any geometry or material edit invalidates prior approvals and requires a new frozen revision (`r02`, `r03`, ...).
2. **Sealed First Verdict**: `Verifier A` and `Verifier B` MUST execute in separate sub-agent contexts **without reading each other's draft or sealed verdict** before writing `06_independent_A.json` and `06_independent_B.json`.
3. **Pixel Inspection, Never Metadata Trust**: A verifier must actually open and visually inspect the rendered PNGs (`standard_contact_sheet.png`, `product_hero_contact_sheet.png`, `grazing_contact_sheet.png`, `clay_contact_sheet.png`, `mirror` views, `diff_4panel.png`, 1:1 macro crops, AND `godot_contact_sheet.png`) alongside the real reference photos/video keyframes. Never approve based on part names, triangle counts, or script comments.
4. **Fast-Track Parallel Inspection Budget (`<= 6 Tool Turns`)**:
   - Always spawn Verifiers A and B in **full flagship / Neon Mode (`Model="inherit"`)** so visual scrutiny stays at maximum intelligence—never downgrade to lightweight models.
   - For review, `verify_gate.py freeze` automatically precomputes **`precomputed_telemetry.json`** inside the frozen revision folder (containing per-render sRGB mean hex, luminance `p05/p50/p95/p99`, `#FFFFFF` highlight clipping `%`, high-frequency pixel grain `std`, and all `visual_diff` summaries).
   - **Strict Turn Budget**:
     - **Turn 1 (Parallel `read_file` batch)**: Read `spec_lock.json`, `precomputed_telemetry.json`, `mesh_audit.json` / `non_visual_*.json`, contact sheets, and `diff_4panel.png` in ONE parallel batch.
     - **Turn 2 (Parallel `read_file` batch)**: Inspect full-res 1:1 macro PNGs (`macro_*.png`, `godot_05_rear.png`) alongside ground-truth OEM/YouTube reference photos in ONE parallel batch.
     - **Turn 3 (`write_file` + `run_command`)**: Write your payload JSON and call `verify_gate.py seal` once. **Do NOT spend 30+ turns writing ad-hoc Python OpenCV measurement scripts** unless `precomputed_telemetry.json` is missing!

---

## 2. Division of Adversarial Focus (Both Perform Full Visual Check!)

Both verifiers evaluate the complete object visually, with complementary primary hunting mandates so zero blind spots survive:

### Verifier A — Macro-Form, Silhouette Registration, Dimensions & Mechanical Assembly Judge
1. **Dimensional & Proportion Accuracy**: Verify `mesh_audit.json` confirms all documented overall & datum dimensions within `<= 1.0 mm` (and angles within `0.1°`).
2. **Multi-Angle Silhouette & Overlay Diff (`diff_4panel.png`)**: Check Side, Front, Rear, Top, and 3/4 views against ground-truth photos/frames. Flag any silhouette bulge (`Cyan`), missing cutout/volume (`Red`), wrong aspect ratio, wrong wheel/port spacing, or misaligned aperture (`> 2 px` contour drift or visible shape mismatch).
3. **Part Completeness & Assembly Seating**: Check every BOM component in `spec_lock.json` is present as separate, clean geometry (not a fused blob), properly seated without floating gaps or BVH volumetric penetrations.
4. **Connections, Underside & Articulation**: Check `mirror` / underside views and verify every cable, hose, pipe, or bracket starts and terminates in a real physical port/collar with realistic bend radius.

### Verifier B — Surface Relief, *Einkerbungen* (Grooves), Grazing-Light Reflections, PBR Materials, Typography & Godot Parity Judge
1. **Einkerbungen & 3D Relief Under Grazing Strip-Light (`grazing` + `clay` passes)**:
   - Compare every groove, panel gap, recess, screw pocket, vent louver, rib, chamfer, and seam under shallow raking strip-light against macro reference photos/video frames.
   - **Automatic `FAIL`** if any real 3D groove/indentation or aperture was faked as a flat painted stripe or left smooth!
2. **Class-A Specular Highlight Continuity**:
   - Inspect light-strip reflections across curved bodywork/housings. Flag pinched normals, facet stepping, jagged bevel transitions, or broken reflections across adjacent panels.
3. **OEM PBR Material & Chromatic Authenticity**:
   - Compare paint hue/saturation/value, clearcoat gloss vs. diffuse base, metallic flake scale, anodized vs. brushed vs. cast metal, carbon twill weave orientation, rubber matte roughness, and optical glass/lens transmission against real photos (never toy-like plastic shine).
4. **1:1 Typography, Badges & Markings**:
   - Inspect close-up macro renders at 1:1 native pixels (no denoiser smearing or upscaling): verify exact spelling, glyph shapes, kerning, chirality (never mirrored text on the opposite side!), and clean seating without Z-fighting.
5. **Blender Cycles vs. Godot 4 Real-Time Engine Parity**:
   - Inspect `godot_contact_sheet.png` (and `godot_turntable.mp4` frames) to verify no inverted normals, missing alpha transparency, blown-out emission, or broken node transforms appeared after `.glb` export into Godot 4.

---

## 3. Structured Defect Format & Sealing Command

Every defect found by Verifier A or B MUST be logged as an actionable entry in `observations`:

```json
{
  "defect_id": "VA-01",
  "part_or_pair": "Fuel_Tank_Right_Knee_Recess",
  "view": "standard_02_right.png vs ref01_oem_right.png",
  "location_crop_or_mm": "X_mm=[+80..+310], Z_mm=[+820..+930] (crop x=740,y=310,w=220,h=140)",
  "reference_source": "SRC_OEM_PHOTO_17 + YT_WALKAROUND_t0048.2s",
  "severity": "HIGH",
  "description": "Knee scallop Einkerbung upper ridge is 14mm too shallow and lacks the crisp 2.5mm outer crease visible in grazing light.",
  "requested_fix": "Deepen station indentation at X=+110..+290mm by 14mm on Tank_Guide and sharpen upper crease bevel to 1.8mm.",
  "status": "OPEN"
}
```

Seal each verdict via `verify_gate.py seal` (or MCP `reverse3d_verify_gate(action="seal", ...)`), then run `verify_gate.py reconcile`. If `overall_result == "FAIL"`, route all `OPEN` items back to the responsible Builder, rebuild, freeze a **new** revision, re-render matching views, and run **two fresh independent verifications**.
