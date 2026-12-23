# 12 • Free Open-Internet Asset/Texture Libraries, Material Remixing & Self-Evolving PC Learning

## 1. Smart Hybrid Policy: Reuse & Download Free First — Then Custom-Refine 1:1!

Do **NOT** waste time reinventing standard surface textures or generic secondary hardware from scratch when free high-resolution textures or base 3D models already exist online or in the user's persistent local library:

1. **Always Check the Persistent Local Library First (`~/.reverse3d_library/`)**:
   ```bash
   python scripts/library_and_learning_engine.py search-library --query "brushed aluminum" --kind all
   ```
   Assets saved to the library persist in `~/.reverse3d_library/` (`textures/`, `models/`, `materials/`) for instant cross-project reuse.
2. **Check the license before downloading free textures or models; record attribution and redistribution terms**:
   - Search and download **strictly FREE** assets across **ambientCG** (free 2K/4K/8K PBR ZIPs with automatic `_ORM.png` packing!), **Poly Haven** (HDRIs, PBR scans, 3D models), and **any public free web URL** (`Sketchfab free downloads`, `GrabCAD`, `Thingiverse`, `Printables`, `Wikimedia`, OEM galleries) via `library_and_learning_engine.py` (`reverse3d_asset_library`).
   - **Hard Money Rule**: Never purchase paid assets, enter checkout flows, or require paid subscriptions — strictly free resources only.
   - **Always Cache Into `~/.reverse3d_library/`**: Every downloaded free texture or 3D model is automatically cataloged in `~/.reverse3d_library/library_index.json` so it never needs to be downloaded twice!
3. **Custom-Modify Downloaded Materials & Models to Match 1:1**:
   - Never leave a downloaded texture looking generic or "stock"! Use **`remix-material`** (`reverse3d_asset_library(action="remix_material")`) to tint albedo toward the exact sampled OEM hex, tune brightness/contrast, scale/offset roughness & shininess, override metallic response, scale normal intensity, and re-pack `_ORM.png` — then save the customized variant back into `~/.reverse3d_library/`!
   - For the **Hero Target Object** (e.g. a specific motorcycle fairing, Mac mini unibody, or custom hardware): still engineer/refine hero geometry to `<= 1.0 mm` 1:1 CAD/Class-A fidelity (using free downloaded reference meshes as `mesh2cad` or proportion guides where helpful), while freely reusing & adapting library 3D models for secondary/standard/background hardware (fasteners, tires, furniture, room props, base human anatomy).

---

## 2. Continuous Self-Evolving Local PC Learning (`~/.reverse3d_memory/`)

Reverse-3D continuously learns from mistakes on the user's PC — both **inside the active project** (`<project>/coordination/project_lessons.json`) and **globally across all future 3D projects** (`~/.reverse3d_memory/global_lessons.json`, `~/.reverse3d_memory/material_calibrations.json`, and auto-compiled `~/.reverse3d_memory/evolved_rules.md`):

### A. Mandatory Step-0 Preflight Recall (Before Modeling!)
At the start of **every** new project or revision, call:
```bash
python scripts/library_and_learning_engine.py recall-lessons --query "<target object & materials>" --project-dir <project_dir>
```
This surfaces:
- Ranked preventive rules from past Verifier A/B failures & user corrections (`~/.reverse3d_memory/evolved_rules.md`),
- Previously verified PBR material calibrations (`material_calibrations.json`),
- Matching reusable textures & 3D models already cached in `~/.reverse3d_library/`.

### B. Automatic Learning from Verifier Rejections & User Corrections
- **Automatic Hook**: `verify_gate.py reconcile` automatically harvests every `OPEN` Verifier A & Verifier B defect from any `FAIL` revision into `~/.reverse3d_memory/global_lessons.json` and regenerates `~/.reverse3d_memory/evolved_rules.md` — and automatically upgrades those lessons to **`[VERIFIED FIX]`** once a subsequent revision passes!
- **Explicit Learning**: Whenever a user corrects a mistake or you solve a tricky technical/material defect, record it immediately via:
  ```bash
  python scripts/library_and_learning_engine.py record-lesson \
    --title "Short rule title" \
    --mistake "What went wrong" \
    --rule "Exact preventive action so it never happens again" \
    --domain materials_lighting_surface --scope both --verified
  ```
