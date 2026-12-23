# 11 • Photorealistic 1:1 Photo-to-PBR SVBRDF, Realistic HDRI Look-Dev Verification & Ultra-Realistic Digital Humans

This playbook elevates **Reverse-3D** beyond mechanical hard-surface CAD into **Hollywood VFX Look-Dev, true 1:1 photo-extracted PBR materials (roughness, shininess, micro-grain, pores), realistic HDRI texture verification, and photorealistic human faces & organic digital doubles**.

---

## 1. 1:1 Photo-to-PBR SVBRDF Extraction & Camera-Projection UV Baking (`pbr_svbrdf_extractor.py`)

Never approximate a photographed real-world material (skin pores, painted metal, worn leather, brushed titanium, fabric weave, stone, weathered patina) with generic flat colors or random procedural noise when you have the real photograph!

### A. Single-Image SVBRDF Intrinsic Decomposition (`extract`)
```bash
python scripts/pbr_svbrdf_extractor.py extract \
  --image references/web/hero_surface.jpg \
  --out-dir textures/extracted_pbr \
  --material-class human_skin \
  --size 2048 \
  --seamless
```
- **Dichromatic Specular Highlight & Illumination Delighting**: Strips baked camera flash, glare, and broad lighting gradients via multi-scale Retinex + saturation-drop specular detection so `*_BaseColor.png` holds true diffuse reflectance.
- **Specular-Lobe Calibrated Roughness & Shininess**: Measures the photo's specular peak ratio `(p99 - p50) / p50`, highlight coverage, and local micro-variance to output a physically calibrated spatially varying `*_Roughness.png` + `*_Metallic.png` + glTF-2.0 packed **`*_ORM.png`**.
- **Frankot-Chellappa Poisson Height Integration**: Integrates micro-shading gradients `(gx, gy)` in 2D Fourier space to recover a true continuous **16-bit `*_Height16.png`**, OpenGL `+Y` tangent-space **`*_Normal.png`**, and micro-cavity **`*_AO.png`**.

### B. Exact Multi-View Photo-to-UV Camera Projection Baking (`project-bake`)
For non-repeating real-world details (freckles, moles, exact facial pigmentation, racing decals, battle wear, painted logos):
```bash
python scripts/pbr_svbrdf_extractor.py project-bake \
  --blend sources/asset.blend --object DigitalDouble_Head \
  --photo references/front_portrait.jpg --out-png textures/head_projected_albedo.png \
  --cam-loc-m 0.65 0.0 0.13 --lens-mm 85.0 --target-m 0.0 0.0 0.13 --res 4096
```
Uses the exact solved camera pose (`PnP` or `fSpy`) to project real photo pixels directly onto the 3D UV layout via Blender Cycles `EMIT` baking!

---

## 2. Mandatory Realistic HDRI Environment & Mathematical Texture Verification (`realistic_env_and_texture_verifier.py`)

**Hard Rule for Verifier B:** Flat grey lighting hides roughness, shininess, metallic reflection, and SSS defects! Before sealing `06_independent_B.json`, textures MUST be audited under **real 32-bit linear equirectangular HDRI environments** with Hollywood VFX calibration anchors and quantitative surface math:

1. **Realistic HDRI Look-Dev Render (`--mode lookdev_hdri` / `lookdev-render`)**:
   ```bash
   python scripts/realistic_env_and_texture_verifier.py lookdev-render \
     --model sources/asset.blend --out-dir renders/lookdev_hdri \
     --hdri studio_neutral --hdri-rot-deg 25 --samples 72
   ```
   - Automatically downloads & caches real 32-bit CC0 Poly Haven HDRIs (`studio_neutral`, `outdoor_daylight`, `indoor_loft`, `automotive_garage`).
   - Places the 3 VFX look-dev calibration anchors directly in scene: **18% Mid-Grey Sphere** (`Linear 0.18, Roughness 0.65`), **96% Mirror Chrome Sphere** (`Metallic 1.0, Roughness 0.025`), and a strictly diffuse **24-Patch BabelColor Macbeth ColorChecker**.
   - Test across at least **two distinct HDRIs** (e.g. `studio_neutral` + `outdoor_daylight`) to prove albedo, metallic bounce, and roughness hold up under real-world light!

2. **5-Metric Mathematical Texture, Shininess & Micro-Grain Parity Gate (`verify-texture`)**:
   ```bash
   python scripts/realistic_env_and_texture_verifier.py verify-texture \
     --reference references/web/hero.jpg \
     --render renders/lookdev_hdri/lookdev_01_hero_3quarter_cal.png \
     --out-dir checks/texture_parity
   ```
   Computes & plots (`texture_parity_forensic.png`):
   - **CIEDE2000 (`Delta-E_00`)** full color & exposure-invariant chromaticity drift.
   - **Specular Shininess & Roughness Lobe Parity** (`(p99 - p50) / p50` specular peak ratio + `(p95 - p10)` dynamic spread -> explicitly flags `RENDER_TOO_MATTE_LOWER_ROUGHNESS` vs `RENDER_TOO_GLOSSY_RAISE_ROUGHNESS`).
   - **2D Radial FFT Micro-Texture Power-Spectrum Correlation** (`0.04..0.45 cyc/px` — mathematically proves skin pores, bead-blast grain, carbon weave, or fabric threads match the reference photo's true frequency spectrum instead of looking "CGI smooth" or "noisy sandpaper"!).
   - **2D Structure-Tensor Anisotropy & Grain Angle Error** (`deg` — verifies directional brushed metal, wood grain, weave, or hair flow).

---

## 3. Ultra-Realistic Digital Humans, Faces, Skin, Eyes & Hair (`organic_human_and_sculpt_kit.py`)

When reconstructing a real person, face, portrait, or photorealistic organic character:

1. **Metric Base Geometry + High-Frequency Micro-Detail (Open-Source Neural / Photogrammetry Bridge)**:
   - Use **MICA** (`Zielon/MICA`) / **FLAME** (`TimoBolkart/FLAME-Universe`) or **MPFB2** (`MakeHuman Plugin for Blender`) / **Photogrammetry** / **Hunyuan3D 2** for the metrically accurate base skull & facial identity (`Interpupillary Distance IPD = 63.0 mm`, `Head Height = 225.0 mm`), and **DECA / HRN** or **`pbr_svbrdf_extractor.py`** for high-frequency pore & wrinkle 16-bit displacement maps!
2. **Physically Calibrated Multi-Layer Skin Shader (`create_photoreal_human_skin_material`)**:
   - **Subsurface Scattering**: `RANDOM_WALK_SKIN` (`Subsurface Weight = 0.85`, hemoglobin `Radius = (1.0, 0.37, 0.18)`, `Scale = 0.0085 m`, `Subsurface IOR = 1.40`).
   - **Dual-Lobe Oiliness & Peach-Fuzz Sheen**: Skin `IOR = 1.385`, spatially varying `Roughness` clamped strictly to `[0.28..0.60]` (oily T-zone/nose/lips vs drier cheeks), subtle sebum `Coat Weight = 0.12 (Roughness 0.18)`, and **Vellus Peach-Fuzz `Sheen Weight = 0.22 (Roughness 0.45)`** for photoreal grazing rim scatter!
3. **Anatomically Accurate 3-Shell Refractive Eyes (`build_photoreal_human_eye`)**:
   - Never paint flat eyes onto a head mesh! Always use separate `Ø24.0 mm` eyeballs: (1) Sclera + Concave Radial-Fiber Iris + Limbal Ring, (2) Separate Domed **Refractive Cornea (`IOR = 1.376`, `Glass BSDF` + `Is Shadow Ray -> Transparent BSDF` bypass so Cycles never casts dark shadows onto the iris!)**, and (3) Wet Tear-Line Meniscus (`IOR = 1.333`).
4. **Physical Hair Curves (`create_photoreal_hair_material`)**:
   - Author scalp hair, eyebrows, eyelashes, and peach fuzz as Blender Hair Curves shaded with **`ShaderNodeBsdfHairPrincipled`** (`HUANG` physical fiber model with `Melanin`, `Melanin Redness`, `Roughness`, `Radial Roughness`).
