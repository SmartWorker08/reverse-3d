# Phase 0: Total-Internet Reference Harvesting & Zero-Hallucination Evidence Lock

Never model from memory. Memory produces generic, toy-like approximations with wrong proportions, invented vents, missing recesses (*Einkerbungen*), and wrong fastener counts. Every single millimeter and visible feature must trace to harvested ground-truth evidence.

## 1. Unrestricted Multi-Source Reference Strategy

Harvest **every** available technical and visual source across the internet without self-imposed source handcuffs:

1. **Official Manufacturer & Homologation Specs**:
   - Exact overall length, width, height, wheelbase, track, ground clearance, rake/trail, bore/stroke, tire/rim codes, port standards (e.g. ATX, PCIe, USB-C, M6/M8), weight, and official colorway names.
   - Lock the **exact variant, model year, trim, and market region** (e.g., *Ducati Panigale V4 S MY2027 EU Stock Monoposto in Ducati Red* vs. V4 base, V4 R, SP2, US reflectors, or aftermarket Akrapovič track exhaust). List excluded sibling variants in `spec_lock.json -> variant_lock.excluded_variants`.
2. **OEM 360° Configurator Turntables & Press-Kit High-Res Galleries**:
   - Use `harvest_web_refs.py scrape --page-url <url>` or `download --urls ...` to pull native-resolution PNG/JPG/WEBP sets (`2500px–8000px`).
   - Distinguish **real photographs** (used for true paint chromaticity, clearcoat gloss, micro-texture, and EXIF focal lengths) from **OEM CGI/composite 360° turntables** (useful for multi-angle silhouette registration, transparent alpha masks, and part layout, but verify material sheen against real daylight/studio photos).
3. **YouTube 4K Walkarounds, Reviews, Unboxings & Teardown Videos (`harvest_video_frames.py`)**:
   - Static press galleries almost always hide the underside, inner brackets, left-side routing, rear ports, or cockpit switches.
   - Search and harvest 4K video keyframes automatically:
     ```bash
     python scripts/harvest_video_frames.py search --query "<Object Name> 4K walkaround close up details teardown"
     python scripts/harvest_video_frames.py harvest --source "<youtube_url>" --out-dir references/video_01 --max-frames 20 --section "00:30-03:00"
     ```
   - Inspect `video_contact_sheet.png` first, identify exact timestamps showing occluded regions or macro Einkerbungen, then re-run with `--timestamps 42.5 87.2 134.8` for lossless 4K native frames.
4. **OEM Exploded Parts Diagrams (Microfiche), Service Manuals, Blueprints & FCC/Patent Drawings**:
   - Search `"<Model> spare parts catalog PDF"`, `"<Model> workshop manual exploded view"`, `"<Device> dimensions blueprint DXF SVG PDF"`, or `"<Device> teardown internal layout"`.
   - Exploded parts diagrams reveal exact sub-assembly boundaries, hidden mounting tabs, bolt counts, hose routing clips, and whether two visual zones are one molded piece or two separate panels with a physical seam gap.
5. **Existing 3D Models & CAD Reference Scouting**:
   - Search Sketchfab, GrabCAD, Printables, MakerWorld, Thingiverse, and GitHub for existing CAD/mesh models of the object or standard sub-components (e.g., Brembo Stylema/Hypure calipers, Öhlins forks, PCIe brackets, ATX motherboards, standard DIN/ISO fasteners).
   - Inspect existing 3D references to cross-check spatial packaging and occluded topology, **always validating every visible contour and detail against real OEM photos of the locked model year** (never blindly trusting an older or inaccurate fan mesh).

## 2. True Paint & Material Swatch Sampling (Zero Color Guessing)

Never guess hex codes (`#FF0000` is toy red, not OEM Ducati Red or Ferrari Rosso Corsa).
Run diffuse median sampling (which automatically strips specular glare highlights and deep ambient occlusion shadows):

```bash
python scripts/harvest_web_refs.py swatch --image references/raw/oem_side_photo.jpg --crop 620 340 90 90
```

Record `srgb_hex`, `linear_rgb`, and the `source_id` in `spec_lock.json -> materials_lock`.

## 3. Anti-Hallucination Evidence Matrix

Before writing any CAD or Blender geometry script:
- Populate `spec_lock.json` from `templates/spec_lock.template.json`.
- Every sub-assembly in `sub_assemblies` must list:
  - `required_features_and_einkerbungen`: explicit count and location of grooves, recesses, louvers, vents, chamfers, embossed/printed typography, and fasteners.
  - `evidence_refs`: at least 2 independent views (orthogonal or crossed oblique) confirming depth and placement.
  - `unverified_or_occluded`: if any region lacks visual or manual proof, mark it `OPEN_EVIDENCE_REQUIRED` and run a targeted secondary search (`"<Model> underside exhaust bracket photo"`, `"<Model> rear I/O panel macro"`). Never invent hidden internal fantasy parts.
