# Script guide

[Home](../README.md) / [Installation](installation.md) · Scripts · [MCP](mcp-server.md)

Run commands from the skill root with the host environment active. Most CLIs support `--help` and subcommand help. The Blender kit is an import, discovery prints JSON directly, and the MCP entry point speaks stdio.

## Inventory

| Script | Purpose |
| --- | --- |
| [env_discovery.py](../scripts/env_discovery.py) | Find executables and probe a candidate Python environment. |
| [workspace_coordinator.py](../scripts/workspace_coordinator.py) | Initialize projects or scenes, record sockets and handoffs, and compose asset GLBs in Blender. |
| [harvest_web_refs.py](../scripts/harvest_web_refs.py) | Download URLs, collect page images, inspect image metadata or sample a local color swatch. |
| [harvest_video_frames.py](../scripts/harvest_video_frames.py) | Search with yt-dlp, sample video with FFmpeg, filter frames for sharpness and similarity, and make contact sheets. |
| [calibrate_and_contour.py](../scripts/calibrate_and_contour.py) | Extract a scaled silhouette and station table, or solve camera pose from 3D/2D correspondences. |
| [scene_and_photo_metrology.py](../scripts/scene_and_photo_metrology.py) | Estimate vanishing points, measure by cross-ratio, rectify a plane, triangulate two views or probe lighting. |
| [cad_kernel_helper.py](../scripts/cad_kernel_helper.py) | Compile build123d recipes and export STEP, STL, GLB and a mesh report. |
| [blender_class_a_kit.py](../scripts/blender_class_a_kit.py) | Import inside Blender for metric scenes, guide meshes, materials, seams, cables, pivots and export. |
| [blender_daemon.py](../scripts/blender_daemon.py) | Start or stop a persistent Blender process, execute trusted Python, request a summary or preview. |
| [texture_pipeline.py](../scripts/texture_pipeline.py) | Generate decals, dashboard textures, sidewall normals and procedural PBR tiles. |
| [pbr_svbrdf_extractor.py](../scripts/pbr_svbrdf_extractor.py) | Estimate material maps from a photo or bake camera-projected imagery onto UVs in Blender. |
| [organic_human_and_sculpt_kit.py](../scripts/organic_human_and_sculpt_kit.py) | Build a Blender head setup with skin, eyes and hair helpers, optionally from a supplied mesh. |
| [library_and_learning_engine.py](../scripts/library_and_learning_engine.py) | Index local assets, fetch or remix materials and store or retrieve project lessons. |
| [gpu_render_studio.py](../scripts/gpu_render_studio.py) | Serialize Blender render jobs and produce studio and diagnostic views. |
| [realistic_env_and_texture_verifier.py](../scripts/realistic_env_and_texture_verifier.py) | Cache HDRIs, launch look-dev renders and compare image patches for color, highlights and texture. |
| [visual_diff.py](../scripts/visual_diff.py) | Compare silhouettes and internal edges, locate discrepancies and write a four-panel diagnostic image. |
| [non_visual_metrics.py](../scripts/non_visual_metrics.py) | Compare mesh slices to a profile, probe relief with rays and inspect GLB materials. |
| [mesh_and_rig_audit.py](../scripts/mesh_and_rig_audit.py) | Run Blender checks for geometry, dimensions, intersections, connections and rig metadata. |
| [godot_showroom_harness.py](../scripts/godot_showroom_harness.py) | Stage GLBs in a Godot project, check import headlessly or capture views and a turntable. |
| [verify_gate.py](../scripts/verify_gate.py) | Freeze files, record two independent verdicts and reconcile review and technical reports. |
| [pro_ecosystem_bridge.py](../scripts/pro_ecosystem_bridge.py) | Access Poly Haven, fit mesh features, create drawings, solve layouts, generate a Three.js viewer or manage reusable components. |
| [domain_export_profiles.py](../scripts/domain_export_profiles.py) | Route exports to `game_dev`, `vfx_clean_topology`, `3d_print`, `cad_engineering` or `web_ar`. |
| [reverse_3d_mcp.py](../scripts/reverse_3d_mcp.py) | Expose toolkit operations to a local MCP client. |

## Measure a side view

For an orthographic image, pick two known landmarks in the same plane. Here the landmarks at pixels (60, 150) and (260, 150) are 100 mm apart. Replace these illustrative coordinates and paths with your measurements.

```sh
python scripts/calibrate_and_contour.py ortho-profile --image work/side.png --out-dir work/side --anchor-a-uv 60 150 --anchor-a-mm 0 0 --anchor-b-uv 260 150 --anchor-b-mm 100 0
python scripts/harvest_web_refs.py swatch --image work/side.png --crop 100 75 20 20
```

Inspect `calibrated_ruler_overlay.png` and `silhouette_mask.png` before trusting `profile_lut.json` or `silhouette_mm.svg`. The two landmarks set scale, not a perspective correction. For a tilted planar face, use `scene_and_photo_metrology.py rectify-plane --help` instead.

## Compare a model

Use a render with the same view and framing as the calibrated reference. Here `--align none` preserves the original framing; automatic bounding-box alignment can conceal errors in size or position.

```sh
python scripts/visual_diff.py --reference work/side.png --render work/render.png --align none --calibration-lut work/side/profile_lut.json --out-dir work/checks/diff_side
python scripts/non_visual_metrics.py slice-vs-lut --model work/output/stand.glb --lut work/side/profile_lut.json --tol-mm 1
```

Review `visual_diff_report.json` alongside the mesh slice results. A matching outline alone says little about depth. Choose tolerances based on the source evidence.

## Prepare a review

The following example assumes a finished assembly and a completed spec lock. It requires Blender and Godot 4. Use absolute paths if launching workers from another directory.

```sh
python scripts/mesh_and_rig_audit.py --model work/sources/stand.blend --spec-lock work/spec_lock.json --out-json work/checks/mesh.json
python scripts/godot_showroom_harness.py scaffold --project-dir work/showroom --glbs work/output/stand.glb
python scripts/godot_showroom_harness.py check --project-dir work/showroom --out-dir work/checks/godot
python scripts/verify_gate.py freeze --project-root work --asset-id stand --rev-label r01 --blend work/sources/stand.blend --glb work/output/stand.glb --spec-lock work/spec_lock.json --builder-id modeler
```

Give each reviewer the returned `revision_dir` and matching evidence. Follow the [independent review protocol](../references/04-dual-independent-verifiers.md). Each `seal` payload needs a slot (A or B), a verifier ID, a PASS or FAIL result, at least two render paths and a reference path. Open observations prevent PASS. Use `verify_gate.py reconcile --help` for the final command; it exits 0 for PASS and 2 for a blocked review.

The gate checks model hashes, reviewer IDs, verdicts and report pass flags. It cannot authenticate reviewers, prove visual inspection or ensure reports came from this build. Treat frozen files as read-only by convention and retain the evidence with the revision.
