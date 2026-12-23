# Multi-Harness Sub-Agent Orchestration & 5-Stage PoC Gate Ladder

This skill is harness-agnostic and runs natively in **Antigravity**, **Claude Code**, **OpenAI Codex** (including multi-account `$dotduo`), **Cursor**, **OpenCode**, **Cline / Roo Code**, and standalone CLI environments, using either frontier models (Claude Opus/Sonnet, GPT-6.3/5.x, Gemini 4/3) or open-source models (DeepSeek, Qwen-Coder, Llama).

---

## 1. The 5-Stage PoC Gate Ladder (Never Texture Broken Proportions)

Every 1:1 reverse-engineering project progresses through five strict Proof-of-Concept gates:

1. **`PoC-0` — Reference Vault & `spec_lock.json` Freeze**
   - Harvest OEM specs, web galleries, 360° views, exploded manuals, existing 3D references, and YouTube 4K keyframes.
   - Sample diffuse paint/material hex swatches (`harvest_web_refs.py swatch`).
   - Calibrate orthographic/side/top/front views into `profile_lut.json` + `silhouette_mm.svg` (`calibrate_and_contour.py`).
   - Lock `spec_lock.json` (axes, datum landmarks, verified dimensions `<= 1.0 mm`, sub-assembly decomposition, kernel assignments).
2. **`PoC-1` — Dimensional Graybox & Camera PnP Lock**
   - Build primary datum anchors (e.g., wheels/axles at exact wheelbase, or main chassis envelope + ports) and verify global bounding box (`mesh_and_rig_audit.py`) and camera alignment (`visual_diff.py`) before adding fine details.
3. **`PoC-2` — Parallel Sub-Assembly Geometry & *Einkerbungen* PoCs**
   - Build each sub-assembly in isolation (`KERNEL_CAD` B-Rep parts + `KERNEL_CLASS_A` guide-surface panels + `KERNEL_CURVE_RIG` lines).
   - Render fast clay + grazing strip-light previews per sub-assembly to prove every groove (*Einkerbung*), pocket, vent, chamfer, and fastener has real 3D relief and zero self-folds.
4. **`PoC-3` — Master Integration, Port-to-Port Routing, Articulation Rig & OEM PBR Pass**
   - Lead Assembler integrates all sub-assemblies into the master `.blend`, connects all hoses/cables to physical start/end ports, assigns calibrated 28-preset OEM PBR materials + 3D typography, tags `M50_*` articulation pivots, exports `.glb`, and passes `mesh_and_rig_audit.py` (`pass: true`).
5. **`PoC-4` — Godot 4 Real-Time Showcase, Frozen SHA-256 Revision & Dual Independent Visual Verification**
   - Stage `.glb` into Godot 4 Showroom (`godot_showroom_harness.py scaffold`), pass headless `check`, and capture real-GPU stills + 360° MP4 turntable (`capture`).
   - Freeze immutable revision (`verify_gate.py freeze`) and render full Cycles (`standard`, `grazing`, `clay`, `mirror`, `macro`) + `visual_diff.py` 4-panel overlays.
   - Dispatch **Verifier A** and **Verifier B** as **two separate, independent sub-agents**. Loop fixes into a fresh frozen revision (`r02`, `r03`, ...) until `verify_gate.py reconcile` returns `overall_result: "PASS"`.

---

## 2. Mandatory Unbounded Parallel Subagent Decomposition (ZERO Solo Monoliths & Strictly NO `swarm` Mode!)

**Hard Law:** Never construct a complex 3D asset solo in one giant main conversation! Spawn **as many dedicated parallel specialist subagents as the asset has distinct subsystems (`4–12+` concurrent subagents — ZERO artificial cap!)**, ALWAYS running at **full flagship intelligence (`Model="inherit"` — e.g. Hydrogen Extra High / Neon Extra High / Opus; NEVER downgrade to `flash` or `flash_lite`!)**. **STRICTLY USE SUBAGENTS ONLY — NEVER USE `swarm` MODE (NOT EVEN IN ANTIGRAVITY)!**

### A. Simple Objects (1–4 parts, e.g. CNC bracket, Mac mini, mouse) — `5` Subagents
- `Lead Coordinator / Assembler`
- `Harvester & Metrology Specialist` (Subagent 1)
- `CAD & Surface Builder` (Subagent 2)
- `4K PBR & SVBRDF Texture Specialist` (Subagent 3)
- `Blind Verifier A` + `Blind Verifier B` (2 Independent Parallel Subagent Judges!)

### B. Complex Vehicles, Machines & Internals (e.g. Supermoto, Panigale V4S, PC Teardown) — `8–12+` Parallel Subagents
- `Lead Coordinator / Master Assembler`: Owns `spec_lock.json`, `coordination/sockets.json`, master `.blend`/`.glb` integration, serialized GPU renders, Godot Showroom, and SHA-256 revision freezing.
- `Harvester-Web-OEM` + `Harvester-Video-Teardown`: Parallel reference & 4K YouTube keyframe/metrology extraction.
- **Parallel Domain Builder Subagents (each in its own `staging/<Role>/` folder!)**:
  - `Builder-CAD-Frame-Chassis`
  - `Builder-CAD-Wheels-Brakes-Suspension`
  - `Builder-CAD-Engine-Drivetrain-Exhaust`
  - `Builder-Blender-ClassA-Bodywork-Seat`
  - `Builder-Cockpit-Optics-Cables-Hardware`
  - `Builder-4K-PBR-Decals-SVBRDF`
- `Blind Verifier A` + `Blind Verifier B` + targeted fixer subagents on any `FAIL` revision!

### C. Ultra-Realistic Humans, Cyborgs & Characters — `7–10+` Parallel Subagents
**CRITICAL:** Never let one script half-bake human face anatomy, hair, skin textures, and hard-surface cybernetics together! Split into dedicated specialist subagents running in parallel:
- `Harvester-MultiView-Landmarks`: Solves exact front/profile/rear millimeter proportions & landmark cages.
- `Builder-Organic-Head-Eyes-Eyelids`: Dedicated solely to anatomically accurate skull/face/lip geometry and `Ø24 mm` 3-shell refractive `IOR=1.376` eyes.
- `Builder-Hair-Groom-Curves`: Dedicated solely to natural, flat-lying, layered **Blender Hair Curves + soft hairline + loose wisps (`Principled Hair BSDF`)** — STRICTLY FORBIDDEN to emit a chunky solid helmet/bowl-cut cap!
- `Builder-Skin-SVBRDF-Seamless-Albedo`: Dedicated solely to delighted multi-view photo-to-UV skin baking with **seamless feathered cheek transitions** (zero vertical projection seams, zero baked-in hair shadows!), zone micro-pore Normal/Displacement, and oiliness Roughness + `RANDOM_WALK_SKIN` SSS.
- `Builder-CAD-Cybernetics-Chassis` + `Builder-Cables-Fasteners-Hardware`: Dedicated OpenCASCADE B-Rep mechanics & braided port-to-port harnesses.
- `Blind Verifier A` + `Blind Verifier B` (under `lookdev_hdri` + `verify_texture` mathematical shininess/FFT parity!).

### D. Multi-Object Videos & Entire 3D Rooms/Scenes — `1 Dedicated Builder Subagent Per Hero/Mid Object`
- `Scene-Architect-Layout`: Runs `init-scene` + `solve-scene-layout` (check residual overlaps before assembly).
- **1 parallel Builder Subagent per distinct object** (each modeling cleanly at local `(0,0,0)` in `assets/<asset_id>/`) -> `compose-scene` with `O(1)` instancing -> Blind Verifiers A & B!

---

## 3. Exact Invocation Mapping Per Agent Harness

| Harness | How to Spawn Unbounded Parallel Subagents & Blind Verifiers A & B (Full Flagship Model — NO `swarm` Mode!) | How Agents Inspect Images & Videos |
|---|---|---|
| **Antigravity** | **Strictly use `invoke_subagent` ONLY — NEVER call `swarm` mode!** Launch as many parallel **`invoke_subagent(TypeName="self", Model="inherit", Role="...", Prompt="...")`** calls as distinct subsystems exist (always inheriting your exact flagship model e.g. **Hydrogen Extra High / Neon Extra High**!). **NEVER** downgrade any builder, hair/texture specialist, or verifier to `flash`/`flash_lite`! | Native `read_file` on `.png`/`.jpg`/`.mp4` files, plus inline MCP `ImageContent` from `reverse-3d-mcp` tools! |
| **Claude Code** | Call `Task` / `Agent` tool in parallel (`subagent_type="reverse-3d-builder"` / `"reverse-3d-harvester"` / `"reverse-3d-verifier-a"` / `"reverse-3d-verifier-b"` or `"general-purpose"`) inheriting the full flagship parent model! | Native `Read` tool on `.png`/`.jpg` contact sheets, 1:1 macro crops, and `diff_4panel.png`, plus inline MCP `ImageContent`. |
| **OpenAI Codex** | Spawn as many isolated native parallel sub-agents (`spawn_agent` with fresh context) as subsystems require, inheriting full flagship reasoning, or route via `$dotduo` across slots. | Native `view_image` on `.png`/`.jpg` renders & diffs, plus inline MCP `ImageContent`. |
| **OpenCode / Cline / Roo / Cursor / Open-Source LLMs** | Invoke parallel sub-tasks / boomerang tasks with clean context per subsystem & verifier; lean heavily on `reverse-3d-mcp` (26 tools) so every worker gets exact millimeter telemetry! | MCP `ImageContent` + JSON `top_defect_clusters` (`world_bounds_mm`) + `texture_parity_report.json`! |

---

## 4. GPU Contention Rule on Single-GPU Workstations

- Parallel sub-agents may run **CPU/CAD generation (`build123d`), OpenCV contour calibration, web/YouTube harvesting, and visual review simultaneously**.
- Heavy **Blender Cycles GPU renders** automatically serialize through `gpu_render_studio.py`'s cross-process lockfile (`~/.reverse3d_gpu_render.lock`). Never bypass the lock by launching multiple raw `blender -b -f` Cycles processes at the exact same instant on an 8–12 GB GPU.
