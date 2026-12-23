<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-wordmark-dark.svg">
    <img src="docs/images/logo-wordmark.svg" width="440" alt="reverse-3d">
  </picture>
</h1>

**From reference photos to editable models, with a record of what you measured and what you checked.**

reverse-3d is an agent skill and a collection of Python tools for reconstructing physical objects and scenes. Use the scripts directly, follow the [skill playbook](SKILL.md) with an agent, or connect an MCP client to the local server.

[Installation](docs/installation.md) · [Script guide](docs/scripts.md) · [MCP server](docs/mcp-server.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0](LICENSE)

## What it does

- **Measure references.** Collect images and video frames, sample colors, calibrate an orthographic view from two landmarks, or rectify a plane in a perspective photo.
- **Build by part.** Use JSON recipes for mechanical solids in build123d. Assemble parts in Blender with guide surfaces, routed cables, seams and material helpers.
- **Coordinate a scene.** Give each asset a workspace, register shared attachment points and publish hashed handoffs for collaborators.
- **Inspect the result.** Compare silhouettes and internal edges, measure mesh cross sections against a profile, render diagnostic views and check GLB imports in Godot 4.
- **Review a specific revision.** Freeze copies of the model and specification, collect two verdicts, and reconcile them with the mesh and Godot reports.

A modeler or agent still chooses landmarks, authors geometry and reviews discrepancies. **1:1 is a target, not a guarantee.** A single view cannot establish hidden geometry or absolute scale without additional evidence.

## Gallery

Each image below was rendered in Blender from a reverse-3d output. Both Mac mini views use the same model, with the assemblies separated in the second view.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/ducati-panigale-v4-s.webp" alt="Red Ducati sport bike seen from the front right"><br>
      Ducati Panigale V4 S (2027) · rendered from the reverse-3d output
    </td>
    <td align="center" width="50%">
      <img src="docs/images/yamaha-yz450f.webp" alt="Blue Yamaha dirt bike showing the chain drive and spoked wheels"><br>
      Yamaha YZ450F (2027) · rendered from the reverse-3d output
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/images/ferrari-sf-24.webp" alt="Ferrari Formula 1 car viewed from above the front wing"><br>
      Ferrari SF-24 · rendered from the reverse-3d output
    </td>
    <td align="center">
      <img src="docs/images/boeing-b-50d.webp" alt="Silver four-engine Boeing with the landing gear down"><br>
      Boeing B-50D Superfortress · rendered from the reverse-3d output
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/images/mac-mini-m4.webp" alt="Aluminum Mac mini enclosure and front ports"><br>
      Apple Mac mini M4 · Exterior · rendered from the reverse-3d output
    </td>
    <td align="center">
      <img src="docs/images/mac-mini-m4-exploded.webp" alt="Mac mini base, shield, blower, logic board, power supply and enclosure arranged from left to right"><br>
      Apple Mac mini M4 · Exploded view · rendered from the reverse-3d output
    </td>
  </tr>
</table>

<details>
  <summary>Ducati Panigale V4 S · 360° turntable</summary>
  <p align="center">
    <img src="docs/images/ducati-turntable.webp" width="576" alt="A full rotation around the Ducati Panigale V4 S">
  </p>
</details>

## Try it without Blender or Godot

From a terminal with Python 3.10+ and Git (Python 3.13 recommended):

```sh
git clone https://github.com/SmartWorker08/reverse-3d.git
cd reverse-3d
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` instead of the two environment commands. Run the following from the checkout root:

```sh
python scripts/workspace_coordinator.py init --project-dir work/stand --asset-id stand --display-name "Desk stand"
python scripts/workspace_coordinator.py register-socket --project-dir work/stand --socket-id foot --owner-role Builder-CAD --xyz-mm 40 20 0 --normal-dir 0 0 -1 --diameter-mm 8
python scripts/workspace_coordinator.py status --project-dir work/stand
python scripts/texture_pipeline.py pbr-tile --type brushed_anodized --size 512 --out-dir work/stand/textures
```

The status should show one socket. Open `work/stand/textures/` to inspect the base color, packed occlusion/roughness/metallic (ORM) and normal maps. The workspace is separate from the skill so generated files don't mix with the shipped guides.

### Use it as a skill

For a project-specific installation, **run one of these commands from your modeling project's root**, not inside this checkout. Git creates the skill folder; keep the entire tree together.

| Host | Install | Invoke in a new session |
| --- | --- | --- |
| [Codex](https://developers.openai.com/codex/skills/) | `git clone https://github.com/SmartWorker08/reverse-3d.git .agents/skills/reverse-3d` | `$reverse-3d` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `git clone https://github.com/SmartWorker08/reverse-3d.git .claude/skills/reverse-3d` | `/reverse-3d` |

Use the Python environment above or [install dependencies in the new checkout](docs/installation.md). Give the agent the interpreter path, reference locations and a separate output directory. For example:

> $reverse-3d Start with my stand photos in refs/. The two mounting holes are 80 mm apart. Draft a spec lock in work/stand and list the measurements you still need. Stop before modeling or downloading anything.

### Run the MCP server

From the checkout with the environment active:

```sh
python -m pip install ".[mcp]"
python scripts/reverse_3d_mcp.py
```

The server waits for a client on **stdio**. It does not open a web page. Normally the client starts this process; see [client configuration and sample calls](docs/mcp-server.md). CAD calls also need `python -m pip install ".[cad]"`. Discovery lists available executables but does not install them:

```sh
python scripts/env_discovery.py
```

## How the pieces fit

```mermaid
flowchart TD
    A["Modeler or agent"] --> B["Python scripts or MCP tools"]
    B --> C["Photos, frames and measured landmarks"]
    C --> D["Workspace: spec lock, profiles and sockets"]
    D --> E["build123d: mechanical parts"]
    D --> F["Blender: surfaces and assembly"]
    E -->|metric GLB| F
    E --> S["STEP in mm"]
    F --> G["Editable BLEND and GLB in meters"]
    G --> H["Renders, visual diff and mesh audit"]
    G --> I["Godot showroom and import check"]
    G --> J["Frozen revision"]
    J --> K["Independent reviews A and B"]
    K --> L{"Reconcile"}
    H --> L
    I --> L
    L -->|Blockers| D
    L -->|Pass| M["Reviewed revision"]
```

These are separate steps, not an automatic conversion service. Record sources and tolerances in a copy of the [specification template](templates/spec_lock.template.json). Author in millimeters, with **+X forward, +Y left, +Z up** in Blender and the ground at Z = 0. Check the exporter before importing STL: the CAD bridge writes meter-scale meshes, while the print profile writes millimeter-scale parts.

### Example: an editable CAD part

With the `cad` extra installed, build the [sample plate](examples/plate.json):

```sh
python scripts/cad_kernel_helper.py recipe --recipe-json examples/plate.json --out-dir work/plate
```

Inspect `plate_cad_report.json` for bounds and watertightness alongside `plate.step`, `plate_m.stl` and `plate_m.glb`. For a photo-based example and the review workflow, see the [script guide](docs/scripts.md).

## Repository map

| Path | Purpose |
| --- | --- |
| [SKILL.md](SKILL.md) · [agents/](agents/) | Agent instructions and Codex metadata |
| [references/](references/) · [templates/](templates/) | Modeling playbooks and specification template |
| [scripts/](scripts/) | Sibling Python scripts, Blender helpers and MCP entry point |
| [examples/](examples/) · [docs/](docs/) | Example inputs, setup and usage |
| [tests/](tests/) · [CI](.github/workflows/ci.yml) | Local checks and GitHub Actions matrix |

## Roadmap — planned

- Add a redistributable reference set with measured landmarks and example review reports.
- Validate recipes and spec locks against published JSON schemas before launching external tools.
- Add opt-in Blender and Godot integration jobs alongside the lightweight tests.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and [SECURITY.md](SECURITY.md) before running downloaded files or reporting an issue.

Copyright 2026 Adam Steckel. Released under the [Apache License 2.0](LICENSE). Third-party assets, reference photos and external applications retain their own licenses.
