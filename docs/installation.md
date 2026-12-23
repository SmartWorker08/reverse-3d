# Installation

[Home](../README.md) / Installation · [Scripts](scripts.md) · [MCP](mcp-server.md)

Run from a source checkout. The root `SKILL.md` links to sibling directories, and the scripts import one another by filename. Installing the project with pip installs **metadata and dependencies only**. Keep the checkout; there is no `reverse-3d` shell command.

## 1. Choose a location

Choose **one** destination below. For an agent skill, start in the project where the agent will work. If the destination already exists, inspect it rather than overwriting it.

| Use | Clone destination |
| --- | --- |
| CLI or MCP only | `reverse-3d` |
| [Codex project skill](https://developers.openai.com/codex/skills/) | `.agents/skills/reverse-3d` |
| [Claude Code project skill](https://code.claude.com/docs/en/skills) | `.claude/skills/reverse-3d` |
| Personal skill | `~/.agents/skills/reverse-3d` for Codex or `~/.claude/skills/reverse-3d` for Claude Code |

For example, for a standalone installation:

```sh
git clone https://github.com/SmartWorker08/reverse-3d.git reverse-3d
cd reverse-3d
```

For an offline skill installation, copy `SKILL.md`, `agents/`, `references/`, `scripts/` and `templates/` together. Prepare the interpreter from the full checkout. Don't copy a virtual environment between machines.

## 2. Create the host environment

Use Python 3.10–3.13 for the core tools. For CAD, start with 3.12 or 3.13; binary wheel availability depends on your platform and Python version.

**Linux / macOS (bash or zsh)**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation isn't available, replace `python` in subsequent commands with `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Unix. This also works for an agent launched outside your terminal.

| Additional capability | Command from checkout root |
| --- | --- |
| MCP stdio server | `python -m pip install ".[mcp]"` |
| CAD recipes and engineering drawings | `python -m pip install ".[cad]"` |
| Online video search/download | `python -m pip install ".[video]"` |
| Tests, lint and MCP smoke test | `python -m pip install ".[dev,mcp]"` |
| All runtime extras | `python -m pip install ".[cad,mcp,video]"` |

The extras include the base requirements. The host environment uses headless OpenCV; it does not install Blender, Godot or FFmpeg.

## 3. Check external tools

```sh
python scripts/env_discovery.py
python scripts/workspace_coordinator.py --help
```

Missing optional executables appear as `null`. Discovery checks overrides, PATH and platform-specific locations, including common Windows program folders. Set overrides to **executable files**, not directories, in the shell or MCP client that starts the scripts.

| Variable | Used for |
| --- | --- |
| `BLENDER_EXE` | Blender 4.x/5.x workers, rendering and daemon |
| `GODOT_EXE` / `GODOT_CONSOLE_EXE` | Godot 4 GUI and CLI; Windows can also use a sibling `_console.exe` |
| `FFMPEG_EXE` / `FFPROBE_EXE` | Video extraction, encoding and media inspection |
| `YTDLP_EXE` | Online video search and downloads |
| `REVERSE3D_PYTHON` | Interpreter probed by environment discovery |

On Windows, `REVERSE3D_EXTRA_ROOT` optionally changes the secondary search root (default `D:/`). Set it to a directory containing `Tools`, `Program Files`, `Steam` or `Downloads`, rather than to an executable.

`cad_ready` checks imports in the **discovered** Python, which may differ from the current environment. It does not change the process running a script. Check that interpreter with `python -c "import sys; print(sys.executable)"`. Blender runs its own Python; `bpy`, `bmesh` and `mathutils` belong there. Contact sheets and previews may also need Pillow in that interpreter.

## 4. Start a session

Restart the agent in your modeling project and invoke `$reverse-3d` or `/reverse-3d`. Specify the skill root, Python executable and a separate writable workspace. Installing a skill does not register an MCP server. See [MCP setup](mcp-server.md) if you want tool calls instead of shell commands.

Keep project outputs private by default. Reports can include absolute paths, image metadata and source URLs. Other local state may include `~/.reverse3d_library/`, `~/.reverse3d_memory/`, `~/.reverse3d_component_vault/`, `~/.reverse3d_hdri_cache/` and a render lock at `~/.reverse3d_gpu_render.lock`. Reconciliation can save lessons from verdicts across projects.
