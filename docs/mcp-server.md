# Local MCP server

[Home](../README.md) / [Installation](installation.md) · [Scripts](scripts.md) · MCP

[reverse_3d_mcp.py](../scripts/reverse_3d_mcp.py) serves 26 tools over [MCP stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports). A client launches the Python process and exchanges protocol messages through stdin and stdout. There is no HTTP endpoint. The server and tools run with the launching user's filesystem access.

## Configure a client

From the checkout, with the virtual environment active:

```sh
python -m pip install ".[mcp]"
python -c "import sys; from pathlib import Path; print(sys.executable); print(Path('scripts/reverse_3d_mcp.py').resolve())"
```

Use those two printed paths as `command` and the first argument. For clients accepting an `mcpServers` JSON object, the configuration looks like this:

```json
{
  "mcpServers": {
    "reverse-3d": {
      "command": "/absolute/path/to/reverse-3d/.venv/bin/python",
      "args": ["/absolute/path/to/reverse-3d/scripts/reverse_3d_mcp.py"]
    }
  }
}
```

On Windows use the environment's `Scripts/python.exe` and forward slashes or escaped backslashes in JSON. Do not rely on shell activation or tilde expansion in client configuration. For a TOML client:

```toml
[mcp_servers.reverse-3d]
command = "/absolute/path/to/reverse-3d/.venv/bin/python"
args = ["/absolute/path/to/reverse-3d/scripts/reverse_3d_mcp.py"]
```

Restart the client and list tools. Running `python scripts/reverse_3d_mcp.py` directly waits for protocol input; use Ctrl+C to stop it. For an automated handshake and tool call, install `.[dev,mcp]` and run `python -m pytest -q tests/test_mcp.py`.

## First calls

These examples show **tool names and arguments**, not raw JSON-RPC envelopes. Paths are on the server machine. Replace the sample directory with an absolute, writable workspace.

1. Call `reverse3d_list_material_presets` with `{}` to read the coordinate contract, material names and CAD operation hints. This does not start Blender.
2. Call `reverse3d_workspace_coord`:

```json
{
  "action": "init",
  "project_dir": "/absolute/path/to/work/stand",
  "asset_id": "stand",
  "display_name": "Desk stand"
}
```

3. Call `reverse3d_generate_textures`:

```json
{
  "mode": "pbr_tile_set",
  "out_dir": "/absolute/path/to/work/stand/textures",
  "pbr_surface_type": "brushed_anodized",
  "size": 512,
  "return_image": false
}
```

Many tools return JSON as text. Image-producing tools may also return inline PNG content. CLI subcommands and MCP actions are not always spelled alike: `register-socket` becomes `register_socket`.

## Operating notes

- **Missing imports:** install extras into the exact interpreter in `command`. The CAD module loads when requested; registering its tool does not mean the kernel is installed.
- **Missing binary:** call `reverse3d_discover_env` with `{}`. Set [overrides](installation.md#3-check-external-tools) in the client process and restart it.
- **Long renders:** check the host's tool timeout, graphics setup and the render lock. A timeout is not evidence that a worker stopped.
- **Trust:** review requests for network downloads, filesystem writes and Blender code execution. The Blender daemon is a separate, optional local process. Read [SECURITY.md](../SECURITY.md) before using it.
