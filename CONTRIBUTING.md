# Contributing to reverse-3d

A small reproducible measurement case is as welcome as a code change. Read the [code of conduct](CODE_OF_CONDUCT.md). For sensitive reports use the [security policy](SECURITY.md), not a public issue.

## Local checks

Fork the repository, create a branch from the default branch and [activate a virtual environment](docs/installation.md). From the repository root:

```sh
python -m pip install ".[dev,mcp]"
ruff check
python -m pytest -q
```

The suite uses synthetic images, temporary projects and a local stdio session. Without the MCP extra the stdio test skips. Core tests must not start Blender, Godot, a GPU job, remote downloads or write to a real user library. Mock optional integrations or use `pytest.importorskip` and document the extra.

## Make the change reviewable

- Keep `SKILL.md` and its linked files in place. Check direct execution with `python scripts/your_script.py --help` and preserve sibling imports.
- State units and axes for new geometry fields. For coordinate changes, include a small known-distance or orientation regression case.
- For CLI or MCP changes, update the [script guide](docs/scripts.md), relevant skill examples and tool tests. Write diagnostics to stderr when serving MCP.
- For Blender or Godot behavior, report the exact application version, input, command and observed result. Distinguish manual checks from test coverage.
- Use small synthetic fixtures. Do not commit generated workspaces, proprietary models, downloaded assets, private paths or unsanitized reports.

Keep the pull request focused. Describe the old and new behavior, link the issue if applicable and list checks actually run. Submit only material you can contribute under the [Apache License 2.0](LICENSE).
