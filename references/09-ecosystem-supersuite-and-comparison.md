# Mesh analysis, technical drawings and scene tools

Use `pro_ecosystem_bridge.py` with the subcommands below. Measurements are estimates from the supplied data; they are not a substitute for checking the source geometry.

| CLI subcommand | MCP tool | Purpose |
| --- | --- | --- |
| `polyhaven` | `reverse3d_polyhaven_assets` | Search or download HDRIs, textures and models. For texture sets, check the packed ORM channels: red is occlusion, green roughness, blue metallic. |
| `mesh-to-cad` | `reverse3d_mesh_to_cad_fit` | Estimate planes, bilateral symmetry, holes and cross sections. Specify `--units mm` or `--units meters` if the source scale is known. Rebuild the part separately. |
| `cad-engineering` | `reverse3d_cad_engineering_drawings` | Generate drawings and material-based mass estimates. STEP uses hidden-line projection; mesh inputs use crease edges. Check density and watertightness first. |
| `solve-scene-layout` | `reverse3d_scene_solver_and_viewer` | Resolve support, wall and clearance constraints, then orient objects. Check `max_residual_overlap_mm` and inspect actual mesh contacts. |
| `web-viewer` | `reverse3d_scene_solver_and_viewer` | Generate a Three.js inspection page with visibility, wireframe, exploded view and grazing-light controls. It loads modules from a CDN. |
| `vault` | `reverse3d_scene_solver_and_viewer` | List, save or pull reusable parts under `~/.reverse3d_component_vault/`. Verify an asset before saving it. |

## Example: place a box on a desk

Save as `work/layout.json`:

```json
{
  "room_size_mm": [4000, 4000, 2600],
  "objects": [
    {"id": "desk", "size_mm": [800, 600, 750], "pinned": true},
    {"id": "box", "size_mm": [200, 200, 100], "on_top_of": "desk"}
  ]
}
```

```sh
python scripts/pro_ecosystem_bridge.py solve-scene-layout --layout-json work/layout.json
```

The box's base should sit at Z = 750 mm. Use the returned placements when registering assets with `workspace_coordinator.py register-scene-asset`. The layout solver uses bounding boxes, not a physical simulation.
