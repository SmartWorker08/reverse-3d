"""Local stdio MCP server for the reverse-3d toolkit."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

if (scripts_dir := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, scripts_dir)

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore

from mcp.types import ImageContent, TextContent

from blender_daemon import DEFAULT_PORT, ensure_daemon_started, is_daemon_alive, rpc_call
from calibrate_and_contour import calibrate_ortho_and_extract_profile, solve_blender_camera_pnp
from env_discovery import discover_all
from godot_showroom_harness import run_godot_gpu_capture, run_godot_headless_check, scaffold_showroom
from gpu_render_studio import run_studio_renders
from harvest_video_frames import harvest_video_keyframes, youtube_search
from harvest_web_refs import download_url, sample_color_swatch, scrape_page_images
from mesh_and_rig_audit import run_mesh_and_rig_audit
from non_visual_metrics import (
    audit_glb_materials_and_textures,
    compare_mesh_slices_to_lut,
    probe_grooves_and_apertures,
)
from texture_pipeline import (
    generate_decal_or_livery_sheet,
    generate_portable_pbr_tile_set,
    generate_tft_dashboard_texture,
    generate_tire_sidewall_normal_map,
)
from scene_and_photo_metrology import (
    calibrate_single_photo_vanishing_points,
    measure_single_view_cross_ratio,
    probe_reference_lighting,
    rectify_planar_surface,
    triangulate_two_views_metric,
)
from pro_ecosystem_bridge import (
    component_vault_action,
    generate_engineering_package,
    generate_interactive_web_viewer,
    polyhaven_download,
    polyhaven_search,
    reverse_fit_mesh_to_cad_features,
    solve_scene_spatial_constraints,
)
from verify_gate import freeze_revision, reconcile_gate, seal_independent_verdict
from visual_diff import compare_render_to_reference
from workspace_coordinator import (
    compose_master_scene,
    get_workspace_status,
    init_project_workspace,
    init_scene_workspace,
    publish_role_update,
    register_attachment_socket,
    register_scene_asset,
)

logging.getLogger("build123d").setLevel(logging.WARNING)

mcp = MCPServer(
    name="reverse-3d-mcp",
    instructions=(
        "Universal 1:1 3D Reverse Engineering MCP toolkit (CAD B-Rep + Blender Class-A + Godot 4 Showroom + "
        "Web/YouTube Reference Harvester + Visual Silhouette/Groove Diff + Dual Independent Verifier Gate). "
        "All modeling dimensions are authored in millimeters (mm) and stored in Blender/GLB/Godot in meters (1.0 = 1m) "
        "with +X forward, +Y left, +Z up, Z=0 ground plane. Never guess unverified dimensions or hidden features: "
        "harvest references first, lock spec_lock.json, progress through PoC-0..PoC-4, use visual_diff & grazing-light "
        "renders, and require TWO independent verifiers (Verifier A + Verifier B) on the frozen SHA-256 revision."
    ),
)


def _json_text(data: Any) -> TextContent:
    return TextContent(type="text", text=json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _image_content(img_path: str | Path, max_width: int = 1600) -> Optional[ImageContent]:
    p = Path(img_path)
    if not p.is_file():
        return None
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return ImageContent(type="image", data=b64, mimeType="image/png")


def _reply(payload: Any, image_path: Optional[str | Path] = None, include_image: bool = True) -> List[TextContent | ImageContent]:
    out: List[TextContent | ImageContent] = [_json_text(payload)]
    if include_image and image_path:
        ic = _image_content(image_path)
        if ic is not None:
            out.append(ic)
    return out


@mcp.tool()
def reverse3d_discover_env() -> str:
    """Discover local Blender 5.x/4.x, Godot 4.x, CAD Python (`build123d`/`trimesh`/`cv2`), FFmpeg, and yt-dlp binaries."""
    return json.dumps(discover_all(), indent=2)


@mcp.tool()
def reverse3d_list_material_presets() -> str:
    """List all 28 OEM-style PBR material presets and declarative CAD recipe operations.

    Call this first when authoring CAD recipes or Blender parts—especially helpful for open-source / smaller LLMs
    to see exact preset names and operation schemas without guessing.
    """
    info = {
        "coordinate_contract": {
            "authoring_units": "millimeters (mm)",
            "exported_glb_units": "meters (1.0 = 1000 mm)",
            "axes_blender": "+X forward, +Y left, +Z up, Z=0 ground plane",
        },
        "oem_material_presets": [
            "oem_gloss_paint_clearcoat", "metallic_flake_paint", "satin_matte_paint",
            "anodized_aluminum", "brushed_stainless", "cnc_lapped_disc", "cast_graphite_alloy",
            "raw_billet_alu", "heat_blued_titanium", "chrome_mirror", "gold_tin_nitride",
            "zinc_fastener", "blued_dark_steel", "carbon_fiber_twill", "satin_abs_plastic",
            "textured_powdercoat", "deep_intake_shadow", "tire_rubber_compound",
            "rubber_sidewall_mark", "knurled_rubber_grip", "grained_seat_vinyl",
            "clear_optical_glass", "smoked_acrylic", "led_drl_emitter", "ruby_taillight_lens",
            "amber_reflector_prism", "pcb_solder_mask", "oled_display_glass",
        ],
        "declarative_cad_base_types": [
            "box (size_mm, center_mm)",
            "rounded_box (size_mm, corner_radius_mm, center_mm)",
            "cylinder (radius_mm, height_mm, axis='X'|'Y'|'Z', center_mm)",
            "extrude_polygon (plane, points_mm, amount_mm, both, fillet_2d_mm)",
            "extrude_svg (plane, svg_path, amount_mm, both)",
            "revolve_profile (profile_rz_mm, angle_deg, axis='X'|'Y'|'Z', center_mm)",
            "loft_sections (sections=[{plane, points_mm|rect_mm|circle_r_mm}], ruled)",
            "involute_gear (teeth, module_mm, width_mm, pressure_angle_deg, helix_angle_deg, bore_radius_mm, hub_radius_mm, hub_height_mm)",
            "helical_spring (coil_radius_mm, wire_radius_mm, pitch_mm, height_mm, ground_flat_ends)",
            "sweep_profile_3d (path_3d_mm, pipe_outer_inner_mm | circle_r_mm | rect_mm | points_mm, spline, fillet_path_mm)",
        ],
        "declarative_cad_operations": [
            "pocket_rect (plane, size_mm, depth_mm, corner_radius_mm, at_2d_mm)",
            "pocket_polygon (plane, points_mm, depth_mm, fillet_2d_mm)",
            "groove_path (plane, path_2d_mm, width_mm, depth_mm, spline)  <-- Einkerbungen / panel lines!",
            "through_hole (plane, radius_mm, locations_2d_mm, depth_mm, both)",
            "counterbore_hole (plane, hole_radius_mm, cbore_radius_mm, cbore_depth_mm, locations_2d_mm)",
            "polar_hole_pattern (plane, count, pitch_radius_mm, hole_radius_mm, start_angle_deg, center_2d_mm)",
            "grid_slot_vents (plane, cols, rows, pitch_mm, slot_size_mm, pill_rounded, center_2d_mm)",
            "heatsink_fin_stack (plane, count, pitch_mm, thickness_mm, span_mm, depth_mm, mode='subtract_channels'|'add_fins')",
            "hex_honeycomb_grille (plane, cols, rows, cell_radius_mm, wall_thickness_mm, depth_mm)",
            "emboss_text / engrave_text (plane, text, font_size_mm, height_mm, at_2d_mm)",
            "boolean_add_box / boolean_sub_box / boolean_add_cylinder / boolean_sub_cylinder",
            "fillet (radius_mm, edges='all'|'vertical_z'|'top_z'|'bottom_z'|'length_range')",
            "chamfer (length_mm, edges='all'|'top_z'|'bottom_z'|...)",
            "shell_hollow (thickness_mm, open_face='bottom_z'|'top_z'|'front_x'|'rear_x')",
        ],
        "studio_render_modes": [
            "standard", "product_hero", "grazing", "zebra_tunnel",
            "clay", "wireframe_clay", "exploded", "mirror", "custom",
        ],
        "blender_master_kit_helpers": [
            "import_cad_glb (quad conversion + centered local mechanical pivot + weighted normals)",
            "build_class_a_guide_surface + conform_panel_to_guide (Guide-Mesh + Shrinkwrap + Normal Transfer)",
            "build_subd_ergonomic_cage (clean quad Sub-D cage + edge creases)",
            "create_stitched_seam (3D upholstery thread stitches along curve)",
            "create_tig_weld_bead (stacked-dime 3D TIG weld bead)",
            "route_port_to_port_line / route_corrugated_or_braided_line",
            "create_roller_chain (O(1)-instanced drive chain around sprockets)",
            "build_optical_lens_assembly (thick IOR=1.49 refractive lens + reflector)",
            "place_shared_instances (O(1)-memory human-editable Alt+D linked duplicates)",
        ],
    }
    return json.dumps(info, indent=2)


@mcp.tool()
def reverse3d_harvest_web(
    mode: str,
    out_dir: str = "",
    urls: Optional[List[str]] = None,
    page_url: str = "",
    min_width: int = 600,
    max_images: int = 35,
    filter_regex: str = "",
    swatch_image: str = "",
    swatch_crop_xywh: Optional[List[int]] = None,
) -> str:
    """Harvest web reference images, OEM galleries, EXIF focal lengths, and true diffuse sRGB/Linear paint swatches.

    Args:
        mode: 'download' (requires urls & out_dir), 'scrape' (requires page_url & out_dir), or 'swatch' (requires swatch_image).
        out_dir: Destination folder for downloaded references & SHA-256 manifest.
        urls: Direct asset URLs to download when mode='download'.
        page_url: Manufacturer, press-kit, or gallery webpage URL when mode='scrape'.
        min_width: Minimum pixel width filter for scraped images.
        max_images: Max images to harvest from webpage.
        filter_regex: Optional regex filter on candidate image URLs.
        swatch_image: Local reference photo path when mode='swatch'.
        swatch_crop_xywh: Optional [x, y, w, h] pixel crop of diffuse painted surface when mode='swatch'.
    """
    m = mode.lower()
    if m == "download":
        out = Path(out_dir)
        results = [download_url(u, out, prefix=f"ref{i:02d}") for i, u in enumerate(urls or [])]
        (out / "download_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return json.dumps({"downloaded": sum(1 for r in results if r.get("ok")), "results": results}, indent=2)
    if m == "scrape":
        res = scrape_page_images(
            page_url,
            Path(out_dir),
            min_width=min_width,
            max_images=max_images,
            filter_regex=filter_regex or None,
        )
        return json.dumps(res, indent=2)
    if m == "swatch":
        crop = tuple(swatch_crop_xywh[:4]) if swatch_crop_xywh and len(swatch_crop_xywh) == 4 else None  # type: ignore
        return json.dumps(sample_color_swatch(Path(swatch_image), crop), indent=2)
    raise ValueError(f"Unknown mode '{mode}'. Use 'download', 'scrape', or 'swatch'.")


@mcp.tool()
def reverse3d_harvest_youtube(
    mode: str,
    query: str = "",
    source: str = "",
    out_dir: str = "",
    max_results: int = 8,
    max_frames: int = 16,
    sample_fps: float = 1.0,
    timestamps: Optional[List[float]] = None,
    section: str = "",
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Search YouTube walkaround/review/teardown videos or extract crisp, deduplicated 4K reference keyframes.

    Args:
        mode: 'search' (requires query) or 'harvest' (requires source URL/file & out_dir).
        query: Search string for YouTube (e.g. 'Ducati Panigale V4S 2027 4K walkaround close up details').
        source: YouTube video URL or local video path when mode='harvest'.
        out_dir: Folder where lossless PNG keyframes and video_contact_sheet.png are saved.
        max_results: Number of YouTube videos to list when mode='search'.
        max_frames: Number of sharp, angle-diverse keyframes to extract when mode='harvest'.
        sample_fps: Frame scan rate per second.
        timestamps: Optional exact timestamps in seconds to capture at full native resolution.
        section: Optional time slice e.g. '00:25-01:55' to download rapidly without pulling an entire 30-min video.
        return_image: Return the labeled timestamp contact sheet inline as MCP ImageContent.
    """
    m = mode.lower()
    if m == "search":
        return _reply(youtube_search(query, max_results=max_results), include_image=False)
    if m == "harvest":
        res = harvest_video_keyframes(
            source,
            Path(out_dir),
            max_frames=max_frames,
            sample_fps=sample_fps,
            timestamps=timestamps,
            section=section or None,
        )
        return _reply(res, image_path=res.get("contact_sheet"), include_image=return_image)
    raise ValueError(f"Unknown mode '{mode}'. Use 'search' or 'harvest'.")


@mcp.tool()
def reverse3d_calibrate_and_contour(
    mode: str,
    image_path: str = "",
    out_dir: str = "",
    anchor_a_uv: Optional[List[float]] = None,
    anchor_a_mm: Optional[List[float]] = None,
    anchor_b_uv: Optional[List[float]] = None,
    anchor_b_mm: Optional[List[float]] = None,
    h_axis: str = "X_mm",
    v_axis: str = "Z_mm",
    stations: int = 48,
    pnp_spec: Optional[Dict[str, Any]] = None,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Calibrate pixel-to-millimeter scale + extract SVG silhouette & station LUT, or solve 3D Blender camera PnP.

    Args:
        mode: 'ortho_profile' (extracts SVG + millimeter LUT + millimeter ruler grid image) or 'solve_pnp'.
        image_path: Reference image path for 'ortho_profile'.
        out_dir: Output folder for 'ortho_profile'.
        anchor_a_uv: [u_px, v_px] of Landmark A in image (e.g. rear axle center or left chassis corner).
        anchor_a_mm: [h_mm, v_mm] physical millimeter coordinates of Landmark A.
        anchor_b_uv: [u_px, v_px] of Landmark B in image (e.g. front axle center or right chassis corner).
        anchor_b_mm: [h_mm, v_mm] physical millimeter coordinates of Landmark B.
        h_axis: Horizontal axis name (e.g. 'X_mm' or 'Y_mm').
        v_axis: Vertical axis name (e.g. 'Z_mm').
        stations: Number of sampled profile stations in profile_lut.json.
        pnp_spec: Dict with {image_size_px:[w,h], focal_mm_35eq:85, points_3d_mm:[[x,y,z],...], points_2d_px:[[u,v],...]} when mode='solve_pnp'.
        return_image: Return calibrated millimeter-ruler overlay PNG inline.
    """
    m = mode.lower()
    if m == "ortho_profile":
        if not (anchor_a_uv and anchor_a_mm and anchor_b_uv and anchor_b_mm):
            raise ValueError("ortho_profile requires anchor_a_uv, anchor_a_mm, anchor_b_uv, anchor_b_mm.")
        res = calibrate_ortho_and_extract_profile(
            Path(image_path),
            Path(out_dir),
            (anchor_a_uv[0], anchor_a_uv[1]),
            (anchor_a_mm[0], anchor_a_mm[1]),
            (anchor_b_uv[0], anchor_b_uv[1]),
            (anchor_b_mm[0], anchor_b_mm[1]),
            h_axis_label=h_axis,
            v_axis_label=v_axis,
            stations=stations,
        )
        return _reply(res, image_path=res["files"]["ruler_overlay_png"], include_image=return_image)
    if m == "solve_pnp":
        if not pnp_spec:
            raise ValueError("solve_pnp requires pnp_spec dict.")
        w_px, h_px = pnp_spec["image_size_px"]
        res = solve_blender_camera_pnp(
            int(w_px),
            int(h_px),
            pnp_spec["points_3d_mm"],
            pnp_spec["points_2d_px"],
            focal_mm_35eq=float(pnp_spec.get("focal_mm_35eq", 85.0)),
            sensor_width_mm=float(pnp_spec.get("sensor_width_mm", 36.0)),
        )
        return _reply(res, include_image=False)
    raise ValueError(f"Unknown mode '{mode}'. Use 'ortho_profile' or 'solve_pnp'.")


@mcp.tool()
def reverse3d_build_cad_part(
    recipe: Dict[str, Any],
    out_dir: str,
    part_name: str,
    deflection_mm: float = 0.05,
) -> str:
    """Compile a declarative JSON B-Rep CAD recipe (in millimeters) via build123d/OpenCASCADE to STEP + metric GLB/STL.

    Supports recessed Einkerbungen (`groove_path`),
    pockets, counterbores, polar bolt/drill circles, vent grids, raised/engraved text, fillets, and chamfers.
    """
    # Keep the optional OpenCASCADE stack out of non-CAD sessions.
    from cad_kernel_helper import build_part_from_recipe, export_brep_to_metric_meshes

    part = build_part_from_recipe(recipe)
    rep = export_brep_to_metric_meshes(
        part,
        Path(out_dir),
        part_name=part_name,
        linear_deflection_mm=deflection_mm,
    )
    return json.dumps(rep, indent=2)


@mcp.tool()
def reverse3d_blender_daemon(
    action: str,
    code: str = "",
    file_path: str = "",
    preview_out_png: str = "",
    port: int = DEFAULT_PORT,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Interact with the persistent Blender 5.x RPC daemon for fast PoC geometry iteration.

    Args:
        action: 'start', 'status', 'summary', 'exec' (runs `code` or `file_path`), 'preview' (renders 4-view clay contact sheet), or 'stop'.
        code: Inline Blender Python code to execute when action='exec'.
        file_path: Python script path to execute inside the live Blender daemon when action='exec'.
        preview_out_png: Output PNG path when action='preview'.
        port: Localhost TCP port (default 19876).
        return_image: Return 4-view preview PNG inline when action='preview'.
    """
    act = action.lower()
    if act == "start":
        return _reply(ensure_daemon_started(port), include_image=False)
    if act == "status":
        alive = is_daemon_alive(port)
        return _reply(rpc_call({"action": "ping"}, port) if alive else {"ok": False, "alive": False}, include_image=False)
    if act == "summary":
        ensure_daemon_started(port)
        return _reply(rpc_call({"action": "summary"}, port), include_image=False)
    if act == "exec":
        ensure_daemon_started(port)
        res = rpc_call({"action": "exec", "code": code or None, "file": file_path or None}, port)
        return _reply(res, include_image=False)
    if act == "preview":
        if not preview_out_png:
            raise ValueError("preview_out_png is required when action='preview'.")
        ensure_daemon_started(port)
        res = rpc_call({"action": "preview", "out_png": preview_out_png}, port)
        return _reply(res, image_path=res.get("preview_png"), include_image=return_image)
    if act == "stop":
        if is_daemon_alive(port):
            return _reply(rpc_call({"action": "shutdown"}, port), include_image=False)
        return _reply({"ok": True, "status": "not_running"}, include_image=False)
    raise ValueError(f"Unknown action '{action}'.")


@mcp.tool()
def reverse3d_render_inspection(
    model_path: str,
    out_dir: str,
    mode: str = "standard",
    samples: int = 64,
    width: int = 1600,
    height: int = 1080,
    cameras: Optional[List[Dict[str, Any]]] = None,
    denoise: bool = False,
    exposure: float = 0.0,
    explode_factor: float = 0.55,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Run GPU-serialized Blender Cycles (OptiX/CUDA) multi-pass studio & diagnostic renders and return contact sheet inline.

    Args:
        model_path: Path to .blend, .glb, .stl, or .obj file.
        out_dir: Output directory for lossless 16-bit PNGs, contact sheet, and SHA-256 manifest.
        mode: 'standard', 'product_hero' (negative-fill studio flags for deep mirror-black inlays & metallic sheen!),
              'grazing' (raking strip-light for Einkerbungen!), 'zebra_tunnel' (Class-A reflection ribs),
              'clay' (matte relief check), 'wireframe_clay' (pro-modeler quad topology & part tint audit!),
              'exploded' (non-destructive 'Innenleben' internal assembly view), 'mirror' (raytraced floor mirror),
              or 'custom' (requires cameras list).
        samples: Cycles sample count (default 64; use 96-160 for final macro/material signoff).
        width: Render pixel width.
        height: Render pixel height.
        cameras: Custom camera list when mode='custom'.
        denoise: Keep False on grazing/macro typography passes so fine grooves & letters are never smeared.
        exposure: Exposure EV adjustment.
        explode_factor: Radial sub-assembly separation factor when mode='exploded'.
        return_image: Return the rendered multi-angle contact sheet inline as MCP ImageContent.
    """
    res = run_studio_renders(
        Path(model_path),
        Path(out_dir),
        mode=mode,
        samples=samples,
        resolution=[width, height],
        cameras=cameras,
        denoise=denoise,
        exposure=exposure,
        explode_factor=explode_factor,
    )
    return _reply(res, image_path=res.get("contact_sheet"), include_image=return_image)


@mcp.tool()
def reverse3d_visual_diff(
    reference_path: str,
    render_path: str,
    out_dir: str,
    align_mode: str = "auto_bbox",
    calibration_lut_path: str = "",
    ref_anchors_uv: Optional[List[List[float]]] = None,
    ren_anchors_uv: Optional[List[List[float]]] = None,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Compare a model render against a ground-truth reference image: computes Silhouette IoU, Internal Groove Edge F1,
    localized millimeter defect clusters (`MISSING_MODEL_VOLUME`, `EXCESS_MODEL_BULGE`, `MISSING_INTERNAL_GROOVE`),
    and returns the 4-panel visual diagnostic overlay inline!
    """
    origin_uv = None
    px_per_mm = None
    flip_h = False
    h_lbl, v_lbl = "X_mm", "Z_mm"
    if calibration_lut_path:
        lut = json.loads(Path(calibration_lut_path).read_text(encoding="utf-8"))
        origin_uv = tuple(lut["origin_uv_px"])  # type: ignore
        px_per_mm = float(lut["px_per_mm"])
        flip_h = bool(lut.get("flip_horizontal_axis", False))
        h_lbl = lut.get("axes", {}).get("horizontal", "X_mm")
        v_lbl = lut.get("axes", {}).get("vertical", "Z_mm")

    res = compare_render_to_reference(
        Path(reference_path),
        Path(render_path),
        Path(out_dir),
        align_mode=align_mode,
        ref_anchors_uv=ref_anchors_uv,
        ren_anchors_uv=ren_anchors_uv,
        origin_uv=origin_uv,
        px_per_mm=px_per_mm,
        flip_h=flip_h,
        h_axis_label=h_lbl,
        v_axis_label=v_lbl,
    )
    return _reply(res, image_path=res.get("diff_4panel_png"), include_image=return_image)


@mcp.tool()
def reverse3d_mesh_audit(
    model_path: str,
    out_json: str,
    spec_lock_path: str = "",
) -> str:
    """Run hard technical geometry audit: <=1.0mm dimension tolerances, manifold/degenerate topology, cross-assembly
    BVH volumetric clashes, routed cable/hose port seating, and M50_* articulation rig contract.
    """
    rep = run_mesh_and_rig_audit(
        Path(model_path),
        Path(out_json),
        Path(spec_lock_path) if spec_lock_path else None,
    )
    summary = {k: v for k, v in rep.items() if k != "meshes"}
    summary["full_report_path"] = str(Path(out_json).resolve())
    return json.dumps(summary, indent=2)


@mcp.tool()
def reverse3d_godot_showroom(
    action: str,
    project_dir: str,
    glb_paths: Optional[List[str]] = None,
    out_dir: str = "",
    model_name: str = "",
    width: int = 1600,
    height: int = 1000,
    turntable_frames: int = 72,
    fps: int = 30,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Scaffold an interactive Godot 4 Showroom, verify headless GLB import, or capture real-GPU stills + 360° MP4 video.

    Args:
        action: 'scaffold' (requires glb_paths), 'check' (headless import & mesh audit), or 'capture' (invisible-HWND real-GPU 6-angle PNGs + MP4 turntable).
        project_dir: Godot 4 showroom project folder.
        glb_paths: List of .glb files to stage into the showroom when action='scaffold'.
        out_dir: Output folder for logs, PNG renders, contact sheet, and MP4 turntable.
        model_name: Optional GLB filename filter if multiple models are staged.
        width: Viewport capture width.
        height: Viewport capture height.
        turntable_frames: Number of 360-degree turntable frames to record (0 to skip video; 72 = smooth 2.4s 360° MP4).
        fps: Turntable video framerate.
        return_image: Return Godot 4 real-time GPU contact sheet inline when action='capture'.
    """
    act = action.lower()
    if act == "scaffold":
        if not glb_paths:
            raise ValueError("glb_paths required for action='scaffold'.")
        return _reply(scaffold_showroom(Path(project_dir), [Path(p) for p in glb_paths]), include_image=False)
    if act == "check":
        return _reply(run_godot_headless_check(Path(project_dir), Path(out_dir or project_dir), model_name), include_image=False)
    if act == "capture":
        if not out_dir:
            raise ValueError("out_dir required for action='capture'.")
        res = run_godot_gpu_capture(
            Path(project_dir),
            Path(out_dir),
            model_name=model_name,
            resolution=[width, height],
            turntable_frames=turntable_frames,
            fps=fps,
        )
        return _reply(res, image_path=res.get("contact_sheet"), include_image=return_image)
    raise ValueError(f"Unknown action '{action}'. Use 'scaffold', 'check', or 'capture'.")


@mcp.tool()
def reverse3d_verify_gate(
    action: str,
    project_root: str = "",
    asset_id: str = "",
    rev_label: str = "",
    blend_path: str = "",
    glb_path: str = "",
    spec_lock_path: str = "",
    builder_id: str = "builder_main",
    revision_dir: str = "",
    verdict_payload: Optional[Dict[str, Any]] = None,
    mesh_audit_json: str = "",
    godot_verify_json: str = "",
) -> str:
    """Freeze SHA-256 tracked revisions, seal independent Verifier A/B verdicts, or run unanimous reconciliation gate.

    Args:
        action: 'freeze', 'seal', or 'reconcile'.
    """
    act = action.lower()
    if act == "freeze":
        res = freeze_revision(
            Path(project_root),
            asset_id,
            rev_label,
            Path(blend_path),
            Path(glb_path),
            Path(spec_lock_path),
            builder_id=builder_id,
        )
        return json.dumps(res, indent=2)
    if act == "seal":
        if not verdict_payload:
            raise ValueError("verdict_payload dict required for action='seal'.")
        res = seal_independent_verdict(
            Path(revision_dir),
            slot=verdict_payload["slot"],
            verifier_id=verdict_payload["verifier_id"],
            result=verdict_payload["result"],
            inspected_images=verdict_payload["inspected_images"],
            inspected_references=verdict_payload["inspected_references"],
            observations=verdict_payload.get("observations", []),
            domain_scores=verdict_payload.get("domain_scores", {}),
        )
        return json.dumps(res, indent=2)
    if act == "reconcile":
        res = reconcile_gate(Path(revision_dir), Path(mesh_audit_json), Path(godot_verify_json))
        return json.dumps(res, indent=2)
    raise ValueError(f"Unknown action '{action}'. Use 'freeze', 'seal', or 'reconcile'.")


@mcp.tool()
def reverse3d_non_visual_audit(
    mode: str,
    model_path: str,
    profile_lut_path: str = "",
    tolerance_mm: float = 8.0,
    groove_probes: Optional[List[Dict[str, Any]]] = None,
    expected_swatches: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Model-agnostic NON-VISUAL deterministic tests (ideal for Open-Source LLMs like DeepSeek/Qwen and blind math proof!).

    Args:
        mode:
          - 'slice_vs_lut': Slices 3D mesh across exact world planes and reports millimeter residuals vs profile_lut.json.
          - 'probe_grooves': Fires dense ray combs across Einkerbungen (grooves/seams) & vents to measure physical trench depth in mm!
          - 'texture_and_color': Computes perceptual CIEDE2000 Delta-E color accuracy + embedded GLB texture resolution & sharpness!
        model_path: Path to .glb or _m.stl model.
        profile_lut_path: Path to profile_lut.json when mode='slice_vs_lut'.
        tolerance_mm: Station residual pass threshold in mm when mode='slice_vs_lut'.
        groove_probes: List of ray-comb probe dicts when mode='probe_grooves'.
        expected_swatches: List of {material_substring, target_hex, max_delta_e} when mode='texture_and_color'.
    """
    m = mode.lower()
    with contextlib.redirect_stdout(sys.stderr):
        if m == "slice_vs_lut":
            res = compare_mesh_slices_to_lut(Path(model_path), Path(profile_lut_path), tolerance_mm=tolerance_mm)
        elif m == "probe_grooves":
            res = probe_grooves_and_apertures(Path(model_path), groove_probes or [])
        elif m == "texture_and_color":
            res = audit_glb_materials_and_textures(Path(model_path), expected_swatches=expected_swatches)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'slice_vs_lut', 'probe_grooves', or 'texture_and_color'.")
    return json.dumps(res, indent=2)


@mcp.tool()
def reverse3d_generate_textures(
    mode: str,
    out_dir: str,
    name: str = "tex_asset",
    decal_spec: Optional[Dict[str, Any]] = None,
    dash_title: str = "RACE  •  TRACK  EVO",
    accent_hex: str = "#E31218",
    tire_top_label: str = "PIRELLI   DIABLO SUPERCORSA SP",
    tire_bottom_label: str = "200/60 ZR17 M/C (80W)   TUBELESS",
    pbr_surface_type: str = "carbon_twill_2x2",
    base_hex: str = "#26282D",
    size: int = 2048,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Synthesize high-resolution 2K/4K glTF-ready PBR textures, decals, illuminated TFT screens, & embossed tire normal maps.

    Args:
        mode: 'decal_sheet' (requires decal_spec), 'tft_dashboard', 'tire_sidewall', or 'pbr_tile_set'.
    """
    m = mode.lower()
    out = Path(out_dir)
    if m == "decal_sheet":
        spec = decal_spec or {}
        res = generate_decal_or_livery_sheet(
            out,
            name=spec.get("name", name),
            width=int(spec.get("width", size)),
            height=int(spec.get("height", size // 2)),
            bg_rgba=tuple(spec.get("bg_rgba", [0, 0, 0, 0])),  # type: ignore
            elements=spec.get("elements", []),
        )
        return _reply(res, image_path=res.get("base_color_png"), include_image=return_image)
    if m == "tft_dashboard":
        res = generate_tft_dashboard_texture(out, name=name, brand_title=dash_title, accent_hex=accent_hex)
        return _reply(res, image_path=res.get("base_color_png"), include_image=return_image)
    if m == "tire_sidewall":
        res = generate_tire_sidewall_normal_map(out, name=name, size=size, top_label=tire_top_label, bottom_label=tire_bottom_label)
        return _reply(res, image_path=res.get("normal_png"), include_image=return_image)
    if m == "pbr_tile_set":
        res = generate_portable_pbr_tile_set(out, surface_type=pbr_surface_type, size=min(size, 2048), base_hex=base_hex)
        return _reply(res, image_path=res.get("base_color_png"), include_image=return_image)
    raise ValueError(f"Unknown mode '{mode}'.")


@mcp.tool()
def reverse3d_workspace_coord(
    action: str,
    project_dir: str,
    asset_id: str = "",
    display_name: str = "",
    roles: Optional[List[str]] = None,
    socket_id: str = "",
    owner_role: str = "",
    xyz_mm: Optional[List[float]] = None,
    normal_dir: Optional[List[float]] = None,
    diameter_mm: float = 0.0,
    role: str = "",
    status: str = "",
    poc_stage: str = "",
    artifact_paths: Optional[List[str]] = None,
    notes: str = "",
    next_step: str = "",
    scene_asset_spec: Optional[Dict[str, Any]] = None,
) -> str:
    """Multi-agent project blackboard, 3D attachment socket registry (`sockets.json`), and Multi-Object Scene composer.

    Args:
        action: 'init', 'register_socket', 'publish_task', 'status',
                'init_scene' (for multi-object videos/photos/rooms!),
                'register_scene_asset' (scaffolds isolated `assets/<id>/` sub-project + world placements),
                or 'compose_scene' (assembles all built assets into `sources/<scene>.blend` & `output/<scene>.glb` using shared meshes).
    """
    act = action.lower()
    pdir = Path(project_dir)
    if act == "init":
        return json.dumps(init_project_workspace(pdir, asset_id, display_name, roles), indent=2)
    if act == "register_socket":
        return json.dumps(
            register_attachment_socket(pdir, socket_id, owner_role, xyz_mm or [0, 0, 0], normal_dir or [1, 0, 0], diameter_mm, notes),
            indent=2,
        )
    if act == "publish_task":
        return json.dumps(
            publish_role_update(pdir, role, status, poc_stage or None, artifact_paths, notes, next_step),
            indent=2,
        )
    if act == "status":
        return json.dumps(get_workspace_status(pdir), indent=2)
    if act == "init_scene":
        return json.dumps(init_scene_workspace(pdir, asset_id or pdir.name, display_name or pdir.name), indent=2)
    if act == "register_scene_asset":
        spec = scene_asset_spec or {}
        return json.dumps(
            register_scene_asset(
                pdir,
                spec.get("asset_id", asset_id),
                spec.get("display_name", display_name or asset_id),
                spec.get("tier", "HERO"),
                spec.get("expected_size_mm", [100, 100, 100]),
                spec.get("placements", []),
                spec.get("notes", notes),
            ),
            indent=2,
        )
    if act == "compose_scene":
        return json.dumps(compose_master_scene(pdir), indent=2)
    raise ValueError(f"Unknown action '{action}'.")


@mcp.tool()
def reverse3d_photo_and_scene_metrology(
    mode: str,
    image_path: str = "",
    image_b_path: str = "",
    out_dir: str = "",
    spec: Optional[Dict[str, Any]] = None,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Recover exact 3D metric geometry, focal length, camera pose, rectified textures, or lighting from single photos, casual multi-angle photos, or raw video frames!

    Args:
        mode:
          - 'single_photo_vp': fSpy 2/3-vanishing-point camera calibration (`spec` needs `x_lines_uv`, `y_lines_uv`, optional `z_lines_uv`, `origin_uv`, `reference_segment`).
          - 'cross_ratio_measure': Criminisi single-view height metrology (`spec` needs `horizon_p1_uv`, `horizon_p2_uv`, `vertical_vp_uv`, `ref_base_uv`, `ref_top_uv`, `ref_height_mm`, `targets`).
          - 'rectify_plane': Unwarp angled planar surface into true metric orthographic blueprint & texture PNG (`spec` needs `corners_tl_tr_br_bl_uv`, `width_mm`, `height_mm`, `px_per_mm`).
          - 'multiview_triangulate': SIFT + Essential-Matrix RANSAC 3D metric point-cloud triangulation from 2 photos or video frames (`image_path`, `image_b_path`, `out_dir`, optional `spec`: `lens_mm_35eq`, `scale_distance_mm`, `scale_points_uv`).
          - 'lighting_probe': Estimate dominant light angle, highlight/midtone contrast & Kelvin white balance from a reference photo.
    """
    m = mode.lower()
    cfg = spec or {}
    if m == "single_photo_vp":
        res = calibrate_single_photo_vanishing_points(
            Path(image_path),
            Path(out_dir),
            cfg["x_lines_uv"],
            cfg["y_lines_uv"],
            cfg.get("z_lines_uv"),
            tuple(cfg["origin_uv"]) if cfg.get("origin_uv") else None,  # type: ignore
            cfg.get("reference_segment"),
        )
        return _reply(res, image_path=res.get("overlay_png"), include_image=return_image)
    if m == "cross_ratio_measure":
        res = measure_single_view_cross_ratio(
            tuple(cfg["horizon_p1_uv"]),  # type: ignore
            tuple(cfg["horizon_p2_uv"]),  # type: ignore
            tuple(cfg["vertical_vp_uv"]) if cfg.get("vertical_vp_uv") else None,  # type: ignore
            tuple(cfg["ref_base_uv"]),  # type: ignore
            tuple(cfg["ref_top_uv"]),  # type: ignore
            float(cfg["ref_height_mm"]),
            cfg["targets"],
        )
        return _reply(res, include_image=False)
    if m == "rectify_plane":
        res = rectify_planar_surface(
            Path(image_path),
            Path(out_dir),
            cfg["corners_tl_tr_br_bl_uv"],
            float(cfg["width_mm"]),
            float(cfg["height_mm"]),
            float(cfg.get("px_per_mm", 8.0)),
        )
        return _reply(res, image_path=res.get("rectified_ruler_overlay_png"), include_image=return_image)
    if m == "multiview_triangulate":
        res = triangulate_two_views_metric(
            Path(image_path),
            Path(image_b_path),
            Path(out_dir),
            float(cfg.get("lens_mm_35eq", 35.0)),
            cfg.get("scale_distance_mm"),
            cfg.get("scale_points_uv"),
        )
        return _reply(res, image_path=res.get("epipolar_matches_png"), include_image=return_image)
    if m == "lighting_probe":
        return _reply(probe_reference_lighting(Path(image_path)), include_image=False)
    raise ValueError(f"Unknown mode '{mode}'.")


@mcp.tool()
def reverse3d_polyhaven_assets(
    mode: str,
    asset_type: str = "textures",
    query: str = "",
    asset_id: str = "",
    out_dir: str = "",
    resolution: str = "2k",
    max_results: int = 15,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Zero-key CC0 Cloud Asset Bridge to Poly Haven (HDRIs, glTF-repacked ORM PBR Scanned Textures & CC0 3D Models).

    Automatically repacks Poly Haven's separate AO + Roughness + Metallic maps into a single glTF-2.0 / Godot-4
    ready `_ORM.png` + `_BaseColor.png` + `_Normal.png` triplet!

    Args:
        mode: 'search' (queries `asset_type` + `query`) or 'download' (requires `asset_id` + `out_dir`).
        asset_type: 'hdris', 'textures', or 'models'.
    """
    m = mode.lower()
    if m == "search":
        return _reply(polyhaven_search(asset_type, query, max_results), include_image=False)
    if m == "download":
        res = polyhaven_download(asset_id, Path(out_dir), resolution=resolution)
        return _reply(res, image_path=res.get("base_color_png"), include_image=return_image)
    raise ValueError(f"Unknown mode '{mode}'. Use 'search' or 'download'.")


@mcp.tool()
def reverse3d_mesh_to_cad_fit(
    mesh_path: str,
    out_dir: str,
    input_units: str = "auto",
    slice_count: int = 9,
) -> str:
    """`mesh2cad` Reverse-Engineering Fitter: extracts symmetries, dominant orthogonal planes, fitted cylindrical bores/bosses
    (estimated center_mm & radius_mm), and multi-height 2D CAD station polygons from ANY raw scan, Sketchfab model, or AI Image-to-3D proxy mesh!
    """
    res = reverse_fit_mesh_to_cad_features(Path(mesh_path), Path(out_dir), input_units=input_units, slice_count=slice_count)
    return json.dumps(res, indent=2)


@mcp.tool()
def reverse3d_cad_engineering_drawings(
    model_path: str,
    out_dir: str,
    material_code: str = "aluminum_6061",
    title: str = "Reverse-3D 1:1 Engineering Package",
) -> str:
    """Estimate engineering volume (`cm³`), mass (`grams`), & Center of Gravity (`mm`), export 3D-slicer `.3mf`,
    and generate an OpenCASCADE HLR 3-View + Isometric Technical Engineering Blueprint (`.svg` and `.dxf`)!
    """
    res = generate_engineering_package(Path(model_path), Path(out_dir), material_code=material_code, title=title)
    return json.dumps(res, indent=2)


@mcp.tool()
def reverse3d_scene_solver_and_viewer(
    mode: str,
    layout_spec: Optional[Dict[str, Any]] = None,
    glb_path: str = "",
    step_path: str = "",
    out_dir: str = "",
    title: str = "Reverse-3D Interactive 1:1 Studio",
    component_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Holodeck-style 3D OBB Scene Spatial Constraint Solver, Standalone Three.js WebGL PBR Inspector, & Persistent 1:1 Component Vault.

    Args:
        mode:
          - 'solve_scene_layout': Resolves `on_top_of`, `against_wall`, `facing`, & `min_clearance_mm` across room/desk objects; check residual overlap.
          - 'web_viewer': Generates a CDN-backed HTML5 Three.js PBR Studio Inspector (`index.html`) with Wireframe, Clay, Exploded-View & Grazing-Light sliders!
          - 'vault_list' / 'vault_save' / 'vault_pull': Persistent verified 1:1 component library (`~/.reverse3d_component_vault`).
    """
    m = mode.lower()
    if m == "solve_scene_layout":
        if not layout_spec:
            raise ValueError("layout_spec dict required for mode='solve_scene_layout'.")
        return json.dumps(solve_scene_spatial_constraints(layout_spec), indent=2)
    if m == "web_viewer":
        return json.dumps(generate_interactive_web_viewer(Path(glb_path), Path(out_dir), title=title), indent=2)
    if m in ("vault_list", "vault_save", "vault_pull"):
        act = m.split("_", 1)[1]
        res = component_vault_action(
            act,
            component_id=component_id,
            glb_path=Path(glb_path) if glb_path else None,
            step_path=Path(step_path) if step_path else None,
            metadata=metadata,
            target_dir=Path(out_dir) if out_dir else None,
        )
        return json.dumps(res, indent=2)
    raise ValueError(f"Unknown mode '{mode}'.")


@mcp.tool()
def reverse3d_export_domain_profile(
    profile: str,
    out_dir: str,
    blend_path: str = "",
    glb_path: str = "",
    step_path: str = "",
    grid_step_mm: float = 8.0,
    printer_process: str = "fdm",
    scale_str: str = "1:1",
    material_code: str = "aluminum_6061",
) -> str:
    """Export a 1:1 Reverse-3D reconstruction into specialized industry domain deliverables:

    Args:
        profile:
          - 'vfx_clean_topology': Eliminates CAD Boolean spiderweb triangle fans on flat faces via coplanar dissolve + orthogonal Quad-Grid bisection (`grid_step_mm`) for clean human-editable Blender wireframes!
          - 'game_dev': Generates Unreal/Unity/Godot Game Pack (`LOD0`, `LOD1`, `LOD2` GLBs, `UCX_*` / `-colonly` convex-hull physics colliders, `UV2_Lightmap` channel, draw-call & VRAM budget report).
          - '3d_print': Runs FDM/SLA/SLS slicer printability audit (watertight manifold check, raycast minimum wall-thickness mm, >45° overhang %, filament/resin gram estimate), applies scale (`1:1`, `1:10`, `1:18`), and exports native millimeter multi-body `.3mf` + per-part binary `.stl`!
          - 'cad_engineering': Uses STEP input for OpenCASCADE HLR 3-View + Isometric `SVG` & `DXF` technical drawings, physical volume (`cm³`), mass (`g`), and Center of Gravity (`mm`).
          - 'web_ar': Requests Draco compression for `.glb` and generates a CDN-backed HTML5 Three.js WebGL PBR Studio Inspector (`index.html`).
    """
    from domain_export_profiles import export_domain_profile

    res = export_domain_profile(
        profile=profile,
        out_dir=Path(out_dir),
        blend_path=Path(blend_path) if blend_path else None,
        glb_path=Path(glb_path) if glb_path else None,
        step_path=Path(step_path) if step_path else None,
        grid_step_mm=grid_step_mm,
        printer_process=printer_process,
        scale_str=scale_str,
        material_code=material_code,
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def reverse3d_extract_photo_pbr(
    mode: str,
    image_path: str = "",
    out_dir: str = "",
    name: str = "",
    material_class: str = "auto",
    crop_xywh: Optional[List[int]] = None,
    output_size: int = 2048,
    make_seamless: bool = False,
    normal_strength: float = 1.0,
    blend_path: str = "",
    object_name: str = "",
    camera_location_m: Optional[List[float]] = None,
    lens_mm: float = 50.0,
    target_m: Optional[List[float]] = None,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """1:1 Photo-to-PBR SVBRDF extractor (delighting, specular-lobe roughness calibration, Frankot-Chellappa Poisson
    height/normal/AO, glTF ORM, seamless tiling) AND exact Blender Camera-Projection photo-to-UV baking!

    Args:
        mode: 'extract' (single-photo SVBRDF decomposition) or 'project_bake' (camera-project photo pixels 1:1 onto UV).
        material_class: 'auto', 'human_skin', 'painted_metal', 'anodized_metal', 'raw_metal', 'leather', 'fabric',
                        'carbon_fiber', 'plastic_satin', or 'wood_stone'.
    """
    from pbr_svbrdf_extractor import bake_camera_projected_photo_to_uv, extract_svbrdf_from_photo

    m = mode.lower()
    if m == "extract":
        res = extract_svbrdf_from_photo(
            Path(image_path),
            Path(out_dir),
            name=name or None,
            material_class=material_class,
            crop_xywh=tuple(crop_xywh) if crop_xywh and len(crop_xywh) == 4 else None,  # type: ignore
            output_size=output_size,
            make_seamless=make_seamless,
            normal_strength=normal_strength,
        )
        return _reply(res, image_path=res["files"].get("svbrdf_preview_sheet"), include_image=return_image)
    if m == "project_bake":
        res = bake_camera_projected_photo_to_uv(
            Path(blend_path),
            object_name,
            Path(image_path),
            Path(out_dir) / f"{name or object_name}_projected_uv.png",
            camera_location_m=camera_location_m or [0.0, -0.5, 0.2],
            lens_mm=lens_mm,
            target_m=target_m or [0.0, 0.0, 0.0],
            bake_resolution=output_size,
        )
        return _reply(res, image_path=res.get("baked_uv_png"), include_image=return_image)
    raise ValueError(f"Unknown mode '{mode}'. Use 'extract' or 'project_bake'.")


@mcp.tool()
def reverse3d_realistic_lookdev_verify(
    mode: str,
    model_path: str = "",
    out_dir: str = "",
    hdri_preset_or_path: str = "studio_neutral",
    hdri_rotation_deg: float = 0.0,
    hdri_strength: float = 1.0,
    include_calibration_rig: bool = True,
    samples: int = 72,
    reference_photo: str = "",
    render_image: str = "",
    ref_crop_xywh: Optional[List[int]] = None,
    ren_crop_xywh: Optional[List[int]] = None,
    max_delta_e: float = 8.5,
    return_image: bool = True,
) -> List[TextContent | ImageContent]:
    """Realistic 32-bit HDRI Look-Dev Renderer (with 18% Grey Sphere, 96% Chrome Sphere & 24-Patch Macbeth Chart)
    + Mathematical Surface/Texture/Shininess/FFT Micro-Grain Parity Verifier for Verifier B!

    Args:
        mode:
          - 'fetch_hdri': Download/cache real 32-bit CC0 HDRI ('studio_neutral', 'outdoor_daylight', 'indoor_loft', 'automotive_garage').
          - 'lookdev_render': Render model under real 32-bit HDRI lighting + Hollywood VFX calibration anchors.
          - 'verify_texture': Compare real photo patch vs realistic-HDRI render patch via CIEDE2000, Specular Shininess Lobe,
            2D Radial FFT Micro-Texture Spectrum Correlation, & Structure-Tensor Grain Anisotropy!
    """
    from realistic_env_and_texture_verifier import (
        fetch_or_cache_hdri,
        render_realistic_hdri_lookdev,
        verify_texture_and_material_parity,
    )

    m = mode.lower()
    if m == "fetch_hdri":
        return _reply(fetch_or_cache_hdri(hdri_preset_or_path), include_image=False)
    if m == "lookdev_render":
        res = render_realistic_hdri_lookdev(
            Path(model_path),
            Path(out_dir),
            hdri_preset_or_path=hdri_preset_or_path,
            hdri_rotation_deg=hdri_rotation_deg,
            hdri_strength=hdri_strength,
            include_calibration_rig=include_calibration_rig,
            samples=samples,
        )
        return _reply(res, image_path=res.get("contact_sheet"), include_image=return_image)
    if m == "verify_texture":
        res = verify_texture_and_material_parity(
            Path(reference_photo),
            Path(render_image),
            Path(out_dir),
            ref_crop_xywh=tuple(ref_crop_xywh) if ref_crop_xywh and len(ref_crop_xywh) == 4 else None,  # type: ignore
            ren_crop_xywh=tuple(ren_crop_xywh) if ren_crop_xywh and len(ren_crop_xywh) == 4 else None,  # type: ignore
            max_delta_e=max_delta_e,
        )
        return _reply(res, image_path=res.get("forensic_overlay_png"), include_image=return_image)
    raise ValueError(f"Unknown mode '{mode}'. Use 'fetch_hdri', 'lookdev_render', or 'verify_texture'.")


@mcp.tool()
def reverse3d_human_and_organic_rig(
    out_dir: str,
    head_mesh_path: str = "",
    base_color_png: str = "",
    roughness_png: str = "",
    normal_png: str = "",
    height16_png: str = "",
    iris_png: str = "",
    skin_hex: str = "#D6A78C",
    iris_hex: str = "#5D7A63",
    ipd_mm: float = 63.0,
    head_height_mm: float = 225.0,
) -> str:
    """Assemble an ultra-realistic Digital Human Head / Organic Look-Dev asset in Blender Cycles:
    RANDOM_WALK_SKIN dermal SSS (hemoglobin radius), dual-lobe sebum coat + Vellus peach-fuzz sheen,
    16-bit micro-pore displacement, anatomically accurate Ø24mm 3-shell refractive eyes (IOR 1.376 cornea + shadow bypass),
    and seamless metric calibration for MICA / DECA / FLAME / MPFB2 / MetaHuman / Hunyuan3D / Scan meshes!
    """
    from organic_human_and_sculpt_kit import setup_digital_double_head

    res = setup_digital_double_head(
        Path(out_dir),
        head_mesh_path=Path(head_mesh_path) if head_mesh_path else None,
        base_color_png=Path(base_color_png) if base_color_png else None,
        roughness_png=Path(roughness_png) if roughness_png else None,
        normal_png=Path(normal_png) if normal_png else None,
        height16_png=Path(height16_png) if height16_png else None,
        iris_png=Path(iris_png) if iris_png else None,
        skin_hex=skin_hex,
        iris_hex=iris_hex,
        ipd_mm=ipd_mm,
        head_height_mm=head_height_mm,
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def reverse3d_asset_library(
    action: str,
    query: str = "",
    kind: str = "textures",
    source: str = "all",
    asset_id: str = "",
    direct_url: str = "",
    resolution: str = "2k",
    target_dir: str = "",
    files: Optional[Dict[str, str]] = None,
    tags: Optional[List[str]] = None,
    remix_spec: Optional[Dict[str, Any]] = None,
) -> str:
    """Persistent local PC Texture & 3D-Model Library (`~/.reverse3d_library/`), Free Multi-Source Internet Harvester
    (ambientCG + Poly Haven + direct URLs; check usage rights before downloading), & PBR Material Remixer!

    Args:
        action:
          - 'search_library': Search cached local textures, 3D models & materials first for instant reuse.
          - 'search_free': Search free internet PBR textures & 3D models across ambientCG + Poly Haven.
          - 'download_free': Download free asset from 'ambientcg', 'polyhaven', or 'direct_url' into `~/.reverse3d_library/` (auto-packs glTF `_ORM.png`!) and optionally copy to `target_dir`.
          - 'save_to_library': Permanently store custom-built/verified textures or 3D parts (`files` dict) into `~/.reverse3d_library/`.
          - 'pull_from_library': Copy a cached library texture set or 3D model into `target_dir`.
          - 'remix_material': Custom-edit any downloaded/library PBR material (`remix_spec`: `base_color`, `out_dir`, `name`, `target_hex`, `roughness_scale`, `roughness_offset`, `metallic_override`, `normal_strength_mult`) to match the target 1:1 and save back into the library!
    """
    from library_and_learning_engine import (
        download_free_asset_to_library,
        pull_asset_from_library,
        remix_pbr_texture_set,
        save_asset_to_library,
        search_free_internet_assets,
        search_local_library,
    )

    act = action.lower()
    if act == "search_library":
        return json.dumps(search_local_library(query=query, kind=kind, tags=tags), indent=2)
    if act == "search_free":
        return json.dumps(search_free_internet_assets(query=query, source=source, kind=kind), indent=2)
    if act == "download_free":
        res = download_free_asset_to_library(
            source=source if source != "all" else "ambientcg",
            asset_id=asset_id,
            kind=kind,
            direct_url=direct_url,
            resolution=resolution,
            tags=tags,
            copy_to_project_dir=Path(target_dir) if target_dir else None,
        )
        return json.dumps(res, indent=2)
    if act == "save_to_library":
        res = save_asset_to_library(
            kind=kind,
            asset_id=asset_id,
            files={k: Path(v) for k, v in (files or {}).items()},
            tags=tags,
            source=source or "custom_built",
        )
        return json.dumps(res, indent=2)
    if act == "pull_from_library":
        return json.dumps(pull_asset_from_library(kind, asset_id, Path(target_dir)), indent=2)
    if act == "remix_material":
        sp = remix_spec or {}
        res = remix_pbr_texture_set(
            Path(sp["base_color"]),
            Path(sp["out_dir"]),
            sp.get("name", asset_id or "remixed_mat"),
            roughness_path=Path(sp["roughness"]) if sp.get("roughness") else None,
            normal_path=Path(sp["normal"]) if sp.get("normal") else None,
            ao_path=Path(sp["ao"]) if sp.get("ao") else None,
            metallic_path=Path(sp["metallic_map"]) if sp.get("metallic_map") else None,
            target_hex=sp.get("target_hex"),
            tint_strength=float(sp.get("tint_strength", 0.65)),
            brightness_mult=float(sp.get("brightness_mult", 1.0)),
            contrast_mult=float(sp.get("contrast_mult", 1.0)),
            roughness_scale=float(sp.get("roughness_scale", 1.0)),
            roughness_offset=float(sp.get("roughness_offset", 0.0)),
            metallic_override=sp.get("metallic_override"),
            normal_strength_mult=float(sp.get("normal_strength_mult", 1.0)),
            save_to_library_tags=tags or ["remixed"],
        )
        return json.dumps(res, indent=2)
    raise ValueError(f"Unknown action '{action}'.")


@mcp.tool()
def reverse3d_self_learning(
    action: str,
    query: str = "",
    domain: str = "general",
    title: str = "",
    mistake: str = "",
    preventive_rule: str = "",
    scope: str = "both",
    project_dir: str = "",
    failed_revision_dir: str = "",
    passed_revision_dir: str = "",
    tags: Optional[List[str]] = None,
    verified_fix: bool = False,
    material_key: str = "",
    pbr_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Self-Evolving Local PC Learning Engine (`~/.reverse3d_memory/` + `<project>/coordination/project_lessons.json`).

    Learns automatically from Verifier A/B rejections, technical failures, and user corrections so the skill
    continuously improves on the user's machine and never repeats past mistakes!

    Args:
        action:
          - 'recall_lessons': Mandatory Step-0 preflight recall returning past preventive rules, calibrated PBR presets, and matching local library assets!
          - 'record_lesson': Log a mistake -> preventive rule into project memory and/or global PC skill memory (`evolved_rules.md`).
          - 'learn_from_verdicts': Auto-harvest all Verifier A/B OPEN issues from `failed_revision_dir` into global/project memory!
          - 'record_material_calibration': Save verified PBR material parameters that passed Verifier B for instant future reuse.
    """
    from library_and_learning_engine import (
        learn_from_verdicts,
        recall_lessons_and_assets,
        record_lesson,
        record_verified_material_calibration,
    )

    act = action.lower()
    if act == "recall_lessons":
        return json.dumps(
            recall_lessons_and_assets(query=query, domain=domain, project_dir=Path(project_dir) if project_dir else None, tags=tags),
            indent=2,
        )
    if act == "record_lesson":
        return json.dumps(
            record_lesson(
                title=title,
                mistake=mistake,
                preventive_rule=preventive_rule,
                domain=domain,
                scope=scope,
                project_dir=Path(project_dir) if project_dir else None,
                tags=tags,
                verified_fix=verified_fix,
            ),
            indent=2,
        )
    if act == "learn_from_verdicts":
        return json.dumps(
            learn_from_verdicts(
                Path(failed_revision_dir),
                passed_revision_dir=Path(passed_revision_dir) if passed_revision_dir else None,
                project_dir=Path(project_dir) if project_dir else None,
            ),
            indent=2,
        )
    if act == "record_material_calibration":
        return json.dumps(record_verified_material_calibration(material_key, domain, pbr_params or {}, notes=preventive_rule), indent=2)
    raise ValueError(f"Unknown action '{action}'.")


if __name__ == "__main__":
    mcp.run(transport="stdio")
