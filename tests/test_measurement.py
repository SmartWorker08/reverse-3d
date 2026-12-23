import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from calibrate_and_contour import calibrate_ortho_and_extract_profile
from harvest_web_refs import sample_color_swatch
from non_visual_metrics import ciede2000
from pro_ecosystem_bridge import solve_scene_spatial_constraints
from texture_pipeline import generate_portable_pbr_tile_set
from visual_diff import compare_render_to_reference


@pytest.fixture
def plate(tmp_path):
    path = tmp_path / "plate.png"
    img = Image.new("RGBA", (320, 200))
    ImageDraw.Draw(img).rectangle((60, 50, 260, 150), fill="#4080FF")
    img.save(path)
    return path


@pytest.mark.parametrize("distance,flipped", [(100, False), (-100, True)])
def test_two_anchor_profile(plate, tmp_path, distance, flipped):
    out = tmp_path / "profile"
    calibrate_ortho_and_extract_profile(
        plate, out, (60, 150), (0, 0), (260, 150), (distance, 0), bg_mode="alpha"
    )
    lut = json.loads((out / "profile_lut.json").read_text())
    assert lut["px_per_mm"] == 2
    assert lut["origin_uv_px"] == [60, 150]
    assert lut["flip_horizontal_axis"] is flipped
    assert lut["station_lut"] and lut["contours_mm"]
    assert all(Path(path).is_file() for path in lut["files"].values())


def test_calibration_rejects_coincident_anchors(plate, tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        calibrate_ortho_and_extract_profile(plate, tmp_path, (20, 20), (0, 0), (20, 20), (10, 0))


def test_identical_silhouettes(plate, tmp_path):
    metrics = compare_render_to_reference(plate, plate, tmp_path, align_mode="none")
    assert metrics["silhouette_iou"] == 1
    assert metrics["contour_mean_error_px"] == 0
    assert Path(metrics["diff_4panel_png"]).is_file()


def test_swatch_uses_crop_and_linearizes(plate):
    result = sample_color_swatch(plate, (100, 75, 20, 20))
    assert result["srgb_hex"] == "#4080FF"
    assert result["sampled_pixels"] == 400
    assert result["linear_rgb"] == pytest.approx([0.051269, 0.215861, 1], abs=1e-6)


def test_color_distance():
    assert ciede2000("#4080FF", "#4080FF") == 0
    assert ciede2000("#000000", "#FFFFFF") == pytest.approx(100, abs=0.01)


def test_pbr_tile_packs_metallic_in_blue(tmp_path):
    result = generate_portable_pbr_tile_set(tmp_path, "brushed_anodized", size=64)
    with Image.open(result["orm_occlusion_roughness_metallic_png"]) as orm:
        assert orm.size == (64, 64)
        assert orm.getchannel("B").getextrema() == (216, 216)
    assert Path(result["base_color_png"]).is_file()
    assert Path(result["normal_png"]).is_file()


def test_supported_object_clamped_to_tabletop():
    layout = {"objects": [
        {"id": "desk", "size_mm": [800, 600, 750], "pinned": True},
        {"id": "box", "size_mm": [200, 200, 100], "initial_xyz_mm": [900, 0, 0], "on_top_of": "desk"},
    ]}
    result = solve_scene_spatial_constraints(layout)
    assert result["placements"][1]["xyz_mm"] == [300, 0, 750]
