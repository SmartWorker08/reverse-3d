import hashlib
from pathlib import Path

import env_discovery as tools
import workspace_coordinator as ws
from godot_showroom_harness import scaffold_showroom


def test_reinitializing_keeps_board_and_sockets(tmp_path):
    ws.init_project_workspace(tmp_path, "stand", "Desk stand", ["CAD"])
    part = tmp_path / "staging/CAD/foot.json"
    part.write_bytes(b"{}")
    ws.publish_role_update(tmp_path, "CAD", "READY", "PoC-1", [str(part)], next_step="Inspect feet")
    ws.register_attachment_socket(tmp_path, "base", "CAD", [1.23456, 2, 3], [0, 0, 1], 8)

    ws.init_project_workspace(tmp_path, "stand", "Desk stand", ["CAD"])
    state = ws.get_workspace_status(tmp_path)
    assert state["board"]["current_poc_stage"] == "PoC-1"
    role = state["board"]["roles"]["CAD"]
    assert role["status"] == "READY"
    assert role["artifacts"][0]["sha256"] == hashlib.sha256(part.read_bytes()).hexdigest()
    assert state["sockets"]["base"]["xyz_mm"] == [1.235, 2, 3]
    assert state["registered_sockets_count"] == 1
    assert "Inspect feet" in (tmp_path / "coordination/handoffs/CAD_LATEST.md").read_text()


def test_scene_reuses_one_asset_for_two_placements(tmp_path):
    placements = [{"xyz_mm": [x, 0, 0]} for x in (-100, 100)]
    ws.register_scene_asset(tmp_path, "foot", "Foot", "repeated_prop", [40, 40, 10], placements)
    manifest = ws.get_workspace_status(tmp_path)["scene_manifest"]
    foot = manifest["assets"]["foot"]
    assert foot["tier"] == "REPEATED_PROP"
    assert foot["instance_count"] == 2
    assert Path(foot["expected_glb"]) == tmp_path / "assets/foot/output/foot.glb"
    assert (tmp_path / "assets/foot/coordination/board.json").is_file()


def test_showroom_scaffold_only_copies_model(tmp_path):
    model = tmp_path / "part.glb"
    model.write_bytes(b"placeholder for copy test")
    project = tmp_path / "showroom"
    result = scaffold_showroom(project, [model])
    assert Path(result["staged_models"][0]).read_bytes() == model.read_bytes()
    for name in ("studio.gd", "studio.tscn", "project.godot"):
        assert (project / name).is_file()


def test_godot_override_prefers_console_sibling(tmp_path, monkeypatch):
    gui = tmp_path / "Godot.exe"
    console = tmp_path / "Godot_console.exe"
    gui.touch()
    console.touch()
    monkeypatch.delenv("GODOT_CONSOLE_EXE", raising=False)
    monkeypatch.setenv("GODOT_EXE", str(gui))
    assert tools.find_godot(console=False) == str(gui)
    assert tools.find_godot(console=True) == str(console)


def test_windows_program_files_discovery(tmp_path, monkeypatch):
    exe = tmp_path / "Blender Foundation/Blender 5.0/blender.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    monkeypatch.delenv("BLENDER_EXE", raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools.platform, "system", lambda: "Windows")
    assert tools.find_blender() == str(exe)


def test_windows_secondary_root(tmp_path, monkeypatch):
    exe = tmp_path / "secondary/Tools/godot_v4_console.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    for key in ("GODOT_EXE", "GODOT_CONSOLE_EXE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REVERSE3D_EXTRA_ROOT", str(tmp_path / "secondary"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "programs"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(tools, "_windows_system_root", lambda: tmp_path / "system")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools.platform, "system", lambda: "Windows")
    assert tools.find_godot() == str(exe)


def test_interpreter_override_skips_probes(tmp_path, monkeypatch):
    exe = tmp_path / "my python"
    exe.touch()
    monkeypatch.setenv("REVERSE3D_PYTHON", str(exe))
    assert tools.find_cad_python() == str(exe)
