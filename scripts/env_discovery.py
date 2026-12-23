"""Cross-platform binary and Python environment discovery for the reverse-3d skill.

Auto-discovers:
- Blender 4.x / 5.x executable (`BLENDER_EXE` override supported)
- Godot 4.x GUI & console executables (`GODOT_EXE` / `GODOT_CONSOLE_EXE` overrides supported)
- CAD/CV Python interpreter (`REVERSE3D_PYTHON` override supported; prefers Python 3.12/3.13 with `build123d`, `trimesh`, `cv2`)
- FFmpeg / FFprobe (`FFMPEG_EXE` override supported)
- yt-dlp (`YTDLP_EXE` override supported)
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


def _first_existing(candidates: List[Path]) -> Optional[str]:
    for p in candidates:
        try:
            if p and p.is_file():
                return str(p.resolve())
        except OSError:
            continue
    return None


def _windows_system_root() -> Path:
    return Path(os.environ.get("SystemDrive", "C:") + "\\")


def _windows_extra_root() -> Path:
    # Preserve the secondary-drive search while allowing a custom tools volume.
    return Path(os.environ.get("REVERSE3D_EXTRA_ROOT", "D:/"))


def _windows_program_dirs() -> List[Path]:
    return [
        Path(os.environ.get("ProgramFiles", _windows_system_root() / "Program Files")),
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Programs",
        _windows_extra_root() / "Program Files",
    ]


def find_blender() -> Optional[str]:
    env_val = os.environ.get("BLENDER_EXE")
    if env_val and Path(env_val).is_file():
        return str(Path(env_val).resolve())

    which_val = shutil.which("blender")
    if which_val:
        return str(Path(which_val).resolve())

    system = platform.system()
    candidates: List[Path] = []
    if system == "Windows":
        for programs in _windows_program_dirs():
            root = programs / "Blender Foundation"
            if root.is_dir():
                for sub in sorted(root.glob("Blender*"), reverse=True):
                    candidates.append(sub / "blender.exe")
        steam_paths = [
            Path(os.environ.get("ProgramFiles(x86)", _windows_system_root() / "Program Files (x86)"))
            / "Steam/steamapps/common/Blender/blender.exe",
            _windows_extra_root() / "Steam/steamapps/common/Blender/blender.exe",
        ]
        candidates.extend(steam_paths)
    elif system == "Darwin":
        candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
        candidates.append(Path.home() / "Applications/Blender.app/Contents/MacOS/Blender")
    else:
        for p in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"):
            candidates.append(Path(p))

    return _first_existing(candidates)


def find_godot(console: bool = True) -> Optional[str]:
    env_key = "GODOT_CONSOLE_EXE" if console else "GODOT_EXE"
    env_val = os.environ.get(env_key) or os.environ.get("GODOT_EXE")
    if env_val and Path(env_val).is_file():
        p = Path(env_val).resolve()
        if console and not p.name.lower().endswith("_console.exe"):
            sibling = p.with_name(p.stem + "_console" + p.suffix)
            if sibling.is_file():
                return str(sibling)
        return str(p)

    for cmd in ("godot4", "godot"):
        w = shutil.which(cmd)
        if w:
            return str(Path(w).resolve())

    system = platform.system()
    candidates: List[Path] = []
    if system == "Windows":
        search_dirs = [
            Path.home() / "Tools",
            _windows_system_root() / "Tools",
            _windows_extra_root() / "Tools",
            *(d / "Godot" for d in _windows_program_dirs()),
            Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")),
            Path.home() / "scoop/apps/godot/current",
            Path.home() / "Downloads",
            _windows_extra_root() / "Downloads",
        ]
        pattern = "*godot*console*.exe" if console else "*godot*.exe"
        for d in search_dirs:
            if d.is_dir():
                try:
                    found = sorted(d.rglob(pattern), reverse=True)
                    if not console:
                        found = [f for f in found if "console" not in f.name.lower()]
                    candidates.extend(found)
                except OSError:
                    continue
        if console and not candidates:
            gui = find_godot(console=False)
            if gui:
                return gui
    elif system == "Darwin":
        candidates.append(Path("/Applications/Godot.app/Contents/MacOS/Godot"))
    else:
        for p in ("/usr/bin/godot4", "/usr/bin/godot", "/usr/local/bin/godot"):
            candidates.append(Path(p))

    return _first_existing(candidates)


def _python_has_modules(py_exe: str, modules: List[str]) -> bool:
    code = "import " + ", ".join(modules) + "; print('OK')"
    try:
        out = subprocess.check_output(
            [py_exe, "-c", code],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return "OK" in out
    except Exception:
        return False


def find_cad_python() -> str:
    env_val = os.environ.get("REVERSE3D_PYTHON")
    if env_val and Path(env_val).is_file():
        return str(Path(env_val).resolve())

    candidates: List[str] = []
    if platform.system() == "Windows":
        local_py313 = Path(os.path.expandvars(r"%LOCALAPPDATA%\Python\pythoncore-3.13-64\python.exe"))
        local_py312 = Path(os.path.expandvars(r"%LOCALAPPDATA%\Python\pythoncore-3.12-64\python.exe"))
        for p in (local_py313, local_py312):
            if p.is_file():
                candidates.append(str(p.resolve()))
        for ver in ("-3.13", "-3.12", "-3.14"):
            try:
                out = subprocess.check_output(
                    ["py", ver, "-c", "import sys; print(sys.executable)"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                ).strip()
                if out and Path(out).is_file() and out not in candidates:
                    candidates.append(out)
            except Exception:
                pass

    if sys.executable and sys.executable not in candidates:
        candidates.append(sys.executable)
    w = shutil.which("python3") or shutil.which("python")
    if w and w not in candidates:
        candidates.append(w)

    for c in candidates:
        if _python_has_modules(c, ["build123d", "trimesh", "cv2"]):
            return c
    for c in candidates:
        if _python_has_modules(c, ["numpy", "PIL"]):
            return c
    return candidates[0] if candidates else sys.executable


def find_tool(name: str, env_var: str) -> Optional[str]:
    env_val = os.environ.get(env_var)
    if env_val and Path(env_val).is_file():
        return str(Path(env_val).resolve())
    w = shutil.which(name)
    if w:
        return str(Path(w).resolve())
    if platform.system() == "Windows":
        winget_root = Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"))
        if winget_root.is_dir():
            matches = sorted(winget_root.rglob(f"{name}.exe"), reverse=True)
            if matches:
                return str(matches[0].resolve())
    return None


def discover_all() -> Dict[str, Optional[str]]:
    cad_py = find_cad_python()
    return {
        "platform": platform.system(),
        "cad_python": cad_py,
        "cad_ready": _python_has_modules(cad_py, ["build123d", "trimesh", "manifold3d", "cv2"]),
        "blender_exe": find_blender(),
        "godot_exe": find_godot(console=False),
        "godot_console_exe": find_godot(console=True),
        "ffmpeg_exe": find_tool("ffmpeg", "FFMPEG_EXE"),
        "ffprobe_exe": find_tool("ffprobe", "FFPROBE_EXE"),
        "ytdlp_exe": find_tool("yt-dlp", "YTDLP_EXE"),
    }


if __name__ == "__main__":
    info = discover_all()
    print(json.dumps(info, indent=2))
