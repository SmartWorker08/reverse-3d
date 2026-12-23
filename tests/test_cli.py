import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("name", ["workspace_coordinator", "realistic_env_and_texture_verifier"])
def test_help_from_another_directory(name, tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / f"{name}.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "--help" in result.stdout
    if name == "realistic_env_and_texture_verifier":
        assert "18% grey" in result.stdout
