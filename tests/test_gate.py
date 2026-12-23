import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import library_and_learning_engine
from verify_gate import freeze_revision, reconcile_gate, seal_independent_verdict


@pytest.fixture
def revision(tmp_path, monkeypatch):
    # Reconciliation normally promotes feedback into the user's persistent library.
    monkeypatch.setattr(library_and_learning_engine, "learn_from_verdicts", Mock(return_value={}))
    files = [tmp_path / name for name in ("source.blend", "export.glb", "spec_lock.json")]
    for path in files:
        path.write_text(path.name)
    for name in ("front.png", "back.png", "photo.png"):
        (tmp_path / name).write_bytes(name.encode())
    for name in ("mesh.json", "godot.json"):
        (tmp_path / name).write_text('{"pass": true}')
    snapshot = freeze_revision(tmp_path, "bracket", "r01", *files, builder_id="Builder")
    return Path(snapshot["revision_dir"])


def seal(revision, slot, reviewer, **overrides):
    args = {
        "result": "PASS",
        "inspected_images": ["front.png", "back.png"],
        "inspected_references": ["photo.png"],
        "observations": [],
        "domain_scores": {},
    }
    return seal_independent_verdict(revision, slot, reviewer, **{**args, **overrides})


def reconcile(revision, root):
    return reconcile_gate(revision, root / "mesh.json", root / "godot.json")


def test_freeze_is_a_copy_and_refuses_duplicate_revision(revision, tmp_path):
    files = [tmp_path / name for name in ("source.blend", "export.glb", "spec_lock.json")]
    with pytest.raises(FileExistsError):
        freeze_revision(tmp_path, "bracket", "r01", *files)
    files[0].write_text("new model")
    assert (revision / "bracket.blend").read_text() == "source.blend"


def test_rejects_self_review(revision):
    with pytest.raises(PermissionError, match="Self-approval"):
        seal(revision, "A", " builder ")


@pytest.mark.parametrize("changes", [
    {"inspected_images": ["front.png"]},
    {"inspected_references": []},
    {"observations": [{"status": "OPEN"}]},
    {"result": "MAYBE"},
])
def test_invalid_verdict_not_saved(revision, changes):
    with pytest.raises(ValueError):
        seal(revision, "B", "reviewer", **changes)
    assert not (revision / "verdicts/06_independent_B.json").exists()


def test_both_distinct_reviewers_required(revision, tmp_path):
    seal(revision, "A", "first")
    assert "MISSING_INDEPENDENT_VERIFIER_B" in reconcile(revision, tmp_path)["blockers"]
    seal(revision, "B", " FIRST ")
    assert "DUPLICATE_VERIFIER_IDENTITY_A_EQUALS_B" in reconcile(revision, tmp_path)["blockers"]


def test_unanimous_pass_and_later_changed_export(revision, tmp_path):
    for slot in "AB":
        seal(revision, slot, f"reviewer-{slot}")
    report = reconcile(revision, tmp_path)
    assert report["overall_result"] == "PASS"
    assert json.loads(Path(report["reconcile_path"]).read_text())["blockers"] == []
    (revision / "bracket.glb").write_bytes(b"edited")
    report = reconcile(revision, tmp_path)
    assert report["overall_result"] == "FAIL"
    assert "TAMPERED_FROZEN_ARTIFACTS" in report["blockers"]
    assert "VERIFIER_A_STALE_OR_WRONG_HASH" in report["blockers"]


def test_external_reports_and_rejections_block_release(revision, tmp_path):
    seal(revision, "A", "first")
    seal(revision, "B", "second", result="FAIL", observations=[{"status": "OPEN"}])
    (tmp_path / "mesh.json").unlink()
    (tmp_path / "godot.json").write_text('{"pass": false}')
    assert set(reconcile(revision, tmp_path)["blockers"]) == {
        "MISSING_MESH_AUDIT_JSON", "GODOT_IMPORT_OR_VERIFY_FAILED", "VERIFIER_B_REJECTED_OR_OPEN_ISSUES"
    }
