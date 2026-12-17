"""Catalog and dispatcher tests use no simulators, hardware, or model services."""
from dataclasses import replace
import json

import numpy as np
import pytest

from embodive import evaluation
from embodive.adapters import libero
from embodive.assets import verify_archive
from embodive.benchmarks.registry import catalog, directory, read, validate
from embodive.config import load_config


def test_builtin_memberships_and_fingerprints():
    entries = catalog(include_extensions=False)
    assert len(entries) == 8
    assert sum(len(e.keys) for e in entries.values()) == 508
    assert len({(e.benchmark, key) for e in entries.values() for key in e.keys}) == 328
    assert set(entries["libero", "standard40"].keys) < set(entries["libero", "scaled80"].keys)
    for name in ["standard32", "scaled80"]:
        assert set(entries["libero_pro", name].keys) < set(entries["libero_pro", "full160"].keys)
    assert set(entries["libero_plus", "standard28"].keys) < set(entries["libero_plus", "scaled56"].keys)
    for e in entries.values():
        assert len(e.keys) == e.metadata["count"]
        with pytest.raises(ValueError):
            validate(e.benchmark, e.name, e.metadata, list(reversed(e.keys)),
                     read(directory(e.benchmark) / "tasks.json"))
        with pytest.raises(ValueError):
            e.select("outside")


def test_dry_run_cannot_dispatch(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "dispatch", lambda *a, **kw: pytest.fail("unexpected native call"))
    monkeypatch.delenv("EMBODIVE_BASE_URL", raising=False)
    for entry in catalog(include_extensions=False).values():
        report = evaluation.evaluate(entry, load_config(output_root=tmp_path), mode="dry-run")
        assert report["tasks"] == entry.metadata["count"] and "successes" not in report
    assert list(tmp_path.iterdir()) == []


def test_provenance_does_not_default_to_full160(monkeypatch, capsys):
    from embodive import runner, SOURCE_RELEASE
    base = catalog()["libero", "standard40"]
    key = base.keys[0]
    raw = evaluation.public_result(base, key, "smoke", {})
    assert raw["source_release"] == base.metadata["source_release"] != SOURCE_RELEASE
    with pytest.raises(ValueError, match="release mismatch"):
        evaluation.public_result(base, key, "smoke", {"source_release": SOURCE_RELEASE})
    monkeypatch.setattr(runner, "run", lambda *a, **k: {})
    runner.main(["--task", "libero_object_lan-00", "--smoke"])
    assert json.loads(capsys.readouterr().out)["source_release"] == SOURCE_RELEASE


def test_base_language_and_initial_state_selection(monkeypatch, tmp_path):
    assert sum(row["instruction_sha"] != row["bddl_instruction_sha"] for row in libero.TASKS.values()) == 50
    assert all(libero.instruction(row) for row in libero.TASKS.values())
    row = next(v for v in libero.TASKS.values() if v["index"] == 1)
    import hashlib
    from embodive.simulation import states

    rows = np.array([[2.0], [3.0]])
    key = f"{row['suite']}-{row['task_id']:02d}-i1"
    sample = dict(row, source_state_sha=hashlib.sha256(rows[1].tobytes()).hexdigest())
    monkeypatch.setattr(libero, "TASKS", {key: sample})
    monkeypatch.setattr(libero, "verify_checkout", lambda root: None)
    monkeypatch.setattr(libero, "verify", lambda *args: None)
    monkeypatch.setattr(libero, "verify_calibration", lambda *a, **k: True)
    monkeypatch.setattr(states, "states", lambda path: rows)
    checked, _, start, _ = libero.inputs(load_config(data_root=tmp_path), key)
    assert start.tolist() == [3.0] and checked["task_instruction"] == libero.instruction(row)
    sample["index"] = 0
    with pytest.raises(ValueError):
        libero.inputs(load_config(data_root=tmp_path), key)


def test_archive_cache_not_reused_after_change(tmp_path):
    from hashlib import sha256
    path = tmp_path / "archive"
    path.write_bytes(b"initial")
    digest = sha256(path.read_bytes()).hexdigest()
    verified = set()
    verify_archive(path, digest, verified)
    assert len(verified) == 1
    path.write_bytes(b"not the initial version")
    with pytest.raises(ValueError):
        verify_archive(path, digest, verified)


def test_batch_order_verdict_filter_and_incomplete(monkeypatch, tmp_path):
    entry = catalog()["libero_pro", "standard32"]
    entry = replace(entry, keys=entry.keys[:2])
    seen = []
    monkeypatch.setenv("EMBODIVE_BASE_URL", "http://example.invalid")
    settings = load_config(output_root=tmp_path)

    def dispatch(bench, cfg, key, mode, **kwargs):
        seen.append(key)
        return dict(key=key, mode=mode, official=key == entry.keys[0],
                    instruction="excluded", raw="excluded", port=1234)

    monkeypatch.setattr(evaluation, "dispatch", dispatch)
    report = evaluation.evaluate(entry, settings, mode="live")
    assert report["successes"] == 1 and seen == list(entry.keys)
    folder = tmp_path / entry.benchmark / entry.name / report["run_id"]
    data = json.loads((folder / (entry.keys[0]+".json")).read_text())
    assert not set(data) & {"instruction", "raw", "port"}
    assert data["success"] is True and data["source_release"] == entry.metadata["source_release"]
    runtime = evaluation.evaluate(entry, settings, mode="dry-run")["runtime_sha256"]
    assert data["runtime_sha256"] == report["runtime_sha256"] == runtime
    for name in ("run.json", "summary.json"):
        assert json.loads((folder / name).read_text())["runtime_sha256"] == runtime
    monkeypatch.setattr(evaluation, "dispatch", lambda *a, **kw: {})
    with pytest.raises(ValueError, match="native verdict"):
        evaluation.evaluate(entry, settings, mode="live")
    incomplete, = tmp_path.rglob("incomplete.json")
    assert json.loads(incomplete.read_text())["runtime_sha256"] == runtime
    assert not (incomplete.parent / "summary.json").exists()


def test_runtime_pin_before_dispatch_and_drift_during_live(monkeypatch, tmp_path):
    entry = catalog()["robotwin", "core32_v2"]
    settings = load_config(output_root=tmp_path)
    monkeypatch.delenv("EMBODIVE_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="runtime SHA-256"):
        evaluation.evaluate(entry, settings, mode="live", expect_runtime_sha256="0"*64)
    assert not list(tmp_path.iterdir())
    digests = iter(["a"*64, "a"*64, "b"*64])
    monkeypatch.setattr(evaluation, "runtime_sha256", lambda entry: next(digests))
    monkeypatch.setattr("embodive.adapters.robotwin.archives", lambda root: {})
    monkeypatch.setattr(evaluation, "dispatch", lambda *a, **kw: {"success": True})
    monkeypatch.setenv("EMBODIVE_BASE_URL", "http://example.invalid")
    with pytest.raises(RuntimeError, match="changed during"):
        evaluation.evaluate(entry, settings, mode="live", expect_runtime_sha256="a"*64)
    incomplete, = tmp_path.rglob("incomplete.json")
    assert not (incomplete.parent / "summary.json").exists()
    assert json.loads(incomplete.read_text())["runtime_sha256"] == "a"*64


def test_smoke_reports_no_grade_and_single_key(monkeypatch):
    entry = catalog()["libero", "scaled80"]
    monkeypatch.setattr(evaluation, "dispatch", lambda *a, **kw: dict(task_actions=0, success=True))
    report = evaluation.evaluate(entry, load_config(), mode="smoke")
    assert report["completed"] == 1
    assert "success" not in report["episode"] and "successes" not in report
