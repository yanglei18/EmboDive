from hashlib import sha256
from pathlib import Path

import pytest

from embodive import assets
from scripts import prepare_libero as prep


def test_pinned_manifest():
    tasks = assets.manifest("tasks")
    assert len(tasks) == 160
    paths = set()
    for key, row in tasks.items():
        assert key.rsplit("-", 1)[0] == row["suite"] + "_" + row["kind"]
        assert "instruction" not in row
        for field in ("source_state", "state", "instruction", "init", "bddl"):
            assert len(bytes.fromhex(row[field + "_sha"])) == 32
        paths.update(assets.task_paths(key, row))
    assert len(paths) == 320
    environment = assets.manifest("environment")
    assert len(environment) == 828
    paths.update(map(Path, environment))
    assert all(not path.is_absolute() and ".." not in path.parts for path in paths)


def test_offline_prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "urlopen", lambda *a, **kw: pytest.fail("network"))
    key = "libero_object_lan-00"
    digest = sha256(b"fixture").hexdigest()
    row = dict(name="example", bddl_sha=digest, init_sha=digest)
    manifests = {
        "tasks": {key: row, "unused": {}},
        "environment": {
            "a": dict(base="shared", sha256=digest),
            "b": dict(blob="example", sha256=digest),
        },
    }
    for module in (prep, assets):
        monkeypatch.setattr(module, "manifest", manifests.__getitem__)
    root = tmp_path / "out"
    cache = tmp_path / "cache"
    with pytest.raises(FileNotFoundError):
        prep.prepare(root, key, offline=True)
    for path in ("shared", "blobs/example", *assets.task_paths(key, row)):
        (cache / path).parent.mkdir(parents=True, exist_ok=True)
        (cache / path).write_bytes(b"fixture")
    prep.prepare(root, key, source=cache, base=cache, offline=True)
    prep.prepare(root, key, offline=True)
    assets.verify_environment(root)
    _, bddl, init = assets.load_task(root, key)
    assert bddl.read_bytes() == init.read_bytes() == b"fixture"
    init.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.load_task(root, key)
    with pytest.raises(ValueError, match="SHA-256"):
        prep.prepare(root, key, source=cache, offline=True)
    assert init.read_bytes() == b"changed"
    (root / "PRO/a").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.verify_environment(root)


def test_failed_checksum_leaves_no_file(tmp_path):
    local = tmp_path / "input"
    local.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        prep.install(tmp_path / "out", "0" * 64, local, None, True)
    assert list(tmp_path.iterdir()) == [local]
