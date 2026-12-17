from collections import Counter
from hashlib import sha256
import json
import pickle
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from embodive.adapters import libero_plus as plus
from embodive.adapters.libero_plus.episode import overhead
from embodive.adapters.libero_plus.native import load_numeric


def test_group_membership():
    tasks = plus.manifest("tasks")
    groups = plus.manifest("presets")
    assert set(groups["standard28"]) < set(groups["scaled56"]) == tasks.keys()
    for name, multiplicity in [("standard28", 1), ("scaled56", 2)]:
        keys = groups[name]
        assert len(keys) == len(set(keys)) == 28 * multiplicity
        cells = Counter((tasks[k]["suite_name"], tasks[k]["category"]) for k in keys)
        assert len(cells) == 28 and set(cells.values()) == {multiplicity}
        for k in keys:
            row = tasks[k]
            assert k == f"{row['suite_name']}-{row['task_id']}"
            assert row["init_state_idx"] == 0
            assert len(bytes.fromhex(row["loaded_state_sha"])) == 32
            assert "/" not in json.dumps(row)


def test_reject_invalid_protocol(monkeypatch, tmp_path):
    monkeypatch.delenv("EMBODIVE_BASE_URL", raising=False)
    settings = SimpleNamespace(data_root=tmp_path)
    key = next(iter(plus.manifest("tasks")))
    with pytest.raises(ValueError, match="Unknown Plus"):
        plus.run(settings, key, mode="simulate")
    with pytest.raises(ValueError, match="base URL"):
        plus.run(settings, key)
    with pytest.raises(FileNotFoundError, match="checkout"):
        plus.run(settings, key, mode="check")


def test_numeric_archive(tmp_path):
    path = tmp_path / "init"
    # Protocol 2 uses numpy.core in the historical state archives.
    arr = np.array([1., 2., 3.])
    payload = pickle.dumps(arr, protocol=2).replace(b"numpy._core", b"numpy.core")
    with ZipFile(path, "w") as archive:
        archive.writestr("init/data.pkl", payload)
    np.testing.assert_equal(load_numeric(path), arr)
    assert load_numeric.digest == sha256(path.read_bytes()).hexdigest()[:24]
    with ZipFile(path, "w") as archive:
        archive.writestr("init/data.pkl", pickle.dumps(SimpleNamespace()))
    with pytest.raises(pickle.UnpicklingError):
        load_numeric(path)


def test_top_projection_keeps_nearer_surface():
    obs = {"cameras": {}}
    for name, distance, color in [("agentview", .1, 20), ("wrist", .2, 100)]:
        obs["cameras"][name] = dict(width=1, height=1, T_world_cam=np.eye(4),
                                    K=np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]]))
        obs[name + "_depth"] = np.array([[distance]])
        obs[name + "_rgb"] = np.full((1, 1, 3), color, np.uint8)
    rgb, depth, *_ = overhead(obs, 0., 0., (0., 0.), 1.25)
    assert (rgb[360, 450] == 100).all()
    assert depth[360, 450] == pytest.approx(1.05)
    with pytest.raises(RuntimeError, match="Empty RGB-D"):
        overhead(obs, 1., 0., (0., 0.), 1.25)
