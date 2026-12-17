"""Synthetic transport and clock integration. No model, LIBERO or network."""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodive import MODEL
from embodive.config import load_config
from embodive.perception import calibration, vision
from embodive.simulation import episode, libero_pro, monitor
from embodive import runner


def test_config_precedence_and_cli_errors(tmp_path, monkeypatch):
    config = tmp_path / "settings.yaml"
    config.write_text("protocol: pro-v6\npaths:\n  data_root: other\n")
    settings = load_config(config, data_root=tmp_path)
    assert settings.model == MODEL and settings.calibration == tmp_path / "calibration.npz"
    config.write_text("protocol: pro-v6\nmodel:\n  seed: 0\n")
    with pytest.raises(ValueError):
        load_config(config)
    monkeypatch.delenv("EMBODIVE_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="EMBODIVE_BASE_URL"):
        runner.run(settings, "libero_object_lan-00")
    with pytest.raises(SystemExit):
        runner.main(["--task", "../outside", "--smoke"])


def test_calibration_schema_and_hash(tmp_path):
    path = tmp_path / "fake.npz"
    np.savez(path, **{key: np.zeros(shape, dtype) for key, (dtype, shape, _) in calibration.ARRAYS.items()})
    assert not calibration.verify_calibration(path, strict=False)
    with pytest.raises(ValueError, match="differs"):
        calibration.verify_calibration(path)
    np.savez(path, names=np.ones(9))
    with pytest.raises(ValueError, match="Unexpected"):
        calibration.verify_calibration(path, strict=False)


class FakeEnv:
    language_instruction = "pick up the cup"
    sim = None
    closed = False

    def __init__(self, **kwargs):
        assert kwargs["control_freq"] == 20
        self.calls = 0
        self.sim = SimpleNamespace(data=SimpleNamespace(_data={}), step=None)

    def seed(self, seed):
        assert seed == 2026

    def reset(self):
        pass

    def set_init_state(self, start):
        self.state = start

    def step(self, cmd):
        self.calls += 1
        if self.calls <= 10:
            np.testing.assert_array_equal(cmd, [0, 0, 0, 0, 0, 0, -1])
        obs = {"robot0_eef_pos": np.array([0., 0., .25]),
               "robot0_eef_quat": np.array([0., 0., 0., 1.]),
               "robot0_gripper_qpos": np.array([-.03, .03])}
        return obs, 0, False, {}

    def get_sim_state(self):
        return self.state

    def check_success(self):
        return False

    def close(self):
        self.closed = True


def row_for(start):
    return dict(instruction_sha=sha256(FakeEnv.language_instruction.encode()).hexdigest(),
                state_sha=sha256(start.tobytes()).hexdigest(), cap=5, kind="lan", suite="fixture")


def test_settled_hash_is_required_and_instructions_always_checked():
    start = np.zeros(4)
    row = row_for(start)
    env, _, _ = libero_pro.reset(FakeEnv, row, Path("fixture"), start, portable=False)
    assert env.calls == 10
    row["state_sha"] = "different"
    with pytest.raises(ValueError, match="Settled"):
        libero_pro.reset(FakeEnv, row, Path("fixture"), start, portable=False)
    row["instruction_sha"] = "different"
    with pytest.raises(ValueError, match="instruction"):
        libero_pro.reset(FakeEnv, row, Path("fixture"), start, portable=True)


def test_one_ulp_difference_cannot_pass_frozen_check():
    start = np.ones(4, dtype=np.float64)
    row = row_for(start)
    actual = start.copy()
    actual[1] = np.nextafter(actual[1], np.inf)
    digest = sha256(actual.tobytes()).hexdigest()
    with pytest.raises(ValueError, match="Settled state") as error:
        libero_pro.reset(FakeEnv, row, Path("fixture"), actual, portable=False)
    assert row["state_sha"] in str(error.value) and digest in str(error.value)
    assert row["state_sha"] == sha256(start.tobytes()).hexdigest()


@pytest.mark.parametrize("mode", ["live", "demo"])
def test_clock_receives_plan_and_calls_policy(monkeypatch, tmp_path, mode):
    # Exercise the real v6 control thread using a tiny scene and a dummy policy.
    from embodive.effects import controller
    fake_camera = SimpleNamespace(Camera=None, capture=None)
    monkeypatch.setitem(sys.modules, "embodive.perception.camera", fake_camera)

    observed = []
    actions = []
    start = np.zeros(3)
    fake_view = SimpleNamespace(close=lambda: None, data=None)
    frame = (np.zeros((8, 8, 3), np.uint8), np.ones((8, 8)), 1., 1., np.zeros(2))
    monkeypatch.setattr(fake_camera, "Camera", lambda *_: fake_view)
    monkeypatch.setattr(fake_camera, "capture", lambda *_: frame)
    monkeypatch.setattr(vision, "load_calibration", lambda _: None)
    monkeypatch.setattr(vision, "Scene", lambda *_: SimpleNamespace(
        objects=[], history=[{}], scan=lambda: None, find=lambda _: None))
    monkeypatch.setattr(monitor, "PendingMonitor", lambda *_: SimpleNamespace(sample=None, contacts={}))

    def perform(self, text, reply):
        actions.append(reply)
        self.step("dummy", np.zeros(7))
        return "test_stop"

    monkeypatch.setattr(controller.EffectController, "run", perform)
    queue = deque()

    def send(msg):
        observed.append(msg)
        t = episode.now()
        queue.extend([("start", t, None), ("op", t, "OPEN"), ("done", t, "OPEN|drawer")])

    pipe = SimpleNamespace(send=send, recv=queue.popleft, poll=lambda: bool(queue))
    result = episode.simulate(pipe, "fixture", row_for(start), Path("fixture"), start, FakeEnv,
                              load_config(), tmp_path, episode.now(), mode)
    assert actions == ["OPEN|drawer"]
    assert observed == [("instruction", FakeEnv.language_instruction)]
    assert result["stop"] == "test_stop" and result["steps"] >= 1
    assert result["mode"] == mode and ("official" in result) == (mode == "live")
    assert result["physical_effects"] and "port" not in result and "gpu" not in result
    json.dumps(result, allow_nan=False)
