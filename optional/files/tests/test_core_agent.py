"""Deterministic tests for preview, commit and recovery without native simulators."""
from types import SimpleNamespace
from concurrent.futures import Future
from time import monotonic
import runpy
import sys

import numpy as np
import pytest

from embodive.adapters import robotwin
from embodive.adapters.libero_plus.clock import ServoLoop
from embodive.adapters.libero_plus.episode import drive
from embodive.control import DOWN, libero
from embodive.control.policy import normalize
from embodive.core import EmboDiveAgent
from embodive.core.executor import Skill, execute_skills
from embodive.core.recovery import retry_grasp


def test_stream_allows_preview_before_a_single_commit():
    agent = EmboDiveAgent()
    actions = []
    agent.receive("op", "ON_SWITCH")
    assert agent.preview_source == "switch"
    with pytest.raises(ValueError, match="completion"):
        agent.run(actions.append)
    assert not actions
    agent.receive("done", "ON_SWITCH|stove")
    assert agent.preview_source is None
    agent.run(actions.append)
    with pytest.raises(RuntimeError, match="already"):
        agent.run(actions.append)
    with pytest.raises(ValueError, match="order"):
        agent.receive("source", "late")
    assert actions == ["ON_SWITCH|stove"]


def test_stream_error_disarms_preview_and_contact():
    agent = EmboDiveAgent()
    agent.receive("source", 0)
    assert agent.preview_source == 0
    with pytest.raises(RuntimeError, match="interrupted"):
        agent.receive("error", "interrupted")
    assert agent.preview_source is None
    with pytest.raises(ValueError):
        agent.receive("done", "0|MOVE|1|ON|NONE|BODY")
    with pytest.raises(ValueError):
        agent.run(lambda raw: pytest.fail("Unexpected contact"))


def test_shared_skill_order_preserves_later_actions_after_failure():
    plan = normalize("open top drawer and put two items in drawer",
                     "OPEN|drawer;PLACE|milk|IN|drawer;PLACE|bowl|IN|drawer")
    calls = []
    assert all(isinstance(item, Skill) for item in plan)
    result = execute_skills(plan, lambda *a: calls.append(a) or a[-2] != 0,
                            lambda *a: calls.append(a) or True)
    assert result == "recovery_exhausted"
    assert calls == [("OPEN", "top drawer", ""), ("milk", "IN", "drawer", 0, 2),
                     ("bowl", "IN", "drawer", 1, 2)]


@pytest.mark.parametrize("outcomes", [(True,), (False, True), (False, False)])
def test_shared_retry_on_feedback_only(outcomes):
    calls = []
    result = retry_grasp(lambda n: calls.append(n) or outcomes[n],
                         lambda: calls.append("recover"))
    assert calls == ([0] if outcomes[0] else [0, "recover", 1])
    assert result == outcomes[-1]


def test_no_retry_after_budget_exception():
    def exhausted(_):
        raise TimeoutError("limit")

    with pytest.raises(TimeoutError):
        retry_grasp(exhausted, lambda: pytest.fail("Budget already exhausted"))


def test_plus_uses_shared_skills_and_first_frame_once(monkeypatch):
    ee = (np.array([0., 0., .3]), DOWN.as_quat(), .08)
    loop = ServoLoop(monotonic(), ee, 10, None)
    loop.send(("start", monotonic(), None))
    loop.send(("done", monotonic(), "OPEN|drawer"))
    scans = []
    visual = SimpleNamespace(history=[{"frame": 1}])
    def scan(*args):
        scans.append(args)
        visual.history.append({"frame": 2})
    visual.scan = scan
    monitor = SimpleNamespace(log=None, remaining=None)
    vision = SimpleNamespace(first=visual, observe=None, special=False,
                             carry=SimpleNamespace(monitor=monitor))
    def interact(self, op, item, dst):
        assert not scans
        self.look()
        return True
    monkeypatch.setattr(libero.EffectController, "interact", interact)
    model = Future()
    model.set_result(None)
    result = {}
    events = drive(loop, vision, "open drawer", model, result)
    assert result["stop"] == "finished"
    assert len(scans) == 1
    assert [e["frame"] for e in events if e["event"] == "observe"] == [1, 2]


def test_bowl_route_preserves_cached_observation_and_repair(monkeypatch):
    visual = {"items": []}
    monitor = SimpleNamespace(log=None, remaining=None)
    def run(self, plan):
        assert "bowl on the left" in plan
        assert self.observe((0., 0.)) is visual
        return "natural_finish"
    monkeypatch.setattr(libero.EffectTransfer, "execute", run)
    text = "pick the bowl on the left and place it on the plate"
    route = libero.LiberoSkills(text, libero.uses_bowl_transfer(text), visual, None, None,
                               lambda *_: pytest.fail("Should use first view"), monitor)
    agent = EmboDiveAgent()
    agent.receive("done", "PLACE|bowl|ON|plate")
    assert agent.run(route.execute) == "natural_finish"
    assert route.repair


@pytest.mark.parametrize("reply", [
    {"raw": "0|MOVE|1|ON|NONE|BODY"},
    {"raw": "1|MOVE|0|ON|NONE|BODY", "latency_s": .2},
    {"raw": "0|MOVE|-1|ON|NONE|BODY", "latency_s": .2},
])
def test_robotwin_no_contact_on_missing_done_or_inconsistent_plan(monkeypatch, reply):
    from embodive.adapters.robotwin.kinematics import ArmGeometry
    monkeypatch.setattr(ArmGeometry, "from_urdf", lambda path: object())
    base = runpy.run_path(str(robotwin.HERE / "servo.py"), run_name=robotwin.__name__ + ".servo")
    monkeypatch.setitem(sys.modules, robotwin.__name__ + ".servo", SimpleNamespace(**base))
    policy = runpy.run_path(str(robotwin.HERE / "v2_policy.py"), run_name=robotwin.__name__ + ".v2_policy")
    controller = policy["Controller"]
    def incomplete(body, connection, record):
        record.update(src=0, **reply)
    monkeypatch.setitem(controller.execute.__globals__, "stream", incomplete)
    class Task(controller):
        def tick(self, phase, *args):
            assert phase in ("wait_done", "wait_source")
        def move(self, *args):
            assert args[-1] == "stream_hover"
        def grip(self, *args):
            pytest.fail("Incomplete plan reached the gripper")
    arm = dict(arm_key="left", base_pos_w=np.zeros(3), init_qpos=np.zeros(6), urdf=None)
    obj = dict(shape="cube", size=[.04, .04], h=.03, xy=[0., 0.], yaw=0., rgb=[200, 0, 0])
    ctl = Task(100, 0., [arm], None, None, None)
    with pytest.raises((ValueError, RuntimeError), match="completion|Inconsistent|destination"):
        ctl.execute("place the block", [obj, obj], None)
