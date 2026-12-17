from concurrent.futures import Future
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from embodive.control import DOWN


@pytest.fixture
def rig(monkeypatch):
    from embodive.effects import controller as policy
    monkeypatch.setattr(policy.vision, "LABELS", ("milk", "orange juice"))
    from embodive.effects.async_monitor import EffectMonitor

    history, frames, jobs, faults = [], [], [], {}
    source = dict(name="milk", xy=np.zeros(2), score=.18, height=.155, size=[.048, .05])
    basket = dict(name="basket", xy=np.array([.245, 0.]), height=.15)

    def launch(*args):
        jobs.append(Future())
        return len(history), jobs[-1]

    monitor = EffectMonitor(None, SimpleNamespace(launch=launch), lambda: len(history), 320)
    start = (np.array([0., 0., .2]), DOWN.as_quat(), .08)

    def step(phase, cmd):
        # An ideal actuator with a configurable contact constraint and aperture.
        target = robot.events[-1]["goal"].copy()
        offset, width = faults.get(phase, (np.zeros(3), .04 if cmd[-1] > 0 else .08))
        current = (target+offset, DOWN.as_quat(), width)
        history.append((phase, current))
        return current

    robot = policy.EffectController(start, step, lambda: frames.append(robot.ee), monitor)
    robot.scene.table = 0.

    def go(attempt=0):
        return robot.grasp_place(source, basket, "IN", np.zeros(2), attempt)

    return SimpleNamespace(policy=policy, robot=robot, go=go, faults=faults, jobs=jobs,
                           monitor=monitor, history=history, frames=frames, source=source, start=start)


def test_pending_camera_does_not_block_or_change_a_normal_pick(rig):
    assert rig.go() == "released"
    assert len(rig.jobs) == 1 and not rig.jobs[0].done()
    assert not rig.frames
    assert not any(e["event"] == "correction" for e in rig.monitor.events)
    assert rig.monitor.events[-1]["reason"] == "missed_window"
    assert rig.monitor.source is None


def test_late_frame_cannot_control_the_next_attempt(rig):
    monitor = rig.monitor
    ee = (np.array([.24, 0., .2]), None, .04)
    for _ in range(2):
        monitor.begin(rig.source, 0.)
        monitor.update("carry", rig.start)
        monitor.update("carry", ee)
    rig.jobs[0].set_result(dict(state="retained"))
    monitor.update("lower", ee)
    assert monitor.state == "unknown"
    rig.jobs[1].set_result(dict(state="departed"))
    monitor.update("lower", ee)
    assert monitor.state == "departed"
    assert monitor.events[-1]["attempt_id"] == 2


def test_single_renderer_for_initial_and_carry_frames(rig):
    from embodive.effects.async_monitor import CarryCamera
    calls = []
    started, proceed = Event(), Event()

    def make_camera():
        calls.append(("create", get_ident()))
        return SimpleNamespace(close=lambda: calls.append(("close", get_ident())))

    def capture(cam, zref, shift, distance):
        calls.append((cam.data, get_ident()))
        if cam.data == "moving":
            started.set()
            assert proceed.wait(2)
        return np.zeros((1, 1, 3)), np.ones((1, 1)), zref+distance, 1., shift

    camera = CarryCamera(make_camera, capture, lambda _: (12, "moving", rig.start[0]), 0.)
    try:
        initial = camera.observe("initial", (0., 0.), 1.25)
        tick, future = camera.launch(rig.source, initial, 0.)
        assert tick == 12 and started.wait(2) and not future.done()
        assert camera.launch(rig.source, initial, 0.) is None
        proceed.set()
        assert future.result(timeout=2)["state"] == "unknown"
        camera.observe("later", (0., 0.), 1.25)
    finally:
        proceed.set()
        camera.close()
    assert [name for name, _ in calls] == ["create", "initial", "moving", "later", "close"]
    assert len({thread for _, thread in calls}) == 1 and calls[0][1] != get_ident()


def test_high_contact_changes_close_height_and_verifies_unusual_release(rig, monkeypatch):
    rig.faults["descend"] = ([0., 0., .029], .08)
    monkeypatch.setattr(rig.policy, "check_delivery",
                        lambda *args: dict(state="misplaced", xy=[.10, .05]))
    assert rig.go() == "misplaced"
    assert rig.robot.relocate[0] == "milk"
    phases = dict(rig.history)
    assert phases["close"][0][2] == pytest.approx(phases["descend"][0][2]-.002)
    assert len(rig.frames) == 1
    assert np.linalg.norm(rig.frames[0][0][:2]-[.245, 0.]) > .18
    assert rig.go(1) == "released" and len(rig.frames) == 1


def test_off_axis_contact_does_not_authorize_grasp(rig):
    rig.faults["descend"] = ([.035, 0., .03], .08)
    assert rig.go() == "blocked_descent"
    assert "close" not in dict(rig.history)


def test_recenter_before_open(rig):
    rig.faults["lower"] = ([.047, 0., .03], .039)
    assert rig.go() == "released"
    phases = list(dict(rig.history))
    assert phases.index("recenter") < phases.index("reseat") < phases.index("open")


def test_blocked_recenter_never_opens_outside_target(rig):
    rig.faults["lower"] = rig.faults["recenter"] = ([.052, 0., .03], .039)
    with pytest.raises(rig.policy._Blocked, match="outside_release_region"):
        rig.go()
    assert "open" not in dict(rig.history)
    assert rig.monitor.source is None


def test_slip_is_not_counted_as_release(rig):
    rig.faults["lower"] = ([0., 0., 0.], .001)
    assert rig.go() == "slipped_during_lower"
    assert "open" not in dict(rig.history)


def test_spatial_narrow_contact_checked_by_lifting(rig, monkeypatch):
    policy = rig.policy
    robot = policy.EffectTransfer(rig.start, None, None, rig.monitor)
    robot.path = [dict(plane=0., bowl=dict(name="bowl", rim=.05, xy=np.zeros(2)))]

    def simulated_move(self, phase, xy, z, closed, speed, eps):
        self.ee = (np.r_[xy, z], None, .01 if closed else .08)
        if phase == "close":
            raise policy.ProgressError("pose_or_jaw_stalled_close")

    monkeypatch.setattr(policy.Transfer, "move", simulated_move)
    for phase, z in [("approach", .17), ("close", .036), ("lift", .17)]:
        robot.move(phase, np.zeros(2), z, phase != "approach", .03, .005)
    assert robot.lift_verified
    assert any(e.get("reason") == "test_hold_on_lift" for e in rig.monitor.events)
