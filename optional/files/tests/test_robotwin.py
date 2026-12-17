"""CPU-only protocol tests. No native simulator, model or network."""
from hashlib import sha256
import json
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from embodive.adapters import robotwin as twin


def test_stream_without_native_imports_or_network(monkeypatch):
    from embodive.planning import streaming

    class Response(list):
        status = 200

    class Client:
        def __init__(self, host, port, timeout):
            assert timeout == 45

        def request(self, method, path, data, headers):
            assert method == "POST" and path == "/v1/chat/completions"
            assert json.loads(data)["model"] == "configured"

        def getresponse(self):
            return Response([b'data: {"choices":[{"delta":{"content":"1|"}}]}',
                             b'data: {"choices":[{"delta":{"content":"MOVE"}}]}',
                             b'data: [DONE]'])

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setattr(streaming, "endpoint", lambda url: (Client, None, None))
    policy = runpy.run_path(str(twin.HERE / "servo.py"), run_name=twin.__name__ + ".servo")
    record = {}
    policy["stream"]({}, ("unused", "configured", 45), record)
    assert record["src"] == 1 and record["raw"] == "1|MOVE"
    assert record["source_s"] <= record["latency_s"]


def test_only_v2_dispatches(monkeypatch, tmp_path):
    from embodive.benchmarks.registry import catalog
    from embodive.evaluation import public_result
    presets = catalog(include_extensions=False)
    assert [key for key in presets if key[0] == "robotwin"] == [("robotwin", "core32_v2")]
    v2 = presets["robotwin", "core32_v2"]
    assert v2.metadata["source_release"].startswith("04251034")
    assert v2.metadata["reference_classification"] == "development_retest"
    assert v2.metadata["reference_successes"] == 25
    monkeypatch.setattr(twin, "_check", lambda *args: tmp_path)
    monkeypatch.setattr(twin, "_native", lambda *args: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(twin, "v2_policy", SimpleNamespace(version=2), raising=False)
    monkeypatch.setattr(twin, "_episode", lambda env, row, policy, conn: {"version": policy.version})
    settings = SimpleNamespace(data_root=tmp_path)
    for name in (None, v2.name):
        raw = twin.run(settings, v2.keys[0], mode="smoke", preset=name)
        assert raw["version"] == 2
        report = public_result(v2, v2.keys[0], "smoke", raw)
        assert report["reference_classification"] == "development_retest"
        assert "classification" not in report
    for retired in ("core32", "core32_v1", "typo"):
        with pytest.raises(ValueError, match="policy"):
            twin.run(settings, v2.keys[0], mode="smoke", preset=retired)


def test_robotwin_cli_rejects_retired_preset(capsys):
    from embodive.evaluation import main
    args = ["--benchmark", "robotwin", "--dry-run"]
    main(args)
    assert json.loads(capsys.readouterr().out)["preset"] == "core32_v2"
    with pytest.raises(SystemExit):
        main([*args, "--preset", "core32"])


def test_v2_stack_and_press_constraints(monkeypatch):
    from embodive.adapters.robotwin import v2_scene
    base = runpy.run_path(str(twin.HERE / "servo.py"), run_name=twin.__name__ + ".servo")
    monkeypatch.setitem(sys.modules, twin.__name__ + ".servo", SimpleNamespace(**base))
    v2 = runpy.run_path(str(twin.HERE / "v2_policy.py"), run_name=twin.__name__ + ".v2_policy")
    assert "run" not in base and "chat" not in base and "observe" not in base
    assert not hasattr(base["Controller"], "execute")
    assert v2["observe"] is v2_scene.observe and v2["Servo"] is base["Controller"]
    objects = [dict(rgb=rgb, shape="cube", size=[.04, .04], h=.03, xy=[0., 0.])
               for rgb in ([200, 0, 0], [0, 0, 200])]
    stack = v2["chat"]("Stack red on blue at the center", objects)
    assert "CENTER" in stack["grammar"] and "BESIDE" not in stack["grammar"]
    assert "red (SOURCE) onto blue (BASE)" in stack["messages"][-1]["content"]
    press = v2["chat"]("Press the bell", objects)
    assert "|PRESS|X|" in press["grammar"] and "|MOVE|" not in press["grammar"]


def test_v2_rgbd_flat_table():
    from embodive.adapters.robotwin.v2_scene import observe
    frame = dict(depth=np.ones((32, 32)), rgb=np.zeros((32, 32, 3), dtype="uint8"),
                 K=np.array([[100, 0, 16], [0, 100, -25], [0, 0, 1]]), T_world_cam=np.eye(4))
    scene = observe(frame, [dict(base_pos_w=[0, 0, 1])])
    assert scene == dict(depth_pixels=1024, table=1.0, candidates=[])


def test_core32_v2():
    keys = json.loads((twin.HERE / "presets.json").read_text())["core32_v2"]
    assert keys == list(twin.TASKS)
    assert len(keys) == 32
    tasks = {row["task"] for row in twin.TASKS.values()}
    assert len(tasks) == 16
    for name in tasks:
        for seed in (0, 1):
            row = twin.TASKS[f"{name}__seed{seed:03}"]
            assert (name, seed) == (row["task"], row["seed"])
            assert row["limit"] > 0 and "instruction" not in row


def test_check_rejects_wrong_official_task(tmp_path):
    task = next(iter(twin.TASKS.values()))["task"]
    module = tmp_path / "RoboTwin/envs" / f"{task}.py"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        twin.run(SimpleNamespace(data_root=tmp_path), next(iter(twin.TASKS)), mode="check")


@pytest.fixture
def episode():
    log = []
    row = dict(seed=1, limit=5, instruction_sha=sha256(b"test").hexdigest())
    state = dict(seed=1, step_lim=5, instruction="test", instruction_source="official")
    view = dict(rgb=np.array([0, 20]), depth=np.ones((2, 2)))

    def control(text, limit, scene, arms, read, apply, camera, connection):
        assert (text, limit) == ("test", 5)
        apply()
        return {}, [1], [], {}

    def grade():
        log.append("grade")
        return dict(success=True, take_action_cnt=1)

    env = SimpleNamespace(reset=lambda seed: state, get_target_arms=lambda: [],
                          capture_cameras=lambda active_wrist: dict(head_camera=view),
                          get_arm_state=lambda: None, apply_joint_targets=lambda: log.append("act"),
                          evaluate_external_outcome=grade)
    policy = SimpleNamespace(observe=lambda frame, arms: dict(candidates=[]), run=control)
    return env, row, policy, log


def test_smoke_no_model_actions_or_grade(episode):
    env, row, policy, log = episode
    result = twin._episode(env, row, policy, None)
    assert log == [] and result["model_calls"] == 0 and "success" not in result


def test_one_terminal_grade(episode):
    env, row, policy, log = episode
    result = twin._episode(env, row, policy, object())
    assert log == ["act", "grade"]
    assert json.loads(json.dumps(result))["success"] is True


def test_reject_action_mismatch(episode):
    env, row, policy, log = episode
    env.evaluate_external_outcome = lambda: dict(success=True, take_action_cnt=0)
    with pytest.raises(RuntimeError, match="action count"):
        twin._episode(env, row, policy, object())


@pytest.mark.parametrize("field,value", [("seed", 0), ("step_lim", 6), ("instruction", "changed")])
def test_invalid_reset(episode, field, value):
    env, row, policy, log = episode
    env.reset(1)[field] = value
    with pytest.raises(ValueError):
        twin._episode(env, row, policy, object())
    assert not log


@pytest.fixture
def native(tmp_path, monkeypatch):
    """Exercise the official adapter using only a small public-API test double."""
    from embodive.adapters.robotwin import official

    def write(name, content):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content))

    cfg = "env_cfg/task_config/"
    write(cfg + "demo_clean.yml", dict(embodiment=["aloha-agilex"],
                                     camera=dict(head_camera_type="head"),
                                     domain_randomization=dict(random_head_camera_dis=0)))
    write(cfg + "_embodiment_config.yml", {"aloha-agilex": dict(file_path="rig")})
    write(cfg + "_camera_config.yml", dict(head=dict(w=4, h=2, fovy=90)))
    write("description/task_instruction/test.json", dict(full_description=" <Move>  it "))
    write("rig/config.yml", dict(robot_pose=[[0, 1, 0, 1, 0, 0, 0]], gripper_scale=[0, .05],
                                  urdf_path="arm.urdf", static_camera_list=[
                                      dict(name="head_camera", position=[1, 2, 3],
                                           forward=[1, 0, 0], left=[0, 1, 0])]))
    write("rig/arm.urdf", """<robot>
        <joint name="fl_base_joint"><origin xyz="1 0 0" rpy="0 0 0"/></joint>
        <joint name="fr_base_joint"><origin xyz="-1 0 0" rpy="0 0 0"/></joint>
    </robot>""")
    events = []
    entity = SimpleNamespace(get_active_joints=lambda: list(range(8)),
                             get_qpos=lambda: [.01, .02, 0, 0, 0, 0, 0, 0])
    robot = SimpleNamespace(set_arm_joints=lambda q, v, side: events.append((side, q, v)),
                            set_gripper=lambda g, side, gripper_eps: events.append((side, g, gripper_eps)))
    for side in ("left", "right"):
        setattr(robot, f"{side}_entity", entity)
        setattr(robot, f"{side}_gripper", [(0,), (1,)])
        setattr(robot, f"{side}_arm_joints", list(range(2, 8)))
        setattr(robot, f"get_{side}_gripper_val", lambda: .8)
    task = SimpleNamespace(robot=robot, scene=SimpleNamespace(step=lambda: events.append("step")),
                           step_lim=1, take_action_cnt=0, get_instruction=lambda: None,
                           set_instruction=events.append, setup_demo=lambda **kw: events.append(kw),
                           check_success=lambda: events.append("grade") or True,
                           close_env=lambda clear_cache: events.append(("closed", clear_cache)))
    monkeypatch.setattr(official, "import_module", lambda name: SimpleNamespace(test=lambda: task))
    return official.OfficialEpisode(tmp_path, "test"), task, events


def test_footprint_rotation_preserves_vertical_axis(native):
    from embodive.adapters.robotwin.official import _mounts

    env, _, _ = native
    pose = dict(robot_pose=[[0, 0, 0, .707, 0, 0, .707]])
    position, rotation = _mounts(pose, env.urdf)["left"]
    np.testing.assert_array_equal(rotation[:, 2], [0., 0., 1.])
    np.testing.assert_allclose(position, [0., 1., 0.], atol=1e-15)


def test_official_lifecycle(native):
    env, task, events = native
    state = env.reset(1)
    assert state["instruction"] == events[1] == "Move it"
    args = events.pop(0)
    assert args["seed"] == args["now_ep_num"] == 1
    assert args["is_test"] and args["eval_mode"] and not args["need_plan"]
    assert {k for k, enabled in args["data_type"].items() if enabled} == {"depth", "rgb", "qpos"}
    np.testing.assert_allclose(env.get_target_arms()[0]["base_pos_w"], [1, 1, 0])
    assert env.get_arm_state("left")["gripper_width_m"] == pytest.approx(.03)
    events.clear()
    assert env.apply_joint_targets({"left": (np.ones(6), 0.)})
    assert len(events) == 50 and events[4::5] == ["step"] * 10
    np.testing.assert_allclose(events[0][1], .1)
    np.testing.assert_allclose(events[0][2], 25.)
    assert events[1] == ("left", pytest.approx(.72), .25)
    np.testing.assert_allclose(events[-5][1], 1.)
    np.testing.assert_allclose(events[-5][2], 0.)
    assert events[-2] == ("right", .8, .25)
    assert not env.apply_joint_targets({}) and len(events) == 50
    assert env.evaluate_external_outcome() == dict(success=True, score=100., step_lim=1, take_action_cnt=1)
    with pytest.raises(RuntimeError):
        env.evaluate_external_outcome()
    env.close()
    env.close()
    assert events[50:] == ["grade", ("closed", True)]


def test_physics_failure_blocks_grading(native):
    env, task, events = native
    task.get_instruction = lambda: "episode specific"
    assert env.reset(0)["instruction_source"] == "episode_setup_demo"

    def fail():
        assert task.take_action_cnt == 1
        raise ArithmeticError

    task.scene.step = fail
    with pytest.raises(ArithmeticError):
        env.apply_joint_targets({})
    with pytest.raises(RuntimeError):
        env.apply_joint_targets({})
    with pytest.raises(RuntimeError):
        env.evaluate_external_outcome()
    assert "grade" not in events


def test_head_only_metric_depth(native):
    env, task, events = native
    env.reset(0)
    rgba = np.ones((2, 4, 4), dtype=np.float32)
    rgba[:, :, 3] = [0, .5, 1, 1]
    position = np.zeros_like(rgba)
    position[:, :, 2] = [-1, -2, np.inf, 1]
    camera = SimpleNamespace(take_picture=lambda: events.append("capture"),
                             get_picture={"Color": rgba, "Position": position}.__getitem__)
    task.cameras = SimpleNamespace(static_camera_list=[None, camera],
                                   static_camera_name=["other", "head_camera"])
    task._update_render = lambda: events.append("render")
    view = env.capture_cameras()["head_camera"]
    assert events[-2:] == ["render", "capture"]
    np.testing.assert_allclose(view["depth"], [[0, 2, 0, 0]] * 2)
    np.testing.assert_allclose(view["K"], [[1, 0, 2], [0, 1, 1], [0, 0, 1]])
    np.testing.assert_allclose(view["T_world_cam"][:3], [[0, 0, 1, 1], [-1, 0, 0, 2], [0, -1, 0, 3]])
    assert view["rgb"].dtype == np.uint8 and view["depth"].dtype == np.float32


def test_no_random_camera(native):
    env, task, events = native
    task.random_head_camera_dis = .1
    with pytest.raises(ValueError, match="camera"):
        env.reset(1)
    env.close()
    assert events[-1] == ("closed", True)
