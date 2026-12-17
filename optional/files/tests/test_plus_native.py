"""Offline tests for the official Plus adapter. No assets or GL context needed."""
from hashlib import sha256
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from embodive.adapters.libero_plus import native, select
from embodive.adapters.libero_plus.episode import Plant


def test_virtual_bddl_and_initial_state(tmp_path, monkeypatch):
    spec = select("standard28")["libero_spatial-640"]
    virtual = tmp_path / spec.raw_bddl_file
    source = tmp_path / (virtual.name.partition("_view_")[0] + ".bddl")
    source.write_text("(:language Pick   the bowl)")
    spec.bddl_sha256 = sha256(source.read_bytes()).hexdigest()[:24]
    states = np.array([[1., 2.]])
    spec.loaded_state_sha = sha256(states[0].tobytes()).hexdigest()
    monkeypatch.setattr(native.load_numeric, "digest", spec.init_sha256, raising=False)
    task = NS(name=spec.task_name, bddl_file=virtual.name, init_states_file=spec.raw_init_states_file)
    suite = NS(get_task=lambda i: task, get_task_init_states=lambda i: states,
               get_task_bddl_file_path=lambda i: virtual)
    path, instruction, data = native.checked(suite, spec)
    assert path == str(virtual) and instruction == "Pick the bowl" and data is states
    states[0, 1] += 1
    with pytest.raises(ValueError, match="state"):
        native.checked(suite, spec)
    source.write_text("(:language Different)")
    with pytest.raises(ValueError, match="BDDL"):
        native.checked(suite, spec)


def test_depth_consensus():
    cam = dict(K=np.array([[128., 0, 64], [0, 128., 64], [0, 0, 1]]), T_world_cam=np.eye(4))
    base = np.zeros(3), np.eye(3)
    depth = np.full((128, 128), .8)
    depth[:32] = .6
    assert native.table_height(depth, cam, base) == pytest.approx(.8)
    with pytest.raises(RuntimeError, match="depth"):
        native.table_height(depth * 0, cam, base)


@pytest.mark.parametrize("category,level,size", [("Sensor Noise", 47, (256, 256)),
                                                 ("Camera Viewpoints", 0, (640, 480))])
def test_settle_and_limit(monkeypatch, category, level, size):
    steps, events, options = [], [], {}
    states = np.array([[1.]])
    fake = NS(env=NS(step=steps.append), noise=level, seed=events.append,
              reset=lambda: events.append("reset"), set_init_state=lambda a: events.append(a.item()),
              close=lambda: events.append("close"))

    def factory(**kwargs):
        options.update(kwargs)
        return fake

    monkeypatch.setitem(sys.modules, "libero.libero.envs", NS(OffScreenRenderEnv=factory))
    monkeypatch.setattr(native, "checked", lambda *args: ("virtual.bddl", "text", states))
    monkeypatch.setattr(native, "configure", lambda w: events.append("configure"))
    monkeypatch.setattr(native, "Sensors", lambda env, *rest: env)
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0")
    monkeypatch.setattr(native.random, "seed", lambda n: events.append(("python", n)))
    monkeypatch.setattr(native.np.random, "seed", lambda n: events.append(("numpy", n)))
    assert native.create(NS(category=category, effective_max_steps=220), None) is fake
    assert events == [("python", 0), ("numpy", 0), "configure", 0, "reset", "configure", 1.]
    assert steps == [[0.] * 6 + [-1.]] * 10
    assert options["camera_widths"] == [size[0], 512]
    assert options["camera_heights"] == [size[1], 512]
    assert options["horizon"] == 220 and options["ignore_done"]
    with pytest.raises(RuntimeError, match="Horizon"):
        Plant.actuate(NS(env=NS(_sim_steps_total=220), limit=220), [], False)


@pytest.mark.parametrize("level,family,severity", [(1, "motion_blur", 1), (20, "gaussian_blur", 10),
                                                   (21, "zoom_blur", 1), (40, "fog", 10),
                                                   (47, "glass_blur", 7)])
def test_official_noise_mapping(monkeypatch, level, family, severity):
    pytest.importorskip("PIL")
    api = NS(**{family: lambda image, severity: np.asarray(image) + severity})
    monkeypatch.setitem(sys.modules, "libero.libero.envs", NS(env_wrapper=api))
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    assert (native.corrupt(image, level) == severity).all()


def test_robot_only_fk_and_reset_observation(monkeypatch):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <camera name="agentview" pos="0 0 1.6" fovy="60"/>
      <body name="robot0_base">
        <body name="hand"><joint type="slide" axis="1 0 0"/>
          <geom size=".01"/><site name="gripper0_grip_site"/>
          <camera name="robot0_eye_in_hand"/>
          <body><joint type="slide" name="gripper0_finger_joint1"/><geom size=".01"/></body>
          <body><joint type="slide" name="gripper0_finger_joint2"/><geom size=".01"/></body>
        </body>
      </body>
      <body><joint type="slide"/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    data.qpos[:] = [.23, .02, -.01, .75]
    frames = []

    def render(**opts):
        frames.append(opts["camera_name"])
        shape = opts["height"], opts["width"]
        color = np.zeros((*shape, 3), np.uint8)
        color[-1] = 23
        return color, np.full(shape, .4)

    sim = NS(model=NS(_model=model), data=data, render=render)
    robot = NS(_ref_joint_pos_indexes=[0], robot_model=NS(eef_name="hand"))
    sensors = NS(sim=sim, robots=[robot], noise=41)
    depth = NS(get_real_depth_map=lambda sim, d: d * 2)
    monkeypatch.setitem(sys.modules, "robosuite.utils.camera_utils", depth)
    monkeypatch.setattr(native, "corrupt", lambda rgb, n: frames.append((n, rgb[0, 0, 0])))
    env = native.Sensors(sensors, dict(agentview=(256, 256), robot0_eye_in_hand=(512, 512)), "", None)
    assert frames == ["agentview", "agentview", "robot0_eye_in_hand", (41, 23)]
    assert env.table_z_world == pytest.approx(.8)
    position, quaternion, opening = native.proprio(env)
    np.testing.assert_allclose(position, [.23, 0, 0])
    np.testing.assert_allclose(quaternion, [0, 0, 0, 1])
    np.testing.assert_allclose(env.fk.qpos, [.23, .015, -.015, 0])
    assert opening == pytest.approx(.03)
    assert env.camera("wrist")["T_world_cam"][0, 3] == pytest.approx(.23)
