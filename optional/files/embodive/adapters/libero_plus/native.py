"""LIBERO-Plus task integrity, native physics and encoder-only sensors."""
import math
import re
from pathlib import Path
from hashlib import sha256
import os
import zipfile
import random
import numpy as np
from scipy.spatial.transform import Rotation
from embodive.simulation.states import _NumpyReader


def load_numeric(path):
    with zipfile.ZipFile(path) as z:
        member, = [name for name in z.namelist() if name.endswith('/data.pkl')]
        with z.open(member) as file:
            a = np.asarray(_NumpyReader(file).load())
    if a.dtype.kind != 'f' or a.ndim not in (1, 2) or not np.isfinite(a).all():
        raise ValueError('Invalid numeric initial states')
    load_numeric.digest = sha256(Path(path).read_bytes()).hexdigest()[:24]
    return a


def checked(suite, spec):
    task = suite.get_task(spec.task_id)
    if (task.name, task.bddl_file, task.init_states_file, spec.init_state_idx) != (
        spec.task_name, spec.raw_bddl_file, spec.raw_init_states_file, 0
    ):
        raise ValueError("Unexpected official Plus task")
    # The official wrapper parses the virtual filename for camera and noise.
    virtual = Path(suite.get_task_bddl_file_path(spec.task_id))
    physical = virtual
    if "_view_" in virtual.name and "_initstate_" in virtual.name:
        physical = virtual.with_name(virtual.name.partition("_view_")[0] + ".bddl")
    contents = physical.read_bytes()
    if sha256(contents).hexdigest()[:24] != spec.bddl_sha256:
        raise ValueError("Unexpected Plus BDDL")
    language = re.search(rb"\(\s*:language\s+([^)]+)\)", contents, re.I)
    if not language or not language[1].strip():
        raise ValueError("Missing BDDL instruction")
    instruction = " ".join(language[1].decode().split())
    states = suite.get_task_init_states(spec.task_id)
    if (load_numeric.digest != spec.init_sha256
            or sha256(states[0].tobytes()).hexdigest() != spec.loaded_state_sha):
        raise ValueError("Unexpected Plus state")
    return str(virtual), instruction, states


def corrupt(rgb, level):
    from PIL import Image
    from libero.libero.envs import env_wrapper

    if not 1 <= level <= 50:
        raise ValueError("Invalid Plus noise")
    family, index = divmod(level - 1, 10)
    name = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")[family]
    pixels = getattr(env_wrapper, name)(Image.fromarray(rgb), severity=index + 1)
    return np.clip(pixels, 0, 255).astype(np.uint8)


def table_height(depth, camera, base_pose):
    """Fit horizontal surfaces by weighted quantile consensus in reach of the arm."""
    z = depth[::4, ::4].astype(float)
    v, u = np.nonzero((z > .15) & (z < 5))
    k, pose = camera['K'], camera['T_world_cam']
    distance = z[v, u]
    xy = (np.column_stack((u, v)) * 4 - k[:2, 2]) * distance[:, None] / k[0, 0]
    world = np.column_stack((xy, distance)) @ pose[:3, :3].T + pose[:3, 3]
    origin, rotation = base_pose
    robot = (world - origin) @ rotation
    reach = (np.hypot(*robot[:, :2].T) >= .14) & (
        np.linalg.norm(robot - [0, 0, .333], axis=1) <= 1.25)
    heights = world[reach, 2]
    if len(heights) < 40:
        raise RuntimeError("Insufficient Plus depth coverage")

    # Sorted intervals allow repeated quantiles to share the same support.
    ordered = np.sort(heights)
    targets = np.percentile(ordered, np.linspace(5, 90, 35))
    lo = ordered.searchsorted(targets - .0045)
    hi = ordered.searchsorted(targets + .0045, side="right")
    weights = (hi - lo) / len(ordered)
    eligible = weights >= .08
    if not eligible.any():
        raise RuntimeError("No Plus support plane candidate")
    medians = np.array([np.median(ordered[a:b]) for a, b in zip(lo[eligible], hi[eligible])])
    penalty = .08 * np.maximum(0, medians - targets[2])
    scores = weights[eligible] - penalty
    height = medians[scores.argmax()]
    good = np.abs(heights - height) <= .0045
    count = good.sum()
    if scores.max() < 0 or count < 20 or good.mean() < .12:
        raise RuntimeError("Insufficient Plus plane support")
    spread = heights[good].std()
    spans = np.diff(np.percentile(robot[reach][good, :2], [5, 95], axis=0), axis=0)
    if spread > .006 or spread * (.5 + 1.96 / math.sqrt(count)) > .004 or spans.min() < .25:
        raise RuntimeError("Uncalibrated support plane")
    return float(height)


def configure(wrapper):
    # All sensor reads are explicit and synchronized by the servo loop.
    for sensor in wrapper.env._observables.values():
        sensor.set_enabled(False)
    sim = wrapper.sim
    quality = sim.model._model.vis.quality
    if quality.offsamples:
        quality.offsamples = 0
        renderer = sim._render_context_offscreen
        renderer.gl_ctx.make_current()
        renderer.con.free()
        renderer._set_mujoco_context_and_buffers()


class Sensors:
    def __init__(self, wrapper, sizes, instruction, states):
        import mujoco
        self.wrapper = wrapper
        self.sim = wrapper.sim
        self.model = self.sim.model._model
        self.task_instruction = instruction
        self._init_states = states
        self._sim_steps_total = 0
        self.noise = int(wrapper.noise)
        self.fk = mujoco.MjData(self.model)
        self.fk.qpos.fill(0)
        mujoco.mj_fwdPosition(self.model, self.fk)
        panda = wrapper.robots[0]
        self.arm = np.asarray(panda._ref_joint_pos_indexes)
        self.fingers = [self.model.joint(f'gripper0_finger_joint{i}').qposadr[0] for i in (1, 2)]
        self.hand = self.model.body(panda.robot_model.eef_name).id
        self.grip = self.model.site('gripper0_grip_site').id
        self.cameras = {}
        for name, (width, height) in sizes.items():
            f = height / 2 / math.tan(math.radians(self.model.camera(name).fovy[0]) / 2)
            k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
            self.cameras[name] = dict(camera_name=name, width=width, height=height, K=k)
        self.front = self.camera("agentview")
        base = self.fk.body("robot0_base")
        depth = self.render(self.front)[1]
        self.table_z_world = table_height(depth, self.front, (base.xpos, base.xmat.reshape(3, 3)))
        # The reset observation consumes one noise draw before the first policy sample.
        warmup, _ = self.render(self.front)
        self.render(self.camera("wrist"))
        if self.noise:
            corrupt(warmup, self.noise)

    def encoders(self):
        import mujoco
        q = self.sim.data.qpos
        left, right = q[self.fingers]
        opening = max(0., float(left - right))
        self.fk.qpos[self.arm] = q[self.arm]
        self.fk.qpos[self.fingers] = [opening / 2, -opening / 2]
        mujoco.mj_fwdPosition(self.model, self.fk)
        return opening

    def camera(self, key):
        if key == "wrist":
            self.encoders()
            key = "robot0_eye_in_hand"
        c = self.fk.camera(key)
        transform = np.eye(4)
        transform[:3, :3] = c.xmat.reshape(3, 3) * [1, -1, -1]
        transform[:3, 3] = c.xpos
        return dict(self.cameras[key], T_world_cam=transform)

    def render(self, camera, noisy=False):
        from robosuite.utils.camera_utils import get_real_depth_map
        rgb, raw = self.sim.render(camera_name=camera['camera_name'], depth=True,
                                   height=camera['height'], width=camera['width'])
        image = np.ascontiguousarray(rgb[::-1, :, :3], dtype=np.uint8)
        depth = np.ascontiguousarray(get_real_depth_map(self.sim, raw)[::-1], dtype=np.float32)
        if noisy and self.noise:
            image = corrupt(image, self.noise)
        return image, depth.reshape(camera['height'], camera['width'])

    def close(self):
        self.wrapper.close()


def proprio(env):
    width = env.encoders()
    rotation = Rotation.from_matrix(env.fk.xmat[env.hand].reshape(3, 3))
    return env.fk.site_xpos[env.grip].copy(), rotation.as_quat(), width


def create(s, suite):
    random.seed(0)
    np.random.seed(0)
    device = os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', '0')
    if device != '0' and device != os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError("Expected the same single EGL and CUDA device for Plus")
    from libero.libero.envs import OffScreenRenderEnv

    virtual, instruction, states = checked(suite, s)
    noisy = s.category == 'Sensor Noise'
    sizes = dict(agentview=(256, 256) if noisy else (640, 480), robot0_eye_in_hand=(512, 512))
    widths, heights = zip(*sizes.values())
    wrapper = OffScreenRenderEnv(bddl_file_name=virtual, camera_names=list(sizes),
                                 camera_widths=list(widths), camera_heights=list(heights),
                                 camera_depths=True, horizon=s.effective_max_steps, ignore_done=True)
    try:
        if not (1 <= wrapper.noise <= 50 if noisy else wrapper.noise == 0):
            raise ValueError("Unexpected Plus sensor noise")
        configure(wrapper)
        wrapper.seed(0)
        wrapper.reset()
        configure(wrapper)
        wrapper.set_init_state(states[0])
        for _ in range(10):
            wrapper.env.step([0.] * 6 + [-1.])
        return Sensors(wrapper, sizes, instruction, states)
    except BaseException:
        wrapper.close()
        raise
