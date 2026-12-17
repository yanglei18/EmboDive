"""One Core32 episode using the pinned RoboTwin task, robot and camera APIs."""
from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


SIDES = ("left", "right")
SUBSTEPS = 10
PHYSICS_HZ = 250


def _instruction(value):
    text = " ".join(str(value or "").replace("<", "").replace(">", "").split())
    if any(c in text for c in "{}"):
        raise ValueError("Incomplete RoboTwin instruction")
    return text


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Invalid calibration vector")
    return np.asarray(vector) / length


def _head_calibration(rig, spec):
    mount = next(cam for cam in rig["static_camera_list"] if cam["name"] == "head_camera")
    # OpenCV optical axes in world coordinates, derived only from the rig YAML.
    z = _unit(mount["forward"])
    y = _unit(np.cross(_unit(mount["left"]), z))
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    transform[:3, 3] = mount["position"]
    cx, cy = spec["w"] / 2, spec["h"] / 2
    focal = cy / math.tan(math.radians(spec["fovy"]) / 2)
    if not np.isfinite(transform).all() or not math.isfinite(focal) or focal <= 0:
        raise ValueError("Invalid head calibration")
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]]), transform


def _configuration(sim, name):
    cfg = sim / "env_cfg/task_config"

    def read(filename):
        return yaml.safe_load((cfg / filename).read_text(encoding="utf-8"))

    options = read("demo_clean.yml")
    if (options["embodiment"] != ["aloha-agilex"]
            or options["domain_randomization"]["random_head_camera_dis"] != 0):
        raise ValueError("Expected fixed ALOHA-AgileX rig")
    directory = read("_embodiment_config.yml")["aloha-agilex"]["file_path"]
    rig = yaml.safe_load((sim / directory / "config.yml").read_text(encoding="utf-8"))
    for side in SIDES:
        options[f"{side}_robot_file"] = directory
        options[f"{side}_embodiment_config"] = deepcopy(rig)
    head = read("_camera_config.yml")[options["camera"]["head_camera_type"]]
    options.update(task_name=name, dual_arm_embodied=True, need_plan=False,
                   head_camera_h=head["h"], head_camera_w=head["w"],
                   render_freq=0, eval_mode=True, eval_video_path=None,
                   collect_data=False, save_data=False,
                   data_type=dict(rgb=True, depth=True, qpos=True, third_view=False,
                                  pointcloud=False, observer=False, endpose=False,
                                  mesh_segmentation=False, actor_segmentation=False))
    return options, rig, head, sim / directory / rig["urdf_path"]


def _mounts(rig, urdf):
    pose = np.array(rig["robot_pose"][0], dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("Invalid robot pose")
    # Use the identity-plus-skew form to retain the reference rounding for
    # the footprint yaw and leave the vertical coordinate exactly unchanged.
    quat = _unit(pose[3:])
    skew = np.cross(np.eye(3), quat[1:])
    rotation = np.eye(3) + 2 * (quat[0] * skew + skew @ skew)
    root = ElementTree.parse(urdf).getroot()
    mounts = {}
    for side, prefix in zip(SIDES, ("fl", "fr")):
        origin = root.find(f"joint[@name='{prefix}_base_joint']/origin")
        xyz = np.array(origin.attrib["xyz"].split(), dtype=float)
        rpy = np.array(origin.attrib["rpy"].split(), dtype=float)
        mounts[side] = (pose[:3] + rotation @ xyz, rotation @ Rotation.from_euler("xyz", rpy).as_matrix())
    return mounts


def _indices(robot, side):
    entity = getattr(robot, f"{side}_entity")
    indices = {joint: i for i, joint in enumerate(entity.get_active_joints())}
    arm = [indices[joint] for joint in getattr(robot, f"{side}_arm_joints")]
    fingers = [indices[joint] for joint, *_ in getattr(robot, f"{side}_gripper") if joint in indices]
    return entity, arm, fingers[:2], getattr(robot, f"get_{side}_gripper_val")


class OfficialEpisode:
    def __init__(self, sim: Path, name: str):
        self.options, rig, head, self.urdf = _configuration(sim, name)
        self.K, self.transform = _head_calibration(rig, head)
        self.mounts = _mounts(rig, self.urdf)
        self.scale = tuple(rig["gripper_scale"])
        path = sim / "description/task_instruction" / f"{name}.json"
        self.description = _instruction(json.loads(path.read_text(encoding="utf-8"))["full_description"])
        if not self.description:
            raise ValueError("Missing RoboTwin task description")
        self.factory = getattr(import_module(f"envs.{name}"), name)
        self.task = None
        self.ready = False

    def reset(self, seed):
        self.close()
        task = self.task = self.factory()
        task.setup_demo(seed=seed, now_ep_num=seed, is_test=True, **deepcopy(self.options))
        if getattr(task, "random_head_camera_dis", 0):
            raise ValueError("Randomized camera cannot use static calibration")
        if type(task.step_lim) is not int or task.step_lim <= 0 or task.take_action_cnt != 0:
            raise ValueError("Invalid native action budget")
        text = _instruction(task.get_instruction())
        if not text:
            task.set_instruction(self.description)
        self.encoders = {side: _indices(task.robot, side) for side in SIDES}
        self.home = {side: self.get_arm_state(side)["qpos"] for side in SIDES}
        self.limit = task.step_lim
        self.ready = True
        return dict(seed=seed, step_lim=self.limit, instruction=text or self.description,
                    instruction_source="episode_setup_demo" if text else "official_task_full_description")

    def get_target_arms(self):
        return [dict(arm_key=side, arm_name=f"{side}_arm", urdf=self.urdf,
                     base_pos_w=position.copy(), base_rot_w=rotation.copy(),
                     init_qpos=self.home[side].copy(), gripper_scale=self.scale, gripper_bias=.142)
                for side, (position, rotation) in self.mounts.items()]

    def get_arm_state(self, side):
        entity, arm, fingers, command = self.encoders[side]
        q = np.asarray(entity.get_qpos(), dtype=float)
        opening = np.maximum(q[fingers], 0.)
        valid = bool(opening.size and np.isfinite(opening).all())
        width = float(2 * opening.mean()) if valid else 0.
        lo, hi = self.scale
        cmd = float(np.clip(command(), 0., 1.))
        return dict(qpos=q[arm], gripper_cmd=cmd, gripper_width_valid=valid,
                    gripper_width_m=width,
                    gripper_norm=float(np.clip((width / 2 - lo) / (hi - lo), 0., 1.)) if valid else cmd)

    def _active(self):
        if not self.ready or self.task.step_lim != self.limit:
            raise RuntimeError("Episode is unavailable, faulted, graded or has changed budget")
        return self.task

    def apply_joint_targets(self, targets):
        task = self._active()
        if task.take_action_cnt >= self.limit:
            return False
        # Reserve before dispatch. Any exception leaves the episode ungradable.
        self.ready = False
        motions = []
        for side in SIDES:
            state = self.get_arm_state(side)
            start, grip = state["qpos"], state["gripper_cmd"]
            goal, opening = targets.get(side, (start, grip))
            delta = np.asarray(goal, dtype=float).reshape(6) - start
            change = float(np.clip(opening, 0., 1.)) - grip
            if not np.isfinite(delta).all() or not math.isfinite(change):
                raise ValueError("Invalid joint motion")
            motions.append((side, start, delta, delta / (SUBSTEPS / PHYSICS_HZ), grip, change))
        task.take_action_cnt += 1
        stop = np.zeros(6)
        for tick in range(1, SUBSTEPS + 1):
            fraction = tick / SUBSTEPS
            for side, start, delta, velocity, grip, change in motions:
                task.robot.set_arm_joints(start + fraction * delta, stop if tick == SUBSTEPS else velocity, side)
                task.robot.set_gripper(grip + fraction * change, side, gripper_eps=.25)
            task.scene.step()
        self.ready = True
        return True

    def capture_cameras(self, active_wrist=None):
        if active_wrist is not None:
            raise ValueError("Core32 v2 uses only the head camera")
        task = self._active()
        task._update_render()
        cameras = task.cameras
        camera = cameras.static_camera_list[cameras.static_camera_name.index("head_camera")]
        camera.take_picture()
        color = np.clip(255 * camera.get_picture("Color"), 0, 255).astype(np.uint8)
        depth = -camera.get_picture("Position")[:, :, 2].astype(np.float32)
        depth[(color[:, :, 3] == 0) | ~np.isfinite(depth) | (depth <= 0)] = 0.
        height, width = depth.shape
        return dict(head_camera=dict(camera_name="head_camera", width=width, height=height,
                                     rgb=np.ascontiguousarray(color[:, :, :3]), depth=depth,
                                     K=self.K.copy(), T_world_cam=self.transform.copy()))

    def evaluate_external_outcome(self):
        task = self._active()
        self.ready = False
        success = bool(task.check_success())
        return dict(success=success, score=100. if success else 0.,
                    take_action_cnt=task.take_action_cnt, step_lim=self.limit)

    def close(self):
        self.ready = False
        task, self.task = self.task, None
        if task is not None:
            task.close_env(clear_cache=True)
