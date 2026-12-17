"""RoboTwin Core32 v2. One episode per fresh process."""
from hashlib import sha256
from ...assets import verify_archive
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).parent
PINS = json.loads((HERE / "pins.json").read_text())
TASKS = json.loads((HERE / "tasks.json").read_text())


def _verify(path, digest):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}. See docs/robotwin.md")


def archives(root):
    return {root / "robotwin-assets" / name: info["sha256"] for name, info in PINS["assets"].items()}


def _check(root, row, verified=None):
    sim = root / "RoboTwin"
    task = row["task"]
    _verify(sim / f"envs/{task}.py", row["task_sha"])
    _verify(sim / f"description/task_instruction/{task}.json", row["language_sha"])
    config = sim / "env_cfg/task_config"
    _verify(config / "demo_clean.yml", PINS["config_sha"])
    _verify(config / "_eval_step_limit.yml", PINS["limits_sha"])
    git = ["git", "--no-optional-locks", "-C", str(sim)]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != PINS["robotwin"]
            or subprocess.call([*git, "diff", "--no-ext-diff", "--quiet", "HEAD", "--", "envs", "env_cfg", "description"])
            or subprocess.check_output([*git, "ls-files", "--others", "--", "envs/*.py"])):
        raise ValueError("Use the clean RoboTwin revision in docs/robotwin.md")
    for name, info in PINS["assets"].items():
        path = root / "robotwin-assets" / name
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"Incomplete {name}")
        verify_archive(path, info["sha256"], verified)
        directory = sim / "assets" / path.stem
        if not directory.is_dir() or not any(directory.iterdir()):
            raise FileNotFoundError(f"Extract {name} under RoboTwin/assets")
    import yaml
    rig = yaml.safe_load((config / "_embodiment_config.yml").read_text())
    clean = yaml.safe_load((config / "demo_clean.yml").read_text())
    directory = sim / rig[clean["embodiment"][0]]["file_path"]
    _verify(directory / "config.yml", PINS["rig_sha"])
    embodiment = yaml.safe_load((directory / "config.yml").read_text())
    _verify(directory / embodiment["urdf_path"], PINS["urdf_sha"])
    if metadata.version("sapien") != "3.0.0b1" or metadata.version("mplib") != "0.2.1":
        raise RuntimeError("Expected sapien==3.0.0b1 and mplib==0.2.1")
    for module in ("numpy", "cv2", "scipy", "mplib"):
        if util.find_spec(module) is None:
            raise ModuleNotFoundError(module)
    return sim


def _bind_renderer():
    gpu = os.environ.get("EMBODIVE_ROBOTWIN_GPU", "")
    if not gpu.isdecimal():
        raise ValueError("Set EMBODIVE_ROBOTWIN_GPU to a reserved physical GPU index")
    query = subprocess.check_output(
        ["nvidia-smi", f"--id={int(gpu)}", "--query-gpu=pci.bus_id,uuid",
         "--format=csv,noheader,nounits"], text=True, timeout=15)
    bus, uuid = query.strip().split(", ")
    def normalize(value):
        fields = value.lower().split(":")
        domain = int(fields[0], 16) if len(fields) == 3 else 0
        return f"{domain:04x}:" + ":".join(fields[-2:])

    pci = normalize(bus)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not {gpu, uuid}.intersection(visible.split(",")):
        raise RuntimeError("Reserved GPU outside CUDA_VISIBLE_DEVICES")
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, ROBOTWIN_SHADER="default")
    import sapien

    def verified(device):
        if (device.cuda_id != 0 or normalize(device.pci_string) != pci
                or not device.can_render()):
            raise RuntimeError("SAPIEN renderer does not match reserved GPU")
        return device

    def device():
        return verified(sapien.Device("pci:" + pci))

    render = sapien.pysapien.render
    init = sapien.Scene.__init__
    shader = sapien.render.set_camera_shader_dir

    def setup_scene(self, systems=None):
        if systems is None:
            systems = [sapien.physx.PhysxCpuSystem(), render.RenderSystem(device())]
        systems = list(systems)
        for system in systems:
            if isinstance(system, render.RenderSystem):
                verified(system.device)
        init(self, systems)

    def setup_renderer(self, **kwargs):
        if kwargs.get("device") not in (None, "cuda:0", "pci:" + pci):
            raise ValueError("Conflicting renderer device")
        render.SapienRenderer.__init__(self, device())

    sapien.Scene.__init__ = setup_scene
    sapien.SapienRenderer.__init__ = setup_renderer
    sapien.render.set_camera_shader_dir = lambda _: shader("default")


def _load(name, path):
    spec = util.spec_from_file_location(name, path)
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _native(sim, task):
    _bind_renderer()
    os.chdir(sim)
    sys.path.insert(0, str(sim))
    import envs  # noqa: F401
    planner = _load("envs.robot.planner", sim / "envs/robot/planner.py")

    class GripperReset:
        plan_grippers = planner.MplibPlanner.plan_grippers

    if not hasattr(planner, "CuroboPlanner"):
        planner.CuroboPlanner = GripperReset
    from envs.robot.robot import Robot

    def reset_only(robot, scene=None):
        robot.communication_flag = False
        robot.left_planner = GripperReset()
        robot.right_planner = GripperReset()

    Robot.set_planner = reset_only
    from .official import OfficialEpisode
    return OfficialEpisode(sim, task)


def _episode(env, row, policy, connection):
    import numpy as np
    state = env.reset(row["seed"])
    if state["seed"] != row["seed"] or state["step_lim"] != row["limit"]:
        raise ValueError("Unexpected seed or step limit")
    text = state["instruction"]
    if (state["instruction_source"] != "episode_setup_demo"
            and sha256(text.encode()).hexdigest() != row["instruction_sha"]):
        raise ValueError("Unexpected official instruction")
    arms = env.get_target_arms()

    def camera():
        return env.capture_cameras(active_wrist=None)["head_camera"]

    view = camera()
    if not (np.ptp(view["rgb"]) > 5 and (view["depth"] > 0).mean() > 0.1):
        raise ValueError("Invalid head RGB-D frame")
    scene = policy.observe(view, arms)
    if connection is None:
        return dict(candidates=len(scene["candidates"]), external_grades=0, model_calls=0)
    info, trace, _, _ = policy.run(text, row["limit"], scene, arms, env.get_arm_state,
                                   env.apply_joint_targets, camera, connection)
    outcome = env.evaluate_external_outcome()
    if not outcome["take_action_cnt"] == len(trace) <= row["limit"]:
        raise RuntimeError("Native action count mismatch")
    return dict(**outcome, **info, sim_s=len(trace)*.04, external_grades=1)


def run(settings, key, *, mode="live", verified=None, preset=None):
    if preset not in (None, "core32_v2"):
        raise ValueError("Unknown RoboTwin policy")
    if mode not in ("check", "smoke", "live") or key not in TASKS:
        raise ValueError("Unknown Core32 mode or task")
    row = TASKS[key]
    result = dict(key=key, mode=mode, task=row["task"], seed=row["seed"],
                  limit=row["limit"], substeps=10, nominal_hz=25)
    sim = _check(settings.data_root.resolve(), row, verified)
    if mode == "check":
        return dict(**result, checked=True)
    connection = None
    if mode == "live":
        from ...planning.streaming import endpoint
        url = os.environ.get("EMBODIVE_BASE_URL", "")
        endpoint(url)
        connection = url, settings.model, settings.timeout
    env = _native(sim, row["task"])
    try:
        from . import v2_policy
        return dict(**result, **_episode(env, row, v2_policy, connection))
    finally:
        env.close()
