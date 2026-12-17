"""Validate the immutable task inputs and reset exactly as in v6."""
from hashlib import sha256
import random

from ..assets import load_task, verify_environment
from ..perception.calibration import verify_calibration

CAPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def inputs(settings, key, *, portable=False, verified=None):
    from .states import states

    row, bddl, init = load_task(settings.data_root, key)
    if row["index"] != 0 or CAPS[row["suite"]] != row["cap"]:
        raise ValueError("Unexpected Pro protocol")
    verify_environment(settings.data_root, verified)
    matched = verify_calibration(settings.calibration, strict=not portable)
    start = states(init)[0].copy()
    if sha256(start.tobytes()).hexdigest() != row["source_state_sha"]:
        raise ValueError("Initial state does not match the frozen task")
    return row, bddl, start, matched


def reset(control_env, row, bddl, start, *, portable):
    import numpy as np

    random.seed(2026)
    np.random.seed(2026)
    env = control_env(bddl_file_name=str(bddl), use_camera_obs=False,
                      has_offscreen_renderer=False, hard_reset=False, control_freq=20)
    try:
        env.seed(2026)
        env.reset()
        env.set_init_state(start)
        for _ in range(10):
            obs, *_ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        initial = sha256(env.get_sim_state().tobytes()).hexdigest()
        expected_text = row["bddl_instruction_sha"] if row.get("kind") == "base" else row["instruction_sha"]
        if sha256(env.language_instruction.encode()).hexdigest() != expected_text:
            raise ValueError("Task instruction mismatch")
        if initial != row["state_sha"] and not portable:
            raise ValueError(
                "Settled state differs from v6 after 10 idle steps. "
                f"Expected {row['state_sha']}, got {initial}. Use --smoke for diagnosis."
            )
        return env, obs, initial
    except BaseException:
        env.close()
        raise
