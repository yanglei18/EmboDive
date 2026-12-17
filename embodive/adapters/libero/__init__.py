"""Base LIBERO v6, including the second initial state used in Scaled 80."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ...assets import verify
from ...perception.calibration import verify_calibration
from ...simulation.libero_pro import CAPS

REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text(encoding="utf-8"))


def checkout(settings):
    return Path(os.environ.get("EMBODIVE_LIBERO_ROOT") or settings.data_root / "base-libero").resolve()


def verify_checkout(root):
    if not (root / ".git").exists():
        raise FileNotFoundError(f"Provide Base LIBERO at {REVISION} under data/base-libero or set EMBODIVE_LIBERO_ROOT")
    git = ["git", "--no-optional-locks", "-C", str(root)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Base LIBERO revision mismatch")
    changed = subprocess.run(git + ["diff", "--no-ext-diff", "--quiet", "HEAD", "--", "libero"])
    if changed.returncode or subprocess.check_output(git + ["ls-files", "--others", "--", "libero/*.py"]):
        raise ValueError("Use an unmodified, pinned Base LIBERO checkout")


def instruction(row):
    # Canonical benchmark Task.language differs from BDDL language on 25 of 40 tasks.
    name = row["name"]
    if name[0].isupper():
        name = name[name.index("SCENE") + (8 if "SCENE10" in name else 7):]
    text = name.replace("_", " ")
    if hashlib.sha256(text.encode()).hexdigest() != row["instruction_sha"]:
        raise ValueError("Base benchmark instruction mismatch")
    return text


def inputs(settings, key, *, portable=False):
    from ...simulation.states import states

    row = TASKS[key]
    suite, name, index = row["suite"], row["name"], row["index"]
    if (index not in (0, 1) or CAPS[suite] != row["cap"] or row["kind"] != "base"
            or key != f"{suite}-{row['task_id']:02d}-i{index}" or Path(name).name != name):
        raise ValueError("Invalid Base task metadata")
    root = checkout(settings)
    verify_checkout(root)
    base = root / "libero/libero"
    bddl = base / "bddl_files" / suite / (name + ".bddl")
    init = base / "init_files" / suite / (name + ".pruned_init")
    verify(bddl, row["bddl_sha"])
    verify(init, row["init_sha"])
    matched = verify_calibration(settings.calibration, strict=not portable)
    start = states(init)[index].copy()
    if hashlib.sha256(start.tobytes()).hexdigest() != row["source_state_sha"]:
        raise ValueError("Base initial state mismatch")
    return dict(row, task_instruction=instruction(row)), bddl, start, matched
