"""Recover the frozen V2 selection using only the official step limit table."""
from hashlib import sha256
import json
from pathlib import Path
import re

LIMITS = "41c62bd26184977bae45aee555edd0cc21de5cddf560c2595921fc23a1e3b551"
TASKS = "749f7b56b155dcd9e66ce006e6f3c0e10db3c292118215579a77f583a002b8d3"
FIELDS = ("task_sha", "language_sha", "instruction_sha")


def official(path: Path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != LIMITS:
        raise ValueError("Unexpected official RoboTwin step limits SHA-256")
    # This exact pinned file is a flat sequence of <identifier>: <integer> pairs.
    return [(name, int(n)) for name, n in re.findall(
        r"(?m)^([a-z0-9_]+):[ \t]*(\d+)[ \t]*$", raw.decode())]


def restore(recipe: dict, limits: Path) -> dict:
    table = official(limits)
    rows = recipe["rows"]
    if len(rows) != 16:
        raise ValueError("Expected 16 rt1 V2 selectors")
    tasks = {}
    for index, task, language, instruction in rows:
        if type(index) is not int or not 0 <= index < len(table):
            raise ValueError("Invalid V2 task index")
        name, limit = table[index]
        for seed in (0, 1):
            key = f"{name}__seed{seed:03}"
            tasks[key] = dict(task=name, seed=seed, limit=limit, task_sha=task,
                              language_sha=language, instruction_sha=instruction)
    content = (json.dumps(tasks, ensure_ascii=False, indent=2) + "\n").encode()
    if sha256(content).hexdigest() != TASKS:
        raise ValueError("Unexpected rt1 V2 tasks SHA-256")
    return tasks
