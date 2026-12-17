"""Rebuild the frozen rt1 Plus metadata from a local classification file."""
from hashlib import sha256
import json
from pathlib import Path


CLASSIFICATION_SHA256 = "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6"
TASKS_SHA256 = "4df88b523527ab03c434ce08ee7ef2d5ae80c2fb91434b268813b310d4a7daa7"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CAPS = (220, 280, 300, 520)


def _verify_tasks(tasks):
    data = (json.dumps(tasks, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if sha256(data).hexdigest() != TASKS_SHA256:
        raise ValueError("Unexpected rt1 Plus tasks SHA256")


def export(tasks: dict) -> dict:
    """Preserve selection order as numeric suite/index pairs and three hashes."""
    _verify_tasks(tasks)
    return {"rows": [
        [SUITES.index(row["suite_name"]), row["task_id"], row["bddl_sha256"],
         row["init_sha256"], row["loaded_state_sha"]]
        for row in tasks.values()
    ]}


def restore(recipe: dict, classification: Path) -> dict:
    raw = classification.read_bytes()
    if sha256(raw).hexdigest() != CLASSIFICATION_SHA256:
        raise ValueError("Unexpected Plus classification SHA256")
    registry = json.loads(raw)
    tasks = {}
    for suite_id, index, bddl, init, state in recipe["rows"]:
        if not (type(suite_id) is int and 0 <= suite_id < len(SUITES)
                and type(index) is int and 0 <= index < len(registry[SUITES[suite_id]])):
            raise ValueError("Invalid Plus selector")
        suite = SUITES[suite_id]
        entry = registry[suite][index]
        key = f"{suite}-{index}"
        if entry["id"] != index + 1 or key in tasks:
            raise ValueError("Unexpected or duplicate Plus task")
        name = entry["name"]
        tasks[key] = dict(
            benchmark="libero_plus", suite_name=suite, base_suite=suite,
            category=entry["category"], task_id=index, task_name=name,
            init_state_idx=0, difficulty_level=entry["difficulty_level"],
            language_override="", effective_max_steps=CAPS[suite_id],
            bddl_sha256=bddl, init_sha256=init, init_source="libero_plus_suite_init",
            raw_bddl_file=name + ".bddl", raw_init_states_file=name + ".pruned_init",
            loaded_state_sha=state,
        )
    _verify_tasks(tasks)
    return tasks
