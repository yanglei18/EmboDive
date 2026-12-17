"""Validate ordered, immutable benchmark presets before dispatch."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).parent
SAFE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,148}")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(data.encode()).hexdigest()


def runtime_sha256(entry):
    """Fingerprint installed package code and data, independent of the checkout path."""
    root = HERE.parent
    selected = "v_" + entry.metadata.get("handoff", "")
    files = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.suffix not in {".py", ".json"} or not path.is_file():
            continue
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        # Promoting another experiment must not invalidate an unrelated running job.
        if (relative.parts[0] == "extensions" and len(relative.parts) > 2
                and relative.parts[1] != selected):
            continue
        files[relative.as_posix()] = sha256(path.read_bytes()).hexdigest()
    return digest(files)


def directory(benchmark):
    if not SAFE.fullmatch(benchmark):
        raise ValueError("Invalid benchmark name")
    return HERE if benchmark == "libero_pro" else HERE.parent / "adapters" / benchmark


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Preset:
    benchmark: str
    name: str
    metadata: dict
    keys: tuple

    def select(self, task):
        if task is None:
            return self.keys
        if task not in self.keys:
            raise ValueError(f"Task {task!r} does not belong to {self.benchmark}/{self.name}")
        return (task,)


def validate(benchmark, name, meta, keys, tasks):
    if (not SAFE.fullmatch(name) or not isinstance(keys, list) or not keys
            or len(set(keys)) != len(keys) or len(keys) != meta["count"]):
        raise ValueError(f"Invalid preset size or duplicate task in {benchmark}/{name}")
    if not re.fullmatch("[a-f0-9]{64}", meta["source_release"]):
        raise ValueError("Missing release fingerprint")
    if not all(SAFE.fullmatch(k) and k in tasks for k in keys):
        raise ValueError(f"Invalid task in {benchmark}/{name}")
    if digest([[k, tasks[k]] for k in keys]) != meta["roster_sha256"]:
        raise ValueError(f"Task order or metadata changed in {benchmark}/{name}")
    return Preset(benchmark, name, meta, tuple(keys))


def catalog(*, include_extensions=True):
    registry = read(HERE / "catalog.json")
    entries = {}
    for benchmark, specs in registry.items():
        root = directory(benchmark)
        tasks = read(root / "tasks.json")
        subsets = read(root / "presets.json")
        if set(specs) != set(subsets):
            raise ValueError(f"Preset list out of sync for {benchmark}")
        for name, meta in specs.items():
            entries[benchmark, name] = validate(benchmark, name, meta, subsets[name], tasks)
        if set(tasks) != {key for keys in subsets.values() for key in keys}:
            raise ValueError(f"Unreferenced task in {benchmark}")
    if include_extensions:
        from .extensions import extend
        return extend(entries)
    return entries
