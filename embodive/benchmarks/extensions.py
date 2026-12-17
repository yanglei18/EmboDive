"""Validate a self-contained, hash-pinned handoff without executing adapter code."""
from hashlib import sha256
import json
from pathlib import Path
import re

from .registry import SAFE, digest, directory, read, validate

HERE = Path(__file__).resolve().parents[1] / "extensions"
NAME = re.compile(r"[a-z][a-z0-9_]{0,62}")
HASH = re.compile("[a-f0-9]{64}")
MODULE = re.compile(r"v_[a-f0-9]{64}")
UNSAFE = re.compile(
    r"(?i)(?:/Users/|/home/|/mnt/|/root/|/workspace/|/private/|/data/|/scratch/|"
    r"https?://|ssh://|(?:\d{1,3}\.){3}\d{1,3}\b|BEGIN [\w ]*PRIVATE KEY|"
    r"(?:password|api[_-]?key|access_token|authorization|secret)[\"']?\s*[:=]|"
    r"(?:sk-|hf_|ghp_)[a-zA-Z0-9_-]{16,})"
)


def checked_file(root, name, limit=2_000_000):
    path = root / name
    if (not SAFE.fullmatch(name) or not path.is_file() or path.is_symlink()
            or path.stat().st_size > limit):
        raise ValueError(f"Invalid handoff file {name!r}")
    data = path.read_bytes()
    if len(data) > limit or UNSAFE.search(data.decode("utf-8")):
        raise ValueError(f"Review required for potentially private content in {name}")
    return data


def inspect_bundle(folder):
    """The descriptor, task order and every file hash are bound to the review token."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a real bundle directory")
    descriptor = checked_file(folder, "handoff.json")
    meta = json.loads(descriptor)
    fields = {"schema", "status", "source_release", "benchmark", "preset", "keys", "files"}
    if "base_preset" in meta:
        fields.add("base_preset")
    if (set(meta) != fields or meta["schema"] != 1 or meta["status"] != "accepted"
            or not NAME.fullmatch(meta["benchmark"]) or not NAME.fullmatch(meta["preset"])
            or not HASH.fullmatch(meta["source_release"])):
        raise ValueError("Only explicitly accepted, versioned handoffs are eligible")
    files = meta["files"]
    if not isinstance(files, dict) or len(files) > 64:
        raise ValueError("Invalid bundle file list")
    if files and not {"tasks.json", "adapter.py"}.issubset(files):
        raise ValueError("A new algorithm requires both adapter.py and tasks.json")
    payload = {"handoff.json": descriptor}
    for name, expected in files.items():
        if not re.fullmatch(r"(?:tasks\.json|[a-z][a-z0-9_]*\.py)", name):
            raise ValueError("Only flat adapter modules and task metadata are supported")
        data = checked_file(folder, name)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected content in {name}")
        payload[name] = data
    actual = {p.name for p in folder.iterdir() if p.name != "__pycache__"}
    if actual != set(payload):
        raise ValueError("Unlisted handoff files")
    token = sha256(descriptor).hexdigest()
    if meta["benchmark"] == "robotwin":
        if meta["preset"] in {"core32", "core32_v1", "v1"}:
            raise ValueError("Retired RoboTwin preset name")
        if meta.get("base_preset") != "core32_v2":
            raise ValueError("RoboTwin requires base_preset core32_v2")
    if files:
        if "base_preset" in meta and meta["benchmark"] != "robotwin":
            raise ValueError("A bundled adapter cannot also select a built-in policy")
        tasks = json.loads(payload["tasks.json"])
        if set(tasks) != set(meta["keys"]):
            raise ValueError("Tasks must exactly match the new adapter roster")
    else:
        # A roster-only handoff cannot redirect a native adapter or change its inputs.
        if meta["benchmark"] not in ("libero", "libero_pro", "libero_plus", "robotwin"):
            raise ValueError("New benchmarks require an adapter")
        tasks = read(directory(meta["benchmark"]) / "tasks.json")
    keys = meta["keys"]
    if not isinstance(keys, list) or not all(isinstance(k, str) and k in tasks for k in keys):
        raise ValueError("Unknown handoff task")
    metadata = dict(count=len(keys), source_release=meta["source_release"],
                    roster_sha256=digest([[k, tasks[k]] for k in keys]), handoff=token)
    if files:
        metadata["extension"] = "v_" + token
        if meta["benchmark"] == "robotwin":
            metadata["base_preset"] = meta["base_preset"]
    elif "base_preset" in meta or meta["benchmark"] in ("robotwin", "libero_plus"):
        # Identical keys can use different policies or task generators.
        name = meta.get("base_preset")
        builtin = read(directory(meta["benchmark"]) / "presets.json")
        if not isinstance(name, str) or name not in builtin or not set(keys) <= set(builtin[name]):
            raise ValueError("Specify a built-in base_preset containing all selected tasks")
        metadata["base_preset"] = name
    entry = validate(meta["benchmark"], meta["preset"], metadata, keys, tasks)
    return token, entry, payload


def extend(entries, root=HERE):
    for folder in sorted(root.glob("v_*")):
        token, entry, _ = inspect_bundle(folder)
        if folder.name != "v_" + token:
            raise ValueError("Activated handoff digest mismatch")
        pair = (entry.benchmark, entry.name)
        if pair in entries:
            raise ValueError("A handoff cannot replace an existing preset")
        entries[pair] = entry
    return entries
