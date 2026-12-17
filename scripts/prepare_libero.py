"""Populate a new Pro data directory from pinned upstream files or local caches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodive.assets import manifest, task_paths, verify


PRO = "https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/eafdb809426b13153aa1e4c42d6601844217dfec/"
DATA = "https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/c86fc3b8293185a6f373677018ff3e37f8391602/"


def install(dest, expected, local, url, offline):
    if dest.exists():
        verify(dest, expected)
        return
    cached = local is not None and local.is_file()
    if offline and not cached:
        raise FileNotFoundError(f"Missing offline resource for {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent) as tmp:
        with (local.open("rb") if cached else urlopen(url, timeout=90)) as source:
            shutil.copyfileobj(source, tmp)
        tmp.flush()
        verify(Path(tmp.name), expected)
        # Atomically publish only verified files. Never replace an existing file.
        os.link(tmp.name, dest)


def prepare(data_root: Path, task: str, *, source=None, base=None, offline=False):
    tasks = manifest("tasks")
    if task != "all":
        tasks = {task: tasks[task]}
    root = data_root.resolve()
    jobs = []
    for name, entry in manifest("environment").items():
        if "base" in entry:
            local = base / entry["base"] if base else None
        else:
            local = source / "blobs" / entry["blob"] if source else None
        jobs.append((root / "PRO" / name, entry["sha256"], local, PRO + quote(name)))
    for key, row in tasks.items():
        for rel, field in zip(task_paths(key, row), ("bddl_sha", "init_sha")):
            local = source / rel if source else None
            jobs.append((root / rel, row[field], local, DATA + quote(rel.as_posix())))

    def process(job):
        if not job[0].resolve().is_relative_to(root):
            raise ValueError(f"Destination outside data root: {job[0]}")
        install(*job, offline)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(process, jobs):
            pass
    for folder in ("bddl_files", "init_files/libero_object"):
        directory = root / "PRO/libero/libero" / folder
        if not directory.resolve().is_relative_to(root):
            raise ValueError(f"Destination outside data root: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    print(f"Verified {len(tasks)} Pro task(s) and environment under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task", required=True, help="Frozen Pro key or all")
    parser.add_argument("--source", type=Path, help="Local Pro dataset and blobs cache")
    parser.add_argument("--base", type=Path, help="Optional Base LIBERO checkout for shared files")
    parser.add_argument("--offline", action="store_true", help="Never access the network")
    args = parser.parse_args()
    if args.task != "all" and args.task not in manifest("tasks"):
        parser.error("Unknown Pro task. See embodive/benchmarks/tasks.json")
    try:
        prepare(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
