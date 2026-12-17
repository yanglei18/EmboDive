"""Integrity checks for the frozen Pro environment and external task data."""

import hashlib
import json
from pathlib import Path


def manifest(name: str) -> dict:
    path = Path(__file__).parent / "benchmarks" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def archive_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def verify_archive(path, expected, verified=None):
    """A batch may reuse a large-file check only for the same, unchanged file."""
    token = (str(path.resolve()), expected, archive_identity(path))
    if verified is None or token not in verified:
        verify(path, expected)
        if token[-1] != archive_identity(path):
            raise ValueError("Archive changed during verification")
        if verified is not None:
            verified.add(token)


def verify_environment(data_root: Path, verified=None) -> None:
    root = data_root / "PRO"
    expected = manifest("environment")
    for relative, entry in expected.items():
        verify_archive(root / relative, entry["sha256"], verified)
    for path in (root / "libero").rglob("*"):
        if path.suffix in {".py", ".pyc", ".pyd", ".so"} and path.relative_to(root).as_posix() not in expected:
            raise ValueError(f"Unexpected code under PRO: {path.name}. Use a clean data directory.")


def task_paths(key: str, row: dict) -> tuple[Path, Path]:
    folder = key.rsplit("-", 1)[0]
    return (
        Path("bddl_files") / folder / (row["name"] + ".bddl"),
        Path("init_files") / folder / (row["name"] + ".pruned_init"),
    )


def load_task(data_root: Path, key: str) -> tuple[dict, Path, Path]:
    row = manifest("tasks")[key]
    bddl, init = task_paths(key, row)
    verify(data_root / bddl, row["bddl_sha"])
    verify(data_root / init, row["init_sha"])
    return row, data_root / bddl, data_root / init
