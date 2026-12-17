"""Offline check for an unpacked review build. Uses the standard library only."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def verify(root: Path) -> str:
    runtime = root / "embodive"
    files = {}
    for path in runtime.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected runtime symlink")
        if not path.is_file() or path.suffix not in {".py", ".json"}:
            continue
        files[path.relative_to(runtime).as_posix()] = sha256(path.read_bytes()).hexdigest()
    actual = sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if actual != (root / "scripts/runtime.sha256").read_text(encoding="utf-8").strip():
        raise ValueError("Runtime hash mismatch. Use a clean copy or track your changes separately.")
    sys.path.insert(0, str(root))
    from embodive.benchmarks.registry import catalog
    entries = catalog()
    print(f"{len(files)} runtime files, {len(entries)} presets, SHA-256 {actual}")
    return actual


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
