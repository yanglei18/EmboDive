"""Rebuild the v6 template bank from a trusted, pinned Base LIBERO checkout."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodive.perception.calibration import generate
from embodive.simulation.runtime import environment

BASE_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/calibration.npz"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path. Calibration files are never replaced.")
    root = args.base.resolve(strict=True)
    git = ["git", "--no-optional-locks", "-C", str(root)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != BASE_COMMIT:
        parser.error("Expected Base LIBERO at " + BASE_COMMIT)
    args.output = args.output.resolve()
    with environment(root, portable=True) as (control_env, renderer):
        exact = generate(root, args.output, control_env)
    print(f"Calibration SHA-256 {sha256(args.output.read_bytes()).hexdigest()}")
    print(f"Renderer {renderer}. Frozen array match: {exact}")
    if not exact:
        sys.exit("Reference arrays differ from v6. Only --smoke and --demo accept this bank.")


if __name__ == "__main__":
    main()
