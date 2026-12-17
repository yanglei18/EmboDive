"""Read-only verification of the user's local Plus checkout and calibration."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embodive.adapters.libero_plus import runtime, select
from embodive.adapters.libero_plus.native import checked
from embodive.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--calibration")
    args = parser.parse_args()
    settings = load_config(data_root=args.data_root, calibration=args.calibration)
    with runtime(settings, offline=True) as factories:
        suites = {}
        for preset in ("standard28", "scaled56"):
            rows = select(preset)
            for spec in rows.values():
                if spec.suite_name not in suites:
                    suites[spec.suite_name] = factories[spec.suite_name]()
                checked(suites[spec.suite_name], spec)
            print(f"{preset}: {len(rows)} task specifications and initial states verified")


if __name__ == "__main__":
    main()
