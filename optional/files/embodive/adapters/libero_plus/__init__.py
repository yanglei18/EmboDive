"""Native LIBERO-Plus adapter. Run once per isolated process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import types

from embodive.assets import verify, verify_archive
from embodive.perception.calibration import verify_calibration
from embodive.planning.streaming import endpoint
from embodive.simulation.runtime import _scratch_directory, no_connections


REVISIONS = {
    "PLUS": "4976dc30028e805ff8094b55501d532c48fec182",
}
HASHES = {
    "PLUS/libero/libero/benchmark/task_classification.json": "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6",
}


def manifest(name):
    path = Path(__file__).with_name(name + ".json")
    verify(path, {
        "tasks": "4df88b523527ab03c434ce08ee7ef2d5ae80c2fb91434b268813b310d4a7daa7",
        "presets": "a0a10968a19b581fa01694443a6a90d7bb38ef74434c51e4452c5f0f946dcc19",
    }[name])
    return json.loads(path.read_text(encoding="utf-8"))


def archives(root):
    return {root / "plus-assets/assets.zip": "96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf"}


def verify_sources(root, verified=None):
    for name, revision in REVISIONS.items():
        checkout = root / name
        if not (checkout / ".git").exists():
            raise FileNotFoundError(f"Provide a local {name} checkout at {revision}")
        git = ["git", "--no-optional-locks", "-C", str(checkout)]
        head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        if head != revision:
            raise ValueError(f"{name} revision mismatch")
        subprocess.run(git + ["diff", "--quiet", "--no-ext-diff", "HEAD", "--", "*.py"], check=True)
        extra = subprocess.check_output(git + ["ls-files", "--others", "--", "*.py"])
        if extra:
            raise ValueError(f"Unexpected Python files in {name}")
    for relative, expected in HASHES.items():
        verify(root / relative, expected)
    for path, expected in archives(root).items():
        verify_archive(path, expected, verified)
    assets = root / "PLUS/libero/libero/assets"
    if not assets.is_dir() or not any(assets.rglob("*.xml")):
        raise FileNotFoundError("Missing LIBERO-Plus XML assets")


@contextmanager
def runtime(settings, offline, verified=None):
    root = settings.data_root.resolve()
    verify_sources(root, verified)
    if sys.platform != "linux":
        raise RuntimeError("Native Plus requires Linux and EGL")
    if any(name in sys.modules for name in ("libero", "torch")):
        raise RuntimeError("Start a fresh process for LIBERO-Plus")
    if offline:
        sys.addaudithook(no_connections)
    sys.dont_write_bytecode = True
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    with _scratch_directory() as scratch:
        import yaml
        import cv2
        from .native import load_numeric

        cv2.setNumThreads(1)
        verify_calibration(settings.calibration)
        base = root / "PLUS/libero/libero"
        os.environ.update(LIBERO_CONFIG_PATH=scratch, MPLCONFIGDIR=scratch)
        paths = dict(benchmark_root=base, bddl_files=base / "bddl_files",
                     init_states=base / "init_files", assets=base / "assets", datasets=scratch)
        (Path(scratch) / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
        # Keep numerical state deserialization on the restricted reader.
        sys.modules["torch"] = types.ModuleType("torch")
        sys.modules["torch"].load = load_numeric
        sys.path.insert(0, str(root / "PLUS"))
        from libero.libero import benchmark

        if not Path(benchmark.__file__).resolve().is_relative_to(base):
            raise RuntimeError("Unexpected Plus imports")
        yield benchmark.get_benchmark_dict()


def select(preset):
    rows = manifest("tasks")
    return {key: types.SimpleNamespace(**rows[key]) for key in manifest("presets")[preset]}


def run(settings, key, *, mode="live", verified=None, preset=None):
    if mode not in ("check", "smoke", "live"):
        raise ValueError("Unknown Plus mode")
    from .native import checked
    url = os.environ.get("EMBODIVE_BASE_URL", "")
    if mode == "live":
        endpoint(url)
    with runtime(settings, mode != "live", verified) as suites:
        # The 28 overlapping rows have identical specs and initial states.
        if preset not in ("standard28", "scaled56"):
            preset = "standard28" if key in manifest("presets")["standard28"] else "scaled56"
        spec = select(preset)[key]
        suite = suites[spec.suite_name]()
        checked(suite, spec)
        if mode == "check":
            return dict(key=key, checked=True, loaded_state_sha=spec.loaded_state_sha)
        from embodive.perception.vision import load_calibration
        from .episode import episode

        load_calibration(settings.calibration)
        return episode(spec, suite, settings, url, spec.loaded_state_sha, mode == "smoke")
