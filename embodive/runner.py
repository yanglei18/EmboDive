"""Run one task. Model I/O stays in the parent process."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4
import yaml

from . import SOURCE_RELEASE
from .assets import manifest
from .config import load_config
from .planning.streaming import endpoint, stream
from .simulation.episode import worker
from .simulation.libero_pro import inputs


def receive(pipe, expected, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError(f"Simulator did not send {expected} in time")
    try:
        event, value = pipe.recv()
    except EOFError:
        raise RuntimeError("Simulation worker exited unexpectedly") from None
    if event == "error":
        raise RuntimeError(value)
    if event != expected:
        raise RuntimeError(f"Expected {expected}, got {event}")
    return value


def run(settings, key, *, mode="live", benchmark="libero_pro"):
    if mode not in ("live", "smoke", "demo"):
        raise ValueError("Unknown run mode")
    smoke = mode == "smoke"
    url = None
    if not smoke:
        url = os.environ.get("EMBODIVE_BASE_URL")
        if not url:
            raise ValueError("Set EMBODIVE_BASE_URL to your local model endpoint or use --smoke")
        endpoint(url)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    launch = monotonic()
    proc = ctx.Process(target=worker, args=(child, settings, key, launch, mode, benchmark))
    proc.start()
    child.close()
    try:
        instruction = receive(parent, "instruction", 180)
        timing = stream(parent, instruction, url, model=settings.model,
                        timeout=settings.timeout, smoke=smoke)
        result = receive(parent, "result", 120)
    except BaseException:
        try:
            parent.send(("error", monotonic(), "Planning interrupted"))
        except (BrokenPipeError, EOFError, OSError):
            pass
        raise
    finally:
        parent.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode != 0:
        raise RuntimeError("Simulation worker failed")
    if not smoke:
        if timing["request_s"] != result["request_s"]:
            raise RuntimeError("Incomplete planning handoff")
        result.update(first_token_s=timing["first_token_s"], model=settings.model)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Frozen task key, e.g. libero_object_lan-00")
    parser.add_argument("--config", type=Path, help="YAML settings, see configs/libero_pro_v6.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check inputs only, without a model or rendering")
    mode.add_argument("--smoke", action="store_true", help="Offline first RGB-D frame and synthetic SSE only")
    mode.add_argument("--demo", action="store_true", help="Real model, non-reference simulation. Allow CGL and report calibration or settled-state differences")
    args = parser.parse_args(argv)
    if args.task not in manifest("tasks"):
        parser.error("Unknown Pro task. See embodive/benchmarks/tasks.json")
    try:
        settings = load_config(args.config, data_root=args.data_root, calibration=args.calibration,
                               output_root=args.output_root)
        if args.check:
            row, _, _, _ = inputs(settings, args.task)
            print(f"Verified environment, task, source state and calibration: {args.task} ({row['cap']} steps)")
            return
        selected = "smoke" if args.smoke else "demo" if args.demo else "live"
        result = run(settings, args.task, mode=selected)
        # Only this legacy Pro command is tied to full160. Other entries use the catalog.
        result["source_release"] = SOURCE_RELEASE
        data = json.dumps(result, allow_nan=False, indent=2)
        if not args.smoke:
            folder = settings.output_root / selected / args.task / uuid4().hex
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(data + "\n", encoding="utf-8")
            print("Saved", folder / "result.json")
        print(data)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
