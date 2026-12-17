"""Run one accepted preset. Every native episode gets an isolated process."""
import argparse
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import os
from uuid import uuid4

import yaml

from .benchmarks.registry import catalog, runtime_sha256
from .config import load_config


def _native(pipe, benchmark, settings, key, mode, extension=None, verified=None, preset=None):
    try:
        if extension is not None:
            from importlib import import_module
            from .benchmarks.extensions import HERE, MODULE, inspect_bundle
            if not MODULE.fullmatch(extension):
                raise ValueError("Invalid extension name")
            token, preset, _ = inspect_bundle(HERE / extension)
            if extension != "v_" + token or key not in preset.keys or preset.benchmark != benchmark:
                raise ValueError("Extension mismatch")
            run = import_module(f"embodive.extensions.{extension}.adapter").run
        elif benchmark == "libero_plus":
            from .adapters.libero_plus import run
        elif benchmark == "robotwin":
            from .adapters.robotwin import run
        else:
            raise ValueError("Unsupported native backend")
        kwargs = {} if extension else dict(verified=verified, preset=preset)
        result = run(settings, key, mode=mode, **kwargs)
        pipe.send(("ok", result))
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


def native(benchmark, settings, key, mode, extension=None, verified=None, preset=None):
    ctx = mp.get_context("spawn")
    read, write = ctx.Pipe(duplex=False)
    args = (write, benchmark, settings, key, mode, extension, verified, preset)
    proc = ctx.Process(target=_native, args=args)
    proc.start()
    write.close()
    try:
        status, result = read.recv()
    except EOFError:
        raise RuntimeError("Native episode exited before returning a result") from None
    finally:
        read.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if status != "ok":
        raise RuntimeError(result)
    if proc.exitcode:
        raise RuntimeError("Native episode failed during teardown")
    return result


def dispatch(benchmark, settings, key, mode, *, verified=None, preset=None):
    if benchmark in ("libero", "libero_pro"):
        if mode == "check":
            if benchmark == "libero":
                from .adapters.libero import inputs
                row, _, _, _ = inputs(settings, key)
            else:
                from .simulation.libero_pro import inputs
                row, _, _, _ = inputs(settings, key, verified=verified)
            return dict(key=key, checked=True, index=row["index"], cap=row["cap"])
        from .runner import run
        return run(settings, key, mode=mode, benchmark=benchmark)
    return native(benchmark, settings, key, mode, verified=verified, preset=preset)


# Native drivers also return frames, source text and debugging details.
# Only public, scalar diagnostics belong in a portable episode summary.
FIELDS = set("""
suite kind task seed index cap limit steps take_action_cnt stop first_done sim_s wall_s
full_wall_s request_s first_token_s first_motion_s model_s hz control_hz nominal_hz
preview_steps corrections model_calls external_grades source_state_sha settled_state_sha
expected_state_sha initial_rgbd initial_sha first_rgb_sha final_state_sha loaded_state_sha
route settled_match calibration_match synthetic_sse synthetic_stream candidates task_actions
views physical_effects checked demo_success
""".split())


def public_result(entry, key, mode, raw):
    if raw.get("key", key) != key or raw.get("mode", mode) != mode:
        raise ValueError("Native task or execution mode mismatch")
    release = entry.metadata["source_release"]
    if raw.get("source_release", release) != release:
        raise ValueError("Native source release mismatch")
    row = {k: v for k, v in raw.items()
           if k in FIELDS and (v is None or isinstance(v, (int, float, str, bool)))}
    row.update(key=key, mode=mode, benchmark=entry.benchmark, preset=entry.name,
               source_release=entry.metadata["source_release"])
    for field in ("reference_classification", "base_preset", "handoff"):
        if field in entry.metadata:
            row[field] = entry.metadata[field]
    if mode == "live":
        success = raw.get("official", raw.get("success"))
        if not isinstance(success, bool):
            raise ValueError("Missing boolean native verdict")
        row["success"] = success
    if mode == "check" and raw.get("checked") is not True:
        raise ValueError("Incomplete resource check")
    return row


def save(path, data):
    text = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
    with path.open("x", encoding="utf-8") as out:
        out.write(text + "\n")


def evaluate(entry, settings, *, mode, task=None, expect_runtime_sha256=None):
    keys = entry.select(task)
    runtime = runtime_sha256(entry)
    if expect_runtime_sha256 is not None and runtime != expect_runtime_sha256:
        raise ValueError("Installed EmboDive runtime SHA-256 differs from the selected baseline")
    if mode == "dry-run":
        return dict(benchmark=entry.benchmark, preset=entry.name, mode=mode,
                    runtime_sha256=runtime, tasks=len(keys), keys=list(keys), **entry.metadata)
    if mode not in ("live", "check", "smoke"):
        raise ValueError("Unknown evaluation mode")
    if mode == "smoke" and not task:
        keys = keys[:1]
    if mode == "live":
        from .planning.streaming import endpoint
        endpoint(os.environ.get("EMBODIVE_BASE_URL", ""))
    summary = dict(benchmark=entry.benchmark, preset=entry.name, mode=mode,
                   runtime_sha256=runtime,
                   source_release=entry.metadata["source_release"],
                   roster_sha256=entry.metadata["roster_sha256"],
                   scheduled=len(keys), preset_size=len(entry.keys), completed=0)
    for field in ("reference_classification", "base_preset", "handoff"):
        if field in entry.metadata:
            summary[field] = entry.metadata[field]
    rows = []
    verified = set()
    if "extension" not in entry.metadata and entry.benchmark in ("robotwin", "libero_plus"):
        from .assets import verify_archive
        if entry.benchmark == "robotwin":
            from .adapters.robotwin import archives
        else:
            from .adapters.libero_plus import archives
        for archive, expected in archives(settings.data_root).items():
            verify_archive(archive, expected, verified)
    if mode == "live":
        root = settings.output_root / entry.benchmark / entry.name / uuid4().hex
        root.mkdir(parents=True)
        summary.update(model=settings.model, run_id=root.name,
                       started=datetime.now(timezone.utc).isoformat())
        save(root / "run.json", dict(summary, keys=list(keys)))
    try:
        for key in keys:
            if mode == "live" and runtime_sha256(entry) != runtime:
                raise RuntimeError("EmboDive code changed before dispatch")
            if "extension" in entry.metadata:
                raw = native(entry.benchmark, settings, key, mode, entry.metadata["extension"])
            else:
                raw = dispatch(entry.benchmark, settings, key, mode, verified=verified,
                               preset=entry.metadata.get("base_preset", entry.name))
            row = public_result(entry, key, mode, raw)
            if mode == "live" and runtime_sha256(entry) != runtime:
                raise RuntimeError("EmboDive code changed during the episode")
            row["runtime_sha256"] = runtime
            if mode == "live":
                save(root / f"{key}.json", row)
            rows.append(row)
            summary["completed"] = len(rows)
    except BaseException:
        if mode == "live":
            save(root / "incomplete.json", dict(summary, failed_key=key))
        raise
    if mode == "live":
        summary.update(successes=sum(row["success"] for row in rows),
                       full_preset=keys == entry.keys,
                       ended=datetime.now(timezone.utc).isoformat())
        save(root / "summary.json", summary)
    if len(rows) == 1:
        summary["episode"] = rows[0]
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark")
    parser.add_argument("--preset")
    parser.add_argument("--task", help="Select one exact key within the preset")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expect-runtime-sha256", help="Require the full runtime SHA-256 from a trusted dry-run")
    modes = parser.add_mutually_exclusive_group()
    for flag in ("list", "dry-run", "check", "smoke"):
        modes.add_argument("--" + flag, dest="mode", action="store_const", const=flag)
    parser.set_defaults(mode="live")
    args = parser.parse_args(argv)
    try:
        entries = catalog()
        if args.mode == "list":
            for (benchmark, preset), entry in entries.items():
                label = entry.metadata.get("reference_classification", "")
                print(benchmark, preset, len(entry.keys), entry.metadata["source_release"][:12], label)
            return
        if args.benchmark == "robotwin" and args.preset is None and args.mode != "live":
            args.preset = "core32_v2"
        selected = entries.get((args.benchmark, args.preset))
        if selected is None:
            parser.error("Supply a registered --benchmark and --preset. Use --list to inspect the catalog.")
        settings = load_config(args.config, data_root=args.data_root, calibration=args.calibration,
                               output_root=args.output_root)
        report = evaluate(selected, settings, mode=args.mode, task=args.task,
                          expect_runtime_sha256=args.expect_runtime_sha256)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
