"""Assemble a separate checkout from the reviewed bundle and local upstream metadata."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import plus
import twin


LOCAL_ONLY = """# 本地生成目录 · Local use only

此目录及其 wheel、sdist 含外部文件生成的任务元数据，请勿再分发。
本地来源和使用权限由使用者负责核实。要分享项目源码，请使用未还原的源码候选包。

LicenseRef-Local-Benchmark-Data marks locally generated third-party metadata.
It grants no license to these materials. Their source terms still apply.
EmboDive's original code remains licensed under the MIT License.
"""


def encode(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def runtime(files: dict[str, bytes]) -> str:
    manifest = {path.removeprefix("embodive/"): sha256(blob).hexdigest()
                for path, blob in files.items() if path.startswith("embodive/")
                and path.endswith((".py", ".json"))}
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked(root: Path, name: str, digest: str) -> bytes:
    path = root / name
    if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid source file {name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Source checksum mismatch for {name}")
    return data


def variant(files: dict[str, bytes], spec: dict, selected: set[str]) -> dict[str, bytes]:
    catalog = {b: m for b, m in spec["catalog"].items()
               if b in ("libero", "libero_pro") or b in selected}
    files["embodive/benchmarks/catalog.json"] = encode(catalog)
    profile = {frozenset(): "libero", frozenset({"libero_plus"}): "plus",
               frozenset({"robotwin"}): "twin", frozenset({"libero_plus", "robotwin"}): "full"}[frozenset(selected)]
    version = spec["version"] + (".local." if selected else ".") + profile
    project = spec["project"].replace("@VERSION@", version)
    if selected:
        files["LOCAL_ONLY.md"] = LOCAL_ONLY.encode()
        files["README.md"] = ("> **本地生成版** · 该目录及其构建产物含第三方任务元数据，请勿转发。"
                              "详见 [使用范围](LOCAL_ONLY.md)。\n\n").encode() + files["README.md"]
        files[".gitignore"] += (b"\n*.whl\n/embodive/adapters/libero_plus/tasks.json\n"
                                b"/embodive/adapters/robotwin/tasks.json\n"
                                b"/embodive/adapters/robotwin/presets.json\n")
        project = project.replace('AND CC-BY-4.0"', 'AND CC-BY-4.0 AND LicenseRef-Local-Benchmark-Data"')
        project = project.replace('license-files = [', 'license-files = ["LOCAL_ONLY.md", ')
    if "libero_plus" not in selected:
        project = re.sub(r"(?ms)^plus = \[\n.*?^\]\n", "", project)
    if "robotwin" not in selected:
        project = re.sub(r"(?ms)^robotwin = \[\n.*?^\]\n", "", project)
        project = project.replace("for LIBERO and RoboTwin", "for LIBERO")
    for adapter in {"robotwin", "libero_plus"} - selected:
        project = project.replace(f'"embodive.adapters.{adapter}" = ["*.json"]\n', "")
    files["pyproject.toml"] = project.encode()
    actual = runtime(files)
    if actual != spec["runtimes"][profile]:
        raise ValueError("Runtime differs from the recorded profile")
    files["scripts/runtime.sha256"] = (actual + "\n").encode()
    # Include the exact source tree, including the independent setup tools in the clean sdist.
    files["MANIFEST.in"] = "".join(f"include {path}\n" for path in sorted(files)).encode()
    return files


def assemble(root: Path, output: Path, classification: Path | None, limits: Path | None) -> str:
    root = root.resolve()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("Use a new output directory outside the source tree")
    spec = json.loads((root / "optional" / "index.json").read_bytes())
    selected = {k for k, v in (("libero_plus", classification), ("robotwin", limits)) if v}
    if not selected:
        raise ValueError("Select at least one local metadata file")
    files = {}
    for name, info in spec["files"].items():
        if not set(info["requires"]).issubset(selected):
            continue
        if (Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name
                or name in ("", ".")):
            raise ValueError("Invalid output path")
        files[name] = checked(root, info["input"], info["sha256"])
    if classification:
        files["embodive/adapters/libero_plus/tasks.json"] = encode(
            plus.restore(spec["libero_plus"], classification))
    if limits:
        restored = twin.restore(spec["robotwin"], limits)
        files["embodive/adapters/robotwin/tasks.json"] = encode(restored)
        files["embodive/adapters/robotwin/presets.json"] = encode({"core32_v2": list(restored)})
    variant(files, spec, selected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        tree = Path(tmp) / "source"
        for path, data in files.items():
            dest = tree / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        tree.rename(output)
    return runtime(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--list", action="store_true", help="Show all presets and required local inputs")
    parser.add_argument("--data-root", type=Path, help="Local directory containing PLUS/ and RoboTwin/")
    parser.add_argument("--classification", type=Path, help="Local Plus task_classification.json")
    parser.add_argument("--limits", type=Path, help="Official RoboTwin env_cfg/task_config/_eval_step_limit.yml")
    parser.add_argument("--output", type=Path, help="New directory outside the current source tree")
    args = parser.parse_args()
    try:
        if args.list:
            spec = json.loads((root / "optional/index.json").read_bytes())
            for benchmark, entries in spec["catalog"].items():
                source = {"libero_plus": "--classification", "robotwin": "--limits"}.get(benchmark, "included")
                print(benchmark, ", ".join(entries), f"[{source}]")
            return
        if not args.output:
            parser.error("Specify --output for a new local checkout")
        if args.data_root:
            if args.classification or args.limits:
                parser.error("Choose --data-root or explicit input files")
            args.classification = args.data_root / "PLUS/libero/libero/benchmark/task_classification.json"
            args.limits = args.data_root / "RoboTwin/env_cfg/task_config/_eval_step_limit.yml"
        value = assemble(root, args.output, args.classification, args.limits)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print("Verified runtime SHA-256", value)
    print("Local benchmark files generated. Keep this directory and its build products private.")


if __name__ == "__main__":
    main()
