<h1 align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/"><img src="docs/media/embodive-replay.gif" width="100%" alt="EmboDive: Turning a Locally Deployed VLM into a Real-Time Robot-Use Agent. A simulated arm reaches for a bowl, tests its grip and places it on a plate."></a>
</h1>

<p align="center">
  <strong>Lei&nbsp;Yang<sup>1</sup> &nbsp; Haibao&nbsp;Yu<sup>2</sup> &nbsp; Jiangtao&nbsp;Su<sup>1</sup> &nbsp; Ziying&nbsp;Song<sup>1</sup> &nbsp; Zirui&nbsp;Li<sup>1</sup><br>
  Yangang&nbsp;Ren<sup>1</sup> &nbsp; Haozhuang&nbsp;Chi<sup>1</sup> &nbsp; Heye&nbsp;Huang<sup>3</sup> &nbsp; Chen&nbsp;Lv<sup>1</sup></strong>
</p>

<p align="center">
  <sup>1</sup> Nanyang Technological University &nbsp;·&nbsp; <sup>2</sup> The University of Hong Kong<br>
  <sup>3</sup> Korea Advanced Institute of Science and Technology
</p>

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/"><b>Project Page</b></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/hero-bowl.mp4"><b>▶ Watch Video</b></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/EmboDive.pdf"><b>Technical Report (PDF)</b></a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
</p>

**EmboDive** lets a robot start moving while a local language model is still planning. In this [LIBERO-Pro replay](https://yanglei18.github.io/EmboDive-Project/#experience), the arm can reach above the bowl as soon as the model identifies it. The controller waits for a valid, complete plan before grasping, then checks the grip with a short lift.

## Video demos

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4"><img src="docs/media/stream.gif" width="32%" alt="Play streaming execution. The arm reaches for the bowl as the plan arrives."></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4"><img src="docs/media/lift.gif" width="32%" alt="Play the grasp comparison. On the left v5 releases the bowl, while on the right v6 tests its grip."></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4"><img src="docs/media/stack.gif" width="32%" alt="Play the dual-arm replay. The right arm moves the red block and the left stacks the green block."></a>
</p>

- [**▶ Streaming execution** · 8.5 s](https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4) — The arm starts moving while the plan is still streaming. [Compare start times](https://yanglei18.github.io/EmboDive-Project/#pace)
- [**▶ Grasp verification** · 11.0 s](https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4) — On the left, v5 releases the bowl. On the right, v6 lifts it to test the grip. [Inspect the grasp](https://yanglei18.github.io/EmboDive-Project/#verification)
- [**▶ Dual-arm stacking** · 11.7 s](https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4) — The right arm centers the red block and the left stacks the green block on top. [Follow both arms](https://yanglei18.github.io/EmboDive-Project/#tasks)

The first two clips show LIBERO-Pro simulations. In the third, MuJoCo replays recorded RoboTwin joint movements and simulates the blocks. [Explore more tasks](https://yanglei18.github.io/EmboDive-Project/#library)

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [One live episode](#one-live-episode) · [Reproducibility](#reproducibility) · [Code map](#code-map)

<details>
<summary><b>How planning, motion and feedback work together</b></summary>

The reference system runs **Qwen3.8-27B** locally without task-specific fine-tuning. The planner receives text. Local vision skills process RGB-D frames, and RoboTwin also supplies the planner with a text summary of measured object candidates. The controller uses arm pose and gripper feedback to decide when to continue or retry.

```mermaid
flowchart LR
    T["Task instruction"] --> P["Streaming text planner"]
    P -->|Source available| H["Pre-position above target"]
    P -->|Plan complete| G{"Plan valid?"}
    H -.->|Wait for completion| G
    G -->|Yes| C["Execute skill"]
    G -->|No| S["Stop before contact"]
    V["RGB-D and proprioception"] --> H
    V --> C
    C --> F["Check outcome"]
    F -->|Retry allowed| C
    F -->|Episode ends| E["Native task evaluation"]
```

[Explore the control loop](https://yanglei18.github.io/EmboDive-Project/#method) · [Step through the token stream](https://yanglei18.github.io/EmboDive-Project/#streaming) · [Static cover](docs/media/embodive.png)

</details>

> **rt1 · oss2 source candidate** — Simulation only. This version connects directly to the official LIBERO-Plus and RoboTwin environments. The project page reports earlier runs. Comparing success rates and timing with frozen rt1 requires paired runs on the same tasks and seeds.

## Quickstart

Use **Python 3.11** and Bash. Start in the unpacked source directory containing `pyproject.toml`. These steps verify the source, install the CLI and inspect one Pro task. You need Python packages, but no simulator, model, GPU or benchmark data.

```bash
python3.11 scripts/verify_source.py
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
embodive-evaluate --list
```

```bash
embodive-evaluate --benchmark libero_pro --preset standard32 \
  --task libero_goal_lan-08 --dry-run \
  --expect-runtime-sha256 "$(cat scripts/runtime.sha256)"
```

A clean source bundle reports **50 runtime files and 5 presets**. The dry run returns `"mode": "dry-run"`, `"tasks": 1` and the key `libero_goal_lan-08`. It also checks that the installed runtime matches the source fingerprint. No episode has run yet.

## Benchmarks

| Environment | CLI value for `--benchmark` | Presets | Source bundle |
|---|---|---|---|
| LIBERO Base | `libero` | `standard40`, `scaled80` | Included |
| LIBERO Pro | `libero_pro` | `standard32`, `scaled80`, `full160` | Included |
| LIBERO Plus | `libero_plus` | `standard28`, `scaled56` | Generate locally |
| RoboTwin 2.0 | `robotwin` | `core32_v2` | Generate locally |

The smaller presets overlap the larger ones. For example, `standard28` is a subset of `scaled56`. RoboTwin uses 16 tasks with seeds 0 and 1. These presets describe the evaluation protocol used by this project. Report each benchmark separately.

### Enable Plus and RoboTwin V2

Start in the **original source bundle**. Set `DATA_ROOT` to an absolute path holding the pinned [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) checkouts. The generator reads two files.

```text
$DATA_ROOT/
├── PLUS/libero/libero/benchmark/task_classification.json
└── RoboTwin/env_cfg/task_config/_eval_step_limit.yml
```

```bash
python3.11 optional/restore.py --list
python3.11 optional/restore.py --data-root "$DATA_ROOT" --output ../EmboDive-full
cd ../EmboDive-full
python3.11 scripts/verify_source.py
```

The output directory must be new and outside the source tree. Expect **66 runtime files and 8 presets**. To enable just one extension, replace `--data-root "$DATA_ROOT"` with `--classification "$DATA_ROOT/PLUS/libero/libero/benchmark/task_classification.json"` or `--limits "$DATA_ROOT/RoboTwin/env_cfg/task_config/_eval_step_limit.yml"`.

`optional/restore.py --list` shows supported presets. `embodive-evaluate --list` shows presets in the **installed** build. Install from the generated directory in a fresh virtual environment before testing those adapters. Keep the generated directory and its wheels local.

| Target | Install in the selected source tree | Additional setup |
|---|---|---|
| Base / Pro | `python -m pip install -e '.[sim,test]'` | Linux x86-64, OSMesa, llvmpipe and LIBERO calibration |
| Plus | `python -m pip install -e '.[sim,plus,test]'` | Linux, EGL, MagickWand, calibration and assets. Follow `docs/libero_plus.md` in the generated tree. |
| RoboTwin V2 | `python -m pip install -e '.[robotwin,test]'` | Separate environment with NVIDIA Vulkan, SAPIEN, MPlib and assets. Follow `docs/robotwin.md` in the generated tree. |

RoboTwin and LIBERO pin different SciPy versions. Use separate virtual environments. Generating a roster does not install simulation assets.

## One live episode

The following steps use the same Pro task as the quickstart. Start in the selected tree with its virtual environment active. Use a Linux x86-64 machine with OSMesa and llvmpipe for strict reproduction. On Ubuntu, the system dependencies include Git, Python venv, `libosmesa6`, `libgl1`, `libgl1-mesa-dri` and `libglib2.0-0`.

### 1. Prepare calibration and task data

Use a clean, trusted checkout and a filesystem that supports hard links. The commands below download external resources. Skip the clone if the pinned checkout already exists. The calibration tool refuses to overwrite an existing bank.

```bash
python -m pip install -e '.[sim,test]'
python -m pip check
mkdir -p data
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git data/base-libero
git -C data/base-libero checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python scripts/prepare_calibration.py --base data/base-libero --output data/calibration.npz
python scripts/prepare_libero.py --data-root data --base data/base-libero --task libero_goal_lan-08
```

Calibration uses ten LIBERO Object scenes to extract one 14×14 RGB template per class. Layout annotations select templates during calibration. The online Pro controller uses the resulting visual templates. Base reuses the checkout and calibration bank and needs no Pro downloads.

<details>
<summary>Prepare Pro from an existing offline cache</summary>

Set `PRO_CACHE` to the prepared directory containing `bddl_files/`, `init_files/` and `blobs/` indexed by Git blob ID. A standard Hugging Face cache alone lacks the environment files.

```bash
python scripts/prepare_libero.py --data-root data --task libero_goal_lan-08 \
  --offline --source "$PRO_CACHE" --base data/base-libero
```

</details>

### 2. Check the input and simulate the first observation

```bash
pro=(--benchmark libero_pro --preset standard32 --task libero_goal_lan-08 \
     --data-root data --expect-runtime-sha256 "$(cat scripts/runtime.sha256)")
embodive-evaluate "${pro[@]}" --check
embodive-evaluate "${pro[@]}" --smoke
```

| Mode | What it does | Calls the planner |
|---|---|---|
| `--dry-run` | Resolves the selected keys and runtime fingerprint | No |
| `--check` | Checks required resources and task inputs | No |
| `--smoke` | Resets the simulator and exercises perception. LIBERO also tests a synthetic planning stream. | No |
| No mode flag | Runs closed-loop control and native scoring | Yes |

**Keep `--task` for a single episode.** Without it, live mode runs the whole preset. Smoke mode uses the first key when none is specified. Smoke output is diagnostic and carries no success score.

### 3. Start the planner and run the task

Supply your own `Qwen3.8-27B-UD-Q4_K_M.gguf` ([file hash and source](THIRD_PARTY_NOTICES.md)) and a local llama.cpp-compatible service supporting SSE, grammar constraints, `cache_prompt` and `[DONE]`. In a separate terminal, set `MODEL_FILE` to the GGUF path and `MODEL_PORT` to an available port.

```bash
llama-server -m "$MODEL_FILE" --alias Qwen3.8-27B-UD-Q4_K_M --port "$MODEL_PORT"
```

In the activated project terminal, set `MODEL_PORT` to the same value. Reuse the private Numba cache for this batch in this environment. Record cold-start time separately.

```bash
export EMBODIVE_BASE_URL="http://localhost:${MODEL_PORT}"
export NUMBA_CACHE_DIR="$(mktemp -d)"
embodive-evaluate --benchmark libero_pro --preset standard32 \
  --task libero_goal_lan-08 --data-root data \
  --expect-runtime-sha256 "$(cat scripts/runtime.sha256)"
```

The client reads the endpoint from the environment. See [evaluation settings](configs/evaluation.yaml) for paths and model options. Keep credentials and private endpoints out of configuration files.

### 4. Read the result

`embodive-evaluate` writes to `outputs/<benchmark>/<preset>/<run_id>/` by default.

- `run.json` records the planned keys. Each `<task_key>.json` records the native outcome in `success`.
- `summary.json` reports `completed`, `successes` and `full_preset`. A one-task run normally has `full_preset=false`.
- `incomplete.json` identifies an interrupted batch. Report missing trials separately.

The Pro-only command `embodive-run --task libero_goal_lan-08` uses a different output path, `outputs/<mode>/<task>/<run_id>/result.json`. Its live result uses `official`. Adding `--demo` still queries the model and records `demo_success`. A zero process exit code alone says nothing about task success.

## Reproducibility

- **Identify the build.** Record `runtime_sha256`, `source_release`, `roster_sha256`, model file hash, seed, hardware, renderer, concurrency and cache state. The complete oss2 runtime is `030ac16569b4469db78f71df32559447da56841454e44ed1d7ac0928cc126f14`. Each subset has a different runtime hash.
- **Preserve the control budget.** Pro v6 uses seed 2026, initial state 0, ten settling steps and a 20 Hz target. Spatial, Object, Goal and Long allow 220, 280, 300 and 520 steps. Time spent waiting for the stream and pre-positioning consumes the budget. Pro sends one text request per episode with `temperature=0`, `max_tokens=112` and `cache_prompt=false`.
- **Investigate state mismatches.** Compare `source_state_sha` first, then `settled_state_sha` against `expected_state_sha`. On Apple Silicon, the original and migrated Object and Spatial warm-ups matched each other but differed from the Linux reference. Recheck on the reference platform and retain the frozen hash.
- **Compare measured timing.** Use the same task keys and seeds. Report model latency and actual control frequency separately from reset and full-process time. Record the number of valid pairs for each benchmark.

## Code map

| To inspect | Start here |
|---|---|
| Partial plan and contact gating | [Agent](embodive/core/agent.py) · [Streaming parser](embodive/planning/streaming.py) |
| Skill order and retry decisions | [Executor](embodive/core/executor.py) · [Recovery](embodive/core/recovery.py) |
| LIBERO control and visual feedback | [Controller](embodive/control/libero.py) · [Effect checks](embodive/effects/controller.py) |
| Presets, validation and result files | [Registry](embodive/benchmarks/registry.py) · [Evaluation](embodive/evaluation.py) |

Run the tests from the active source tree. Test coverage depends on the adapters present.

```bash
python -m pytest -q
```

## Citation

```bibtex
@misc{yang2026embodive,
  title  = {{EmboDive: Turning a Locally Deployed VLM
             into a Real-Time Robot-Use Agent}},
  author = {Yang, Lei and Yu, Haibao and Su, Jiangtao and
            Song, Ziying and Li, Zirui and Ren, Yangang and
            Chi, Haozhuang and Huang, Heye and Lv, Chen},
  year   = {2026},
  howpublished = {Technical report},
  url    = {https://yanglei18.github.io/EmboDive-Project/EmboDive.pdf}
}
```

## License and attribution

EmboDive original code is licensed under [Apache-2.0](LICENSE). LIBERO dataset material retains [CC BY 4.0](LICENSES/CC-BY-4.0.txt). The package expression `Apache-2.0 AND CC-BY-4.0` reflects these distinct components. External assets, models and locally generated third-party metadata remain subject to their respective terms. See [NOTICE](NOTICE) and [third-party credits](THIRD_PARTY_NOTICES.md).
