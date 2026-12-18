<h1 align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/"><img src="docs/media/embodive-replay.gif" width="100%" alt="EmboDive: Turning a Locally Deployed VLM into a Real-Time Robot-Use Agent. A simulated arm reaches for a bowl, tests its grip and places it on a plate."></a>
</h1>

<p align="center">
  <strong>Lei&nbsp;Yang<sup>1</sup> &nbsp; Haibao&nbsp;Yu<sup>2</sup> &nbsp; Jiangtao&nbsp;Su<sup>1</sup> &nbsp; Ziying&nbsp;Song<sup>1</sup> &nbsp; Zirui&nbsp;Li<sup>1</sup><br>
  Yangang&nbsp;Ren<sup>1</sup> &nbsp; Haozhuang&nbsp;Chi<sup>1</sup> &nbsp; Heye&nbsp;Huang<sup>3</sup> &nbsp; Chen&nbsp;Lv<sup>1</sup></strong>
</p>

<p align="center">
  <sup>1</sup>&nbsp;Nanyang Technological University &nbsp; &nbsp; <sup>2</sup>&nbsp;The&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong<br>
  <sup>3</sup>&nbsp;Korea Advanced Institute of Science and Technology
</p>

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/" title="Open the project page"><img src="docs/media/link-project.svg" alt="Project page" height="34"></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/EmboDive.pdf" title="Read the technical report"><img src="docs/media/link-report.svg" alt="Technical report (PDF)" height="34"></a>
  <a href="#citation" title="Copy the BibTeX citation"><img src="docs/media/link-cite.svg" alt="Cite EmboDive" height="34"></a>
</p>

<p align="center">
  <a href="#video-demos"><b>Demos</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#quickstart"><b>Quickstart</b></a>
</p>

**EmboDive** lets a robot begin reaching while a local model is still writing the plan. The gripper stays open until the controller validates the full plan. A short test lift checks whether the grasp will hold.

## Video demos

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4"><img src="docs/media/stream.gif" width="32%" alt="Play streaming execution. The arm reaches for the bowl as the plan arrives."></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4"><img src="docs/media/lift.gif" width="32%" alt="Play the grasp comparison. On the left v5 releases the bowl, while on the right v6 tests its grip."></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4"><img src="docs/media/stack.gif" width="32%" alt="Play the dual-arm replay. The right arm moves the red block and the left stacks the green block."></a>
</p>

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4" title="Play streaming execution (8.5 s)"><b>▶&nbsp;Streaming</b></a> &nbsp; &nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4" title="Play grasp verification (11.0 s)"><b>▶&nbsp;Grip&nbsp;test</b></a> &nbsp; &nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4" title="Play dual-arm stacking (11.7 s)"><b>▶&nbsp;Dual&nbsp;arm</b></a>
</p>

The first two clips show LIBERO-Pro simulations. The third replays RoboTwin joint motion in MuJoCo, which simulates the blocks.

<details>
<summary>Replay guide and interactive demos</summary>

- [Streaming versus serial execution](https://yanglei18.github.io/EmboDive-Project/#pace) — With the same plan, streaming starts the motion 515 ms earlier in this pair.
- [Grasp verification](https://yanglei18.github.io/EmboDive-Project/#verification) — On the left, v5 releases the bowl. On the right, v6 tests its grip with a short lift.
- [Dual-arm stacking](https://yanglei18.github.io/EmboDive-Project/#tasks) — The right arm centers the red block and the left stacks the green block on top.

[Watch the full bowl replay](https://yanglei18.github.io/EmboDive-Project/assets/video/hero-bowl.mp4) · [Browse eight more tasks](https://yanglei18.github.io/EmboDive-Project/#library)

</details>

## How it works

**Qwen3.8-27B** runs locally without robot-task fine-tuning. The planner receives text. Local skills process RGB-D frames and, on RoboTwin, summarize detected objects for the planner.

[![LIBERO-Pro Spatial 08. The open gripper starts centering at 72 ms. The first token arrives at 342 ms. At 580 ms the plan is complete.](docs/media/streaming.svg)](https://yanglei18.github.io/EmboDive-Project/#streaming)

In [this recorded episode](https://yanglei18.github.io/EmboDive-Project/#experience), the controller took **11 steps** during a single request. The gripper was **92.4 mm** from its starting position by the last preview step.

1. **Start with an open gripper.** The arm begins centering before the first token. Once the stream identifies the bowl, the arm moves toward it.
2. **Wait for a valid plan before contact.** The gripper can approach the bowl early. It can close only after the controller validates the entire plan.
3. **Check the physical outcome.** Arm pose and gripper feedback guide the test lift. The controller can retry within the step budget. The simulator scores the outcome.

[Step through the token stream ↗](https://yanglei18.github.io/EmboDive-Project/#streaming) · [Inspect the control loop ↗](https://yanglei18.github.io/EmboDive-Project/#method)

## Benchmarks

The [project page](https://yanglei18.github.io/EmboDive-Project/#results) shows the **highest observed success rate** among completed simulation batches for each benchmark. These are historical results. Read each row with its own task set and timing protocol.

| Benchmark | Success | Full reply¹ | Control | GPU |
|:--|--:|--:|--:|:--|
| LIBERO-Base | **77.5%** · 31/40 | 484 ms | 19.93 Hz | H800 |
| LIBERO-Pro | **70.0%** · 56/80 | 505 ms | 19.93 Hz | H800 |
| LIBERO-Plus | **64.3%** · 36/56 | 777 ms | 18.57 Hz | A800 |
| RoboTwin 2.0 | **78.1%** · 25/32 | 630 ms | 24.87 Hz | H800 |

¹ Median latency per complete reply. Pro samples the development pool. RoboTwin retests **16 tasks** on the same two seeds used during development. [Download the measurements and protocols (CSV)](https://yanglei18.github.io/EmboDive-Project/EmboDive-results.csv)

> **Source candidate · rt1 / oss2.** This build connects directly to the official LIBERO-Plus and RoboTwin environments. To compare it with frozen rt1, pair runs by task and seed.

## Quickstart

Use **Python 3.11** and Bash in the directory that contains `pyproject.toml`. This check installs the CLI and inspects one LIBERO-Pro task. It needs no GPU, model, simulator or benchmark download.

```bash
python3.11 scripts/verify_source.py
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
embodive-evaluate --list

embodive-evaluate --benchmark libero_pro --preset standard32 \
  --task libero_goal_lan-08 --dry-run \
  --expect-runtime-sha256 "$(cat scripts/runtime.sha256)"
```

**Expected output.** The source check reports **50 runtime files and 5 presets**. The dry run verifies the runtime fingerprint and returns `"mode": "dry-run"`, `"tasks": 1` and `libero_goal_lan-08`. It does not run an episode.

[Run one live episode](#one-live-episode) · [Find the implementation](#code-map) · [Check reproducibility](#reproducibility)

## Benchmark setup

The source includes Base and Pro task lists. Generate the Plus and RoboTwin lists locally from the pinned upstream files. Each environment needs separate simulation assets.

| Environment | `--benchmark` | Presets | Task roster |
|---|---|---|---|
| LIBERO-Base | `libero` | `standard40`, `scaled80` | Included |
| LIBERO-Pro | `libero_pro` | `standard32`, `scaled80`, `full160` | Included |
| LIBERO-Plus | `libero_plus` | `standard28`, `scaled56` | Generate locally |
| RoboTwin 2.0 | `robotwin` | `core32_v2` | Generate locally |

The smaller presets overlap the larger ones. For example, `standard28` is a subset of `scaled56`. RoboTwin uses 16 tasks with seeds 0 and 1. These presets describe the evaluation protocol used by this project. Report each benchmark separately.

<details>
<summary><b>Set up LIBERO-Plus or RoboTwin V2</b></summary>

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

Choose a new directory outside the source tree. Expect **66 runtime files and 8 presets**. To enable just one extension, replace `--data-root "$DATA_ROOT"` with `--classification "$DATA_ROOT/PLUS/libero/libero/benchmark/task_classification.json"` or `--limits "$DATA_ROOT/RoboTwin/env_cfg/task_config/_eval_step_limit.yml"`.

`optional/restore.py --list` shows supported presets. `embodive-evaluate --list` shows presets in the **installed** build. Install from the generated directory in a fresh virtual environment before testing those adapters. Keep the generated directory and its wheels local.

| Target | Install in the selected source tree | Additional setup |
|---|---|---|
| Base / Pro | `python -m pip install -e '.[sim,test]'` | Linux x86-64, OSMesa, llvmpipe and LIBERO calibration |
| Plus | `python -m pip install -e '.[sim,plus,test]'` | Linux, EGL, MagickWand, calibration and assets. Follow `docs/libero_plus.md` in the generated tree. |
| RoboTwin V2 | `python -m pip install -e '.[robotwin,test]'` | Separate environment with NVIDIA Vulkan, SAPIEN, MPlib and assets. Follow `docs/robotwin.md` in the generated tree. |

RoboTwin and LIBERO pin different SciPy versions. Give each one its own virtual environment and install simulation assets separately.

</details>

## One live episode

Use the same Pro task as the quickstart. A live episode runs the local planner and the simulator together. For strict reproduction, use Linux x86-64 with OSMesa and llvmpipe.

> **Keep `--task` in the live command.** Omitting it runs the entire preset. For a smoke check, omitting it selects the first task.

| Mode | What it does | Calls the planner |
|---|---|---|
| `--dry-run` | Resolves the selected keys and runtime fingerprint | No |
| `--check` | Checks required resources and task inputs | No |
| `--smoke` | Resets the simulator and exercises perception. LIBERO also tests a synthetic planning stream. | No |
| No mode flag | Runs closed-loop control and native scoring | Yes |

<details>
<summary><b>1 &nbsp; Prepare the simulator, calibration and task data</b></summary>

On Ubuntu, install Git, Python venv, `libosmesa6`, `libgl1`, `libgl1-mesa-dri` and `libglib2.0-0`. Activate the virtual environment for your source tree.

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

</details>

<details>
<summary><b>2 &nbsp; Validate the inputs and inspect the first observation</b></summary>

```bash
pro=(--benchmark libero_pro --preset standard32 --task libero_goal_lan-08 \
     --data-root data --expect-runtime-sha256 "$(cat scripts/runtime.sha256)")
embodive-evaluate "${pro[@]}" --check
embodive-evaluate "${pro[@]}" --smoke
```

The smoke check returns diagnostics without a success score.

</details>

<details>
<summary><b>3 &nbsp; Start the local planner and run the task</b></summary>

Supply your own `Qwen3.8-27B-UD-Q4_K_M.gguf` ([file hash and source](THIRD_PARTY_NOTICES.md)) and a local llama.cpp-compatible service supporting SSE, grammar constraints, `cache_prompt` and `[DONE]`.

**Planner terminal.** Set `MODEL_FILE` to the GGUF path and `MODEL_PORT` to an available port.

```bash
llama-server -m "$MODEL_FILE" --alias Qwen3.8-27B-UD-Q4_K_M --port "$MODEL_PORT"
```

**Project terminal.** Activate the virtual environment and set `MODEL_PORT` to the same value. Reuse the private Numba cache for this batch in this environment. Record cold-start time separately.

```bash
export EMBODIVE_BASE_URL="http://localhost:${MODEL_PORT}"
export NUMBA_CACHE_DIR="$(mktemp -d)"
embodive-evaluate --benchmark libero_pro --preset standard32 \
  --task libero_goal_lan-08 --data-root data \
  --expect-runtime-sha256 "$(cat scripts/runtime.sha256)"
```

The client reads the endpoint from the environment. See [evaluation settings](configs/evaluation.yaml) for paths and model options. Keep credentials and private endpoints out of configuration files.

</details>

<details>
<summary><b>4 &nbsp; Find the native success flag and any missing trials</b></summary>

`embodive-evaluate` writes to `outputs/<benchmark>/<preset>/<run_id>/` by default.

- `run.json` records the planned keys. Each `<task_key>.json` records the native outcome in `success`.
- `summary.json` reports `completed`, `successes` and `full_preset`. A one-task run normally has `full_preset=false`.
- `incomplete.json` identifies an interrupted batch. Report missing trials separately.

The Pro-only command `embodive-run --task libero_goal_lan-08` uses a different output path, `outputs/<mode>/<task>/<run_id>/result.json`. Its live result uses `official`. Adding `--demo` still queries the model and records `demo_success`. A zero process exit code alone says nothing about task success.

</details>

## Reproducibility

Compare matching task keys, seeds and initial states. Keep the timing and success figures for each benchmark separate.

<details>
<summary><b>Build identity and control budget</b></summary>

- **Identify the build.** Record `runtime_sha256`, `source_release`, `roster_sha256`, model file hash, seed, hardware, renderer, concurrency and cache state. The complete oss2 runtime is `030ac16569b4469db78f71df32559447da56841454e44ed1d7ac0928cc126f14`. Each subset has a different runtime hash.
- **Preserve the control budget.** Pro v6 uses seed 2026, initial state 0, ten settling steps and a 20 Hz target. Spatial, Object, Goal and Long allow 220, 280, 300 and 520 steps. Time spent waiting for the stream and pre-positioning consumes the budget. Pro sends one text request per episode with `temperature=0`, `max_tokens=112` and `cache_prompt=false`.

</details>

<details>
<summary><b>State hash mismatches and timing comparisons</b></summary>

- **Investigate state mismatches.** Compare `source_state_sha` first, then `settled_state_sha` against `expected_state_sha`. On Apple Silicon, the original and migrated Object and Spatial warm-ups matched each other but differed from the Linux reference. Recheck on the reference platform and retain the frozen hash.
- **Compare measured timing.** Use the same task keys and seeds. Report model latency and actual control frequency separately from reset and full-process time. Record the number of valid pairs for each benchmark.

</details>

## Code map

| Follow a decision | Source |
|---|---|
| Parse a partial plan and gate contact | [Agent](embodive/core/agent.py) · [Streaming parser](embodive/planning/streaming.py) |
| Sequence skills and decide when to retry | [Executor](embodive/core/executor.py) · [Recovery](embodive/core/recovery.py) |
| Check the effect of an action in LIBERO | [Controller](embodive/control/libero.py) · [Effect checks](embodive/effects/controller.py) |
| Select tasks, validate inputs and write results | [Registry](embodive/benchmarks/registry.py) · [Evaluation](embodive/evaluation.py) |

Run the tests from the active source tree. Test coverage depends on the adapters present.

```bash
python -m pytest -q
```

## Citation

[Technical report (PDF)](https://yanglei18.github.io/EmboDive-Project/EmboDive.pdf) · [Download BibTeX](https://yanglei18.github.io/EmboDive-Project/EmboDive.bib)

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

[Project page](https://yanglei18.github.io/EmboDive-Project/) · [Static cover](docs/media/embodive.png) · [Chinese README](README.zh-CN.md) · [Back to demos](#video-demos)
