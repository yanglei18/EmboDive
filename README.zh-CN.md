<h1 align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/"><img src="docs/media/embodive-replay.gif" width="100%" alt="EmboDive: Turning a Locally Deployed VLM into a Real-Time Robot-Use Agent。仿真机械臂抓取碗、试提并放到盘上。"></a>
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
  <a href="https://yanglei18.github.io/EmboDive-Project/"><b>项目主页</b></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/hero-bowl.mp4"><b>▶ 播放视频</b></a> &nbsp;·&nbsp;
  <a href="https://yanglei18.github.io/EmboDive-Project/#results"><b>实验结果</b></a> &nbsp;·&nbsp;
  <a href="README.md">English</a><br>
  <a href="https://yanglei18.github.io/EmboDive-Project/EmboDive.pdf"><b>技术报告（PDF）</b></a>
</p>

**EmboDive** 让机器人在本地语言模型生成计划时就开始移动。在这段 [LIBERO-Pro 仿真回放](https://yanglei18.github.io/EmboDive-Project/#experience)中，模型一旦指明目标，机械臂就可以先移到碗的上方。控制器确认完整计划有效后才会抓取，再通过一次短距离试提判断是否抓稳。

## 视频演示

<p align="center">
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4"><img src="docs/media/stream.gif" width="32%" alt="播放流式执行视频，机械臂在计划生成时向碗移动"></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4"><img src="docs/media/lift.gif" width="32%" alt="播放抓取验证对比，左侧 v5 松爪，右侧 v6 试提碗"></a>
  <a href="https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4"><img src="docs/media/stack.gif" width="32%" alt="播放双臂叠放回放，右臂移动红块，左臂叠放绿块"></a>
</p>

- [**▶ 流式执行** · 8.5 秒](https://yanglei18.github.io/EmboDive-Project/assets/video/streaming.mp4)　机械臂在计划生成时就开始移动。[对比串行执行](https://yanglei18.github.io/EmboDive-Project/#pace)
- [**▶ 抓取验证** · 11.0 秒](https://yanglei18.github.io/EmboDive-Project/assets/video/bowl-comparison.mp4)　左侧的 v5 松开夹爪，右侧的 v6 试提碗，检查是否抓稳。[查看动作分解](https://yanglei18.github.io/EmboDive-Project/#verification)
- [**▶ 双臂叠放** · 11.7 秒](https://yanglei18.github.io/EmboDive-Project/assets/video/dual-arm.mp4)　右臂将红块移到中央，左臂将绿块叠在上方。[查看双臂轨迹](https://yanglei18.github.io/EmboDive-Project/#tasks)

前两段来自 LIBERO-Pro 仿真。第三段由 MuJoCo 回放 RoboTwin 双臂关节运动并重新模拟方块运动。[浏览更多任务](https://yanglei18.github.io/EmboDive-Project/#library)

[快速开始](#快速开始) · [四个基准](#四个基准) · [运行一个闭环回合](#运行一个闭环回合) · [复现与排错](#复现与排错) · [代码导读](#代码导读)

<details>
<summary><b>规划、运动和反馈如何协同</b></summary>

参考系统在本地运行 **Qwen3.8-27B**，未针对任务微调。规划模型接收文本，视觉模块在本地处理 RGB-D 图像。RoboTwin 还会把实测的候选物体信息整理成文本交给模型。控制器根据机械臂位姿和夹爪反馈判断何时继续或重试。

```mermaid
flowchart LR
    T["任务指令"] --> P["流式文本规划"]
    P -->|已识别目标| H["预移动至目标上方"]
    P -->|回复完整| G{"计划有效？"}
    H -.->|等待完整回复| G
    G -->|是| C["执行技能"]
    G -->|否| S["接触前停止"]
    V["RGB-D、位姿与夹爪反馈"] --> H
    V --> C
    C --> F["检查动作效果"]
    F -->|允许重试| C
    F -->|回合结束| E["环境原生判定"]
```

[查看控制流程](https://yanglei18.github.io/EmboDive-Project/#method) · [逐步查看流式输出](https://yanglei18.github.io/EmboDive-Project/#streaming) · [静态封面](docs/media/embodive.png)

</details>

> **rt1 · oss2 源码候选版** 　目前仅在仿真中验证。此版本直接接入官方 LIBERO-Plus 和 RoboTwin 环境。主页展示历史实验结果。评估本版相对冻结 rt1 的成功率和实时性变化，需在相同任务和 seed 下配对验证。

## 快速开始

使用 **Python 3.11** 和 Bash，进入解压后包含 `pyproject.toml` 的源码目录。以下步骤检查源码、安装命令行工具并查看一个 Pro 任务。除安装 Python 依赖外，无需仿真器、模型、GPU 或任务数据。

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

原始源码包应显示 **50 个运行文件、5 组预设**。最后一条命令应输出 `"mode": "dry-run"`、`"tasks": 1` 和任务键 `libero_goal_lan-08`，并核对已安装代码与本目录的运行摘要。此时尚未执行仿真。

## 四个基准

| 仿真环境 | `--benchmark` 参数 | 预设 | 任务清单 |
|---|---|---|---|
| LIBERO Base | `libero` | `standard40`、`scaled80` | 源码包已含 |
| LIBERO Pro | `libero_pro` | `standard32`、`scaled80`、`full160` | 源码包已含 |
| LIBERO Plus | `libero_plus` | `standard28`、`scaled56` | 本地生成 |
| RoboTwin 2.0 | `robotwin` | `core32_v2` | 本地生成 |

同一基准下的小预设和大预设有重叠。例如 `standard28` 是 `scaled56` 的子集。RoboTwin 使用 16 个任务，每个任务分别运行 seed 0 和 1。以上均为项目选取的评测子集，成绩不能直接视为官方榜单结果。

### 启用 Plus 和 RoboTwin V2

从**原始源码包**开始。将 `DATA_ROOT` 设为存放固定版 [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) 和 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) 的绝对路径。清单生成器只读取两个官方文件。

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

输出目录应位于原始源码树之外，且尚未创建。完整版本应显示 **66 个运行文件、8 组预设**。只需一项扩展时，将 `--data-root "$DATA_ROOT"` 换成 `--classification "$DATA_ROOT/PLUS/libero/libero/benchmark/task_classification.json"` 或 `--limits "$DATA_ROOT/RoboTwin/env_cfg/task_config/_eval_step_limit.yml"`。

`optional/restore.py --list` 列出源码支持的预设，`embodive-evaluate --list` 列出**已安装版本**启用的预设。切换到生成目录后，请新建虚拟环境并从该目录安装。含本地生成清单的源码和 wheel 仅供本地使用。

| 目标 | 在所选源码目录安装 | 额外准备 |
|---|---|---|
| Base / Pro | `python -m pip install -e '.[sim,test]'` | Linux x86-64、OSMesa、llvmpipe 和 LIBERO 标定模板 |
| Plus | `python -m pip install -e '.[sim,plus,test]'` | Linux、EGL、MagickWand、标定模板和资产，见生成目录的 `docs/libero_plus.md` |
| RoboTwin V2 | `python -m pip install -e '.[robotwin,test]'` | 独立环境、NVIDIA Vulkan、SAPIEN、MPlib 和资产，见生成目录的 `docs/robotwin.md` |

RoboTwin 和 LIBERO 固定的 SciPy 版本不同，需分开安装。生成清单不会下载仿真资产。

## 运行一个闭环回合

以下用快速开始中的同一个 Pro 任务。进入所选源码目录并激活对应虚拟环境。严格复现使用 Linux x86-64、OSMesa 和 llvmpipe。Ubuntu 系统依赖包括 Git、Python venv、`libosmesa6`、`libgl1`、`libgl1-mesa-dri` 和 `libglib2.0-0`。

### 1. 准备标定和任务数据

使用可信、未改动的上游源码和支持硬链接的文件系统。首次准备需要访问上游仓库。若已有固定版 LIBERO，可跳过克隆。标定工具拒绝覆盖已有文件。

```bash
python -m pip install -e '.[sim,test]'
python -m pip check
mkdir -p data
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git data/base-libero
git -C data/base-libero checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python scripts/prepare_calibration.py --base data/base-libero --output data/calibration.npz
python scripts/prepare_libero.py --data-root data --base data/base-libero --task libero_goal_lan-08
```

标定从十个 LIBERO Object 场景中为每类物体提取一张 14×14 RGB 模板。布局标注用于标定时选择候选模板。在线 Pro 控制使用生成的视觉模板。Base 复用该仓库和标定文件，无需下载 Pro 数据。

<details>
<summary>使用离线缓存准备 Pro 任务</summary>

将 `PRO_CACHE` 指向包含 `bddl_files/`、`init_files/` 以及按 Git blob ID 保存的 `blobs/` 的目录。普通 Hugging Face 缓存缺少部分环境文件。

```bash
python scripts/prepare_libero.py --data-root data --task libero_goal_lan-08 \
  --offline --source "$PRO_CACHE" --base data/base-libero
```

</details>

### 2. 核对输入并检查首帧

```bash
pro=(--benchmark libero_pro --preset standard32 --task libero_goal_lan-08 \
     --data-root data --expect-runtime-sha256 "$(cat scripts/runtime.sha256)")
embodive-evaluate "${pro[@]}" --check
embodive-evaluate "${pro[@]}" --smoke
```

| 模式 | 执行内容 | 请求模型 |
|---|---|---|
| `--dry-run` | 列出所选任务和运行摘要 | 否 |
| `--check` | 检查所需资源和任务输入 | 否 |
| `--smoke` | 复位仿真并检查感知。LIBERO 还会测试合成规划流。 | 否 |
| 省略模式参数 | 执行闭环并调用环境原生判定 | 是 |

**运行单回合时请保留 `--task`。** 省略任务键时，闭环会运行整组，smoke 只取预设中的第一条。smoke 结果用于诊断，不计成功率。

### 3. 启动模型并执行任务

自行准备 `Qwen3.8-27B-UD-Q4_K_M.gguf`（[文件摘要与来源](THIRD_PARTY_NOTICES.md)）和支持 SSE、grammar、`cache_prompt` 及 `[DONE]` 的 llama.cpp 兼容服务。在另一个终端把 `MODEL_FILE` 设为量化文件路径，把 `MODEL_PORT` 设为空闲端口。

```bash
llama-server -m "$MODEL_FILE" --alias Qwen3.8-27B-UD-Q4_K_M --port "$MODEL_PORT"
```

在已激活虚拟环境的项目终端设置相同的 `MODEL_PORT`。同一批次和环境复用私有 Numba 缓存，首次冷启动耗时单列。

```bash
export EMBODIVE_BASE_URL="http://localhost:${MODEL_PORT}"
export NUMBA_CACHE_DIR="$(mktemp -d)"
embodive-evaluate --benchmark libero_pro --preset standard32 \
  --task libero_goal_lan-08 --data-root data \
  --expect-runtime-sha256 "$(cat scripts/runtime.sha256)"
```

服务地址从环境变量读取。数据目录和模型选项见[配置模板](configs/evaluation.yaml)。请勿将私有地址或凭据写入配置文件。

### 4. 查看结果

`embodive-evaluate` 默认写入 `outputs/<benchmark>/<preset>/<run_id>/`。

- `run.json` 记录计划运行的任务键。每条 `<task_key>.json` 用 `success` 记录原生判定结果。
- `summary.json` 汇总 `completed`、`successes` 和 `full_preset`。单任务通常显示 `full_preset=false`。
- `incomplete.json` 标明中断的批次。缺失回合应单独报告。

Pro 专用入口 `embodive-run --task libero_goal_lan-08` 默认写入 `outputs/<mode>/<task>/<run_id>/result.json`，严格闭环的成功字段为 `official`。追加 `--demo` 仍会请求模型，结果单列为 `demo_success`。进程正常退出不代表任务成功。

## 复现与排错

- **版本识别**　记录 `runtime_sha256`、`source_release`、`roster_sha256`、模型文件摘要、seed、硬件、渲染器、并发及缓存状态。完整 oss2 运行摘要为 `030ac16569b4469db78f71df32559447da56841454e44ed1d7ac0928cc126f14`。各安装组合有独立摘要。
- **时间预算**　Pro v6 固定 seed 2026、初态索引 0，预热 10 步，目标频率 20 Hz。Spatial、Object、Goal 和 Long 的步数上限分别为 220、280、300 和 520。等待模型和预移动都会占用动作预算。Pro 每回合发送一次文本请求，采用 `temperature=0`、`max_tokens=112` 和 `cache_prompt=false`。
- **预热状态不一致**　先核对 `source_state_sha`，再比较 `settled_state_sha` 与 `expected_state_sha`。在 Apple Silicon 上，原版和迁移版的 Object、Spatial 预热状态彼此一致，但都与 Linux 参考值不同。请在参考平台复查，并保留冻结摘要。
- **实时性对比**　使用相同任务键和 seed，分别统计模型延迟、实测控制频率、复位时间和进程总耗时。每个基准单列有效配对数。

## 代码导读

| 关注点 | 代码入口 |
|---|---|
| 预移动条件与接触前校验 | [Agent](embodive/core/agent.py) · [流式解析](embodive/planning/streaming.py) |
| 技能顺序与重试 | [执行器](embodive/core/executor.py) · [重试策略](embodive/core/recovery.py) |
| LIBERO 控制与视觉反馈 | [控制器](embodive/control/libero.py) · [动作效果检查](embodive/effects/controller.py) |
| 预设、校验与结果文件 | [任务注册](embodive/benchmarks/registry.py) · [评测入口](embodive/evaluation.py) |

在当前源码根目录运行测试。覆盖范围随启用的适配器变化。

```bash
python -m pytest -q
```

## 引用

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

## 许可与归属

EmboDive 原创代码采用 [Apache-2.0](LICENSE)。LIBERO 数据内容沿用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。包元数据中的 `Apache-2.0 AND CC-BY-4.0` 分别对应这些内容。外部资产、模型与本地生成的第三方元数据适用各自条款，详见 [NOTICE](NOTICE) 和[第三方贡献声明](THIRD_PARTY_NOTICES.md)。
