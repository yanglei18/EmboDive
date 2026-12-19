# RoboTwin 2.0 · Core32 v2

从 RoboTwin 官方 `_eval_step_limit.yml` 选择固定的 16 项，按历史顺序各使用 `demo_clean`、seed 0 和 1，共 32 回合。RoboTwin 环境和资产的许可说明见[第三方声明](../THIRD_PARTY_NOTICES.md)。

| preset | 原始快照前缀 | 项目内历史成功数 | 策略 |
|---|---|---:|---|
| `core32_v2` | `04251034` | 25/32 | [v2 场景分割](../embodive/adapters/robotwin/v2_scene.py) 和 [v2 策略](../embodive/adapters/robotwin/v2_policy.py) |

v2 使用 RGB-D 表面分割、物体与指令匹配、堆叠和搬运反馈。[servo.py](../embodive/adapters/robotwin/servo.py) 提供关节伺服与流式通信。25/32 来自原实验在同一批任务上开发后的复测，保留 `reference_classification=development_retest` 标记。新实验应记录实际执行的 `runtime_sha256` 和独立结果。

## 运行环境与数据

使用独立的 Linux 环境和已分配的 NVIDIA GPU，准备 CUDA、NVIDIA Vulkan ICD 和 `nvidia-smi`。按 [固定版 RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) 的安装说明准备原生依赖，并保留 `sapien==3.0.0b1`、`mplib==0.2.1`。SciPy 与 LIBERO 的固定版本不同，请分开安装。完整原生依赖链和 GPU 闭环还需在目标机器上验证。

```bash
python -m pip install -e '.[robotwin]'
python -m pip check
```

以下命令从本包根目录执行。已有可信的相同版本时跳过对应两行。数据目录只供本机使用。

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git data/RoboTwin
git -C data/RoboTwin checkout --detach ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
```

从 [TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/c15cc97be71e35244b6605d2d84c187f8565cc4d) 取得 `embodiments.zip` 和 `objects.zip`，保留在 `data/robotwin-assets/`。对照 [pins.json](../embodive/adapters/robotwin/pins.json) 核实 SHA-256，再解压至 `data/RoboTwin/assets/` 下的 `embodiments/` 和 `objects/`。请遵循上游许可与引用要求，注明 RoboTwin 环境、任务和资产。

[official.py](../embodive/adapters/robotwin/official.py) 直接调用 RoboTwin 的 `setup_demo`、机器人控制接口和 `check_success`。双臂安装位置来自官方 ALOHA-AgileX URDF，头部相机标定来自固定配置。策略读取头部 RGB-D、关节位置和手指编码器。当前实现尚待与历史版配对验证成功率和实时性。

## 单任务

RoboTwin 唯一内置预设是 `core32_v2`。按 [README](../README.md) 在本地生成任务清单后，进入包含 `tasks.json` 和 `presets.json` 的构建目录根目录，使用 `scripts/verify_source.py` 核对代码。每次原生调用使用新进程，以隔离工作目录、SAPIEN 和机器人初始化。

```bash
TASK_KEY=$(python -c 'import json; print(json.load(open("embodive/adapters/robotwin/presets.json"))["core32_v2"][0])')
args=(--benchmark robotwin --preset core32_v2 --task "$TASK_KEY" --data-root data)
python scripts/evaluate.py "${args[@]}" --dry-run
python scripts/evaluate.py "${args[@]}" --check
# 先将 EMBODIVE_ROBOTWIN_GPU 设为已分配的 nvidia-smi 物理卡号
python scripts/evaluate.py "${args[@]}" --smoke
```

`--check` 检查源码、任务、语言、机器人配置、URDF、步数、原生库和两份压缩包摘要。每次调用读取约 4 GB，不逐一验证解压文件。请使用干净的受信任目录。`--smoke` 复位双臂，采集头部 RGB-D 并调用所选版本感知，不请求模型或执行任务动作，也不评分。

按 [README](../README.md) 配置 `EMBODIVE_BASE_URL`，保留 GPU 设置。只有准备执行闭环时才运行下列命令。

```bash
python scripts/evaluate.py "${args[@]}"
```

模型接收文本和候选物体摘要，参考参数为 Qwen3.8-27B-UD-Q4_K_M、temperature 0、采样 seed 2026。控制器可在生成期间预移动，抓取前等待规划完成。仅夹爪复位使用原生 MPlib。任务动作直接下发关节目标，每个指令包含 10 个 PhysX 子步，标称 25 Hz，沿用原生步数限制。关闭专家手臂规划和仿真 oracle。仅终局调用一次原生 `check_success()`，短暂按压可能在评分时已解除。推理延迟和 GPU 时序可能改变等待期间消耗的动作数。
