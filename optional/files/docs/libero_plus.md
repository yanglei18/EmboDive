# LIBERO-Plus · v6

这两个预设使用同一套原生双相机适配器。环境种子为 0，初态索引为 0，模型种子为 2026。每个预设覆盖 7 类扰动和 4 个套件。

| 预设 | 每个组合 | 任务数 | 冻结选择指纹 |
|---|---:|---:|---|
| `standard28` | 1 | 28 | `01bebea7454d953e` |
| `scaled56` | 2 | 56 | `e7742c155d7086e8` |

两组有 28 个共同任务，按预设独立报告。任一共同任务的 BDDL、初态、语言、步数上限一致。统一入口按冻结清单的原始顺序调用官方 benchmark API，准备脚本会同时校验两份完整顺序及共同任务的元数据。

## 本地准备

使用 Linux、EGL、Git 和项目的 Python 仿真依赖。在项目根目录执行 `python -m pip install -e '.[sim,plus,test]'`。系统需提供 ImageMagick 的 MagickWand 动态库。官方 benchmark 读取初态时使用包内受限的 NumPy 读取器，无需单独安装 PyTorch。请自行取得有权使用的上游代码、资产，按上游要求安装额外依赖。仅使用受信任的本地 checkout，适配器会导入其中的 Python 代码。将这些资源放在包外的同一数据根目录下。

| 相对数据根目录 | 内容与引用 |
|---|---|
| `PLUS/` | [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182)，Git commit `4976dc30028e805ff8094b55501d532c48fec182`。按上游说明补齐 `libero/libero/` 下的 `benchmark/task_classification.json`、`bddl_files/`、`init_files/` 和 `assets/` |
| `plus-assets/assets.zip` | 留存 [上游资产包](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) 原文件供校验。[按上游说明](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md) 解压到 `PLUS/libero/libero/assets/`，避免嵌套同名目录 |
| `calibration.npz` | 依照 [README](../README.md) 的标定流程，从 Base 资源重建相同的 v6 视觉模板。所有模式严格检查数组内容 |

若尚无 checkout，在准备资产前执行以下命令。已有一致版本时可跳过。

```sh
git clone https://github.com/sylvestf/LIBERO-plus.git data/PLUS
git -C data/PLUS checkout --detach 4976dc30028e805ff8094b55501d532c48fec182
```

官方 checkout 保留 Git 元数据，勿改动或添加 Python 文件。使用上游默认 EGL 设备，非默认设备须与可见 CUDA 单设备一致。每条任务独占一个新进程，避免共享第三方模块、渲染上下文及进程级环境设置。

## 执行

以下命令假定数据根目录为 `data`。准备脚本只读检查全部任务，不下载资源、不连接模型、不启动任务动作。

```sh
python scripts/prepare_plus.py --data-root data
python scripts/evaluate.py --benchmark libero_plus --preset standard28 --task libero_spatial-640 --data-root data --check
python scripts/evaluate.py --benchmark libero_plus --preset scaled56 --task libero_spatial-640 --data-root data --smoke
```

`--check` 验证单条任务及数值初态。`--smoke` 额外复位环境、读取首帧、投影并识别，以合成流事件检查接口，不执行任务动作或评分。需要单条闭环时，先按 README 设置自己的 `EMBODIVE_BASE_URL`，再执行以下命令。

```sh
python scripts/evaluate.py --benchmark libero_plus --preset standard28 --task libero_spatial-640 --data-root data
```

官方 `OffScreenRenderEnv` 复位后加载初态，夹爪打开稳定 10 步，不计入动作预算。Spatial、Object、Goal、Long 的预算分别为 220、280、300、520 步。关闭自动观测后直接调用底层环境 `step`，仅在取帧时对 agentview RGB 施加官方噪声，保留复位预热的噪声调用。agentview 默认 640×480，Sensor Noise 使用 256×256，wrist 为 512×512。两路均垂直翻转，深度转为米。腕部外参来自关节编码器正运动学，桌面高度由复位深度估算。

闭环按 20 Hz 控制，每 4 步安排一次视觉采样，并支持技能按需取帧。模型仅接收文本。相机线程把 agentview 和 wrist 的 RGB-D 投影到工作平面，控制器使用位姿、夹爪反馈及搬运前后视觉变化。接触统计仅用于诊断。结果字段 `success` 取自原生 `check_success()`。

## 验证边界

适配器检查 Git 版本、Python 源码改动、分类表与两份任务清单的 SHA-256、任务元数据、上游 24 位十六进制文件摘要与完整初态数值 SHA-256。冻结资产摘要与 [assets.zip 的 LFS SHA-256](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/main/assets.zip) 一致，校验值为 `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf`。解压后只检查资产目录存在 XML，未逐文件重算摘要。原生运行仍需用独立准备的上游环境验证。离线单测不代表复现实验分数。

公开包不附带第三方源码、任务资产、模型或标定数组。引用 LIBERO 和 LIBERO-Plus 时请核对各自许可与引用要求，见 [第三方说明](../THIRD_PARTY_NOTICES.md)。
