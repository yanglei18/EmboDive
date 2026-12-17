# 用官方文件生成清单

从源码 ZIP 解压根目录执行。Python 3.11 标准库即可生成任务清单。生成器不访问网络、不执行所提供的文件，只写入新的输出目录。

| 选项 | 相对于数据目录的文件 | 固定来源 |
|---|---|---|
| `--classification` | `PLUS/libero/libero/benchmark/task_classification.json` | [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) |
| `--limits` | `RoboTwin/env_cfg/task_config/_eval_step_limit.yml` | [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) |

```bash
python3.11 optional/restore.py --list
python3.11 optional/restore.py --data-root "$DATA_ROOT" --output ../EmboDive-full
cd ../EmboDive-full
python3.11 scripts/verify_source.py
```

`--data-root` 同时使用两个文件。也可单独指定 `--classification` 或 `--limits` 与 `--output`，只增加一个 benchmark。RoboTwin 的任务名与步数取自官方 50 项限步表，固定索引沿用历史评测的 16 项顺序，各保留 seed 0 和 1。Plus 使用固定套件与索引读取分类。输入、生成的任务字节、运行摘要均须匹配。校验失败时请核对上游版本，不替换期望摘要。

含生成清单的版本号带 `.local.`，仅在本地环境安装。完整闭环另需遵循生成目录中的 `docs/libero_plus.md`、`docs/robotwin.md` 准备官方环境、资产、模型服务与标定文件。
