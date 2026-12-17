# EmboDive rt1 第三方归属与使用范围

EmboDive 原创代码采用 [Apache-2.0](LICENSE)。第三方材料分别适用原条款。下列归属说明不代表上游项目、作者或机构为本实现或实验结果背书。

## 随包的 LIBERO 元数据

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/README.md#license) 由 Bo Liu、Yifeng Zhu、Chongkai Gao、Yihao Feng、Qiang Liu、Yuke Zhu 和 Peter Stone 发表。感谢 Lifelong Robot Learning 提供环境、任务、初始状态和原生成功判定。[代码 MIT](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/LICENSE)，数据集 CC BY 4.0。
- [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/README.md#license) 由 Xueyang Zhou、Yangming Xu、Guiyao Tie、Yongchao Chen、Guowen Zhang、Duanfeng Chu、Pan Zhou 和 Lichao Sun 发表，建立在 LIBERO 上。感谢 Zxy-MLlab 提供评测协议、扰动与环境。[代码 MIT](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/LICENSE)，[zhouxueyang / LIBERO-Pro 数据集](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/blob/c86fc3b8293185a6f373677018ff3e37f8391602/README.md) CC BY 4.0。

上游数据中受许可约束的内容沿用 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode.en)，包括其免责声明。EmboDive 选择子集、重排为预设、转换为 JSON、记录任务名、状态索引与步数，并计算校验摘要。Base 有 80 条记录，Pro 有 160 条记录，预设之间有重叠。环境清单记录路径与摘要。原始 BDDL、初始状态、图像、网格、纹理、标定模板及仿真仓库均需另行准备。

## 协议参考和本地可选模块

[OpenDCAI / Robodive](https://github.com/OpenDCAI/Robodive/tree/86b6f09d9f0fffb895a50785054b2e6a49805a0c) 是流式执行、滑落检测及早期评测的研究参考。早期驱动调用过其异步通道、图像缓冲与控制队列，旧版适配器曾使用其后端。保留历史归属与 [Core 选择来源](https://github.com/OpenDCAI/Robodive/blob/86b6f09d9f0fffb895a50785054b2e6a49805a0c/src/eval_robotwin.py#L66-L83)。oss2 的构建、任务生成和仿真运行只需相应的官方环境和数据，无需该历史依赖。

四项基准的适配代码均保留在源码包内。以下两个适配器使用外部依赖。源码仅附任务选择参数、步数和摘要，未内置上游实现、分类表、Core 名单或资产。请从获准使用的本地副本生成所需清单，生成目录及对应构建产物仅供本地使用。Apache-2.0 不为这些第三方内容授予额外权利。

- [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) 由 Senyu Fei 等提供扰动、任务与[分类表](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/libero/libero/benchmark/task_classification.json)。[Sylvest 数据卡](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/dd2bd61b7d9a6fef1abc52d606e983b41886a149/README.md) 标注 MIT。GitHub 代码及分类表的许可仍待确认。Plus 通过官方套件和 OffScreenRenderEnv 加载任务、摄像机、扰动和原生判定。
- [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/LICENSE) 由 Tianxing Chen 等提供双臂仿真、任务语言、动作预算和原生评分。代码为 MIT，[TianxingChen 数据卡](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/blob/c15cc97be71e35244b6605d2d84c187f8565cc4d/README.md) 标注 MIT。单项模型与素材的再分发权限未逐项审查。V2 从官方 50 项步数表按历史索引恢复 16 项任务，直接访问官方环境、关节接口和成功判定。双臂运动学读取官方 URDF，沿用 rt1 指尖标定、工作范围和求解参数。

## 外部推理和软件依赖

[Qwen / Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 和 [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) 模型卡标注 Apache-2.0。用于比对的 [Unsloth 量化文件](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_M.gguf) 为 `Qwen3.8-27B-UD-Q4_K_M.gguf`，SHA-256 为 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`。该摘要只适用于此量化文件。

[llama.cpp b13375](https://github.com/ggml-org/llama.cpp/blob/b13375/LICENSE) 为 MIT，是外部推理服务的参考版本。使用者需按实际安装记录服务版本和模型摘要。权重、推理程序及其依赖均未打包。NumPy、SciPy、OpenCV、MuJoCo、robosuite、BDDL、SAPIEN、MPlib 等由使用者按所选环境安装，适用各自条款。

## 上游 MIT 声明

### LIBERO 与 LIBERO-PRO

两项目的固定版本使用相同的许可文本。

```text
MIT License

Copyright (c) 2023 Lifelong Robot Learning

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### RoboTwin

```text
MIT License

Copyright (c) 2025 Tianxing Chen (陈天行)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
