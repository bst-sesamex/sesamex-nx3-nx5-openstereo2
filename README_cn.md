[English](./README.md) | 简体中文

# OpenStereo-2 (LightStereo) 模型说明

适用平台为 **NX-3000-D08-M** 和 **NX-5000-D16-M**。

本目录给出 OpenStereo-2 (LightStereo) 示例的部署说明，包括模型转换、
模型包使用、运行时推理与评测说明。

## 算法概述

- **任务**：双目立体匹配 / 深度估计
- **论文**：LightStereo: Simplifying and Strengthening Stereo Matching
- **官方实现**：OpenStereo —— https://github.com/XiandaGuo/OpenStereo

本仓库的代码许可见 [LICENSE](./LICENSE)。[上游实现](https://github.com/XiandaGuo/OpenStereo/blob/main/LICENSE)采用 MIT 许可。该说明针对源代码，权重、ONNX 和编译模型的使用与再分发取决于对应资产的授权。



## NPU 推理基准

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

| 模型 | 包数 | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightstereo` | 1 | 181.994 / 5.49 ([1](benchmarks/a1000/lightstereo-a1000/performance.md)) | 72.650 / 13.76 ([1](benchmarks/c1200/lightstereo-c1200/performance.md)) |

数字链接为逐包报告。详见 [测试环境和复测命令](./evaluator/README_cn.md)。

以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原示例为预热 3 次后取 10 次调用的中位数。

## 支持的模型

| 模型 | 输入尺寸 | 任务 |
| --- | --- | --- |
| `lightstereo` | 960x544 | 立体匹配 |

## 历史示例性能（双输出模型）

实测环境：NX-5000-D16-M（`model/c1200/lightstereo-c1200`）与 NX-3000-D08-M（`model/a1000/lightstereo-a1000`）开发板，`libbsnnrt.so.0.13.0`（`fw master-v8.0.0`，`engine=auto`，于 `Clip_1444` / `Clip_1416` 截断的双输出模型，输入为 `960x544` 双目图像对 `test_data/0326_left.png` 与 `test_data/0326_right.png`）：

| 基准项 / 运行时 | NX-5000-D16-M (`lightstereo-c1200`) | NX-3000-D08-M (`lightstereo-a1000`) |
|---|---|---|
| `bsnn_sample_internal`（默认流水线，`-l 20`） | 13.78 FPS（约 72.6 ms/帧） | 7.89 FPS（约 126.7 ms/帧） |
| `bsnn_sample_internal`（单流，`-p 1 -l 20`） | 13.68 FPS（约 73.1 ms/帧） | 5.35 FPS（约 186.9 ms/帧） |
| C++ 运行时（`run_demo.sh`，单次运行） | 72.976 ms（13.703 FPS） | 186.243 ms（5.369 FPS） |
| C++ 运行时（`lightstereo`，3 预热 + 10 次中位数） | **72.625 ms（13.77 FPS）** | **186.369 ms（5.37 FPS）** |
| C++ 前 / 后处理耗时（稳态） | 3 ms / 31 ms（首帧：4 ms / 32 ms） | 16 ms / 108 ms（首帧：18 ms / 112 ms） |
| C++ 端到端（前处理 + NPU + 后处理） | 约 106.6 ms（9.38 FPS） | 约 310.4 ms（3.22 FPS） |
| Python 运行时（`pybsnn_demo.py`，1 预热 + 1 次） | 117.599 ms（8.50 FPS），后处理 187.502 ms | 465.512 ms（2.15 FPS），后处理 870.640 ms |
| Python 运行时（`OpenStereo2Demo`，3 预热 + 10 次中位数） | **114.151 ms（8.76 FPS）**，后处理 172.168 ms | **434.311 ms（2.30 FPS）**，后处理 794.012 ms |
| CMA 内存占用（`total_allocated`） | 0.15 GB | 0.11 GB |

说明：
- `conversion/tools/slice_onnx.py` 将图截断在全分辨率 Softmax 之前。两路 logits 的 Softmax、乘法和求和由 CPU 执行，计入示例后处理。
- Python `BSNNLite.inference()` 会在 CPU 上自动反量化两个 9 通道输出张量（共 24 MB），因此相比 C++ 纯 `run+wait` 存在一定绑定与反量化开销。
- 在 NX-3000-D08-M 上，`bsnn_sample_internal` 默认多帧流水线可将吞吐量从单流（`-p 1`）的 5.35 FPS 提升至 7.89 FPS。

## 目录结构

```text
.
├── conversion/                   # 模型转换说明（引用型）
├── evaluator/                    # 精度/性能评测说明
├── model/                        # NX-3000-D08-M 和 NX-5000-D16-M 预编译模型包及说明
├── runtime/python/               # PyBSNN Python 推理
├── runtime/cpp/                  # C++ 推理（源码 + build.sh）
└── test_data/                    # 测试图、mask 与板端输出结果图
```

## 快速开始

将完整仓库复制到目标板并保留目录结构和执行权限。NX-3000-D08-M 使用 `a1000`，NX-5000-D16-M 使用 `c1200`。板端需安装 libbsnnrt 0.13.0。Python 示例还需要与系统镜像匹配的 PyBSNN、NumPy 和 OpenCV。以下命令在板端仓库根目录分别执行，任选所需示例。

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

使用随附的预编译程序即可跳过编译。启动脚本根据板卡选择模型。

```bash
(cd runtime/cpp && bash run_demo.sh)
```

如需在板端重新编译，先安装 CMake、g++、OpenCV 和 BSNN 开发文件，再从仓库根目录执行以下命令。

```bash
(cd runtime/cpp && bash build.sh)
```

测试图与结果对照见 [test_data/](./test_data/)。

## 结果图口径

`test_data/0326_left_disparity.jpg` 是板端 C++ 示例对随仓立体图像应用 `test_data/mask.bin` 后生成的视差图。**白色像素表示评测掩码之外的区域**，包括超出模型视差范围（`max_disp = 192` px）的近距离物体和地面，以及未标注的像素。`run_demo.sh` 默认加载掩码。使用 `-no-mask` 可查看原始色图。

## 评测说明

性能与精度口径见 [evaluator/README_cn.md](./evaluator/README_cn.md)。
