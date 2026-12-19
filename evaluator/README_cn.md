[English](./README.md) | 简体中文

# OpenStereo-2（LightStereo） 模型评测

本目录记录 OpenStereo-2（LightStereo） 在 NX-5000-D16-M / NX-3000-D08-M 平台上的性能与精度口径。

## 1. 评测准备

在 NX-3000-D08-M 或 NX-5000-D16-M 上安装 libbsnnrt 0.13.0。Python 示例需要 Python 3、PyBSNN、NumPy 和 OpenCV。

## 2. 数据集

从数据集发布方获取 KITTI 2015 Stereo，保留官方目录结构（`training/image_2/ + training/image_3/`）。完整数据集和批量精度评测流程未随仓库发布。

## 3. 板端示例

从仓库根目录运行。输入位于 `test_data/`，本例使用 `0326_left.png` + `0326_right.png`，预期得到视差图 `runtime/python/pybsnn_disparity.jpg`。此命令仅验证示例流程。

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

当前模型输出 INT16 和 INT8 两个张量。CPU 分别反量化后应用 Softmax，组合得到以像素为单位的浮点视差。可视化图片不能直接作为原始视差值。

## 4. NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightstereo` | 1 | 181.994 / 5.49 ([1](../benchmarks/a1000/lightstereo-a1000/performance.md)) | 72.650 / 13.76 ([1](../benchmarks/c1200/lightstereo-c1200/performance.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

## 5. 精度评测

- **SceneFlow 参考（NX-5000-D16-M）**：**EPE = 1.88（Float）/ 2.02（Quant）**。
- **浮点 ONNX vs 截断量化 ONNX（`pure_onnx_quant_model.onnx`，`accuracy_level = 1`，KITTI 2015 `testing/` 50 对隔离双目校准；NX-5000-D16-M 与 NX-3000-D08-M 结果一致）**：

| 评测集 | EPE（Float vs Quant） | PSNR | 余弦相似度 | `<1px` 一致率 | `<3px` 一致率 |
|---|---:|---:|---:|---:|---:|
| 随仓 `0326` 双目图对（`960x544`） | 1.468 px | 34.18 dB | 0.99911 | 64.17% | 91.23% |
| KITTI 2015 `training/`（`N = 10`, `960x544`） | 3.627 px | 26.60 dB | 0.98864 | 38.61% | 73.01% |

## 6. 性能测试说明

统一测速使用本页的独立模型包测试命令。下游推理示例、流水线吞吐和历史数据分别记录。

## 7. 精度测试说明

- 指标定义：立体匹配使用 EPE（端点像素误差）、PSNR 及浮点 vs 量化视差图余弦相似度（`max_disp = 192.0`）
- 固定 shape 量化模型与官方动态 shape 结果存在口径差异，属预期；对比时保持量化前后同口径
- 校准数据规模：50 对取自 KITTI 2015 `testing/` 的双目图像（与 `training/` 严格隔离）

## 8. 历史验证记录

1/1 模型已通过 NX-5000-D16-M 与 NX-3000-D08-M 双平台板端推理验证（`test_data/0326_left.png` + `0326_right.png` → `0326_left_disparity.jpg`；C++ 与 Python 均为 `SUCCESS`）。
