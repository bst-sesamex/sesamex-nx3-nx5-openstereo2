[English](./README.md) | 简体中文

# OpenStereo-2 模型文件

本版 [统一测速结果](../README_cn.md) 与 [分包计时方法](../evaluator/README_cn.md) 使用同一测试流程。以下运行示例和历史测量仅作单独参考。精度数据沿用此前的评测结果，本轮仅测试性能。原示例为预热 3 次后取 10 次调用的中位数。

两平台的模型包均以截断后的浮点 ONNX（对 `conversion/assets/lightstereo/checkpoint_epoch_299.onnx` 运行 `conversion/tools/slice_onnx.py` 生成）经 BSTNNX 8.3.1 编译（`accuracy_level: 1`，使用 KITTI 2015 `testing/` 50 对严格隔离双目图像校准），NX-5000-D16-M 与 NX-3000-D08-M 两包共享完全一致的图拓扑与双输出 logits 协议：

- `out[0]` `onnx::Softmax_2152`（`Clip_1444` 输出）：`[9, 960, 544, 1]` `DWH`（`pitchD = 16`），`INT16`，`dequant_scale = 1/4096 = 0.000244140625`
- `out[1]` `onnx::Softmax_2114`（`Clip_1416` 输出）：`[9, 960, 544, 1]` `DWH`（`pitchD = 16`），`INT8`，`dequant_scale = 0.0625`

C++ 和 Python 示例均支持当前的双输出模型。两路 logits 反量化后，CPU 对每路分别应用 Softmax，计算逐元素乘积并沿通道求和，再乘以 192 得到像素视差。旧版单输出模型使用不同的解码逻辑。

- `lightstereo-c1200`：`lightstereo.ModelGraph.bin`, `lightstereo.ModelGraph.bin.txt`, `lightstereo.meta`, `lightstereo.sdag.bin`, `weights.bin`
- `lightstereo-a1000`：与 c1200 相同的五文件布局

## 板端实测说明

- **NX-5000-D16-M**（`lightstereo-c1200/`）：流水线吞吐 `13.78 FPS`（`-p 1`：`13.68 FPS`），CMA 占用 `0.15 GB`；C++ 稳态前处理 `3 ms`、后处理 `31 ms`（端到端约 `106.6 ms` / `9.38 FPS`）。
- **NX-3000-D08-M**（`lightstereo-a1000/`）：流水线吞吐 `7.89 FPS`（`-p 1`：`5.35 FPS`），CMA 占用 `0.11 GB`；C++ 稳态前处理 `16 ms`、后处理 `108 ms`（端到端约 `310.4 ms` / `3.22 FPS`）。
