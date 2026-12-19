[English](./README.md) | 简体中文

# OpenStereo-2（LightStereo） 模型转换

本目录记录 OpenStereo-2（LightStereo） 在 Black Sesame 平台上的转换侧说明。模型转换分三步：导出 ONNX → 生成校准数据 → bstnnx_run 量化编译。

## 已发布模型

| 模型 | 输入 | 运行格式 |
|---|---|---|
| `lightstereo` | 双目两路输入：左目 + 右目，各 3x544x960 RGB888P（已发布模型包） | `.bin` 模型包 |

## 三步转换流程

### 第 1 步：导出 ONNX

上游实现：OpenStereo（https://github.com/XiandaGuo/OpenStereo）。

本仓库的代码许可见 [LICENSE](../LICENSE)。[上游实现](https://github.com/XiandaGuo/OpenStereo/blob/main/LICENSE)采用 MIT 许可。该说明针对源代码，权重、ONNX 和编译模型的使用与再分发取决于对应资产的授权。

本目录的转换资产及 SHA-256 见 [文件清单](./ASSETS.md)。

导出后请依据训练代码核对 ONNX 的输入形状、名称、颜色顺序和预处理。

使用 [assets/](./assets/) 中的文件时，请按目标 YAML 核对 `model_path`。

### 第 2 步：准备校准数据

按 YAML 中的两个目录分别准备配对的左右图像。`Quant.inputs` 定义校准时的 RGB 预处理参数。

### 第 3 步：截断 ONNX 与 bstnnx_run 量化编译

先运行 `tools/slice_onnx.py` 在全分辨率双 Softmax 尾部（`Clip_1444` / `Clip_1416`）之前截断 ONNX（输出 `onnx::Softmax_2152` 与 `onnx::Softmax_2114`），将 `[1, 9, 544, 960]` 的 Softmax + Mul + ReduceSum 卸载到 CPU；然后在 `calibration_images/lightstereo/{left,right}/` 放入 50 对代表性双目校准图像，执行量化编译：

- NX-5000-D16-M：[configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml](./configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml)
- NX-3000-D08-M：[configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml](./configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml)

```bash
cd conversion
python3 tools/slice_onnx.py --verify
bstnnx_run --config configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml   # NX-5000-D16-M
bstnnx_run --config configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml   # NX-3000-D08-M
```

## 输出协议

两个 9 通道 `DWH` 排布的 logits 张量（`[9, 960, 544, 1]`，`pitchD = 16`）：`onnx::Softmax_2152`（`INT16`，`scale = 1/4096`）与 `onnx::Softmax_2114`（`INT8`，`scale = 1/16`）。后处理在 CPU 侧计算双 Softmax 点积并乘以 `max_disp = 192.0` 还原像素视差图（`960x544`，float）。以 `runtime/python/pybsnn_demo.py` 与 `runtime/cpp/src/image_process.cpp` 的实际解析为准。

## 转换环境

bstnnx_run 编译工具链在 x86 Docker 中运行，不随本仓库发布，请从官方渠道获取对应版本工具链包。
