English | [简体中文](./README_cn.md)

# OpenStereo-2（LightStereo） Model Conversion

Three steps: export ONNX -> generate calibration data -> quantized compile with
bstnnx_run. Training-side code is not part of this repository.

## Published models

| Model | Input | Format |
|---|---|---|
| `lightstereo` | two inputs (left and right), each 3x544x960 RGB888P (published package) | Compiled model package |

## Step 1: Export ONNX

Upstream implementation: OpenStereo (https://github.com/XiandaGuo/OpenStereo).

See [LICENSE](../LICENSE) for this repository’s code license. The [upstream implementation](https://github.com/XiandaGuo/OpenStereo/blob/main/LICENSE) uses the MIT license. Check the terms for the individual weights, ONNX graphs and compiled models before use or redistribution.

See the [asset list](./ASSETS.md) for local file names and SHA-256 digests.

Check the exported ONNX input shape, name, color order and preprocessing against your training code before compiling.

Check `model_path` in the target YAML against the files under [assets/](./assets/).

## Step 2: Calibration data

Place representative, paired left and right images in the two folders named in the YAML. The `Quant.inputs` entries define the calibration-time RGB preprocessing.

## Step 3: Slice ONNX & Quantized compile (bstnnx_run)

First slice the archived ONNX before the full-resolution dual-softmax tail (`Clip_1444` / `Clip_1416`, outputting `onnx::Softmax_2152` and `onnx::Softmax_2114`) so the heavy `[1, 9, 544, 960]` Softmax + Mul + ReduceSum ops run on CPU instead of NPU/DSP, then run `bstnnx_run` with 50 representative paired stereo calibration images under `calibration_images/lightstereo/{left,right}/`:

- NX-5000-D16-M: [configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml](./configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml)
- NX-3000-D08-M: [configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml](./configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml)

```bash
cd conversion
python3 tools/slice_onnx.py --verify
bstnnx_run --config configs/c1200/lightstereo_stereo_c1200_960x544_rgb.yaml   # NX-5000-D16-M
bstnnx_run --config configs/a1000/lightstereo_stereo_a1000_960x544_rgb.yaml   # NX-3000-D08-M
```

## Output protocol

Two 9-channel logits tensors in `DWH` layout (`[9, 960, 544, 1]`, `pitchD = 16`): `onnx::Softmax_2152` (`INT16`, `scale = 1/4096`) and `onnx::Softmax_2114` (`INT8`, `scale = 1/16`). Post-processing computes the dual-softmax dot product multiplied by `max_disp = 192.0` to obtain pixel disparity (`960x544`, float). See `runtime/python/pybsnn_demo.py` and `runtime/cpp/src/image_process.cpp` for the authoritative parsing.
