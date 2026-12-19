English | [简体中文](./README_cn.md)

# OpenStereo-2 model files

See [current performance](../README.md) and [the per-package protocol](../evaluator/README.md). The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The demo uses the median of ten calls after three warm-ups.

Both platform packages are built from the sliced float ONNX
(`conversion/tools/slice_onnx.py` applied to
`conversion/assets/lightstereo/checkpoint_epoch_299.onnx`) with BSTNNX 8.3.1
(`accuracy_level: 1`, calibrated on 50 disjoint KITTI 2015 `testing/` stereo pairs),
so the NX-5000-D16-M and NX-3000-D08-M packages share the exact same graph topology and
dual-output logits contract:

- `out[0]` `onnx::Softmax_2152` (`Clip_1444` output): `[9, 960, 544, 1]` `DWH` (`pitchD = 16`), `INT16`, `dequant_scale = 1/4096 = 0.000244140625`
- `out[1]` `onnx::Softmax_2114` (`Clip_1416` output): `[9, 960, 544, 1]` `DWH` (`pitchD = 16`), `INT8`, `dequant_scale = 0.0625`

Both C++ and Python support the current dual-output graph. After dequantization the CPU applies softmax to each tensor, multiplies the results elementwise, sums over channels and multiplies by 192 to recover disparity in pixels. Legacy single-output models use a different decoder.

- `lightstereo-c1200`: `lightstereo.ModelGraph.bin`, `lightstereo.ModelGraph.bin.txt`, `lightstereo.meta`, `lightstereo.sdag.bin`, `weights.bin`
- `lightstereo-a1000`: same five-file layout as `lightstereo-c1200`

## On-board notes

- **NX-5000-D16-M** (`lightstereo-c1200/`): pipelined `13.78 FPS` (`-p 1`: `13.68 FPS`), CMA `0.15 GB`; C++ steady-state preprocess `3 ms`, postprocess `31 ms` (end-to-end ~`106.6 ms` / `9.38 FPS`).
- **NX-3000-D08-M** (`lightstereo-a1000/`): pipelined `7.89 FPS` (`-p 1`: `5.35 FPS`), CMA `0.11 GB`; C++ steady-state preprocess `16 ms`, postprocess `108 ms` (end-to-end ~`310.4 ms` / `3.22 FPS`).
