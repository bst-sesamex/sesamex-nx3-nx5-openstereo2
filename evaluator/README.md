English | [简体中文](./README_cn.md)

# OpenStereo-2（LightStereo） Evaluation

Performance & accuracy reference for OpenStereo-2（LightStereo） on NX-5000-D16-M / NX-3000-D08-M.

## 1. Prerequisites

Use libbsnnrt 0.13.0 on NX-3000-D08-M or NX-5000-D16-M. The Python example requires Python 3, PyBSNN, NumPy and OpenCV.

## 2. Dataset

Obtain KITTI 2015 Stereo from the dataset publisher. Keep the original layout (`training/image_2/ + training/image_3/`). Full datasets and batch accuracy pipelines are not included.

## 3. Board example

Run from the repository root. The example uses `0326_left.png` + `0326_right.png` under `test_data/` and produces a disparity visualization in `runtime/python/pybsnn_disparity.jpg`. This command checks the example only.

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

The current package outputs INT16 and INT8 tensors. The CPU dequantizes both and combines their softmax probabilities into floating-point disparity in pixels. The visualization does not preserve raw disparity values.

## 4. NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightstereo` | 1 | 181.994 / 5.49 ([1](../benchmarks/a1000/lightstereo-a1000/performance.md)) | 72.650 / 13.76 ([1](../benchmarks/c1200/lightstereo-c1200/performance.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
for pkg in model/"$CHIP"/*/; do
    [ -f "$pkg/weights.bin" ] || continue
    printf "%s\n" "$pkg"
    sh tools/benchmark.sh "$pkg" || break
done
```

## 5. Accuracy Benchmark

- **SceneFlow reference (NX-5000-D16-M)**: **EPE = 1.88 (Float) / 2.02 (Quant)**.
- **Float ONNX vs Sliced Quant ONNX (`pure_onnx_quant_model.onnx`, `accuracy_level = 1`, calibrated on 50 disjoint KITTI 2015 `testing/` pairs; identical for NX-5000-D16-M and NX-3000-D08-M)**:

| Evaluation Set | EPE (Float vs Quant) | PSNR | Cosine Similarity | `<1px` Agreement | `<3px` Agreement |
|---|---:|---:|---:|---:|---:|
| Bundled `0326` stereo pair (`960x544`) | 1.468 px | 34.18 dB | 0.99911 | 64.17% | 91.23% |
| KITTI 2015 `training/` (`N = 10`, `960x544`) | 3.627 px | 26.60 dB | 0.98864 | 38.61% | 73.01% |

## 6. Performance notes

Use the standalone package benchmark on this page for comparable results. The task demos, pipelined throughput and earlier measurements use separate protocols.

## 7. Accuracy notes

- Metric: EPE (End-Point Error in pixels), PSNR, and Cosine Similarity between float and quantized disparity maps (`max_disp = 192.0`)
- Fixed-shape quantized models differ from official dynamic-shape numbers by
  design; compare float vs quantized under the same protocol
- Calibration data: 50 paired stereo frames from KITTI 2015 `testing/` (isolated from `training/`)

## 8. Previous validation results

1/1 model verified on both NX-5000-D16-M and NX-3000-D08-M boards (`test_data/0326_left.png` + `0326_right.png` -> `0326_left_disparity.jpg`; C++ & Python `SUCCESS`).
