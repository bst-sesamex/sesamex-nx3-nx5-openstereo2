English | [简体中文](./README_cn.md)

# OpenStereo-2 (LightStereo)

Supported platforms: **NX-3000-D08-M** and **NX-5000-D16-M**.

Deployment sample of OpenStereo-2 (LightStereo):
model conversion notes, model packages, Python & C++ runtimes, and
evaluation references.

## Overview

- **Task**: Stereo matching and depth estimation
- **Paper**: LightStereo: Simplifying and Strengthening Stereo Matching
- **Upstream implementation**: OpenStereo -- https://github.com/XiandaGuo/OpenStereo

See [LICENSE](./LICENSE) for this repository’s code license. The [upstream implementation](https://github.com/XiandaGuo/OpenStereo/blob/main/LICENSE) uses the MIT license. Check the terms for the individual weights, ONNX graphs and compiled models before use or redistribution.

Training-side code is NOT part of this repository (see `conversion/README.md`).

## NPU inference benchmark

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `lightstereo` | 1 | 181.994 / 5.49 ([1](benchmarks/a1000/lightstereo-a1000/performance.md)) | 72.650 / 13.76 ([1](benchmarks/c1200/lightstereo-c1200/performance.md)) |

Numbered links lead to individual reports. See [test conditions and reproduction commands](./evaluator/README.md).

The following demo measurements are separate references. Accuracy results are from earlier evaluations. This benchmark measured performance only. The demo uses the median of ten calls after three warm-ups.

## Supported models

| Model | Input | Task |
| --- | --- | --- |
| `lightstereo` | 960x544 | Stereo Matching |

## On-Board Benchmark

Measured on NX-5000-D16-M (`model/c1200/lightstereo-c1200`) and NX-3000-D08-M (`model/a1000/lightstereo-a1000`) boards with `libbsnnrt.so.0.13.0` (`fw master-v8.0.0`, `engine=auto`, sliced 2-output model cut at `Clip_1444` / `Clip_1416`, input `960x544` stereo pair `test_data/0326_left.png` & `test_data/0326_right.png`):

| Benchmark / Runtime | NX-5000-D16-M (`lightstereo-c1200`) | NX-3000-D08-M (`lightstereo-a1000`) |
|---|---|---|
| `bsnn_sample_internal` (pipelined, `-l 20`) | 13.78 FPS (~72.6 ms/frame) | 7.89 FPS (~126.7 ms/frame) |
| `bsnn_sample_internal` (single-stream, `-p 1 -l 20`) | 13.68 FPS (~73.1 ms/frame) | 5.35 FPS (~186.9 ms/frame) |
| C++ runtime (`run_demo.sh`, single run) | 72.976 ms (13.703 FPS) | 186.243 ms (5.369 FPS) |
| C++ runtime (`lightstereo`, 3 warmup + 10 runs median) | **72.625 ms (13.77 FPS)** | **186.369 ms (5.37 FPS)** |
| C++ pre / postprocess (steady-state) | 3 ms / 31 ms (1st frame: 4 ms / 32 ms) | 16 ms / 108 ms (1st frame: 18 ms / 112 ms) |
| C++ end-to-end (pre + NPU + post) | ~106.6 ms (9.38 FPS) | ~310.4 ms (3.22 FPS) |
| Python runtime (`pybsnn_demo.py`, 1 warmup + 1 run) | 117.599 ms (8.50 FPS), post 187.502 ms | 465.512 ms (2.15 FPS), post 870.640 ms |
| Python runtime (`OpenStereo2Demo`, 3 warmup + 10 runs median) | **114.151 ms (8.76 FPS)**, post 172.168 ms | **434.311 ms (2.30 FPS)**, post 794.012 ms |
| CMA memory (`total_allocated`) | 0.15 GB | 0.11 GB |

Notes:
- `conversion/tools/slice_onnx.py` cuts the graph before the full-resolution softmax. CPU postprocessing applies softmax to each output, multiplies the results and sums over channels.
- Python `BSNNLite.inference()` automatically dequantizes both 9-channel output tensors (24 MB total) on CPU, which adds binding/dequant overhead compared to C++ pure `run+wait`.
- On NX-3000-D08-M, multi-frame pipelining in `bsnn_sample_internal` increases throughput from 5.35 FPS (`-p 1`) to 7.89 FPS.

## Layout

```text
.
├── conversion/                   # conversion notes (reference type)
├── evaluator/                    # accuracy / performance reference
├── model/                        # model packages & file list
├── runtime/python/               # PyBSNN Python runtime
├── runtime/cpp/                  # C++ runtime (source + build.sh)
└── test_data/                    # input images, mask and on-device output
```

## Quick start

Copy the repository to the target board with its directory structure and executable permissions intact. Use `a1000` for NX-3000-D08-M and `c1200` for NX-5000-D16-M. The board needs libbsnnrt 0.13.0. The Python examples also require PyBSNN for the installed image, NumPy and OpenCV. Run each example separately from the repository root on the board.

### Python

```bash
(cd runtime/python && python3 pybsnn_demo.py)
```

### C++

Skip compilation when using the supplied binaries. The launcher selects the package for the detected board.

```bash
(cd runtime/cpp && bash run_demo.sh)
```

To rebuild on the board, install CMake, g++, OpenCV and the BSNN development files. Run from the repository root.

```bash
(cd runtime/cpp && bash build.sh)
```

See [evaluator/README.md](./evaluator/README.md) for benchmark & accuracy notes.

## Result image conventions

The on-board C++ demo generated `test_data/0326_left_disparity.jpg` from the bundled stereo pair using `test_data/mask.bin`. **White pixels are outside the evaluation mask.** They include unannotated pixels and nearby objects or ground beyond the disparity range (`max_disp = 192` px). The `run_demo.sh` script loads the mask by default. Use `-no-mask` to view the original color map.
