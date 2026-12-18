# openstereo2 · `lightstereo-a1000`

NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `lightstereo`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **181.994 ms** (rounds: 181.986, 182.004, 181.994 ms, 8 inferences per round) |
| Equivalent rate | **5.49 FPS** |
| Probe latency | 181.961 ms |
| NPU memory | 110.2 MiB (weights 36.0 MiB, internal 47.3 MiB, I/O 26.9 MiB) |
| Stability | 28 inferences in 5.16 s, 0 failures |
| Model UID | `0x43db6b9e` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 960 × 544 × 3 × 1 | UINT8 | WHD |
| in 1 | 960 × 544 × 3 × 1 | UINT8 | WHD |
| out 0 | 9 × 960 × 544 × 1 | INT16 | DWH |
| out 1 | 9 × 960 × 544 × 1 | INT8 | DWH |

## Package

Directory `model/a1000/lightstereo-a1000/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `lightstereo.ModelGraph.bin` | 672 | `504a7c29a7d23f1ea55d638d99550732d7766cc923336e821d1a756f53f3f36d` |
| `lightstereo.ModelGraph.bin.txt` | 9,832 | `a7bd14990db42f3f27cea0729be4cad85e1dde6a5663a96ba73f28b3f6c971c6` |
| `lightstereo.meta` | 2,841 | `7177a312ffc8cea29785576b23cb73f715a1f846302e485acc4b68fe6994df1e` |
| `lightstereo.sdag.bin` | 221,440 | `3029686ec849b48ff3696f6bda6222661d8913019534853573ed5df3c490ce26` |
| `weights.bin` | 37,796,032 | `373c02e6fe04a84b17e8c0109470719d037c5c4b3ac73f985915e49bd94663f4` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/a1000/lightstereo-a1000
```
