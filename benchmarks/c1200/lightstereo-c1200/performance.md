# openstereo2 · `lightstereo-c1200`

NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `lightstereo`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **72.650 ms** (rounds: 72.650, 72.733, 72.627 ms, 20 inferences per round) |
| Equivalent rate | **13.76 FPS** |
| Probe latency | 72.261 ms |
| NPU memory | 151.4 MiB (weights 44.2 MiB, internal 80.3 MiB, I/O 26.9 MiB) |
| Stability | 68 inferences in 5.02 s, 0 failures |
| Model UID | `0x45d8d844` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape in metadata order | Type | Layout |
|---|---|---|---|
| in 0 | 960 × 544 × 3 × 1 | UINT8 | WHD |
| in 1 | 960 × 544 × 3 × 1 | UINT8 | WHD |
| out 0 | 9 × 960 × 544 × 1 | INT16 | DWH |
| out 1 | 9 × 960 × 544 × 1 | INT8 | DWH |

## Package

Directory `model/c1200/lightstereo-c1200/`

| File | Size (bytes) | SHA256 |
|---|---:|---|
| `lightstereo.ModelGraph.bin` | 672 | `504a7c29a7d23f1ea55d638d99550732d7766cc923336e821d1a756f53f3f36d` |
| `lightstereo.ModelGraph.bin.txt` | 9,832 | `a7bd14990db42f3f27cea0729be4cad85e1dde6a5663a96ba73f28b3f6c971c6` |
| `lightstereo.meta` | 2,839 | `1d0b60ed1c43e7578ad20eb806f77552c1857cba761ec27bda15f62d240281a2` |
| `lightstereo.sdag.bin` | 76,288 | `b36d616d117fa2a736f8f642cb78afe46f84b755e595db7854d7ab03910854da` |
| `weights.bin` | 46,387,072 | `6825f84f9c1d6bcc85a69e0402145f892b2c2f7eec4911c874eae3314cef566f` |

## Reproduce

Run in the repository root on the target board.

```bash
sh tools/bench/build.sh
sh tools/benchmark.sh model/c1200/lightstereo-c1200
```
