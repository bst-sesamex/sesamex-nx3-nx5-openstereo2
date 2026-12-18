#!/usr/bin/env python3
"""Slice the LightStereo float ONNX before the dual-softmax tail.

The full graph ends with two full-resolution Softmax ops over 9-channel
[1, 9, 544, 960] logits, followed by Mul + ReduceSum (dual-softmax consensus).
Running that tail on the NPU/DSP dominates latency, so it is cut off here and
computed on the CPU by the runtimes:

    disp = 192 * sum_d softmax(Clip_1444_out)[d] * softmax(Clip_1416_out)[d]

Outputs of the sliced model (both [1, 9, 544, 960]):
    onnx::Softmax_2152  (output of Clip_1444)
    onnx::Softmax_2114  (output of Clip_1416)

Usage (from conversion/):
    python3 tools/slice_onnx.py \
        --src assets/lightstereo/checkpoint_epoch_299.onnx \
        --dst assets/lightstereo/lightstereo_sliced.onnx --verify
"""
import argparse

import numpy as np
import onnx
from onnx import utils

OUTPUTS = ["onnx::Softmax_2152", "onnx::Softmax_2114"]
INPUTS = ["left_img", "right_img"]


def _softmax(x, axis=1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="assets/lightstereo/checkpoint_epoch_299.onnx")
    ap.add_argument("--dst", default="assets/lightstereo/lightstereo_sliced.onnx")
    ap.add_argument("--verify", action="store_true",
                    help="check sliced+CPU tail against the full graph on random input")
    args = ap.parse_args()

    utils.extract_model(args.src, args.dst, input_names=INPUTS,
                        output_names=OUTPUTS, check_model=True)
    m = onnx.load(args.dst)
    print(f"Saved {args.dst}: {len(m.graph.node)} nodes, outputs="
          f"{[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}")

    if args.verify:
        import onnxruntime as ort
        rng = np.random.default_rng(0)
        feed = {n: rng.standard_normal((1, 3, 544, 960), dtype=np.float32) for n in INPUTS}
        full = ort.InferenceSession(args.src, providers=["CPUExecutionProvider"]).run(None, feed)[0]
        s0, s1 = ort.InferenceSession(args.dst, providers=["CPUExecutionProvider"]).run(None, feed)
        recon = np.sum(_softmax(s0) * _softmax(s1), axis=1, keepdims=True)
        print(f"max_abs(full - sliced+CPU tail) = {np.abs(full - recon).max():.3e}")


if __name__ == "__main__":
    main()
