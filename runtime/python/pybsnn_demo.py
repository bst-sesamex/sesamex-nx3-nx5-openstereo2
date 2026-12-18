import cv2
import numpy as np
import os
import sys
from pybsnn import BSNNLite

class OpenStereo2Demo:
    def __init__(self, model_path):
        self.model = BSNNLite(model_path)
        self.input_size = (960, 544) # W, H
        self.max_disp = 192.0

    def preprocess(self, img):
        img_res = cv2.resize(img, self.input_size, interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB)
        chw = img_rgb.transpose(2, 0, 1)
        return np.ascontiguousarray(chw, dtype=np.uint8)

    @staticmethod
    def _softmax_last(x):
        # In-place float32 softmax over the last (disparity-candidate) axis.
        x -= x.max(axis=-1, keepdims=True)
        np.exp(x, out=x)
        x /= x.sum(axis=-1, keepdims=True)
        return x

    def postprocess(self, raw_outputs):
        # IMPORTANT: The BSNN Python SDK automatically dequantizes the outputs.
        # Do not multiply by dequant_scale again.
        #
        # The packages are compiled from the sliced ONNX
        # (conversion/tools/slice_onnx.py): the network stops at the two
        # 9-candidate logits tensors (Clip_1444 / Clip_1416, each [H,W,9] here)
        # and the dual-softmax consensus runs on the CPU:
        #   disp_norm = sum_d softmax(out0)[d] * softmax(out1)[d]
        # Multiply by max_disp to restore pixel disparity for the colormap.
        h, w = self.input_size[1], self.input_size[0]
        if len(raw_outputs) == 1:
            # Legacy single-output package (disp_pred, already normalized).
            disp_norm = raw_outputs[0].astype(np.float32).reshape(h, w)
        else:
            p0 = self._softmax_last(np.array(raw_outputs[0], dtype=np.float32).reshape(h, w, -1))
            p1 = self._softmax_last(np.array(raw_outputs[1], dtype=np.float32).reshape(h, w, -1))
            p0 *= p1
            disp_norm = p0.sum(axis=-1)
        print(f"Output Stats: min={disp_norm.min():.4f}, max={disp_norm.max():.4f}, mean={disp_norm.mean():.4f}")
        return disp_norm * self.max_disp

    def create_colormap(self, disparity):
        h, w = disparity.shape
        disp_norm = np.clip(disparity / self.max_disp, 0, 1)
        
        bin_map = np.array([
            [0, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
            [1, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
        ], dtype=np.float32)
        
        bins = np.array([114.0, 185.0, 114.0, 174.0, 114.0, 185.0, 114.0], dtype=np.float32)
        cbins = np.cumsum(bins)
        total = cbins[-1]
        
        bins_norm = bins / total
        cbins_norm = cbins / total
        
        colormap = np.zeros((h, w, 3), dtype=np.float32)
        for i in range(len(bins_norm)):
            start = 0 if i == 0 else cbins_norm[i-1]
            end = cbins_norm[i]
            mask = (disp_norm >= start) & (disp_norm < end)
            if i == len(bins_norm) - 1:
                mask |= (disp_norm == 1.0)
            
            ratio = (disp_norm - start) / bins_norm[i]
            ratio = ratio[..., np.newaxis]
            
            c0 = bin_map[i]
            c1 = bin_map[i+1]
            color = c0 * (1.0 - ratio) + c1 * ratio
            colormap[mask] = color[mask]
            
        colormap_bgr = (colormap * 255.0).astype(np.uint8)
        colormap_bgr = colormap_bgr[..., ::-1]
        return colormap_bgr

    def run(self, left_path, right_path):
        l_img = cv2.imread(left_path)
        r_img = cv2.imread(right_path)
        if l_img is None or r_img is None:
            return None
            
        l_in = self.preprocess(l_img)
        r_in = self.preprocess(r_img)
        
        import time
        _ = self.model.inference([l_in, r_in])
        t0 = time.perf_counter()
        raw_outputs = self.model.inference([l_in, r_in])
        infer_time = (time.perf_counter() - t0) * 1000
        print(f"-> bsnn model inference time : {infer_time:.3f} ms")
        t1 = time.perf_counter()
        disparity = self.postprocess(raw_outputs)
        print(f"-> post process time : {(time.perf_counter() - t1) * 1000:.3f} ms")
        vis = self.create_colormap(disparity)
        return vis

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.normpath(os.path.join(base_dir, "../../../../../utils/py_utils/deploy")))
    from pybsnn_paths import resolve_model_dir, resolve_prebuild_asset

    model_dir = resolve_model_dir(
        base_dir,
        "lightstereo",
        inner_model=True,
        extra_candidates=(
            "main_c1200_OpenStereo-2/model",
            "model/c1200/lightstereo-c1200/model",
            "model/c1200/lightstereo-c1200",
            "model/a1000/lightstereo-a1000",
        ),
    )
    left_image = resolve_prebuild_asset(base_dir, "0326_left.png")
    right_image = resolve_prebuild_asset(base_dir, "0326_right.png")
    
    demo = OpenStereo2Demo(model_dir)
    vis = demo.run(left_image, right_image)
    if vis is not None:
        cv2.imwrite("pybsnn_disparity.jpg", vis)
        print("Saved result to pybsnn_disparity.jpg")
