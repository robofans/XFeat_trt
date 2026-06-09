#!/usr/bin/env python3
"""
TensorRT inference + Python pre/post-processing.

Usage:
    from trt_inference import make_trt_matcher
    match_fn, timer = make_trt_matcher(engine_path, engine_height, engine_width)
    mkpts_0, mkpts_1 = match_fn(img0_bgr, img1_bgr)

Preprocessing matches PyTorch XFeat: center-crop to 32-aligned, then pad to
fixed engine size with replicate border. Only the valid (pre-pad) region is
used for keypoint extraction.
"""

import os
import sys
import numpy as np

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepost import postprocess, match_mnn
from timer import Timer


class TrtInference:
    """TensorRT inference wrapper for a fixed-shape engine."""

    def __init__(self, engine_path, input_height, input_width):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit

        self.logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self.logger)

        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()

        if not self.engine or not self.context:
            raise RuntimeError("Failed to load TRT engine")

        self.input_h = input_height
        self.input_w = input_width
        feat_h = input_height // 8
        feat_w = input_width // 8

        # Allocate device buffers
        self.d_input = cuda.mem_alloc(
            1 * 1 * input_height * input_width * np.float32().nbytes)
        self.d_m1 = cuda.mem_alloc(
            1 * 64 * feat_h * feat_w * np.float32().nbytes)
        self.d_k1 = cuda.mem_alloc(
            1 * 65 * feat_h * feat_w * np.float32().nbytes)
        self.d_h1 = cuda.mem_alloc(
            1 * 1 * feat_h * feat_w * np.float32().nbytes)

        # Resolve binding indices by name
        self.bindings = [None] * self.engine.num_bindings
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            if self.engine.binding_is_input(i):
                self.bindings[i] = int(self.d_input)
            elif 'feats' in name:
                self.bindings[i] = int(self.d_m1)
            elif 'keypoints' in name:
                self.bindings[i] = int(self.d_k1)
            elif 'heatmap' in name:
                self.bindings[i] = int(self.d_h1)

        # Host buffers
        self.h_m1 = np.empty((64, feat_h, feat_w), dtype=np.float32)
        self.h_k1 = np.empty((65, feat_h, feat_w), dtype=np.float32)
        self.h_h1 = np.empty((1, feat_h, feat_w), dtype=np.float32)

        self.stream = cuda.Stream()

    def inference(self, input_np):
        """
        Args:
            input_np: (1, H_eng, W_eng) float32 numpy array matching engine size
        Returns:
            M1, K1, H1: torch tensors of shape (1, C, H_eng/8, W_eng/8)
        """
        import pycuda.driver as cuda

        cuda.memcpy_htod_async(self.d_input, input_np, self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_m1, self.d_m1, self.stream)
        cuda.memcpy_dtoh_async(self.h_k1, self.d_k1, self.stream)
        cuda.memcpy_dtoh_async(self.h_h1, self.d_h1, self.stream)
        self.stream.synchronize()

        M1 = torch.from_numpy(self.h_m1.copy()).unsqueeze(0)
        K1 = torch.from_numpy(self.h_k1.copy()).unsqueeze(0)
        H1 = torch.from_numpy(self.h_h1.copy()).unsqueeze(0)
        return M1, K1, H1


def make_trt_matcher(engine_path, engine_height=1184, engine_width=1184,
                     top_k=4096, detection_threshold=0.05):
    """
    Create a match function with the same signature as XFeat.match_xfeat.

    Preprocessing is aligned with PyTorch XFeat:
      1. Center-crop to nearest 32-aligned size
      2. Pad to engine size with replicate border
      3. Keypoints only extracted from the valid (pre-pad) region
      4. Coordinates mapped back to original image space

    Args:
        engine_path:  TRT engine file path
        engine_height: engine input height
        engine_width:  engine input width
        top_k:         max keypoints
        detection_threshold: detection threshold

    Returns:
        (match_fn, timer)
    """
    trt = TrtInference(engine_path, engine_height, engine_width)
    timer = Timer()

    def match_fn(img0, img1):
        """
        Args:
            img0, img1: (H, W, 3) uint8 BGR numpy array
        Returns:
            mkpts_0, mkpts_1: (N, 2) matched keypoints in (col, row) format,
                              in the original image coordinate space
        """
        results = []
        for img in [img0, img1]:
            orig_h, orig_w = img.shape[:2]

            # 1. Center-crop to 32-aligned (same as PyTorch preprocess_tensor)
            target_h = (orig_h // 32) * 32
            target_w = (orig_w // 32) * 32
            begin_h = (orig_h - target_h) // 2
            begin_w = (orig_w - target_w) // 2

            if target_h > engine_height or target_w > engine_width:
                raise ValueError(
                    f"Image size {target_h}x{target_w} exceeds engine "
                    f"{engine_height}x{engine_width}")

            cropped = img[begin_h:begin_h + target_h, begin_w:begin_w + target_w]

            # 2. Grayscale (mean of BGR channels, matching XFeat forward) + normalize
            gray = cropped.mean(axis=2).astype(np.float32) / 255.0

            # 3. Pad to engine size (constant with image mean, to preserve
            #    InstanceNorm statistics for the valid region)
            pad_bottom = engine_height - target_h
            pad_right = engine_width - target_w
            img_mean = gray.mean()
            gray_padded = np.pad(gray, ((0, pad_bottom), (0, pad_right)),
                                 mode='constant', constant_values=img_mean)

            input_np = np.ascontiguousarray(gray_padded[np.newaxis, :, :])

            # 4. TRT inference
            with timer.record('trt_inference'):
                M1, K1, H1 = trt.inference(input_np)

            # 5. Postprocessing (use engine dims; keypoints in padded space)
            result = postprocess(M1, K1, H1,
                                 target_h=engine_height,
                                 target_w=engine_width,
                                 top_k=top_k,
                                 detection_threshold=detection_threshold)

            # 6. Filter keypoints in the valid region and map back to original
            valid_mask = ((result['keypoints'][:, 0] < target_h) &
                          (result['keypoints'][:, 1] < target_w))
            result['keypoints'] = result['keypoints'][valid_mask]
            result['scores'] = result['scores'][valid_mask]
            result['descriptors'] = result['descriptors'][valid_mask]
            result['num_keypoints'] = int(valid_mask.sum())

            # Map from cropped space to original image space
            result['keypoints'][:, 0] += begin_h  # row
            result['keypoints'][:, 1] += begin_w  # col

            results.append(result)

        # 7. MNN matching
        idx0, idx1 = match_mnn(results[0]['descriptors'],
                               results[1]['descriptors'],
                               min_cossim=0.82)

        mkpts_0 = results[0]['keypoints'][idx0][:, [1, 0]]  # (row,col) -> (col,row)
        mkpts_1 = results[1]['keypoints'][idx1][:, [1, 0]]

        return mkpts_0, mkpts_1

    return match_fn, timer
