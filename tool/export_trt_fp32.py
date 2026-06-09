#!/usr/bin/env python3
"""
Build TensorRT engine from ONNX (FP32 / FP16 / INT8), with optional eval.

Usage:
    # FP32 engine
    python3 tool/export_trt_fp32.py --onnx weights/xfeat.onnx --height 480 --width 736

    # FP16 engine + eval
    python3 tool/export_trt_fp32.py --onnx weights/xfeat.onnx --fp16 --height 480 --width 736 \
        --eval --eval-dataset-dir data/Mega1500

    # INT8 engine
    python3 tool/export_trt_fp32.py --onnx weights/xfeat.onnx --int8 \
        --calib-dataset-dir data/Mega1500 --height 480 --width 736
"""

import os
import sys
import argparse

import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt


def engine_exists(engine_path):
    return os.path.isfile(engine_path)


# ==============================================================================
# INT8 Calibrator
# ==============================================================================

class CalibrationDataLoader:
    """Load and preprocess images for INT8 calibration."""

    def __init__(self, dataset_dir, engine_height, engine_width,
                 num_images=128, seed=42):
        import cv2

        self.engine_h = engine_height
        self.engine_w = engine_width

        # Collect image paths from dataset
        test_dir = os.path.join(dataset_dir, 'megadepth_test_1500',
                                'Undistorted_SfM')
        img_paths = []
        for root, _, files in os.walk(test_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_paths.append(os.path.join(root, f))

        # Sample a subset
        rng = np.random.RandomState(seed)
        idxs = rng.choice(len(img_paths), min(num_images, len(img_paths)),
                          replace=False)
        self.img_paths = [img_paths[i] for i in idxs]

        # Preprocess all images into a flat buffer
        self.data = []
        for p in self.img_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            # Center-crop to 32-aligned, then clamp to engine size
            th = min((h // 32) * 32, engine_height)
            tw = min((w // 32) * 32, engine_width)
            bh = (h - th) // 2
            bw = (w - tw) // 2
            cropped = img[bh:bh + th, bw:bw + tw]
            # Grayscale: mean(BGR) matching XFeat
            gray = cropped.mean(axis=2).astype(np.float32) / 255.0
            # Pad to engine size with mean value (right and bottom only)
            pad_h = engine_height - th
            pad_w = engine_width - tw
            assert pad_h >= 0 and pad_w >= 0, f"pad_h={pad_h}, pad_w={pad_w}"
            if pad_h > 0 or pad_w > 0:
                m = gray.mean()
                gray = np.pad(gray, ((0, pad_h), (0, pad_w)),
                              mode='constant', constant_values=m)
            self.data.append(np.ascontiguousarray(gray[np.newaxis, ...]))

        self.data = np.concatenate(self.data, axis=0)  # (N, H, W)
        print(f"Calibration data: {self.data.shape[0]} images, "
              f"shape={self.data.shape[1:]}")

    def get_batch(self, batch_size):
        for i in range(0, len(self.data), batch_size):
            yield np.ascontiguousarray(self.data[i:i + batch_size])


class Int8EntropyCalibrator2(trt.IInt8EntropyCalibrator2):
    """Entropy calibrator for INT8 quantization in TensorRT."""

    def __init__(self, data_loader, batch_size=8, cache_file='calib.cache'):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.data_loader = data_loader
        self.batch_size = batch_size
        self.cache_file = cache_file
        self._batch_iter = None
        # Use pinned host memory (TensorRT can read directly from it)
        self._pinned_buf = None

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        try:
            if self._batch_iter is None:
                self._batch_iter = self.data_loader.get_batch(self.batch_size)
            batch = next(self._batch_iter)
            batch = np.ascontiguousarray(batch, dtype=np.float32)
            # Allocate or reuse pinned memory
            if self._pinned_buf is None or self._pinned_buf.nbytes < batch.nbytes:
                self._pinned_buf = cuda.pagelocked_empty(batch.shape, dtype=np.float32)
            np.copyto(self._pinned_buf[:len(batch)], batch)
            return [int(self._pinned_buf.ctypes.data)]
        except StopIteration:
            return None

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, 'wb') as f:
            f.write(cache)


# ==============================================================================
# Engine Builder
# ==============================================================================

def build_engine(onnx_path, engine_path, height, width,
                 fp16=False, int8=False,
                 calib_data_loader=None, calib_batch_size=8,
                 calib_cache='calib.cache',
                 max_batch_size=1, workspace_size=1 << 30,
                 dynamic=False, opt_height=None, opt_width=None,
                 max_height=1216, max_width=1216):
    """
    Build TensorRT engine from ONNX.

    Args:
        onnx_path:          ONNX model path
        engine_path:        output engine path
        height:             input height (multiple of 32)
        width:              input width (multiple of 32)
        fp16:               enable FP16 precision
        int8:               enable INT8 precision
        calib_data_loader:  CalibrationDataLoader instance (required for INT8)
        calib_batch_size:   batch size for INT8 calibration
        calib_cache:        path to INT8 calibration cache file
        max_batch_size:     max batch size
        workspace_size:     max workspace size (bytes)
        dynamic:            build dynamic-shape engine
        opt_height:         optimal H for dynamic engine
        opt_width:          optimal W for dynamic engine
        max_height:         max H for dynamic engine
        max_width:          max W for dynamic engine
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    print(f"Parsing ONNX: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  ERROR: {parser.get_error(i)}")
            raise RuntimeError("Failed to parse ONNX model")

    print(f"  Inputs:  {network.num_inputs}")
    print(f"  Outputs: {network.num_outputs}")
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"    Input[{i}]:  {inp.name} shape={inp.shape}")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f"    Output[{i}]: {out.name} shape={out.shape}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)

    # Precision flags
    if int8 and fp16:
        raise ValueError("Cannot enable both INT8 and FP16 flags")
    if int8:
        if not builder.platform_has_fast_int8:
            print("  Warning: Platform does not support fast INT8")
        config.set_flag(trt.BuilderFlag.INT8)
        # Set calibrator
        config.int8_calibrator = Int8EntropyCalibrator2(
            calib_data_loader, calib_batch_size, calib_cache)
        mode = "INT8"
    elif fp16:
        if not builder.platform_has_fast_fp16:
            print("  Warning: Platform does not support fast FP16")
        config.set_flag(trt.BuilderFlag.FP16)
        mode = "FP16"
    else:
        mode = "FP32"

    print(f"Building {mode} engine...")

    # Optimization profile
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name

    if dynamic:
        min_h, min_w = height, width
        opt_h = opt_height or height
        opt_w = opt_width or width
        profile.set_shape(input_name,
                          (1, 1, min_h, min_w),
                          (1, 1, opt_h, opt_w),
                          (max_batch_size, 1, max_height, max_width))
        print(f"  min:  (1, 1, {min_h}, {min_w})")
        print(f"  opt:  (1, 1, {opt_h}, {opt_w})")
        print(f"  max:  (1, 1, {max_height}, {max_width})")
    else:
        profile.set_shape(input_name,
                          (1, 1, height, width),
                          (1, 1, height, width),
                          (max_batch_size, 1, height, width))
        print(f"  shape: (1, 1, {height}, {width})")

    config.add_optimization_profile(profile)

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("Failed to build engine")

    os.makedirs(os.path.dirname(engine_path) or '.', exist_ok=True)
    engine_bytes = bytes(engine)
    with open(engine_path, 'wb') as f:
        f.write(engine_bytes)
    print(f"Engine saved: {engine_path} ({len(engine_bytes) / 1024 / 1024:.1f} MB)")

    return engine_path


# ==============================================================================
# Eval helper
# ==============================================================================

def run_eval(dataset_dir, matcher='xfeat', ransac_thr=2.5, top_k=4096,
             trt_engine=None, trt_height=480, trt_width=736,
             trt_max_height=1216, trt_max_width=1216, max_pairs=None):
    tool_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, tool_dir)
    from eval_megadepth import run_megadepth_eval
    return run_megadepth_eval(dataset_dir, matcher, ransac_thr, top_k,
                              trt_engine=trt_engine,
                              trt_height=trt_height, trt_width=trt_width,
                              trt_max_height=trt_max_height,
                              trt_max_width=trt_max_width,
                              max_pairs=max_pairs)


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Build TensorRT engine from ONNX, with optional eval')

    # ONNX / engine options
    parser.add_argument('--onnx', type=str,
                        default='./weights/xfeat.onnx',
                        help='ONNX model path')
    parser.add_argument('--output', type=str, default=None,
                        help='Output engine path '
                             '(default: weights/xfeat_fp32.trt or similar)')
    parser.add_argument('--height', type=int, default=480,
                        help='Input height (multiple of 32)')
    parser.add_argument('--width', type=int, default=736,
                        help='Input width (multiple of 32)')

    # Precision
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument('--fp16', action='store_true',
                     help='Build FP16 engine')
    grp.add_argument('--int8', action='store_true',
                     help='Build INT8 engine (requires --calib-dataset-dir)')

    # INT8 calibration
    parser.add_argument('--calib-dataset-dir', type=str, default='data/Mega1500',
                        help='Dataset root for INT8 calibration images')
    parser.add_argument('--calib-images', type=int, default=128,
                        help='Number of calibration images')
    parser.add_argument('--calib-batch-size', type=int, default=8,
                        help='Batch size for INT8 calibration')
    parser.add_argument('--calib-cache', type=str, default='calib.cache',
                        help='INT8 calibration cache file')

    # Dynamic shape (experimental)
    parser.add_argument('--dynamic', action='store_true',
                        help='Build dynamic-shape engine')
    parser.add_argument('--opt-height', type=int, default=None)
    parser.add_argument('--opt-width', type=int, default=None)
    parser.add_argument('--max-height', type=int, default=1216)
    parser.add_argument('--max-width', type=int, default=1216)

    parser.add_argument('--force', action='store_true',
                        help='Force rebuild even if engine exists')

    # Eval
    parser.add_argument('--eval', action='store_true',
                        help='Run evaluation after build')
    parser.add_argument('--eval-dataset-dir', type=str, default='data/Mega1500',
                        help='MegaDepth dataset for eval')
    parser.add_argument('--eval-matcher', type=str,
                        choices=['xfeat', 'xfeat-star', 'trt'])
    parser.add_argument('--eval-ransac-thr', type=float, default=2.5)
    parser.add_argument('--eval-top-k', type=int, default=4096)
    parser.add_argument('--eval-max-pairs', type=int, default=None)

    args = parser.parse_args()

    if not os.path.isfile(args.onnx):
        print(f"Error: ONNX file not found: {args.onnx}")
        sys.exit(1)

    if args.int8 and not args.calib_dataset_dir:
        print("Error: --calib-dataset-dir is required for INT8")
        sys.exit(1)

    # Default output path
    if args.output is None:
        if args.int8:
            suffix = 'int8'
        elif args.fp16:
            suffix = 'fp16'
        else:
            suffix = 'fp32'
        args.output = f'./weights/xfeat_{suffix}.trt'

    # Build engine
    if engine_exists(args.output) and not args.force:
        print(f"Engine already exists: {args.output}")
        print("Skipping build. Use --force to rebuild.")
    else:
        try:
            if args.int8:
                calib_loader = CalibrationDataLoader(
                    args.calib_dataset_dir, args.height, args.width,
                    num_images=args.calib_images)
            else:
                calib_loader = None

            build_engine(
                onnx_path=args.onnx,
                engine_path=args.output,
                height=args.height,
                width=args.width,
                fp16=args.fp16,
                int8=args.int8,
                calib_data_loader=calib_loader,
                calib_batch_size=args.calib_batch_size,
                calib_cache=args.calib_cache,
                dynamic=args.dynamic,
                opt_height=args.opt_height,
                opt_width=args.opt_width,
                max_height=args.max_height,
                max_width=args.max_width,
            )
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Eval
    if args.eval:
        print("\n" + "=" * 60)
        print("Running MegaDepth-1500 evaluation...")
        print("=" * 60)

        if args.eval_matcher is None:
            args.eval_matcher = 'trt'
        print(f"  Backend: {args.eval_matcher}")
        if args.eval_matcher == 'trt':
            print(f"  TRT engine: {args.output}")

        try:
            run_eval(args.eval_dataset_dir, args.eval_matcher,
                     args.eval_ransac_thr, args.eval_top_k,
                     trt_engine=args.output,
                     trt_height=args.height, trt_width=args.width,
                     trt_max_height=args.max_height,
                     trt_max_width=args.max_width,
                     max_pairs=args.eval_max_pairs)
        except Exception as e:
            print(f"Evaluation error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


if __name__ == '__main__':
    main()
