# XFeat TensorRT

NVIDIA TensorRT-accelerated inference pipeline for [XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024), targeting real-time SLAM / visual odometry.

## Dependencies

- TensorRT 8.6+
- CUDA 11.x+
- cuDNN 8.x+
- OpenCV 4.x+
- PyTorch (ONNX export / evaluation only)

## Setup

```bash
git clone --recursive https://github.com/robofans/XFeat_trt.git
```

> `accelerated_features/` is a submodule tracking the upstream XFeat repo. If the submodule fails to clone (e.g. network issues), copy it from a local checkout or download it separately.

### Download Pretrained Weights

```bash
# Create directories ignored by git on a fresh clone
mkdir -p weights

# xfeat.pt should come from the submodule. If missing (e.g. clone failed):
cp accelerated_features/weights/xfeat.pt accelerated_features/weights/
```

## Pipeline

1. **Preprocess** — center-crop to 32-aligned → mean grayscale → normalize [0,1]
2. **Inference** — TRT engine input `(1,1,H,W)`, outputs M1/K1/H1 at H/8×W/8
3. **Postprocess** — Softmax → Depth-to-Space → NMS → Top-K → bicubic interpolation → L2 norm
4. **Matching** — mutual nearest neighbors (MNN) + cosine similarity threshold

## Quick Start

### Export ONNX

```bash
python3 tool/xfeat_onnx_export.py \
    --height 1184 --width 1184 \
    --output weights/xfeat_1184.onnx \
    --weights accelerated_features/weights/xfeat.pt
```

### Build TRT Engine

```bash
# FP32 (recommended)
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 \
    --output weights/xfeat_1184_fp32.trt

# FP16
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 --fp16 \
    --output weights/xfeat_1184_fp16.trt

# INT8 (requires calibration data)
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 --int8 \
    --calib-dataset-dir data/Mega1500 \
    --output weights/xfeat_1184_int8.trt
```

### Evaluation

```bash
# PyTorch baseline
python3 tool/eval_megadepth.py --dataset-dir data/Mega1500 --matcher xfeat

# TRT
python3 tool/eval_megadepth.py --dataset-dir data/Mega1500 \
    --matcher trt --trt-engine weights/xfeat_1184_fp32.trt \
    --trt-max-height 1184 --trt-max-width 1184
```

## Accuracy (MegaDepth-1500, 500 pairs)

| Precision | AUC@5 | AUC@10 | AUC@20 | Size | Latency |
|-----------|-------|--------|--------|------|---------|
| PyTorch | 49.5 | 62.8 | 73.2 | - | - |
| TRT FP32 | **48.5** | **61.4** | **72.0** | 6.3 MB | 16.7 ms |
| TRT FP16 | 46.4 | 60.7 | 72.1 | 3.1 MB | 16.1 ms |
| TRT INT8 | 45.9 | 59.7 | 71.0 | 2.7 MB | 16.6 ms |

TRT FP32 is within 1.0 AUC@5 point of PyTorch. The remaining gap comes from padding's effect on InstanceNorm (XFeat's Unfold depth-to-space does not support ONNX dynamic shapes).

FP16/INT8 are not recommended: the model is only 6 MB and bottlenecked by memory bandwidth rather than compute.

## C++ Build

```bash
mkdir build && cd build
cmake .. && make -j
```

### EuRoC Dataset

```bash
# Download (Machine Hall 01 example)
wget http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_01_easy/MH_01_easy.zip
unzip MH_01_easy.zip

# Build TRT engine at EuRoC resolution (default xfeat.onnx is 480×736, matches EuRoC crop)
python3 tool/export_trt_fp32.py --onnx weights/xfeat.onnx \
    --height 480 --width 736 --output weights/xfeat_fp32.trt

# Run frame-to-frame matching pipeline
cd build
cmake ..
make -j
./test_pipeline ../MH_01_easy/mav0/cam0/data ../weights/xfeat_euroc_fp32.trt
```

`test_pipeline` reads all images in the EuRoC `cam0/data` directory, extracts XFeat features frame-by-frame, performs brute-force matching between consecutive frames, and outputs visualization images with per-frame timing.

### Other Tests

```bash
./build/test_xfeat_trt <img> [onnx] [engine] [py_output]    # single-image inference, validates against PyTorch
./build/test_matching <img1> <img2> [onnx] [engine]         # two-image matching
```

## Python Tools

| Script | Purpose |
|--------|---------|
| `tool/xfeat_onnx_export.py` | PyTorch → ONNX export |
| `tool/export_trt_fp32.py` | ONNX → TRT engine (FP32/FP16/INT8) |
| `tool/eval_megadepth.py` | MegaDepth-1500 relative pose evaluation |
| `tool/trt_inference.py` | TRT inference wrapper |
| `tool/prepost.py` | Python pre/post-processing |
| `tool/timer.py` | Timing utility |

## License

This project is based on [XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024) and follows its original license.

> 中文说明见 [README_CN.md](README_CN.md)
