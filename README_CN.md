# XFeat TensorRT

[XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024) 的 NVIDIA TensorRT 加速推理管线，面向实时 SLAM / 视觉里程计。

## 依赖

- TensorRT 8.6+
- CUDA 11.x+
- cuDNN 8.x+
- OpenCV 4.x+
- PyTorch（仅导出 ONNX / 评测）

## 克隆

```bash
git clone --recursive https://github.com/robofans/XFeat_trt.git
```

> `accelerated_features/` 是上游 XFeat 的 git submodule。如果子模块克隆失败（如网络问题），可从本地拷贝或单独下载。

### 下载预训练权重

```bash
# 创建被 gitignore 忽略的目录（全新克隆时不存在）
mkdir -p weights
# xfeat.pt 应由子模块提供。如缺失（如克隆失败）：
cp accelerated_features/weights/xfeat.pt accelerated_features/weights/

```

## 管线

1. **预处理** — 中心裁剪至 32 对齐 → 均值灰度化 → 归一化 [0,1]
2. **推理** — TRT 引擎输入 `(1,1,H,W)`，输出 M1/K1/H1（分辨率 H/8×W/8）
3. **后处理** — Softmax → Depth-to-Space → NMS → Top-K → 双三次插值 → L2 归一化
4. **匹配** — 互最近邻 (MNN) + 余弦相似度阈值

## 快速开始

### 导出 ONNX

```bash
python3 tool/xfeat_onnx_export.py \
    --height 1184 --width 1184 \
    --output weights/xfeat_1184.onnx \
    --weights accelerated_features/weights/xfeat.pt
```

### 构建 TRT 引擎

```bash
# FP32（推荐）
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 \
    --output weights/xfeat_1184_fp32.trt

# FP16
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 --fp16 \
    --output weights/xfeat_1184_fp16.trt

# INT8（需校准数据）
python3 tool/export_trt_fp32.py \
    --onnx weights/xfeat_1184.onnx \
    --height 1184 --width 1184 --int8 \
    --calib-dataset-dir data/Mega1500 \
    --output weights/xfeat_1184_int8.trt
```

### 评测

```bash
# PyTorch 基线
python3 tool/eval_megadepth.py --dataset-dir data/Mega1500 --matcher xfeat

# TRT
python3 tool/eval_megadepth.py --dataset-dir data/Mega1500 \
    --matcher trt --trt-engine weights/xfeat_1184_fp32.trt \
    --trt-max-height 1184 --trt-max-width 1184
```

## 精度 (MegaDepth-1500, 500 对)

| 精度 | AUC@5 | AUC@10 | AUC@20 | 大小 | 耗时 |
|------|-------|--------|--------|------|------|
| PyTorch | 49.5 | 62.8 | 73.2 | - | - |
| TRT FP32 | **48.5** | **61.4** | **72.0** | 6.3 MB | 16.7 ms |
| TRT FP16 | 46.4 | 60.7 | 72.1 | 3.1 MB | 16.1 ms |
| TRT INT8 | 45.9 | 59.7 | 71.0 | 2.7 MB | 16.6 ms |

TRT FP32 与 PyTorch 差距仅 1.0 点 AUC@5。剩余差距来自 padding 区域对 InstanceNorm 的影响（XFeat 的 Unfold depth-to-space 不支持 ONNX 动态形状）。

FP16/INT8 不推荐：模型仅 6MB，瓶颈在内存带宽而非算力。

## C++ 构建

```bash
mkdir build && cd build
cmake .. && make -j
```

### EuRoC 数据集

```bash
# 下载（以 Machine Hall 01 为例）
wget http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_01_easy/MH_01_easy.zip
unzip MH_01_easy.zip

# 构建 EuRoC 尺寸的 TRT 引擎（默认 xfeat.onnx 即 480×736，与 EuRoC 裁剪尺寸一致）
python3 tool/export_trt_fp32.py --onnx weights/xfeat.onnx \
    --height 480 --width 736 --output weights/xfeat_fp32.trt

# 运行帧间匹配管线
cd build
cmake ..
make -j
./test_pipeline ../MH_01_easy/mav0/cam0/data ../weights/xfeat_euroc_fp32.trt
```

`test_pipeline` 读取 EuRoC `cam0/data` 目录中所有图像，逐帧提取 XFeat 特征并进行帧间暴力匹配，输出匹配可视化图和每帧耗时统计。

### 其他测试

```bash
./build/test_xfeat_trt <img> [onnx] [engine] [py_output]    # 单图推理，与 PyTorch 输出对比
./build/test_matching <img1> <img2> [onnx] [engine]         # 双图匹配
```

## Python 工具

| 脚本 | 用途 |
|------|------|
| `tool/xfeat_onnx_export.py` | PyTorch → ONNX 导出 |
| `tool/export_trt_fp32.py` | ONNX → TRT 引擎构建 (FP32/FP16/INT8) |
| `tool/eval_megadepth.py` | MegaDepth-1500 相对姿态估计评测 |
| `tool/trt_inference.py` | TRT 推理封装 |
| `tool/prepost.py` | Python 前后处理 |
| `tool/timer.py` | 计时工具 |

## 许可

本项目基于 [XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024)，遵循其原始许可协议。
