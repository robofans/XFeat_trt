#!/usr/bin/env python3
"""
MegaDepth-1500 相对姿态估计基准测试。

评估流程 (与 accelerated_features 一致):
  1. 加载 MegaDepth-1500 数据集 (1500对图像，resize到max_dim=1200 & 32对齐)
  2. 每对图像: 提取特征 → MNN匹配 → poselib 估计本质矩阵 → 计算 R/t 误差
  3. 汇总: AUC @ 5°/10°/20° 和 mAcc @ 5°/10°/20°

用法:
  # PyTorch 后端 (标准)
  python3 tool/eval_megadepth.py --dataset-dir data/Mega1500

  # 指定 RANSAC 阈值
  python3 tool/eval_megadepth.py --dataset-dir data/Mega1500 --ransac-thr 2.5
"""

import argparse
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# 添加 accelerated_features 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'accelerated_features'))

np.set_printoptions(suppress=True)


# ==============================================================================
# Dataset
# ==============================================================================

class MegaDepth1500(Dataset):
    """MegaDepth-1500 数据加载器，与 accelerated_features 完全一致。"""

    def __init__(self, json_file, root_dir):
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        self.root_dir = root_dir
        if not os.path.isdir(self.root_dir):
            raise RuntimeError(
                f"Dataset {self.root_dir} does not exist!\n"
                f"  Download: python3 -m modules.dataset.download --megadepth-1500 --download_dir <dir>"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = copy.deepcopy(self.data[idx])

        h1, w1 = data['size0_hw']
        h2, w2 = data['size1_hw']

        img0 = cv2.resize(cv2.imread(f"{self.root_dir}/{data['pair_names'][0]}"), (w1, h1))
        img1 = cv2.resize(cv2.imread(f"{self.root_dir}/{data['pair_names'][1]}"), (w2, h2))

        data['image0'] = torch.tensor(img0.astype(np.float32) / 255).permute(2, 0, 1)
        data['image1'] = torch.tensor(img1.astype(np.float32) / 255).permute(2, 0, 1)

        for k, v in data.items():
            if k not in ('dataset_name', 'scene_id', 'pair_id', 'pair_names',
                         'size0_hw', 'size1_hw', 'image0', 'image1'):
                data[k] = torch.tensor(np.array(v, dtype=np.float32))

        return data


# ==============================================================================
# 姿态评估
# ==============================================================================

def relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0):
    """计算相对姿态误差 (度)。"""
    t_gt = T_0to1[:3, 3]
    n = np.linalg.norm(t) * np.linalg.norm(t_gt)
    t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / n, -1.0, 1.0)))
    t_err = np.minimum(t_err, 180 - t_err)
    if np.linalg.norm(t_gt) < ignore_gt_t_thr:
        t_err = 0

    R_gt = T_0to1[:3, :3]
    cos = (np.trace(np.dot(R.T, R_gt)) - 1) / 2
    cos = np.clip(cos, -1.0, 1.0)
    R_err = np.rad2deg(np.abs(np.arccos(cos)))

    return t_err, R_err


def intrinsics_to_camera(K):
    px, py = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    return {
        "model": "PINHOLE",
        "width": int(2 * px),
        "height": int(2 * py),
        "params": [fx, fy, px, py],
    }


def estimate_pose(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    """用 poselib 估计相对姿态。"""
    import poselib
    M, info = poselib.estimate_relative_pose(
        kpts0, kpts1,
        intrinsics_to_camera(K0),
        intrinsics_to_camera(K1),
        {"max_epipolar_error": thresh,
         "success_prob": conf,
         "min_iterations": 20,
         "max_iterations": 1_000},
    )
    inl = np.array(info["inliers"])
    return (M.R, M.t, inl), (kpts0, kpts1)


def compute_pose_error(pair):
    """对单个 pair 计算姿态误差。"""
    pixel_thr = pair.get('ransac_thr', 1.0)
    conf = 0.99999
    pair.update({'R_err': np.inf, 't_err': np.inf, 'inliers': []})

    pts0 = pair['pts0']
    pts1 = pair['pts1']
    K0 = pair['K0'].cpu().numpy()[0]
    K1 = pair['K1'].cpu().numpy()[0]
    T_0to1 = pair['T_0to1'].cpu().numpy()[0]

    ret, _ = estimate_pose(pts0, pts1, K0, K1, pixel_thr, conf=conf)

    if ret is not None:
        R, t, inliers = ret
        t_err, R_err = relative_pose_error(T_0to1, R, t)
        pair['R_err'] = R_err
        pair['t_err'] = t_err


# ==============================================================================
# 指标汇总
# ==============================================================================

def error_auc(errors, thresholds=[5, 10, 20]):
    """计算姿态误差的 AUC。"""
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))
    aucs = []
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index - 1]]
        x = errors[:last_index] + [thr]
        aucs.append(np.trapz(y, x) / thr)
    return {f'auc@{t}': auc for t, auc in zip(thresholds, aucs)}


def compute_maa(pairs, thresholds=[5, 10, 20]):
    """汇总并打印所有指标。"""
    print(f"\n{'='*60}")
    print(f"Results on {len(pairs)} pairs")
    print(f"{'='*60}")

    errors = []
    for p in pairs:
        errors.append(max(p['t_err'], p['R_err']))

    d_err_auc = error_auc(errors, thresholds)
    print("\nAUC (%):")
    for k, v in d_err_auc.items():
        print(f"  {k}: {v * 100:.1f}")

    errors = np.array(errors)
    print("\nPrecision (%):")
    for t in thresholds:
        acc = (errors <= t).sum() / len(errors)
        print(f"  mAcc@{t}°: {acc * 100:.1f}")

    return d_err_auc


# ==============================================================================
# 主流程
# ==============================================================================

def tensor2bgr(t):
    return (t.cpu()[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


@torch.inference_mode()
def run_benchmark(matcher_fn, loader, ransac_thr=2.5, max_pairs=None):
    import tqdm

    total = max_pairs or len(loader)
    pairs = []
    for i, d in enumerate(tqdm.tqdm(loader, desc="Evaluating", total=total)):
        if max_pairs and i >= max_pairs:
            break

        src_pts, dst_pts = matcher_fn(tensor2bgr(d['image0']),
                                      tensor2bgr(d['image1']))

        del d['image0'], d['image1']

        src_pts = src_pts * d['scale0'].numpy()
        dst_pts = dst_pts * d['scale1'].numpy()

        d.update({"pts0": src_pts, "pts1": dst_pts, 'ransac_thr': ransac_thr})
        compute_pose_error(d)
        pairs.append(d)

    compute_maa(pairs)
    return pairs


def run_megadepth_eval(dataset_dir, matcher='xfeat', ransac_thr=2.5, top_k=4096,
                      trt_engine=None, trt_height=480, trt_width=736,
                      trt_max_height=1216, trt_max_width=1216,
                      max_pairs=None):
    """
    MegaDepth-1500 eval entry point.

    Args:
        dataset_dir:   dataset root (contains megadepth_test_1500/)
        matcher:       'xfeat', 'xfeat-star', or 'trt'
        ransac_thr:    RANSAC pixel threshold
        top_k:         max keypoints per image
        trt_engine:    TRT engine path (required for matcher='trt')
        trt_height:    TRT engine input height (fixed-shape engine)
        trt_width:     TRT engine input width (fixed-shape engine)
        trt_max_height: max input H for dynamic engine
        trt_max_width:  max input W for dynamic engine
        max_pairs:     max pairs to eval (None=all)

    Returns:
        list of match result dicts
    """
    json_file = os.path.join(os.path.dirname(__file__), '..',
                             'accelerated_features', 'assets',
                             'megadepth_1500.json')
    root_dir = os.path.join(dataset_dir, 'megadepth_test_1500')

    dataset = MegaDepth1500(json_file=json_file, root_dir=root_dir)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    if matcher == 'xfeat':
        from modules.xfeat import XFeat
        print(f"Running XFeat benchmark (max_pairs={max_pairs or 'all'})...")
        xfeat = XFeat(top_k=top_k)
        result = run_benchmark(matcher_fn=xfeat.match_xfeat, loader=loader,
                               ransac_thr=ransac_thr, max_pairs=max_pairs)
    elif matcher == 'xfeat-star':
        from modules.xfeat import XFeat
        print("Running XFeat* benchmark...")
        xfeat = XFeat(top_k=10000)
        result = run_benchmark(matcher_fn=xfeat.match_xfeat_star, loader=loader,
                               ransac_thr=ransac_thr, max_pairs=max_pairs)
    elif matcher == 'trt':
        from trt_inference import make_trt_matcher
        print(f"Running TRT benchmark (engine: {trt_engine}, max_pairs={max_pairs or 'all'})...")
        print(f"  Engine size: {trt_max_height}x{trt_max_width}")
        match_fn, timer = make_trt_matcher(trt_engine, trt_max_height, trt_max_width,
                                           top_k=top_k)
        result = run_benchmark(matcher_fn=match_fn, loader=loader,
                               ransac_thr=ransac_thr, max_pairs=max_pairs)
        timer.print()
    else:
        raise ValueError(f"Unknown matcher: {matcher}")

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='MegaDepth-1500 Relative Pose Benchmark')
    parser.add_argument('--dataset-dir', type=str, required=True,
                        help='Path to MegaDepth dataset root '
                             '(e.g. data/Mega1500)')
    parser.add_argument('--matcher', type=str,
                        choices=['xfeat', 'xfeat-star', 'trt'], default='xfeat',
                        help='Matcher to use (xfeat, xfeat-star, or trt)')
    parser.add_argument('--ransac-thr', type=float, default=2.5,
                        help='RANSAC threshold in pixels (default: 2.5)')
    parser.add_argument('--top-k', type=int, default=4096,
                        help='Max keypoints per image (default: 4096)')
    parser.add_argument('--trt-engine', type=str,
                        default='../weights/xfeat_fp32.trt',
                        help='TRT engine path for trt matcher')
    parser.add_argument('--trt-height', type=int, default=480,
                        help='TRT engine input height (fixed-shape engine)')
    parser.add_argument('--trt-width', type=int, default=736,
                        help='TRT engine input width (fixed-shape engine)')
    parser.add_argument('--trt-max-height', type=int, default=1216,
                        help='Max input height for dynamic TRT engine')
    parser.add_argument('--trt-max-width', type=int, default=1216,
                        help='Max input width for dynamic TRT engine')
    parser.add_argument('--max-pairs', type=int, default=None,
                        help='Max pairs to evaluate (default: all 1500)')
    args = parser.parse_args()

    run_megadepth_eval(args.dataset_dir, args.matcher, args.ransac_thr, args.top_k,
                      trt_engine=args.trt_engine,
                      trt_height=args.trt_height,
                      trt_width=args.trt_width,
                      trt_max_height=args.trt_max_height,
                      trt_max_width=args.trt_max_width,
                      max_pairs=args.max_pairs)
