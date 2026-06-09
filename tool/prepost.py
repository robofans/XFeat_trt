#!/usr/bin/env python3
"""
XFeat 预处理和后处理模块 (Python 实现，与 C++ CUDA 行为一致)

预处理:
  - 中心裁剪至 32 对齐尺寸
  - 灰度转换 (0.299R + 0.587G + 0.114B)
  - 归一化到 [0, 1]

后处理:
  - Softmax + Depth-to-Space → 全分辨率 heatmap
  - NMS 提取关键点
  - 可靠性分数计算
  - Top-K 筛选
  - 双三次插值提取描述子 + L2 归一化
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 预处理
# ==============================================================================

def preprocess_image(image_path, device='cpu'):
    """
    加载并预处理图像，与 C++ CUDA 行为一致。

    Args:
        image_path: 图像文件路径
        device:    torch device

    Returns:
        tensor:    (1, 1, H, W) 灰度张量，归一化到 [0, 1]
        info:      dict with keys: orig_h, orig_w, target_h, target_w,
                   begin_h, begin_w
    """
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    return preprocess_array(img, device)


def preprocess_array(img, device='cpu'):
    """
    对 numpy 数组 (H, W, 3) 做预处理。
    """
    import cv2
    orig_h, orig_w = img.shape[:2]

    # 1. 中心裁剪至 32 的倍数
    target_h = (orig_h // 32) * 32
    target_w = (orig_w // 32) * 32
    begin_h = (orig_h - target_h) // 2
    begin_w = (orig_w - target_w) // 2

    cropped = img[begin_h:begin_h + target_h, begin_w:begin_w + target_w]

    # 2. Grayscale: mean of BGR channels (matching XFeat forward)
    gray = cropped.mean(axis=2)

    # 3. 归一化到 [0, 1]
    gray = gray.astype(np.float32) / 255.0

    # 4. 转为 (1, 1, H, W) tensor
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(device)

    info = {
        'orig_h': orig_h, 'orig_w': orig_w,
        'target_h': target_h, 'target_w': target_w,
        'begin_h': begin_h, 'begin_w': begin_w,
    }
    return tensor, info


# ==============================================================================
# 后处理
# ==============================================================================

def get_kpts_heatmap(K1, softmax_temp=1.0):
    """
    K1: (B, 65, H/8, W/8) keypoint logits
    返回: (B, 1, H, W) 全分辨率 heatmap
    """
    # Softmax over channel dim
    scores = F.softmax(K1 * softmax_temp, dim=1)[:, :64]  # discard background
    B, _, H8, W8 = scores.shape  # H8 = H/8, W8 = W/8

    # Depth-to-space: (B, 64, H8, W8) → (B, 1, H8*8, W8*8)
    # 64 = 8*8, treat each channel as one subpixel position
    heatmap = scores.permute(0, 2, 3, 1).reshape(B, H8, W8, 8, 8)
    heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(B, 1, H8 * 8, W8 * 8)
    return heatmap


def nms(heatmap, threshold=0.05, kernel_size=5):
    """
    非极大值抑制。

    Args:
        heatmap:    (B, 1, H, W) heatmap tensor
        threshold:  检测阈值
        kernel_size: NMS 窗口大小

    Returns:
        (B, N, 2) tensor of (col, row) keypoint coordinates, zero-padded
    """
    B, _, H, W = heatmap.shape
    pad = kernel_size // 2
    local_max = F.max_pool2d(heatmap, kernel_size=kernel_size, stride=1, padding=pad)
    pos = (heatmap == local_max) & (heatmap > threshold)  # (B, 1, H, W)
    pos_batched = [k.nonzero()[..., 1:].flip(-1) for k in pos]  # list of (N_i, 2) in (col, row)

    pad_val = max([len(x) for x in pos_batched])
    result = torch.zeros((B, pad_val, 2), dtype=torch.long, device=heatmap.device)
    for b in range(len(pos_batched)):
        n = len(pos_batched[b])
        if n > 0:
            result[b, :n, :] = pos_batched[b]

    return result


class InterpolateSparse2d(nn.Module):
    """2D 稀疏位置的高效插值，与 XFeat 原始实现一致。"""
    def __init__(self, mode='bicubic'):
        super().__init__()
        self.mode = mode

    def normgrid(self, x, H, W):
        """归一化坐标到 [-1, 1]"""
        return 2.0 * (x / torch.tensor([W - 1, H - 1], device=x.device, dtype=x.dtype)) - 1.0

    def forward(self, x, pos, H, W):
        """
        Args:
            x:   (B, C, h, w) 特征图
            pos: (B, N, 2) 位置 (col, row)，在 (H, W) 坐标空间中
            H, W: pos 坐标空间的尺寸
        Returns:
            (B, N, C) 插值结果
        """
        grid = self.normgrid(pos, H, W).unsqueeze(-2).to(x.dtype)
        x = F.grid_sample(x, grid, mode=self.mode, align_corners=False)
        return x.permute(0, 2, 3, 1).squeeze(-2)


def postprocess(M1, K1, H1, target_h, target_w, top_k=4096,
                detection_threshold=0.05, nms_kernel_size=5):
    """
    完整的后处理管线，与 C++ PostProcessorTrt 一致。

    Args:
        M1:   (1, 64, H/8, W/8) 描述子特征图
        K1:   (1, 65, H/8, W/8) 关键点 logits
        H1:   (1,  1, H/8, W/8) 可靠性图
        target_h, target_w: 裁剪后图像尺寸
        top_k:             保留的最大关键点数
        detection_threshold: 检测阈值
        nms_kernel_size:    NMS 窗口大小

    Returns:
        dict with:
          'keypoints':   np.ndarray (N, 2) 原始图像坐标 (row, col)
          'scores':      np.ndarray (N,)   分数
          'descriptors': np.ndarray (N, 64) 描述子
          'num_keypoints': int
    """
    B, _, H8, W8 = M1.shape  # H8 = target_h/8, W8 = target_w/8

    # 1. L2-normalize M1
    M1_normalized = F.normalize(M1, dim=1)

    # 2. Keypoint heatmap from K1
    K1h = get_kpts_heatmap(K1)  # (B, 1, target_h, target_w)

    # 3. NMS
    mkpts = nms(K1h, threshold=detection_threshold, kernel_size=nms_kernel_size)  # (B, N, 2) in (col, row)

    # 4. Compute scores = nearest(K1h) * bilinear(H1)
    interp_nearest = InterpolateSparse2d('nearest')
    interp_bilinear = InterpolateSparse2d('bilinear')
    scores = (interp_nearest(K1h, mkpts.float(), target_h, target_w) *
              interp_bilinear(H1, mkpts.float(), target_h, target_w)).squeeze(-1)  # (B, N)
    scores[torch.all(mkpts == 0, dim=-1)] = -1

    # 5. Select top-K
    idxs = torch.argsort(-scores, dim=-1)  # descending
    mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
    mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
    mkpts_topk = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)  # (B, top_k, 2), (col, row)
    scores_topk = torch.gather(scores, -1, idxs)[:, :top_k]

    # 6. Interpolate descriptors at keypoint positions
    interp_bicubic = InterpolateSparse2d('bicubic')
    feats = interp_bicubic(M1_normalized, mkpts_topk.float(), target_h, target_w)  # (B, top_k, 64)
    feats = F.normalize(feats, dim=-1)

    # 7. Filter valid keypoints
    valid = scores_topk[0] > 0
    keypoints = mkpts_topk[0][valid]  # (col, row)
    scores_ = scores_topk[0][valid]
    descriptors = feats[0][valid]

    # Convert to (row, col) for consistency with C++ output
    keypoints_np = keypoints.cpu().numpy()[:, [1, 0]]  # (col, row) -> (row, col)

    return {
        'keypoints': np.ascontiguousarray(keypoints_np),
        'scores': np.ascontiguousarray(scores_.cpu().numpy()),
        'descriptors': np.ascontiguousarray(descriptors.cpu().numpy()),
        'num_keypoints': int(valid.sum().item()),
    }


# ==============================================================================
# 匹配
# ==============================================================================

def match_mnn(desc0, desc1, min_cossim=0.82):
    """
    互最近邻 (Mutual Nearest Neighbor) 匹配。

    Args:
        desc0: (N0, 64) 描述子
        desc1: (N1, 64) 描述子
        min_cossim: 余弦相似度阈值

    Returns:
        (idx0, idx1): 匹配的索引对
    """
    desc0 = torch.as_tensor(desc0)
    desc1 = torch.as_tensor(desc1)

    cossim = desc0 @ desc1.t()
    cossim_t = desc1 @ desc0.t()

    _, match12 = cossim.max(dim=1)
    _, match21 = cossim_t.max(dim=1)

    idx0 = torch.arange(len(match12), device=match12.device)
    mutual = match21[match12] == idx0

    if min_cossim > 0:
        cossim_max, _ = cossim.max(dim=1)
        good = cossim_max > min_cossim
        idx0 = idx0[mutual & good]
        idx1 = match12[mutual & good]
    else:
        idx0 = idx0[mutual]
        idx1 = match12[mutual]

    return idx0.cpu().numpy(), idx1.cpu().numpy()


# ==============================================================================
# 自测
# ==============================================================================

if __name__ == '__main__':
    import sys
    import cv2

    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <image_path>")
        sys.exit(1)

    # 加载 PyTorch XFeat 模型跑一遍，验证预处理+后处理
    sys.path.insert(0, '/home/xyt/software/hpc/XfeatSlam/xfeat_trt/accelerated_features')
    from modules.xfeat import XFeat

    xfeat = XFeat(top_k=4096, detection_threshold=0.05)

    image_path = sys.argv[1]

    # 预处理
    tensor, info = preprocess_image(image_path, device=xfeat.dev)
    print(f"Preprocess: orig={info['orig_w']}x{info['orig_h']} -> "
          f"target={info['target_w']}x{info['target_h']}, "
          f"crop_offset=({info['begin_h']},{info['begin_w']})")
    print(f"Input tensor: {tensor.shape}")

    # 网络前向
    with torch.inference_mode():
        M1, K1, H1 = xfeat.net(tensor.to(xfeat.dev))

    print(f"M1: {M1.shape}, K1: {K1.shape}, H1: {H1.shape}")

    # 后处理
    result = postprocess(M1, K1, H1, info['target_h'], info['target_w'],
                         top_k=4096, detection_threshold=0.05)

    print(f"Keypoints: {result['num_keypoints']}")
    print(f"Scores: {result['scores'].shape}")
    print(f"Descriptors: {result['descriptors'].shape}")

    # 可视化
    img = cv2.imread(image_path)
    for i in range(min(result['num_keypoints'], 500)):
        row = int(result['keypoints'][i, 0]) + info['begin_h']
        col = int(result['keypoints'][i, 1]) + info['begin_w']
        cv2.circle(img, (col, row), 2, (0, 255, 0), -1)

    out_path = 'prepost_test.png'
    cv2.imwrite(out_path, img)
    print(f"Visualization saved to {out_path}")
