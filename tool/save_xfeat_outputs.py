#!/usr/bin/env python3
"""
保存 XFeat 网络输出用于 CUDA PostProcessorTrt 端到端测试
只保存测试必需的数据: M1, K1, H1, preprocess_info, mkpts_topk, scores_topk, feats_topk
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'accelerated_features'))

import numpy as np
import torch
import cv2
from modules.xfeat import XFeat
from modules.interpolator import InterpolateSparse2d
import torch.nn.functional as F

def save_xfeat_outputs(image_path, output_dir='outputs', top_k=4096, detection_threshold=0.05):
    """
    运行 XFeat 并保存端到端测试必需的数据
    
    参数:
        image_path: 输入图像路径
        output_dir: 输出目录
        top_k: 保留的关键点数量
        detection_threshold: 检测阈值
    """
    
    print(f"=== 保存 XFeat 端到端测试数据 ===")
    print(f"图像: {image_path}")
    print(f"输出目录: {output_dir}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 转为RGB并归一化到 [0, 1]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)  # 添加 batch 维度
    
    print(f"\n原始图像尺寸: {img.shape}")
    
    # 创建 XFeat 模型
    xfeat = XFeat(top_k=top_k, detection_threshold=detection_threshold)
    
    # 预处理 - 使用中心裁剪(和CUDA一致)
    H, W = img_tensor.shape[-2:]
    _H1, _W1 = (H // 32) * 32, (W // 32) * 32
    begin_h = (H - _H1) // 2
    begin_w = (W - _W1) // 2
    
    # 中心裁剪
    x = img_tensor[:, :, begin_h:begin_h+_H1, begin_w:begin_w+_W1]
    x = x.to(xfeat.dev).float()
    B, _, _, _ = x.shape
    
    print(f"原始图像尺寸: {H}x{W}")
    print(f"裁剪后尺寸: {_H1}x{_W1}")
    print(f"裁剪偏移: begin_h={begin_h}, begin_w={begin_w}")
    
    # 前向传播获取网络输出
    print(f"\n运行 XFeat 网络...")
    with torch.inference_mode():
        M1, K1, H1 = xfeat.net(x)
        M1_normalized = F.normalize(M1, dim=1)
        
        # 转换 logits 到 heatmap
        K1h = xfeat.get_kpts_heatmap(K1)
        
        # NMS 提取关键点
        mkpts = xfeat.NMS(K1h, threshold=detection_threshold, kernel_size=5)
        
        # 计算可靠性分数
        _nearest = InterpolateSparse2d('nearest')
        _bilinear = InterpolateSparse2d('bilinear')
        scores = (_nearest(K1h, mkpts, _H1, _W1) * _bilinear(H1, mkpts, _H1, _W1)).squeeze(-1)
        scores[torch.all(mkpts == 0, dim=-1)] = -1
        
        # 选择 top-k 特征
        idxs = torch.argsort(-scores)
        mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
        mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
        mkpts_topk = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)
        scores_topk = torch.gather(scores, -1, idxs)[:, :top_k]
        
        # 插值描述子
        feats = xfeat.interpolator(M1_normalized, mkpts_topk, H=_H1, W=_W1)
        feats = F.normalize(feats, dim=-1)
        
        # 过滤有效关键点
        valid = scores_topk > 0
    
    num_valid = valid.sum().item()
    print(f"检测到 {num_valid} 个有效关键点")
    
    # 保存测试必需的数据
    print(f"\n保存测试数据到: {output_dir}/")
    
    # 1. M1 特征图 (64, H/8, W/8) - 保存未归一化的M1（与ONNX/TensorRT输出一致）
    m1_data = M1[0].cpu().numpy()
    m1_path = os.path.join(output_dir, 'm1.npy')
    np.save(m1_path, m1_data)
    print(f"  ✓ m1.npy: {m1_data.shape}")
    
    # 2. K1 关键点 logits (65, H/8, W/8)
    k1_data = K1[0].cpu().numpy()
    k1_path = os.path.join(output_dir, 'k1.npy')
    np.save(k1_path, k1_data)
    print(f"  ✓ k1.npy: {k1_data.shape}")
    
    # 3. H1 可靠度图 (1, H/8, W/8)
    h1_data = H1[0].cpu().numpy()
    h1_path = os.path.join(output_dir, 'h1.npy')
    np.save(h1_path, h1_data)
    print(f"  ✓ h1.npy: {h1_data.shape}")
    
    # 4. 预处理尺寸信息 (包含裁剪偏移)
    preprocess_info = np.array([H, W, _H1, _W1, begin_h, begin_w], dtype=np.int64)
    preprocess_info_path = os.path.join(output_dir, 'preprocess_info.npy')
    np.save(preprocess_info_path, preprocess_info)
    print(f"  ✓ preprocess_info.npy: {preprocess_info.shape} [H, W, _H, _W, begin_h, begin_w]")
    
    # 5. Top-K 关键点 (N, 2) - (row, col) 格式,映射回原始图像坐标
    mkpts_topk_data = mkpts_topk[0].cpu().numpy()  # (col, row) in cropped image
    mkpts_topk_data = mkpts_topk_data[:, [1, 0]].copy()  # 转换为 (row, col)
    
    # 加上偏移,映射回原始图像坐标
    mkpts_topk_data[:, 0] += begin_h  # row + begin_h
    mkpts_topk_data[:, 1] += begin_w  # col + begin_w
    
    mkpts_topk_path = os.path.join(output_dir, 'mkpts_topk.npy')
    np.save(mkpts_topk_path, mkpts_topk_data)
    print(f"  ✓ mkpts_topk.npy: {mkpts_topk_data.shape} (row, col) in original image")
    
    # 6. Top-K 分数 (N,)
    scores_topk_data = scores_topk[0].cpu().numpy()
    scores_topk_path = os.path.join(output_dir, 'scores_topk.npy')
    np.save(scores_topk_path, scores_topk_data)
    print(f"  ✓ scores_topk.npy: {scores_topk_data.shape}")
    
    # 7. Top-K 描述子 (N, 64)
    feats_topk_data = feats[0].cpu().numpy()
    feats_topk_data = np.ascontiguousarray(feats_topk_data)
    feats_topk_path = os.path.join(output_dir, 'feats_topk.npy')
    np.save(feats_topk_path, feats_topk_data)
    print(f"  ✓ feats_topk.npy: {feats_topk_data.shape}")
    
    print(f"\n✓ 测试数据保存完成!")
    print(f"\n使用方法:")
    print(f"  cd trt/build")
    print(f"  ./test_postprocessing {output_dir}")
    
    return output_dir

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='保存 XFeat 端到端测试数据')
    parser.add_argument('image', type=str, help='输入图像路径')
    parser.add_argument('--output', type=str, default='tool/outputs',
                       help='输出目录 (默认: tool/outputs)')
    parser.add_argument('--top-k', type=int, default=4096,
                       help='保留的关键点数量 (默认: 4096)')
    parser.add_argument('--threshold', type=float, default=0.05,
                       help='检测阈值 (默认: 0.05)')
    
    args = parser.parse_args()
    
    try:
        save_xfeat_outputs(
            args.image,
            args.output,
            args.top_k,
            args.threshold
        )
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()