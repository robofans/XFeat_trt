#!/usr/bin/env python3
"""
XFeat ONNX 导出脚本
简单导出 XFeat 模型为 ONNX 格式
"""

import sys
import os

# 添加 accelerated_features 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'accelerated_features'))

import torch
import torch.onnx
from modules.model import XFeatModel

def export_xfeat_to_onnx(
    weights_path='../accelerated_features/weights/xfeat.pt',
    output_path='xfeat.onnx',
    input_height=480,
    input_width=640,
    opset_version=11
):
    """
    导出 XFeat 模型为 ONNX 格式
    
    参数:
        weights_path: 模型权重文件路径
        output_path: 输出的 ONNX 文件路径
        input_height: 输入图像高度 (必须是32的倍数)
        input_width: 输入图像宽度 (必须是32的倍数)
        opset_version: ONNX opset 版本
    """
    
    # 确保输入尺寸是32的倍数
    assert input_height % 32 == 0, "输入高度必须是32的倍数"
    assert input_width % 32 == 0, "输入宽度必须是32的倍数"
    
    print(f"正在加载 XFeat 模型...")
    
    # 创建模型
    model = XFeatModel()
    
    # 加载权重
    if os.path.exists(weights_path):
        print(f"从 {weights_path} 加载权重")
        state_dict = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state_dict)
    else:
        print(f"警告: 权重文件 {weights_path} 不存在，使用随机初始化的权重")
    
    # 设置为评估模式
    model.eval()
    
    # 创建示例输入 (batch_size=1, channels=1, height, width)
    dummy_input = torch.randn(1, 1, input_height, input_width)
    
    print(f"输入形状: {dummy_input.shape}")
    print(f"正在导出 ONNX 模型到 {output_path}...")
    
    # 导出为 ONNX
    torch.onnx.export(
        model,                          # 模型
        dummy_input,                    # 示例输入
        output_path,                    # 输出文件路径
        export_params=True,             # 导出参数
        opset_version=opset_version,    # ONNX opset 版本
        do_constant_folding=True,       # 常量折叠优化
        input_names=['input'],          # 输入名称
        output_names=['feats', 'keypoints', 'heatmap'],  # 输出名称
        dynamic_axes={
            'input': {0: 'batch_size'},      # 动态 batch size
            'feats': {0: 'batch_size'},
            'keypoints': {0: 'batch_size'},
            'heatmap': {0: 'batch_size'}
        }
    )
    
    print(f"✓ 成功导出 ONNX 模型到 {output_path}")
    
    # 验证导出的模型
    print("\n正在验证 ONNX 模型...")
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX 模型验证通过")
    
    # 打印模型信息
    print("\n模型输出信息:")
    print(f"  - feats: 特征图 (B, 64, H/8, W/8)")
    print(f"  - keypoints: 关键点 logits (B, 65, H/8, W/8)")
    print(f"  - heatmap: 可靠性热图 (B, 1, H/8, W/8)")
    
    return output_path

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='导出 XFeat 模型为 ONNX 格式')
    parser.add_argument('--weights', type=str, 
                       default='../accelerated_features/weights/xfeat.pt',
                       help='模型权重文件路径')
    parser.add_argument('--output', type=str, 
                       default='xfeat.onnx',
                       help='输出 ONNX 文件路径')
    parser.add_argument('--height', type=int, 
                       default=480,
                       help='输入图像高度 (必须是32的倍数)')
    parser.add_argument('--width', type=int, 
                       default=736,
                       help='输入图像宽度 (必须是32的倍数)')
    parser.add_argument('--opset', type=int, 
                       default=11,
                       help='ONNX opset 版本')
    
    args = parser.parse_args()
    
    try:
        export_xfeat_to_onnx(
            weights_path=args.weights,
            output_path=args.output,
            input_height=args.height,
            input_width=args.width,
            opset_version=args.opset
        )
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()