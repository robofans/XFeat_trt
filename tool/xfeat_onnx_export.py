#!/usr/bin/env python3
"""
XFeat ONNX export script.

Usage:
    # Fixed H/W (original behavior)
    python3 tool/xfeat_onnx_export.py --height 480 --width 736

    # Dynamic H/W (for variable-size inference)
    python3 tool/xfeat_onnx_export.py --height 480 --width 736 --dynamic-hw
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'accelerated_features'))

import torch
import torch.onnx
from modules.model import XFeatModel

def export_xfeat_to_onnx(
    weights_path='../accelerated_features/weights/xfeat.pt',
    output_path='xfeat.onnx',
    input_height=480,
    input_width=640,
    opset_version=11,
    dynamic_hw=False,
):
    """
    Export XFeat model to ONNX format.

    Args:
        weights_path: model weights file path
        output_path:  output ONNX file path
        input_height: sample input height (multiple of 32)
        input_width:  sample input width (multiple of 32)
        opset_version: ONNX opset version
        dynamic_hw:   if True, mark H and W as dynamic axes
    """

    assert input_height % 32 == 0, "input height must be multiple of 32"
    assert input_width % 32 == 0, "input width must be multiple of 32"

    print("Loading XFeat model...")

    model = XFeatModel()

    if os.path.exists(weights_path):
        print(f"Loading weights from {weights_path}")
        state_dict = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: weights file {weights_path} not found, using random init")

    model.eval()

    dummy_input = torch.randn(1, 1, input_height, input_width)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Exporting ONNX to {output_path}...")

    dynamic_axes = {
        'input': {0: 'batch_size'},
        'feats': {0: 'batch_size'},
        'keypoints': {0: 'batch_size'},
        'heatmap': {0: 'batch_size'},
    }
    if dynamic_hw:
        dynamic_axes['input'].update({2: 'height', 3: 'width'})
        dynamic_axes['feats'].update({2: 'feat_height', 3: 'feat_width'})
        dynamic_axes['keypoints'].update({2: 'kp_height', 3: 'kp_width'})
        dynamic_axes['heatmap'].update({2: 'hm_height', 3: 'hm_width'})
        print("  H/W axes marked as dynamic")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['feats', 'keypoints', 'heatmap'],
        dynamic_axes=dynamic_axes,
    )

    print(f"ONNX export done: {output_path}")

    print("\nVerifying ONNX model...")
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model verified")

    print("\nModel I/O:")
    for inp in onnx_model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"  input {inp.name}: {shape}")
    for out in onnx_model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"  output {out.name}: {shape}")

    return output_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Export XFeat model to ONNX')
    parser.add_argument('--weights', type=str,
                       default='../accelerated_features/weights/xfeat.pt',
                       help='Model weights file path')
    parser.add_argument('--output', type=str,
                       default='xfeat.onnx',
                       help='Output ONNX file path')
    parser.add_argument('--height', type=int,
                       default=480,
                       help='Input height (multiple of 32)')
    parser.add_argument('--width', type=int,
                       default=736,
                       help='Input width (multiple of 32)')
    parser.add_argument('--opset', type=int,
                       default=11,
                       help='ONNX opset version')
    parser.add_argument('--dynamic-hw', action='store_true',
                       help='Mark H and W as dynamic axes for variable-size input')

    args = parser.parse_args()

    try:
        export_xfeat_to_onnx(
            weights_path=args.weights,
            output_path=args.output,
            input_height=args.height,
            input_width=args.width,
            opset_version=args.opset,
            dynamic_hw=args.dynamic_hw,
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
