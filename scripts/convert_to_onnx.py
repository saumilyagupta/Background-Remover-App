import argparse
import os
import torch
from scripts.model import UNet


class SigmoidUNet(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base_model(x)
        return torch.sigmoid(logits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='unet.pth', help='Path to PyTorch weights (.pth)')
    parser.add_argument('--out', type=str, default='static/model/unet.onnx', help='Output ONNX path')
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')
    parser.add_argument('--imgsz', type=int, default=256, help='Image size (assumes square)')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    device = torch.device('cpu')
    model = UNet(num_classes=1).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    wrapper = SigmoidUNet(model)
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)

    input_names = ["input"]
    output_names = ["output"]

    torch.onnx.export(
        wrapper,
        dummy,
        args.out,
        input_names=input_names,
        output_names=output_names,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    print(f"Exported ONNX model to {args.out}")


if __name__ == '__main__':
    main()
