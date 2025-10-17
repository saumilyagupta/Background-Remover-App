import argparse
from onnxruntime.quantization import quantize_dynamic, QuantType


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=str, help='Source ONNX model path')
    parser.add_argument('dst', type=str, help='Destination quantized ONNX model path')
    args = parser.parse_args()

    print(f"Quantizing {args.src} -> {args.dst}")
    quantize_dynamic(
        model_input=args.src,
        model_output=args.dst,
        optimize_model=True,
        per_channel=False,
        reduce_range=True,
        weight_type=QuantType.QInt8,
    )
    print("Done.")


if __name__ == '__main__':
    main()
