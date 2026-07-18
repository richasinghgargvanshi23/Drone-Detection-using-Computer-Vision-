"""
export_model.py
Export a trained YOLOv8 drone-detection model to a deployment-friendly format.

Usage:
    python src/export_model.py --weights runs/detect/drone_yolov8/weights/best.pt --format onnx
"""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export trained YOLOv8 model for deployment")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--format", type=str, default="onnx",
                         choices=["onnx", "torchscript", "engine", "tflite", "coreml"],
                         help="Export format. 'engine' = TensorRT (needs NVIDIA GPU + TensorRT installed).")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="Export with FP16 precision (faster, smaller)")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)
    exported_path = model.export(format=args.format, imgsz=args.imgsz, half=args.half)

    print(f"✅ Model exported to: {exported_path}")
    print("This format is suitable for deployment on edge devices "
          "(Jetson Nano/Xavier, Raspberry Pi, mobile) for field surveillance units.")


if __name__ == "__main__":
    main()
