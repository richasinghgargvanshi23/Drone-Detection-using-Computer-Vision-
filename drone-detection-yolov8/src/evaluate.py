"""
evaluate.py
Evaluate a trained YOLOv8 drone-detection model on the validation/test split.
Produces mAP@0.5, mAP@0.5:0.95, precision, recall, confusion matrix, and PR curves.

Usage:
    python src/evaluate.py --weights runs/detect/drone_yolov8/weights/best.pt --data data/data.yaml
"""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8 drone detection model")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"],
                         help="Which split to evaluate on")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for eval")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for NMS during eval")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,   # saves confusion matrix, PR curve, F1 curve to runs/detect/val*
    )

    print("\n📊 Evaluation Results")
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision:    {metrics.box.mp:.4f}")
    print(f"Recall:       {metrics.box.mr:.4f}")
    print("\nPlots (confusion matrix, PR curve, etc.) saved under runs/detect/val*/")


if __name__ == "__main__":
    main()
