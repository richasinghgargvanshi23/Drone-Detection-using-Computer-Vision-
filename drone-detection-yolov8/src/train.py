"""
train.py
Fine-tune a YOLOv8 model on a drone-detection dataset.

Usage:
    python src/train.py --data data/data.yaml --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16
"""

import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on drone detection dataset")
    parser.add_argument("--data", type=str, default="data/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="Base model to fine-tune: yolov8n.pt (fast) / yolov8s.pt / yolov8m.pt / yolov8l.pt")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--name", type=str, default="drone_yolov8", help="Run name (saved under runs/detect/<name>)")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (epochs)")
    parser.add_argument("--device", type=str, default="", help="cuda device, e.g. '0' or 'cpu' (default: auto)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        patience=args.patience,
        device=args.device if args.device else None,
        resume=args.resume,
        plots=True,          # saves training curves, confusion matrix, PR curve etc.
        save=True,
        val=True,
    )

    print("\n✅ Training complete.")
    print(f"Best weights saved at: runs/detect/{args.name}/weights/best.pt")
    print("Run evaluation with: python src/evaluate.py --weights "
          f"runs/detect/{args.name}/weights/best.pt --data {args.data}")


if __name__ == "__main__":
    main()
