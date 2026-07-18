"""
detect_image.py
Run drone detection on a single image and save the annotated result.

Usage:
    python src/detect_image.py --weights runs/detect/drone_yolov8/weights/best.pt --source path/to/image.jpg
"""

import os
import argparse

import cv2
from ultralytics import YOLO

from utils import draw_detections


def parse_args():
    parser = argparse.ArgumentParser(description="Detect drones in a single image")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLOv8 weights (.pt)")
    parser.add_argument("--source", type=str, required=True, help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory to save annotated image")
    parser.add_argument("--alert", action="store_true", help="Log detections to outputs/detections_log.csv")
    parser.add_argument("--show", action="store_true", help="Display the result in a window")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = YOLO(args.weights)

    frame = cv2.imread(args.source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.source}")

    results = model(frame, conf=args.conf)[0]
    annotated = draw_detections(frame, results, conf_threshold=args.conf,
                                 alert=args.alert, source=os.path.basename(args.source))

    out_path = os.path.join(args.out_dir, f"detected_{os.path.basename(args.source)}")
    cv2.imwrite(out_path, annotated)
    print(f"✅ Saved annotated image to {out_path}")

    num_detections = 0 if results.boxes is None else len(results.boxes)
    print(f"Detections above conf={args.conf}: {num_detections}")

    if args.show:
        cv2.imshow("Drone Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
