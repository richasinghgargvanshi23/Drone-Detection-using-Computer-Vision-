"""
detect_video.py
Run drone detection on a video file, save an annotated output video.

Usage:
    python src/detect_video.py --weights runs/detect/drone_yolov8/weights/best.pt --source path/to/video.mp4
"""

import os
import argparse

import cv2
from ultralytics import YOLO
from tqdm import tqdm

from utils import draw_detections, FPSCounter


def parse_args():
    parser = argparse.ArgumentParser(description="Detect drones in a video file")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLOv8 weights (.pt)")
    parser.add_argument("--source", type=str, required=True, help="Path to input video file")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory to save annotated video")
    parser.add_argument("--alert", action="store_true", help="Log detections to outputs/detections_log.csv")
    parser.add_argument("--show", action="store_true", help="Display live preview while processing")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = os.path.join(args.out_dir, f"detected_{os.path.basename(args.source)}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    fps_counter = FPSCounter()
    source_name = os.path.basename(args.source)

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Processing video")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=args.conf, verbose=False)[0]
        annotated = draw_detections(frame, results, conf_threshold=args.conf,
                                     alert=args.alert, source=source_name)

        current_fps = fps_counter.tick()
        cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        writer.write(annotated)

        if args.show:
            cv2.imshow("Drone Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"✅ Saved annotated video to {out_path}")


if __name__ == "__main__":
    main()
