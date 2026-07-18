"""
webcam_detect.py
Real-time drone detection from a webcam, USB camera, or RTSP/CCTV stream.

Usage:
    # Local webcam (device 0)
    python src/webcam_detect.py --weights runs/detect/drone_yolov8/weights/best.pt --source 0

    # RTSP camera / CCTV stream
    python src/webcam_detect.py --weights runs/detect/drone_yolov8/weights/best.pt --source rtsp://<ip>/stream

Press 'q' to quit the live window.
"""

import os
import argparse

import cv2
from ultralytics import YOLO

from utils import draw_detections, FPSCounter


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time drone detection from webcam/RTSP stream")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLOv8 weights (.pt)")
    parser.add_argument("--source", type=str, default="0",
                         help="Camera index (e.g. 0) or RTSP/HTTP stream URL")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--alert", action="store_true", default=True,
                         help="Log detections to outputs/detections_log.csv (default: on for live monitoring)")
    parser.add_argument("--record", action="store_true", help="Save the live session to outputs/live_recording.mp4")
    parser.add_argument("--out-dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Allow numeric camera index or a stream URL
    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    writer = None
    if args.record:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(os.path.join(args.out_dir, "live_recording.mp4"), fourcc, 20, (width, height))

    fps_counter = FPSCounter()
    source_label = f"camera_{args.source}"

    print("🎥 Starting live drone detection. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Frame grab failed — stream may have ended or disconnected.")
                break

            results = model(frame, conf=args.conf, verbose=False)[0]
            annotated = draw_detections(frame, results, conf_threshold=args.conf,
                                         alert=args.alert, source=source_label)

            current_fps = fps_counter.tick()
            cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if writer is not None:
                writer.write(annotated)

            cv2.imshow("Drone Detection - Live", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print("🛑 Stopped live detection.")


if __name__ == "__main__":
    main()
