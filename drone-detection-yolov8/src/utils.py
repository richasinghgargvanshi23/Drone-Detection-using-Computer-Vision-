"""
utils.py
Shared helper functions for the Drone Detection project:
 - drawing bounding boxes
 - logging detections to CSV
 - a simple alert hook
 - FPS counter
"""

import os
import csv
import time
from datetime import datetime

import cv2

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
LOG_FILE = os.path.join(LOG_DIR, "detections_log.csv")


def ensure_log_file():
    """Create the outputs dir and CSV log file (with header) if they don't exist."""
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "class_name", "confidence", "x1", "y1", "x2", "y2", "source"])


def trigger_alert(class_name: str, confidence: float, bbox, source: str = "unknown"):
    """
    Called whenever a drone is detected above the confidence threshold.

    Currently:
      - prints a console alert
      - appends a row to outputs/detections_log.csv

    Extend this function to:
      - send an email / SMS / webhook notification
      - trigger a GPIO relay / buzzer on Raspberry Pi / Jetson
      - push an event to a monitoring dashboard (e.g. via MQTT or REST API)
    """
    ensure_log_file()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    x1, y1, x2, y2 = bbox

    print(f"[ALERT] {timestamp} | {class_name.upper()} detected | "
          f"confidence={confidence:.2f} | bbox=({x1},{y1},{x2},{y2}) | source={source}")

    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, class_name, f"{confidence:.4f}", x1, y1, x2, y2, source])


def draw_detections(frame, results, conf_threshold: float = 0.4, alert: bool = False, source: str = "unknown"):
    """
    Draws YOLOv8 detection boxes/labels on a frame (in-place friendly, returns annotated frame).

    Args:
        frame: BGR image (numpy array) from OpenCV.
        results: a single Ultralytics `Results` object (results[0] from model(frame)).
        conf_threshold: minimum confidence to draw/alert on.
        alert: if True, calls trigger_alert() for every qualifying detection.
        source: string describing input source (filename, "webcam", RTSP url, etc.) for logging.
    """
    names = results.names
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        return frame

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = (0, 0, 255)  # red box for drone alerts
        label = f"{cls_name} {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if alert:
            trigger_alert(cls_name, conf, (x1, y1, x2, y2), source=source)

    return frame


class FPSCounter:
    """Simple rolling FPS counter for real-time detection loops."""

    def __init__(self, avg_frames: int = 30):
        self.avg_frames = avg_frames
        self.timestamps = []

    def tick(self) -> float:
        now = time.time()
        self.timestamps.append(now)
        if len(self.timestamps) > self.avg_frames:
            self.timestamps.pop(0)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def convert_to_yolo_format(annotation_path: str, output_dir: str):
    """
    Stub for converting non-YOLO annotations (e.g., Pascal VOC XML or COCO JSON)
    into YOLO .txt format. Implement based on the specific annotation format
    of the dataset you download (Roboflow's export tool does this automatically
    for most formats, so this is a fallback for manual conversion).
    """
    raise NotImplementedError(
        "Implement conversion logic based on your source annotation format "
        "(VOC XML / COCO JSON) — or use Roboflow's built-in export converter instead."
    )
