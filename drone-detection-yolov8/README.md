# 🛰️ Drone Detection using Computer Vision (YOLOv8)

A real-time drone/UAV detection system built with **YOLOv8**, **OpenCV**, and **Python**, designed for surveillance and airspace-monitoring applications.

> Built as part of a computer vision internship project — detects drones in images, video files, and live webcam/CCTV feeds, with alerting hooks for restricted-airspace monitoring.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Objective

Detect and localize drones/UAVs in images and video streams using a fine-tuned YOLOv8 object detection model, enabling automated surveillance systems to flag unauthorized aerial vehicles in a monitored area.

---

## 🧠 Tech Stack

| Component | Tool |
|---|---|
| Object Detection Model | YOLOv8 (Ultralytics) |
| Image/Video Processing | OpenCV |
| Language | Python 3.9+ |
| Training/Inference | PyTorch (via Ultralytics) |
| Annotation Format | YOLO `.txt` (class, x_center, y_center, w, h) |
| Visualization | OpenCV, Matplotlib |

---

## 📁 Project Structure

```
drone-detection-yolov8/
├── data/
│   ├── data.yaml                 # Dataset config (paths + class names)
│   └── README.md                 # How to get/prepare the dataset
├── src/
│   ├── train.py                  # Train YOLOv8 on drone dataset
│   ├── detect_image.py           # Run inference on a single image
│   ├── detect_video.py           # Run inference on a video file
│   ├── webcam_detect.py          # Real-time detection via webcam/RTSP/CCTV
│   ├── evaluate.py               # Evaluate trained model (mAP, PR curves)
│   ├── export_model.py           # Export to ONNX/TensorRT/etc for deployment
│   └── utils.py                  # Shared helper functions (alerting, drawing, logging)
├── models/
│   └── README.md                 # Where trained weights go / download links
├── notebooks/
│   └── drone_detection_demo.ipynb
├── outputs/                      # Detection results get saved here
├── .github/workflows/ci.yml      # Basic CI (lint + smoke test)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🗃️ Dataset

This project is dataset-agnostic — it works with any YOLO-format drone dataset. Recommended public sources:

1. **Roboflow Universe – Drone Detection Datasets**
   https://universe.roboflow.com/search?q=drone%20detection
   (search "drone detection", several thousand-image labeled sets available in YOLOv8 format — download directly as a YOLOv8 export)

2. **Kaggle – Drone Detection Dataset**
   https://www.kaggle.com/datasets?search=drone+detection

3. **Anti-UAV Dataset (research-grade, thermal + RGB)**
   https://github.com/ZhaoJ9014/Anti-UAV

**Steps:**
1. Download a dataset in YOLOv8 format (images + label `.txt` files).
2. Place it as:
   ```
   data/
   ├── images/
   │   ├── train/
   │   ├── val/
   │   └── test/
   └── labels/
       ├── train/
       ├── val/
       └── test/
   ```
3. Update `data/data.yaml` with the correct paths (already templated — see file).

See `data/README.md` for detailed instructions.

---

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/drone-detection-yolov8.git
cd drone-detection-yolov8

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training

Fine-tune a pretrained YOLOv8 model on the drone dataset:

```bash
python src/train.py \
    --data data/data.yaml \
    --model yolov8n.pt \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --name drone_yolov8
```

- `yolov8n.pt` → nano (fastest, good for edge devices/embedded surveillance units)
- `yolov8s.pt` / `yolov8m.pt` → higher accuracy, more compute
- Trained weights are saved to `runs/detect/drone_yolov8/weights/best.pt`

---

## 🔍 Inference

**On a single image:**
```bash
python src/detect_image.py --weights runs/detect/drone_yolov8/weights/best.pt --source path/to/image.jpg
```

**On a video file:**
```bash
python src/detect_video.py --weights runs/detect/drone_yolov8/weights/best.pt --source path/to/video.mp4
```

**Real-time webcam / CCTV / RTSP stream:**
```bash
python src/webcam_detect.py --weights runs/detect/drone_yolov8/weights/best.pt --source 0
# or for an RTSP camera:
python src/webcam_detect.py --weights runs/detect/drone_yolov8/weights/best.pt --source rtsp://<camera-ip>/stream
```

All outputs (annotated images/videos, logs) are saved to `outputs/`.

---

## 📊 Evaluation

```bash
python src/evaluate.py --weights runs/detect/drone_yolov8/weights/best.pt --data data/data.yaml
```

Generates mAP@0.5, mAP@0.5:0.95, precision-recall curves, and a confusion matrix — saved to `outputs/eval/`.

### Sample Results (fill in after training on your dataset)

| Metric | Value |
|---|---|
| mAP@0.5 | _TBD_ |
| mAP@0.5:0.95 | _TBD_ |
| Precision | _TBD_ |
| Recall | _TBD_ |
| Inference Speed (FPS, GPU) | _TBD_ |
| Inference Speed (FPS, CPU) | _TBD_ |

> Replace the table above with your actual metrics once training completes — reviewers (including DRDO evaluators) will want to see real numbers on your specific dataset/hardware.

---

## 🚨 Alerting Hook

`src/utils.py` includes a lightweight `trigger_alert()` function that fires whenever a drone is detected above a confidence threshold — currently logs to console + a CSV log file (`outputs/detections_log.csv`) with timestamp, confidence, and bounding box. This is structured so it can be extended to:
- Send a notification (email/SMS/webhook)
- Trigger a buzzer/relay on embedded hardware (Raspberry Pi/Jetson)
- Push an event to a monitoring dashboard

---

## 📦 Exporting for Deployment

```bash
python src/export_model.py --weights runs/detect/drone_yolov8/weights/best.pt --format onnx
```

Supports export to `onnx`, `torchscript`, `engine` (TensorRT), and `tflite` for deployment on edge devices (Jetson Nano/Xavier, Raspberry Pi, etc.) — useful for field-deployable surveillance units.

---

## 🧪 Testing / CI

A basic GitHub Actions workflow (`.github/workflows/ci.yml`) runs linting and a smoke import test on every push.

---

## 🔮 Future Improvements

- [ ] Multi-class detection (distinguish drone types: quadcopter, fixed-wing, etc.)
- [ ] Track drones across frames (integrate ByteTrack/DeepSORT)
- [ ] Estimate distance/altitude using stereo vision or camera calibration
- [ ] Deploy on Jetson Nano for a fully field-ready surveillance unit
- [ ] Integrate with radar/RF-based detection for a multi-sensor fusion system
- [ ] Web dashboard (Streamlit/Flask) for live monitoring

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

## 🙋 Author

Built by **[Your Name]** as part of a computer vision internship project (DRDO).
Feel free to open issues or PRs for improvements.
