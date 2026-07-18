# Dataset Preparation

This folder is intentionally empty of images (datasets are too large for GitHub / are licensed separately).
Follow these steps to populate it.

## Option A — Roboflow Universe (recommended, fastest)

1. Go to https://universe.roboflow.com/search?q=drone%20detection
2. Pick a labeled drone-detection dataset (several public ones exist with 1,000–10,000+ images).
3. Click **Download Dataset** → format: **YOLOv8** → this gives you a zip already structured as:
   ```
   images/train, images/val, images/test
   labels/train, labels/val, labels/test
   data.yaml
   ```
4. Extract the zip contents into this `data/` folder, replacing the placeholder `data.yaml` if Roboflow's paths differ (or just edit paths to match).

## Option B — Kaggle

1. https://www.kaggle.com/datasets?search=drone+detection
2. Download, and if it's not already in YOLO format, use `src/utils.py::convert_to_yolo_format()` (stub provided) or Roboflow's free format converter to convert VOC/COCO annotations to YOLO `.txt`.

## Option C — Collect your own data (for a DRDO-specific project)

For a more original/impressive internship deliverable:
1. Record your own drone footage (or use a toy drone) against different backgrounds (sky, buildings, trees) and lighting conditions.
2. Extract frames: `ffmpeg -i video.mp4 -vf fps=2 frames/frame_%04d.jpg`
3. Label using **[LabelImg](https://github.com/heartexlabs/labelImg)** or **[Roboflow Annotate](https://roboflow.com/annotate)** — export in YOLOv8 format.
4. Split into train/val/test (e.g., 70/20/10) and place under `images/` and `labels/` as shown above.

This is the strongest option to mention in an internship report/demo, since it shows you built a dataset pipeline, not just downloaded one.

## Folder structure expected by `data.yaml`

```
data/
├── images/
│   ├── train/*.jpg
│   ├── val/*.jpg
│   └── test/*.jpg
├── labels/
│   ├── train/*.txt
│   ├── val/*.txt
│   └── test/*.txt
└── data.yaml
```

Each label `.txt` file has one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized to 0–1, relative to image width/height (standard YOLO format).
