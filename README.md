# Computer Vision in Drone Imagery - Starter Repo

**Project:** Computer Vision in Drone Imagery  
**Purpose:** Starter code & structure for detection, segmentation, and tracking on drone images/videos.

## What's included
- `src/detection/` — inference script using Ultralytics YOLO (fast prototyping).
- `src/segmentation/` — a minimal U-Net implementation for segmentation.
- `src/tracking/` — a simple tracker wrapper using OpenCV multi-trackers.
- `app/` — a tiny Flask demo to run inference on uploaded images.
- `requirements.txt` — Python packages to install.
- `scripts/` — helper run scripts.

## Quick Setup (local)
1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. For detection (recommended quick start), install ultralytics:
```bash
pip install ultralytics
# or use the requirements.txt which includes it
```

3. To run demo (after installing requirements):
```bash
python app/demo.py
# open http://127.0.0.1:5000 in your browser
```

## Datasets (suggested)
- VisDrone (detection & tracking) — https://github.com/VisDrone/VisDrone-Dataset
- Drone-based semantic segmentation datasets (search "Semantic Drone Dataset")

## Notes
- This repo is a starter template: training full-scale models requires GPU and significant time.
- For fast prototyping, use transfer learning with YOLOv5/YOLOv8 and a small subset of dataset.

