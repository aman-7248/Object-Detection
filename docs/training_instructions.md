# Training & Experiment Instructions (short)

## Detection (YOLO)
- Use `ultralytics` package for training: create YAML data file with train/val paths and class names.
- Example training command:
  `yolo task=detect mode=train model=yolov8n.pt data=visdrone.yaml epochs=50 imgsz=640`

## Segmentation (U-Net)
- Use PyTorch training loop: dataset -> augmentations (Albumentations) -> train UNet.
- Save checkpoints and evaluate mean IoU.

## Tracking
- Use detector outputs per frame, initialize `SimpleTracker` with boxes from detection for first frame, then call update() on subsequent frames.

