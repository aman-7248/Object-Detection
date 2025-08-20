# YOLO inference script using ultralytics (YOLOv8/YOLOv5)
# Usage:
#  python inference.py --weights path/to/weights.pt --source path/to/image_or_video

import argparse
import os
from ultralytics import YOLO
import cv2

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='yolov8n.pt', help='weights path')
    p.add_argument('--source', default='data/sample.jpg', help='image or video path')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--save', action='store_true', help='save annotated output')
    return p.parse_args()

def run(weights, source, conf, save):
    model = YOLO(weights)
    results = model(source, conf=conf)
    # results is a list; save first result's plot if requested
    for r in results:
        annotated = r.plot()
        if save:
            out = 'outputs/detection_result.jpg'
            os.makedirs('outputs', exist_ok=True)
            cv2.imwrite(out, annotated[:,:,::-1])
            print('Saved:', out)
        else:
            cv2.imshow('result', annotated[:,:,::-1])
            cv2.waitKey(0)

if __name__ == '__main__':
    args = parse_args()
    run(args.weights, args.source, args.conf, args.save)
