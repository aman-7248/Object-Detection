# Simple multi-object tracker using OpenCV MultiTracker.
# Approach:
# 1. Run object detector on frame t -> get bounding boxes
# 2. Initialize/Update trackers for each bbox (CSRT)
# Note: This is a simple approach suitable for prototyping.

import cv2
import os

class SimpleTracker:
    def __init__(self, tracker_type='CSRT'):
        self.tracker_type = tracker_type
        self.multi = cv2.MultiTracker_create()
        self.ids = []  # user-defined ids for tracked objects

    def create_tracker_by_name(self):
        if self.tracker_type == 'CSRT':
            return cv2.TrackerCSRT_create()
        elif self.tracker_type == 'KCF':
            return cv2.TrackerKCF_create()
        else:
            return cv2.TrackerMOSSE_create()

    def init(self, frame, bboxes):
        # reset
        self.multi = cv2.MultiTracker_create()
        self.ids = []
        for i,box in enumerate(bboxes):
            tr = self.create_tracker_by_name()
            self.multi.add(tr, frame, tuple(box))
            self.ids.append(i)

    def update(self, frame):
        ok, boxes = self.multi.update(frame)
        return ok, boxes

if __name__ == '__main__':
    print('SimpleTracker module. Use it with a detector to initialize boxes.')
