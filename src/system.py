"""The final system used by the web app and the batch script.

It reads the settings that were locked on the development set:
  docs/experiments/locked.json          base system from evaluate.py  [size, conf, overlap]
  docs/experiments/improve_locked.json  improvements from improve.py (optional)
  docs/experiments/fusion.joblib        fusion classifier, only if improve.py chose it
"""
import json
from functools import lru_cache

import numpy as np
from ultralytics import YOLO

from baseline_demo import MODEL, ROOT
from parking import (appearance_features, clahe, detector_features, match_slots, vehicle_boxes,
                     vehicle_boxes_roi)
from temporal import SlotSmoother

EXPERIMENTS = ROOT / "docs/experiments"
SOURCES = {"full": (False, False), "roi": (True, False), "clahe_roi": (True, True), "clahe_full": (False, True)}


def parse_source(name):
    """'roi1920' -> (1920, crop=True, clahe=False)."""
    prefix = name.rstrip("0123456789")
    crop, contrast = SOURCES[prefix]
    return int(name[len(prefix):]), crop, contrast


class ParkingSystem:
    def __init__(self):
        base = json.loads((EXPERIMENTS / "locked.json").read_text())
        if not isinstance(base, list):
            raise ValueError("app expects a detector configuration in locked.json")
        size, self.conf, self.overlap = base
        improve_file = EXPERIMENTS / "improve_locked.json"
        lock = json.loads(improve_file.read_text()) if improve_file.exists() else {}
        self.size, self.crop, self.contrast = parse_source(lock.get("source", f"full{size}"))
        self.smoother = tuple(lock.get("smoother", (1, 1, "vote")))
        self.fusion = lock.get("fusion")
        self.classifier = None
        if self.fusion:
            import joblib
            self.classifier = joblib.load(EXPERIMENTS / "fusion.joblib")
        self.model = YOLO(MODEL)

    def describe(self):
        window, need, mode = self.smoother
        parts = [f"YOLO26n input {self.size}", "ROI crop" if self.crop else "full frame"]
        if self.contrast:
            parts.append("CLAHE")
        if self.fusion:
            parts.append(f"fusion ({self.fusion['columns']}, t={self.fusion['threshold']})")
        if window > 1:
            parts.append(f"temporal {mode} {need}/{window}")
        return " · ".join(parts)

    def boxes(self, image, slots):
        frame = clahe(image) if self.contrast else image
        if self.crop:
            return vehicle_boxes_roi(self.model, frame, slots, self.size)
        return vehicle_boxes(self.model, frame, self.size)

    def frame_states(self, image, slots):
        """Occupied (1) / empty (0) per slot from this frame alone."""
        boxes = self.boxes(image, slots)
        if self.classifier is None:
            return match_slots(slots, boxes, self.conf, self.overlap)
        x = detector_features(slots, boxes, self.conf, self.overlap)
        if self.fusion["columns"] != "detector":  # appearance features only if the model uses them
            x = np.c_[x, appearance_features(image, slots)]
        return (self.classifier.predict_proba(x)[:, 1] >= self.fusion["threshold"]).astype(int)

    def new_smoother(self):
        return SlotSmoother(*self.smoother)


@lru_cache(maxsize=1)
def system():
    return ParkingSystem()
