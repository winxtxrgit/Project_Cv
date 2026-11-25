"""Cache YOLO vehicle boxes on disk so experiments can be rerun without new inference.

Boxes depend only on (image, model, input size, crop, preprocessing), never on the labels,
so caching them cannot leak ground truth into a method. The cache lives in outputs/cache/
(ignored by Git).
"""
import hashlib

import numpy as np

from baseline_demo import DATA, OUT
from parking import clahe, vehicle_boxes, vehicle_boxes_roi

CACHE = OUT / "cache"


def _key(path, tag):
    name = path.relative_to(DATA).as_posix() if path.is_relative_to(DATA) else str(path)
    return CACHE / tag / (hashlib.sha256(name.encode()).hexdigest()[:24] + ".npy")


def cached_boxes(model, path, image, size, slots=None, contrast=False, augment=False):
    """Full-image boxes when slots is None, otherwise boxes from the slot ROI crop.

    augment=True is Ultralytics test-time augmentation (flip + two smaller scales).
    """
    tag = ("clahe_" if contrast else "") + ("tta_" if augment else "") + (
        f"full{size}" if slots is None else f"roi{size}")
    file = _key(path, tag)
    if file.exists():
        return np.load(file)
    frame = clahe(image) if contrast else image
    boxes = (vehicle_boxes(model, frame, size, augment) if slots is None
             else vehicle_boxes_roi(model, frame, slots, size))
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, boxes)
    return boxes
