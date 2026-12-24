"""Team 6 - method C (classical texture): ask the slot's surface when YOLO only half-sees a car.

Empty asphalt is smooth, a car is not. LBP (Lab 2) compares every pixel with its 8 neighbours; code 8
means "no neighbour is darker", which is what smooth surfaces give. smooth = share of those pixels.

  A+B say busy                                  -> busy
  A+B say free, weak box (0.01-0.05) in slot,
      and smooth <= 0.066                       -> busy   (method C)
  otherwise                                     -> free

  python method_c.py report  DATA_FOLDER tuning_list.txt gt_tuning.csv      # needs boxes/ from method_a.py detect
  python method_c.py saved   DATA_FOLDER test_list.txt pred_test_c.csv      # same, writes predictions
  python method_c.py predict DATA_FOLDER test_list.txt pred_test_c.csv      # runs YOLO too (the full system)
  python method_c.py texture DATA_FOLDER test_list.txt pred_test_texture.csv   # no YOLO at all, for comparison
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from make_gt import key_from_path
from method_a import MODEL, box_file, detect, read_image, read_list, slots_of
from method_b import busy_slots, tables

SIZE, CONF = 1280, 0.05        # method A
COVER = 0.2                    # method B
WEAK, SMOOTH = 0.01, 0.066     # method C
EDGE = 0.315                   # only for "texture": gradient / brightness of a car slot


def gray_patch(image, x, y, w, h):
    patch = image[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]
    shrink = min(patch.shape[:2]) > 64
    patch = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def smoothness(gray):
    return float((local_binary_pattern(gray, 8, 1, "uniform") == 8).mean())


def edge_strength(gray):
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float(np.hypot(gx, gy).mean() / (gray.mean() + 1))


def busy_system(image, slots, boxes):
    """The full system A+B+C. boxes: YOLO boxes with confidence >= WEAK. Used by scoring and by the app."""
    busy = busy_slots(slots, boxes[boxes[:, 4] >= CONF], "rescue", COVER)
    weak = boxes[boxes[:, 4] < CONF]
    if len(weak):
        half_seen = tables(slots, weak)[0].any(axis=1)
        for i in np.flatnonzero(half_seen & ~busy):
            busy[i] = smoothness(gray_patch(image, *slots[i][1:])) <= SMOOTH
    return busy


def busy_texture(image, slots):
    return np.array([edge_strength(gray_patch(image, *s[1:])) >= EDGE for s in slots])


def main(stage, root, list_file, file):
    paths = read_list(list_file)
    slots = slots_of(root, paths)
    saved = np.load(box_file(list_file, SIZE)) if stage in ("report", "saved") else None
    if stage == "predict":
        from ultralytics import YOLO
        model = YOLO(MODEL)
    rows, seconds = [], []
    for p in paths:
        key, cam_slots = key_from_path(p), slots[p.split("/")[-2]]
        image = read_image(root, p)
        start = time.perf_counter()
        if stage == "texture":
            busy = busy_texture(image, cam_slots)
        else:
            boxes = saved[key] if saved is not None else detect(model, image, SIZE, WEAK)
            busy = busy_system(image, cam_slots, boxes)
        seconds.append(time.perf_counter() - start)
        rows.append([key, int((~busy).sum())])
    print(f"{len(rows)} pictures, median {1000 * np.median(seconds):.1f} ms per picture"
          + (" (YOLO not included)" if saved is not None else ""))
    if stage == "report":
        true = {r["item"]: int(r["true"]) for r in csv.DictReader(open(file))}
        wrong = sum(abs(n - true[k]) for k, n in rows)
        print(f"wrong {wrong} of {sum(true.values())} = {100 * wrong / sum(true.values()):.2f} %")
        return
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] not in ("report", "saved", "predict", "texture"):
        sys.exit(__doc__)
    main(*sys.argv[1:5])
