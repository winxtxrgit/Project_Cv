"""Team 6 - method B (classical geometry): decide "busy" from the area a car box covers, not only its centre.

Rules compared (same YOLO boxes as method A):
  centre : baseline rule, a slot is busy if a box centre is inside it
  cover  : a slot is busy if one box covers at least T of its area
  rescue : centre rule first. A box whose centre is in NO slot goes to the one slot it covers most,
           if it covers at least T of it. One car can never fill two slots this way.

  python method_b.py report  DATA_FOLDER tuning_list.txt gt_tuning.csv SIZE CONF   # uses boxes/ of method A
  python method_b.py predict DATA_FOLDER test_list.txt SIZE CONF RULE T pred_test_b.csv
"""
import csv
import os
import sys

import numpy as np

from make_gt import key_from_path
from method_a import MODEL, box_file, detect, read_image, read_list, slots_of

THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def tables(slots, boxes):
    """inside[i, j]: centre of box j is in slot i.  cover[i, j]: part of slot i (0..1) covered by box j."""
    x, y, w, h = np.array([s[1:] for s in slots]).T[:, :, None]
    x1, y1, x2, y2 = boxes[:, :4].T
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    inside = (cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)
    iw = np.clip(np.minimum(x2, x + w) - np.maximum(x1, x), 0, None)
    ih = np.clip(np.minimum(y2, y + h) - np.maximum(y1, y), 0, None)
    return inside, iw * ih / (w * h)


def busy_slots(slots, boxes, rule, t):
    if not len(boxes):
        return np.zeros(len(slots), bool)
    inside, cover = tables(slots, boxes)
    if rule == "cover":
        return (cover >= t).any(axis=1)
    busy = inside.any(axis=1)
    if rule == "rescue":
        for j in np.flatnonzero(~inside.any(axis=0)):      # cars whose centre is in no slot
            best = cover[:, j].argmax()
            if cover[best, j] >= t:
                busy[best] = True
    return busy


def report(root, list_file, gt_file, size, conf):
    paths = read_list(list_file)
    slots, saved = slots_of(root, paths), np.load(box_file(list_file, size))
    true = {r["item"]: int(r["true"]) for r in csv.DictReader(open(gt_file))}
    keys = [key_from_path(p) for p in paths]
    boxes = {k: saved[k][saved[k][:, 4] >= float(conf)] for k in keys}
    cams = sorted(slots)
    print("rule    T    wrong  error%  " + "  ".join(c[-1:].rjust(4) for c in cams) + "   too many / too few free")
    for rule, t in [("centre", 0)] + [(r, t) for r in ("cover", "rescue") for t in THRESHOLDS]:
        diff = {k: int((~busy_slots(slots[k.split("_")[0]], boxes[k], rule, t)).sum()) - true[k] for k in keys}
        per = "  ".join(f"{sum(abs(diff[k]) for k in keys if k.startswith(c + '_')):4d}" for c in cams)
        wrong = sum(map(abs, diff.values()))
        over, under = sum(max(d, 0) for d in diff.values()), sum(max(-d, 0) for d in diff.values())
        print(f"{rule:<7} {t:.2f}  {wrong:4d}  {100 * wrong / sum(true.values()):5.2f}   {per}   {over} / {under}")


def predict(root, list_file, size, conf, rule, t, out_file):
    from ultralytics import YOLO
    paths, model = read_list(list_file), YOLO(MODEL)
    slots = slots_of(root, paths)
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        for p in paths:
            boxes = detect(model, read_image(root, p), int(size), float(conf))
            busy = busy_slots(slots[p.split("/")[-2]], boxes, rule, float(t))
            writer.writerow([key_from_path(p), int((~busy).sum())])
    print(f"{len(paths)} pictures -> {out_file}")


if __name__ == "__main__":
    if len(sys.argv) < 7 or sys.argv[1] not in ("report", "predict"):
        sys.exit(__doc__)
    {"report": report, "predict": predict}[sys.argv[1]](*sys.argv[2:])
