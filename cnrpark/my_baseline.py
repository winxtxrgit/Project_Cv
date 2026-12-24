"""Team 6 - failure analysis: same rule as run_baseline.py, but keep every slot and draw the mistakes.

Usage:  python my_baseline.py DATA_FOLDER tuning_list.txt failures

Writes  failures/slots.csv    one row per slot (truth, prediction, hint about the cause)
        failures/review.csv   the wrong slots in the worst pictures; the team fills in "cause"
        failures/01_*.jpg     the worst pictures, sorted by |pred - true|

Colours: blue = YOLO box and its centre, white = correct slot,
         magenta = MISSED (car there, we said free), orange = FALSE (free, we said car)
"""
import csv
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

from make_gt import key_from_path, key_from_row
from run_baseline import VEHICLES, load_slots

WORST = 30       # pictures to draw
SCALE = 2        # draw bigger, the far slots are small
LOW_CONF = 0.05  # also keep weak boxes, only to explain a mistake; the prediction uses 0.25


def load_labels(label_file):
    labels = {}      # picture key -> {slot id: 0 free / 1 car}
    with open(label_file) as f:
        for row in csv.DictReader(f):
            if row["camera"] not in ("A", "B"):
                labels.setdefault(key_from_row(row), {})[int(row["slot_id"])] = int(row["occupancy"])
    return labels


def centre_inside(boxes, x, y, w, h):
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return bool(np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)))


def covered(boxes, x, y, w, h):
    """Biggest part of the slot (0..1) that one YOLO box covers."""
    if not len(boxes):
        return 0.0
    iw = np.minimum(boxes[:, 2], x + w) - np.maximum(boxes[:, 0], x)
    ih = np.minimum(boxes[:, 3], y + h) - np.maximum(boxes[:, 1], y)
    return float((np.clip(iw, 0, None) * np.clip(ih, 0, None)).max() / (w * h))


def hint(truth, pred, strong, weak, slot):
    if truth == pred:
        return ""
    if pred == 1:
        return "false_car"
    if centre_inside(weak, *slot):
        return "missed_low_confidence"        # YOLO saw it, but below 0.25
    if covered(strong, *slot) >= 0.3:
        return "missed_centre_outside_slot"   # a box covers the slot, its centre is elsewhere
    return "missed_no_box"


def draw(image, boxes, slots, rows, caption):
    big = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    for x1, y1, x2, y2 in boxes[:, :4] * SCALE:
        cv2.rectangle(big, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 1)
        cv2.circle(big, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 5, (255, 160, 0), -1)
    colours = {(0, 0): (255, 255, 255), (1, 1): (255, 255, 255), (1, 0): (255, 0, 255), (0, 1): (0, 140, 255)}
    for wrong in (False, True):               # wrong slots last, so they stay on top
        for (sid, x, y, w, h), r in zip(slots, rows):
            if (r["true"] != r["pred"]) != wrong:
                continue
            a, b = (int(x * SCALE), int(y * SCALE)), (int((x + w) * SCALE), int((y + h) * SCALE))
            cv2.rectangle(big, a, b, colours[(r["true"], r["pred"])], 4 if wrong else 1)
            if wrong:
                cv2.putText(big, str(sid), (a[0], a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
                cv2.putText(big, str(sid), (a[0], a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    bar = np.zeros((50, big.shape[1], 3), np.uint8)
    cv2.putText(bar, caption, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return np.vstack([big, bar])


def main(root, list_file, out_dir):
    model = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo11n.pt"))
    labels = load_labels(os.path.join(root, "CNRPark+EXT.csv"))
    paths = [line.strip() for line in open(list_file) if line.strip()]
    pictures, all_rows = [], []
    for p in paths:
        key = key_from_path(p)
        slots = load_slots(root, int(p.split("/")[-2].replace("camera", "")))
        image = cv2.imread(os.path.join(root, p))
        if image is None:
            sys.exit(f"cannot read picture: {p}")
        weak = model(image, classes=VEHICLES, conf=LOW_CONF, verbose=False)[0].boxes.data.cpu().numpy()
        strong = weak[weak[:, 4] >= 0.25]
        rows = []
        for sid, x, y, w, h in slots:
            if sid not in labels[key]:
                sys.exit(f"{key}: slot {sid} has no label")
            truth, pred = labels[key][sid], int(centre_inside(strong, x, y, w, h))
            rows.append({"item": key, "weather": p.split("/")[1], "slot_id": sid, "slot_width": round(w),
                         "true": truth, "pred": pred, "hint": hint(truth, pred, strong, weak, (x, y, w, h))})
        all_rows += rows
        pictures.append((key, p, slots, strong, rows))

    def free(rows, column):
        return sum(r[column] == 0 for r in rows)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "slots.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    pictures.sort(key=lambda t: -abs(free(t[4], "pred") - free(t[4], "true")))
    review = os.path.join(out_dir, "review.csv")
    keep = os.path.exists(review)             # never overwrite causes the team already typed
    review_rows = []
    for rank, (key, p, slots, strong, rows) in enumerate(pictures[:WORST], 1):
        t, n = free(rows, "true"), free(rows, "pred")
        wrong = [r for r in rows if r["true"] != r["pred"]]
        name = f"{rank:02d}_{key}.jpg"
        caption = f"{key}  true free {t}, baseline free {n}, wrong slots {len(wrong)}"
        cv2.imwrite(os.path.join(out_dir, name), draw(cv2.imread(os.path.join(root, p)), strong, slots, rows, caption))
        review_rows += [[name, r["slot_id"], r["hint"], ""] for r in wrong]
    if not keep:
        with open(review, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["picture", "slot_id", "hint", "cause"])
            writer.writerows(review_rows)
    print(f"{len(pictures)} pictures, {sum(r['true'] != r['pred'] for r in all_rows)} wrong slots,"
          f" {min(WORST, len(pictures))} pictures drawn in {out_dir}/")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
