"""M2 own test set: ACPDS (Marek 2021, MIT), car parks the system has never seen.

Nothing in the system was tuned on ACPDS. This script only measures:
the guide's baseline (YOLO26n 640 + slot-centre rule, as in evaluate.py) and
the locked system (docs/experiments/locked.json), slot by slot, with simple
tags for failure analysis (dark image, small slot, image region).

Usage: python src/own_test.py            # all 293 images
       python src/own_test.py --limit 5  # quick check
"""
import argparse
import csv
import json
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from baseline_demo import DATA, OUT, MODEL, centre_predictions
from parking import match_slots, vehicle_boxes

ACPDS = DATA / "ACPDS"
DEST = OUT / "own_test"
LOCKED = OUT.parent / "docs/experiments/locked.json"


def acpds_items():
    """Yield (split, file name, slots) with slots = [(slot_id, pixel polygon, occupied)]."""
    notes = json.loads((ACPDS / "annotations.json").read_text())
    for split in ("train", "valid", "test"):
        d = notes[split]
        for name, rois, occ in zip(d["file_names"], d["rois_list"], d["occupancy_list"]):
            yield split, name, rois, occ


def to_slots(rois, occ, shape):
    h, w = shape[:2]
    return [(str(i), [[round(x * w), round(y * h)] for x, y in roi], int(o))
            for i, (roi, o) in enumerate(zip(rois, occ))]


def tags(image, slots):
    """Per-slot tags: image brightness, slot size (share of image), vertical position."""
    v = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2]
    bright = float(v.mean())
    area = image.shape[0] * image.shape[1]
    out = []
    for _, pts, _ in slots:
        poly = np.asarray(pts, np.int32)
        share = cv2.contourArea(poly) / area
        cy = poly[:, 1].mean() / image.shape[0]
        out.append(dict(brightness=round(bright, 1), slot_share=share,
                        size="small" if share < 0.0015 else "large",
                        row="far(top)" if cy < 0.4 else "near"))
    return out


def acc(rows, key):
    return sum(r["truth"] == r[key] for r in rows) / len(rows) if rows else float("nan")


def main(limit):
    DEST.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL)
    size, conf, overlap = json.loads(LOCKED.read_text())
    rows, per_image = [], []
    items = list(acpds_items())[:limit] if limit else list(acpds_items())
    for n, (split, name, rois, occ) in enumerate(items, 1):
        image = cv2.imread(str(ACPDS / "images" / name))
        slots = to_slots(rois, occ, image.shape)
        base = model.predict(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
        baseline = centre_predictions(slots, base.boxes.xyxy.cpu().numpy())
        system = match_slots(slots, vehicle_boxes(model, image, size), conf, overlap)
        img_rows = []
        for (sid, _, truth), b, s, t in zip(slots, baseline, system, tags(image, slots)):
            img_rows.append(dict(split=split, image=name, slot=sid, truth=truth,
                                 baseline=int(b), system=int(s), **t))
        rows += img_rows
        per_image.append(dict(image=name, split=split, slots=len(slots),
                              occupied=sum(r["truth"] for r in img_rows),
                              brightness=img_rows[0]["brightness"] if img_rows else None,
                              baseline_errors=sum(r["truth"] != r["baseline"] for r in img_rows),
                              system_errors=sum(r["truth"] != r["system"] for r in img_rows)))
        print(f"{n}/{len(items)} {name} base {acc(img_rows,'baseline'):.3f} sys {acc(img_rows,'system'):.3f}", flush=True)

    with (DEST / "slots.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"truth={'occupied' if r['truth'] else 'free'}"].append(r)
        groups[f"size={r['size']}"].append(r)
        groups[f"row={r['row']}"].append(r)
        groups[f"light={'dark' if r['brightness'] < 90 else 'normal'}"].append(r)
    report = dict(images=len(per_image), slots=len(rows), locked=[size, conf, overlap],
                  groups={k: dict(slots=len(v), baseline_acc=acc(v, "baseline"), system_acc=acc(v, "system"),
                                  baseline_false_free=sum(r["truth"] and not r["baseline"] for r in v),
                                  baseline_false_busy=sum(r["baseline"] and not r["truth"] for r in v),
                                  system_false_free=sum(r["truth"] and not r["system"] for r in v),
                                  system_false_busy=sum(r["system"] and not r["truth"] for r in v))
                          for k, v in sorted(groups.items())},
                  worst_images_system=sorted(per_image, key=lambda d: -d["system_errors"])[:15])
    (DEST / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["groups"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args().limit)
