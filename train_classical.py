"""Train the lightweight Classical CV slot-texture classifier STRICTLY on tuning cameras (2, 3, 4, 5, 8, 9).

Saves `models/classical_slot_clf.joblib` (~10 KB) containing a StandardScaler + LogisticRegression
over 23 classical CV features (Sobel gradient, Canny edge density, Laplacian variance,
LAB luminance/chroma contrast, and Uniform LBP histogram).

Usage:
    python train_classical.py data/CNRPark-EXT tuning_list.txt
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_gt import parse_image_key
from src.parking_system import DEFAULT_CLASSICAL_MODEL, extract_classical_slot_features, load_slots_from_csv

ALLOWED_TUNING_CAMS = {2, 3, 4, 5, 8, 9}


def load_slot_labels(root: str):
    labels = defaultdict(dict)
    with open(os.path.join(root, "CNRPark+EXT.csv"), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cam = row["camera"].strip()
            if not cam.isdigit():
                continue
            labels[(cam.zfill(2), row["datetime"].strip())][int(row["slot_id"])] = int(row["occupancy"])
    return labels


def main(data_root: str = "data/CNRPark-EXT", list_file: str = "tuning_list.txt"):
    with open(list_file, encoding="utf-8") as fh:
        paths = [l.strip() for l in fh if l.strip()]

    slot_labels = load_slot_labels(data_root)
    slots_cache = {}
    X_list, y_list = [], []

    for rel_path in paths:
        _, csv_cam, csv_dt = parse_image_key(rel_path)
        cam = int(csv_cam)
        if cam not in ALLOWED_TUNING_CAMS:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED! Camera {cam} is NOT in tuning cameras {ALLOWED_TUNING_CAMS}."
            )
        if cam not in slots_cache:
            slots_cache[cam] = load_slots_from_csv(os.path.join(data_root, f"camera{cam}.csv"))
        slots = slots_cache[cam]
        gt_map = slot_labels[(csv_cam, csv_dt)]

        img = cv2.imread(os.path.join(data_root, rel_path))
        if img is None:
            raise FileNotFoundError(os.path.join(data_root, rel_path))
        feats = extract_classical_slot_features(img, slots)
        for idx, s in enumerate(slots):
            if s.slot_id in gt_map:
                X_list.append(feats[idx])
                y_list.append(gt_map[s.slot_id])

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=int)

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.5, max_iter=500, random_state=42).fit(scaler.transform(X), y)
    acc = clf.score(scaler.transform(X), y)

    out_path = Path(DEFAULT_CLASSICAL_MODEL)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "clf": clf,
            "trained_cameras": sorted(ALLOWED_TUNING_CAMS),
            "n_images": len(paths),
            "n_slots": int(len(y)),
            "train_slot_acc": float(acc),
        },
        out_path,
    )
    print(
        f"Saved classical slot classifier -> {out_path} "
        f"(cameras={sorted(ALLOWED_TUNING_CAMS)}, images={len(paths)}, slots={len(y):,}, "
        f"train_slot_acc={acc*100:.2f}%)"
    )


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "data/CNRPark-EXT"
    lst = sys.argv[2] if len(sys.argv) > 2 else "tuning_list.txt"
    main(root, lst)
