"""Team 6 - Failure analysis and Hard Set generation (STRICTLY on tuning cameras 2, 3, 4, 5, 8, 9).

Follows Section 8 Step 1 of Team6_Project_Guide_TH.pdf:
  1. Compares baseline predictions against gt_tuning.csv row-by-row, sorted by |pred - true|.
  2. Visualizes top-N worst tuning images with YOLO boxes/centres (cyan/blue),
     correct slots (white), and wrong slots (thick magenta = missed car / false free,
     thick orange = false car / false busy), saving to docs/figures/failure_gallery/.
  3. Builds hard_list.txt (>= 100 images from tuning cameras 2, 3, 4, 5, 8, 9 where baseline
     makes errors) + gt_hard.csv.
  4. Computes per-slot failure breakdown & heuristic diagnostics on tuning errors so the team
     can inspect actual failure images and categorize concrete failure types with exact counts.

Usage:
    python analyze_failures.py data/CNRPark-EXT
"""

import csv
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from make_gt import load_free_counts, parse_image_key

VEHICLES = [2, 5, 7]
TUNING_CAMS = {2, 3, 4, 5, 8, 9}


def load_slots(root: str, cam: int):
    sx, sy = 1000.0 / 2592.0, 750.0 / 1944.0
    slots = []
    with open(os.path.join(root, f"camera{cam}.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            slots.append((
                int(r["SlotId"]),
                float(r["X"]) * sx,
                float(r["Y"]) * sy,
                float(r["W"]) * sx,
                float(r["H"]) * sy,
            ))
    return slots


def load_slot_labels(root: str):
    """Return {(csv_cam, csv_dt): {slot_id: occupancy}} for CNR-EXT."""
    labels = defaultdict(dict)
    with open(os.path.join(root, "CNRPark+EXT.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cam = r["camera"].strip()
            if not cam.isdigit():
                continue
            labels[(cam.zfill(2), r["datetime"].strip())][int(r["slot_id"])] = int(r["occupancy"])
    return labels


def classify_slot_failure(img, slot, true_occ, pred_occ, boxes, weather):
    """Categorize a single slot error into interpretable failure types based on image & geometry."""
    sid, x, y, w, h = slot
    slot_cx, slot_cy = x + w / 2.0, y + h / 2.0
    H, W_img = img.shape[:2]
    x1i, y1i = max(0, int(x)), max(0, int(y))
    x2i, y2i = min(W_img, int(x + w)), min(H, int(y + h))
    crop = img[y1i:y2i, x1i:x2i]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((10, 10), np.uint8)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV) if crop.size else np.zeros((10, 10, 3), np.uint8)
    # Brown/green foliage ratio (tree branches / leaves in CNRPark autumn/winter)
    foliage = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 30)).mean()

    # Check if any YOLO box overlaps this slot significantly even though centre missed
    max_overlap_ratio = 0.0
    for bx1, by1, bx2, by2 in boxes:
        ix1, iy1 = max(x, bx1), max(y, by1)
        ix2, iy2 = min(x + w, bx2), min(y + h, by2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            ratio = inter / max(1.0, w * h)
            if ratio > max_overlap_ratio:
                max_overlap_ratio = ratio

    if true_occ == 1 and pred_occ == 0:
        # False FREE (missed car)
        if max_overlap_ratio >= 0.25:
            return "1_centre_shift_oblique"      # Car detected by YOLO, but box centre fell outside slot
        if w < 65 or h < 65 or y < 230:
            return "2_distant_small_car"         # Far/small vehicle missed by default 640px YOLO
        if mean_v < 78 or foliage > 0.12 or weather == "RAINY":
            return "3_shadow_tree_weather"       # Dark shadow, tree occlusion, glare or rain
        return "4_other_missed_car"              # Partial truncation at border or dark/low-contrast car
    else:
        # False BUSY (empty slot marked occupied)
        if max_overlap_ratio >= 0.15:
            return "5_neighbor_car_spillover"    # Adjacent parked car's box centre spilled into empty slot
        return "6_false_positive_object"         # Non-car or misclassified object


def draw_diagnostic(img, slots, slot_gt, boxes, pred_map, title_text):
    vis = img.copy()
    # Draw YOLO vehicle boxes and centres in cyan/blue (matching Guide Section 7)
    for bx1, by1, bx2, by2 in boxes:
        cx, cy = int((bx1 + bx2) / 2), int((by1 + by2) / 2)
        cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (255, 200, 0), 1)
        cv2.circle(vis, (cx, cy), 4, (255, 180, 0), -1)

    for sid, x, y, w, h in slots:
        if sid not in slot_gt:
            continue
        t_occ = slot_gt[sid]
        p_occ = pred_map[sid]
        p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
        if t_occ == p_occ:
            cv2.rectangle(vis, p1, p2, (245, 245, 245), 1)
        else:
            # Thick magenta for missed car (False Free), thick orange for false busy
            color = (220, 0, 220) if (t_occ == 1 and p_occ == 0) else (0, 140, 255)
            cv2.rectangle(vis, p1, p2, color, 3)
            tag = f"{sid}:FN" if (t_occ == 1 and p_occ == 0) else f"{sid}:FP"
            cv2.putText(vis, tag, (p1[0] + 2, max(12, p1[1] + 13)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(vis, title_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main(data_root: str):
    out_dir = os.path.join("outputs", "failure_analysis")
    fig_dir = os.path.join("docs", "figures", "failure_gallery")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    with open("tuning_list.txt", encoding="utf-8") as fh:
        tuning_paths = [l.strip() for l in fh if l.strip()]

    slot_labels = load_slot_labels(data_root)
    model = YOLO("yolo11n.pt")
    slots_cache = {}

    image_errors = []
    failure_counts = Counter()
    failure_by_cam = defaultdict(Counter)
    failure_examples = defaultdict(list)
    total_fn, total_fp, total_slots_checked = 0, 0, 0

    for rel_path in tuning_paths:
        item, csv_cam, csv_dt = parse_image_key(rel_path)
        cam = int(csv_cam)
        weather = rel_path.split("/")[1]
        if cam not in slots_cache:
            slots_cache[cam] = load_slots(data_root, cam)
        slots = slots_cache[cam]
        gt_map = slot_labels[(csv_cam, csv_dt)]

        img = cv2.imread(os.path.join(data_root, rel_path))
        boxes = model(img, classes=VEHICLES, verbose=False)[0].boxes.xyxy.cpu().numpy()
        cx = (boxes[:, 0] + boxes[:, 2]) / 2.0 if len(boxes) else np.array([])
        cy = (boxes[:, 1] + boxes[:, 3]) / 2.0 if len(boxes) else np.array([])

        pred_map = {}
        pred_free = 0
        for sid, x, y, w, h in slots:
            busy = bool(np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h))) if len(boxes) else False
            pred_map[sid] = 1 if busy else 0
            if not busy:
                pred_free += 1

        true_free = sum(1 for occ in gt_map.values() if occ == 0)
        abs_err = abs(pred_free - true_free)

        img_fn, img_fp = 0, 0
        img_cats = Counter()
        for slot in slots:
            sid = slot[0]
            if sid not in gt_map:
                continue
            total_slots_checked += 1
            t_occ, p_occ = gt_map[sid], pred_map[sid]
            if t_occ != p_occ:
                if t_occ == 1:
                    img_fn += 1
                    total_fn += 1
                else:
                    img_fp += 1
                    total_fp += 1
                cat = classify_slot_failure(img, slot, t_occ, p_occ, boxes, weather)
                failure_counts[cat] += 1
                failure_by_cam[f"camera{cam}"][cat] += 1
                img_cats[cat] += 1

        image_errors.append({
            "rel_path": rel_path,
            "item": item,
            "camera": f"camera{cam}",
            "weather": weather,
            "true_free": true_free,
            "pred_free": pred_free,
            "abs_err": abs_err,
            "slot_fn": img_fn,
            "slot_fp": img_fp,
            "slot_errors": img_fn + img_fp,
            "top_cat": img_cats.most_common(1)[0][0] if img_cats else "none",
            "cats": dict(img_cats),
        })

    # Sort by |pred - true| desc, then slot_errors desc
    image_errors.sort(key=lambda r: (r["abs_err"], r["slot_errors"]), reverse=True)

    # Save sorted CSV table
    with open(os.path.join(out_dir, "tuning_error_ranking.csv"), "w", newline="", encoding="utf-8") as fh:
        fields = ["item", "camera", "weather", "true_free", "pred_free", "abs_err", "slot_fn", "slot_fp", "top_cat", "rel_path"]
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in image_errors:
            wr.writerow({k: r[k] for k in fields})

    # Build hard_list.txt (>= 100 images from tuning cameras where baseline makes errors)
    hard_rows = [r for r in image_errors if r["abs_err"] > 0]
    print(f"Tuning images with |pred - true| > 0: {len(hard_rows)} / {len(image_errors)}")
    if len(hard_rows) < 120:
        # Supplement with other tuning images that have slot-level errors
        extra = [r for r in image_errors if r["abs_err"] == 0 and r["slot_errors"] > 0]
        hard_rows.extend(extra[: max(0, 120 - len(hard_rows))])
    hard_selected = hard_rows[: max(120, min(len(hard_rows), 150))]

    with open("hard_list.txt", "w", encoding="utf-8") as fh:
        for r in hard_selected:
            fh.write(r["rel_path"] + "\n")
    with open("gt_hard.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["item", "true"])
        for r in hard_selected:
            wr.writerow([r["item"], r["true_free"]])
    print(f"Created hard_list.txt ({len(hard_selected)} images) and gt_hard.csv")

    # Visualize Top-25 worst tuning images AND best examples of each top failure category
    saved_vis = []
    for idx, r in enumerate(image_errors[:25], 1):
        rel_path = r["rel_path"]
        item, csv_cam, csv_dt = parse_image_key(rel_path)
        cam = int(csv_cam)
        img = cv2.imread(os.path.join(data_root, rel_path))
        boxes = model(img, classes=VEHICLES, verbose=False)[0].boxes.xyxy.cpu().numpy()
        cx = (boxes[:, 0] + boxes[:, 2]) / 2.0 if len(boxes) else np.array([])
        cy = (boxes[:, 1] + boxes[:, 3]) / 2.0 if len(boxes) else np.array([])
        slots = slots_cache[cam]
        pred_map = {}
        for sid, x, y, w, h in slots:
            busy = bool(np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h))) if len(boxes) else False
            pred_map[sid] = 1 if busy else 0
        title = (f"#{idx} {r['item']} ({r['weather']}) | true_free={r['true_free']} pred={r['pred_free']} "
                 f"|err|={r['abs_err']} (FN={r['slot_fn']} FP={r['slot_fp']}) | {r['top_cat']}")
        vis = draw_diagnostic(img, slots, slot_labels[(csv_cam, csv_dt)], boxes, pred_map, title)
        fname = f"rank{idx:02d}_{r['item']}.jpg"
        cv2.imwrite(os.path.join(out_dir, fname), vis)
        if idx <= 6:
            cv2.imwrite(os.path.join(fig_dir, fname), vis)
            saved_vis.append(fname)

    # Also save 1 clear gallery image per top-4 failure categories
    for cat in ["1_centre_shift_oblique", "2_distant_small_car", "3_shadow_tree_weather", "5_neighbor_car_spillover"]:
        cand = sorted(image_errors, key=lambda r: r["cats"].get(cat, 0), reverse=True)
        if cand and cand[0]["cats"].get(cat, 0) > 0:
            r = cand[0]
            rel_path = r["rel_path"]
            item, csv_cam, csv_dt = parse_image_key(rel_path)
            cam = int(csv_cam)
            img = cv2.imread(os.path.join(data_root, rel_path))
            boxes = model(img, classes=VEHICLES, verbose=False)[0].boxes.xyxy.cpu().numpy()
            cx = (boxes[:, 0] + boxes[:, 2]) / 2.0 if len(boxes) else np.array([])
            cy = (boxes[:, 1] + boxes[:, 3]) / 2.0 if len(boxes) else np.array([])
            slots = slots_cache[cam]
            pred_map = {sid: (1 if (len(boxes) and bool(np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)))) else 0)
                        for sid, x, y, w, h in slots}
            title = (f"[{cat}] {r['item']} ({r['weather']}) | count={r['cats'][cat]} | "
                     f"true_free={r['true_free']} pred={r['pred_free']}")
            vis = draw_diagnostic(img, slots, slot_labels[(csv_cam, csv_dt)], boxes, pred_map, title)
            cv2.imwrite(os.path.join(fig_dir, f"failure_{cat}.jpg"), vis)

    summary = {
        "total_tuning_images": len(image_errors),
        "total_slots_checked": total_slots_checked,
        "total_slot_errors": total_fn + total_fp,
        "false_free_missed_cars_FN": total_fn,
        "false_busy_empty_marked_FP": total_fp,
        "failure_type_counts": dict(failure_counts.most_common()),
        "failure_by_camera": {k: dict(v) for k, v in sorted(failure_by_cam.items())},
        "hard_set_count": len(hard_selected),
        "top_10_worst": [{k: r[k] for k in ("item", "camera", "weather", "true_free", "pred_free", "abs_err", "slot_fn", "slot_fp", "top_cat")}
                         for r in image_errors[:10]],
    }
    with open(os.path.join(out_dir, "failure_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== FAILURE TYPE SUMMARY (Tuning Set: Cameras 2, 3, 4, 5, 8, 9) ===")
    print(f"Total slots: {total_slots_checked:,} | Total wrong slots: {total_fn+total_fp:,} (FN missed cars: {total_fn:,}, FP false busy: {total_fp:,})")
    for k, v in failure_counts.most_common():
        print(f"  {k:28s}: {v:4d} ({100.0*v/max(1,total_fn+total_fp):5.1f}%)")


if __name__ == "__main__":
    data_root = sys.argv[1] if len(sys.argv) > 1 else "data/CNRPark-EXT"
    main(data_root)
