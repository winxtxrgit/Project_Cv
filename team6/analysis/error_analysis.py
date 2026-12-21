"""Error analysis of the fixed baseline on TUNING cameras only (2,3,4,5,8,9).

Same rule as run_baseline.py (YOLO11n default, classes car/bus/truck, slot busy if a car-box centre
is inside the slot box). Uses labels ONLY for analysis, never inside the system.

Usage (from runs/):
  python error_analysis.py DATA_FOLDER LIST_FILE OUT_DIR [N_WORST]
Writes OUT_DIR/slots.csv (one row per slot per image), OUT_DIR/images.csv (one row per image)
and draws the N_WORST images: green = correct, red = car there but counted FREE (missed car),
orange = free but counted BUSY, blue = YOLO car boxes + centre dots.
"""
import sys, os, csv
from collections import defaultdict
import numpy as np, cv2
from ultralytics import YOLO

TEST_CAMS = {1, 6, 7}
SX, SY = 1000 / 2592, 750 / 1944


def main(root, list_file, out_dir, n_worst=30):
    os.makedirs(out_dir, exist_ok=True)
    paths = [l.strip() for l in open(list_file) if l.strip()]
    keys = {}
    for p in paths:
        cam = int(p.split("/")[-2].replace("camera", ""))
        if cam in TEST_CAMS:
            sys.exit(f"{p} is a TEST camera - analysis is for tuning cameras only")
        name = os.path.basename(p)[:-4]
        keys[(cam, name[:-2] + "." + name[-2:])] = p
    occ = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(root, "CNRPark+EXT.csv"))):
        if not r["camera"].isdigit():
            continue
        k = (int(r["camera"]), r["datetime"])
        if k in keys:
            occ[k][int(r["slot_id"])] = int(r["occupancy"])
    slots = {}
    model = YOLO("yolo11n.pt")
    slot_rows, img_rows, draw = [], [], {}
    for (cam, dt), p in keys.items():
        if cam not in slots:
            slots[cam] = [(int(r["SlotId"]), float(r["X"]) * SX, float(r["Y"]) * SY, float(r["W"]) * SX, float(r["H"]) * SY)
                          for r in csv.DictReader(open(os.path.join(root, f"camera{cam}.csv")))]
        img = cv2.imread(os.path.join(root, p))
        b = model(img, classes=[2, 5, 7], verbose=False)[0].boxes
        xy, cf = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        cx, cy = (xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2
        weather = p.split("/")[1]
        item = f"camera{cam}_{os.path.basename(p)[:-4]}"
        true_free = pred_free = ff = fo = 0
        res = []
        for sid, x, y, w, h in slots[cam]:
            t = occ[(cam, dt)].get(sid)
            if t is None:
                continue                       # slot not labelled in this picture: not counted by the gt rule either
            busy = bool(np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)))
            kind = "ok" if (t == 1) == busy else ("false_free" if t == 1 else "false_busy")
            ff += kind == "false_free"; fo += kind == "false_busy"
            true_free += t == 0; pred_free += not busy
            # how much of the slot is covered by the best-overlapping car box (0..1): tells "car found but
            # its centre fell outside the slot" (high) from "car not found at all" (low)
            ix = np.clip(np.minimum(xy[:, 2], x + w) - np.maximum(xy[:, 0], x), 0, None) if len(xy) else np.zeros(0)
            iy = np.clip(np.minimum(xy[:, 3], y + h) - np.maximum(xy[:, 1], y), 0, None) if len(xy) else np.zeros(0)
            cover = float((ix * iy).max() / (w * h)) if len(xy) else 0.0
            slot_rows.append([item, cam, weather, sid, t, int(busy), kind, round(y + h / 2), round(w * h), round(cover, 2)])
            res.append((sid, x, y, w, h, kind))
        img_rows.append([item, cam, weather, int(dt[-5:-3]), true_free, pred_free, pred_free - true_free,
                         abs(pred_free - true_free), ff, fo, len(xy), p])
        draw[item] = (p, res, xy, cx, cy)
    with open(os.path.join(out_dir, "slots.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "cam", "weather", "slot", "label_busy", "pred_busy", "kind", "slot_centre_y", "slot_area_px", "best_car_cover"]); w.writerows(slot_rows)
    img_rows.sort(key=lambda r: -r[7])
    with open(os.path.join(out_dir, "images.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "cam", "weather", "hour", "true", "pred", "signed", "abs", "false_free", "false_busy", "cars_found", "path"])
        w.writerows(img_rows)
    col = {"ok": (0, 200, 0), "false_free": (0, 0, 255), "false_busy": (0, 140, 255)}
    for rank, r in enumerate(img_rows[:n_worst], 1):
        p, res, xy, cx, cy = draw[r[0]]
        img = cv2.imread(os.path.join(root, p))
        for (x1, y1, x2, y2), a, b2 in zip(xy, cx, cy):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 1)
            cv2.circle(img, (int(a), int(b2)), 3, (255, 160, 0), -1)
        for sid, x, y, w, h, kind in res:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col[kind], 1 if kind == "ok" else 3)
            cv2.putText(img, str(sid), (int(x) + 2, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col[kind], 1)
        t = f"#{rank} {r[0]} {r[2]}  true {r[4]} pred {r[5]}  missed-car {r[8]}  wrong-busy {r[9]}"
        cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(out_dir, f"{rank:02d}_{r[0]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(img_rows), "images analysed ->", out_dir)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
