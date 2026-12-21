"""Team 6 - baseline + method C (classical second opinion on every slot YOLO calls free).

  1-3. same as run_baseline.py: YOLO11n default settings, slot busy if a vehicle-box centre is inside it.
  4.   for each slot YOLO calls FREE: cut the slot patch (gray + CLAHE, 64x64), compute LBP + HOG,
       linear SVM score; if score >= tau the slot is changed to BUSY.
No label file is read here (only cameraN.csv for slot positions, as the baseline does).

Usage:  python run_method_c.py DATA_FOLDER LIST_FILE OUT_PRED.csv [MODEL.joblib]
"""
import sys, os, csv, time
import numpy as np, cv2, joblib
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slot_features import load_slots, prepare, crop, features

VEHICLES = [2, 5, 7]


def main(root, list_file, out_file, model_file):
    yolo = YOLO("yolo11n.pt")
    m = joblib.load(model_file); clf, tau = m["clf"], m["tau"]
    paths = [l.strip() for l in open(list_file) if l.strip()]
    slots, rows, t0, t_c, flipped = {}, [], time.time(), 0.0, 0
    for p in paths:
        cam_folder, name = p.split("/")[-2], os.path.basename(p)[:-4]
        cam = int(cam_folder.replace("camera", ""))
        if cam not in slots: slots[cam] = load_slots(os.path.join(root, f"camera{cam}.csv"))
        img = cv2.imread(os.path.join(root, p))
        boxes = yolo(img, classes=VEHICLES, verbose=False)[0].boxes.xyxy.cpu().numpy()
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        t1 = time.time()
        gray = prepare(img)
        free, feats = 0, []
        for sid, x, y, w, h in slots[cam]:
            busy = np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h))
            patch = None if busy else crop(gray, (x, y, w, h))
            if patch is not None:                         # method C: second opinion only on "free" slots
                lf, hf = features(patch)
                feats.append(np.hstack([lf, hf]))
            elif not busy:
                free += 1                                 # slot too small to judge: keep YOLO's "free"
        if feats:                                         # score all free slots of this picture at once
            changed = int((clf.decision_function(np.array(feats)) >= tau).sum())
            flipped += changed
            free += len(feats) - changed
        t_c += time.time() - t1
        rows.append([f"{cam_folder}_{name}", free])
    with open(out_file, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["item", "pred"]); wr.writerows(rows)
    sec = (time.time() - t0) / len(rows)
    print(f"{len(rows)} pictures -> {out_file}   {sec*1000:.0f} ms per picture   ({1/sec:.1f} FPS)   "
          f"method C part {t_c/len(rows)*1000:.0f} ms/picture, {flipped} slots changed free->busy")


if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    main(*sys.argv[1:4], sys.argv[4] if len(sys.argv) > 4 else os.path.join(here, "model_c.joblib"))
