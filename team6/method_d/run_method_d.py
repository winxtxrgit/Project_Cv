"""Team 6 - method D (classical slot rule), optionally followed by method C.

  1. YOLO11n with the baseline's default settings finds vehicles (car, bus, truck).
  2. Method D: a slot is BUSY if some vehicle box covers >= t of the slot's area
     (baseline instead used: the box centre lies inside the slot).
  3. (--with-c) method C, frozen: on slots still FREE, LBP+HOG linear SVM score >= tau -> BUSY.
No label file is read (only the images and cameraN.csv, like the baseline).

Usage:  python run_method_d.py DATA_FOLDER LIST_FILE OUT_PRED.csv T [--with-c]
Frozen values (chosen on tuning cameras 2,3,4,5,8,9 only): D alone T=0.05 · C+D T=0.35, tau=0.314
"""
import sys, os, csv, time
import numpy as np, cv2, joblib
from ultralytics import YOLO
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, "..", "method_c"))
from rules import slot_busy
from slot_features import load_slots, prepare, crop, features


def main(root, list_file, out_file, t, with_c):
    yolo = YOLO("yolo11n.pt")
    if with_c:
        m = joblib.load(os.path.join(here, "..", "method_c", "model_c.joblib")); clf, tau = m["clf"], m["tau"]
    paths = [l.strip() for l in open(list_file) if l.strip()]
    slots, rows, t0 = {}, [], time.time()
    for p in paths:
        cam_folder, name = p.split("/")[-2], os.path.basename(p)[:-4]
        cam = int(cam_folder.replace("camera", ""))
        if cam not in slots: slots[cam] = load_slots(os.path.join(root, f"camera{cam}.csv"))
        img = cv2.imread(os.path.join(root, p))
        boxes = yolo(img, classes=[2, 5, 7], verbose=False)[0].boxes.xyxy.cpu().numpy()
        busy = slot_busy(boxes, slots[cam], "cover", t)
        free = 0
        if with_c:
            gray, feats = prepare(img), []
            for b, (sid, x, y, w, h) in zip(busy, slots[cam]):
                if b: continue
                patch = crop(gray, (x, y, w, h))
                if patch is None: free += 1; continue
                lf, hf = features(patch); feats.append(np.hstack([lf, hf]))
            if feats:
                free += int((clf.decision_function(np.array(feats)) < tau).sum())
        else:
            free = sum(not b for b in busy)
        rows.append([f"{cam_folder}_{name}", free])
    with open(out_file, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["item", "pred"]); wr.writerows(rows)
    sec = (time.time() - t0) / len(rows)
    print(f"{len(rows)} pictures -> {out_file}   {sec*1000:.0f} ms per picture   ({1/sec:.1f} FPS)")


if __name__ == "__main__":
    if len(sys.argv) < 5: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), "--with-c" in sys.argv)
