"""Team 6 - BASELINE (fixed: do not change this file; copy it if you want to try your own ideas).

What it does, for every picture in the list:
  1. YOLO11n (Ultralytics, default settings) finds vehicles: COCO classes 2 car, 5 bus, 7 truck.
  2. Each parking slot is a box (mostly square) given in cameraN.csv (pixels of the ORIGINAL 2592x1944 photo,
     so we shrink it to the 1000x750 picture: x * 1000/2592, y * 750/1944).
  3. A slot is BUSY if the centre of any vehicle box lies inside the slot box, otherwise FREE.
Writes one row per picture:  item,pred   e.g.  camera1_2015-11-12_0709,12   (12 = free slots)

Usage:  python run_baseline.py DATA_FOLDER test_list.txt pred_test.csv
DATA_FOLDER = the folder that holds camera1.csv ... camera9.csv and FULL_IMAGE_1000x750/
"""
import sys, os, csv, time
import numpy as np, cv2
from ultralytics import YOLO

VEHICLES = [2, 5, 7]          # car, bus, truck

def load_slots(root, cam):
    sx, sy = 1000 / 2592, 750 / 1944
    return [(int(r["SlotId"]), float(r["X"]) * sx, float(r["Y"]) * sy, float(r["W"]) * sx, float(r["H"]) * sy)
            for r in csv.DictReader(open(os.path.join(root, f"camera{cam}.csv")))]

def main(root, list_file, out_file):
    model = YOLO("yolo11n.pt")            # downloads itself the first time (about 5 MB)
    paths = [l.strip() for l in open(list_file) if l.strip()]
    slots, rows, t0 = {}, [], time.time()
    for p in paths:
        cam_folder, name = p.split("/")[-2], os.path.basename(p)[:-4]      # camera1, 2015-11-12_0709
        cam = int(cam_folder.replace("camera", ""))
        if cam not in slots: slots[cam] = load_slots(root, cam)
        img = cv2.imread(os.path.join(root, p))
        boxes = model(img, classes=VEHICLES, verbose=False)[0].boxes.xyxy.cpu().numpy()
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        free = 0
        for sid, x, y, w, h in slots[cam]:
            busy = np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h))
            free += 0 if busy else 1
        rows.append([f"{cam_folder}_{name}", free])
    with open(out_file, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["item", "pred"]); wr.writerows(rows)
    sec = (time.time() - t0) / len(rows)
    print(f"{len(rows)} pictures -> {out_file}   {sec*1000:.0f} ms per picture   ({1/sec:.1f} FPS)")

if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    main(*sys.argv[1:4])
